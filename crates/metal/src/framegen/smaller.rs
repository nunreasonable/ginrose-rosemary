//! The scene drawn smaller than it is shown, for the upscaler to enlarge.
//!
//! Every pass that draws the scene is given the top-left part of its
//! full-size textures. Passes that work on the picture between them cover
//! whole textures, so what they write keeps the scene in that same part.
//! Once DLSS has put the finished scene back at full size, those other
//! textures are stretched to match, for whatever is drawn next. What the
//! scene was drawn on has more than one sample and cannot be: a pass that
//! reads it again after that has what it wrote stretched instead.

use ash::vk;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::{barrier, description};
use crate::gpu::{self, Gpu, GpuImage};
use crate::object;
use crate::resource::Texture;
use crate::swapchain::BackingImageLease;
use objc::object::Id;

/// Half sizes at which a program still works on the picture.
const HALVINGS: u32 = 3;

/// Whether this frame's scene is drawn smaller.
static NOW: AtomicBool = AtomicBool::new(false);

/// Textures holding this frame's scene in their top-left part, each
/// retained, while there are scene passes to come.
struct Smaller {
    drawing: bool,
    textures: Vec<usize>,
    /// What the scene's passes drew on, smaller until the frame ends.
    drawn_on: Vec<vk::Image>,
}

static SMALLER: Mutex<Smaller> = Mutex::new(Smaller {
    drawing: false,
    textures: Vec::new(),
    drawn_on: Vec::new(),
});

/// Copies to stretch from, one for each kind of texture: work on the queue
/// is in order, so frames can share them.
static COPIES: Mutex<Vec<Arc<BackingImageLease>>> = Mutex::new(Vec::new());

fn lock<T>(of: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    of.lock().unwrap_or_else(|error| error.into_inner())
}

pub(super) fn now() -> bool {
    NOW.load(Ordering::Acquire)
}

/// The next frame begins; its scene is drawn smaller if `smaller`.
pub(super) fn frame_begins(smaller: bool) {
    NOW.store(smaller, Ordering::Release);
    let left = {
        let mut state = lock(&SMALLER);
        state.drawing = false;
        state.drawn_on.clear();
        std::mem::take(&mut state.textures)
    };
    for texture in left {
        objc::arc::release(texture as Id);
    }
}

/// `size` drawn at `ratio`, in whole pixels.
pub(super) fn drawn_size((width, height): (u32, u32), ratio: f32) -> (u32, u32) {
    let axis = |size: u32| ((size as f32 * ratio).round() as u32).clamp(1, size.max(1));
    (axis(width), axis(height))
}

/// A pass draws the scene on `drawn_on`, resolving it into `textures`.
pub(super) fn scene_pass(drawn_on: impl Iterator<Item = Id>, textures: impl Iterator<Item = Id>) {
    let mut state = lock(&SMALLER);
    state.drawing = true;
    for texture in drawn_on {
        let image = image_of(texture);
        if !state.drawn_on.contains(&image) {
            state.drawn_on.push(image);
        }
    }
    textures.for_each(|texture| state.add(texture));
}

fn image_of(texture: Id) -> vk::Image {
    // SAFETY: only textures of this crate's are attached, bound or listed.
    unsafe { object::body_ref::<Texture>(texture) }.image.image
}

/// Whether a texture of `size` is the shown size, or it halved.
fn follows(size: (u32, u32), shown: (u32, u32)) -> bool {
    let near = |a: u32, b: u32| a.abs_diff(b) <= 1;
    (0..=HALVINGS).any(|n| near(size.0, shown.0 >> n) && near(size.1, shown.1 >> n))
}

/// A pass of one sample writes `textures` while the scene is being drawn.
pub(super) fn picture_pass(textures: impl Iterator<Item = Id>, shown: (u32, u32)) {
    let mut state = lock(&SMALLER);
    if !state.drawing {
        return;
    }
    for texture in textures {
        // SAFETY: only textures of this crate's are attached.
        let image = &unsafe { object::body_ref::<Texture>(texture) }.image;
        if follows((image.width, image.height), shown) {
            state.add(texture);
        }
    }
}

impl Smaller {
    fn add(&mut self, texture: Id) {
        if !self.textures.contains(&(texture as usize)) {
            self.textures.push(objc::arc::retain(texture) as usize);
        }
    }
}

/// Whether any of `textures`, or what one is a view of, holds the scene.
pub(super) fn any_holds(mut textures: impl Iterator<Item = Id>) -> bool {
    let state = lock(&SMALLER);
    textures.any(|texture| {
        !texture.is_null()
            && state
                .textures
                .iter()
                .any(|&held| image_of(held as Id) == image_of(texture))
    })
}

/// Whether any of `textures` is what the scene was drawn on.
pub(super) fn any_drawn_on(mut textures: impl Iterator<Item = Id>) -> bool {
    let state = lock(&SMALLER);
    textures.any(|texture| !texture.is_null() && state.drawn_on.contains(&image_of(texture)))
}

/// Whether the scene is finished, with what it was drawn on still smaller.
pub(super) fn finished() -> bool {
    let state = lock(&SMALLER);
    !state.drawing && !state.drawn_on.is_empty()
}

/// Whether anything still holds a smaller scene.
pub(super) fn unfinished() -> bool {
    now() && !lock(&SMALLER).textures.is_empty()
}

/// The scene is finished: what holds it smaller, other than `done`, which
/// is at full size already. The caller owns a reference to each.
pub(super) fn finish(done: vk::Image) -> Vec<Id> {
    let mut state = lock(&SMALLER);
    state.drawing = false;
    let mut left = Vec::new();
    for texture in std::mem::take(&mut state.textures) {
        if image_of(texture as Id) == done {
            objc::arc::release(texture as Id);
        } else {
            left.push(texture as Id);
        }
    }
    left
}

/// Depths are not blended: between two surfaces there is none.
fn filter(format: vk::Format) -> vk::Filter {
    match format {
        vk::Format::R16_SFLOAT | vk::Format::R32_SFLOAT => vk::Filter::NEAREST,
        _ if gpu::aspect_of(format) == vk::ImageAspectFlags::COLOR => vk::Filter::LINEAR,
        _ => vk::Filter::NEAREST,
    }
}

fn copy_of(gpu: &'static Gpu, image: &GpuImage) -> Result<Arc<BackingImageLease>, String> {
    let mut copies = lock(&COPIES);
    let wanted = (image.format, image.width, image.height);
    let of = |copy: &GpuImage| (copy.format, copy.width, copy.height);
    if let Some(copy) = copies.iter().find(|copy| of(&copy.image) == wanted) {
        return Ok(Arc::clone(copy));
    }
    // After a resize nothing asks for the old sizes again.
    if copies.len() >= 16 {
        copies.clear();
    }
    let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_RENDER_TARGET;
    let made = gpu.create_image(&description(wanted.0, wanted.1, wanted.2, usage))?;
    let made = BackingImageLease::new(gpu, made);
    copies.push(Arc::clone(&made));
    Ok(made)
}

/// The whole of a level, or its top-left `size`.
fn corners((width, height): (u32, u32)) -> [vk::Offset3D; 2] {
    [
        vk::Offset3D::default(),
        vk::Offset3D {
            x: width as i32,
            y: height as i32,
            z: 1,
        },
    ]
}

/// Stretch the top-left `ratio` of `image` over all of it. Returns what the
/// recorded work uses, which must live until it completes.
///
/// # Safety
///
/// Recording into `command_buffer`, outside any pass, with `image` live and
/// in `GENERAL`.
pub(super) unsafe fn stretch(
    gpu: &'static Gpu,
    command_buffer: vk::CommandBuffer,
    image: &GpuImage,
    ratio: f32,
) -> Result<Option<Arc<BackingImageLease>>, String> {
    let needed = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    let single = image.base_level == 0 && image.base_layer == 0 && image.layers == 1;
    if !single || !image.usage.contains(needed) {
        gpu::trace_once("a scene texture cannot be stretched, and stays in its corner");
        return Ok(None);
    }
    let copy = copy_of(gpu, image)?;
    let drawn = drawn_size((image.width, image.height), ratio);
    // SAFETY: as the caller promises; the copy is as large as the image.
    unsafe {
        let parts = with_edge(drawn, (image.width, image.height));
        copy_parts(&gpu.device, command_buffer, image, &copy.image, &parts);
        blit(
            &gpu.device,
            command_buffer,
            (&copy.image, drawn),
            (image, (image.width, image.height)),
            filter(image.format),
        );
    }
    Ok(Some(copy))
}

fn layers(image: &GpuImage) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(gpu::aspect_of(image.format))
        .layer_count(1)
}

/// A part of an image: where it is, where it goes and its size.
type Part = [(u32, u32); 3];

/// The top-left `size` of a `whole` image, with its last column and row once
/// more past it: stretching blends with what lies there.
fn with_edge((width, height): (u32, u32), whole: (u32, u32)) -> Vec<Part> {
    let mut parts = vec![[(0, 0), (0, 0), (width, height)]];
    let (right, below) = (width < whole.0, height < whole.1);
    if right {
        parts.push([(width - 1, 0), (width, 0), (1, height)]);
    }
    if below {
        parts.push([(0, height - 1), (0, height), (width, 1)]);
    }
    if right && below {
        parts.push([(width - 1, height - 1), (width, height), (1, 1)]);
    }
    parts
}

/// Copy the top-left `size` of `from` to `to`, after all work before.
///
/// # Safety
///
/// Recording into `command_buffer`, outside any pass; both images are live,
/// in `GENERAL`, of one format and at least `size`.
pub(super) unsafe fn copy_corner(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    from: &GpuImage,
    to: &GpuImage,
    size: (u32, u32),
) {
    // SAFETY: as the caller promises.
    unsafe { copy_parts(device, command_buffer, from, to, &[[(0, 0), (0, 0), size]]) };
}

/// Copy `parts` of `from` to `to`, after all work before.
///
/// # Safety
///
/// As [`copy_corner`], with every part inside both images.
unsafe fn copy_parts(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    from: &GpuImage,
    to: &GpuImage,
    parts: &[Part],
) {
    let general = vk::ImageLayout::GENERAL;
    let at = |(x, y): (u32, u32)| vk::Offset3D {
        x: x as i32,
        y: y as i32,
        z: 0,
    };
    let regions: Vec<_> = parts
        .iter()
        .map(|&[source, target, (width, height)]| {
            vk::ImageCopy::default()
                .src_subresource(layers(from))
                .src_offset(at(source))
                .dst_subresource(layers(to))
                .dst_offset(at(target))
                .extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                })
        })
        .collect();
    // SAFETY: as the caller promises.
    unsafe {
        barrier(device, command_buffer, &[]);
        device.cmd_copy_image(
            command_buffer,
            from.image,
            general,
            to.image,
            general,
            &regions,
        );
        barrier(device, command_buffer, &[]);
    }
}

/// Draw the top-left part of one image over that of another, before any
/// work after.
///
/// # Safety
///
/// As [`copy_corner`], but the formats may differ, and everything before
/// that wrote `from` has been waited for.
pub(super) unsafe fn blit(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    (from, from_size): (&GpuImage, (u32, u32)),
    (to, to_size): (&GpuImage, (u32, u32)),
    filter: vk::Filter,
) {
    let general = vk::ImageLayout::GENERAL;
    let region = vk::ImageBlit::default()
        .src_subresource(layers(from))
        .src_offsets(corners(from_size))
        .dst_subresource(layers(to))
        .dst_offsets(corners(to_size));
    // SAFETY: as the caller promises.
    unsafe {
        device.cmd_blit_image(
            command_buffer,
            from.image,
            general,
            to.image,
            general,
            &[region],
            filter,
        );
        barrier(device, command_buffer, &[]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drawn_size_is_whole_and_never_empty_or_larger() {
        assert_eq!(drawn_size((1920, 949), 1.0), (1920, 949));
        assert_eq!(drawn_size((1920, 949), 1.0 / 1.5), (1280, 633));
        assert_eq!(drawn_size((1920, 949), 0.5), (960, 475));
        assert_eq!(drawn_size((1, 1), 0.5), (1, 1));
    }

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn a_stretched_corner_covers_the_whole_texture() {
        if std::env::var_os("ROSEMARY_TEST_VULKAN").is_none() {
            return;
        }
        let gpu = crate::vulkan::adapters()
            .unwrap()
            .first()
            .unwrap()
            .gpu()
            .expect("logical device");
        for (format, scene) in [
            (vk::Format::B8G8R8A8_UNORM, [0, 0, 255, 255]),
            (vk::Format::D32_SFLOAT, 1.0f32.to_ne_bytes()),
        ] {
            for pixel in stretched(gpu, format).as_chunks::<4>().0 {
                assert_eq!(*pixel, scene, "the scene's {format:?} everywhere");
            }
        }
    }

    /// A texture whose top-left quarter is red, or at a depth of 1, and the
    /// rest is not, once that is stretched over it.
    #[cfg(not(target_os = "macos"))]
    fn stretched(gpu: &'static Gpu, format: vk::Format) -> Vec<u8> {
        let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_RENDER_TARGET;
        let made = |size| {
            gpu.create_image(&description(format, size, size, usage))
                .expect("image")
        };
        let (whole, scene) = (made(8), made(4));
        let buffer = gpu.create_buffer(8 * 8 * 4).expect("readback");
        let general = vk::ImageLayout::GENERAL;
        gpu.one_shot(|device, cb| {
            let clear = |image: &GpuImage, float32: [f32; 4]| {
                let aspect = gpu::aspect_of(format);
                let ranges = [vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .level_count(1)
                    .layer_count(1)];
                let depth = vk::ClearDepthStencilValue::default().depth(float32[0]);
                let color = vk::ClearColorValue { float32 };
                let image = image.image;
                // SAFETY: a live image of that aspect in GENERAL.
                unsafe {
                    match aspect {
                        vk::ImageAspectFlags::COLOR => {
                            device.cmd_clear_color_image(cb, image, general, &color, &ranges)
                        }
                        _ => device
                            .cmd_clear_depth_stencil_image(cb, image, general, &depth, &ranges),
                    }
                };
            };
            clear(&whole, [0.0, 0.0, 1.0, 1.0]);
            clear(&scene, [1.0, 0.0, 0.0, 1.0]);
            // SAFETY: live images in GENERAL, outside any pass.
            unsafe {
                copy_corner(device, cb, &scene, &whole, (4, 4));
                let copy = stretch(gpu, cb, &whole, 0.5).expect("stretched");
                assert!(copy.is_some());
                device.cmd_copy_image_to_buffer(
                    cb,
                    whole.image,
                    general,
                    buffer.buffer,
                    &[vk::BufferImageCopy::default()
                        .image_subresource(layers(&whole))
                        .image_extent(vk::Extent3D {
                            width: 8,
                            height: 8,
                            depth: 1,
                        })],
                );
            }
        })
        .expect("stretch");
        // SAFETY: the buffer is mapped and the work on it is complete.
        let pixels = unsafe { std::slice::from_raw_parts(buffer.contents, 8 * 8 * 4) }.to_vec();
        gpu.destroy_buffer(buffer);
        gpu.destroy_image(whole);
        gpu.destroy_image(scene);
        pixels
    }

    #[test]
    fn halved_pictures_follow_the_shown_size_and_others_do_not() {
        let shown = (1920, 949);
        for size in [(1920, 949), (960, 474), (960, 475), (480, 237), (240, 119)] {
            assert!(follows(size, shown), "{size:?}");
        }
        for size in [(402, 402), (1024, 1024), (1280, 633), (120, 59)] {
            assert!(!follows(size, shown), "{size:?}");
        }
    }
}
