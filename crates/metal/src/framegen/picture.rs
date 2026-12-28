//! The scene's own picture, cleaned up by DLSS or FSR at the size it was
//! drawn, or enlarged by it, before the program draws its interface over it.
//!
//! Both build each picture from the ones before, so the scene is drawn a
//! fraction of a pixel aside each frame. That is only done while one runs:
//! without it the picture would shake.

use ash::vk;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::bridge::{self, Bridge};
use super::{
    DEPTH_SLOTS, FRAME, Matrix, barrier, camera, description, fsr, motion, smaller, trust,
};
use crate::gpu::{self, Gpu, GpuImage};
use crate::swapchain::BackingImageLease;

/// Offsets before they repeat, for each pixel shown: what NVIDIA and AMD ask
/// for.
const PHASES: f32 = 8.0;

/// Frames after which nothing the GPU runs still uses a feature.
const RETIRE_AFTER: u64 = 2 * DEPTH_SLOTS as u64;

/// Pictures made since the status was last written.
pub(super) static MADE: AtomicU32 = AtomicU32::new(0);

/// The frame after the last one a picture was made for; 0 for none.
static RAN: AtomicU64 = AtomicU64::new(0);

/// How far aside this frame's scene is drawn, in pixels, right and down.
static OFFSET: Mutex<[f32; 2]> = Mutex::new([0.0; 2]);

/// A program may resolve its scene more than once a frame, to read it back
/// before drawing the rest: the last one, by the last frame's count, is the
/// finished scene.
#[derive(Default)]
struct Resolves {
    now: u32,
    last: u32,
}

impl Resolves {
    fn another_is_last(&mut self) -> bool {
        self.now += 1;
        self.now == self.last
    }

    fn frame_ended(&mut self) {
        self.last = std::mem::take(&mut self.now);
    }
}

static RESOLVES: Mutex<Resolves> = Mutex::new(Resolves { now: 0, last: 0 });

/// The `index`th number, from 1, of the Halton sequence in `base`.
fn halton(mut index: u64, base: u64) -> f32 {
    let (mut value, mut fraction) = (0.0, 1.0);
    while index > 0 {
        fraction /= base as f32;
        value += fraction * (index % base) as f32;
        index /= base;
    }
    value
}

/// How many offsets cover each pixel shown, of a scene drawn at `ratio`.
fn phases(ratio: f32) -> u64 {
    (PHASES / (ratio * ratio)).ceil() as u64
}

/// Within half a pixel of the middle.
fn offset_of(frame: u64, phases: u64) -> [f32; 2] {
    let index = frame % phases + 1;
    [halton(index, 2) - 0.5, halton(index, 3) - 0.5]
}

pub(super) fn offset() -> [f32; 2] {
    *OFFSET.lock().unwrap_or_else(|error| error.into_inner())
}

/// `ended` was the last frame; the one after it is recorded next. Returns
/// whether the next picture can go on from it.
pub(super) fn frame_ended(ended: u64) -> bool {
    RESOLVES
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .frame_ended();
    let ran = RAN.load(Ordering::Acquire) == ended + 1;
    *OFFSET.lock().unwrap_or_else(|error| error.into_inner()) = if ran {
        offset_of(ended + 1, phases(super::ratio()))
    } else {
        [0.0; 2]
    };
    ran
}

/// What makes the pictures of one size: DLSS's handle, or what FSR keeps.
enum Made {
    Dlss(*mut c_void),
    Fsr(fsr::History),
}

struct Feature {
    made: Made,
    drawn: (u32, u32),
    width: u32,
    height: u32,
    format: vk::Format,
    inverted: bool,
    images: Images,
}

/// What a frame's work goes through, each written before it is read: only
/// `drawn` is kept from one frame to the next.
#[derive(Clone)]
struct Images {
    /// The camera's motion, and what each pixel's is taken to be.
    camera: Arc<BackingImageLease>,
    motion: Arc<BackingImageLease>,
    distrust: Arc<BackingImageLease>,
    /// The scene as this frame and the last drew it, in turn.
    drawn: [Arc<BackingImageLease>; 2],
    output: Arc<BackingImageLease>,
    settled: Arc<BackingImageLease>,
}

pub(super) struct Picture {
    motion: motion::Motion,
    trust: trust::Trust,
    /// Without it, DLSS makes the pictures.
    fsr: Option<fsr::Fsr>,
    feature: Option<Feature>,
    /// What made pictures of another size, and the frame it last did in.
    retired: Vec<(u64, Made)>,
    previous: Option<(Matrix, [f64; 3])>,
    /// How far aside the last frame was drawn.
    aside: [f32; 2],
    announced: bool,
}

// SAFETY: the feature handles are only used by the thread holding the lock.
unsafe impl Send for Picture {}

static PICTURE: Mutex<Option<Picture>> = Mutex::new(None);

impl Picture {
    /// # Safety
    ///
    /// Recording into `command_buffer`, outside any pass.
    unsafe fn prepare(
        &mut self,
        gpu: &'static Gpu,
        bridge: Option<&Bridge>,
        command_buffer: vk::CommandBuffer,
        color: &GpuImage,
        drawn: (u32, u32),
        inverted: bool,
    ) -> Result<(), String> {
        let frame = FRAME.load(Ordering::Acquire);
        self.retired.retain(|(used, made)| {
            let done = frame > used + RETIRE_AFTER;
            if done && let (Made::Dlss(handle), Some(bridge)) = (made, bridge) {
                // SAFETY: the frames that used it have long finished.
                unsafe { bridge.release(*handle) };
            }
            !done
        });
        let (width, height, format) = (color.width, color.height, color.format);
        if self.feature.as_ref().is_some_and(|f| {
            (f.drawn, f.width, f.height, f.format, f.inverted)
                == (drawn, width, height, format, inverted)
        }) {
            return Ok(());
        }
        if let Some(old) = self.feature.take() {
            self.retired.push((frame, old.made));
        }
        self.previous = None;
        let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_SHADER_WRITE;
        let image = |format, (width, height): (u32, u32)| {
            gpu.create_image(&description(format, width, height, usage))
                .map(|image| BackingImageLease::new(gpu, image))
        };
        let whole = (width, height);
        let images = Images {
            camera: image(motion::FORMAT, drawn)?,
            motion: image(motion::FORMAT, drawn)?,
            distrust: image(trust::DISTRUST, drawn)?,
            drawn: [image(format, drawn)?, image(format, drawn)?],
            output: image(bridge.map_or(fsr::OUTPUT, |_| format), whole)?,
            settled: image(trust::SETTLED, whole)?,
        };
        let made = match bridge {
            Some(bridge) => {
                // SAFETY: as the caller promises.
                let made = unsafe { bridge.create_picture(command_buffer, drawn, whole, inverted) };
                Made::Dlss(made.map_err(|result| format!("DLSS was not created ({result:#x})"))?)
            }
            None if inverted => Made::Fsr(fsr::History::new(gpu, drawn, whole)?),
            // FIXME (ACCURACY): AMD's shaders can be built for the other way.
            None => return Err("FSR needs depth that falls with distance".into()),
        };
        eprintln!(
            "rosemary: Metal: {} picture: made for {width}x{height} {format:?}, drawn at {}x{}",
            name(bridge),
            drawn.0,
            drawn.1
        );
        self.feature = Some(Feature {
            made,
            drawn,
            width,
            height,
            format,
            inverted,
            images,
        });
        Ok(())
    }
}

/// What makes the pictures, with a bridge or without.
fn name(bridge: Option<&Bridge>) -> &'static str {
    match bridge {
        Some(_) => super::Family::Dlss,
        None => super::Family::Fsr,
    }
    .name()
}

/// A pass has resolved the scene into `color`: when that is the finished
/// scene, record DLSS over it, or FSR without a `bridge`. Returns what the
/// recorded work uses, which must live until it completes.
///
/// # Safety
///
/// Recording into `command_buffer`, outside any pass; `color` is live and in
/// `GENERAL`.
pub(super) unsafe fn resolved(
    gpu: &'static Gpu,
    bridge: Option<&Bridge>,
    command_buffer: vk::CommandBuffer,
    color: &GpuImage,
    scene: impl FnOnce() -> Option<(Arc<BackingImageLease>, Matrix)>,
    start: impl FnOnce() -> Result<(), String>,
) -> Result<Vec<Arc<BackingImageLease>>, String> {
    let last = RESOLVES
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .another_is_last();
    if !last {
        return Ok(Vec::new());
    }
    let Some((depth, view_projection)) = scene() else {
        return Ok(Vec::new());
    };
    start()?;
    let mut picture = PICTURE.lock().unwrap_or_else(|error| error.into_inner());
    let picture = match &mut *picture {
        Some(picture) => picture,
        none => none.insert(Picture {
            motion: motion::Motion::new(gpu, DEPTH_SLOTS)?,
            trust: trust::Trust::new(gpu, DEPTH_SLOTS)?,
            fsr: match bridge {
                Some(_) => None,
                None => Some(fsr::Fsr::new(gpu, DEPTH_SLOTS)?),
            },
            feature: None,
            retired: Vec::new(),
            previous: None,
            aside: [0.0; 2],
            announced: false,
        }),
    };
    let frame = FRAME.load(Ordering::Acquire);
    if super::ratio() < 1.0 && !smaller::now() {
        // The scene can be found: the next frame is drawn smaller.
        picture.previous = None;
        RAN.store(frame + 1, Ordering::Release);
        return Ok(Vec::new());
    }
    let drawn = super::drawn_size(color.width, color.height);
    if (depth.image.width, depth.image.height) != drawn {
        return Ok(Vec::new());
    }
    let camera = camera::view(&view_projection).ok_or("the camera matrix is singular")?;
    // SAFETY: as the caller promises.
    unsafe { picture.prepare(gpu, bridge, command_buffer, color, drawn, camera.inverted)? };
    // A frame without a picture leaves nothing to go on from.
    let followed = RAN.load(Ordering::Acquire) == frame;
    let previous = picture
        .previous
        .replace((view_projection, camera.position))
        .filter(|_| followed);
    let reset = previous.is_none_or(|(_, position)| super::jumped(&camera, position));
    let previous = previous.map_or(view_projection, |(matrix, _)| matrix);
    let inverse = camera::invert(&view_projection).ok_or("the camera matrix is singular")?;
    let clip_to_prev = camera::multiply(&previous, &inverse);
    let feature = picture.feature.as_mut().expect("prepared");
    let images = feature.images.clone();
    // The scene as drawn is kept for the frame after to compare with.
    let [now, before] = match frame % 2 {
        0 => [&images.drawn[0], &images.drawn[1]],
        _ => [&images.drawn[1], &images.drawn[0]],
    };
    let now = &now.image;
    let (motion, output) = (&images.motion.image, &images.output.image);
    let (settled, distrust) = (&images.settled.image, &images.distrust.image);
    let aside = offset();
    let last = std::mem::replace(&mut picture.aside, aside);
    let shift = [last[0] - aside[0], last[1] - aside[1]];
    let whole = (color.width, color.height);
    let device = &gpu.device;
    let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
    let general = vk::ImageLayout::GENERAL;
    // SAFETY: recording as the caller promises; every image is live and in
    // GENERAL, and each barrier orders all work before it.
    let evaluated = unsafe {
        smaller::copy_corner(device, command_buffer, color, now, drawn);
        barrier(device, command_buffer, &[(&depth.image, general, read)]);
        picture.motion.record(
            command_buffer,
            depth.image.view,
            images.camera.image.view,
            motion::Shape::new(&clip_to_prev, drawn.0, drawn.1),
        );
        barrier(device, command_buffer, &[]);
        picture.trust.judge(
            command_buffer,
            [
                now.view,
                before.image.view,
                images.camera.image.view,
                motion.view,
                distrust.view,
            ],
            shift,
            drawn,
        );
        barrier(
            device,
            command_buffer,
            &[(now, general, read), (motion, general, read)],
        );
        let evaluated = match (&mut feature.made, bridge, &picture.fsr) {
            (Made::Dlss(handle), Some(bridge), _) => {
                let inputs = bridge::Picture {
                    color: bridge::Image::of(now),
                    depth: bridge::Image::of(&depth.image),
                    motion: bridge::Image::of(motion),
                    output: bridge::Image::of(output),
                    jitter_x: aside[0],
                    jitter_y: aside[1],
                    reset: u32::from(reset),
                };
                bridge.evaluate_picture(*handle, command_buffer, &inputs)
            }
            (Made::Fsr(history), _, Some(fsr)) => {
                let inputs = fsr::Inputs {
                    color: now.view,
                    depth: depth.image.view,
                    motion: motion.view,
                    distrust: distrust.view,
                    output: output.view,
                };
                let shot = fsr::Shot {
                    aside,
                    last_aside: last,
                    phases: phases(super::ratio()),
                    near: camera.near as f32,
                    far: camera.far as f32,
                    fov: camera.fov as f32,
                    aspect: camera.aspect as f32,
                    reset,
                };
                fsr.record(command_buffer, history, &inputs, &shot);
                Ok(())
            }
            _ => unreachable!("one or the other for as long as the program runs"),
        };
        barrier(
            device,
            command_buffer,
            &[
                (now, read, general),
                (&depth.image, read, general),
                (motion, read, general),
            ],
        );
        if evaluated.is_ok() {
            picture.trust.settle(
                command_buffer,
                [output.view, now.view, distrust.view, settled.view],
                aside,
                drawn,
                whole,
            );
            barrier(device, command_buffer, &[]);
            // A blit, because the settled picture has a format of its own.
            smaller::blit(
                device,
                command_buffer,
                (settled, whole),
                (color, whole),
                vk::Filter::NEAREST,
            );
        }
        evaluated
    };
    evaluated.map_err(|result| format!("DLSS evaluation failed ({result:#x})"))?;
    RAN.store(frame + 1, Ordering::Release);
    MADE.fetch_add(1, Ordering::AcqRel);
    if !picture.announced {
        picture.announced = true;
        eprintln!("rosemary: Metal: {} picture on", name(bridge));
    }
    Ok([
        depth,
        images.camera,
        images.motion,
        images.distrust,
        images.output,
        images.settled,
    ]
    .into_iter()
    .chain(images.drawn)
    .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_stay_in_the_pixel_and_cover_it() {
        assert_eq!((phases(1.0), phases(0.5)), (8, 32));
        let offsets: Vec<_> = (0..8).map(|frame| offset_of(frame, 8)).collect();
        for axis in 0..2 {
            assert!(offsets.iter().all(|offset| offset[axis].abs() <= 0.5));
            assert!(offsets.iter().any(|offset| offset[axis] < -0.2));
            assert!(offsets.iter().any(|offset| offset[axis] > 0.2));
        }
        assert_eq!(offset_of(0, 8), offset_of(8, 8));
    }

    #[test]
    fn the_last_resolve_is_known_from_the_frame_before() {
        let mut resolves = Resolves::default();
        assert!(!resolves.another_is_last());
        assert!(!resolves.another_is_last());
        resolves.frame_ended();
        assert!(!resolves.another_is_last());
        assert!(resolves.another_is_last());
        resolves.frame_ended();
        assert!(!resolves.another_is_last());
    }
}
