//! Frame generation's side of render passes: a scene pass's depth, copied
//! after the pass, and the camera matrix it drew with.
//!
//! `ROSEMARY_DLSSG_CAMERA=STAGE:INDEX:OFFSET[:columns]` says where that
//! matrix is: a world-to-clip float4x4 at OFFSET in the buffer bound at
//! INDEX of the vertex or fragment stage, stored by rows unless `columns`.

use super::state::{FRAGMENT, VERTEX};
use super::viewport::{Aside, Drawn};
use super::{Encoder, SLOTS};
use crate::pipeline::RenderPipeline;
use crate::resource::{Buffer, Texture};
use crate::{framegen, object};
use metal_translate::ir::ResourceKind;
use objc::object::Id;

/// A world-to-clip float4x4.
const MATRIX_BYTES: usize = 64;

pub(super) struct CameraSource {
    stage: usize,
    index: usize,
    offset: usize,
    columns: bool,
}

#[static_init::dynamic]
static SOURCE: Option<CameraSource> = std::env::var("ROSEMARY_DLSSG_CAMERA")
    .ok()
    .and_then(|value| parse(&value));

fn parse(value: &str) -> Option<CameraSource> {
    let mut parts = value.split(':');
    let stage = match parts.next()? {
        "vertex" => VERTEX,
        "fragment" => FRAGMENT,
        _ => return None,
    };
    let mut number = || parts.next()?.trim().parse::<usize>().ok();
    let (index, offset) = (number()?, number()?);
    let columns = match parts.next() {
        None | Some("rows") => false,
        Some("columns") => true,
        Some(_) => return None,
    };
    (index < SLOTS).then_some(CameraSource {
        stage,
        index,
        offset,
        columns,
    })
}

/// `ROSEMARY_DLSS_FRACTION=INDEX:OFFSET`: where a program keeps the share of
/// its scene textures it draws on.
struct Fraction {
    index: usize,
    offset: usize,
}

/// The most bytes of such constants copied: they are few.
const FRACTION_COPY: u64 = 4096;

#[static_init::dynamic]
static FRACTION: Option<Fraction> = std::env::var("ROSEMARY_DLSS_FRACTION")
    .ok()
    .and_then(|value| parse_fraction(&value));

fn parse_fraction(value: &str) -> Option<Fraction> {
    let (index, offset) = value.split_once(':')?;
    let (index, offset) = (index.trim().parse().ok()?, offset.trim().parse().ok()?);
    (index < SLOTS && offset + 8 <= FRACTION_COPY as usize).then_some(Fraction { index, offset })
}

/// A scene pass being recorded: where its depth is and goes.
pub(super) struct SceneDepth {
    texture: Id,
    target: framegen::Depth,
}

/// Whether `-setBytes:` at this stage and index needs a copy kept for us.
pub(super) fn wants_copy(stage: usize, index: u64) -> bool {
    SOURCE
        .as_ref()
        .is_some_and(|source| source.stage == stage && source.index as u64 == index)
}

/// A pass with depth at the presented size draws the scene: its camera is
/// read at its first draw, and one-sample depth is copied when it ends.
pub(super) fn pass(
    encoder: &mut Encoder,
    descriptor: &super::pass::RenderPassDescriptor,
    width: u32,
    height: u32,
) {
    let depth = &descriptor.depth;
    encoder.scene_depth = None;
    encoder.scene_pass = false;
    encoder.picture_pass = false;
    encoder.scene_color = std::ptr::null_mut();
    encoder.viewports.aside = Aside::default();
    let attached = descriptor.colors.iter().map(|color| color.texture);
    let attached = attached
        .chain([depth.texture])
        .filter(|texture| !texture.is_null());
    let written = descriptor.colors.iter().map(|color| (color, color.texture));
    let written = written.chain([(depth, depth.texture)]);
    let written =
        written.filter(|(at, texture)| !texture.is_null() && (at.level, at.slice) == (0, 0));
    // SAFETY: only textures of this crate's are attached.
    let body = |texture: Id| unsafe { object::body_ref::<Texture>(texture) };
    let one_sample = |texture: Id| body(texture).image.samples == ash::vk::SampleCountFlags::TYPE_1;
    if framegen::scene_unfinished() && written.clone().any(|(_, texture)| body(texture).drawable) {
        // DLSS was not given the scene, and it is about to be shown.
        finish_scene(encoder, ash::vk::Image::null());
    }
    let pictures = written
        .map(|(_, texture)| texture)
        .filter(|&texture| one_sample(texture));
    encoder.reads_drawn_on = false;
    encoder.after_scene.clear();
    if framegen::scene_finished() {
        encoder.after_scene.extend(pictures.clone());
    }
    encoder.shown = pictures
        .clone()
        .find(|&texture| body(texture).drawable)
        .unwrap_or(std::ptr::null_mut());
    framegen::picture_pass(pictures.clone());
    if SOURCE.is_some() && framegen::reads_scene(pictures) {
        encoder.picture_pass = true;
        encoder.fraction_stale = true;
        encoder.viewports.aside = aside(framegen::picture_offset(width, height), width, height);
    }
    if SOURCE.is_none()
        || !framegen::requested()
        || depth.texture.is_null()
        || depth.level != 0
        || depth.slice != 0
    {
        return;
    }
    // SAFETY: only textures of this crate's are attached.
    let texture = unsafe { object::body_ref::<Texture>(depth.texture) };
    let image = &texture.image;
    let whole = image.base_level == 0 && image.base_layer == 0 && image.layers == 1;
    let depth_only = image.aspect == ash::vk::ImageAspectFlags::DEPTH;
    let device = encoder.command().gpu.device.handle();
    if !whole || !depth_only || !framegen::presented_size(device, width, height) {
        return;
    }
    encoder.scene_pass = true;
    if image.samples != ash::vk::SampleCountFlags::TYPE_1 {
        encoder.picture_pass = false;
        encoder.viewports.aside = aside(framegen::scene_offset(), width, height);
        encoder.fraction_stale = encoder.viewports.aside.smaller();
        framegen::scene_pass(
            attached,
            descriptor
                .colors
                .iter()
                .filter(|color| super::pass::resolve_attachment_target(color))
                .map(|color| color.resolve_texture),
        );
        if framegen::picture_requested() {
            encoder.scene_color = resolved_scene(descriptor, width, height);
        }
        return;
    }
    encoder.scene_depth =
        framegen::scene_depth(device, width, height, image.format).map(|target| SceneDepth {
            texture: depth.texture,
            target,
        });
}

/// Where the scene is drawn on a picture of this size.
fn aside(offset: [f32; 2], width: u32, height: u32) -> Aside {
    let drawn = framegen::drawn_size(width, height);
    Aside {
        offset,
        scale: [
            drawn.0 as f32 / width as f32,
            drawn.1 as f32 / height as f32,
        ],
        width: width as f32,
        height: height as f32,
    }
}

/// Before a draw: where it goes in a pass that has the scene smaller.
///
/// Most one-sample passes cover the picture with a triangle to work on it,
/// but one may also draw things of the scene again with its camera, such as
/// a mask of what to outline, and those must land where the scene is.
pub(super) fn place_draw(encoder: &mut Encoder, state: &RenderPipeline) {
    if !encoder.shown.is_null() {
        encoder.keeps_shown = framegen::drawing_shown(state.covers_picture);
    }
    if !encoder.viewports.aside.smaller() {
        // FIXME (ACCURACY): a draw that also reads a picture at full size
        // gets that one stretched too.
        if !encoder.after_scene.is_empty() && state.covers_picture && !encoder.reads_drawn_on {
            encoder.reads_drawn_on = framegen::reads_drawn_on(fragment_textures(encoder, state));
        }
        return encoder.viewports.draws(Drawn::Scene);
    }
    let drawn = if encoder.picture_pass {
        let scene = !state.covers_picture && camera(encoder).is_some_and(framegen::is_camera);
        if scene { Drawn::Scene } else { Drawn::Whole }
    } else {
        let covers =
            state.covers_picture && framegen::reads_scene(fragment_textures(encoder, state));
        if covers { Drawn::Cover } else { Drawn::Scene }
    };
    if drawn == Drawn::Whole {
        put_back(encoder);
    }
    encoder.viewports.draws(drawn);
}

/// The textures bound where a fragment function reads one.
fn fragment_textures(encoder: &Encoder, state: &RenderPipeline) -> impl Iterator<Item = Id> {
    let textures = state.resources.iter().filter(|binding| {
        binding.stage == metal_translate::ir::Stage::Fragment
            && binding.kind == ResourceKind::Texture
    });
    textures.filter_map(|binding| {
        encoder.textures[FRAGMENT]
            .get(binding.metal_index as usize)
            .copied()
    })
}

/// A pass recorded by several encoders draws at full size only.
pub(super) fn parallel_pass(
    descriptor: &super::pass::RenderPassDescriptor,
    gpu: &crate::gpu::Gpu,
    width: u32,
    height: u32,
) {
    if !descriptor.depth.texture.is_null()
        && framegen::requested()
        && framegen::presented_size(gpu.device.handle(), width, height)
    {
        framegen::keep_full_size("parallel encoders draw it");
    }
}

/// The texture a pass resolves its one color into, if it is a whole picture
/// DLSS can read and be copied back to.
fn resolved_scene(descriptor: &super::pass::RenderPassDescriptor, width: u32, height: u32) -> Id {
    let mut targets = descriptor
        .colors
        .iter()
        .filter(|color| super::pass::resolve_attachment_target(color));
    let (Some(color), None) = (targets.next(), targets.next()) else {
        return std::ptr::null_mut();
    };
    // SAFETY: only textures of this crate's are attached.
    let image = &unsafe { object::body_ref::<Texture>(color.resolve_texture) }.image;
    let usage = ash::vk::ImageUsageFlags::SAMPLED | ash::vk::ImageUsageFlags::TRANSFER_DST;
    let whole = image.base_level == 0
        && image.base_layer == 0
        && image.layers == 1
        && color.resolve_level == 0
        && color.resolve_slice == 0
        && (image.width, image.height) == (width, height)
        && image.usage.contains(usage);
    if whole {
        color.resolve_texture
    } else {
        std::ptr::null_mut()
    }
}

/// Read the scene pass's camera at its first draw, when its constants are
/// bound.
pub(super) fn first_draw(encoder: &mut Encoder) {
    if !std::mem::take(&mut encoder.scene_pass) {
        return;
    }
    if let Some(camera) = camera(encoder) {
        framegen::camera_drawn(camera);
    }
}

/// The matrix bound where the camera is.
fn camera(encoder: &Encoder) -> Option<framegen::Matrix> {
    let source = SOURCE.as_ref()?;
    let binding = encoder.buffers[source.stage][source.index];
    let bytes: Option<Vec<u8>> = if binding.object.is_null() {
        binding
            .uploaded
            .then_some(encoder.scene_bytes.as_deref())
            .flatten()
            .and_then(|copy| copy.get(source.offset..source.offset + MATRIX_BYTES))
            .map(<[u8]>::to_vec)
    } else {
        // SAFETY: only a buffer of this crate's is ever bound.
        let buffer = unsafe { object::body::<Buffer>(binding.object) };
        let contents = buffer.inner.contents;
        let start = binding.offset as usize + source.offset;
        let fits = start + MATRIX_BYTES <= buffer.inner.length as usize;
        (!contents.is_null() && fits).then(|| {
            // SAFETY: inside the buffer's own host mapping.
            unsafe { std::slice::from_raw_parts(contents.add(start), MATRIX_BYTES) }.to_vec()
        })
    };
    framegen::matrix_from_bytes(&bytes?, source.columns)
}

/// Keep what the window will show, before the interface is drawn on it.
/// Recorded between passes, with all work before waited for.
pub(super) fn keep_shown(encoder: &mut Encoder) {
    // SAFETY: the pass's textures are retained by its command buffer.
    let texture = unsafe { object::body_ref::<Texture>(encoder.shown) };
    let command = encoder.command();
    // SAFETY: recording into this command buffer, outside any pass; images
    // stay in GENERAL.
    let used = unsafe { framegen::keep_plain(command.gpu, command.command_buffer, &texture.image) };
    command.scene_depths.extend(used);
}

/// The scene pass has ended: clean up the picture it resolved, or copy its
/// depth.
pub(super) fn pass_ended(encoder: &mut Encoder) {
    if std::mem::take(&mut encoder.reads_drawn_on) {
        let textures = std::mem::take(&mut encoder.after_scene);
        let command = encoder.command();
        // SAFETY: recording into this command buffer, outside any pass;
        // images stay in GENERAL, and the pass's textures are retained by it.
        let used = unsafe { framegen::stretch(command.gpu, command.command_buffer, &textures) };
        command.scene_depths.extend(used);
    }
    let color = std::mem::replace(&mut encoder.scene_color, std::ptr::null_mut());
    if !color.is_null() {
        // SAFETY: the pass's textures are retained by its command buffer.
        let texture = unsafe { object::body_ref::<Texture>(color) };
        let command = encoder.command();
        // SAFETY: recording into this command buffer, outside any pass;
        // images stay in GENERAL.
        let used = unsafe {
            framegen::scene_resolved(command.gpu, command.command_buffer, &texture.image)
        };
        let cleaned = !used.is_empty();
        command.scene_depths.extend(used);
        if cleaned && framegen::scene_unfinished() {
            finish_scene(encoder, texture.image.image);
        }
    }
    let Some(depth) = encoder.scene_depth.take() else {
        return;
    };
    // SAFETY: the pass's textures are retained by its command buffer.
    let image = &unsafe { object::body_ref::<Texture>(depth.texture) }.image;
    let command = encoder.command();
    // SAFETY: recording into this command buffer, outside any pass; images
    // stay in GENERAL.
    let used =
        unsafe { framegen::copy_depth(command.gpu, command.command_buffer, image, &depth.target) };
    // The copies may otherwise be freed before the GPU writes them.
    command.scene_depths.extend(used);
    framegen::scene_drawn(depth.target);
}

/// Stretch what still holds the scene drawn smaller, other than `done`.
fn finish_scene(encoder: &mut Encoder, done: ash::vk::Image) {
    let command = encoder.command();
    // SAFETY: recording into this command buffer, outside any pass; images
    // stay in GENERAL.
    let used = unsafe { framegen::finish_scene(command.gpu, command.command_buffer, done) };
    command.scene_depths.extend(used.images);
    for texture in used.textures {
        command.retain(texture);
        objc::arc::release(texture);
    }
}

/// Before a draw of a scene drawn smaller: give it its own copy of the
/// constants that say how much of its textures the program draws on.
pub(super) fn before_draw(encoder: &mut Encoder) {
    if encoder.viewports.drawn() == Drawn::Whole || !std::mem::take(&mut encoder.fraction_stale) {
        return;
    }
    let Some(fraction) = FRACTION.as_ref() else {
        return;
    };
    for stage in [VERTEX, FRAGMENT] {
        let binding = encoder.buffers[stage][fraction.index];
        if binding.object.is_null() {
            continue;
        }
        // SAFETY: only a buffer of this crate's is ever bound.
        let buffer = unsafe { object::body::<Buffer>(binding.object) };
        let contents = buffer.inner.contents;
        let left = buffer.inner.length.saturating_sub(binding.offset);
        let length = left.min(FRACTION_COPY) as usize;
        if contents.is_null() || length < fraction.offset + 8 {
            continue;
        }
        // SAFETY: inside the buffer's own host mapping.
        let mut bytes = unsafe {
            std::slice::from_raw_parts(contents.add(binding.offset as usize), length).to_vec()
        };
        for (axis, scale) in encoder.viewports.aside.scale.into_iter().enumerate() {
            let at = fraction.offset + 4 * axis;
            let value: [u8; 4] = bytes[at..at + 4].try_into().expect("four bytes");
            let scaled = f32::from_ne_bytes(value) * scale;
            bytes[at..at + 4].copy_from_slice(&scaled.to_ne_bytes());
        }
        let Some((buffer, offset)) = encoder.command().upload(&bytes) else {
            continue;
        };
        encoder
            .dirty
            .insert(super::Table::Buffers, stage, fraction.index);
        encoder.buffers[stage][fraction.index] = super::BufferBinding {
            buffer,
            offset,
            end: offset + length as u64,
            range: length as u64,
            uploaded: true,
            object: std::ptr::null_mut(),
        };
        encoder.fraction_of[stage] = Some(binding);
    }
}

/// A draw at full size is about to read the program's own constants.
fn put_back(encoder: &mut Encoder) {
    let Some(fraction) = FRACTION.as_ref() else {
        return;
    };
    for stage in [VERTEX, FRAGMENT] {
        if let Some(own) = encoder.fraction_of[stage].take() {
            encoder
                .dirty
                .insert(super::Table::Buffers, stage, fraction.index);
            encoder.buffers[stage][fraction.index] = own;
            encoder.fraction_stale = true;
        }
    }
}

/// The program is about to change what is bound at `index`: what it bound
/// itself is put back, and copied again before the next draw.
pub(super) fn rebinding(encoder: &mut Encoder, stage: usize, index: u64) {
    if FRACTION
        .as_ref()
        .is_none_or(|fraction| fraction.index as u64 != index)
    {
        return;
    }
    if let Some(own) = encoder.fraction_of[stage].take() {
        encoder.buffers[stage][index as usize] = own;
    }
    encoder.fraction_stale = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_where_the_camera_is() {
        let source = parse("vertex:0:16").expect("valid");
        assert_eq!((source.stage, source.index, source.offset), (VERTEX, 0, 16));
        assert!(!source.columns);
        assert!(parse("fragment:2:0:columns").expect("valid").columns);
    }

    #[test]
    fn parses_where_the_drawn_share_is() {
        let fraction = parse_fraction("0:808").expect("valid");
        assert_eq!((fraction.index, fraction.offset), (0, 808));
        for wrong in ["808", "99:0", "0:4092", "vertex:0"] {
            assert!(parse_fraction(wrong).is_none(), "{wrong}");
        }
    }

    #[test]
    fn a_half_size_picture_has_the_scene_in_the_same_share_of_it() {
        for (width, height) in [(1920, 949), (960, 474)] {
            let aside = aside([0.0; 2], width, height);
            assert_eq!((aside.width, aside.height), (width as f32, height as f32));
            let drawn = framegen::drawn_size(width, height);
            assert_eq!(aside.scale[0] * width as f32, drawn.0 as f32);
        }
    }

    #[test]
    fn refuses_an_unknown_stage_or_layout() {
        assert!(parse("compute:0:0").is_none());
        assert!(parse("vertex:0:0:diagonal").is_none());
        assert!(parse("vertex:99:0").is_none());
    }
}
