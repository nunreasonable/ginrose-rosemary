//! Test build for nunreasonable/ginrose#14 (text missing on RADV): what
//! Roblox's glyph blit kernel reads, and what its atlas holds once it ran.

use super::*;
use crate::gpu::diag14::log15;
use crate::resource::{Buffer, Texture};
use std::sync::atomic::{AtomicU32, Ordering};

const KERNEL: &[u8] = b"blitTexture2D_R8";
const DISPATCHES: u32 = 12;

/// The bytes the last compute `-setBytes:` put at index 0: the kernel's
/// parameters.
pub(super) static PARAMS: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());

/// The ordinal of this dispatch of the blit kernel, for the first few.
pub(super) fn watched(state: &ComputePipeline) -> Option<u32> {
    if state.name.as_bytes() != KERNEL {
        return None;
    }
    static SEEN: AtomicU32 = AtomicU32::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed);
    (n < DISPATCHES).then_some(n)
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

/// Log the dispatch's parameters and input, and return the atlas region it
/// writes as x, y, width, height.
pub(super) fn before(
    encoder: &Encoder,
    state: &ComputePipeline,
    n: u32,
    groups: MtlSize,
    per_group: MtlSize,
    counts: [u32; 3],
) -> [u32; 4] {
    if n == 0 {
        log15(format!("resources {:?}", state.resources));
    }
    let params_binding = &encoder.buffers[COMPUTE][0];
    let params = if params_binding.uploaded {
        PARAMS.lock().unwrap_or_else(|e| e.into_inner()).clone()
    } else if !params_binding.object.is_null() {
        // SAFETY: only buffers of this crate's are bound.
        let buffer = unsafe { object::body_ref::<Buffer>(params_binding.object) };
        let start = params_binding.offset.min(buffer.inner.length) as usize;
        let end = (params_binding.offset + 48).min(buffer.inner.length) as usize;
        match buffer.inner.contents.is_null() {
            true => Vec::new(),
            // SAFETY: inside the buffer's mapping.
            false => unsafe {
                std::slice::from_raw_parts(buffer.inner.contents.add(start), end - start).to_vec()
            },
        }
    } else {
        Vec::new()
    };
    let p = words(&params);
    let get = |i: usize| p.get(i).copied().unwrap_or(0);
    let (offset, size, stride) = (
        [get(0), get(1), get(2)],
        [get(4), get(5), get(6)],
        [get(8), get(9)],
    );
    log15(format!(
        "dispatch {n} grid {}x{}x{} per-group {}x{}x{} groups {counts:?} params {} bytes uploaded {} \
         offset {offset:?} size {size:?} stride {stride:?} words {p:?}",
        groups.width,
        groups.height,
        groups.depth,
        per_group.width,
        per_group.height,
        per_group.depth,
        params.len(),
        params_binding.uploaded,
    ));
    let input = &encoder.buffers[COMPUTE][1];
    let alignment = encoder
        .command()
        .gpu
        .limits
        .min_storage_buffer_offset_alignment;
    let mut line = format!(
        "dispatch {n} input vk {:#x} offset {} end {} range {} uploaded {} object-null {} \
         offset-mod-alignment({alignment}) {}",
        vk::Handle::as_raw(input.buffer),
        input.offset,
        input.end,
        input.range,
        input.uploaded,
        input.object.is_null(),
        input.offset % alignment.max(1),
    );
    if !input.object.is_null() {
        // SAFETY: only buffers of this crate's are bound.
        let buffer = unsafe { object::body_ref::<Buffer>(input.object) };
        line += &format!(
            " length {} options {:#x} mapped {}",
            buffer.inner.length,
            buffer.options,
            !buffer.inner.contents.is_null()
        );
        if !buffer.inner.contents.is_null() {
            let (mut nonzero, mut outside, mut total) = (0u64, 0u64, 0u64);
            let mut head = Vec::new();
            for y in 0..u64::from(size[1]) {
                for x in 0..u64::from(size[0]) {
                    let at = input.offset + x + y * u64::from(stride[0]);
                    total += 1;
                    if at >= buffer.inner.length {
                        outside += 1;
                        continue;
                    }
                    // SAFETY: inside the buffer's mapping.
                    let byte = unsafe { *buffer.inner.contents.add(at as usize) };
                    nonzero += u64::from(byte != 0);
                    if head.len() < 24 {
                        head.push(byte);
                    }
                }
            }
            line += &format!(
                " region-bytes {total} nonzero {nonzero} outside {outside} first {head:02x?}"
            );
        }
    }
    log15(line);
    let texture = encoder.textures[COMPUTE][0];
    if texture.is_null() {
        log15(format!("dispatch {n} output: no texture bound"));
    } else {
        // SAFETY: only textures of this crate's are bound.
        let texture = unsafe { object::body_ref::<Texture>(texture) };
        let image = &texture.image;
        log15(format!(
            "dispatch {n} output image {:#x} view {:#x} {:?} {}x{} base level {} layer {} \
             usage {:?} metal-format {} metal-usage {:#x} view-of-other {} texel-view {}",
            vk::Handle::as_raw(image.image),
            vk::Handle::as_raw(image.view),
            image.format,
            image.width,
            image.height,
            image.base_level,
            image.base_layer,
            image.usage,
            texture.descriptor.pixel_format,
            texture.descriptor.usage,
            !texture.parent.is_null(),
            texture.texel_view != vk::BufferView::null(),
        ));
    }
    [offset[0], offset[1], size[0], size[1]]
}

/// Copy the atlas back once the dispatch ran; [`crate::capture`] logs what it
/// holds when the command buffer completes.
pub(super) fn after(encoder: &mut Encoder, n: u32, region: [u32; 4]) {
    let texture = encoder.textures[COMPUTE][0];
    if texture.is_null() {
        return;
    }
    // SAFETY: only textures of this crate's are bound.
    let image = &unsafe { object::body_ref::<Texture>(texture) }.image;
    if image.format != vk::Format::R8_UNORM || image.samples != vk::SampleCountFlags::TYPE_1 {
        return log15(format!(
            "dispatch {n} no read-back of a {:?} image",
            image.format
        ));
    }
    let command = encoder.command();
    let gpu = command.gpu;
    let Ok(buffer) = gpu.create_buffer(u64::from(image.width) * u64::from(image.height)) else {
        return log15(format!("dispatch {n} no read-back buffer"));
    };
    let written = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
    let copy = vk::BufferImageCopy::default()
        .buffer_row_length(image.width)
        .buffer_image_height(image.height)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: image.base_level,
            base_array_layer: image.base_layer,
            layer_count: 1,
        })
        .image_extent(vk::Extent3D {
            width: image.width,
            height: image.height,
            depth: 1,
        });
    // SAFETY: recording into this command buffer, outside a render pass; every
    // image this runtime makes stays in GENERAL.
    unsafe {
        gpu.device.cmd_pipeline_barrier(
            command.command_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[written],
            &[],
            &[],
        );
        gpu.device.cmd_copy_image_to_buffer(
            command.command_buffer,
            image.image,
            vk::ImageLayout::GENERAL,
            buffer.buffer,
            &[copy],
        );
        gpu.device.cmd_pipeline_barrier(
            command.command_buffer,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[],
        );
    }
    let [x, y, w, h] = region;
    command.captures.push(crate::capture::Capture {
        buffer,
        name: format!("diag15:{n}:{x}:{y}:{w}:{h}:{}", image.width),
    });
    encoder.writes_elsewhere = true;
}
