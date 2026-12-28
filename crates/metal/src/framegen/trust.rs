//! What DLSS may take from the frames before, when only the camera's motion
//! is known. A program does not say how its bodies move: one that follows
//! the camera, or walks by itself, would be blended with what was behind it.
//!
//! `trust.comp` picks each pixel's motion by which of the camera's and none
//! at all explains it, and marks those neither does; `settle.comp` shows
//! them as drawn, without history.

use ash::vk;

use super::pass::{Bound, Pass};
use crate::gpu::Gpu;

/// The settled picture's format, which any color format is blitted from.
pub(super) const SETTLED: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
pub(super) const DISTRUST: vk::Format = vk::Format::R32_SFLOAT;

/// The workgroups' edge.
const GROUP: u32 = 8;

/// Both shaders' push constants, in bytes.
const PUSH: usize = 6 * size_of::<f32>();

/// The error, as a share of a pixel's surrounding detail, from which its
/// history is distrusted, and wholly so.
const DISTRUSTED: [f32; 2] = [0.15, 0.5];

/// `textures` read with a sampler at the first bindings, then `images`
/// written.
fn bindings(textures: u32, images: u32) -> Vec<(u32, vk::DescriptorType)> {
    let kind = |at| match at < textures {
        true => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        false => vk::DescriptorType::STORAGE_IMAGE,
    };
    (0..textures + images).map(|at| (at, kind(at))).collect()
}

/// `pass` over a picture of `size`, with `views` of images in `GENERAL`.
///
/// # Safety
///
/// As [`Pass::record`].
unsafe fn record(
    pass: &Pass,
    command_buffer: vk::CommandBuffer,
    views: &[vk::ImageView],
    push: [f32; 6],
    (width, height): (u32, u32),
) {
    let bound: Vec<_> = views
        .iter()
        .map(|&view| Bound::Image(view, vk::ImageLayout::GENERAL))
        .collect();
    let push = push.map(f32::to_ne_bytes);
    let groups = [width.div_ceil(GROUP), height.div_ceil(GROUP), 1];
    // SAFETY: as the caller promises.
    unsafe { pass.record(command_buffer, &bound, push.as_flattened(), groups) };
}

pub(super) struct Trust {
    judge: Pass,
    settle: Pass,
}

impl Trust {
    /// `pending` frames may wait for the GPU at once.
    pub(super) fn new(gpu: &'static Gpu, pending: usize) -> Result<Self, String> {
        let trust = include_bytes!("trust.spv");
        let settle = include_bytes!("settle.spv");
        Ok(Self {
            judge: Pass::new(
                gpu,
                trust,
                "rosemary_dlss_trust",
                &bindings(3, 2),
                PUSH,
                pending,
            )?,
            settle: Pass::new(
                gpu,
                settle,
                "rosemary_dlss_settle",
                &bindings(3, 1),
                PUSH,
                pending,
            )?,
        })
    }

    /// Pick each pixel's motion into `motion`, and how far to distrust its
    /// history into `distrust`. `shift` is how much further aside the last
    /// frame was drawn than this one.
    ///
    /// # Safety
    ///
    /// As [`Pass::record`].
    pub(super) unsafe fn judge(
        &self,
        command_buffer: vk::CommandBuffer,
        [color, previous, camera, motion, distrust]: [vk::ImageView; 5],
        shift: [f32; 2],
        size: (u32, u32),
    ) {
        let views = [color, previous, camera, motion, distrust];
        let push = [
            size.0 as f32,
            size.1 as f32,
            shift[0],
            shift[1],
            DISTRUSTED[0],
            DISTRUSTED[1],
        ];
        // SAFETY: as the caller promises.
        unsafe { record(&self.judge, command_buffer, &views, push, size) };
    }

    /// Put DLSS's picture, of `whole` size, together with `color`, drawn
    /// `aside` at `size`, where its history is distrusted.
    ///
    /// # Safety
    ///
    /// As [`Pass::record`].
    pub(super) unsafe fn settle(
        &self,
        command_buffer: vk::CommandBuffer,
        [made, color, distrust, settled]: [vk::ImageView; 4],
        aside: [f32; 2],
        size: (u32, u32),
        whole: (u32, u32),
    ) {
        let views = [made, color, distrust, settled];
        let push = [
            size.0 as f32,
            size.1 as f32,
            whole.0 as f32,
            whole.1 as f32,
            aside[0],
            aside[1],
        ];
        // SAFETY: as the caller promises.
        unsafe { record(&self.settle, command_buffer, &views, push, whole) };
    }
}

#[cfg(test)]
mod tests {
    /// The shaders are built by hand: a source edited without its binary
    /// would go unnoticed otherwise, so both are at least well formed.
    #[test]
    fn the_shaders_are_spirv() {
        for code in [
            &include_bytes!("trust.spv")[..],
            &include_bytes!("settle.spv")[..],
        ] {
            assert!(ash::util::read_spv(&mut std::io::Cursor::new(code)).is_ok());
        }
    }
}
