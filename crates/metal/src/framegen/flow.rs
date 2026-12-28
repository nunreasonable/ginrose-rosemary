//! AMD's optical flow: how each block of 8 pixels moved from the last picture
//! to this one, found from the two alone, coarse to fine. It also tells a cut
//! to another scene.
//!
//! The shaders are AMD's (`fsr/`); this is what its SDK does around them.

use ash::vk;
use std::sync::Arc;

use super::barrier;
use super::pass::{self, Bound, Pass};
use crate::gpu::{Fill, Gpu, GpuBuffer};
use crate::swapchain::BackingImageLease;

/// Pixels on each side of a block.
pub(super) const BLOCK: u32 = 8;

/// Halvings of the picture that are searched, with the picture itself.
const LEVELS: usize = 7;

/// Parts of the picture on each side that have a histogram of their own.
const PARTS: u32 = 3;

/// Constants of each level, one after the other.
const CONSTANTS: u64 = 256;

type Image = Arc<BackingImageLease>;

/// The flow between pictures of one size.
pub(super) struct Flow {
    gpu: &'static Gpu,
    size: (u32, u32),
    luma: Pass,
    luma_pyramid: Pass,
    histogram: Pass,
    scene_change: Pass,
    search: Pass,
    filter: Pass,
    scale: Pass,
    constants: Option<GpuBuffer>,
    /// Brightness of the last two pictures, which change places, by level.
    lumas: [Vec<Image>; 2],
    /// What the search of each level finds, and that without strays.
    found: Vec<Image>,
    filtered: Vec<Image>,
    histograms: [Image; 2],
    /// How much the histograms differ, then whether that is a cut.
    difference: Image,
    cut: Image,
    /// Pictures since the last reset.
    pictures: u32,
    swapped: bool,
}

// SAFETY: the buffer is only named in recordings, by whoever holds this.
unsafe impl Send for Flow {}

/// The size of a level's flow, in blocks.
fn blocks((width, height): (u32, u32), level: usize) -> (u32, u32) {
    let edge = BLOCK << level;
    (width.div_ceil(edge), height.div_ceil(edge))
}

/// The size of a level's picture.
fn pixels((width, height): (u32, u32), level: usize) -> (u32, u32) {
    ((width >> level).max(1), (height >> level).max(1))
}

impl Flow {
    /// One recording may wait for the GPU at once.
    pub(super) fn new(gpu: &'static Gpu, size: (u32, u32)) -> Result<Self, String> {
        let read = vk::DescriptorType::SAMPLED_IMAGE;
        let write = vk::DescriptorType::STORAGE_IMAGE;
        let constants = vk::DescriptorType::UNIFORM_BUFFER;
        let make = |name: &str, code: &[u8], types: &[vk::DescriptorType], times: usize| {
            let bindings: Vec<_> = (0..).zip(types.iter().copied()).collect();
            Pass::new(gpu, code, name, &bindings, 0, times)
        };
        let each = |format, size: &dyn Fn(usize) -> (u32, u32)| {
            (0..LEVELS)
                .map(|level| pass::keep(gpu, format, size(level), 1))
                .collect::<Result<Vec<_>, _>>()
        };
        let lumas = || each(vk::Format::R8_UINT, &|level| pixels(size, level));
        let flows = || each(vk::Format::R16G16_SINT, &|level| blocks(size, level));
        let row = |format, width| pass::keep(gpu, format, (width, 1), 1);
        let bins = 256 * PARTS * PARTS;
        Ok(Self {
            gpu,
            size,
            luma: make(
                "rosemary_flow_luma",
                include_bytes!("fsr/flow_luma.spv"),
                &[read, write, constants],
                1,
            )?,
            luma_pyramid: make(
                "rosemary_flow_luma_pyramid",
                include_bytes!("fsr/flow_luma_pyramid.spv"),
                &[write; LEVELS],
                1,
            )?,
            histogram: make(
                "rosemary_flow_histogram",
                include_bytes!("fsr/flow_histogram.spv"),
                &[read, write, constants],
                1,
            )?,
            scene_change: make(
                "rosemary_flow_scene_change",
                include_bytes!("fsr/flow_scene_change.spv"),
                &[write; 4],
                1,
            )?,
            search: make(
                "rosemary_flow_search",
                include_bytes!("fsr/flow_search.spv"),
                &[read, read, write, write, constants],
                LEVELS,
            )?,
            filter: make(
                "rosemary_flow_filter",
                include_bytes!("fsr/flow_filter.spv"),
                &[read, write],
                LEVELS,
            )?,
            scale: make(
                "rosemary_flow_scale",
                include_bytes!("fsr/flow_scale.spv"),
                &[read, read, read, write, write, constants],
                LEVELS - 1,
            )?,
            lumas: [lumas()?, lumas()?],
            found: flows()?,
            filtered: flows()?,
            histograms: [
                row(vk::Format::R32_UINT, bins)?,
                row(vk::Format::R32_SFLOAT, bins)?,
            ],
            difference: row(vk::Format::R32_UINT, 3)?,
            cut: row(vk::Format::R32_UINT, 3)?,
            pictures: 0,
            swapped: false,
            constants: Some(
                gpu.create_private_buffer(CONSTANTS * LEVELS as u64, Fill::Overwritten)?,
            ),
        })
    }

    /// Where each block was in the last picture, in whole pixels.
    pub(super) fn vectors(&self) -> vk::ImageView {
        self.filtered[0].image.view
    }

    /// Whether this picture is of another scene than the last.
    pub(super) fn cut(&self) -> vk::ImageView {
        self.cut.image.view
    }

    /// Find how `color`, in `GENERAL`, moved since the last one recorded.
    ///
    /// # Safety
    ///
    /// Recording into `command_buffer`, outside any pass, with no earlier
    /// recording of this pending; `color` stays live until it completes, and
    /// all work before that wrote it was waited for.
    pub(super) unsafe fn record(
        &mut self,
        command_buffer: vk::CommandBuffer,
        color: vk::ImageView,
        reset: bool,
    ) {
        self.pictures = if reset { 0 } else { self.pictures + 1 };
        self.swapped = !self.swapped;
        let device = &self.gpu.device;
        let constants = self.constants.as_ref().expect("until dropped").buffer;
        // SAFETY: as the caller promises; the constants fit the buffer.
        unsafe {
            for level in 0..LEVELS {
                let bytes = self.constants(level);
                device.cmd_update_buffer(
                    command_buffer,
                    constants,
                    CONSTANTS * level as u64,
                    &bytes,
                );
            }
            if reset {
                let images = self.lumas.iter().flatten();
                let images = images.chain(&self.found).chain(&self.filtered);
                let images = images.chain(&self.histograms);
                for image in images.chain([&self.difference, &self.cut]) {
                    pass::clear(device, command_buffer, &image.image, [0.0; 4]);
                }
            }
        }
        let run = |pass: &Pass, bound: &[Bound], groups: [u32; 3]| {
            // SAFETY: as the caller promises; everything kept is in GENERAL.
            unsafe {
                barrier(device, command_buffer, &[]);
                pass.record(command_buffer, bound, &[], groups);
            }
        };
        let general = vk::ImageLayout::GENERAL;
        let image = |image: &Image| Bound::Image(image.image.view, general);
        let constants =
            |level: usize| Bound::Uniform(constants, CONSTANTS * level as u64, CONSTANTS);
        let [now, last] = [self.swapped, !self.swapped].map(|at| &self.lumas[usize::from(at)]);
        let (width, height) = self.size;

        run(
            &self.luma,
            &[Bound::Image(color, general), image(&now[0]), constants(0)],
            [width.div_ceil(32), height.div_ceil(32), 1],
        );
        run(
            &self.luma_pyramid,
            &now.iter().map(image).collect::<Vec<_>>(),
            [width.div_ceil(64), height.div_ceil(64), 1],
        );
        run(
            &self.histogram,
            &[image(&now[0]), image(&self.histograms[0]), constants(0)],
            [(width / 4 / PARTS).div_ceil(32), 16, PARTS * PARTS],
        );
        run(
            &self.scene_change,
            &[
                image(&self.histograms[0]),
                image(&self.histograms[1]),
                image(&self.difference),
                image(&self.cut),
            ],
            [PARTS * PARTS, 3, 1],
        );
        for level in (0..LEVELS).rev() {
            let (across, down) = pixels(self.size, level);
            run(
                &self.search,
                &[
                    image(&now[level]),
                    image(&last[level]),
                    image(&self.found[level]),
                    image(&self.cut),
                    constants(level),
                ],
                [across.div_ceil(16), down.div_ceil(16), 1],
            );
            let (across, down) = blocks(self.size, level);
            run(
                &self.filter,
                &[image(&self.found[level]), image(&self.filtered[level])],
                [across.div_ceil(16), down.div_ceil(4), 1],
            );
            if level > 0 {
                // Where the next level begins its search.
                let (across, down) = blocks(self.size, level - 1);
                run(
                    &self.scale,
                    &[
                        image(&now[level]),
                        image(&last[level]),
                        image(&self.filtered[level]),
                        image(&self.found[level - 1]),
                        image(&self.cut),
                        constants(level),
                    ],
                    [across.div_ceil(4), down.div_ceil(4), 1],
                );
            }
        }
    }

    /// `cbOF_t` of the shaders.
    fn constants(&self, level: usize) -> Vec<u8> {
        // Colors from 0 to 1 have no use for the last three.
        let (transfer, darkest, brightest) = (0, 0, 0);
        [
            self.size.0,
            self.size.1,
            level as u32,
            LEVELS as u32,
            self.pictures,
            transfer,
            darkest,
            brightest,
        ]
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect()
    }
}

impl Drop for Flow {
    /// No work using this is pending.
    fn drop(&mut self) {
        if let Some(constants) = self.constants.take() {
            self.gpu.destroy_buffer(constants);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_halve_and_keep_the_edges() {
        let size = (3440, 1309);
        assert_eq!(blocks(size, 0), (430, 164));
        assert_eq!(blocks(size, 6), (7, 3));
        assert_eq!(pixels(size, 6), (53, 20));
        assert_eq!(pixels((40, 20), 6), (1, 1));
    }
}
