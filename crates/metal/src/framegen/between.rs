//! AMD FSR 3.1's frame generation: the picture half way between the last one
//! shown and this one, from the two, the camera's motion and depth, and the
//! optical flow (`flow`) of what moves by itself. It runs on any device,
//! unlike DLSS, and needs nothing from outside this library.
//!
//! The shaders are AMD's (`fsr/`), after one of our own (`way.comp`) that
//! picks each pixel's motion, since a program tells us only the camera's.
//! This is what AMD's SDK does around them, for the one way they are used:
//! colors from 0 to 1, depth that falls with distance, and everything at the
//! size shown.

use ash::vk;
use std::sync::Arc;

use super::flow::{self, Flow};
use super::pass::{self, Bound, Levels, Pass};
use super::{barrier, fsr, smaller};
use crate::gpu::{Fill, Gpu, GpuBuffer, GpuImage};
use crate::swapchain::BackingImageLease;

/// Levels of the pyramid that the shaders name.
const LEVELS: u32 = 12;

/// The passes share one buffer of constants: the frame's, then the pyramid's.
const PYRAMID_CONSTANTS: u64 = 256;
const CONSTANTS_LENGTH: u64 = 2 * PYRAMID_CONSTANTS;

/// Two counts: what the pyramid's workgroups share, and the frames since the
/// last cut.
const COUNTERS_LENGTH: u64 = 8;

/// The images kept here.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kept {
    /// To where each pixel was in the last frame, in pixels, and its depth.
    Motion,
    Depth,
    DilatedMotion,
    DilatedDepth,
    /// This frame's depth, moved to where it was in the last, and half way.
    LastDepth,
    MiddleDepth,
    /// Motion half way, by the camera and by the flow.
    MotionX,
    MotionY,
    FlowX,
    FlowY,
    /// What only one of the two frames shows.
    Uncovered,
    /// First the motion, then the picture made, to fill holes from.
    Pyramid,
    /// The picture made, in a format that any device lets shaders write.
    Made,
    /// One pixel of zeros, for a distortion there is none of.
    Nothing,
    /// The last frame's picture, in the format it came in.
    Last,
}

const KEPT: [(Kept, vk::Format); 14] = {
    use Kept::*;
    [
        (Motion, vk::Format::R32G32_SFLOAT),
        (Depth, vk::Format::R32_SFLOAT),
        (DilatedMotion, vk::Format::R16G16_SFLOAT),
        (DilatedDepth, vk::Format::R32_SFLOAT),
        (LastDepth, vk::Format::R32_UINT),
        (MiddleDepth, vk::Format::R32_UINT),
        (MotionX, vk::Format::R32_UINT),
        (MotionY, vk::Format::R32_UINT),
        (FlowX, vk::Format::R32_UINT),
        (FlowY, vk::Format::R32_UINT),
        (Uncovered, vk::Format::R8G8_UNORM),
        (Pyramid, vk::Format::R16G16B16A16_SFLOAT),
        (Made, vk::Format::R16G16B16A16_SFLOAT),
        (Nothing, vk::Format::R8G8_UNORM),
    ]
};

/// Images that begin each frame as zeros.
const CLEARED: [Kept; 7] = {
    use Kept::*;
    [
        LastDepth,
        MiddleDepth,
        MotionX,
        MotionY,
        FlowX,
        FlowY,
        Uncovered,
    ]
};

/// What a frame brings.
#[derive(Clone, Copy)]
pub(super) struct Inputs<'a> {
    /// As it is shown, in `GENERAL`.
    pub color: &'a GpuImage,
    /// In `SHADER_READ_ONLY_OPTIMAL`.
    pub depth: vk::ImageView,
    /// To where the camera had each pixel in the last frame, in pixels; in
    /// `GENERAL`.
    pub camera: vk::ImageView,
    /// In `GENERAL`, of the size of `color`, in any format.
    pub output: &'a GpuImage,
}

/// How a frame was drawn.
#[derive(Clone, Copy)]
pub(super) struct Shot {
    pub near: f32,
    pub far: f32,
    /// Vertical, in radians.
    pub fov: f32,
    pub aspect: f32,
    /// There is nothing to go on from, and so nothing is made.
    pub reset: bool,
}

/// What a shader's binding is.
#[derive(Clone, Copy)]
enum What {
    Color,
    Depth,
    Camera,
    Flow,
    Cut,
    Read(Kept),
    Write(Kept),
    /// One level of the pyramid, written.
    Level(usize),
    Counters,
    Constants,
    PyramidConstants,
    Sampler,
}

impl What {
    fn ty(self) -> vk::DescriptorType {
        match self {
            What::Write(_) | What::Level(_) => vk::DescriptorType::STORAGE_IMAGE,
            What::Counters => vk::DescriptorType::STORAGE_BUFFER,
            What::Constants | What::PyramidConstants => vk::DescriptorType::UNIFORM_BUFFER,
            What::Sampler => vk::DescriptorType::SAMPLER,
            _ => vk::DescriptorType::SAMPLED_IMAGE,
        }
    }
}

struct Shader {
    name: &'static str,
    code: &'static [u8],
    /// Pixels on each side that a workgroup goes over.
    edge: u32,
    bindings: &'static [(u32, What)],
}

/// In the order they run in.
const SHADERS: [Shader; 11] = {
    use What::*;
    [
        Shader {
            name: "rosemary_between_way",
            code: include_bytes!("way.spv"),
            edge: 8,
            bindings: &[
                (0, Color),
                (1, Read(Kept::Last)),
                (2, Camera),
                (3, Flow),
                (4, Depth),
                (5, Write(Kept::Motion)),
                (6, Write(Kept::Depth)),
                (1000, Sampler),
            ],
        },
        Shader {
            name: "rosemary_between_dilate",
            code: include_bytes!("fsr/between_dilate.spv"),
            edge: 8,
            bindings: &[
                (0, Read(Kept::Motion)),
                (1, Read(Kept::Depth)),
                (2, Write(Kept::LastDepth)),
                (3, Write(Kept::DilatedMotion)),
                (4, Write(Kept::DilatedDepth)),
                (5, Constants),
            ],
        },
        Shader {
            name: "rosemary_between_setup",
            code: include_bytes!("fsr/between_setup.spv"),
            // One workgroup does the counters. The rest of the picture is
            // `CLEARED`, which is much faster than all of them at it.
            edge: u32::MAX,
            bindings: &[
                (0, Cut),
                (1, Write(Kept::MotionX)),
                (2, Write(Kept::MotionY)),
                (3, Write(Kept::FlowX)),
                (4, Write(Kept::FlowY)),
                (5, Write(Kept::Uncovered)),
                (6, Counters),
                (7, Constants),
            ],
        },
        Shader {
            name: "rosemary_between_depth",
            code: include_bytes!("fsr/between_depth.spv"),
            edge: 8,
            bindings: &[
                (0, Read(Kept::DilatedMotion)),
                (1, Read(Kept::DilatedDepth)),
                (3, Read(Kept::Nothing)),
                (4, Write(Kept::MiddleDepth)),
                (5, Constants),
                (1000, Sampler),
            ],
        },
        Shader {
            name: "rosemary_between_motion",
            code: include_bytes!("fsr/between_motion.spv"),
            edge: 8,
            bindings: &[
                (0, Read(Kept::DilatedMotion)),
                (1, Read(Kept::DilatedDepth)),
                (2, Read(Kept::Last)),
                (3, Color),
                (4, Read(Kept::Nothing)),
                (5, Write(Kept::MotionX)),
                (6, Write(Kept::MotionY)),
                (7, Constants),
                (1000, Sampler),
            ],
        },
        Shader {
            name: "rosemary_between_motion_pyramid",
            code: include_bytes!("fsr/between_motion_pyramid.spv"),
            edge: 64,
            bindings: &[
                (0, Read(Kept::MotionX)),
                (1, Read(Kept::MotionY)),
                (2, Counters),
                (3, Level(0)),
                (4, Level(1)),
                (5, Level(2)),
                (6, Level(3)),
                (7, Level(4)),
                (8, Level(5)),
                (9, Level(6)),
                (10, Level(7)),
                (11, Level(8)),
                (12, Level(9)),
                (13, Level(10)),
                (14, Level(11)),
                (16, Constants),
                (17, PyramidConstants),
            ],
        },
        Shader {
            name: "rosemary_between_flow",
            code: include_bytes!("fsr/between_flow.spv"),
            // Eight blocks of the flow.
            edge: 8 * flow::BLOCK,
            bindings: &[
                (0, Flow),
                (3, Read(Kept::Last)),
                (4, Color),
                (6, Write(Kept::FlowX)),
                (7, Write(Kept::FlowY)),
                (8, Constants),
                (1000, Sampler),
            ],
        },
        Shader {
            name: "rosemary_between_uncovered",
            code: include_bytes!("fsr/between_uncovered.spv"),
            edge: 8,
            bindings: &[
                (0, Read(Kept::MotionX)),
                (1, Read(Kept::MotionY)),
                (2, Read(Kept::LastDepth)),
                (3, Read(Kept::DilatedDepth)),
                (4, Read(Kept::MiddleDepth)),
                (5, Read(Kept::Pyramid)),
                (6, Read(Kept::Nothing)),
                (7, Write(Kept::Uncovered)),
                (8, Constants),
                (1000, Sampler),
            ],
        },
        Shader {
            name: "rosemary_between_blend",
            code: include_bytes!("fsr/between_blend.spv"),
            edge: 8,
            bindings: &[
                (0, Read(Kept::MotionX)),
                (1, Read(Kept::MotionY)),
                (2, Read(Kept::FlowX)),
                (3, Read(Kept::FlowY)),
                (4, Read(Kept::Last)),
                (5, Color),
                (6, Read(Kept::Uncovered)),
                (7, Read(Kept::Pyramid)),
                (8, Counters),
                (9, Write(Kept::Made)),
                (10, Constants),
                (1000, Sampler),
            ],
        },
        Shader {
            name: "rosemary_between_color_pyramid",
            code: include_bytes!("fsr/between_color_pyramid.spv"),
            edge: 64,
            bindings: &[
                (0, Read(Kept::Made)),
                (1, Counters),
                (2, Level(0)),
                (3, Level(1)),
                (4, Level(2)),
                (5, Level(3)),
                (6, Level(4)),
                (7, Level(5)),
                (8, Level(6)),
                (9, Level(7)),
                (10, Level(8)),
                (11, Level(9)),
                (12, Level(10)),
                (13, Level(11)),
                (15, Constants),
                (16, PyramidConstants),
            ],
        },
        Shader {
            name: "rosemary_between_paint",
            code: include_bytes!("fsr/between_paint.spv"),
            edge: 8,
            bindings: &[
                (0, Cut),
                (1, Read(Kept::Pyramid)),
                (2, Color),
                (3, Color),
                (7, Write(Kept::Made)),
                (8, Constants),
            ],
        },
    ]
};

/// What makes the pictures between those of one size and format.
pub(super) struct Between {
    gpu: &'static Gpu,
    size: (u32, u32),
    flow: Flow,
    passes: Vec<Pass>,
    images: Vec<Arc<BackingImageLease>>,
    /// Views of each level of the pyramid.
    levels: Levels,
    constants: Option<GpuBuffer>,
    counters: Option<GpuBuffer>,
}

// SAFETY: the buffers are only named in recordings, by whoever holds this.
unsafe impl Send for Between {}

impl Between {
    /// One recording may wait for the GPU at once.
    pub(super) fn new(
        gpu: &'static Gpu,
        size: (u32, u32),
        format: vk::Format,
    ) -> Result<Self, String> {
        fsr::check(gpu)?;
        let (width, height) = size;
        let halves = ((width / 2).max(1), (height / 2).max(1));
        let levels = (halves.0.max(halves.1).ilog2() + 1).min(LEVELS);
        let mut images = KEPT
            .iter()
            .map(|&(kept, format)| match kept {
                Kept::Pyramid => pass::keep(gpu, format, halves, levels),
                Kept::Nothing => pass::keep(gpu, format, (1, 1), 1),
                _ => pass::keep(gpu, format, size, 1),
            })
            .collect::<Result<Vec<_>, _>>()?;
        images.push(pass::keep(gpu, format, size, 1)?);
        let passes = SHADERS
            .iter()
            .map(|shader| {
                let bindings: Vec<_> = shader
                    .bindings
                    .iter()
                    .map(|&(binding, what)| (binding, what.ty()))
                    .collect();
                Pass::new(gpu, shader.code, shader.name, &bindings, 0, 1)
            })
            .collect::<Result<_, _>>()?;
        let mut made = Self {
            gpu,
            size,
            flow: Flow::new(gpu, size)?,
            passes,
            levels: Levels::new(gpu, &images[Kept::Pyramid as usize].image, levels)?,
            images,
            constants: None,
            counters: None,
        };
        made.constants = Some(gpu.create_private_buffer(CONSTANTS_LENGTH, Fill::Overwritten)?);
        made.counters = Some(gpu.create_private_buffer(COUNTERS_LENGTH, Fill::Overwritten)?);
        Ok(made)
    }

    /// Make `inputs.output` from this frame and the last one recorded, unless
    /// `shot.reset` says that there is none.
    ///
    /// # Safety
    ///
    /// Recording into `command_buffer`, outside any pass, with no earlier
    /// recording of this pending; `inputs`, of the size and format this was
    /// made for, stays live until it completes, and all work before that
    /// wrote it was waited for.
    pub(super) unsafe fn record(
        &mut self,
        command_buffer: vk::CommandBuffer,
        inputs: &Inputs,
        shot: &Shot,
    ) {
        let device = &self.gpu.device;
        let constants = self.constants.as_ref().expect("until dropped").buffer;
        let counters = self.counters.as_ref().expect("until dropped").buffer;
        // SAFETY: as the caller promises; the constants fit the buffer.
        unsafe {
            barrier(device, command_buffer, &[]);
            self.flow
                .record(command_buffer, inputs.color.view, shot.reset);
            let clear = |kept: Kept| {
                let image = &self.images[kept as usize].image;
                // SAFETY: as the caller promises.
                pass::clear(device, command_buffer, image, [0.0; 4]);
            };
            if shot.reset {
                device.cmd_fill_buffer(command_buffer, counters, 0, vk::WHOLE_SIZE, 0);
                clear(Kept::Nothing);
            } else {
                let bytes = self.constants(shot);
                device.cmd_update_buffer(command_buffer, constants, 0, &bytes);
                let bytes = self.pyramid_constants();
                device.cmd_update_buffer(command_buffer, constants, PYRAMID_CONSTANTS, &bytes);
                // Zero is the farthest depth, and no motion.
                for kept in CLEARED {
                    clear(kept);
                }
                for (pass, shader) in self.passes.iter().zip(&SHADERS) {
                    let bound: Vec<_> = shader
                        .bindings
                        .iter()
                        .map(|&(_, what)| self.bound(what, inputs, constants, counters))
                        .collect();
                    barrier(device, command_buffer, &[]);
                    pass.record(command_buffer, &bound, &[], self.groups(shader.edge));
                }
            }
            barrier(device, command_buffer, &[]);
            let whole = |image: &'_ GpuImage| (image.width, image.height);
            let (color, output) = (inputs.color, inputs.output);
            let last = &self.images[Kept::Last as usize].image;
            smaller::copy_corner(device, command_buffer, color, last, whole(color));
            if !shot.reset {
                let made = &self.images[Kept::Made as usize].image;
                let (from, to) = ((made, whole(made)), (output, whole(output)));
                smaller::blit(device, command_buffer, from, to, vk::Filter::NEAREST);
            }
            barrier(device, command_buffer, &[]);
        }
    }

    fn groups(&self, edge: u32) -> [u32; 3] {
        [self.size.0.div_ceil(edge), self.size.1.div_ceil(edge), 1]
    }

    fn bound(
        &self,
        what: What,
        inputs: &Inputs,
        constants: vk::Buffer,
        counters: vk::Buffer,
    ) -> Bound {
        let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let general = vk::ImageLayout::GENERAL;
        match what {
            What::Color => Bound::Image(inputs.color.view, general),
            What::Depth => Bound::Image(inputs.depth, read),
            What::Camera => Bound::Image(inputs.camera, general),
            What::Flow => Bound::Image(self.flow.vectors(), general),
            What::Cut => Bound::Image(self.flow.cut(), general),
            What::Read(kept) | What::Write(kept) => {
                Bound::Image(self.images[kept as usize].image.view, general)
            }
            What::Level(level) => {
                // The shaders write no level past the last, but name it.
                let last = self.levels.views.len() - 1;
                Bound::Image(self.levels.views[level.min(last)], general)
            }
            What::Counters => Bound::Storage(counters),
            What::Constants => Bound::Uniform(constants, 0, PYRAMID_CONSTANTS),
            What::PyramidConstants => {
                Bound::Uniform(constants, PYRAMID_CONSTANTS, PYRAMID_CONSTANTS)
            }
            What::Sampler => Bound::Sampler,
        }
    }

    /// `cbFI_t` of the shaders, in rows of 16 bytes.
    fn constants(&self, shot: &Shot) -> Vec<u8> {
        let size = [self.size.0, self.size.1];
        let each = size.map(|side| (1.0 / side as f32).to_bits());
        let [near, far] = [shot.near, shot.far].map(f32::to_bits);
        let to_view = fsr::depth_to_view(shot.near, shot.far, shot.fov, shot.aspect);
        let across = to_view[2].to_bits();
        [
            // Drawn and shown at one size.
            [size[0], size[1], size[0], size[1]],
            [each[0], each[1], near, far],
            // Then a mode that is not used, and that nothing is reset.
            [size[0], size[1], 0, 0],
            to_view.map(f32::to_bits),
            // Seconds, which are not used; no picture without the interface;
            // the size of the distortion.
            [0, 0, 1, 1],
            // The flow is in pixels.
            [each[0], each[1], flow::BLOCK, 0],
            [size[0], size[1], 0, 0],
            // The part of the picture to go over: all of it.
            [0, 0, size[0], size[1]],
            // Of debugging and of HDR.
            [0; 4],
            [0, 0, across, 0],
            // Not drawn aside, and motion in pixels.
            [0, 0, each[0], each[1]],
        ]
        .as_flattened()
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect()
    }

    /// `cbInpaintingPyramid_t` of the shaders.
    fn pyramid_constants(&self) -> Vec<u8> {
        let [across, down, _] = self.groups(64);
        let levels = self.levels.views.len() as u32;
        [levels, across * down, 0, 0]
            .iter()
            .flat_map(|v| v.to_ne_bytes())
            .collect()
    }
}

impl Drop for Between {
    /// No work using this is pending.
    fn drop(&mut self) {
        for buffer in [self.constants.take(), self.counters.take()] {
            buffer
                .into_iter()
                .for_each(|buffer| self.gpu.destroy_buffer(buffer));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_binding_of_the_shaders_is_given() {
        for shader in SHADERS {
            let given: Vec<_> = shader.bindings.iter().map(|&(at, _)| at).collect();
            assert_eq!(pass::tests::declared(shader.code), given, "{}", shader.name);
        }
    }

    #[test]
    fn images_are_found_by_their_place() {
        for (at, (kept, _)) in KEPT.iter().enumerate() {
            assert_eq!(*kept as usize, at, "{kept:?}");
        }
        assert_eq!(Kept::Last as usize, KEPT.len());
    }
}
