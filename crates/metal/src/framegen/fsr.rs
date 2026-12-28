//! AMD FSR 3.1's upscaler: a scene drawn smaller, or at the size it is
//! shown, made whole from this frame and the ones before. It runs on any
//! device, unlike DLSS, and needs nothing from outside this library.
//!
//! The shaders are AMD's (`fsr/`); this is what its SDK does around them, for
//! the one way they are used here: colors from 0 to 1, depth that falls with
//! distance, motion at the size drawn, and no sharpening.

use ash::vk;
use std::sync::Arc;

use super::barrier;
use super::pass::{self, Bound, Levels, Pass};
use crate::gpu::{Fill, Gpu, GpuBuffer, GpuImage};
use crate::swapchain::BackingImageLease;

/// The format of the picture made, which the shader does not name.
pub(super) const OUTPUT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

/// Levels of the pyramid that are kept.
const LEVELS: usize = 6;

/// The passes share one buffer of constants: the frame's, then the pyramid's.
const PYRAMID_CONSTANTS: u64 = 256;
const CONSTANTS_LENGTH: u64 = 2 * PYRAMID_CONSTANTS;

/// How large an image is.
#[derive(Clone, Copy)]
enum Size {
    Drawn,
    /// Half of each side drawn.
    Half,
    Shown,
    One,
}

impl Size {
    fn of(self, drawn: (u32, u32), shown: (u32, u32)) -> (u32, u32) {
        match self {
            Size::Drawn => drawn,
            Size::Half => ((drawn.0 / 2).max(1), (drawn.1 / 2).max(1)),
            Size::Shown => shown,
            Size::One => (1, 1),
        }
    }
}

/// The images kept here. Those with a `Last` are two, which change places
/// each frame.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kept {
    DilatedMotion,
    DilatedDepth,
    /// This frame's depth, moved to where it was in the last.
    MovedDepth,
    /// First the farthest depth around each pixel, then how much its
    /// brightness flickers.
    Scratch,
    FarthestHalf,
    ShadingChange,
    NewLocks,
    Reactivity,
    Pyramid,
    Counter,
    FrameInfo,
    /// One pixel of zeros, for what a program does not tell.
    Nothing,
    Accumulation,
    LastAccumulation,
    Luma,
    LastLuma,
    LumaHistory,
    LastLumaHistory,
    Picture,
    LastPicture,
}

const KEPT: [(Kept, vk::Format, Size); 20] = {
    use Kept::*;
    use Size::*;
    [
        (DilatedMotion, vk::Format::R16G16_SFLOAT, Drawn),
        (DilatedDepth, vk::Format::R32_SFLOAT, Drawn),
        (MovedDepth, vk::Format::R32_UINT, Drawn),
        (Scratch, vk::Format::R16_SFLOAT, Drawn),
        (FarthestHalf, vk::Format::R16_SFLOAT, Half),
        (ShadingChange, vk::Format::R8_UNORM, Half),
        (NewLocks, vk::Format::R8_UNORM, Shown),
        (Reactivity, vk::Format::R8G8B8A8_UNORM, Drawn),
        (Pyramid, vk::Format::R16G16_SFLOAT, Half),
        (Counter, vk::Format::R32_UINT, One),
        (FrameInfo, vk::Format::R32G32B32A32_SFLOAT, One),
        (Nothing, vk::Format::R8_UNORM, One),
        (Accumulation, vk::Format::R8_UNORM, Drawn),
        (LastAccumulation, vk::Format::R8_UNORM, Drawn),
        (Luma, vk::Format::R16_SFLOAT, Drawn),
        (LastLuma, vk::Format::R16_SFLOAT, Drawn),
        (LumaHistory, vk::Format::R16G16B16A16_SFLOAT, Drawn),
        (LastLumaHistory, vk::Format::R16G16B16A16_SFLOAT, Drawn),
        (Picture, vk::Format::R16G16B16A16_SFLOAT, Shown),
        (LastPicture, vk::Format::R16G16B16A16_SFLOAT, Shown),
    ]
};

/// What a frame brings, as views.
#[derive(Clone, Copy)]
pub(super) struct Inputs {
    /// In `SHADER_READ_ONLY_OPTIMAL`; the rest are in `GENERAL`.
    pub color: vk::ImageView,
    pub depth: vk::ImageView,
    /// To where each pixel was in the last frame, in pixels.
    pub motion: vk::ImageView,
    /// How far not to use the last frames, from 0 to 1.
    pub distrust: vk::ImageView,
    pub output: vk::ImageView,
}

/// How a frame was drawn.
#[derive(Clone, Copy)]
pub(super) struct Shot {
    /// Pixels right and down that it was drawn aside, this frame and last.
    pub aside: [f32; 2],
    pub last_aside: [f32; 2],
    /// Frames until `aside` repeats.
    pub phases: u64,
    pub near: f32,
    pub far: f32,
    /// Vertical, in radians.
    pub fov: f32,
    pub aspect: f32,
    /// There is nothing to go on from.
    pub reset: bool,
}

/// What a shader's binding is.
#[derive(Clone, Copy)]
enum What {
    Color,
    Depth,
    Motion,
    Distrust,
    Output,
    Read(Kept),
    Write(Kept),
    /// One level of the pyramid, written.
    Level(usize),
    Constants,
    PyramidConstants,
    Sampler,
}

impl What {
    fn ty(self) -> vk::DescriptorType {
        match self {
            What::Output | What::Write(_) | What::Level(_) => vk::DescriptorType::STORAGE_IMAGE,
            What::Constants | What::PyramidConstants => vk::DescriptorType::UNIFORM_BUFFER,
            What::Sampler => vk::DescriptorType::SAMPLER,
            _ => vk::DescriptorType::SAMPLED_IMAGE,
        }
    }
}

/// What a pass goes over, by workgroups.
#[derive(Clone, Copy)]
enum Over {
    Pixels(Size),
    /// Tiles of 64 pixels of the size drawn.
    Tiles,
}

struct Shader {
    name: &'static str,
    code: &'static [u8],
    over: Over,
    bindings: &'static [(u32, What)],
}

/// In the order they run in.
const SHADERS: [Shader; 7] = {
    use What::*;
    [
        Shader {
            name: "rosemary_fsr_prepare_inputs",
            code: include_bytes!("fsr/prepare_inputs.spv"),
            over: Over::Pixels(Size::Drawn),
            bindings: &[
                (0, Motion),
                (1, Depth),
                (2, Color),
                (3, Write(Kept::DilatedMotion)),
                (4, Write(Kept::DilatedDepth)),
                (5, Write(Kept::MovedDepth)),
                (6, Write(Kept::Scratch)),
                (7, Write(Kept::Luma)),
                (8, Constants),
            ],
        },
        Shader {
            name: "rosemary_fsr_luma_pyramid",
            code: include_bytes!("fsr/luma_pyramid.spv"),
            over: Over::Tiles,
            bindings: &[
                (0, Read(Kept::Luma)),
                (1, Read(Kept::Scratch)),
                (2, Write(Kept::Counter)),
                (3, Write(Kept::FrameInfo)),
                (9, Level(5)),
                (10, Write(Kept::FarthestHalf)),
                (11, Constants),
                (12, PyramidConstants),
            ],
        },
        Shader {
            name: "rosemary_fsr_shading_change_pyramid",
            code: include_bytes!("fsr/shading_change_pyramid.spv"),
            over: Over::Tiles,
            bindings: &[
                (0, Read(Kept::Luma)),
                (1, Read(Kept::LastLuma)),
                (2, Read(Kept::DilatedMotion)),
                (3, Read(Kept::Nothing)),
                (4, Write(Kept::Counter)),
                (5, Level(0)),
                (6, Level(1)),
                (7, Level(2)),
                (8, Level(3)),
                (9, Level(4)),
                (10, Level(5)),
                (11, Constants),
                (12, PyramidConstants),
            ],
        },
        Shader {
            name: "rosemary_fsr_shading_change",
            code: include_bytes!("fsr/shading_change.spv"),
            over: Over::Pixels(Size::Half),
            bindings: &[
                (0, Read(Kept::Pyramid)),
                (1, Write(Kept::ShadingChange)),
                (2, Constants),
                (1001, Sampler),
            ],
        },
        Shader {
            name: "rosemary_fsr_prepare_reactivity",
            code: include_bytes!("fsr/prepare_reactivity.spv"),
            over: Over::Pixels(Size::Drawn),
            bindings: &[
                (0, Read(Kept::MovedDepth)),
                (1, Read(Kept::DilatedMotion)),
                (2, Read(Kept::DilatedDepth)),
                (3, Distrust),
                (4, Read(Kept::Nothing)),
                (5, Read(Kept::LastAccumulation)),
                (6, Read(Kept::ShadingChange)),
                (7, Read(Kept::Luma)),
                (8, Read(Kept::Nothing)),
                (9, Write(Kept::Reactivity)),
                (10, Write(Kept::NewLocks)),
                (11, Write(Kept::Accumulation)),
                (12, Constants),
                (1001, Sampler),
            ],
        },
        Shader {
            name: "rosemary_fsr_luma_instability",
            code: include_bytes!("fsr/luma_instability.spv"),
            over: Over::Pixels(Size::Drawn),
            bindings: &[
                (0, Read(Kept::Nothing)),
                (1, Read(Kept::Reactivity)),
                (2, Read(Kept::DilatedMotion)),
                (4, Read(Kept::LastLumaHistory)),
                (6, Read(Kept::Luma)),
                (7, Write(Kept::LumaHistory)),
                (8, Write(Kept::Scratch)),
                (9, Constants),
                (1001, Sampler),
            ],
        },
        Shader {
            name: "rosemary_fsr_accumulate",
            code: include_bytes!("fsr/accumulate.spv"),
            over: Over::Pixels(Size::Shown),
            bindings: &[
                (0, Read(Kept::Nothing)),
                (1, Read(Kept::Reactivity)),
                (2, Read(Kept::DilatedMotion)),
                (3, Read(Kept::LastPicture)),
                (5, Read(Kept::FarthestHalf)),
                (7, Read(Kept::Scratch)),
                (8, Color),
                (9, Write(Kept::Picture)),
                (10, Output),
                (11, Write(Kept::NewLocks)),
                (12, Constants),
                (1001, Sampler),
            ],
        },
    ]
};

/// Whether `gpu` can run AMD's shaders.
pub(super) fn check(gpu: &Gpu) -> Result<(), String> {
    // AMD's license asks for its notice in every copy of the shaders, and
    // this program may be the only file that is handed on.
    std::hint::black_box(include_str!("fsr/LICENSE.txt"));
    if !gpu.stores_any_image {
        return Err("the GPU does not write the image formats FSR keeps".into());
    }
    Ok(())
}

/// The shaders, for pictures of any size.
pub(super) struct Fsr {
    gpu: &'static Gpu,
    passes: Vec<Pass>,
    constants: Option<GpuBuffer>,
}

// SAFETY: the buffer is only named in recordings, by whoever holds this.
unsafe impl Send for Fsr {}

impl Fsr {
    /// `pending` frames may wait for the GPU at once.
    pub(super) fn new(gpu: &'static Gpu, pending: usize) -> Result<Self, String> {
        check(gpu)?;
        let passes = SHADERS
            .iter()
            .map(|shader| {
                let bindings: Vec<_> = shader
                    .bindings
                    .iter()
                    .map(|&(binding, what)| (binding, what.ty()))
                    .collect();
                Pass::new(gpu, shader.code, shader.name, &bindings, 0, pending)
            })
            .collect::<Result<_, _>>()?;
        let constants = gpu.create_private_buffer(CONSTANTS_LENGTH, Fill::Overwritten)?;
        Ok(Self {
            gpu,
            passes,
            constants: Some(constants),
        })
    }

    /// Make `inputs.output`, of the size shown, from this frame and those
    /// `history` has.
    ///
    /// # Safety
    ///
    /// Recording into `command_buffer`, outside any pass, with fewer frames
    /// pending than this was made for; `inputs` and `history` stay live until
    /// it completes, and all work before that wrote `inputs` was waited for.
    pub(super) unsafe fn record(
        &self,
        command_buffer: vk::CommandBuffer,
        history: &mut History,
        inputs: &Inputs,
        shot: &Shot,
    ) {
        let device = &self.gpu.device;
        history.advance(shot.reset);
        let constants = self.constants.as_ref().expect("until dropped").buffer;
        // SAFETY: as the caller promises; the constants fit the buffer.
        unsafe {
            barrier(device, command_buffer, &[]);
            device.cmd_update_buffer(command_buffer, constants, 0, &history.constants(shot));
            device.cmd_update_buffer(
                command_buffer,
                constants,
                PYRAMID_CONSTANTS,
                &history.pyramid_constants(),
            );
            history.clear(device, command_buffer, shot.reset);
        }
        for (pass, shader) in self.passes.iter().zip(&SHADERS) {
            let bound: Vec<_> = shader
                .bindings
                .iter()
                .map(|&(_, what)| history.bound(what, inputs, constants))
                .collect();
            let groups = history.groups(shader.over);
            // SAFETY: as the caller promises.
            unsafe {
                barrier(device, command_buffer, &[]);
                pass.record(command_buffer, &bound, &[], groups);
            }
        }
        // SAFETY: as the caller promises.
        unsafe { barrier(device, command_buffer, &[]) };
    }
}

impl Drop for Fsr {
    /// No work using this is pending.
    fn drop(&mut self) {
        if let Some(constants) = self.constants.take() {
            self.gpu.destroy_buffer(constants);
        }
    }
}

/// What the shaders find a pixel's place before the camera with, from its
/// depth: for one that falls with distance.
pub(super) fn depth_to_view(near: f32, far: f32, fov: f32, aspect: f32) -> [f32; 4] {
    // Depth = depth_far + depth_scale / distance.
    let depth_far = near / (far - near);
    let depth_scale = far * depth_far;
    let up = (fov / 2.0).tan();
    // An infinite far plane would be a division by zero.
    [-depth_far.max(f32::EPSILON), depth_scale, up * aspect, up]
}

/// What is kept of the frames before, for a scene of one size.
pub(super) struct History {
    drawn: (u32, u32),
    shown: (u32, u32),
    images: Vec<Arc<BackingImageLease>>,
    /// Views of each level of the pyramid.
    levels: Levels,
    /// Frames since the last reset.
    frames: u32,
    /// Whether the pairs of images have changed places.
    swapped: bool,
}

impl History {
    pub(super) fn new(
        gpu: &'static Gpu,
        drawn: (u32, u32),
        shown: (u32, u32),
    ) -> Result<Self, String> {
        let images = KEPT
            .iter()
            .map(|&(kept, format, size)| {
                let (width, height) = size.of(drawn, shown);
                if kept == Kept::Pyramid {
                    // Large enough to have every level.
                    let least = 1 << (LEVELS - 1);
                    let size = (width.max(least), height.max(least));
                    return pass::keep(gpu, format, size, LEVELS as u32);
                }
                pass::keep(gpu, format, (width, height), 1)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let levels = Levels::new(gpu, &images[Kept::Pyramid as usize].image, LEVELS as u32)?;
        Ok(Self {
            drawn,
            shown,
            images,
            levels,
            frames: 0,
            swapped: false,
        })
    }

    fn groups(&self, over: Over) -> [u32; 3] {
        let ((width, height), edge) = match over {
            Over::Pixels(size) => (size.of(self.drawn, self.shown), 8),
            Over::Tiles => (self.drawn, 64),
        };
        [width.div_ceil(edge), height.div_ceil(edge), 1]
    }

    fn advance(&mut self, reset: bool) {
        self.frames = if reset { 0 } else { self.frames + 1 };
        self.swapped = !self.swapped;
    }

    fn image(&self, kept: Kept) -> &GpuImage {
        let mut at = kept as usize;
        let first = Kept::Accumulation as usize;
        if self.swapped && at >= first {
            at = first + ((at - first) ^ 1);
        }
        &self.images[at].image
    }

    fn bound(&self, what: What, inputs: &Inputs, constants: vk::Buffer) -> Bound {
        let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let general = vk::ImageLayout::GENERAL;
        match what {
            What::Color => Bound::Image(inputs.color, read),
            What::Depth => Bound::Image(inputs.depth, read),
            What::Motion => Bound::Image(inputs.motion, read),
            What::Distrust => Bound::Image(inputs.distrust, general),
            What::Output => Bound::Image(inputs.output, general),
            What::Read(kept) | What::Write(kept) => Bound::Image(self.image(kept).view, general),
            What::Level(level) => Bound::Image(self.levels.views[level], general),
            What::Constants => Bound::Uniform(constants, 0, PYRAMID_CONSTANTS),
            What::PyramidConstants => {
                Bound::Uniform(constants, PYRAMID_CONSTANTS, PYRAMID_CONSTANTS)
            }
            What::Sampler => Bound::Sampler,
        }
    }

    /// # Safety
    ///
    /// Recording into `command_buffer`, with all work before waited for.
    unsafe fn clear(&self, device: &ash::Device, command_buffer: vk::CommandBuffer, reset: bool) {
        let clear = |kept: Kept, float32: [f32; 4]| {
            // SAFETY: as the caller promises.
            unsafe { pass::clear(device, command_buffer, self.image(kept), float32) };
        };
        // Zero is the farthest depth, and the same bits as an integer.
        for kept in [Kept::MovedDepth, Kept::Counter, Kept::Pyramid] {
            clear(kept, [0.0; 4]);
        }
        if reset {
            for kept in [
                Kept::Nothing,
                Kept::NewLocks,
                Kept::LastAccumulation,
                Kept::LastLuma,
                Kept::LastLumaHistory,
                Kept::LastPicture,
            ] {
                clear(kept, [0.0; 4]);
            }
            clear(Kept::FrameInfo, [-1.0, 1.0, 0.0, 0.0]);
        }
    }

    /// `cbFSR3UPSCALER_t` of the shaders.
    fn constants(&self, shot: &Shot) -> Vec<u8> {
        let of = |(width, height): (u32, u32)| [width as i32, height as i32];
        let (drawn, shown) = (of(self.drawn), of(self.shown));
        // This frame's and the last's, then the largest there may be.
        let sizes = [drawn, drawn, shown, shown, drawn, shown];
        let [drawn, shown] = [drawn, shown].map(|size| size.map(|side| side as f32));
        let to_view = depth_to_view(shot.near, shot.far, shot.fov, shot.aspect);
        let floats = [
            to_view[0],
            to_view[1],
            to_view[2],
            to_view[3],
            shot.aside[0],
            shot.aside[1],
            shot.last_aside[0],
            shot.last_aside[1],
            // Motion comes in pixels.
            1.0 / drawn[0],
            1.0 / drawn[1],
            drawn[0] / shown[0],
            drawn[1] / shown[1],
            // Motion has nothing of `aside` in it to take out.
            0.0,
            0.0,
            to_view[2],
            shot.phases as f32,
            // Seconds, for an exposure that is not used.
            0.0,
            // How the exposure changed.
            1.0,
            // Metres in the program's unit of length.
            1.0,
            self.frames as f32,
            // The SDK's own tuning, from here on.
            1.0,
            1.0,
            1.0,
            1.0 / 3.0,
            -1.0 / 3.0,
            0.0,
            0.0,
            0.0,
        ];
        let sizes = sizes.as_flattened().iter().flat_map(|v| v.to_ne_bytes());
        sizes
            .chain(floats.iter().flat_map(|v| v.to_ne_bytes()))
            .collect()
    }

    /// `cbSPD_t` of the shaders.
    fn pyramid_constants(&self) -> Vec<u8> {
        let [across, down, _] = self.groups(Over::Tiles);
        let levels = self.drawn.0.max(self.drawn.1).ilog2().min(12);
        let (first, padding) = ([0, 0], [0, 0]);
        [
            [levels, across * down],
            first,
            [self.drawn.0, self.drawn.1],
            padding,
        ]
        .as_flattened()
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect()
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
        for (at, (kept, ..)) in KEPT.iter().enumerate() {
            assert_eq!(*kept as usize, at, "{kept:?}");
        }
        // Pairs, which change places by their last bit.
        assert_eq!((KEPT.len() - Kept::Accumulation as usize) % 2, 0);
    }
}
