//! A picture for each eye of the scene on a virtual screen, made from the one
//! picture a program draws and its depth (`stereo.comp`).

use ash::vk;

use super::pass::{Bound, Pass};
use crate::gpu::Gpu;

/// The eye pictures' format, which every device can write to.
pub(super) const EYE: vk::Format = vk::Format::R8G8B8A8_UNORM;

/// Both eyes' push constants, in bytes.
const PUSH: usize = 7 * size_of::<f32>();

/// The workgroups' edge.
const GROUP: u32 = 8;

/// Between a person's eyes, in metres: the average.
const EYES: f64 = 0.063;

/// The most a near thing stands out of the screen, as a share of its width:
/// more is hard to look at.
const MOST_OUT: f64 = 0.01;

/// How the scene is put on the screen.
#[derive(Clone, Copy, Debug)]
pub(super) struct Screen {
    /// Metres across.
    pub width: f64,
    /// Where the scene touches the screen, in near distances of its camera:
    /// what is farther is behind it.
    pub focus: f64,
    /// 1 for the depth a person would see, 0 for a flat picture.
    pub strength: f64,
}

/// The shift between the eyes for a depth: `far + slope * depth`, but no less
/// than `nearest`, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Shift {
    far: f32,
    slope: f32,
    nearest: f32,
}

/// Something infinitely far needs its two pictures as far apart as the eyes
/// are, and something at the focus needs them together. Between, the shift
/// follows 1 / distance, which in near distances is what reversed depth is.
fn shift(screen: Screen, pixels: u32) -> Shift {
    let far = EYES / screen.width * screen.strength * f64::from(pixels);
    Shift {
        far: far as f32,
        slope: (-far * screen.focus) as f32,
        nearest: (-MOST_OUT * screen.strength * f64::from(pixels)) as f32,
    }
}

pub(super) struct Stereo(Pass);

impl Stereo {
    /// `pending` frames may wait for the GPU at once.
    pub(super) fn new(gpu: &'static Gpu, pending: usize) -> Result<Self, String> {
        let texture = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let bindings = [
            (0, texture),
            (1, texture),
            (2, texture),
            (3, vk::DescriptorType::STORAGE_IMAGE),
        ];
        let code = include_bytes!("stereo.spv");
        // Both eyes are recorded for each frame.
        Pass::new(gpu, code, "rosemary_stereo", &bindings, PUSH, 2 * pending).map(Self)
    }

    /// Make the left and right `eyes`, of `size`, from the picture `shown`,
    /// the same one without the interface, and the scene's reversed depth.
    /// The eyes hold blue where red is if `blue_first`.
    ///
    /// # Safety
    ///
    /// As [`Pass::record`], with every image in `GENERAL`.
    pub(super) unsafe fn record(
        &self,
        command_buffer: vk::CommandBuffer,
        [shown, plain, depth]: [vk::ImageView; 3],
        eyes: [vk::ImageView; 2],
        screen: Screen,
        blue_first: bool,
        (width, height): (u32, u32),
    ) {
        let shift = shift(screen, width);
        for (eye, side) in eyes.into_iter().zip([-0.5, 0.5]) {
            let bound =
                [shown, plain, depth, eye].map(|view| Bound::Image(view, vk::ImageLayout::GENERAL));
            let push = [
                (width as f32).to_ne_bytes(),
                (height as f32).to_ne_bytes(),
                f32::to_ne_bytes(side),
                shift.far.to_ne_bytes(),
                shift.slope.to_ne_bytes(),
                shift.nearest.to_ne_bytes(),
                u32::from(blue_first).to_ne_bytes(),
            ];
            let groups = [width.div_ceil(GROUP), height.div_ceil(GROUP), 1];
            // SAFETY: as the caller promises.
            unsafe {
                self.0
                    .record(command_buffer, &bound, push.as_flattened(), groups)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::pass::tests::declared;
    use super::*;

    const SCREEN: Screen = Screen {
        width: 3.0,
        focus: 120.0,
        strength: 1.0,
    };

    #[test]
    fn the_shader_declares_what_it_is_given() {
        assert_eq!(declared(include_bytes!("stereo.spv")), [0, 1, 2, 3]);
    }

    #[test]
    fn the_shift_follows_the_distance() {
        let shift = shift(SCREEN, 1920);
        let at = |nears: f64| shift.far + shift.slope * (1.0 / nears) as f32;
        // As far apart as the eyes: 63 mm of a screen 3 m wide.
        assert!((shift.far - 40.32).abs() < 0.01, "{shift:?}");
        assert!(at(120.0).abs() < 0.01, "at the focus");
        assert!((at(240.0) - 20.16).abs() < 0.01, "twice as far");
        assert!(at(60.0) < 0.0, "in front of the screen");
    }

    #[test]
    fn no_strength_is_a_flat_picture() {
        let flat = Screen {
            strength: 0.0,
            ..SCREEN
        };
        let shift = shift(flat, 1920);
        assert_eq!((shift.far, shift.slope, shift.nearest), (0.0, 0.0, 0.0));
    }
}
