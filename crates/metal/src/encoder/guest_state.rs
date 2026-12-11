//! What a guest last set on an encoder, as the guest's thread sees it, so that
//! with the record thread a call that sets it again is not queued at all.
//!
//! Only the thread encoding reads or writes it, as Metal leaves an encoder to
//! one thread at a time. A value the worker may not have taken, or one a call
//! this does not follow may have changed, is forgotten rather than guessed.

use std::cell::Cell;

use objc::object::Id;

use super::{SLOTS, STAGES, ScissorRect, Viewport};

/// An object slot no call has set yet. No object lives at this address.
const UNSET: usize = usize::MAX;

pub(crate) struct GuestState {
    render_pipeline: Cell<usize>,
    compute_pipeline: Cell<usize>,
    depth_state: Cell<usize>,
    stencil: Cell<Option<(u32, u32)>>,
    cull_mode: Cell<Option<u64>>,
    winding: Cell<Option<u64>>,
    fill_mode: Cell<Option<u64>>,
    depth_clip: Cell<Option<u64>>,
    /// Floats by their bits, so a value only matches itself.
    depth_bias: Cell<Option<[u32; 3]>>,
    blend_color: Cell<Option<[u32; 4]>>,
    viewport: Cell<Option<[u64; 6]>>,
    scissor: Cell<Option<[u64; 4]>>,
    /// Each slot's buffer and offset.
    buffers: [[Cell<(usize, u64)>; SLOTS]; STAGES],
    textures: [[Cell<usize>; SLOTS]; STAGES],
    samplers: [[Cell<usize>; SLOTS]; STAGES],
}

/// Store `value` and say whether it was already there.
fn same<T: Copy + PartialEq>(cell: &Cell<T>, value: T) -> bool {
    cell.replace(value) == value
}

fn slot<T>(table: &[[T; SLOTS]; STAGES], stage: usize, index: u64) -> Option<&T> {
    table.get(stage)?.get(usize::try_from(index).ok()?)
}

impl GuestState {
    pub(crate) fn new() -> Self {
        Self {
            render_pipeline: Cell::new(UNSET),
            compute_pipeline: Cell::new(UNSET),
            depth_state: Cell::new(UNSET),
            stencil: Cell::new(None),
            cull_mode: Cell::new(None),
            winding: Cell::new(None),
            fill_mode: Cell::new(None),
            depth_clip: Cell::new(None),
            depth_bias: Cell::new(None),
            blend_color: Cell::new(None),
            viewport: Cell::new(None),
            scissor: Cell::new(None),
            buffers: std::array::from_fn(|_| std::array::from_fn(|_| Cell::new((UNSET, 0)))),
            textures: std::array::from_fn(|_| std::array::from_fn(|_| Cell::new(UNSET))),
            samplers: std::array::from_fn(|_| std::array::from_fn(|_| Cell::new(UNSET))),
        }
    }

    pub(crate) fn same_render_pipeline(&self, pipeline: Id) -> bool {
        same(&self.render_pipeline, pipeline as usize)
    }

    pub(crate) fn same_compute_pipeline(&self, pipeline: Id) -> bool {
        same(&self.compute_pipeline, pipeline as usize)
    }

    pub(crate) fn same_depth_state(&self, state: Id) -> bool {
        same(&self.depth_state, state as usize)
    }

    pub(crate) fn same_stencil(&self, front: u32, back: u32) -> bool {
        same(&self.stencil, Some((front, back)))
    }

    pub(crate) fn same_cull_mode(&self, value: u64) -> bool {
        same(&self.cull_mode, Some(value))
    }

    pub(crate) fn same_winding(&self, value: u64) -> bool {
        same(&self.winding, Some(value))
    }

    pub(crate) fn same_fill_mode(&self, value: u64) -> bool {
        same(&self.fill_mode, Some(value))
    }

    pub(crate) fn same_depth_clip(&self, value: u64) -> bool {
        same(&self.depth_clip, Some(value))
    }

    pub(crate) fn same_depth_bias(&self, bias: f32, slope_scale: f32, clamp: f32) -> bool {
        let bits = [bias.to_bits(), slope_scale.to_bits(), clamp.to_bits()];
        same(&self.depth_bias, Some(bits))
    }

    pub(crate) fn same_blend_color(&self, red: f32, green: f32, blue: f32, alpha: f32) -> bool {
        let bits = [red, green, blue, alpha].map(f32::to_bits);
        same(&self.blend_color, Some(bits))
    }

    pub(crate) fn same_viewport(&self, viewport: Viewport) -> bool {
        let Viewport {
            origin_x,
            origin_y,
            width,
            height,
            znear,
            zfar,
        } = viewport;
        let bits = [origin_x, origin_y, width, height, znear, zfar].map(f64::to_bits);
        same(&self.viewport, Some(bits))
    }

    pub(crate) fn same_scissor(&self, rect: ScissorRect) -> bool {
        let ScissorRect {
            x,
            y,
            width,
            height,
        } = rect;
        same(&self.scissor, Some([x, y, width, height]))
    }

    /// A slot past the table is never matched: the worker keeps no binding
    /// for it.
    pub(crate) fn same_buffer(&self, stage: usize, buffer: Id, offset: u64, index: u64) -> bool {
        slot(&self.buffers, stage, index).is_some_and(|cell| same(cell, (buffer as usize, offset)))
    }

    /// Only a slot whose buffer is known can tell its offset is unchanged.
    pub(crate) fn same_buffer_offset(&self, stage: usize, offset: u64, index: u64) -> bool {
        let Some(cell) = slot(&self.buffers, stage, index) else {
            return false;
        };
        let (buffer, known) = cell.get();
        if buffer == UNSET {
            return false;
        }
        cell.set((buffer, offset));
        known == offset
    }

    pub(crate) fn same_texture(&self, stage: usize, texture: Id, index: u64) -> bool {
        slot(&self.textures, stage, index).is_some_and(|cell| same(cell, texture as usize))
    }

    pub(crate) fn same_sampler(&self, stage: usize, sampler: Id, index: u64) -> bool {
        slot(&self.samplers, stage, index).is_some_and(|cell| same(cell, sampler as usize))
    }

    /// `-setBytes:` and the ranged setters: forgotten rather than followed.
    pub(crate) fn forget_buffers(&self, stage: usize, first: u64, count: u64) {
        forget(&self.buffers, stage, first, count, (UNSET, 0));
    }

    pub(crate) fn forget_textures(&self, stage: usize, first: u64, count: u64) {
        forget(&self.textures, stage, first, count, UNSET);
    }

    pub(crate) fn forget_samplers(&self, stage: usize, first: u64, count: u64) {
        forget(&self.samplers, stage, first, count, UNSET);
    }

    /// The plural `-setViewports:` and `-setScissorRects:`.
    pub(crate) fn forget_viewport(&self) {
        self.viewport.set(None);
    }

    pub(crate) fn forget_scissor(&self) {
        self.scissor.set(None);
    }
}

fn forget<T: Copy>(
    table: &[[Cell<T>; SLOTS]; STAGES],
    stage: usize,
    first: u64,
    count: u64,
    unset: T,
) {
    let Some(slots) = table.get(stage) else {
        return;
    };
    let first = usize::try_from(first).unwrap_or(SLOTS).min(SLOTS);
    let end = first
        .saturating_add(usize::try_from(count).unwrap_or(SLOTS))
        .min(SLOTS);
    for cell in &slots[first..end] {
        cell.set(unset);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_set_again_matches_and_another_does_not() {
        let state = GuestState::new();
        assert!(!state.same_cull_mode(1));
        assert!(state.same_cull_mode(1));
        assert!(!state.same_cull_mode(2));
        assert!(state.same_cull_mode(2));
    }

    #[test]
    fn nothing_matches_before_it_is_set() {
        let state = GuestState::new();
        assert!(!state.same_render_pipeline(std::ptr::null_mut()));
        assert!(!state.same_buffer(1, std::ptr::null_mut(), 0, 0));
        assert!(!state.same_buffer_offset(1, 0, 1));
        assert!(!state.same_viewport(Viewport {
            origin_x: 0.0,
            origin_y: 0.0,
            width: 0.0,
            height: 0.0,
            znear: 0.0,
            zfar: 0.0,
        }));
    }

    #[test]
    fn a_buffer_offset_matches_only_with_its_buffer_known() {
        let state = GuestState::new();
        let buffer = 0x1000 as Id;
        assert!(!state.same_buffer(1, buffer, 16, 3));
        assert!(state.same_buffer_offset(1, 16, 3));
        assert!(!state.same_buffer_offset(1, 32, 3));
        assert!(state.same_buffer(1, buffer, 32, 3));
        state.forget_buffers(1, 2, 2);
        assert!(!state.same_buffer_offset(1, 32, 3));
        assert!(!state.same_buffer(1, buffer, 32, 3));
    }

    #[test]
    fn a_slot_past_the_table_never_matches() {
        let state = GuestState::new();
        let texture = 0x2000 as Id;
        let past = SLOTS as u64;
        assert!(!state.same_texture(2, texture, past));
        assert!(!state.same_texture(2, texture, past));
        state.forget_textures(2, past, 4);
        state.forget_textures(2, u64::MAX, u64::MAX);
    }

    #[test]
    fn a_float_matches_only_its_own_bits() {
        let state = GuestState::new();
        assert!(!state.same_blend_color(f32::NAN, 0.0, 0.0, 0.0));
        assert!(state.same_blend_color(f32::NAN, 0.0, 0.0, 0.0));
        assert!(!state.same_blend_color(f32::NAN, -0.0, 0.0, 0.0));
    }
}
