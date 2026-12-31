use super::*;

/// Metal's largest viewport array across supported GPU families.
pub(super) const MAX_VIEWPORTS: u32 = 16;

enum Scissors {
    Broadcast(vk::Rect2D),
    Array(Vec<vk::Rect2D>),
}

/// Where viewports of this whole size are drawn instead: on this share of
/// the picture, from its top left, and this many pixels right and down.
#[derive(Clone, Copy)]
pub(super) struct Aside {
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub width: f32,
    pub height: f32,
}

impl Default for Aside {
    fn default() -> Self {
        Self {
            offset: [0.0; 2],
            scale: [1.0; 2],
            width: 0.0,
            height: 0.0,
        }
    }
}

impl Aside {
    pub(super) fn smaller(&self) -> bool {
        self.scale != [1.0; 2]
    }

    fn apply(&self, viewport: &vk::Viewport) -> vk::Viewport {
        let mut moved = *viewport;
        // A smaller picture has every part of it smaller.
        if self.smaller() || (viewport.width, viewport.height.abs()) == (self.width, self.height) {
            moved.x = viewport.x * self.scale[0] + self.offset[0];
            moved.y = viewport.y * self.scale[1] + self.offset[1];
            moved.width *= self.scale[0];
            moved.height *= self.scale[1];
        }
        moved
    }

    /// A scissor over the same part of the picture, no pixel short.
    fn cut(&self, rect: &vk::Rect2D) -> vk::Rect2D {
        if !self.smaller() {
            return *rect;
        }
        let axis = |start: i32, length: u32, scale: f32| {
            let end = (f64::from(start) + f64::from(length)) * f64::from(scale);
            let start = (f64::from(start) * f64::from(scale)).floor();
            // The scale is a ratio of whole sizes: its rounding is not a pixel.
            (start as i32, ((end - 0.01).ceil() - start).max(0.0) as u32)
        };
        let (x, width) = axis(rect.offset.x, rect.extent.width, self.scale[0]);
        let (y, height) = axis(rect.offset.y, rect.extent.height, self.scale[1]);
        vk::Rect2D {
            offset: vk::Offset2D { x, y },
            extent: vk::Extent2D { width, height },
        }
    }
}

/// What the next draw of a pass with an [`Aside`] is.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Drawn {
    /// Part of the scene: drawn aside.
    #[default]
    Scene,
    /// A shape that covers the picture and reads the scene from another. It
    /// is told where by its shape, so it keeps its own viewport: only its
    /// scissor is made smaller, which leaves the part that holds the scene.
    // FIXME (ACCURACY): one that also finds its way into the scene from its
    // position in clip space gets that of a full-size picture.
    Cover,
    /// Neither: as the program placed it.
    Whole,
}

pub(super) struct ViewportState {
    pub(super) aside: Aside,
    drawn: Drawn,
    viewports: Vec<vk::Viewport>,
    scissors: Scissors,
    dirty: bool,
}

impl Default for ViewportState {
    fn default() -> Self {
        Self {
            aside: Aside::default(),
            drawn: Drawn::default(),
            viewports: Vec::new(),
            scissors: Scissors::Broadcast(vk::Rect2D::default()),
            dirty: true,
        }
    }
}

impl ViewportState {
    pub(super) fn new(area: vk::Rect2D) -> Self {
        Self {
            aside: Aside::default(),
            drawn: Drawn::default(),
            viewports: vec![vk::Viewport {
                x: 0.0,
                y: area.extent.height as f32,
                width: area.extent.width as f32,
                height: -(area.extent.height as f32),
                min_depth: 0.0,
                max_depth: 1.0,
            }],
            scissors: Scissors::Broadcast(area),
            dirty: true,
        }
    }

    pub(super) fn count(&self) -> u32 {
        self.viewports.len() as u32
    }

    pub(super) fn drawn(&self) -> Drawn {
        self.drawn
    }

    pub(super) fn draws(&mut self, drawn: Drawn) {
        self.dirty |= drawn != self.drawn;
        self.drawn = drawn;
    }

    fn placed(&self, viewport: &vk::Viewport) -> vk::Viewport {
        match self.drawn {
            Drawn::Scene => self.aside.apply(viewport),
            Drawn::Cover | Drawn::Whole => *viewport,
        }
    }

    fn cut(&self, rect: &vk::Rect2D) -> vk::Rect2D {
        match self.drawn {
            Drawn::Scene | Drawn::Cover => self.aside.cut(rect),
            Drawn::Whole => *rect,
        }
    }

    pub(super) fn record(&mut self, device: &ash::Device, command: vk::CommandBuffer) {
        if !self.dirty {
            return;
        }
        let broadcast;
        let scissors = match &self.scissors {
            Scissors::Broadcast(rect) => {
                broadcast = vec![*rect; self.viewports.len()];
                &broadcast
            }
            Scissors::Array(rectangles) => rectangles,
        };
        // Validate at draw time: callers may set either array first.
        if scissors.len() != self.viewports.len() {
            objc::fail!(
                "Metal: scissor count {} does not match viewport count {}",
                scissors.len(),
                self.viewports.len()
            );
        }
        let viewports: Vec<_> = self
            .viewports
            .iter()
            .map(|viewport| self.placed(viewport))
            .collect();
        let scissors: Vec<_> = scissors.iter().map(|rect| self.cut(rect)).collect();
        // SAFETY: recording owned arrays whose counts fit the enabled device limit.
        unsafe {
            device.cmd_set_viewport(command, 0, &viewports);
            device.cmd_set_scissor(command, 0, &scissors);
        }
        self.dirty = false;
    }
}

fn check_count(count: u64, maximum: u32) {
    if count == 0 || count > u64::from(maximum.min(MAX_VIEWPORTS)) {
        objc::fail!(
            "Metal: viewport/scissor count {count} exceeds the supported range 1..={}",
            maximum.min(MAX_VIEWPORTS)
        );
    }
}

pub(super) unsafe extern "C" fn set_viewport(receiver: Id, sel: Sel, viewport: Viewport) {
    // SAFETY: the single value remains readable for this call.
    unsafe { set_viewports(receiver, sel, &viewport, 1) };
}

pub(super) unsafe extern "C" fn set_viewports(
    receiver: Id,
    _sel: Sel,
    viewports: *const Viewport,
    count: u64,
) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { recording(receiver) };
    check_count(count, encoder.command().gpu.max_viewports);
    if viewports.is_null() {
        objc::fail!("Metal: setViewports:count: received a null array");
    }
    // SAFETY: Metal requires count readable structures; the count is bounded above.
    let viewports = unsafe { std::slice::from_raw_parts(viewports, count as usize) };
    encoder.viewports.viewports.clear();
    encoder
        .viewports
        .viewports
        .extend(viewports.iter().map(|viewport| {
            // Metal's framebuffer origin is top left and clip-space Y points up.
            vk::Viewport {
                x: viewport.origin_x as f32,
                y: (viewport.origin_y + viewport.height) as f32,
                width: viewport.width as f32,
                height: -(viewport.height as f32),
                min_depth: viewport.znear as f32,
                max_depth: viewport.zfar as f32,
            }
        }));
    encoder.viewports.dirty = true;
}

fn scissor(rect: ScissorRect) -> vk::Rect2D {
    let Ok(x) = i32::try_from(rect.x) else {
        objc::fail!("Metal: scissor x is out of range");
    };
    let Ok(y) = i32::try_from(rect.y) else {
        objc::fail!("Metal: scissor y is out of range");
    };
    let Ok(width) = u32::try_from(rect.width) else {
        objc::fail!("Metal: scissor width is out of range");
    };
    let Ok(height) = u32::try_from(rect.height) else {
        objc::fail!("Metal: scissor height is out of range");
    };
    if rect.x + rect.width > i32::MAX as u64 || rect.y + rect.height > i32::MAX as u64 {
        objc::fail!("Metal: scissor extent is out of range");
    }
    vk::Rect2D {
        offset: vk::Offset2D { x, y },
        extent: vk::Extent2D { width, height },
    }
}

pub(super) unsafe extern "C" fn set_scissor(receiver: Id, _sel: Sel, rect: ScissorRect) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { recording(receiver) };
    encoder.viewports.scissors = Scissors::Broadcast(scissor(rect));
    encoder.viewports.dirty = true;
}

pub(super) unsafe extern "C" fn set_scissors(
    receiver: Id,
    _sel: Sel,
    rectangles: *const ScissorRect,
    count: u64,
) {
    // SAFETY: an encoder of this crate's.
    let encoder = unsafe { recording(receiver) };
    check_count(count, encoder.command().gpu.max_viewports);
    if rectangles.is_null() {
        objc::fail!("Metal: setScissorRects:count: received a null array");
    }
    // SAFETY: Metal requires count readable structures; the count is bounded above.
    let rectangles = unsafe { std::slice::from_raw_parts(rectangles, count as usize) };
    encoder.viewports.scissors = match rectangles {
        // Metal treats a one-element array like setScissorRect:.
        [rectangle] => Scissors::Broadcast(scissor(*rectangle)),
        _ => Scissors::Array(rectangles.iter().copied().map(scissor).collect()),
    };
    encoder.viewports.dirty = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: i32, y: i32, width: u32, height: u32) -> vk::Rect2D {
        vk::Rect2D {
            offset: vk::Offset2D { x, y },
            extent: vk::Extent2D { width, height },
        }
    }

    #[test]
    fn a_smaller_picture_has_all_its_parts_smaller() {
        let aside = Aside {
            offset: [0.25, -0.25],
            scale: [1280.0 / 1920.0, 633.0 / 949.0],
            width: 1920.0,
            height: 949.0,
        };
        assert_eq!(aside.cut(&rect(0, 0, 1920, 949)), rect(0, 0, 1280, 633));
        assert_eq!(aside.cut(&rect(960, 0, 960, 949)), rect(640, 0, 640, 633));
        let whole = ViewportState::new(rect(0, 0, 1920, 949)).viewports[0];
        let drawn = aside.apply(&whole);
        assert!((drawn.width - 1280.0).abs() < 1e-3 && (drawn.height + 633.0).abs() < 1e-3);
        assert!((drawn.x - 0.25).abs() < 1e-3 && (drawn.y - 632.75).abs() < 1e-3);
    }

    #[test]
    fn what_covers_a_smaller_picture_reads_others_where_it_is_drawn() {
        let mut state = ViewportState::new(rect(0, 0, 1920, 949));
        state.aside = Aside {
            offset: [0.25, -0.25],
            scale: [0.5, 475.0 / 949.0],
            width: 1920.0,
            height: 949.0,
        };
        let whole = state.viewports[0];
        assert_eq!(state.placed(&whole).width, 960.0);
        state.dirty = false;
        state.draws(Drawn::Cover);
        assert!(state.dirty);
        let placed = state.placed(&whole);
        assert_eq!((placed.x, placed.width), (0.0, 1920.0));
        assert_eq!(state.cut(&rect(0, 0, 1920, 949)), rect(0, 0, 960, 475));
        state.dirty = false;
        state.draws(Drawn::Cover);
        assert!(!state.dirty);
        state.draws(Drawn::Whole);
        assert!(state.dirty);
        assert_eq!(state.placed(&whole).width, 1920.0);
        assert_eq!(state.cut(&rect(0, 0, 1920, 949)), rect(0, 0, 1920, 949));
    }

    #[test]
    fn a_full_size_picture_only_moves_its_whole_viewport() {
        let aside = Aside {
            offset: [0.25, 0.25],
            width: 1920.0,
            height: 949.0,
            ..Aside::default()
        };
        assert_eq!(aside.cut(&rect(3, 4, 5, 6)), rect(3, 4, 5, 6));
        let part = ViewportState::new(rect(0, 0, 100, 100)).viewports[0];
        assert_eq!(aside.apply(&part).x, 0.0);
    }
}
