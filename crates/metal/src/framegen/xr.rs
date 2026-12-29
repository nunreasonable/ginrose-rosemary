//! The part of OpenXR 1.0 that showing pictures in a headset takes, reached
//! through the loader the system has. Names and layouts are openxr.h's.
#![allow(non_snake_case)]

use ash::vk;
use std::ffi::{CStr, c_char, c_void};

pub(super) type Handle = u64;
type Result32 = i32;
type VoidFunction = unsafe extern "C" fn();

pub(super) const TIMEOUT_EXPIRED: Result32 = 1;
const EVENT_UNAVAILABLE: Result32 = 4;
const FORM_FACTOR_UNSUPPORTED: Result32 = -34;
const FORM_FACTOR_UNAVAILABLE: Result32 = -35;
const RUNTIME_UNAVAILABLE: Result32 = -51;
const RUNTIME_FAILURE: Result32 = -2;

/// `XR_MAKE_VERSION(1, 0, 0)`, which every runtime takes.
pub(super) const API_VERSION: u64 = 1 << 48;

/// The structures' types.
pub(super) mod kind {
    pub const INSTANCE_CREATE_INFO: u32 = 3;
    pub const SYSTEM_GET_INFO: u32 = 4;
    pub const SYSTEM_PROPERTIES: u32 = 5;
    pub const SESSION_CREATE_INFO: u32 = 8;
    pub const SWAPCHAIN_CREATE_INFO: u32 = 9;
    pub const SESSION_BEGIN_INFO: u32 = 10;
    pub const FRAME_END_INFO: u32 = 12;
    pub const EVENT_DATA_BUFFER: u32 = 16;
    pub const EVENT_DATA_INSTANCE_LOSS_PENDING: u32 = 17;
    pub const EVENT_DATA_SESSION_STATE_CHANGED: u32 = 18;
    pub const INSTANCE_PROPERTIES: u32 = 32;
    pub const FRAME_WAIT_INFO: u32 = 33;
    pub const COMPOSITION_LAYER_QUAD: u32 = 36;
    pub const REFERENCE_SPACE_CREATE_INFO: u32 = 37;
    pub const FRAME_STATE: u32 = 44;
    pub const FRAME_BEGIN_INFO: u32 = 46;
    pub const SWAPCHAIN_IMAGE_ACQUIRE_INFO: u32 = 55;
    pub const SWAPCHAIN_IMAGE_WAIT_INFO: u32 = 56;
    pub const SWAPCHAIN_IMAGE_RELEASE_INFO: u32 = 57;
    pub const GRAPHICS_BINDING_VULKAN: u32 = 1_000_025_000;
    pub const SWAPCHAIN_IMAGE_VULKAN: u32 = 1_000_025_001;
    pub const GRAPHICS_REQUIREMENTS_VULKAN: u32 = 1_000_025_002;
}

/// `XrSessionState`.
pub(super) mod state {
    pub const READY: i32 = 2;
    pub const STOPPING: i32 = 6;
    pub const LOSS_PENDING: i32 = 7;
    pub const EXITING: i32 = 8;
}

pub(super) const HEAD_MOUNTED_DISPLAY: i32 = 1;
pub(super) const PRIMARY_STEREO: i32 = 2;
pub(super) const BLEND_OPAQUE: i32 = 1;
pub(super) const SPACE_LOCAL: i32 = 2;
pub(super) const EYE_LEFT: i32 = 1;
pub(super) const EYE_RIGHT: i32 = 2;
pub(super) const USAGE_COLOR_ATTACHMENT: u64 = 1;
pub(super) const USAGE_TRANSFER_DST: u64 = 0x10;
pub(super) const USAGE_SAMPLED: u64 = 0x20;
pub(super) const FOREVER: i64 = i64::MAX;

/// A structure with nothing in it but its type.
#[repr(C)]
pub(super) struct Plain {
    pub ty: u32,
    pub next: *const c_void,
}

impl Plain {
    pub(super) fn of(ty: u32) -> Self {
        Self {
            ty,
            next: std::ptr::null(),
        }
    }
}

#[repr(C)]
pub(super) struct ApplicationInfo {
    pub application_name: [u8; 128],
    pub application_version: u32,
    pub engine_name: [u8; 128],
    pub engine_version: u32,
    pub api_version: u64,
}

#[repr(C)]
pub(super) struct InstanceCreateInfo {
    pub ty: u32,
    pub next: *const c_void,
    pub flags: u64,
    pub application: ApplicationInfo,
    pub layer_count: u32,
    pub layers: *const *const c_char,
    pub extension_count: u32,
    pub extensions: *const *const c_char,
}

#[repr(C)]
pub(super) struct InstanceProperties {
    pub ty: u32,
    pub next: *mut c_void,
    pub version: u64,
    pub name: [u8; 128],
}

#[repr(C)]
pub(super) struct SystemGetInfo {
    pub ty: u32,
    pub next: *const c_void,
    pub form_factor: i32,
}

#[repr(C)]
pub(super) struct SystemProperties {
    pub ty: u32,
    pub next: *mut c_void,
    pub system: u64,
    pub vendor: u32,
    pub name: [u8; 256],
    pub most_height: u32,
    pub most_width: u32,
    pub most_layers: u32,
    pub tracks_orientation: u32,
    pub tracks_position: u32,
}

#[repr(C)]
pub(super) struct GraphicsRequirements {
    pub ty: u32,
    pub next: *mut c_void,
    pub least: u64,
    pub most: u64,
}

#[repr(C)]
pub(super) struct GraphicsBinding {
    pub ty: u32,
    pub next: *const c_void,
    pub instance: vk::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: vk::Device,
    pub queue_family: u32,
    pub queue_index: u32,
}

#[repr(C)]
pub(super) struct SessionCreateInfo {
    pub ty: u32,
    pub next: *const GraphicsBinding,
    pub flags: u64,
    pub system: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Pose {
    /// x, y, z, w.
    pub orientation: [f32; 4],
    pub position: [f32; 3],
}

impl Pose {
    pub(super) fn at(position: [f32; 3]) -> Self {
        Self {
            orientation: [0.0, 0.0, 0.0, 1.0],
            position,
        }
    }
}

#[repr(C)]
pub(super) struct ReferenceSpaceCreateInfo {
    pub ty: u32,
    pub next: *const c_void,
    pub space: i32,
    pub pose: Pose,
}

#[repr(C)]
pub(super) struct SwapchainCreateInfo {
    pub ty: u32,
    pub next: *const c_void,
    pub flags: u64,
    pub usage: u64,
    pub format: i64,
    pub samples: u32,
    pub width: u32,
    pub height: u32,
    pub faces: u32,
    pub layers: u32,
    pub levels: u32,
}

#[repr(C)]
pub(super) struct SwapchainImage {
    pub ty: u32,
    pub next: *mut c_void,
    pub image: vk::Image,
}

#[repr(C)]
pub(super) struct SwapchainImageWaitInfo {
    pub ty: u32,
    pub next: *const c_void,
    pub timeout: i64,
}

#[repr(C)]
pub(super) struct SessionBeginInfo {
    pub ty: u32,
    pub next: *const c_void,
    pub views: i32,
}

#[repr(C)]
pub(super) struct FrameState {
    pub ty: u32,
    pub next: *mut c_void,
    pub display_time: i64,
    pub display_period: i64,
    pub should_render: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SubImage {
    pub swapchain: Handle,
    /// Left, top, width and height.
    pub part: [i32; 4],
    pub index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct QuadLayer {
    pub ty: u32,
    pub next: *const c_void,
    pub flags: u64,
    pub space: Handle,
    pub eye: i32,
    pub image: SubImage,
    pub pose: Pose,
    /// Metres across and high.
    pub size: [f32; 2],
}

#[repr(C)]
pub(super) struct FrameEndInfo {
    pub ty: u32,
    pub next: *const c_void,
    pub display_time: i64,
    pub blend: i32,
    pub layer_count: u32,
    pub layers: *const *const QuadLayer,
}

/// An event, of which only a session's new state is looked into.
#[repr(C)]
pub(super) struct Event {
    pub ty: u32,
    pub next: *const c_void,
    pub session: Handle,
    pub state: i32,
    rest: [u8; 3988],
}

type GetProc = unsafe extern "C" fn(Handle, *const c_char, *mut Option<VoidFunction>) -> Result32;
type CreateInstance = unsafe extern "C" fn(*const InstanceCreateInfo, *mut Handle) -> Result32;

macro_rules! functions {
    ($($name:ident($($argument:ty),*);)*) => {
        /// The functions of an instance.
        pub(super) struct Functions {
            $(pub $name: unsafe extern "C" fn($($argument),*) -> Result32,)*
        }

        impl Functions {
            /// # Safety
            ///
            /// `get` is the loader's `xrGetInstanceProcAddr` and `instance`
            /// its live instance.
            unsafe fn load(get: GetProc, instance: Handle) -> Result<Self, String> {
                Ok(Self {
                    $($name: {
                        let name = concat!("xr", stringify!($name), "\0");
                        // SAFETY: the function of that name has this
                        // signature in openxr.h.
                        unsafe {
                            std::mem::transmute::<
                                VoidFunction,
                                unsafe extern "C" fn($($argument),*) -> Result32,
                            >(find(get, instance, name)?)
                        }
                    },)*
                })
            }
        }
    };
}

functions! {
    GetInstanceProperties(Handle, *mut InstanceProperties);
    GetSystem(Handle, *const SystemGetInfo, *mut u64);
    GetSystemProperties(Handle, u64, *mut SystemProperties);
    GetVulkanInstanceExtensionsKHR(Handle, u64, u32, *mut u32, *mut u8);
    GetVulkanDeviceExtensionsKHR(Handle, u64, u32, *mut u32, *mut u8);
    GetVulkanGraphicsDeviceKHR(Handle, u64, vk::Instance, *mut vk::PhysicalDevice);
    GetVulkanGraphicsRequirementsKHR(Handle, u64, *mut GraphicsRequirements);
    CreateSession(Handle, *const SessionCreateInfo, *mut Handle);
    BeginSession(Handle, *const SessionBeginInfo);
    EndSession(Handle);
    CreateReferenceSpace(Handle, *const ReferenceSpaceCreateInfo, *mut Handle);
    EnumerateSwapchainFormats(Handle, u32, *mut u32, *mut i64);
    CreateSwapchain(Handle, *const SwapchainCreateInfo, *mut Handle);
    DestroySwapchain(Handle);
    EnumerateSwapchainImages(Handle, u32, *mut u32, *mut SwapchainImage);
    AcquireSwapchainImage(Handle, *const Plain, *mut u32);
    WaitSwapchainImage(Handle, *const SwapchainImageWaitInfo);
    ReleaseSwapchainImage(Handle, *const Plain);
    WaitFrame(Handle, *const Plain, *mut FrameState);
    BeginFrame(Handle, *const Plain);
    EndFrame(Handle, *const FrameEndInfo);
    PollEvent(Handle, *mut Event);
}

/// # Safety
///
/// As [`Functions::load`], or a null instance for what needs none; `name`
/// ends with a NUL.
unsafe fn find(get: GetProc, instance: Handle, name: &str) -> Result<VoidFunction, String> {
    let mut found = None;
    // SAFETY: as the caller promises.
    let result = unsafe { get(instance, name.as_ptr().cast(), &mut found) };
    check(name.trim_end_matches('\0'), result)?;
    found.ok_or_else(|| format!("OpenXR has no {name}"))
}

/// Success of any kind, or what failed.
pub(super) fn check(what: &str, result: Result32) -> Result<Result32, String> {
    if result >= 0 {
        return Ok(result);
    }
    Err(match result {
        FORM_FACTOR_UNSUPPORTED | FORM_FACTOR_UNAVAILABLE => "no headset is connected".into(),
        RUNTIME_UNAVAILABLE => "no OpenXR runtime is set up".into(),
        _ => format!("{what} failed with {result}"),
    })
}

/// A name of a fixed size, up to its NUL.
pub(super) fn text(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&byte| byte == 0);
    String::from_utf8_lossy(&bytes[..end.unwrap_or(bytes.len())]).into_owned()
}

fn name<const N: usize>(text: &str) -> [u8; N] {
    let mut name = [0; N];
    name[..text.len()].copy_from_slice(text.as_bytes());
    name
}

/// What says something twice: how much there is, then all of it.
pub(super) fn listed<T>(
    what: &str,
    blank: impl Fn() -> T,
    mut ask: impl FnMut(u32, *mut u32, *mut T) -> Result32,
) -> Result<Vec<T>, String> {
    let mut count = 0;
    check(what, ask(0, &mut count, std::ptr::null_mut()))?;
    let mut all: Vec<T> = (0..count).map(|_| blank()).collect();
    check(what, ask(count, &mut count, all.as_mut_ptr()))?;
    all.truncate(count as usize);
    Ok(all)
}

/// An instance that lives as long as the process.
pub(super) struct Instance {
    pub handle: Handle,
    pub call: Functions,
}

impl Instance {
    pub(super) fn create() -> Result<Self, String> {
        let library = [c"libopenxr_loader.so.1", c"libopenxr_loader.so"]
            .into_iter()
            // SAFETY: NUL-terminated names; the handle is never closed.
            .map(|name| unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) })
            .find(|library| !library.is_null())
            .ok_or("the OpenXR loader (libopenxr_loader.so.1) is not installed")?;
        // SAFETY: a live handle and a NUL-terminated name.
        let get = unsafe { libc::dlsym(library, c"xrGetInstanceProcAddr".as_ptr()) };
        if get.is_null() {
            return Err("the OpenXR loader has no xrGetInstanceProcAddr".into());
        }
        // SAFETY: the function of that name has this signature.
        let get = unsafe { std::mem::transmute::<*mut c_void, GetProc>(get) };
        // SAFETY: this one is found without an instance.
        let create = unsafe { find(get, 0, "xrCreateInstance\0")? };
        // SAFETY: the function of that name has this signature.
        let create = unsafe { std::mem::transmute::<VoidFunction, CreateInstance>(create) };
        let extensions = [c"XR_KHR_vulkan_enable".as_ptr()];
        let info = InstanceCreateInfo {
            ty: kind::INSTANCE_CREATE_INFO,
            next: std::ptr::null(),
            flags: 0,
            application: ApplicationInfo {
                application_name: name("Rosemary"),
                application_version: 1,
                engine_name: name("Rosemary"),
                engine_version: 1,
                api_version: API_VERSION,
            },
            layer_count: 0,
            layers: std::ptr::null(),
            extension_count: 1,
            extensions: extensions.as_ptr(),
        };
        let mut handle = 0;
        // SAFETY: everything the info points to lives across the call.
        match unsafe { create(&info, &mut handle) } {
            // What the loader says when the active runtime does not answer.
            RUNTIME_FAILURE => return Err("the OpenXR runtime does not run".into()),
            result => check("xrCreateInstance", result)?,
        };
        // SAFETY: the instance is live, and never destroyed.
        let call = unsafe { Functions::load(get, handle)? };
        Ok(Self { handle, call })
    }

    /// The next event, if there is one.
    pub(super) fn poll(&self) -> Result<Option<Event>, String> {
        let mut event = Event {
            ty: kind::EVENT_DATA_BUFFER,
            next: std::ptr::null(),
            session: 0,
            state: 0,
            rest: [0; 3988],
        };
        // SAFETY: a live instance, and a buffer of the largest event's size.
        let result = unsafe { (self.call.PollEvent)(self.handle, &mut event) };
        let result = check("xrPollEvent", result)?;
        Ok((result != EVENT_UNAVAILABLE).then_some(event))
    }

    /// Names a runtime gives as one text with spaces between, which live as
    /// long as the process.
    pub(super) fn extensions(
        &self,
        system: u64,
        what: &str,
        ask: unsafe extern "C" fn(Handle, u64, u32, *mut u32, *mut u8) -> Result32,
    ) -> Result<Vec<&'static CStr>, String> {
        let bytes = listed(
            what,
            || 0u8,
            // SAFETY: a live instance and system, and a buffer of the size
            // given.
            |size, count, into| unsafe { ask(self.handle, system, size, count, into) },
        )?;
        let names = text(&bytes);
        let names = names.split(' ').filter(|name| !name.is_empty());
        Ok(names
            .filter_map(|name| std::ffi::CString::new(name).ok())
            .map(|name| &*Box::leak(name.into_boxed_c_str()))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As a C compiler lays out openxr.h's on a 64-bit machine.
    #[test]
    fn structures_have_the_sizes_of_the_header() {
        let sizes = [
            ("Plain", size_of::<Plain>(), 16),
            ("InstanceCreateInfo", size_of::<InstanceCreateInfo>(), 328),
            ("InstanceProperties", size_of::<InstanceProperties>(), 152),
            ("SystemGetInfo", size_of::<SystemGetInfo>(), 24),
            ("SystemProperties", size_of::<SystemProperties>(), 304),
            (
                "GraphicsRequirements",
                size_of::<GraphicsRequirements>(),
                32,
            ),
            ("GraphicsBinding", size_of::<GraphicsBinding>(), 48),
            ("SessionCreateInfo", size_of::<SessionCreateInfo>(), 32),
            (
                "ReferenceSpaceCreateInfo",
                size_of::<ReferenceSpaceCreateInfo>(),
                48,
            ),
            ("SwapchainCreateInfo", size_of::<SwapchainCreateInfo>(), 64),
            ("SwapchainImage", size_of::<SwapchainImage>(), 24),
            (
                "SwapchainImageWaitInfo",
                size_of::<SwapchainImageWaitInfo>(),
                24,
            ),
            ("SessionBeginInfo", size_of::<SessionBeginInfo>(), 24),
            ("FrameState", size_of::<FrameState>(), 40),
            ("FrameEndInfo", size_of::<FrameEndInfo>(), 40),
            ("QuadLayer", size_of::<QuadLayer>(), 112),
            ("Event", size_of::<Event>(), 4016),
        ];
        for (name, ours, header) in sizes {
            assert_eq!(ours, header, "{name}");
        }
    }

    #[test]
    fn names_end_at_their_nul() {
        assert_eq!(text(&name::<16>("Monado")), "Monado");
        assert_eq!(text(b"no end"), "no end");
    }
}
