//! The window's picture on a big screen in a headset, with the scene's depth
//! (`ROSEMARY_VR_SCREEN`: metres across, `ROSEMARY_VR_DEPTH`: 1 for the depth
//! a person would see, 0 for a flat picture).
//!
//! The program knows nothing of it. The present thread makes a picture for
//! each eye (`stereo`); a thread of its own keeps the headset's pace and hands
//! it the last ones.

use ash::vk;
use ash::vk::Handle as _;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::stereo::{EYE, Screen, Stereo};
use super::{barrier, description, xr};
use crate::gpu::{self, Gpu, GpuImage};
use crate::swapchain::BackingImageLease;

/// How far the screen is, in metres.
const DISTANCE: f32 = 3.0;

/// Where the scene touches the screen, in near distances of its camera.
const FOCUS: f64 = 120.0;

/// Eye pictures in flight: one being made, one waiting and one being shown.
const PICTURES: usize = 3;

/// How often a headset that is not worn is asked whether it is again.
const IDLE: Duration = Duration::from_millis(50);

/// How often the log says how the screen does.
const REPORTS: Duration = Duration::from_secs(60);

/// The headset's picture formats, each with whether blue comes first. They
/// hold what windows are given: color encoded as sRGB.
const FORMATS: [(vk::Format, bool); 2] = [
    (vk::Format::R8G8B8A8_SRGB, false),
    (vk::Format::B8G8R8A8_SRGB, true),
];

#[static_init::dynamic]
static ASKED: Option<Screen> = asked(
    std::env::var("ROSEMARY_VR_SCREEN").ok().as_deref(),
    std::env::var("ROSEMARY_VR_DEPTH").ok().as_deref(),
);

fn asked(width: Option<&str>, strength: Option<&str>) -> Option<Screen> {
    let within = |name: &str, text: &str, least: f64, most: f64| {
        let value = text.trim().parse::<f64>().ok();
        let value = value.filter(|value| (least..=most).contains(value));
        if value.is_none() {
            eprintln!("rosemary: Metal: {name}={text} is not from {least} to {most}");
        }
        value
    };
    let width = within("ROSEMARY_VR_SCREEN", width?, 1.0, 10.0)?;
    let strength = strength.and_then(|text| within("ROSEMARY_VR_DEPTH", text, 0.0, 2.0));
    Some(Screen {
        width,
        focus: FOCUS,
        strength: strength.unwrap_or(1.0),
    })
}

/// Set once anything the headset needs fails; it stays off after.
static OFF: AtomicBool = AtomicBool::new(false);

fn disable(reason: &str) {
    if !OFF.swap(true, Ordering::AcqRel) {
        eprintln!("rosemary: Metal: VR screen off: {reason}");
    }
}

/// Whether the screen was asked for, and that has not failed.
pub(crate) fn requested() -> bool {
    ASKED.is_some() && !OFF.load(Ordering::Acquire)
}

struct Headset {
    xr: xr::Instance,
    system: u64,
}

static HEADSET: OnceLock<Option<Headset>> = OnceLock::new();

fn headset() -> Option<&'static Headset> {
    if !requested() {
        return None;
    }
    let find = || Headset::find().map_err(|reason| disable(&reason)).ok();
    HEADSET.get_or_init(find).as_ref()
}

impl Headset {
    fn find() -> Result<Self, String> {
        let xr = xr::Instance::create()?;
        let mut runtime = xr::InstanceProperties {
            ty: xr::kind::INSTANCE_PROPERTIES,
            next: std::ptr::null_mut(),
            version: 0,
            name: [0; 128],
        };
        // SAFETY: a live instance and a structure of the asked type.
        let result = unsafe { (xr.call.GetInstanceProperties)(xr.handle, &mut runtime) };
        xr::check("xrGetInstanceProperties", result)?;
        eprintln!(
            "rosemary: Metal: VR screen: OpenXR runtime {} {}.{}.{}",
            xr::text(&runtime.name),
            runtime.version >> 48,
            runtime.version >> 32 & 0xffff,
            runtime.version as u32,
        );
        let info = xr::SystemGetInfo {
            ty: xr::kind::SYSTEM_GET_INFO,
            next: std::ptr::null(),
            form_factor: xr::HEAD_MOUNTED_DISPLAY,
        };
        let mut system = 0;
        // SAFETY: a live instance; the info lives across the call.
        let result = unsafe { (xr.call.GetSystem)(xr.handle, &info, &mut system) };
        xr::check("xrGetSystem", result)?;
        Ok(Self { xr, system })
    }

    /// What the headset is called, and the most pixels its pictures may have.
    fn describe(&self) -> Result<(String, (u32, u32)), String> {
        let mut properties = xr::SystemProperties {
            ty: xr::kind::SYSTEM_PROPERTIES,
            next: std::ptr::null_mut(),
            system: 0,
            vendor: 0,
            name: [0; 256],
            most_height: 0,
            most_width: 0,
            most_layers: 0,
            tracks_orientation: 0,
            tracks_position: 0,
        };
        // SAFETY: a live instance and system, and a structure of the type.
        let result = unsafe {
            (self.xr.call.GetSystemProperties)(self.xr.handle, self.system, &mut properties)
        };
        xr::check("xrGetSystemProperties", result)?;
        let most = (properties.most_width, properties.most_height);
        Ok((xr::text(&properties.name), most))
    }
}

/// Instance extensions the headset's runtime needs.
pub(super) fn instance_extensions() -> Vec<&'static CStr> {
    let Some(headset) = headset() else {
        return Vec::new();
    };
    let ask = headset.xr.call.GetVulkanInstanceExtensionsKHR;
    let what = "xrGetVulkanInstanceExtensionsKHR";
    let found = headset.xr.extensions(headset.system, what, ask);
    found.unwrap_or_else(|reason| {
        disable(&reason);
        Vec::new()
    })
}

/// Device extensions the runtime needs on `physical`, if the headset is
/// connected to it.
pub(crate) fn device_extensions(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Option<Vec<&'static CStr>> {
    let headset = headset()?;
    let (xr, system) = (&headset.xr, headset.system);
    let mut connected = vk::PhysicalDevice::null();
    // SAFETY: live handles, and an instance made with the runtime's
    // extensions.
    let result = unsafe {
        (xr.call.GetVulkanGraphicsDeviceKHR)(xr.handle, system, instance.handle(), &mut connected)
    };
    if let Err(reason) = xr::check("xrGetVulkanGraphicsDeviceKHR", result) {
        disable(&reason);
        return None;
    }
    if connected != physical {
        // The program may still open the right one.
        eprintln!("rosemary: Metal: VR screen: the headset is on another GPU than this one");
        return None;
    }
    let ask = xr.call.GetVulkanDeviceExtensionsKHR;
    let found = xr.extensions(system, "xrGetVulkanDeviceExtensionsKHR", ask);
    found.map_err(|reason| disable(&reason)).ok()
}

/// The device lacks an extension the runtime needs.
pub(crate) fn device_lacks(name: &CStr) {
    disable(&format!("the GPU has no {}", name.to_string_lossy()));
}

/// Frames the headset was handed with the screen in them.
static SHOWN: AtomicU64 = AtomicU64::new(0);

/// Pictures made from a scene and its depth, and those of them whose
/// interface was told from the scene.
static DEEP: AtomicU64 = AtomicU64::new(0);
static APART: AtomicU64 = AtomicU64::new(0);

/// The device made with every extension [`device_extensions`] named.
static DEVICE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn device_created(device: vk::Device) {
    DEVICE.store(device.as_raw(), Ordering::Release);
}

/// Whether `gpu` can hand pictures to the headset.
pub(super) fn runs_on(gpu: &Gpu) -> bool {
    requested() && DEVICE.load(Ordering::Acquire) == gpu.device.handle().as_raw()
}

/// A picture for each eye. Neither thread writes one the other holds.
struct Picture {
    eyes: [Arc<BackingImageLease>; 2],
}

impl Picture {
    fn new(gpu: &'static Gpu, (width, height): (u32, u32)) -> Result<Self, String> {
        let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_SHADER_WRITE;
        let eye = || {
            let image = gpu.create_image(&description(EYE, width, height, usage))?;
            Ok::<_, String>(BackingImageLease::new(gpu, image))
        };
        Ok(Self {
            eyes: [eye()?, eye()?],
        })
    }

    fn size(&self) -> (u32, u32) {
        let image = &self.eyes[0].image;
        (image.width, image.height)
    }
}

/// The last picture made, which the headset has not been given yet.
static LATEST: Mutex<Option<Arc<Picture>>> = Mutex::new(None);

/// Whether the headset takes pictures with blue first.
static BLUE_FIRST: AtomicBool = AtomicBool::new(false);

/// The present thread's side.
struct Maker {
    stereo: Stereo,
    pictures: Vec<Arc<Picture>>,
}

static MAKER: Mutex<Option<Maker>> = Mutex::new(None);

/// What a scene adds to the picture that shows it.
pub(super) struct Layers<'a> {
    /// The picture before the interface was drawn on it.
    pub plain: Option<&'a GpuImage>,
    /// How deep the scene is, nearer being more.
    pub depth: &'a GpuImage,
}

/// Show `source` on the screen, flat where there is no scene in it.
pub(super) fn show(gpu: &'static Gpu, source: &GpuImage, layers: Option<Layers>) {
    if let Err(reason) = show_inner(gpu, source, layers) {
        disable(&reason);
    }
}

fn show_inner(gpu: &'static Gpu, source: &GpuImage, layers: Option<Layers>) -> Result<(), String> {
    let screen = (*ASKED).ok_or("it was not asked for")?;
    let mut maker = MAKER.lock().unwrap_or_else(|error| error.into_inner());
    let maker = match &mut *maker {
        Some(maker) => maker,
        none => {
            let made = none.insert(Maker {
                stereo: Stereo::new(gpu, 1)?,
                pictures: Vec::new(),
            });
            std::thread::Builder::new()
                .name("rosemary-vr".into())
                .spawn(move || {
                    if let Err(reason) = run(gpu, screen) {
                        disable(&reason);
                    }
                })
                .map_err(|error| format!("its thread did not start: {error}"))?;
            made
        }
    };
    let size = (source.width, source.height);
    maker.pictures.retain(|picture| picture.size() == size);
    // A picture nobody took is the first to be made again.
    drop(
        LATEST
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take(),
    );
    let free = |picture: &&Arc<Picture>| Arc::strong_count(picture) == 1;
    let picture = match maker.pictures.iter().find(free) {
        Some(picture) => Arc::clone(picture),
        None if maker.pictures.len() < PICTURES => {
            let picture = Arc::new(Picture::new(gpu, size)?);
            maker.pictures.push(Arc::clone(&picture));
            picture
        }
        None => return Ok(()),
    };
    let (plain, depth, screen) = match layers {
        Some(layers) => {
            DEEP.fetch_add(1, Ordering::Relaxed);
            APART.fetch_add(u64::from(layers.plain.is_some()), Ordering::Relaxed);
            (layers.plain.unwrap_or(source), layers.depth, screen)
        }
        // Without strength the depth is not looked at.
        None => {
            let flat = Screen {
                strength: 0.0,
                ..screen
            };
            (source, source, flat)
        }
    };
    let blue_first = BLUE_FIRST.load(Ordering::Acquire);
    let eyes = [&picture.eyes[0].image, &picture.eyes[1].image];
    let stereo = &maker.stereo;
    gpu.one_shot_owned(Arc::clone(&picture), |device, command_buffer, _| {
        // SAFETY: recording into the call's command buffer, which is waited
        // for before the next; every image is live and in GENERAL, written by
        // work submitted before.
        unsafe {
            barrier(device, command_buffer, &[]);
            stereo.record(
                command_buffer,
                [source.view, plain.view, depth.view],
                eyes.map(|eye| eye.view),
                screen,
                blue_first,
                size,
            );
            barrier(device, command_buffer, &[]);
        }
    })?;
    *LATEST.lock().unwrap_or_else(|error| error.into_inner()) = Some(picture);
    Ok(())
}

/// Hand the headset the last pictures at its own pace, until it is gone.
fn run(gpu: &'static Gpu, screen: Screen) -> Result<(), String> {
    let headset = headset().ok_or("no headset")?;
    let mut session = Session::start(gpu, headset, screen)?;
    while !session.follow_events()? {
        if session.running {
            session.frame()?;
        } else {
            std::thread::sleep(IDLE);
        }
    }
    Err("the headset's session ended; it comes back when the program starts again".into())
}

/// The headset's own images for one eye.
struct Eye {
    swapchain: xr::Handle,
    images: Vec<vk::Image>,
}

struct Eyes {
    both: [Eye; 2],
    size: (u32, u32),
}

/// What the headset was handed since the last report.
struct Tally {
    since: Instant,
    frames: u32,
    /// Those with a picture the one before did not have.
    new: u32,
    longest: Duration,
    last: Option<Instant>,
}

impl Tally {
    fn new(since: Instant) -> Self {
        Self {
            since,
            frames: 0,
            new: 0,
            longest: Duration::ZERO,
            last: None,
        }
    }

    /// Count a frame shown at `now`. Returns a report when one is due.
    fn count(&mut self, now: Instant, new: bool) -> Option<String> {
        self.frames += 1;
        self.new += u32::from(new);
        if let Some(last) = self.last.replace(now) {
            self.longest = self.longest.max(now - last);
        }
        let time = now - self.since;
        if time < REPORTS {
            return None;
        }
        let rate = |count: u32| f64::from(count) / time.as_secs_f64();
        let report = format!(
            "{:.0} frames/s, {:.0} new pictures/s, longest frame {} ms",
            rate(self.frames),
            rate(self.new),
            self.longest.as_millis()
        );
        *self = Self::new(now);
        Some(report)
    }
}

struct Session {
    gpu: &'static Gpu,
    xr: &'static xr::Instance,
    handle: xr::Handle,
    space: xr::Handle,
    format: vk::Format,
    most: (u32, u32),
    screen: Screen,
    /// Whether the headset wants frames.
    running: bool,
    /// Holds a picture once it is there.
    eyes: Option<Eyes>,
    tally: Tally,
}

impl Session {
    fn start(gpu: &'static Gpu, headset: &'static Headset, screen: Screen) -> Result<Self, String> {
        let (xr, system) = (&headset.xr, headset.system);
        let call = &xr.call;
        let (name, most) = headset.describe()?;
        let mut needs = xr::GraphicsRequirements {
            ty: xr::kind::GRAPHICS_REQUIREMENTS_VULKAN,
            next: std::ptr::null_mut(),
            least: 0,
            most: 0,
        };
        // SAFETY: a live instance and system. A session is refused before
        // this was asked.
        let result =
            unsafe { (call.GetVulkanGraphicsRequirementsKHR)(xr.handle, system, &mut needs) };
        xr::check("xrGetVulkanGraphicsRequirementsKHR", result)?;
        let instance = crate::vulkan::instance().ok_or("no Vulkan instance")?;
        let binding = xr::GraphicsBinding {
            ty: xr::kind::GRAPHICS_BINDING_VULKAN,
            next: std::ptr::null(),
            instance: instance.handle(),
            physical: gpu.physical,
            device: gpu.device.handle(),
            queue_family: gpu.queue_family,
            queue_index: 0,
        };
        let info = xr::SessionCreateInfo {
            ty: xr::kind::SESSION_CREATE_INFO,
            next: &binding,
            flags: 0,
            system,
        };
        let mut handle = 0;
        // SAFETY: live handles, a device made with the runtime's extensions,
        // and its queue held.
        let result =
            gpu.with_queue(|| unsafe { (call.CreateSession)(xr.handle, &info, &mut handle) });
        xr::check("xrCreateSession", result)?;
        let info = xr::ReferenceSpaceCreateInfo {
            ty: xr::kind::REFERENCE_SPACE_CREATE_INFO,
            next: std::ptr::null(),
            space: xr::SPACE_LOCAL,
            pose: xr::Pose::at([0.0; 3]),
        };
        let mut space = 0;
        // SAFETY: a live session; the info lives across the call.
        let result = unsafe { (call.CreateReferenceSpace)(handle, &info, &mut space) };
        xr::check("xrCreateReferenceSpace", result)?;
        let formats = xr::listed(
            "xrEnumerateSwapchainFormats",
            || 0i64,
            // SAFETY: a live session, and a buffer of the size given.
            |size, count, into| unsafe {
                (call.EnumerateSwapchainFormats)(handle, size, count, into)
            },
        )?;
        let (format, blue_first) = FORMATS
            .into_iter()
            .find(|(format, _)| formats.contains(&i64::from(format.as_raw())))
            .ok_or("the headset takes no 8-bit sRGB pictures")?;
        BLUE_FIRST.store(blue_first, Ordering::Release);
        eprintln!(
            "rosemary: Metal: VR screen on: {name}, {format:?}, at most {}x{}, \
             screen {} m wide, depth {}",
            most.0, most.1, screen.width, screen.strength
        );
        Ok(Self {
            gpu,
            xr,
            handle,
            space,
            format,
            most,
            screen,
            running: false,
            eyes: None,
            tally: Tally::new(Instant::now()),
        })
    }

    /// Do what the headset asks since the last time. Returns whether it is
    /// gone.
    fn follow_events(&mut self) -> Result<bool, String> {
        while let Some(event) = self.xr.poll()? {
            match (event.ty, event.state) {
                (xr::kind::EVENT_DATA_INSTANCE_LOSS_PENDING, _) => return Ok(true),
                (xr::kind::EVENT_DATA_SESSION_STATE_CHANGED, state) => match state {
                    xr::state::READY => {
                        let info = xr::SessionBeginInfo {
                            ty: xr::kind::SESSION_BEGIN_INFO,
                            next: std::ptr::null(),
                            views: xr::PRIMARY_STEREO,
                        };
                        // SAFETY: a live session that is ready.
                        let result = unsafe { (self.xr.call.BeginSession)(self.handle, &info) };
                        xr::check("xrBeginSession", result)?;
                        self.running = true;
                        // Time the headset was not worn does not count.
                        self.tally = Tally::new(Instant::now());
                    }
                    xr::state::STOPPING => {
                        self.running = false;
                        // SAFETY: a live session that is stopping.
                        let result = unsafe { (self.xr.call.EndSession)(self.handle) };
                        xr::check("xrEndSession", result)?;
                    }
                    xr::state::EXITING | xr::state::LOSS_PENDING => return Ok(true),
                    _ => {}
                },
                _ => {}
            }
        }
        Ok(false)
    }

    fn frame(&mut self) -> Result<(), String> {
        let call = &self.xr.call;
        let mut state = xr::FrameState {
            ty: xr::kind::FRAME_STATE,
            next: std::ptr::null_mut(),
            display_time: 0,
            display_period: 0,
            should_render: 0,
        };
        let wait = xr::Plain::of(xr::kind::FRAME_WAIT_INFO);
        // SAFETY: a running session, whose frames only this thread makes.
        let result = unsafe { (call.WaitFrame)(self.handle, &wait, &mut state) };
        xr::check("xrWaitFrame", result)?;
        let begin = xr::Plain::of(xr::kind::FRAME_BEGIN_INFO);
        // SAFETY: as above, with the queue held.
        let result = self
            .gpu
            .with_queue(|| unsafe { (call.BeginFrame)(self.handle, &begin) });
        xr::check("xrBeginFrame", result)?;
        let taken = LATEST
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        let new = taken.is_some();
        // A frame that was begun has to be ended, so a failure waits.
        let copied = taken.map_or(Ok(()), |picture| self.take(&picture));
        let quads = match &self.eyes {
            Some(eyes) if state.should_render != 0 => self.quads(eyes).to_vec(),
            _ => Vec::new(),
        };
        let layers: Vec<_> = quads.iter().map(std::ptr::from_ref).collect();
        let end = xr::FrameEndInfo {
            ty: xr::kind::FRAME_END_INFO,
            next: std::ptr::null(),
            display_time: state.display_time,
            blend: xr::BLEND_OPAQUE,
            layer_count: layers.len() as u32,
            layers: layers.as_ptr(),
        };
        // SAFETY: the frame begun above; its layers live across the call, and
        // show images that were released.
        let result = self
            .gpu
            .with_queue(|| unsafe { (call.EndFrame)(self.handle, &end) });
        xr::check("xrEndFrame", result)?;
        if !layers.is_empty() {
            SHOWN.fetch_add(1, Ordering::Relaxed);
            if let Some(report) = self.tally.count(Instant::now(), new)
                && let Some(eyes) = &self.eyes
            {
                eprintln!(
                    "rosemary: Metal: VR screen: {}x{}, {report}; so far {} pictures with \
                     depth, {} with the interface apart",
                    eyes.size.0,
                    eyes.size.1,
                    DEEP.load(Ordering::Relaxed),
                    APART.load(Ordering::Relaxed)
                );
            }
        }
        copied
    }

    /// The screen, for each eye with its own picture.
    fn quads(&self, eyes: &Eyes) -> [xr::QuadLayer; 2] {
        let (width, height) = eyes.size;
        let across = self.screen.width as f32;
        let quad = |swapchain, eye| xr::QuadLayer {
            ty: xr::kind::COMPOSITION_LAYER_QUAD,
            next: std::ptr::null(),
            flags: 0,
            space: self.space,
            eye,
            image: xr::SubImage {
                swapchain,
                part: [0, 0, width as i32, height as i32],
                index: 0,
            },
            pose: xr::Pose::at([0.0, 0.0, -DISTANCE]),
            size: [across, across * height as f32 / width as f32],
        };
        [
            quad(eyes.both[0].swapchain, xr::EYE_LEFT),
            quad(eyes.both[1].swapchain, xr::EYE_RIGHT),
        ]
    }

    /// Copy `picture` into the headset's own images.
    fn take(&mut self, picture: &Arc<Picture>) -> Result<(), String> {
        let size = picture.size();
        if self.eyes.as_ref().is_none_or(|eyes| eyes.size != size) {
            if let Some(old) = self.eyes.take() {
                for eye in old.both {
                    // SAFETY: no frame shows it from here on.
                    let result = self
                        .gpu
                        .with_queue(|| unsafe { (self.xr.call.DestroySwapchain)(eye.swapchain) });
                    xr::check("xrDestroySwapchain", result)?;
                }
            }
            if size.0 > self.most.0 || size.1 > self.most.1 {
                return Err(format!(
                    "the window's {}x{} is more than the headset takes",
                    size.0, size.1
                ));
            }
            let both = [self.eye(size)?, self.eye(size)?];
            self.eyes = Some(Eyes { both, size });
        }
        let eyes = self.eyes.as_ref().expect("made above");
        let mut targets = [vk::Image::null(); 2];
        for (target, eye) in targets.iter_mut().zip(&eyes.both) {
            *target = self.acquire(eye)?;
        }
        let copied =
            self.gpu
                .one_shot_owned(Arc::clone(picture), |device, command_buffer, picture| {
                    for (eye, target) in picture.eyes.iter().zip(targets) {
                        // SAFETY: recording into the call's command buffer;
                        // the target is acquired and of the picture's size.
                        unsafe { hand_over(device, command_buffer, &eye.image, target) };
                    }
                });
        for eye in &eyes.both {
            let info = xr::Plain::of(xr::kind::SWAPCHAIN_IMAGE_RELEASE_INFO);
            // SAFETY: the image acquired above, with all work on it done.
            let result = self.gpu.with_queue(|| unsafe {
                (self.xr.call.ReleaseSwapchainImage)(eye.swapchain, &info)
            });
            xr::check("xrReleaseSwapchainImage", result)?;
        }
        copied
    }

    fn acquire(&self, eye: &Eye) -> Result<vk::Image, String> {
        let call = &self.xr.call;
        let info = xr::Plain::of(xr::kind::SWAPCHAIN_IMAGE_ACQUIRE_INFO);
        let mut index = 0;
        // SAFETY: a live swapchain none of whose images is held.
        let result = self.gpu.with_queue(|| unsafe {
            (call.AcquireSwapchainImage)(eye.swapchain, &info, &mut index)
        });
        xr::check("xrAcquireSwapchainImage", result)?;
        let info = xr::SwapchainImageWaitInfo {
            ty: xr::kind::SWAPCHAIN_IMAGE_WAIT_INFO,
            next: std::ptr::null(),
            timeout: xr::FOREVER,
        };
        // SAFETY: the image was just acquired.
        let result = unsafe { (call.WaitSwapchainImage)(eye.swapchain, &info) };
        if xr::check("xrWaitSwapchainImage", result)? == xr::TIMEOUT_EXPIRED {
            return Err("the headset kept its images".into());
        }
        let image = eye.images.get(index as usize).copied();
        image.ok_or_else(|| "the headset gave an image it does not have".into())
    }

    fn eye(&self, (width, height): (u32, u32)) -> Result<Eye, String> {
        let call = &self.xr.call;
        let info = xr::SwapchainCreateInfo {
            ty: xr::kind::SWAPCHAIN_CREATE_INFO,
            next: std::ptr::null(),
            flags: 0,
            usage: xr::USAGE_COLOR_ATTACHMENT | xr::USAGE_TRANSFER_DST | xr::USAGE_SAMPLED,
            format: i64::from(self.format.as_raw()),
            samples: 1,
            width,
            height,
            faces: 1,
            layers: 1,
            levels: 1,
        };
        let mut swapchain = 0;
        // SAFETY: a live session, with the queue held.
        let result = self
            .gpu
            .with_queue(|| unsafe { (call.CreateSwapchain)(self.handle, &info, &mut swapchain) });
        xr::check("xrCreateSwapchain", result)?;
        let blank = || xr::SwapchainImage {
            ty: xr::kind::SWAPCHAIN_IMAGE_VULKAN,
            next: std::ptr::null_mut(),
            image: vk::Image::null(),
        };
        // SAFETY: a live swapchain, and a buffer of the size given.
        let images = xr::listed(
            "xrEnumerateSwapchainImages",
            blank,
            |size, count, into| unsafe {
                (call.EnumerateSwapchainImages)(swapchain, size, count, into)
            },
        )?;
        Ok(Eye {
            swapchain,
            images: images.iter().map(|image| image.image).collect(),
        })
    }
}

/// Copy an eye's picture into the headset's image, bit by bit: both hold
/// color encoded as sRGB, which a blit would encode again.
///
/// # Safety
///
/// Recording into `command_buffer`; `picture` is live and in `GENERAL`, and
/// `target` an acquired image of its size.
unsafe fn hand_over(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    picture: &GpuImage,
    target: vk::Image,
) {
    let move_to = |old, new| {
        let moved = [vk::ImageMemoryBarrier::default()
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(target)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })];
        let stage = vk::PipelineStageFlags::ALL_COMMANDS;
        let none = vk::DependencyFlags::empty();
        // SAFETY: as the caller promises.
        unsafe {
            device.cmd_pipeline_barrier(command_buffer, stage, stage, none, &[], &[], &moved)
        };
    };
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let region = vk::ImageCopy::default()
        .src_subresource(layers)
        .dst_subresource(layers)
        .extent(vk::Extent3D {
            width: picture.width,
            height: picture.height,
            depth: 1,
        });
    let (general, copied) = (
        vk::ImageLayout::GENERAL,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
    );
    // Runtimes are given their images back as color attachments.
    let attachment = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    // SAFETY: as the caller promises.
    unsafe {
        barrier(device, command_buffer, &[]);
        move_to(vk::ImageLayout::UNDEFINED, copied);
        device.cmd_copy_image(
            command_buffer,
            picture.image,
            general,
            target,
            copied,
            &[region],
        );
        move_to(copied, attachment);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_comes_each_minute_and_starts_over() {
        let start = Instant::now();
        let mut tally = Tally::new(start);
        // 50 frames each second, every other one new.
        let mut frame = |at: u32| {
            let now = start + Duration::from_millis(20) * at;
            tally.count(now, at.is_multiple_of(2))
        };
        assert!((1..3000).all(|at| frame(at).is_none()));
        let expected = "50 frames/s, 25 new pictures/s, longest frame 20 ms";
        assert_eq!(frame(3000).as_deref(), Some(expected));
        assert!((3001..6000).all(|at| frame(at).is_none()));
        assert!(frame(6000).is_some());
    }

    #[test]
    fn the_screen_is_off_unless_its_width_makes_sense() {
        assert!(asked(None, Some("1")).is_none());
        assert!(asked(Some("wide"), None).is_none());
        assert!(asked(Some("0"), None).is_none());
        assert_eq!(asked(Some("3"), None).expect("on").width, 3.0);
    }

    /// Needs a headset, or a runtime that plays one: `ROSEMARY_VR_SCREEN=3`
    /// and `ROSEMARY_TEST_HEADSET=1`.
    #[test]
    fn a_headset_is_given_pictures_of_any_size() {
        if std::env::var_os("ROSEMARY_TEST_HEADSET").is_none() {
            return;
        }
        assert!(headset().is_some(), "no headset");
        let gpu = crate::vulkan::adapters().expect("Vulkan")[0].gpu();
        let gpu = gpu.expect("a device");
        assert!(runs_on(gpu), "the device lacks what the headset needs");
        for size in [(640, 360), (1280, 720)] {
            let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_RENDER_TARGET;
            let made = |format| gpu.create_image(&description(format, size.0, size.1, usage));
            let source = made(vk::Format::B8G8R8A8_UNORM).expect("a picture");
            let depth = made(vk::Format::D32_SFLOAT).expect("its depth");
            let goal = SHOWN.load(Ordering::Relaxed) + 30;
            let since = std::time::Instant::now();
            while SHOWN.load(Ordering::Relaxed) < goal {
                let layers = Layers {
                    plain: None,
                    depth: &depth,
                };
                show(gpu, &source, Some(layers));
                assert!(requested(), "it was turned off");
                assert!(since.elapsed().as_secs() < 20, "it shows nothing");
                std::thread::sleep(Duration::from_millis(5));
            }
            gpu.wait_queue_idle();
            gpu.destroy_image(source);
            gpu.destroy_image(depth);
        }
    }

    #[test]
    fn a_wrong_depth_is_the_usual_one() {
        assert_eq!(asked(Some("3"), Some("0.5")).expect("on").strength, 0.5);
        assert_eq!(asked(Some("3"), Some("-1")).expect("on").strength, 1.0);
        assert_eq!(asked(Some("3"), None).expect("on").strength, 1.0);
    }
}
