//! Frame generation: frames made between each two a program presents
//! (`ROSEMARY_DLSSG_FRAMES`: 2x, 3x or 4x), by
//! NVIDIA DLSS Frame Generation, reached through a bridge library a launcher
//! builds on the player's machine (`ROSEMARY_DLSSG_LIBRARY`). AMD FSR makes
//! one between each two (`between`, `ROSEMARY_FSR_FRAMES`) on any device and
//! without the bridge.
//!
//! The generator needs each frame's depth and camera. Render passes that
//! write single-sample depth at the window's size copy it, with the camera
//! matrix `ROSEMARY_DLSSG_CAMERA` locates in the pass's bound bytes; the
//! frame presented next takes the last such pass as its scene.
//!
//! The same bridge can clean up the drawn scene itself (`picture`), with
//! `ROSEMARY_DLSS_PICTURE`, with or without frames being made, and enlarge
//! one drawn smaller (`smaller`). So can AMD FSR (`fsr`), with
//! `ROSEMARY_FSR_PICTURE`, on any device and without the bridge.
//!
//! The same scenes give the window's picture depth on a screen in a headset
//! (`headset`, `ROSEMARY_VR_SCREEN`).

mod between;
mod bridge;
mod camera;
mod flow;
mod fsr;
pub(crate) mod headset;
mod motion;
mod pace;
mod pass;
mod picture;
mod smaller;
mod stereo;
mod trust;
mod xr;

use ash::vk;
use ash::vk::Handle;
use std::ffi::{CStr, CString, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::gpu::{self, Gpu, GpuImage, ImageDescription};
use crate::object;
use crate::resource::Texture;
use crate::swapchain::BackingImageLease;
use bridge::Bridge;
pub(crate) use camera::{Matrix, from_bytes as matrix_from_bytes};
use objc::object::Id;

const NVIDIA: u32 = 0x10de;

/// Depth copies in flight: more than the frames a program can have between
/// drawing a scene and its present being shown.
const DEPTH_SLOTS: usize = 8;

/// The most frames made between each two drawn: 4x.
const MOST_MADE: u32 = 3;

/// Generated frames the window may still be copying from: those of one
/// real frame while the last one's are still being shown.
const OUTPUTS: usize = 2 * MOST_MADE as usize + 1;

/// A camera that moved this many of its near distances in one frame jumped:
/// there is nothing to blend the frames before and after with.
const JUMP_IN_NEARS: f64 = 1000.0;

/// How often the status file is rewritten.
const STATUS_PERIOD: Duration = Duration::from_secs(1);

struct Config {
    /// The bridge, which everything of NVIDIA's needs.
    library: Option<CString>,
    /// Frames made between each two drawn, as asked: 1 for 2x, 0 for none.
    made: u32,
    /// What makes them.
    maker: Family,
    /// What cleans up the scene, if anything, and how it is drawn for that.
    picture: Option<(Family, Mode)>,
    status: Option<PathBuf>,
    log_dir: CString,
}

/// Whose work makes frames, or cleans up the scene and enlarges one drawn
/// smaller.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Family {
    Dlss,
    Fsr,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Family::Dlss => "DLSS",
            Family::Fsr => "FSR",
        }
    }
}

/// How the scene is drawn for the upscaler, by the names NVIDIA and AMD share:
/// at the size it is shown, or at a share of each side of it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mode {
    /// What the status file says.
    name: &'static str,
    ratio: f32,
}

fn mode(name: &str) -> Option<Mode> {
    let (name, ratio) = match name {
        "native" => ("Native", 1.0),
        "quality" => ("Quality", 1.0 / 1.5),
        "balanced" => ("Balanced", 0.58),
        "performance" => ("Performance", 0.5),
        _ => return None,
    };
    Some(Mode { name, ratio })
}

#[static_init::dynamic]
static CONFIG: Option<Config> = config();

/// The mode `variable` asks for.
fn mode_from(variable: &str) -> Option<Mode> {
    let name = std::env::var(variable).ok()?;
    let mode = mode(&name);
    if mode.is_none() {
        eprintln!(
            "rosemary: Metal: {variable}={name} is not native, quality, balanced or performance; it stays off"
        );
    }
    mode
}

/// Frames shown for each one drawn, from 1 to `most`, that `variable` asks
/// for.
fn frames_from(variable: &str, most: u32) -> Option<u32> {
    let asked = std::env::var(variable).ok()?;
    Some(match asked.trim().parse() {
        Ok(frames) if (1..=most).contains(&frames) => frames,
        _ => {
            eprintln!("rosemary: Metal: {variable}={asked} is not from 1 to {most}; using 2");
            2
        }
    })
}

fn config() -> Option<Config> {
    use std::os::unix::ffi::OsStrExt;
    let library = std::env::var_os("ROSEMARY_DLSSG_LIBRARY")
        .and_then(|library| CString::new(library.as_bytes()).ok());
    let (maker, made) = match frames_from("ROSEMARY_FSR_FRAMES", 2) {
        Some(frames @ 2..) => (Family::Fsr, frames - 1),
        _ if library.is_none() => (Family::Dlss, 0),
        _ => {
            let frames = frames_from("ROSEMARY_DLSSG_FRAMES", MOST_MADE + 1);
            (Family::Dlss, frames.unwrap_or(2) - 1)
        }
    };
    let fsr = mode_from("ROSEMARY_FSR_PICTURE").map(|mode| (Family::Fsr, mode));
    let dlss = || {
        library.as_ref()?;
        Some((Family::Dlss, mode_from("ROSEMARY_DLSS_PICTURE")?))
    };
    let picture = fsr.or_else(dlss);
    if made == 0 && picture.is_none() && !headset::requested() {
        return None;
    }
    if std::env::var_os("ROSEMARY_DLSSG_CAMERA").is_none() {
        eprintln!(
            "rosemary: Metal: frame generation, upscaling and the VR screen need ROSEMARY_DLSSG_CAMERA; they stay off"
        );
        return None;
    }
    let log_dir = std::env::var_os("ROSEMARY_DLSSG_LOG_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    Some(Config {
        library,
        made,
        maker,
        picture,
        status: std::env::var_os("ROSEMARY_DLSSG_STATUS").map(PathBuf::from),
        log_dir: CString::new(log_dir.as_os_str().as_bytes()).ok()?,
    })
}

/// Set once anything the bridge needs fails; it stays off after.
static OFF: AtomicBool = AtomicBool::new(false);

/// Loaded when the instance is made, not at startup: the bridge pulls in
/// NVIDIA's runtime, which only a Vulkan run needs.
static BRIDGE: OnceLock<Option<Bridge>> = OnceLock::new();

fn disable(reason: &str) {
    if !OFF.swap(true, Ordering::AcqRel) {
        eprintln!("rosemary: Metal: frame generation off: {reason}");
        if let Some(status) = CONFIG.as_ref().and_then(|config| config.status.as_ref()) {
            let _ = std::fs::remove_file(status);
        }
    }
}

/// Set once cleaning up the scene fails, which leaves frames being made.
static PICTURE_OFF: AtomicBool = AtomicBool::new(false);

/// Whether the scene was asked to be cleaned up, and that has not failed.
pub(crate) fn picture_requested() -> bool {
    !PICTURE_OFF.load(Ordering::Acquire)
        && match upscaler() {
            Some(Family::Dlss) => !OFF.load(Ordering::Acquire),
            Some(Family::Fsr) => true,
            None => false,
        }
}

fn upscaler() -> Option<Family> {
    Some(CONFIG.as_ref()?.picture?.0)
}

/// Whether the scene can be cleaned up on `gpu`.
fn picture_runs_on(gpu: &Gpu) -> bool {
    picture_requested() && (upscaler() == Some(Family::Fsr) || runs_on(gpu))
}

/// Whether anything here was asked for and has not failed.
pub(crate) fn requested() -> bool {
    CONFIG.as_ref().is_some_and(|config| config.made > 0) && !OFF.load(Ordering::Acquire)
        || picture_requested()
        || shows_scenes_in_headset()
}

/// Whether a headset is to be given scenes with their depth.
fn shows_scenes_in_headset() -> bool {
    CONFIG.is_some() && headset::requested()
}

/// Set when the scene is drawn in a way that cannot be made smaller.
static SMALLER_OFF: AtomicBool = AtomicBool::new(false);

/// The share of each side the scene is to be drawn at.
fn ratio() -> f32 {
    let mode = CONFIG.as_ref().and_then(|config| config.picture);
    match mode {
        Some((_, mode)) if picture_requested() && !SMALLER_OFF.load(Ordering::Acquire) => {
            mode.ratio
        }
        _ => 1.0,
    }
}

/// How much finer to sample textures, so that a scene drawn smaller has the
/// detail of the size it is shown at.
pub(crate) fn lod_bias() -> f32 {
    ratio().log2()
}

fn bridge() -> Option<&'static Bridge> {
    let config = CONFIG.as_ref()?;
    let library = config.library.as_ref()?;
    let dlss = upscaler() == Some(Family::Dlss);
    let makes = config.made > 0 && config.maker == Family::Dlss;
    if OFF.load(Ordering::Acquire) || !(makes || dlss) {
        return None;
    }
    BRIDGE
        .get_or_init(|| {
            let frames = if makes { bridge::FRAMES } else { 0 };
            let picture = if dlss { bridge::PICTURE } else { 0 };
            Bridge::open(library, frames | picture)
                .map_err(|reason| disable(&reason))
                .ok()
        })
        .as_ref()
}

/// Instance extensions the generator and the headset need.
pub(crate) fn instance_extensions() -> Vec<&'static CStr> {
    let mut names = match shows_scenes_in_headset() {
        true => headset::instance_extensions(),
        false => Vec::new(),
    };
    if let Some(bridge) = bridge() {
        match bridge.instance_extensions() {
            Ok(needed) => names.extend(needed),
            Err(result) => disable(&format!(
                "the bridge's instance extensions failed with {result:#x}"
            )),
        }
    }
    names
}

/// Device extensions the generator needs on `physical`, which is empty for
/// a device it cannot run on.
pub(crate) fn device_extensions(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Vec<&'static CStr> {
    let Some(bridge) = bridge() else {
        return Vec::new();
    };
    // SAFETY: the physical device came from this live instance.
    let properties = unsafe { instance.get_physical_device_properties(physical) };
    if properties.vendor_id != NVIDIA {
        return Vec::new();
    }
    bridge
        .device_extensions(instance.handle(), physical)
        .unwrap_or_else(|result| {
            disable(&format!(
                "the bridge's device extensions failed with {result:#x}"
            ));
            Vec::new()
        })
}

/// The device made with every extension [`device_extensions`] named.
static DEVICE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn device_created(device: vk::Device) {
    DEVICE.store(device.as_raw(), Ordering::Release);
}

/// Whether the bridge can be used on `gpu`.
fn runs_on(gpu: &Gpu) -> bool {
    !OFF.load(Ordering::Acquire) && DEVICE.load(Ordering::Acquire) == gpu.device.handle().as_raw()
}

/// Where scenes' depth is copied to: one image per frame in flight, at the
/// size of the last frame presented and the format its scene pass used.
struct Target {
    device: u64,
    width: u32,
    height: u32,
    format: vk::Format,
    /// The depth format a matching pass used, which `slots` follow.
    seen: vk::Format,
    slots: Vec<Arc<BackingImageLease>>,
    /// As `slots`, of scenes drawn smaller.
    drawn: Vec<Arc<BackingImageLease>>,
    /// As `slots`, of pictures before the interface is drawn on them, for a
    /// headset.
    plain: Vec<Arc<BackingImageLease>>,
}

static TARGET: Mutex<Option<Target>> = Mutex::new(None);

/// Counts presents, which pick a frame's depth slot.
static FRAME: AtomicU64 = AtomicU64::new(0);

/// Whether a pass of `width` by `height` on `device` draws at the size
/// frames are presented at.
pub(crate) fn presented_size(device: vk::Device, width: u32, height: u32) -> bool {
    TARGET
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .as_ref()
        .is_some_and(|target| {
            target.device == device.as_raw() && (target.width, target.height) == (width, height)
        })
}

/// Where a scene's depth goes: at the size it was drawn at, and at the size
/// it is shown at, which are the same image when the sizes are.
#[derive(Clone)]
pub(crate) struct Depth {
    drawn: Arc<BackingImageLease>,
    shown: Arc<BackingImageLease>,
}

/// The images a scene pass of `width` by `height` in `format` copies its
/// depth to this frame, if it is the size frames are presented at.
pub(crate) fn scene_depth(
    device: vk::Device,
    width: u32,
    height: u32,
    format: vk::Format,
) -> Option<Depth> {
    let mut target = TARGET.lock().unwrap_or_else(|error| error.into_inner());
    let target = target.as_mut()?;
    if target.device != device.as_raw() || (target.width, target.height) != (width, height) {
        return None;
    }
    target.seen = format;
    if target.format != format || target.slots.is_empty() {
        return None;
    }
    let slot = FRAME.load(Ordering::Acquire) as usize % target.slots.len();
    let shown = Arc::clone(&target.slots[slot]);
    let drawn = match smaller::now() {
        true => Arc::clone(target.drawn.get(slot)?),
        false => Arc::clone(&shown),
    };
    Some(Depth { drawn, shown })
}

/// Copy the depth a scene pass left in `image` to `depth`. Returns what the
/// recorded work uses, which must live until it completes.
///
/// # Safety
///
/// Recording into `command_buffer`, outside any pass, with `image` live, in
/// `GENERAL` and of the size and format `depth` was asked for.
pub(crate) unsafe fn copy_depth(
    gpu: &Gpu,
    command_buffer: vk::CommandBuffer,
    image: &GpuImage,
    depth: &Depth,
) -> Vec<Arc<BackingImageLease>> {
    let (drawn, shown) = (&depth.drawn.image, &depth.shown.image);
    let size = |image: &GpuImage| (image.width, image.height);
    // SAFETY: as the caller promises.
    unsafe { smaller::copy_corner(&gpu.device, command_buffer, image, drawn, size(drawn)) };
    if Arc::ptr_eq(&depth.drawn, &depth.shown) {
        return vec![Arc::clone(&depth.drawn)];
    }
    if CONFIG.as_ref().is_some_and(|config| config.made > 0) || headset::requested() {
        // Frames are made at the size shown.
        // SAFETY: as above.
        unsafe {
            smaller::blit(
                &gpu.device,
                command_buffer,
                (drawn, size(drawn)),
                (shown, size(shown)),
                vk::Filter::NEAREST,
            );
        }
    }
    vec![Arc::clone(&depth.drawn), Arc::clone(&depth.shown)]
}

/// The size the scene of `width` by `height` is drawn at this frame.
pub(crate) fn drawn_size(width: u32, height: u32) -> (u32, u32) {
    let ratio = if smaller::now() { ratio_drawn() } else { 1.0 };
    smaller::drawn_size((width, height), ratio)
}

/// The ratio of a frame that is drawn smaller, which stays what it was if
/// the upscaler fails in the middle of it.
fn ratio_drawn() -> f32 {
    CONFIG
        .as_ref()
        .and_then(|config| config.picture)
        .map_or(1.0, |(_, mode)| mode.ratio)
}

/// A pass draws the scene on `drawn_on`, resolving it into `textures`.
pub(crate) fn scene_pass(drawn_on: impl Iterator<Item = Id>, textures: impl Iterator<Item = Id>) {
    if smaller::now() {
        smaller::scene_pass(drawn_on, textures);
    }
}

/// A pass of one sample writes `textures`, at the size shown or halves of it
/// if they hold the scene.
pub(crate) fn picture_pass(textures: impl Iterator<Item = Id>) {
    if !smaller::now() {
        return;
    }
    let shown = TARGET
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .as_ref()
        .map(|target| (target.width, target.height));
    if let Some(shown) = shown {
        smaller::picture_pass(textures, shown);
    }
}

/// Whether any of `textures` holds this frame's scene drawn smaller.
pub(crate) fn reads_scene(textures: impl Iterator<Item = Id>) -> bool {
    smaller::now() && smaller::any_holds(textures)
}

/// Whether this frame's scene is at full size, but not what it was drawn on.
pub(crate) fn scene_finished() -> bool {
    smaller::now() && smaller::finished()
}

/// Whether any of `textures` is what this frame's scene was drawn on.
pub(crate) fn reads_drawn_on(textures: impl Iterator<Item = Id>) -> bool {
    smaller::any_drawn_on(textures)
}

/// Whether the scene is still smaller than what is about to show it.
pub(crate) fn scene_unfinished() -> bool {
    smaller::unfinished()
}

/// Scenes cannot be drawn smaller by this program after all.
pub(crate) fn keep_full_size(reason: &str) {
    if ratio() < 1.0 && !SMALLER_OFF.swap(true, Ordering::AcqRel) {
        eprintln!("rosemary: Metal: upscaling: the scene stays at full size: {reason}");
    }
}

/// What a scene's end leaves recorded: images the work uses, and textures
/// it was given a reference to, all to live until it completes.
#[derive(Default)]
pub(crate) struct Finished {
    pub(crate) images: Vec<Arc<BackingImageLease>>,
    pub(crate) textures: Vec<Id>,
}

/// Stretch everything that still holds the scene smaller, other than
/// `done`, to its full size.
///
/// # Safety
///
/// Recording into `command_buffer`, outside any pass; the textures of the
/// scene's passes are in `GENERAL`.
pub(crate) unsafe fn finish_scene(
    gpu: &'static Gpu,
    command_buffer: vk::CommandBuffer,
    done: vk::Image,
) -> Finished {
    let textures = smaller::finish(done);
    // SAFETY: as the caller promises; `textures` keeps each alive.
    let images = unsafe { stretch(gpu, command_buffer, &textures) };
    Finished { images, textures }
}

/// Stretch `textures`, which hold the scene smaller, to its full size.
/// Returns images the work uses, which must live until it completes.
///
/// # Safety
///
/// As [`finish_scene`], with every texture live.
pub(crate) unsafe fn stretch(
    gpu: &'static Gpu,
    command_buffer: vk::CommandBuffer,
    textures: &[Id],
) -> Vec<Arc<BackingImageLease>> {
    let mut images = Vec::new();
    for &texture in textures {
        // SAFETY: a live texture of this crate's.
        let image = &unsafe { object::body_ref::<Texture>(texture) }.image;
        // SAFETY: as the caller promises.
        match unsafe { smaller::stretch(gpu, command_buffer, image, ratio_drawn()) } {
            Ok(copy) => images.extend(copy),
            Err(reason) => keep_full_size(&reason),
        }
    }
    images
}

/// A frame's scene: its depth, and the camera that drew it.
struct Scene {
    depth: Depth,
    view_projection: Matrix,
    /// The picture that shows it, before the interface was drawn there.
    plain: Plain,
}

/// How far the picture that shows a scene is.
enum Plain {
    /// The scene is not in it.
    Undrawn,
    /// The scene covers it, and nothing was drawn on it since.
    Covered,
    /// The interface is being drawn over what was there before.
    Lost,
    /// As above, and this is what was there.
    Kept(Arc<BackingImageLease>),
}

impl Plain {
    /// The next draw is a shape that covers the picture or not. Returns
    /// whether to keep what is there first.
    fn draws(&mut self, covers: bool) -> bool {
        match (&self, covers) {
            (Plain::Undrawn, true) => *self = Plain::Covered,
            (Plain::Covered, false) => {
                // Once: each copy ends the pass and begins it again.
                *self = Plain::Lost;
                return true;
            }
            _ => {}
        }
        false
    }
}

/// A pass at the presented size draws on what the window will show, with a
/// shape that covers the picture or not. Returns whether what is there must
/// be kept with [`keep_plain`] first: the scene is whole, and the interface
/// is what comes next.
pub(crate) fn drawing_shown(covers: bool) -> bool {
    if !headset::requested() {
        return false;
    }
    let mut latest = LATEST.lock().unwrap_or_else(|error| error.into_inner());
    let Some(scene) = latest.as_mut() else {
        return false;
    };
    scene.plain.draws(covers)
}

/// Keep a copy of `shown` as it is before the interface is drawn on it.
/// Returns what the recorded work uses, which must live until it completes.
///
/// # Safety
///
/// Recording into `command_buffer`, outside any pass, with `shown` live and
/// in `GENERAL`.
pub(crate) unsafe fn keep_plain(
    gpu: &Gpu,
    command_buffer: vk::CommandBuffer,
    shown: &GpuImage,
) -> Option<Arc<BackingImageLease>> {
    let plain = {
        let target = TARGET.lock().unwrap_or_else(|error| error.into_inner());
        let target = target.as_ref()?;
        let slot = FRAME.load(Ordering::Acquire) as usize % DEPTH_SLOTS;
        Arc::clone(target.plain.get(slot)?)
    };
    let like = |image: &GpuImage| (image.format, image.width, image.height);
    if like(&plain.image) != like(shown) {
        return None;
    }
    let size = (shown.width, shown.height);
    // SAFETY: as the caller promises.
    unsafe { smaller::copy_corner(&gpu.device, command_buffer, shown, &plain.image, size) };
    let mut latest = LATEST.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(scene) = latest.as_mut() {
        scene.plain = Plain::Kept(Arc::clone(&plain));
    }
    Some(plain)
}

static LATEST: Mutex<Option<Scene>> = Mutex::new(None);

/// The last perspective camera a pass at the presented size drew with.
/// A program may draw its scene multisampled and write the one-sample
/// depth in a later pass, which then has no camera of its own.
static CAMERA: Mutex<Option<Matrix>> = Mutex::new(None);

/// A pass at the presented size drew with this matrix where the camera is.
pub(crate) fn camera_drawn(view_projection: Matrix) {
    if camera::view(&view_projection).is_some_and(|view| view.near > 0.0) {
        *CAMERA.lock().unwrap_or_else(|error| error.into_inner()) = Some(view_projection);
    }
}

/// Whether the scene was last drawn with this matrix.
pub(crate) fn is_camera(matrix: Matrix) -> bool {
    *CAMERA.lock().unwrap_or_else(|error| error.into_inner()) == Some(matrix)
}

/// Scenes waiting for their drawable to be shown, oldest first.
static WAITING: Mutex<Vec<(usize, Scene)>> = Mutex::new(Vec::new());

/// A scene pass recorded its depth copy, drawn with the last camera.
pub(crate) fn scene_drawn(depth: Depth) {
    let Some(view_projection) = *CAMERA.lock().unwrap_or_else(|error| error.into_inner()) else {
        return;
    };
    *LATEST.lock().unwrap_or_else(|error| error.into_inner()) = Some(Scene {
        depth,
        view_projection,
        plain: Plain::Undrawn,
    });
}

/// `drawable` is presented by work recorded after the last scene pass.
pub(crate) fn presenting(drawable: usize) {
    if !requested() {
        return;
    }
    let ran = picture::frame_ended(FRAME.fetch_add(1, Ordering::AcqRel));
    smaller::frame_begins(ran && ratio() < 1.0);
    let Some(scene) = LATEST
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .take()
    else {
        return;
    };
    if CONFIG.as_ref().is_none_or(|config| config.made == 0) && !headset::requested() {
        return;
    }
    let mut waiting = WAITING.lock().unwrap_or_else(|error| error.into_inner());
    waiting.retain(|(waiting, _)| *waiting != drawable);
    // A drawable that is never shown must not keep its depth slot forever.
    if waiting.len() >= DEPTH_SLOTS {
        waiting.remove(0);
    }
    waiting.push((drawable, scene));
}

/// How far aside, in pixels right and down, a scene pass on this frame
/// draws, for [`scene_resolved`] to build on.
pub(crate) fn scene_offset() -> [f32; 2] {
    if picture_requested() {
        picture::offset()
    } else {
        [0.0; 2]
    }
}

/// [`scene_offset`] on a picture of this size, which may be a half of it.
pub(crate) fn picture_offset(width: u32, height: u32) -> [f32; 2] {
    let shown = TARGET
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .as_ref()
        .map_or((width, height), |target| (target.width, target.height));
    let [right, down] = scene_offset();
    [
        right * width as f32 / shown.0 as f32,
        down * height as f32 / shown.1 as f32,
    ]
}

/// A pass at the presented size has resolved its samples into `color`: clean
/// it up when it is the finished scene. Returns images the recorded work
/// uses, which must live until it completes, and none when it did nothing.
///
/// # Safety
///
/// Recording into `command_buffer`, outside any pass, with `color` live and
/// in `GENERAL`.
pub(crate) unsafe fn scene_resolved(
    gpu: &'static Gpu,
    command_buffer: vk::CommandBuffer,
    color: &GpuImage,
) -> Vec<Arc<BackingImageLease>> {
    let (Some(config), Some(upscaler)) = (CONFIG.as_ref(), upscaler()) else {
        return Vec::new();
    };
    if !picture_runs_on(gpu) {
        return Vec::new();
    }
    let bridge = match upscaler {
        Family::Dlss => bridge(),
        Family::Fsr => None,
    };
    let scene = || {
        let latest = LATEST.lock().unwrap_or_else(|error| error.into_inner());
        latest
            .as_ref()
            .map(|scene| (Arc::clone(&scene.depth.drawn), scene.view_projection))
    };
    // SAFETY: as the caller promises.
    let made = unsafe {
        picture::resolved(gpu, bridge, command_buffer, color, scene, || {
            bridge.map_or(Ok(()), |bridge| start(gpu, bridge, config))
        })
    };
    made.unwrap_or_else(|reason| {
        if !PICTURE_OFF.swap(true, Ordering::AcqRel) {
            eprintln!("rosemary: Metal: {} picture off: {reason}", upscaler.name());
        }
        Vec::new()
    })
}

/// Start NGX on the device, once for everything that uses it.
fn start(gpu: &'static Gpu, bridge: &Bridge, config: &Config) -> Result<(), String> {
    static STARTED: OnceLock<Result<(), String>> = OnceLock::new();
    STARTED
        .get_or_init(|| {
            let instance = crate::vulkan::instance().ok_or("no Vulkan instance")?;
            let instance_proc = crate::vulkan::instance_proc().ok_or("no Vulkan loader")?;
            // SAFETY: live handles; the device was made with the bridge's
            // extensions, which `runs_on` checked.
            unsafe {
                bridge.init(
                    instance.handle(),
                    gpu.physical,
                    gpu.device.handle(),
                    instance_proc,
                    instance.fp_v1_0().get_device_proc_addr,
                    config.log_dir.as_c_str(),
                )
            }
            .map_err(|result| format!("NGX did not start ({result:#x})"))
        })
        .clone()
}

/// Whether the camera moved from `position` too far to blend with.
fn jumped(view: &camera::View, position: [f64; 3]) -> bool {
    let moved = (0..3)
        .map(|i| (view.position[i] - position[i]).powi(2))
        .sum::<f64>();
    moved.sqrt() > JUMP_IN_NEARS * view.near
}

fn take_scene(drawable: usize) -> Option<Scene> {
    let mut waiting = WAITING.lock().unwrap_or_else(|error| error.into_inner());
    let at = waiting
        .iter()
        .position(|(waiting, _)| *waiting == drawable)?;
    Some(waiting.remove(at).1)
}

fn description(format: vk::Format, width: u32, height: u32, usage: u64) -> ImageDescription {
    ImageDescription {
        image_type: vk::ImageType::TYPE_2D,
        view_type: vk::ImageViewType::TYPE_2D,
        format,
        width,
        height,
        depth: 1,
        levels: 1,
        layers: 1,
        samples: 1,
        usage,
        cube: false,
        components: vk::ComponentMapping::default(),
    }
}

/// Follow the presented size, and the depth format scene passes use.
fn prepare_target(gpu: &'static Gpu, source: &GpuImage) -> Result<(), String> {
    let (width, height) = (source.width, source.height);
    let mut target = TARGET.lock().unwrap_or_else(|error| error.into_inner());
    let device = gpu.device.handle().as_raw();
    let current = target
        .as_ref()
        .is_some_and(|t| t.device == device && (t.width, t.height) == (width, height));
    if !current {
        *target = Some(Target {
            device,
            width,
            height,
            format: vk::Format::UNDEFINED,
            seen: vk::Format::UNDEFINED,
            slots: Vec::new(),
            drawn: Vec::new(),
            plain: Vec::new(),
        });
    }
    let target = target.as_mut().expect("set above");
    let slots = |format, (width, height): (u32, u32)| -> Result<Vec<_>, String> {
        let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_RENDER_TARGET;
        (0..DEPTH_SLOTS)
            .map(|_| {
                let image = gpu.create_image(&description(format, width, height, usage))?;
                Ok(BackingImageLease::new(gpu, image))
            })
            .collect()
    };
    let kept = target.plain.first().map(|plain| plain.image.format);
    if headset::runs_on(gpu) && kept != Some(source.format) {
        target.plain = slots(source.format, (width, height))?;
    }
    if target.seen != target.format {
        let (made, drawn) = match ratio() {
            1.0 => (slots(target.seen, (width, height))?, Vec::new()),
            ratio => (
                slots(target.seen, (width, height))?,
                slots(target.seen, smaller::drawn_size((width, height), ratio))?,
            ),
        };
        (target.slots, target.drawn) = (made, drawn);
        target.format = target.seen;
        eprintln!(
            "rosemary: Metal: frame generation: depth copies are {width}x{height} {:?}",
            target.format
        );
    }
    Ok(())
}

/// What makes frames of one size and format.
enum Maker {
    Dlss(*mut c_void),
    Fsr(Box<between::Between>),
}

struct Feature {
    maker: Maker,
    width: u32,
    height: u32,
    format: vk::Format,
}

/// The present thread's side, which only it touches.
struct Generator {
    gpu: &'static Gpu,
    motion: motion::Motion,
    feature: Option<Feature>,
    motion_image: Option<GpuImage>,
    outputs: Vec<Arc<BackingImageLease>>,
    /// Frames made between each two drawn: what was asked for, within what
    /// the device can do, known once the feature is made.
    made: u32,
    wanted: u32,
    /// The last scene's camera, for its motion and to see a jump.
    previous: Option<(Matrix, [f64; 3])>,
    pace: pace::Pace,
    announced: bool,
}

// SAFETY: the feature handle is only used by the thread holding the lock.
unsafe impl Send for Generator {}

static GENERATOR: Mutex<Option<Generator>> = Mutex::new(None);

/// How a frame's camera moved since the last one.
struct Moved {
    view: camera::View,
    clip_to_prev: Matrix,
    /// There is nothing to blend with.
    reset: bool,
}

impl Generator {
    /// Without a bridge, FSR makes the frames.
    fn start(gpu: &'static Gpu, bridge: Option<&Bridge>, config: &Config) -> Result<Self, String> {
        if let Some(bridge) = bridge {
            start(gpu, bridge, config)?;
        }
        Ok(Self {
            gpu,
            motion: motion::Motion::new(gpu, 1)?,
            feature: None,
            motion_image: None,
            outputs: Vec::new(),
            made: 0,
            wanted: config.made,
            previous: None,
            pace: pace::Pace::default(),
            announced: false,
        })
    }

    /// Wait until the next frame is due.
    fn hold(&mut self) {
        let wait = self.pace.wait(Instant::now(), self.made);
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        self.pace.shown(Instant::now());
    }

    /// The feature and motion image at the frame's size, remade on a change.
    fn prepare(&mut self, bridge: Option<&Bridge>, source: &GpuImage) -> Result<(), String> {
        let (width, height, format) = (source.width, source.height, source.format);
        let fits = |f: &Feature| (f.width, f.height, f.format) == (width, height, format);
        if self.feature.as_ref().is_some_and(|f| !fits(f)) {
            self.gpu.wait_queue_idle();
            let old = self.feature.take().expect("checked above");
            if let (Maker::Dlss(handle), Some(bridge)) = (old.maker, bridge) {
                // SAFETY: the queue is idle, so nothing uses it.
                unsafe { bridge.release(handle) };
            }
            if let Some(image) = self.motion_image.take() {
                self.gpu.destroy_image(image);
            }
            self.outputs.clear();
            self.previous = None;
        }
        if self.feature.is_none() {
            eprintln!("rosemary: Metal: frame generation: made for {width}x{height} {format:?}");
            let maker = match bridge {
                Some(bridge) => {
                    let mut made = Err(0);
                    self.gpu.one_shot_owned((), |_, command_buffer, _| {
                        // SAFETY: recording into the call's command buffer
                        // after init.
                        made = unsafe { bridge.create(command_buffer, width, height, format) };
                    })?;
                    Maker::Dlss(
                        made.map_err(|result| format!("DLSS-G was not created ({result:#x})"))?,
                    )
                }
                None => {
                    let between = between::Between::new(self.gpu, (width, height), format)?;
                    Maker::Fsr(Box::new(between))
                }
            };
            if self.made == 0 {
                let most = bridge.map_or(1, Bridge::multi_frame_max);
                self.made = self.wanted.min(most).min(MOST_MADE);
                if self.made < self.wanted {
                    eprintln!(
                        "rosemary: Metal: frame generation: this GPU makes at most {}x; using it",
                        self.made + 1
                    );
                }
            }
            self.feature = Some(Feature {
                maker,
                width,
                height,
                format,
            });
        }
        if self.motion_image.is_none() {
            let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_SHADER_WRITE;
            self.motion_image =
                Some(
                    self.gpu
                        .create_image(&description(motion::FORMAT, width, height, usage))?,
                );
        }
        Ok(())
    }

    /// `count` generated frames the window has finished copying from, or
    /// new ones; `None` when too many are still being shown.
    fn free_outputs(
        &mut self,
        source: &GpuImage,
        count: usize,
    ) -> Result<Option<Vec<Arc<BackingImageLease>>>, String> {
        let mut free: Vec<_> = self
            .outputs
            .iter()
            .filter(|output| Arc::strong_count(output) == 1)
            .take(count)
            .cloned()
            .collect();
        while free.len() < count {
            if self.outputs.len() >= OUTPUTS {
                return Ok(None);
            }
            let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_SHADER_WRITE;
            let image = self.gpu.create_image(&description(
                source.format,
                source.width,
                source.height,
                usage,
            ))?;
            let output = BackingImageLease::new(self.gpu, image);
            self.outputs.push(Arc::clone(&output));
            free.push(output);
        }
        Ok(Some(free))
    }

    /// Make the frames between the last scene and `scene`, and `show` each
    /// when it is due, earliest first; none are shown when there is nothing
    /// to blend with yet. `show` says whether the window took the frame.
    fn generate(
        &mut self,
        bridge: Option<&Bridge>,
        source: &GpuImage,
        scene: &Scene,
        mut show: impl FnMut(Arc<BackingImageLease>) -> bool,
    ) -> Result<(), String> {
        self.prepare(bridge, source)?;
        let view = camera::view(&scene.view_projection).ok_or("the camera matrix is singular")?;
        let current = (scene.view_projection, view.position);
        let previous = self.previous.replace(current);
        let reset = previous.is_none_or(|(_, position)| jumped(&view, position));
        let previous_matrix = previous.map_or(scene.view_projection, |(matrix, _)| matrix);
        let inverse =
            camera::invert(&scene.view_projection).ok_or("the camera matrix is singular")?;
        let moved = Moved {
            view,
            clip_to_prev: camera::multiply(&previous_matrix, &inverse),
            reset,
        };
        let Some(outputs) = self.free_outputs(source, self.made as usize)? else {
            // Without outputs the history breaks: start again next frame.
            self.previous = None;
            return Ok(());
        };
        let depth = &scene.depth.shown.image;
        // Each in its own submission: the first is shown while the next is
        // being made.
        for (index, output) in (1..).zip(outputs) {
            match bridge {
                Some(bridge) => {
                    self.make_dlss(bridge, source, depth, &moved, index, &output.image)?;
                }
                None => self.make_fsr(source, depth, &moved, &output.image)?,
            }
            if !reset {
                self.hold();
                if show(output) {
                    self.count_made();
                }
            }
        }
        Ok(())
    }

    /// Make `output`, the frame `index` of those between the last and this.
    fn make_dlss(
        &self,
        bridge: &Bridge,
        source: &GpuImage,
        depth: &GpuImage,
        moved: &Moved,
        index: u32,
        output: &GpuImage,
    ) -> Result<(), String> {
        let Some(Maker::Dlss(feature)) = self.feature.as_ref().map(|feature| &feature.maker) else {
            return Err("DLSS-G is not there".into());
        };
        let (view, clip_to_prev) = (&moved.view, &moved.clip_to_prev);
        let prev_to_clip = camera::invert(clip_to_prev).ok_or("the camera motion is singular")?;
        let clip_to_view =
            camera::invert(&view.view_to_clip).ok_or("the projection is singular")?;
        let motion_image = self.motion_image.as_ref().expect("prepared");
        let image = bridge::Image::of;
        let to_f32 = |v: [f64; 3]| v.map(|x| x as f32);
        let frame = bridge::Frame {
            backbuffer: image(source),
            depth: image(depth),
            motion: image(motion_image),
            hudless: bridge::Image::default(),
            output: image(output),
            view_to_clip: camera::flat(&view.view_to_clip),
            clip_to_view: camera::flat(&clip_to_view),
            clip_to_prev_clip: camera::flat(clip_to_prev),
            prev_clip_to_clip: camera::flat(&prev_to_clip),
            camera_position: to_f32(view.position),
            camera_up: to_f32(view.up),
            camera_right: to_f32(view.right),
            camera_forward: to_f32(view.forward),
            camera_near: view.near as f32,
            camera_far: view.far as f32,
            camera_fov: view.fov as f32,
            aspect_ratio: view.aspect as f32,
            depth_inverted: u32::from(view.inverted),
            reset: u32::from(moved.reset),
            multi_frame_count: self.made,
            multi_frame_index: index,
        };
        let shape = motion::Shape::new(clip_to_prev, source.width, source.height);
        let device = &self.gpu.device;
        let mut evaluated = Ok(());
        self.gpu.one_shot_owned((), |_, command_buffer, _| {
            let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let general = vk::ImageLayout::GENERAL;
            // SAFETY: recording into the call's command buffer; every image
            // is live and in GENERAL, written by work submitted before.
            unsafe {
                barrier(
                    device,
                    command_buffer,
                    &[(source, general, read), (depth, general, read)],
                );
                if index == 1 {
                    self.motion
                        .record(command_buffer, depth.view, motion_image.view, shape);
                }
                barrier(device, command_buffer, &[(motion_image, general, read)]);
                evaluated = bridge.evaluate(*feature, command_buffer, &frame);
                barrier(
                    device,
                    command_buffer,
                    &[
                        (source, read, general),
                        (depth, read, general),
                        (motion_image, read, general),
                    ],
                );
            }
        })?;
        evaluated.map_err(|result| format!("DLSS-G evaluation failed ({result:#x})"))
    }

    /// Make `output`, the frame half way between the last and this.
    fn make_fsr(
        &mut self,
        source: &GpuImage,
        depth: &GpuImage,
        moved: &Moved,
        output: &GpuImage,
    ) -> Result<(), String> {
        let Some(Maker::Fsr(between)) = self.feature.as_mut().map(|feature| &mut feature.maker)
        else {
            return Err("FSR is not there".into());
        };
        let view = &moved.view;
        if !view.inverted {
            return Err("FSR needs a scene whose depth falls with distance".into());
        }
        let motion_image = self.motion_image.as_ref().expect("prepared");
        let shape = motion::Shape::new(&moved.clip_to_prev, source.width, source.height);
        let inputs = between::Inputs {
            color: source,
            depth: depth.view,
            camera: motion_image.view,
            output,
        };
        let shot = between::Shot {
            near: view.near as f32,
            far: view.far as f32,
            fov: view.fov as f32,
            aspect: view.aspect as f32,
            reset: moved.reset,
        };
        let motion = &self.motion;
        self.gpu.one_shot_owned((), |device, command_buffer, _| {
            let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let general = vk::ImageLayout::GENERAL;
            // SAFETY: recording into the call's command buffer, which is
            // waited for before the next; every image is live and in
            // GENERAL, written by work submitted before.
            unsafe {
                barrier(device, command_buffer, &[(depth, general, read)]);
                motion.record(command_buffer, depth.view, motion_image.view, shape);
                between.record(command_buffer, &inputs, &shot);
                barrier(device, command_buffer, &[(depth, read, general)]);
            }
        })
    }

    fn count_made(&mut self) {
        if !self.announced {
            self.announced = true;
            let maker = self.feature.as_ref().map(|feature| &feature.maker);
            let name = match maker {
                Some(Maker::Fsr(_)) => Family::Fsr.name(),
                _ => Family::Dlss.name(),
            };
            eprintln!("rosemary: Metal: {name} frame generation on");
        }
        MADE.fetch_add(1, Ordering::Relaxed);
    }
}

/// Generated frames shown since the status was last written.
static MADE: AtomicU32 = AtomicU32::new(0);

/// What the status file calls a way to clean up the scene.
fn picture_label((upscaler, mode): (Family, Mode)) -> String {
    match upscaler {
        Family::Dlss if mode.ratio == 1.0 => "DLAA".into(),
        Family::Dlss => mode.name.into(),
        Family::Fsr => format!("FSR {}", mode.name),
    }
}

/// What the status file is written from, on the present thread.
struct Status {
    since: Instant,
    real: u32,
    /// The drawable last asked about, which is asked about again when its
    /// window was busy.
    drawable: usize,
}

static STATUS: Mutex<Option<Status>> = Mutex::new(None);

impl Status {
    /// Rewrite the status file each second, `shown` frames shown for each
    /// one drawn.
    fn report(&mut self, file: Option<&PathBuf>, shown: u32) {
        let elapsed = self.since.elapsed();
        if elapsed < STATUS_PERIOD {
            return;
        }
        let per_second = |count: u32| f64::from(count) / elapsed.as_secs_f64();
        let real = per_second(std::mem::take(&mut self.real));
        let made = per_second(MADE.swap(0, Ordering::Relaxed));
        let mode = CONFIG.as_ref().and_then(|config| config.picture);
        let picture = match (picture::MADE.swap(0, Ordering::Relaxed), mode) {
            (0, _) | (_, None) => String::new(),
            (_, Some(asked)) => format!(", {}", picture_label(asked)),
        };
        self.since = Instant::now();
        if let Some(file) = file {
            let line = format!("{shown}x, {real:.0} real/s, {made:.0} made/s{picture}\n");
            let _ = std::fs::write(file, line);
        }
    }
}

/// Everything earlier is done and seen by everything later, with the given
/// images moved between layouts.
///
/// # Safety
///
/// Recording into `command_buffer`; every image is live and in its old layout.
unsafe fn barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    images: &[(&GpuImage, vk::ImageLayout, vk::ImageLayout)],
) {
    let all = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    let images: Vec<_> = images
        .iter()
        .map(|&(image, old, new)| {
            vk::ImageMemoryBarrier::default()
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: gpu::aspect_of(image.format),
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        })
        .collect();
    let stage = vk::PipelineStageFlags::ALL_COMMANDS;
    // SAFETY: as the caller promises.
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            stage,
            stage,
            vk::DependencyFlags::empty(),
            &[all],
            &[],
            &images,
        )
    };
}

/// Make the frames between the last scene and the one `drawable` shows,
/// whose image is `source`, `show` each when it is due, and return when
/// `drawable` itself is.
pub(crate) fn before_present(
    gpu: &'static Gpu,
    drawable: usize,
    source: &GpuImage,
    show: impl FnMut(Arc<BackingImageLease>) -> bool,
) {
    let Some(config) = CONFIG.as_ref() else {
        return;
    };
    let fsr = config.maker == Family::Fsr;
    let bridge = bridge().filter(|_| !fsr && runs_on(gpu));
    let makes = config.made > 0 && !OFF.load(Ordering::Acquire) && (fsr || bridge.is_some());
    if !makes && !picture_runs_on(gpu) && !headset::runs_on(gpu) {
        return;
    }
    let maker = makes.then_some(bridge);
    if let Err(reason) = before_present_inner(gpu, maker, config, drawable, source, show) {
        disable(&reason);
    }
}

/// Show the picture on the headset's screen, with its scene's depth.
fn show_in_headset(gpu: &'static Gpu, source: &GpuImage, scene: Option<&Scene>) {
    // FIXME (ACCURACY): a scene whose depth grows with distance is flat.
    let nearer_is_more =
        |scene: &&Scene| camera::view(&scene.view_projection).is_some_and(|view| view.inverted);
    let scene = scene.filter(nearer_is_more);
    let layers = scene.map(|scene| headset::Layers {
        plain: match &scene.plain {
            Plain::Kept(plain) => Some(&plain.image),
            _ => None,
        },
        depth: &scene.depth.shown.image,
    });
    let (kind, looks) = match &layers {
        None => (1, "flat: no depth or camera to go by"),
        Some(headset::Layers { plain: None, .. }) => (2, "with depth, its interface too"),
        Some(_) => (4, "with depth, and its interface flat"),
    };
    // Each once: a report has to say what the person saw.
    if SHOWN_AS.fetch_or(kind, Ordering::Relaxed) & kind == 0 {
        eprintln!("rosemary: Metal: VR screen: a picture is shown {looks}");
    }
    headset::show(gpu, source, layers);
}

/// The ways pictures were shown in the headset, as bits.
static SHOWN_AS: AtomicU8 = AtomicU8::new(0);

/// `maker` is nothing when no frames are made, and holds no bridge when FSR
/// makes them.
fn before_present_inner(
    gpu: &'static Gpu,
    maker: Option<Option<&Bridge>>,
    config: &Config,
    drawable: usize,
    source: &GpuImage,
    show: impl FnMut(Arc<BackingImageLease>) -> bool,
) -> Result<(), String> {
    prepare_target(gpu, source)?;
    let scene = take_scene(drawable);
    let mut status = STATUS.lock().unwrap_or_else(|error| error.into_inner());
    let status = status.get_or_insert_with(|| Status {
        since: Instant::now(),
        real: 0,
        drawable: 0,
    });
    let again = std::mem::replace(&mut status.drawable, drawable) == drawable;
    if again && scene.is_none() {
        return Ok(());
    }
    status.real += 1;
    if headset::runs_on(gpu) {
        show_in_headset(gpu, source, scene.as_ref());
    }
    let Some(bridge) = maker else {
        status.report(config.status.as_ref(), 1);
        return Ok(());
    };
    let mut generator = GENERATOR.lock().unwrap_or_else(|error| error.into_inner());
    let generator = match &mut *generator {
        Some(generator) => generator,
        none => none.insert(Generator::start(gpu, bridge, config)?),
    };
    generator.pace.arrived(Instant::now());
    status.report(config.status.as_ref(), generator.made + 1);
    let Some(scene) = scene else {
        generator.previous = None;
        return Ok(());
    };
    generator.generate(bridge, source, &scene, show)?;
    generator.hold();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_scenes_own_camera_is_its_camera() {
        // Looks down the negative z axis, 0.5 to infinity.
        let scene = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.5],
            [0.0, 0.0, -1.0, 0.0],
        ];
        camera_drawn(scene);
        assert!(is_camera(scene));
        let mut other = scene;
        other[0][3] = 0.25;
        assert!(!is_camera(other));
    }

    #[test]
    fn the_picture_is_kept_once_between_the_scene_and_the_interface() {
        let next = |plain: &mut Plain, covers| plain.draws(covers);
        let mut plain = Plain::Undrawn;
        assert!(!next(&mut plain, false), "the scene is not there yet");
        assert!(!next(&mut plain, true), "the scene is being drawn");
        assert!(!next(&mut plain, true), "and worked on");
        assert!(next(&mut plain, false), "the interface comes next");
        assert!(!next(&mut plain, false), "it was asked for already");
    }

    #[test]
    fn modes_are_known_by_name() {
        assert_eq!(mode("native").expect("known").ratio, 1.0);
        assert_eq!(mode("performance").expect("known").ratio, 0.5);
        assert!(mode("quality").expect("known").ratio > mode("balanced").expect("known").ratio);
        assert!(mode("ultra").is_none());
    }

    #[test]
    fn the_status_says_what_cleans_up_the_scene() {
        let label = |upscaler, name| picture_label((upscaler, mode(name).expect("known")));
        assert_eq!(label(Family::Dlss, "native"), "DLAA");
        assert_eq!(label(Family::Dlss, "quality"), "Quality");
        assert_eq!(label(Family::Fsr, "native"), "FSR Native");
        assert_eq!(label(Family::Fsr, "performance"), "FSR Performance");
    }
}
