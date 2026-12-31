//! `ROSEMARY_METAL_RECORD_THREAD=1`: record encoders on the `metal:record`
//! thread, so a game that encodes on its main thread spends less of each frame
//! here. An encoder call keeps what it needs from the guest and queues the same
//! call. A commit takes its place in its queue on the guest's thread and is
//! made on the worker, after the calls before it. Anything else that waits, or
//! a commit that has to read host pages as they are then, stays on the guest's
//! thread and first waits for the queue.

use super::*;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::sync::Once;

use super::guest_state::GuestState;

use static_init::dynamic;

pub(super) fn enabled() -> bool {
    #[dynamic]
    static ON: bool =
        std::env::var_os("ROSEMARY_METAL_RECORD_THREAD").is_some_and(|value| value != "0");

    *ON
}

/// `ROSEMARY_METAL_RECORD_FEWER_RETAINS=1`: a call naming an object its
/// encoder's command buffer keeps already is queued without a hold. It halves
/// the retains, but measured no faster, so it is off unless asked for.
fn fewer_retains() -> bool {
    #[dynamic]
    static ON: bool =
        std::env::var_os("ROSEMARY_METAL_RECORD_FEWER_RETAINS").is_some_and(|value| value != "0");

    *ON
}

/// The words a queued call keeps inline. A call whose arguments take more is
/// boxed, which only the larger copies need.
const JOB_WORDS: usize = 10;

/// One queued call, kept inline so queueing it allocates nothing.
struct Job {
    data: MaybeUninit<[u64; JOB_WORDS]>,
    call: unsafe fn(*mut u8),
    discard: unsafe fn(*mut u8),
}

// SAFETY: built only from `Send` closures, in `Job::new`.
unsafe impl Send for Job {}

impl Job {
    fn new<F: FnOnce() + Send + 'static>(call: F) -> Self {
        if Self::fits::<F>() {
            Self::inline(call)
        } else {
            stats::count(Counter::RecordBoxed);
            Self::inline(Box::new(call))
        }
    }

    const fn fits<F>() -> bool {
        size_of::<F>() <= size_of::<[u64; JOB_WORDS]>() && align_of::<F>() <= align_of::<u64>()
    }

    fn inline<F: FnOnce() + Send + 'static>(call: F) -> Self {
        assert!(Self::fits::<F>());
        unsafe fn run<F: FnOnce()>(data: *mut u8) {
            // SAFETY: `data` holds an `F` that is read exactly once.
            unsafe { data.cast::<F>().read()() }
        }
        unsafe fn discard<F>(data: *mut u8) {
            // SAFETY: `data` holds an `F` that was never read.
            unsafe { data.cast::<F>().drop_in_place() }
        }
        let mut data = MaybeUninit::<[u64; JOB_WORDS]>::uninit();
        // SAFETY: `fits` checked the size and the alignment.
        unsafe { data.as_mut_ptr().cast::<F>().write(call) };
        Self {
            data,
            call: run::<F>,
            discard: discard::<F>,
        }
    }

    fn run(self) {
        let mut job = ManuallyDrop::new(self);
        // SAFETY: the call is read once, and `ManuallyDrop` keeps it from
        // being dropped again.
        unsafe { (job.call)(job.data.as_mut_ptr().cast()) }
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: a job dropped without running still owns its call.
        unsafe { (self.discard)(self.data.as_mut_ptr().cast()) }
    }
}

/// The objects a batch's calls name, each held once until every call of the
/// batch has been made, rather than once per call.
const RECENT_BITS: u32 = 6;
const RECENT: usize = 1 << RECENT_BITS;

/// The slot of `recent` an object's address goes in. Objects of one class sit
/// at addresses that share their low bits, so those alone would put every
/// encoder, or every buffer, in one slot.
fn recent_slot(address: usize) -> usize {
    (address as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) as usize >> (usize::BITS - RECENT_BITS)
}

/// A thread's calls as they go to the worker, with what keeps their objects
/// alive.
struct Batch {
    jobs: Vec<Job>,
    held: Vec<OwnedObjcRef>,
    /// Objects already in `held`, by address, to skip retaining them again.
    recent: [usize; RECENT],
}

impl Batch {
    const fn new() -> Self {
        Self {
            jobs: Vec::new(),
            held: Vec::new(),
            recent: [0; RECENT],
        }
    }

    fn holds(&self, address: usize) -> bool {
        self.recent[recent_slot(address)] == address
    }

    fn add(&mut self, address: usize, reference: OwnedObjcRef) {
        self.held.push(reference);
        self.recent[recent_slot(address)] = address;
    }

    /// Emptied for reuse, keeping what was allocated.
    fn clear(&mut self) {
        self.jobs.clear();
        self.held.clear();
        self.recent = [0; RECENT];
    }
}

/// Calls queued and calls made, counted so a wait can stop at the calls that
/// were queued when it began rather than at an empty queue another thread may
/// never leave empty.
struct Queue {
    batches: VecDeque<Batch>,
    /// Batches the worker has emptied, for the next thread that hands over.
    spare: Vec<Batch>,
    queued: u64,
    done: u64,
    /// Whether the worker is waiting for work, the only time it needs waking.
    asleep: bool,
    /// Threads waiting for calls to be made, the only time `IDLE` is notified.
    waiting: usize,
    /// Set as the process exits, after which nothing more is queued.
    closed: bool,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    batches: VecDeque::new(),
    spare: Vec::new(),
    queued: 0,
    done: 0,
    asleep: false,
    waiting: 0,
    closed: false,
});
static WORK: Condvar = Condvar::new();
static IDLE: Condvar = Condvar::new();
static WORKER: Once = Once::new();

/// How long exit waits for the worker to make what was queued before it.
const EXIT_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

/// Calls a thread collects before it hands them over: one handover, and at
/// most one wake of the worker, per this many calls rather than per call.
const BATCH: usize = 64;

/// Emptied batches kept for reuse: enough for every thread that encodes.
const SPARE_BATCHES: usize = 16;

/// This thread's calls not yet handed over. A thread that ends with some hands
/// them over then, so none is lost.
struct Pending(Batch);

impl Drop for Pending {
    fn drop(&mut self) {
        hand_over(std::mem::replace(&mut self.0, Batch::new()));
    }
}

thread_local! {
    static ON_WORKER: Cell<bool> = const { Cell::new(false) };
    static PENDING: RefCell<Pending> = const { RefCell::new(Pending(Batch::new())) };
}

/// Hold `object` until the calls queued with it have been made, and give its
/// address for a call to carry. On the worker a call runs at once, while its
/// caller still holds what it named.
fn hold_object(object: Id) -> usize {
    let address = object as usize;
    if address == 0 || ON_WORKER.get() {
        return address;
    }
    if !PENDING.with_borrow(|pending| pending.0.holds(address)) {
        stats::count(Counter::RecordHolds);
        // Retained outside the borrow: a retain can reach a guest's code.
        let reference = OwnedObjcRef::retain(object);
        PENDING.with_borrow_mut(|pending| pending.0.add(address, reference));
    }
    address
}

fn enqueue(job: Job) {
    // A queued call can release the last reference to an object whose
    // `-dealloc` queues or waits in turn. On the worker that call simply runs.
    if ON_WORKER.get() {
        job.run();
        return;
    }
    let full = PENDING.with_borrow_mut(|pending| {
        pending.0.jobs.push(job);
        pending.0.jobs.len() >= BATCH
    });
    if full {
        send();
    }
}

/// Hand this thread's calls to the worker now.
fn send() {
    let batch = PENDING.with_borrow_mut(|pending| {
        (!pending.0.jobs.is_empty()).then(|| std::mem::replace(&mut pending.0, Batch::new()))
    });
    if let Some(spare) = batch.and_then(hand_over) {
        PENDING.with_borrow_mut(|pending| pending.0 = spare);
    }
}

/// Queue `batch`, and give back an emptied one to collect the next calls in.
fn hand_over(batch: Batch) -> Option<Batch> {
    if batch.jobs.is_empty() {
        // What a batch holds is only for its calls.
        return None;
    }
    WORKER.call_once(|| {
        // Detached, like this crate's other workers: it runs for the life of
        // the process.
        std::thread::Builder::new()
            .name("metal:record".to_string())
            .spawn(worker)
            .expect("a thread to record Metal encoders on");
        // SAFETY: registers a function that lives as long as the process.
        if unsafe { libc::atexit(close_at_exit) } != 0 {
            gpu::trace("Metal recording: atexit registration failed");
        }
    });
    let mut queue = QUEUE.lock().expect("the recording queue");
    if queue.closed {
        // Its objects are the exiting process's to reclaim.
        std::mem::forget(batch);
        return None;
    }
    queue.queued += batch.jobs.len() as u64;
    queue.batches.push_back(batch);
    let spare = queue.spare.pop();
    let asleep = queue.asleep;
    drop(queue);
    if asleep {
        stats::count(Counter::RecordWakes);
        WORK.notify_one();
    }
    spare
}

/// Wait until every call queued so far has been made. Free when nothing is
/// queued, and free with the variable off.
pub(super) fn drain() {
    if !enabled() || ON_WORKER.get() {
        return;
    }
    send();
    wait();
}

fn wait() {
    let mut queue = QUEUE.lock().expect("the recording queue");
    let target = queue.queued;
    if queue.done >= target {
        return;
    }
    let start = stats::timer();
    queue.waiting += 1;
    while queue.done < target {
        queue = IDLE.wait(queue).expect("the recording queue");
    }
    queue.waiting -= 1;
    drop(queue);
    stats::finish_timer(Counter::RecordDrainMicros, start);
}

/// Have the worker out of the driver before `exit` runs the driver's own
/// handlers, which were registered when it was loaded and so run after this.
extern "C" fn close_at_exit() {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    queue.closed = true;
    if ON_WORKER.get() {
        return;
    }
    let target = queue.queued;
    queue.waiting += 1;
    let (mut queue, _) = IDLE
        .wait_timeout_while(queue, EXIT_WAIT, |queue| queue.done < target)
        .unwrap_or_else(|e| e.into_inner());
    queue.waiting -= 1;
}

fn worker() {
    // A panic here would leave every thread that waits for the queue waiting.
    struct Abort;
    impl Drop for Abort {
        fn drop(&mut self) {
            std::process::abort();
        }
    }
    let _abort = Abort;
    ON_WORKER.set(true);
    // The calls are this crate's own, but releasing what they held can reach a
    // guest's `-dealloc`, which reads Darwin's thread-local state.
    let _darwin = darwin::tls::DarwinThread::enter();
    loop {
        let mut batches = {
            let mut queue = QUEUE.lock().expect("the recording queue");
            while queue.batches.is_empty() {
                queue.asleep = true;
                queue = WORK.wait(queue).expect("the recording queue");
                queue.asleep = false;
            }
            std::mem::take(&mut queue.batches)
        };
        let mut count = 0;
        let pool = objc::arc::pool_push();
        for batch in &mut batches {
            count += batch.jobs.len() as u64;
            for job in batch.jobs.drain(..) {
                job.run();
            }
            // Released only now that every call naming them has been made.
            batch.clear();
        }
        objc::arc::pool_pop(pool);
        stats::add(Counter::RecordJobs, count);
        let mut queue = QUEUE.lock().expect("the recording queue");
        queue.done += count;
        let room = SPARE_BATCHES.saturating_sub(queue.spare.len());
        queue.spare.extend(batches.into_iter().take(room));
        let waiting = queue.waiting > 0;
        drop(queue);
        if waiting {
            IDLE.notify_all();
        }
    }
}

/// How an argument of an encoder's call crosses to the worker: an object as
/// its address, held with the batch until the call has been made unless the
/// encoder's command buffer keeps it already, anything else by value.
trait Carry: Sized {
    type Held: Send;
    fn hold(self, encoder: Id) -> Self::Held;
    fn get(held: &Self::Held) -> Self;
}

impl Carry for Id {
    type Held = usize;
    fn hold(self, encoder: Id) -> usize {
        if fewer_retains() && guest(encoder).is_kept(self) {
            return self as usize;
        }
        hold_object(self)
    }
    fn get(held: &usize) -> Id {
        *held as Id
    }
}

macro_rules! by_value {
    ($($type:ty),*) => {$(
        impl Carry for $type {
            type Held = $type;
            fn hold(self, _encoder: Id) -> $type {
                self
            }
            fn get(held: &$type) -> $type {
                *held
            }
        }
    )*};
}

by_value!(
    u32,
    u64,
    i64,
    f32,
    f64,
    MtlSize,
    MtlOrigin,
    Viewport,
    ScissorRect
);

/// What the guest's thread keeps of `encoder`.
fn guest<'a>(encoder: Id) -> &'a GuestState {
    // SAFETY: an encoder of this crate's.
    let object = unsafe { object::body_ref::<EncoderObject>(encoder) };
    if object.guest.get().is_null() {
        object.guest.set(Box::into_raw(Box::new(GuestState::new())));
    }
    // SAFETY: only the thread encoding touches it, `-endEncoding` included.
    unsafe { &*object.guest.get() }
}

/// A call that only sets again what the guest set last is not queued: the
/// worker would find nothing to change.
fn skipped(same: bool) -> bool {
    if same {
        stats::count(Counter::RecordSkipped);
    }
    same
}

/// A queued wrapper per method: the same signature, the same function called
/// on the worker. `sel` goes as an address because some of them branch on it.
/// `unless` names the check that finds the call changes nothing.
macro_rules! queued {
    ($($name:ident $(<$stage:ident>)? => $original:ident($($arg:ident: $type:ty),*)
        $(reads $source:ident)? $(keeps $kept:ident)? $(unless |$state:ident| $same:expr)?;)*) => {$(
        unsafe extern "C" fn $name $(<const $stage: usize>)? (receiver: Id, sel: Sel, $($arg: $type),*) {
            $(if skipped({ let $state = guest(receiver); $same }) {
                return;
            })?
            $(note_source(receiver, $source);)?
            $(let $arg = <$type as Carry>::hold($arg, receiver);)*
            $(if fewer_retains() {
                guest(receiver).note_kept($kept as Id);
            })?
            let receiver = hold_object(receiver);
            let sel = sel as usize;
            enqueue(Job::new(move || {
                // SAFETY: the call the guest made, with every object it named
                // still held.
                unsafe {
                    $original $(::<$stage>)? (receiver as Id, sel as Sel, $(<$type as Carry>::get(&$arg)),*)
                }
            }));
        }
    )*};
}

/// A wrapper per method that touches more than the recording: wait for the
/// queue, then make the call as before, on the guest's thread.
macro_rules! drained {
    ($($name:ident => $original:ident($($arg:ident: $type:ty),*) $(-> $return:ty)?;)*) => {$(
        unsafe extern "C" fn $name(receiver: Id, sel: Sel, $($arg: $type),*) $(-> $return)? {
            drain();
            // SAFETY: the guest's call, unchanged.
            unsafe { $original(receiver, sel, $($arg),*) }
        }
    )*};
}

queued! {
    end_encoding_queued => end_encoding();
    set_compute_pipeline_q => set_compute_pipeline(pipeline: Id) keeps pipeline
        unless |state| state.same_compute_pipeline(pipeline);
    set_render_pipeline_q => set_render_pipeline(pipeline: Id) keeps pipeline
        unless |state| state.same_render_pipeline(pipeline);
    set_depth_stencil_state_q => set_depth_stencil_state(depth: Id) keeps depth
        unless |state| state.same_depth_state(depth);
    set_stencil_reference_q => set_stencil_reference(value: u32)
        unless |state| state.same_stencil(value, value);
    set_stencil_references_q => set_stencil_references(front: u32, back: u32)
        unless |state| state.same_stencil(front, back);
    set_viewport_q => set_viewport(viewport: Viewport)
        unless |state| state.same_viewport(viewport);
    set_scissor_q => set_scissor(rect: ScissorRect)
        unless |state| state.same_scissor(rect);
    set_depth_bias_q => set_depth_bias(bias: f32, slope_scale: f32, clamp: f32)
        unless |state| state.same_depth_bias(bias, slope_scale, clamp);
    set_blend_color_q => set_blend_color(red: f32, green: f32, blue: f32, alpha: f32)
        unless |state| state.same_blend_color(red, green, blue, alpha);
    set_cull_mode_q => set_cull_mode(value: u64)
        unless |state| state.same_cull_mode(value);
    set_front_facing_winding_q => set_front_facing_winding(value: u64)
        unless |state| state.same_winding(value);
    set_triangle_fill_mode_q => set_triangle_fill_mode(value: u64)
        unless |state| state.same_fill_mode(value);
    set_depth_clip_mode_q => set_depth_clip_mode(value: u64)
        unless |state| state.same_depth_clip(value);
    order_after_earlier_passes_q => order_after_earlier_passes();
    set_visibility_result_mode_q => set_visibility_result_mode(mode: u64, offset: u64);
    memory_barrier_q => memory_barrier();
    dispatch_threadgroups_q => dispatch_threadgroups(groups: MtlSize, per_group: MtlSize);
    draw_primitives_q => draw_primitives(
        primitive: u64, vertex_start: u64, vertex_count: u64, instance_count: u64);
    draw_primitives_base_q => draw_primitives_base(
        primitive: u64, vertex_start: u64, vertex_count: u64, instance_count: u64,
        base_instance: u64);
    draw_primitives_once_q => draw_primitives_once(
        primitive: u64, vertex_start: u64, vertex_count: u64);
    draw_indexed_primitives_q => draw_indexed_primitives(
        primitive: u64, index_count: u64, index_type: u64, index_buffer: Id,
        index_offset: u64, instance_count: u64);
    draw_indexed_primitives_base_q => draw_indexed_primitives_base(
        primitive: u64, index_count: u64, index_type: u64, index_buffer: Id,
        index_offset: u64, instance_count: u64, base_vertex: i64, base_instance: u64);
    draw_indexed_primitives_once_q => draw_indexed_primitives_once(
        primitive: u64, index_count: u64, index_type: u64, index_buffer: Id,
        index_offset: u64);
    draw_primitives_indirect_q => draw_primitives_indirect(
        primitive: u64, indirect: Id, offset: u64);
    draw_indexed_primitives_indirect_q => draw_indexed_primitives_indirect(
        primitive: u64, index_type: u64, index_buffer: Id, index_offset: u64,
        indirect: Id, offset: u64);
    copy_buffer_to_buffer_q => copy_buffer_to_buffer(
        source: Id, source_offset: u64, destination: Id, destination_offset: u64, size: u64)
        reads source;
    copy_buffer_to_texture_q => copy_buffer_to_texture(
        source: Id, source_offset: u64, bytes_per_row: u64, bytes_per_image: u64,
        size: MtlSize, destination: Id, slice: u64, level: u64, origin: MtlOrigin)
        reads source;
    copy_buffer_to_texture_options_q => copy_buffer_to_texture_options(
        source: Id, source_offset: u64, bytes_per_row: u64, bytes_per_image: u64,
        size: MtlSize, destination: Id, slice: u64, level: u64, origin: MtlOrigin,
        options: u64)
        reads source;
    copy_texture_to_buffer_q => copy_texture_to_buffer(
        source: Id, slice: u64, level: u64, origin: MtlOrigin, size: MtlSize,
        destination: Id, destination_offset: u64, bytes_per_row: u64, bytes_per_image: u64);
    copy_texture_to_buffer_options_q => copy_texture_to_buffer_options(
        source: Id, slice: u64, level: u64, origin: MtlOrigin, size: MtlSize,
        destination: Id, destination_offset: u64, bytes_per_row: u64, bytes_per_image: u64,
        options: u64);
    copy_texture_to_texture_q => copy_texture_to_texture(
        source: Id, source_slice: u64, source_level: u64, source_origin: MtlOrigin,
        size: MtlSize, destination: Id, destination_slice: u64, destination_level: u64,
        destination_origin: MtlOrigin);
    generate_mipmaps_q => generate_mipmaps(texture: Id);
    synchronize_resource_q => synchronize_resource(resource: Id);
    set_buffer_q<STAGE> => set_buffer(buffer: Id, offset: u64, index: u64) keeps buffer
        unless |state| state.same_buffer(STAGE, buffer, offset, index);
    set_buffer_offset_q<STAGE> => set_buffer_offset(offset: u64, index: u64)
        unless |state| state.same_buffer_offset(STAGE, offset, index);
    set_texture_q<STAGE> => set_texture(texture: Id, index: u64) keeps texture
        unless |state| state.same_texture(STAGE, texture, index);
    set_sampler_q<STAGE> => set_sampler(sampler: Id, index: u64) keeps sampler
        unless |state| state.same_sampler(STAGE, sampler, index);
}

drained! {
    commit_d => commit();
    encode_signal_event_d => encode_signal_event(event: Id, value: u64);
    encode_wait_for_event_d => encode_wait_for_event(event: Id, value: u64);
    new_parallel_encoder_d => new_parallel_encoder(descriptor: Id) -> Id;
    new_sub_encoder_d => new_sub_encoder() -> Id;
    end_parallel_encoding_d => end_parallel_encoding();
    parallel_dealloc_d => parallel_dealloc();
}

/// A blit given `source` may copy its host pages as they are at commit, which
/// a commit made on the worker would read too late.
fn note_source(encoder: Id, source: Id) {
    if encoder.is_null() || source.is_null() {
        return;
    }
    // SAFETY: only buffers of this crate's reach a blit encoder.
    let buffer = unsafe { object::body_ref::<Buffer>(source) };
    if buffer.device_copy().is_some() || buffer.host_pages().is_none() {
        return;
    }
    // SAFETY: an encoder of this crate's, and the command buffer it holds.
    let command_buffer = unsafe { object::body_ref::<EncoderObject>(encoder) }.command_buffer;
    unsafe { object::body_ref::<CommandBuffer>(command_buffer) }
        .host_page_copies
        .store(true, Ordering::Release);
}

/// `-commit`: the command buffer takes its place in its queue and becomes
/// committed now, and what the CPU wrote to managed buffers is read now. The
/// rest is made on the worker, after the calls queued before it.
unsafe extern "C" fn commit_q(receiver: Id, sel: Sel) {
    // SAFETY: a command buffer of this crate's.
    let command = unsafe { object::body_ref::<CommandBuffer>(receiver) };
    if command.host_page_copies.load(Ordering::Acquire) {
        // SAFETY: the guest's call, as before.
        return unsafe { commit_d(receiver, sel) };
    }
    // SAFETY: the guest's command buffer.
    unsafe { super::queue::enqueue(receiver, sel) };
    if !command.completion.commit() {
        return;
    }
    let copied = copy_modified(command.gpu);
    let receiver = hold_object(receiver);
    let sel = sel as usize;
    enqueue(Job::new(move || {
        // SAFETY: the command buffer the guest committed, still held.
        unsafe { commit_copied(receiver as Id, sel as Sel, copied) }
    }));
    send();
}

/// `-addScheduledHandler:` and `-addCompletedHandler:`: the block is copied
/// now, off the guest's stack, and added after the calls queued before it.
unsafe extern "C" fn add_handler_q(receiver: Id, sel: Sel, block: Id) {
    // SAFETY: the guest's block and selector.
    let Some((scheduled, block)) = (unsafe { copy_handler(sel, block) }) else {
        return;
    };
    let receiver = hold_object(receiver);
    enqueue(Job::new(move || {
        push_handler(receiver as Id, scheduled, block)
    }));
    // Another thread may commit the command buffer next.
    send();
}

/// `-presentDrawable:`: the drawable is taken from its layer now, as before,
/// and presented once the work queued before it is done.
unsafe extern "C" fn present_drawable_q(receiver: Id, _sel: Sel, drawable: Id) {
    if drawable.is_null() || !crate::present::submit(drawable) {
        return;
    }
    queue_present(receiver, drawable);
}

/// `-presentDrawable:atTime:` and `-presentDrawable:afterMinimumDuration:`:
/// the timing is given to the drawable now, as the untimed form takes it.
fn present_drawable_timed_q(receiver: Id, drawable: Id, timing: crate::present::Timing) {
    if drawable.is_null() || !crate::present::submit_timed(drawable, timing) {
        return;
    }
    queue_present(receiver, drawable);
}

fn queue_present(receiver: Id, drawable: Id) {
    let drawable = OwnedObjcRef::retain(drawable);
    let receiver = hold_object(receiver);
    enqueue(Job::new(move || push_present(receiver as Id, drawable)));
    send();
}

unsafe extern "C" fn present_drawable_at_time_q(receiver: Id, _sel: Sel, drawable: Id, at: f64) {
    present_drawable_timed_q(receiver, drawable, crate::present::Timing::At(at));
}

unsafe extern "C" fn present_drawable_after_minimum_duration_q(
    receiver: Id,
    _sel: Sel,
    drawable: Id,
    duration: f64,
) {
    present_drawable_timed_q(
        receiver,
        drawable,
        crate::present::Timing::AfterMinimumDuration(duration),
    );
}

/// A compute encoder is made now, and the barrier over the work before it is
/// recorded on the worker, after that work.
fn queue_compute_encoder(receiver: Id, concurrent: bool) -> Id {
    let encoder = compute_encoder(receiver, concurrent);
    if !encoder.is_null() {
        let receiver = hold_object(receiver);
        enqueue(Job::new(move || order_after_earlier_work(receiver as Id)));
        // A guest may make the encoder on one thread and encode on another.
        send();
    }
    encoder
}

unsafe extern "C" fn new_compute_encoder_q(receiver: Id, _sel: Sel) -> Id {
    queue_compute_encoder(receiver, false)
}

unsafe extern "C" fn new_compute_encoder_with_dispatch_type_q(
    receiver: Id,
    _sel: Sel,
    dispatch_type: u64,
) -> Id {
    queue_compute_encoder(receiver, is_concurrent(dispatch_type))
}

/// `-endEncoding`: the encoder's calls go to the worker together, so another
/// thread that uses the command buffer next finds them ahead of its own.
unsafe extern "C" fn end_encoding_q(receiver: Id, sel: Sel) {
    // SAFETY: the guest's encoder, on the thread encoding with it.
    unsafe {
        object::body_ref::<EncoderObject>(receiver).end_guest();
        end_encoding_queued(receiver, sel);
    }
    send();
}

/// `-setBytes:` and its per-stage spellings: the bytes are copied now, as Metal
/// copies them. A call the original would refuse goes with a null pointer, so
/// the refusal is still traced.
unsafe extern "C" fn set_bytes_q<const STAGE: usize>(
    receiver: Id,
    sel: Sel,
    bytes: *const u8,
    length: u64,
    index: u64,
) {
    guest(receiver).forget_buffers(STAGE, index, 1);
    let receiver = hold_object(receiver);
    let sel = sel as usize;
    let valid = !bytes.is_null() && length > 0 && length <= SET_BYTES_LIMIT;
    // SAFETY: the guest promised `length` readable bytes.
    let copy =
        valid.then(|| unsafe { std::slice::from_raw_parts(bytes, length as usize) }.to_vec());
    enqueue(Job::new(move || {
        let bytes = copy.as_ref().map_or(std::ptr::null(), |copy| copy.as_ptr());
        // SAFETY: the guest's call, with its bytes copied.
        unsafe { set_bytes::<STAGE>(receiver as Id, sel as Sel, bytes, length, index) }
    }));
}

/// A guest's array of `count` values, copied now, or `None` for a null array or
/// a count the call would refuse: the call then goes with a null pointer and
/// the count, so the refusal is still traced.
///
/// # Safety
///
/// `values` is null or points at `count` values.
unsafe fn copy_counted<T: Copy>(values: *const T, count: u64) -> Option<Vec<T>> {
    let valid = !values.is_null() && count > 0 && count <= u64::from(MAX_VIEWPORTS);
    // SAFETY: the caller's promise, for a count within the limit.
    valid.then(|| unsafe { std::slice::from_raw_parts(values, count as usize) }.to_vec())
}

unsafe extern "C" fn set_viewports_q(
    receiver: Id,
    sel: Sel,
    viewports: *const Viewport,
    count: u64,
) {
    guest(receiver).forget_viewport();
    let receiver = hold_object(receiver);
    let sel = sel as usize;
    // SAFETY: the guest's array, `count` long.
    let copy = unsafe { copy_counted(viewports, count) };
    enqueue(Job::new(move || {
        // SAFETY: the guest's call, with a copy of its array.
        unsafe { set_viewports(receiver as Id, sel as Sel, pointer_of(&copy), count) }
    }));
}

unsafe extern "C" fn set_scissors_q(
    receiver: Id,
    sel: Sel,
    rectangles: *const ScissorRect,
    count: u64,
) {
    guest(receiver).forget_scissor();
    let receiver = hold_object(receiver);
    let sel = sel as usize;
    // SAFETY: the guest's array, `count` long.
    let copy = unsafe { copy_counted(rectangles, count) };
    enqueue(Job::new(move || {
        // SAFETY: the guest's call, with a copy of its array.
        unsafe { set_scissors(receiver as Id, sel as Sel, pointer_of(&copy), count) }
    }));
}

/// The objects of a ranged setter, held, or `None` for a null array.
///
/// # Safety
///
/// `objects` is null or points at `range.length` objects.
unsafe fn hold_range(objects: *const Id, range: NsRange) -> Option<Vec<OwnedObjcRef>> {
    if objects.is_null() {
        return None;
    }
    // SAFETY: the caller's promise.
    let objects = unsafe { std::slice::from_raw_parts(objects, range.length as usize) };
    Some(
        objects
            .iter()
            .map(|&object| OwnedObjcRef::retain(object))
            .collect(),
    )
}

fn ids(held: &Option<Vec<OwnedObjcRef>>) -> Option<Vec<Id>> {
    held.as_ref()
        .map(|held| held.iter().map(OwnedObjcRef::as_id).collect())
}

fn pointer_of<T>(values: &Option<Vec<T>>) -> *const T {
    values
        .as_ref()
        .map_or(std::ptr::null(), |values| values.as_ptr())
}

unsafe extern "C" fn set_buffers_q<const STAGE: usize>(
    receiver: Id,
    sel: Sel,
    buffers: *const Id,
    offsets: *const u64,
    range: NsRange,
) {
    guest(receiver).forget_buffers(STAGE, range.location, range.length);
    let receiver = hold_object(receiver);
    let sel = sel as usize;
    // SAFETY: the guest's arrays, `range.length` long.
    let held = unsafe { hold_range(buffers, range) };
    let offsets = (!offsets.is_null())
        .then(|| unsafe { std::slice::from_raw_parts(offsets, range.length as usize) }.to_vec());
    enqueue(Job::new(move || {
        let buffers = ids(&held);
        // SAFETY: the guest's call, with copies of its arrays.
        unsafe {
            set_buffers::<STAGE>(
                receiver as Id,
                sel as Sel,
                pointer_of(&buffers),
                pointer_of(&offsets),
                range,
            )
        }
    }));
}

type RangedSetter = unsafe extern "C" fn(Id, Sel, *const Id, NsRange);

/// `-setTextures:withRange:`, `-setSamplerStates:withRange:` and their
/// per-stage spellings, which share a shape.
unsafe fn queue_ranged(
    receiver: Id,
    sel: Sel,
    objects: *const Id,
    range: NsRange,
    setter: RangedSetter,
) {
    let receiver = hold_object(receiver);
    let sel = sel as usize;
    // SAFETY: the guest's array, `range.length` long.
    let held = unsafe { hold_range(objects, range) };
    enqueue(Job::new(move || {
        let objects = ids(&held);
        // SAFETY: the guest's call, with a copy of its array.
        unsafe { setter(receiver as Id, sel as Sel, pointer_of(&objects), range) }
    }));
}

unsafe extern "C" fn set_textures_q<const STAGE: usize>(
    receiver: Id,
    sel: Sel,
    textures: *const Id,
    range: NsRange,
) {
    guest(receiver).forget_textures(STAGE, range.location, range.length);
    unsafe { queue_ranged(receiver, sel, textures, range, set_textures::<STAGE>) }
}

unsafe extern "C" fn set_samplers_q<const STAGE: usize>(
    receiver: Id,
    sel: Sel,
    samplers: *const Id,
    range: NsRange,
) {
    guest(receiver).forget_samplers(STAGE, range.location, range.length);
    unsafe { queue_ranged(receiver, sel, samplers, range, set_samplers::<STAGE>) }
}

/// A render pass descriptor as it was when the encoder was made: a guest
/// reuses its descriptor, changing it for the next pass right away.
struct PassSnapshot(RenderPassDescriptor);

// SAFETY: the objects it names travel with it as held references, and nothing
// else reads them until the worker begins the pass.
unsafe impl Send for PassSnapshot {}

fn snapshot(descriptor: &RenderPassDescriptor) -> (PassSnapshot, Vec<OwnedObjcRef>) {
    let mut held = Vec::new();
    let attachments = descriptor
        .colors
        .iter()
        .chain([&descriptor.depth, &descriptor.stencil]);
    for attachment in attachments {
        held.push(OwnedObjcRef::retain(attachment.texture));
        held.push(OwnedObjcRef::retain(attachment.resolve_texture));
    }
    held.push(OwnedObjcRef::retain(descriptor.visibility_result_buffer));
    let copy = RenderPassDescriptor {
        colors: descriptor.colors,
        depth: descriptor.depth,
        stencil: descriptor.stencil,
        // The element objects belong to the guest's descriptor.
        color_objects: std::ptr::null_mut(),
        depth_object: std::ptr::null_mut(),
        stencil_object: std::ptr::null_mut(),
        visibility_result_buffer: descriptor.visibility_result_buffer,
        visibility_result_type: descriptor.visibility_result_type,
        render_target_array_length: descriptor.render_target_array_length,
    };
    (PassSnapshot(copy), held)
}

/// `-renderCommandEncoderWithDescriptor:`: the encoder is made now, as before,
/// and its pass begun on the worker from a snapshot of the descriptor.
unsafe extern "C" fn new_render_encoder_q(receiver: Id, _sel: Sel, descriptor: Id) -> Id {
    if descriptor.is_null() {
        return std::ptr::null_mut();
    }
    let encoder = new_encoder(receiver, Kind::Render);
    if encoder.is_null() {
        return encoder;
    }
    // SAFETY: `MTLRenderPassDescriptor` is this crate's class.
    let described = unsafe { object::body::<RenderPassDescriptor>(descriptor) };
    let (pass, held) = snapshot(described);
    let encoder_held = OwnedObjcRef::retain(encoder);
    enqueue(Job::new(move || {
        let (pass, _held) = (pass, held);
        begin_render_pass(encoder_held.as_id(), &pass.0, false);
    }));
    // A guest may make the encoder on one thread and encode on another.
    send();
    encoder
}

/// Swap in the wrappers. Called once, after every class has its methods.
pub(super) fn install() {
    let replace = |class: &'static objc::class::Class, selector: &str, wrapper: *const c_void| {
        let Some(method) = class.own_method(objc::sel::get(selector)) else {
            panic!("{selector} was never registered");
        };
        method.set_implementation(wrapper);
    };
    let encoder = objc::class::lookup(c"RosemaryMTLCommandEncoder").expect("registered");
    let command = objc::class::lookup(c"RosemaryMTLCommandBuffer").expect("registered");
    let parallel =
        objc::class::lookup(c"RosemaryMTLParallelRenderCommandEncoder").expect("registered");

    let queued: &[(&str, *const c_void)] = &[
        ("endEncoding", end_encoding_q as *const c_void),
        (
            "setComputePipelineState:",
            set_compute_pipeline_q as *const c_void,
        ),
        (
            "setRenderPipelineState:",
            set_render_pipeline_q as *const c_void,
        ),
        (
            "setDepthStencilState:",
            set_depth_stencil_state_q as *const c_void,
        ),
        (
            "setStencilReferenceValue:",
            set_stencil_reference_q as *const c_void,
        ),
        (
            "setStencilFrontReferenceValue:backReferenceValue:",
            set_stencil_references_q as *const c_void,
        ),
        ("setViewport:", set_viewport_q as *const c_void),
        ("setScissorRect:", set_scissor_q as *const c_void),
        (
            "setDepthBias:slopeScale:clamp:",
            set_depth_bias_q as *const c_void,
        ),
        (
            "setBlendColorRed:green:blue:alpha:",
            set_blend_color_q as *const c_void,
        ),
        ("setCullMode:", set_cull_mode_q as *const c_void),
        (
            "setFrontFacingWinding:",
            set_front_facing_winding_q as *const c_void,
        ),
        (
            "setTriangleFillMode:",
            set_triangle_fill_mode_q as *const c_void,
        ),
        ("setDepthClipMode:", set_depth_clip_mode_q as *const c_void),
        ("setViewports:count:", set_viewports_q as *const c_void),
        ("setScissorRects:count:", set_scissors_q as *const c_void),
        // A resource, heap or fence an encoder names orders it after earlier
        // passes: state of the encoder's, so it keeps its place in the queue.
        (
            "useResource:usage:",
            order_after_earlier_passes_q as *const c_void,
        ),
        (
            "useResource:usage:stages:",
            order_after_earlier_passes_q as *const c_void,
        ),
        ("useHeap:", order_after_earlier_passes_q as *const c_void),
        (
            "waitForFence:",
            order_after_earlier_passes_q as *const c_void,
        ),
        (
            "waitForFence:beforeStages:",
            order_after_earlier_passes_q as *const c_void,
        ),
        (
            "setVisibilityResultMode:offset:",
            set_visibility_result_mode_q as *const c_void,
        ),
        ("memoryBarrierWithScope:", memory_barrier_q as *const c_void),
        (
            "memoryBarrierWithScope:afterStages:beforeStages:",
            memory_barrier_q as *const c_void,
        ),
        (
            "memoryBarrierWithResources:count:",
            memory_barrier_q as *const c_void,
        ),
        (
            "memoryBarrierWithResources:count:afterStages:beforeStages:",
            memory_barrier_q as *const c_void,
        ),
        (
            "dispatchThreadgroups:threadsPerThreadgroup:",
            dispatch_threadgroups_q as *const c_void,
        ),
        (
            "dispatchThreads:threadsPerThreadgroup:",
            dispatch_threadgroups_q as *const c_void,
        ),
        (
            "drawPrimitives:vertexStart:vertexCount:instanceCount:",
            draw_primitives_q as *const c_void,
        ),
        (
            "drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:",
            draw_primitives_base_q as *const c_void,
        ),
        (
            "drawPrimitives:vertexStart:vertexCount:",
            draw_primitives_once_q as *const c_void,
        ),
        (
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:",
            draw_indexed_primitives_q as *const c_void,
        ),
        (
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:",
            draw_indexed_primitives_base_q as *const c_void,
        ),
        (
            "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
            draw_indexed_primitives_once_q as *const c_void,
        ),
        (
            "drawPrimitives:indirectBuffer:indirectBufferOffset:",
            draw_primitives_indirect_q as *const c_void,
        ),
        (
            "drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:",
            draw_indexed_primitives_indirect_q as *const c_void,
        ),
        (
            "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:",
            copy_buffer_to_buffer_q as *const c_void,
        ),
        (
            "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
            copy_buffer_to_texture_q as *const c_void,
        ),
        (
            "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:options:",
            copy_buffer_to_texture_options_q as *const c_void,
        ),
        (
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:",
            copy_texture_to_buffer_q as *const c_void,
        ),
        (
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:",
            copy_texture_to_buffer_options_q as *const c_void,
        ),
        (
            "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
            copy_texture_to_texture_q as *const c_void,
        ),
        (
            "generateMipmapsForTexture:",
            generate_mipmaps_q as *const c_void,
        ),
        (
            "synchronizeResource:",
            synchronize_resource_q as *const c_void,
        ),
    ];
    for &(selector, wrapper) in queued {
        replace(encoder, selector, wrapper);
    }

    macro_rules! per_stage {
        ($($compute:literal, $vertex:literal, $fragment:literal => $wrapper:ident;)*) => {$(
            replace(encoder, $compute, $wrapper::<COMPUTE> as *const c_void);
            replace(encoder, $vertex, $wrapper::<VERTEX> as *const c_void);
            replace(encoder, $fragment, $wrapper::<FRAGMENT> as *const c_void);
        )*};
    }
    per_stage! {
        "setBuffer:offset:atIndex:", "setVertexBuffer:offset:atIndex:",
            "setFragmentBuffer:offset:atIndex:" => set_buffer_q;
        "setBytes:length:atIndex:", "setVertexBytes:length:atIndex:",
            "setFragmentBytes:length:atIndex:" => set_bytes_q;
        "setBufferOffset:atIndex:", "setVertexBufferOffset:atIndex:",
            "setFragmentBufferOffset:atIndex:" => set_buffer_offset_q;
        "setTexture:atIndex:", "setVertexTexture:atIndex:",
            "setFragmentTexture:atIndex:" => set_texture_q;
        "setSamplerState:atIndex:", "setVertexSamplerState:atIndex:",
            "setFragmentSamplerState:atIndex:" => set_sampler_q;
        "setBuffers:offsets:withRange:", "setVertexBuffers:offsets:withRange:",
            "setFragmentBuffers:offsets:withRange:" => set_buffers_q;
        "setTextures:withRange:", "setVertexTextures:withRange:",
            "setFragmentTextures:withRange:" => set_textures_q;
        "setSamplerStates:withRange:", "setVertexSamplerStates:withRange:",
            "setFragmentSamplerStates:withRange:" => set_samplers_q;
    }

    replace(
        command,
        "renderCommandEncoderWithDescriptor:",
        new_render_encoder_q as *const c_void,
    );
    replace(
        command,
        "parallelRenderCommandEncoderWithDescriptor:",
        new_parallel_encoder_d as *const c_void,
    );
    replace(
        command,
        "computeCommandEncoder",
        new_compute_encoder_q as *const c_void,
    );
    replace(
        command,
        "computeCommandEncoderWithDispatchType:",
        new_compute_encoder_with_dispatch_type_q as *const c_void,
    );
    replace(command, "commit", commit_q as *const c_void);
    replace(
        command,
        "addScheduledHandler:",
        add_handler_q as *const c_void,
    );
    replace(
        command,
        "addCompletedHandler:",
        add_handler_q as *const c_void,
    );
    replace(
        command,
        "presentDrawable:",
        present_drawable_q as *const c_void,
    );
    replace(
        command,
        "presentDrawable:atTime:",
        present_drawable_at_time_q as *const c_void,
    );
    replace(
        command,
        "presentDrawable:afterMinimumDuration:",
        present_drawable_after_minimum_duration_q as *const c_void,
    );
    replace(
        command,
        "encodeSignalEvent:value:",
        encode_signal_event_d as *const c_void,
    );
    replace(
        command,
        "encodeWaitForEvent:value:",
        encode_wait_for_event_d as *const c_void,
    );

    replace(
        parallel,
        "renderCommandEncoder",
        new_sub_encoder_d as *const c_void,
    );
    replace(
        parallel,
        "endEncoding",
        end_parallel_encoding_d as *const c_void,
    );
    replace(parallel, "dealloc", parallel_dealloc_d as *const c_void);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Counted(Arc<AtomicUsize>);

    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn check_job<const WORDS: usize>() {
        let (calls, drops) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let make = || {
            let (calls, counted, padding) = (calls.clone(), Counted(drops.clone()), [1u64; WORDS]);
            Job::new(move || {
                let _counted = counted;
                calls.fetch_add(
                    padding.iter().sum::<u64>() as usize / WORDS,
                    Ordering::SeqCst,
                );
            })
        };
        make().run();
        assert_eq!(
            (calls.load(Ordering::SeqCst), drops.load(Ordering::SeqCst)),
            (1, 1)
        );
        drop(make());
        assert_eq!(
            (calls.load(Ordering::SeqCst), drops.load(Ordering::SeqCst)),
            (1, 2)
        );
    }

    #[test]
    fn a_queued_job_runs_once_and_drops_what_it_captured() {
        check_job::<2>();
    }

    #[test]
    fn a_job_too_large_for_its_slot_still_runs() {
        assert!(!Job::fits::<[u64; JOB_WORDS + 1]>());
        check_job::<{ JOB_WORDS * 2 }>();
    }

    #[test]
    fn objects_at_aligned_addresses_spread_over_the_recent_slots() {
        for stride in [0x100, 0x1000, 0x4000] {
            let slots: std::collections::HashSet<_> =
                (1..=16).map(|at| recent_slot(at * stride)).collect();
            assert!(
                slots.len() >= 12,
                "stride {stride:#x}: {} slots",
                slots.len()
            );
        }
    }

    #[test]
    fn a_batch_holds_each_object_once_until_its_calls_are_made() {
        objc::bootstrap();
        let object = objc::object::create_instance(objc::class::lookup(c"NSObject").unwrap(), 0);
        let seen = Arc::new(Mutex::new(Vec::new()));
        for _ in 0..3 {
            let address = hold_object(object);
            let seen = seen.clone();
            enqueue(Job::new(move || {
                let count = objc::arc::retain_count(address as Id);
                seen.lock().unwrap().push(count);
            }));
        }
        send();
        wait();
        assert_eq!(*seen.lock().unwrap(), [2, 2, 2]);
        assert_eq!(objc::arc::retain_count(object), 1);
        objc::arc::release(object);
    }

    /// How long a queued call keeps the worker busy, to see who waits for it.
    const SLOW_CALL: std::time::Duration = std::time::Duration::from_millis(50);

    /// Set in the child that `a_panic_on_the_worker_ends_the_process` starts.
    const PANIC_CHILD: &str = "ROSEMARY_TEST_RECORD_PANIC";

    #[test]
    fn a_panic_on_the_worker_ends_the_process() {
        const LIMIT: std::time::Duration = std::time::Duration::from_secs(20);
        if std::env::var_os(PANIC_CHILD).is_some() {
            enqueue(Job::new(|| panic!("a call that fails on the worker")));
            send();
            wait();
            return;
        }
        let name = std::thread::current()
            .name()
            .expect("a libtest thread")
            .to_owned();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--test-threads=1"])
            .env(PANIC_CHILD, "1")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("start the test in its own process");
        let start = std::time::Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if start.elapsed() > LIMIT {
                let _ = child.kill();
                panic!("the process waited for a worker that had panicked");
            }
            std::thread::sleep(SLOW_CALL);
        };
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(status.signal(), Some(libc::SIGABRT));
    }

    #[test]
    fn a_drawable_presented_by_hand_follows_the_calls_queued_before_it() {
        if !sdl3::isolated::run_here_with_env(&[("ROSEMARY_METAL_RECORD_THREAD", "1")]) {
            return;
        }
        let made = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = made.clone();
        enqueue(Job::new(move || {
            std::thread::sleep(SLOW_CALL);
            flag.store(true, Ordering::SeqCst);
        }));
        // A drawable no layer vended is not presented, but still waits.
        let drawable = std::ptr::dangling_mut::<u8>().cast();
        // SAFETY: an address the drawable cache only compares.
        unsafe { crate::present::drawable_present(drawable, objc::sel::get("present")) };
        assert!(made.load(Ordering::SeqCst));
    }
}
