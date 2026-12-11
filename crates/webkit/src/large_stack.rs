//! Calls into GTK that need the stack room of a host main thread.

/// Run `f` on the calling thread: with `ROSEMARY_WEBKIT_LARGE_STACK` set, on
/// a fresh stack the size of a host main thread's.
///
/// GTK's Vulkan device enumeration can exhaust the smaller stacks an app's
/// fibers and Darwin threads run on. Web views run only on Linux hosts.
pub(crate) fn with_large_stack<T>(f: impl FnOnce() -> T) -> std::io::Result<T> {
    #[cfg(target_os = "linux")]
    {
        const LARGE_STACK_ENV: &str = "ROSEMARY_WEBKIT_LARGE_STACK";
        #[static_init::dynamic]
        static ENABLED: bool = std::env::var_os(LARGE_STACK_ENV).is_some_and(|value| value != "0");
        if *ENABLED {
            return linux::on_new_stack(f);
        }
    }
    Ok(f())
}

#[cfg(target_os = "linux")]
mod linux {
    use std::any::Any;
    use std::cell::Cell;
    use std::ffi::c_void;
    use std::mem::MaybeUninit;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

    /// What a host main thread usually gets (`RLIMIT_STACK`'s common default).
    const HOST_STACK_SIZE: usize = 8 * 1024 * 1024;

    /// A stack with an inaccessible guard page below it.
    struct Stack {
        base: *mut c_void,
        len: usize,
        stack: *mut c_void,
        stack_len: usize,
    }

    impl Stack {
        fn new() -> std::io::Result<Self> {
            // SAFETY: always safe to call.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            if page <= 0 {
                return Err(std::io::Error::last_os_error());
            }
            let guard = page as usize;
            let stack_len = HOST_STACK_SIZE.next_multiple_of(guard);
            let len = guard + stack_len;
            // SAFETY: a fresh anonymous reservation owned by this value.
            let base = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                    -1,
                    0,
                )
            };
            if base == libc::MAP_FAILED {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: inside the reservation; the page below stays the guard.
            let stack = unsafe { base.cast::<u8>().add(guard).cast() };
            // SAFETY: the stack part of the reservation made above.
            if unsafe { libc::mprotect(stack, stack_len, libc::PROT_READ | libc::PROT_WRITE) } != 0
            {
                let error = std::io::Error::last_os_error();
                // SAFETY: the reservation made above, not yet shared.
                unsafe { libc::munmap(base, len) };
                return Err(error);
            }
            Ok(Self {
                base,
                len,
                stack,
                stack_len,
            })
        }
    }

    impl Drop for Stack {
        fn drop(&mut self) {
            // SAFETY: this value owns the mapping, and nothing runs on it now.
            unsafe { libc::munmap(self.base, self.len) };
        }
    }

    /// The call `run_on_new_stack` makes; `makecontext` passes only `int`s.
    struct Task {
        invoke: unsafe fn(*mut c_void),
        context: *mut c_void,
    }

    thread_local! {
        static TASK: Cell<*mut Task> = const { Cell::new(std::ptr::null_mut()) };
    }

    extern "C" fn run_on_new_stack() {
        let task = TASK.with(Cell::get);
        if task.is_null() {
            std::process::abort();
        }
        // SAFETY: `on_new_stack` publishes a live task until this returns.
        unsafe { ((*task).invoke)((*task).context) };
    }

    struct Call<'a, T> {
        f: Option<Box<dyn FnOnce() -> T + 'a>>,
        result: MaybeUninit<Result<T, Box<dyn Any + Send>>>,
    }

    /// # Safety
    ///
    /// `context` points to the live `Call<T>` in `on_new_stack`.
    unsafe fn invoke<T>(context: *mut c_void) {
        // SAFETY: as the caller promises.
        let call = unsafe { &mut *context.cast::<Call<'_, T>>() };
        let f = call.f.take().expect("a task runs once");
        // A panic must not unwind across the context switch.
        call.result.write(catch_unwind(AssertUnwindSafe(f)));
    }

    pub(super) fn on_new_stack<T>(f: impl FnOnce() -> T) -> std::io::Result<T> {
        let stack = Stack::new()?;
        let mut caller = MaybeUninit::<libc::ucontext_t>::zeroed();
        let mut callee = MaybeUninit::<libc::ucontext_t>::zeroed();
        // SAFETY: fills the context the new stack starts from.
        if unsafe { libc::getcontext(callee.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: initialized above; the stack and `caller` outlive the switch.
        unsafe {
            let callee = callee.assume_init_mut();
            callee.uc_stack.ss_sp = stack.stack;
            callee.uc_stack.ss_size = stack.stack_len;
            callee.uc_stack.ss_flags = 0;
            callee.uc_link = caller.as_mut_ptr();
            libc::makecontext(callee, run_on_new_stack, 0);
        }

        let mut call: Call<'_, T> = Call {
            f: Some(Box::new(f)),
            result: MaybeUninit::uninit(),
        };
        let mut task = Task {
            invoke: invoke::<T>,
            context: (&raw mut call).cast(),
        };
        let previous = TASK.with(|active| active.replace(&raw mut task));
        // SAFETY: `swapcontext` fills `caller` before `callee` can return to it.
        let switched = unsafe { libc::swapcontext(caller.as_mut_ptr(), callee.as_ptr()) };
        TASK.with(|active| active.set(previous));
        if switched != 0 {
            return Err(std::io::Error::last_os_error());
        }
        // SAFETY: the task returned through `uc_link` after writing its result.
        match unsafe { call.result.assume_init_read() } {
            Ok(value) => Ok(value),
            Err(panic) => resume_unwind(panic),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[inline(never)]
        fn stack_marker() -> usize {
            let marker = 0u8;
            std::hint::black_box(&raw const marker) as usize
        }

        /// Touch `bytes` of stack, as a deep GTK call would.
        #[inline(never)]
        fn use_stack(bytes: usize) -> u8 {
            const FRAME: usize = 64 * 1024;
            let frame = std::hint::black_box([1u8; FRAME]);
            match bytes > FRAME {
                true => frame[0].wrapping_add(use_stack(bytes - FRAME)),
                false => frame[0],
            }
        }

        #[test]
        fn a_call_runs_on_another_stack_of_the_same_thread() {
            let thread = unsafe { libc::pthread_self() };
            let caller = stack_marker();
            let result = on_new_stack(|| {
                assert_eq!(unsafe { libc::pthread_self() }, thread);
                assert_ne!(stack_marker(), caller);
                42
            })
            .expect("switch stacks");
            assert_eq!(result, 42);
            assert_eq!(stack_marker(), caller);
        }

        #[test]
        fn a_call_from_a_small_stack_gets_host_main_thread_room() {
            const SMALL_STACK: usize = 256 * 1024;
            const DEEP: usize = 4 * 1024 * 1024;
            std::thread::Builder::new()
                .stack_size(SMALL_STACK)
                .spawn(|| on_new_stack(|| use_stack(DEEP)).expect("switch stacks"))
                .expect("start a small-stack thread")
                .join()
                .expect("the deep call fits");
        }

        #[test]
        fn a_call_can_switch_again_from_a_switched_stack() {
            let result = on_new_stack(|| {
                let outer = stack_marker();
                on_new_stack(|| {
                    assert_ne!(stack_marker(), outer);
                    42
                })
                .expect("switch again")
            })
            .expect("switch stacks");
            assert_eq!(result, 42);
        }

        #[test]
        fn a_panic_resumes_on_the_callers_stack() {
            let caught = catch_unwind(AssertUnwindSafe(|| {
                on_new_stack::<()>(|| panic!("test panic")).expect("switch stacks");
            }));
            assert!(caught.is_err());
        }
    }
}
