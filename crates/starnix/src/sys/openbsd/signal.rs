use core::ffi::{c_int, c_void};

use crate::signal::{Code, Context};

pub const SIGEMT: Option<c_int> = Some(libc::SIGEMT);
pub const SIGINFO: Option<c_int> = Some(libc::SIGINFO);
/// OpenBSD reports `kill` as `SI_USER`, so a kernel code has no sender.
pub const KERNEL_CODE_HAS_SENDER: bool = false;

// `<sys/siginfo.h>`.
const SI_USER: c_int = 0;
const SI_LWP: c_int = -1;
const SI_QUEUE: c_int = -2;
const SI_TIMER: c_int = -3;
const SI_NOINFO: c_int = 32767;

const ILL: [Code; 8] = [
    Code::IllegalOpcode,
    Code::IllegalOperand,
    Code::IllegalAddressing,
    Code::IllegalTrap,
    Code::PrivilegedOpcode,
    Code::PrivilegedRegister,
    Code::Coprocessor,
    Code::BadStack,
];

// Divide first, as on Linux.
const FPE: [Code; 8] = [
    Code::IntegerDivide,
    Code::IntegerOverflow,
    Code::FloatDivide,
    Code::FloatOverflow,
    Code::FloatUnderflow,
    Code::FloatInexact,
    Code::FloatInvalid,
    Code::FloatSubscript,
];

pub fn code(signo: c_int, code: c_int) -> Code {
    match code {
        SI_USER => Code::User,
        SI_LWP => Code::Thread,
        SI_QUEUE => Code::Queue,
        SI_TIMER => Code::Timer,
        SI_NOINFO => Code::Kernel,
        _ => crate::signal::by_signal(signo, code, &ILL, &FPE),
    }
}

#[cfg(target_arch = "x86_64")]
mod machine {
    use super::*;
    use crate::signal::Machine;

    fn gpr(sc: &mut libc::sigcontext) -> [&mut libc::c_long; 16] {
        [
            &mut sc.sc_rax,
            &mut sc.sc_rcx,
            &mut sc.sc_rdx,
            &mut sc.sc_rbx,
            &mut sc.sc_rsp,
            &mut sc.sc_rbp,
            &mut sc.sc_rsi,
            &mut sc.sc_rdi,
            &mut sc.sc_r8,
            &mut sc.sc_r9,
            &mut sc.sc_r10,
            &mut sc.sc_r11,
            &mut sc.sc_r12,
            &mut sc.sc_r13,
            &mut sc.sc_r14,
            &mut sc.sc_r15,
        ]
    }

    /// The handler's own alternate stack, which the context does not carry.
    fn stack() -> libc::stack_t {
        // SAFETY: a null new stack only reads the current one.
        unsafe {
            let mut stack: libc::stack_t = core::mem::zeroed();
            libc::sigaltstack(core::ptr::null(), &mut stack);
            stack
        }
    }

    /// FIXME (ACCURACY): the context has no fault address; it is in the
    /// `siginfo_t`, which this function is not given.
    pub unsafe fn context(raw: *const c_void) -> Option<Context> {
        // SAFETY: the caller's live `sigcontext`; copied so `gpr` can borrow it.
        let mut sc = unsafe { raw.cast::<libc::sigcontext>().read() };
        let fxsave = (!sc.sc_fpstate.is_null()).then(|| {
            // SAFETY: `sc_fpstate` points at the 512-byte `FXSAVE` image.
            unsafe { sc.sc_fpstate.cast::<[u8; 512]>().read_unaligned() }
        });
        Some(Context {
            machine: Machine {
                gpr: gpr(&mut sc).map(|r| *r as u64),
                rip: sc.sc_rip as u64,
                rflags: sc.sc_rflags as u64,
                cs: sc.sc_cs as u16,
                fs: sc.sc_fs as u16,
                gs: sc.sc_gs as u16,
                trapno: sc.sc_trapno as u32,
                err: sc.sc_err as u64,
                fault_address: 0,
                fxsave,
            },
            mask: sc.sc_mask as libc::sigset_t,
            stack: stack(),
        })
    }

    pub unsafe fn set_context(raw: *mut c_void, context: &Context) {
        // SAFETY: the caller's live `sigcontext`.
        let sc = unsafe { &mut *raw.cast::<libc::sigcontext>() };
        let machine = &context.machine;
        for (slot, value) in gpr(sc).into_iter().zip(machine.gpr) {
            *slot = value as libc::c_long;
        }
        sc.sc_rip = machine.rip as libc::c_long;
        sc.sc_rflags = machine.rflags as libc::c_long;
        if let Some(fxsave) = machine.fxsave
            && !sc.sc_fpstate.is_null()
        {
            // SAFETY: as in `context`.
            unsafe { sc.sc_fpstate.cast::<[u8; 512]>().write_unaligned(fxsave) };
        }
        sc.sc_mask = context.mask as c_int;
    }
}

#[cfg(not(target_arch = "x86_64"))]
mod machine {
    use super::*;

    pub unsafe fn context(_: *const c_void) -> Option<Context> {
        None
    }

    pub unsafe fn set_context(_: *mut c_void, _: &Context) {}
}

pub use machine::{context, set_context};

pub fn private_signal(_index: u8) -> Option<c_int> {
    None
}

unsafe extern "C" {
    /// `<signal.h>`: a signal to a thread of this process.
    fn thrkill(tid: libc::pid_t, signo: c_int, tcb: *mut c_void) -> c_int;
}

pub fn send_to_thread(tid: i32, signo: c_int) -> std::io::Result<()> {
    // SAFETY: plain values; a null `tcb` skips the check that it matches.
    match unsafe { thrkill(tid, signo, core::ptr::null_mut()) } {
        0 => Ok(()),
        _ => Err(std::io::Error::last_os_error()),
    }
}

/// Only this process's threads can be signalled one by one.
pub fn send_to_thread_of(pid: i32, tid: i32, signo: c_int) -> std::io::Result<()> {
    // SAFETY: no argument.
    if pid == unsafe { libc::getpid() } {
        return send_to_thread(tid, signo);
    }
    Err(std::io::ErrorKind::Unsupported.into())
}

pub fn queue(pid: i32, signo: c_int, _value: usize) -> std::io::Result<()> {
    // SAFETY: plain values.
    match unsafe { libc::kill(pid, signo) } {
        0 => Ok(()),
        _ => Err(std::io::Error::last_os_error()),
    }
}

pub fn for_each_thread(_each: &mut dyn FnMut(i32)) -> bool {
    false
}
