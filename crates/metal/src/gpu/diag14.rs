//! Test build for nunreasonable/ginrose#14 (text missing on RADV): reports how
//! one-channel textures are made, filled and viewed. Always on, with a line
//! limit, on stderr, which Ginrose keeps in its launch log.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

const LIMIT: u32 = 600;

static LINES: AtomicU32 = AtomicU32::new(0);

pub fn log(message: impl std::fmt::Display) {
    let line = LINES.fetch_add(1, Ordering::Relaxed);
    if line < LIMIT {
        eprintln!("rosemary: diag14: {message}");
    } else if line == LIMIT {
        eprintln!("rosemary: diag14: line limit reached");
    }
}

/// The second test build's lines, with a limit of their own.
pub fn log15(message: impl std::fmt::Display) {
    static LINES15: AtomicU32 = AtomicU32::new(0);
    let line = LINES15.fetch_add(1, Ordering::Relaxed);
    if line < LIMIT {
        eprintln!("rosemary: diag15: {message}");
    } else if line == LIMIT {
        eprintln!("rosemary: diag15: line limit reached");
    }
}

/// True for the first `max` events of `kind`.
pub fn counted(kind: &'static str, max: u32) -> bool {
    static COUNTS: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
    let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    match counts.iter_mut().find(|(k, _)| *k == kind) {
        Some((_, n)) => {
            *n += 1;
            *n <= max
        }
        None => {
            counts.push((kind, 1));
            max > 0
        }
    }
}

/// True the first time `key` is seen.
pub fn first(key: String) -> bool {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&key) {
        return false;
    }
    seen.push(key);
    true
}
