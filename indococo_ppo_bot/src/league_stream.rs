//! Side CUDA streams for async collection and league opponent forwards.
//!
//! The PPO update runs on the thread that calls `Learner::learn` and uses
//! that thread's current stream (the default stream, unless something else
//! moved it). Collection pools run on other threads. Each of those threads
//! gets its own stream so its policy kernels are not queued behind the
//! update. League opponents then take a second stream for their own
//! forward, so that forward can overlap the policy kernels already queued
//! on the collector stream.
//!
//! TF32 is process-wide. The guard turns it off only while the league
//! forward is launched, then puts the previous value back. A kernel the
//! update launches in that window sees TF32 off.

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Mutex;

unsafe extern "C" {
    fn torch_cuda_allow_tf32_cublas() -> i32;
    fn torch_cuda_set_allow_tf32_cublas(enabled: i32);
    fn torch_cuda_allow_tf32_cudnn() -> i32;
    fn torch_cuda_set_allow_tf32_cudnn(enabled: i32);
    fn torch_cuda_stream_create(device: i32) -> *mut c_void;
    fn torch_cuda_stream_create_priority(device: i32, high: i32) -> *mut c_void;
    fn torch_cuda_stream_set(stream: *mut c_void);
    fn torch_cuda_stream_restore_default(device: i32);
}

/// When true, collector / league side streams come from the high-priority pool.
static COLLECT_STREAM_HIGH: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// LibTorch's current process-wide TF32 flags. Printed at trainer start
/// so a silent disable is visible.
pub fn tf32_cublas() -> i32 {
    unsafe { torch_cuda_allow_tf32_cublas() }
}

pub fn tf32_cudnn() -> i32 {
    unsafe { torch_cuda_allow_tf32_cudnn() }
}

struct Tf32State {
    depth: i32,
    saved_cublas: i32,
    saved_cudnn: i32,
}

static TF32: Mutex<Tf32State> = Mutex::new(Tf32State {
    depth: 0,
    saved_cublas: 1,
    saved_cudnn: 1,
});

struct Tf32Guard;

impl Tf32Guard {
    fn enter() -> Self {
        let mut state = TF32.lock().unwrap();
        if state.depth == 0 {
            state.saved_cublas = unsafe { torch_cuda_allow_tf32_cublas() };
            state.saved_cudnn = unsafe { torch_cuda_allow_tf32_cudnn() };
            unsafe {
                torch_cuda_set_allow_tf32_cublas(0);
                torch_cuda_set_allow_tf32_cudnn(0);
            }
        }
        state.depth += 1;
        Self
    }
}

impl Drop for Tf32Guard {
    fn drop(&mut self) {
        let mut state = TF32.lock().unwrap();
        state.depth -= 1;
        if state.depth == 0 {
            unsafe {
                torch_cuda_set_allow_tf32_cublas(state.saved_cublas);
                torch_cuda_set_allow_tf32_cudnn(state.saved_cudnn);
            }
        }
    }
}

fn create_stream() -> *mut c_void {
    unsafe {
        if COLLECT_STREAM_HIGH.load(std::sync::atomic::Ordering::Relaxed) {
            torch_cuda_stream_create_priority(0, 1)
        } else {
            torch_cuda_stream_create(0)
        }
    }
}

fn stream_of(slot: &RefCell<Option<(bool, *mut c_void)>>) -> *mut c_void {
    let want = COLLECT_STREAM_HIGH.load(std::sync::atomic::Ordering::Relaxed);
    let mut slot = slot.borrow_mut();
    match *slot {
        Some((pri, ptr)) if pri == want && !ptr.is_null() => ptr,
        _ => {
            let ptr = create_stream();
            *slot = Some((want, ptr));
            ptr
        }
    }
}

fn set_stream(ptr: *mut c_void) {
    if !ptr.is_null() {
        unsafe { torch_cuda_stream_set(ptr) };
    }
}

/// Current-thread collector stream. The learner registers this as the
/// collection-thread hook. A null stream (no CUDA) leaves the thread alone.
pub fn install_collect_stream() {
    COLLECT_STREAM_HIGH.store(false, std::sync::atomic::Ordering::Relaxed);
    std::thread_local! {
        static STREAM: RefCell<Option<(bool, *mut c_void)>> = const { RefCell::new(None) };
    }
    STREAM.with(|slot| set_stream(stream_of(slot)));
}

/// Same hook as [`install_collect_stream`], but the collector stream is taken
/// from the high-priority pool. Used when `async_collect` and
/// `collect_stream_priority` are both on.
pub fn install_collect_stream_high() {
    COLLECT_STREAM_HIGH.store(true, std::sync::atomic::Ordering::Relaxed);
    std::thread_local! {
        static STREAM: RefCell<Option<(bool, *mut c_void)>> = const { RefCell::new(None) };
    }
    STREAM.with(|slot| set_stream(stream_of(slot)));
}

/// League forward on its own stream, with TF32 off, then the previous stream
/// restored. On a collection thread that is the collector stream. On the
/// learner thread that is the default stream.
pub fn with_league_forward<R>(f: impl FnOnce() -> R) -> R {
    std::thread_local! {
        static STREAM: RefCell<Option<(bool, *mut c_void)>> = const { RefCell::new(None) };
    }
    let _tf32 = Tf32Guard::enter();
    STREAM.with(|slot| set_stream(stream_of(slot)));
    let out = f();
    unsafe { torch_cuda_stream_restore_default(0) };
    rlgymppo::reapply_collect_stream();
    out
}
