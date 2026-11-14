//! One retained wake-up for guest tasks and asynchronous GPU fence notifications.
//!
//! Auto-reset signals may coalesce: the worker always drains tasks and polls every queue after
//! waking. Nothing resets the event between checking the queues and waiting on it.

use crate::Result;
#[cfg(any(test, all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
use crate::{Error, ErrorKind};
#[cfg(any(test, all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
use std::collections::BTreeMap;
use std::time::Duration;

#[cfg(all(windows, feature = "wddm"))]
pub struct WakeEvent(usize);

#[cfg(all(windows, feature = "wddm"))]
impl WakeEvent {
    pub fn new() -> Result<Self> {
        use windows_sys::Win32::System::Threading::CreateEventW;
        let handle = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if handle.is_null() {
            Err(Error::new(
                ErrorKind::System,
                "cannot create the device worker wake event",
            ))
        } else {
            Ok(Self(handle as usize))
        }
    }

    pub(crate) fn handle(&self) -> usize {
        self.0
    }

    pub fn signal(&self) {
        unsafe { windows_sys::Win32::System::Threading::SetEvent(self.0 as _) };
    }

    /// True for a signal, false for a bounded timeout. Never waits indefinitely.
    pub fn wait(&self, timeout: Duration) -> Result<bool> {
        use windows_sys::Win32::{
            Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT},
            System::Threading::WaitForSingleObject,
        };
        // A positive sub-millisecond fallback must not become a busy poll.
        let millis = timeout
            .as_nanos()
            .div_ceil(1_000_000)
            .min(u128::from(u32::MAX - 1)) as u32;
        match unsafe { WaitForSingleObject(self.0 as _, millis) } {
            WAIT_OBJECT_0 => Ok(true),
            WAIT_TIMEOUT => Ok(false),
            _ => Err(Error::new(
                ErrorKind::System,
                "device worker wake wait failed",
            )),
        }
    }
}

#[cfg(all(windows, feature = "wddm"))]
impl Drop for WakeEvent {
    fn drop(&mut self) {
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0 as _) };
    }
}

/// An eventfd: `signal` adds one, a wait that sees it reads the count back to zero, so signals
/// before a wait are kept and coalesce as with the auto-reset event on Windows. The kernel writes
/// it too when a queue's timeline reaches a serial (`Device::notify_completion_on`).
#[cfg(all(target_os = "linux", feature = "libdrm-amdgpu"))]
pub struct WakeEvent(std::os::fd::OwnedFd);

#[cfg(all(target_os = "linux", feature = "libdrm-amdgpu"))]
mod eventfd {
    use std::ffi::{c_int, c_short, c_uint, c_void};
    pub const EFD_CLOEXEC: c_int = 0o2000000;
    pub const EFD_NONBLOCK: c_int = 0o4000;
    pub const POLLIN: c_short = 0x1;
    #[repr(C)]
    pub struct PollFd {
        pub fd: c_int,
        pub events: c_short,
        pub revents: c_short,
    }
    unsafe extern "C" {
        pub fn eventfd(initial: c_uint, flags: c_int) -> c_int;
        pub fn poll(fds: *mut PollFd, count: u64, timeout: c_int) -> c_int;
        pub fn read(fd: c_int, buffer: *mut c_void, bytes: usize) -> isize;
        pub fn write(fd: c_int, buffer: *const c_void, bytes: usize) -> isize;
    }
}

#[cfg(all(target_os = "linux", feature = "libdrm-amdgpu"))]
impl WakeEvent {
    pub fn new() -> Result<Self> {
        use std::os::fd::FromRawFd;
        // SAFETY: a plain syscall; the descriptor is owned from here on.
        let fd = unsafe { eventfd::eventfd(0, eventfd::EFD_CLOEXEC | eventfd::EFD_NONBLOCK) };
        if fd < 0 {
            return Err(Error::new(ErrorKind::System, format!("cannot create the device worker wake eventfd: {}", std::io::Error::last_os_error())));
        }
        Ok(Self(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) }))
    }

    pub(crate) fn handle(&self) -> usize {
        use std::os::fd::AsRawFd;
        self.0.as_raw_fd() as usize
    }

    pub fn signal(&self) {
        use std::os::fd::AsRawFd;
        let one = 1u64;
        // SAFETY: eight bytes from a live u64 to our eventfd; a full counter only coalesces.
        unsafe { eventfd::write(self.0.as_raw_fd(), (&raw const one).cast(), 8) };
    }

    /// True for a signal, false for a bounded timeout. Never waits indefinitely.
    pub fn wait(&self, timeout: Duration) -> Result<bool> {
        use std::os::fd::AsRawFd;
        // A positive sub-millisecond fallback must not become a busy poll.
        let millis = timeout.as_nanos().div_ceil(1_000_000).min(i32::MAX as u128) as i32;
        let fd = self.0.as_raw_fd();
        let mut watch = eventfd::PollFd { fd, events: eventfd::POLLIN, revents: 0 };
        // SAFETY: one live pollfd.
        let ready = unsafe { eventfd::poll(&raw mut watch, 1, millis) };
        if ready < 0 {
            let error = std::io::Error::last_os_error();
            if error.kind() == std::io::ErrorKind::Interrupted {
                return Ok(false);
            }
            return Err(Error::new(ErrorKind::System, format!("device worker wake wait failed: {error}")));
        }
        if ready == 0 {
            return Ok(false);
        }
        let mut count = 0u64;
        // SAFETY: eight bytes into a live u64; reading resets the counter.
        unsafe { eventfd::read(fd, (&raw mut count).cast(), 8) };
        Ok(true)
    }
}

// Engines without a device backend do not opt in. This implementation also lets unit tests
// exercise the same retained/coalescing event protocol without loading a GPU backend.
#[cfg(not(any(all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu"))))]
pub struct WakeEvent {
    signaled: std::sync::Mutex<bool>,
    changed: std::sync::Condvar,
}

#[cfg(not(any(all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu"))))]
impl WakeEvent {
    pub fn new() -> Result<Self> {
        Ok(Self {
            signaled: std::sync::Mutex::new(false),
            changed: std::sync::Condvar::new(),
        })
    }
    pub fn signal(&self) {
        *self.signaled.lock().unwrap() = true;
        self.changed.notify_one();
    }
    pub fn wait(&self, timeout: Duration) -> Result<bool> {
        let signaled = self.signaled.lock().unwrap();
        let (mut signaled, _) = self
            .changed
            .wait_timeout_while(signaled, timeout, |ready| !*ready)
            .unwrap();
        let ready = *signaled;
        *signaled = false;
        Ok(ready)
    }
}

/// At most one successful asynchronous registration per queue's front serial. A timeout or a
/// different queue's completion does not re-register an outstanding notification.
#[derive(Default)]
#[cfg(any(test, all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
pub(crate) struct FenceNotifications<K> {
    armed: BTreeMap<K, u64>,
}

#[cfg(any(test, all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
impl<K: Ord> FenceNotifications<K> {
    pub(crate) fn arm(
        &mut self,
        queue: K,
        target: u64,
        completed: Option<u64>,
        register: impl FnOnce() -> Result<()>,
    ) -> Result<bool> {
        if completed.is_some_and(|value| value >= target) {
            return Ok(true);
        }
        if self.armed.get(&queue).copied() != Some(target) {
            register()?;
            self.armed.insert(queue, target);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    #[test]
    fn signals_before_wait_are_retained_and_coalesce() {
        let event = WakeEvent::new().unwrap();
        event.signal();
        event.signal();
        assert!(event.wait(Duration::ZERO).unwrap());
        assert!(!event.wait(Duration::ZERO).unwrap());
    }

    #[test]
    fn another_thread_wakes_a_blocked_worker() {
        let event = Arc::new(WakeEvent::new().unwrap());
        let worker = event.clone();
        let waiting = std::thread::spawn(move || worker.wait(Duration::from_secs(5)).unwrap());
        event.signal();
        assert!(waiting.join().unwrap());
    }

    #[test]
    fn fronts_register_once_across_timeouts_and_other_queue_wakes() {
        let registrations = AtomicUsize::new(0);
        let mut fronts = FenceNotifications::default();
        for _ in 0..4 {
            for queue in [0u8, 1, 2] {
                assert!(!fronts
                    .arm(queue, 7, Some(6), || {
                        registrations.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    })
                    .unwrap());
            }
        }
        assert_eq!(registrations.load(Ordering::Relaxed), 3);
        assert!(fronts
            .arm(1, 7, Some(7), || panic!(
                "completed front needs no KMT call"
            ))
            .unwrap());
        assert!(!fronts
            .arm(1, 8, Some(7), || {
                registrations.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
            .unwrap());
        assert_eq!(registrations.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn failed_registration_is_not_recorded_as_armed() {
        let mut fronts = FenceNotifications::default();
        assert!(fronts
            .arm(0u8, 1, Some(0), || Err(Error::new(
                ErrorKind::System,
                "test failure"
            )))
            .is_err());
        let mut registered = false;
        assert!(!fronts
            .arm(0, 1, Some(0), || {
                registered = true;
                Ok(())
            })
            .unwrap());
        assert!(registered);
    }
}
