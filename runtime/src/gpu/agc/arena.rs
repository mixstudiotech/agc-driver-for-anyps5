//! CPU mappings of GPU memory and a bump allocator for device-lifetime storage.

use crate::{Error, Result};
use std::sync::atomic::{AtomicUsize, Ordering};

/// An extent mapped at both a CPU address and a GPU address.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Range {
    /// The CPU mapping.
    pub cpu: *mut u8,
    /// The same memory's GPU virtual address.
    pub gpu: u64,
    pub bytes: usize,
}

// SAFETY: sharing the addresses grants no access through the raw pointer.
unsafe impl Send for Range {}
unsafe impl Sync for Range {}

/// A CPU-mapped, GPU-visible range handed out once by address, from any thread and never
/// recycled: the runtime's state blocks and translated programs, which live as long as the
/// device.
pub struct Bump {
    range: Range,
    used: AtomicUsize,
}

impl Bump {
    pub fn new(range: Range) -> Self {
        Self { range, used: AtomicUsize::new(0) }
    }

    /// `bytes` aligned to `align` (a power of two): the CPU and GPU addresses.
    pub fn allocate(&self, bytes: usize, align: usize) -> Result<(*mut u8, u64)> {
        let mut used = self.used.load(Ordering::Relaxed);
        loop {
            let start = (self.range.gpu as usize + used).next_multiple_of(align) - self.range.gpu as usize;
            let end = start.checked_add(bytes).filter(|&end| end <= self.range.bytes).ok_or_else(|| {
                Error::new(crate::ErrorKind::Busy, format!("Agc: the {}-byte runtime arena is full", self.range.bytes))
            })?;
            match self.used.compare_exchange_weak(used, end, Ordering::AcqRel, Ordering::Relaxed) {
                // SAFETY: inside the range, and this thread alone won these bytes.
                Ok(_) => return Ok((unsafe { self.range.cpu.add(start) }, self.range.gpu + start as u64)),
                Err(current) => used = current,
            }
        }
    }

    /// Bytes handed out so far, and the bytes of the range.
    pub fn usage(&self) -> (usize, usize) {
        (self.used.load(Ordering::Relaxed), self.range.bytes)
    }

    /// Copies `words` into new memory aligned to `align` bytes and returns its GPU address.
    pub fn put(&self, words: &[u32], align: usize) -> Result<u64> {
        let (cpu, gpu) = self.allocate(std::mem::size_of_val(words), align)?;
        // SAFETY: the bytes `allocate` just gave this thread.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), cpu.cast::<u32>(), words.len()) };
        Ok(gpu)
    }

}
