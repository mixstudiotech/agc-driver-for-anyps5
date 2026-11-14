//! The device memory of the table converter's copies (PLAN §8, decision D73, bottleneck B78):
//! converted copies of the indirect register tables games own, which LOADs read instead of the
//! game's table. One allocation, mapped for the CPU and resident in every submission, filled from
//! the front and never reused: a copy, once published, is immutable for the process.

use crate::agc::cmd::tables::TableMemory;
use crate::agc::ShaderRegister;
use crate::{Error, Result};
use std::sync::atomic::{fence, AtomicUsize, Ordering};
use std::sync::RwLock;

pub struct TableCopies {
    cpu: *mut u8,
    gpu: u64,
    bytes: usize,
    used: AtomicUsize,
    closed: RwLock<bool>,
}

// SAFETY: the mapping is plain memory; `store_pairs` hands every caller its own bytes through an
// atomic cursor, and published copies are never written again.
unsafe impl Send for TableCopies {}
unsafe impl Sync for TableCopies {}

impl TableCopies {
    /// Each copy starts at this alignment.
    const ALIGNMENT: usize = 16;

    /// Copies go into `bytes` of memory at `gpu`, which the CPU maps at `cpu`.
    ///
    /// # Safety
    /// The mapping stays valid until [`Self::close`], and nothing else writes it.
    pub unsafe fn new(cpu: *mut u8, gpu: u64, bytes: usize) -> Self {
        Self { cpu, gpu, bytes, used: AtomicUsize::new(0), closed: RwLock::new(false) }
    }

    /// The memory is about to go: no more copies.
    pub fn close(&self) {
        *self.closed.write().expect("table mapping lifetime") = true;
    }

    /// `words` dwords of published copies at the GPU address `address`, for a frame snapshot
    /// that reads the tables a LOAD names; `None` outside them.
    #[cfg(feature = "capture")]
    pub fn published(&self, address: u64, words: usize) -> Option<&[u32]> {
        let start = usize::try_from(address.checked_sub(self.gpu)?).ok()?;
        let end = start.checked_add(words.checked_mul(4)?)?;
        if start % 4 != 0 || end > self.used.load(Ordering::Acquire).min(self.bytes) {
            return None;
        }
        // SAFETY: inside the mapping and dword-aligned (the mapping is page-aligned); a copy is
        // written before the submission that uses it goes to the kernel and never again.
        Some(unsafe { std::slice::from_raw_parts(self.cpu.add(start).cast::<u32>(), words) })
    }

}

impl TableMemory for TableCopies {
    fn store_pairs(&self, pairs: &[ShaderRegister]) -> Result<u64> {
        let bytes = std::mem::size_of_val(pairs);
        let room = bytes.next_multiple_of(Self::ALIGNMENT);
        let closed = self.closed.read().expect("table mapping lifetime");
        if *closed {
            return Err(Error::unsupported("the table copies' device memory is closed"));
        }
        let at = self.used.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |at| {
            at.checked_add(room).filter(|&end| end <= self.bytes)
        }).map_err(|_| Error::unsupported("the table copies' device memory is full (B78)"))?;
        // SAFETY: `at..at + bytes` lies in the mapping (checked above) and is this call's alone.
        unsafe { std::ptr::copy_nonoverlapping(pairs.as_ptr().cast::<u8>(), self.cpu.add(at), bytes) };
        // The writes reach memory before a submission that uses the copy is handed to the kernel.
        fence(Ordering::SeqCst);
        Ok(self.gpu + at as u64)
    }
}
