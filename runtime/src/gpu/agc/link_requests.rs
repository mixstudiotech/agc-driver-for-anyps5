//! The runtime's side of [`shader::link_requests`]: the table in which translated programs name
//! the code they called and do not hold.

use crate::{Buffer, Error, Result};
use shader::link_requests::{CELL_BYTES, CELL_STATE, CELL_TARGET, HEADER_BYTES, PENDING_OFFSET, REQUESTED};
use std::sync::atomic::{AtomicU32, Ordering};

/// The device thread's view of the table. Programs get their cells where they are translated
/// ([`super::program::ProgramCache`]), which needs only the table's address.
pub struct LinkRequests {
    words: *mut u32,
}

impl LinkRequests {
    /// Programs that can have a cell: those translated with a call or jump into code that was
    /// not linked into them.
    pub const CELLS: u32 = 4096;
    pub const BYTES: usize = (HEADER_BYTES + Self::CELLS * CELL_BYTES) as usize;

    /// The reader of `table`: zeroed memory of [`Self::BYTES`] that the CPU and the programs
    /// both write without a cache writeback, and that every submission holds.
    pub fn new(table: &Buffer) -> Result<Self> {
        let (memory, bytes) = table.mapping().ok_or_else(|| Error::unsupported("the link request table has no CPU mapping"))?;
        if bytes < Self::BYTES {
            return Err(Error::invalid("the link request table is mapped short"));
        }
        Ok(Self { words: memory.cast() })
    }

    fn word(&self, offset: u32) -> &AtomicU32 {
        // SAFETY: `offset` is an aligned word inside the table's mapping, which the device keeps
        // until it closes; the GPU writes it too.
        unsafe { AtomicU32::from_ptr(self.words.byte_add(offset as usize)) }
    }

    /// The cells among the first `cells` that asked since the last call, each with the target
    /// its program jumped to. One exchange when none did.
    pub fn take(&mut self, cells: u32) -> Vec<(u32, u64)> {
        // A wave sets the pending word after its cell: cleared first, a later request either
        // is read by this scan or leaves the word set.
        if self.word(PENDING_OFFSET).swap(0, Ordering::AcqRel) == 0 {
            return Vec::new();
        }
        (0..cells.min(Self::CELLS))
            .filter_map(|cell| {
                let at = HEADER_BYTES + cell * CELL_BYTES;
                (self.word(at + CELL_STATE).swap(0, Ordering::AcqRel) == REQUESTED).then(|| {
                    let half = |offset: u32| u64::from(self.word(at + CELL_TARGET + offset).load(Ordering::Acquire));
                    (cell, half(0) | half(4) << 32)
                })
            })
            .collect()
    }
}
