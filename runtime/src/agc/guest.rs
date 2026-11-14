//! Guest memory as the Agc modules see it: AnyPS5 maps guest memory at the same
//! virtual addresses in this process, so the front end and its targets read what the title
//! passes them in place, as the console library does.

use crate::{Error, Result};

/// Guest memory read in place.
pub trait GuestMemoryReader {
    /// `count` dwords at `address`, all of them or an error.
    fn read_words(&self, address: u64, count: usize) -> Result<Vec<u32>>;

    /// Up to `count` dwords at `address`: those mapped readable from it on, at least one. A
    /// reader that does not know what is mapped reads them all.
    fn read_up_to(&self, address: u64, count: usize) -> Result<Vec<u32>> {
        self.read_words(address, count)
    }
}

/// Reads guest memory directly in this process.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessMemory;

impl ProcessMemory {
    fn check(address: u64, count: usize) -> Result<()> {
        if address == 0 || address % 4 != 0 {
            return Err(Error::invalid(format!(
                "guest read of {count} dwords at null or misaligned 0x{address:x}"
            )));
        }
        Ok(())
    }
}

impl GuestMemoryReader for ProcessMemory {
    fn read_words(&self, address: u64, count: usize) -> Result<Vec<u32>> {
        let words = self.read_up_to(address, count)?;
        if words.len() != count {
            return Err(Error::invalid(format!("guest read of {count} dwords at 0x{address:x}: {} of them are mapped", words.len())));
        }
        Ok(words)
    }

    /// Only what is mapped readable once the device is open: a title may place a program at the
    /// end of its mapping, and the console's GPU reads no further than the program, where a read
    /// window past it would leave the mapping (GTA V, 2026-11-27: an access violation).
    fn read_up_to(&self, address: u64, count: usize) -> Result<Vec<u32>> {
        Self::check(address, count)?;
        let bytes = count as u64 * 4;
        let readable = match crate::agc::driver::Driver::get().started() {
            Some(host) => crate::agc::driver::memory::GuestAccess::new(host.arena.clone()).readable_bytes(address, bytes),
            None => bytes,
        };
        if readable < 4 {
            return Err(Error::invalid(format!("guest read of {count} dwords at 0x{address:x}: not mapped")));
        }
        // SAFETY: the title passed this address to an Agc function, which reads it in place on
        // the console too; AnyPS5 maps guest memory at the same address in this process, and
        // these dwords are mapped readable, as just queried.
        Ok(unsafe { std::slice::from_raw_parts(address as *const u32, (readable / 4) as usize) }.to_vec())
    }
}
