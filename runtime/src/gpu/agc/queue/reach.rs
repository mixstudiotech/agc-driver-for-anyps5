//! What a guest submission reaches through its stub: the command buffers it chains to and calls,
//! read in guest memory at the GPU's own address, and the memory waits in them. The frame snapshot
//! walks them to keep a frame (D137); a process failure walks the batches on the GPU to end their
//! waits (D149).

use crate::agc::driver::anyps5::GuestArena;
use crate::agc::driver::memory::GuestAccess;
use std::collections::HashSet;

/// Buffers one stub may reach, and how deeply IB2 calls nest. A CHAIN continues the buffer it
/// ends: a title's command buffer is a run of chained segments, as long as the frame is.
const MAX_REACH: usize = 1 << 16;
const MAX_DEPTH: u8 = 8;
/// INDIRECT_BUFFER's CHAIN bit, beside its size in dwords (`host_pm4::chain_packet`).
const CHAIN: u32 = 1 << 20;
const INDIRECT_BUFFER: u32 = 0x3f;
const WAIT_REG_MEM: u32 = 0x3c;
const WAIT_REG_MEM64: u32 = 0x93;

#[cfg(test)]
#[path = "../../../../tests/unit/gpu/agc/queue/reach.rs"]
mod tests;

/// The command memory of one stub.
pub struct Reach;

impl Reach {
    /// Walks the command memory the stub of `dwords` at `address` reaches, each buffer once:
    /// `buffer` gets every buffer (its address and words) and `packet` every packet.
    pub fn walk<A: GuestArena + ?Sized>(address: u64, dwords: u32, access: &mut GuestAccess<A>, mut buffer: impl FnMut(u64, &[u32]), mut packet: impl FnMut(&[u32])) {
        let mut stack = vec![(address, dwords, 0u8)];
        let mut visited = HashSet::new();
        while let Some((base, dwords, depth)) = stack.pop() {
            let bytes = u64::from(dwords) * 4;
            if depth > MAX_DEPTH || visited.len() >= MAX_REACH || dwords == 0 || base == 0 || base & 3 != 0 || !visited.insert((base, dwords)) || !access.accessible(base, bytes, false) {
                continue;
            }
            // SAFETY: readable for `bytes`, as just checked; the title has submitted the buffer.
            let words = unsafe { std::slice::from_raw_parts(base as *const u32, dwords as usize) };
            let mut at = 0;
            while at < words.len() {
                let Some(count) = super::super::packet_dwords(words[at]).filter(|&count| at + count <= words.len()) else { break };
                let words = &words[at..at + count];
                if (words[0] >> 8) & 0xff == INDIRECT_BUFFER && count >= 4 {
                    let depth = if words[3] & CHAIN != 0 { depth } else { depth + 1 };
                    stack.push((u64::from(words[1] & !3) | u64::from(words[2]) << 32, words[3] & 0xf_ffff, depth));
                }
                packet(words);
                at += count;
            }
            buffer(base, words);
        }
    }
}

/// A WAIT_REG_MEM or WAIT_REG_MEM64 on memory: the CP polls the dword (or qword) at `address`
/// until `(value & mask) <function> reference`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryWait {
    pub address: u64,
    pub bits64: bool,
    /// WAIT_REG_MEM's FUNCTION: 0 always, 1 <, 2 <=, 3 ==, 4 !=, 5 >=, 6 >.
    pub function: u32,
    pub reference: u64,
    pub mask: u64,
}

impl MemoryWait {
    /// The memory wait `packet` is, if it is one.
    pub fn decode(packet: &[u32]) -> Option<Self> {
        let bits64 = match (packet[0] >> 8) & 0xff {
            WAIT_REG_MEM if packet.len() >= 7 => false,
            WAIT_REG_MEM64 if packet.len() >= 9 => true,
            _ => return None,
        };
        // MEM_SPACE: memory, not a register.
        if packet[1] & 0x10 == 0 {
            return None;
        }
        let (reference, mask) = if bits64 {
            (u64::from(packet[4]) | u64::from(packet[5]) << 32, u64::from(packet[6]) | u64::from(packet[7]) << 32)
        } else {
            (u64::from(packet[4]), u64::from(packet[5]))
        };
        let address = u64::from(packet[2]) | u64::from(packet[3]) << 32;
        Some(Self { address: address & !if bits64 { 7 } else { 3 }, bits64, function: packet[1] & 7, reference, mask })
    }

    /// Whether the wait is over when the memory holds `value`.
    pub fn met(&self, value: u64) -> bool {
        let (value, reference) = (value & self.mask, self.reference);
        match self.function {
            0 => true,
            1 => value < reference,
            2 => value <= reference,
            3 => value == reference,
            4 => value != reference,
            5 => value >= reference,
            6 => value > reference,
            _ => false,
        }
    }

    /// A value that ends the wait, with the bits of `value` outside the mask kept; `None` when
    /// no value under the mask does.
    pub fn ending(&self, value: u64) -> Option<u64> {
        let width = if self.bits64 { u64::MAX } else { u64::from(u32::MAX) };
        let (mask, reference) = (self.mask & width, self.reference);
        let inside = |wanted: u64| wanted & !mask == 0;
        let wanted = match self.function {
            0 => value & mask,
            1 | 2 => 0,
            3 => reference,
            4 => if reference != 0 { 0 } else { mask & mask.wrapping_neg() },
            5 => if inside(reference) { reference } else { mask },
            6 => reference.checked_add(1).filter(|&next| inside(next)).unwrap_or(mask),
            _ => return None,
        };
        let ending = (value & !mask & width) | (wanted & mask);
        self.met(ending).then_some(ending)
    }
}
