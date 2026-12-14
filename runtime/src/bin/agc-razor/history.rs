//! The execution history of a normal capture: the `STEP` entries of each submission, the packets
//! it ran as Razor GPU's own walker of a mini capture finds them (`Cap_Mode1_StepDcb` and
//! `Cap_Mode1_StepAcb` in `gcr_host_backend_clr.dll`), written down so that Razor reads the
//! capture as a normal one (`Cap_Parse_FileEventsAndSteps_Mode0`). Razor shows a program's
//! instructions from a normal capture's memory, where of a mini capture it wants the program's
//! debug file, and it debugs shaders only in a normal capture.
//!
//! The walk: a command buffer is opened, entered (IB context kind 0) and read packet by packet. A
//! CHAIN (INDIRECT_BUFFER with the chain bit) goes on in the buffer it names (kind 1). On the
//! graphics queue an INDIRECT_BUFFER in the first level calls a buffer of the second (kind 2),
//! which returns at its end (kind 3); a deeper call, and a call on a compute queue, is a packet like
//! another. At the end of the first level the buffer is left (kind 4) and closed. A COND_EXEC whose
//! condition is zero skips the bytes it names; on the graphics queue a packet with the predicate
//! bit does not run while the last SET_PREDICATION says so. Packets that ran are ranges of type 0,
//! the others of type 5. Memory is the capture's, as Razor reads it.

use std::io;

/// A history entry: queue slot, type, and what the type says.
pub type Entry = [u8; 32];

/// The capture's memory as Razor reads it.
pub trait Memory {
    /// Reads `out.len()` bytes at `address`; false when the capture does not have them all.
    fn read(&mut self, address: u64, out: &mut [u8]) -> io::Result<bool>;
}

/// What the walks found.
#[derive(Default)]
pub struct Counts {
    pub entries: u64,
    pub packets: u64,
    /// Packets that did not run: skipped by a COND_EXEC, or predicated off.
    pub skipped: u64,
    pub chains: u64,
    pub calls: u64,
    /// COND_EXECs that skipped, SET_PREDICATIONs that turned predicated packets off.
    pub conditions: [u64; 2],
    /// Command buffers cut short by memory the capture does not have.
    pub cut: u64,
    /// Conditions and predication results the capture does not have the memory of: those
    /// packets count as run, and the predication stays as it was.
    pub unknown: u64,
}

/// A buffer being read: its bytes from `start` to `end`, and where the walk is in it.
struct Level {
    start: u64,
    at: u64,
    end: u64,
    bytes: Vec<u8>,
}

/// The walk of one submission.
struct Walk {
    slot: u8,
    entries: Vec<Entry>,
    /// The packets run or not run since the last entry: start, end, whether they ran.
    run: Option<(u64, u64, bool)>,
    /// Bytes a COND_EXEC still skips.
    skip: u64,
    /// Whether predicated packets run.
    predicate: bool,
}

impl Walk {
    fn entry(&mut self, kind: u8) -> &mut Entry {
        let mut entry = [0; 32];
        entry[0] = self.slot;
        entry[1] = kind;
        self.entries.push(entry);
        self.entries.last_mut().expect("just pushed")
    }

    /// Command buffer `index` of the submission opened (type 1) or closed (type 2).
    fn buffer(&mut self, kind: u8, index: u32) {
        self.flush();
        self.entry(kind)[2..6].copy_from_slice(&index.to_le_bytes());
    }

    /// An IB context (type 3): a change of the level read, from level `from` to `to`, after the
    /// packet of `packet` bytes that ends at `after`, to `bytes` at `base`.
    fn context(&mut self, kind: u8, levels: (u8, u8), after: u64, packet: u32, base: u64, bytes: u64) {
        self.flush();
        let entry = self.entry(3);
        entry[2] = kind;
        entry[3] = levels.1 << 4 | levels.0;
        entry[4..12].copy_from_slice(&after.to_le_bytes());
        entry[12..20].copy_from_slice(&base.to_le_bytes());
        entry[20..24].copy_from_slice(&packet.to_le_bytes());
        entry[24..32].copy_from_slice(&bytes.to_le_bytes());
    }

    fn packet(&mut self, at: u64, bytes: u64, ran: bool) {
        match &mut self.run {
            Some((_, end, run)) if *end == at && *run == ran => *end += bytes,
            _ => {
                self.flush();
                self.run = Some((at, at + bytes, ran));
            }
        }
    }

    /// The packets since the last entry, as a range (type 0 run, 5 not run).
    fn flush(&mut self) {
        let Some((start, end, ran)) = self.run.take() else { return };
        let entry = self.entry(if ran { 0 } else { 5 });
        entry[2..10].copy_from_slice(&start.to_le_bytes());
        entry[10..14].copy_from_slice(&((end - start) as u32).to_le_bytes());
    }
}

/// The histories of a capture's submissions.
pub struct History<'m> {
    memory: &'m mut dyn Memory,
    pub counts: Counts,
}

impl<'m> History<'m> {
    const SET_PREDICATION: u32 = 0x20;
    const COND_EXEC: u32 = 0x22;
    const INDIRECT_BUFFER: u32 = 0x3f;
    /// INDIRECT_BUFFER's chain bit, in its size dword.
    const CHAIN: u32 = 1 << 20;

    pub fn new(memory: &'m mut dyn Memory) -> Self {
        Self { memory, counts: Counts::default() }
    }

    /// The bytes of the packet `header` starts, as Razor counts them: a type 0 or 3 packet's
    /// count plus two dwords, except a NOP of count 0x3fff, which is one dword like the others.
    fn packet_bytes(header: u32) -> u64 {
        match header >> 30 {
            3 if header & 0x3fff_ff00 == 0x3fff_1000 => 4,
            0 | 3 => 4 * u64::from(header >> 16 & 0x3fff) + 8,
            _ => 4,
        }
    }

    fn level(&mut self, start: u64, bytes: u64) -> io::Result<Option<Level>> {
        let mut data = vec![0; bytes as usize];
        Ok(self.memory.read(start, &mut data)?.then_some(Level { start, at: start, end: start + bytes, bytes: data }))
    }

    /// `N` dwords at `address` (at most 8): from the level read when it has them, else from
    /// memory.
    fn words<const N: usize>(&mut self, level: &Level, address: u64) -> io::Result<Option<[u32; N]>> {
        let mut buffer = [0u8; 32];
        let bytes = &mut buffer[..N * 4];
        let offset = address.wrapping_sub(level.start) as usize;
        if address >= level.start && offset + N * 4 <= level.bytes.len() {
            bytes.copy_from_slice(&level.bytes[offset..offset + N * 4]);
        } else if !self.memory.read(address, bytes)? {
            return Ok(None);
        }
        Ok(Some(std::array::from_fn(|place| u32::from_le_bytes(bytes[place * 4..place * 4 + 4].try_into().expect("four bytes")))))
    }

    /// Whether predicated packets run after a SET_PREDICATION of `control` and `address`
    /// (Razor's evaluation: ZPass results, 16 pairs of begin and end counts, are visible when a
    /// valid pair differs; a bool is its u64 not being zero), or None when it leaves them as
    /// they were.
    fn predication(&mut self, control: u32, address: u64) -> io::Result<Option<bool>> {
        let polarity = control >> 8 & 1 == 1;
        match control >> 16 & 7 {
            0 => Ok(Some(true)),
            1 => {
                let mut results = [0u8; 256];
                if !self.memory.read(address, &mut results)? {
                    self.counts.unknown += 1;
                    return Ok(None);
                }
                let count = |at: usize| u64::from_le_bytes(results[at..at + 8].try_into().expect("eight bytes"));
                let visible = (0..16).any(|pair| {
                    let (begin, end) = (count(pair * 16), count(pair * 16 + 8));
                    begin >> 63 == 1 && end >> 63 == 1 && (begin ^ end) << 1 != 0
                });
                Ok(Some(!visible ^ polarity))
            }
            3 => {
                let mut value = [0u8; 8];
                if !self.memory.read(address, &mut value)? {
                    self.counts.unknown += 1;
                    return Ok(None);
                }
                Ok(Some((u64::from_le_bytes(value) != 0) == polarity))
            }
            _ => Ok(None),
        }
    }

    /// The entries of one submission of `buffers` (address, bytes) to the queue in `slot`.
    pub fn submission(&mut self, slot: u8, graphics: bool, buffers: &[(u64, u64)]) -> io::Result<Vec<Entry>> {
        let mut walk = Walk { slot, entries: Vec::new(), run: None, skip: 0, predicate: true };
        for (index, &(address, bytes)) in buffers.iter().enumerate() {
            let index = index as u32;
            walk.buffer(1, index);
            walk.context(0, (0, 1), 0, 0, address, bytes);
            // Where the first level ends, as CHAINs move it.
            let mut end = address + bytes;
            self.walk(&mut walk, graphics, address, &mut end)?;
            walk.context(4, (1, 0), end, 0, 0, 0);
            walk.buffer(2, index);
        }
        walk.flush();
        self.counts.entries += walk.entries.len() as u64;
        Ok(walk.entries)
    }

    /// Reads a command buffer from `address` to `end` and every buffer it chains to or calls.
    /// Stops where the capture lacks the memory, as Razor does.
    fn walk(&mut self, walk: &mut Walk, graphics: bool, address: u64, end: &mut u64) -> io::Result<()> {
        let Some(first) = self.level(address, *end - address)? else {
            self.counts.cut += 1;
            return Ok(());
        };
        let mut levels = vec![first];
        while let Some(top) = levels.last() {
            if top.at >= top.end {
                let left = levels.pop().expect("a level");
                if let Some(parent) = levels.last() {
                    walk.context(3, (2, 1), left.end, 0, parent.at, parent.end - parent.at);
                }
                continue;
            }
            let at = top.at;
            let Some([header]) = self.words::<1>(top, at)? else {
                self.counts.cut += 1;
                return Ok(());
            };
            let size = Self::packet_bytes(header);
            let (type3, opcode) = (header >> 30 == 3, header >> 8 & 0xff);
            let ran = walk.skip == 0 && !(graphics && type3 && header & 1 == 1 && !walk.predicate);
            walk.skip = walk.skip.saturating_sub(size);
            walk.packet(at, size, ran);
            self.counts.packets += 1;
            self.counts.skipped += u64::from(!ran);
            let depth = levels.len() as u8;
            let top = levels.last_mut().expect("a level");
            top.at = at + size;
            if !ran || !type3 {
                continue;
            }
            let top = levels.last().expect("a level");
            match opcode {
                Self::SET_PREDICATION if graphics => {
                    let Some([_, control, lo, hi]) = self.words::<4>(top, at)? else { continue };
                    if let Some(predicate) = self.predication(control, u64::from(lo & !0xf) | u64::from(hi) << 32)? {
                        self.counts.conditions[1] += u64::from(!predicate);
                        walk.predicate = predicate;
                    }
                }
                Self::COND_EXEC => {
                    let Some([_, lo, hi, _, count]) = self.words::<5>(top, at)? else { continue };
                    let mut condition = [0u8; 4];
                    if !self.memory.read(u64::from(lo & !3) | u64::from(hi) << 32, &mut condition)? {
                        self.counts.unknown += 1;
                    } else if u32::from_le_bytes(condition) == 0 {
                        walk.skip = 4 * u64::from(count & 0x3fff);
                        self.counts.conditions[0] += 1;
                    }
                }
                Self::INDIRECT_BUFFER => {
                    let Some([_, lo, hi, control]) = self.words::<4>(top, at)? else { continue };
                    // The other forms (low bits 1 and 2) are the PS5's; the host's PM4 has none.
                    if lo & 3 != 0 {
                        continue;
                    }
                    let (base, bytes) = (u64::from(lo) | u64::from(hi) << 32, 4 * u64::from(control & 0xf_ffff));
                    let chain = control & Self::CHAIN != 0;
                    if chain {
                        walk.context(1, (depth, depth), at + size, size as u32, base, bytes);
                        levels.pop();
                        if depth == 1 {
                            *end = base + bytes;
                        }
                        self.counts.chains += 1;
                    } else if graphics && depth == 1 {
                        walk.context(2, (1, 2), at + size, size as u32, base, bytes);
                        self.counts.calls += 1;
                    } else {
                        continue;
                    }
                    let Some(level) = self.level(base, bytes)? else {
                        self.counts.cut += 1;
                        return Ok(());
                    };
                    levels.push(level);
                }
                _ => {}
            }
        }
        Ok(())
    }
}
