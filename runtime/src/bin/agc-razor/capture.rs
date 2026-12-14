//! A Razor GPU capture file (`.rzrgpu`) as Razor GPU 10.0.0.26 reads one (psdb,
//! `analysis/razor-gpu/replay-elf/capture-format.md`, part B; the reader is
//! `Cap_ParseCaptureStream` in `gcr_host_backend_clr.dll`), a normal capture: memory, then each
//! submission with its execution history (`history.rs`).
//!
//! The file is four nested container blocks, FILE / GPU / GPU_CAPTURE / LEAF_GPU_CAPTURE_DATA,
//! each a 16-byte header (u32 tag: 24-bit id, version in the top byte; u8 flags, 0x80 a leaf;
//! three zero bytes; i64 bytes of data) and its data. The leaf holds the "RAZRGPU " stream: a
//! 16-byte header, then blocks of u32 tag, u32 size and payload, and `ENDS` without a size. The
//! reader takes every payload to the byte and fails on a block it does not know, so every block
//! here is written to its exact size. The leaf is not compressed: Razor re-reads memory blocks
//! from the file when it needs them.

use crate::history::Entry;
use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

/// One mapping of GPU address space onto the capture's physical memory: `MAP3`'s 30-byte entry.
#[derive(Clone, Copy, Debug)]
pub struct Mapping {
    pub start: u64,
    pub end: u64,
    /// The first of the `OFFS` entries (physical ranges) the mapping is made of, and how many.
    pub offset_index: u32,
    pub offset_count: u32,
    /// The kernel's protection bits: CPU read 0x1, write 0x2; GPU read 0x10, write 0x20.
    pub protection: u16,
    /// The kernel's memory type: 0 WB onion, 3 WC garlic, 10 WB garlic.
    pub memory_type: u8,
}

/// The hardware queue a submission goes to: graphics queue 0, or a compute pipe's queue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Pipe {
    Graphics,
    /// Compute pipe 0 to 7 and its queue 0 to 7, the capture's slots 3 to 66.
    Compute(u8, u8),
}

impl Pipe {
    /// The queue's slot in the execution history.
    pub fn slot(self) -> u8 {
        match self {
            Pipe::Graphics => 0,
            Pipe::Compute(pipe, queue) => 3 + pipe * 8 + queue,
        }
    }
}

/// The capture being written.
pub struct Capture {
    out: BufWriter<File>,
    /// Bytes of the RAZRGPU stream so far.
    stream: u64,
}

impl Capture {
    /// The containers from the outside in: id, version, whether a leaf.
    const CONTAINERS: [(u32, u8, bool); 4] = [(0x72_7A72, 103, false), (0x30_0000, 2, false), (0x30_2000, 2, false), (0x30_2001, 2, true)];
    const HEADER: u64 = 16;
    /// The newest stream version this Razor reads.
    const VERSION: u32 = 9;
    /// CaptureType 0, a normal capture: submissions with their execution history. Razor reads a
    /// type 2 or 3 capture's command buffers itself, and of a type 3 (GPU mini capture) shows no
    /// program's instructions without its debug file and debugs no shader.
    pub const NORMAL: u32 = 0;
    /// The most entries a `STEP` block holds.
    const STEP_ENTRIES: usize = 0xffff;
    /// DurationControl 1: a capture taken by hand.
    pub const MANUAL: u32 = 1;

    pub fn create(path: &Path) -> io::Result<Self> {
        let mut out = BufWriter::with_capacity(16 << 20, File::create(path)?);
        for (ident, version, leaf) in Self::CONTAINERS {
            out.write_all(&(ident | u32::from(version) << 24).to_le_bytes())?;
            out.write_all(&[if leaf { 0x80 } else { 0 }, 0, 0, 0])?;
            out.write_all(&0i64.to_le_bytes())?;
        }
        out.write_all(b"RAZRGPU ")?;
        out.write_all(&Self::VERSION.to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;
        Ok(Self { out, stream: 16 })
    }

    fn start(&mut self, tag: &[u8; 4], bytes: usize) -> io::Result<()> {
        let size = u32::try_from(bytes).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "a capture block holds less than 4 GiB"))?;
        self.out.write_all(tag)?;
        self.out.write_all(&size.to_le_bytes())?;
        self.stream += 8 + u64::from(size);
        Ok(())
    }

    fn block(&mut self, tag: &[u8; 4], payload: &[u8]) -> io::Result<()> {
        self.start(tag, payload.len())?;
        self.out.write_all(payload)
    }

    /// `TYP2`: what kind of capture this is and how its length was decided.
    pub fn kind(&mut self, capture_type: u32, duration: u32) -> io::Result<()> {
        let mut payload = Vec::with_capacity(12);
        [capture_type, 0, duration].into_iter().for_each(|value| payload.extend(value.to_le_bytes()));
        self.block(b"TYP2", &payload)
    }

    /// `MINF`: the physical ranges (`OFFS`, start and bytes) and the mappings onto them (`MAP3`).
    pub fn mappings(&mut self, offsets: &[(u64, u64)], mappings: &[Mapping]) -> io::Result<()> {
        let count = |items: usize| u32::try_from(items).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many mappings"));
        let mut payload = Vec::with_capacity(32 + offsets.len() * 16 + mappings.len() * 30);
        payload.extend(count(offsets.len())?.to_le_bytes());
        payload.extend(count(mappings.len())?.to_le_bytes());
        payload.extend(0u64.to_le_bytes());
        if !offsets.is_empty() {
            payload.extend(b"OFFS");
            payload.extend(count(offsets.len() * 16)?.to_le_bytes());
            for &(start, bytes) in offsets {
                payload.extend(start.to_le_bytes());
                payload.extend(bytes.to_le_bytes());
            }
        }
        if !mappings.is_empty() {
            payload.extend(b"MAP3");
            payload.extend(count(mappings.len() * 30)?.to_le_bytes());
            for mapping in mappings {
                payload.extend(mapping.start.to_le_bytes());
                payload.extend(mapping.end.to_le_bytes());
                payload.extend(mapping.offset_index.to_le_bytes());
                payload.extend(mapping.offset_count.to_le_bytes());
                payload.extend(mapping.protection.to_le_bytes());
                // Flags, type, GPU mask id, address space.
                payload.extend([0, mapping.memory_type, 0, 0]);
            }
        }
        self.block(b"MINF", &payload)
    }

    /// `DATC`: `data` at GPU address `address`, as one LZ4 block of a single run of literals,
    /// which any LZ4 decoder takes and which is no smaller than the data.
    pub fn memory(&mut self, address: u64, data: &[u8]) -> io::Result<()> {
        let length = u32::try_from(data.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "a memory block holds less than 4 GiB"))?;
        let mut run = vec![(data.len().min(15) as u8) << 4];
        if data.len() >= 15 {
            let rest = data.len() - 15;
            run.resize(1 + rest / 255, 255);
            run.push((rest % 255) as u8);
        }
        self.start(b"DATC", 16 + run.len() + data.len())?;
        self.out.write_all(&address.to_le_bytes())?;
        self.out.write_all(&length.to_le_bytes())?;
        self.out.write_all(&0u32.to_le_bytes())?;
        self.out.write_all(&run)?;
        self.out.write_all(data)
    }

    /// One submission: `SUBS`; its execution history in `STEP` blocks (u16 whether memory moves
    /// on after the block, u16 entries, the entries), memory moving on after the last; then
    /// `SUBE` for the graphics queue or `SUBF` for a compute queue, with the command buffers
    /// submitted (GPU address and bytes).
    pub fn submit(&mut self, pipe: Pipe, buffers: &[(u64, u64)], history: &[Entry]) -> io::Result<()> {
        let (pipe_id, queue) = match pipe {
            Pipe::Graphics => (0, 0),
            Pipe::Compute(pipe, queue) => (2 + pipe, queue),
        };
        let mut start = [0u8; 52];
        start[32] = pipe_id;
        start[33] = queue;
        self.block(b"SUBS", &start)?;
        let blocks: Vec<&[Entry]> = if history.is_empty() { vec![&[]] } else { history.chunks(Self::STEP_ENTRIES).collect() };
        for (place, entries) in blocks.iter().enumerate() {
            self.start(b"STEP", 4 + entries.len() * 32)?;
            self.out.write_all(&u16::from(place + 1 == blocks.len()).to_le_bytes())?;
            self.out.write_all(&(entries.len() as u16).to_le_bytes())?;
            for entry in entries.iter() {
                self.out.write_all(entry)?;
            }
        }
        let count = u32::try_from(buffers.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many command buffers"))?;
        let mut end = Vec::with_capacity(32 + buffers.len() * 16);
        let tag = match pipe {
            Pipe::Graphics => {
                end.extend(count.to_le_bytes());
                b"SUBE"
            }
            Pipe::Compute(..) => {
                end.resize(32, 0);
                end[16] = pipe_id;
                end[17] = queue;
                end[20..24].copy_from_slice(&count.to_le_bytes());
                b"SUBF"
            }
        };
        for &(address, bytes) in buffers {
            end.extend(address.to_le_bytes());
            end.extend(bytes.to_le_bytes());
        }
        self.block(tag, &end)
    }

    /// Ends the stream and writes the containers' sizes. Returns the bytes of the file.
    pub fn finish(mut self) -> io::Result<u64> {
        self.out.write_all(b"ENDS")?;
        self.stream += 4;
        let mut file = self.out.into_inner().map_err(|error| error.into_error())?;
        let containers = Self::CONTAINERS.len() as u64;
        for place in 0..containers {
            file.seek(SeekFrom::Start(place * Self::HEADER + 8))?;
            file.write_all(&((self.stream + (containers - 1 - place) * Self::HEADER) as i64).to_le_bytes())?;
        }
        file.flush()?;
        Ok(self.stream + containers * Self::HEADER)
    }
}
