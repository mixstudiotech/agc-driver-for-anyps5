//! What the replay stands in for (PLAN.html §15.3): process memory for the GPU-visible memory
//! whose addresses the encoders write, command buffers that grow as the game's do, and the map
//! from captured packet addresses to replayed ones. There is no GPU and no game: the driver's own
//! encoders run over the captured calls.

use agcdrv::agc::cmd::patch::Patcher;
use agcdrv::agc::cmd::tables::{TableConverter, TableMemory};
use agcdrv::agc::cmd::{CommandEncoder, DeviceConstants, HostGeneration};
use agcdrv::agc::diag::validate::Packets;
use agcdrv::agc::diag::{
    CallDetail, CallRecord, CaptureReader, Event, IndirectTable, PatchRecord, Record, SubmittedBuffer,
};
use agcdrv::agc::target::{Op, Patch, Queue};
use agcdrv::agc::{CommandBuffer, ShaderRegister};
use agcdrv::amd::defs::cp_gfx11::pfp::LOAD_SH_REG_INDEX as Load;
use agcdrv::gpu::agc::arena::Range;
use agcdrv::gpu::agc::shadow::{RegisterShadow, ShadowLayout};
use agcdrv::gpu::agc::Generation;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::io;
use std::path::Path;
use std::sync::Mutex;

/// The capture's records in sequence order, grouped by frame.
pub struct Capture {
    pub frames: BTreeMap<u64, Vec<Record>>,
    pub decode_errors: u64,
    pub host: HostGeneration,
    pub sdk_version: Option<usize>,
}

impl Capture {
    pub fn read(directory: &Path, frames: &Frames) -> io::Result<Self> {
        let (host, sdk_version) = Self::header(directory)?;
        let mut capture = Self { frames: BTreeMap::new(), decode_errors: 0, host, sdk_version };
        for record in CaptureReader::open(directory)? {
            match record {
                Ok(record) if frames.contains(record.frame) => {
                    capture.frames.entry(record.frame).or_default().push(record)
                }
                Ok(_) => {}
                Err(error) => {
                    capture.decode_errors += 1;
                    if capture.decode_errors == 1 {
                        eprintln!("agc-replay: {error}");
                    }
                }
            }
        }
        for records in capture.frames.values_mut() {
            records.sort_by_key(|record| record.sequence);
        }
        Ok(capture)
    }

    fn header(directory: &Path) -> io::Result<(HostGeneration, Option<usize>)> {
        // The version-one writer spells this field the same way on every capture header.
        let header = match std::fs::read_to_string(directory.join("header.json")) {
            Ok(header) => header,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok((HostGeneration::Gfx115, None)),
            Err(error) => return Err(error),
        };
        let target = header
            .split_once("\"target_generation\"")
            .and_then(|(_, tail)| tail.trim_start().strip_prefix(':'))
            .and_then(|tail| tail.trim_start().strip_prefix('"'))
            .and_then(|tail| tail.split_once('"').map(|(target, _)| target));
        let host = match target {
            Some("gfx12") => HostGeneration::Gfx12,
            Some("gfx11.5" | "gfx115" | "gfx1151") | None => HostGeneration::Gfx115,
            Some(target) => return Err(io::Error::other(format!("unsupported capture target {target}"))),
        };
        let sdk = header
            .split_once("\"sdk_version\"")
            .and_then(|(_, tail)| tail.trim_start().strip_prefix(':'))
            .and_then(|tail| tail.trim_start().split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|digits| digits.parse().ok());
        Ok((host, sdk))
    }
}

/// The frames to replay: `a..b` (half open) or all.
pub struct Frames(Option<std::ops::Range<u64>>);

impl Frames {
    pub fn parse(argument: Option<&str>) -> Result<Self, String> {
        let Some(argument) = argument else { return Ok(Self(None)) };
        let (start, end) = argument.split_once("..").ok_or("frames must be a..b")?;
        let parse = |value: &str| value.parse::<u64>().map_err(|error| format!("frames {argument}: {error}"));
        let (start, end) = (parse(start)?, parse(end)?);
        if start > end {
            return Err("frame range ends before it starts".into());
        }
        Ok(Self(Some(start..end)))
    }

    pub fn contains(&self, frame: u64) -> bool {
        self.0.as_ref().is_none_or(|range| range.contains(&frame))
    }

    /// Earlier calls can supply a later submission, patch or converted table.
    pub fn with_history(&self) -> Self {
        Self(self.0.as_ref().map(|range| 0..range.end))
    }

    pub fn through(frame: u64) -> Self {
        Self(frame.checked_add(1).map(|end| 0..end))
    }
}

/// The CP opcode headers are the inputs to pm4-proc's engine tables. The generated
/// modules expose numeric constants and fields, so the tool uses those same inputs for names.
pub struct OpcodeNames([Option<&'static str>; 256]);

impl OpcodeNames {
    pub fn new(host: HostGeneration) -> Self {
        let header = match host {
            HostGeneration::Gfx115 => include_str!("../../../../pm4-proc/mesa/packets/pm4_it_opcodes_gfx11.h"),
            HostGeneration::Gfx12 => include_str!("../../../../pm4-proc/mesa/packets/pm4_it_opcodes_gfx12.h"),
        };
        let mut names = [None; 256];
        for line in header.lines() {
            let Some((name, value)) = line.trim().trim_end_matches(',').split_once('=') else { continue };
            let Some(name) = name.trim().strip_prefix("IT_") else { continue };
            let Some(value) = value.trim().strip_prefix("0x") else { continue };
            if let Ok(opcode) = u8::from_str_radix(value, 16) {
                // INDIRECT_BUFFER and COND_INDIRECT_BUFFER share an opcode.
                names[usize::from(opcode)].get_or_insert(name);
            }
        }
        Self(names)
    }

    pub fn get(&self, opcode: u32) -> &'static str {
        self.0.get(opcode as usize).copied().flatten().unwrap_or("UNKNOWN")
    }
}

/// Process memory standing in for the device's GPU-visible memory. The encoders only write its
/// addresses into packets; nothing here reads them as a GPU would.
#[derive(Default)]
pub struct OfflineMemory {
    blocks: Vec<Box<[u64]>>,
}

impl OfflineMemory {
    // Stable offline GPU VAs keep a saved word stream comparable across invocations.
    pub const SHADOW_VA: u64 = 0x6000_0000_0000;
    pub const ATTRIBUTE_RING_VA: u64 = 0x6000_0040_0000;

    /// `bytes` zeroed bytes aligned to `alignment` (a power of two). The CPU address stands for
    /// the GPU address too.
    pub fn block(&mut self, bytes: usize, alignment: usize) -> *mut u8 {
        let mut block = vec![0u64; (bytes + alignment).div_ceil(8)].into_boxed_slice();
        let start = block.as_mut_ptr() as usize;
        self.blocks.push(block);
        ((start + alignment - 1) & !(alignment - 1)) as *mut u8
    }

    /// The encoders' process constants over this memory, for `host`, with the register shadow's
    /// real context-state and reset sequences.
    pub fn constants(&mut self, host: HostGeneration) -> agcdrv::Result<DeviceConstants> {
        let shadow = self.shadow(host)?;
        let (context_ops, reset_registers) = DeviceConstants::shadow_sequences(&shadow);
        Ok(DeviceConstants {
            host,
            shader_engines: 2,
            null_pixel_program: 0x6000_0004_0000,
            graphics_tmpring_size: 0,
            gds: 0x6000_0006_0000,
            restore_slot: 0x6000_0008_0000,
            display_slots: 0x6000_0009_0000,
            interrupts: 0x6000_000a_0000,
            breadcrumbs: 0,
            context_ops,
            reset_registers,
        })
    }

    pub fn shadow(&mut self, host: HostGeneration) -> agcdrv::Result<RegisterShadow> {
        let isa = match host {
            HostGeneration::Gfx115 => shader::TargetIsa::Gfx115,
            HostGeneration::Gfx12 => shader::TargetIsa::Gfx12,
        };
        let generation = Generation::of(isa)?;
        let bytes = RegisterShadow::layout(generation).bytes as usize;
        let cpu = self.block(bytes, ShadowLayout::ALIGNMENT as usize);
        RegisterShadow::new(generation, Range { cpu, gpu: Self::SHADOW_VA, bytes })
    }
}

/// The guest memory the encoders read during a replay: the captured snapshots of indirect
/// register tables, mapped at their captured addresses so the table converter sees the live
/// run's addresses; and the converter's copies, in process memory.
#[derive(Default)]
pub struct ReplayMemory {
    guest: Mutex<GuestPages>,
    copies: Mutex<ReplayCopies>,
}

impl TableMemory for ReplayMemory {
    fn store_pairs(&self, pairs: &[ShaderRegister]) -> agcdrv::Result<u64> {
        self.copies.lock().unwrap().store(pairs)
    }
}

#[derive(Default)]
struct ReplayCopies {
    bytes: u64,
    words: BTreeMap<u64, Box<[u32]>>,
}

impl ReplayCopies {
    const BASE: u64 = 0x6001_0000_0000;

    fn store(&mut self, pairs: &[ShaderRegister]) -> agcdrv::Result<u64> {
        let address = Self::BASE + self.bytes;
        let bytes = (pairs.len() as u64 * 8).max(8);
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .filter(|&size| size < 1 << 32)
            .ok_or_else(|| agcdrv::Error::invalid("offline table-copy address space exhausted"))?;
        let words = pairs.iter().flat_map(|pair| [pair.offset, pair.value]).collect();
        self.words.insert(address, words);
        Ok(address)
    }
}

impl ReplayMemory {
    /// Reserve overlapping guest mappings as one extent. A captured table can cross a
    /// Windows allocation-granularity boundary, including one used by an earlier table.
    pub fn for_capture(capture: &Capture) -> Self {
        let mut memory = Self::default();
        let guest = memory.guest.get_mut().unwrap();
        let mut ranges: Vec<_> = capture
            .frames
            .values()
            .flatten()
            .flat_map(|record| match &record.event {
                Event::Call(call) => [call.indirect.as_ref(), None],
                Event::Patch(patch) if patch.applied => [patch.indirect.as_ref(), patch.guest_input.as_ref()],
                _ => [None, None],
            })
            .flatten()
            .filter_map(|table| {
                let (start, end) = Self::table_extent(table)?;
                GuestPages::aligned(start, end)
            })
            .collect();
        ranges.sort_unstable();
        let mut ranges = ranges.into_iter().peekable();
        while let Some((start, mut end)) = ranges.next() {
            while ranges.peek().is_some_and(|&(next, _)| next <= end) {
                end = end.max(ranges.next().expect("checked above").1);
            }
            // If a range collides with process memory, later placement can still map
            // individual snapshots outside that collision.
            guest.map(start, end);
        }
        memory
    }

    fn table_extent(table: &IndirectTable) -> Option<(u64, u64)> {
        let entries = table.entries.as_ref()?;
        if entries.is_empty() || entries.len() != table.count as usize {
            return None;
        }
        let start = table.address.checked_add(u64::from(table.first) * 8)?;
        let end = start.checked_add(u64::from(table.count) * 8)?;
        (start & 3 == 0 && start >= GuestPages::GRANULE && end <= OfflineMemory::SHADOW_VA).then_some((start, end))
    }

    /// Writes a captured table at its guest address. False when the capture could not read it,
    /// or when the address is taken by something else in this process.
    pub fn place(&self, table: &IndirectTable) -> bool {
        let Some(entries) = &table.entries else { return false };
        if entries.is_empty() && table.count == 0 {
            return true;
        }
        let Some((address, end)) = Self::table_extent(table) else { return false };
        let mut guest = self.guest.lock().unwrap();
        if !guest.map(address, end) {
            return false;
        }
        // SAFETY: the initialized pair range is inside a single reservation mapped above.
        // Only the replay can be using these pages.
        unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr(), address as *mut ShaderRegister, entries.len()) };
        guest.mark(address, end);
        true
    }

    pub fn has_pairs(&self, address: u64, count: u32) -> bool {
        count == 0 || self.guest.lock().unwrap().contains(address, u64::from(count) * 8)
    }

    /// Gives the register model a bounded view of an initialized table.
    pub fn with_words<T>(&self, address: u64, dwords: usize, read: impl FnOnce(&[u32]) -> T) -> Option<T> {
        if let Some(words) = self.copies.lock().unwrap().words.get(&address) {
            return words.get(..dwords).map(read);
        }
        let bytes = u64::try_from(dwords).ok()?.checked_mul(4)?;
        let guest = self.guest.lock().unwrap();
        if !guest.contains(address, bytes) {
            return None;
        }
        // SAFETY: address alignment and the initialized extent were checked against replay memory.
        Some(read(unsafe { std::slice::from_raw_parts(address as *const u32, dwords) }))
    }
}

#[derive(Default)]
struct GuestPages {
    mapped: BTreeMap<u64, u64>,
    initialized: BTreeMap<u64, u64>,
}

impl GuestPages {
    /// Windows' allocation granularity: guest pages are mapped in these units.
    const GRANULE: u64 = 0x1_0000;

    fn aligned(start: u64, end: u64) -> Option<(u64, u64)> {
        let first = start & !(Self::GRANULE - 1);
        let end = end.checked_next_multiple_of(Self::GRANULE)?;
        (first != 0 && first < end).then_some((first, end))
    }

    fn map(&mut self, address: u64, end: u64) -> bool {
        let Some((first, end)) = Self::aligned(address, end) else { return false };
        if Self::covers(&self.mapped, first, end) {
            return true;
        }
        let overlaps = self.mapped.range(..=first).next_back().is_some_and(|(_, &limit)| first < limit)
            || self.mapped.range(first..end).next().is_some();
        if overlaps || !Self::commit(first, end - first) {
            return false;
        }
        self.mapped.insert(first, end);
        true
    }

    fn contains(&self, address: u64, bytes: u64) -> bool {
        address != 0
            && address & 3 == 0
            && address.checked_add(bytes).is_some_and(|end| {
                Self::covers(&self.initialized, address, end) && Self::covers(&self.mapped, address, end)
            })
    }

    fn covers(ranges: &BTreeMap<u64, u64>, start: u64, end: u64) -> bool {
        ranges.range(..=start).next_back().is_some_and(|(_, &limit)| end <= limit)
    }

    fn mark(&mut self, mut start: u64, mut end: u64) {
        if let Some((&previous, &limit)) = self.initialized.range(..=start).next_back() {
            if start <= limit {
                start = previous;
                end = end.max(limit);
            }
        }
        while let Some((&next, &limit)) = self.initialized.range(start..=end).next() {
            self.initialized.remove(&next);
            end = end.max(limit);
        }
        self.initialized.insert(start, end);
    }

    #[cfg(all(windows, feature = "wddm"))]
    fn commit(address: u64, bytes: u64) -> bool {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
        // SAFETY: reserves and commits fresh memory at a fixed address; fails if it is taken.
        let at =
            unsafe { VirtualAlloc(address as *const c_void, bytes as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        at as u64 == address
    }

    #[cfg(not(all(windows, feature = "wddm")))]
    fn commit(_address: u64, _bytes: u64) -> bool {
        false
    }
}

#[cfg(all(windows, feature = "wddm"))]
impl Drop for GuestPages {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        for &address in self.mapped.keys() {
            // SAFETY: each address is the base of a reservation this replay owns.
            unsafe { VirtualFree(address as *mut c_void, 0, MEM_RELEASE) };
        }
    }
}

/// A command buffer of the replay: chunks of process memory, a new one whenever the encoder needs
/// more room, as the game's allocation callback gives one. Chunks are kept, so patches reach every
/// packet.
pub struct ReplayBuffer {
    buffer: CommandBuffer,
    chunks: Vec<Box<[u32]>>,
}

impl ReplayBuffer {
    const CHUNK_DWORDS: usize = 1 << 20;

    pub fn new() -> Box<Self> {
        let null = std::ptr::null_mut();
        let buffer = CommandBuffer {
            bottom: null,
            top: null,
            cursor_up: null,
            cursor_down: null,
            callback: Some(Self::grow),
            user_data: std::ptr::null_mut(),
            reserved_dw: 0,
        };
        let mut this = Box::new(Self { buffer, chunks: Vec::new() });
        this.buffer.user_data = &mut *this as *mut Self as *mut c_void;
        this
    }

    /// The game's view: what the record exports are given.
    pub fn object(&mut self) -> *mut CommandBuffer {
        &mut self.buffer
    }

    /// Starts a chunk of at least `dwords` dwords, so a frame's commands fit without callbacks.
    pub fn reserve(&mut self, dwords: usize) {
        let mut chunk = vec![0u32; dwords.max(Self::CHUNK_DWORDS)].into_boxed_slice();
        let bottom = chunk.as_mut_ptr();
        self.buffer.bottom = bottom;
        // SAFETY: one past the end of the chunk.
        self.buffer.top = unsafe { bottom.add(chunk.len()) };
        self.buffer.cursor_up = bottom;
        self.buffer.cursor_down = std::ptr::null_mut();
        self.chunks.push(chunk);
    }

    /// Starts over at the bottom of the current chunk when it holds `dwords`, else in a new one:
    /// a frame of the benchmark recorded again in the same memory.
    pub fn rewind(&mut self, dwords: usize) {
        match self.chunks.last() {
            Some(chunk) if chunk.len() >= dwords => self.buffer.cursor_up = self.buffer.bottom,
            _ => self.reserve(dwords),
        }
    }

    fn location(&self, object: u64, dwords: usize) -> Option<Location> {
        let chunk = self.chunks.len().checked_sub(1)?;
        let words = &self.chunks[chunk];
        let end = (self.buffer.cursor_up as usize).checked_sub(words.as_ptr() as usize)? / 4;
        let first = end.checked_sub(dwords)?;
        (end <= words.len()).then_some(Location { object: Some(object), chunk, first, dwords })
    }

    /// The allocation callback: a new chunk.
    unsafe extern "sysv64" fn grow(_buffer: *mut CommandBuffer, dwords: u32, user: *mut c_void) -> bool {
        // SAFETY: `user` is the boxed ReplayBuffer whose `buffer` the encoder is growing; the
        // writer holds no reference into it across the callback.
        let this = unsafe { &mut *(user as *mut Self) };
        this.reserve(dwords as usize);
        true
    }
}

/// One call to replay through the record path, as the export layer made it.
pub struct Call<'c> {
    pub sequence: u64,
    pub record: &'c CallRecord,
    pub op: Op<'c>,
    pub function: &'c str,
}

impl<'c> Call<'c> {
    /// The captured calls that recorded into a command buffer, or wrote a packet on their own.
    pub fn of(record: &'c Record) -> Option<Self> {
        let Event::Call(call) = &record.event else { return None };
        // Legacy captures can contain a 22-dword ContextStateOp reservation with no host counterpart.
        if matches!(call.detail, CallDetail::Reserve { .. }) {
            return None;
        }
        let op = call.op.as_ref()?.op();
        Some(Self { sequence: record.sequence, record: call, op, function: &call.function })
    }

    pub fn queue(&self) -> Queue {
        self.record.queue
    }
}

#[derive(Clone, Copy)]
pub struct AddressRange {
    pub start: u64,
    pub end: u64,
}

impl AddressRange {
    pub fn new(start: u64, dwords: u32) -> Option<Self> {
        let end = start.checked_add(u64::from(dwords) * 4)?;
        (start != 0 && start & 3 == 0 && start < end).then_some(Self { start, end })
    }

    pub fn contains(self, address: u64) -> bool {
        (self.start..self.end).contains(&address)
    }

    pub fn parse_number(text: &str) -> Result<u64, std::num::ParseIntError> {
        match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
            Some(hex) => u64::from_str_radix(hex, 16),
            None => text.parse(),
        }
    }
}

/// A range wholly inside one replay allocation. Patches operate on bounded slices.
#[derive(Clone, Copy)]
pub struct Location {
    object: Option<u64>,
    chunk: usize,
    first: usize,
    dwords: usize,
}

impl Location {
    fn range(self) -> std::ops::Range<usize> {
        self.first..self.first + self.dwords
    }

    fn through(self, last: Self) -> Option<Self> {
        let dwords = last.range().end.checked_sub(self.first)?;
        (self.object == last.object && self.chunk == last.chunk && dwords >= self.dwords)
            .then_some(Self { dwords, ..self })
    }
}

pub struct Recorded {
    pub location: Option<Location>,
    pub error: Option<agcdrv::Error>,
}

#[derive(Clone, Copy)]
pub struct ReplayedCall<'c> {
    pub captured: AddressRange,
    pub location: Location,
    pub sequence: u64,
    pub record: &'c CallRecord,
}

/// Commands present when a submitted guest range was recorded, in address order.
pub struct Submitted<'c> {
    pub calls: Vec<ReplayedCall<'c>>,
    pub missing_dwords: u32,
}

impl<'c> Submitted<'c> {
    fn find(active: &BTreeMap<u64, ReplayedCall<'c>>, buffer: SubmittedBuffer) -> Self {
        let Some(range) = AddressRange::new(buffer.address, buffer.dwords) else {
            return Self { calls: Vec::new(), missing_dwords: buffer.dwords };
        };
        let calls: Vec<_> = active
            .range(range.start..range.end)
            .map(|(_, &call)| call)
            .filter(|call| call.captured.end <= range.end)
            .collect();
        let covered: u64 = calls.iter().map(|call| (call.captured.end - call.captured.start) / 4).sum();
        Self { calls, missing_dwords: buffer.dwords - covered as u32 }
    }

    pub fn words(&self, replay: &Replay<'_, '_>) -> Vec<u32> {
        self.calls.iter().flat_map(|call| replay.words(call.location).iter().copied()).collect()
    }
}

/// The replay's allocations and the most recent command at each captured address. Submissions
/// and patches consult the address map at their own sequence number.
pub struct Replay<'k, 'c> {
    encoder: CommandEncoder<'k>,
    patcher: Patcher<'k>,
    memory: &'k ReplayMemory,
    buffers: HashMap<u64, Box<ReplayBuffer>>,
    standalone: Vec<Box<[u32]>>,
    chunk_addresses: HashMap<(Option<u64>, usize), u64>,
    next_chunk_address: u64,
    active: BTreeMap<u64, ReplayedCall<'c>>,
    /// Patches skipped, by export: no replayed packet at their address, or one of another kind.
    stale: BTreeMap<String, u64>,
    pub restored_tables: u64,
    pub missing_companions: u64,
}

impl<'k, 'c> Replay<'k, 'c> {
    pub fn new(tables: &'k TableConverter<'k>, memory: &'k ReplayMemory) -> Self {
        Self {
            encoder: CommandEncoder::new(tables),
            patcher: Patcher::new(tables),
            memory,
            buffers: HashMap::new(),
            standalone: Vec::new(),
            chunk_addresses: HashMap::new(),
            next_chunk_address: 0x6002_0000_0000,
            active: BTreeMap::new(),
            stale: BTreeMap::new(),
            restored_tables: 0,
            missing_companions: 0,
        }
    }

    /// Captured patches whose target could not be matched to a record call, e.g. SDK copies.
    pub fn stale(&self) -> &BTreeMap<String, u64> {
        &self.stale
    }

    /// Replays a call and remembers its footprint, including defined NOP filler on a record error.
    pub fn call(&mut self, call: &Call<'c>) -> Recorded {
        let recorded = match self.encode(call) {
            Ok(recorded) => recorded,
            Err(error) => Recorded { location: None, error: Some(error) },
        };
        let address = call.record.returned_packet.filter(|&packet| packet != 0).unwrap_or(call.record.address);
        // A failed standalone writer need not have produced any live words.
        let published = call.record.encoded || matches!(call.record.detail, CallDetail::Emit);
        if let Some(captured) = AddressRange::new(address, call.record.dwords).filter(|_| published) {
            self.forget(captured);
            if let Some(location) = recorded.location {
                self.active
                    .insert(address, ReplayedCall { captured, location, sequence: call.sequence, record: call.record });
            }
        }
        if let Some(location) = recorded.location {
            let key = (location.object, location.chunk);
            self.chunk_addresses.entry(key).or_insert_with(|| {
                let dwords = match location.object {
                    Some(object) => self.buffers[&object].chunks[location.chunk].len(),
                    None => self.standalone[location.chunk].len(),
                };
                let address = self.next_chunk_address;
                self.next_chunk_address += dwords.max(1) as u64 * 4;
                address
            });
        }
        recorded
    }

    fn encode(&mut self, call: &Call<'_>) -> agcdrv::Result<Recorded> {
        let queue = call.queue();
        if let Op::SetRegistersIndirect { bank, address, count } = call.op {
            if count != 0
                && !call.record.indirect.as_ref().is_some_and(|table| {
                    table.bank == bank && table.address == address && table.first == 0
                        && table.count == count && self.memory.place(table)
                })
            {
                return Err(agcdrv::Error::unsupported("the capture has no copy of this indirect table"));
            }
        }
        let dwords = self.encoder.size(&call.op, queue)? as usize;
        let Some(state) = call.record.buffer else {
            let mut words = vec![0; dwords].into_boxed_slice();
            self.encoder.write(&call.op, queue, &mut words)?;
            let chunk = self.standalone.len();
            self.standalone.push(words);
            return Ok(Recorded { location: Some(Location { object: None, chunk, first: 0, dwords }), error: None });
        };
        let buffer = self.buffers.entry(state.object).or_insert_with(ReplayBuffer::new);
        if dwords == 0 && buffer.chunks.is_empty() {
            buffer.reserve(0);
        }
        let before = buffer.buffer.cursor_up;
        // SAFETY: a live replay buffer, which only this call writes.
        let error = unsafe { self.encoder.record(buffer.object(), queue, &call.op, call.function) }.err();
        // Once space is reserved, a write error still advances the cursor and fills the
        // range with NOPs.
        let location =
            if dwords == 0 || before != buffer.buffer.cursor_up { buffer.location(state.object, dwords) } else { None };
        Ok(Recorded { location, error })
    }

    fn forget(&mut self, captured: AddressRange) {
        if let Some((&start, call)) = self.active.range(..captured.start).next_back() {
            if call.captured.end > captured.start {
                self.active.remove(&start);
            }
        }
        while let Some((&start, _)) = self.active.range(captured.start..captured.end).next() {
            self.active.remove(&start);
        }
    }

    pub fn words(&self, location: Location) -> &[u32] {
        let chunk = match location.object {
            Some(object) => &self.buffers[&object].chunks[location.chunk],
            None => &self.standalone[location.chunk],
        };
        &chunk[location.range()]
    }

    /// A stable offline address for this location. It can identify the same replayed call
    /// in a later `dump --address` invocation.
    pub fn address(&self, location: Location) -> u64 {
        self.chunk_addresses[&(location.object, location.chunk)] + location.first as u64 * 4
    }

    pub fn submitted(&self, buffer: SubmittedBuffer) -> Submitted<'c> {
        Submitted::find(&self.active, buffer)
    }

    /// Queue zero is graphics in the submission ABI. The remaining supported IDs name ACBs.
    pub fn queue(id: u32) -> Queue {
        if id == 0 {
            Queue::Graphics
        } else {
            Queue::Compute
        }
    }

    /// Replays a patch the live run applied and returns the affected footprint.
    pub fn patch(&mut self, record: &PatchRecord) -> Option<agcdrv::Result<(Location, Queue)>> {
        if !record.applied {
            return None;
        }
        let Some(&call) = self.active.get(&record.packet) else {
            *self.stale.entry(format!("{} (no replayed packet)", record.function)).or_default() += 1;
            return None;
        };
        let operation = call.record.op.as_ref().map_or("", |op| op.variant());
        if record.operation.is_some_and(|patch| !Self::fits(patch, operation)) {
            *self.stale.entry(format!("{} (packet of {operation})", record.function)).or_default() += 1;
            return None;
        }
        Some(self.apply_patch(call, record))
    }

    fn apply_patch(&mut self, call: ReplayedCall<'_>, record: &PatchRecord) -> agcdrv::Result<(Location, Queue)> {
        let queue = call.record.queue;
        let mut location = call.location;
        let operation = match (record.operation, record.range_end) {
            (Some(Patch::CondExecEnd(end)), _) => {
                let range = self.patch_range(call, end)?;
                let end = self.words(range).as_ptr_range().end as u64;
                Some(Patch::CondExecEnd(end))
            }
            (None, Some(end)) => {
                location = self.patch_range(call, end)?;
                None
            }
            (None, None) => return Err(agcdrv::Error::invalid("patch has no operation or range")),
            (operation, _) => operation,
        };
        // An older capture only contains host pairs, read *after* the live patch.
        // Its values are already suitable for the LOAD and must not enter the guest converter.
        let mut postimage = None;
        if let Some(patch @ (Patch::IndirectAddress { .. } | Patch::IndirectCount { .. })) = operation {
            let load = Packets::new(self.words(location)).next().and_then(Result::ok)
                .and_then(|packet| packet.load_registers())
                .ok_or_else(|| agcdrv::Error::invalid("table patch does not target a LOAD"))?;
            let (bank, input_address, first, count) = match patch {
                Patch::IndirectAddress { bank, address } => (bank, address, 0, load.count),
                Patch::IndirectCount { bank, count, add } => (bank, load.address, if add { load.count } else { 0 }, count),
                _ => unreachable!(),
            };
            let total = first.checked_add(count).filter(|&n| n <= Load::NUM_DWORDS.field.get(u32::MAX))
                .ok_or_else(|| agcdrv::Error::invalid("indirect table count overflow"))?;
            if bank != load.bank || !load.direct || !load.pairs {
                return Err(agcdrv::Error::invalid("table patch and LOAD disagree"));
            }
            if let Some(input) = &record.guest_input {
                if input.bank != bank || input.address != input_address || input.first != first || input.count != count
                    || !self.memory.place(input) || !self.memory.has_pairs(input_address, total) {
                    return Err(agcdrv::Error::unsupported("the capture has incomplete input for this table patch"));
                }
            } else if !(record.companion.is_some() && matches!(patch, Patch::IndirectCount { add: false, .. })
                && (self.patcher.resizes_copy(load.address) || (total <= load.count && self.memory.has_pairs(load.address, total)))) {
                let table = record.indirect.as_ref().ok_or_else(|| agcdrv::Error::unsupported("missing patched LOAD table"))?;
                if table.bank != bank || table.first != first || table.count != count
                    || (first != 0 && table.address != load.address)
                    || (table.address & 3 != 0 || table.address >> 48 != 0)
                    || (count != 0 && !self.memory.place(table)) || !self.memory.has_pairs(table.address, total) {
                    return Err(agcdrv::Error::unsupported("the capture does not cover the patched LOAD table"));
                }
                postimage = Some((table.address, total));
            }
        }
        let chunk = match location.object {
            Some(object) => &mut self.buffers.get_mut(&object).expect("recorded buffer").chunks[location.chunk],
            None => &mut self.standalone[location.chunk],
        };
        let words = &mut chunk[location.range()];
        let found = words.first().copied().unwrap_or(0);
        let address = words.as_ptr() as u64;
        if let Some((table, count)) = postimage {
            if let Some(companion) = &record.companion {
                if words.len() != Load::WORDS as usize + companion.len() {
                    return Err(agcdrv::Error::invalid("recorded LOAD companion length differs from the replay"));
                }
                words[Load::WORDS as usize..].copy_from_slice(companion);
            } else if words.len() > Load::WORDS as usize {
                self.missing_companions += 1;
            }
            Load::MEM_ADDR_LO.set(words, table as u32 >> Load::MEM_ADDR_LO.field.shift);
            Load::MEM_ADDR_HI.set(words, (table >> 32) as u32);
            Load::NUM_DWORDS.set(words, count);
            self.restored_tables += 1;
            return Ok((location, queue));
        }
        let result = match operation {
            // SAFETY: the footprint and any indirect memory were checked above; only this
            // replay mutates them.
            Some(patch) => unsafe { self.patcher.apply(words, queue, address, patch) },
            None => {
                self.patcher.set_range_predication(words, record.arguments.first().is_some_and(|&value| value != 0))
            }
        };
        result.map_err(|error| {
            agcdrv::Error::invalid(format!("{error} (found {found:#010x}, recorded by {})", call.record.function))
        })?;
        Ok((location, queue))
    }

    fn patch_range(&self, call: ReplayedCall<'_>, end: u64) -> agcdrv::Result<Location> {
        let invalid = || agcdrv::Error::unsupported("patch range is not contiguous in the replay");
        if end < call.captured.end {
            return Err(invalid());
        }
        let mut captured_end = call.captured.start;
        let mut replay_end = call.location.first;
        let mut location = call.location;
        for (_, next) in self.active.range(call.captured.start..end) {
            if next.captured.start != captured_end || next.location.first != replay_end {
                return Err(invalid());
            }
            location = call.location.through(next.location).ok_or_else(invalid)?;
            captured_end = next.captured.end;
            replay_end = next.location.range().end;
        }
        (captured_end == end).then_some(location).ok_or_else(invalid)
    }

    /// Whether `patch` applies to a command of the captured operation `variant`.
    fn fits(patch: Patch, variant: &str) -> bool {
        let expected = match patch {
            Patch::Nop | Patch::Predicate(_) => return true,
            Patch::IndirectAddress { .. } | Patch::IndirectCount { .. } => "SetRegistersIndirect",
            Patch::CondExecAddress(_) | Patch::CondExecEnd(_) => "CondExec",
            Patch::DmaDestination(_) | Patch::DmaSource(_) => "DmaData",
            Patch::JumpTarget { .. } | Patch::JumpTargetPolicy { .. } => "Jump",
            Patch::ReleaseAddress(_) | Patch::ReleaseData(_) | Patch::ReleaseCaches(_) | Patch::ReleaseEvent(_) => {
                "Release"
            }
            Patch::Rewind(_) => "Notice",
            Patch::WaitAddress(_) | Patch::WaitReference(_) | Patch::WaitMask(_) | Patch::WaitFunction(_) => "Wait",
            Patch::WriteDataAddress(_) | Patch::WriteDataDestination { .. } | Patch::WriteDataCachePolicy(_) => {
                "WriteData"
            }
            Patch::AcquireEngine(_) => "Acquire",
        };
        variant == expected
    }
}
