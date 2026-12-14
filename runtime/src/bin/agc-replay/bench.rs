//! `agc-replay bench`: the record path's cost on a game's own calls (PLAN §5.5, bottleneck B75).
//! Per frame: the calls, the register writes, nanoseconds a call through
//! `CommandEncoder::record` and the heap allocations it made.

use crate::replay::{Call, Capture, Frames, OfflineMemory, ReplayBuffer, ReplayMemory};
use agcdrv::agc::cmd::tables::TableConverter;
use agcdrv::agc::cmd::{CommandEncoder, CpParameter, DeviceConstants};
use agcdrv::agc::diag::{validate::Packets, Event};
use agcdrv::agc::target::{Op, Queue};
use agcdrv::agc::CommandBuffer;
use agcdrv::amd::defs::cp_gfx11::pfp::WRITE_DATA;
use agcdrv::gpu::agc::surface::RenderedImages;
use agcdrv::ir::RegisterBank;
use std::alloc::{GlobalAlloc, Layout};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Timed runs of each frame; the fastest counts, the others warm caches and predictors.
const RUNS: u32 = 7;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

/// The tool's allocator: a heap for each thread ([`crate::heap`]), counting allocations while
/// a timed run is on.
pub struct CountingAllocator;

impl CountingAllocator {
    fn count() {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

// SAFETY: every call forwards to the thread heaps unchanged; growing a block is the default
// allocation of a new one, a copy and the release of the old.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::count();
        // SAFETY: the caller's contract, forwarded.
        unsafe { crate::heap::ThreadHeaps::alloc(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller's contract; `new_size` and the old alignment make a valid layout.
        // Counted once, by the allocation.
        unsafe {
            let new = self.alloc(Layout::from_size_align_unchecked(new_size, layout.align()));
            if !new.is_null() {
                std::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size));
                self.dealloc(ptr, layout);
            }
            new
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, forwarded.
        unsafe { crate::heap::ThreadHeaps::dealloc(ptr, layout) }
    }
}

/// One call of a frame, resolved to the replay buffer it records into (null: a packet the
/// export writes on its own, into `scratch`).
struct Step<'c> {
    buffer: *mut CommandBuffer,
    queue: Queue,
    op: Op<'c>,
    function: &'c str,
    dwords: usize,
}

impl Step<'_> {
    fn record(&self, encoder: &CommandEncoder<'_>, scratch: &mut [u32]) -> agcdrv::Result<*const u32> {
        if self.buffer.is_null() {
            let out = &mut scratch[..self.dwords];
            // Standalone writers do the same size query as the exports.
            encoder.size(&self.op, self.queue)?;
            encoder.write(&self.op, self.queue, out)?;
            return Ok(out.as_ptr());
        }
        // SAFETY: a live replay buffer, sized for the frame, which only this loop writes.
        unsafe { encoder.record(self.buffer, self.queue, &self.op, self.function) }.map(|start| start.cast_const())
    }

    /// The original totals count the guest entries supplied to each successfully encoded call.
    fn register_writes(&self) -> u64 {
        match self.op {
            Op::SetRegisters { count, .. } | Op::SetRegistersIndirect { count, .. } => u64::from(count),
            Op::SetRegisterPairs { pairs, .. } => pairs.len() as u64,
            _ => 0,
        }
    }
}

#[derive(Default)]
struct BankWrites {
    single: u64,
    range: u64,
    pairs: u64,
    indirect: u64,
}

#[derive(Default)]
struct FrameCounts {
    dwords: u64,
    captures: u64,
    indirect: u64,
    banks: BTreeMap<RegisterBank, BankWrites>,
}

impl FrameCounts {
    /// Count emitted SETs, LOAD_INDEX entries and restore-slot captures outside the timed loop.
    fn observe(&mut self, step: &Step<'_>, consts: &DeviceConstants, words: &[u32]) {
        self.dwords += words.len() as u64;
        for packet in Packets::new(words).filter_map(Result::ok) {
            if let Some(set) = packet.set_registers() {
                let bank = self.banks.entry(set.bank).or_default();
                let count = set.values.len() as u64;
                if matches!(step.op, Op::SetRegisterPairs { .. }) {
                    bank.pairs += count;
                } else if count > 1
                    || step.function.ends_with("RegisterRangeDirect")
                    || matches!(step.op, Op::SetRegisters { values: None, .. })
                {
                    bank.range += count;
                } else {
                    bank.single += count;
                }
            } else if let Some(load) = packet.load_registers() {
                let bank = self.banks.entry(load.bank).or_default();
                if load.pairs {
                    bank.indirect += u64::from(load.count);
                    self.indirect += u64::from(load.count);
                } else {
                    bank.range += u64::from(load.count);
                }
            } else if packet.header.opcode() == WRITE_DATA::OPCODE && Self::is_capture(consts, packet.words) {
                self.captures += 1;
            }
        }
    }

    fn is_capture(consts: &DeviceConstants, words: &[u32]) -> bool {
        if words.len() < WRITE_DATA::WORDS as usize
            || WRITE_DATA::DST_SEL.get(words) != WRITE_DATA::enums::dst_sel::MEMORY
            || WRITE_DATA::WR_CONFIRM.get(words) == 0
        {
            return false;
        }
        let address = u64::from(words[2]) | u64::from(words[3]) << 32;
        CpParameter::ALL.into_iter().any(|parameter| {
            consts.restore(parameter) == address && words.len() == (WRITE_DATA::WORDS - 1 + parameter.dwords()) as usize
        })
    }

    fn print(&self, patch_entries: u64) {
        println!(
            "  host dwords {} CP parameter captures {} indirect table entries {} patch snapshot entries {patch_entries}",
            self.dwords, self.captures, self.indirect,
        );
        for (bank, writes) in &self.banks {
            println!(
                "  {bank:?} writes single={} range={} pairs={} indirect={}",
                writes.single, writes.range, writes.pairs, writes.indirect,
            );
        }
    }
}

struct Timing {
    best: Duration,
    allocations: u64,
    failed: bool,
}

impl Timing {
    fn measure<'a>(
        steps: impl Iterator<Item = &'a Step<'a>> + Clone,
        encoder: &CommandEncoder<'_>,
        scratch: &mut [u32],
        buffers: &mut HashMap<u64, Box<ReplayBuffer>>,
        needed: &HashMap<u64, usize>,
    ) -> Self {
        let mut timing = Self { best: Duration::MAX, allocations: 0, failed: false };
        for _ in 0..RUNS {
            for (object, dwords) in needed {
                buffers.get_mut(object).expect("resolved before timing").rewind(*dwords);
            }
            ALLOCATIONS.store(0, Ordering::Relaxed);
            COUNTING.store(true, Ordering::Relaxed);
            let start = Instant::now();
            for step in steps.clone() {
                timing.failed |= step.record(encoder, scratch).is_err();
            }
            let elapsed = start.elapsed();
            COUNTING.store(false, Ordering::Relaxed);
            timing.allocations = timing.allocations.max(ALLOCATIONS.load(Ordering::Relaxed));
            timing.best = timing.best.min(elapsed);
        }
        timing
    }

    fn ns_per_call(&self, calls: usize) -> f64 {
        if calls == 0 {
            0.0
        } else {
            self.best.as_nanos() as f64 / calls as f64
        }
    }
}

#[derive(Default)]
struct Totals {
    calls: u64,
    dropped: u64,
    registers: u64,
    time: Duration,
    allocations: u64,
    worst: Option<(u64, f64)>,
}

pub fn run(directory: &Path, frames: &Frames) -> ExitCode {
    let capture = match Capture::read(directory, frames) {
        Ok(capture) => capture,
        Err(error) => {
            eprintln!("agc-replay: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut memory = OfflineMemory::default();
    let consts = match memory.constants(capture.host) {
        Ok(consts) => consts,
        Err(error) => {
            eprintln!("agc-replay: {error}");
            return ExitCode::FAILURE;
        }
    };
    let memory = ReplayMemory::for_capture(&capture);
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let encoder = CommandEncoder::new(&tables);
    let mut buffers: HashMap<u64, Box<ReplayBuffer>> = HashMap::new();
    let mut scratch = Vec::new();
    let mut totals = Totals::default();
    let mut timing_failed = false;
    println!(
        "{:>6} {:>8} {:>8} {:>9} {:>8} {:>9} {:>6}",
        "frame", "calls", "dropped", "registers", "ns/call", "ms/frame", "allocs"
    );
    for (&frame, records) in &capture.frames {
        // Resolve the frame's calls, keep those that encode, and size each buffer for them.
        let mut steps = Vec::new();
        let mut needed: HashMap<u64, usize> = HashMap::new();
        let mut dropped = 0u64;
        let mut patch_entries = 0;
        for record in records {
            if let Event::Patch(patch) = &record.event {
                if let Some(entries) =
                    patch.indirect.as_ref().filter(|_| patch.applied).and_then(|table| table.entries.as_ref())
                {
                    patch_entries += entries.len() as u64;
                }
            }
            let Some(call) = Call::of(record) else { continue };
            let (queue, op) = (call.queue(), call.op);
            // Tables are placed once before the runs: a table rewritten at the same address within
            // the frame is timed with its last content.
            if let Op::SetRegistersIndirect { address, count, .. } = op {
                if count != 0
                    && (!call.record.indirect.as_ref().is_some_and(|table| memory.place(table))
                        || !memory.has_pairs(address, count))
                {
                    dropped += 1;
                    continue;
                }
            }
            let Ok(dwords) = encoder.size(&op, queue) else {
                dropped += 1;
                continue;
            };
            let dwords = dwords as usize;
            let buffer = match call.record.buffer {
                Some(state) => {
                    *needed.entry(state.object).or_default() += dwords;
                    buffers.entry(state.object).or_insert_with(ReplayBuffer::new).object()
                }
                None => {
                    if scratch.len() < dwords {
                        scratch.resize(dwords, 0);
                    }
                    std::ptr::null_mut()
                }
            };
            steps.push(Step { buffer, queue, op, function: call.function, dwords });
        }
        for (object, dwords) in &needed {
            buffers.get_mut(object).expect("resolved above").rewind(*dwords);
        }
        // A first run outside the timing: drop what fails (errors format messages), and let the
        // table converter make its copies, as a game's first frames do.
        let mut counts = FrameCounts::default();
        steps.retain(|step| match step.record(&encoder, &mut scratch) {
            Ok(start) => {
                // SAFETY: the successful record filled this span and no subsequent call
                // can overwrite it while the counters read it.
                counts.observe(step, &consts, unsafe { std::slice::from_raw_parts(start, step.dwords) });
                true
            }
            Err(_) => {
                dropped += 1;
                false
            }
        });
        let registers: u64 = steps.iter().map(Step::register_writes).sum();
        let frame_time = Timing::measure(steps.iter(), &encoder, &mut scratch, &mut buffers, &needed);
        let mut allocations = frame_time.allocations;
        let best = if steps.is_empty() { Duration::ZERO } else { frame_time.best };
        timing_failed |= frame_time.failed;
        let mut exports: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for step in &steps {
            exports.entry(step.function).or_default().push(step);
        }
        let exports: Vec<_> = exports
            .into_iter()
            .map(|(function, steps)| {
                let timing = Timing::measure(steps.iter().copied(), &encoder, &mut scratch, &mut buffers, &needed);
                allocations = allocations.max(timing.allocations);
                timing_failed |= timing.failed;
                (function, steps.len(), timing.ns_per_call(steps.len()), timing.allocations)
            })
            .collect();
        let calls = steps.len() as u64;
        let per_call = frame_time.ns_per_call(steps.len());
        println!(
            "{frame:>6} {calls:>8} {dropped:>8} {registers:>9} {per_call:>8.1} {:>9.3} {allocations:>6}",
            best.as_secs_f64() * 1e3
        );
        counts.print(patch_entries);
        for (function, calls, ns, allocs) in exports {
            println!("  {function:<46} {calls:>8} calls {ns:>8.1} ns/call {allocs:>6} allocs");
        }
        totals.calls += calls;
        totals.dropped += dropped;
        totals.registers += registers;
        totals.time += best;
        totals.allocations += allocations;
        if totals.worst.is_none_or(|(_, worst)| per_call > worst) {
            totals.worst = Some((frame, per_call));
        }
    }
    let frames = capture.frames.len().max(1) as f64;
    let average = totals.time.as_nanos() as f64 / totals.calls.max(1) as f64;
    println!(
        "average: {:.0} calls/frame, {:.0} register writes/frame, {average:.1} ns/call, {:.3} ms/frame, {} allocations, {} dropped",
        totals.calls as f64 / frames,
        totals.registers as f64 / frames,
        totals.time.as_secs_f64() * 1e3 / frames,
        totals.allocations,
        totals.dropped,
    );
    if let Some((frame, worst)) = totals.worst {
        println!("slowest frame {frame}: {worst:.1} ns/call");
    }
    if timing_failed {
        eprintln!("a previously warmed command failed during timing");
    }
    if totals.allocations == 0 && !timing_failed && capture.decode_errors == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
