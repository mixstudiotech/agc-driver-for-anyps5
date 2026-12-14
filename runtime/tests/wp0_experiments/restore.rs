//! E-restore (PLAN.html §7.6): CP draw parameters are captured by a WRITE_DATA into the restore
//! slot, an executable IB, and the next kernel submission's preamble calls the slot as an IB2. The
//! prefetch parser runs ahead of the micro engine: does the call fetch the slot before the last
//! capture of the previous submission has been written?
//!
//! The slot holds one WRITE_DATA; each repetition's capture rewrites its address and value, and
//! the call writes repetition `r` into result `r` when it fetched the new contents. A stale fetch
//! leaves result `r` untouched (and writes an earlier result again). The micro engine is kept
//! behind the parser by a run of confirmed writes to GL2-bypass memory before the capture.
//!
//! Positive controls: the capture and the call in the same IB, and in two IB entries of one
//! kernel submission, where nothing but the sync under test separates them.

use crate::harness::{Gpu, Ib, Outcome, Words};
use agcdrv::backend::platform::{Buffer, MemoryKind, QueueKind};

const REPETITIONS: u32 = 200;
/// The slot: WRITE_DATA (5 dwords) and padding.
const SLOT_DWORDS: u32 = 8;
/// Confirmed writes ahead of the capture.
const DELAYS: [u32; 3] = [0, 256, 2048];
/// The result a fetch of the slot's first contents writes.
const SPARE: u64 = REPETITIONS as u64;
const UNWRITTEN: u32 = 0xffff_ffff;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Layout {
    /// Capture and call in one IB.
    SameIb,
    /// Two IB entries of one kernel submission.
    SameSubmission,
    /// Two kernel submissions, queued back to back.
    NextSubmission,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Sync {
    None,
    /// PFP_SYNC_ME before the call.
    PfpSyncMe,
    /// The runtime's register shadow preamble before the call, as the current engine orders them:
    /// it waits at the PFP for a bottom-of-pipe event, but has no PFP_SYNC_ME.
    Preamble,
}

const CASES: &[(Layout, Sync)] = &[
    (Layout::SameIb, Sync::None),
    (Layout::SameIb, Sync::PfpSyncMe),
    (Layout::SameSubmission, Sync::None),
    (Layout::SameSubmission, Sync::PfpSyncMe),
    (Layout::NextSubmission, Sync::None),
    (Layout::NextSubmission, Sync::PfpSyncMe),
    (Layout::NextSubmission, Sync::Preamble),
];

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_restore() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let mut results = gpu.memory(4 * (REPETITIONS as usize + 64), MemoryKind::Readback)?;
    let scratch = gpu.memory(16 * 1024, MemoryKind::Readback)?;
    let mut slot = gpu.memory(4096, MemoryKind::Commands)?;
    let (block, shadow) = gpu.shadow(MemoryKind::Device)?;
    println!("E-restore: {REPETITIONS} repetitions; result r holds r when the call fetched the new slot (fresh), is unwritten when it fetched an old one (stale)");
    println!("{:<15} {:<10} {:>6} {:>6} {:>6} {:>6} {:>12}", "layout", "sync", "delay", "fresh", "stale", "other", "first fetch");
    let mut verdicts = Vec::new();
    for &(layout, sync) in CASES {
        for delay in DELAYS {
            results.fill(0xff)?;
            slot.write(0, &initial_slot(&results)?)?;
            for repetition in 0..REPETITIONS {
                let target = results.address() + u64::from(repetition) * 4;
                let mut capture = Ib::graphics_unshadowed()?;
                for k in 0..delay {
                    capture.write(scratch.address() + u64::from(k % 4096) * 4, &[k])?;
                }
                // The capture rewrites the slot's WRITE_DATA: its address and value.
                capture.write(slot.address() + 8, &[target as u32, (target >> 32) as u32, repetition])?;
                let mut call = Ib::graphics();
                match sync {
                    Sync::None => {}
                    Sync::PfpSyncMe => call.pfp_sync_me()?,
                    Sync::Preamble => call.stream.extend(shadow.preamble()),
                }
                call.indirect(slot.address(), SLOT_DWORDS, false)?;
                let targets: [&Buffer; 4] = [&results, &scratch, &slot, &block];
                let finished = match layout {
                    Layout::SameIb => {
                        capture.stream.extend(call.stream.words());
                        gpu.run(QueueKind::Graphics, &capture.finish(), &targets)?
                    }
                    Layout::SameSubmission => gpu.run_images(QueueKind::Graphics, &[], &[capture.finish(), call.finish()], &targets)?,
                    Layout::NextSubmission => {
                        gpu.submit(QueueKind::Graphics, &capture.finish(), &targets)?;
                        let second = gpu.submit(QueueKind::Graphics, &call.finish(), &targets)?;
                        gpu.finished(QueueKind::Graphics, second)
                    }
                };
                if !finished {
                    println!("{layout:?} {sync:?} delay {delay}: repetition {repetition} did not finish in time: stopping");
                    return Ok(());
                }
            }
            let words = Words::of(&results)?;
            let (fresh, stale, other) = tally(&words);
            let first = match words.u32(SPARE * 4) { UNWRITTEN => "new", 0xEEEE_EEEE => "old", _ => "other" };
            println!("{:<15} {:<10} {:>6} {:>6} {:>6} {:>6} {:>12}", format!("{layout:?}"), format!("{sync:?}"), delay, fresh, stale, other, first);
            if delay == DELAYS[DELAYS.len() - 1] {
                verdicts.push(format!("{layout:?}/{sync:?}: {stale} stale, {other} other of {REPETITIONS}"));
            }
        }
    }
    println!("E-restore (delay {}): {}", DELAYS[DELAYS.len() - 1], verdicts.join("; "));
    Ok(())
}

/// The slot's first contents: WRITE_DATA of 0xEEEE_EEEE to the spare result.
fn initial_slot(results: &Buffer) -> Outcome<Vec<u8>> {
    let mut ib = Ib::graphics();
    ib.write(results.address() + SPARE * 4, &[0xEEEE_EEEE])?;
    let words = ib.finish();
    assert_eq!(words.len(), SLOT_DWORDS as usize, "the slot is one WRITE_DATA and padding");
    Ok(words.iter().flat_map(|word| word.to_le_bytes()).collect())
}

/// Fresh, stale and other results.
fn tally(words: &Words) -> (u32, u32, u32) {
    let mut counts = (0, 0, 0);
    for repetition in 0..REPETITIONS {
        match words.u32(u64::from(repetition) * 4) {
            value if value == repetition => counts.0 += 1,
            UNWRITTEN => counts.1 += 1,
            _ => counts.2 += 1,
        }
    }
    counts
}
