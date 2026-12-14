//! E-merge: does register state survive between the IB entries of ONE kernel submission
//! (PLAN.html §9.1)? Between kernel submissions it does not when another context runs on the
//! graphics engine in between (measured 2026-11-14); merging several guest submissions into one
//! kernel submission needs it to hold inside one.
//!
//! A contender, a second device with its own graphics context, keeps submitting IBs that write
//! other values into the same registers, so that the scheduler has another context to switch to.
//! The first run of 2026-11-20 had no contender and lost nothing even between submissions: an
//! idle desktop does not switch contexts.

use crate::harness::{Gpu, Ib, Outcome, Register, Words};
use agcdrv::backend::platform::{Buffer, MemoryKind, QueueKind};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

const REPETITIONS: u32 = 200;

/// Registers that keep all 32 bits and that COPY_DATA reads back: SPI_SHADER_PGM_LO_PS,
/// SPI_SHADER_USER_DATA_PS_0..3 (SH); DB_DEPTH_CLEAR, CB_BLEND_RED, PA_CL_VPORT_XSCALE,
/// CB_COLOR0_BASE (context). The first run showed that PA_SC_WINDOW_SCISSOR_TL drops the bits
/// outside its fields and that the uconfig line-stipple registers read back as 0, so neither is a
/// control; no uconfig register is checked.
const REGISTERS: &[Register] = &[
    Register(0x2C08), Register(0x2C0C), Register(0x2C0D), Register(0x2C0E), Register(0x2C0F),
    Register(0xA00B), Register(0xA105), Register(0xA10F), Register(0xA318),
];

/// WRITE_DATA packets between setting and reading: time for a context switch to happen.
const DELAY_WRITES: u32 = 512;

/// The value the contender writes into every register.
const CONTENDER: u32 = 0xDEAD_0000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Split {
    /// Set, delay and read as three IBs of one kernel submission.
    OneSubmission,
    /// Set and delay in one kernel submission, read in the next.
    TwoSubmissions,
}

#[derive(Default)]
struct Tally {
    kept: u32,
    contender: u32,
    other: u32,
    repetitions_lost: u32,
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_merge() -> Outcome<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let contended = Arc::new(AtomicU32::new(0));
    let contender = {
        let (stop, contended) = (stop.clone(), contended.clone());
        std::thread::spawn(move || contend(&stop, &contended).map_err(|error| error.to_string()))
    };
    let result = measure(&contended);
    stop.store(true, Ordering::Relaxed);
    let contender = contender.join().map_err(|_| "the contender panicked")?;
    if let Err(error) = contender {
        println!("contender failed: {error}");
    }
    result
}

fn measure(contended: &AtomicU32) -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let stride = REGISTERS.len() as u64 * 4;
    let mut results = gpu.memory((stride * u64::from(REPETITIONS)) as usize, MemoryKind::Readback)?;
    let scratch = gpu.memory(64 * 1024, MemoryKind::Device)?;
    let (block, shadow) = gpu.shadow(MemoryKind::Device)?;
    // Let the contender start submitting.
    while contended.load(Ordering::Relaxed) < 20 {
        std::thread::yield_now();
    }
    println!("E-merge: {REPETITIONS} repetitions, {} registers each, a second context writing 0x{CONTENDER:08x}", REGISTERS.len());
    println!("{:<16} {:<7} {:>6} {:>10} {:>6} {:>10} {:>12}", "split", "shadow", "kept", "contender", "other", "reps lost", "contender IBs");
    let mut conclusion = Vec::new();
    for split in [Split::TwoSubmissions, Split::OneSubmission] {
        for shadowed in [false, true] {
            results.fill(0)?;
            let before = contended.load(Ordering::Relaxed);
            let preamble: &[u32] = if shadowed { shadow.preamble() } else { &[] };
            for repetition in 0..REPETITIONS {
                let base = results.address() + stride * u64::from(repetition);
                let mut set = if shadowed { Ib::graphics() } else { Ib::graphics_unshadowed()? };
                for (index, &register) in REGISTERS.iter().enumerate() {
                    set.set(register, &[expected(repetition, index)])?;
                }
                let mut delay = Ib::graphics();
                for k in 0..DELAY_WRITES {
                    delay.write(scratch.address() + u64::from(k % 1024) * 4, &[k])?;
                }
                let mut read = Ib::graphics();
                for (index, &register) in REGISTERS.iter().enumerate() {
                    read.copy_register(register, base + index as u64 * 4)?;
                }
                let images = [set.finish(), delay.finish(), read.finish()];
                let targets: [&Buffer; 3] = [&results, &scratch, &block];
                let finished = match split {
                    Split::OneSubmission => gpu.run_images(QueueKind::Graphics, preamble, &images, &targets)?,
                    Split::TwoSubmissions => {
                        gpu.run_images(QueueKind::Graphics, preamble, &images[..2], &targets)?
                            && gpu.run_images(QueueKind::Graphics, preamble, &images[2..], &targets)?
                    }
                };
                if !finished {
                    println!("{split:?} shadow={shadowed}: repetition {repetition} did not finish in time: stopping");
                    return Ok(());
                }
            }
            let tally = tally(&Words::of(&results)?, stride);
            let ibs = contended.load(Ordering::Relaxed) - before;
            println!("{:<16} {:<7} {:>6} {:>10} {:>6} {:>10} {:>12}", format!("{split:?}"), if shadowed { "on" } else { "off" },
                tally.kept, tally.contender, tally.other, tally.repetitions_lost, ibs);
            conclusion.push(format!("{split:?}/shadow {}: {} of {REPETITIONS} repetitions lost state",
                if shadowed { "on" } else { "off" }, tally.repetitions_lost));
        }
    }
    println!("E-merge: {}", conclusion.join("; "));
    Ok(())
}

fn tally(words: &Words, stride: u64) -> Tally {
    let mut tally = Tally::default();
    for repetition in 0..REPETITIONS {
        let mut lost = false;
        for index in 0..REGISTERS.len() {
            let value = words.u32(stride * u64::from(repetition) + index as u64 * 4);
            if value == expected(repetition, index) {
                tally.kept += 1;
            } else {
                lost = true;
                if value & 0xffff_0000 == CONTENDER { tally.contender += 1 } else { tally.other += 1 }
            }
        }
        tally.repetitions_lost += u32::from(lost);
    }
    tally
}

/// The second context: writes its own values into the registers and keeps the engine busy.
fn contend(stop: &AtomicBool, contended: &AtomicU32) -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let scratch = gpu.memory(64 * 1024, MemoryKind::Device)?;
    let mut round = 0u32;
    while !stop.load(Ordering::Relaxed) {
        let mut ib = Ib::graphics_unshadowed()?;
        for (index, &register) in REGISTERS.iter().enumerate() {
            ib.set(register, &[CONTENDER | (round & 0xff) << 8 | index as u32])?;
        }
        for k in 0..DELAY_WRITES {
            ib.write(scratch.address() + u64::from(k % 1024) * 4, &[k])?;
        }
        if !gpu.run(QueueKind::Graphics, &ib.finish(), &[&scratch])? {
            return Err("a contender IB did not finish in time".into());
        }
        contended.fetch_add(1, Ordering::Relaxed);
        round = round.wrapping_add(1);
    }
    Ok(())
}

/// A value no other context leaves in the register.
fn expected(repetition: u32, index: usize) -> u32 {
    0x5A00_0000 | (repetition << 8) | index as u32
}
