//! E-pred (PLAN.html §5.3, §7.6): does the predicate bit of a host packet switch it off while the
//! SET_PREDICATION predicate fails? The guest predicates single packets (setPacketPredication) and
//! ranges; a CP parameter command (IndexBase and the like) is two host packets, the parameter
//! packet and the WRITE_DATA capturing it into the restore slot, and both must go off together or
//! the slot keeps a parameter the game cancelled.
//!
//! Also measured: whether the predicate set in one IB still applies in the next IB entry of the
//! same kernel submission (merged guest submissions), and in the next kernel submission.
//!
//! SET_PREDICATION exists on the graphics queue only (the gfx11 CP tables list it for the PFP).

use crate::harness::{Engine, Gpu, Ib, Outcome, Register, Words, PREDICATED};
use agcdrv::amd::defs::pkt3;
use agcdrv::backend::platform::{Buffer, MemoryKind, QueueKind};

/// SPI_SHADER_USER_DATA_PS_0 and DB_DEPTH_CLEAR: they keep all 32 bits and read back (E-merge).
const SH: Register = Register(0x2C0C);
const CONTEXT: Register = Register(0xA00B);
const SH_BEFORE: u32 = 0x5100_0001;
const CONTEXT_BEFORE: u32 = 0x5100_0002;

/// What one predicated case wrote, in `results` dwords.
mod slot {
    pub const WRITE_ME: u64 = 0;
    pub const WRITE_PFP: u64 = 1;
    pub const COPY: u64 = 2;
    pub const SH: u64 = 3;
    pub const CONTEXT: u64 = 4;
    pub const CONTROL: u64 = 5;
    /// The capture of the IndexBase pair: three dwords.
    pub const CAPTURE: u64 = 8;
    pub const NEXT_ENTRY: u64 = 16;
    pub const NEXT_ENTRY_CONTROL: u64 = 17;
    pub const NEXT_SUBMISSION: u64 = 18;
    pub const NEXT_SUBMISSION_CONTROL: u64 = 19;
}

/// The capture's contents before any case ran.
const UNCAPTURED: u32 = 0xC0C0_C0C0;

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_pred() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let mut results = gpu.memory(4096, MemoryKind::Readback)?;
    // The guest's predicates are guest memory, which the host maps past GL2.
    let mut predicate = gpu.memory(256, MemoryKind::Readback)?;
    let index_buffer = gpu.memory(4096, MemoryKind::Device)?;
    println!("E-pred: packets with the predicate bit under SET_PREDICATION (Vulkan bool32, run if nonzero)");
    println!("{:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>11}", "predicate", "WD ME", "WD PFP", "COPY", "SET SH", "SET CX", "control", "IndexBase+capture");
    let mut verdicts = Vec::new();
    for value in [0u32, 1] {
        predicate.write(0, &value.to_le_bytes())?;
        results.fill(0)?;
        let capture = results.address() + slot::CAPTURE * 4;
        results.write(slot::CAPTURE as usize * 4, &[UNCAPTURED; 3].map(u32::to_le_bytes).concat())?;
        let mut ib = Ib::graphics_unshadowed()?;
        ib.set(SH, &[SH_BEFORE])?;
        ib.set(CONTEXT, &[CONTEXT_BEFORE])?;
        ib.predicate_nonzero(predicate.address())?;
        let at = |slot: u64| results.address() + slot * 4;
        ib.write_by(Engine::Me, at(slot::WRITE_ME), &[0xA0], PREDICATED)?;
        ib.write_by(Engine::Pfp, at(slot::WRITE_PFP), &[0xA1], PREDICATED)?;
        ib.copy_immediate(0xA2, at(slot::COPY), PREDICATED)?;
        ib.set_predicated(SH, &[0xA3])?;
        ib.set_predicated(CONTEXT, &[0xA4])?;
        // IndexBase as the plan encodes it: INDEX_BASE, then WRITE_DATA of that packet into the
        // restore slot, both carrying the guest's predicate bit.
        let base = index_buffer.address();
        let parameter = [agcdrv::agc::header(pkt3::INDEX_BASE, 3, PREDICATED)?, base as u32, (base >> 32) as u32];
        ib.stream.raw_packet(pkt3::INDEX_BASE, PREDICATED, &parameter[1..])?;
        ib.write_by(Engine::Me, capture, &parameter, PREDICATED)?;
        ib.predicate_off()?;
        ib.copy_register(SH, at(slot::SH))?;
        ib.copy_register(CONTEXT, at(slot::CONTEXT))?;
        ib.write(at(slot::CONTROL), &[0xA7])?;
        if !gpu.run(QueueKind::Graphics, &ib.finish(), &[&results, &predicate, &index_buffer])? {
            println!("predicate {value}: the IB did not finish in time: stopping");
            return Ok(());
        }
        let words = Words::of(&results)?;
        let read = |slot: u64| words.u32(slot * 4);
        let captured = [read(slot::CAPTURE), read(slot::CAPTURE + 1), read(slot::CAPTURE + 2)];
        let shown = |v: u32| format!("{v:#x}");
        println!("{:<10} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>11}", value,
            shown(read(slot::WRITE_ME)), shown(read(slot::WRITE_PFP)), shown(read(slot::COPY)), shown(read(slot::SH)),
            shown(read(slot::CONTEXT)), shown(read(slot::CONTROL)),
            if captured == [UNCAPTURED; 3] { "untouched".to_string() } else if captured == parameter { "captured".to_string() } else { format!("{captured:x?}") });
        let ran = [read(slot::WRITE_ME) == 0xA0, read(slot::WRITE_PFP) == 0xA1, read(slot::COPY) == 0xA2,
            read(slot::SH) == 0xA3, read(slot::CONTEXT) == 0xA4, captured == parameter];
        let skipped = [read(slot::WRITE_ME) == 0, read(slot::WRITE_PFP) == 0, read(slot::COPY) == 0,
            read(slot::SH) == SH_BEFORE, read(slot::CONTEXT) == CONTEXT_BEFORE, captured == [UNCAPTURED; 3]];
        let expected = if value == 0 { skipped } else { ran };
        let names = ["WRITE_DATA ME", "WRITE_DATA PFP", "COPY_DATA", "SET_SH_REG", "SET_CONTEXT_REG", "IndexBase pair"];
        let wrong: Vec<_> = names.iter().zip(expected).filter(|(_, ok)| !ok).map(|(name, _)| *name).collect();
        let control = read(slot::CONTROL) == 0xA7;
        verdicts.push(format!("predicate {value}: {}{}", if wrong.is_empty() { "as expected".to_string() } else { format!("unexpected for {}", wrong.join(", ")) },
            if control { "" } else { "; the unpredicated control did not run" }));
    }
    persistence(&mut gpu, &mut results, &mut predicate, &mut verdicts)?;
    println!("E-pred: {}", verdicts.join("; "));
    Ok(())
}

/// The predicate set at the end of one IB and a predicated write in the next: in the next IB
/// entry of the same kernel submission, and in the next kernel submission.
fn persistence(gpu: &mut Gpu, results: &mut Buffer, predicate: &mut Buffer, verdicts: &mut Vec<String>) -> Outcome<()> {
    predicate.write(0, &0u32.to_le_bytes())?;
    results.fill(0)?;
    let at = |slot: u64| results.address() + slot * 4;
    let set = |predicate: &Buffer| -> Outcome<Vec<u32>> {
        let mut ib = Ib::graphics_unshadowed()?;
        ib.predicate_nonzero(predicate.address())?;
        Ok(ib.finish())
    };
    let check = |write: u64, control: u64| -> Outcome<Vec<u32>> {
        let mut ib = Ib::graphics();
        ib.write_by(Engine::Me, at(write), &[0xB0], PREDICATED)?;
        ib.predicate_off()?;
        ib.write(at(control), &[0xB1])?;
        Ok(ib.finish())
    };
    // Same kernel submission, next IB entry.
    let images = [set(predicate)?, check(slot::NEXT_ENTRY, slot::NEXT_ENTRY_CONTROL)?];
    if !gpu.run_images(QueueKind::Graphics, &[], &images, &[results, predicate])? {
        println!("predicate across IB entries: did not finish in time: stopping");
        return Ok(());
    }
    // Next kernel submission.
    let first = gpu.submit(QueueKind::Graphics, &set(predicate)?, &[results, predicate])?;
    let second = gpu.submit(QueueKind::Graphics, &check(slot::NEXT_SUBMISSION, slot::NEXT_SUBMISSION_CONTROL)?, &[results, predicate])?;
    if !gpu.finished(QueueKind::Graphics, first.max(second)) {
        println!("predicate across kernel submissions: did not finish in time: stopping");
        return Ok(());
    }
    let words = Words::of(results)?;
    let read = |slot: u64| words.u32(slot * 4);
    for (name, write, control) in [("next IB entry", slot::NEXT_ENTRY, slot::NEXT_ENTRY_CONTROL), ("next kernel submission", slot::NEXT_SUBMISSION, slot::NEXT_SUBMISSION_CONTROL)] {
        let state = match (read(write), read(control)) {
            (0, 0xB1) => "predicate still applies",
            (0xB0, 0xB1) => "predicate gone",
            _ => "unexpected",
        };
        println!("failing predicate set before the {name}: write {:#x}, control {:#x}: {state}", read(write), read(control));
        verdicts.push(format!("{name}: {state}"));
    }
    Ok(())
}
