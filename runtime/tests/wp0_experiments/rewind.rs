//! E-rewind (PLAN.html §5.4): the guest's REWIND is passed through unchanged. A title may submit
//! a command buffer that ends in a REWIND whose valid bit is clear, record the commands after it
//! later and then set the bit. Does the CP stop at the packet, see the CPU set the bit, and then
//! fetch the commands written after it was submitted, on the graphics queue (PFP) and on a
//! compute queue (MEC)? PAL only uses REWIND with the bit already set, on compute queues, as the
//! MEC's stand-in for PFP_SYNC_ME (`ComputeCmdBuffer::CmdExecuteIndirectCmds`).
//!
//! The commands live in GL2-bypass command memory, as guest command buffers do in the guest
//! window; the submitted IB chains into them.

use crate::harness::{Gpu, Ib, Mapped, Outcome, Words};
use agcdrv::amd::defs::cp_gfx11::mec::REWIND as Rewind;
use agcdrv::backend::platform::{Buffer, MemoryKind, QueueKind};
use std::time::{Duration, Instant};

/// The NOP where the commands are recorded later, and the command buffer, in dwords.
const AREA_DWORDS: u32 = 16;
const DWORDS: u32 = 32;

/// How long the CPU leaves the CP waiting at the REWIND before setting its valid bit.
const HOLD: Duration = Duration::from_millis(5);

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_rewind() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let mut results = gpu.memory(4096, MemoryKind::Readback)?;
    let mut commands = gpu.memory(4096, MemoryKind::Commands)?;
    println!("E-rewind: REWIND, commands written into the IB after submission, then the valid bit");
    let mut verdicts = Vec::new();
    for queue in [QueueKind::Graphics, QueueKind::Compute] {
        if !gpu.has(queue) {
            println!("{queue:?}: no such queue on this device");
            continue;
        }
        for valid_at_submit in [true, false] {
            results.fill(0)?;
            let (initial, rewind_at, area) = initial(queue, &results, valid_at_submit)?;
            commands.write(0, &bytes(&initial))?;
            let mut stub = Ib::on(queue);
            stub.indirect(commands.address(), DWORDS, true)?;
            let serial = gpu.submit(queue, &stub.finish(), &[&results, &commands])?;
            let mut note = String::new();
            if !valid_at_submit {
                // Wait for the CP to reach the REWIND, hold it there, then record and release.
                // While the GPU waits, both buffers are touched through their mappings only: the
                // valid bit is set at most 0.5 s + HOLD after submission, inside the OS timeout.
                let (seen, recording) = (Mapped::of(&results)?, Mapped::of(&commands)?);
                let started = Instant::now();
                let reached = loop {
                    if seen.u32(0) == 1 {
                        break true;
                    }
                    if started.elapsed() > Duration::from_millis(500) {
                        break false;
                    }
                    std::thread::yield_now();
                };
                std::thread::sleep(HOLD);
                let waited = seen.u32(8) == 0;
                note = format!("reached the REWIND: {reached}; stopped there for {HOLD:?}: {waited}");
                let mut recorded = Ib::on(queue);
                recorded.write(results.address() + 4, &[2])?;
                let used = recorded.dwords() as u32;
                recorded.nop(AREA_DWORDS - used, &[])?;
                recording.write(area * 4, &recorded.stream.into_words());
                recording.write((rewind_at + 1) * 4, &[rewind_word(true)]);
            }
            let finished = gpu.finished(queue, serial);
            let words = Words::of(&results)?;
            let (reached, recorded, after) = (words.u32(0), words.u32(4), words.u32(8));
            println!("{queue:?} valid at submit {valid_at_submit}: finished {finished}; reached {reached}, recorded {recorded}, after {after}{}{note}",
                if note.is_empty() { "" } else { "; " });
            if !finished {
                println!("{queue:?}: the IB did not finish in time: stopping");
                return Ok(());
            }
            let expected = if valid_at_submit { (1, 0, 3) } else { (1, 2, 3) };
            verdicts.push(format!("{queue:?}/{}: {}", if valid_at_submit { "valid" } else { "set later" },
                if (reached, recorded, after) == expected { "as expected" } else { "unexpected" }));
        }
    }
    println!("E-rewind: {}", verdicts.join("; "));
    Ok(())
}

/// The command buffer: a write saying the CP got here, the REWIND, a NOP where the commands will
/// be recorded, and a write after it. Also where the REWIND and the NOP start.
fn initial(queue: QueueKind, results: &Buffer, valid: bool) -> Outcome<(Vec<u32>, usize, usize)> {
    let mut ib = Ib::on(queue);
    ib.write(results.address(), &[1])?;
    let rewind_at = ib.dwords();
    ib.stream.raw_packet(Rewind::OPCODE, 0, &[rewind_word(valid)])?;
    let area = ib.dwords();
    ib.nop(AREA_DWORDS, &[])?;
    ib.write(results.address() + 8, &[3])?;
    let words = ib.finish();
    assert!(words.len() <= DWORDS as usize);
    let mut words = words;
    words.resize(DWORDS as usize, 0xffff_1000);
    Ok((words, rewind_at, area))
}

/// REWIND's second dword: only the valid bit (offload_enable, MEC only, stays clear as in PAL).
fn rewind_word(valid: bool) -> u32 {
    let mut packet = [0; 2];
    Rewind::VALID.set(&mut packet, u32::from(valid));
    packet[1]
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}
