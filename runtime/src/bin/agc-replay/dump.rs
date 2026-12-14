//! Lists the host packets visible at each captured submission.

use crate::replay::{Call, Capture, Frames, OfflineMemory, OpcodeNames, Replay, ReplayMemory, Submitted};
use agcdrv::agc::cmd::tables::TableConverter;
use agcdrv::agc::diag::{validate::Packets, Event};
use agcdrv::gpu::agc::surface::RenderedImages;
use std::error::Error;
use std::path::Path;

pub fn run(directory: &Path, frames: &Frames, address: Option<u64>) -> Result<bool, Box<dyn Error>> {
    let capture = Capture::read(directory, &frames.with_history())?;
    let constants = OfflineMemory::default().constants(capture.host)?;
    let memory = ReplayMemory::for_capture(&capture);
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&constants, &memory, &rendered);
    let mut replay = Replay::new(&tables, &memory);
    let opcodes = OpcodeNames::new(capture.host);
    let mut matched = false;
    let mut failed = 0;
    for (&frame, records) in &capture.frames {
        for record in records {
            if let Some(call) = Call::of(record) {
                failed += usize::from(replay.call(&call).error.is_some());
                continue;
            }
            match &record.event {
                Event::Patch(patch) => failed += usize::from(replay.patch(patch).is_some_and(|result| result.is_err())),
                Event::Submit(submit) if frames.contains(frame) => {
                    let mut heading = false;
                    let queue = submit.queue.map_or_else(|| "unknown".into(), |queue| format!("{queue:#x}"));
                    if address.is_none() && submit.buffers.is_empty() {
                        println!(
                            "frame {frame} submit #{} {} queue={queue} (no buffers)",
                            record.sequence, submit.function
                        );
                    }
                    for &buffer in &submit.buffers {
                        let submitted = replay.submitted(buffer);
                        let focus = address.and_then(|address| focus_call(&replay, &submitted, address));
                        if address.is_some() && focus.is_none() {
                            continue;
                        }
                        if !heading {
                            println!("frame {frame} submit #{} {} queue={queue}", record.sequence, submit.function);
                            heading = true;
                        }
                        matched = true;
                        println!("  buffer {:#x} captured dwords={}", buffer.address, buffer.dwords);
                        print_packets(&replay, &submitted, &opcodes, focus);
                    }
                }
                _ => {}
            }
        }
    }
    if let Some(address) = address.filter(|_| !matched) {
        eprintln!("no replayed call at address {address:#x} in the selected submissions");
    }
    if failed != 0 || replay.stale().values().sum::<u64>() != 0 {
        eprintln!("replay errors {failed}, patches without a replayed target {}", replay.stale().values().sum::<u64>());
    }
    Ok((address.is_none() || matched) && failed == 0 && capture.decode_errors == 0)
}

fn focus_call(replay: &Replay<'_, '_>, submitted: &Submitted<'_>, address: u64) -> Option<usize> {
    submitted.calls.iter().position(|call| {
        let start = replay.address(call.location);
        let end = start + replay.words(call.location).len() as u64 * 4;
        call.captured.contains(address) || (start..end).contains(&address)
    })
}

fn print_packets(replay: &Replay<'_, '_>, submitted: &Submitted<'_>, names: &OpcodeNames, focus: Option<usize>) {
    const CONTEXT: usize = 2;
    let context = focus.map(|at| at.saturating_sub(CONTEXT)..at + CONTEXT + 1);
    if submitted.missing_dwords != 0 {
        println!(
            "    {} captured dwords have no matching replayed call. Offsets count the reconstructed words.",
            submitted.missing_dwords
        );
    }
    let mut offset = 0;
    for (index, call) in submitted.calls.iter().enumerate() {
        let words = replay.words(call.location);
        if context.as_ref().is_none_or(|context| context.contains(&index)) {
            let mark = if focus == Some(index) { '>' } else { ' ' };
            for packet in Packets::new(words) {
                match packet {
                    Ok(packet) => {
                        let opcode = packet.header.opcode();
                        println!(
                            "  {mark} +{:#06x} {:<27} {opcode:#04x} dw={:<5} pred={} #{} {} captured={:#x} replay={:#x}",
                            offset + packet.offset, names.get(opcode), packet.words.len(),
                            u8::from(packet.header.predicated()), call.sequence, call.record.function,
                            call.captured.start, replay.address(call.location) + packet.offset as u64 * 4,
                        );
                        // The call asked about: its host words and what the title passed.
                        if focus == Some(index) {
                            println!("      {}", packet.words.iter().map(|word| format!("{word:08x}")).collect::<Vec<_>>().join(" "));
                            println!("      {:?}", call.record);
                        }
                    }
                    Err(finding) => println!(
                        "  {mark} +{:#06x} {:?} #{} {}",
                        offset + finding.offset,
                        finding.kind,
                        call.sequence,
                        call.record.function,
                    ),
                }
            }
        }
        offset += words.len();
    }
}
