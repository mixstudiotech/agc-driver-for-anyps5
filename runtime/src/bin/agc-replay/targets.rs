//! The colour target registers the captured calls write, in call order with the thread of each
//! call: which calls a title spreads a target's registers over, and where its draws fall.

use crate::replay::{Capture, Frames};
use agcdrv::agc::diag::Event;
use agcdrv::agc::target::Op;
use agcdrv::agc::ShaderRegister;
use agcdrv::amd::defs::gfx10;
use agcdrv::ir::RegisterBank;
use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;

const SLOTS: u32 = 8;

const fn cx(offset: u32) -> u32 {
    offset / 4 - RegisterBank::Context.base()
}

/// The colour slot and the short name of the guest context register at `dword`, for the
/// registers that say where a colour target lies and how it is laid out.
fn field(dword: u32) -> Option<(u32, &'static str)> {
    use gfx10::*;
    let block = cx(CB_COLOR0_BASE::OFFSET);
    let stride = cx(CB_COLOR1_BASE::OFFSET) - block;
    let within = dword.wrapping_sub(block);
    if within < SLOTS * stride {
        let names = [
            (0, "BASE"),
            (cx(CB_COLOR0_INFO::OFFSET) - block, "INFO"),
            (cx(CB_COLOR0_ATTRIB::OFFSET) - block, "ATTRIB"),
            (cx(CB_COLOR0_DCC_CONTROL::OFFSET) - block, "DCC_CONTROL"),
            (cx(CB_COLOR0_DCC_BASE::OFFSET) - block, "DCC_BASE"),
        ];
        return names.into_iter().find(|&(at, _)| at == within % stride).map(|(_, name)| (within / stride, name));
    }
    [
        (cx(CB_COLOR0_BASE_EXT::OFFSET), "BASE_EXT"),
        (cx(CB_COLOR0_ATTRIB2::OFFSET), "ATTRIB2"),
        (cx(CB_COLOR0_ATTRIB3::OFFSET), "ATTRIB3"),
        (cx(CB_COLOR0_DCC_BASE_EXT::OFFSET), "DCC_BASE_EXT"),
    ]
    .into_iter()
    .find_map(|(first, name)| {
        let slot = dword.wrapping_sub(first);
        (slot < SLOTS).then_some((slot, name))
    })
}

pub fn run(directory: &Path, frames: &Frames) -> Result<bool, Box<dyn Error>> {
    let capture = Capture::read(directory, frames)?;
    let mut threads = BTreeMap::new();
    // The draws a thread has recorded since its last line.
    let mut draws: BTreeMap<usize, (u64, u64)> = BTreeMap::new();
    let mut shown = 0u64;
    for (&frame, records) in &capture.frames {
        println!("frame {frame}");
        for record in records {
            let next = threads.len();
            let thread = *threads.entry(record.thread_id).or_insert(next);
            let (function, pairs): (&str, Vec<ShaderRegister>) = match &record.event {
                Event::Call(call) => {
                    let op = call.op.as_ref().map(|op| op.op());
                    if matches!(op, Some(Op::Draw { .. })) {
                        let (count, first) = draws.entry(thread).or_insert((0, record.sequence));
                        *count += 1;
                        if *count == 1 {
                            *first = record.sequence;
                        }
                        continue;
                    }
                    let direct = match op {
                        Some(Op::SetRegisters { bank: RegisterBank::Context, offset, values: Some(values), .. }) => {
                            values.iter().zip(offset..).map(|(&value, offset)| ShaderRegister { offset, value }).collect()
                        }
                        Some(Op::SetRegisterPairs { bank: RegisterBank::Context, pairs }) => pairs.to_vec(),
                        _ => Vec::new(),
                    };
                    let table = call.indirect.as_ref().filter(|table| table.bank == RegisterBank::Context);
                    (&call.function, table.and_then(|table| table.entries.clone()).unwrap_or(direct))
                }
                Event::Patch(patch) => {
                    let table = patch.guest_input.as_ref().filter(|table| table.bank == RegisterBank::Context);
                    (&patch.function, table.and_then(|table| table.entries.clone()).unwrap_or_default())
                }
                _ => continue,
            };
            let mut slots: BTreeMap<u32, Vec<String>> = BTreeMap::new();
            for pair in &pairs {
                if let Some((slot, name)) = field(ShaderRegister::register_offset(pair.offset)) {
                    slots.entry(slot).or_default().push(format!("{name}={:x}", pair.value));
                }
            }
            if slots.is_empty() {
                continue;
            }
            if let Some((count, first)) = draws.remove(&thread).filter(|&(count, _)| count != 0) {
                println!("  #{first} t{thread} {count} draws");
            }
            let written: Vec<String> = slots.iter().map(|(slot, fields)| format!("cb{slot}{{{}}}", fields.join(" "))).collect();
            println!("  #{} t{thread} {function} of {} pairs: {}", record.sequence, pairs.len(), written.join(" "));
            shown += 1;
        }
        for (thread, (count, first)) in std::mem::take(&mut draws) {
            if count != 0 {
                println!("  #{first} t{thread} {count} draws");
            }
        }
    }
    eprintln!("{shown} calls wrote colour target registers");
    Ok(shown != 0)
}
