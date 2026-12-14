//! `agc-replay stats`: per-frame counts of what a capture holds.

use agcdrv::agc::diag::{CallRecord, CaptureReader, Event, Record, SubmitRecord};
use agcdrv::agc::target::{Notice, Op};
use agcdrv::ir::RegisterBank;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::ExitCode;

/// Prints the statistics of the capture in `directory`.
pub fn run(directory: &Path) -> ExitCode {
    match Stats::read(directory) {
        Ok(stats) => stats.print(),
        Err(error) => {
            eprintln!("agc-replay: {error}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Default)]
struct RegisterWrites {
    direct: u64,
    pairs: u64,
    indirect: u64,
}

#[derive(Default)]
struct Submissions {
    calls: u64,
    buffers: u64,
}

#[derive(Default)]
struct FrameStats {
    kinds: BTreeMap<&'static str, u64>,
    operations: BTreeMap<&'static str, u64>,
    notices: BTreeMap<&'static str, u64>,
    registers: BTreeMap<RegisterBank, RegisterWrites>,
    submissions: BTreeMap<Option<u32>, Submissions>,
    command_buffers: BTreeSet<u64>,
}

impl FrameStats {
    fn add(&mut self, event: Event) {
        let kind = match event {
            Event::Call(call) => {
                self.call(call);
                "call"
            }
            Event::CallbackEnter(callback) => {
                self.command_buffers.insert(callback.buffer);
                "callback_enter"
            }
            Event::CallbackExit(callback) => {
                self.command_buffers.insert(callback.buffer);
                "callback_exit"
            }
            Event::Patch(_) => "patch",
            Event::Submit(submit) => {
                self.submit(submit);
                "submit"
            }
            Event::Shader(_) => "shader",
            Event::Flip(_) => "flip",
            Event::Memory(_) => "memory",
            Event::Frame(_) => "frame",
        };
        *self.kinds.entry(kind).or_default() += 1;
    }

    fn call(&mut self, call: CallRecord) {
        if let Some(buffer) = call.buffer {
            self.command_buffers.insert(buffer.object);
        }
        let Some(op) = call.op else { return };
        *self.operations.entry(op.variant()).or_default() += 1;
        match op.op() {
            Op::SetRegisters { bank, count, .. } => {
                self.registers.entry(bank).or_default().direct += u64::from(count);
            }
            Op::SetRegisterPairs { bank, pairs } => {
                self.registers.entry(bank).or_default().pairs += pairs.len() as u64;
            }
            Op::SetRegistersIndirect { bank, count, .. } => {
                self.registers.entry(bank).or_default().indirect += u64::from(count);
            }
            Op::Notice(notice) => {
                let name = match notice {
                    Notice::Flip { .. } => "Flip",
                    Notice::WaitFlipDone { .. } => "WaitFlipDone",
                    Notice::ResetQueue { .. } => "ResetQueue",
                    Notice::ContextState { .. } => "ContextState",
                    Notice::Rewind { valid: true } => "Rewind (valid)",
                    Notice::Rewind { valid: false } => "Rewind (not valid)",
                };
                *self.notices.entry(name).or_default() += 1;
            }
            _ => {}
        }
    }

    fn submit(&mut self, submit: SubmitRecord) {
        let queue = self.submissions.entry(submit.queue).or_default();
        queue.calls += 1;
        queue.buffers += submit.buffers.len() as u64;
    }

    fn print(&self, index: u64) {
        println!("frame {index}");
        for (kind, count) in &self.kinds {
            println!("  record {kind} {count}");
        }
        for (op, count) in &self.operations {
            println!("  op {op} {count}");
        }
        for (notice, count) in &self.notices {
            println!("  notice {notice} {count}");
        }
        for (bank, writes) in &self.registers {
            println!(
                "  registers {bank:?} direct={} pairs={} indirect={}",
                writes.direct, writes.pairs, writes.indirect
            );
        }
        for (queue, submits) in &self.submissions {
            let queue = queue.map_or_else(|| "unknown".into(), |queue| format!("{queue:#x}"));
            println!(
                "  submissions queue={queue} calls={} buffers={}",
                submits.calls, submits.buffers
            );
        }
        println!("  distinct command buffers {}", self.command_buffers.len());
    }
}

#[derive(Default)]
struct Stats {
    frames: BTreeMap<u64, FrameStats>,
    decode_errors: u64,
}

impl Stats {
    fn read(directory: &Path) -> std::io::Result<Self> {
        let mut stats = Self::default();
        for record in CaptureReader::open(directory)? {
            match record {
                Ok(Record { frame, event, .. }) => {
                    stats.frames.entry(frame).or_default().add(event)
                }
                Err(error) => {
                    stats.decode_errors += 1;
                    if stats.decode_errors == 1 {
                        eprintln!("agc-replay: {error}");
                    }
                }
            }
        }
        Ok(stats)
    }

    fn print(&self) -> ExitCode {
        for (&frame, stats) in &self.frames {
            stats.print(frame);
        }
        println!("decode errors {}", self.decode_errors);
        if self.decode_errors == 0 {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        }
    }
}
