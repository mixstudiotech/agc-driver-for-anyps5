//! Check reconstructed calls and patches. Count LOADs that used captured host pairs separately
//! from patches re-executed on the guest input.

use crate::replay::{Call, Capture, Frames, OfflineMemory, OpcodeNames, Replay, ReplayMemory};
use agcdrv::agc::cmd::regs::{Converted, RegisterConverter};
use agcdrv::agc::cmd::tables::TableConverter;
use agcdrv::agc::cmd::DeviceConstants;
use agcdrv::agc::diag::validate::{Finding, FindingKind, Packets, Validator};
use agcdrv::agc::diag::{Event, IndirectTable};
use agcdrv::agc::target::Queue;
use agcdrv::gpu::agc::surface::RenderedImages;
use agcdrv::ir::RegisterBank;
use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;

/// Distinct errors printed, the most frequent first.
const SHOWN: usize = 60;

/// Errors by (export, message), with the count and the first operation that hit it.
#[derive(Default)]
struct Errors(BTreeMap<(String, String), (u64, String)>);

impl Errors {
    fn add(&mut self, function: &str, message: String, example: impl FnOnce() -> String) {
        self.0.entry((function.into(), message)).or_insert_with(|| (0, example())).0 += 1;
    }

    fn total(&self) -> u64 {
        self.0.values().map(|(count, _)| count).sum()
    }

    fn print(self) {
        let mut sorted: Vec<_> = self.0.into_iter().collect();
        sorted.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        for ((function, message), (count, example)) in sorted.iter().take(SHOWN) {
            println!("  {count:>8}  {function}: {message}\n            e.g. {example}");
        }
    }
}

/// PM4 findings by kind and opcode, with one example of each.
#[derive(Default)]
struct Findings(BTreeMap<(FindingKind, Option<u32>), (u64, u64, Finding)>);

impl Findings {
    fn add(&mut self, sequence: u64, finding: Finding) {
        self.0.entry((finding.kind, finding.opcode)).or_insert((0, sequence, finding)).0 += 1;
    }

    fn print(&self, names: &OpcodeNames) {
        let total: u64 = self.0.values().map(|&(count, _, _)| count).sum();
        println!("PM4 validation findings {total}");
        for ((kind, opcode), (count, sequence, example)) in &self.0 {
            let packet = opcode.map_or_else(|| "header".into(), |op| format!("{} {op:#04x}", names.get(op)));
            println!("  {count:>8}  {kind:?} {packet}   e.g. call/event #{sequence} {example}");
        }
    }
}

/// Indirect-table entries a LOAD cannot carry as they are, by (bank, register, value, reason),
/// with how often they were bound: what PLAN §8 drops and reports.
struct TableEntries<'k> {
    converter: RegisterConverter<'k>,
    seen: BTreeMap<(RegisterBank, u32, u32, &'static str), u64>,
}

impl<'k> TableEntries<'k> {
    fn new(consts: &'k DeviceConstants) -> Self {
        Self { converter: RegisterConverter::new(consts), seen: BTreeMap::new() }
    }

    fn add(&mut self, table: &IndirectTable) {
        for pair in table.entries.iter().flatten() {
            let reason = match self.converter.convert(table.bank, pair.offset, pair.value) {
                Ok(Converted::Write { index: 2, .. }) => "VGT_INDEX_TYPE in a LOAD (D82)",
                Ok(Converted::Write { bank, .. }) if bank != table.bank && table.bank == RegisterBank::Context => {
                    "host register in another bank, carried by the context LOAD's slot (D84)"
                }
                Ok(Converted::Write { bank, .. }) if bank != table.bank => "host register in another bank",
                Ok(_) => continue,
                Err(_) => "value refused",
            };
            *self.seen.entry((table.bank, pair.offset, pair.value, reason)).or_default() += 1;
        }
    }

    fn print(&self) {
        if self.seen.is_empty() {
            return;
        }
        println!("indirect-table entries a LOAD cannot carry as they are:");
        let mut sorted: Vec<_> = self.seen.iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(a.1));
        for ((bank, offset, value, reason), count) in sorted.iter().take(SHOWN) {
            println!("  {count:>8}  {bank:?} {offset:#05x} = {value:#010x}: {reason}");
        }
    }
}

pub fn run(directory: &Path, frames: &Frames) -> ExitCode {
    let capture = match Capture::read(directory, &frames.with_history()) {
        Ok(capture) => capture,
        Err(error) => {
            eprintln!("agc-replay: {error}");
            return ExitCode::FAILURE;
        }
    };
    let mut offline = OfflineMemory::default();
    let consts = match offline.constants(capture.host) {
        Ok(consts) => consts,
        Err(error) => {
            eprintln!("agc-replay: {error}");
            return ExitCode::FAILURE;
        }
    };
    let memory = ReplayMemory::for_capture(&capture);
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let mut replay = Replay::new(&tables, &memory);
    let mut entries = TableEntries::new(&consts);
    let mut errors = Errors::default();
    let mut findings = Findings::default();
    let validator = Validator::new(capture.host);
    let mut incomplete = 0;
    let (mut calls, mut patches) = (0u64, 0u64);
    for (&frame, records) in &capture.frames {
        let selected = frames.contains(frame);
        for record in records {
            match &record.event {
                Event::Patch(patch) => {
                    let result = replay.patch(patch);
                    if !selected {
                        continue;
                    }
                    if let Some(table) = patch.guest_input.as_ref().filter(|_| patch.applied) {
                        entries.add(table);
                    }
                    if let Some(result) = result {
                        patches += 1;
                        match result {
                            Ok((location, queue)) => {
                                for finding in validator.validate_fragment(replay.words(location), queue) {
                                    findings.add(record.sequence, finding);
                                }
                            }
                            Err(error) => {
                                errors.add(&patch.function, error.message, || format!("{:?}", patch.operation))
                            }
                        }
                    }
                    continue;
                }
                Event::Submit(submit) if selected && submit.supported => {
                    let Some(queue) = submit.queue else { continue };
                    if submit.flags != 0 {
                        continue;
                    }
                    let queue = Replay::queue(queue);
                    for &buffer in &submit.buffers {
                        let submitted = replay.submitted(buffer);
                        // Validate the actual queue even if the source export declared a
                        // different queue and even if other parts of the IB are unavailable.
                        let mut offset = 0;
                        for call in &submitted.calls {
                            let words = replay.words(call.location);
                            let original = call.record.queue;
                            if original != queue && original != Queue::Any {
                                let recorded = validator.validate_fragment(words, original);
                                for mut finding in validator.validate_fragment(words, queue) {
                                    if !recorded.contains(&finding) {
                                        finding.offset += offset;
                                        findings.add(record.sequence, finding);
                                    }
                                }
                            }
                            offset += words.len();
                        }
                        if submitted.missing_dwords != 0 {
                            incomplete += 1;
                            continue;
                        }
                        let words = submitted.words(&replay);
                        // Branch lengths and unresolved LOAD placeholders can be assessed
                        // once the complete submitted span is known.
                        for finding in validator.validate(&words, queue) {
                            let contextual = match finding.kind {
                                FindingKind::ChainNotLast | FindingKind::CondExecOverrun => true,
                                FindingKind::InvalidLoadAddress => Packets::new(&words[finding.offset..])
                                    .next()
                                    .and_then(Result::ok)
                                    .and_then(|packet| packet.load_registers())
                                    .is_some_and(|load| load.direct && load.address == 0 && load.count == 0),
                                _ => false,
                            };
                            if contextual {
                                findings.add(record.sequence, finding);
                            }
                        }
                    }
                    continue;
                }
                _ => {}
            }
            let Some(call) = Call::of(record) else { continue };
            let recorded = replay.call(&call);
            if !selected {
                continue;
            }
            calls += 1;
            if let Some(table) = &call.record.indirect {
                entries.add(table);
            }
            if let Some(error) = recorded.error {
                errors.add(call.function, error.message, || format!("{:?}", call.op));
            }
            if let Some(location) = recorded.location {
                for finding in validator.validate_fragment(replay.words(location), call.queue()) {
                    findings.add(record.sequence, finding);
                }
            }
        }
    }
    let failed = errors.total();
    let copies = tables.copy_usage();
    println!("LOAD patches restored from host snapshots {}; companion state unavailable for {} of them",
        replay.restored_tables, replay.missing_companions);
    println!(
        "frames {} calls {calls} patches {patches} failed {failed} distinct {} decode errors {}; table copies {} ({} bytes)",
        capture.frames.keys().filter(|&&frame| frames.contains(frame)).count(),
        errors.0.len(),
        capture.decode_errors,
        copies.tables,
        copies.bytes,
    );
    if !replay.stale().is_empty() {
        println!("patches without a replayed target (including SDK copies): {}", replay.stale().values().sum::<u64>());
        for (function, count) in replay.stale() {
            println!("  {count:>8}  {function}");
        }
    }
    if incomplete != 0 {
        println!("submitted buffers with incomplete coverage for branch validation: {incomplete}");
    }
    findings.print(&OpcodeNames::new(capture.host));
    errors.print();
    entries.print();
    if failed == 0 && capture.decode_errors == 0 && findings.0.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
