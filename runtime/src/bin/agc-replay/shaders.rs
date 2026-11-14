//! What a title's programs ask of the wave: the instructions whose result depends on the lanes
//! of a wave together, on other waves or on memory other waves change, in a directory of
//! translated programs (`APS5_AGC_SHADER_DUMP`).
//!
//! Without an address: for each such instruction, how many programs have it and how often.
//! With `--address X` (a guest program): where the program has them, each with the
//! instructions around it. `AGC_REPLAY_ALL=1` watches every instruction.

use shader::decode::Decoder;
use shader::ir::{Fields, Instruction};
use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;

/// Instructions before and after a watched one in a program's listing, unless
/// `AGC_REPLAY_CONTEXT` says how many.
const CONTEXT: usize = 6;

/// Parts of the mnemonics watched: counts over a wave's lanes, single lanes, the execution mask
/// as a value, waves waiting for each other, atomics, and the ray unit.
const WATCHED: [&str; 18] = [
    "ds_append", "ds_consume", "ds_ordered_count", "ds_gws", "mbcnt", "bcnt1", "ff1", "flbit", "readfirstlane", "readlane",
    "writelane", "barrier", "atomic", "movrel", "gpr_idx", "sendmsg", "wqm", "bvh",
];

/// The data share operations that change memory other lanes and waves read.
const SHARE_ATOMICS: [&str; 12] = ["_add_", "_sub_", "_rsub_", "_inc_", "_dec_", "_min_", "_max_", "_and_", "_or_", "_xor_", "xchg", "cmpst"];

/// The name a watched instruction is counted under, or `None`. With `AGC_REPLAY_ALL` set every
/// instruction is watched: a program's whole listing and the count of each mnemonic.
fn watched(instruction: &Instruction) -> Option<String> {
    let name = instruction.mnemonic();
    // A flat access whose address may name the LDS or the private segment by its high half
    // (the PS5's apertures), which no host has: always watched, with what it reads its address
    // and its data through.
    if let Fields::Flat(flat) = &instruction.fields {
        if flat.segment == shader::ir::FlatSegment::Flat {
            return Some(format!("{name} (flat segment{}{})", if flat.saddr.is_some_and(|base| base != shader::ir::Operand::Null) { ", scalar base" } else { "" }, if flat.offset != 0 { ", offset" } else { "" }));
        }
    }
    if std::env::var_os("AGC_REPLAY_ALL").is_some() {
        return Some(name);
    }
    let share = matches!(instruction.fields, Fields::Ds(_));
    let global = matches!(instruction.fields, Fields::Ds(d) if d.gds);
    let is = WATCHED.iter().any(|part| name.contains(part)) || (share && SHARE_ATOMICS.iter().any(|part| name.contains(part))) || global;
    // M0 is the base and the size of the global data share a program may use.
    if !is && format!("{:?}", instruction.fields).contains("sdst: M0") {
        return Some("(writes m0)".into());
    }
    is.then(|| if global { format!("{name} (gds)") } else { name })
}

/// The dumped programs: their guest addresses and guest words.
fn programs(directory: &Path) -> Result<Vec<(u64, Vec<u32>)>, Box<dyn Error>> {
    let mut programs = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.extension().is_none_or(|extension| extension != "txt") {
            continue;
        }
        let text = std::fs::read_to_string(&path)?;
        let Some(guest) = text.lines().next().and_then(|line| line.strip_prefix("guest=0x")).and_then(|digits| u64::from_str_radix(digits, 16).ok()) else {
            continue;
        };
        let bytes = std::fs::read(path.with_extension("guest.bin"))?;
        programs.push((guest, bytes.chunks_exact(4).map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect()));
    }
    programs.sort_unstable_by_key(|&(guest, _)| guest);
    Ok(programs)
}

pub fn run(directory: &Path, address: Option<u64>) -> Result<bool, Box<dyn Error>> {
    let programs = programs(directory)?;
    let decoder = Decoder::new();
    let context = std::env::var("AGC_REPLAY_CONTEXT").ok().and_then(|value| value.parse().ok()).unwrap_or(CONTEXT);
    let mut inventory: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut users: BTreeMap<String, Vec<u64>> = BTreeMap::new();
    let (mut decoded, mut failed) = (0usize, 0usize);
    for (guest, words) in &programs {
        if address.is_some_and(|address| address != *guest) {
            continue;
        }
        let ir = match decoder.decode(words) {
            Ok(ir) => ir,
            Err(error) => {
                failed += 1;
                if address.is_some() {
                    println!("program {guest:#x}: {error:?}");
                }
                continue;
            }
        };
        decoded += 1;
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut shown = 0;
        for (index, instruction) in ir.instructions.iter().enumerate() {
            let Some(name) = watched(instruction) else { continue };
            *counts.entry(name).or_default() += 1;
            if address.is_some() {
                // A watched instruction close to the last one continues its listing.
                let first = index.saturating_sub(context).max(shown);
                if first > shown {
                    println!("  ...");
                }
                shown = (index + context + 1).min(ir.instructions.len());
                for (at, near) in ir.instructions.iter().enumerate().take(shown).skip(first) {
                    println!("{} {:#07x} {:<28} {:?}", if at == index { ">" } else { " " }, near.pc * 4, near.mnemonic(), near.fields);
                }
            }
        }
        if address.is_some() {
            println!("program {guest:#x}: {} instructions, {} dwords", ir.instructions.len(), ir.code_words);
            for (name, count) in &counts {
                println!("  {count:>5} {name}");
            }
        }
        for (name, count) in counts {
            // The global data share and the ray unit have few users: name them.
            if address.is_none() && (name.ends_with("(gds)") || name.contains("bvh")) {
                users.entry(name.clone()).or_default().push(*guest);
            }
            let entry = inventory.entry(name).or_default();
            *entry = (entry.0 + 1, entry.1 + count);
        }
    }
    if address.is_none() {
        println!("{} programs, {decoded} decoded, {failed} not", programs.len());
        println!("{:>8} {:>8}  instruction", "programs", "uses");
        for (name, (programs, uses)) in &inventory {
            println!("{programs:>8} {uses:>8}  {name}");
        }
        for (name, programs) in &users {
            println!("{name}: {}", programs.iter().map(|guest| format!("{guest:#x}")).collect::<Vec<_>>().join(" "));
        }
    }
    Ok(decoded != 0)
}
