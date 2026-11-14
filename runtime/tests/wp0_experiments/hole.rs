//! E-hole (PLAN.html §6.3, §8): the recording writes 0 to host offsets that have no register when
//! a guest register in a SET run or an indirect table is DROP and its host slot is a hole (the
//! generator's `set` bitmap). Do SET_*_REG and LOAD_*_REG_INDEX at those offsets leave every other
//! register, and the register shadow, as they were?
//!
//! The registers read back are every host register (not hole) in the ranges the shadow preamble
//! loads; two snapshots before the hole writes tell which of them change on their own. Holes are
//! never read. Context registers next to the holes first get values of their own, so that a
//! write leaking into a neighbour shows; SH and user-config neighbours keep what the preamble
//! loaded (some of them start work or are global).

use crate::harness::{Gpu, Ib, Outcome, Register, Words};
use agcdrv::amd::defs::host_map::{Bank, Class, GFX115};
use agcdrv::backend::platform::{Buffer, MemoryKind, QueueKind};
use agcdrv::gpu::agc::shadow::{RegisterShadow, ShadowedRanges};
use agcdrv::ir::RegisterBank;

/// Snapshots, in order.
const SNAPSHOTS: [&str; 5] = ["before", "before again", "after SET", "after LOAD", "next submission"];

fn bank_base(bank: Bank) -> u32 {
    match bank {
        Bank::Context => 0xA000,
        Bank::Shader => 0x2C00,
        Bank::UserConfig => 0xC000,
    }
}

fn register_bank(bank: Bank) -> RegisterBank {
    match bank {
        Bank::Context => RegisterBank::Context,
        Bank::Shader => RegisterBank::Shader,
        Bank::UserConfig => RegisterBank::UserConfig,
    }
}

fn of_register(register: Register) -> (Bank, u32) {
    match register.bank() {
        RegisterBank::Context => (Bank::Context, register.in_bank()),
        RegisterBank::Shader => (Bank::Shader, register.in_bank()),
        RegisterBank::UserConfig => (Bank::UserConfig, register.in_bank()),
    }
}

fn is_hole(bank: Bank, dword: u32) -> bool {
    GFX115.bank(bank).holes.contains(dword)
}

/// Host holes the recording writes: DROP guest slots whose host slot has no register.
fn written_holes(bank: Bank) -> Vec<u32> {
    (0..bank.dwords())
        .filter(|&dword| GFX115.get(bank, dword).is_some_and(|entry| entry.class() == Class::Drop) && is_hole(bank, dword))
        .collect()
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_hole() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let ranges = ShadowedRanges::of(gpu.generation);
    let shadowed = |register: Register| {
        [ranges.context, ranges.sh, ranges.cs_sh, ranges.uconfig].iter().flat_map(|bank| bank.iter())
            .any(|range| (range.offset / 4..(range.offset + range.size) / 4).contains(&register.0))
    };
    let holes: Vec<Register> = Bank::ALL.iter()
        .flat_map(|&bank| written_holes(bank).into_iter().map(move |dword| Register(bank_base(bank) + dword)))
        .collect();
    println!("E-hole: {} host holes the recording writes", holes.len());
    for &bank in &Bank::ALL {
        let list: Vec<String> = holes.iter().filter(|hole| of_register(**hole).0 == bank)
            .map(|hole| format!("{:#06x}{}", hole.0, if shadowed(*hole) { "" } else { "*" })).collect();
        println!("  {bank:?} ({}): {}", list.len(), list.join(" "));
    }
    println!("  (* outside the shadow's LOAD ranges)");
    if holes.is_empty() {
        return Ok(());
    }
    // Every register the preamble restores, holes left out.
    let mut registers = Vec::new();
    for range in [ranges.context, ranges.sh, ranges.cs_sh, ranges.uconfig].iter().flat_map(|bank| bank.iter()) {
        for dword in range.offset / 4..(range.offset + range.size) / 4 {
            let register = Register(dword);
            let (bank, in_bank) = of_register(register);
            if !is_hole(bank, in_bank) && !registers.contains(&register) {
                registers.push(register);
            }
        }
    }
    // Context registers next to a hole, with values of their own.
    let neighbours: Vec<Register> = holes.iter().filter(|hole| hole.bank() == RegisterBank::Context)
        .flat_map(|hole| [hole.0.wrapping_sub(1), hole.0 + 1])
        .map(Register)
        .filter(|register| register.bank() == RegisterBank::Context && registers.contains(register))
        .collect();
    println!("E-hole: reading back {} registers, {} context neighbours set first", registers.len(), neighbours.len());
    let stride = registers.len() as u64 * 4;
    let mut snapshots = gpu.memory((stride as usize) * SNAPSHOTS.len(), MemoryKind::Readback)?;
    let mut table = gpu.memory(64 * 1024, MemoryKind::Readback)?;
    let mut shadow_images = Vec::new();
    for write_holes in [false, true] {
        snapshots.fill(0)?;
        let (block, shadow) = gpu.shadow(MemoryKind::Device)?;
        let mut tables = Vec::new();
        let mut first = Ib::graphics();
        first.stream.extend(shadow.preamble());
        for &register in &neighbours {
            first.set(register, &[0x6000_0000 | register.0])?;
        }
        snapshot(&mut first, &registers, snapshots.address())?;
        snapshot(&mut first, &registers, snapshots.address() + stride)?;
        if write_holes {
            for &hole in &holes {
                first.set(hole, &[0])?;
            }
        }
        snapshot(&mut first, &registers, snapshots.address() + 2 * stride)?;
        if write_holes {
            // One offset+data LOAD per bank, as the recording points an all-DROP table at a hole.
            let mut at = 0usize;
            for &bank in &Bank::ALL {
                let pairs: Vec<u32> = holes.iter().filter(|hole| of_register(**hole).0 == bank)
                    .flat_map(|hole| [hole.in_bank(), 0]).collect();
                if pairs.is_empty() {
                    continue;
                }
                let address = table.address() + at as u64;
                tables.push((at, pairs.clone()));
                let opcode = agcdrv::gpu::agc::load_opcode(register_bank(bank));
                first.stream.raw_packet(opcode, 0, &[address as u32, (address >> 32) as u32, 0x8000_0000, pairs.len() as u32 / 2])?;
                at += pairs.len() * 4;
            }
        }
        snapshot(&mut first, &registers, snapshots.address() + 3 * stride)?;
        for (at, pairs) in &tables {
            table.write(*at, &pairs.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>())?;
        }
        let mut next = Ib::graphics();
        next.stream.extend(shadow.preamble());
        snapshot(&mut next, &registers, snapshots.address() + 4 * stride)?;
        next.stream.acquire_mem_global(agcdrv::gpu::packets::gcr::GL2_WB)?;
        let targets: [&Buffer; 3] = [&snapshots, &table, &block];
        if !gpu.run(QueueKind::Graphics, &first.finish(), &targets)? || !gpu.run(QueueKind::Graphics, &next.finish(), &targets)? {
            println!("holes written {write_holes}: did not finish in time: stopping");
            return Ok(());
        }
        let words = Words::of(&snapshots)?;
        let value = |snapshot: usize, index: usize| words.u32(snapshot as u64 * stride + index as u64 * 4);
        let noisy: Vec<usize> = (0..registers.len()).filter(|&i| value(0, i) != value(1, i)).collect();
        print!("holes written {write_holes}: {} registers change on their own", noisy.len());
        for (index, name) in SNAPSHOTS.iter().enumerate().skip(2) {
            let changed: Vec<String> = (0..registers.len())
                .filter(|&i| !noisy.contains(&i) && value(index, i) != value(index - 1, i) && !(index == 4 && value(4, i) == value(3, i)))
                .map(|i| format!("{:#06x}: {:#x} -> {:#x}", registers[i].0, value(index - 1, i), value(index, i))).collect();
            print!("; {name}: {} changed{}", changed.len(), if changed.is_empty() { String::new() } else { format!(" ({})", changed.iter().take(8).cloned().collect::<Vec<_>>().join(", ")) });
        }
        println!();
        shadow_images.push(shadow_image(&shadow, &holes));
        drop(block);
    }
    let differing = shadow_images[0].iter().zip(&shadow_images[1]).filter(|(a, b)| a != b).count();
    println!("E-hole: shadow images with and without the hole writes differ in {differing} of {} registers; holes in the shadow hold {:?}",
        shadow_images[0].len(), shadow_images[1].iter().filter_map(|(register, value)| holes.contains(register).then_some(*value)).collect::<std::collections::BTreeSet<_>>());
    Ok(())
}

fn snapshot(ib: &mut Ib, registers: &[Register], base: u64) -> Outcome<()> {
    for (index, &register) in registers.iter().enumerate() {
        ib.copy_register(register, base + index as u64 * 4)?;
    }
    Ok(())
}

/// The shadow's value of every register in the shadowed banks it holds, holes included.
fn shadow_image(shadow: &RegisterShadow, holes: &[Register]) -> Vec<(Register, Option<u32>)> {
    let mut image = Vec::new();
    for &bank in &Bank::ALL {
        for dword in 0..bank.dwords() {
            let register = Register(bank_base(bank) + dword);
            if let Some(value) = shadow.read(register_bank(bank), dword) {
                image.push((register, Some(value)));
            } else if holes.contains(&register) {
                image.push((register, None));
            }
        }
    }
    image
}
