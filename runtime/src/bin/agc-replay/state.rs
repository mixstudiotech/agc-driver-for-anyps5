//! A register model for replay, using the queue's default state and submitted SET/LOAD packets.

use crate::replay::{AddressRange, Call, Capture, Frames, OfflineMemory, OpcodeNames, Replay, ReplayMemory};
use agcdrv::agc::cmd::tables::TableConverter;
use agcdrv::agc::cmd::{DeviceConstants, HostGeneration};
use agcdrv::agc::diag::{
    validate::{LoadRegisters, Packet, Packets},
    Event,
};
use agcdrv::agc::target::Queue;
use agcdrv::amd::defs::{
    cp_gfx11::pfp,
    host_map::{Bank, HostMap, Register},
    pkt3, sid,
};
use agcdrv::gpu::agc::shadow::ShadowLayout;
use agcdrv::gpu::state_block::{self, AttributeRing, StateBlockConfig};
use agcdrv::gpu::agc::surface::RenderedImages;
use agcdrv::ir::RegisterBank;
use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;

type RegisterValues = BTreeMap<(RegisterBank, u32), u32>;

pub struct Selection<'a> {
    pub frame: u64,
    pub draw: u64,
    pub bank: Option<RegisterBank>,
    pub register: Option<&'a str>,
}

#[derive(Default)]
pub struct Registers {
    pub values: RegisterValues,
    saved_context: RegisterValues,
}

impl Registers {
    fn new(defaults: &RegisterValues) -> Self {
        Self {
            values: defaults.clone(),
            saved_context: defaults
                .range((RegisterBank::Context, 0)..=(RegisterBank::Context, u32::MAX))
                .map(|(&register, &value)| (register, value))
                .collect(),
        }
    }

    fn set(&mut self, bank: RegisterBank, first: u32, values: &[u32]) {
        self.values.extend(values.iter().zip(first..).map(|(&value, dword)| ((bank, dword), value)));
    }

    /// Applies a packet's register effect. False means an indirect source was unavailable.
    pub fn apply(&mut self, packet: Packet<'_>, memory: &ReplayMemory, defaults: &RegisterValues) -> bool {
        if let Some(set) = packet.set_registers() {
            self.set(set.bank, set.first, set.values);
        } else if let Some(load) = packet.load_registers() {
            return self.load(&load, memory, defaults);
        } else if packet.header.opcode() == pfp::DMA_DATA::OPCODE && packet.words.len() == pfp::DMA_DATA::WORDS as usize
        {
            self.shadow_copy(packet.words, defaults);
        } else if packet.header.opcode() == pfp::CONTEXT_REG_RMW::OPCODE
            && packet.words.len() == pfp::CONTEXT_REG_RMW::WORDS as usize
        {
            use pfp::CONTEXT_REG_RMW as Rmw;
            let (mask, data) = (Rmw::REG_MASK.get(packet.words), Rmw::REG_DATA.get(packet.words));
            let value = self.values.entry((RegisterBank::Context, Rmw::REG_OFFSET.get(packet.words))).or_insert(0);
            *value = (*value & !mask) | (data & mask);
        }
        true
    }

    fn load(&mut self, load: &LoadRegisters, memory: &ReplayMemory, defaults: &RegisterValues) -> bool {
        if load.count == 0 {
            return true;
        }
        if !load.direct {
            return false;
        }
        if !load.pairs
            && load.address == Self::image_address(load.bank) + ShadowLayout::IMAGE_BYTES + u64::from(load.first) * 4
        {
            // MEC ResetQueue loads consecutive SH dwords from the graphics default image.
            Self::restore(&mut self.values, defaults, load.bank, load.first, load.count);
            return true;
        }
        let count = load.count as usize * if load.pairs { 2 } else { 1 };
        memory
            .with_words(load.address, count, |words| {
                if load.pairs {
                    self.values.extend(words.chunks_exact(2).map(|pair| ((load.bank, pair[0]), pair[1])));
                } else {
                    self.set(load.bank, load.first, words);
                }
            })
            .is_some()
    }

    fn image_address(bank: RegisterBank) -> u64 {
        OfflineMemory::SHADOW_VA
            + u64::from(match bank {
                RegisterBank::Context => sid::SI_SHADOWED_CONTEXT_REG_OFFSET,
                RegisterBank::Shader => sid::SI_SHADOWED_SH_REG_OFFSET,
                RegisterBank::UserConfig => sid::SI_SHADOWED_UCONFIG_REG_OFFSET,
            })
    }

    /// The shadow's own DMA and LOAD sequences save, clear or reload a bank. No draw can
    /// occur between that DMA and its LOAD, so apply the register effect at the copy.
    fn shadow_copy(&mut self, words: &[u32], defaults: &RegisterValues) {
        use pfp::DMA_DATA as D;
        if D::SRC_SEL.get(words) != D::enums::src_sel::SRC_ADDR_USING_L2
            || D::DST_SEL.get(words) != D::enums::dst_sel::DST_ADDR_USING_L2
        {
            return;
        }
        let source = u64::from(D::SRC_ADDR_LO_OR_DATA.get(words)) | u64::from(D::SRC_ADDR_HI.get(words)) << 32;
        let target = u64::from(D::DST_ADDR_LO.get(words)) | u64::from(D::DST_ADDR_HI.get(words)) << 32;
        let count = D::BYTE_COUNT.get(words) / 4;
        let cx = Self::image_address(RegisterBank::Context);
        let saved = OfflineMemory::SHADOW_VA + 2 * ShadowLayout::IMAGE_BYTES;
        for bank in [RegisterBank::Shader, RegisterBank::Context, RegisterBank::UserConfig] {
            let start = Self::image_address(bank);
            let limit = start + u64::from(Self::bank(bank).dwords()) * 4;
            if (start..limit).contains(&target) && source == target + ShadowLayout::IMAGE_BYTES {
                Self::restore(&mut self.values, defaults, bank, ((target - start) / 4) as u32, count);
                return;
            }
        }
        if (cx..cx + ShadowLayout::CONTEXT_BYTES).contains(&source) && target == saved + (source - cx) {
            Self::restore(
                &mut self.saved_context,
                &self.values,
                RegisterBank::Context,
                ((source - cx) / 4) as u32,
                count,
            );
        } else if (cx..cx + ShadowLayout::CONTEXT_BYTES).contains(&target) && source == saved + (target - cx) {
            Self::restore(
                &mut self.values,
                &self.saved_context,
                RegisterBank::Context,
                ((target - cx) / 4) as u32,
                count,
            );
        }
    }

    fn restore(values: &mut RegisterValues, from: &RegisterValues, bank: RegisterBank, first: u32, count: u32) {
        let range = (bank, first)..(bank, first + count);
        values.retain(|register, _| !range.contains(register));
        values.extend(from.range(range).map(|(&register, &value)| (register, value)));
    }

    fn bank(bank: RegisterBank) -> Bank {
        match bank {
            RegisterBank::Context => Bank::Context,
            RegisterBank::Shader => Bank::Shader,
            RegisterBank::UserConfig => Bank::UserConfig,
        }
    }

    fn print(&self, map: &HostMap, selection: &Selection<'_>) -> usize {
        let mut shown = 0;
        for (&(bank, dword), &value) in &self.values {
            if selection.bank.is_some_and(|selected| selected != bank) {
                continue;
            }
            let name = u16::try_from(dword).ok().and_then(|dword| map.name(Register { bank: Self::bank(bank), dword }));
            let (label, base) = match bank {
                RegisterBank::Context => ("cx", sid::SI_CONTEXT_REG_OFFSET),
                RegisterBank::Shader => ("sh", sid::SI_SH_REG_OFFSET),
                RegisterBank::UserConfig => ("uc", sid::CIK_UCONFIG_REG_OFFSET),
            };
            let address = u64::from(base) + u64::from(dword) * 4;
            if selection.register.is_some_and(|filter| {
                !name.is_some_and(|name| name.eq_ignore_ascii_case(filter))
                    && !AddressRange::parse_number(filter)
                        .is_ok_and(|number| number == u64::from(dword) || number == address)
            }) {
                continue;
            }
            println!("  {label}[{dword:#05x}] {address:#08x} {:<35} = {value:#010x}", name.unwrap_or("(unnamed)"));
            shown += 1;
        }
        shown
    }
}

struct Defaults {
    graphics: RegisterValues,
    compute: RegisterValues,
}

impl Defaults {
    fn new(offline: &mut OfflineMemory, consts: &DeviceConstants, sdk_version: Option<usize>) -> agcdrv::Result<Self> {
        let state = StateBlockConfig::new(AttributeRing::new(OfflineMemory::ATTRIBUTE_RING_VA)?);
        let shadow = offline.shadow(consts.host)?;
        let version = sdk_version.unwrap_or(agcdrv::agc::defaults_data::PUBLIC.len() - 1);
        let defaults = consts.graphics_default_state(version)?;
        let mut graphics: RegisterValues =
            defaults.iter().map(|&(bank, dword, value)| ((bank, dword), value)).collect();
        let mut compute = RegisterValues::new();
        if consts.host == HostGeneration::Gfx115 {
            graphics = Self::writes(&shadow.initial_state(&state, &defaults)?);
            compute = Self::writes(&state_block::build_compute(&state)?.into_words());
        }
        compute.extend(consts.host.compute_sh_defaults().map(|(register, value)| {
            ((register.bank, register.dword), value)
        }));
        for bank in [RegisterBank::Context, RegisterBank::Shader, RegisterBank::UserConfig] {
            for dword in 0..Registers::bank(bank).dwords() {
                if shadow.restores(bank, dword) {
                    graphics.entry((bank, dword)).or_insert_with(|| shadow.read(bank, dword).unwrap_or(0));
                }
            }
        }
        Ok(Self { graphics, compute })
    }

    fn writes(words: &[u32]) -> RegisterValues {
        let mut image = Registers::default();
        for set in Packets::new(words).filter_map(Result::ok).filter_map(Packet::set_registers) {
            image.set(set.bank, set.first, set.values);
        }
        image.values
    }
}

#[derive(Default)]
struct Coverage {
    missing_dwords: u64,
    missing_loads: u64,
    controls: u64,
    replay_errors: u64,
}

impl Coverage {
    fn print(&self, skipped_patches: u64) {
        println!(
            "state coverage  {} unmatched captured dwords, {} unreadable LOADs, {} conditional/predicated/IB packets, {} replay errors, {skipped_patches} skipped patches",
            self.missing_dwords, self.missing_loads, self.controls, self.replay_errors,
        );
    }
}

pub fn run(directory: &Path, selection: Selection<'_>) -> Result<bool, Box<dyn Error>> {
    let capture = Capture::read(directory, &Frames::through(selection.frame))?;
    let mut offline = OfflineMemory::default();
    let constants = offline.constants(capture.host)?;
    let defaults = Defaults::new(&mut offline, &constants, capture.sdk_version)?;
    let memory = ReplayMemory::for_capture(&capture);
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&constants, &memory, &rendered);
    let mut replay = Replay::new(&tables, &memory);
    let opcodes = OpcodeNames::new(capture.host);
    let mut queues = BTreeMap::new();
    let mut draws = 0;
    let mut coverage = Coverage::default();
    for (&frame, records) in &capture.frames {
        for record in records {
            if let Some(call) = Call::of(record) {
                coverage.replay_errors += u64::from(replay.call(&call).error.is_some());
            }
            if let Event::Patch(patch) = &record.event {
                coverage.replay_errors += u64::from(replay.patch(patch).is_some_and(|result| result.is_err()));
            }
            let Event::Submit(submit) = &record.event else { continue };
            let Some(queue) = submit.queue.filter(|_| submit.supported && submit.flags == 0) else { continue };
            let initial = match Replay::queue(queue) {
                Queue::Graphics => &defaults.graphics,
                _ => &defaults.compute,
            };
            let registers = queues.entry(queue).or_insert_with(|| Registers::new(initial));
            for &buffer in &submit.buffers {
                let submitted = replay.submitted(buffer);
                coverage.missing_dwords += u64::from(submitted.missing_dwords);
                for call in submitted.calls {
                    for packet in Packets::new(replay.words(call.location)) {
                        let Ok(packet) = packet else {
                            coverage.replay_errors += 1;
                            break;
                        };
                        let opcode = packet.header.opcode();
                        coverage.controls += u64::from(
                            packet.header.predicated() || matches!(opcode, pkt3::COND_EXEC | pkt3::INDIRECT_BUFFER),
                        );
                        coverage.missing_loads += u64::from(!registers.apply(packet, &memory, &defaults.graphics));
                        if frame == selection.frame && is_draw(opcodes.get(opcode)) {
                            draws += 1;
                            if draws == selection.draw {
                                println!(
                                    "frame {frame} draw {draws} {} queue={queue:#x} submit #{} call #{} {}",
                                    opcodes.get(opcode),
                                    record.sequence,
                                    call.sequence,
                                    call.record.function,
                                );
                                if coverage.controls != 0 {
                                    println!("Register state follows linear packet order. GPU predicates, conditions and indirect branches remain unresolved.");
                                }
                                let shown = registers.print(capture.host.register_map(), &selection);
                                if shown == 0 {
                                    println!("  no set registers match the filter");
                                }
                                coverage.print(replay.stale().values().sum());
                                println!("LOAD patches restored from host snapshots {}; companion state unavailable for {} of them",
                                    replay.restored_tables, replay.missing_companions);
                                return Ok(shown != 0 && capture.decode_errors == 0);
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("frame {} has {draws} replayed draw/dispatch packets; requested {}", selection.frame, selection.draw);
    coverage.print(replay.stale().values().sum());
    Ok(false)
}

/// The frames' markers, draws and dispatches in submission order, one line each: a draw with the
/// colour and depth targets it has bound, a dispatch with its program and groups. It finds the
/// pass a picture goes wrong in without a GPU.
pub fn outline(directory: &Path, frames: &Frames) -> Result<bool, Box<dyn Error>> {
    let capture = Capture::read(directory, &frames.with_history())?;
    let mut offline = OfflineMemory::default();
    let constants = offline.constants(capture.host)?;
    let defaults = Defaults::new(&mut offline, &constants, capture.sdk_version)?;
    let memory = ReplayMemory::for_capture(&capture);
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&constants, &memory, &rendered);
    let mut replay = Replay::new(&tables, &memory);
    let opcodes = OpcodeNames::new(capture.host);
    let map = capture.host.register_map();
    let named = |name: &str| -> Option<(RegisterBank, u32)> {
        [RegisterBank::Context, RegisterBank::Shader, RegisterBank::UserConfig].into_iter().find_map(|bank| {
            (0..Registers::bank(bank).dwords()).find_map(|dword| {
                let register = Register { bank: Registers::bank(bank), dword: u16::try_from(dword).ok()? };
                (map.name(register) == Some(name)).then_some((bank, dword))
            })
        })
    };
    let color: Vec<_> = (0..8)
        .map(|slot| {
            ["BASE", "BASE_EXT", "INFO", "VIEW", "DCC_BASE", "DCC_BASE_EXT", "FDCC_CONTROL"].map(|field| named(&format!("CB_COLOR{slot}_{field}")))
        })
        .collect();
    let single = [
        "CB_TARGET_MASK", "CB_COLOR_CONTROL", "CB_BLEND0_CONTROL", "DB_Z_WRITE_BASE", "DB_Z_WRITE_BASE_HI", "DB_Z_INFO",
        "DB_DEPTH_CONTROL", "DB_DEPTH_VIEW", "SPI_SHADER_PGM_LO_PS", "COMPUTE_PGM_LO", "COMPUTE_PGM_HI",
    ]
    .map(named);
    let threads = named("COMPUTE_NUM_THREAD_X");
    let user: Vec<_> = (0..12).map(|index| named(&format!("COMPUTE_USER_DATA_{index}"))).collect();
    let mut queues = BTreeMap::new();
    let mut shown = 0u64;
    for (&frame, records) in &capture.frames {
        for record in records {
            if let Some(call) = Call::of(record) {
                replay.call(&call);
            }
            if let Event::Patch(patch) = &record.event {
                replay.patch(patch);
            }
            let Event::Submit(submit) = &record.event else { continue };
            let Some(queue) = submit.queue.filter(|_| submit.supported && submit.flags == 0) else { continue };
            let initial = match Replay::queue(queue) {
                Queue::Graphics => &defaults.graphics,
                _ => &defaults.compute,
            };
            let registers = queues.entry(queue).or_insert_with(|| Registers::new(initial));
            let listed = frames.contains(frame);
            if listed {
                println!("frame {frame} submit #{} queue={queue:#x}", record.sequence);
            }
            let mut depth = 1usize;
            for &buffer in &submit.buffers {
                // The buffers a chain or a call leads into are walked where the packet stands.
                let mut walk = vec![(replay.submitted(buffer), 0usize)];
                let mut visited = 0u32;
                while let Some((submitted, next)) = walk.last_mut() {
                    let Some(&call) = submitted.calls.get(*next) else {
                        walk.pop();
                        continue;
                    };
                    *next += 1;
                    let function = call.record.function.as_str();
                    let words = replay.words(call.location);
                    if function.ends_with("Marker") {
                        if !listed {
                            continue;
                        }
                        if function.ends_with("PopMarker") {
                            depth = depth.saturating_sub(1).max(1);
                            continue;
                        }
                        // A marker is a NOP of its colour and its text.
                        let text: Vec<u8> =
                            words.iter().skip(2).flat_map(|word| word.to_le_bytes()).take_while(|&byte| byte != 0).collect();
                        println!("{:width$}[{}]", "", String::from_utf8_lossy(&text), width = depth * 2);
                        depth += usize::from(function.ends_with("PushMarker"));
                        continue;
                    }
                    let mut jump = None;
                    for packet in Packets::new(words) {
                        let Ok(packet) = packet else { break };
                        let name = opcodes.get(packet.header.opcode());
                        let groups = packet.words.get(1..4).map(<[u32]>::to_vec);
                        let initiator = packet.words.last().copied().unwrap_or(0);
                        registers.apply(packet, &memory, &defaults.graphics);
                        if let (true, [_, low, high, control]) = (packet.header.opcode() == pkt3::INDIRECT_BUFFER, packet.words) {
                            use pfp::INDIRECT_BUFFER as I;
                            let target = agcdrv::agc::diag::SubmittedBuffer {
                                address: u64::from(*low) | u64::from(*high & 0xffff) << 32,
                                dwords: I::IB_SIZE.get(packet.words),
                            };
                            visited += 1;
                            if target.dwords != 0 && visited < 4096 {
                                jump = Some((target, I::CHAIN.get(packet.words) != 0 || *control >> 20 & 1 != 0));
                            }
                            break;
                        }
                        if !listed {
                            continue;
                        }
                        if !is_draw(name) {
                            // What orders the queues and their caches: waits, labels, cache actions, copies.
                            const ORDERING: [&str; 13] = [
                                "WAIT_REG_MEM", "WAIT_REG_MEM64", "RELEASE_MEM", "ACQUIRE_MEM", "WRITE_DATA", "COPY_DATA", "DMA_DATA",
                                "EVENT_WRITE", "ATOMIC_MEM", "COND_EXEC", "COND_WRITE", "SET_BASE", "PFP_SYNC_ME",
                            ];
                            if ORDERING.contains(&name) {
                                let body: Vec<String> = packet.words.iter().skip(1).take(8).map(|word| format!("{word:x}")).collect();
                                println!("{:width$}#{} {name} {} ({function})", "", call.sequence, body.join(","), width = depth * 2);
                            }
                            continue;
                        }
                        shown += 1;
                        let value =
                            |register: Option<(RegisterBank, u32)>| register.and_then(|register| registers.values.get(&register).copied()).unwrap_or(0);
                        let mut line = format!("{:width$}#{} {name}", "", call.sequence, width = depth * 2);
                        if name.starts_with("DISPATCH") {
                            let program = u64::from(value(single[9])) << 8 | u64::from(value(single[10])) << 40;
                            line += &format!(" pgm={program:#x}");
                            if let (true, Some([x, y, z])) = (name == "DISPATCH_DIRECT", groups.as_deref()) {
                                line += &format!(" {x}x{y}x{z}");
                            }
                            line += &format!(" init={initiator:#x} threads={:x}", value(threads));
                            // The first user data registers: a fill's buffer and value are there.
                            let data: Vec<String> = user.iter().map(|&register| format!("{:x}", value(register))).collect();
                            line += &format!(" ud={}", data.join(","));
                        } else {
                            let mask = value(single[0]);
                            for (slot, fields) in color.iter().enumerate() {
                                if mask >> (slot * 4) & 0xf == 0 {
                                    continue;
                                }
                                let [base, ext, info, view, dcc, dcc_ext, fdcc] = fields.map(value);
                                // The EXT registers hold the address bits from 40 up in their low byte.
                                let address = u64::from(base) << 8 | u64::from(ext & 0xff) << 40;
                                line += &format!(" cb{slot}={address:#x}/info={info:#x}/view={view:#x}");
                                if fdcc >> 22 & 1 != 0 {
                                    let metadata = u64::from(dcc) << 8 | u64::from(dcc_ext & 0xff) << 40;
                                    line += &format!("/dcc={metadata:#x}:{fdcc:#x}");
                                }
                            }
                            let z = u64::from(value(single[3])) << 8 | u64::from(value(single[4]) & 0xff) << 40;
                            line += &format!(
                                " mask={mask:#x} mode={:#x} blend0={:#x} z={z:#x}/info={:#x}/ctl={:#x}/view={:#x} ps={:#x}",
                                value(single[1]), value(single[2]), value(single[5]), value(single[6]), value(single[7]), value(single[8]),
                            );
                        }
                        println!("{line}");
                    }
                    if let Some((target, chain)) = jump {
                        if chain {
                            walk.pop();
                        }
                        walk.push((replay.submitted(target), 0));
                    }
                }
            }
        }
    }
    eprintln!("{shown} draws and dispatches");
    Ok(shown != 0)
}

fn is_draw(name: &str) -> bool {
    name.starts_with("DRAW_") || (name.starts_with("DISPATCH_") && name != "DISPATCH_TASK_STATE_INIT")
}
