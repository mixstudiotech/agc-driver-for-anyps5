//! Bounded inspection of one host PM4 stream (PLAN §15.1).

use crate::agc::cmd::{view::PacketHeader, HostGeneration};
use crate::agc::target::Queue;
use crate::amd::defs::{
    cp_gfx11::{meg::SET_SH_REG, pfp},
    host_map::{Bank, Class, HostMap},
    pkt3, PacketField,
};
use crate::gpu::agc::{shadow::ShadowedRanges, Generation};
use crate::ir::RegisterBank;
use crate::TargetIsa;
use std::fmt;

/// A diagnostic category. Each packet contributes at most one finding of each kind.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum FindingKind {
    InvalidHeader,
    PacketOverrun,
    InvalidPacketLength,
    WrongEngine,
    UnshadowedRegister,
    UnmappedRegister,
    InvalidLoadAddress,
    InvalidIbTarget,
    ChainNotLast,
    CondExecOverrun,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Finding {
    /// Dword offset from the start of the stream passed to the validator.
    pub offset: usize,
    pub opcode: Option<u32>,
    pub kind: FindingKind,
    /// The first affected bank-relative register, for findings on SET packets.
    pub register: Option<(RegisterBank, u32)>,
}

impl fmt::Display for Finding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dword {:#x}: {:?}", self.offset, self.kind)?;
        if let Some(opcode) = self.opcode {
            write!(f, " (opcode {opcode:#04x})")?;
        }
        if let Some((bank, dword)) = self.register {
            write!(f, " {bank:?}[{dword:#x}]")?;
        }
        Ok(())
    }
}

/// A type-3 packet whose entire footprint is present.
#[derive(Clone, Copy)]
pub struct Packet<'a> {
    pub offset: usize,
    pub header: PacketHeader,
    pub words: &'a [u32],
}

impl<'a> Packet<'a> {
    fn finding(self, kind: FindingKind, register: Option<(RegisterBank, u32)>) -> Finding {
        Finding { offset: self.offset, opcode: Some(self.header.opcode()), kind, register }
    }

    /// Returns a SET's bank, offset and values. Indexed forms use the same offset field.
    pub fn set_registers(self) -> Option<SetRegisters<'a>> {
        let (bank, offset) = match self.header.opcode() {
            pkt3::SET_CONTEXT_REG => (RegisterBank::Context, pfp::SET_CONTEXT_REG::REG_OFFSET),
            pkt3::SET_SH_REG | pkt3::SET_SH_REG_INDEX => (RegisterBank::Shader, SET_SH_REG::REG_OFFSET),
            pkt3::SET_UCONFIG_REG | pkt3::SET_UCONFIG_REG_INDEX => {
                (RegisterBank::UserConfig, pfp::SET_UCONFIG_REG::REG_OFFSET)
            }
            _ => return None,
        };
        (self.words.len() >= 3).then(|| SetRegisters { bank, first: offset.get(self.words), values: &self.words[2..] })
    }

    /// Decodes the fields common to the gfx11 and gfx12 LOAD_*_REG_INDEX layouts.
    pub fn load_registers(self) -> Option<LoadRegisters> {
        let layout = LoadLayout::of(self.header.opcode())?;
        if self.words.len() != layout.dwords {
            return None;
        }
        let index = layout.index.get(self.words);
        let address = u64::from(layout.lo.get(self.words) << layout.lo.field.shift)
            | (u64::from(layout.hi.get(self.words)) << 32);
        Some(LoadRegisters {
            bank: layout.bank,
            address,
            count: layout.count.get(self.words),
            first: layout.offset.get(self.words),
            pairs: layout.format.get(self.words) == layout.pairs,
            direct: index == layout.direct,
            index,
            reserved_low: self.words[layout.lo.dword as usize] & !(layout.lo.field.mask() | layout.index.field.mask()),
        })
    }
}

pub struct SetRegisters<'a> {
    pub bank: RegisterBank,
    pub first: u32,
    pub values: &'a [u32],
}

pub struct LoadRegisters {
    pub bank: RegisterBank,
    pub address: u64,
    pub count: u32,
    pub first: u32,
    /// Offset/data pairs, as used by AGC. The other format loads consecutive data dwords.
    pub pairs: bool,
    pub direct: bool,
    index: u32,
    reserved_low: u32,
}

struct LoadLayout {
    bank: RegisterBank,
    dwords: usize,
    lo: PacketField,
    hi: PacketField,
    index: PacketField,
    offset: PacketField,
    format: PacketField,
    count: PacketField,
    direct: u32,
    pairs: u32,
}

impl LoadLayout {
    fn of(opcode: u32) -> Option<Self> {
        macro_rules! layout {
            ($packet:ident, $bank:ident) => {{
                use pfp::$packet as L;
                Self {
                    bank: RegisterBank::$bank,
                    dwords: L::WORDS as usize,
                    lo: L::MEM_ADDR_LO,
                    hi: L::MEM_ADDR_HI,
                    index: L::INDEX,
                    offset: L::REG_OFFSET,
                    format: L::DATA_FORMAT,
                    count: L::NUM_DWORDS,
                    direct: L::enums::index::DIRECT_ADDR,
                    pairs: L::enums::data_format::OFFSET_AND_DATA,
                }
            }};
        }
        Some(match opcode {
            pfp::LOAD_CONTEXT_REG_INDEX::OPCODE => layout!(LOAD_CONTEXT_REG_INDEX, Context),
            pfp::LOAD_SH_REG_INDEX::OPCODE => layout!(LOAD_SH_REG_INDEX, Shader),
            pfp::LOAD_UCONFIG_REG_INDEX::OPCODE => layout!(LOAD_UCONFIG_REG_INDEX, UserConfig),
            _ => return None,
        })
    }
}

/// Walks packets without allocating. The first invalid header ends the walk because the
/// next packet boundary is unknown.
pub struct Packets<'a> {
    tail: &'a [u32],
    offset: usize,
}

impl<'a> Packets<'a> {
    pub fn new(words: &'a [u32]) -> Self {
        Self { tail: words, offset: 0 }
    }
}

impl<'a> Iterator for Packets<'a> {
    type Item = Result<Packet<'a>, Finding>;

    fn next(&mut self) -> Option<Self::Item> {
        let &raw = self.tail.first()?;
        let offset = self.offset;
        let words = std::mem::take(&mut self.tail);
        Some(match PacketHeader::decode(raw) {
            Err(_) => Err(Finding { offset, opcode: None, kind: FindingKind::InvalidHeader, register: None }),
            Ok(header) => match words.split_at_checked(header.dwords()) {
                Some((words, tail)) => {
                    self.tail = tail;
                    self.offset += words.len();
                    Ok(Packet { offset, header, words })
                }
                None => Err(Finding {
                    offset,
                    opcode: Some(header.opcode()),
                    kind: FindingKind::PacketOverrun,
                    register: None,
                }),
            },
        })
    }
}

/// The generated map indexed by host destination, including registers that move across banks.
/// Building this index and walking a valid command stream allocate nothing.
pub struct Validator {
    map: &'static HostMap,
    shadow: &'static ShadowedRanges,
    targets: [[u64; Bank::UserConfig.dwords() as usize / 64]; 3],
}

impl Validator {
    pub fn new(host: HostGeneration) -> Self {
        let isa = match host {
            HostGeneration::Gfx115 => TargetIsa::Gfx115,
            HostGeneration::Gfx12 => TargetIsa::Gfx12,
        };
        let map = host.register_map();
        let shadow = ShadowedRanges::of(Generation::of(isa).expect("known host generation"));
        let mut targets = [[0; Bank::UserConfig.dwords() as usize / 64]; 3];
        for bank in Bank::ALL {
            for dword in 0..bank.dwords() {
                if let Some(register) = map.get(bank, dword).and_then(|entry| entry.target()) {
                    let dword = usize::from(register.dword);
                    targets[register.bank as usize][dword / 64] |= 1u64 << (dword % 64);
                }
            }
        }
        Self { map, shadow, targets }
    }

    /// Checks a complete stream, including branches relative to its end.
    pub fn validate(&self, words: &[u32], queue: Queue) -> Vec<Finding> {
        self.scan(words, queue, true)
    }

    /// Checks words from a record or patch call before the submitted extent is known. A
    /// conditional span may continue into later calls and a zero-count LOAD may await a patch.
    pub fn validate_fragment(&self, words: &[u32], queue: Queue) -> Vec<Finding> {
        self.scan(words, queue, false)
    }

    fn scan(&self, words: &[u32], queue: Queue, complete: bool) -> Vec<Finding> {
        use pfp::{COND_EXEC as Cond, INDIRECT_BUFFER as Ib};
        let mut findings = Vec::new();
        for packet in Packets::new(words) {
            let packet = match packet {
                Ok(packet) => packet,
                Err(finding) => {
                    findings.push(finding);
                    break;
                }
            };
            let opcode = packet.header.opcode();
            let engines = self.map.packet_engines(opcode);
            let listed = match queue {
                Queue::Graphics => engines.graphics(),
                Queue::Compute => engines.mec(),
                Queue::Any => engines.graphics() && engines.mec(),
            };
            if !listed {
                findings.push(packet.finding(FindingKind::WrongEngine, None));
            }
            let following = words.len() - packet.offset - packet.words.len();
            let invalid = match opcode {
                pkt3::SET_CONTEXT_REG
                | pkt3::SET_SH_REG
                | pkt3::SET_SH_REG_INDEX
                | pkt3::SET_UCONFIG_REG
                | pkt3::SET_UCONFIG_REG_INDEX => {
                    if let Some(set) = packet.set_registers() {
                        self.check_set(packet, set, queue, &mut findings);
                        None
                    } else {
                        Some(FindingKind::InvalidPacketLength)
                    }
                }
                pfp::LOAD_CONTEXT_REG_INDEX::OPCODE
                | pfp::LOAD_SH_REG_INDEX::OPCODE
                | pfp::LOAD_UCONFIG_REG_INDEX::OPCODE => match packet.load_registers() {
                    Some(load) if Self::valid_load_address(&load, packet, queue, complete) => None,
                    Some(_) => Some(FindingKind::InvalidLoadAddress),
                    None => Some(FindingKind::InvalidPacketLength),
                },
                // A read-modify-write is a write of its register.
                pfp::CONTEXT_REG_RMW::OPCODE => {
                    use pfp::CONTEXT_REG_RMW as Rmw;
                    if packet.words.len() == Rmw::WORDS as usize {
                        let set = SetRegisters {
                            bank: RegisterBank::Context,
                            first: Rmw::REG_OFFSET.get(packet.words),
                            values: &packet.words[Rmw::REG_DATA.dword as usize..],
                        };
                        self.check_set(packet, set, queue, &mut findings);
                        None
                    } else {
                        Some(FindingKind::InvalidPacketLength)
                    }
                }
                Ib::OPCODE if packet.words.len() == Ib::WORDS as usize => {
                    let [lo, hi] = [packet.words[Ib::IB_BASE_LO.dword as usize], Ib::IB_BASE_HI.get(packet.words)];
                    if lo & !Ib::IB_BASE_LO.field.mask() != 0 || (lo == 0 && hi == 0) {
                        findings.push(packet.finding(FindingKind::InvalidIbTarget, None));
                    }
                    (following != 0 && Ib::CHAIN.get(packet.words) != 0).then_some(FindingKind::ChainNotLast)
                }
                Cond::OPCODE if packet.words.len() == Cond::WORDS as usize => (complete
                    && Cond::EXEC_COUNT.get(packet.words) as usize > following)
                    .then_some(FindingKind::CondExecOverrun),
                Ib::OPCODE | Cond::OPCODE => Some(FindingKind::InvalidPacketLength),
                _ => None,
            };
            if let Some(kind) = invalid {
                findings.push(packet.finding(kind, None));
            }
        }
        findings
    }

    fn check_set(&self, packet: Packet<'_>, set: SetRegisters<'_>, queue: Queue, findings: &mut Vec<Finding>) {
        let bank = match set.bank {
            RegisterBank::Context => Bank::Context,
            RegisterBank::Shader => Bank::Shader,
            RegisterBank::UserConfig => Bank::UserConfig,
        };
        let indexed = packet.header.opcode() == pkt3::SET_UCONFIG_REG_INDEX;
        let mut unshadowed = None;
        let mut unmapped = None;
        for (index, &value) in set.values.iter().enumerate() {
            let dword = set.first + index as u32;
            let entry = self.map.get(bank, dword);
            // D78: a SET range may fill a generated DROP hole with zero.
            let hole = value == 0
                && self.map.bank(bank).holes.contains(dword)
                && entry.is_some_and(|entry| entry.class() == Class::Drop);
            if hole {
                continue;
            }
            // D82: the indexed VGT_INDEX_TYPE write is kept by the CP restore slot.
            let cp_replay = indexed
                && entry.is_some_and(|entry| {
                    let flags = entry.flags();
                    flags.cp_replay
                        && pfp::SET_UCONFIG_REG_INDEX::INDEX.get(packet.words) == u32::from(flags.uconfig_index)
                });
            if queue != Queue::Compute && !cp_replay && !self.shadow.restores(set.bank, dword) {
                unshadowed.get_or_insert(dword);
            }
            let targets = &self.targets[bank as usize];
            if !targets.get(dword as usize / 64).is_some_and(|bits| bits & (1u64 << (dword % 64)) != 0) {
                unmapped.get_or_insert(dword);
            }
        }
        for (kind, dword) in [(FindingKind::UnshadowedRegister, unshadowed), (FindingKind::UnmappedRegister, unmapped)]
        {
            if let Some(dword) = dword {
                findings.push(packet.finding(kind, Some((set.bank, dword))));
            }
        }
    }

    fn valid_load_address(load: &LoadRegisters, packet: Packet<'_>, queue: Queue, complete: bool) -> bool {
        use pfp::LOAD_SH_REG_INDEX::enums::index;
        if load.reserved_low != 0 {
            return false;
        }
        match load.index {
            index::DIRECT_ADDR => load.address != 0 || (!complete && load.count == 0),
            // The offset form uses SET_BASE and carries a byte offset in lieu of MEM_ADDR_HI.
            index::OFFSET => queue == Queue::Graphics && load.address as u32 == 0 && packet.words[2] & 3 == 0,
            index::INDIRECT_ADDR => load.bank == RegisterBank::Shader && load.address != 0,
            _ => false,
        }
    }
}
