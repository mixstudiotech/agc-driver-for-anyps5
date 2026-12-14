//! The host PM4 of a snapshot's frame, read from the command memory its stubs chain to: the
//! title's markers, its draws and dispatches, and what it waits for.

use crate::memory::Memory;
use agcdrv::gpu::agc::packet_dwords;
use agcdrv::gpu::agc::snapshot::file::Index;
use agcdrv::amd::defs::{cp_gfx11::pfp, pkt3, sid::{SI_CONTEXT_REG_END, SI_CONTEXT_REG_OFFSET, SI_SH_REG_OFFSET}};
use std::collections::{BTreeMap, HashMap};

/// Recognize only the driver's complete breadcrumb in its private allocation. A guest
/// RELEASE_MEM alone is not evidence of a recording address. Copied commands keep this prefix.
fn recorded_command(prefix: &[u32], base: Option<u64>, gfx12: bool) -> Option<u64> {
    use agcdrv::agc::{cmd::{packets::HostPackets, DeviceConstants, HostGeneration}, target::Queue};
    let base = base.filter(|&base| base != 0)?;
    let release = prefix.get(prefix.len().checked_sub(8)?..)?;
    if release[0] >> 8 & 0xff != RELEASE_MEM { return None; }
    let command = u64::from(release[5]) | u64::from(release[6]) << 32;
    if command == 0 || command & 3 != 0 { return None; }
    base.checked_add(HostPackets::BREADCRUMB_BYTES)?;
    let constants = DeviceConstants {
        host: if gfx12 { HostGeneration::Gfx12 } else { HostGeneration::Gfx115 },
        shader_engines: 0, null_pixel_program: 0, graphics_tmpring_size: 0, gds: 0,
        restore_slot: 0, display_slots: 0, interrupts: 0, breadcrumbs: base,
        context_ops: std::array::from_fn(|_| Vec::new().into_boxed_slice()), reset_registers: Box::new([]),
    };
    for queue in [Queue::Graphics, Queue::Compute, Queue::Any] {
        let count = HostPackets::breadcrumb_dwords(queue) as usize;
        let Some(actual) = prefix.get(prefix.len().saturating_sub(count)..).filter(|words| words.len() == count) else { continue };
        let mut expected = [0; 22];
        HostPackets::new(&constants).breadcrumb(queue, command, &mut expected[..count]).ok()?;
        if actual == &expected[..count] { return Some(command); }
    }
    None
}

/// The command walker only needs CPU reads. Fixtures do not construct a GPU-backed Memory.
trait CommandMemory {
    fn words(&self, address: u64, dwords: usize) -> Option<Vec<u32>>;
}

impl CommandMemory for Memory {
    fn words(&self, address: u64, dwords: usize) -> Option<Vec<u32>> { self.words(address, dwords) }
}

struct RegisterMemory<'a, M> {
    memory: &'a M,
    written: &'a BTreeMap<u64, u64>,
}

impl<M: CommandMemory> CommandMemory for RegisterMemory<'_, M> {
    fn words(&self, address: u64, dwords: usize) -> Option<Vec<u32>> {
        let end = address.checked_add(u64::try_from(dwords.checked_mul(4)?).ok()?)?;
        if self.written.range(..end).next_back().is_some_and(|(_, &last)| last > address) { return None; }
        self.memory.words(address, dwords)
    }
}

const CX_NAMES: [&str; 25] = [
    "VPORT0_XSCALE", "VPORT0_XOFFSET", "VPORT0_YSCALE", "VPORT0_YOFFSET", "VPORT0_ZSCALE", "VPORT0_ZOFFSET",
    "SCREEN_SCISSOR_TL", "SCREEN_SCISSOR_BR", "WINDOW_OFFSET", "WINDOW_SCISSOR_TL", "WINDOW_SCISSOR_BR",
    "GENERIC_SCISSOR_TL", "GENERIC_SCISSOR_BR", "VPORT0_SCISSOR_TL", "VPORT0_SCISSOR_BR",
    "VTE_CNTL", "CLIP_CNTL", "VTX_CNTL", "CB0_BASE", "CB0_BASE_EXT", "CB0_VIEW", "CB0_INFO", "CB0_ATTRIB", "CB0_ATTRIB2", "CB0_ATTRIB3",
];

fn context_offsets(gfx12: bool) -> [u32; 25] {
    macro_rules! offsets {
        ($g:ident) => {{
            use agcdrv::amd::defs::$g as g;
            [g::PA_CL_VPORT_XSCALE::OFFSET, g::PA_CL_VPORT_XOFFSET::OFFSET, g::PA_CL_VPORT_YSCALE::OFFSET,
             g::PA_CL_VPORT_YOFFSET::OFFSET, g::PA_CL_VPORT_ZSCALE::OFFSET, g::PA_CL_VPORT_ZOFFSET::OFFSET,
             g::PA_SC_SCREEN_SCISSOR_TL::OFFSET, g::PA_SC_SCREEN_SCISSOR_BR::OFFSET, g::PA_SC_WINDOW_OFFSET::OFFSET,
             g::PA_SC_WINDOW_SCISSOR_TL::OFFSET, g::PA_SC_WINDOW_SCISSOR_BR::OFFSET,
             g::PA_SC_GENERIC_SCISSOR_TL::OFFSET, g::PA_SC_GENERIC_SCISSOR_BR::OFFSET,
             g::PA_SC_VPORT_SCISSOR_0_TL::OFFSET, g::PA_SC_VPORT_SCISSOR_0_BR::OFFSET,
             g::PA_CL_VTE_CNTL::OFFSET, g::PA_CL_CLIP_CNTL::OFFSET, g::PA_SU_VTX_CNTL::OFFSET,
             g::CB_COLOR0_BASE::OFFSET, g::CB_COLOR0_BASE_EXT::OFFSET, g::CB_COLOR0_VIEW::OFFSET,
             g::CB_COLOR0_INFO::OFFSET, g::CB_COLOR0_ATTRIB::OFFSET, g::CB_COLOR0_ATTRIB2::OFFSET, g::CB_COLOR0_ATTRIB3::OFFSET]
                .map(|address| (address - SI_CONTEXT_REG_OFFSET) / 4)
        }};
    }
    if gfx12 { offsets!(gfx12) } else { offsets!(gfx115) }
}

#[derive(Clone, Debug)]
pub struct DrawContext {
    values: [Option<u32>; 25],
    notes: Vec<&'static str>,
    gfx12: bool,
}

impl DrawContext {
    pub fn lines(&self) -> Vec<String> {
        let fields: Vec<String> = self.values.iter().enumerate().map(|(index, value)| {
            let name = CX_NAMES[index];
            match value {
                None => format!("{name}=?"),
                Some(raw) if index < 6 => format!("{name}={raw:08x}({})", f32::from_bits(*raw)),
                Some(raw) => {
                    macro_rules! decoded {
                        ($g:ident) => {{
                            use agcdrv::amd::defs::$g as g;
                            match index {
                                6 => format!(" xy={},{}", g::PA_SC_SCREEN_SCISSOR_TL::TL_X.get(*raw), g::PA_SC_SCREEN_SCISSOR_TL::TL_Y.get(*raw)),
                                7 => format!(" xy={},{}", g::PA_SC_SCREEN_SCISSOR_BR::BR_X.get(*raw), g::PA_SC_SCREEN_SCISSOR_BR::BR_Y.get(*raw)),
                                9 => format!(" xy={},{}", g::PA_SC_WINDOW_SCISSOR_TL::TL_X.get(*raw), g::PA_SC_WINDOW_SCISSOR_TL::TL_Y.get(*raw)),
                                10 => format!(" xy={},{}", g::PA_SC_WINDOW_SCISSOR_BR::BR_X.get(*raw), g::PA_SC_WINDOW_SCISSOR_BR::BR_Y.get(*raw)),
                                11 => format!(" xy={},{}", g::PA_SC_GENERIC_SCISSOR_TL::TL_X.get(*raw), g::PA_SC_GENERIC_SCISSOR_TL::TL_Y.get(*raw)),
                                12 => format!(" xy={},{}", g::PA_SC_GENERIC_SCISSOR_BR::BR_X.get(*raw), g::PA_SC_GENERIC_SCISSOR_BR::BR_Y.get(*raw)),
                                13 => format!(" xy={},{}", g::PA_SC_VPORT_SCISSOR_0_TL::TL_X.get(*raw), g::PA_SC_VPORT_SCISSOR_0_TL::TL_Y.get(*raw)),
                                14 => format!(" xy={},{}", g::PA_SC_VPORT_SCISSOR_0_BR::BR_X.get(*raw), g::PA_SC_VPORT_SCISSOR_0_BR::BR_Y.get(*raw)),
                                20 => format!(" slices={}..{}", g::CB_COLOR0_VIEW::SLICE_START.get(*raw), g::CB_COLOR0_VIEW::SLICE_MAX.get(*raw)),
                                23 => format!(" extent={}x{}", g::CB_COLOR0_ATTRIB2::MIP0_WIDTH.get(*raw) + 1, g::CB_COLOR0_ATTRIB2::MIP0_HEIGHT.get(*raw) + 1),
                                _ => String::new(),
                            }
                        }};
                    }
                    let details = if self.gfx12 { decoded!(gfx12) } else { decoded!(gfx115) };
                    format!("{name}={raw:08x}{details}")
                }
            }
        }).collect();
        let mut lines: Vec<String> = [(0, 6), (6, 15), (15, 18), (18, 25)].into_iter()
            .map(|(start, end)| fields[start..end].join(" ")).collect();
        if !self.notes.is_empty() { lines.push(format!("uncertain: {}", self.notes.join("; "))); }
        lines
    }
}

#[derive(Default)]
struct ContextState {
    values: HashMap<u32, u32>,
    notes: Vec<&'static str>,
}

impl ContextState {
    fn unknown(&mut self, why: &'static str) {
        self.values.clear();
        self.note(why);
    }

    fn note(&mut self, why: &'static str) {
        if !self.notes.contains(&why) { self.notes.push(why); }
    }

    fn snapshot(&self, gfx12: bool) -> DrawContext {
        DrawContext { values: context_offsets(gfx12).map(|offset| self.values.get(&offset).copied()), notes: self.notes.clone(), gfx12 }
    }

    fn packet(&mut self, packet: &[u32], memory: &impl CommandMemory) {
        let opcode = packet[0] >> 8 & 0xff;
        // These register writes are uncommon in the named draw state. Do not keep an older
        // SET value when a copy writes the same register through an unhandled source form.
        if opcode == pfp::COPY_DATA::OPCODE && packet.len() >= pfp::COPY_DATA::WORDS as usize
            && pfp::COPY_DATA::DST_SEL.get(packet) == pfp::COPY_DATA::enums::dst_sel::MEM_MAPPED_REGISTER
        {
            let first = pfp::COPY_DATA::DST_REG_OFFSET.get(packet);
            let count = if pfp::COPY_DATA::COUNT_SEL.get(packet) != 0 { 2 } else { 1 };
            for register in first..first + count {
                if (SI_CONTEXT_REG_OFFSET / 4..SI_CONTEXT_REG_END / 4).contains(&register) {
                    self.values.remove(&(register - SI_CONTEXT_REG_OFFSET / 4));
                    self.note("COPY_DATA context-register result is unknown");
                }
            }
        }
        if opcode == pfp::WRITE_DATA::OPCODE && packet.len() >= 4
            && pfp::WRITE_DATA::DST_SEL.get(packet) == pfp::WRITE_DATA::enums::dst_sel::MEM_MAPPED_REGISTER
        {
            let first = pfp::WRITE_DATA::DST_MMREG_ADDR.get(packet);
            for register in first..first + (packet.len() - 4) as u32 {
                if (SI_CONTEXT_REG_OFFSET / 4..SI_CONTEXT_REG_END / 4).contains(&register) {
                    self.values.remove(&(register - SI_CONTEXT_REG_OFFSET / 4));
                    self.note("WRITE_DATA context-register result is unknown");
                }
            }
        }
        if ![pkt3::SET_CONTEXT_REG, pkt3::LOAD_CONTEXT_REG, pkt3::LOAD_CONTEXT_REG_INDEX,
            pkt3::SET_CONTEXT_REG_PAIRS, pkt3::SET_CONTEXT_REG_PAIRS_PACKED, pkt3::CONTEXT_REG_RMW, pkt3::CLEAR_STATE].contains(&opcode) { return; }
        if packet[0] & 1 != 0 {
            self.unknown("predicated context write is not evaluated");
            return;
        }
        match opcode {
            pkt3::SET_CONTEXT_REG if packet.len() >= 3 => {
                let first = pfp::SET_CONTEXT_REG::REG_OFFSET.get(packet);
                for (index, &value) in packet[2..].iter().enumerate() { self.values.insert(first + index as u32, value); }
            }
            // Mesa sid.h: header, (offset, value)^n; PACKED: header, register count,
            // (offset0 | offset1 << 16, value0, value1)^(count / 2).
            pkt3::SET_CONTEXT_REG_PAIRS if packet.len() >= 3 && (packet.len() - 1) % 2 == 0 => {
                for pair in packet[1..].chunks_exact(2) { self.values.insert(pair[0] & 0xffff, pair[1]); }
            }
            pkt3::SET_CONTEXT_REG_PAIRS_PACKED if packet.len() >= 2 && packet[1] & 1 == 0
                && packet.len() == 2 + (packet[1] & 0xffff) as usize / 2 * 3 => {
                for pair in packet[2..].chunks_exact(3) {
                    self.values.insert(pair[0] & 0xffff, pair[1]);
                    self.values.insert(pair[0] >> 16, pair[2]);
                }
            }
            pkt3::LOAD_CONTEXT_REG if packet.len() >= 5 && (packet.len() - 3) % 2 == 0 => {
                let base = u64::from(packet[1] & !3) | u64::from(packet[2]) << 32;
                for range in packet[3..].chunks_exact(2) {
                    let (first, count) = (range[0] & 0xffff, (range[1] & 0x3fff) as usize);
                    self.load(memory, base + u64::from(first) * 4, first, count);
                }
            }
            pkt3::LOAD_CONTEXT_REG_INDEX if packet.len() == pfp::LOAD_CONTEXT_REG_INDEX::WORDS as usize => {
                use pfp::LOAD_CONTEXT_REG_INDEX as L;
                if L::INDEX.get(packet) != L::enums::index::DIRECT_ADDR {
                    self.unknown("LOAD_CONTEXT_REG_INDEX address-offset mode is not reconstructed");
                    return;
                }
                let base = u64::from(L::MEM_ADDR_LO.get(packet)) << 2 | u64::from(L::MEM_ADDR_HI.get(packet)) << 32;
                let count = L::NUM_DWORDS.get(packet) as usize;
                if L::DATA_FORMAT.get(packet) == L::enums::data_format::OFFSET_AND_DATA {
                    match memory.words(base, count * 2) {
                        Some(table) => for pair in table.chunks_exact(2) { self.values.insert(pair[0] & 0xffff, pair[1]); },
                        None => self.unknown("context offset/data table is missing or was written by GPU commands"),
                    }
                } else {
                    self.load(memory, base, L::REG_OFFSET.get(packet), count);
                }
            }
            pkt3::CONTEXT_REG_RMW if packet.len() == 4 => {
                self.values.remove(&pfp::CONTEXT_REG_RMW::REG_OFFSET.get(packet));
                self.note("CONTEXT_REG_RMW result is unknown");
            }
            pkt3::CLEAR_STATE => self.unknown("CLEAR_STATE defaults are not reconstructed"),
            _ => self.unknown("malformed context packet"),
        }
    }

    fn load(&mut self, memory: &impl CommandMemory, base: u64, first: u32, count: usize) {
        let words = memory.words(base, count);
        for index in 0..count {
            let offset = first + index as u32;
            if let Some(value) = words.as_ref().map(|words| words[index]) { self.values.insert(offset, value); }
            else { self.values.remove(&offset); }
        }
        if words.is_none() { self.note("context register table is missing or was written by GPU commands"); }
    }
}

const NOP: u32 = 0x10;
const DISPATCH_DIRECT: u32 = 0x15;
const DISPATCH_INDIRECT: u32 = 0x16;
const ATOMIC_MEM: u32 = 0x1e;
const WRITE_DATA: u32 = 0x37;
const WAIT_REG_MEM: u32 = 0x3c;
const INDIRECT_BUFFER: u32 = 0x3f;
const COPY_DATA: u32 = 0x40;
const EVENT_WRITE: u32 = 0x46;
const EVENT_WRITE_EOP: u32 = 0x47;
const ACQUIRE_MEM: u32 = 0x58;
const RELEASE_MEM: u32 = 0x49;
const DMA_DATA: u32 = 0x50;
const WAIT_REG_MEM64: u32 = 0x93;
const LOAD_SH_REG_INDEX: u32 = 0x63;
const SET_SH_REG: u32 = 0x76;
/// SH registers (dwords from 0x2c00) that name the programs of a draw or a dispatch:
/// NGG uses PGM_LO_ES with GS resources and GS user data (runtime program::object::GEOMETRY).
fn program_registers(gfx12: bool) -> [(u32, u32); 3] {
    macro_rules! registers {
        ($g:ident) => {{
            use agcdrv::amd::defs::$g as g;
            [(g::SPI_SHADER_PGM_LO_PS::OFFSET, g::SPI_SHADER_PGM_HI_PS::OFFSET),
             (g::SPI_SHADER_PGM_LO_ES::OFFSET, g::SPI_SHADER_PGM_HI_ES::OFFSET),
             (g::COMPUTE_PGM_LO::OFFSET, g::COMPUTE_PGM_HI::OFFSET)]
                .map(|(lo, hi)| ((lo - SI_SH_REG_OFFSET) / 4, (hi - SI_SH_REG_OFFSET) / 4))
        }};
    }
    if gfx12 { registers!(gfx12) } else { registers!(gfx115) }
}
/// A draw's pixel-stage registers: SPI_SHADER_PGM_RSRC1_PS, RSRC2_PS, RSRC3_PS, RSRC4_PS, and the
/// NGG stage's RSRC1_GS, RSRC2_GS (SH dwords from 0x2c00).
pub const DRAW_STATE: [u32; 8] = [0x0a, 0x0b, 0x07, 0x01, 0x8a, 0x8b, 0, 0];
/// A dispatch's: COMPUTE_PGM_RSRC1, RSRC2, RSRC3, COMPUTE_RESOURCE_LIMITS, COMPUTE_NUM_THREAD_X,
/// _Y, _Z and COMPUTE_TMPRING_SIZE.
pub const DISPATCH_STATE: [u32; 8] = [0x212, 0x213, 0x228, 0x215, 0x207, 0x208, 0x209, 0x218];
/// The first user-data register of the pixel stage and of compute (SPI_SHADER_USER_DATA_PS_0,
/// COMPUTE_USER_DATA_0), as SH dwords from 0x2c00.
const USER_DATA_PS: u32 = 0x0c;
const USER_DATA_CS: u32 = 0x240;
const USER_DATA_VS: u32 = (agcdrv::amd::defs::gfx115::SPI_SHADER_USER_DATA_GS_0::OFFSET - SI_SH_REG_OFFSET) / 4;
/// The packets that draw: DRAW_INDIRECT, DRAW_INDEX_INDIRECT, DRAW_INDEX_2,
/// DRAW_INDIRECT_MULTI, DRAW_INDEX_AUTO, DRAW_INDEX_IMMD, DRAW_INDEX_MULTI_AUTO,
/// DRAW_INDEX_OFFSET_2, DRAW_INDEX_INDIRECT_MULTI and the mesh dispatches.
const DRAWS: [u32; 12] = [0x24, 0x25, 0x27, 0x2c, 0x2d, 0x2e, 0x30, 0x35, 0x38, 0x4c, 0x4d, 0xaa];
/// A buffer the walk gives up at: IB2 calls nested this deep, or this many chained segments,
/// are a loop.
const MAX_DEPTH: usize = 16;
const MAX_SEGMENTS: usize = 1 << 16;
/// INDIRECT_BUFFER's CHAIN bit, beside its size in dwords.
const CHAIN: u32 = 1 << 20;

/// A wait for memory to hold a value.
#[derive(Clone, Copy, Debug)]
pub struct Wait {
    pub address: u64,
    pub reference: u64,
    pub mask: u64,
    /// 1 less, 2 less or equal, 3 equal, 4 not equal, 5 greater or equal, 6 greater; 0 and 7 always.
    pub function: u32,
    /// Eight bytes rather than four.
    pub wide: bool,
}

impl Wait {
    pub fn satisfied(&self, value: u64) -> bool {
        let value = value & self.mask;
        match self.function {
            1 => value < self.reference,
            2 => value <= self.reference,
            3 => value == self.reference,
            4 => value != self.reference,
            5 => value >= self.reference,
            6 => value > self.reference,
            _ => true,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Kind {
    Push(String),
    Pop,
    Draw,
    Dispatch,
    Wait(Wait),
    /// An ATOMIC_MEM that loops until memory holds a value.
    Claim(Wait),
    /// A packet that writes a dword of memory: where, and what when the packet itself says.
    Write(u64, Option<u32>),
    /// A packet that writes the GPU clock (64 bits) to memory: the title's own timestamps.
    Stamp(u64),
    /// A packet that waits for work or acts on caches: what it does, in short.
    Barrier(String),
    /// Command memory the snapshot does not have.
    Missing(u32),
}

/// One packet of interest.
#[derive(Clone, Debug)]
pub struct Event {
    pub batch: usize,
    /// The packet's GPU address and its dwords.
    pub address: u64,
    /// The original recording address, only after validating the complete private breadcrumb.
    pub recorded_at: Option<u64>,
    /// The work packet as this batch actually walked it, even if memory was later reused.
    pub command_words: Vec<u32>,
    pub dwords: usize,
    pub kind: Kind,
    /// The number of a draw or dispatch among the frame's, from 0.
    pub work: Option<usize>,
    /// Low address words retained for the existing replay translation selector.
    pub programs: [u32; 2],
    /// A draw's PS/NGG programs or a dispatch's CS, with both address halves observed.
    pub program_addresses: [Option<u64>; 2],
    /// The pixel program's or the dispatch's 16 user-data registers.
    pub user_data: [u32; 16],
    pub vertex_user_data: [Option<u32>; 16],
    /// The registers of [`DRAW_STATE`] or [`DISPATCH_STATE`] (0 where the frame never set one).
    pub state: [u32; 8],
    pub context: Option<DrawContext>,
}

/// The events of a frame, in the order of its batches and of the packets in them.
#[derive(Default)]
pub struct Frame {
    pub events: Vec<Event>,
    pub work: usize,
    /// Buffers and dwords walked.
    pub buffers: usize,
    pub dwords: usize,
    /// The SH registers each queue last set, as far as the frame sets them.
    sh: std::collections::HashMap<agcdrv::gpu::agc::snapshot::file::QueueId, std::collections::HashMap<u32, u32>>,
    context: HashMap<agcdrv::gpu::agc::snapshot::file::QueueId, ContextState>,
    memory_written: BTreeMap<u64, u64>,
    gfx12: bool,
    breadcrumbs: Option<u64>,
}

impl Frame {
    /// Reads the frame's command memory as each batch had it: the snapshot's memory is the end
    /// of the frame, when a title may already record its next frame into buffers it reuses, so
    /// the words a batch kept go back first. The memory is left that way; a run puts it back.
    pub fn read(index: &Index, memory: &Memory) -> Self {
        let mut frame = Self {
            gfx12: index.translation_targets.is_some_and(|targets| targets.isa.is_gfx12()),
            breadcrumbs: index.names.iter().find(|(name, _)| name == "breadcrumbs").map(|&(_, base)| base),
            ..Self::default()
        };
        for (batch, kept) in index.batches.iter().enumerate() {
            for (address, words) in &kept.buffers {
                memory.write_words(*address, words);
            }
            // The final images are stub wrappers; the preceding images replay host state.
            // Observe their literal context writes without following the stubs twice.
            let state_images = kept.images.len().saturating_sub(kept.stubs.len());
            for words in std::iter::once(&kept.preamble).chain(&kept.images[..state_images]) {
                frame.context_prelude(memory, kept.queue, words);
            }
            for &(address, dwords) in &kept.stubs {
                frame.walk(memory, batch, kept.queue, address, dwords, 0);
            }
        }
        frame
    }

    fn context_prelude(&mut self, memory: &impl CommandMemory, queue: agcdrv::gpu::agc::snapshot::file::QueueId, words: &[u32]) {
        let mut at = 0;
        while at < words.len() {
            let Some(count) = packet_dwords(words[at]).filter(|&count| at + count <= words.len()) else {
                self.context.entry(queue).or_default().unknown("malformed host-state image");
                break;
            };
            let packet = &words[at..at + count];
            if packet[0] >> 8 & 0xff == SET_SH_REG && packet.len() >= 3 {
                let sh = self.sh.entry(queue).or_default();
                for (index, &value) in packet[2..].iter().enumerate() {
                    sh.insert((packet[1] & 0xffff) + index as u32, value);
                }
            }
            let context = self.context.entry(queue).or_default();
            if packet[0] >> 8 & 0xff == pkt3::LOAD_CONTEXT_REG {
                // This driver's preamble restores the queue's canonical shadow. Its snapshot
                // contains the end state, not the initial state: retain observations from this
                // queue's earlier batches and leave never-observed registers unknown.
                context.note("initial preamble shadow state is not reconstructed");
            } else {
                context.packet(packet, &RegisterMemory { memory, written: &self.memory_written });
            }
            at += count;
        }
    }

    /// Walks a buffer and the segments it chains to, in order; an IB2 it calls, where it calls it.
    fn walk(&mut self, memory: &impl CommandMemory, batch: usize, queue: agcdrv::gpu::agc::snapshot::file::QueueId, address: u64, dwords: u32, depth: usize) {
        let push = |frame: &mut Self, at: u64, dwords: usize, kind: Kind| {
            if let Kind::Write(address, _) = &kind { frame.written(*address, 4); }
            let work = matches!(kind, Kind::Draw | Kind::Dispatch).then(|| {
                frame.work += 1;
                frame.work - 1
            });
            let sh = frame.sh.get(&queue);
            let register = |offset: u32| sh.and_then(|sh| sh.get(&offset)).copied().unwrap_or(0);
            let address = |(lo, hi)| {
                let sh = sh?;
                Some(u64::from(*sh.get(&lo)?) << 8 | u64::from(*sh.get(&hi)? & 0xff) << 40)
            };
            let registers = program_registers(frame.gfx12);
            let program_addresses = match kind {
                Kind::Draw => [address(registers[0]), address(registers[1])],
                Kind::Dispatch => [address(registers[2]), None],
                _ => [None; 2],
            };
            let programs = match kind {
                Kind::Draw => [register(registers[0].0), register(registers[1].0)],
                Kind::Dispatch => [register(registers[2].0), 0],
                _ => [0; 2],
            };
            let user_data = match kind {
                Kind::Draw => std::array::from_fn(|at| register(USER_DATA_PS + at as u32)),
                Kind::Dispatch => std::array::from_fn(|at| register(USER_DATA_CS + at as u32)),
                _ => [0; 16],
            };
            let state = match kind {
                Kind::Draw => DRAW_STATE.map(|offset| if offset == 0 { 0 } else { register(offset) }),
                Kind::Dispatch => DISPATCH_STATE.map(|offset| register(offset)),
                _ => [0; 8],
            };
            let context = matches!(kind, Kind::Draw).then(|| frame.context.entry(queue).or_default().snapshot(frame.gfx12));
            let vertex_user_data = match kind {
                Kind::Draw => std::array::from_fn(|index| sh.and_then(|sh| sh.get(&(USER_DATA_VS + index as u32))).copied()),
                _ => [None; 16],
            };
            frame.events.push(Event { batch, address: at, recorded_at: None, command_words: Vec::new(), dwords, kind, work, programs, program_addresses, user_data, vertex_user_data, state, context });
        };
        let (mut address, mut dwords) = (address, dwords);
        'segments: for _ in 0..MAX_SEGMENTS {
        let Some(words) = memory.words(address, dwords as usize).filter(|_| depth < MAX_DEPTH) else {
            self.context.entry(queue).or_default().unknown("command memory is missing or exceeds the nesting limit");
            push(self, address, 0, Kind::Missing(dwords));
            return;
        };
        self.buffers += 1;
        self.dwords += words.len();
        let pair = |lo: u32, hi: u32| u64::from(lo) | u64::from(hi) << 32;
        let mut at = 0;
        while at < words.len() {
            let Some(count) = packet_dwords(words[at]).filter(|&count| at + count <= words.len()) else {
                self.context.entry(queue).or_default().unknown("malformed or truncated command stream");
                break;
            };
            let (packet, here) = (&words[at..at + count], address + at as u64 * 4);
            let opcode = (packet[0] >> 8) & 0xff;
            let registers = RegisterMemory { memory, written: &self.memory_written };
            self.context.entry(queue).or_default().packet(packet, &registers);
            match opcode {
                NOP if count >= 2 => {
                    let text = || {
                        let bytes: Vec<u8> = packet[2..].iter().flat_map(|word| word.to_le_bytes()).take_while(|&byte| byte != 0).collect();
                        String::from_utf8_lossy(&bytes).into_owned()
                    };
                    match (packet[0] >> 2) & 0x3f {
                        11 => push(self, here, count, Kind::Push(text())),
                        12 => push(self, here, count, Kind::Pop),
                        _ => {}
                    }
                }
                SET_SH_REG if count >= 3 => {
                    let sh = self.sh.entry(queue).or_default();
                    for (place, &value) in packet[2..].iter().enumerate() {
                        sh.insert((packet[1] & 0xffff) + place as u32, value);
                    }
                }
                // A direct address and offset-and-data pairs, as the driver loads register tables.
                LOAD_SH_REG_INDEX if count >= 5 && packet[1] & 3 == 0 && packet[3] >> 31 != 0 => {
                    let pairs = (packet[4] & 0x3fff) as usize;
                    if let Some(table) = memory.words(pair(packet[1] & !3, packet[2]), pairs * 2) {
                        let sh = self.sh.entry(queue).or_default();
                        for pair in table.chunks_exact(2) {
                            sh.insert(pair[0] & 0xffff, pair[1]);
                        }
                    }
                }
                DISPATCH_DIRECT | DISPATCH_INDIRECT => {
                    push(self, here, count, Kind::Dispatch);
                    let event = self.events.last_mut().expect("just pushed");
                    event.recorded_at = recorded_command(&words[..at], self.breadcrumbs, self.gfx12);
                    event.command_words = packet.to_vec();
                }
                opcode if DRAWS.contains(&opcode) => {
                    push(self, here, count, Kind::Draw);
                    let event = self.events.last_mut().expect("just pushed");
                    event.recorded_at = recorded_command(&words[..at], self.breadcrumbs, self.gfx12);
                    event.command_words = packet.to_vec();
                }
                INDIRECT_BUFFER if count >= 4 => {
                    let (target, size) = (pair(packet[1] & !3, packet[2]), packet[3] & 0xf_ffff);
                    if packet[3] & CHAIN != 0 {
                        // The segment goes on there; nothing after the chain here runs.
                        (address, dwords) = (target, size);
                        continue 'segments;
                    }
                    self.walk(memory, batch, queue, target, size, depth + 1);
                }
                WAIT_REG_MEM if count >= 7 && packet[1] & 0x10 != 0 => {
                    let wait = Wait { address: pair(packet[2] & !3, packet[3]), reference: u64::from(packet[4]), mask: u64::from(packet[5]), function: packet[1] & 7, wide: false };
                    push(self, here, count, Kind::Wait(wait));
                }
                WAIT_REG_MEM64 if count >= 9 && packet[1] & 0x10 != 0 => {
                    let wait = Wait { address: pair(packet[2] & !3, packet[3]), reference: pair(packet[4], packet[5]), mask: pair(packet[6], packet[7]), function: packet[1] & 7, wide: true };
                    push(self, here, count, Kind::Wait(wait));
                }
                ATOMIC_MEM if count >= 9 => {
                    let target = pair(packet[2], packet[3]);
                    if (packet[1] >> 8) & 0xf == 1 {
                        // LOOP_UNTIL_COMPARE_SATISFIED: memory must hold the compare value first.
                        let wait = Wait { address: target, reference: u64::from(packet[6]), mask: u64::from(u32::MAX), function: 3, wide: false };
                        push(self, here, count, Kind::Claim(wait));
                    }
                    push(self, here, count, Kind::Write(target, None));
                }
                // DST_SEL of memory, written at once or through the caches: the dwords it carries.
                WRITE_DATA if count >= 4 && matches!((packet[1] >> 8) & 0xf, 1 | 2 | 5) => {
                    for (place, &value) in packet[4..].iter().enumerate() {
                        push(self, here, count, Kind::Write(pair(packet[2], packet[3]) + place as u64 * 4, Some(value)));
                    }
                }
                COPY_DATA if count >= 6 && matches!((packet[1] >> 8) & 0xf, 1 | 2 | 5) => {
                    // SRC_SEL 9: the GPU clock.
                    if packet[1] & 0xf == 9 {
                        push(self, here, count, Kind::Stamp(pair(packet[4], packet[5])));
                    }
                    push(self, here, count, Kind::Write(pair(packet[4], packet[5]), None));
                    push(self, here, count, Kind::Write(pair(packet[4], packet[5]) + 4, None));
                }
                // DATA_SEL 1 and 2 send the 32 or 64 bits the packet carries; the others a clock or a counter.
                EVENT_WRITE_EOP if count >= 6 => {
                    let (target, select) = (pair(packet[2] & !3, packet[3] & 0xffff), packet[3] >> 29);
                    if select == 3 {
                        push(self, here, count, Kind::Stamp(target));
                    }
                    push(self, here, count, Kind::Write(target, (select == 1 || select == 2).then_some(packet[4])));
                    push(self, here, count, Kind::Write(target + 4, (select == 2).then_some(packet[5])));
                }
                RELEASE_MEM if count >= 8 => {
                    let (target, select) = (pair(packet[3] & !3, packet[4]), packet[2] >> 29);
                    // DATA_SEL 3: the GPU clock when the work before it is done.
                    if select == 3 {
                        push(self, here, count, Kind::Stamp(target));
                    }
                    push(self, here, count, Kind::Barrier(format!("release 0x{:x}{}", packet[1] & 0x3f, release_names(packet[1]))));
                    push(self, here, count, Kind::Write(target, (select == 1 || select == 2).then_some(packet[5])));
                    push(self, here, count, Kind::Write(target + 4, (select == 2).then_some(packet[6])));
                }
                ACQUIRE_MEM if count >= 8 => push(self, here, count, Kind::Barrier(format!("acquire{}", gcr_names(packet[7])))),
                EVENT_WRITE if count >= 2 => {
                    let name = match packet[1] & 0x3f {
                        0x07 => "CS_PARTIAL_FLUSH".to_string(),
                        0x10 => "VS_PARTIAL_FLUSH".to_string(),
                        0x14 => "PS_PARTIAL_FLUSH".to_string(),
                        other => format!("event 0x{other:x}"),
                    };
                    push(self, here, count, Kind::Barrier(name));
                }
                // DST_SEL of memory (0, or 3 through the caches); 1 is the GDS.
                DMA_DATA if count >= 7 && matches!((packet[1] >> 20) & 3, 0 | 3) => {
                    self.written(pair(packet[4], packet[5]), u64::from(packet[6] & 0x3ff_ffff));
                    for place in 0..(u64::from(packet[6] & 0x3ff_ffff).div_ceil(4)).min(16) {
                        push(self, here, count, Kind::Write(pair(packet[4], packet[5]) + place * 4, None));
                    }
                }
                _ => {}
            }
            at += count;
        }
        return;
        }
        self.context.entry(queue).or_default().unknown("command chain exceeds the segment limit");
        push(self, address, 0, Kind::Missing(dwords));
    }

    /// GPU memory effects are not executed by this diagnostic. A later register LOAD from
    /// these bytes is unknown, rather than the snapshot's end-of-frame contents.
    fn written(&mut self, address: u64, bytes: u64) {
        let Some(mut end) = address.checked_add(bytes).filter(|_| bytes != 0) else { return };
        let mut start = address;
        let lower = self.memory_written.range(..=address).next_back().map_or(address, |(&first, _)| first);
        let overlaps: Vec<_> = self.memory_written.range(lower..=end)
            .filter(|(_, &last)| last >= address).map(|(&first, &last)| (first, last)).collect();
        for (first, last) in overlaps {
            self.memory_written.remove(&first);
            start = start.min(first);
            end = end.max(last);
        }
        self.memory_written.insert(start, end);
    }

    /// Every execution occurrence is a candidate. A source copied or called more than once
    /// cannot be resolved by choosing the newest batch or a nearby packet.
    pub fn command_candidates(&self, address: u64) -> Vec<&Event> {
        self.events.iter().filter(|event| event.work.is_some()
            && (event.address == address || event.recorded_at == Some(address))).collect()
    }

    /// The waits and claims on memory, each with whether a packet of the frame can end it: one
    /// that writes its dword with a value that satisfies it, or with a value the packet does not
    /// carry. (A 64-bit wait: any write to either dword.)
    pub fn waits(&self) -> Vec<(&Event, Wait, bool)> {
        let mut written: std::collections::HashMap<u64, Vec<Option<u32>>> = std::collections::HashMap::new();
        for event in &self.events {
            if let Kind::Write(address, value) = event.kind {
                written.entry(address).or_default().push(value);
            }
        }
        self.events
            .iter()
            .filter_map(|event| match event.kind {
                Kind::Wait(wait) | Kind::Claim(wait) => {
                    let ends = |address: u64, wide: bool| written.get(&address).is_some_and(|values| values.iter().any(|value| wide || value.is_none_or(|value| wait.satisfied(u64::from(value)))));
                    Some((event, wait, ends(wait.address, wait.wide) || (wait.wide && ends(wait.address + 4, true))))
                }
                _ => None,
            })
            .collect()
    }
}

/// The caches a gfx11 ACQUIRE_MEM's GCR_CNTL acts on.
fn gcr_names(gcr: u32) -> String {
    let mut names = String::new();
    for (bit, name) in [(0, "GLI"), (4, "GLM_WB"), (5, "GLM_INV"), (6, "GLK_WB"), (7, "GLK_INV"), (8, "GLV_INV"), (9, "GL1_INV"), (13, "GL2_DISCARD"), (14, "GL2_INV"), (15, "GL2_WB")] {
        let set = if bit == 0 { gcr & 3 != 0 } else { gcr >> bit & 1 != 0 };
        if set {
            names += " ";
            names += name;
        }
    }
    names
}

/// The caches a gfx11 RELEASE_MEM's dword 1 acts on (RELEASE_MEM_OP).
fn release_names(op: u32) -> String {
    let mut names = String::new();
    for (bit, name) in [(12, "GLM_WB"), (13, "GLM_INV"), (14, "GLV_INV"), (15, "GL1_INV"), (19, "GL2_DISCARD"), (20, "GL2_INV"), (21, "GL2_WB")] {
        if op >> bit & 1 != 0 {
            names += " ";
            names += name;
        }
    }
    names
}

/// The NOP that takes the place of a packet of `dwords`: the CP skips its body.
pub fn nop_header(dwords: usize) -> u32 {
    0xc000_0000 | ((dwords as u32 - 2) << 16) | (NOP << 8)
}

#[cfg(test)]
#[path = "../../../tests/agc_player/context.rs"]
mod context_tests;
