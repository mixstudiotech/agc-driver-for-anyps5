//! The host PM4 of a snapshot's frame, read from the command memory its stubs chain to: the
//! title's markers, its draws and dispatches, and what it waits for.

use crate::memory::Memory;
use agcdrv::gpu::agc::packet_dwords;
use agcdrv::gpu::agc::snapshot::file::Index;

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
/// SPI_SHADER_PGM_LO_PS, SPI_SHADER_PGM_LO_GS (the NGG vertex program) and COMPUTE_PGM_LO.
pub const PGM_LO_PS: u32 = 0x08;
pub const PGM_LO_GS: u32 = 0x88;
pub const PGM_LO_CS: u32 = 0x20c;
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
    pub dwords: usize,
    pub kind: Kind,
    /// The number of a draw or dispatch among the frame's, from 0.
    pub work: Option<usize>,
    /// A draw's pixel and vertex programs, or a dispatch's program: bits 39:8 of each host
    /// address (0 when the frame never set it).
    pub programs: [u32; 2],
    /// The pixel program's or the dispatch's 16 user-data registers.
    pub user_data: [u32; 16],
    /// The registers of [`DRAW_STATE`] or [`DISPATCH_STATE`] (0 where the frame never set one).
    pub state: [u32; 8],
}

/// The events of a frame, in the order of its batches and of the packets in them.
pub struct Frame {
    pub events: Vec<Event>,
    pub work: usize,
    /// Buffers and dwords walked.
    pub buffers: usize,
    pub dwords: usize,
    /// The SH registers each queue last set, as far as the frame sets them.
    sh: std::collections::HashMap<agcdrv::gpu::agc::snapshot::file::QueueId, std::collections::HashMap<u32, u32>>,
}

impl Frame {
    /// Reads the frame's command memory as each batch had it: the snapshot's memory is the end
    /// of the frame, when a title may already record its next frame into buffers it reuses, so
    /// the words a batch kept go back first. The memory is left that way; a run puts it back.
    pub fn read(index: &Index, memory: &Memory) -> Self {
        let mut frame = Self { events: Vec::new(), work: 0, buffers: 0, dwords: 0, sh: Default::default() };
        for (batch, kept) in index.batches.iter().enumerate() {
            for (address, words) in &kept.buffers {
                memory.write_words(*address, words);
            }
            for &(address, dwords) in &kept.stubs {
                frame.walk(memory, batch, kept.queue, address, dwords, 0);
            }
        }
        frame
    }

    /// Walks a buffer and the segments it chains to, in order; an IB2 it calls, where it calls it.
    fn walk(&mut self, memory: &Memory, batch: usize, queue: agcdrv::gpu::agc::snapshot::file::QueueId, address: u64, dwords: u32, depth: usize) {
        let push = |frame: &mut Self, at: u64, dwords: usize, kind: Kind| {
            let work = matches!(kind, Kind::Draw | Kind::Dispatch).then(|| {
                frame.work += 1;
                frame.work - 1
            });
            let sh = frame.sh.get(&queue);
            let register = |offset: u32| sh.and_then(|sh| sh.get(&offset)).copied().unwrap_or(0);
            let programs = match kind {
                Kind::Draw => [register(PGM_LO_PS), register(PGM_LO_GS)],
                Kind::Dispatch => [register(PGM_LO_CS), 0],
                _ => [0, 0],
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
            frame.events.push(Event { batch, address: at, dwords, kind, work, programs, user_data, state });
        };
        let (mut address, mut dwords) = (address, dwords);
        'segments: for _ in 0..MAX_SEGMENTS {
        let Some(words) = memory.words(address, dwords as usize).filter(|_| depth < MAX_DEPTH) else {
            push(self, address, 0, Kind::Missing(dwords));
            return;
        };
        self.buffers += 1;
        self.dwords += words.len();
        let pair = |lo: u32, hi: u32| u64::from(lo) | u64::from(hi) << 32;
        let mut at = 0;
        while at < words.len() {
            let Some(count) = packet_dwords(words[at]).filter(|&count| at + count <= words.len()) else { break };
            let (packet, here) = (&words[at..at + count], address + at as u64 * 4);
            let opcode = (packet[0] >> 8) & 0xff;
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
                DISPATCH_DIRECT | DISPATCH_INDIRECT => push(self, here, count, Kind::Dispatch),
                opcode if DRAWS.contains(&opcode) => push(self, here, count, Kind::Draw),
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
        push(self, address, 0, Kind::Missing(dwords));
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
