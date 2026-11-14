//! The target side of GPUSDP, the protocol Sony's Shader Debugger (PS5ShaderDebugger 10.00.0.8)
//! speaks on DECI5 custom protocol 0x3002D (psdb `analysis/razor-gpu/shader-debugger/
//! gpusdp-protocol.md`, the section numbers below are its), in the replay end.
//!
//! Every message is a 32-byte header (§2.1): magic (`GCmd` from the host, `GRes` or `GNtf` back),
//! the TMAPI process id, a per-process command counter, the payload's bytes, the type (a
//! response is the command plus one), the result (1 is success), two words for logs. The host
//! has one command in flight and matches the answer by order and counter. It reads a header as
//! one unit of exactly 32 bytes and a payload in units of at most 64 KiB, so the channel gets
//! the header and each payload unit as their own writes.
//!
//! What the target says of itself: protocol version 38, an Oberon GPU (the base PS5), overview
//! records in style oberon_v2 (80 bytes), native PS5 code (GenMode 3), and no capabilities yet
//! (no pixel picker, no address watch, no behaviour options, no conditional table, no GDS). The
//! overview has no wave in it until the replay halts some (`Gpusdp::halt`): the waves its
//! breakpoint probes stopped (`shader::debug_probe`), each in a wave slot of the Oberon's in the
//! overview's order, halted by its own `s_trap` (HT 0) at the breakpoint's PC. GET_REG gives the
//! registers their probe recorded, READ_LDS a compute wave's workgroup LDS as its probe recorded
//! it, READ_GDS the GDS (the translation's GDS buffer) as the last run left it. Stepping a wave, resuming all of
//! them and running one are [`Action`]s the replay end takes after the answer: it runs the frame
//! again (`breakpoints::Stops`) and sends a STOP notification for what then stops.

use shader::debug_probe::Stopped;

/// The custom protocol number.
pub const PROTOCOL: u32 = 0x3002D;
/// The magics: a command, a response, a notification.
const COMMAND: u32 = 0x646D_4347;
const RESPONSE: u32 = 0x7365_5247;
const NOTIFICATION: u32 = 0x6674_4E47;
/// STOP_NOTIFICATION (§3.2): the process has waves halted.
const STOP: u32 = 1;
const HEADER: usize = 32;
/// The most bytes the host reads at once.
pub const UNIT: usize = 64 << 10;
/// Results (§3.3).
const SUCCESS: u32 = 1;
const UNSUPPORTED: u32 = 3;
const INVALID: u32 = 5;
const LDS_NOT_AVAILABLE: u32 = 6;
/// Commands (§3.1).
const DEBUG_SUSPEND: u32 = 16;
const GET_GPU_OVERVIEW: u32 = 18;
const DEBUG_RESUME: u32 = 20;
const SINGLE_STEP_WAVEFRONT: u32 = 22;
const GET_REG: u32 = 24;
const READ_LDS: u32 = 28;
const READ_GDS: u32 = 32;
const DEBUG_RESUME_WAVEFRONT: u32 = 46;
/// SINGLE_STEP_WAVEFRONT's answer for a wave that is not halted (§3.3).
const SINGLE_STEP_BEGIN_FAILED: u32 = 14;
const SET_PRECISE_MEMORY_EXCEPTIONS_MODE: u32 = 48;
const GET_PRECISE_MEMORY_EXCEPTIONS_MODE: u32 = 50;
const REGISTERED_RESOURCES_LOCK: u32 = 52;
const REGISTERED_RESOURCES_UNLOCK: u32 = 54;
const REGISTERED_RESOURCES_GET_INFO_LOCATION: u32 = 56;
const HANDSHAKE_TARGET: u32 = 58;
const HANDSHAKE_PROCESS: u32 = 60;
const GET_PROCESS_INFO: u32 = 62;
/// The target's protocol version and hardware (§4.1, §4.5): Oberon, overview style oberon_v2.
const VERSION: u32 = 38;
const OBERON: u32 = 3;
const STYLE_OBERON_V2: u32 = 2;
/// The overview (§6.1): 2 SE × 2 SA × 5 WGP × 4 SIMD × 20 wave slots of 80 bytes, after a
/// 16-byte header, and per SIMD 8 bytes of trailer.
const RECORD: usize = 80;
const RECORDS: usize = 2 * 2 * 5 * 4 * 20;
const TRAILER: usize = 2 * 2 * 5 * 4 * 8;
/// Native PS5 code (§4.3).
const GEN2: u32 = 3;
/// The WGP configuration (§5.5): valid, and the usual Oberon masks of disabled WGPs: five WGPs
/// in SA 0 of each SE, four in SA 1.
const WGP_CONFIGURATION: [u32; 5] = [1, 0xffe0, 0xfff0, 0xffe0, 0xfff0];
/// STATUS (§5.6): SCC, TRAP_EN (the debugger marks a wave without it "GPU debugging support
/// not enabled"), HALT, VALID.
const STATUS_TRAP_EN: u32 = 1 << 6;
const STATUS_HALT: u32 = 1 << 13;
const STATUS_VALID: u32 = 1 << 16;
/// HW_ID2 (§5.6) of a game's wave (VM 8, not a system wave): a compute wave is ME 1, a pixel
/// wave ME 0 queue 0.
const HW_ID2_GAME: u32 = 8 << 24;
const HW_ID2_COMPUTE: u32 = 1 << 8;
/// IB_STS2 WAVE64 (§5.6).
const IB_STS2_WAVE64: u32 = 1 << 11;
/// GPR_ALLOC (§5.6): SGPR_SIZE for 106 SGPRs, 8 × (13 + 1).
const GPR_ALLOC_SGPRS: u32 = 13 << 24;
/// Register ids (§5.3).
mod register {
    pub const PC: u32 = 0x100100;
    pub const PC_LO: u32 = 0x100101;
    pub const PC_HI: u32 = 0x100102;
    pub const EXEC: u32 = 0x100103;
    pub const EXEC_LO: u32 = 0x100104;
    pub const EXEC_HI: u32 = 0x100105;
    pub const VCC: u32 = 0x100106;
    pub const VCC_LO: u32 = 0x100107;
    pub const VCC_HI: u32 = 0x100108;
    pub const M0: u32 = 0x100109;
    pub const STATUS: u32 = 0x100200;
    pub const MODE: u32 = 0x100201;
    pub const TRAPSTS: u32 = 0x100202;
    pub const HW_ID: u32 = 0x100203;
    pub const GPR_ALLOC: u32 = 0x100204;
    pub const LDS_ALLOC: u32 = 0x100205;
    pub const HW_ID1: u32 = 0x10020A;
    pub const HW_ID2: u32 = 0x10020B;
    pub const IB_STS2: u32 = 0x10020C;
    /// IB_STS, IB_DBG0, INST_DW0/1, IB_DBG1, POPS_PACKER, SCHED_MODE, VGPR_OFFSET,
    /// FLAT_SCRATCH_LO/HI, FLAT_XNACK_MASK: 0 here.
    pub const ZERO: [u32; 11] = [0x100206, 0x100207, 0x100208, 0x100209, 0x10020D, 0x10020E, 0x10020F, 0x100210, 0x100211, 0x100212, 0x100213];
    pub const SGPR: u32 = 0x110000;
    pub const VGPR: u32 = 0x120000;
}

/// What the replay end does after answering a command: run the frame again for it, then tell
/// the host with a STOP notification what stopped.
pub enum Action {
    /// One instruction of the wave with this id, which stood as recorded.
    Step(u32, Stopped),
    /// Every wave on, following the one stepped last.
    Resume(Option<Stopped>),
    /// The wave with this id alone on to its next breakpoint.
    Run(u32, Stopped),
}

/// A wave the replay halted: its id (§5.1), the `s_trap` it stopped at (0 after a step), what its
/// probe recorded.
struct Halted {
    wave: u32,
    trap: u8,
    state: Stopped,
}

impl Halted {
    /// Its slot in the overview's order: SE, SA, WGP, SIMD, wave (§6.1).
    fn record(&self) -> usize {
        let field = |shift: u32, mask: u32| (self.wave >> shift & mask) as usize;
        (((field(20, 1) * 2 + field(16, 1)) * 5 + field(12, 7)) * 4 + field(8, 3)) * 20 + field(0, 0x1f)
    }

    fn pc(&self) -> u64 {
        self.state.address & 0xffff_ffff_ffff
    }

    fn hw_id2(&self) -> u32 {
        HW_ID2_GAME | if self.state.stage == shader::debug_probe::header::STAGE_COMPUTE { HW_ID2_COMPUTE } else { 0 }
    }

    fn status(&self) -> u32 {
        STATUS_VALID | STATUS_HALT | STATUS_TRAP_EN | u32::from(self.state.scc)
    }

    /// HW_ID1 in the PS5's layout (§5.6), from the slot.
    fn hw_id1(&self) -> u32 {
        let field = |shift: u32, mask: u32| self.wave >> shift & mask;
        field(0, 0x1f) | field(8, 3) << 8 | field(12, 7) << 10 | field(16, 1) << 16 | field(20, 1) << 18
    }

    /// The gfx9 HW_ID the client still asks for: wave, SIMD, CU, SH, SE, and ME 1 for compute.
    fn hw_id(&self) -> u32 {
        let field = |shift: u32, mask: u32| self.wave >> shift & mask;
        let me = u32::from(self.state.stage == shader::debug_probe::header::STAGE_COMPUTE);
        field(0, 0xf) | field(8, 3) << 4 | (2 * field(12, 7)) << 8 | field(16, 1) << 12 | field(20, 1) << 13 | me << 30
    }

    /// The value of register `id`, if the wave has one.
    fn register(&self, id: u32) -> Option<Vec<u8>> {
        let state = &self.state;
        let word = |value: u32| Some(value.to_le_bytes().to_vec());
        let wide = |value: u64| Some(value.to_le_bytes().to_vec());
        match id {
            register::PC => wide(self.pc()),
            register::PC_LO => word(self.pc() as u32),
            register::PC_HI => word((self.pc() >> 32) as u32),
            register::EXEC => wide(state.exec),
            register::EXEC_LO => word(state.exec as u32),
            register::EXEC_HI => word((state.exec >> 32) as u32),
            register::VCC => wide(state.vcc),
            register::VCC_LO => word(state.vcc as u32),
            register::VCC_HI => word((state.vcc >> 32) as u32),
            register::M0 => word(state.m0),
            register::STATUS => word(self.status()),
            register::MODE => word(state.mode),
            register::TRAPSTS => word(0),
            register::HW_ID => word(self.hw_id()),
            register::GPR_ALLOC => word(GPR_ALLOC_SGPRS | (state.vgprs.len().max(1).div_ceil(4) as u32 - 1) << 8),
            // LDS_SIZE (bits 20:12) in 256 bytes: what READ_LDS gives.
            register::LDS_ALLOC => word((state.lds.len() as u32 / 256) << 12),
            register::HW_ID1 => word(self.hw_id1()),
            register::HW_ID2 => word(self.hw_id2()),
            register::IB_STS2 => word(if state.wave64 { IB_STS2_WAVE64 } else { 0 }),
            id if register::ZERO.contains(&id) => word(0),
            id if (register::SGPR..register::SGPR + 106).contains(&id) => state.sgprs.get((id - register::SGPR) as usize).and_then(|&value| word(value)),
            id if (register::VGPR..register::VGPR + 256).contains(&id) => {
                state.vgprs.get((id - register::VGPR) as usize).map(|lanes| lanes.iter().flat_map(|lane| lane.to_le_bytes()).collect())
            }
            _ => None,
        }
    }
}

/// A message from the host: its header's fields and the payload.
pub struct Command {
    pub process: u32,
    counter: u32,
    pub kind: u32,
    pub payload: Vec<u8>,
}

/// The host's byte stream, cut into commands, the waves the replay halted, the wave the host
/// stepped last, and the GDS.
#[derive(Default)]
pub struct Gpusdp {
    input: Vec<u8>,
    logged: Vec<u32>,
    halted: Vec<Halted>,
    stepped: Option<u32>,
    /// The GDS as the last run left it; its size is what HANDSHAKE_PROCESS reports (§4.3, +112).
    pub gds: Vec<u8>,
}

impl Gpusdp {
    /// Takes bytes from the channel and gives back the commands they complete.
    pub fn received(&mut self, bytes: &[u8]) -> Vec<Command> {
        self.input.extend_from_slice(bytes);
        let mut commands = Vec::new();
        while self.input.len() >= HEADER {
            let word = |at: usize| u32::from_le_bytes(self.input[at..at + 4].try_into().expect("four bytes"));
            let size = word(12) as usize;
            if self.input.len() < HEADER + size {
                break;
            }
            if word(0) == COMMAND {
                commands.push(Command { process: word(4), counter: word(8), kind: word(16), payload: self.input[HEADER..HEADER + size].to_vec() });
            }
            self.input.drain(..HEADER + size);
        }
        commands
    }

    /// The answer to `command`: its header, then its payload in the units the host reads; and
    /// what the replay end does after sending it.
    pub fn answer(&mut self, command: &Command) -> (Vec<Vec<u8>>, Option<Action>) {
        let word = |at: usize| command.payload.get(at..at + 4).map(|bytes| u32::from_le_bytes(bytes.try_into().expect("four bytes")));
        let wave = word(0);
        let halted = wave.and_then(|wave| self.halted.iter().find(|halted| halted.wave == wave)).map(|halted| (halted.wave, halted.state.clone()));
        let mut action = None;
        let (result, payload) = match command.kind {
            HANDSHAKE_TARGET => (SUCCESS, Self::target()),
            GET_PROCESS_INFO | REGISTERED_RESOURCES_UNLOCK | SET_PRECISE_MEMORY_EXCEPTIONS_MODE => (SUCCESS, Vec::new()),
            HANDSHAKE_PROCESS => (SUCCESS, self.process()),
            // Nothing registered (§6.15): a zero address and size.
            REGISTERED_RESOURCES_LOCK | REGISTERED_RESOURCES_GET_INFO_LOCATION => (SUCCESS, vec![0; 16]),
            GET_PRECISE_MEMORY_EXCEPTIONS_MODE => (SUCCESS, vec![0; 16]),
            GET_GPU_OVERVIEW | DEBUG_SUSPEND => (SUCCESS, self.overview()),
            // Running: the flag 0 says so (§6.3). The halted waves go on, the one stepped last
            // followed.
            DEBUG_RESUME => {
                let followed = self.stepped.and_then(|wave| self.halted.iter().find(|halted| halted.wave == wave)).map(|halted| halted.state.clone());
                self.halted.clear();
                action = Some(Action::Resume(followed));
                (SUCCESS, vec![0; 4])
            }
            // The step's answer carries no overview: the STOP after it does (§6.5).
            SINGLE_STEP_WAVEFRONT => match halted {
                Some((wave, state)) => {
                    self.stepped = Some(wave);
                    action = Some(Action::Step(wave, state));
                    (SUCCESS, Vec::new())
                }
                None => (SINGLE_STEP_BEGIN_FAILED, Vec::new()),
            },
            DEBUG_RESUME_WAVEFRONT => match halted {
                Some((wave, state)) => {
                    self.stepped = Some(wave);
                    action = Some(Action::Run(wave, state));
                    (SUCCESS, Vec::new())
                }
                None => (INVALID, Vec::new()),
            },
            GET_REG => match self.registers(&command.payload) {
                Some(payload) => (SUCCESS, payload),
                None => (INVALID, Vec::new()),
            },
            // §6.7: wave id, offset, size; the bytes, as many as there are.
            READ_LDS => match (halted, word(4), word(8)) {
                (Some((_, state)), Some(offset), Some(size)) if !state.lds.is_empty() => {
                    let start = (offset as usize).min(state.lds.len());
                    (SUCCESS, state.lds[start..(start + size as usize).min(state.lds.len())].to_vec())
                }
                _ => (LDS_NOT_AVAILABLE, Vec::new()),
            },
            // §6.8: offset, size (32-byte aligned); exactly the bytes asked for.
            READ_GDS => match (word(0), word(4)) {
                (Some(offset), Some(size)) if offset as usize + size as usize <= self.gds.len() => {
                    (SUCCESS, self.gds[offset as usize..offset as usize + size as usize].to_vec())
                }
                _ => (INVALID, Vec::new()),
            },
            _ => (UNSUPPORTED, Vec::new()),
        };
        if !self.logged.contains(&command.kind) {
            self.logged.push(command.kind);
            note!("gpusdp command {} ({} bytes) for process {:#x}: result {result}, {} bytes back", command.kind, command.payload.len(), command.process, payload.len());
        }
        let mut header = Vec::with_capacity(HEADER);
        for word in [RESPONSE, command.process, command.counter, payload.len() as u32, command.kind + 1, result, 0, 0xdead_beef] {
            header.extend_from_slice(&word.to_le_bytes());
        }
        (std::iter::once(header).chain(payload.chunks(UNIT).map(<[u8]>::to_vec)).collect(), action)
    }

    pub fn has_halted(&self) -> bool {
        !self.halted.is_empty()
    }

    /// The wave with id `wave` stands as `state` now (with the `s_trap` it stopped at), or, for
    /// `None`, ended.
    pub fn set(&mut self, wave: u32, state: Option<(u8, Stopped)>) {
        match (self.halted.iter().position(|halted| halted.wave == wave), state) {
            (Some(at), Some((trap, state))) => self.halted[at] = Halted { wave, trap, state },
            (Some(at), None) => drop(self.halted.remove(at)),
            (None, _) => {}
        }
    }

    /// HANDSHAKE_TARGET's payload (§4.1): `GHkT`, its size, the version, the hardware, then the
    /// overview's record, wave-section and trailer sizes and its style.
    fn target() -> Vec<u8> {
        let mut payload = vec![0u8; 116];
        let mut put = |at: usize, value: u32| payload[at..at + 4].copy_from_slice(&value.to_le_bytes());
        put(0, 0x546B_4847);
        put(4, 116);
        put(8, VERSION);
        put(16, OBERON);
        put(100, RECORD as u32);
        put(104, (RECORD * RECORDS) as u32);
        put(108, STYLE_OBERON_V2);
        put(112, TRAILER as u32);
        payload
    }

    /// HANDSHAKE_PROCESS's payload (§4.3): `GHkP`, its size, GenMode, no capabilities, the WGP
    /// configuration, no conditional table, no address watch, the GDS's size, no DDID buffer.
    fn process(&self) -> Vec<u8> {
        let mut payload = vec![0u8; 144];
        let mut put = |at: usize, value: u32| payload[at..at + 4].copy_from_slice(&value.to_le_bytes());
        put(0, 0x506B_4847);
        put(4, 144);
        put(16, GEN2);
        for (place, &value) in WGP_CONFIGURATION.iter().enumerate() {
            put(32 + place * 4, value);
        }
        put(112, self.gds.len() as u32);
        payload
    }

    /// Halts `waves` (each with the trap id of its breakpoint), in the Oberon's wave slots in
    /// the overview's order, those of a WGP the configuration disables skipped: the waves of
    /// the run before go on.
    pub fn halt(&mut self, waves: Vec<(u8, Stopped)>) {
        let slots = (0..2u32).flat_map(|se| (0..2u32).flat_map(move |sa| {
            (0..if sa == 0 { 5u32 } else { 4 }).flat_map(move |wgp| (0..4u32).flat_map(move |simd| (0..20u32).map(move |slot| slot | simd << 8 | wgp << 12 | sa << 16 | se << 20 | GEN2 << 28)))
        }));
        self.halted = slots.zip(waves).map(|(wave, (trap, state))| Halted { wave, trap, state }).collect();
        self.stepped = None;
    }

    /// The STOP notification (§3.2) for process `process`: a header and no payload.
    pub fn stop(&self, process: u32) -> Vec<u8> {
        [NOTIFICATION, process, 0, 0, STOP, SUCCESS, 0, 0xdead_beef].iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// GET_GPU_OVERVIEW's payload (§6.1): `GOvw`, the sizes, a record for each wave slot (the
    /// halted waves' filled in), the trailer with each SIMD's wave count and valid slots.
    fn overview(&self) -> Vec<u8> {
        let total = 16 + RECORD * RECORDS + TRAILER;
        let mut payload = vec![0u8; total];
        let put = |payload: &mut Vec<u8>, at: usize, value: u32| payload[at..at + 4].copy_from_slice(&value.to_le_bytes());
        let put_wide = |payload: &mut Vec<u8>, at: usize, value: u64| payload[at..at + 8].copy_from_slice(&value.to_le_bytes());
        for (place, value) in [0x7776_4F47, total as u32, (RECORD * RECORDS) as u32, TRAILER as u32].into_iter().enumerate() {
            put(&mut payload, place * 4, value);
        }
        for wave in &self.halted {
            let at = 16 + wave.record() * RECORD;
            let (mode, status, hw_id1, hw_id2) = (wave.state.mode, wave.status(), wave.hw_id1(), wave.hw_id2());
            put_wide(&mut payload, at, wave.pc() | u64::from(wave.trap) << 48);
            for (offset, value) in [(12, mode), (16, status), (20, hw_id1), (24, hw_id2), (40, wave.state.m0)] {
                put(&mut payload, at + offset, value);
            }
            put_wide(&mut payload, at + 32, u64::MAX);
            put_wide(&mut payload, at + 48, wave.pc());
            for (offset, value) in [(60, mode), (64, status), (68, hw_id1), (72, hw_id2)] {
                put(&mut payload, at + offset, value);
            }
            // The SIMD's SQ_DEBUG_STS_LOCAL (WAVE_LEVEL in bits 9:4) and VALID_AND_IDLE.
            let simd = 16 + RECORD * RECORDS + wave.record() / 20 * 8;
            let level = u32::from_le_bytes(payload[simd..simd + 4].try_into().expect("four bytes")) + (1 << 4);
            let valid = u32::from_le_bytes(payload[simd + 4..simd + 8].try_into().expect("four bytes")) | 1 << (wave.wave & 0x1f);
            put(&mut payload, simd, level);
            put(&mut payload, simd + 4, valid);
        }
        payload
    }

    /// GET_REG's answer (§6.6): the wave id, the count, then for every register asked for its
    /// tag (the id and the value's size class) and value; a register the wave has none of is
    /// size class 0. `None` for a wave not halted.
    fn registers(&self, payload: &[u8]) -> Option<Vec<u8>> {
        let word = |at: usize| payload.get(at..at + 4).map(|bytes| u32::from_le_bytes(bytes.try_into().expect("four bytes")));
        let (wave, count) = (word(0)?, word(4)? as usize);
        let halted = self.halted.iter().find(|halted| halted.wave == wave)?;
        let mut answer = Vec::with_capacity(8 + count * 8);
        answer.extend_from_slice(&wave.to_le_bytes());
        answer.extend_from_slice(&(count as u32).to_le_bytes());
        for k in 0..count {
            let id = word(8 + 4 * k)? & 0x0fff_ffff;
            let value = halted.register(id).unwrap_or_default();
            let class = match value.len() {
                4 => 1,
                8 => 2,
                128 => 3,
                256 => 4,
                _ => 0,
            };
            answer.extend_from_slice(&(id | class << 28).to_le_bytes());
            if class != 0 {
                answer.extend_from_slice(&value);
            }
        }
        Some(answer)
    }
}
