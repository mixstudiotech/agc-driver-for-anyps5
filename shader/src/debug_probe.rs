//! Breakpoints of the shader debugger in a translation (PLAN §15.7, D143, D144, D145).
//!
//! A replay that serves the SDK's Shader Debugger makes a program's translation again with
//! [`crate::ShaderInterface::debug_probe`]. Its waves then count the guest instructions they
//! start, and know who they are ([`header::IDENTITY`]), taken when the wave starts. Before each
//! guest instruction a wave checks whether it stops there: at a breakpoint's instruction (a
//! branch to it too) the first time in a run that its count is in [`DebugProbe::breaks`],
//! anywhere when its count is [`DebugProbe::step_at`]. A wave that stops calls the
//! translation's stop routine, which waits for the wave's memory operations, records the guest's
//! registers as they are before that instruction, and returns: the wave goes on, so a pixel wave
//! still exports and the frame's later work sees what the wave wrote. For the debugger the wave
//! is halted where it was recorded. The replay steps a wave by running the frame again with the
//! wave's next count, which a deterministic replay reaches with the same registers. The
//! followed wave ([`DebugProbe::follow`]) counts from 0, every other wave from [`OTHERS`], so
//! that only the followed wave reaches a step's count. The lowering's `debug_probe` emits all
//! this; this module is the buffer's layout.
//!
//! The probes need no VGPR beyond the guest's, so the translation keeps the VGPR count the
//! draw's or dispatch's registers were set for. The atomic add that claims a record needs one,
//! so v0 waits in a staging place of the wave's own hardware slot (HW_ID1 names one per live
//! wave) and comes back before it is recorded and before the routine returns. Waves past the
//! capacity are not recorded. A program that leaves no SGPRs for the count and the identity
//! still stops at breakpoints, each time a wave comes to one.
//!
//! The buffer:
//! - at 0, a u32: how many waves claimed a record, those past [`DebugProbe::capacity`] included;
//! - from [`STAGING_OFFSET`], [`STAGING_SLOTS`] places of 64 dwords;
//! - from [`RECORDS_OFFSET`], the records, [`RECORD_BYTES`] each: [`HEADER_DWORDS`] of header
//!   ([`header`]), [`SGPR_DWORDS`] for the SGPRs, 64 dwords for each VGPR's lanes, then from
//!   [`LDS_OFFSET`] a compute wave's workgroup LDS, as much as the program allocates.
//!
//! What the record shows is the guest's view, with two exceptions: descriptors the translation
//! converts in place, or the runtime before the dispatch, are in the host's format; and HW_ID1,
//! MODE and STATUS are the host's.

pub const MAGIC: u32 = u32::from_le_bytes(*b"AGCW");
pub const STAGING_OFFSET: u64 = 256;
/// The hardware wave slots: HW_ID1 bits 4:0 (wave), 13:8 (SIMD, WGP) and 20:16 (SA, SE).
pub const STAGING_SLOTS: u64 = 1 << 16;
/// One VGPR's lanes, a staging place and each VGPR of a record: 64 dwords, of which a wave32
/// uses 32.
pub const LANE_BYTES: u64 = 64 * 4;
pub const RECORDS_OFFSET: u64 = STAGING_OFFSET + STAGING_SLOTS * LANE_BYTES;
pub const HEADER_DWORDS: u32 = 64;
/// s0-s105 and room to the next multiple of 64.
pub const SGPR_DWORDS: u32 = 128;
pub const VGPR_OFFSET: u64 = ((HEADER_DWORDS + SGPR_DWORDS) * 4) as u64;
pub const LDS_OFFSET: u64 = VGPR_OFFSET + 256 * LANE_BYTES;
/// The most LDS a workgroup has.
pub const LDS_BYTES: u64 = 64 << 10;
pub const RECORD_BYTES: u64 = LDS_OFFSET + LDS_BYTES;
/// Breakpoints one translation takes.
pub const BREAKPOINTS: usize = 8;
/// Where a wave that is not the followed one starts its count.
pub const OTHERS: u32 = 1 << 31;
/// The mark the stop routine puts on a wave's count: it was recorded in this run, and stops at
/// no breakpoint again. A step's count is matched whole and never has it.
pub const RECORDED: u32 = 1 << 30;
/// A record's count or identity where the program left no SGPRs to keep them.
pub const UNKNOWN: u32 = u32::MAX;

/// The dwords of a record's header.
pub mod header {
    pub const MAGIC: usize = 0;
    /// The guest address of the instruction the wave stopped before, low then high.
    pub const ADDRESS: usize = 1;
    /// The guest's EXEC and VCC, low then high (high 0 in wave32).
    pub const EXEC: usize = 3;
    pub const VCC: usize = 5;
    pub const M0: usize = 7;
    pub const SCC: usize = 8;
    pub const HW_ID1: usize = 9;
    /// SGPRs recorded, VGPRs recorded << 8, wave64 << 24, the stage << [`STAGE_SHIFT`].
    pub const SHAPE: usize = 10;
    pub const STAGE_SHIFT: u32 = 25;
    pub const STAGE_COMPUTE: u32 = 0;
    pub const STAGE_PIXEL: u32 = 1;
    pub const MODE: usize = 11;
    pub const STATUS: usize = 12;
    /// The guest instructions the wave had started.
    pub const EXECUTED: usize = 13;
    /// Who the wave is, as it started: for a compute wave the workgroup's X, Y and Z and lane
    /// 0's thread IDs (x | y << 10 | z << 20); for a pixel wave the hash of its first active
    /// lane's input VGPRs, its `prim_mask` and its EXEC, low then high. Then the user SGPRs'
    /// hash ([`super::user_hash`]): which dispatch or draw, as one program serves several.
    pub const IDENTITY: usize = 14;
    pub const IDENTITY_DWORDS: usize = 5;
    /// [`super::DebugProbe::program`].
    pub const PROGRAM: usize = 19;
    /// The bytes of LDS recorded: a compute program's allocation; 0 for a pixel wave, whose LDS
    /// holds the host's attribute layout rather than the PS5's.
    pub const LDS: usize = 20;
}

/// Where and when a translation's waves stop, and where they are recorded.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct DebugProbe {
    /// GPU address of the buffer, [`Self::bytes`] long.
    pub buffer: u64,
    /// Records the buffer has room for.
    pub capacity: u32,
    /// The breakpoints' guest addresses; 0 for none.
    pub breakpoints: [u64; BREAKPOINTS],
    /// A wave stops at a breakpoint, once in a run, when its count is at least the first and
    /// below the second: `[0, u32::MAX]` every wave, `[n + 1, u32::MAX]` the followed wave after
    /// its stop at count n and every other wave, `[n + 1, OTHERS]` the followed wave alone.
    pub breaks: [u32; 2],
    /// The followed wave's identity ([`header::IDENTITY`]).
    pub follow: Option<[u32; header::IDENTITY_DWORDS]>,
    /// The count at which the followed wave stops, wherever it is: one step.
    pub step_at: Option<u32>,
    /// Recorded with each wave: which translation it ran (the replay's number for it).
    pub program: u32,
}

impl DebugProbe {
    pub fn bytes(capacity: u32) -> u64 {
        RECORDS_OFFSET + u64::from(capacity) * RECORD_BYTES
    }

    /// Whether a wave can stop at `address` as a breakpoint.
    pub fn breaks_at(&self, address: u64) -> bool {
        address != 0 && self.breaks[0] < self.breaks[1] && self.breakpoints.contains(&address)
    }

    /// Whether the waves count and keep their identity: what following a wave needs.
    pub fn follows(&self) -> bool {
        self.follow.is_some() || self.step_at.is_some()
    }

    /// What a translation's first dwords become so that its waves run the translation made
    /// with probes, placed at `to`: `s_mov_b32 s102, lo`, `s_mov_b32 s103, hi`,
    /// `s_setpc_b64 s[102:103]`. The hardware loads no wave's s102 or s103, and the translation
    /// at `to` starts from the same registers. `None` for a target probes are not built for.
    pub fn entry_jump(target: crate::TargetIsa, to: u64) -> Option<[u32; 5]> {
        let (mov, setpc) = match target {
            crate::TargetIsa::Gfx103 => (0x03, 0x20),
            crate::TargetIsa::Gfx11 | crate::TargetIsa::Gfx115 => (0x00, 0x48),
            _ => return None,
        };
        // SOP1: 0b1_0111_1101 in bits 31:23, then SDST, OP and SSRC0 (255: a literal follows).
        let sop1 = |sdst: u32, op: u32, ssrc0: u32| 0xbe80_0000 | sdst << 16 | op << 8 | ssrc0;
        Some([sop1(102, mov, 255), to as u32, sop1(103, mov, 255), (to >> 32) as u32, sop1(0, setpc, 102)])
    }
}

/// The hash of a wave's user SGPRs in its identity, as the probe folds them: FNV-1's multiply,
/// then xor, from 0. A pixel wave's input hash folds its first active lane's inputs the same
/// way.
pub fn user_hash(user: &[u32]) -> u32 {
    user.iter().fold(0, |hash, &value| hash.wrapping_mul(USER_HASH_PRIME) ^ value)
}

pub const USER_HASH_PRIME: u32 = 0x0100_0193;

/// A wave a probe stopped, as its record has it.
#[derive(Clone, Debug)]
pub struct Stopped {
    pub address: u64,
    pub exec: u64,
    pub vcc: u64,
    pub m0: u32,
    pub scc: bool,
    pub hw_id1: u32,
    pub mode: u32,
    pub status: u32,
    pub wave64: bool,
    /// [`header::STAGE_COMPUTE`] or [`header::STAGE_PIXEL`].
    pub stage: u32,
    /// The guest instructions the wave had started, [`UNKNOWN`] where it did not count.
    pub executed: u32,
    pub identity: [u32; header::IDENTITY_DWORDS],
    pub program: u32,
    /// s0 onwards, as many as the program has.
    pub sgprs: Vec<u32>,
    /// v0 onwards, each with a value for every lane of the wave.
    pub vgprs: Vec<Vec<u32>>,
    pub lds: Vec<u8>,
}

impl Stopped {
    /// The record in `bytes` ([`RECORD_BYTES`] from its start); `None` when no probe wrote it.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let word = |at: usize| bytes.get(4 * at..4 * at + 4).map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")));
        let wide = |at: usize| Some(u64::from(word(at)?) | u64::from(word(at + 1)?) << 32);
        if word(header::MAGIC)? != MAGIC {
            return None;
        }
        let shape = word(header::SHAPE)?;
        let wave64 = shape >> 24 & 1 != 0;
        let lanes = if wave64 { 64 } else { 32 };
        let sgprs = (0..(shape & 0xff) as usize).map(|k| word(HEADER_DWORDS as usize + k)).collect::<Option<Vec<u32>>>()?;
        let vgprs = (0..(shape >> 8 & 0xffff).min(256) as usize)
            .map(|v| (0..lanes).map(|lane| word(VGPR_OFFSET as usize / 4 + v * 64 + lane)).collect::<Option<Vec<u32>>>())
            .collect::<Option<Vec<Vec<u32>>>>()?;
        let mut identity = [0; header::IDENTITY_DWORDS];
        for (k, value) in identity.iter_mut().enumerate() {
            *value = word(header::IDENTITY + k)?;
        }
        let lds = u64::from(word(header::LDS)?).min(LDS_BYTES) as usize;
        let lds = bytes.get(LDS_OFFSET as usize..LDS_OFFSET as usize + lds)?.to_vec();
        Some(Self {
            address: wide(header::ADDRESS)?,
            exec: wide(header::EXEC)?,
            vcc: wide(header::VCC)?,
            m0: word(header::M0)?,
            scc: word(header::SCC)? != 0,
            hw_id1: word(header::HW_ID1)?,
            mode: word(header::MODE)?,
            status: word(header::STATUS)?,
            wave64,
            stage: shape >> header::STAGE_SHIFT & 3,
            executed: word(header::EXECUTED)?,
            identity,
            program: word(header::PROGRAM)?,
            sgprs,
            vgprs,
            lds,
        })
    }
}
