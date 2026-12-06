//! Typed AGC commands and the operations that need a live GPU target.
//!
//! The ABI expresses command calls as an [`Op`] for the host encoder. The target opens the
//! device and translates shader objects for it.

use crate::{ir::RegisterBank, Result};

/// The queue family an Agc function records for: `Dcb*` functions graphics, `Acb*` functions
/// asynchronous compute, `Cb*` functions either.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Queue {
    Graphics,
    Compute,
    Any,
}

/// What a guest release writes once its event has happened.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReleaseData {
    None,
    Value32(u32),
    Value64(u64),
    /// The GPU clock, 64 bits.
    Timestamp,
    /// GDS dwords from `offset`.
    Gds { offset: u16, dwords: u16 },
}

/// One end of a guest DMA.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DmaEnd {
    Memory(u64),
    /// A 32-bit pattern (source only).
    Data(u32),
    /// A GDS byte offset.
    Gds(u32),
    /// No destination: the DMA only prefetches its source.
    Nowhere,
}

/// What the runtime does when a submission reaches the command.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Notice {
    /// `sceAgc*SetFlip`: show `buffer` of the video-out port `video_out`.
    Flip { video_out: u32, buffer: i32, mode: u32, argument: i64 },
    /// `sceAgc*WaitUntilSafeForRendering`: what follows waits until `buffer` is off screen.
    WaitFlipDone { video_out: u32, buffer: i32 },
    /// `sceAgc{Acb,Dcb}ResetQueue`: the queue's state back to its defaults.
    ResetQueue { operation: u32, state: u32 },
    /// The first packet of the SDK's context push/pop/clear sequence.
    ContextState { operation: u32, dwords: u32 },
    /// `sceAgc*Rewind`: the command processor waits here until the packet is made valid.
    Rewind { valid: bool },
}

/// Where a guest draw takes its vertices from.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Draw {
    /// `count` indices from `address` (`sceAgcDcbDrawIndex`).
    Indexed { count: u32, address: u64 },
    /// `count` indices from `offset` in the index buffer `IndexBase` set
    /// (`sceAgcDcbDrawIndexOffset`).
    IndexedOffset { offset: u32, count: u32 },
    /// `count` vertices without indices (`sceAgcDcbDrawIndexAuto`).
    Auto { count: u32 },
    /// Arguments at `offset` from the draw indirect base (`sceAgcDcb{DrawIndirect,
    /// DrawIndexIndirect}`).
    Indirect { indexed: bool, offset: u32 },
    /// Up to `count` draws whose arguments start at `offset` from the base, `stride` bytes
    /// apart; the count is read from `count_address` when that is not 0
    /// (`sceAgcDcbDraw{,Index}IndirectMulti`).
    IndirectMulti { indexed: bool, offset: u32, count: u32, count_address: u64, stride: u32 },
}

/// A guest draw modifier (`ShaderDrawModifier`) decoded: the guest SGPRs (shader-bank dwords)
/// that receive the draw's vertex offset, instance offset and draw index.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DrawModifier {
    pub vertex_offset: Option<u32>,
    pub instance_offset: Option<u32>,
    pub draw_index: Option<u32>,
    /// User VGPRs carry the draw parameters (multi draws).
    pub user_vgprs: bool,
    /// DRAW_INITIATOR NOT_EOP: the draw may run together with the next one.
    pub fuse: bool,
}

impl DrawModifier {
    /// The modifier word as the SDK passes it; bits from 33 on are reserved.
    pub fn decode(modifier: u64) -> Option<Self> {
        if modifier >> 33 != 0 {
            return None;
        }
        let word = modifier as u32;
        // Hull-shader pipelines put the parameters in the HS user data, the others in the GS's.
        let base = if matches!(word >> 29, 3 | 5) { 0x10c } else { 0x8c };
        let at = |enabled: u32, shift: u32| (word & enabled != 0).then(|| base + (word >> shift & 0x1f));
        Some(Self {
            vertex_offset: at(1, 9),
            instance_offset: at(4, 19),
            draw_index: at(8, 24),
            user_vgprs: word & 0x10 != 0,
            fuse: modifier & 1 << 32 == 0 && word & 0x100 != 0,
        })
    }
}

/// One Agc command, as the title recorded it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MarkerKind { Set, Push, Pop }

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op<'a> {
    /// `count` dwords the command processor skips (`sceAgc*Nop`); `payload` words, when given,
    /// fill the packet's body (data the title placed in the buffer).
    Nop { dwords: u32, payload: Option<&'a [u32]> },
    /// `count` consecutive guest registers from `offset` (`Set*RegisterRangeDirect`,
    /// `Set*RegisterDirect`). Without `values` the title fills them in the footprint later, from
    /// dword 2 on (`sceAgcGetDataPacketPayloadAddress` type 1).
    SetRegisters { bank: RegisterBank, offset: u32, count: u32, values: Option<&'a [u32]> },
    /// Guest (offset, value) pairs copied into the buffer (`sceAgcCbSet{Sh,Uc}RegistersDirect`).
    SetRegisterPairs { bank: RegisterBank, pairs: &'a [crate::agc::ShaderRegister] },
    /// Guest (offset, value) pairs the GPU reads from `address` when it executes the command
    /// (`Set*RegistersIndirect`).
    SetRegistersIndirect { bank: RegisterBank, address: u64, count: u32 },
    /// A debug marker: `Some(text)` opens a scope, `None` closes the innermost one.
    Marker { text: Option<&'a [u8]>, color: u32, kind: MarkerKind },
    /// `sceAgcDcbGetLodStats`: the report written to `address`, when the GPU gets here (0: none).
    LodStats { address: u64, bytes: u32 },
    Notice(Notice),
    /// Guest ACQUIRE_MEM: the CB/DB flushes of `cb_db` (guest COHER_CNTL bits) and the cache
    /// actions of `gcr` (guest GCR_CNTL) before what follows; `pfp` makes the prefetch parser
    /// wait as well. `ranged` when the guest limited the actions to part of memory.
    Acquire { pfp: bool, cb_db: u32, gcr: u32, ranged: bool, base: u64, size: u64, poll: u32 },
    /// Guest RELEASE_MEM: once `event` has happened, the cache actions of `gcr` (guest
    /// RELEASE_MEM_OP bits 12 to 23), then `data` at `address` and the guest interrupt
    /// `interrupt` with `context`.
    Release { event: u32, gcr: u32, address: u64, data: ReleaseData, interrupt: u32, context: u32, destination: u32, cache_policy: u32 },
    /// Guest EVENT_WRITE of `event`, with `address` for the occlusion dumps.
    Event { event: u32, address: u64 },
    /// Guest WRITE_DATA of `values` to `address` (guest destination select `dst`).
    WriteData { dst: u32, pfp: bool, address: u64, values: &'a [u32], increment: bool, confirm: bool, abi_control: u32 },
    /// Guest COPY_DATA (guest source and destination selects).
    CopyData { src: u32, dst: u32, pfp: bool, source: u64, destination: u64, item64: bool, confirm: bool, abi_control: u32 },
    DmaData { pfp: bool, source: DmaEnd, destination: DmaEnd, bytes: u32, wait_previous: bool, confirm: bool, abi_control: u32 },
    /// Guest ATOMIC_MEM (gfx10 GL2 atomic `op`, `command` 0 to 3).
    AtomicMem { op: u32, command: u32, address: u64, source: u64, compare: u64, interval: u32, abi_control: u32 },
    /// Guest WAIT_REG_MEM on memory: wait until `function(memory & mask, reference)` holds.
    Wait { bits64: bool, function: u32, pfp: bool, address: u64, reference: u64, mask: u64, poll: u32, abi_control: u32 },
    /// Guest COND_WRITE: write `value` to `address` when `function(memory at poll & mask,
    /// reference)` holds.
    CondWrite { function: u32, poll: u64, reference: u32, mask: u32, address: u64, value: u32 },
    /// Guest MEM_SEMAPHORE: signal (`set_one`: write 1, else increment) or wait and decrement.
    Semaphore { address: u64, signal: bool, set_one: bool, abi_control: u32 },
    /// The prefetch parser waits for the micro engine (`sceAgcDcbStallCommandBufferParser`).
    SyncParser,
    /// Continue in the commands at `target` (`chain`), or call them and come back.
    Jump { target: u64, dwords: u32, chain: bool, abi_control: u32 },
    /// Skip the next `dwords` dwords when the 32-bit value at `address` is 0.
    CondExec { address: u64, dwords: u32 },
    IndexBase(u64),
    IndexCount(u32),
    /// Index element size: 0 16-bit, 1 32-bit, 2 8-bit.
    IndexType(u32),
    Instances(u32),
    /// Base of the indirect draw (`dispatch` false) or dispatch arguments.
    IndirectBase { dispatch: bool, address: u64 },
    /// Guest SET_PREDICATION: `operation` (0 clears the predicate), the guest's condition and
    /// wait bits, and the predicate's memory.
    Predication { operation: u32, condition: bool, wait: bool, address: u64 },
    /// A draw packet, using the queue's state already on the GPU.
    Draw { draw: Draw, modifier: DrawModifier },
    /// A compute dispatch of `groups` thread groups; `modifier` is the guest
    /// DISPATCH_INITIATOR (`sceAgcCbDispatch`).
    Dispatch { groups: [u32; 3], modifier: u32 },
    /// A dispatch whose group counts the GPU reads: at `address` (`sceAgcAcbDispatchIndirect`)
    /// or, when `address` is 0, at `offset` from the dispatch indirect base
    /// (`sceAgcDcbDispatchIndirect`).
    DispatchIndirect { address: u64, offset: u32, modifier: u32 },
}

/// The footprint class of a draw (one per draw function).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum DrawKind {
    Indexed,
    IndexedOffset,
    Auto,
    Indirect,
    IndirectMulti,
}

impl Draw {
    pub fn kind(&self) -> DrawKind {
        match self {
            Self::Indexed { .. } => DrawKind::Indexed,
            Self::IndexedOffset { .. } => DrawKind::IndexedOffset,
            Self::Auto { .. } => DrawKind::Auto,
            Self::Indirect { .. } => DrawKind::Indirect,
            Self::IndirectMulti { .. } => DrawKind::IndirectMulti,
        }
    }
}

/// What an op's footprint depends on: the parameters of its `*GetSize` function, or of
/// the call itself for functions without one.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Kind {
    Nop { dwords: u32 },
    SetRegisters { bank: RegisterBank, count: u32 },
    SetRegisterPairs { bank: RegisterBank, count: u32 },
    SetRegistersIndirect { bank: RegisterBank },
    /// A marker push with `text` bytes, or a pop.
    Marker { text: Option<u32> },
    LodStats,
    Flip,
    WaitFlipDone,
    ResetQueue,
    ContextState { dwords: u32 },
    Rewind,
    Acquire,
    Release,
    Event { event: u32 },
    WriteData { dwords: u32 },
    CopyData,
    DmaData,
    AtomicMem,
    Wait { bits64: bool },
    CondWrite,
    Semaphore,
    SyncParser,
    Jump,
    CondExec,
    IndexBase,
    IndexCount,
    IndexType,
    Instances,
    IndirectBase,
    Predication,
    Draw(DrawKind),
    Dispatch,
    DispatchIndirect { compute: bool },
}

impl Op<'_> {
    pub fn kind(&self) -> Kind {
        match *self {
            Self::Nop { dwords, .. } => Kind::Nop { dwords },
            Self::SetRegisters { bank, count, .. } => Kind::SetRegisters { bank, count },
            Self::SetRegisterPairs { bank, pairs } => Kind::SetRegisterPairs { bank, count: pairs.len() as u32 },
            Self::SetRegistersIndirect { bank, .. } => Kind::SetRegistersIndirect { bank },
            Self::Marker { text, .. } => Kind::Marker { text: text.map(|text| text.len() as u32) },
            Self::LodStats { .. } => Kind::LodStats,
            Self::Notice(Notice::Flip { .. }) => Kind::Flip,
            Self::Notice(Notice::WaitFlipDone { .. }) => Kind::WaitFlipDone,
            Self::Notice(Notice::ResetQueue { .. }) => Kind::ResetQueue,
            Self::Notice(Notice::ContextState { dwords, .. }) => Kind::ContextState { dwords },
            Self::Notice(Notice::Rewind { .. }) => Kind::Rewind,
            Self::Acquire { .. } => Kind::Acquire,
            Self::Release { .. } => Kind::Release,
            Self::Event { event, .. } => Kind::Event { event },
            Self::WriteData { values, .. } => Kind::WriteData { dwords: values.len() as u32 },
            Self::CopyData { .. } => Kind::CopyData,
            Self::DmaData { .. } => Kind::DmaData,
            Self::AtomicMem { .. } => Kind::AtomicMem,
            Self::Wait { bits64, .. } => Kind::Wait { bits64 },
            Self::CondWrite { .. } => Kind::CondWrite,
            Self::Semaphore { .. } => Kind::Semaphore,
            Self::SyncParser => Kind::SyncParser,
            Self::Jump { .. } => Kind::Jump,
            Self::CondExec { .. } => Kind::CondExec,
            Self::IndexBase(_) => Kind::IndexBase,
            Self::IndexCount(_) => Kind::IndexCount,
            Self::IndexType(_) => Kind::IndexType,
            Self::Instances(_) => Kind::Instances,
            Self::IndirectBase { .. } => Kind::IndirectBase,
            Self::Predication { .. } => Kind::Predication,
            Self::Draw { draw, .. } => Kind::Draw(draw.kind()),
            Self::Dispatch { .. } => Kind::Dispatch,
            Self::DispatchIndirect { address, .. } => Kind::DispatchIndirect { compute: address != 0 },
        }
    }
}

/// A change to a recorded command (`sceAgc*Patch*`), in the guest's terms; the
/// footprint is where the Agc function that recorded the command returned.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Patch {
    /// The register list of a `Set*RegistersIndirect` (bank checked).
    IndirectAddress { bank: RegisterBank, address: u64 },
    /// Its register count: set, or with `add` increased.
    IndirectCount { bank: RegisterBank, count: u32, add: bool },
    CondExecAddress(u64),
    /// The end of the range a COND_EXEC guards (an address in the buffer).
    CondExecEnd(u64),
    DmaDestination(u64),
    DmaSource(u64),
    JumpTarget { target: u64, dwords: u32 },
    /// A jump's new target and the cache policy the CP fetches it with
    /// (`sceAgcJumpPatchSetTarget_0300`).
    JumpTargetPolicy { target: u64, dwords: u32, policy: u32 },
    ReleaseAddress(u64),
    ReleaseData(u64),
    /// Guest RELEASE_MEM_OP cache actions (bits 12 to 23).
    ReleaseCaches(u32),
    /// The guest end-of-pipe event.
    ReleaseEvent(u32),
    Rewind(bool),
    WaitAddress(u64),
    WaitReference(u64),
    /// The low dword of the mask (`sceAgcWaitRegMemPatchMask`).
    WaitMask(u32),
    WaitFunction(u32),
    WriteDataAddress(u64),
    /// The guest destination select; `compute` for the async encoding.
    WriteDataDestination { dst: u32, compute: bool },
    /// The cache policy of a WRITE_DATA, which the host does not take: only checked.
    WriteDataCachePolicy(u32),
    /// Guest ACQUIRE_MEM engine: 0 the prefetch parser, 1 the micro engine.
    AcquireEngine(u32),
    /// The command becomes one that does nothing (`sceAgcSetNop`).
    Nop,
    /// The command's work runs only under the predicate (`sceAgcSetPacketPredication`).
    Predicate(bool),
}

/// PIXEL_PIPE_STAT_DUMP: the guest event of an occlusion dump.
pub const EVENT_PIXEL_PIPE_STAT_DUMP: u32 = 0x39;

/// A shader object `sceAgcCreateShader` or `sceAgcFuseShaderHalves` made: the target may
/// translate its program now and put host values into its registers, which the title then writes
/// as they are.
pub struct ShaderObject<'a> {
    /// `ShaderBinaryType`: 0 CS, 1 PS, 2 GS, 3 HS (whole programs; halves are fused first).
    pub kind: u8,
    /// Original ABI-declared immutable shader blob, including embedded constants and trailer.
    pub code_address: u64,
    pub code_bytes: u32,
    /// The constant byte count already contained in `code_bytes`.
    pub embedded_constant_bytes: u32,
    pub sh: &'a mut [crate::agc::ShaderRegister],
    /// Where the title keeps the object's SH registers, which `sh` is published to: a target
    /// that translates the program again later writes the new values there.
    pub sh_address: u64,
    pub cx: &'a mut [crate::agc::ShaderRegister],
    /// The specials' guest-layout GE_CNTL, which `sceAgcCreatePrimState` copies.
    /// Host-only geometry controls are added when the guest value is recorded as PM4.
    pub ge_cntl: Option<&'a mut crate::agc::ShaderRegister>,
    /// The specials' VGT_SHADER_STAGES_EN value, 0 without specials.
    pub stages: u32,
    /// The specials' DISPATCH_INITIATOR bits.
    pub dispatch_modifier: u32,
    pub scratch_bytes_per_lane: u32,
}

/// A GPU target that owns device startup and shader-object translation.
pub trait Target: Send + Sync {
    /// Successfully compiled program variants, available without waiting for compilation.
    fn compiled_shaders(&self) -> u64 { 0 }

    /// Translates a new shader object's program; the default leaves it as it is.
    fn shader_created(&self, shader: ShaderObject<'_>) -> Result<()> {
        let _ = shader;
        Ok(())
    }

    /// A function shader object was made (`ShaderType::kFs`): `code_bytes` of code at
    /// `code_address` that other programs call through a pointer the title hands them when
    /// they run.
    fn function_created(&self, code_address: u64, code_bytes: u32) -> Result<()> {
        let _ = (code_address, code_bytes);
        Ok(())
    }

    /// Opens the GPU this target records for, on the device thread: what runs the title's
    /// submissions.
    fn open(&self, flips: std::sync::Arc<crate::agc::driver::flips::Flips>, arena: std::sync::Arc<crate::agc::driver::anyps5::Anyps5>) -> Result<Box<dyn crate::agc::driver::device::Engine>> {
        let _ = (flips, arena);
        Err(crate::Error::unsupported("this build has no GPU backend for the target"))
    }
}
