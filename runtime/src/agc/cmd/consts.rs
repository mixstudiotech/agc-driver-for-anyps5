//! What the encoders read besides their arguments: process constants fixed when the device
//! opens (PLAN.html §4.1 DeviceConstants), and the layouts of the GPU memory they write into.

use crate::amd::defs::host_map::{self, HostMap};
use crate::gpu::agc::shadow::{ContextStateOp, RegisterShadow};

/// The host GPU generation the encoders write for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostGeneration {
    Gfx115,
    Gfx12,
}

impl HostGeneration {
    pub fn for_isa(isa: shader::TargetIsa) -> Self {
        if isa == shader::TargetIsa::Gfx12 { Self::Gfx12 } else { Self::Gfx115 }
    }

    pub fn acquire_actions(self, actions: u32) -> u32 {
        use crate::amd::defs::pkt3::dwords::GCR_CNTL as G;
        match self {
            Self::Gfx115 => actions,
            Self::Gfx12 => actions & !(G::GL1_INV.mask() | G::GL1_RANGE.mask() | G::GLM_WB.mask() | G::GLM_INV.mask()),
        }
    }

    pub fn release_actions(self, actions: u32) -> u32 {
        use crate::amd::defs::pkt3::dwords::RELEASE_MEM_OP_gfx11 as G;
        match self {
            Self::Gfx115 => actions,
            Self::Gfx12 => actions & !(G::GL1_INV.mask() | G::GLM_WB.mask() | G::GLM_INV.mask()),
        }
    }

    /// The generated register map of this host (`pm4-proc` `host_map`).
    pub fn register_map(self) -> &'static HostMap {
        match self {
            Self::Gfx115 => &host_map::GFX115,
            Self::Gfx12 => &host_map::GFX12,
        }
    }
}

/// The CP draw parameters a graphics queue's restore slot keeps (PLAN §7.6). Their commands
/// write the parameter packet, then a WRITE_DATA (micro engine, memory, write confirm) that copies
/// the same packet into the slot; each batch's preamble runs the slot as an IB2 after a
/// PFP_SYNC_ME (D76).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpParameter {
    /// INDEX_BASE, 3 dwords.
    IndexBase,
    /// INDEX_BUFFER_SIZE, 2 dwords.
    IndexCount,
    /// SET_UCONFIG_REG_INDEX of VGT_INDEX_TYPE with index 2, 3 dwords (D82).
    IndexType,
    /// NUM_INSTANCES, 2 dwords.
    Instances,
    /// SET_BASE of the draw arguments, 4 dwords.
    DrawBase,
    /// SET_BASE of the dispatch arguments (compute shader type), 4 dwords.
    DispatchBase,
    /// SET_PREDICATION, 4 dwords (D75).
    Predication,
}

impl CpParameter {
    pub const ALL: [Self; 7] =
        [Self::IndexBase, Self::IndexCount, Self::IndexType, Self::Instances, Self::DrawBase, Self::DispatchBase, Self::Predication];

    /// Dword offset of the parameter's packet in the slot.
    pub const fn offset(self) -> u32 {
        match self {
            Self::IndexBase => 0,
            Self::IndexCount => 3,
            Self::IndexType => 5,
            Self::Instances => 8,
            Self::DrawBase => 10,
            Self::DispatchBase => 14,
            Self::Predication => 18,
        }
    }

    /// Dwords of the parameter's packet.
    pub const fn dwords(self) -> u32 {
        match self {
            Self::IndexBase | Self::IndexType => 3,
            Self::IndexCount | Self::Instances => 2,
            Self::DrawBase | Self::DispatchBase | Self::Predication => 4,
        }
    }
}

/// Dwords of a restore slot: the seven packets (22 dwords) and two NOP pad dwords.
pub const RESTORE_SLOT_DWORDS: u32 = 24;

/// The display slot for a (video out, buffer) pair. A GPU writer claims it, publishes
/// the mode and argument, then stamps the EOP clock. VideoOut acknowledges the mailbox
/// on delivery and retires a reader after the corresponding presentation.
#[derive(Clone, Copy, Debug)]
pub struct DisplaySlot;

impl DisplaySlot {
    pub const BYTES: u64 = 32;
    /// A GPU writer claims STATE until the CPU has captured its payload and reuse ticket.
    /// READERS is CPU-owned. The rendering wait reads the aligned pair in one 64-bit poll.
    pub const STATE: u64 = 24;
    pub const READERS: u64 = 28;
    pub const MODE: u64 = 4;
    pub const ARGUMENT: u64 = 8;
    pub const TIMESTAMP: u64 = 16;
    pub const FREE: u32 = 0;
    pub const BUSY: u32 = 1;
    /// Video-out ports and buffers per port with a slot.
    pub const OUTPUTS: u32 = 8;
    pub const BUFFERS: u32 = 16;
    pub const SLOTS: usize = (Self::OUTPUTS * (Self::BUFFERS + 2)) as usize;

    /// Ordinary slots retain their addresses. Blank (-1) and black (-2) flips
    /// have a mailbox of their own and no VideoOut buffer reuse ticket.
    pub fn index(output: u32, buffer: i32) -> Option<usize> {
        if output >= Self::OUTPUTS {
            return None;
        }
        let index = match buffer {
            -2 | -1 => Self::OUTPUTS * Self::BUFFERS + output * 2 + (-1 - buffer) as u32,
            n if (0..Self::BUFFERS as i32).contains(&n) => output * Self::BUFFERS + n as u32,
            _ => return None,
        };
        Some(index as usize)
    }

    pub fn output_buffer(slot: usize) -> (u32, i32) {
        let index = slot as u32;
        let ordinary = Self::OUTPUTS * Self::BUFFERS;
        if index < ordinary {
            (index / Self::BUFFERS, (index % Self::BUFFERS) as i32)
        } else {
            let special = index - ordinary;
            (special / 2, -1 - (special % 2) as i32)
        }
    }
}

/// The interrupt block (PLAN §12): what an end of pipe that carries a guest interrupt writes
/// after the title's own write. The context goes first and the GPU clock last, so a stamp that
/// changed says an interrupt executed, and the context beside it is at least as new.
#[derive(Clone, Copy, Debug)]
pub struct InterruptBlock;

impl InterruptBlock {
    pub const BYTES: u64 = 16;
    /// The GPU clock at the last executed interrupt, 8 bytes.
    pub const STAMP: u64 = 0;
    /// The context id of that interrupt, 4 bytes.
    pub const CONTEXT: u64 = 8;
}

/// The process constants of the encoders. Built once when the device opens, read without locks
/// from every recording thread; the offline replay builds them over its own memory.
#[derive(Debug)]
pub struct DeviceConstants {
    pub host: HostGeneration,
    /// Shader engines of the host GPU.
    pub shader_engines: u32,
    /// The host's empty pixel program, which replaces a guest SPI_SHADER_PGM_LO_PS of 0.
    pub null_pixel_program: u64,
    /// SPI_TMPRING_SIZE of graphics work: the driver's scratch budget for every draw.
    pub graphics_tmpring_size: u32,
    /// The buffer that stands in for GDS, 0x20000 bytes.
    pub gds: u64,
    /// The graphics queue's restore slot, [`RESTORE_SLOT_DWORDS`] dwords.
    pub restore_slot: u64,
    /// The ordinary display slots followed by the blank and black slots of each output.
    pub display_slots: u64,
    /// The [`InterruptBlock`] (PLAN §12), 8-byte aligned. 0 when there is none: an interrupt
    /// then publishes nothing.
    pub interrupts: u64,
    /// The breadcrumbs (`APS5_AGC_BREADCRUMBS=1`, PLAN §15): a word of 8 bytes for each of the
    /// graphics, the compute and the queue-neutral commands, then two for every page of
    /// command memory (`HostPackets::breadcrumb`). Every draw and dispatch first writes its own
    /// address there. 0 when off.
    pub breadcrumbs: u64,
    /// The graphics queue's context-state sequences (`gpu::agc::shadow`), by
    /// [`ContextStateOp`] number, inlined by `sceAgcDcbContextStateOp` (PLAN §7.4).
    pub context_ops: [Box<[u32]>; 4],
    /// The register shadow's ResetQueue sequence: every shadowed register back to the queue's
    /// defaults, then the pushed flag cleared (PLAN §7.5).
    pub reset_registers: Box<[u32]>,
}

impl DeviceConstants {
    pub(super) fn is_display_state(&self, address: u64) -> bool {
        self.display_slots != 0 && address.checked_sub(self.display_slots).is_some_and(|offset| {
            offset < DisplaySlot::SLOTS as u64 * DisplaySlot::BYTES && offset % DisplaySlot::BYTES == DisplaySlot::STATE
        })
    }

    /// The address of the display slot of `buffer` on video-out port `video_out`.
    pub fn display_slot(&self, video_out: u32, buffer: i32) -> Option<u64> {
        DisplaySlot::index(video_out, buffer).map(|slot| self.display_slots + slot as u64 * DisplaySlot::BYTES)
    }

    /// The address of `parameter`'s packet in the restore slot.
    pub fn restore(&self, parameter: CpParameter) -> u64 {
        self.restore_slot + u64::from(parameter.offset()) * 4
    }

    /// The context-state and reset sequences of `shadow`, as [`Self::context_ops`] and
    /// [`Self::reset_registers`] keep them.
    pub fn shadow_sequences(shadow: &RegisterShadow) -> ([Box<[u32]>; 4], Box<[u32]>) {
        (ContextStateOp::ALL.map(|op| shadow.context_op(op).into()), shadow.reset_with_pushed().into())
    }
}
