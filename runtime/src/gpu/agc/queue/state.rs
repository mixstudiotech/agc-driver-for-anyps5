//! Immutable per-queue PM4 and the graphics queue's GPU-owned state (PLAN §7).

use super::restore::RestoreSlots;
use crate::agc::cmd::{
    regs::{Converted, RegisterConverter},
    DeviceConstants, HostGeneration,
};
use crate::agc::ShaderRegister;
use crate::amd::defs::cp_gfx11::pfp::PFP_SYNC_ME;
use crate::gpu::agc::{
    arena::Range,
    shadow::{RegisterShadow, ShadowLayout},
    Generation,
};
use crate::gpu::packets::{event, gcr, PacketStream};
use crate::gpu::regs as host;
use crate::gpu::state_block::{self, StateBlockConfig};
use crate::ir::RegisterBank;
use crate::{Error, Result};

/// A graphics queue's register shadow and CP restore slot. The device retains their allocations
/// and submits the same preamble at the start of each kernel batch.
#[derive(Debug)]
pub struct GraphicsStateBlock {
    shadow: RegisterShadow,
    restore_slot: RestoreSlots,
    replay: Box<[u32]>,
}

impl GraphicsStateBlock {
    /// Bytes and alignment of the queue's GL2-cached register-state allocation.
    pub fn layout(generation: &Generation) -> ShadowLayout {
        RegisterShadow::direct_layout(generation)
    }

    /// Builds the preamble over the device's mapped register and command-memory allocations.
    ///
    /// # Safety
    ///
    /// The allocations must be live and mapped for the lifetime of the queue. The shadow must
    /// be exclusively available for the constructor to zero.
    pub unsafe fn new(generation: &'static Generation, shadow: Range, restore_slot: Range) -> Result<Self> {
        // SAFETY: the caller supplies both mappings for the lifetime of the block.
        unsafe { Self::create(generation, shadow, restore_slot, None) }
    }

    /// # Safety
    /// Same mapped-allocation requirements as [`Self::new`].
    pub unsafe fn for_gpu(generation: &'static Generation, shadow: Range, restore_slot: Range, config: &StateBlockConfig) -> Result<Self> {
        // SAFETY: the caller provides the mapped storage described in new().
        unsafe { Self::create(generation, shadow, restore_slot, Some(config)) }
    }

    unsafe fn create(generation: &'static Generation, shadow: Range, restore_slot: Range, config: Option<&StateBlockConfig>) -> Result<Self> {
        let gpu = config.map_or(crate::gpu::target::GpuProperties::GFX1151, |c| c.gpu);
        gpu.validate()?;
        if generation.gfx12 != (gpu.host == HostGeneration::Gfx12) {
            return Err(Error::invalid("shadow and device generations differ"));
        }
        let restore_slot = RestoreSlots::new(restore_slot)?;
        let shadow = RegisterShadow::direct(generation, shadow, gpu.render_backend_mask, config.filter(|_| generation.gfx12))?;
        let mut out = PacketStream::for_host(gpu.host, false);
        if std::env::var("APS5_AGC_MAIN_RESTORE").as_deref() == Ok("1") {
            out.extend(shadow.restore_preamble());
            super::super::service_trace(format_args!("graphics MAIN_RESTORE enabled"));
        }
        out.raw_packet(PFP_SYNC_ME::OPCODE, 0, &[0])?;
        restore_slot.call(&mut out)?;
        out.event_write(event::PIPELINESTAT_START, 0)?;
        let replay = out.into_words().into_boxed_slice();
        Ok(Self {
            shadow,
            restore_slot,
            replay,
        })
    }

    /// The shadow for `DeviceConstants::shadow_sequences`.
    pub fn shadow(&self) -> &RegisterShadow {
        &self.shadow
    }

    /// The slot for `DeviceConstants::restore_slot`. Initialize it once the constants exist.
    pub fn restore_slot(&self) -> &RestoreSlots {
        &self.restore_slot
    }

    /// The state-restore IB at the start of every kernel submission, including the first: the
    /// register shadow's loads. It goes in the submission's preamble entry.
    pub fn preamble(&self) -> &[u32] {
        self.shadow.restore_preamble()
    }

    /// What starts the first main IB of every kernel submission: PFP_SYNC_ME, the restore slot
    /// called as an IB2, then PIPELINESTAT_START. Not in the preamble entry: INDEX_BASE set there
    /// does not reach the draws of the main entries after it, while the same packet in a main
    /// entry reaches the next entries and chained IBs (E-idxbase, D85).
    pub fn replay(&self) -> &[u32] {
        &self.replay
    }

    /// The first submission's initialization after its preamble. The GPU stores the resulting
    /// register values in the default image and initializes the context save area.
    pub fn first_batch(
        &self,
        config: &StateBlockConfig,
        consts: &DeviceConstants,
        version: usize,
    ) -> Result<Vec<u32>> {
        let defaults = consts.graphics_default_state(version)?;
        self.shadow.initial_state(config, &defaults)
    }

    /// Keeps independent scratch bases for draws and compute dispatches on the graphics queue.
    pub fn keep_scratch(&self, graphics: u64, compute: u64) -> Result<Vec<u32>> {
        use host::{COMPUTE_DISPATCH_SCRATCH_BASE_LO as CS, SPI_GFX_SCRATCH_BASE_HI as HI, SPI_GFX_SCRATCH_BASE_LO as LO};
        if (graphics | compute) & 0xff != 0 {
            return Err(Error::invalid("scratch base addresses must be 256-byte aligned"));
        }
        self.shadow.keep(&[
            (LO.bank, LO.dword, (graphics >> 8) as u32),
            (HI.bank, HI.dword, (graphics >> 40) as u32),
            (CS.bank, CS.dword, (compute >> 8) as u32),
            (CS.bank, CS.dword + 1, (compute >> 40) as u32),
        ])
    }

    /// Writes the guest uconfig tessellation-ring pairs through the shadow and keeps them in the
    /// default image for subsequent resets.
    pub fn keep(&self, consts: &DeviceConstants, pairs: &[ShaderRegister]) -> Result<Vec<u32>> {
        let converter = RegisterConverter::new(consts);
        let mut writes = Vec::with_capacity(pairs.len());
        for pair in pairs {
            if let Converted::Write {
                bank, dword, value, ..
            } = converter.convert(RegisterBank::UserConfig, pair.offset, pair.value)?
            {
                writes.push((bank, dword, value));
            }
        }
        self.shadow.keep(&writes)
    }
}

/// A compute queue keeps its SH state across submissions. The driver programs its fixed
/// scratch address and CU masks in the preamble and initializes the other defaults once.
#[derive(Debug)]
pub struct ComputeQueueState {
    preamble: Box<[u32]>,
    first_batch: Box<[u32]>,
}

impl ComputeQueueState {
    /// Builds the selected GPU?s MEC streams. The scratch allocation is addressed in 256-byte units,
    /// as in radv's compute scratch setup.
    pub fn new(config: &StateBlockConfig, generation: HostGeneration, scratch_address: u64) -> Result<Self> {
        if generation != config.gpu.host {
            return Err(Error::unsupported(
                "compute queue and state block generations differ",
            ));
        }
        if scratch_address & 0xff != 0 {
            return Err(Error::invalid(
                "the compute scratch address must be 256-byte aligned",
            ));
        }
        let mut first_batch = state_block::build_compute(config)?;
        for (register, value) in generation.compute_sh_defaults() {
            first_batch.set(register, value)?;
        }
        let mut preamble = PacketStream::for_host(generation, true);
        preamble.set_run(
            host::COMPUTE_DISPATCH_SCRATCH_BASE_LO,
            &[(scratch_address >> 8) as u32, (scratch_address >> 40) as u32],
        )?;
        state_block::compute_masks(&mut preamble, &config.gpu)?;
        preamble.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
        preamble.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        Ok(Self {
            preamble: preamble.into_words().into_boxed_slice(),
            first_batch: first_batch.into_words().into_boxed_slice(),
        })
    }

    /// The driver-owned state and cache invalidation at the start of each kernel batch.
    pub fn preamble(&self) -> &[u32] {
        &self.preamble
    }

    /// The additional queue initialization in its first kernel batch.
    pub fn first_batch(&self) -> &[u32] {
        &self.first_batch
    }
}
