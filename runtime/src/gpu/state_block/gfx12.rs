//! Navi 4 queue state. See Mesa ac_cmdbuf.c (gfx12_init_graphics_preamble_state)
//! and ac_cmdbuf_cp.c (ac_emit_cp_gfx11_ge_rings). Register offsets come from pm4-proc.
use super::*;
use crate::amd::defs::gfx12;

pub(super) fn graphics(config: &StateBlockConfig, standalone: bool) -> Result<PacketStream> {
    let mut s = PacketStream::for_host(HostGeneration::Gfx12, false);
    s.context_control_no_shadowing()?;
    macro_rules! set {
        ($name:ident, $($value:expr),+ $(,)?) => {
            s.set_run(HostRegister::new(gfx12::$name::OFFSET), &[$($value),+])?
        };
    }

    // SPI sees the union of the two arrays. Per-array masks are programmed separately for CS.
    let mask = config
        .gpu
        .compute_masks
        .iter()
        .fold(0, |all, &pair| all | pair);
    let cu = (mask | (mask >> 16)) & 0xffff;
    // The guest has no GFX12 RSRC4 values. Use the launch fields from RADV
    // radv_shader.c for every program. Leave INST_PREF_SIZE zero: a queue
    // default has no executable length from which to bound a prefetch.
    use gfx12::{SPI_SHADER_PGM_RSRC4_GS as Gs, SPI_SHADER_PGM_RSRC4_HS as Hs, SPI_SHADER_PGM_RSRC4_PS as Ps};
    let ps = Ps::WAVE_LIMIT.put(0x3ff) | Ps::LDS_GROUP_SIZE.put(1);
    let gs = Gs::WAVE_LIMIT.put(0x3ff) | Gs::GLG_FORCE_DISABLE.put(1) | Gs::SPI_SHADER_LATE_ALLOC_GS.put(127);
    let hs = Hs::WAVE_LIMIT.put(0x3ff) | Hs::GLG_FORCE_DISABLE.put(1);
    set!(SPI_SHADER_PGM_RSRC3_PS, cu, ps);
    set!(SPI_SHADER_REQ_CTRL_PS, 7);
    set!(SPI_SHADER_USER_ACCUM_PS_0, 0, 0, 0, 0);
    set!(SPI_SHADER_PGM_HI_ES, 0, 0xffff_fdfd, gs);
    set!(SPI_SHADER_USER_ACCUM_ESGS_0, 0, 0, 0, 0);
    set!(SPI_SHADER_PGM_HI_LS, 0, u32::MAX, hs);
    set!(SPI_SHADER_USER_ACCUM_LSHS_0, 0, 0, 0, 0);
    set!(SPI_SHADER_PGM_HI_PS, 0);

    // Keep regular temporal loads/stores in the CB and DB on this profile.
    set!(DB_GL1_INTERFACE_CONTROL, 0);
    set!(DB_MEM_TEMPORAL, 0);
    set!(DB_VIEWPORT_CONTROL, 0, 0);
    set!(
        TA_BC_BASE_ADDR,
        (config.border_color_address >> 8) as u32,
        (config.border_color_address >> 40) as u32 & 0xff
    );
    set!(DB_STENCIL_OPVAL, 0x101);
    set!(SC_MEM_TEMPORAL, 0, 0x15);
    set!(PA_SC_SCREEN_SCISSOR_TL, 0, u32::MAX);
    set!(PA_SC_WINDOW_OFFSET, 0, 0);
    set!(PA_SC_EDGERULE, 0xaa99_aaaa);
    set!(PA_SC_GENERIC_SCISSOR_TL, 0, u32::MAX);
    set!(
        PA_SC_SCREEN_EXTENT_CONTROL,
        0,
        config.tile_steering_override
    );
    // Disable VRS surface reads/feedback writes and zero all VRS addresses/extents.
    set!(PA_SC_VRS_OVERRIDE_CNTL, 0, 0, 0, 0, 0);
    set!(PA_SC_VRS_RATE_BASE, 0, 0, 0);
    set!(CB_RMI_GL2_CACHE_CONTROL, 0);
    set!(SPI_INTERP_CONTROL_0, 0);
    set!(
        SPI_BARYC_SSAA_CNTL,
        gfx12::SPI_BARYC_SSAA_CNTL::COVERED_CENTROID_IS_CENTER.put(1)
    );
    set!(SX_PS_DOWNCONVERT_CONTROL, 0xff, 0, 0, 0);
    set!(PA_CL_POINT_X_RAD, 0, 0, 0, 0);
    set!(PA_CL_NANINF_CNTL, 0, 0, 0, 0, 0x41);
    set!(
        PA_CL_NGG_CNTL,
        gfx12::PA_CL_NGG_CNTL::VERTEX_REUSE_DEPTH.put(30),
        0,
        gfx12::PA_STEREO_CNTL::STEREO_MODE.put(1)
    );
    set!(PA_CL_VRS_CNTL, 0);
    set!(PA_SC_LINE_STIPPLE, 0);
    set!(VGT_HOS_MAX_TESS_LEVEL, 64f32.to_bits(), 0);
    set!(PA_SC_LINE_STIPPLE_RESET, 2);
    set!(GE_SE_ENHANCE, 0);
    set!(GE_IA_ENHANCE, 0);
    set!(GE_WD_ENHANCE, 0);
    set!(VGT_REUSE_OFF, 0, 0);
    set!(DB_HTILE_SURFACE, 0);
    set!(VGT_TESS_DISTRIBUTION, 0xd880_8080);
    // Disable both HiZ and HiS surfaces and zero their base/size state.
    set!(PA_SC_HIZ_INFO, 0, 0, 0, 0, 0, 0, 0, 0);
    set!(PA_SC_HISZ_CONTROL, 0, 0);
    set!(PA_SC_LINE_CNTL, 0);
    set!(PA_SC_BINNER_OUTPUT_TIMEOUT_COUNTER, 0x800);
    use gfx12::PA_SC_BINNER_CNTL_0 as B;
    set!(
        PA_SC_BINNER_CNTL_0,
        B::BINNING_MODE.put(3)
            | B::BIN_SIZE_X_EXTEND.put(2)
            | B::BIN_SIZE_Y_EXTEND.put(2)
            | B::DISABLE_START_OF_PRIM.put(1)
            | B::FPOVS_PER_BATCH.put(63)
            | B::OPTIMAL_BIN_SELECTION.put(1)
            | B::FLUSH_ON_BINNING_TRANSITION.put(1),
        511 << 16 | 254,
        gfx12::PA_SC_BINNER_CNTL_2::ENABLE_PING_PONG_BIN_ORDER.put(1),
        64
    );
    set!(PA_SC_SHADER_CONTROL, 1, 0);
    use gfx12::CB_COLOR0_FDCC_CONTROL as F;
    let fdcc = F::MAX_UNCOMPRESSED_BLOCK_SIZE.put(1)
        | F::FRAGMENT_COMPRESS_DISABLE.put(1)
        | F::COMPRESSION_MODE.put(2);
    let cb_stride =
        gfx12::CB_COLOR1_FDCC_CONTROL::OFFSET - gfx12::CB_COLOR0_FDCC_CONTROL::OFFSET;
    for slot in 0..8 {
        s.set_run(
            HostRegister::new(gfx12::CB_COLOR0_FDCC_CONTROL::OFFSET + slot * cb_stride),
            &[fdcc],
        )?;
    }
    set!(CB_MEM0_INFO, 0, 0, 0, 0, 0, 0, 0, 0);

    set!(
        GE_MIN_VTX_INDX,
        0,
        0,
        gfx12::GE_MULTI_PRIM_IB_RESET_EN::DISABLE_FOR_AUTO_INDEX.put(1)
    );
    use gfx12::GE_GS_THROTTLE as T;
    set!(
        GE_GS_THROTTLE,
        T::T0.put(1)
            | T::T1.put(4)
            | T::T2.put(3)
            | T::STALL_CYCLES.put(0x40)
            | T::FACTOR1.put(2)
            | T::FACTOR2.put(3)
            | T::NUM_INIT_GRPS.put(0xff)
    );
    set!(GE_MAX_VTX_INDX, u32::MAX, 0);
    set!(GE_STEREO_CNTL, 0, 0);
    set!(VGT_PRIMITIVEID_RESET, 0);
    set!(GE_VRS_RATE, 0);
    set!(PA_SU_LINE_STIPPLE_VALUE, 0, 0);
    use gfx12::{SPI_GRP_LAUNCH_GUARANTEE_CTRL as C, SPI_GRP_LAUNCH_GUARANTEE_ENABLE as E};
    set!(
        SPI_GRP_LAUNCH_GUARANTEE_ENABLE,
        E::ENABLE.put(1)
            | E::GS_ASSIST_EN.put(1)
            | E::MRT_ASSIST_EN.put(1)
            | E::GFX_NUM_LOCK_WGP.put(2)
            | E::CS_NUM_LOCK_WGP.put(2)
            | E::LOCK_PERIOD.put(1)
            | E::LOCK_MAINT_COUNT.put(1),
        C::NUM_MRT_THRESHOLD.put(3)
            | C::GFX_PENDING_THRESHOLD.put(4)
            | C::PRIORITY_LOST_THRESHOLD.put(4)
            | C::ALLOC_SUCCESS_THRESHOLD.put(4)
            | C::CS_WAVE_THRESHOLD_HIGH.put(8)
    );
    if config.occlusion_counters {
        s.pixel_pipe_stat_mask(config.gpu.render_backend_mask)?;
    }
    emit_compute_defaults(&mut s, config)?;
    if standalone {
        s.release_mem_pws_bottom_of_pipe()?;
        s.acquire_mem_pws_wait()?;
        ge_rings(&mut s, config)?;
    }
    emit_cache_invalidate(&mut s)?;
    Ok(s)
}

/// Both groups belong to this queue, independent of the guest's saved state.
/// The caller must wait for idle before writing either group.
pub(crate) fn ge_rings(s: &mut PacketStream, config: &StateBlockConfig) -> Result<()> {
    let ring = config.attribute_ring;
    let layout = RingLayout::new(&config.gpu)?;
    if config.gpu.host != HostGeneration::Gfx12
        || ring.shader_engines != config.gpu.shader_engines
        || ring.bytes_per_se != ATTRIBUTE_RING_BYTES_PER_SE
        || ring.address == 0
        || ring.address & 0xffff != 0
        || ring.address > (1u64 << 48) - u64::from(layout.bytes)
    {
        return Err(Error::invalid(
            "invalid GFX12 GE ring placement or topology",
        ));
    }
    emit_attribute_registers(s, &ring)?;
    // The CP requires all four words in one update, while the GE is idle.
    use gfx12::GE_PRIM_RING_SIZE as P;
    s.set_run(
        HostRegister::new(gfx12::GE_POS_RING_BASE::OFFSET),
        &[
            ((ring.address + u64::from(layout.position_offset)) >> 16) as u32,
            gfx12::GE_POS_RING_SIZE::MEM_SIZE.put(RingLayout::POSITION_PER_SE >> 5),
            ((ring.address + u64::from(layout.primitive_offset)) >> 16) as u32,
            P::MEM_SIZE.put(RingLayout::PRIMITIVE_PER_SE >> 5)
                | P::SCOPE.put(2)
                | P::PAF_TEMPORAL.put(3)
                | P::PAB_TEMPORAL.put(3)
                | P::FORCE_SE_SCOPE.put(1)
                | P::PAB_NOFILL.put(1),
        ],
    )?;
    Ok(())
}
