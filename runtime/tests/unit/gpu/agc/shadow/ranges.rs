use super::*;
use crate::amd::defs::gfx12;
use super::super::DMA_MAX_BYTES;
use crate::gpu::agc::shadow::ShadowLayout;

/// Mesa's gfx11 tables (`ac_shadowed_regs.c`): first register and register count. The user-config
/// one also restores GE_USER_VGPR1..3 (0x30970..0x3097c), which join its GE_MAX_VTX_INDX..GE_CNTL
/// and GE_STEREO_CNTL..GE_VRS_RATE ranges (`GUEST_UCONFIG_STATE`).
const MESA_UCONFIG: [(u32, u32); 8] = [
    (0x30908, 1), (0x30924, 3), (0x30934, 4), (0x30964, 3 + 3 + 5), (0x30998, 1), (0x30a00, 2), (0x30e00, 2), (0x31110, 4),
];
const MESA_CONTEXT: [(u32, u32); 60] = [
    (0x28000, 6), (0x2801c, 7), (0x2803c, 10), (0x28068, 8), (0x281e8, 94), (0x283d0, 4), (0x283e4, 1), (0x283f0, 3),
    (0x2840c, 11), (0x2843c, 120), (0x2861c, 2), (0x28644, 33), (0x286cc, 6), (0x286e8, 3), (0x28708, 4), (0x28750, 20),
    (0x287d4, 4), (0x287fc, 14), (0x28838, 5), (0x28a00, 4), (0x28a18, 2), (0x28a48, 3), (0x28a84, 1), (0x28a8c, 1),
    (0x28a98, 1), (0x28aac, 1), (0x28ab4, 1), (0x28abc, 4), (0x28b28, 3), (0x28b38, 1), (0x28b4c, 4), (0x28b6c, 2),
    (0x28b78, 7), (0x28bd4, 33), (0x28c60, 1), (0x28c6c, 4), (0x28c94, 1), (0x28c9c, 1), (0x28ca8, 4), (0x28cd0, 1),
    (0x28cd8, 1), (0x28ce4, 4), (0x28d0c, 1), (0x28d14, 1), (0x28d20, 4), (0x28d48, 1), (0x28d50, 1), (0x28d5c, 4),
    (0x28d84, 1), (0x28d8c, 1), (0x28d98, 4), (0x28dc0, 1), (0x28dc8, 1), (0x28dd4, 4), (0x28dfc, 1), (0x28e04, 1),
    (0x28e10, 4), (0x28e38, 1), (0x28e40, 8), (0x28ea0, 24),
];
const MESA_SH: [(u32, u32); 12] = [
    (0xb004, 1), (0xb018, 38), (0xb0c0, 1), (0xb0c8, 4), (0xb200, 2), (0xb21c, 39), (0xb2c8, 4), (0xb320, 2),
    (0xb400, 2), (0xb41c, 37), (0xb4c8, 4), (0xb520, 2),
];
const MESA_CS_SH: [(u32, u32); 9] = [
    (0xb810, 6), (0xb82c, 5), (0xb840, 4), (0xb854, 6), (0xb878, 1), (0xb890, 5), (0xb8a8, 6), (0xb900, 16),
    (0xb9f4, 1),
];

fn mesa(table: &[(u32, u32)]) -> Vec<RegisterRange> {
    table.iter().map(|&(first, count)| RegisterRange::new(first, count * 4)).collect()
}

fn restores(ranges: &ShadowedRanges, offset: u32) -> bool {
    let bank = match offset {
        0xb000..0xc000 => RegisterBank::Shader,
        0x2_8000..0x3_0000 => RegisterBank::Context,
        _ => RegisterBank::UserConfig,
    };
    ranges.restores(bank, (offset - BankImage::of(bank).base) / 4)
}

#[test]
fn gfx115_ranges_are_mesas_gfx11_tables() {
    assert_eq!(GFX115.uconfig, mesa(&MESA_UCONFIG));
    assert_eq!(GFX115.context, mesa(&MESA_CONTEXT));
    assert_eq!(GFX115.sh, mesa(&MESA_SH));
    assert_eq!(GFX115.cs_sh, mesa(&MESA_CS_SH));
}

/// What Mesa's gfx12 queue preamble programs (`gfx12_init_compute_preamble_state`,
/// `gfx12_init_graphics_preamble_state`, `ac_emit_cp_gfx11_ge_rings`, `radv_emit_graphics`) is
/// restored; what the gfx11 tables leave out, and gfx12's registers of the same kinds, is not.
#[test]
fn gfx12_ranges_restore_the_queue_state_and_nothing_else() {
    let state = [
        gfx12::TA_CS_BC_BASE_ADDR::OFFSET, gfx12::TA_CS_BC_BASE_ADDR_HI::OFFSET, gfx12::COMPUTE_PERFCOUNT_ENABLE::OFFSET,
        gfx12::COMPUTE_PGM_HI::OFFSET, gfx12::COMPUTE_DISPATCH_PKT_ADDR_LO::OFFSET, gfx12::COMPUTE_DISPATCH_PKT_ADDR_HI::OFFSET,
        gfx12::COMPUTE_DESTINATION_EN_SE0::OFFSET, gfx12::COMPUTE_DESTINATION_EN_SE3::OFFSET,
        gfx12::COMPUTE_STATIC_THREAD_MGMT_SE4::OFFSET, gfx12::COMPUTE_STATIC_THREAD_MGMT_SE7::OFFSET,
        gfx12::COMPUTE_STATIC_THREAD_MGMT_SE8::OFFSET, gfx12::COMPUTE_USER_ACCUM_0::OFFSET, gfx12::COMPUTE_USER_ACCUM_3::OFFSET,
        gfx12::COMPUTE_DISPATCH_TUNNEL::OFFSET,
        gfx12::SPI_SHADER_PGM_RSRC3_PS::OFFSET, gfx12::SPI_SHADER_REQ_CTRL_PS::OFFSET, gfx12::SPI_SHADER_USER_ACCUM_PS_0::OFFSET,
        gfx12::SPI_SHADER_USER_ACCUM_PS_3::OFFSET, gfx12::SPI_SHADER_PGM_HI_ES::OFFSET, gfx12::SPI_SHADER_PGM_RSRC3_GS::OFFSET,
        gfx12::SPI_SHADER_USER_ACCUM_ESGS_0::OFFSET, gfx12::SPI_SHADER_USER_ACCUM_ESGS_3::OFFSET, gfx12::SPI_SHADER_PGM_HI_LS::OFFSET,
        gfx12::SPI_SHADER_PGM_RSRC3_HS::OFFSET, gfx12::SPI_SHADER_USER_ACCUM_LSHS_0::OFFSET,
        gfx12::SPI_SHADER_USER_ACCUM_LSHS_3::OFFSET, gfx12::SPI_SHADER_PGM_HI_PS::OFFSET,
        gfx12::DB_GL1_INTERFACE_CONTROL::OFFSET, gfx12::DB_MEM_TEMPORAL::OFFSET, gfx12::DB_VIEWPORT_CONTROL::OFFSET,
        gfx12::DB_SPI_VRS_CENTER_LOCATION::OFFSET, gfx12::TA_BC_BASE_ADDR::OFFSET, gfx12::TA_BC_BASE_ADDR_HI::OFFSET,
        gfx12::DB_STENCIL_OPVAL::OFFSET, gfx12::SC_MEM_TEMPORAL::OFFSET, gfx12::SC_MEM_SPEC_READ::OFFSET,
        gfx12::PA_SC_SCREEN_SCISSOR_TL::OFFSET, gfx12::PA_SC_SCREEN_SCISSOR_BR::OFFSET, gfx12::PA_SC_WINDOW_SCISSOR_TL::OFFSET,
        gfx12::PA_SC_GENERIC_SCISSOR_TL::OFFSET, gfx12::PA_SC_GENERIC_SCISSOR_BR::OFFSET,
        gfx12::PA_SC_SCREEN_EXTENT_CONTROL::OFFSET, gfx12::PA_SC_TILE_STEERING_OVERRIDE::OFFSET, gfx12::PA_SC_VRS_INFO::OFFSET,
        gfx12::CB_RMI_GL2_CACHE_CONTROL::OFFSET, gfx12::SPI_BARYC_SSAA_CNTL::OFFSET, gfx12::SX_PS_DOWNCONVERT_CONTROL::OFFSET,
        gfx12::PA_CL_POINT_X_RAD::OFFSET, gfx12::PA_CL_POINT_CULL_RAD::OFFSET, gfx12::PA_CL_NANINF_CNTL::OFFSET,
        gfx12::PA_SU_LINE_STIPPLE_CNTL::OFFSET, gfx12::PA_SU_LINE_STIPPLE_SCALE::OFFSET,
        gfx12::PA_SU_SMALL_PRIM_FILTER_CNTL::OFFSET, gfx12::PA_SU_OVER_RASTERIZATION_CNTL::OFFSET, gfx12::PA_STEREO_CNTL::OFFSET,
        gfx12::VGT_HOS_MAX_TESS_LEVEL::OFFSET, gfx12::VGT_HOS_MIN_TESS_LEVEL::OFFSET, gfx12::GE_SE_ENHANCE::OFFSET,
        gfx12::GE_IA_ENHANCE::OFFSET, gfx12::GE_WD_ENHANCE::OFFSET, gfx12::VGT_REUSE_OFF::OFFSET,
        gfx12::VGT_DRAW_PAYLOAD_CNTL::OFFSET, gfx12::DB_HTILE_SURFACE::OFFSET, gfx12::VGT_TESS_DISTRIBUTION::OFFSET,
        gfx12::PA_SC_HIS_INFO::OFFSET, gfx12::PA_SC_HISZ_RENDER_OVERRIDE::OFFSET,
        gfx12::PA_SC_BINNER_OUTPUT_TIMEOUT_COUNTER::OFFSET, gfx12::PA_SC_BINNER_CNTL_1::OFFSET, gfx12::PA_SC_BINNER_CNTL_2::OFFSET,
        gfx12::PA_SC_NGG_MODE_CNTL::OFFSET, gfx12::PA_SC_SHADER_CONTROL::OFFSET, gfx12::CB_MEM0_INFO::OFFSET,
        gfx12::CB_MEM7_INFO::OFFSET, gfx12::PA_SU_PRIM_FILTER_CNTL::OFFSET, gfx12::PA_SC_VPORT_ZMIN_0::OFFSET,
        gfx12::PA_SC_VPORT_ZMAX_15::OFFSET, gfx12::PA_SC_EDGERULE::OFFSET, gfx12::PA_CL_NGG_CNTL::OFFSET,
        gfx12::PA_SU_POINT_SIZE::OFFSET, gfx12::PA_SU_POINT_MINMAX::OFFSET, gfx12::SPI_INTERP_CONTROL_0::OFFSET,
        gfx12::PA_SU_VTX_CNTL::OFFSET, gfx12::PA_CL_VTE_CNTL::OFFSET,
        gfx12::GE_MIN_VTX_INDX::OFFSET, gfx12::GE_INDX_OFFSET::OFFSET, gfx12::GE_MULTI_PRIM_IB_RESET_EN::OFFSET,
        gfx12::GE_GS_THROTTLE::OFFSET, gfx12::GE_MAX_VTX_INDX::OFFSET, gfx12::VGT_INSTANCE_BASE_ID::OFFSET,
        gfx12::GE_STEREO_CNTL::OFFSET, gfx12::GE_USER_VGPR_EN::OFFSET, gfx12::VGT_PRIMITIVEID_EN::OFFSET,
        gfx12::VGT_PRIMITIVEID_RESET::OFFSET, gfx12::GE_VRS_RATE::OFFSET, gfx12::PA_SU_LINE_STIPPLE_VALUE::OFFSET,
        gfx12::PA_SC_LINE_STIPPLE_STATE::OFFSET, gfx12::SPI_GRP_LAUNCH_GUARANTEE_ENABLE::OFFSET,
        gfx12::SPI_GRP_LAUNCH_GUARANTEE_CTRL::OFFSET,
    ];
    let not_state = [
        // These are programmed as two explicit runs after the idle wait.
        gfx12::SPI_GS_THROTTLE_CNTL1::OFFSET, gfx12::SPI_GS_THROTTLE_CNTL2::OFFSET,
        gfx12::SPI_ATTRIBUTE_RING_BASE::OFFSET, gfx12::SPI_ATTRIBUTE_RING_SIZE::OFFSET, gfx12::GE_POS_RING_BASE::OFFSET,
        gfx12::GE_POS_RING_SIZE::OFFSET, gfx12::GE_PRIM_RING_BASE::OFFSET, gfx12::GE_PRIM_RING_SIZE::OFFSET,
        gfx12::COMPUTE_DISPATCH_INITIATOR::OFFSET, gfx12::COMPUTE_DIM_X::OFFSET, gfx12::COMPUTE_PRESCALED_DIM_X::OFFSET,
        gfx12::COMPUTE_RESTART_X::OFFSET, gfx12::VGT_DRAW_INITIATOR::OFFSET, gfx12::VGT_EVENT_INITIATOR::OFFSET,
        gfx12::VGT_DMA_BASE::OFFSET, gfx12::CP_CP_PIPEID::OFFSET, gfx12::SPI_SHADER_GS_OUT_CONFIG_PS_GS::OFFSET,
        gfx12::SPI_SHADER_USER_DATA_ADDR_LO_GS::OFFSET, gfx12::SPI_SHADER_REQ_CTRL_ESGS::OFFSET,
        gfx12::GE_GS_ORDERED_ID_BASE::OFFSET, gfx12::SPI_SQG_EVENT_CTL::OFFSET, gfx12::VGT_INDEX_TYPE::OFFSET,
        gfx12::GRBM_GFX_INDEX::OFFSET,
    ];
    let lost: Vec<String> = state.iter().filter(|&&offset| !restores(&GFX12, offset)).map(|offset| format!("0x{offset:x}")).collect();
    assert!(lost.is_empty(), "not restored: {lost:?}");
    let loaded: Vec<String> = not_state.iter().filter(|&&offset| restores(&GFX12, offset)).map(|offset| format!("0x{offset:x}")).collect();
    assert!(loaded.is_empty(), "loaded: {loaded:?}");
}

/// The copies between images move the restored part of each bank in one DMA, and a saved context
/// holds the context part.
#[test]
fn spans_fit_a_copy() {
    assert_eq!(GFX115.span(RegisterBank::Shader), 0..0xa00);
    assert_eq!(GFX115.span(RegisterBank::Context), 0..0xf00);
    assert_eq!(GFX115.span(RegisterBank::UserConfig), 0x900..0x1120);
    for ranges in [&GFX115, &GFX12] {
        for bank in [RegisterBank::Shader, RegisterBank::Context, RegisterBank::UserConfig] {
            let span = ranges.span(bank);
            assert!(span.len() as u32 <= DMA_MAX_BYTES && span.start % COPY_ALIGNMENT == 0, "{bank:?} {span:?}");
            assert!(span.end <= BankImage::of(bank).bytes, "{bank:?} {span:?}");
        }
        assert!(u64::from(ranges.span(RegisterBank::Context).end) <= ShadowLayout::CONTEXT_BYTES);
    }
}
