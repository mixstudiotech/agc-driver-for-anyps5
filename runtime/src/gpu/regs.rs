//! gfx11.5 register offsets for queue initialization, defaults, and hardware tests.

use crate::ir::RegisterBank;

/// The first register of a host write, identified by bank and dword offset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostRegister {
    pub bank: RegisterBank,
    /// Dword offset of element 0 within its bank (the SET_*_REG offset).
    pub dword: u32,
}

impl HostRegister {
    pub(crate) const fn new(byte: u32) -> Self {
        let (bank, base) = if byte >= 0x3_0000 {
            (RegisterBank::UserConfig, 0x3_0000)
        } else if byte >= 0x2_8000 {
            (RegisterBank::Context, 0x2_8000)
        } else {
            (RegisterBank::Shader, 0xb000)
        };
        Self {
            bank,
            dword: (byte - base) / 4,
        }
    }
}

macro_rules! host_registers {
    ($($name:ident = $byte:literal;)*) => {
        $(pub const $name: HostRegister = HostRegister::new($byte);)*
    };
}

host_registers! {
    // SH: pixel stage.
    SPI_SHADER_PGM_RSRC4_PS = 0xb004;
    SPI_SHADER_PGM_RSRC3_PS = 0xb01c;
    SPI_SHADER_PGM_LO_PS = 0xb020;
    SPI_SHADER_PGM_HI_PS = 0xb024;
    SPI_SHADER_USER_DATA_PS = 0xb030;
    SPI_SHADER_REQ_CTRL_PS = 0xb0c0;
    SPI_SHADER_USER_ACCUM_PS = 0xb0c8;
    // SH: merged ES/GS (NGG) stage. On gfx11, PGM_LO/HI_GS load the wave's s[0:1] user-data
    // pointer; the program address is PGM_LO/HI_ES.
    SPI_SHADER_PGM_RSRC4_GS = 0xb204;
    SPI_SHADER_PGM_RSRC3_GS = 0xb21c;
    SPI_SHADER_PGM_LO_GS = 0xb220;
    SPI_SHADER_USER_ACCUM_ESGS = 0xb2c8;
    SPI_SHADER_PGM_HI_ES = 0xb324;
    // SH: merged LS/HS stage (PGM_LO/HI_HS are the HS s[0:1] pointer on gfx11).
    SPI_SHADER_PGM_RSRC4_HS = 0xb404;
    SPI_SHADER_PGM_RSRC3_HS = 0xb41c;
    SPI_SHADER_PGM_LO_HS = 0xb420;
    SPI_SHADER_USER_ACCUM_LSHS = 0xb4c8;
    SPI_SHADER_PGM_HI_LS = 0xb524;
    // SH: compute.
    COMPUTE_START = 0xb810;
    COMPUTE_NUM_THREAD = 0xb81c;
    COMPUTE_PGM_LO = 0xb830;
    COMPUTE_PGM_HI = 0xb834;
    COMPUTE_DISPATCH_SCRATCH_BASE_LO = 0xb840;
    COMPUTE_PGM_RSRC1 = 0xb848;
    COMPUTE_PGM_RSRC2 = 0xb84c;
    COMPUTE_RESOURCE_LIMITS = 0xb854;
    COMPUTE_STATIC_THREAD_MGMT_SE0 = 0xb858;
    COMPUTE_TMPRING_SIZE = 0xb860;
    COMPUTE_STATIC_THREAD_MGMT_SE2 = 0xb864;
    COMPUTE_USER_ACCUM = 0xb890;
    COMPUTE_PGM_RSRC3 = 0xb8a0;
    COMPUTE_STATIC_THREAD_MGMT_SE4 = 0xb8ac;
    COMPUTE_DISPATCH_INTERLEAVE = 0xb8bc;
    COMPUTE_USER_DATA = 0xb900;
    COMPUTE_DISPATCH_TUNNEL = 0xb9f4;
    // Context: depth/stencil.
    DB_RENDER_CONTROL = 0x28000;
    DB_COUNT_CONTROL = 0x28004;
    PA_SC_SCREEN_SCISSOR_TL = 0x28030;
    DB_Z_INFO = 0x28040;
    DB_STENCIL_INFO = 0x28044;
    DB_RMI_L2_CACHE_CONTROL = 0x2807c;
    TA_BC_BASE_ADDR = 0x28080;
    // Context: scan converter, scissors and viewports.
    PA_SC_EDGERULE = 0x28230;
    CB_TARGET_MASK = 0x28238;
    PA_SC_GENERIC_SCISSOR_TL = 0x28240;
    PA_SC_VPORT_ZMIN = 0x282d0;
    PA_SC_TILE_STEERING_OVERRIDE = 0x2835c;
    PA_SC_VRS_OVERRIDE_CNTL = 0x283d0;
    PA_SC_VRS_RATE_CACHE_CNTL = 0x283e4;
    CB_RMI_GL2_CACHE_CONTROL = 0x28410;
    CB_BLEND_RED = 0x28414;
    CB_COVERAGE_OUT_CONTROL = 0x28428;
    PA_CL_VPORT_XSCALE = 0x2843c;
    PA_RATE_CNTL = 0x28620;
    // Context: shader interface.
    SPI_INTERP_CONTROL_0 = 0x286d4;
    SPI_BARYC_SSAA_CNTL = 0x286dc;
    SPI_BARYC_CNTL = 0x286e0;
    SPI_TMPRING_SIZE = 0x286e8;
    SPI_GFX_SCRATCH_BASE_LO = 0x286ec;
    SPI_GFX_SCRATCH_BASE_HI = 0x286f0;
    SPI_SHADER_IDX_FORMAT = 0x28708;
    SPI_SHADER_POS_FORMAT = 0x2870c;
    SX_PS_DOWNCONVERT_CONTROL = 0x28750;
    SX_PS_DOWNCONVERT = 0x28754;
    SX_BLEND_OPT_EPSILON = 0x28758;
    SX_BLEND_OPT_CONTROL = 0x2875c;
    PA_CL_POINT_X_RAD = 0x287d4;
    GE_MAX_OUTPUT_PER_SUBGROUP = 0x287fc;
    DB_DEPTH_CONTROL = 0x28800;
    PA_CL_VTE_CNTL = 0x28818;
    PA_CL_NANINF_CNTL = 0x28820;
    PA_SU_LINE_STIPPLE_SCALE = 0x28828;
    PA_SU_PRIM_FILTER_CNTL = 0x2882c;
    PA_SU_SMALL_PRIM_FILTER_CNTL = 0x28830;
    PA_CL_NGG_CNTL = 0x28838;
    PA_SU_OVER_RASTERIZATION_CNTL = 0x2883c;
    PA_CL_VRS_CNTL = 0x28848;
    PA_SU_POINT_SIZE = 0x28a00;
    PA_SU_LINE_CNTL = 0x28a08;
    PA_SC_LINE_STIPPLE = 0x28a0c;
    VGT_HOS_MAX_TESS_LEVEL = 0x28a18;
    PA_SC_MODE_CNTL_1 = 0x28a4c;
    VGT_ENHANCE = 0x28a50;
    VGT_PRIMITIVEID_EN = 0x28a84;
    VGT_PRIMITIVEID_RESET = 0x28a8c;
    VGT_DRAW_PAYLOAD_CNTL = 0x28a98;
    VGT_ESGS_RING_ITEMSIZE = 0x28aac;
    VGT_REUSE_OFF = 0x28ab4;
    DB_HTILE_SURFACE = 0x28abc;
    GE_NGG_SUBGRP_CNTL = 0x28b4c;
    VGT_TESS_DISTRIBUTION = 0x28b50;
    VGT_SHADER_STAGES_EN = 0x28b54;
    VGT_GS_INSTANCE_CNT = 0x28b90;
    PA_SC_CENTROID_PRIORITY_0 = 0x28bd4;
    PA_SC_CENTROID_PRIORITY_1 = 0x28bd8;
    PA_SC_LINE_CNTL = 0x28bdc;
    PA_SU_VTX_CNTL = 0x28be4;
    PA_CL_GB_VERT_CLIP_ADJ = 0x28be8;
    PA_CL_GB_VERT_DISC_ADJ = 0x28bec;
    PA_CL_GB_HORZ_CLIP_ADJ = 0x28bf0;
    PA_CL_GB_HORZ_DISC_ADJ = 0x28bf4;
    PA_SC_SHADER_CONTROL = 0x28c40;
    PA_SC_BINNER_CNTL_0 = 0x28c44;
    PA_SC_BINNER_CNTL_1 = 0x28c48;
    PA_SC_NGG_MODE_CNTL = 0x28c50;
    PA_SC_BINNER_CNTL_2 = 0x28c54;
    // Context: color targets (gfx11 layout: no PITCH/SLICE/CMASK/FMASK/CLEAR_WORD).
    CB_COLOR_FDCC_CONTROL = 0x28c78;
    CB_COLOR_DCC_BASE = 0x28c94;
    CB_COLOR_DCC_BASE_EXT = 0x28ea0;
    // User config.
    VGT_PRIMITIVE_TYPE = 0x30908;
    GE_MIN_VTX_INDX = 0x30924;
    GE_MULTI_PRIM_IB_RESET_EN = 0x3092c;
    VGT_TF_RING_SIZE = 0x30938;
    GE_MAX_VTX_INDX = 0x30964;
    GE_CNTL = 0x3096c;
    GE_STEREO_CNTL = 0x3097c;
    GE_PC_ALLOC = 0x30980;
    GE_USER_VGPR_EN = 0x30988;
    VGT_GS_OUT_PRIM_TYPE = 0x30998;
    PA_SU_LINE_STIPPLE_VALUE = 0x30a00;
    TA_CS_BC_BASE_ADDR = 0x30e00;
    SPI_GS_THROTTLE_CNTL1 = 0x31110;
}
