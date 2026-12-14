//! Single-register field rules for the generated host map (PLAN §6.2).

use super::{regs::RegisterConverter, DeviceConstants};
use crate::amd::defs::{gfx10, gfx115, gfx12, host_map::PureHook, Field};
use crate::gpu::agc::fields;

impl RegisterConverter<'_> {
    /// Applies a hook using only the incoming word and the device constants.
    pub(super) fn apply_hook(
        hook: PureHook,
        value: u32,
        consts: &DeviceConstants,
    ) -> Result<Option<u32>, &'static str> {
        use PureHook::*;

        let is_gfx12 = consts.host == super::HostGeneration::Gfx12;
        let translated = match hook {
            Gfx12Exports => Ok(super::gfx12::StageLink::exports(value)),
            VgtPrimitiveType if is_gfx12 => Ok(fields::vgt_primitive_type(value) & 0x3f),
            Gfx12DepthView => {
                use gfx12::DB_DEPTH_VIEW as dst;
                Ok(dst::SLICE_START.put(value & 0x1fff)
                    | dst::SLICE_MAX.put(((value >> 13) & 0x7ff) | ((value >> 30) << 11)))
            }
            DbRenderControl if is_gfx12 => fields::db_render_control(value).map(|v| v & 0x5fe2),
            SpiPsInControl if is_gfx12 => Ok(value & 0xc040),
            CbColorInfo if is_gfx12 => fields::cb_color_info(value).map(|v| v & 0x7ffff),
            CbColorAttrib if is_gfx12 => Ok((value >> 15) & 7 | ((value >> 19) & 1) << 3),
            VgtShaderStagesEn if is_gfx12 => {
                if value == 0 { return Ok(None); }
                // gfx12 is always NGG. The translated program issues GS_ALLOC_REQ itself.
                Ok(value & ((1 << 2) | (1 << 5) | (1 << 19) | (3 << 21) | (1 << 24)))
            }
            SurfaceMode(mode) if is_gfx12 => {
                use crate::amd::defs::host_map::SurfaceMode as Mode;
                let swizzle = |ty, sw| u32::from(shader::descriptors::HostDescriptors::Gfx12.host_swizzle_mode(ty, sw as u8));
                Ok(match mode {
                    Mode::Color => {
                        use gfx10::CB_COLOR0_ATTRIB3 as src;
                        use gfx12::CB_COLOR0_ATTRIB3 as dst;
                        let ty = src::RESOURCE_TYPE.get(value);
                        dst::MIP0_DEPTH.put(src::MIP0_DEPTH.get(value)) | dst::RESOURCE_TYPE.put(ty)
                            | dst::COLOR_SW_MODE.put(swizzle(if ty == 2 { 10 } else { 9 }, src::COLOR_SW_MODE.get(value)))
                    }
                    Mode::Depth => {
                        use gfx10::DB_Z_INFO as src;
                        use gfx12::DB_Z_INFO as dst;
                        dst::FORMAT.put(src::FORMAT.get(value)) | dst::MAXMIP.put(src::MAXMIP.get(value))
                            | dst::NUM_SAMPLES.put(if src::FORMAT.get(value) == 0 { 3 } else { src::NUM_SAMPLES.get(value) })
                            | dst::SW_MODE.put(swizzle(9, src::SW_MODE.get(value)))
                    }
                    Mode::Stencil => {
                        use gfx12::DB_STENCIL_INFO as dst;
                        dst::FORMAT.put(value & 1) | dst::TILE_STENCIL_DISABLE.put(1)
                            | dst::SW_MODE.put(swizzle(9, gfx10::DB_STENCIL_INFO::SW_MODE.get(value)))
                    }
                })
            }
            DbRenderControl => fields::db_render_control(value),
            DbCountControl => fields::db_count_control(value),
            DbRenderOverride => fields::db_render_override(value),
            DbShaderControl => fields::db_shader_control(value),
            HardwareScreenOffset => Ok(fields::hardware_screen_offset(value).0),
            SpiPsInputCntl => fields::spi_ps_input_cntl(value),
            SpiPsInControl => fields::spi_ps_in_control(value),
            CbColorControl => fields::cb_color_control(value),
            PaScShaderControl => fields::pa_sc_shader_control(value),
            PaClVsOutCntl => fields::pa_cl_vs_out_cntl(value),
            PaSuLineStippleCntl => fields::pa_su_line_stipple_cntl(value),
            PaScModeCntl0 => fields::pa_sc_mode_cntl_0(value),
            VgtDrawPayloadCntl => fields::vgt_draw_payload_cntl(value).map(crate::agc::trinity::Trinity::draw_payload),
            VgtTfParam => fields::vgt_tf_param(value),
            VgtGsOutPrimType => fields::vgt_gs_out_prim_type(value),
            CbColorInfo => fields::cb_color_info(value),
            CbColorAttrib => fields::cb_color_attrib(value),
            CbColorFdccControl => fields::cb_color_fdcc_control(value),
            CbColorDccBase => Ok(fields::cb_color_dcc_base(value)),
            DbHtileSurface => Ok(fields::db_htile_surface(value)),
            GeMultiPrimIbResetEn => fields::ge_multi_prim_ib_reset_en(value),
            // Counts (including an explicitly empty on-chip subgroup) were folded
            // into the guest object; apply host controls without another fallback.
            GeCntl => Ok(shader::ngg::ge_cntl(match consts.host {
                super::HostGeneration::Gfx115 => shader::TargetIsa::Gfx115,
                super::HostGeneration::Gfx12 => shader::TargetIsa::Gfx12,
            }, 0, value)),
            VgtHsOffchipParam => fields::vgt_hs_offchip_param(value, consts.shader_engines),
            VgtTfRingSize => fields::vgt_tf_ring_size(value, consts.shader_engines),
            PaClNggCntl => {
                // The vertex reuse depth used by RADV and by the queue preamble.
                Ok(gfx115::PA_CL_NGG_CNTL::VERTEX_REUSE_DEPTH.put(30) | (value & 0b11))
            }
            ScissorTl => {
                use gfx10::PA_SC_WINDOW_SCISSOR_TL as guest;
                // The host fields are wider and the guest's window-offset disable bit is gone.
                Ok(value & (guest::TL_X.mask() | guest::TL_Y.mask()))
            }
            GsInstanceCnt => {
                if gfx10::VGT_GS_INSTANCE_CNT::CNT.get(value) > gfx12::VGT_GS_INSTANCE_CNT::CNT.get(u32::MAX) {
                    return Err("VGT_GS_INSTANCE_CNT CNT does not fit the gfx12 field");
                }
                Ok(value)
            }
            GeometryMaxOutput => {
                Ok(Self::geometry_limit(value, gfx115::GE_MAX_OUTPUT_PER_SUBGROUP::MAX_VERTS_PER_SUBGROUP, 128))
            }
            GeometryNggSubgroup => Ok(Self::geometry_limit(value, gfx115::GE_NGG_SUBGRP_CNTL::PRIM_AMP_FACTOR, 1)),
            GeometryPositionFormat => {
                Ok(Self::geometry_limit(value, gfx115::SPI_SHADER_POS_FORMAT::POS0_EXPORT_FORMAT, 4))
            }
            VgtShaderStagesEn => {
                // The guest reset value names no pipeline. Leave the queue baseline in place.
                if value == 0 {
                    return Ok(None);
                }
                let host = fields::vgt_shader_stages_en(value)?;
                Ok(Self::geometry_limit(host, gfx115::VGT_SHADER_STAGES_EN::MAX_PRIMGRP_IN_WAVE, 2))
            }
            VgtPrimitiveType => Ok(fields::vgt_primitive_type(value)),
            VgtIndexType => Ok(gfx10::VGT_INDEX_TYPE::INDEX_TYPE.get(value)),
            // The queue keeps SX_MRTn_BLEND_OPT neutral, so this write and indirect
            // loads may change the real blend equation without stale SX shortcuts.
            CbBlendFactors => fields::cb_blend_control(value),
            MirrorAddress(address) => Ok(address.apply(value)),
            SurfaceMode(mode) => Ok(mode.apply(value)),
            ScratchGraphics => fields::backed_tmpring_size(value, consts.shader_engines,
                fields::GRAPHICS_SCRATCH_BYTES, consts.graphics_tmpring_size),
            ScratchCompute => fields::backed_tmpring_size(value, consts.shader_engines,
                fields::COMPUTE_SCRATCH_BYTES, 0),
            PixelProgramLo if value == 0 => Ok((consts.null_pixel_program >> 8) as u32),
            PixelProgramHi if value == 0 => {
                Ok(gfx115::SPI_SHADER_PGM_HI_PS::MEM_BASE.put((consts.null_pixel_program >> 40) as u32))
            }
            PixelProgramLo | PixelProgramHi => Ok(value),
        };
        translated.map(Some)
    }

    /// Supplies the host's geometry limit when the guest leaves the field at zero.
    fn geometry_limit(value: u32, field: Field, default: u32) -> u32 {
        if field.get(value) == 0 {
            value | field.put(default)
        } else {
            value
        }
    }
}
