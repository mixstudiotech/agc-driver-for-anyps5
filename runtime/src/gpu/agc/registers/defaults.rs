//! The host baseline and the SDK defaults converted for the graphics queue's shadow image.
//! The shadow initialization also loads the driver's queue preamble.

use crate::agc::cmd::{regs::{Converted, RegisterConverter}, DeviceConstants, HostGeneration};
use crate::agc::cmd::gfx12::{ContextFields, ContextUpdate, StageLink};
use crate::agc::{defaults_data, ShaderRegister};
use crate::amd::defs::{gfx115, gfx12, sid};
use crate::gpu::agc::fields;
use crate::gpu::agc::shadow::RegisterWrite;
use crate::gpu::regs::{self as host, HostRegister};
use crate::ir::RegisterBank;
use crate::{Error, Result};
use std::collections::BTreeMap;

const PUBLIC_BANKS: [RegisterBank; 4] =
    [RegisterBank::Context, RegisterBank::Shader, RegisterBank::UserConfig, RegisterBank::UserConfig];

/// gfx11.5 draw defaults for registers the guest may leave unset.
const GFX115_DEFAULTS: &[(HostRegister, u32)] = &[
    (host::GE_CNTL, 0x1f81_0080),
    (host::GE_PC_ALLOC, 0x7fe),
    (host::GE_MAX_OUTPUT_PER_SUBGROUP, 0x80),
    (host::GE_NGG_SUBGRP_CNTL, 1),
    (host::VGT_GS_INSTANCE_CNT, 4),
    (host::VGT_GS_OUT_PRIM_TYPE, 2),
    (host::SPI_SHADER_IDX_FORMAT, 1),
    (host::SPI_SHADER_POS_FORMAT, 4),
    (host::SPI_SHADER_PGM_RSRC3_GS, 0x003f_ffff),
    (host::SPI_SHADER_PGM_RSRC4_GS, 1),
    (host::PA_SC_BINNER_CNTL_0, 0x1004_0123),
    (host::SX_PS_DOWNCONVERT, 0),
    (host::SX_BLEND_OPT_EPSILON, 0),
    (host::SX_BLEND_OPT_CONTROL, 0),
    (host::PA_CL_GB_VERT_CLIP_ADJ, 0x3f80_0000),
    (host::PA_CL_GB_VERT_DISC_ADJ, 0x3f80_0000),
    (host::PA_CL_GB_HORZ_CLIP_ADJ, 0x3f80_0000),
    (host::PA_CL_GB_HORZ_DISC_ADJ, 0x3f80_0000),
    (host::PA_SC_MODE_CNTL_1, 0),
    (host::DB_Z_INFO, 0xc),
    (host::DB_STENCIL_INFO, 1 << 29),
    (host::DB_COUNT_CONTROL, 0),
    (host::PA_SU_PRIM_FILTER_CNTL, 0xc000_0000),
    (host::PA_SU_LINE_CNTL, 8),
    (host::PA_SC_LINE_STIPPLE, 0x4000_0000),
    (host::VGT_DRAW_PAYLOAD_CNTL, 0),
    (host::VGT_PRIMITIVEID_EN, 0),
    (host::PA_SC_CENTROID_PRIORITY_0, 0),
    (host::PA_SC_CENTROID_PRIORITY_1, 0),
    (host::PA_SC_LINE_CNTL, 0),
    (host::PA_SC_VRS_OVERRIDE_CNTL, 0),
    (host::SPI_BARYC_CNTL, 0),
    (host::CB_COLOR_FDCC_CONTROL, 0),
    (host::CB_COLOR_DCC_BASE, 0),
    (host::CB_COLOR_DCC_BASE_EXT, 0),
    // The geometry engine's limit of MAX_PRIMGRP_IN_WAVE, which the draw plans set when the
    // guest left it at 0, and COMPUTE_PGM_RSRC3, which the dispatch plans wrote 0 to.
    (host::VGT_SHADER_STAGES_EN, 2 << 15),
    (host::COMPUTE_PGM_RSRC3, 0),
];

/// Graphics defaults left to the host by an empty SDK state. The queue preamble
/// supplies the CU masks, cache policies and ring configuration.
const GFX12_DEFAULTS: [(u32, u32); 10] = [
    (gfx12::GE_CNTL::OFFSET, 0xa001_0080),
    (gfx12::SPI_SHADER_IDX_FORMAT::OFFSET, 1),
    (gfx12::VGT_GS_INSTANCE_CNT::OFFSET, 4),
    (gfx12::VGT_GS_OUT_PRIM_TYPE::OFFSET, 2),
    (gfx12::DB_Z_INFO::OFFSET, gfx12::DB_Z_INFO::NUM_SAMPLES.put(3)),
    (gfx12::DB_STENCIL_INFO::OFFSET, gfx12::DB_STENCIL_INFO::TILE_STENCIL_DISABLE.put(1)),
    (gfx12::COMPUTE_PGM_RSRC3::OFFSET, 0),
    (gfx12::GE_MAX_OUTPUT_PER_SUBGROUP::OFFSET, 0x80),
    (gfx12::GE_NGG_SUBGRP_CNTL::OFFSET, 1),
    (gfx12::SPI_SHADER_POS_FORMAT::OFFSET, 4),
];

/// Register bank and dword of a host register's byte address.
fn place(byte: u32) -> (RegisterBank, u32) {
    match byte {
        0x3_0000.. => (RegisterBank::UserConfig, (byte - 0x3_0000) / 4),
        0x2_8000.. => (RegisterBank::Context, (byte - 0x2_8000) / 4),
        _ => (RegisterBank::Shader, (byte - 0xb000) / 4),
    }
}

impl DeviceConstants {
    /// The host baseline overlaid with the title SDK's public defaults. Guest defaults use the
    /// same conversion as recorded SET packets. Driver-owned values come from the host baseline.
    pub fn graphics_default_state(&self, version: usize) -> Result<Vec<RegisterWrite>> {
        if version >= defaults_data::PUBLIC.len() {
            return Err(Error::invalid(format!("no register defaults for SDK version {version}")));
        }
        let table = crate::agc::trinity::Trinity::public(version);
        let mut image = self.host.graphics_baseline();
        let converter = RegisterConverter::new(self);
        for (bank, registers) in PUBLIC_BANKS.into_iter().zip(&table.banks) {
            let Some(registers) = registers else { continue };
            for &(offset, value) in registers.registers {
                if bank == RegisterBank::Context && self.host == HostGeneration::Gfx12 {
                    if matches!(offset, StageLink::VS | StageLink::PS) {
                        let key = place(gfx12::SPI_SHADER_GS_OUT_CONFIG_PS::OFFSET);
                        let current = image.entry(key).or_default();
                        if offset == StageLink::VS {
                            *current = (*current & StageLink::PS_MASK) | StageLink::exports(value);
                            continue;
                        }
                        *current = (*current & !StageLink::PS_MASK) | StageLink::inputs(value);
                    }
                    let fields = ContextFields::of(offset);
                    fields.merge(&converter, ShaderRegister { offset, value }, |slot, mask, data| {
                        let word = image.entry((bank, ContextFields::register(slot))).or_default();
                        *word = ContextUpdate { mask, data }.apply(*word);
                    });
                    if fields.replaces_primary() { continue; }
                }
                match converter.convert(bank, offset, value) {
                    Ok(Converted::Write { bank, dword, value, .. }) => {
                        image.insert((bank, dword), value);
                    }
                    Ok(Converted::Discard) => {}
                    Err(error) => crate::agc::abi::report("queue register defaults", &error.message),
                }
            }
        }
        Ok(image.into_iter().map(|((bank, dword), value)| (bank, dword, value)).collect())
    }
}

impl HostGeneration {
    /// Baseline values keyed by host register bank and dword, before applying SDK defaults.
    pub fn graphics_baseline(self) -> BTreeMap<(RegisterBank, u32), u32> {
        let blend_opt = match self {
            Self::Gfx115 => gfx115::SX_MRT0_BLEND_OPT::OFFSET,
            Self::Gfx12 => gfx12::SX_MRT0_BLEND_OPT::OFFSET,
        };
        let first_mrt = (blend_opt - sid::SI_CONTEXT_REG_OFFSET) / 4;
        // Unknown equations must discard neither operand. BLEND_DISABLED would
        // assume the guest's blend is off even after a later SET or LOAD enables it.
        let neutral_blend = fields::SX_BLEND_NO_OPT;
        let mut image: BTreeMap<_, _> = (0..8)
            .map(|mrt| ((RegisterBank::Context, first_mrt + mrt), neutral_blend))
            .collect();
        if let Some(blend) = diagnostic_mrt0_blend() {
            image.insert((RegisterBank::Context, first_mrt), fields::sx_mrt_blend_opt(blend));
        }
        match self {
            Self::Gfx115 => image.extend(GFX115_DEFAULTS.iter().map(|&(register, value)| {
                ((register.bank, register.dword), value)
            })),
            Self::Gfx12 => image.extend(GFX12_DEFAULTS.map(|(byte, value)| (place(byte), value))),
        }
        image
    }

    /// Host baseline values in the compute SH range. A standalone compute queue initializes
    /// these without writing the rest of the graphics default image.
    pub fn compute_sh_defaults(self) -> impl Iterator<Item = (HostRegister, u32)> {
        let defaults = match self {
            Self::Gfx115 => GFX115_DEFAULTS,
            Self::Gfx12 => &[(host::COMPUTE_PGM_RSRC3, 0)],
        };
        defaults.iter().copied().filter(|(register, _)| {
            register.bank == RegisterBank::Shader && (0x200..0x300).contains(&register.dword)
        })
    }
}

fn diagnostic_mrt0_blend() -> Option<u32> {
    static BLEND: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *BLEND.get_or_init(|| {
        let text = std::env::var("APS5_AGC_DIAG_MRT0_BLEND").ok()?;
        let text = text.trim();
        let value = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X"))
            .map_or_else(|| text.parse(), |hex| u32::from_str_radix(hex, 16));
        match value {
            Ok(blend) => {
                crate::diag!("[agc-blend-diag] default MRT0 guest CB_BLEND=0x{blend:08x} SX_BLEND_OPT=0x{:08x}", fields::sx_mrt_blend_opt(blend));
                Some(blend)
            }
            Err(_) => {
                crate::diag!("[agc-blend-diag] invalid APS5_AGC_DIAG_MRT0_BLEND={text:?}");
                None
            }
        }
    })
}
