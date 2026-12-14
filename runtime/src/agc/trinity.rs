//! Trinity-only AGC register pairs (SDK registeroffsetdefs.h and docs/sdk-audit.md §4).
//! The base SDK tables deliberately contain multiple identical discard offsets.
//! Replace only the four typed entries in the V11 table shared by SDK 11 and 13.
use super::cmd::{regs::Converted, HostGeneration};
use super::defaults_data::{Bank, Table, PUBLIC};
use crate::amd::defs::{gfx115, gfx12};
use crate::ir::RegisterBank;
use crate::{Error, Result};
use std::sync::OnceLock;

pub(crate) struct Trinity;

impl Trinity {
    const CENTER: u32 = 0x018;
    const BARYCENTRIC: u32 = 0x1b7;
    const CONTROL: u32 = 0x212;
    const RATE: u32 = 0x263;

    // Process-wide, like the SDK's kDefault objects and the immutable LOAD cache.
    fn requested() -> bool {
        static REQUESTED: OnceLock<bool> = OnceLock::new();
        *REQUESTED.get_or_init(|| std::env::var_os("APS5_AGC_TRINITY").is_some_and(|v| v == "1"))
    }

    pub(crate) fn active() -> bool {
        Self::requested() && matches!(super::abi::misc::sdk_version(), Some(11 | 13))
    }

    pub(crate) fn public(version: usize) -> &'static Table {
        static TABLE: OnceLock<Table> = OnceLock::new();
        let base = PUBLIC[version];
        if !Self::requested() || !std::ptr::eq(base, PUBLIC[11]) {
            return base;
        }
        TABLE.get_or_init(|| {
            let banks = std::array::from_fn(|index| {
                let bank = base.banks[index].as_ref()?;
                // The pointers are assigned by assignDefaults' type tags, not
                // by searching the table for 0xdb or 0xa2. CX[21] is unrelated.
                let locations: &[(usize, u32)] = match index {
                    0 => &[(15, Self::CENTER), (25, Self::CONTROL), (48, Self::BARYCENTRIC)],
                    2 => &[(8, Self::RATE)],
                    _ => &[],
                };
                let registers = if locations.is_empty() {
                    bank.registers
                } else {
                    let mut pairs = bank.registers.to_vec();
                    for &(pointer, offset) in locations {
                        pairs[usize::from(bank.pointers[pointer])].0 = offset;
                    }
                    Box::leak(pairs.into_boxed_slice())
                };
                Some(Bank { registers, ..*bank })
            });
            Table {
                banks,
                types: base.types,
            }
        })
    }

    // PAL gfx12GraphicsPipeline permanently enables the per-draw GE rate.
    // Preserve the translated payload fields even when the title rewrites them.
    pub(crate) fn draw_payload(value: u32) -> u32 {
        if Self::active() {
            value | gfx12::VGT_DRAW_PAYLOAD_CNTL::EN_VRS_RATE.put(1)
        } else {
            value
        }
    }

    // Only consulted on a miss in the base gfx10 register map. These are
    // single writes or indirect pairs, never an unconverted late-fill range.
    pub(crate) fn convert(host: HostGeneration, bank: RegisterBank, offset: u32, value: u32) -> Result<Converted> {
        use RegisterBank::{Context, UserConfig};
        let unknown = || Error::invalid(format!("unknown guest {bank:?} register {offset:#x}"));
        if !Self::active() {
            return Err(unknown());
        }
        let newer = host == HostGeneration::Gfx12;
        let (address, value) = match (bank, offset) {
            (Context, Self::CENTER) => {
                let address = if newer {
                    gfx12::DB_SPI_VRS_CENTER_LOCATION::OFFSET
                } else {
                    gfx115::DB_SPI_VRS_CENTER_LOCATION::OFFSET
                };
                (address, value)
            }
            (Context, Self::BARYCENTRIC) if value & !3 == 0 => {
                if newer {
                    use gfx12::SPI_BARYC_SSAA_CNTL as dst;
                    (dst::OFFSET, value | dst::COVERED_CENTROID_IS_CENTER.put(1))
                } else {
                    (gfx115::SPI_BARYC_SSAA_CNTL::OFFSET, value)
                }
            }
            (Context, Self::CONTROL) if value & !0x6fff == 0 => {
                if [0, 3, 6, 9].into_iter().any(|shift| (value >> shift) & 7 > 4) {
                    return Err(Error::unsupported("invalid VRS combiner"));
                }
                if newer {
                    // PAL CmdSetPerDrawVrsRate mirrors EXPOSE_VRS_PIXELS_MASK.
                    use gfx12::PA_CL_VRS_CNTL as dst;
                    let expose = dst::EXPOSE_VRS_PIXELS_MASK.get(value);
                    (dst::OFFSET, value | dst::SAMPLE_COVERAGE_ENCODING.put(expose))
                } else {
                    (gfx115::PA_CL_VRS_CNTL::OFFSET, value)
                }
            }
            (UserConfig, Self::RATE) => {
                // UcGeVrsRate stores the two axes at 0 and 4. PAL's
                // GetHwShadingRate uses (-2,1) and (-2,0) for 2x and 4x SSAA.
                let rate = match value {
                    0 | 1 | 0x10 | 0x11 => value,
                    0x03 => 0x12,
                    0x33 => 0x02,
                    _ => return Err(Error::unsupported("invalid Trinity shading rate")),
                };
                let address = if newer {
                    gfx12::GE_VRS_RATE::OFFSET
                } else {
                    gfx115::GE_VRS_RATE::OFFSET
                };
                (address, rate)
            }
            _ => return Err(unknown()),
        };
        Ok(Converted::Write {
            bank,
            dword: address / 4 - bank.base(),
            value,
            index: 0,
        })
    }
}
