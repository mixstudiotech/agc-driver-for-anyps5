//! Allocation bounds of native 2D MSAA targets. AMD addrlib's
//! Lib::ComputeThinBlockDimension and gfx10/11 ComputeSurfaceInfoMacroTiled use the stored
//! fragment count to reduce the block's pixel dimensions; texel size remains unchanged.
//! This deliberately provides no sample-coordinate address equation or CPU retile path.

use super::{Addressing, SurfaceDesc, MAX_EXTENT, MAX_SLICES};
use crate::{Error, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MsaaFootprint {
    pub block: [u32; 2],
    pub pitch: u32,
    pub height: u32,
    pub slice_bytes: u64,
    pub bytes: u64,
}

impl MsaaFootprint {
    pub fn new(desc: &SurfaceDesc, addressing: Addressing) -> Result<Self> {
        let fragments = desc.fragments;
        let mode = desc.swizzle_mode;
        // The caller requires equal coverage and storage samples. Addr3 2D modes
        // select the block size independently of the stored sample count.
        let block_bits = match (addressing, mode) {
            (Addressing::Gfx12, 1..=4) => [8, 12, 16, 18][(mode - 1) as usize],
            (Addressing::Guest | Addressing::Host, 24 | 27) => 16,
            _ => return Err(Error::unsupported("unsupported MSAA block mode")),
        };
        if !matches!(fragments, 2 | 4 | 8) || desc.volume || desc.depth > 1
            || desc.mip_levels > 1 || desc.pitch_elements != 0
            || desc.width == 0 || desc.height == 0 || desc.width > MAX_EXTENT
            || desc.height > MAX_EXTENT || desc.layers > MAX_SLICES
            || !desc.bytes_per_element.is_power_of_two() || desc.bytes_per_element > 16
            || (mode == 24 && desc.bytes_per_element > 4)
        {
            return Err(Error::unsupported("unsupported native MSAA surface extent or format"));
        }
        let sample_bits = fragments.trailing_zeros();
        let pixel_bits = block_bits - desc.bytes_per_element.trailing_zeros() - sample_bits;
        // Gfx12Lib::ComputeBlockDimension places every spare coordinate bit in X.
        let width_precedent = addressing == Addressing::Gfx12 || sample_bits & 1 == 0 || block_bits & 1 != 0;
        let width_bits = (pixel_bits + u32::from(width_precedent)) / 2;
        let block = [1 << width_bits, 1 << (pixel_bits - width_bits)];
        let pitch = desc.width.next_multiple_of(block[0]);
        let height = desc.height.next_multiple_of(block[1]);
        let slice_bytes = u64::from(pitch) * u64::from(height)
            * u64::from(desc.bytes_per_element) * u64::from(fragments);
        let bytes = slice_bytes * u64::from(desc.layers.max(1));
        Ok(Self { block, pitch, height, slice_bytes, bytes })
    }
}
