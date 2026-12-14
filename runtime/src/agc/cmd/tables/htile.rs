//! Plan a full guest D32 HiZ clear before gfx12 drops the HTILE registers.
//! No address is learned from neighbouring allocations or previous commands.
//! A caller must pin both ranges, exclude aliased backing and prove that the
//! fill is unconditional and ordered before the first depth consumer.

pub mod direct;
use crate::agc::ShaderRegister;
use crate::amd::defs::gfx10 as reg;
use crate::amd::surface::{
    metadata::{classify_htile, htile_bytes, ClearTexel, PlaneState},
    retile::CopyDispatch,
    tiling::{Addressing, SurfaceDesc, SurfaceLayout, SW_64KB_Z_X},
};
use crate::backend::va;
use crate::ir::RegisterBank;
use crate::residency::GuestRange;

/// Exact spans of the two pinned resources, at one mapping generation.
/// Changing either mapping invalidates the whole binding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DepthBinding {
    pub generation: u64,
    pub depth: GuestRange,
    pub htile: GuestRange,
}

/// A validated, depth-only AGC target. No data is sent to the GPU here.
pub struct DepthTarget {
    binding: DepthBinding,
    clear: f32,
    host: SurfaceLayout,
}

impl DepthTarget {
    /// Accept exactly one complete SDK CxDepthRenderTarget, before conversion.
    /// Keep the single-layer, single-mip, non-sparse Z32 path explicit.
    pub fn from_guest(pairs: &[ShaderRegister], binding: DepthBinding) -> Option<Self> {
        let target = Self::decode(pairs, binding.generation)?;
        (target.binding == binding).then_some(target)
    }

    fn decode(pairs: &[ShaderRegister], generation: u64) -> Option<Self> {
        use reg::{DB_DEPTH_SIZE_XY as size, DB_STENCIL_INFO as stencil, DB_Z_INFO as z};
        let offsets = [
            z::OFFSET,
            stencil::OFFSET,
            reg::DB_Z_READ_BASE::OFFSET,
            reg::DB_STENCIL_READ_BASE::OFFSET,
            reg::DB_Z_WRITE_BASE::OFFSET,
            reg::DB_STENCIL_WRITE_BASE::OFFSET,
            reg::DB_Z_READ_BASE_HI::OFFSET,
            reg::DB_STENCIL_READ_BASE_HI::OFFSET,
            reg::DB_Z_WRITE_BASE_HI::OFFSET,
            reg::DB_STENCIL_WRITE_BASE_HI::OFFSET,
            reg::DB_HTILE_DATA_BASE_HI::OFFSET,
            reg::DB_DEPTH_VIEW::OFFSET,
            reg::DB_HTILE_DATA_BASE::OFFSET,
            reg::DB_HTILE_SURFACE::OFFSET,
            size::OFFSET,
            reg::DB_DEPTH_CLEAR::OFFSET,
            reg::DB_STENCIL_CLEAR::OFFSET,
        ];
        let pairs: &[ShaderRegister; 17] = pairs.try_into().ok()?;
        for (pair, offset) in pairs.iter().zip(offsets) {
            if ShaderRegister::register_offset(pair.offset)
                != offset / 4 - RegisterBank::Context.base()
            {
                return None;
            }
        }
        let [info, s, read, sr, write, sw, rh, srh, wh, swh, mh, view, meta, surface, xy, bits, _] =
            pairs.map(|p| p.value);
        if z::FORMAT.get(info) != 3
            || z::SW_MODE.get(info) != SW_64KB_Z_X
            || z::TILE_SURFACE_ENABLE.get(info) != 1
            || z::NUM_SAMPLES.get(info) != 0
            || z::MAXMIP.get(info) != 0
            || z::PARTIALLY_RESIDENT.get(info) != 0
            || stencil::FORMAT.get(s) != 0
            || stencil::TILE_STENCIL_DISABLE.get(s) != 1
            || sr | sw | srh | swh | view != 0
            || surface != reg::DB_HTILE_SURFACE::PIPE_ALIGNED.put(1)
            || read != write
            || rh != wh
            || rh | mh != 0
        {
            return None;
        }
        let clear = f32::from_bits(bits);
        if !(0.0..=1.0).contains(&clear) {
            return None;
        }
        let depth = u64::from(write) << 8;
        let htile = u64::from(meta) << 8;
        if depth < va::GUEST_WINDOW_BASE
            || htile < va::GUEST_WINDOW_BASE
            || depth % 65536 != 0
            || htile % 32768 != 0
        {
            return None;
        }
        let desc = SurfaceDesc {
            width: size::X_MAX.get(xy) + 1,
            height: size::Y_MAX.get(xy) + 1,
            swizzle_mode: SW_64KB_Z_X,
            bytes_per_element: 4,
            ..Default::default()
        };
        let guest = SurfaceLayout::new(&desc).ok()?;
        // Addr3 64KB_2D has the same padded extent for this D32 layout.
        let mode = shader::descriptors::HostDescriptors::Gfx12
            .host_swizzle_mode(9, desc.swizzle_mode as u8);
        let host = SurfaceLayout::with_addressing(
            &SurfaceDesc {
                swizzle_mode: u32::from(mode),
                ..desc
            },
            Addressing::Gfx12,
        )
        .ok()?;
        let binding = DepthBinding {
            generation,
            depth: GuestRange::new(depth, guest.size_bytes()),
            htile: GuestRange::new(htile, htile_bytes(&guest, true).ok()? as u64),
        };
        if host.size_bytes() != guest.size_bytes()
            || binding.depth.end() > va::HOST_COPY_BASE
            || binding.htile.end() > va::HOST_COPY_BASE
            || binding.depth.intersection(binding.htile).is_some()
        {
            return None;
        }
        Some(Self {
            binding,
            clear,
            host,
        })
    }

    /// An already identified uniform 16-byte record fill. Recheck the entire
    /// pinned binding at use time. Opaque, partial and masked fills stay out.
    pub fn materialize(
        &self,
        live: DepthBinding,
        destination: GuestRange,
        record: [u32; 4],
    ) -> Option<CopyDispatch> {
        if live != self.binding
            || destination != live.htile
            || classify_htile(&record, true, self.clear, 0).ok()?.depth != PlaneState::Clear
        {
            return None;
        }
        // Different D32 values can share a HiZ bin. Never invert that bin.
        let texel = ClearTexel::new(&self.clear.to_le_bytes()).ok()?;
        let mut passes = texel
            .dispatches(&self.host, va::mirror(live.depth.address))
            .ok()?;
        if passes.len() != 1 {
            return None;
        }
        passes.pop()
    }
}
