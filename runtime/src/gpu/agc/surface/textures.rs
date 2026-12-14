//! The guest T# and the copy addressed by its host descriptor.

use super::super::surface::{emit_memory_copy, CopyKernel, Rendered, PARAM_STRIDE};
use crate::amd::surface::{
    formats::TexelFormat,
    retile::{copy_dispatches, CopyDispatch},
    tiling::{split_pipe_bank_xor, Addressing, MsaaFootprint, SurfaceDesc, SurfaceLayout},
};
use crate::backend::{va, MemoryKind};
use crate::gpu::{kernels::element_copy, packets::PacketStream};
use crate::residency::GuestRange;
use crate::{Buffer, Device, Error, Result};
use shader::descriptors::{HostDescriptors, TailSlot};
use shader::TargetIsa;
use super::PageSpans;

/// MAX_MIP, BASE_LEVEL and LAST_LEVEL in a PS5 T# each have four bits.
const MAX_MIPS: usize = 16;

/// A guest image view, before the translated shader changes its address and swizzle mode.
pub(super) struct ImageView {
    /// Where the view's bytes start: its address without a pipe/bank XOR.
    pub base: u64,
    xor: u32,
    ty: u8,
    swizzle: u8,
    format: u16,
    words: [u32; 8],
    /// The slot of a mip tail the address names: the view is then one level of a chain in the
    /// tail block, on the guest and in the host's layout ([`TailSlot`]).
    slot: Option<TailSlot>,
}

impl ImageView {
    const fn field(word: u32, lo: u32, width: u32) -> u32 {
        (word >> lo) & ((1 << width) - 1)
    }

    /// Null and non-image descriptors have no texture storage to prepare.
    pub fn decode(words: [u32; 8]) -> Option<Self> {
        let ty = Self::field(words[3], 28, 4) as u8;
        let swizzle = Self::field(words[3], 20, 5) as u8;
        let address = (u64::from(words[0]) | (u64::from(words[1] & 0xff) << 32)) << 8;
        let (base, xor) = split_pipe_bank_xor(u32::from(swizzle), address);
        (ty >= 8 && base != 0).then_some(Self {
            base,
            xor,
            ty,
            swizzle,
            format: Self::field(words[1], 20, 9) as u16,
            words,
            slot: TailSlot::of(&words),
        })
    }

    /// Where the layout of [`Self::guest_desc`] starts: the view's address, or the tail block
    /// of a view at one of its slots.
    fn origin(&self) -> u64 {
        self.base - self.slot.map_or(0, |slot| u64::from(slot.offset))
    }

    /// The levels of [`Self::guest_desc`] the view's bytes hold, and how many bytes they are in
    /// the larger of the two layouts: every level, or the one of a view at a tail slot, which
    /// is the slot in both.
    fn extent(&self, guest: &SurfaceLayout, host: &SurfaceLayout) -> (std::ops::Range<u32>, u64) {
        match self.slot {
            Some(slot) => (slot.level..slot.level + 1, u64::from(slot.bytes())),
            None => (0..guest.desc().mip_levels, guest.size_bytes().max(host.size_bytes())),
        }
    }

    pub fn samples_in_place(&self, host: HostDescriptors) -> bool {
        host.samples_in_place(self.ty, self.swizzle, self.format)
    }

    /// The actual destination layout of a rewritten shader image store. This describes
    /// bytes already produced by the GPU; it must never cause an upload/retile over them.
    pub fn written_layout(&self, host: HostDescriptors) -> Result<Rendered> {
        if host == HostDescriptors::Gfx12 && self.slot.is_some() {
            return Err(Error::unsupported("Addr3 image store through a guest tail slot"));
        }
        let desc = self.guest_desc()?;
        let host_desc = SurfaceDesc {
            swizzle_mode: u32::from(host.host_swizzle_mode(self.ty, self.swizzle)),
            pipe_bank_xor: if host == HostDescriptors::Gfx12 { self.xor } else { 0 },
            ..desc
        };
        // A completed image_store already used the rewritten T#'s native sample layout.
        // Publishing its bounds needs no sample-coordinate equation or guest-to-host copy.
        let (host_desc, bytes, block_bytes) = if desc.fragments > 1 {
            let guest = MsaaFootprint::new(&desc, Addressing::Guest)?;
            let native = MsaaFootprint::new(&host_desc, host.into())?;
            (host_desc, guest.bytes.max(native.bytes), 65536)
        } else {
            let guest = SurfaceLayout::new(&desc)?;
            let native = SurfaceLayout::with_addressing(&host_desc, host.into())?;
            (*native.desc(), self.extent(&guest, &native).1, native.block_bytes())
        };
        if block_bytes != 0 && self.origin() % block_bytes != 0 {
            return Err(Error::unsupported(format!("shader image writer base is not host-block aligned: {}", self.placement(&host_desc, block_bytes))));
        }
        if self.base < va::GUEST_BASE || bytes > va::GUEST_END.saturating_sub(self.base) {
            return Err(Error::invalid("shader image writer is outside the guest GPU window"));
        }
        Ok(Rendered { host: host_desc, bytes, dcc: None })
    }

    /// What a placement report names: the view's type and modes, the host block its base misses
    /// and its extent in elements.
    fn placement(&self, host: &SurfaceDesc, block_bytes: u64) -> String {
        format!(
            "type {} guest mode {} host mode {} ({block_bytes}-byte blocks), base {:#x}, {}x{}x{} elements of {} bytes, {} layers, {} mips",
            self.ty, self.swizzle, host.swizzle_mode, self.base, host.width, host.height, host.depth, host.bytes_per_element, host.layers, host.mip_levels,
        )
    }

    /// What a report about the view names: where it is and its guest layout.
    pub fn describe(&self) -> String {
        let place = format!("type {} format {:#x} mode {} at {:#x}", self.ty, self.format, self.swizzle, self.base);
        match self.guest_desc() {
            Ok(desc) => format!(
                "{place}, {}x{}x{} elements of {} bytes, {} layers, {} mips, {} fragments{}",
                desc.width, desc.height, desc.depth, desc.bytes_per_element, desc.layers, desc.mip_levels, desc.fragments,
                if self.slot.is_some() { ", a mip tail slot" } else { "" },
            ),
            Err(error) => format!("{place}: {}", error.message),
        }
    }

    pub fn guest_range(&self) -> GuestRange {
        let bytes = self
            .guest_desc()
            .and_then(|desc| if desc.fragments > 1 {
                MsaaFootprint::new(&desc, Addressing::Guest).map(|layout| layout.bytes)
            } else if let Some(slot) = self.slot {
                Ok(u64::from(slot.bytes()))
            } else { SurfaceLayout::new(&desc).map(|layout| layout.size_bytes()) })
            .unwrap_or(1);
        GuestRange::new(self.base, bytes)
    }

    /// Layout of the entire allocation, including the mip tail. Views that clamp LOD or select
    /// a level still address the allocation's mip chain from its base. A view at a tail slot is
    /// a level of the chain made up for it, which starts at the tail block ([`Self::origin`]).
    fn guest_desc(&self) -> Result<SurfaceDesc> {
        let format = TexelFormat::from_gfx10(u32::from(self.format))?;
        let (block_width, block_height) = format.block_extent();
        let field = Self::field;
        let [_, word1, word2, word3, word4, word5, ..] = self.words;
        let width = ((word1 >> 30) | (field(word2, 0, 12) << 2)) + 1;
        let height = field(word2, 14, 14) + 1;
        let depth = field(word4, 0, 13);
        let layers = match self.ty {
            11 => depth.max(field(word4, 16, 13) + 5) + 1,
            12 | 13 | 15 => depth + 1,
            _ => 1,
        };
        let max_mip = field(word5, 4, 4);
        let base_level = field(word3, 12, 4);
        let last_level = field(word3, 16, 4);
        let (width, height, mip_levels) = match self.slot {
            Some(slot) => (slot.extent(width), slot.extent(height), slot.levels()),
            None if matches!(self.ty, 14 | 15) => (width, height, 1),
            None => (width, height, max_mip.max(base_level).max(last_level) + 1),
        };
        Ok(SurfaceDesc {
            swizzle_mode: u32::from(self.swizzle),
            width: width.div_ceil(block_width),
            height: height.div_ceil(block_height),
            depth: if self.ty == 10 { depth + 1 } else { 1 },
            layers,
            mip_levels,
            bytes_per_element: format.bytes_per_element(),
            fragments: if matches!(self.ty, 14 | 15) { 1 << last_level } else { 0 },
            pitch_elements: 0,
            volume: self.ty == 10,
            pipe_bank_xor: self.xor,
        })
    }

    pub fn copy(&self, host: HostDescriptors) -> Result<TextureCopy> {
        if host == HostDescriptors::Gfx12 && self.slot.is_some() {
            return Err(Error::unsupported("Addr3 texture copy through a guest tail slot"));
        }
        if matches!(self.ty, 14 | 15) {
            return Err(Error::unsupported("texture copies of multisampled images"));
        }
        let desc = self.guest_desc()?;
        let guest = SurfaceLayout::new(&desc)?;
        let host = SurfaceLayout::with_addressing(&SurfaceDesc {
            swizzle_mode: u32::from(host.host_swizzle_mode(self.ty, self.swizzle)),
            pipe_bank_xor: if host == HostDescriptors::Gfx12 { self.xor } else { 0 },
            ..desc
        }, host.into())?;
        let origin = self.origin();
        if !host.is_linear() && origin % host.block_bytes() != 0 {
            return Err(Error::unsupported(format!(
                "texture base is not aligned to its host swizzle block: {}", self.placement(host.desc(), host.block_bytes()),
            )));
        }
        let (levels, bytes) = self.extent(&guest, &host);
        let range = GuestRange::new(self.base, bytes);
        if range.address < va::GUEST_BASE
            || range.bytes > va::GUEST_END.saturating_sub(range.address)
        {
            return Err(Error::invalid(
                "texture copy is outside the guest GPU window",
            ));
        }
        let dispatches = copy_dispatches(&guest, origin, &host, va::mirror(origin), levels.clone())?;
        Ok(TextureCopy {
            range,
            extent: range,
            live: PageSpans::exact([range]),
            guest,
            host,
            origin,
            whole: levels.clone(),
            levels,
            dispatches,
        })
    }
}

/// A mip chain occupying one range of the mirror window, the level at one slot of a mip tail, or
/// the levels of a chain the title has mapped so far.
#[derive(Clone)]
pub(super) struct TextureCopy {
    /// The bytes of the levels copied.
    pub range: GuestRange,
    pub extent: GuestRange,
    pub live: PageSpans,
    guest: SurfaceLayout,
    host: SurfaceLayout,
    /// Where the layouts start: the view's address, or the tail block of a view at a slot.
    origin: u64,
    /// The levels of the layouts the view's bytes hold ([`ImageView::extent`]).
    whole: std::ops::Range<u32>,
    /// The levels copied: `whole`, or without the first of them while their memory is not
    /// mapped ([`Self::mapped_part`]).
    levels: std::ops::Range<u32>,
    dispatches: Vec<CopyDispatch>,
}

impl TextureCopy {
    /// Views with the same placement, such as different LOD clamps or compatible formats, use
    /// the existing copy. An array view with fewer trailing layers can also use its prefix, and
    /// a copy of more levels of a chain serves a view of fewer.
    pub fn covers(&self, other: &Self) -> bool {
        self.range.address == other.range.address
            && self.range.end() >= other.range.end()
            && (self.guest.desc() == other.guest.desc() || self.guest.is_window(&other.guest, 0))
            && (self.host.desc() == other.host.desc() || self.host.is_window(&other.host, 0))
    }

    /// Whether `part` copies whole layers of this copy's surface, the first of them the layer
    /// its address falls on: a face of a cube, or a layer of an array, sampled through a view of
    /// its own. A layer takes the same bytes in both layouts, so this copy's mirror holds
    /// `part`'s bytes as `part`'s own copy would.
    pub fn holds_layers_of(&self, part: &Self) -> bool {
        let stride = self.guest.slice_stride();
        if stride == 0
            || stride != self.host.slice_stride()
            || self.origin != self.range.address
            || part.origin != part.range.address
            || part.range.address < self.range.address
            || part.range.end() > self.range.end()
        {
            return false;
        }
        let offset = part.range.address - self.range.address;
        let Ok(first) = u32::try_from(offset / stride) else { return false };
        offset % stride == 0 && self.guest.is_window(&part.guest, first) && self.host.is_window(&part.host, first)
    }

    /// Whether levels of the surface are left out because their memory is not mapped.
    pub fn is_partial(&self) -> bool {
        self.levels != self.whole || self.live.0.as_slice() != [self.extent]
    }

    /// Bytes from the copy's first to the end of `level` in the larger of the two layouts. The
    /// levels of a tiled chain lie smallest first, those of the tail in the first block.
    #[cfg(test)]
    fn level_end(&self, level: u32) -> u64 {
        let end = |layout: &SurfaceLayout| layout.mip_level(level).map_or(u64::MAX, |mip| mip.offset + mip.size);
        end(&self.guest).max(end(&self.host))
    }

    /// The copy of the levels whose bytes end at `end` or before, of all the surface has: a
    /// title that streams a chain maps its small levels first and the larger ones as they
    /// arrive, and samples none it has not mapped. `None` when no level ends there, and for
    /// arrays, volumes and views at a tail slot, which are copied whole or not at all.
    #[cfg(test)]
    pub fn mapped_part(&self, end: u64) -> Result<Option<Self>> {
        let desc = self.guest.desc();
        if self.whole.start != 0 || self.whole.end < 2 || desc.layers > 1 || desc.volume || self.guest.is_linear() || self.range.address != self.origin {
            return Ok(None);
        }
        let room = end.saturating_sub(self.origin);
        let Some(first) = self.whole.clone().find(|&level| self.level_end(level) <= room) else {
            return Ok(None);
        };
        let levels = first..self.whole.end;
        let dispatches = copy_dispatches(&self.guest, self.origin, &self.host, va::mirror(self.origin), levels.clone())?;
        Ok(Some(Self {
            range: GuestRange::new(self.origin, self.level_end(first)),
            extent: self.extent,
            live: PageSpans::exact([GuestRange::new(self.origin, self.level_end(first))]),
            guest: self.guest.clone(),
            host: self.host.clone(),
            origin: self.origin,
            whole: self.whole.clone(),
            levels,
            dispatches,
        }))
    }

    /// Bytes of every level the surface has: what [`Self::mapped_part`] takes its part of.
    #[cfg(test)]
    pub fn whole_bytes(&self) -> u64 {
        self.level_end(self.whole.start)
    }

    pub fn resident_parts(&self, parts: Vec<GuestRange>) -> Result<Self> {
        let live = PageSpans::exact(parts).intersection(&PageSpans::exact([self.extent]));
        let end = live.0.last().map_or(self.extent.address, |part| part.end());
        let mut result = self.clone();
        result.range = GuestRange::new(self.extent.address, end - self.extent.address);
        result.live = live;
        if !result.live_closed() {
            return Err(Error::unsupported("resident texture pages do not close native layout dependencies"));
        }
        result.levels = self.whole.clone();
        result.dispatches = copy_dispatches(&self.guest, self.origin, &self.host, va::mirror(self.origin), self.whole.clone())?;
        Ok(result)
    }

    pub fn closed_page_bytes(&self) -> Option<u64> {
        if !self.guest.same_placement(&self.host)
            || self.guest.block_bytes() > 65536
            || self.guest.desc().bytes_per_element != self.host.desc().bytes_per_element
            || self.guest.block_extent() != self.host.block_extent()
            || self.guest.is_linear() != self.host.is_linear()
            || self.guest.is_thick() != self.host.is_thick()
        { return None; }
        if self.guest.is_linear() { return Some(va::MIRROR_PAGE_BYTES); }
        let (guest, host) = (self.guest.equation(), self.host.equation());
        let xor = self.guest.pipe_bank_xor_bytes() ^ self.host.pipe_bank_xor_bytes();
        (12..=16).find(|&bits| {
            guest[bits..] == host[bits..] && (u64::from(xor) >> bits) == 0
                && self.origin % self.guest.block_bytes().min(1u64 << bits) == 0
        }).map(|bits| 1u64 << bits)
    }

    pub fn closed_cut(&self, changed: &PageSpans) -> bool {
        self.live.not_in(changed).0.is_empty() || self.closed_page_bytes().is_some_and(|page| {
            changed.0.iter().filter(|range| self.live.overlaps(**range))
                .all(|range| range.address % page == 0 && range.end() % page == 0)
        })
    }

    pub fn live_closed(&self) -> bool {
        self.live.0.as_slice() == [self.extent] || self.live.0.is_empty()
            || self.closed_page_bytes().is_some_and(|page| self.live.0.iter().all(|part| {
                (part.address == self.extent.address || part.address % page == 0)
                    && (part.end() == self.extent.end() || part.end() % page == 0)
            }))
    }

    pub fn dirty_pages(&self, written: &PageSpans) -> PageSpans {
        let Some(page) = self.closed_page_bytes() else { return self.live.clone(); };
        let changed = PageSpans::exact(written.0.iter().map(|range| {
            let start = range.address & !(page - 1);
            GuestRange::new(start, range.end().next_multiple_of(page) - start)
        }));
        self.live.intersection(&changed)
    }

    /// The guest surface, for a report.
    pub fn describe(&self) -> String {
        let desc = self.guest.desc();
        format!("{}x{}x{} elements of {} bytes, {} layers, {} levels, mode {}", desc.width, desc.height, desc.depth.max(1), desc.bytes_per_element,
            desc.layers.max(1), desc.mip_levels.max(1), desc.swizzle_mode)
    }

    #[cold]
    pub fn trace_layout(&self) {
        crate::diag!("[agc-forget] texture {} origin={:#x} levels={:?} whole={:?}", self.range, self.origin, self.levels, self.whole);
        for (name, layout) in [("guest", &self.guest), ("host", &self.host)] {
            crate::diag!("[agc-forget] {name} desc={:?} block={} extent={:?} stride={} xor={:#x} equation={:x?}",
                layout.desc(), layout.block_bytes(), layout.block_extent(), layout.slice_stride(),
                layout.pipe_bank_xor_bytes(), layout.equation());
            for level in self.levels.clone() {
                crate::diag!("[agc-forget] {name} mip {level}: {:?}", layout.mip_level(level));
            }
        }
    }
}

/// Code and parameter memory for conversions on the driver's compute queue.
pub(super) struct TextureKernel {
    code: Buffer,
    params: Buffer,
    kernel: CopyKernel,
}

impl TextureKernel {
    pub fn new(device: &mut Device, isa: TargetIsa) -> Result<Self> {
        let artifact = element_copy::compile(isa)?;
        let mask = element_copy::REQUIRED_RSRC2;
        if artifact.pgm_rsrc2 & mask != element_copy::PGM_RSRC2 & mask {
            return Err(Error::invalid(
                "element-copy kernel lost its user SGPRs or group IDs",
            ));
        }
        let bytes = artifact.code_bytes();
        let mut code = device.allocate_executable(bytes.len())?;
        code.write(0, &bytes)?;
        let params =
            device.allocate_kind(MAX_MIPS * PARAM_STRIDE as usize, MemoryKind::Commands)?;
        let kernel = CopyKernel {
            address: code.address(),
            rsrc1: artifact.pgm_rsrc1,
            rsrc2: artifact.pgm_rsrc2,
            wave32: !artifact.options.wave64(),
        };
        Ok(Self {
            code,
            params,
            kernel,
        })
    }

    pub fn buffers(&self) -> [&Buffer; 2] {
        [&self.code, &self.params]
    }

    /// Initializes newly private pages from their aliases, then updates only dirty texels.
    /// Existing host padding and live texels outside the dirty spans remain unchanged.
    pub fn emit(
        &self,
        stream: &mut PacketStream,
        texture: &TextureCopy,
        mapped: &[GuestRange],
        dirty: &PageSpans,
    ) -> Result<()> {
        for &span in mapped {
            emit_memory_copy(stream, true, span.address, va::mirror(span.address), span.bytes)?;
        }
        for part in &dirty.0 {
            let mut dispatches = texture.dispatches.clone();
            let start = va::mirror(part.address);
            let end = va::mirror(part.end());
            for dispatch in &mut dispatches {
                dispatch.params[43..47].copy_from_slice(&[start as u32, (start >> 32) as u32, end as u32, (end >> 32) as u32]);
                dispatch.params[67] |= 4;
            }
            self.kernel.emit_pass(stream, true, &dispatches, self.params.address())?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/gpu/agc/surface/textures.rs"]
mod tests;
