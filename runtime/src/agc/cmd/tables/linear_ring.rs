//! Sealed, CPU-recorded SDK graphics rings only. Lower the completed segments
//! into one driver-owned primary image. Guest register chunks and release
//! labels keep their original addresses and lifetime. No second-level IB.
use super::{HostGeneration, RingLoad, RingMode, TableConverter};
use crate::amd::defs::{
    cp_gfx11::{meg, pfp},
    pkt3,
};
use crate::backend::host_pm4::{IB_ALIGNMENT_DWORDS, MAX_IB_DWORDS};
use crate::gpu::agc::{nop, packet_dwords};
use crate::ir::RegisterBank::Context;
use crate::{Error, Result};
use std::ops::Range;

#[derive(Default)]
struct Image {
    words: Vec<u32>,
    segments: Vec<Range<u64>>,
    writes: Vec<Range<u64>>,
}

impl Image {
    // This is for the SDK's small fixed rings. Bound both the walk and the
    // output, even for a cycle that changes its declared size on each hop.
    const MAX_SEGMENTS: usize = 64;
    const LIMIT: usize = MAX_IB_DWORDS / IB_ALIGNMENT_DWORDS * IB_ALIGNMENT_DWORDS;

    fn begin(&mut self, address: u64, count: usize) -> Result<()> {
        if count == 0
            || count > Self::LIMIT
            || address < 0x10000
            || address & 3 != 0
            || address >= 1 << 48
            || self.segments.len() == Self::MAX_SEGMENTS
        {
            return Err(Error::invalid("invalid linear graphics ring extent"));
        }
        let end = address + count as u64 * 4;
        if end > 1 << 48
            || self
                .segments
                .iter()
                .any(|r| address < r.end && r.start < end)
        {
            return Err(Error::invalid(
                "overlapping or cyclic graphics ring segments",
            ));
        }
        self.segments.push(address..end);
        Ok(())
    }

    fn space(&mut self, count: usize) -> Result<&mut [u32]> {
        let start = self.words.len();
        if count > Self::LIMIT - start {
            return Err(Error::invalid(
                "expanded graphics ring exceeds the primary IB",
            ));
        }
        self.words.resize(start + count, 0);
        Ok(&mut self.words[start..])
    }

    fn address(pair: &[u32]) -> u64 {
        u64::from(pair[0]) | u64::from(pair[1]) << 32
    }

    fn write(&mut self, address: &[u32], bytes: u64) -> Result<()> {
        let start = Self::address(address);
        let end = start
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("ring write wraps"))?;
        if start & 3 != 0 || end > 1 << 48 {
            return Err(Error::invalid("invalid ring write address"));
        }
        self.writes.push(start..end);
        Ok(())
    }

    fn finish(self) -> Result<Vec<u32>> {
        for write in self.writes {
            if self
                .segments
                .iter()
                .any(|r| write.start < r.end && r.start < write.end)
            {
                return Err(Error::unsupported(
                    "a linear ring cannot modify its own commands",
                ));
            }
        }
        Ok(self.words)
    }
}

impl TableConverter<'_> {
    const INVALIDATE: [u32; 8] = [0xc0065800, 0, u32::MAX, 0x00ff_ffff, 0, 0, 10, 0x80];
    pub(crate) const RING_WAIT_WORDS: usize =
        Self::INVALIDATE.len() + pfp::WAIT_REG_MEM64::WORDS as usize;

    /// Admission can postpone the entire segment before its leading cache
    /// invalidate. Do not scan past any write, release or other command.
    #[doc(hidden)]
    pub fn linear_ring_wait(&self, words: &[u32]) -> Option<usize> {
        if !self.linear_ring() {
            return None;
        }
        let wait = words.strip_prefix(&Self::INVALIDATE)?;
        crate::agc::cmd::packets::HostPackets::new(self.consts).leading_display_wait(wait)
    }

    /// This mode requires immutable, CPU-finalized primary segments. The
    /// consumer must call linear_ring_image before handing them to the GPU.
    #[doc(hidden)]
    pub fn with_linear_ring(mut self) -> Self {
        if self.consts.host == HostGeneration::Gfx12 {
            self.ring_mode = RingMode::Linear;
        }
        self
    }

    pub(crate) fn linear_ring(&self) -> bool {
        self.ring_mode == RingMode::Linear
    }

    /// Read each submitted command range once, after patching. The callback
    /// copies exactly the checked range, never any adjacent scratch data.
    #[doc(hidden)]
    pub fn linear_ring_image(
        &self,
        mut address: u64,
        mut count: u32,
        mut read: impl FnMut(u64, &mut [u32]) -> Result<()>,
    ) -> Result<Vec<u32>> {
        if !self.linear_ring() {
            return Err(Error::unsupported("linear graphics ring not selected"));
        }
        let mut image = Image::default();
        let mut segment = Vec::new();
        loop {
            image.begin(address, count as usize)?;
            segment.resize(count as usize, 0);
            read(address, &mut segment)?;
            match self.append_segment(&mut image, &segment)? {
                Some(next) => (address, count) = next,
                None => return image.finish(),
            }
        }
    }

    fn append_segment(&self, image: &mut Image, mut words: &[u32]) -> Result<Option<(u64, u32)>> {
        // RingBuffer::segmentInvalidate on gfx12, PFP, GL0 scalar
        // invalidate. Never convert arbitrary user command buffers here.
        if !words.starts_with(&Self::INVALIDATE) {
            return Err(Error::unsupported("expected SDK graphics ring invalidate"));
        }
        while let Some(&header) = words.first() {
            let n = packet_dwords(header)
                .filter(|&n| n <= words.len())
                .ok_or_else(|| Error::invalid("truncated graphics ring packet"))?;
            let (packet, rest) = words.split_at(n);
            words = rest;
            let op = header >> 8 & 255;
            match op {
                pfp::INDIRECT_BUFFER::OPCODE => {
                    // Only a final, unconditional graphics CHAIN with VALID.
                    if !rest.is_empty() || header != 0xc0023f00 || packet[3] & !0xfffff != 0x900000
                    {
                        return Err(Error::unsupported("non-terminal chain or nested ring IB"));
                    }
                    return Ok(Some((Image::address(&packet[1..]), packet[3] & 0xfffff)));
                }
                pfp::LOAD_CONTEXT_REG_INDEX::OPCODE
                | pfp::LOAD_SH_REG_INDEX::OPCODE
                | pfp::LOAD_UCONFIG_REG_INDEX::OPCODE => {
                    if n != 5
                        || packet[1] & 3 != 0
                        || packet[2] > 0xffff
                        || packet[3] != 0x8000_0000
                        || packet[4] > 0x3fff
                    {
                        return Err(Error::invalid("unexpected indirect register layout"));
                    }
                    let empty = packet[4] == 0;
                    if empty {
                        nop(image.space(n)?);
                    } else {
                        if Image::address(&packet[1..]) < 0x10000 {
                            return Err(Error::invalid("unbound nonempty ring LOAD"));
                        }
                        image.space(n)?.copy_from_slice(packet);
                    }
                    if op == pfp::LOAD_CONTEXT_REG_INDEX::OPCODE {
                        if rest.first() == Some(&0xc0021000) {
                            self.append_companion(image, packet, rest)?;
                            words = &rest[4..];
                        } else {
                            self.check_slots(Context, rest)
                                .map_err(|_| Error::invalid("missing graphics ring CX suffix"))?;
                        }
                    }
                    continue;
                }
                pkt3::NOP if n == 4 && packet[3] == RingLoad::MARKER => {
                    return Err(Error::invalid("orphaned ring companion"));
                }
                // Explicit straight-line subset. Do not relocate conditional
                // jumps, self-rewriting DMA, multi-draw streams or nested IBs.
                pfp::WRITE_DATA::OPCODE if n >= 5 => {
                    image.write(&packet[2..], (n - 4) as u64 * 4)?
                }
                meg::ATOMIC_MEM::OPCODE if n == meg::ATOMIC_MEM::WORDS as usize => {
                    image.write(&packet[2..], 8)?
                }
                meg::RELEASE_MEM::OPCODE if n == meg::RELEASE_MEM::WORDS as usize => {
                    image.write(&packet[3..], 8)?
                }
                pkt3::NOP => {}
                pkt3::DRAW_INDEX_AUTO if n == 3 => {}
                pfp::PFP_SYNC_ME::OPCODE | pfp::NUM_INSTANCES::OPCODE if n == 2 => {}
                pfp::WAIT_REG_MEM::OPCODE if n == pfp::WAIT_REG_MEM::WORDS as usize => {}
                pfp::WAIT_REG_MEM64::OPCODE if n == pfp::WAIT_REG_MEM64::WORDS as usize => {}
                pfp::CONTEXT_REG_RMW::OPCODE if n == pfp::CONTEXT_REG_RMW::WORDS as usize => {}
                pfp::ACQUIRE_MEM::OPCODE if n == pfp::ACQUIRE_MEM::WORDS as usize => {}
                pkt3::SET_CONTEXT_REG
                | pkt3::SET_SH_REG
                | pkt3::SET_UCONFIG_REG
                | pkt3::SET_UCONFIG_REG_INDEX
                | pkt3::SET_SH_REG_INDEX
                    if n >= 3 => {}
                _ => {
                    return Err(Error::unsupported(format!(
                        "unsupported graphics ring opcode {op:#x}"
                    )))
                }
            }
            image.space(n)?.copy_from_slice(packet);
        }
        Ok(None)
    }

    fn append_companion(&self, image: &mut Image, load: &[u32], rest: &[u32]) -> Result<()> {
        let pairs = self
            .ring_body(rest)
            .map_err(|_| Error::invalid("invalid ring companion"))?;
        let Some(pairs) = pairs else {
            nop(image.space(4)?);
            return Ok(());
        };
        let suffix = image.space(self.size(Context) as usize - load.len())?;
        if pairs.len() != suffix.len().div_ceil(2) {
            return Err(Error::invalid("mismatched ring companion extent"));
        }
        for (pair, dst) in pairs.iter().zip(suffix.chunks_mut(2)) {
            dst[0] = pair.offset;
            if dst.len() == 2 {
                dst[1] = pair.value;
            }
        }
        self.check_slots(Context, suffix)
            .map_err(|_| Error::invalid("invalid ring register slots"))?;
        let mut scan = &suffix[..];
        while let Some(&word) = scan.first() {
            let size = packet_dwords(word)
                .filter(|&k| k <= scan.len())
                .ok_or_else(|| Error::invalid("invalid ring suffix length"))?;
            if word >> 8 & 255 != pkt3::NOP && (load[4] == 0 || (word ^ load[0]) & 1 != 0) {
                return Err(Error::invalid("mismatched ring suffix predicate or count"));
            }
            scan = &scan[size..];
        }
        Ok(())
    }
}
