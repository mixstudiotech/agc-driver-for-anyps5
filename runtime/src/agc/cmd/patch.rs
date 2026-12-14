//! Patch exports over the game's host PM4 (PLAN §5.3).

use super::packets::HostPackets;
use super::tables::{RingLoad, TableConverter};
use super::view::{AcquireLayout, AddressFields, PacketHeader, PacketView};
pub use super::view::{PatchError, PatchResult, SCE_AGC_ERROR_PACKET_MISMATCH};
use super::{CpParameter, HostGeneration};
use crate::agc::header;
use crate::agc::target::{Op, Patch, Queue, ReleaseData};
use crate::amd::defs::{
    cp_gfx11::{meg::RELEASE_MEM as Release, pfp},
    gfx115, gfx12,
    host_map::{Bank, Class, Entry},
    pkt3, PacketField,
};
use crate::gpu::agc::NOP_PAD;
use crate::ir::RegisterBank;
use crate::{Error, Result};
use std::sync::atomic::{AtomicU32, Ordering};

use pfp::{
    COND_EXEC as Cond, DMA_DATA as Dma, INDIRECT_BUFFER as Ib, REWIND as Rewind,
    WRITE_DATA as Write,
};

/// Applies a patch using the packet at the supplied address and the device's constants.
pub struct Patcher<'a> {
    tables: &'a TableConverter<'a>,
}

impl<'a> Patcher<'a> {
    const WRITE_PREFIX: usize = Write::WORDS as usize - 1;
    const MAX_NOP_DWORDS: usize = 0x4000;

    pub fn new(tables: &'a TableConverter<'a>) -> Self {
        Self { tables }
    }

    /// A resized converted table takes its input from the converter's retained guest pairs.
    pub fn resizes_copy(&self, address: u64) -> bool {
        self.tables.owns_copy(address)
    }

    /// Applies the ABI's typed operation. `address` is the command's guest VA, which can differ
    /// from the CPU mapping during replay. Include any restore capture or context LOAD slots
    /// in `words`.
    ///
    /// # Safety
    /// For an indirect patch, the referenced guest table must satisfy the corresponding
    /// `indirect_*` method's memory contract.
    pub unsafe fn apply(
        &self,
        words: &mut [u32],
        queue: Queue,
        address: u64,
        patch: Patch,
    ) -> PatchResult<()> {
        match patch {
            Patch::Nop => self.set_nop(words),
            Patch::Predicate(value) => self.set_packet_predication(words, value),
            Patch::CondExecAddress(value) => self.cond_exec_set_command_address(words, value),
            Patch::CondExecEnd(end) => self.cond_exec_set_end(words, address, end),
            Patch::Rewind(valid) => self.rewind_set_state(words, valid),
            Patch::WriteDataAddress(value) => {
                self.write_data_set_address_or_offset(words, queue, value)
            }
            Patch::WriteDataCachePolicy(policy) => self.write_data_set_cache_policy(words, policy),
            Patch::WriteDataDestination { dst, compute } => {
                self.write_data_set_dst(words, dst, compute)
            }
            Patch::DmaDestination(value) => self.dma_set_destination(words, value),
            Patch::DmaSource(value) => self.dma_set_source(words, value),
            Patch::JumpTarget { target, dwords } => self.jump_set_target(words, target, dwords),
            Patch::JumpTargetPolicy { target, dwords, policy } => {
                self.jump_set_target_and_policy(words, target, dwords, policy)
            }
            Patch::ReleaseAddress(value) => self.release_set_address(words, value),
            Patch::ReleaseData(value) => self.release_set_data(words, value),
            Patch::ReleaseCaches(gcr) => self.release_set_gcr_cntl(words, queue, gcr),
            Patch::ReleaseEvent(event) => self.release_set_type(words, queue, event),
            Patch::WaitAddress(value) => self.wait_set_address(words, value),
            Patch::WaitFunction(function) => self.wait_set_compare_function(words, function),
            Patch::WaitMask(mask) => self.wait_set_mask(words, mask),
            Patch::WaitReference(reference) => self.wait_set_reference(words, reference),
            // SAFETY: the caller provides the table memory required by the specific operation.
            Patch::IndirectAddress { bank, address } => unsafe {
                self.indirect_set_address(words, bank, address)
            },
            Patch::IndirectCount {
                bank,
                count,
                add: true,
            } => unsafe { self.indirect_add_registers(words, bank, count) },
            Patch::IndirectCount {
                bank,
                count,
                add: false,
            } => unsafe { self.indirect_set_num_registers(words, bank, count) },
            Patch::AcquireEngine(engine) => self.acquire_set_engine(words, queue, engine),
        }
    }

    /// The words a single-packet patch works on, including the restore capture (D75) or the
    /// context LOAD slots (D84) that the encoder wrote beside the first packet.
    ///
    /// # Safety
    /// `packet` is a command a record export returned. Its entire footprint is readable and
    /// exclusively writable for the returned borrow. Native mapping checks do not replace
    /// that contract; without a native backend the offline caller supplies the whole range.
    pub unsafe fn command<'w>(&self, packet: *mut u32) -> PatchResult<&'w mut [u32]> {
        // SAFETY: the caller's contract: a recorded packet starts at `packet`.
        let header = unsafe { PacketHeader::read(packet) }?;
        let length = header.dwords();
        if AcquireLayout::is_header(header) {
            #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
            use crate::agc::driver::{anyps5::Anyps5, memory::GuestAccess};
            #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
            let address = packet as u64;
            #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
            if !GuestAccess::<Anyps5>::mapped_range(address, (AcquireLayout::PREFIX_DWORDS * 4) as u64, true) {
                return Err(Error::invalid("compound acquire prefix is not writable memory").into());
            }
            // SAFETY: the native query above or the offline caller's complete-range contract.
            let prefix = unsafe { std::slice::from_raw_parts(packet, AcquireLayout::PREFIX_DWORDS) };
            let layout = AcquireLayout::from_prefix(prefix)?.ok_or(PatchError::PacketMismatch)?;
            #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
            if !GuestAccess::<Anyps5>::mapped_range(address, (layout.dwords() * 4) as u64, true) {
                return Err(Error::invalid("compound acquire footprint is not writable memory").into());
            }
            // SAFETY: the native query above or the offline caller's fixed-footprint contract.
            layout.check(unsafe { std::slice::from_raw_parts(packet, layout.dwords()) }, self.tables.constants().host, true)?;
            // SAFETY: the caller grants exclusive patch access to this complete command.
            return Ok(unsafe { std::slice::from_raw_parts_mut(packet, layout.dwords()) });
        }
        // SAFETY: the header says the packet has `length` dwords.
        let first = unsafe { std::slice::from_raw_parts(packet, length) };
        let first = PacketView::new(first)?;
        let total = if let Some(size) = self.tables.context_load_size(&first)? {
            // SAFETY: both context LOAD layouts include a tail packet. Inspect
            // its header before constructing the slice, which may be just 9 DW.
            let tail = unsafe { PacketHeader::read(packet.add(length)) }?;
            if RingLoad::compact(tail)? { RingLoad::DWORDS } else { size }
        } else if let Some(fields) = self.direct_context(&first) {
            fields.dwords() as usize
        } else if let Some(size) = self.flip_words(&first) {
            size
        } else if self.parameter(&first).is_some() {
            // SAFETY: the encoder wrote the capture right after every parameter packet.
            length + unsafe { PacketHeader::read(packet.add(length)) }?.dwords()
        } else {
            length
        };
        // SAFETY: the caller provides the complete command written by the encoder.
        Ok(unsafe { std::slice::from_raw_parts_mut(packet, total) })
    }

    /// Cancels a packet and its companions, keeping their lengths and payloads as OpenAGC does.
    /// A maximum-length non-NOP needs a NOP and a one-dword pad.
    pub fn set_nop(&self, words: &mut [u32]) -> PatchResult<()> {
        let length = self.patch_dwords(words)?;
        // Once the CX LOAD is cancelled its private marker must no longer
        // name a body. Preserve the two original packet boundaries.
        if self.tables.linear_ring() && length == RingLoad::DWORDS
            && PacketHeader::decode(words[0])?.opcode() == pfp::LOAD_CONTEXT_REG_INDEX::OPCODE
        {
            crate::gpu::agc::nop(&mut words[5..length]);
        }
        let mut tail = &mut words[..length];
        while let Some(&first) = tail.first() {
            let length = PacketHeader::decode(first)?.dwords();
            let (packet, rest) = tail.split_at_mut(length);
            Self::nop_packet(packet)?;
            tail = rest;
        }
        Ok(())
    }

    fn nop_packet(packet: &mut [u32]) -> Result<()> {
        if packet.len() == 1 {
            return Ok(());
        }
        let len = packet.len().min(Self::MAX_NOP_DWORDS);
        packet[0] = header(pkt3::NOP, len as u32, packet[0] & 0xff)?;
        if len < packet.len() {
            packet[len] = NOP_PAD;
        }
        Ok(())
    }

    /// Updates the packet and its companion headers together (D75, D84). The bytes written to
    /// the restore slot keep an unconditional parameter header for replay at the next preamble.
    pub fn set_packet_predication(&self, words: &mut [u32], enabled: bool) -> PatchResult<()> {
        let length = self.patch_dwords(words)?;
        if length == RingLoad::DWORDS && PacketView::new(&*words)?.header().opcode() == pfp::LOAD_CONTEXT_REG_INDEX::OPCODE {
            // Predicate actual state changes, never the IB call that contains them.
            return self.tables.edit_load(RegisterBank::Context, &mut words[..length],
                |expanded| Self::predicate_packets(expanded, enabled));
        }
        Self::predicate_packets(&mut words[..length], enabled)
    }

    fn direct_context(&self, first: &PacketView<&[u32]>) -> Option<super::gfx12::ContextFields> {
        if self.tables.constants().host != HostGeneration::Gfx12 { return None; }
        super::gfx12::ContextFields::compound(first.words())
    }

    fn patch_dwords(&self, words: &[u32]) -> PatchResult<usize> {
        if let Some(layout) = AcquireLayout::from_prefix(words)? {
            layout.check(words, self.tables.constants().host, true)?;
            return Ok(layout.dwords());
        }
        let first = PacketView::new(words)?;
        let length = first.header().dwords();
        let tail = &words[length..];
        if let Some(size) = self.tables.context_load_size(&first)? {
            let header = PacketHeader::decode(*tail.first().ok_or(PatchError::PacketMismatch)?)?;
            if RingLoad::compact(header)? {
                self.tables.ring_body(tail)?;
                return Ok(RingLoad::DWORDS);
            }
            self.tables.check_slots(RegisterBank::Context, tail)?;
            return Ok(size);
        }
        if let Some(fields) = self.direct_context(&first) {
            use super::gfx12::ContextFields;
            let size = fields.dwords() as usize;
            let mut extra = words.get(length..size).ok_or(PatchError::PacketMismatch)?;
            while !extra.is_empty() {
                let packet = PacketView::new(extra)?;
                match fields {
                    ContextFields::Hull => {
                        if packet.words().len() != 3 || !matches!(packet.header().opcode(), pkt3::NOP | pfp::SET_UCONFIG_REG_INDEX::OPCODE) {
                            return Err(PatchError::PacketMismatch);
                        }
                    }
                    ContextFields::View(_) | ContextFields::Depth => {
                        packet.expect(pkt3::SET_CONTEXT_REG, 3)?;
                    }
                    _ => packet.expect(pfp::CONTEXT_REG_RMW::OPCODE, pfp::CONTEXT_REG_RMW::WORDS)?,
                }
                extra = &extra[packet.words().len()..];
            }
            return Ok(size);
        }
        if let Some(size) = self.flip_words(&first) {
            let payload = PacketView::new(tail)?;
            payload.expect(Write::OPCODE, Self::WRITE_PREFIX as u32 + 3)?;
            PacketView::new(&tail[payload.header().dwords()..])?.expect(Release::OPCODE, Release::WORDS)?;
            return Ok(size);
        }
        Ok(length + self.capture_length(&first, tail).unwrap_or(0))
    }

    /// Only the flip encoder can address these private mailbox words. Its claim,
    /// payload and EOP publication are one patchable command.
    fn flip_words(&self, packet: &PacketView<&[u32]>) -> Option<usize> {
        use crate::amd::defs::cp_gfx11::meg::ATOMIC_MEM as A;
        HostPackets::new(self.tables.constants()).is_flip_claim(packet.words())
            .then_some((A::WORDS + Release::WORDS) as usize + Self::WRITE_PREFIX + 3)
    }

    /// Predicates each packet in the range. Validate the entire span before changing any header.
    pub fn set_range_predication(&self, words: &mut [u32], enabled: bool) -> PatchResult<()> {
        let mut tail = &*words;
        while !tail.is_empty() {
            let packet = PacketView::new(tail)?;
            tail = &tail[packet.header().dwords()..];
        }
        Self::predicate_packets(words, enabled)
    }

    fn predicate_packets(mut tail: &mut [u32], enabled: bool) -> PatchResult<()> {
        while let Some(first) = tail.first_mut() {
            let length = PacketHeader::decode(*first)?.dwords();
            Self::predicate(first, enabled);
            tail = &mut tail[length..];
        }
        Ok(())
    }

    fn predicate(word: &mut u32, enabled: bool) {
        *word = (*word & !PacketHeader::PREDICATE) | u32::from(enabled);
    }

    fn capture_length(&self, first: &PacketView<&[u32]>, tail: &[u32]) -> Option<usize> {
        let parameter = self.parameter(first)?;
        let capture = PacketView::new(tail).ok()?;
        let length = Self::WRITE_PREFIX + parameter.dwords() as usize;
        capture.expect(Write::OPCODE, length as u32).ok()?;

        // HostPackets captures the whole parameter packet with a confirmed ME memory write.
        // Match its slot and payload so that an adjacent ordinary WRITE_DATA remains independent.
        let address =
            AddressFields(Write::DST_MEM_ADDR_LO, Write::DST_MEM_ADDR_HI).get(capture.words());
        let control = Write::DST_SEL.field.put(Write::enums::dst_sel::MEMORY)
            | Write::WR_CONFIRM.field.put(1);
        let body = &capture.words()[Self::WRITE_PREFIX..];
        (address == self.tables.constants().restore(parameter)
            && capture.words()[Write::DST_SEL.dword as usize] == control
            && body[0] == first.words()[0] & !PacketHeader::PREDICATE
            && body[1..] == first.words()[1..])
            .then_some(length)
    }

    fn parameter(&self, packet: &PacketView<&[u32]>) -> Option<CpParameter> {
        use pfp::SET_UCONFIG_REG_INDEX as Index;
        use CpParameter as P;
        let header = packet.header();
        let parameter = match header.opcode() {
            pfp::INDEX_BASE::OPCODE => P::IndexBase,
            pfp::INDEX_BUFFER_SIZE::OPCODE => P::IndexCount,
            pfp::NUM_INSTANCES::OPCODE => P::Instances,
            pfp::SET_PREDICATION::OPCODE => P::Predication,
            pfp::SET_BASE::OPCODE if packet.field(pfp::SET_BASE::BASE_INDEX).ok()? == 1 => {
                if header.compute_shader() {
                    P::DispatchBase
                } else {
                    P::DrawBase
                }
            }
            Index::OPCODE
                if packet.field(Index::INDEX).ok()? == Index::enums::index::INDEX_TYPE =>
            {
                let offset = match self.tables.constants().host {
                    HostGeneration::Gfx115 => gfx115::VGT_INDEX_TYPE::OFFSET,
                    HostGeneration::Gfx12 => gfx12::VGT_INDEX_TYPE::OFFSET,
                } / 4
                    - RegisterBank::UserConfig.base();
                if packet.field(Index::REG_OFFSET).ok()? != offset {
                    return None;
                }
                P::IndexType
            }
            _ => return None,
        };
        (header.dwords() == parameter.dwords() as usize).then_some(parameter)
    }

    /// SDK selector zero is NOP data, with a null result for a one-dword NOP. The register
    /// range selector reads past the offset to the first value (including late-fill ranges).
    pub fn get_data_packet_payload_address(
        &self,
        words: &mut [u32],
        selector: i32,
    ) -> PatchResult<Option<*mut u32>> {
        let mut packet = PacketView::new(words)?;
        let opcode = packet.header().opcode();
        let start = if selector == 0 && opcode == pkt3::NOP {
            1
        } else if selector != 0
            && packet.header().dwords() >= 3
            && matches!(
                opcode,
                pkt3::SET_SH_REG | pkt3::SET_UCONFIG_REG | pfp::SET_UCONFIG_REG_INDEX::OPCODE
            )
        {
            2
        } else {
            return Err(PatchError::PacketMismatch);
        };
        Ok(packet
            .words_mut()
            .get_mut(start)
            .map(|word| word as *mut u32))
    }

    /// Both graphics and async COND_EXEC store the condition address in the same fields.
    pub fn cond_exec_set_command_address(
        &self,
        words: &mut [u32],
        address: u64,
    ) -> PatchResult<()> {
        let mut packet = Self::expect(words, Cond::OPCODE, Cond::WORDS)?;
        Ok(AddressFields(Cond::ADDR_LO, Cond::ADDR_HI).set(packet.words_mut(), address)?)
    }

    /// The skip count runs from the end of this COND_EXEC to `end`, in host dwords.
    pub fn cond_exec_set_end(&self, words: &mut [u32], address: u64, end: u64) -> PatchResult<()> {
        let mut packet = Self::expect(words, Cond::OPCODE, Cond::WORDS)?;
        let bytes = address
            .checked_add(u64::from(Cond::WORDS) * 4)
            .and_then(|start| end.checked_sub(start))
            .filter(|bytes| bytes & 3 == 0 && address & 3 == 0)
            .ok_or_else(|| Error::invalid("invalid COND_EXEC end address"))?;
        let count =
            u32::try_from(bytes / 4).map_err(|_| Error::invalid("COND_EXEC span is too large"))?;
        packet.set_field(Cond::EXEC_COUNT, count)
    }

    /// Publishes the REWIND valid bit after the CPU's preceding writes to the command stream.
    /// The layout of this field agrees on PFP and MEC. Recording on MEC is disabled by D80.
    pub fn rewind_set_state(&self, words: &mut [u32], valid: bool) -> PatchResult<()> {
        let mut packet = Self::expect(words, Rewind::OPCODE, Rewind::WORDS)?;
        let control = &mut packet.words_mut()[Rewind::VALID.dword as usize];
        let value = Rewind::VALID.field.set(*control, u32::from(valid));
        // SAFETY: a PM4 dword is aligned for AtomicU32 on the driver hosts. The caller owns the
        // CPU mapping during this patch. The GPU can be polling it independently.
        unsafe { AtomicU32::from_ptr(control).store(value, Ordering::Release) };
        Ok(())
    }

    pub fn write_data_set_address_or_offset(
        &self,
        words: &mut [u32],
        queue: Queue,
        address: u64,
    ) -> PatchResult<()> {
        let mut packet = Self::write_data(words)?;
        let old = self.write_destination(&packet)?;
        let count = Self::write_count(&packet)?;
        let address = self.encode_write_address(old, address, count, queue)?;
        Ok(old.fields().set(packet.words_mut(), address)?)
    }

    /// The title's cache policy for the write, as the recording encodes it (D92).
    pub fn write_data_set_cache_policy(&self, words: &mut [u32], policy: u32) -> PatchResult<()> {
        let mut packet = Self::write_data(words)?;
        if policy > Write::CACHE_POLICY.field.get(u32::MAX) {
            return Err(Error::invalid("invalid guest WRITE_DATA cache policy").into());
        }
        if self.encodes_cache_policy() {
            packet.set_field(Write::CACHE_POLICY, policy)?;
        }
        Ok(())
    }

    /// The PS5 and gfx11.5 share the CP cache policy encoding; gfx12's bits there are temporal
    /// hints, which keep the recording's default (`HostPackets`).
    fn encodes_cache_policy(&self) -> bool {
        self.tables.constants().host == HostGeneration::Gfx115
    }

    /// Converts the SDK destination and, on graphics, its packed engine bit. Reinterpret the
    /// original guest operand under the new destination, just as in a fresh recording.
    pub fn write_data_set_dst(
        &self,
        words: &mut [u32],
        dst: u32,
        compute: bool,
    ) -> PatchResult<()> {
        let mut packet = Self::write_data(words)?;
        let (select, pfp, queue) = if compute && dst <= 0xf {
            (dst, false, Queue::Compute)
        } else if !compute && dst <= 0x1f {
            (dst >> 1, dst & 1 != 0, Queue::Graphics)
        } else {
            return Err(Error::invalid("invalid guest WRITE_DATA destination").into());
        };
        let next = WriteDestination::from_guest(select)?;
        let old = self.write_destination(&packet)?;
        let address = old.fields().get(packet.words());
        let guest = match old {
            WriteDestination::Register => self.guest_register(address)?,
            WriteDestination::Gds => (address - self.tables.constants().gds) / 4,
            WriteDestination::Memory => address,
        };
        let count = Self::write_count(&packet)?;
        let address = self.encode_write_address(next, guest, count, queue)?;
        // The register and memory layouts use different low-bit masks. Clear both words
        // before writing an operand of a different kind.
        if old == WriteDestination::Register || next == WriteDestination::Register {
            next.fields().check(address)?;
            packet.words_mut()[Write::DST_MEM_ADDR_LO.dword as usize] = 0;
            packet.words_mut()[Write::DST_MEM_ADDR_HI.dword as usize] = 0;
        }
        next.fields().set(packet.words_mut(), address)?;
        packet.set_field(Write::DST_SEL, next.select())?;
        packet.set_field(Write::ENGINE_SEL, u32::from(pfp))
    }

    fn write_data(words: &mut [u32]) -> PatchResult<PacketView<&mut [u32]>> {
        let packet = PacketView::new(words)?;
        if packet.header().opcode() != Write::OPCODE
            || packet.header().dwords() < Write::WORDS as usize
        {
            return Err(PatchError::PacketMismatch);
        }
        Ok(packet)
    }

    fn write_count(packet: &PacketView<&mut [u32]>) -> PatchResult<u32> {
        let values = (packet.header().dwords() - Self::WRITE_PREFIX) as u32;
        Ok(if packet.field(Write::ADDR_INCR)? == 0 {
            values
        } else {
            1
        })
    }

    fn write_destination(&self, packet: &PacketView<&mut [u32]>) -> PatchResult<WriteDestination> {
        use Write::enums::dst_sel as Dst;
        match packet.field(Write::DST_SEL)? {
            Dst::MEM_MAPPED_REGISTER => Ok(WriteDestination::Register),
            Dst::MEMORY => {
                let address = WriteDestination::Memory.fields().get(packet.words());
                Ok(if self.gds().contains(address, 4) {
                    WriteDestination::Gds
                } else {
                    WriteDestination::Memory
                })
            }
            _ => Err(PatchError::PacketMismatch),
        }
    }

    fn encode_write_address(
        &self,
        dst: WriteDestination,
        address: u64,
        count: u32,
        queue: Queue,
    ) -> Result<u64> {
        match dst {
            WriteDestination::Register => self.register_run(address, count, queue),
            WriteDestination::Memory => Ok(address),
            WriteDestination::Gds => self.gds().address(address, count * 4, 4),
        }
    }

    pub fn dma_set_destination(&self, words: &mut [u32], address: u64) -> PatchResult<()> {
        use Dma::enums::dst_sel as Dst;
        let mut packet = Self::expect(words, Dma::OPCODE, Dma::WORDS)?;
        let fields = AddressFields(Dma::DST_ADDR_LO, Dma::DST_ADDR_HI);
        let address = match packet.field(Dma::DST_SEL)? {
            Dst::DST_ADDR_USING_L2 => self.dma_address(&packet, fields, address)?,
            Dst::DST_NOWHERE => return Ok(()),
            _ => return Err(PatchError::PacketMismatch),
        };
        Ok(fields.set(packet.words_mut(), address)?)
    }

    pub fn dma_set_source(&self, words: &mut [u32], address: u64) -> PatchResult<()> {
        use Dma::enums::src_sel as Src;
        let mut packet = Self::expect(words, Dma::OPCODE, Dma::WORDS)?;
        let fields = AddressFields(Dma::SRC_ADDR_LO_OR_DATA, Dma::SRC_ADDR_HI);
        let value = match packet.field(Dma::SRC_SEL)? {
            Src::SRC_ADDR_USING_L2 => self.dma_address(&packet, fields, address)?,
            Src::DATA => u64::from(address as u32),
            _ => return Err(PatchError::PacketMismatch),
        };
        Ok(fields.set(packet.words_mut(), value)?)
    }

    fn dma_address(
        &self,
        packet: &PacketView<&mut [u32]>,
        fields: AddressFields,
        address: u64,
    ) -> PatchResult<u64> {
        let gds = self.gds();
        let bytes = packet.field(Dma::BYTE_COUNT)?;
        if gds.contains(fields.get(packet.words()), bytes) {
            Ok(gds.address(address, bytes, 1)?)
        } else {
            Ok(address)
        }
    }

    fn gds(&self) -> Gds {
        Gds(self.tables.constants().gds)
    }

    /// The SDK patch keeps engine's low bit, unlike the recording export's enum check.
    /// Graphics uses ENGINE_SEL or PWS_STAGE_SEL; MEC can only keep its reserved word clear.
    pub fn acquire_set_engine(&self, words: &mut [u32], queue: Queue, engine: u32) -> PatchResult<()> {
        use crate::amd::defs::cp_gfx11::mec::ACQUIRE_MEM as M;
        use pfp::ACQUIRE_MEM as A;
        let engine = engine & 1;
        let offset = if let Some(layout) = AcquireLayout::from_prefix(words)? {
            if queue == Queue::Compute { return Err(PatchError::PacketMismatch) }
            layout.check(words, self.tables.constants().host, false)?;
            layout.acquire_offset()
        } else { 0 };
        let mut packet = Self::expect(&mut words[offset..], A::OPCODE, A::WORDS)?;
        let pws1 = A::PWS_ENA.get(packet.words()) != 0;
        let pws2 = A::PWS_ENA2.get(packet.words()) != 0;
        if pws1 || pws2 {
            if queue == Queue::Compute || !pws1 || !pws2 || A::PWS_STAGE_SEL.get(packet.words()) > A::enums::pws_stage_sel::CP_ME
                || A::ENGINE_SEL.get(packet.words()) != 0
            {
                return Err(PatchError::PacketMismatch);
            }
            let stage = if engine == 0 { A::enums::pws_stage_sel::CP_PFP } else { A::enums::pws_stage_sel::CP_ME };
            packet.set_field(A::PWS_STAGE_SEL, stage)?;
        } else {
            // These record exports widen graphics acquires to the full range. MEC uses
            // a different size-high width and ordinal2 is entirely reserved on that engine.
            let p = packet.words();
            if p[1] == 0 && p[2] == u32::MAX && p[3] == M::COHER_SIZE_HI.field.mask() && p[4] == 0 && p[5] == 0 {
                return if engine == 0 { Ok(()) } else {
                    Err(Error::unsupported("the MEC acquire has no selectable PFP/ME engine").into())
                };
            }
            if queue == Queue::Compute { return Err(PatchError::PacketMismatch) }
            if p[2] != u32::MAX || p[3] != A::COHER_SIZE_HI.field.mask() || p[4] != 0 || p[5] != 0 {
                return Err(PatchError::PacketMismatch);
            }
            packet.set_field(A::ENGINE_SEL, engine)?;
        }
        Ok(())
    }

    /// The legacy and cache-policy jump exports change this same address and size.
    pub fn jump_set_target(&self, words: &mut [u32], target: u64, dwords: u32) -> PatchResult<()> {
        let mut packet = Self::expect(words, Ib::OPCODE, Ib::WORDS)?;
        let address = AddressFields(Ib::IB_BASE_LO, Ib::IB_BASE_HI);
        address.check(target)?;
        packet.set_field(Ib::IB_SIZE, dwords)?;
        address.set(packet.words_mut(), target)?;
        Ok(())
    }

    /// The cache-policy jump export also sets the policy the CP fetches the target with.
    pub fn jump_set_target_and_policy(&self, words: &mut [u32], target: u64, dwords: u32, policy: u32) -> PatchResult<()> {
        if policy > Ib::CACHE_POLICY.field.get(u32::MAX) {
            return Err(Error::invalid("invalid guest jump cache policy").into());
        }
        self.jump_set_target(words, target, dwords)?;
        if self.encodes_cache_policy() {
            Self::expect(words, Ib::OPCODE, Ib::WORDS)?.set_field(Ib::CACHE_POLICY, policy)?;
        }
        Ok(())
    }

    pub fn release_set_address(&self, words: &mut [u32], address: u64) -> PatchResult<()> {
        use Release::enums::data_sel as Data;
        let mut packet = Self::expect(words, Release::OPCODE, Release::WORDS)?;
        let lo = match packet.field(Release::DATA_SEL)? {
            Data::NONE => {
                // An address with DATA_SEL=NONE is ignored. The encoder keeps the raw word.
                packet.words_mut()[Release::ADDRESS_LO_32B.dword as usize] = address as u32;
                return packet.set_field(Release::ADDRESS_HI, (address >> 32) as u32);
            }
            Data::SEND_32_BIT_LOW => Release::ADDRESS_LO_32B,
            Data::SEND_64_BIT_DATA | Data::SEND_GPU_CLOCK_COUNTER => Release::ADDRESS_LO_64B,
            _ => return Err(PatchError::PacketMismatch),
        };
        Ok(AddressFields(lo, Release::ADDRESS_HI).set(packet.words_mut(), address)?)
    }

    pub fn release_set_data(&self, words: &mut [u32], data: u64) -> PatchResult<()> {
        use Release::enums::data_sel as Data;
        let mut packet = Self::expect(words, Release::OPCODE, Release::WORDS)?;
        let data = match packet.field(Release::DATA_SEL)? {
            Data::SEND_32_BIT_LOW => u64::from(data as u32),
            Data::SEND_64_BIT_DATA => data,
            _ => return Err(Error::invalid("RELEASE_MEM has no immediate payload").into()),
        };
        Ok(AddressFields(Release::DATA_LO, Release::DATA_HI).set(packet.words_mut(), data)?)
    }

    pub fn release_set_gcr_cntl(
        &self,
        words: &mut [u32],
        queue: Queue,
        gcr: u32,
    ) -> PatchResult<()> {
        let mut packet = Self::expect(words, Release::OPCODE, Release::WORDS)?;
        let event = packet.field(Release::EVENT_TYPE)?;
        self.release_control(&mut packet, queue, event, gcr)
    }

    pub fn release_set_type(&self, words: &mut [u32], queue: Queue, event: u32) -> PatchResult<()> {
        let mut packet = Self::expect(words, Release::OPCODE, Release::WORDS)?;
        let gcr = packet.field(Release::GCR_CNTL)?;
        self.release_control(&mut packet, queue, event, gcr)
    }

    fn release_control(
        &self,
        packet: &mut PacketView<&mut [u32]>,
        queue: Queue,
        event: u32,
        gcr: u32,
    ) -> PatchResult<()> {
        use Release::enums::data_sel as Data;
        let data = match packet.field(Release::DATA_SEL)? {
            Data::NONE => ReleaseData::None,
            Data::SEND_32_BIT_LOW => ReleaseData::Value32(0),
            Data::SEND_64_BIT_DATA => ReleaseData::Value64(0),
            Data::SEND_GPU_CLOCK_COUNTER => ReleaseData::Timestamp,
            _ => return Err(PatchError::PacketMismatch),
        };
        // The recorded host event is the only event available after normalization. Reuse the
        // encoder's event, shader-done and cache rules with that event or its replacement.
        let mut encoded = [0; Release::WORDS as usize];
        HostPackets::new(self.tables.constants()).write(
            &Op::Release {
                event,
                gcr,
                address: 0,
                data,
                interrupt: 0,
                context: 0,
                destination: 0,
                cache_policy: 0,
            },
            queue,
            &mut encoded,
        )?;
        for field in [Release::EVENT_TYPE, Release::EVENT_INDEX, Release::GCR_CNTL] {
            packet.set_field(field, field.get(&encoded))?;
        }
        Ok(())
    }

    pub fn wait_set_address(&self, words: &mut [u32], address: u64) -> PatchResult<()> {
        let (mut packet, layout) = WaitLayout::view(words)?;
        Ok(layout.address.set(packet.words_mut(), address)?)
    }

    pub fn wait_set_compare_function(&self, words: &mut [u32], function: u32) -> PatchResult<()> {
        let (mut packet, layout) = WaitLayout::view(words)?;
        if function > 6 {
            return Err(Error::invalid("invalid WAIT_REG_MEM compare function").into());
        }
        packet.set_field(layout.function, function)
    }

    pub fn wait_set_mask(&self, words: &mut [u32], mask: u32) -> PatchResult<()> {
        let (mut packet, layout) = WaitLayout::view(words)?;
        packet.set_field(layout.mask, mask)
    }

    pub fn wait_set_reference(&self, words: &mut [u32], reference: u64) -> PatchResult<()> {
        let (mut packet, layout) = WaitLayout::view(words)?;
        packet.set_field(layout.reference, reference as u32)?;
        if let Some(hi) = layout.reference_hi {
            packet.set_field(hi, (reference >> 32) as u32)?;
        }
        Ok(())
    }

    /// # Safety
    /// The LOAD points at a private StateBuffer chunk. The old prefix and appended pairs
    /// are readable, the new tail is exclusively writable, and they are disjoint from `words`.
    pub unsafe fn indirect_add_registers(
        &self,
        words: &mut [u32],
        bank: RegisterBank,
        count: u32,
    ) -> PatchResult<()> {
        // SAFETY: the caller owns the StateBuffer chunk and has initialized the new pairs.
        self.tables.edit_load(bank, words, |load| unsafe { self.tables.add_registers(bank, load, count) })
    }

    /// # Safety
    /// For a nonempty LOAD, the replacement guest table is readable for the current count,
    /// disjoint from `words` and free of concurrent writes.
    pub unsafe fn indirect_set_address(
        &self,
        words: &mut [u32],
        bank: RegisterBank,
        address: u64,
    ) -> PatchResult<()> {
        // SAFETY: the caller supplies the readable replacement.
        self.tables.edit_load(bank, words, |load| unsafe { self.tables.set_address(bank, load, address) })
    }

    /// # Safety
    /// This is a caller-owned table or a zero-count reservation being bound to existing pairs.
    /// Any additional guest pairs at its current address are initialized, readable for the call,
    /// disjoint from `words` and free of concurrent writes.
    pub unsafe fn indirect_set_num_registers(
        &self,
        words: &mut [u32],
        bank: RegisterBank,
        count: u32,
    ) -> PatchResult<()> {
        // SAFETY: the caller supplies the extended guest table if needed.
        self.tables.edit_load(bank, words, |load| unsafe { self.tables.set_count(bank, load, count) })
    }

    pub fn branch_set_compare_address(&self, _words: &mut [u32], _address: u64) -> PatchResult<()> {
        Self::branch_unsupported()
    }

    /// Also handles the legacy export without a cache-policy argument.
    pub fn branch_set_then_target(
        &self,
        _words: &mut [u32],
        _target: u64,
        _dwords: u32,
    ) -> PatchResult<()> {
        Self::branch_unsupported()
    }

    /// Also handles the legacy export without a cache-policy argument.
    pub fn branch_set_else_target(
        &self,
        _words: &mut [u32],
        _target: u64,
        _dwords: u32,
    ) -> PatchResult<()> {
        Self::branch_unsupported()
    }

    fn branch_unsupported() -> PatchResult<()> {
        Err(Error::unsupported("the 14-dword console branch has no host PM4 form (D79)").into())
    }

    fn expect(words: &mut [u32], opcode: u32, dwords: u32) -> PatchResult<PacketView<&mut [u32]>> {
        let packet = PacketView::new(words)?;
        packet.expect(opcode, dwords)?;
        Ok(packet)
    }

    /// WRITE_DATA can transfer unchanged register values only. Like the encoder, follow
    /// the generated map for the whole run so the CP still sees consecutive host registers.
    fn register_run(&self, guest: u64, count: u32, queue: Queue) -> Result<u64> {
        let (bank, first) = Self::register_slot(guest).ok_or_else(|| {
            Error::unsupported("WRITE_DATA address is outside the translated register banks")
        })?;
        let first_host = self.host_register(bank, first, queue)?;
        for delta in 1..count {
            if self.host_register(bank, first + delta, queue)? != first_host + delta {
                return Err(Error::unsupported(
                    "WRITE_DATA register operands are nonconsecutive on the host",
                ));
            }
        }
        Ok(u64::from(first_host))
    }

    fn host_register(&self, bank: Bank, dword: u32, queue: Queue) -> Result<u32> {
        let entry = self
            .tables
            .constants()
            .host
            .register_map()
            .get(bank, dword)
            .filter(Self::write_register)
            .ok_or_else(|| {
                Error::unsupported("WRITE_DATA register needs a value conversion or indexed write")
            })?;
        let host = entry.host();
        if host.bank == Bank::Context && queue != Queue::Graphics {
            return Err(Error::unsupported(
                "context register accesses require a graphics queue",
            ));
        }
        Ok(Self::bank_base(host.bank) + u32::from(host.dword))
    }

    fn guest_register(&self, host: u64) -> Result<u64> {
        // An unchanged register is common. For a MOVE, the generated map guarantees that
        // there is only one guest writer for the host register.
        if let Some((bank, dword)) = Self::register_slot(host) {
            if self
                .host_register(bank, dword, Queue::Graphics)
                .ok()
                .map(u64::from)
                == Some(host)
            {
                return Ok(host);
            }
        }
        let map = self.tables.constants().host.register_map();
        for bank in Bank::ALL {
            for dword in 0..bank.dwords() {
                if let Some(entry) = map.get(bank, dword).filter(Self::write_register) {
                    let target = entry.host();
                    if u64::from(Self::bank_base(target.bank) + u32::from(target.dword)) == host {
                        return Ok(u64::from(Self::bank_base(bank) + dword));
                    }
                }
            }
        }
        Err(Error::unsupported(
            "WRITE_DATA host register has no guest operand",
        ))
    }

    fn write_register(entry: &Entry) -> bool {
        matches!(entry.class(), Class::Pass | Class::Move | Class::Object)
            && entry.flags().uconfig_index == 0
    }

    fn register_slot(address: u64) -> Option<(Bank, u32)> {
        let address = u32::try_from(address).ok()?;
        Bank::ALL.into_iter().find_map(|bank| {
            let dword = address.checked_sub(Self::bank_base(bank))?;
            (dword < bank.dwords()).then_some((bank, dword))
        })
    }

    const fn bank_base(bank: Bank) -> u32 {
        match bank {
            Bank::Context => RegisterBank::Context.base(),
            Bank::Shader => RegisterBank::Shader.base(),
            Bank::UserConfig => RegisterBank::UserConfig.base(),
        }
    }
}

/// The host encodes guest memory and guest GDS writes as memory. The emulated GDS allocation
/// is reserved to the driver, so its address range identifies the lowered GDS operand.
#[derive(Clone, Copy, Eq, PartialEq)]
enum WriteDestination {
    Register,
    Memory,
    Gds,
}

impl WriteDestination {
    fn from_guest(dst: u32) -> Result<Self> {
        match dst {
            0 => Ok(Self::Register),
            1 | 2 | 5 => Ok(Self::Memory),
            3 => Ok(Self::Gds),
            _ => Err(Error::unsupported(
                "WRITE_DATA destination has no host form",
            )),
        }
    }

    fn select(self) -> u32 {
        use Write::enums::dst_sel as Dst;
        match self {
            Self::Register => Dst::MEM_MAPPED_REGISTER,
            Self::Memory | Self::Gds => Dst::MEMORY,
        }
    }

    fn fields(self) -> AddressFields {
        let lo = match self {
            Self::Register => Write::DST_MMREG_ADDR,
            Self::Memory | Self::Gds => Write::DST_MEM_ADDR_LO,
        };
        AddressFields(lo, Write::DST_MEM_ADDR_HI)
    }
}

struct Gds(u64);

impl Gds {
    const BYTES: u64 = 0x20000;

    fn contains(&self, address: u64, bytes: u32) -> bool {
        self.0 != 0
            && address
                .checked_sub(self.0)
                .and_then(|offset| offset.checked_add(u64::from(bytes)))
                .is_some_and(|end| end <= Self::BYTES)
    }

    fn address(&self, offset: u64, bytes: u32, unit: u64) -> Result<u64> {
        let limit = Self::BYTES.saturating_sub(u64::from(bytes));
        if self.0 == 0 || u64::from(bytes) > Self::BYTES || offset > limit / unit {
            return Err(Error::invalid("GDS patch exceeds the host GDS buffer"));
        }
        self.0
            .checked_add(offset * unit)
            .ok_or_else(|| Error::invalid("GDS address overflow"))
    }
}

struct WaitLayout {
    address: AddressFields,
    function: PacketField,
    reference: PacketField,
    reference_hi: Option<PacketField>,
    mask: PacketField,
}

impl WaitLayout {
    fn view(words: &mut [u32]) -> PatchResult<(PacketView<&mut [u32]>, Self)> {
        use pfp::{WAIT_REG_MEM as W, WAIT_REG_MEM64 as W64};
        let packet = PacketView::new(words)?;
        let layout = match packet.header().opcode() {
            W::OPCODE if packet.header().dwords() == W::WORDS as usize => Self {
                address: AddressFields(W::MEM_POLL_ADDR_LO, W::MEM_POLL_ADDR_HI),
                function: W::FUNCTION,
                reference: W::REFERENCE,
                reference_hi: None,
                mask: W::MASK,
            },
            W64::OPCODE if packet.header().dwords() == W64::WORDS as usize => Self {
                address: AddressFields(W64::MEM_POLL_ADDR_LO, W64::MEM_POLL_ADDR_HI),
                function: W64::FUNCTION,
                reference: W64::REFERENCE,
                reference_hi: Some(W64::REFERENCE_HI),
                mask: W64::MASK,
            },
            _ => return Err(PatchError::PacketMismatch),
        };
        if packet.field(W::MEM_SPACE)? != W::enums::mem_space::MEMORY_SPACE {
            return Err(PatchError::PacketMismatch);
        }
        Ok((packet, layout))
    }
}
