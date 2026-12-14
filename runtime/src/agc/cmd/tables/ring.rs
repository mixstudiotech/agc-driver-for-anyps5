//! A rollover reopens the active LOADs before allocating a new StateBuffer
//! chunk. Reserving every possible inline CX companion again costs up to 108
//! dwords in front of a 256-dword chunk in a 302-dword segment. Keep the
//! original LOAD in place. A sealed linear ring uses a four-word NOP as a
//! reference to its immutable suffix. The old IB2 layout is offline only.
use super::{Companion, ContextSlot, Copies, TableConverter};
use crate::agc::cmd::packets::HostPackets;
use crate::agc::cmd::view::{PacketHeader, PatchError, PatchResult};
use crate::agc::target::{Op, Queue};
use crate::agc::{CommandBuffer, ShaderRegister};
use crate::amd::defs::{cp_gfx11::pfp, pkt3};
use crate::gpu::agc::nop;
use crate::ir::RegisterBank::{self, Context};
use crate::{Error, Result};

pub(crate) struct RingLoad;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RingMode {
    Inline,
    Linear,
    OfflineIb2,
}

impl RingLoad {
    const LOAD: usize = pfp::LOAD_CONTEXT_REG_INDEX::WORDS as usize;
    const CALL: usize = pfp::INDIRECT_BUFFER::WORDS as usize;
    pub(crate) const DWORDS: usize = Self::LOAD + Self::CALL;
    // SDK RingBuffer::kReservedSpaceSizeInDword (acquire plus release/chain).
    const TAIL: u32 = 16;
    pub(super) const MARKER: u32 = u32::from_le_bytes(*b"CX12");

    // The SDK's graphics ring chains its segments at the primary level.
    // The ABI exposes the callback and tail reservation, not an IB depth.
    pub(crate) fn applies(buffer: &CommandBuffer, op: &Op<'_>, queue: Queue) -> bool {
        queue == Queue::Graphics
            && buffer.reserved_dw == Self::TAIL
            && buffer.callback.is_some()
            && matches!(
                op,
                Op::SetRegistersIndirect {
                    bank: Context,
                    count: 0,
                    ..
                }
            )
    }

    // The ordinary layout starts with a three-dword SET or NOP. Both compact
    // alternatives are four dwords, including before the first addRegisters.
    pub(crate) fn compact(header: PacketHeader) -> PatchResult<bool> {
        match (header.dwords(), header.opcode()) {
            (Self::CALL, pkt3::NOP | pfp::INDIRECT_BUFFER::OPCODE) => Ok(true),
            (ContextSlot::DWORDS, _) => Ok(false),
            _ => Err(PatchError::PacketMismatch),
        }
    }
}

impl TableConverter<'_> {
    /// Reproduce the compact packet experiment in CPU-only validation.
    /// Never submit its output to a device.
    #[doc(hidden)]
    pub fn with_offline_ring_model(mut self) -> Self {
        self.ring_mode = RingMode::OfflineIb2;
        self
    }

    pub(crate) fn compact_ring(&self) -> bool {
        self.ring_mode != RingMode::Inline
    }

    // Stack space for the existing encoder and patch logic, never a reservation
    // in title memory. Keep a checked bound when new register slots are added.
    const MAX_CX: usize = 128;

    pub(crate) fn reserve_ring_load(&self, address: u64, out: &mut [u32]) -> Result<()> {
        let mut scratch = [0; Self::MAX_CX];
        // SAFETY: this only reserves a zero-count packet and reads no guest pairs.
        unsafe { self.write(Context, address, 0, &mut scratch)? };
        out[..RingLoad::LOAD].copy_from_slice(&scratch[..RingLoad::LOAD]);
        nop(&mut out[RingLoad::LOAD..]);
        Ok(())
    }

    fn ring_call(&self, target: u64) -> Result<[u32; RingLoad::CALL]> {
        if self.linear_ring() {
            let mut marker = [0; RingLoad::CALL];
            nop(&mut marker);
            marker[1] = target as u32;
            marker[2] = (target >> 32) as u32;
            marker[3] = RingLoad::MARKER;
            return Ok(marker);
        }
        if self.ring_mode != RingMode::OfflineIb2 {
            return Err(Error::invalid("ring companion used outside a ring"));
        }
        let dwords = self.size(Context) - RingLoad::LOAD as u32;
        let mut call = [0; RingLoad::CALL];
        let jump = Op::Jump {
            target,
            dwords,
            chain: false,
            abi_control: 0,
        };
        HostPackets::new(self.consts).write(&jump, Queue::Graphics, &mut call)?;
        Ok(call)
    }

    // Never follow a raw address from the command stream. Only look up the
    // immutable, driver-owned copy indexed by that exact GPU address.
    pub(crate) fn ring_body(&self, tail: &[u32]) -> PatchResult<Option<&[ShaderRegister]>> {
        // A copied, not-yet-bound compact packet has a NOP tail. Reject it
        // before editing can turn it into an IB call in a live converter.
        if !self.compact_ring() {
            return Err(PatchError::PacketMismatch);
        }
        let call = tail.get(..RingLoad::CALL).ok_or(PatchError::PacketMismatch)?;
        let mut empty = [0; RingLoad::CALL];
        nop(&mut empty);
        if call == empty {
            return Ok(None);
        }
        let address = u64::from(call[1]) | (u64::from(call[2]) << 32);
        let entry = self
            .ring_companions
            .get()
            .and_then(|copies| copies.at(address))
            .ok_or(PatchError::PacketMismatch)?;
        if call != self.ring_call(address)? {
            return Err(PatchError::PacketMismatch);
        }
        Ok(Some(&entry.guest))
    }

    fn publish_ring(&self, tail: &[u32]) -> Result<[u32; RingLoad::CALL]> {
        // A reopened packet frequently has only its address patched. Blank
        // slots need no storage or second-level IB. Keep predicated blanks so
        // the next append inherits each packet's predicate bit.
        let (slots, companions) = tail.split_at(self.slot_dwords(Context));
        let empty = |word: u32| (word >> 8) & 0xff == pkt3::NOP && word & PacketHeader::PREDICATE == 0;
        if slots.chunks_exact(ContextSlot::DWORDS).all(|p| empty(p[0])) && empty(companions[0]) {
            let mut noop = [0; RingLoad::CALL];
            nop(&mut noop);
            return Ok(noop);
        }
        let mut storage = [ShaderRegister::default(); Self::MAX_CX / 2];
        let pairs = &mut storage[..tail.len().div_ceil(2)];
        // The table store copies aligned pairs. The IB size excludes the pad
        // in the last pair when the suffix contains an odd number of dwords.
        for (dst, words) in pairs.iter_mut().zip(tail.chunks(2)) {
            dst.offset = words[0];
            dst.value = words.get(1).copied().unwrap_or(0);
        }
        let copies = self
            .ring_companions
            .get_or_init(|| Copies::new(self.copies.warning_bytes));
        let address = copies.intern(Context, pairs, pairs.len(), self.memory, |_| Ok(()))?;
        self.ring_call(address)
    }

    pub(crate) fn edit_load(
        &self,
        bank: RegisterBank,
        words: &mut [u32],
        edit: impl FnOnce(&mut [u32]) -> PatchResult<()>,
    ) -> PatchResult<()> {
        if bank != Context
            || words.len() < RingLoad::DWORDS
            || !RingLoad::compact(PacketHeader::decode(words[RingLoad::LOAD])?)?
        {
            return edit(words);
        }
        let mut scratch = [0; Self::MAX_CX];
        let expanded = scratch
            .get_mut(..self.size(Context) as usize)
            .ok_or_else(|| Error::unsupported("context companion layout exceeds ring scratch"))?;
        let (load, body) = expanded.split_at_mut(RingLoad::LOAD);
        load.copy_from_slice(&words[..RingLoad::LOAD]);
        if let Some(pairs) = self.ring_body(&words[RingLoad::LOAD..])? {
            for (dst, src) in body.chunks_mut(2).zip(pairs) {
                dst[0] = src.offset;
                if dst.len() == 2 {
                    dst[1] = src.value;
                }
            }
        } else {
            let (slots, companions) = body.split_at_mut(self.slot_dwords(Context));
            self.write_slots(slots, &[], false);
            self.write_companion(companions, &Companion::default());
        }
        edit(expanded)?;
        let (load, body) = expanded.split_at(RingLoad::LOAD);
        let call = self.publish_ring(body)?;
        // A memcpy of the original command remains valid after this patch.
        // Publish the count and the new reference only after storage succeeds.
        words[RingLoad::LOAD..RingLoad::DWORDS].copy_from_slice(&call);
        words[..RingLoad::LOAD].copy_from_slice(load);
        Ok(())
    }
}
