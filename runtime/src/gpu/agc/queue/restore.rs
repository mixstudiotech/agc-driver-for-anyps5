//! The per-queue CP parameter packets captured by the GPU and replayed by the batch preamble.

use crate::agc::cmd::{packets::HostPackets, CpParameter, DeviceConstants, RESTORE_SLOT_DWORDS};
use crate::agc::target::{Op, Queue};
use crate::amd::defs::cp_gfx11::pfp::INDIRECT_BUFFER;
use crate::gpu::agc::{arena::Range, NOP_PAD};
use crate::gpu::packets::PacketStream;
use crate::{Error, Result};
use std::sync::atomic::{fence, Ordering};

/// The graphics queue's 24-dword executable restore slot (D75, D76). The device owns the
/// command-memory allocation and keeps it mapped and resident for the life of the queue.
#[derive(Debug)]
pub struct RestoreSlots {
    memory: Range,
}

impl RestoreSlots {
    pub const BYTES: usize = RESTORE_SLOT_DWORDS as usize * size_of::<u32>();

    /// Takes the slot's placement. Its address is needed to construct the recording constants
    /// before the defaults can be encoded.
    pub fn new(memory: Range) -> Result<Self> {
        if memory.cpu.is_null()
            || memory.cpu as usize % 4 != 0
            || memory.gpu % 4 != 0
            || memory.bytes < Self::BYTES
        {
            return Err(Error::invalid(
                "the CP restore slot needs 24 mapped dwords of command memory",
            ));
        }
        Ok(Self { memory })
    }

    /// The GPU address of the first parameter packet.
    pub fn address(&self) -> u64 {
        self.memory.gpu
    }

    /// The initial IB2 contents. Each recording starts with the executable parameter packet,
    /// followed by a capture intended for the guest command buffer.
    pub fn default_words(consts: &DeviceConstants) -> Result<[u32; RESTORE_SLOT_DWORDS as usize]> {
        use CpParameter as P;
        let packets = HostPackets::new(consts);
        let defaults = [
            (P::IndexBase, Op::IndexBase(0)),
            (P::IndexCount, Op::IndexCount(0)),
            (P::IndexType, Op::IndexType(0)),
            (P::Instances, Op::Instances(1)),
            (
                P::DrawBase,
                Op::IndirectBase {
                    dispatch: false,
                    address: 0,
                },
            ),
            (
                P::DispatchBase,
                Op::IndirectBase {
                    dispatch: true,
                    address: 0,
                },
            ),
            (
                P::Predication,
                Op::Predication {
                    operation: 0,
                    condition: false,
                    wait: false,
                    address: 0,
                },
            ),
        ];
        let mut words = [NOP_PAD; RESTORE_SLOT_DWORDS as usize];
        for (parameter, op) in defaults {
            let mut encoded = vec![0; packets.size(&op, Queue::Graphics)? as usize];
            packets.write(&op, Queue::Graphics, &mut encoded)?;
            let start = parameter.offset() as usize;
            let len = parameter.dwords() as usize;
            words[start..start + len].copy_from_slice(&encoded[..len]);
        }
        Ok(words)
    }

    /// Seeds the slot before the queue's first submission. The GPU owns updates thereafter.
    ///
    /// # Safety
    ///
    /// The mapping supplied to `new` must still be writable and exclusively available for
    /// this initialization. The GPU must not be using the slot yet.
    pub unsafe fn initialize(&self, consts: &DeviceConstants) -> Result<()> {
        if consts.restore_slot != self.address() {
            return Err(Error::invalid(
                "recording constants refer to a different CP restore slot",
            ));
        }
        let words = Self::default_words(consts)?;
        // SAFETY: initialization owns the mapping and new checked its length and alignment.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), self.memory.cpu.cast(), words.len()) };
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// An IB2 call that returns to the preamble. radv leaves CHAIN and VALID clear for this form.
    pub(super) fn call(&self, out: &mut PacketStream) -> Result<()> {
        let address = self.address();
        let size = INDIRECT_BUFFER::IB_SIZE.field.put(RESTORE_SLOT_DWORDS);
        out.raw_packet(
            INDIRECT_BUFFER::OPCODE,
            0,
            &[address as u32, (address >> 32) as u32, size],
        )
    }
}
