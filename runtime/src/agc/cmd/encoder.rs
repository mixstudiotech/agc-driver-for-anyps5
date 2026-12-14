//! One record call, from its size to its words in the game's buffer (PLAN.html §4.1
//! CommandEncoder, §5): the one description that the GetSize exports and the record exports share
//! (D72).

use super::tables::{RingLoad, TableConverter};
use super::{packets::HostPackets, regs::RunWriter, CbCursor};
use crate::agc::diag::CallCapture;
use crate::agc::target::{DmaEnd, Draw, DrawKind, DrawModifier, Kind, Notice, Op, Queue, ReleaseData};
use crate::agc::CommandBuffer;
use crate::amd::defs::gfx10;
use crate::gpu::agc::nop;
use crate::gpu::packets::event;
use crate::{Error, Result};

/// Encodes record calls as host PM4 using the process-wide device constants (PLAN §5). It keeps
/// no per-command state: every call reads its arguments and the constants and writes the game's
/// buffer. The table converter supplies content-keyed copies (D73) and the process's image layouts.
pub struct CommandEncoder<'a> {
    packets: HostPackets<'a>,
    registers: RunWriter<'a>,
    tables: &'a TableConverter<'a>,
}

impl<'a> CommandEncoder<'a> {
    pub fn new(tables: &'a TableConverter<'a>) -> Self {
        let consts = tables.constants();
        Self { packets: HostPackets::new(consts), registers: RunWriter::new(consts), tables }
    }

    /// The device's texture LOD statistics table, which `getMipStats` copies from
    /// ([`HostPackets::with_mip_stats_table`]).
    pub fn with_mip_stats_table(mut self, table: Option<u64>) -> Self {
        self.packets = self.packets.with_mip_stats_table(table);
        self
    }

    /// Dwords of the breadcrumb that goes before `op` on `queue` (PLAN §15): one before every
    /// draw and dispatch while `APS5_AGC_BREADCRUMBS=1`, none otherwise.
    fn breadcrumb(&self, op: &Op<'_>, queue: Queue) -> u32 {
        let marked = matches!(op, Op::Draw { .. } | Op::Dispatch { .. } | Op::DispatchIndirect { .. });
        if marked && self.packets.breadcrumbs() != 0 { HostPackets::breadcrumb_dwords(queue) } else { 0 }
    }

    /// Host dwords `op` takes on `queue`: what [`Self::record`] takes from the buffer and, in
    /// bytes, what the GetSize exports return.
    pub fn size(&self, op: &Op<'_>, queue: Queue) -> Result<u32> {
        let command = match *op {
            Op::SetRegisters { bank, offset, values: Some(_), count: 1 } => self.registers.single_size(bank, offset),
            Op::SetRegisters { bank, offset, count, .. } => self.registers.range_size(bank, offset, count)?,
            Op::SetRegisterPairs { bank, pairs } => self.registers.pairs_size(bank, pairs)?,
            Op::SetRegistersIndirect { bank, .. } => self.tables.size(bank),
            _ => self.packets.size(op, queue)?,
        };
        Ok(command + self.breadcrumb(op, queue))
    }

    /// Host dwords of the longest command of `kind` on `queue`: what a GetSize export returns
    /// when it does not take the arguments that decide the length (an acquire's CB/DB
    /// writeback). The SDK never reserves by GetSize (D72), so an upper bound is all a caller can
    /// rely on. The bound is the same encoder run on the command's longest form.
    pub fn bound(&self, kind: Kind, queue: Queue) -> Result<u32> {
        // Lengths never depend on addresses; any aligned one will do.
        const VA: u64 = 0x1000;
        let op = match kind {
            Kind::SetRegistersIndirect { bank } => return Ok(self.tables.size(bank)),
            Kind::SetRegisters { bank, count: 1 } => return Ok(self.registers.max_single_size(bank)),
            Kind::SetRegisters { count, .. } => {
                return count.checked_add(2).ok_or_else(|| Error::invalid("register count overflow"))
            }
            Kind::SetRegisterPairs { bank, count } => {
                return count.checked_mul(self.registers.max_single_size(bank))
                    .ok_or_else(|| Error::invalid("register pair count overflow"))
            }
            Kind::Nop { dwords } => Op::Nop { dwords, payload: None },
            Kind::LodStats => Op::LodStats { address: VA, bytes: shader::mip_stats::REPORT_BYTES },
            Kind::Flip => Op::Notice(Notice::Flip { video_out: 0, buffer: 0, mode: 0, argument: 0 }),
            Kind::WaitFlipDone => Op::Notice(Notice::WaitFlipDone { video_out: 0, buffer: 0 }),
            Kind::Rewind => Op::Notice(Notice::Rewind { valid: false }),
            Kind::Acquire => {
                // A colour writeback is the longest acquire on graphics (FLUSH_AND_INV_CB_META
                // before the flush event on gfx11); the other queues have no render backends.
                let cb_db = if queue == Queue::Graphics { gfx10::CP_COHER_CNTL::CB_ACTION_ENA.mask() } else { 0 };
                Op::Acquire { pfp: queue == Queue::Graphics, cb_db, gcr: 0, ranged: false, base: 0, size: 0, poll: 0 }
            }
            Kind::Release => Op::Release {
                event: event::BOTTOM_OF_PIPE_TS,
                gcr: 0,
                address: VA,
                data: ReleaseData::Value64(0),
                interrupt: 2,
                context: 0,
                destination: 0,
                cache_policy: 0,
            },
            Kind::Event { event } => Op::Event { event, address: VA },
            Kind::WriteData { dwords } => return HostPackets::write_data_dwords(dwords),
            Kind::CopyData => Op::CopyData {
                src: 1,
                dst: 1,
                pfp: false,
                source: VA,
                destination: VA,
                item64: true,
                confirm: true,
                abi_control: 0,
            },
            Kind::DmaData => Op::DmaData {
                pfp: false,
                source: DmaEnd::Memory(VA),
                destination: DmaEnd::Memory(VA),
                bytes: 4,
                wait_previous: false,
                confirm: false,
                abi_control: 0,
            },
            Kind::AtomicMem => {
                Op::AtomicMem { op: 0, command: 0, address: VA, source: 0, compare: 0, interval: 0, abi_control: 0 }
            }
            Kind::Wait { bits64 } => {
                Op::Wait { bits64, function: 3, pfp: false, address: VA, reference: 0, mask: 0, poll: 0, abi_control: 0 }
            }
            Kind::CondWrite => Op::CondWrite { function: 3, poll: VA, reference: 0, mask: 0, address: VA, value: 0 },
            Kind::SyncParser => Op::SyncParser,
            Kind::Jump => Op::Jump { target: VA, dwords: 0, chain: true, abi_control: 0 },
            Kind::CondExec => Op::CondExec { address: VA, dwords: 0 },
            Kind::IndexBase => Op::IndexBase(VA),
            Kind::IndexCount => Op::IndexCount(0),
            Kind::IndexType => Op::IndexType(0),
            Kind::Instances => Op::Instances(1),
            Kind::IndirectBase => Op::IndirectBase { dispatch: false, address: VA },
            Kind::Predication => Op::Predication { operation: 1, condition: true, wait: true, address: VA },
            Kind::Draw(kind) => {
                let draw = match kind {
                    DrawKind::Indexed => Draw::Indexed { count: 0, address: VA },
                    DrawKind::IndexedOffset => Draw::IndexedOffset { offset: 0, count: 0 },
                    DrawKind::Auto => Draw::Auto { count: 0 },
                    DrawKind::Indirect => Draw::Indirect { indexed: true, offset: 0 },
                    DrawKind::IndirectMulti => {
                        Draw::IndirectMulti { indexed: true, offset: 0, count: 1, count_address: VA, stride: 16 }
                    }
                };
                Op::Draw { draw, modifier: DrawModifier::default() }
            }
            Kind::Dispatch => Op::Dispatch { groups: [1; 3], modifier: 0 },
            Kind::DispatchIndirect { compute } => {
                Op::DispatchIndirect { address: if compute { VA } else { 0 }, offset: 0, modifier: 0 }
            }
            _ => return Err(Error::unsupported("this command's GetSize takes its arguments")),
        };
        self.size(&op, queue)
    }

    /// Writes `op` into `out`, which holds exactly `size(op, queue)` dwords: its breadcrumb, if
    /// it has one, then the command.
    pub fn write(&self, op: &Op<'_>, queue: Queue, out: &mut [u32]) -> Result<()> {
        let (crumb, out) = out
            .split_at_mut_checked(self.breadcrumb(op, queue) as usize)
            .ok_or_else(|| Error::invalid("host PM4 output is shorter than the command"))?;
        if !crumb.is_empty() {
            self.packets.breadcrumb(queue, out.as_ptr() as u64, crumb)?;
        }
        let encoded = match *op {
            Op::SetRegisters { bank, offset, values: Some(&[value]), count: 1 } => {
                self.registers.single(bank, offset, value, out)
            }
            Op::SetRegisters { bank, offset, count, values } => {
                if values.is_some_and(|values| values.len() != count as usize) {
                    return Err(Error::invalid("register range values do not match the count"));
                }
                self.registers.range(bank, offset, values, out)?;
                Ok(())
            }
            Op::SetRegisterPairs { bank, pairs } => {
                self.registers.pairs(bank, pairs, out)?;
                Ok(())
            }
            // SAFETY: the record export's contract: the game passes `count` readable pairs at
            // `address` (none for a StateBuffer chunk, which grows by Patch calls).
            Op::SetRegistersIndirect { bank, address, count } => unsafe { self.tables.write(bank, address, count, out) },
            _ => self.packets.write(op, queue, out),
        };
        if encoded.is_ok() { self.tables.note_targets(op); }
        encoded
    }

    /// Records `op` at the up cursor of the game's `buffer` and returns where its words start,
    /// which the record export returns. The game's allocation callback may run while the space
    /// is taken, and may record and submit on its own; its commands come first. Words that fail to
    /// encode are left as NOPs and the error is returned.
    ///
    /// # Safety
    /// `buffer` is the live command buffer the record export `function` was given, and nothing
    /// else writes it during the call.
    pub unsafe fn record(
        &self,
        buffer: *mut CommandBuffer,
        queue: Queue,
        op: &Op<'_>,
        function: &str,
    ) -> Result<*mut u32> {
        if buffer.is_null() {
            return Err(Error::invalid(format!("{function}: null command buffer")));
        }
        // SDK helpers record into fixed stack buffers without consulting GetSize: the lengths
        // are the host's whether or not a caller asked for them (D72).
        // SAFETY: record owns this live CB. Do not retain the borrow across a
        // possible rollover callback. GetSize still gives the inline upper bound.
        let ring = self.tables.compact_ring() && RingLoad::applies(unsafe { &*buffer }, op, queue);
        let dwords = if ring { RingLoad::DWORDS as u32 } else { self.size(op, queue)? };
        // SAFETY: the caller's contract.
        let mut cursor = unsafe { CbCursor::new(buffer, function) };
        let out = cursor.take(dwords)?;
        let start = out.as_mut_ptr();
        // SAFETY: `buffer` is live and the allocation, with any callback, is complete.
        let capture = unsafe { CallCapture::emit(buffer, queue, op, function, start as u64, dwords) };
        // What the game patches is the command, which lies after its breadcrumb.
        let command = out[self.breadcrumb(op, queue) as usize..].as_mut_ptr();
        let encoded = match *op {
            Op::SetRegistersIndirect { address, .. } if ring => self.tables.reserve_ring_load(address, out),
            _ => self.write(op, queue, out),
        };
        if encoded.is_err() {
            nop(out);
        }
        CallCapture::finish(capture, out, encoded.is_ok());
        encoded.map(|()| command)
    }

}
