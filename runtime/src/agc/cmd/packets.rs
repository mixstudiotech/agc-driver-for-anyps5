//! Direct host PM4 for commands whose payload is not a SET or LOAD register table (PLAN §5.2).

use super::{CpParameter, DeviceConstants, DisplaySlot, HostGeneration, InterruptBlock};
use crate::agc::header;
use crate::agc::target::{DmaEnd, Draw, DrawModifier, MarkerKind, Notice, Op, Queue, ReleaseData};
use crate::amd::defs::{
    cp_gfx11::{mec, meg, pfp},
    gfx10, gfx115, gfx12,
    host_map::{Bank, Class},
    pkt3, sid,
};
use crate::gpu::agc::shadow::ContextStateOp;
use crate::gpu::agc::sync::{AcquirePlan, EventPlan, ReleasePlan};
use crate::gpu::agc::{packet_dwords, NOP_PAD};
use crate::gpu::packets::{event, gcr, SHADER_TYPE_COMPUTE};
use crate::{Error, Result};

/// GL2_OP_ATOMIC_CMPSWAP_RTN_32. A CP compare loop needs the returned pre-operation
/// value; the non-returning 0x48 form cannot tell whether it actually acquired the lock.
pub(crate) const MUTEX_CLAIM: u32 = 0x08;

/// The host packets of one recorded command (PLAN §5.2), for the host of `consts`.
pub struct HostPackets<'a> {
    consts: &'a DeviceConstants,
    mip_stats_table: Option<u64>,
}

impl<'a> HostPackets<'a> {
    pub fn new(consts: &'a DeviceConstants) -> Self {
        Self { consts, mip_stats_table: None }
    }

    /// The device's texture LOD statistics table: with it `getMipStats` is recorded as the
    /// copies that publish the counters, without it as a NOP of the same meaning to the CP.
    pub fn with_mip_stats_table(mut self, table: Option<u64>) -> Self {
        self.mip_stats_table = table;
        self
    }

    /// Only the driver addresses this private mailbox word. Validate the entire claim
    /// packet so a normal ATOMIC_MEM remains one nine-dword patchable command.
    pub(crate) fn is_flip_claim(&self, words: &[u32]) -> bool {
        use meg::ATOMIC_MEM as A;
        if words.len() != A::WORDS as usize || words[0] & !1 != header(A::OPCODE, A::WORDS, 0).expect("atomic header") {
            return false;
        }
        let address = u64::from(words[2]) | u64::from(words[3]) << 32;
        self.consts.is_display_state(address)
            && matches!(words[1], 0x108 | 0x148)
            && words[4..] == [DisplaySlot::BUSY, 0, DisplaySlot::FREE, 0, PacketOutput::POLL_INTERVAL]
    }

    /// Host dwords `op` takes on `queue` (what the GetSize exports return, D72).
    pub fn size(&self, op: &Op<'_>, queue: Queue) -> Result<u32> {
        let mut packets = PacketOutput { remaining: None, written: 0 };
        self.encode(*op, queue, &mut packets)?;
        Ok(packets.written)
    }

    /// Writes `op` into `out`, which holds exactly `size(op, queue)` dwords.
    pub fn write(&self, op: &Op<'_>, queue: Queue, out: &mut [u32]) -> Result<()> {
        let mut packets = PacketOutput { remaining: Some(out), written: 0 };
        self.encode(*op, queue, &mut packets)?;
        if packets.remaining.is_some_and(|tail| !tail.is_empty()) {
            return Err(Error::invalid("host PM4 output is longer than the command"));
        }
        Ok(())
    }

    fn encode(&self, op: Op<'_>, queue: Queue, out: &mut PacketOutput<'_>) -> Result<()> {
        match op {
            Op::SetRegisters { .. } | Op::SetRegisterPairs { .. } | Op::SetRegistersIndirect { .. } => {
                Err(Error::invalid("register commands need the register or table writer"))
            }
            Op::Nop { dwords, payload } => out.nop(dwords, payload.unwrap_or_default()),
            Op::Marker { text, color, kind } => out.marker(text.unwrap_or_default(), color, kind),
            Op::LodStats { address, bytes } => {
                if let Some(table) = self.mip_stats_table {
                    let words = super::lod_stats::Report { address, bytes }.expand(self, queue, table)?;
                    return out.append(&words);
                }
                let [_, lo, hi, bytes, marker] = super::lod_stats::Report { address, bytes }.words(queue)?;
                out.fixed(pkt3::NOP, 0, [lo, hi, bytes, marker])
            }
            Op::Draw { draw, modifier } => {
                Self::graphics_only(queue)?;
                self.draw(out, draw, modifier)
            }
            Op::Dispatch { groups: [x, y, z], modifier } => {
                out.fixed(pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, [x, y, z, Self::dispatch_initiator(modifier)])
            }
            Op::DispatchIndirect { address, offset, modifier } => {
                Self::dispatch_indirect(out, queue, address, offset, modifier)
            }
            Op::IndexBase(_)
            | Op::IndexCount(_)
            | Op::IndexType(_)
            | Op::Instances(_)
            | Op::IndirectBase { .. }
            | Op::Predication { .. } => {
                Self::graphics_only(queue)?;
                self.parameter(op)?.emit(self.consts, out)
            }
            Op::Acquire { pfp, cb_db, gcr, poll, .. } => self.acquire(out, queue, pfp, cb_db, gcr, poll),
            Op::Release { event, gcr, address, data, interrupt, context, destination, cache_policy } => {
                let has_interrupt = matches!(interrupt, 1 | 2 | 4);
                if has_interrupt && context > 0x07ff_ffff {
                    return Err(Error::invalid("release context exceeds the guest field"));
                }
                self.release(out, queue, event, gcr, address, data, destination, cache_policy)?;
                // PLAN.html §12: the host packet never asks for a hardware interrupt, which user
                // mode could not receive. An end of pipe that carries one publishes it after its
                // own write: the context, then the GPU clock. The clock changing is what triggers
                // the events, so a batch that executed no interrupt triggers none.
                if has_interrupt && self.consts.interrupts != 0 {
                    let block = self.consts.interrupts;
                    let eop = event::BOTTOM_OF_PIPE_TS;
                    self.release(out, queue, eop, 0, block + InterruptBlock::CONTEXT, ReleaseData::Value32(context), 0, 0)?;
                    self.release(out, queue, eop, 0, block + InterruptBlock::STAMP, ReleaseData::Timestamp, 0, 0)?;
                }
                Ok(())
            }
            Op::Event { event, address } => self.event(out, queue, event, address),
            Op::WriteData { dst, pfp, address, values, increment, confirm, abi_control } => {
                self.write_data(out, queue, dst, pfp, address, values, increment, confirm, abi_control)
            }
            Op::CopyData { src, dst, pfp, source, destination, item64, confirm, abi_control } => {
                self.copy_data(out, queue, src, dst, pfp, source, destination, item64, confirm, abi_control)
            }
            Op::DmaData { pfp, source, destination, bytes, wait_previous, confirm, abi_control } => {
                self.dma(out, queue, pfp, source, destination, bytes, wait_previous, confirm, abi_control)
            }
            Op::AtomicMem { op, command, address, source, compare, interval, abi_control } => {
                if self.consts.is_display_state(address) {
                    return Err(Error::invalid("a guest atomic cannot target a driver-owned display slot"));
                }
                let cache = self.cache_bits(abi_control & meg::ATOMIC_MEM::CACHE_POLICY.field.mask());
                out.atomic(op, command, address, source, compare, interval, cache)
            }
            Op::Wait { bits64, function, pfp, address, reference, mask, poll, .. } => {
                // D103: a title's wait polls with kNoalloc whatever policy it asked for. Guest
                // memory is GL2-cached on the host, where a CPU write does not drop a clean line
                // as it does on PS5 for MTYPE_C_SHARED. A poll that allocates no line reads
                // memory every time, so it sees a label the CPU writes.
                let field = if bits64 { pfp::WAIT_REG_MEM64::CACHE_POLICY } else { pfp::WAIT_REG_MEM::CACHE_POLICY };
                let cache = self.cache_bits(field.field.put(Self::NOALLOC));
                out.wait(queue, bits64, function, pfp, address, reference, mask, poll, cache)
            }
            Op::CondWrite { function, poll, reference, mask, address, value } => {
                use meg::COND_WRITE as C;
                let control = C::FUNCTION.field.put(function)
                    | C::POLL_SPACE.field.put(C::enums::poll_space::MEMORY)
                    | C::WRITE_SPACE.field.put(C::enums::write_space::MEMORY);
                let [poll_lo, poll_hi] = PacketOutput::address(poll);
                let [addr_lo, addr_hi] = PacketOutput::address(address);
                out.fixed(pkt3::COND_WRITE, 0, [control, poll_lo, poll_hi, reference, mask, addr_lo, addr_hi, value])
            }
            Op::Semaphore { address, signal, set_one, abi_control } => self.semaphore(out, queue, address, signal, set_one, abi_control),
            Op::SyncParser => match queue {
                Queue::Graphics => out.sync_parser(),
                // The SDK and OpenAGC expose StallCommandBufferParser only on DCB.
                Queue::Compute => Ok(()),
                Queue::Any => Err(Error::unsupported("PFP_SYNC_ME requires a graphics queue")),
            },
            Op::Jump { target, dwords, chain, abi_control } => self.jump(out, queue, target, dwords, chain, abi_control),
            Op::CondExec { address, dwords } => out.cond_exec(address, dwords),
            Op::Notice(notice) => self.notice(out, queue, notice),
        }
    }

    /// The breadcrumbs' base (`DeviceConstants::breadcrumbs`), 0 when they are off.
    pub fn breadcrumbs(&self) -> u64 {
        self.consts.breadcrumbs
    }

    /// A breadcrumb (PLAN §15) goes before a draw or a dispatch and writes `command`'s address,
    /// [`Self::breadcrumb_dwords`] dwords in `out`:
    /// - on the graphics queue a CS_PARTIAL_FLUSH first: the parser gets no further while a
    ///   dispatch before the command runs, which the end of the graphics pipe says nothing of;
    /// - a WRITE_DATA to the word of `queue`'s engine: where the parser is;
    /// - a WRITE_DATA to the first word of the command's page ([`Self::breadcrumb_page`]): the
    ///   parser reached the command;
    /// - a RELEASE_MEM at the bottom of the pipe to the page's second word: every draw before
    ///   the command has ended (on a compute queue, every dispatch).
    ///
    /// A draw that never ends leaves the second word of its page at its own address while the
    /// first goes on, and the parser stops behind a dispatch that never ends. A copied draw or
    /// dispatch retains the original recording address.
    pub fn breadcrumb(&self, queue: Queue, command: u64, out: &mut [u32]) -> Result<()> {
        use meg::RELEASE_MEM::enums::data_sel::SEND_64_BIT_DATA;
        let mut packets = PacketOutput { remaining: Some(out), written: 0 };
        let (value, page) = (PacketOutput::address(command), self.consts.breadcrumbs + Self::breadcrumb_page(command));
        if queue == Queue::Graphics {
            packets.partial_flush(queue)?;
        }
        // The title's WRITE_DATA select for memory (5), from the ME, without a confirm.
        self.write_data(&mut packets, queue, 5, false, self.consts.breadcrumbs + Self::breadcrumb_word(queue), &value, true, false, 0)?;
        self.write_data(&mut packets, queue, 5, false, page, &value, true, false, 0)?;
        packets.release(event::BOTTOM_OF_PIPE_TS, event::INDEX_END_OF_PIPE, 0, 0, SEND_64_BIT_DATA, page + 8, command)?;
        if packets.remaining.is_some_and(|tail| !tail.is_empty()) {
            return Err(Error::invalid("a breadcrumb takes exactly its dwords"));
        }
        Ok(())
    }

    /// Dwords of the breadcrumb of a command recorded for `queue`.
    pub const fn breadcrumb_dwords(queue: Queue) -> u32 {
        match queue {
            Queue::Graphics => 22,
            Queue::Compute | Queue::Any => 20,
        }
    }

    /// Pages of command memory with words of their own: 256 MiB, so that a title's command
    /// buffers share none.
    pub const BREADCRUMB_PAGES: u64 = 1 << 16;
    /// Where the pages' words start: behind the engines'.
    pub const BREADCRUMB_PAGE_WORDS: u64 = 64;
    /// Bytes of the breadcrumbs: a word of 8 bytes for each engine a command is recorded for,
    /// then two for each page.
    pub const BREADCRUMB_BYTES: u64 = Self::BREADCRUMB_PAGE_WORDS + Self::BREADCRUMB_PAGES * 16;

    /// Where the breadcrumb word of the commands recorded for `queue` lies.
    pub const fn breadcrumb_word(queue: Queue) -> u64 {
        match queue {
            Queue::Graphics => 0,
            Queue::Compute => 8,
            Queue::Any => 16,
        }
    }

    /// Where the two words of the 4 KiB page of `command` lie: the command the parser reached
    /// last in the page, and the one the end of the pipe got to.
    pub const fn breadcrumb_page(command: u64) -> u64 {
        Self::BREADCRUMB_PAGE_WORDS + ((command >> 12) & (Self::BREADCRUMB_PAGES - 1)) * 16
    }

    fn graphics_only(queue: Queue) -> Result<()> {
        if queue != Queue::Graphics {
            return Err(Error::unsupported("this host PM4 command requires a graphics queue"));
        }
        Ok(())
    }

    /// An engine-select field is meaningful on the graphics queue only.
    fn use_pfp(queue: Queue, pfp: bool) -> Result<bool> {
        if pfp && queue == Queue::Any {
            return Err(Error::unsupported("the prefetch parser is unavailable on a queue-neutral command"));
        }
        Ok(pfp && queue == Queue::Graphics)
    }

    /// The SDK's `CachePolicy::kNoalloc`: an access hits a line GL2 holds and allocates none.
    const NOALLOC: u32 = 2;

    /// The PS5 and gfx11.5 use the same CP cache policy encoding. On gfx12 these bits are
    /// temporal hints, so leave their default encoding.
    fn cache_bits(&self, bits: u32) -> u32 {
        if self.consts.host == HostGeneration::Gfx115 { bits } else { 0 }
    }

    fn jump(&self, out: &mut PacketOutput<'_>, queue: Queue, address: u64, dwords: u32, chain: bool, abi_control: u32) -> Result<()> {
        use pfp::INDIRECT_BUFFER as I;
        if !chain && queue != Queue::Graphics {
            return Err(Error::unsupported("the compute engine supports INDIRECT_BUFFER chains only"));
        }
        if dwords > I::IB_SIZE.field.mask() || address & 3 != 0 {
            return Err(Error::invalid("INDIRECT_BUFFER size or address is out of range"));
        }
        let [lo, hi] = PacketOutput::address(address);
        // RADV sets VALID for a chain and leaves it clear for a graphics IB2 call.
        let control = I::IB_SIZE.field.put(dwords)
            | I::CHAIN.field.put(u32::from(chain))
            | mec::INDIRECT_BUFFER::VALID.field.put(u32::from(chain))
            | self.cache_bits(abi_control & I::CACHE_POLICY.field.mask());
        out.fixed(I::OPCODE, 0, [lo, hi, control])
    }
}

/// A count-only or a slice-backed sink. The same emissions determine the size and the words.
struct PacketOutput<'a> {
    remaining: Option<&'a mut [u32]>,
    written: u32,
}

impl PacketOutput<'_> {
    const WRITE_HEADER: u32 = pfp::WRITE_DATA::WORDS - 1;
    const POLL_INTERVAL: u32 = 10;
    const PREDICATE: u32 = 1;

    #[inline]
    fn reserve(&mut self, dwords: u32) -> Result<Option<&mut [u32]>> {
        self.written = self.written.checked_add(dwords).ok_or_else(|| Error::invalid("host PM4 size overflow"))?;
        let Some(out) = self.remaining.take() else {
            return Ok(None);
        };
        let (words, tail) = out
            .split_at_mut_checked(dwords as usize)
            .ok_or_else(|| Error::invalid("host PM4 output is shorter than the command"))?;
        self.remaining = Some(tail);
        Ok(Some(words))
    }

    #[inline]
    fn append(&mut self, words: &[u32]) -> Result<()> {
        let count = u32::try_from(words.len()).map_err(|_| Error::invalid("host PM4 size overflow"))?;
        if let Some(out) = self.reserve(count)? {
            out.copy_from_slice(words);
        }
        Ok(())
    }

    #[inline]
    fn packet(&mut self, opcode: u32, dwords: u32, flags: u32, fill: impl FnOnce(&mut [u32])) -> Result<()> {
        let header = header(opcode, dwords, flags)?;
        if let Some(out) = self.reserve(dwords)? {
            out[0] = header;
            fill(&mut out[1..]);
        }
        Ok(())
    }

    #[inline]
    fn fixed<const N: usize>(&mut self, opcode: u32, flags: u32, body: [u32; N]) -> Result<()> {
        self.packet(opcode, N as u32 + 1, flags, |out| out.copy_from_slice(&body))
    }

    fn address(address: u64) -> [u32; 2] {
        [address as u32, (address >> 32) as u32]
    }

    fn nop(&mut self, dwords: u32, payload: &[u32]) -> Result<()> {
        const MAX_NOP: u32 = 0x4000;
        if !(1..=MAX_NOP + 1).contains(&dwords) || payload.len() >= dwords.min(MAX_NOP) as usize {
            return Err(Error::invalid("NOP length or payload is out of range"));
        }
        if dwords == 1 {
            return self.append(&[NOP_PAD]);
        }
        self.packet(pkt3::NOP, dwords.min(MAX_NOP), 0, |out| {
            out[..payload.len()].copy_from_slice(payload);
            out[payload.len()..].fill(0);
        })?;
        if dwords > MAX_NOP {
            // The all-ones count encodes the one-dword pad. Use it after the largest NOP.
            self.append(&[NOP_PAD])?;
        }
        Ok(())
    }

    fn marker(&mut self, text: &[u8], color: u32, kind: MarkerKind) -> Result<()> {
        let text_dwords = u32::try_from(text.len().div_ceil(4))
            .ok()
            .filter(|&len| len <= 0x4000 - 2)
            .ok_or_else(|| Error::invalid("marker payload is too large for a NOP"))?;
        let subtype = match kind {
            MarkerKind::Set => 10,
            MarkerKind::Push => 11,
            MarkerKind::Pop => 12,
        };
        self.packet(pkt3::NOP, 2 + text_dwords, subtype << 2, |body| {
            body[0] = color;
            for (word, bytes) in body[1..].iter_mut().zip(text.chunks(4)) {
                let mut padded = [0; 4];
                padded[..bytes.len()].copy_from_slice(bytes);
                *word = u32::from_le_bytes(padded);
            }
        })
    }

    fn sync_parser(&mut self) -> Result<()> {
        self.fixed(pfp::PFP_SYNC_ME::OPCODE, 0, [0])
    }

    fn cond_exec(&mut self, address: u64, dwords: u32) -> Result<()> {
        use pfp::COND_EXEC as C;
        if dwords > C::EXEC_COUNT.field.mask() || address & 3 != 0 {
            return Err(Error::invalid("COND_EXEC size or address is out of range"));
        }
        let [lo, hi] = Self::address(address);
        self.fixed(C::OPCODE, 0, [lo, hi, 0, C::EXEC_COUNT.field.put(dwords)])
    }
}

impl HostPackets<'_> {
    fn cache_actions(&self, actions: u32) -> u32 {
        use pkt3::dwords::GCR_CNTL as G;
        match self.consts.host {
            HostGeneration::Gfx115 => actions,
            HostGeneration::Gfx12 => {
                actions & !(G::GL1_INV.mask() | G::GL1_RANGE.mask() | G::GLM_WB.mask() | G::GLM_INV.mask())
            }
        }
    }

    fn release_actions(&self, actions: u32) -> u32 {
        use pkt3::dwords::RELEASE_MEM_OP_gfx11 as G;
        match self.consts.host {
            HostGeneration::Gfx115 => actions,
            HostGeneration::Gfx12 => actions & !(G::GL1_INV.mask() | G::GLM_WB.mask() | G::GLM_INV.mask()),
        }
    }

    fn acquire(
        &self,
        out: &mut PacketOutput<'_>,
        queue: Queue,
        pfp: bool,
        cb_db: u32,
        gcr: u32,
        poll: u32,
    ) -> Result<()> {
        use gfx10::CP_COHER_CNTL as Coher;
        const RB_FLUSH: u32 = Coher::CB_ACTION_ENA.mask() | Coher::DB_ACTION_ENA.mask();
        const RB_STALL: u32 = 0x1ff << 6; // CB0..CB7 and DB DEST_BASE_ENA.
        if queue != Queue::Graphics && cb_db & (RB_FLUSH | RB_STALL) != 0 {
            return Err(Error::unsupported("render-target stalls require a graphics queue"));
        }
        let plan = AcquirePlan::of(cb_db, gcr);
        if cb_db & RB_FLUSH != 0 {
            let cb = cb_db & Coher::CB_ACTION_ENA.mask() != 0;
            let db = cb_db & Coher::DB_ACTION_ENA.mask() != 0;
            return self.flush_render_backends(out, queue, pfp, cb, db, plan.gcr_cntl);
        }
        // Flush caches over both the guest window and its render-target mirror (PLAN §13.1).
        self.acquire_all(out, queue, pfp, cb_db & RB_STALL, plan.gcr_cntl, poll / 40)
    }

    /// An acquire that writes the render backends' caches back (CB_ACTION_ENA, DB_ACTION_ENA).
    /// Gfx11 removed those actions from ACQUIRE_MEM. RADV `ac_gfx10_emit_barrier` and PAL
    /// `BuildAcquireMemInternal` release a flush timestamp event that also carries the cache
    /// actions, then wait for it in PWS form and invalidate the instruction cache there: 16
    /// dwords, 18 for a colour-only flush on gfx11. GetSize reports the length (D72). The
    /// fixed-capacity RingBuffer tail only carries a GL2 writeback acquire (`docs/sdk-audit.md`).
    fn flush_render_backends(
        &self,
        out: &mut PacketOutput<'_>,
        queue: Queue,
        pfp: bool,
        cb: bool,
        db: bool,
        gcr: u32,
    ) -> Result<()> {
        use meg::RELEASE_MEM as Release;
        use pfp::ACQUIRE_MEM as A;
        use pkt3::dwords::{GCR_CNTL as G, RELEASE_MEM_OP_gfx11 as R};
        let gfx11 = self.consts.host == HostGeneration::Gfx115;
        let flush = if (cb && db) || (gfx11 && db) {
            // Gfx11 cannot flush DB metadata alone (ac_gfx10_emit_barrier).
            event::CACHE_FLUSH_AND_INV_TS_EVENT
        } else if cb {
            event::FLUSH_AND_INV_CB_DATA_TS
        } else {
            event::FLUSH_AND_INV_DB_DATA_TS
        };
        if gfx11 && flush == event::FLUSH_AND_INV_CB_DATA_TS {
            out.event_write(event::FLUSH_AND_INV_CB_META, 0)?;
        }
        let gcr = self.cache_actions(G::SEQ.set(gcr, 1));
        // GCR_CNTL and RELEASE_MEM_OP name the same actions at different bits.
        let mut actions = Release::PWS_ENABLE.field.put(1) | Release::GLK_INV.field.put(G::GLK_INV.get(gcr));
        for (from, to) in [
            (G::GLM_WB, R::GLM_WB),
            (G::GLM_INV, R::GLM_INV),
            (G::GL1_INV, R::GL1_INV),
            (G::GLV_INV, R::GLV_INV),
            (G::GL2_INV, R::GL2_INV),
            (G::GL2_WB, R::GL2_WB),
            (G::SEQ, R::SEQ),
            (G::GLK_WB, R::GLK_WB),
        ] {
            actions = to.set(actions, from.get(gcr));
        }
        out.release(flush, event::INDEX_END_OF_PIPE, self.release_actions(actions), 0, 0, 0, 0)?;
        let stage = if Self::use_pfp(queue, pfp)? {
            A::enums::pws_stage_sel::CP_PFP
        } else {
            A::enums::pws_stage_sel::CP_ME
        };
        let wait = A::PWS_STAGE_SEL.field.put(stage)
            | A::PWS_COUNTER_SEL.field.put(A::enums::pws_counter_sel::TS_SELECT)
            | A::PWS_ENA2.field.put(1);
        let size_hi = A::GCR_SIZE_HI.field.mask();
        out.fixed(A::OPCODE, 0, [wait, u32::MAX, size_hi, 0, 0, A::PWS_ENA.field.put(1), gcr & G::GLI_INV.mask()])
    }

    fn acquire_all(
        &self,
        out: &mut PacketOutput<'_>,
        queue: Queue,
        pfp: bool,
        coher: u32,
        actions: u32,
        poll: u32,
    ) -> Result<()> {
        use pfp::ACQUIRE_MEM as A;
        let pfp = Self::use_pfp(queue, pfp)?;
        if poll > A::POLL_INTERVAL.field.mask() {
            return Err(Error::invalid("ACQUIRE_MEM poll interval is out of range"));
        }
        let (engine, size_hi) = if queue == Queue::Graphics {
            (A::ENGINE_SEL.field.put(u32::from(!pfp)), A::COHER_SIZE_HI.field.mask())
        } else {
            (0, mec::ACQUIRE_MEM::COHER_SIZE_HI.field.mask())
        };
        out.fixed(A::OPCODE, 0, [engine | coher, u32::MAX, size_hi, 0, 0, poll, self.cache_actions(actions)])
    }

    #[allow(clippy::too_many_arguments)]
    fn release(
        &self,
        out: &mut PacketOutput<'_>,
        queue: Queue,
        event_type: u32,
        gcr: u32,
        address: u64,
        data: ReleaseData,
        destination: u32,
        cache_policy: u32,
    ) -> Result<()> {
        use meg::RELEASE_MEM as R;
        use R::enums::data_sel as Data;
        let plan = ReleasePlan::of(event_type, gcr << 12).map_err(Error::unsupported)?;
        let (select, data) = match data {
            ReleaseData::None | ReleaseData::Gds { dwords: 0, .. } => (Data::NONE, 0),
            ReleaseData::Value32(value) => (Data::SEND_32_BIT_LOW, u64::from(value)),
            ReleaseData::Value64(value) => (Data::SEND_64_BIT_DATA, value),
            ReleaseData::Timestamp => (Data::SEND_GPU_CLOCK_COUNTER, 0),
            ReleaseData::Gds { .. } => {
                // DATA_SEL=5 reads physical GDS. Our GDS is in memory, so it would need a
                // separate ordered DMA; no such command fits the 8-dword release (D72).
                return Err(Error::unsupported("RELEASE_MEM cannot copy from the emulated GDS buffer"));
            }
        };
        if destination > R::enums::dst_sel::TC_L2 {
            return Err(Error::unsupported("RELEASE_MEM destination has no host memory form"));
        }
        // A queue-neutral release keeps the guest's event (D83): the SDK records every
        // end-of-pipe action through `sceAgcCbReleaseMem`, the draw command buffer's CB/DB
        // writebacks included, and the console's MEC receives the same event.
        let shader_done = plan.index == event::INDEX_SHADER_DONE;
        if select != Data::NONE && address & (if select == Data::SEND_32_BIT_LOW { 3 } else { 7 }) != 0 {
            return Err(Error::invalid("misaligned RELEASE_MEM destination"));
        }
        let (event, index) = if shader_done && !matches!(select, Data::SEND_32_BIT_LOW | Data::SEND_64_BIT_DATA) {
            // PAL BuildReleaseMemInternal: the shader-done path accepts only constant writes.
            (event::BOTTOM_OF_PIPE_TS, event::INDEX_END_OF_PIPE)
        } else if queue == Queue::Compute {
            // The ACE has no RB caches and uses CS_DONE for shader releases.
            if shader_done {
                (event::CS_DONE, plan.index)
            } else {
                (event::BOTTOM_OF_PIPE_TS, plan.index)
            }
        } else {
            (plan.event, plan.index)
        };
        let cache = if select == Data::NONE { 0 } else { self.cache_bits(R::CACHE_POLICY.field.put(cache_policy)) };
        out.release(event, index, self.release_actions(plan.actions) | cache, destination, select, address, data)
    }

    fn event(&self, out: &mut PacketOutput<'_>, queue: Queue, event_type: u32, address: u64) -> Result<()> {
        use gfx115::enums::VGT_EVENT_TYPE as E;
        use meg::EVENT_WRITE::enums::event_index as Index;
        match event_type {
            E::CS_PARTIAL_FLUSH => out.partial_flush(queue),
            E::PERFCOUNTER_START | E::PERFCOUNTER_STOP | E::PERFCOUNTER_SAMPLE => {
                out.event_write(event_type, Index::OTHER)
            }
            _ => {
                Self::graphics_only(queue)?;
                match event_type {
                    E::PIXEL_PIPE_STAT_CONTROL | E::PIXEL_PIPE_STAT_DUMP => {
                        if address & 7 != 0 {
                            return Err(Error::invalid("misaligned occlusion event argument"));
                        }
                        let [lo, hi] = PacketOutput::address(address);
                        let control = PacketOutput::event_control(event_type, Index::PIXEL_PIPE_STAT_CONTROL_OR_DUMP);
                        out.fixed(pkt3::EVENT_WRITE, 0, [control, lo, hi])
                    }
                    E::RST_PIX_CNT | E::BREAK_BATCH | E::FLUSH_DFSM | E::PIXEL_PIPE_STAT_RESET => {
                        out.event_write(event_type, Index::OTHER)
                    }
                    _ => match EventPlan::of(event_type) {
                        EventPlan::Forward { event, index } => out.event_write(event, index),
                        EventPlan::TimestampFlush { .. } => {
                            // PAL BuildNonSampleEventWrite replaces these non-timestamp events
                            // only on chips with waReplaceEventsWithTsEvents. That workaround is
                            // clear on gfx11.5 and gfx12, so the event stays two dwords.
                            out.event_write(event_type, Index::OTHER)
                        }
                        EventPlan::Unsupported(reason) => Err(Error::unsupported(reason)),
                    },
                }
            }
        }
    }

    fn semaphore(&self, out: &mut PacketOutput<'_>, queue: Queue, address: u64, signal: bool,
        set_one: bool, _abi_control: u32) -> Result<()> {
        // D79, PLAN.html §12: gfx11 has no MEM_SEMAPHORE; the counter is kept with GL2 atomics.
        if address == 0 || address & 7 != 0 {
            return Err(Error::invalid("semaphore address must be 8-byte aligned and nonzero"));
        }
        if signal {
            if set_one {
                use meg::RELEASE_MEM::enums::data_sel::SEND_64_BIT_DATA;
                use pkt3::dwords::RELEASE_MEM_OP_gfx11 as R;
                return out.release(
                    event::BOTTOM_OF_PIPE_TS,
                    event::INDEX_END_OF_PIPE,
                    R::GL2_WB.mask(),
                    0,
                    SEND_64_BIT_DATA,
                    address,
                    1,
                );
            }
            if queue == Queue::Graphics {
                out.drain_graphics()?;
            } else {
                out.partial_flush(queue)?;
            }
            return out.atomic(
                0x6f,
                meg::ATOMIC_MEM::enums::command::SINGLE_PASS_ATOMIC,
                address,
                1,
                0,
                PacketOutput::POLL_INTERVAL,
                0,
            );
        }
        use pfp::WAIT_REG_MEM::enums::function::NOT_EQUAL_REFERENCE_VALUE;
        out.wait(queue, true, NOT_EQUAL_REFERENCE_VALUE, false, address, 0, u64::MAX, PacketOutput::POLL_INTERVAL, 0)?;
        out.atomic(0x70, 2, address, 1, 0, PacketOutput::POLL_INTERVAL, 0)
    }

}

impl PacketOutput<'_> {
    #[allow(clippy::too_many_arguments)]
    fn release(
        &mut self,
        event: u32,
        index: u32,
        actions: u32,
        destination: u32,
        select: u32,
        address: u64,
        value: u64,
    ) -> Result<()> {
        use meg::RELEASE_MEM as R;
        let event = R::EVENT_TYPE.field.put(event) | R::EVENT_INDEX.field.put(index) | actions;
        // PAL uses INT_SEL=3 for a confirmed data write without a hardware interrupt, which
        // user mode could not receive (PLAN.html §12).
        let control = R::DST_SEL.field.put(destination) | R::DATA_SEL.field.put(select)
            | R::INT_SEL.field.put(if select == 0 { 0 } else { R::enums::int_sel::SEND_DATA_AND_WRITE_CONFIRM });
        let [lo, hi] = Self::address(address);
        let [data_lo, data_hi] = Self::address(value);
        self.fixed(R::OPCODE, 0, [event, control, lo, hi, data_lo, data_hi, 0])
    }

    fn event_control(event: u32, index: u32) -> u32 {
        use meg::EVENT_WRITE as E;
        E::EVENT_TYPE.field.put(event) | E::EVENT_INDEX.field.put(index)
    }

    fn event_write(&mut self, event: u32, index: u32) -> Result<()> {
        self.fixed(pkt3::EVENT_WRITE, 0, [Self::event_control(event, index)])
    }

    fn partial_flush(&mut self, queue: Queue) -> Result<()> {
        let mut control = Self::event_control(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH);
        if queue == Queue::Compute {
            // PAL BuildNonSampleEventWrite uses offload for the MEC's CS_PARTIAL_FLUSH.
            control |= mec::EVENT_WRITE::OFFLOAD_ENABLE.field.put(1);
        }
        self.fixed(pkt3::EVENT_WRITE, 0, [control])
    }

    fn drain_graphics(&mut self) -> Result<()> {
        use {meg::RELEASE_MEM as R, pfp::ACQUIRE_MEM as A};
        self.release(event::BOTTOM_OF_PIPE_TS, event::INDEX_END_OF_PIPE, R::PWS_ENABLE.field.put(1), 0, 0, 0, 0)?;
        let wait = A::PWS_STAGE_SEL.field.put(A::enums::pws_stage_sel::CP_ME) | A::PWS_ENA2.field.put(1);
        self.fixed(A::OPCODE, 0, [wait, u32::MAX, A::GCR_SIZE_HI.field.mask(), 0, 0, A::PWS_ENA.field.put(1), 0])
    }
}

impl HostPackets<'_> {
    fn draw(&self, out: &mut PacketOutput<'_>, draw: Draw, modifier: DrawModifier) -> Result<()> {
        match draw {
            // RADV radv_cs_emit_draw_indexed_packet and PAL BuildDrawIndexOffset2.
            Draw::Indexed { count, address } => {
                let [lo, hi] = PacketOutput::address(address);
                out.fixed(pkt3::DRAW_INDEX_2, 0, [count, lo, hi, count, Self::draw_initiator(true)])
            }
            Draw::IndexedOffset { offset, count } => {
                let max_size = offset.saturating_add(count).max(1);
                out.fixed(pkt3::DRAW_INDEX_OFFSET_2, 0, [max_size, offset, count, Self::draw_initiator(true)])
            }
            Draw::Auto { count } => out.fixed(pkt3::DRAW_INDEX_AUTO, 0, [count, Self::draw_initiator(false)]),
            Draw::Indirect { indexed, offset } => {
                let vertex = self.draw_location(modifier.vertex_offset)?;
                let instance = self.draw_location(modifier.instance_offset)?;
                let opcode = if indexed { pkt3::DRAW_INDEX_INDIRECT } else { pkt3::DRAW_INDIRECT };
                out.fixed(opcode, 0, [offset, vertex, instance, Self::draw_initiator(indexed)])
            }
            Draw::IndirectMulti { indexed, offset, count, count_address, stride } => {
                use pfp::DRAW_INDEX_INDIRECT_MULTI as M;
                let vertex = self.draw_location(modifier.vertex_offset)?;
                let instance = self.draw_location(modifier.instance_offset)?;
                let draw_id = self.draw_location(modifier.draw_index)?;
                let control = M::DRAW_INDEX_LOC.field.put(draw_id)
                    | M::DRAW_INDEX_ENABLE.field.put(u32::from(modifier.draw_index.is_some()))
                    | M::USE_VGPRS.field.put(u32::from(modifier.user_vgprs))
                    | M::COUNT_INDIRECT_ENABLE.field.put(u32::from(count_address != 0));
                let [lo, hi] = PacketOutput::address(count_address);
                let opcode = if indexed { pkt3::DRAW_INDEX_INDIRECT_MULTI } else { pkt3::DRAW_INDIRECT_MULTI };
                out.fixed(
                    opcode,
                    0,
                    [offset, vertex, instance, control, count, lo, hi, stride, Self::draw_initiator(indexed)],
                )
            }
        }
    }

    fn draw_initiator(indexed: bool) -> u32 {
        use gfx115::enums::VGT_DI_SOURCE_SELECT as Source;
        // NOT_EOP depends on what is between this draw and the next (RADV
        // radv_cs_emit_draw_indexed_packet). The encoder has no look-ahead.
        gfx115::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(if indexed {
            Source::DI_SRC_SEL_DMA
        } else {
            Source::DI_SRC_SEL_AUTO_INDEX
        })
    }

    fn draw_location(&self, guest: Option<u32>) -> Result<u32> {
        let Some(dword) = guest else { return Ok(0) };
        self.consts
            .host
            .register_map()
            .get(Bank::Shader, dword)
            .and_then(|entry| entry.target())
            .filter(|target| target.bank == Bank::Shader)
            .map(|target| u32::from(target.dword))
            .ok_or_else(|| Error::unsupported("indirect draw parameter has no host SH register"))
    }

    fn dispatch_initiator(modifier: u32) -> u32 {
        use gfx115::COMPUTE_DISPATCH_INITIATOR as I;
        const GUEST_FIELDS: u32 = I::ORDERED_APPEND_ENBL.mask()
            | I::ORDERED_APPEND_MODE.mask()
            | I::USE_THREAD_DIMENSIONS.mask()
            | I::TUNNEL_ENABLE.mask()
            | I::CS_W32_EN.mask();
        I::COMPUTE_SHADER_EN.put(1) | I::ORDER_MODE.put(1) | (modifier & GUEST_FIELDS)
    }

    fn dispatch_indirect(
        out: &mut PacketOutput<'_>,
        queue: Queue,
        address: u64,
        offset: u32,
        modifier: u32,
    ) -> Result<()> {
        let initiator =
            Self::dispatch_initiator(modifier) | gfx115::COMPUTE_DISPATCH_INITIATOR::FORCE_START_AT_000.put(1);
        match queue {
            Queue::Graphics if address == 0 => {
                // The DCB's SET_BASE selects the argument buffer separately.
                out.fixed(pfp::DISPATCH_INDIRECT::OPCODE, SHADER_TYPE_COMPUTE, [offset, initiator])
            }
            Queue::Compute if address != 0 => {
                let args = address
                    .checked_add(u64::from(offset))
                    .filter(|address| address & 3 == 0)
                    .ok_or_else(|| Error::invalid("invalid dispatch indirect address"))?;
                let [lo, hi] = PacketOutput::address(args);
                out.fixed(mec::DISPATCH_INDIRECT::OPCODE, SHADER_TYPE_COMPUTE, [lo, hi, initiator])
            }
            _ => Err(Error::unsupported("indirect dispatch needs a graphics offset or a compute address")),
        }
    }

    fn parameter(&self, op: Op<'_>) -> Result<ParameterPacket> {
        use CpParameter as P;
        match op {
            Op::IndexBase(address) => {
                let [lo, hi] = PacketOutput::address(address);
                ParameterPacket::new(P::IndexBase, pfp::INDEX_BASE::OPCODE, 0, [lo, hi, 0])
            }
            Op::IndexCount(count) => {
                ParameterPacket::new(P::IndexCount, pfp::INDEX_BUFFER_SIZE::OPCODE, 0, [count, 0, 0])
            }
            Op::IndexType(size) => {
                use pfp::SET_UCONFIG_REG_INDEX as S;
                let (register, value) = match self.consts.host {
                    HostGeneration::Gfx115 => {
                        (gfx115::VGT_INDEX_TYPE::OFFSET, gfx115::VGT_INDEX_TYPE::INDEX_TYPE.put(size))
                    }
                    HostGeneration::Gfx12 => {
                        (gfx12::VGT_INDEX_TYPE::OFFSET, gfx12::VGT_INDEX_TYPE::INDEX_TYPE.put(size))
                    }
                };
                let control = S::REG_OFFSET.field.put((register - sid::CIK_UCONFIG_REG_OFFSET) / 4)
                    | S::INDEX.field.put(S::enums::index::INDEX_TYPE);
                ParameterPacket::new(P::IndexType, S::OPCODE, 0, [control, value, 0])
            }
            Op::Instances(count) => ParameterPacket::new(P::Instances, pfp::NUM_INSTANCES::OPCODE, 0, [count, 0, 0]),
            Op::IndirectBase { dispatch, address } => {
                let (parameter, flags) =
                    if dispatch { (P::DispatchBase, SHADER_TYPE_COMPUTE) } else { (P::DrawBase, 0) };
                let [lo, hi] = PacketOutput::address(address);
                ParameterPacket::new(parameter, pfp::SET_BASE::OPCODE, flags, [1, lo, hi])
            }
            Op::Predication { operation, condition, wait, address } => {
                use pfp::SET_PREDICATION as S;
                let control = S::PRED_OP.field.put(operation)
                    | S::PRED_BOOL.field.put(u32::from(condition))
                    | S::HINT.field.put(u32::from(wait && matches!(operation, 1 | 2)));
                let [lo, hi] = PacketOutput::address(if operation == 0 { 0 } else { address });
                ParameterPacket::new(P::Predication, S::OPCODE, 0, [control, lo, hi])
            }
            _ => unreachable!("only CP parameter commands have restore slots"),
        }
    }
}

/// A CP parameter packet and the slot into which the GPU captures the same words (D75, D76).
struct ParameterPacket {
    parameter: CpParameter,
    words: [u32; 4],
}

impl ParameterPacket {
    fn new(parameter: CpParameter, opcode: u32, flags: u32, [a, b, c]: [u32; 3]) -> Result<Self> {
        let first = header(opcode, parameter.dwords(), flags)?;
        Ok(Self { parameter, words: [first, a, b, c] })
    }

    fn emit(&self, consts: &DeviceConstants, out: &mut PacketOutput<'_>) -> Result<()> {
        let words = &self.words[..self.parameter.dwords() as usize];
        out.append(words)?;
        // Recording initializes the predicate bit to zero. Packet predication patches must
        // update both adjacent headers. The capture body contains the parameter's header.
        out.write_data(
            self.words[0] & PacketOutput::PREDICATE,
            PacketOutput::confirmed_memory_write(),
            consts.restore(self.parameter),
            words,
        )
    }
}

impl HostPackets<'_> {
    fn notice(&self, out: &mut PacketOutput<'_>, queue: Queue, notice: Notice) -> Result<()> {
        match notice {
            Notice::Rewind { valid } => {
                use pfp::REWIND as R;
                if queue != Queue::Graphics {
                    return Err(Error::unsupported("REWIND is disabled on the MEC (D80)"));
                }
                out.fixed(R::OPCODE, 0, [R::VALID.field.put(u32::from(valid))])
            }
            Notice::Flip { video_out, buffer, mode, argument } => {
                use meg::RELEASE_MEM::enums::data_sel::SEND_GPU_CLOCK_COUNTER;
                use pkt3::dwords::RELEASE_MEM_OP_gfx11 as R;
                let slot = self.display_slot(video_out, buffer)?;
                let event = match queue {
                    Queue::Graphics => gfx115::enums::VGT_EVENT_TYPE::CACHE_FLUSH_TS,
                    Queue::Compute => event::BOTTOM_OF_PIPE_TS,
                    Queue::Any => return Err(Error::unsupported("setFlip requires a specific queue")),
                };
                let [lo, hi] = PacketOutput::address(argument as u64);
                // Claim at execution time, including when a command is replayed on another queue.
                out.atomic(MUTEX_CLAIM, meg::ATOMIC_MEM::enums::command::LOOP_UNTIL_COMPARE_SATISFIED,
                    slot + DisplaySlot::STATE, u64::from(DisplaySlot::BUSY), u64::from(DisplaySlot::FREE),
                    PacketOutput::POLL_INTERVAL, 0)?;
                out.write_data(
                    0,
                    PacketOutput::confirmed_memory_write(),
                    slot + DisplaySlot::MODE,
                    &[mode, lo, hi],
                )?;
                out.release(
                    event,
                    event::INDEX_END_OF_PIPE,
                    R::GL2_WB.mask(),
                    0,
                    SEND_GPU_CLOCK_COUNTER,
                    slot + DisplaySlot::TIMESTAMP,
                    0,
                )
            }
            Notice::WaitFlipDone { video_out, buffer } => {
                use pfp::WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE;
                if buffer < 0 {
                    return Err(Error::invalid("a rendering wait needs a display buffer"));
                }
                let slot = self.display_slot(video_out, buffer)?;
                out.wait(
                    queue,
                    true,
                    EQUAL_TO_THE_REFERENCE_VALUE,
                    false,
                    slot + DisplaySlot::STATE,
                    u64::from(DisplaySlot::FREE),
                    u64::MAX,
                    PacketOutput::POLL_INTERVAL,
                    0,
                )
            }
            Notice::ContextState { operation, .. } => {
                Self::graphics_only(queue)?;
                let operation = ContextStateOp::from_guest(operation)
                    .ok_or_else(|| Error::invalid("invalid context-state operation"))?;
                out.append(&self.consts.context_ops[operation as usize])
            }
            Notice::ResetQueue { operation, state } => self.reset(out, queue, ResetOps(operation), state),
        }
    }

    fn display_slot(&self, video_out: u32, buffer: i32) -> Result<u64> {
        self.consts.display_slot(video_out, buffer).ok_or_else(|| Error::invalid("flip display slot is out of range"))
    }

    fn reset(&self, out: &mut PacketOutput<'_>, queue: Queue, ops: ResetOps, state: u32) -> Result<()> {
        ops.validate(queue, state)?;
        if ops.has(ResetOps::DRAIN_COMPUTE) {
            out.partial_flush(queue)?;
        }
        if queue == Queue::Graphics && ops.has(ResetOps::DRAIN_GRAPHICS | ResetOps::OCCLUSION) {
            out.drain_graphics()?;
        }
        if ops.has(ResetOps::FLUSH_CACHES) || (queue == Queue::Compute && ops.has(ResetOps::ASYNC_FLUSH_SHADER_CACHES))
        {
            use pkt3::dwords::GCR_CNTL as G;
            let actions = if queue == Queue::Compute && !ops.has(ResetOps::ASYNC_FLUSH_SHADER_CACHES) {
                G::GLI_INV.put(1) | G::GLK_INV.mask()
            } else {
                gcr::INVALIDATE_ALL
            };
            self.acquire_all(out, queue, queue == Queue::Graphics, 0, actions, PacketOutput::POLL_INTERVAL)?;
        }
        if ops.has(ResetOps::CONTEXT_PUSH) {
            self.reset_context_push(out)?;
        }
        if ops.has(ResetOps::BANKS) {
            let registers = RegisterReset::new(&self.consts.reset_registers)?;
            if queue == Queue::Graphics {
                registers.graphics(out, ops)?;
            } else {
                registers.compute(out)?;
            }
        }
        if ops.has(ResetOps::OCCLUSION) {
            out.event_write(gfx115::enums::VGT_EVENT_TYPE::PIXEL_PIPE_STAT_RESET, 0)?;
        }
        for parameter in ops.parameters() {
            self.parameter(parameter)?.emit(self.consts, out)?;
        }
        Ok(())
    }

    fn reset_context_push(&self, out: &mut PacketOutput<'_>) -> Result<()> {
        use pfp::WRITE_DATA as W;
        let pop = &self.consts.context_ops[ContextStateOp::Pop as usize];
        let clear_flag = pop
            .last_chunk::<5>()
            .filter(|packet| {
                (packet[0] >> 8) & 0xff == W::OPCODE
                    && packet_dwords(packet[0]) == Some(5)
                    && packet[4] == 0
                    && W::DST_SEL.get(*packet) == W::enums::dst_sel::MEMORY
                    && W::WR_CONFIRM.get(*packet) == 1
            })
            .ok_or_else(|| Error::unsupported("the context Pop sequence does not carry a pushed flag"))?;
        let flag = u64::from(clear_flag[2]) | u64::from(clear_flag[3]) << 32;
        out.sync_parser()?;
        out.cond_exec(flag, pop.len() as u32)?;
        out.append(pop)
    }
}

/// The operation bits of the SDK's ResetQueueOp and AsyncResetQueueOp (PLAN §7.5).
#[derive(Clone, Copy)]
struct ResetOps(u32);

impl ResetOps {
    const CX: u32 = 1 << 0;
    const SH: u32 = 1 << 1;
    const UC: u32 = 1 << 2;
    const BANKS: u32 = Self::CX | Self::SH | Self::UC;
    const INSTANCES: u32 = 1 << 3;
    const INDICES: u32 = 1 << 4;
    const BASES: u32 = 1 << 5;
    const FLUSH_CACHES: u32 = 1 << 6;
    const DRAIN_COMPUTE: u32 = 1 << 7;
    const DRAIN_GRAPHICS: u32 = 1 << 8;
    const ASYNC_FLUSH_SHADER_CACHES: u32 = 1 << 8;
    const OCCLUSION: u32 = 1 << 9;
    const CONTEXT_PUSH: u32 = 1 << 10;
    const MEMORY_MAPPING_MASK: u32 = 1 << 11;

    fn has(self, mask: u32) -> bool {
        self.0 & mask != 0
    }

    fn validate(self, queue: Queue, state: u32) -> Result<()> {
        let allowed = match queue {
            Queue::Graphics => 0xfff,
            Queue::Compute => Self::SH | Self::FLUSH_CACHES | Self::DRAIN_COMPUTE | Self::ASYNC_FLUSH_SHADER_CACHES,
            Queue::Any => return Err(Error::unsupported("ResetQueue requires a specific queue")),
        };
        if self.0 & !allowed != 0 {
            return Err(Error::invalid("invalid ResetQueue operation bits for this queue"));
        }
        if self.has(Self::MEMORY_MAPPING_MASK) && state != 0 {
            return Err(Error::unsupported("the guest memory mapping mask has no host equivalent"));
        }
        Ok(())
    }

    fn parameters(self) -> impl Iterator<Item = Op<'static>> {
        // Same default packets as the initial CP restore slot (PLAN §7.6).
        [
            (Self::INDICES, Op::IndexBase(0)),
            (Self::INDICES, Op::IndexCount(0)),
            (Self::INDICES, Op::IndexType(0)),
            (Self::INSTANCES, Op::Instances(1)),
            (Self::BASES, Op::IndirectBase { dispatch: false, address: 0 }),
            (Self::BASES, Op::IndirectBase { dispatch: true, address: 0 }),
        ]
        .into_iter()
        .filter_map(move |(bit, op)| self.has(bit).then_some(op))
    }
}

/// The immutable reset image built by RegisterShadow: copies to each bank followed by LOADs.
struct RegisterReset<'a> {
    copies: [&'a [u32]; 3],
    loads: [&'a [u32]; 4],
    /// The WRITE_DATA that clears the pushed flag, when the queue has one: a context reset
    /// forgets an outstanding push, so a later pop cannot bring the old context back.
    pushed: Option<&'a [u32]>,
}

impl<'a> RegisterReset<'a> {
    fn new(mut words: &'a [u32]) -> Result<Self> {
        // RegisterShadow's bank order is UCONFIG, CONTEXT, SH (graphics and compute LOADs).
        let mut copies = [&[][..]; 3];
        for copy in &mut copies {
            let start = words;
            Self::take(&mut words, pfp::PFP_SYNC_ME::OPCODE)?;
            Self::take(&mut words, pfp::DMA_DATA::OPCODE)?;
            *copy = &start[..start.len() - words.len()];
        }
        let loads = [
            Self::take(&mut words, pfp::LOAD_UCONFIG_REG::OPCODE)?,
            Self::take(&mut words, pfp::LOAD_CONTEXT_REG::OPCODE)?,
            Self::take(&mut words, pfp::LOAD_SH_REG::OPCODE)?,
            Self::take(&mut words, pfp::LOAD_SH_REG::OPCODE)?,
        ];
        let pushed = if words.is_empty() { None } else { Some(Self::take(&mut words, pfp::WRITE_DATA::OPCODE)?) };
        if !words.is_empty() {
            return Err(Error::invalid("unexpected tail of the register-reset template"));
        }
        Ok(Self { copies, loads, pushed })
    }

    fn take(words: &mut &'a [u32], opcode: u32) -> Result<&'a [u32]> {
        let size = words
            .first()
            .copied()
            .filter(|header| (header >> 8) & 0xff == opcode)
            .and_then(packet_dwords)
            .ok_or_else(|| Error::invalid("unexpected packet in the register-reset template"))?;
        let (packet, tail) =
            words.split_at_checked(size).ok_or_else(|| Error::invalid("truncated register-reset template"))?;
        *words = tail;
        Ok(packet)
    }

    fn graphics(&self, out: &mut PacketOutput<'_>, ops: ResetOps) -> Result<()> {
        for (bit, copy) in [ResetOps::UC, ResetOps::CX, ResetOps::SH].into_iter().zip(self.copies) {
            if ops.has(bit) {
                out.append(copy)?;
            }
        }
        for (bit, load) in [ResetOps::UC, ResetOps::CX, ResetOps::SH, ResetOps::SH].into_iter().zip(self.loads) {
            if ops.has(bit) {
                out.append(load)?;
            }
        }
        match self.pushed {
            Some(pushed) if ops.has(ResetOps::CX) => out.append(pushed),
            _ => Ok(()),
        }
    }

    fn compute(&self, out: &mut PacketOutput<'_>) -> Result<()> {
        use mec::LOAD_SH_REG_INDEX as L;
        const COPY_ADDRESS: usize = (pfp::PFP_SYNC_ME::WORDS + pfp::DMA_DATA::SRC_ADDR_LO_OR_DATA.dword) as usize;
        let Some(&[lo, hi]) = self.copies[2].get(COPY_ADDRESS..).and_then(|words| words.first_chunk::<2>()) else {
            return Err(Error::invalid("missing SH default-image address in the register-reset template"));
        };
        let [graphics_sh, compute_sh] = [Self::ranges(self.loads[2])?, Self::ranges(self.loads[3])?];
        let first = graphics_sh.chain(compute_sh.clone()).map(|range| range[0]).min().unwrap_or(0);
        // The SH copy starts at the first register rounded down to a 32-byte DMA boundary.
        let base = (u64::from(lo) | u64::from(hi) << 32)
            .checked_sub(u64::from(first / 8 * 32))
            .ok_or_else(|| Error::invalid("invalid SH default-image address"))?;
        // MEC has LOAD_SH_REG_INDEX rather than LOAD_SH_REG. Load only compute ranges straight
        // from the immutable defaults. The graphics queue owns the mutable shadow.
        for range in compute_sh {
            let [offset, count] = [range[0], range[1]];
            let [lo, hi] = PacketOutput::address(base + u64::from(offset) * 4);
            out.fixed(
                L::OPCODE,
                SHADER_TYPE_COMPUTE,
                [lo, hi, L::REG_OFFSET.field.put(offset), L::NUM_DWORDS.field.put(count)],
            )?;
        }
        Ok(())
    }

    fn ranges(load: &[u32]) -> Result<std::slice::ChunksExact<'_, u32>> {
        let Some(body) = load.get(3..) else {
            return Err(Error::invalid("truncated SH register-reset ranges"));
        };
        let ranges = body.chunks_exact(2);
        if ranges.len() == 0 || !ranges.remainder().is_empty() {
            return Err(Error::invalid("malformed SH register-reset ranges"));
        }
        Ok(ranges)
    }
}

impl HostPackets<'_> {
    pub(super) fn write_data_dwords(payload: u32) -> Result<u32> {
        if !(1..=(0x4001 - PacketOutput::WRITE_HEADER)).contains(&payload) {
            return Err(Error::invalid("WRITE_DATA payload is out of range"));
        }
        Ok(PacketOutput::WRITE_HEADER + payload)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_data(
        &self,
        out: &mut PacketOutput<'_>,
        queue: Queue,
        dst: u32,
        pfp: bool,
        address: u64,
        values: &[u32],
        increment: bool,
        confirm: bool,
        abi_control: u32,
    ) -> Result<()> {
        use pfp::WRITE_DATA as W;
        Self::write_data_dwords(u32::try_from(values.len()).map_err(|_| Error::invalid("WRITE_DATA payload is out of range"))?)?;
        let pfp = Self::use_pfp(queue, pfp)?;
        let count = if increment { values.len() as u32 } else { 1 };
        let (dst, address) = match dst {
            0 => (W::enums::dst_sel::MEM_MAPPED_REGISTER, self.register_run(queue, address, count)?),
            3 => (W::enums::dst_sel::MEMORY, self.gds_address(address, count * 4, 4)?),
            1 | 2 | 5 if address & 3 == 0 => (W::enums::dst_sel::MEMORY, address),
            1 | 2 | 5 => return Err(Error::invalid("misaligned WRITE_DATA destination")),
            _ => return Err(Error::unsupported("WRITE_DATA destination has no host form")),
        };
        let control = W::DST_SEL.field.put(dst)
            | W::ENGINE_SEL.field.put(u32::from(pfp))
            | W::ADDR_INCR.field.put(u32::from(!increment))
            | W::WR_CONFIRM.field.put(u32::from(confirm))
            | self.cache_bits(abi_control & W::CACHE_POLICY.field.mask());
        out.write_data(0, control, address, values)
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_data(
        &self,
        out: &mut PacketOutput<'_>,
        queue: Queue,
        src: u32,
        dst: u32,
        pfp: bool,
        source: u64,
        destination: u64,
        item64: bool,
        confirm: bool,
        abi_control: u32,
    ) -> Result<()> {
        use meg::COPY_DATA as C;
        use C::enums::{dst_sel as Dst, src_sel as Src};
        let pfp = Self::use_pfp(queue, pfp)?;
        let count = if item64 { 2 } else { 1 };
        let bytes = count * 4;
        let policy = Self::title_policy(src == 3, C::SRC_CACHE_POLICY.field.mask(), dst == 3, C::DST_CACHE_POLICY.field.mask());
        let (src, source) = match src {
            0 => (Src::MEM_MAPPED_REGISTER, self.register_run(queue, source, count)?),
            1 | 2 if source & u64::from(bytes - 1) == 0 => (Src::TC_L2, source),
            3 if source & u64::from(count - 1) == 0 => (Src::TC_L2, self.gds_address(source, bytes, 4)?),
            4 if !pfp => (Src::PERFCOUNTERS, source),
            5 if item64 || source >> 32 == 0 => (Src::IMMEDIATE_DATA, source),
            6 | 7 if !pfp => (Src::ATOMIC_RETURN_DATA, 0),
            9 if !pfp => (Src::GPU_CLOCK_COUNT, 0),
            1 | 2 | 3 | 5 => return Err(Error::invalid("misaligned COPY_DATA source or oversized immediate")),
            _ => return Err(Error::unsupported("COPY_DATA source has no host form on this engine")),
        };
        let (dst, destination) = match dst {
            0 => (Dst::MEM_MAPPED_REGISTER, self.register_run(queue, destination, count)?),
            1 | 2 | 5 if destination & u64::from(bytes - 1) == 0 => (Dst::TC_L2, destination),
            3 if destination & u64::from(count - 1) == 0 => (Dst::TC_L2, self.gds_address(destination, bytes, 4)?),
            4 if !pfp => (Dst::PERFCOUNTERS, destination),
            1 | 2 | 3 | 5 => return Err(Error::invalid("misaligned COPY_DATA destination")),
            _ => return Err(Error::unsupported("COPY_DATA destination has no host form on this engine")),
        };
        let control = C::SRC_SEL.field.put(src)
            | C::DST_SEL.field.put(dst)
            | C::COUNT_SEL.field.put(u32::from(item64))
            | C::WR_CONFIRM.field.put(u32::from(confirm))
            | pfp::COPY_DATA::ENGINE_SEL.field.put(u32::from(pfp))
            | self.cache_bits(abi_control & policy);
        let [src_lo, src_hi] = PacketOutput::address(source);
        let [dst_lo, dst_hi] = PacketOutput::address(destination);
        out.fixed(C::OPCODE, 0, [control, src_lo, src_hi, dst_lo, dst_hi])
    }

    #[allow(clippy::too_many_arguments)]
    fn dma(
        &self,
        out: &mut PacketOutput<'_>,
        queue: Queue,
        pfp: bool,
        source: DmaEnd,
        destination: DmaEnd,
        bytes: u32,
        wait_previous: bool,
        confirm: bool,
        abi_control: u32,
    ) -> Result<()> {
        use pfp::DMA_DATA as D;
        use D::enums::{dst_sel as Dst, src_sel as Src};
        // Mesa's gfx11+ CP DMA chunk limit is smaller than the packet's byte-count field.
        if bytes > 32767 {
            return Err(Error::unsupported("this copy exceeds a single gfx11 DMA_DATA packet"));
        }
        let pfp = Self::use_pfp(queue, pfp)?;
        let policy = Self::title_policy(
            matches!(source, DmaEnd::Gds(_)),
            D::SRC_CACHE_POLICY.field.mask(),
            matches!(destination, DmaEnd::Gds(_)),
            D::DST_CACHE_POLICY.field.mask(),
        );
        let (src, source) = match source {
            DmaEnd::Memory(address) => (Src::SRC_ADDR_USING_L2, address),
            DmaEnd::Data(pattern) => (Src::DATA, u64::from(pattern)),
            DmaEnd::Gds(offset) => (Src::SRC_ADDR_USING_L2, self.gds_address(u64::from(offset), bytes, 1)?),
            DmaEnd::Nowhere => return Err(Error::invalid("DMA_DATA requires a source")),
        };
        let (dst, destination) = match destination {
            DmaEnd::Memory(address) => (Dst::DST_ADDR_USING_L2, address),
            DmaEnd::Gds(offset) => (Dst::DST_ADDR_USING_L2, self.gds_address(u64::from(offset), bytes, 1)?),
            DmaEnd::Nowhere => (Dst::DST_NOWHERE, 0),
            DmaEnd::Data(_) => return Err(Error::invalid("DMA_DATA cannot write to an immediate")),
        };
        // A DCB says whether the transfer blocks its engine (DmaDataBlockCpEngine). An ACB has no
        // such argument: the PS5's MEC waits for a DMA whenever its write confirm is on ("If
        // DmaDataWriteConfirm::kEnable is set, the MEC will wait for the DMA to finish before
        // continuing with the next packet", SDK asynccommandbuffer.h). The host's MEC keeps
        // running unless CP_SYNC is set (PAL `DmaDataInfo::sync`, which its compute command
        // buffer sets too), so without it a title's "clear the counter, dispatch, copy the count
        // out, dispatch indirect" races every DMA against the packets after it.
        let cp_sync = if queue == Queue::Compute { !confirm } else { D::CP_SYNC.field.get(abi_control) != 0 };
        let control = D::SRC_SEL.field.put(src)
            | D::DST_SEL.field.put(dst)
            | D::ENGINE_SEL.field.put(u32::from(pfp))
            | D::CP_SYNC.field.put(u32::from(cp_sync))
            | self.cache_bits(abi_control & policy);
        // The ABI copies the raw SDK DmaDataWriteConfirm bit into `confirm`: zero enables.
        let command = D::BYTE_COUNT.field.put(bytes)
            | D::RAW_WAIT.field.put(u32::from(wait_previous))
            | D::DISABLE_WR_CONFIRM.field.put(u32::from(confirm));
        let [src_lo, src_hi] = PacketOutput::address(source);
        let [dst_lo, dst_hi] = PacketOutput::address(destination);
        out.fixed(D::OPCODE, 0, [control, src_lo, src_hi, dst_lo, dst_hi, command])
    }

    /// The cache policy fields of a transfer that the title decides: those of its ends that are
    /// not GDS. The PS5's GDS is not memory, so a policy for that end says nothing there, and
    /// Ghost of Yotei passes kBypass. The stand-in is GL2-cached memory that programs count in at
    /// the L2, so the CP reaches it through the cache with the default policy, as radv's CP DMA
    /// does. With the title's kBypass a copy read the memory under the cache, zero, and a clear
    /// left the counter's dirty line as it was, so the counts added up over the frames (mix,
    /// `tests/gds_counters`).
    fn title_policy(gds_source: bool, source: u32, gds_destination: bool, destination: u32) -> u32 {
        (if gds_source { 0 } else { source }) | if gds_destination { 0 } else { destination }
    }

    /// A GDS offset expressed in `unit` bytes, as a VA in the emulated GDS buffer.
    fn gds_address(&self, offset: u64, bytes: u32, unit: u64) -> Result<u64> {
        const GDS_BYTES: u64 = 0x20000;
        if self.consts.gds == 0 || offset > (GDS_BYTES - u64::from(bytes)) / unit {
            return Err(Error::invalid("GDS access exceeds the host GDS buffer"));
        }
        Ok(self.consts.gds + offset * unit)
    }

    /// COPY_DATA and WRITE_DATA name registers by their absolute dword addresses. The CP can
    /// transfer values unchanged only, and a multiword transfer needs a consecutive host run.
    fn register_run(&self, queue: Queue, address: u64, count: u32) -> Result<u64> {
        let first = u32::try_from(address).map_err(|_| Error::invalid("register address is out of range"))?;
        let bank = Bank::ALL
            .into_iter()
            .find(|&bank| {
                let start = Self::bank_base(bank);
                (start..start + bank.dwords()).contains(&first)
            })
            .ok_or_else(|| Error::unsupported("register address is outside the translated banks"))?;
        let map = self.consts.host.register_map().bank(bank);
        let first = first - Self::bank_base(bank);
        let mut first_host = 0;
        for index in 0..count {
            let entry = map
                .get(first + index)
                .filter(|entry| {
                    matches!(entry.class(), Class::Pass | Class::Move | Class::Object)
                        && entry.flags().uconfig_index == 0
                })
                .ok_or_else(|| {
                    Error::unsupported("memory packet register needs a value conversion or indexed write")
                })?;
            let target = entry.host();
            if target.bank == Bank::Context && queue != Queue::Graphics {
                return Err(Error::unsupported("context register accesses require a graphics queue"));
            }
            let host = Self::bank_base(target.bank) + u32::from(target.dword);
            if index == 0 {
                first_host = host;
            } else if host != first_host + index {
                return Err(Error::unsupported("memory packet register operands are nonconsecutive on the host"));
            }
        }
        Ok(u64::from(first_host))
    }

    const fn bank_base(bank: Bank) -> u32 {
        match bank {
            Bank::Context => sid::SI_CONTEXT_REG_OFFSET / 4,
            Bank::Shader => sid::SI_SH_REG_OFFSET / 4,
            Bank::UserConfig => sid::CIK_UCONFIG_REG_OFFSET / 4,
        }
    }
}

impl PacketOutput<'_> {
    fn confirmed_memory_write() -> u32 {
        use pfp::WRITE_DATA as W;
        W::DST_SEL.field.put(W::enums::dst_sel::MEMORY) | W::WR_CONFIRM.field.put(1)
    }

    fn write_data(&mut self, flags: u32, control: u32, address: u64, values: &[u32]) -> Result<()> {
        let [lo, hi] = Self::address(address);
        self.packet(pfp::WRITE_DATA::OPCODE, Self::WRITE_HEADER + values.len() as u32, flags, |body| {
            body[..3].copy_from_slice(&[control, lo, hi]);
            body[3..].copy_from_slice(values);
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn atomic(&mut self, op: u32, command: u32, address: u64, source: u64, compare: u64, interval: u32, cache: u32) -> Result<()> {
        use meg::ATOMIC_MEM as A;
        let control = A::ATOMIC.field.put(op) | A::COMMAND.field.put(command) | cache;
        let [addr_lo, addr_hi] = Self::address(address);
        let [src_lo, src_hi] = Self::address(source);
        let [cmp_lo, cmp_hi] = Self::address(compare);
        self.fixed(
            A::OPCODE,
            0,
            [control, addr_lo, addr_hi, src_lo, src_hi, cmp_lo, cmp_hi, A::LOOP_INTERVAL.field.put(interval)],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn wait(
        &mut self,
        queue: Queue,
        bits64: bool,
        function: u32,
        pfp: bool,
        address: u64,
        reference: u64,
        mask: u64,
        poll: u32,
        cache: u32,
    ) -> Result<()> {
        use pfp::{WAIT_REG_MEM as W, WAIT_REG_MEM64 as W64};
        let pfp = HostPackets::use_pfp(queue, pfp)?;
        if function > 6 || poll > W::POLL_INTERVAL.field.mask() || address & (if bits64 { 7 } else { 3 }) != 0 {
            return Err(Error::invalid("WAIT_REG_MEM function, interval or alignment is out of range"));
        }
        // A plain ME/PFP wait and a preemptable 64-bit MEC wait. Keep ACE offload clear (D79).
        let mut control = W::FUNCTION.field.put(function)
            | W::MEM_SPACE.field.put(W::enums::mem_space::MEMORY_SPACE)
            | W::ENGINE_SEL.field.put(u32::from(pfp))
            | cache;
        let [lo, hi] = Self::address(address);
        if bits64 {
            if queue == Queue::Compute {
                control |= mec::WAIT_REG_MEM64::OPERATION.field.put(W64::enums::operation::WAIT_MEM_PREEMPTABLE);
            }
            let [reference_lo, reference_hi] = Self::address(reference);
            let [mask_lo, mask_hi] = Self::address(mask);
            self.fixed(W64::OPCODE, 0, [control, lo, hi, reference_lo, reference_hi, mask_lo, mask_hi, poll])
        } else {
            self.fixed(W::OPCODE, 0, [control, lo, hi, reference as u32, mask as u32, poll])
        }
    }
}
