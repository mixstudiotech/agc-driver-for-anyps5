//! The graphics queue's GPU register shadow and reset image.
//!
//! On gfx11.5 the CP mirrors register writes into our application image. LOAD
//! packets restore that image at every submission. On the RX 9070 the firmware
//! retains live registers across submissions under CONTEXT_CONTROL, while
//! application shadow writes and legacy LOADs do not provide a working
//! save/restore pair (gfx12::rx9070_graphics_shadow_banks_before_draw). Only guest reset, push
//! and pop operations and driver dispatches use explicit memory images there.
//! The sequences depend only on the block's addresses: they are built once per queue, and the
//! caller copies them where they run (the submission's preamble IB, a trampoline). Packets are
//! encoded with the gfx11 CP table; the gfx12 one has the same opcodes and fields for all of them
//! (checked below).

mod ranges;

pub use ranges::ShadowedRanges;

use super::arena::Range;
use super::{packet_dwords, Generation};
use crate::amd::defs::gfx115::enums::VGT_EVENT_TYPE::{PIPELINESTAT_START, VGT_FLUSH, VS_PARTIAL_FLUSH};
use crate::amd::defs::{cp_gfx11 as cp, cp_gfx12, sid, PacketField, RegisterRange};
use crate::gpu::packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE};
use crate::gpu::state_block::{self, StateBlockConfig};
use crate::ir::RegisterBank;
use crate::{Error, Result};

/// Maximum DMA_DATA count on gfx11 and later, aligned down to 32 bytes as in radv.
const DMA_MAX_BYTES: u32 = 32767 & !31;

/// Where a register bank lies in the register space and in a register image (Mesa's `sid.h`: SH
/// at 0, context at 4 KiB, user config at 36 KiB).
#[derive(Clone, Copy, Debug)]
struct BankImage {
    /// Byte address of the bank's first register.
    base: u32,
    /// Byte offset of the bank in an image.
    offset: u32,
    bytes: u32,
}

impl BankImage {
    const fn of(bank: RegisterBank) -> Self {
        match bank {
            RegisterBank::Shader => Self {
                base: sid::SI_SH_REG_OFFSET,
                offset: sid::SI_SHADOWED_SH_REG_OFFSET,
                bytes: sid::SI_SH_REG_SPACE_SIZE,
            },
            RegisterBank::Context => Self {
                base: sid::SI_CONTEXT_REG_OFFSET,
                offset: sid::SI_SHADOWED_CONTEXT_REG_OFFSET,
                bytes: sid::SI_CONTEXT_REG_SPACE_SIZE,
            },
            RegisterBank::UserConfig => Self {
                base: sid::CIK_UCONFIG_REG_OFFSET,
                offset: sid::SI_SHADOWED_UCONFIG_REG_OFFSET,
                bytes: sid::SI_UCONFIG_REG_SPACE_SIZE,
            },
        }
    }
}

const fn same(a: PacketField, b: PacketField) -> bool {
    a.dword == b.dword && a.field.shift == b.field.shift && a.field.width == b.field.width
}

// The gfx12 CP table encodes this module's packets as the gfx11 one does.
const _: () = {
    use {cp::pfp as g11, cp_gfx12::pfp as g12};
    assert!(g11::EVENT_WRITE::OPCODE == g12::EVENT_WRITE::OPCODE);
    assert!(same(g11::EVENT_WRITE::EVENT_TYPE, g12::EVENT_WRITE::EVENT_TYPE));
    assert!(same(g11::EVENT_WRITE::EVENT_INDEX, g12::EVENT_WRITE::EVENT_INDEX));
    assert!(cp::meg::RELEASE_MEM::OPCODE == cp_gfx12::meg::RELEASE_MEM::OPCODE);
    assert!(same(cp::meg::RELEASE_MEM::PWS_ENABLE, cp_gfx12::meg::RELEASE_MEM::PWS_ENABLE));
    assert!(g11::LOAD_UCONFIG_REG::OPCODE == g12::LOAD_UCONFIG_REG::OPCODE);
    assert!(g11::LOAD_CONTEXT_REG::OPCODE == g12::LOAD_CONTEXT_REG::OPCODE);
    assert!(g11::LOAD_SH_REG::OPCODE == g12::LOAD_SH_REG::OPCODE);
    assert!(g11::PFP_SYNC_ME::OPCODE == g12::PFP_SYNC_ME::OPCODE);
    assert!(g11::CONTEXT_CONTROL::OPCODE == g12::CONTEXT_CONTROL::OPCODE);
    assert!(same(g11::CONTEXT_CONTROL::UPDATE_SHADOW_ENABLES, g12::CONTEXT_CONTROL::UPDATE_SHADOW_ENABLES));
    assert!(same(g11::CONTEXT_CONTROL::SHADOW_GLOBAL_CONFIG, g12::CONTEXT_CONTROL::SHADOW_GLOBAL_CONFIG));
    assert!(same(g11::CONTEXT_CONTROL::LOAD_CS_SH_REGS, g12::CONTEXT_CONTROL::LOAD_CS_SH_REGS));
    assert!(g11::DMA_DATA::OPCODE == g12::DMA_DATA::OPCODE);
    assert!(same(g11::DMA_DATA::ENGINE_SEL, g12::DMA_DATA::ENGINE_SEL));
    assert!(same(g11::DMA_DATA::SRC_SEL, g12::DMA_DATA::SRC_SEL));
    assert!(same(g11::DMA_DATA::DST_SEL, g12::DMA_DATA::DST_SEL));
    assert!(same(g11::DMA_DATA::CP_SYNC, g12::DMA_DATA::CP_SYNC));
    assert!(same(g11::DMA_DATA::BYTE_COUNT, g12::DMA_DATA::BYTE_COUNT));
    assert!(g11::WRITE_DATA::OPCODE == g12::WRITE_DATA::OPCODE);
    assert!(same(g11::WRITE_DATA::DST_SEL, g12::WRITE_DATA::DST_SEL));
    assert!(same(g11::WRITE_DATA::WR_CONFIRM, g12::WRITE_DATA::WR_CONFIRM));
    assert!(g11::WRITE_DATA::enums::dst_sel::MEMORY == g12::WRITE_DATA::enums::dst_sel::MEMORY);
    assert!(g11::ACQUIRE_MEM::OPCODE == g12::ACQUIRE_MEM::OPCODE);
    assert!(same(g11::ACQUIRE_MEM::PWS_STAGE_SEL, g12::ACQUIRE_MEM::PWS_STAGE_SEL));
    assert!(same(g11::ACQUIRE_MEM::PWS_ENA, g12::ACQUIRE_MEM::PWS_ENA));
};

/// One graphics queue's register-state block: the shadow the CP writes and loads, the default
/// image, the save areas, and the pushed flag. Offsets from the block's start.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ShadowLayout {
    pub shadow: u64,
    pub defaults: u64,
    pub saved: u64,
    /// Reserved compute SH save area in the shadow allocation.
    pub compute_saved: u64,
    /// Bytes of the block.
    pub bytes: u64,
}

impl ShadowLayout {
    /// Alignment of the block and its register images (radv allocates the shadow 4 KiB aligned).
    pub const ALIGNMENT: u64 = 4096;
    /// Bytes of the shadow and of the default image: Mesa's register image
    /// (`SI_SHADOWED_REG_BUFFER_SIZE`).
    pub const IMAGE_BYTES: u64 = sid::SI_SHADOWED_REG_BUFFER_SIZE as u64;
    /// Bytes of a saved context: the context bank up to 0x29000, past every gfx11.5 and gfx12
    /// context register.
    pub const CONTEXT_BYTES: u64 = 0x1000;
    /// Pushed contexts the save area holds: one, as the guest's (`ContextStateOp` pushes once).
    pub const CONTEXT_STACK_DEPTH: u64 = 1;
    /// Bytes of the compute save area: the SH bank up to 0x1000 bytes, past every compute
    /// register.
    pub const COMPUTE_BYTES: u64 = 0x1000;

    /// The GPU's one-dword context-push flag follows both save areas on a direct PM4 queue.
    pub const fn pushed(self) -> Option<u64> {
        let offset = self.compute_saved + Self::COMPUTE_BYTES;
        if self.bytes >= offset + 4 { Some(offset) } else { None }
    }
}

/// A context-state operation (`sceAgcDcbContextStateOp`, the guest's CLEAR_STATE command), by the
/// guest's numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ContextStateOp {
    /// The context registers back to the queue's defaults.
    Clear = 0,
    /// Saves the context registers.
    Push = 1,
    /// Restores the saved context registers.
    Pop = 2,
    /// Saves the context registers, then clears them.
    PushThenClear = 3,
}

impl ContextStateOp {
    pub const ALL: [Self; 4] = [Self::Clear, Self::Push, Self::Pop, Self::PushThenClear];

    /// The operation the guest numbers `operation`.
    pub fn from_guest(operation: u32) -> Option<Self> {
        Self::ALL.get(operation as usize).copied()
    }
}

/// A register write: bank, host dword in the bank, value.
pub type RegisterWrite = (RegisterBank, u32, u32);

/// The GPU addresses of one queue's block with its generation's ranges: what the sequences are
/// built from.
#[derive(Debug)]
struct Block {
    ranges: &'static ShadowedRanges,
    gfx12: bool,
    render_backend_mask: u64,
    /// Only the direct GFX12 queue owns immutable rings at construction.
    rings: Option<state_block::AttributeRing>,
    shadow: u64,
    defaults: u64,
    saved: u64,
    compute_saved: u64,
    pushed: Option<u64>,
}

impl Block {
    /// `ac_create_shadowing_ib_preamble(info, shadow, dpbb_allowed = false)`.
    fn preamble(&self, out: &mut PacketStream) -> Result<()> {
        // Wait for idle, because the loads update VGT ring pointers; VGT_FLUSH is required even if
        // VGT is idle, it resets VGT pointers.
        out.event_write(VS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
        out.event_write(VGT_FLUSH, 0)?;
        out.pixel_pipe_stat_mask(self.render_backend_mask)?;
        // Idle through a bottom-of-pipe event before the attribute ring registers change: the PWS
        // counter instead of a memory write.
        out.release_mem_pws_bottom_of_pipe()?;
        self.acquire_mem_pws(out)?;
        self.context_control(out)?;
        if !self.gfx12 {
            self.loads(out)?;
        }
        Ok(())
    }

    /// ACQUIRE_MEM waiting at the PFP for the last timestamp event, then invalidating every cache
    /// and writing GL2 back (gfx12 has no GLM and no GL1).
    fn acquire_mem_pws(&self, out: &mut PacketStream) -> Result<()> {
        use cp::pfp::ACQUIRE_MEM as A;
        let mut packet = [0; 8];
        A::PWS_STAGE_SEL.set(&mut packet, A::enums::pws_stage_sel::CP_PFP);
        A::PWS_COUNTER_SEL.set(&mut packet, A::enums::pws_counter_sel::TS_SELECT);
        A::PWS_ENA2.set(&mut packet, 1);
        packet[2] = 0xffff_ffff;
        packet[3] = 0x01ff_ffff;
        A::PWS_ENA.set(&mut packet, 1);
        packet[7] = self.invalidate_all();
        out.raw_packet(A::OPCODE, 0, &packet[1..])
    }

    /// GCR_CNTL invalidating every cache and writing GL2 back (gfx12 has no GLM and no GL1).
    fn invalidate_all(&self) -> u32 {
        use crate::amd::defs::pkt3::dwords::GCR_CNTL as G;
        if self.gfx12 {
            gcr::INVALIDATE_ALL & !(G::GLM_WB.mask() | G::GLM_INV.mask() | G::GL1_INV.mask())
        } else {
            gcr::INVALIDATE_ALL
        }
    }

    /// The compute registers' part of the SH image in the shadow and in the save area (which
    /// mirrors the bank from its start), and its bytes.
    fn compute_parts(&self) -> (u64, u64, u32) {
        let span = self.ranges.compute_span();
        let in_image = u64::from(BankImage::of(RegisterBank::Shader).offset + span.start);
        (self.shadow + in_image, self.compute_saved + u64::from(span.start), span.len() as u32)
    }

    /// What goes before a compute dispatch the driver puts into the title's stream (the clear
    /// resolve, PLAN §13.3): the title's own dispatches drained, what it drew written out of
    /// the CB and DB caches, every cache invalidated, and the shadow's compute registers
    /// saved, so that the driver's program and user data go through the shadow like any
    /// other write and a preempted queue resumes with what the hardware had.
    fn before_driver_dispatch(&self, out: &mut PacketStream) -> Result<()> {
        out.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
        out.release_mem_pws(event::CACHE_FLUSH_AND_INV_TS_EVENT, gcr::RELEASE_GLM_WB | gcr::RELEASE_GLM_INV | gcr::RELEASE_SEQ_FORWARD)?;
        self.acquire_mem_pws(out)?;
        if self.gfx12 {
            return self.save_live(out, self.compute_saved, self.ranges.cs_sh, RegisterBank::Shader);
        }
        let (shadow, saved, bytes) = self.compute_parts();
        self.copy(out, saved, shadow, bytes)
    }

    /// What goes after it: the dispatch drained, its stores written back through L2 for the CB
    /// and DB to read, and the title's compute registers back in the shadow and loaded.
    fn after_driver_dispatch(&self, out: &mut PacketStream) -> Result<()> {
        out.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
        out.acquire_mem_global(self.invalidate_all())?;
        if self.gfx12 {
            return self.restore_indexed(out, RegisterBank::Shader, self.compute_saved, self.ranges.cs_sh, SHADER_TYPE_COMPUTE);
        }
        let (shadow, saved, bytes) = self.compute_parts();
        self.copy(out, shadow, saved, bytes)?;
        self.load(out, cp::pfp::LOAD_SH_REG::OPCODE, RegisterBank::Shader, self.ranges.cs_sh)
    }

    /// CONTEXT_CONTROL loading and shadowing the context, SH and user-config banks, and shadowing
    /// the config bank.
    fn context_control(&self, out: &mut PacketStream) -> Result<()> {
        use cp::pfp::CONTEXT_CONTROL as C;
        let mut packet = [0; 3];
        for field in [
            C::UPDATE_LOAD_ENABLES,
            C::LOAD_PER_CONTEXT_STATE,
            C::LOAD_CS_SH_REGS,
            C::LOAD_GFX_SH_REGS,
            C::LOAD_GLOBAL_UCONFIG,
            C::UPDATE_SHADOW_ENABLES,
            C::SHADOW_PER_CONTEXT_STATE,
            C::SHADOW_CS_SH_REGS,
            C::SHADOW_GFX_SH_REGS,
            C::SHADOW_GLOBAL_UCONFIG,
            C::SHADOW_GLOBAL_CONFIG,
        ] {
            field.set(&mut packet, 1);
        }
        out.raw_packet(C::OPCODE, 0, &packet[1..])
    }

    /// Every range loaded from the shadow.
    fn loads(&self, out: &mut PacketStream) -> Result<()> {
        for (opcode, bank, ranges) in self.ranges.loads() {
            self.load(out, opcode, bank, ranges)?;
        }
        Ok(())
    }

    /// LOAD_*_REG of `ranges` from the shadow (`ac_build_load_reg`). Its base is the bank's image,
    /// which is also where the CP shadows the bank from then on.
    fn load(&self, out: &mut PacketStream, opcode: u32, bank: RegisterBank, ranges: &[RegisterRange]) -> Result<()> {
        let image = BankImage::of(bank);
        let address = self.shadow + u64::from(image.offset);
        let mut body = Vec::with_capacity(2 + 2 * ranges.len());
        body.extend([address as u32, (address >> 32) as u32]);
        for range in ranges {
            body.extend([(range.offset - image.base) / 4, range.size / 4]);
        }
        out.raw_packet(opcode, 0, &body)
    }

    /// Copies `bytes` from `source` to `destination` once the micro engine has stored every
    /// register write before it: the prefetch parser runs the DMA through L2 and waits for it, so
    /// the packets after it read the copy.
    fn copy(&self, out: &mut PacketStream, destination: u64, source: u64, bytes: u32) -> Result<()> {
        use cp::pfp::DMA_DATA as D;
        if bytes == 0 || bytes > DMA_MAX_BYTES {
            return Err(Error::invalid(format!("register shadow: a copy of {bytes} bytes")));
        }
        out.raw_packet(cp::pfp::PFP_SYNC_ME::OPCODE, 0, &[0])?;
        let mut packet = [0; 7];
        D::ENGINE_SEL.set(&mut packet, D::enums::engine_sel::PREFETCH_PARSER);
        D::SRC_SEL.set(&mut packet, D::enums::src_sel::SRC_ADDR_USING_L2);
        D::DST_SEL.set(&mut packet, D::enums::dst_sel::DST_ADDR_USING_L2);
        D::CP_SYNC.set(&mut packet, 1);
        packet[2] = source as u32;
        packet[3] = (source >> 32) as u32;
        packet[4] = destination as u32;
        packet[5] = (destination >> 32) as u32;
        D::BYTE_COUNT.set(&mut packet, bytes);
        out.raw_packet(D::OPCODE, 0, &packet[1..])
    }

    /// Copies the restored part of `bank` from the image at `from` to the image at `to`.
    fn copy_bank(&self, out: &mut PacketStream, to: u64, from: u64, bank: RegisterBank) -> Result<()> {
        let span = self.ranges.span(bank);
        let offset = u64::from(BankImage::of(bank).offset + span.start);
        self.copy(out, to + offset, from + offset, span.len() as u32)
    }

    /// PAL gfx12 CmdUtil::BuildLoadContextRegsIndex: direct address, offset and
    /// size. Split contiguous runs at the packet limit. Unlike LOAD_*_REG, these
    /// packets read an explicit image even under firmware-managed shadowing.
    fn restore_indexed(
        &self, out: &mut PacketStream, bank: RegisterBank, base: u64, ranges: &[RegisterRange], flags: u32,
    ) -> Result<()> {
        let opcode = super::load_opcode(bank);
        // The ME may still be updating this image with WRITE_DATA or COPY_DATA.
        out.raw_packet(cp::pfp::PFP_SYNC_ME::OPCODE, 0, &[0])?;
        // PAL limits direct offset-and-size context loads to eight dwords.
        let limit = if bank == RegisterBank::Context { 8 } else { 0x3fff };
        for range in ranges {
            let first = (range.offset - BankImage::of(bank).base) / 4;
            let end = first + range.size / 4;
            for offset in (first..end).step_by(limit as usize) {
                let address = base + u64::from(offset) * 4;
                let count = (end - offset).min(limit);
                out.raw_packet(opcode, flags, &[address as u32, (address >> 32) as u32, offset, count])?;
            }
        }
        Ok(())
    }

    /// Restore each bank from the defaults, through the application shadow only on gfx11.5.
    fn reset(&self, out: &mut PacketStream) -> Result<()> {
        if self.gfx12 {
            use RegisterBank::{Context, Shader, UserConfig};
            for (bank, ranges, flags) in [
                (UserConfig, self.ranges.uconfig, 0),
                (Context, self.ranges.context, 0),
                (Shader, self.ranges.sh, 0),
                (Shader, self.ranges.cs_sh, SHADER_TYPE_COMPUTE),
            ] {
                let base = self.defaults + u64::from(BankImage::of(bank).offset);
                self.restore_indexed(out, bank, base, ranges, flags)?;
            }
            return Ok(());
        }
        for bank in [RegisterBank::UserConfig, RegisterBank::Context, RegisterBank::Shader] {
            self.copy_bank(out, self.shadow, self.defaults, bank)?;
        }
        self.loads(out)
    }

    /// The restored part of the context bank in the shadow, in the default image and in the save
    /// area (which mirrors the bank from its start), and its bytes.
    fn context_parts(&self) -> (u64, u64, u64, u32) {
        let span = self.ranges.span(RegisterBank::Context);
        let in_image = u64::from(BankImage::of(RegisterBank::Context).offset + span.start);
        (self.shadow + in_image, self.defaults + in_image, self.saved + u64::from(span.start), span.len() as u32)
    }

    /// Firmware-owned banks have no readable application mirror. Take a
    /// point-in-time copy only for explicit guest saves or driver dispatches.
    /// Record templates once per queue. The save area mirrors the bank's base.
    fn save_live(&self, out: &mut PacketStream, base: u64, ranges: &[RegisterRange], bank: RegisterBank) -> Result<()> {
        use cp_gfx12::pfp::COPY_DATA as C;
        let control = C::SRC_SEL.field.put(C::enums::src_sel::MEM_MAPPED_REGISTER)
            | C::DST_SEL.field.put(C::enums::dst_sel::TC_L2)
            | C::WR_CONFIRM.field.put(1);
        for range in ranges {
            for byte in (range.offset..range.end()).step_by(4) {
                let address = base + u64::from(byte - BankImage::of(bank).base);
                out.raw_packet(C::OPCODE, 0, &[control, byte / 4, 0, address as u32, (address >> 32) as u32])?;
            }
        }
        Ok(())
    }

    /// The copies of `op` between the shadow, the default image and the save area, then the context
    /// ranges reloaded unless only saved.
    fn context_op(&self, op: ContextStateOp, out: &mut PacketStream) -> Result<()> {
        let (shadow, defaults, saved, bytes) = self.context_parts();
        let source = match op {
            ContextStateOp::Clear => defaults,
            ContextStateOp::Push => {
                if self.gfx12 {
                    self.save_live(out, self.saved, self.ranges.context, RegisterBank::Context)?;
                } else {
                    self.copy(out, saved, shadow, bytes)?;
                }
                return self.write_pushed(out, 1);
            }
            ContextStateOp::Pop => saved,
            ContextStateOp::PushThenClear => {
                self.context_op(ContextStateOp::Push, out)?;
                return self.context_op(ContextStateOp::Clear, out);
            }
        };
        if self.gfx12 {
            let base = source - u64::from(self.ranges.span(RegisterBank::Context).start);
            self.restore_indexed(out, RegisterBank::Context, base, self.ranges.context, 0)?;
        } else {
            self.copy(out, shadow, source, bytes)?;
            self.load(out, cp::pfp::LOAD_CONTEXT_REG::OPCODE, RegisterBank::Context, self.ranges.context)?;
        }
        if op == ContextStateOp::Pop {
            // HostPackets extracts the flag address from the final WRITE_DATA of Pop.
            self.write_pushed(out, 0)?;
        }
        Ok(())
    }

    /// radv's queue preamble state as `gpu::state_block` writes it, but its CONTEXT_CONTROL: the
    /// shadowing stays on.
    fn queue_state(&self, state: &StateBlockConfig, out: &mut PacketStream) -> Result<()> {
        let words = state_block::shadowed(state)?.into_words();
        let mut at = 0;
        while at < words.len() {
            let header = words[at];
            let dwords = packet_dwords(header).filter(|&dwords| at + dwords <= words.len()).ok_or_else(|| {
                Error::invalid(format!("register shadow: the queue preamble state has a bad packet at dword {at}"))
            })?;
            let packet = &words[at..at + dwords];
            at += dwords;
            let opcode = (header >> 8) & 0xff;
            let bank = [RegisterBank::Shader, RegisterBank::Context, RegisterBank::UserConfig]
                .into_iter()
                .find(|bank| bank.set_opcode() == opcode);
            match bank {
                Some(bank) => {
                    let writes: Vec<RegisterWrite> =
                        packet[2..].iter().zip(packet[1]..).map(|(&value, dword)| (bank, dword, value)).collect();
                    self.set_registers(out, &writes)?;
                }
                None if opcode == cp::pfp::CONTEXT_CONTROL::OPCODE => {}
                None => out.raw_packet(opcode, header & 0xff, &packet[1..])?,
            }
        }
        Ok(())
    }

    /// Seed the reset image and the initial context save. On gfx12 each SET
    /// run also writes its explicit default, so the legacy shadow is never read.
    fn keep_defaults(&self, out: &mut PacketStream) -> Result<()> {
        if self.gfx12 {
            let (_, defaults, saved, bytes) = self.context_parts();
            return self.copy(out, saved, defaults, bytes);
        }
        for bank in [RegisterBank::UserConfig, RegisterBank::Context, RegisterBank::Shader] {
            self.copy_bank(out, self.defaults, self.shadow, bank)?;
        }
        let (shadow, _, saved, bytes) = self.context_parts();
        self.copy(out, saved, shadow, bytes)
    }

    /// `writes` stored into the default image as well, by the micro engine with the write
    /// confirmed: every copy out of the image waits for the micro engine first (`copy`).
    fn keep_in_defaults(&self, out: &mut PacketStream, writes: &[RegisterWrite]) -> Result<()> {
        for &(bank, dword, value) in writes {
            let image = BankImage::of(bank);
            let byte = dword.checked_mul(4).filter(|&byte| byte < image.bytes).ok_or_else(|| {
                Error::invalid(format!("register shadow: {bank:?} dword 0x{dword:x} is outside the image"))
            })?;
            let target = self.defaults + u64::from(image.offset + byte);
            self.write_confirmed(out, target, value)?;
        }
        Ok(())
    }

    /// The micro engine writes one dword to memory and waits for confirmation.
    fn write_confirmed(&self, out: &mut PacketStream, target: u64, value: u32) -> Result<()> {
        out.write_confirmed(target, &[value])
    }

    fn write_pushed(&self, out: &mut PacketStream, value: u32) -> Result<()> {
        if let Some(address) = self.pushed {
            self.write_confirmed(out, address, value)?;
        }
        Ok(())
    }

    /// The writes as SET_*_REG packets, consecutive registers of a bank in one, after checking that
    /// the preamble restores each: a value written outside the ranges is lost at the next
    /// submission.
    fn set_registers(&self, out: &mut PacketStream, writes: &[RegisterWrite]) -> Result<()> {
        let mut run: Vec<u32> = Vec::new();
        let mut start = None;
        for (index, &(bank, dword, value)) in writes.iter().enumerate() {
            if !self.ranges.restores(bank, dword) {
                return Err(Error::invalid(format!(
                    "register shadow: {bank:?} register 0x{:x} is not restored across submissions",
                    u64::from(BankImage::of(bank).base) + u64::from(dword) * 4
                )));
            }
            run.push(value);
            start.get_or_insert((bank, dword));
            let next = writes.get(index + 1);
            if !next.is_some_and(|&(next_bank, next_dword, _)| next_bank == bank && next_dword == dword + 1) {
                let (bank, first) = start.take().expect("a run has a start");
                out.set_registers(bank, first, &run)?;
                if self.gfx12 {
                    let address = self.defaults + u64::from(BankImage::of(bank).offset + first * 4);
                    out.write_confirmed(address, &run)?;
                }
                run.clear();
            }
        }
        Ok(())
    }
}

/// The register state of one graphics queue on the GPU: the queue's block, and the packet
/// sequences that keep it.
#[derive(Debug)]
pub struct RegisterShadow {
    block: Block,
    memory: Range,
    layout: ShadowLayout,
    preamble: Box<[u32]>,
    restore_end: usize,
    reset: Box<[u32]>,
    reset_banks_end: usize,
    context_ops: [Box<[u32]>; 4],
    driver_dispatch: [Box<[u32]>; 2],
}

impl RegisterShadow {
    /// The block the legacy graphics engine needs. Its register spaces are the same on both
    /// hosts.
    pub fn layout(_generation: &Generation) -> ShadowLayout {
        let defaults = ShadowLayout::IMAGE_BYTES;
        let saved = defaults + ShadowLayout::IMAGE_BYTES;
        let compute_saved = saved + ShadowLayout::CONTEXT_BYTES * ShadowLayout::CONTEXT_STACK_DEPTH;
        let bytes = compute_saved + ShadowLayout::COMPUTE_BYTES;
        ShadowLayout { shadow: 0, defaults, saved, compute_saved, bytes }
    }

    /// The legacy graphics shadow in a mapped block of [`Self::layout`].
    pub fn new(generation: &'static Generation, memory: Range) -> Result<Self> {
        Self::in_layout(generation, memory, Self::layout(generation), 0xff, None)
    }

    pub(crate) fn direct_layout(generation: &Generation) -> ShadowLayout {
        let mut layout = Self::layout(generation);
        layout.bytes += 4;
        layout
    }

    pub(crate) fn direct(
        generation: &'static Generation, memory: Range, rb_mask: u64, rings: Option<&StateBlockConfig>,
    ) -> Result<Self> {
        Self::in_layout(generation, memory, Self::direct_layout(generation), rb_mask, rings)
    }

    /// Zeros and sets up the register shadow in CPU-mapped, GPU-visible memory, as radv does
    /// on allocation.
    fn in_layout(
        generation: &'static Generation, memory: Range, layout: ShadowLayout,
        render_backend_mask: u64, rings: Option<&StateBlockConfig>,
    ) -> Result<Self> {
        if memory.cpu.is_null()
            || memory.cpu as usize % 4 != 0
            || memory.gpu % ShadowLayout::ALIGNMENT != 0
            || (memory.bytes as u64) < layout.bytes
        {
            return Err(Error::invalid(format!(
                "register shadow: {} bytes at GPU 0x{:x} do not hold the {}-byte, {}-aligned block",
                memory.bytes,
                memory.gpu,
                layout.bytes,
                ShadowLayout::ALIGNMENT
            )));
        }
        let ranges = ShadowedRanges::of(generation);
        if u64::from(ranges.span(RegisterBank::Context).end) > ShadowLayout::CONTEXT_BYTES {
            return Err(Error::invalid("register shadow: the context ranges do not fit a saved context"));
        }
        if u64::from(ranges.compute_span().end) > ShadowLayout::COMPUTE_BYTES {
            return Err(Error::invalid("register shadow: the compute ranges do not fit the compute save area"));
        }
        // SAFETY: `memory` is mapped for the CPU over `memory.bytes` (`arena::Range`), which holds
        // the block (checked above), and nothing uses the block yet.
        unsafe { std::ptr::write_bytes(memory.cpu, 0, layout.bytes as usize) };
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let block = Block {
            ranges,
            gfx12: generation.gfx12,
            render_backend_mask,
            rings: rings.map(|state| state.attribute_ring),
            shadow: memory.gpu + layout.shadow,
            defaults: memory.gpu + layout.defaults,
            saved: memory.gpu + layout.saved,
            compute_saved: memory.gpu + layout.compute_saved,
            pushed: layout.pushed().map(|offset| memory.gpu + offset),
        };
        use crate::agc::cmd::HostGeneration;
        let host = if generation.gfx12 { HostGeneration::Gfx12 } else { HostGeneration::Gfx115 };
        let build = |emit: &dyn Fn(&mut PacketStream) -> Result<()>| -> Result<Box<[u32]>> {
            let mut out = PacketStream::for_host(host, false);
            emit(&mut out)?;
            Ok(out.into_words().into_boxed_slice())
        };
        let mut preamble = PacketStream::for_host(host, false);
        block.preamble(&mut preamble)?;
        if let Some(config) = rings {
            // After the PWS idle wait and CONTEXT_CONTROL. Never fetch these GFX12
            // pointers from an uninitialized or stale CP shadow.
            state_block::ge_rings(&mut preamble, config)?;
        }
        let restore_end = preamble.words().len();
        preamble.event_write(PIPELINESTAT_START, 0)?;
        let preamble = preamble.into_words().into_boxed_slice();
        let mut reset = PacketStream::for_host(host, false);
        block.reset(&mut reset)?;
        let reset_banks_end = reset.words().len();
        block.write_pushed(&mut reset, 0)?;
        let reset = reset.into_words().into_boxed_slice();
        let context_ops = [
            build(&|out| block.context_op(ContextStateOp::Clear, out))?,
            build(&|out| block.context_op(ContextStateOp::Push, out))?,
            build(&|out| block.context_op(ContextStateOp::Pop, out))?,
            build(&|out| block.context_op(ContextStateOp::PushThenClear, out))?,
        ];
        let driver_dispatch = [build(&|out| block.before_driver_dispatch(out))?, build(&|out| block.after_driver_dispatch(out))?];
        Ok(Self {
            block, memory, layout, preamble, restore_end, reset, reset_banks_end,
            context_ops, driver_dispatch,
        })
    }

    /// What starts every submission on the queue: idle, caches invalidated, shadowing on and the
    /// shadowed ranges loaded.
    pub fn preamble(&self) -> &[u32] {
        &self.preamble
    }

    /// The register restore packets, before the queue replays its CP parameters and starts
    /// pipeline statistics.
    pub(crate) fn restore_preamble(&self) -> &[u32] {
        &self.preamble[..self.restore_end]
    }

    /// The queue's first submission (it starts with the preamble): radv's queue preamble state
    /// (`gpu::state_block`, without its CONTEXT_CONTROL, so shadowing stays on), then `defaults`,
    /// written through the shadow, which is then copied into the default image; the save area
    /// starts as a copy of the context bank too, so a pop without a push restores the defaults.
    /// Every register written must be one the preamble restores.
    pub fn initialize(&self, state: &StateBlockConfig, defaults: &[RegisterWrite]) -> Result<Vec<u32>> {
        let mut words = self.preamble.to_vec();
        words.extend(self.initial_state(state, defaults)?);
        Ok(words)
    }

    /// What [`Self::initialize`] adds after the preamble: for a first submission whose preamble
    /// travels in an IB of its own.
    pub fn initial_state(&self, state: &StateBlockConfig, defaults: &[RegisterWrite]) -> Result<Vec<u32>> {
        if self.block.gfx12 != (state.gpu.host == crate::agc::cmd::HostGeneration::Gfx12)
            || self.block.render_backend_mask != state.gpu.render_backend_mask {
            return Err(Error::invalid("shadow and queue topology differ"));
        }
        let mut out = PacketStream::for_host(state.gpu.host, false);
        // The stand-alone shadow has no device configuration until initialize().
        if self.block.rings.is_some_and(|ring| ring != state.attribute_ring) {
            return Err(Error::invalid("queue and shader attribute ring differ"));
        }
        if self.block.gfx12 && self.block.rings.is_none() {
            state_block::ge_rings(&mut out, state)?;
        }
        // On gfx11.5 the preamble loaded the CPU-zeroed shadow image into every shadowed register.
        // On gfx12 firmware retention skips legacy shadow LOADs, leaving unwritten hardware
        // registers at uninitialized garbage (including VRS feedback/rate enables and bases).
        // Load the zeroed defaults image across all shadowed ranges before writing non-zero state.
        if self.block.gfx12 {
            self.block.reset(&mut out)?;
        }
        self.block.queue_state(state, &mut out)?;
        self.block.set_registers(&mut out, defaults)?;
        self.block.keep_defaults(&mut out)?;
        Ok(out.into_words())
    }

    /// Registers the console's kernel programs for a title, which its command buffers never
    /// write (the tessellation rings): set through the shadow and stored into the default
    /// image too, so `ResetQueue` and suspendPoint keep them. Each must be one the preamble
    /// restores.
    pub fn keep(&self, writes: &[RegisterWrite]) -> Result<Vec<u32>> {
        let host = if self.block.gfx12 {
            crate::agc::cmd::HostGeneration::Gfx12
        } else {
            crate::agc::cmd::HostGeneration::Gfx115
        };
        let mut out = PacketStream::for_host(host, false);
        self.block.set_registers(&mut out, writes)?;
        if !self.block.gfx12 {
            self.block.keep_in_defaults(&mut out, writes)?;
        }
        Ok(out.into_words())
    }

    /// The bank-only reset template used by the legacy engine and the record encoder.
    pub fn reset(&self) -> &[u32] {
        &self.reset[..self.reset_banks_end]
    }

    /// Full graphics reset, including clearing the pushed flag when present.
    pub fn reset_with_pushed(&self) -> &[u32] {
        &self.reset
    }

    /// The context-state operation `op`. The save area holds one context, as the guest's: a push
    /// overwrites it, a pop leaves it.
    pub fn context_op(&self, op: ContextStateOp) -> &[u32] {
        &self.context_ops[op as usize]
    }

    /// The packets that go before and after a compute dispatch of the driver's own in the
    /// title's stream: between them the driver sets its program and user data and dispatches;
    /// after them the title's compute registers are as it left them.
    pub fn driver_dispatch(&self) -> [&[u32]; 2] {
        [&self.driver_dispatch[0], &self.driver_dispatch[1]]
    }

    /// Whether the queue preserves this register. The firmware owns the live gfx12 image.
    pub fn restores(&self, bank: RegisterBank, dword: u32) -> bool {
        self.block.ranges.restores(bank, dword)
    }

    /// Host register `dword` of `bank` as the shadow holds it, for diagnostics: the last value the
    /// CP stored for a shadowed register, once the GPU has written it back to memory (each
    /// preamble writes GL2 back). `None` outside the bank.
    pub fn read(&self, bank: RegisterBank, dword: u32) -> Option<u32> {
        if self.block.gfx12 {
            return None; // No live CP mirror in this allocation.
        }
        let image = BankImage::of(bank);
        let byte = dword.checked_mul(4).filter(|&byte| byte < image.bytes)?;
        let at = self.layout.shadow + u64::from(image.offset + byte);
        // SAFETY: inside the block `new` checked the mapping holds, 4-byte aligned; the GPU writes
        // it concurrently, hence the volatile read.
        Some(unsafe { self.memory.cpu.add(at as usize).cast::<u32>().read_volatile() })
    }

    /// The GPU address of the shadow.
    pub fn address(&self) -> u64 {
        self.block.shadow
    }

    /// The GPU address of the flag tested by ResetQueue's context-push operation.
    pub fn pushed_address(&self) -> Option<u64> {
        self.block.pushed
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/gpu/agc/shadow/mod.rs"]
mod tests;
