//! Reports of the images a program finds at run time ([`crate::image_reports`]).
//!
//! The report rides on the conversion of the T# ([`super::descriptors`]): where the conversion
//! loads its table entries, the bucket the runtime would have the image in is loaded too, and
//! one wait serves all of them; after the conversion the bucket's two hashes are compared with
//! the T#'s. Only an unknown image goes on, to one lane storing the T# into its report slot.
//! A block that uses a T# again does neither for read discovery. Executed image writes report
//! separately after the operation completes, regardless of the conversion cache or known
//! bucket. An unknown image or an executed writer tries once to claim its slot.
//! Only the owner writes the T# and publishes it after the stores complete. The known path
//! does not wait for vector memory.
//!
//! Six SGPRs next to the conversion's own are all it takes, so that a program with none to
//! spare, whose conversion borrows a block of the guest's ([`super::spill`]), reports too:
//! most of a title's programs are of that kind.

use super::{Ctx, LOCAL_LABEL_BASE};
use super::waitcnt::{encode_gfx10, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX, GFX10_VMCNT_MAX};
use crate::image_reports::{CHECK, CONVERTED_BUCKET_BYTES, CONVERTED_ENTRY_BYTES, CONVERTED_OFFSET, KNOWN_BUCKETS, READ_PENDING_OFFSET, REPORTS_OFFSET, WRITE_KNOWN_OFFSET, WRITE_REPORTS_OFFSET, WRITE_PENDING_OFFSET,
    REPORT_CHECK_OFFSET, REPORT_SLOTS, SPREAD};
use crate::ir::{memops, opcodes::{flag, SOPP_WAITCNT}, Fields, Flat, FlatSegment, Instruction, InstructionFamily as F, Operand, Smem, VopExt};
use crate::CompileError;

const SOP1_MOV_B32: u16 = 0x03;
const SOP1_MOV_B64: u16 = 0x04;
const SOP1_FF1_I32_B32: u16 = 0x13;
const SOP1_FF1_I32_B64: u16 = 0x14;
const SOP2_ADD_U32: u16 = 0x00;
const SOP2_MIN_U32: u16 = 0x07;
const SOP2_CSELECT_B32: u16 = 0x0a;
const SOP2_CSELECT_B64: u16 = 0x0b;
const SOP2_AND_B32: u16 = 0x0e;
const SOP2_OR_B64: u16 = 0x11;
const SOP2_XOR_B32: u16 = 0x12;
const SOP2_XOR_B64: u16 = 0x13;
const SOP2_LSHL_B32: u16 = 0x1e;
const SOP2_LSHL_B64: u16 = 0x1f;
const SOP2_LSHR_B32: u16 = 0x20;
const SOP2_MUL_I32: u16 = 0x26;
const SOPC_CMP_LT_I32: u16 = 0x04;
const SOPC_CMP_EQ_U32: u16 = 0x06;
const SOPC_CMP_EQ_U64: u16 = 0x12;
const SOPP_NOP: u16 = 0x00;
const SOPP_CBRANCH_SCC0: u16 = 0x04;
const SOPP_CBRANCH_SCC1: u16 = 0x05;
const SOPP_CBRANCH_EXECZ: u16 = 0x08;
const SMEM_LOAD_DWORDX2: u16 = 0x01;
const SMEM_LOAD_DWORDX16: u16 = 0x04;
const VOP1_MOV_B32: u16 = 0x01;
const VOP1_READFIRSTLANE_B32: u16 = 0x02;
const GLOBAL_STORE_DWORD: u16 = 0x1c;
const GLOBAL_ATOMIC_CMPSWAP: u16 = 0x31;

/// Slot state: 0 is available, 1 is reserved by a wave, and 2 is published to the CPU.
pub const REPORT_STATE_OFFSET: u32 = REPORT_CHECK_OFFSET + 4;
pub const REPORT_READY: u32 = 2;

// A report's SGPRs, from an even base. KNOWN is a bucket's two hashes, and holds EXEC while one
// lane stores; ADDRESS is the table's.
const KNOWN: u8 = 0;
const ADDRESS: u8 = 2;
const HASH: u8 = 4;
const OFFSET: u8 = 5;
/// SGPRs of a report.
pub(super) const SGPRS: u8 = 6;

// The scratch VGPRs.
const V_OFFSET: u8 = 0;
const V_DATA: u8 = 1;
const V_COMPARE: u8 = 2;
const VGPRS: u8 = 3;

/// The label a report's ways out meet at. Other expansions of an instruction label
/// `LOCAL_LABEL_BASE + pc` (pcs are multiples of four).
const LABEL: u32 = LOCAL_LABEL_BASE + 2;
// A writer can follow an emulated float atomic with its own +1/+3 local labels. Keep the
// report's labels in another domain so none of its branches can target that atomic.
const WRITE_LABEL: u32 = 0xf800_0000;

/// A report under way: the registers it works in, between [`Report::begin`] and
/// [`Report::finish`].
#[derive(Clone, Copy)]
pub(super) struct Report {
    table: u64,
    /// The T#'s first SGPR and its dwords.
    source: u8,
    dwords: u8,
    /// The first of the report's SGPRs and VGPRs.
    s: u8,
    v: u8,
    written: bool,
}

impl Report {
    /// A report of the T# at `source` through the table at `table`, in the [`SGPRS`] SGPRs from
    /// `sgprs` (even). Reporting is required when its table is present: an allocation failure
    /// rejects the translation rather than leaving a texture's host copy undiscoverable.
    pub fn new(ctx: &mut Ctx<'_>, table: u64, source: u8, r128: bool, sgprs: u8) -> Result<Self, CompileError> {
        let v = ctx.regs.scratch_vgprs(VGPRS)?;
        Ok(Self { table, source, dwords: if r128 { 4 } else { 8 }, s: sgprs, v, written: false })
    }

    fn sgpr(&self, offset: u8) -> Operand {
        Operand::Sgpr(self.s + offset)
    }

    /// Dword `k` of the guest's T#.
    fn t(&self, k: u8) -> Operand {
        if k < self.dwords { Operand::Sgpr(self.source + k) } else { Operand::InlineInt(0) }
    }

    fn sop2(&self, ctx: &mut Ctx<'_>, origin: &Instruction, opcode: u16, sdst: Operand, src0: Operand, src1: Operand) -> Result<(), CompileError> {
        ctx.lower_gfx1013(origin, F::Sop2, opcode, Fields::Sop2 { sdst, src0, src1 })
    }

    /// `sdst` = dwords 1 to 5 of the T# in one ([`crate::image_reports::fold`]).
    fn fold(&self, ctx: &mut Ctx<'_>, origin: &Instruction, sdst: Operand) -> Result<(), CompileError> {
        self.sop2(ctx, origin, SOP2_XOR_B32, sdst, self.t(1), self.t(2))?;
        for k in 3..6.min(self.dwords) {
            self.sop2(ctx, origin, SOP2_XOR_B32, sdst, sdst, self.t(k))?;
        }
        Ok(())
    }

    fn vmov(&self, ctx: &mut Ctx<'_>, origin: &Instruction, offset: u8, value: Operand) -> Result<(), CompileError> {
        let mov = Fields::Vop1 { vdst: Operand::Vgpr(self.v + offset), src0: value, ext: VopExt::None };
        ctx.lower_gfx1013(origin, F::Vop1, VOP1_MOV_B32, mov)
    }

    fn global(&self, ctx: &mut Ctx<'_>, origin: &Instruction, opcode: u16, offset: u32) -> Result<(), CompileError> {
        let info = memops::flat(opcode).expect("the report's global memory opcode");
        let returns = opcode == GLOBAL_ATOMIC_CMPSWAP;
        let fields = Fields::Flat(Flat {
            segment: FlatSegment::Global,
            vdst: if returns { self.v + V_DATA } else { 0 },
            vdata: self.v + V_DATA,
            vaddr: self.v + V_OFFSET,
            saddr: Some(self.sgpr(ADDRESS)),
            uses_vaddr: true,
            offset: offset as i32,
            glc: returns,
            dlc: false,
            slc: false,
            lds: false,
            kind: info.kind,
            data_dwords: info.dwords,
        });
        ctx.lower_gfx1013(origin, F::Flat, opcode, fields)
    }

    /// Stores `value` at `offset` in the report slot scratch `V_OFFSET` addresses.
    fn store(&self, ctx: &mut Ctx<'_>, origin: &Instruction, value: Operand, offset: u32) -> Result<(), CompileError> {
        self.vmov(ctx, origin, V_DATA, value)?;
        self.global(ctx, origin, GLOBAL_STORE_DWORD, offset)
    }

    /// Claims an empty slot with one compare-and-swap. A collision masks the writer's one lane
    /// off for the stores. The caller restores EXEC after them.
    fn claim(&self, ctx: &mut Ctx<'_>, origin: &Instruction, previous: Operand) -> Result<(), CompileError> {
        self.vmov(ctx, origin, V_DATA, Operand::InlineInt(1))?;
        self.vmov(ctx, origin, V_COMPARE, Operand::InlineInt(0))?;
        // The known path skips this wait, so it cannot retire the guest's earlier operations in
        // the lowerer's gfx12 wait state.
        let waits = ctx.waits.clone();
        self.global(ctx, origin, GLOBAL_ATOMIC_CMPSWAP, REPORT_STATE_OFFSET)?;
        let simm16 = encode_gfx10(0, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX);
        ctx.lower_gfx1013(origin, F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16 })?;
        ctx.waits = waits;
        ctx.lower_gfx1013(origin, F::Vop1, VOP1_READFIRSTLANE_B32, Fields::Vop1 {
            vdst: previous,
            src0: Operand::Vgpr(self.v + V_DATA),
            ext: VopExt::None,
        })?;
        ctx.lower_gfx1013(origin, F::Sopc, SOPC_CMP_EQ_U32, Fields::Sopc { src0: previous, src1: Operand::InlineInt(0) })?;
        let select = if ctx.wave64 { SOP2_CSELECT_B64 } else { SOP2_CSELECT_B32 };
        self.sop2(ctx, origin, select, Operand::ExecLo, Operand::ExecLo, Operand::InlineInt(0))
    }

    /// The SGPR pair a report does not use until it stores ([`Self::unknown`]).
    pub fn pair(&self) -> u8 {
        self.s + KNOWN
    }

    /// `base` into the report's address pair.
    fn address(&self, ctx: &mut Ctx<'_>, origin: &Instruction, base: u64) -> Result<(), CompileError> {
        for (half, value) in [(0, base as u32), (1, (base >> 32) as u32)] {
            ctx.lower_gfx1013(origin, F::Sop1, SOP1_MOV_B32, Fields::Sop1 { sdst: self.sgpr(ADDRESS + half), src0: Operand::Literal(value) })?;
        }
        Ok(())
    }

    /// The T#'s [`crate::image_reports::hash`] into the report's HASH, through OFFSET.
    fn hash(&self, ctx: &mut Ctx<'_>, origin: &Instruction) -> Result<(), CompileError> {
        let (hash, offset) = (self.sgpr(HASH), self.sgpr(OFFSET));
        let literal = Operand::Literal;
        self.fold(ctx, origin, hash)?;
        self.sop2(ctx, origin, SOP2_MUL_I32, offset, self.t(0), literal(SPREAD))?;
        self.sop2(ctx, origin, SOP2_XOR_B32, hash, hash, offset)?;
        self.sop2(ctx, origin, SOP2_MUL_I32, hash, hash, literal(SPREAD))
    }

    /// Looks the T# up in the table's converted part ([`crate::image_reports`], D130). The first
    /// entry of its bucket is loaded whole into the sixteen SGPRs from `entry`; where its guest
    /// half is the T#, the host half is in the first eight and the wave goes to `hit`. Else the
    /// same with the second entry, whose load carries the label `second`. Past that the table
    /// does not hold the image. SCC is the caller's to keep.
    pub fn find(&self, ctx: &mut Ctx<'_>, origin: &Instruction, entry: u8, second: u32, hit: u32) -> Result<(), CompileError> {
        let (hash, offset) = (self.sgpr(HASH), self.sgpr(OFFSET));
        self.address(ctx, origin, self.table + u64::from(CONVERTED_OFFSET))?;
        self.hash(ctx, origin)?;
        self.sop2(ctx, origin, SOP2_LSHR_B32, offset, hash, Operand::InlineInt((32 - KNOWN_BUCKETS.trailing_zeros()) as i8))?;
        self.sop2(ctx, origin, SOP2_LSHL_B32, offset, offset, Operand::InlineInt(CONVERTED_BUCKET_BYTES.trailing_zeros() as i8))?;
        let guest = |pair: u8| Operand::Sgpr(entry + 8 + 2 * pair);
        let branch = |ctx: &mut Ctx<'_>, opcode: u16, target: u32| -> Result<(), CompileError> {
            ctx.lower_gfx1013(origin, F::Sopp, opcode, Fields::Sopp { simm16: 0 })?;
            ctx.out.last_mut().expect("just pushed").branch_target = Some(target);
            Ok(())
        };
        for way in 0..2 {
            let load = Fields::Smem(Smem {
                sdata: Operand::Sgpr(entry),
                sbase: self.s + ADDRESS,
                offset: (way * CONVERTED_ENTRY_BYTES) as i32,
                soffset: offset,
                glc: false,
                dlc: false,
                dwords: 16,
                buffer: false,
            });
            ctx.lower_gfx1013(origin, F::Smem, SMEM_LOAD_DWORDX16, load)?;
            if way == 1 {
                ctx.out.last_mut().expect("just pushed").pc = second;
            }
            let simm16 = encode_gfx10(GFX10_VMCNT_MAX, GFX10_EXPCNT_MAX, 0);
            ctx.lower_gfx1013(origin, F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16 })?;
            if way == 0 {
                // Out at the first pair of dwords that differs.
                for pair in 0..4 {
                    ctx.lower_gfx1013(origin, F::Sopc, SOPC_CMP_EQ_U64, Fields::Sopc { src0: guest(pair), src1: self.t(2 * pair) })?;
                    match pair {
                        3 => branch(ctx, SOPP_CBRANCH_SCC1, hit)?,
                        _ => branch(ctx, SOPP_CBRANCH_SCC0, second)?,
                    }
                }
            } else {
                // What differs is gathered in the entry's guest half, so that a wave whose
                // image the table does not hold falls through.
                for pair in 0..4 {
                    if 2 * pair < self.dwords {
                        self.sop2(ctx, origin, SOP2_XOR_B64, guest(pair), guest(pair), self.t(2 * pair))?;
                    }
                    if pair != 0 {
                        self.sop2(ctx, origin, SOP2_OR_B64, guest(0), guest(0), guest(pair))?;
                    }
                }
                ctx.lower_gfx1013(origin, F::Sopc, SOPC_CMP_EQ_U64, Fields::Sopc { src0: guest(0), src1: Operand::InlineInt(0) })?;
                branch(ctx, SOPP_CBRANCH_SCC1, hit)?;
            }
        }
        Ok(())
    }

    /// The report of an image [`Self::find`] did not find, which leaves the T#'s hash in place:
    /// one lane stores it into its report slot, and the wave goes on at `done`.
    pub fn missed(&self, ctx: &mut Ctx<'_>, origin: &Instruction, done: u32) -> Result<(), CompileError> {
        self.address(ctx, origin, self.table)?;
        self.unknown(ctx, origin, done)
    }

    /// Before the conversion waits for its loads: the T#'s hash, and the load of the bucket the
    /// runtime has the image in if it knows it. SCC is the caller's to keep.
    pub fn begin(&self, ctx: &mut Ctx<'_>, origin: &Instruction) -> Result<(), CompileError> {
        let (hash, offset) = (self.sgpr(HASH), self.sgpr(OFFSET));
        let literal = Operand::Literal;
        self.address(ctx, origin, self.table)?;
        self.hash(ctx, origin)?;
        self.sop2(ctx, origin, SOP2_LSHR_B32, offset, hash, Operand::InlineInt((32 - KNOWN_BUCKETS.trailing_zeros()) as i8))?;
        self.sop2(ctx, origin, SOP2_LSHL_B32, offset, offset, Operand::InlineInt(3))?;
        if self.written {
            self.sop2(ctx, origin, SOP2_ADD_U32, offset, offset, literal(WRITE_KNOWN_OFFSET))?;
        }
        let load = Fields::Smem(Smem { sdata: self.sgpr(KNOWN), sbase: self.s + ADDRESS, offset: 0, soffset: offset, glc: false, dlc: false, dwords: 2, buffer: false });
        ctx.lower_gfx1013(origin, F::Smem, SMEM_LOAD_DWORDX2, load)
    }

    /// The slow path of a report: one lane stores the T# and its check word into the image's
    /// report slot, EXEC waiting in the bucket's registers meanwhile. A wave without a lane
    /// goes to `done`, where the caller goes on. The report's address pair holds the table's
    /// and HASH the T#'s hash.
    fn unknown(&self, ctx: &mut Ctx<'_>, origin: &Instruction, done: u32) -> Result<(), CompileError> {
        let (mov, ff1, lshl) = if ctx.wave64 {
            (SOP1_MOV_B64, SOP1_FF1_I32_B64, SOP2_LSHL_B64)
        } else {
            (SOP1_MOV_B32, SOP1_FF1_I32_B32, SOP2_LSHL_B32)
        };
        let restore = WRITE_LABEL + origin.pc + 2;
        let literal = Operand::Literal;
        let (first, hash, offset) = (self.sgpr(KNOWN), self.sgpr(HASH), self.sgpr(OFFSET));
        let branch_to_done = |ctx: &mut Ctx<'_>, opcode: u16| -> Result<(), CompileError> {
            ctx.lower_gfx1013(origin, F::Sopp, opcode, Fields::Sopp { simm16: 0 })?;
            ctx.out.last_mut().expect("just pushed").branch_target = Some(done);
            Ok(())
        };
        if self.written {
            // Only the cold miss path drains the image store/atomic before claiming & publishing.
            // Preserve the lowerer's wait state because the fast path skips these waits.
            let waits = ctx.waits.clone();
            let simm16 = encode_gfx10(0, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX);
            ctx.lower_gfx1013(origin, F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16 })?;
            ctx.wait_for_stores(origin)?;
            ctx.waits = waits;
        }
        // One lane stores the T# and its check word into the image's report slot. EXEC waits in
        // the bucket's registers meanwhile.
        ctx.lower_gfx1013(origin, F::Sop1, ff1, Fields::Sop1 { sdst: offset, src0: Operand::ExecLo })?;
        ctx.lower_gfx1013(origin, F::Sopc, SOPC_CMP_LT_I32, Fields::Sopc { src0: offset, src1: Operand::InlineInt(0) })?;
        branch_to_done(ctx, SOPP_CBRANCH_SCC1)?;
        ctx.lower_gfx1013(origin, F::Sop1, mov, Fields::Sop1 { sdst: first, src0: Operand::ExecLo })?;
        self.sop2(ctx, origin, lshl, Operand::ExecLo, Operand::InlineInt(1), offset)?;
        // The slot comes from the T#'s hash, which `begin` left in HASH: every view of one
        // memory gets its own slot ([`crate::image_reports::report_offset`]).
        self.sop2(ctx, origin, SOP2_LSHR_B32, offset, hash, Operand::InlineInt(14))?;
        self.sop2(ctx, origin, SOP2_AND_B32, offset, offset, literal((REPORT_SLOTS - 1) << 6))?;
        self.sop2(ctx, origin, SOP2_ADD_U32, offset, offset, literal(if self.written { WRITE_REPORTS_OFFSET } else { REPORTS_OFFSET }))?;
        self.vmov(ctx, origin, V_OFFSET, offset)?;
        self.claim(ctx, origin, offset)?;
        if self.written {
            ctx.lower_gfx1013(origin, F::Sopp, SOPP_CBRANCH_EXECZ, Fields::Sopp { simm16: 0 })?;
            ctx.out.last_mut().expect("just pushed").branch_target = Some(restore);
        }
        for k in 0..8 {
            self.store(ctx, origin, self.t(k), u32::from(k) * 4)?;
        }
        self.fold(ctx, origin, hash)?;
        self.sop2(ctx, origin, SOP2_XOR_B32, hash, hash, literal(CHECK))?;
        self.store(ctx, origin, hash, REPORT_CHECK_OFFSET)?;
        ctx.wait_for_stores(origin)?;
        self.store(ctx, origin, Operand::InlineInt(REPORT_READY as i8), REPORT_STATE_OFFSET)?;
        if self.written {
            // The wake flag follows READY globally. Only the claiming lane still has EXEC
            // enabled; a colliding writer cannot wake the CPU for an unpublished slot.
            ctx.wait_for_stores(origin)?;
            self.vmov(ctx, origin, V_OFFSET, literal(WRITE_PENDING_OFFSET))?;
            self.store(ctx, origin, Operand::InlineInt(1), 0)?;
            ctx.lower_gfx1013(origin, F::Sopp, SOPP_NOP, Fields::Sopp { simm16: 0 })?;
            ctx.out.last_mut().expect("just pushed").pc = restore;
        } else {
            ctx.wait_for_stores(origin)?;
            self.vmov(ctx, origin, V_OFFSET, literal(READ_PENDING_OFFSET))?;
            self.store(ctx, origin, Operand::InlineInt(1), 0)?;
        }
        ctx.lower_gfx1013(origin, F::Sop1, mov, Fields::Sop1 { sdst: Operand::ExecLo, src0: first })?;
        Ok(())
    }

    /// After the conversion's wait: nothing more for an image the bucket holds; one lane stores
    /// any other into its report slot.
    pub fn finish(&self, ctx: &mut Ctx<'_>, origin: &Instruction) -> Result<(), CompileError> {
        let done = if self.written { WRITE_LABEL + origin.pc + 3 } else { LABEL + origin.pc };
        let (first, second, hash) = (self.sgpr(KNOWN), self.sgpr(KNOWN + 1), self.sgpr(HASH));
        let branch_to_done = |ctx: &mut Ctx<'_>, opcode: u16| -> Result<(), CompileError> {
            ctx.lower_gfx1013(origin, F::Sopp, opcode, Fields::Sopp { simm16: 0 })?;
            ctx.out.last_mut().expect("just pushed").branch_target = Some(done);
            Ok(())
        };
        // What each of the bucket's hashes differs from the T#'s in: nothing, for a known image.
        if self.written {
            let simm16 = encode_gfx10(GFX10_VMCNT_MAX, GFX10_EXPCNT_MAX, 0);
            ctx.lower_gfx1013(origin, F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16 })?;
        }
        self.sop2(ctx, origin, SOP2_XOR_B32, first, first, hash)?;
        self.sop2(ctx, origin, SOP2_XOR_B32, second, second, hash)?;
        self.sop2(ctx, origin, SOP2_MIN_U32, first, first, second)?;
        ctx.lower_gfx1013(origin, F::Sopc, SOPC_CMP_EQ_U32, Fields::Sopc { src0: first, src1: Operand::InlineInt(0) })?;
        branch_to_done(ctx, SOPP_CBRANCH_SCC1)?;
        let cold = ctx.enter_region(flag::COLD);
        self.unknown(ctx, origin, done)?;
        ctx.leave_region(cold);
        // The ways out meet on a NOP: what follows belongs to the conversion.
        ctx.lower_gfx1013(origin, F::Sopp, SOPP_NOP, Fields::Sopp { simm16: 0 })?;
        ctx.out.last_mut().expect("just pushed").pc = done;
        Ok(())
    }
}

impl Ctx<'_> {
    /// Reports the original guest descriptor after an image store or atomic has completed.
    /// This is independent of descriptor conversion and the read-discovery known cache.
    pub(super) fn report_written_image(&mut self, origin: &Instruction, source: u8, r128: bool) -> Result<(), CompileError> {
        let Some(table) = self.image_reports.filter(|_| self.target.is_gfx11_plus()) else { return Ok(()) };
        self.restore_spills(origin)?;
        let s = self.transient_sgprs(origin, SGPRS + 1)?;
        let saved_scc = Operand::Sgpr(s + SGPRS);
        let mut report = Report::new(self, table, source, r128, s)?;
        report.written = true;
        let region = self.enter_region(flag::FOLD);
        let reported = self.report_written(origin, &report, saved_scc);
        self.leave_region(region);
        reported
    }

    fn report_written(&mut self, origin: &Instruction, report: &Report, saved_scc: Operand) -> Result<(), CompileError> {
        self.scalar_select(origin, saved_scc)?;
        report.begin(self, origin)?;
        // finish checks the known-writer bucket first (scalar L1 fast path), and only on a miss
        // drains vector memory/stores and checks EXEC before claiming or storing.
        report.finish(self, origin)?;
        self.lower_gfx1013(origin, F::Sopc, 0x07, Fields::Sopc { src0: saved_scc, src1: Operand::InlineInt(0) })
    }
}
