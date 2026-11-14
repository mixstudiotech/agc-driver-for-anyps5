//! The pixels a metadata fill clears ([`crate::clear_table`], PLAN §13.3 phase one).
//!
//! The prologue of a fill program ([`crate::ir::BufferFill`]) the runtime identified as the
//! SDK toolkit's: before the fill itself the wave looks the V#'s base address up in the
//! runtime's clear table, with one hash, two scalar loads past the scalar cache (the runtime
//! may have entered the target since the wave's batch began) and two compares. A buffer that
//! is no render target's metadata costs nothing more. On a hit every thread fills the pixels
//! of its record with the pattern the clear code stands for, sixty-four bytes an iteration,
//! and stops at the pixels' end.

use super::emit::Emit;
use super::waitcnt::{encode_gfx10, GFX10_EXPCNT_MAX, GFX10_VMCNT_MAX};
use super::{Ctx, LOCAL_LABEL_BASE};
use crate::clear_table as table;
use crate::ir::{
    memops, opcodes::SOPP_WAITCNT, BufferFill, Fields, Flat, FlatSegment, Instruction,
    InstructionFamily as F, Operand, Smem, Vop3,
};
use crate::CompileError;

const SOP1_MOV_B32: u16 = 0x03;
const SOP2_ADD_U32: u16 = 0x00;
const SOP2_AND_B32: u16 = 0x0e;
const SOP2_AND_B64: u16 = 0x0f;
const SOP2_OR_B32: u16 = 0x10;
const SOP2_LSHL_B32: u16 = 0x1e;
const SOP2_LSHR_B32: u16 = 0x20;
const SOP2_MUL_I32: u16 = 0x26;
const SOPC_CMP_LT_U32: u16 = 0x0a;
const SOPC_BITCMP1_B32: u16 = 0x0d;
const SOPC_CMP_EQ_U64: u16 = 0x12;
const SOPP_CBRANCH_SCC0: u16 = 0x04;
const SOPP_CBRANCH_SCC1: u16 = 0x05;
const SMEM_LOAD_DWORDX2: u16 = 0x01;
const VOP2_ADD_NC_U32: u16 = 0x25;
const VOPC_CMP_GT_U32: u16 = 0xc4;
const VOP3_MUL_LO_U32: u16 = 0x169;
const VOP3_LSHL_ADD_U32: u16 = 0x346;
/// log2 of the threads of a fill's group along x ([`BufferFill::group`]).
const GROUP_SHIFT: i8 = 6;
const GLOBAL_STORE_DWORDX4: u16 = 0x1e;

// The expansion's SGPRs, from an even base. SAVED holds EXEC, VCC and SCC ([`Emit::save`]).
const SAVED: u8 = 0;
const TABLE: u8 = 6;
const KEY: u8 = 8;
/// The first way's key, then the pixels' address.
const DATA: u8 = 10;
/// The second way's key, then the pixels' bytes and a thread's span.
const EXTENT: u8 = 12;
/// The value's zero bits and the valid patterns.
const CODES: u8 = 14;
const PATTERN: u8 = 16;
const OFFSET: u8 = 20;
const SCRATCH: u8 = 21;
const FILLED: u8 = 22;
pub(super) const SGPRS: u8 = 24;

// The scratch VGPRs: a thread's first pixel byte, the byte it fills next, and the pattern.
const V_START: u8 = 0;
const V_NEXT: u8 = 1;
const V_PATTERN: u8 = 2;
const VGPRS: u8 = 6;

/// The expansion's labels, apart from those of the other expansions of an instruction
/// ([`LOCAL_LABEL_BASE`] and the reports' `0xf800_0000`). Guest pcs are multiples of four.
const LABEL: u32 = LOCAL_LABEL_BASE + 0x0400_0000;
const HIT: u32 = 0;
const LOOP: u32 = 1;
const DONE: u32 = 2;

impl Ctx<'_> {
    /// The prologue of the fill `fill`, once the registers are where the guest expects them
    /// (`origin` is the program's first instruction): the pixels of the render target the
    /// buffer is the metadata of, if the clear table has it. Without a table, or SGPRs to
    /// spare, the program only fills.
    pub(super) fn clear_filled_target(&mut self, origin: &Instruction, fill: BufferFill) -> Result<(), CompileError> {
        let Some(address) = self.clear_table.filter(|_| self.target.is_gfx11_plus()) else { return Ok(()) };
        let Some(s) = self.regs.scratch_sgprs(SGPRS) else { return Ok(()) };
        let v = self.regs.scratch_vgprs(VGPRS)?;
        let (sgpr, vgpr) = (|offset: u8| Operand::Sgpr(s + offset), |offset: u8| v + offset);
        let literal = Operand::Literal;
        let label = |which: u32| LABEL + origin.pc + which;
        let (buffer, value) = (|k: u8| Operand::Sgpr(fill.buffer + k), Operand::Sgpr(fill.value));
        let wave64 = self.wave64;
        let mut emit = Emit::new(self, origin);
        let sop2 = |emit: &mut Emit<'_, '_>, opcode, sdst, src0, src1| emit.op(F::Sop2, opcode, Fields::Sop2 { sdst, src0, src1 });
        let load = |emit: &mut Emit<'_, '_>, sdata, offset: u32| {
            let fields = Fields::Smem(Smem { sdata, sbase: s + TABLE, offset: offset as i32, soffset: Operand::Sgpr(s + OFFSET), glc: true, dlc: false, dwords: 2, buffer: false });
            emit.op(F::Smem, SMEM_LOAD_DWORDX2, fields)
        };
        let wait_for_loads = |emit: &mut Emit<'_, '_>| {
            let simm16 = encode_gfx10(GFX10_VMCNT_MAX, GFX10_EXPCNT_MAX, 0);
            emit.op(F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16 })
        };

        emit.save(s + SAVED)?;
        for (half, word) in [(0, address as u32), (1, (address >> 32) as u32)] {
            emit.op(F::Sop1, SOP1_MOV_B32, Fields::Sop1 { sdst: sgpr(TABLE + half), src0: literal(word) })?;
        }
        // The V#'s base address, and its bucket ([`table::bucket_offset`]).
        emit.op(F::Sop1, SOP1_MOV_B32, Fields::Sop1 { sdst: sgpr(KEY), src0: buffer(0) })?;
        sop2(&mut emit, SOP2_AND_B32, sgpr(KEY + 1), buffer(1), literal(table::KEY_HIGH_MASK))?;
        sop2(&mut emit, SOP2_LSHR_B32, sgpr(OFFSET), sgpr(KEY), Operand::InlineInt(table::KEY_SHIFT as i8))?;
        sop2(&mut emit, SOP2_LSHL_B32, sgpr(SCRATCH), sgpr(KEY + 1), Operand::InlineInt((32 - table::KEY_SHIFT) as i8))?;
        sop2(&mut emit, SOP2_OR_B32, sgpr(OFFSET), sgpr(OFFSET), sgpr(SCRATCH))?;
        sop2(&mut emit, SOP2_MUL_I32, sgpr(OFFSET), sgpr(OFFSET), literal(crate::image_reports::SPREAD))?;
        sop2(&mut emit, SOP2_LSHR_B32, sgpr(OFFSET), sgpr(OFFSET), Operand::InlineInt((32 - table::BUCKET_BITS) as i8))?;
        sop2(&mut emit, SOP2_MUL_I32, sgpr(OFFSET), sgpr(OFFSET), literal(table::BUCKET_BYTES))?;
        load(&mut emit, sgpr(DATA), table::KEY_OFFSET)?;
        load(&mut emit, sgpr(EXTENT), table::ENTRY_BYTES + table::KEY_OFFSET)?;
        wait_for_loads(&mut emit)?;
        // Every wave runs up to here; the rest only the waves of a metadata fill. The
        // lowerer's wait state stays that of the common path.
        let waits = emit.ctx.waits.clone();
        emit.op(F::Sopc, SOPC_CMP_EQ_U64, Fields::Sopc { src0: sgpr(DATA), src1: sgpr(KEY) })?;
        emit.branch(SOPP_CBRANCH_SCC1, label(HIT))?;
        emit.op(F::Sopc, SOPC_CMP_EQ_U64, Fields::Sopc { src0: sgpr(EXTENT), src1: sgpr(KEY) })?;
        emit.branch(SOPP_CBRANCH_SCC0, label(DONE))?;
        sop2(&mut emit, SOP2_ADD_U32, sgpr(OFFSET), sgpr(OFFSET), literal(table::ENTRY_BYTES))?;
        emit.label(label(HIT))?;
        load(&mut emit, sgpr(DATA), table::DATA_OFFSET)?;
        load(&mut emit, sgpr(EXTENT), table::DATA_BYTES_OFFSET)?;
        load(&mut emit, sgpr(CODES), table::LOW_MASK_OFFSET)?;
        wait_for_loads(&mut emit)?;
        // The stored value is a clear code the entry has the pixels of.
        sop2(&mut emit, SOP2_AND_B32, sgpr(SCRATCH), value, sgpr(CODES))?;
        emit.branch(SOPP_CBRANCH_SCC1, label(DONE))?;
        sop2(&mut emit, SOP2_LSHR_B32, sgpr(SCRATCH), value, Operand::InlineInt(table::PATTERN_SHIFT as i8))?;
        sop2(&mut emit, SOP2_AND_B32, sgpr(SCRATCH), sgpr(SCRATCH), Operand::InlineInt((table::PATTERNS - 1) as i8))?;
        emit.op(F::Sopc, SOPC_BITCMP1_B32, Fields::Sopc { src0: sgpr(CODES + 1), src1: sgpr(SCRATCH) })?;
        emit.branch(SOPP_CBRANCH_SCC0, label(DONE))?;
        sop2(&mut emit, SOP2_LSHL_B32, sgpr(SCRATCH), sgpr(SCRATCH), Operand::InlineInt(table::PATTERN_BYTES.trailing_zeros() as i8))?;
        sop2(&mut emit, SOP2_ADD_U32, sgpr(OFFSET), sgpr(OFFSET), sgpr(SCRATCH))?;
        load(&mut emit, sgpr(PATTERN), table::PATTERNS_OFFSET)?;
        load(&mut emit, sgpr(PATTERN + 2), table::PATTERNS_OFFSET + 8)?;
        wait_for_loads(&mut emit)?;
        for k in 0..4 {
            emit.vmov(vgpr(V_PATTERN + k), sgpr(PATTERN + k))?;
        }
        // The thread of record `(group << 6) + v0` fills from byte `record * span`.
        let record = Vop3::new(Operand::Vgpr(vgpr(V_NEXT)), [Operand::Sgpr(fill.group), Operand::InlineInt(GROUP_SHIFT), Operand::Vgpr(0)]);
        emit.op(F::Vop3, VOP3_LSHL_ADD_U32, Fields::Vop3(record))?;
        let start = Vop3::new(Operand::Vgpr(vgpr(V_START)), [Operand::Vgpr(vgpr(V_NEXT)), sgpr(EXTENT + 1), Operand::Raw(0)]);
        emit.op(F::Vop3, VOP3_MUL_LO_U32, Fields::Vop3(start))?;
        emit.op(F::Sop1, SOP1_MOV_B32, Fields::Sop1 { sdst: sgpr(FILLED), src0: Operand::InlineInt(0) })?;
        emit.label(label(LOOP))?;
        emit.vop2(VOP2_ADD_NC_U32, vgpr(V_NEXT), sgpr(FILLED), vgpr(V_START))?;
        // Only the threads still inside the pixels store. Later bytes lie further out, so a
        // wave with none left is done.
        emit.compare(VOPC_CMP_GT_U32, sgpr(EXTENT), vgpr(V_NEXT))?;
        let and = if wave64 { SOP2_AND_B64 } else { SOP2_AND_B32 };
        sop2(&mut emit, and, Operand::ExecLo, Operand::VccLo, sgpr(SAVED))?;
        emit.branch(SOPP_CBRANCH_SCC0, label(DONE))?;
        let info = memops::flat(GLOBAL_STORE_DWORDX4).expect("the fill's global store");
        for chunk in 0..table::STEP_BYTES / table::PATTERN_BYTES {
            let store = Fields::Flat(Flat {
                segment: FlatSegment::Global,
                vdst: 0,
                vdata: vgpr(V_PATTERN),
                vaddr: vgpr(V_NEXT),
                saddr: Some(sgpr(DATA)),
                uses_vaddr: true,
                offset: (chunk * table::PATTERN_BYTES) as i32,
                glc: false,
                dlc: false,
                slc: false,
                lds: false,
                kind: info.kind,
                data_dwords: info.dwords,
            });
            emit.op(F::Flat, GLOBAL_STORE_DWORDX4, store)?;
        }
        sop2(&mut emit, SOP2_ADD_U32, sgpr(FILLED), sgpr(FILLED), literal(table::STEP_BYTES))?;
        emit.op(F::Sopc, SOPC_CMP_LT_U32, Fields::Sopc { src0: sgpr(FILLED), src1: sgpr(EXTENT + 1) })?;
        emit.branch(SOPP_CBRANCH_SCC1, label(LOOP))?;
        // Every way out meets here; the restore gives the threads the loop masked off back.
        emit.label(label(DONE))?;
        emit.ctx.waits = waits;
        emit.restore(s + SAVED)
    }
}
