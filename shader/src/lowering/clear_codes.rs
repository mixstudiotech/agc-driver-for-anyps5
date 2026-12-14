//! The DCC clear codes a metadata fill stores (PLAN §13.3).
//!
//! The host renders with the title's DCC, so a title's fast clear, a fill of the metadata with
//! a clear code, is the clear itself. The PS5 and gfx11 agree on two codes only: 0x00 (every
//! bit zero) and 0xff (uncompressed). The prologue of a fill program
//! ([`crate::ir::BufferFill`]) replaces the record with the host's code where it is one of the
//! PS5's others, before the fill stores it.

use super::emit::Emit;
use super::Ctx;
use crate::ir::{BufferFill, Fields, Instruction, InstructionFamily as F, Operand};
use crate::CompileError;

const SOP2_CSELECT_B32: u16 = 0x0a;
const SOPC_CMP_EQ_U32: u16 = 0x06;

/// A PS5 clear code in every byte of a dword, and the host's.
///
/// By the value alone, whatever the buffer and the target's format (D122): the fill does not
/// know the format. 0x10 (the colour is in the first pixel of each block) is gfx11's 0x01.
/// 0x40 (colour 0, alpha 1) is taken for a format without alpha, where every bit is zero.
/// 0x80 (colour 1, alpha 0) and 0xc0 (all 1) are taken for a normalized format where every
/// bit is one, gfx11's 0x02. Wrong cases, not seen in Ghost of Yotei: 0x40 on a format with
/// alpha comes out with alpha 0, and 0x80/0xc0 on a float format need gfx11's 0x04 (FP16) or
/// 0x06 (FP32) and, for 0x80 with alpha, a clear to single.
const CODES: [(u32, u32); 4] = [
    (0x1010_1010, 0x0101_0101),
    (0x4040_4040, 0x0000_0000),
    (0x8080_8080, 0x0202_0202),
    (0xc0c0_c0c0, 0x0202_0202),
];

impl Ctx<'_> {
    /// The prologue of the fill `fill`, before the program's first instruction `origin`: its
    /// four record dwords become the host's clear code when the first is one of the PS5's.
    pub(super) fn translate_clear_codes(&mut self, origin: &Instruction, fill: BufferFill) -> Result<(), CompileError> {
        if !self.clear_codes || !matches!(self.target, crate::TargetIsa::Gfx11 | crate::TargetIsa::Gfx115) {
            return Ok(());
        }
        let mut emit = Emit::new(self, origin);
        for (guest, host) in CODES {
            let first = Fields::Sopc { src0: Operand::Sgpr(fill.value), src1: Operand::Literal(guest) };
            emit.op(F::Sopc, SOPC_CMP_EQ_U32, first)?;
            for dword in 0..4 {
                let record = Operand::Sgpr(fill.value + dword);
                emit.op(F::Sop2, SOP2_CSELECT_B32, Fields::Sop2 { sdst: record, src0: Operand::Literal(host), src1: record })?;
            }
        }
        Ok(())
    }
}
