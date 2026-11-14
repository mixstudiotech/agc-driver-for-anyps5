//! gfx11/gfx12 encode only the first few NSA addresses separately. The last encoded
//! address starts a consecutive tuple (Mesa ACO's MIMG operand grouping).

use super::Ctx;
use crate::ir::{Fields, Instruction, InstructionFamily as F, Operand, VopExt, memops, opcodes};
use crate::{CompileError, TargetIsa};

pub(super) fn pack(
    ctx: &mut Ctx<'_>,
    origin: &Instruction,
    image: &mut Instruction,
) -> Result<(), CompileError> {
    let Fields::Mimg(m) = &mut image.fields else {
        return Ok(());
    };
    if !ctx.target.is_gfx11_plus() || !m.nsa {
        return Ok(());
    }
    let slots =
        if ctx.target == TargetIsa::Gfx12 && memops::gfx12_vsample(image.opcode, m.uses_sampler) {
            4
        } else {
            5
        };
    let count = usize::from(m.addr_dwords);
    if count <= slots {
        return Ok(());
    }
    let tail = slots - 1;
    if (tail..count).all(|i| usize::from(m.addr[i]) == usize::from(m.addr[tail]) + i - tail) {
        return Ok(());
    }
    // An expansion may hold addresses in scratch VGPRs already (`sampling`): the tuple goes
    // above them, so that no move overwrites an address another one still reads.
    let scratch = ctx.regs.scratch_base();
    let held = m.addr[..count]
        .iter()
        .filter_map(|&r| u16::from(r).checked_sub(scratch))
        .map(|offset| offset + 1)
        .max()
        .unwrap_or(0) as u8;
    let base = ctx.regs.scratch_vgprs(held + (count - tail) as u8)? + held;
    for i in tail..count {
        let dst = base + (i - tail) as u8;
        ctx.lower_gfx1013(
            origin,
            F::Vop1,
            opcodes::VOP1_MOV_B32,
            Fields::Vop1 {
                vdst: Operand::Vgpr(dst),
                src0: Operand::Vgpr(m.addr[i]),
                ext: VopExt::None,
            },
        )?;
        m.addr[i] = dst;
    }
    Ok(())
}
