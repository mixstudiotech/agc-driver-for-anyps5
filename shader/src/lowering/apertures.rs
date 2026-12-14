//! The PS5's flat address apertures.
//!
//! A flat access (the FLAT format without a segment) names memory by a 64-bit address, and its
//! high 16 bits can stand for the LDS or for the wave's private segment instead of global
//! memory: the apertures of SH_MEM_BASES, which the PS5 has at 0x8000 (shared) and 0x7000
//! (private). The title's compiler pushes onto a ray traversal stack that way, with the
//! aperture computed for each lane: the first sixteen entries of a lane go to the LDS, the rest
//! to its scratch (it pops with `ds_read` and with scratch loads).
//!
//! No host has these apertures, and a program cannot set them (the register is the kernel's).
//! An address the host does not recognise is a global one: the store lands near address zero,
//! the GPU faults, and what the program pops is not what it pushed.
//!
//! So the access is done three times, each under the lanes whose address names that memory:
//! through the LDS, through flat scratch, and as a global access.

use super::emit::Emit;
use super::{derive, unsupported, Ctx};
use crate::ir::opcodes::VopcInfo;
use crate::ir::{Ds, Fields, Flat, FlatSegment, Instruction, InstructionFamily as F, MemKind, Operand, VopExt};
use crate::CompileError;

/// The high 16 bits of a flat address that name the LDS on the PS5.
pub const SHARED_APERTURE: u32 = 0x8000;
/// The high 16 bits of a flat address that name the wave's private segment on the PS5.
pub const PRIVATE_APERTURE: u32 = 0x7000;

const SOP1_MOV_B32: u16 = 0x03;
const SOP1_MOV_B64: u16 = 0x04;
const VOP2_LSHRREV_B32: u16 = 0x16;
const VOPC_CMPX_EQ_U32: u16 = 0xd2;
const VOPC_CMPX_NE_U32: u16 = 0xd5;
const DS_WRITE_B32: u16 = 0x0d;

impl Ctx<'_> {
    /// A flat store of one dword at the address in two VGPRs, the only flat access the title's
    /// programs have (129 in 13 of 28,003 programs): a `ds_write_b32` for the lanes whose address
    /// is in the shared aperture, a scratch store for those in the private one, a global store
    /// for the others. The low half of the address is the LDS address and the offset in the
    /// lane's scratch. EXEC is saved and put back, and nothing else of the guest's changes: the
    /// compares write EXEC only.
    pub(super) fn flat_aperture_store(&mut self, inst: &Instruction, flat: Flat) -> Result<(), CompileError> {
        let plain = flat.kind == MemKind::Store
            && flat.data_dwords == 1
            && flat.uses_vaddr
            && flat.saddr.is_none_or(|base| base == Operand::Null)
            && flat.offset == 0
            && !flat.lds;
        if !plain {
            return Err(unsupported(
                inst,
                self.target,
                "only a flat store of one dword at a vector address is translated for the PS5's address apertures",
            ));
        }
        let saved = self.transient_sgprs(inst, 2)?;
        let high = self.regs.scratch_vgprs(1)?;
        let mut emit = Emit::new(self, inst);
        let mov = emit.mask_op(SOP1_MOV_B64, SOP1_MOV_B32);
        let lanes = |emit: &mut Emit<'_, '_>, compare: u16, aperture: u32| {
            let fields = Fields::Vopc {
                sdst: Operand::ExecLo,
                src0: Operand::Literal(aperture),
                vsrc1: Operand::Vgpr(high),
                ext: VopExt::None,
            };
            // A compare that writes EXEC: the opcode table has the flag that says so.
            let flags = VopcInfo::decode(compare).map_or(0, VopcInfo::flags);
            emit.ctx.lower(&derive(&emit.origin, F::Vopc, compare, flags, fields))
        };
        let all = |emit: &mut Emit<'_, '_>| emit.op(F::Sop1, mov, Fields::Sop1 { sdst: Operand::ExecLo, src0: Operand::Sgpr(saved) });

        emit.op(F::Sop1, mov, Fields::Sop1 { sdst: Operand::Sgpr(saved), src0: Operand::ExecLo })?;
        emit.vop2(VOP2_LSHRREV_B32, high, Operand::InlineInt(16), flat.vaddr + 1)?;

        lanes(&mut emit, VOPC_CMPX_EQ_U32, SHARED_APERTURE)?;
        let write = Ds {
            vdst: 0,
            addr: flat.vaddr,
            data0: flat.vdata,
            data1: 0,
            offset0: 0,
            offset1: 0,
            gds: false,
            dst_dwords: 0,
            data0_dwords: 1,
            data1_dwords: 0,
            uses_addr: true,
            writes_addr: false,
        };
        emit.op(F::Ds, DS_WRITE_B32, Fields::Ds(write))?;
        // The guest's waits know nothing of an LDS access here.
        emit.wait_for_lds()?;
        all(&mut emit)?;

        lanes(&mut emit, VOPC_CMPX_EQ_U32, PRIVATE_APERTURE)?;
        emit.op(F::Flat, inst.opcode, Fields::Flat(Flat { segment: FlatSegment::Scratch, saddr: Some(Operand::Null), ..flat }))?;
        all(&mut emit)?;

        lanes(&mut emit, VOPC_CMPX_NE_U32, SHARED_APERTURE)?;
        lanes(&mut emit, VOPC_CMPX_NE_U32, PRIVATE_APERTURE)?;
        emit.op(F::Flat, inst.opcode, Fields::Flat(Flat { segment: FlatSegment::Global, ..flat }))?;
        all(&mut emit)
    }
}
