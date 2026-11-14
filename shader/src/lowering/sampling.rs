//! Sampling forms gfx11 and gfx12 dropped, built from the ones they kept.
//!
//! - `image_sample*_cd*` (user derivatives, LOD per quad): the `_d` form with every lane's
//!   derivatives replaced by those of its quad's first lane, so that a quad shares one LOD as
//!   the coarse form computes it. For the quad-uniform (coarse) derivatives these forms are
//!   given, both are the same operation.
//! - `image_gather4*_o` with an LOD, bias or clamp (nine forms, and the PS5 `_a` form of
//!   `image_gather4_c_o`): the offset-free form at coordinates moved by the offset, in texels of
//!   the mip level the gather reads: `s + dx / width`, `t + dy / height` (with unnormalized
//!   coordinates `s + dx`, `t + dy`). The level is the LOD the instruction implies
//!   (`image_get_lod` for the implicit and bias forms, the operand for the LOD forms, at least
//!   the clamp operand), rounded to the nearest level within the image's levels, as a
//!   point-filtered mip selection does; the width and height are the base level's halved that
//!   many times (`image_get_resinfo`). The gather itself keeps the instruction's LOD operands,
//!   so the hardware picks its level as before; only the offset's scale rests on the estimate,
//!   which agrees with the hardware wherever the image has one level, the LOD is an integer,
//!   or its fraction is not within rounding of one half.

use super::interp::quad_broadcast;
use super::waitcnt::{encode_gfx10, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX};
use super::{unsupported, Ctx, SOPC_CMP_LG_U32};
use crate::ir::memops::{self, img, ImageOp};
use crate::ir::{opcodes, Fields, Image, Instruction, InstructionFamily as F, Operand, Vop3, VopExt};
use crate::CompileError;

/// `image_sample*_cd*` and the `_d` form each becomes (gfx1013 opcodes).
const COARSE_TO_FINE: [(u16, u16); 16] = [
    (0x68, 0x22),
    (0x69, 0x23),
    (0x6a, 0x2a),
    (0x6b, 0x2b),
    (0x6c, 0x32),
    (0x6d, 0x33),
    (0x6e, 0x3a),
    (0x6f, 0x3b),
    (0xe8, 0xa2),
    (0xe9, 0xa3),
    (0xea, 0xaa),
    (0xeb, 0xab),
    (0xec, 0xb2),
    (0xed, 0xb3),
    (0xee, 0xba),
    (0xef, 0xbb),
];

/// Gathers with an offset the hosts lack and their offset-free forms (gfx1013 opcodes).
const GATHER_WITHOUT_OFFSET: [(u16, u16); 10] = [
    (0x51, 0x41),
    (0x54, 0x44),
    (0x55, 0x45),
    (0x56, 0x46),
    (0x58, 0x48),
    (0x59, 0x49),
    (0x5c, 0x4c),
    (0x5d, 0x4d),
    (0x5e, 0x4e),
    // image_gather4_c_o_a: image_gather4_c_a.
    (0xd8, 0xc8),
];

const IMAGE_GET_RESINFO: u16 = 0x0e;
const IMAGE_GET_LOD: u16 = 0x60;
const SOP2_BFE_U32: u16 = 0x27;
const SOPP_WAITCNT: u16 = 0x0c;
const VOP1_CVT_F32_U32: u16 = 0x06;
const VOP1_CVT_U32_F32: u16 = 0x07;
const VOP1_CVT_F32_I32: u16 = 0x05;
const VOP1_RCP_F32: u16 = 0x2a;
const VOP1_FLOOR_F32: u16 = 0x24;
const VOP2_ADD_F32: u16 = 0x03;
const VOP2_SUB_F32: u16 = 0x04;
const VOP2_MAX_F32: u16 = 0x10;
const VOP2_MIN_U32: u16 = 0x13;
const VOP2_LSHRREV_B32: u16 = 0x16;
const VOP2_MAX_U32: u16 = 0x14;
const VOP2_ADD_NC_U32: u16 = 0x25;
const VOP3_FMA_F32: u16 = 0x14b;
const VOP3_BFE_I32: u16 = 0x149;
/// S# word0 FORCE_UNNORMALIZED.
const SAMPLER_UNNORMALIZED: u32 = 15 | (1 << 16);

/// The `_d` form of a coarse-derivative sample the target lacks, its derivatives broadcast from
/// each quad's first lane; `None` for other instructions.
pub(super) fn per_quad_derivatives(
    ctx: &mut Ctx<'_>,
    inst: &Instruction,
    info: &ImageOp,
) -> Result<Option<Instruction>, CompileError> {
    let Some(&(_, fine)) = COARSE_TO_FINE.iter().find(|(coarse, _)| *coarse == inst.opcode) else {
        return Ok(None);
    };
    let Fields::Mimg(mut m) = inst.fields else {
        return Err(unsupported(inst, ctx.target, "malformed MIMG"));
    };
    let first = usize::from(info.flags & img::OFFSET != 0) + usize::from(info.flags & img::COMPARE != 0);
    let grads = memops::image_gradients(m.dim);
    let dwords = if info.flags & img::G16 != 0 || m.a16 {
        2 * grads.div_ceil(2)
    } else {
        2 * grads
    };
    spread_addresses(&mut m);
    let copies = ctx.regs.scratch_vgprs(dwords)?;
    for k in 0..usize::from(dwords) {
        let copy = copies + k as u8;
        let broadcast = quad_broadcast(inst, copy, Operand::Vgpr(m.addr[first + k]), 0);
        ctx.lower(&broadcast)?;
        m.addr[first + k] = copy;
    }
    Ok(Some(Instruction {
        opcode: fine,
        fields: Fields::Mimg(m),
        words: Vec::new(),
        ..inst.clone()
    }))
}

/// Every address dword of `m` by its own register (an NSA address).
fn spread_addresses(m: &mut Image) {
    if !m.nsa {
        for k in 1..usize::from(m.addr_dwords) {
            m.addr[k] = m.addr[0] + k as u8;
        }
        m.nsa = true;
    }
}

/// The offset-free form of a gather with an offset the target lacks, at coordinates the offset
/// moved (see the module documentation); `None` for other instructions.
pub(super) fn gather_without_offset(
    ctx: &mut Ctx<'_>,
    inst: &Instruction,
    info: &ImageOp,
) -> Result<Option<Instruction>, CompileError> {
    let Some(&(_, plain)) = GATHER_WITHOUT_OFFSET.iter().find(|(o, _)| *o == inst.opcode) else {
        return Ok(None);
    };
    let Fields::Mimg(mut m) = inst.fields else {
        return Err(unsupported(inst, ctx.target, "malformed MIMG"));
    };
    if m.a16 {
        return Err(unsupported(
            inst,
            ctx.target,
            "a gather with 16-bit addresses and an offset has no form on the target",
        ));
    }
    spread_addresses(&mut m);
    let flags = info.flags;
    let bias = usize::from(flags & img::BIAS != 0);
    let compare = usize::from(flags & img::COMPARE != 0);
    // The address after the offset: [bias] [compare] s t [slice] [lod | clamp].
    let coordinates = 1 + bias + compare;
    let lod_operand = coordinates + usize::from(memops::image_coordinates(m.dim));
    let (s, t) = (m.addr[coordinates], m.addr[coordinates + 1]);
    let offset = m.addr[0];
    let mut e = Gather::new(ctx, inst, m);
    // v: LOD (2), width, height, levels, level, then the moved s and t and two temporaries.
    let v = e.ctx.regs.scratch_vgprs(10)?;
    let (lod, dims, level, moved, tmp) = (v, v + 2, v + 5, v + 6, v + 8);
    if flags & img::LOD != 0 {
        e.vmov(lod, Operand::Vgpr(e.m.addr[lod_operand]))?;
    } else {
        e.query_lod(lod, coordinates)?;
        if flags & img::BIAS != 0 {
            // The bias applies to the LOD before its clamps.
            e.vop2(VOP2_ADD_F32, lod, Operand::Vgpr(e.m.addr[1]), lod + 1)?;
        }
    }
    if flags & img::CLAMP != 0 {
        e.vop2(VOP2_MAX_F32, lod, Operand::Vgpr(e.m.addr[lod_operand]), lod)?;
    }
    e.resinfo(dims)?;
    // The nearest level, within the image's.
    e.vop2(VOP2_ADD_F32, lod, Operand::InlineFloat(240), lod)?;
    e.vop1(VOP1_FLOOR_F32, lod, Operand::Vgpr(lod))?;
    e.vop1(VOP1_CVT_U32_F32, level, Operand::Vgpr(lod))?;
    e.vop2(VOP2_MAX_U32, dims + 2, Operand::InlineInt(1), dims + 2)?;
    e.vop2(VOP2_ADD_NC_U32, dims + 2, Operand::InlineInt(-1), dims + 2)?;
    e.vop2(VOP2_MIN_U32, level, Operand::Vgpr(dims + 2), level)?;
    // 1 / size at the level, or 1 for unnormalized coordinates: scale = n + (1 - n) / size.
    let unnormalized = e.sampler_flag(SAMPLER_UNNORMALIZED)?;
    e.vop1(VOP1_CVT_F32_U32, tmp, unnormalized)?;
    e.vop2(VOP2_SUB_F32, tmp + 1, Operand::InlineFloat(242), tmp)?;
    for (k, coordinate) in [s, t].into_iter().enumerate() {
        let size = dims + k as u8;
        let target = moved + k as u8;
        // max(1, size >> level)
        e.vop2(VOP2_LSHRREV_B32, size, Operand::Vgpr(level), size)?;
        e.vop2(VOP2_MAX_U32, size, Operand::InlineInt(1), size)?;
        e.vop1(VOP1_CVT_F32_U32, size, Operand::Vgpr(size))?;
        e.vop1(VOP1_RCP_F32, size, Operand::Vgpr(size))?;
        e.fma(size, Operand::Vgpr(tmp + 1), Operand::Vgpr(size), Operand::Vgpr(tmp))?;
        // The offset's 6-bit signed field (dx in bits 5:0, dy in 13:8).
        e.bfe_i32(target, Operand::Vgpr(offset), 8 * k as u32)?;
        e.vop1(VOP1_CVT_F32_I32, target, Operand::Vgpr(target))?;
        e.fma(target, Operand::Vgpr(target), Operand::Vgpr(size), Operand::Vgpr(coordinate))?;
    }
    let mut m = e.m;
    let dwords = usize::from(m.addr_dwords);
    m.addr.copy_within(1..dwords, 0);
    m.addr_dwords -= 1;
    m.addr[coordinates - 1] = moved;
    m.addr[coordinates] = moved + 1;
    Ok(Some(Instruction {
        opcode: plain,
        fields: Fields::Mimg(m),
        words: Vec::new(),
        ..inst.clone()
    }))
}

/// Emits the queries and arithmetic of one gather.
struct Gather<'c, 'r> {
    ctx: &'c mut Ctx<'r>,
    origin: Instruction,
    /// The guest gather, every address by its own register.
    m: Image,
}

impl<'c, 'r> Gather<'c, 'r> {
    fn new(ctx: &'c mut Ctx<'r>, origin: &Instruction, m: Image) -> Self {
        Self {
            ctx,
            origin: origin.clone(),
            m,
        }
    }

    fn op(&mut self, family: F, opcode: u16, fields: Fields) -> Result<(), CompileError> {
        self.ctx.lower_gfx1013(&self.origin, family, opcode, fields)
    }

    fn vop1(&mut self, opcode: u16, vdst: u8, src0: Operand) -> Result<(), CompileError> {
        let fields = Fields::Vop1 {
            vdst: Operand::Vgpr(vdst),
            src0,
            ext: VopExt::None,
        };
        self.op(F::Vop1, opcode, fields)
    }

    fn vmov(&mut self, vdst: u8, src0: Operand) -> Result<(), CompileError> {
        self.vop1(opcodes::VOP1_MOV_B32, vdst, src0)
    }

    fn vop2(&mut self, opcode: u16, vdst: u8, src0: Operand, vsrc1: u8) -> Result<(), CompileError> {
        let fields = Fields::Vop2 {
            vdst: Operand::Vgpr(vdst),
            src0,
            vsrc1: Operand::Vgpr(vsrc1),
            constant: None,
            ext: VopExt::None,
        };
        self.op(F::Vop2, opcode, fields)
    }

    /// `vdst = a * b + c`.
    fn fma(&mut self, vdst: u8, a: Operand, b: Operand, c: Operand) -> Result<(), CompileError> {
        let v = Vop3::new(Operand::Vgpr(vdst), [a, b, c]);
        self.op(F::Vop3, VOP3_FMA_F32, Fields::Vop3(v))
    }

    /// `vdst` = the sign-extended 6 bits of `src` from `offset`.
    fn bfe_i32(&mut self, vdst: u8, src: Operand, offset: u32) -> Result<(), CompileError> {
        let v = Vop3::new(
            Operand::Vgpr(vdst),
            [src, Operand::constant(offset), Operand::constant(6)],
        );
        self.op(F::Vop3, VOP3_BFE_I32, Fields::Vop3(v))
    }

    fn wait_for_images(&mut self) -> Result<(), CompileError> {
        let simm16 = encode_gfx10(0, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX);
        self.op(F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16 })
    }

    /// An image query on the gather's T# (and S#), `dmask` components into `vdata`.
    fn query(
        &mut self,
        opcode: u16,
        vdata: u8,
        dmask: u8,
        addresses: &[u8],
    ) -> Result<(), CompileError> {
        let info = memops::image(opcode)
            .ok_or_else(|| unsupported(&self.origin, self.ctx.target, "unknown MIMG opcode"))?;
        let mut q = self.m;
        q.vdata = vdata;
        q.dmask = dmask;
        q.addr = [0; crate::ir::MAX_NSA_ADDRESSES];
        q.addr[..addresses.len()].copy_from_slice(addresses);
        q.addr_dwords = addresses.len() as u8;
        q.nsa = addresses.len() > 1;
        q.nsa_words = 0;
        q.uses_sampler = info.uses_sampler();
        q.kind = info.kind();
        q.data_dwords = dmask.count_ones() as u8;
        q.d16 = false;
        q.tfe = false;
        q.lwe = false;
        q.glc = false;
        q.slc = false;
        q.dlc = false;
        self.op(F::Mimg, opcode, Fields::Mimg(q))?;
        self.wait_for_images()
    }

    /// The LOD the gather's coordinates (from address `coordinates`) imply, clamped into `lod`
    /// and unclamped into `lod + 1`.
    fn query_lod(&mut self, lod: u8, coordinates: usize) -> Result<(), CompileError> {
        let count = usize::from(memops::image_coordinates(self.m.dim));
        let addresses: Vec<u8> = self.m.addr[coordinates..coordinates + count].to_vec();
        self.query(IMAGE_GET_LOD, lod, 0x3, &addresses)
    }

    /// The base level's width and height into `dims` and `dims + 1`, its levels into `dims + 2`.
    fn resinfo(&mut self, dims: u8) -> Result<(), CompileError> {
        self.vmov(dims, Operand::InlineInt(0))?;
        self.query(IMAGE_GET_RESINFO, dims, 0b1011, &[dims])
    }

    /// A bit of the sampler's word 0 (`s_bfe_u32` control `field`) as 0 or 1 in a transient
    /// SGPR. SCC is kept.
    fn sampler_flag(&mut self, field: u32) -> Result<Operand, CompileError> {
        let s = self.ctx.transient_sgprs(&self.origin, 2)?;
        self.ctx.scalar_select(&self.origin, Operand::Sgpr(s + 1))?;
        let fields = Fields::Sop2 {
            sdst: Operand::Sgpr(s),
            src0: Operand::Sgpr(self.m.ssamp),
            src1: Operand::Literal(field),
        };
        self.op(F::Sop2, SOP2_BFE_U32, fields)?;
        let restore = Fields::Sopc {
            src0: Operand::Sgpr(s + 1),
            src1: Operand::InlineInt(0),
        };
        self.op(F::Sopc, SOPC_CMP_LG_U32, restore)?;
        Ok(Operand::Sgpr(s))
    }
}
