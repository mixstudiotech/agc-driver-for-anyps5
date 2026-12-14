//! The probes of the shader debugger in a translation ([`crate::debug_probe`]): what a wave keeps
//! from its start, the check before each guest instruction, and the stop routine.

use super::emit::Emit;
use super::waitcnt::{encode_gfx10, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX, GFX10_VMCNT_MAX};
use super::{derive, unsupported, Ctx};
use crate::cfg::computed::{SOP1_SETPC_B64, SOPK_CALL_B64};
use crate::debug_probe::{header, DebugProbe, HEADER_DWORDS, LANE_BYTES, LDS_BYTES, LDS_OFFSET, MAGIC, OTHERS, RECORDED, RECORDS_OFFSET, RECORD_BYTES, STAGING_OFFSET, UNKNOWN, USER_HASH_PRIME, VGPR_OFFSET};
use crate::descriptors::convert_vsharp;
use crate::ir::opcodes::{self, flag, SOPP_WAITCNT};
use crate::ir::{memops, opcodes::Xlat, Buffer, Ds, Fields, Instruction, InstructionFamily as F, Operand, Vop3, VopExt};
use crate::regalloc::RegisterAllocator;
use crate::{CompileError, ShaderStage, TargetIsa};

/// The block waves that stop call.
pub const STOP_LABEL: u32 = 0xffff_ffe8;

const SOP1_MOV_B32: u16 = 0x03;
const SOP1_MOV_B64: u16 = 0x04;
const SOP2_ADD_U32: u16 = 0x00;
const SOP2_SUB_U32: u16 = 0x01;
const SOP2_ADDC_U32: u16 = 0x04;
const SOP2_MIN_U32: u16 = 0x07;
const SOP2_CSELECT_B32: u16 = 0x0a;
const SOP2_CSELECT_B64: u16 = 0x0b;
const SOP2_AND_B32: u16 = 0x0e;
const SOP2_OR_B32: u16 = 0x10;
const SOP2_XOR_B32: u16 = 0x12;
const SOP2_LSHL_B32: u16 = 0x1e;
const SOP2_MUL_I32: u16 = 0x26;
const SOP2_BFE_U32: u16 = 0x27;
const SOPC_CMP_EQ_U32: u16 = 0x06;
const SOPC_CMP_LG_U32: u16 = 0x07;
const SOPC_CMP_LT_U32: u16 = 0x0a;
const SOPC_BITCMP0_B32: u16 = 0x0c;
const SOPK_GETREG_B32: u16 = 0x12;
const SOPK_WAITCNT_VSCNT: u16 = 0x17;
const SOPP_CBRANCH_SCC0: u16 = 0x04;
const VOP1_MOV_B32: u16 = 0x01;
const VOP1_READFIRSTLANE_B32: u16 = 0x02;
const VOP2_LSHLREV_B32: u16 = 0x1a;
const VOP3_MBCNT_LO: u16 = 0x365;
const VOP3_MBCNT_HI: u16 = 0x366;
const DS_READ_B32: u16 = 0x36;
const VOP3_WRITELANE_B32: u16 = 0x361;
const BUFFER_LOAD_DWORD: u16 = 0x0c;
const BUFFER_STORE_DWORD: u16 = 0x1c;
const BUFFER_ATOMIC_ADD: u16 = 0x32;
const HWREG_MODE: u16 = 1;
const HWREG_STATUS: u16 = 2;
const HWREG_HW_ID1: u16 = 23;
/// A gfx10 V# word 3 for dwords: DST_SEL XYZW, FORMAT 32_FLOAT, RESOURCE_LEVEL, OOB_SELECT 3
/// (no check without swizzling). With [`ADD_TID`] lane n reaches `n × stride` further.
const WORD3: u32 = 0xfac | 22 << 12 | 1 << 24 | 3 << 28;
const ADD_TID: u32 = 1 << 23;
/// The input VGPRs whose first active lane a pixel wave's identity hashes, at most.
const HASHED_INPUTS: u16 = 32;

// The SGPRs a wave keeps for the whole program: its identity, then its count.
const IDENTITY: u8 = header::IDENTITY_DWORDS as u8;
const STATE_SGPRS: u8 = IDENTITY + 1;
const COUNT: u8 = IDENTITY;
// The transient SGPRs, from a multiple of four: the check's, then the stop routine's own.
const SAVED_SCC: u8 = 0;
const DIFFERENCE: u8 = 1;
const PC: u8 = 2;
/// The return address of the call to the stop routine (a pair).
const RETURN: u8 = 4;
const STOP: u8 = 8;
const TRANSIENT_SGPRS: u8 = 20;
// The stop routine's, from STOP: the V# in use; the guest's EXEC (two in wave64); HW_ID1; the
// wave's staging place; a value on its way and the record's number; EXEC for the record's
// stores, every lane or none when the record is past the capacity.
const RSRC: u8 = 0;
const EXEC: u8 = 4;
const HW_ID: u8 = 6;
const STAGING: u8 = 7;
const VALUE: u8 = 8;
const ENABLED: u8 = 10;

/// The probes of a translation, and how much of the guest's register file they record.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProbePlan {
    pub probe: DebugProbe,
    pub stage: ShaderStage,
    /// The SGPRs below the translation's own: the guest's and what the hardware loads.
    pub sgprs: u8,
    pub vgprs: u16,
    /// The SGPRs the wave starts with its user data in, which its identity hashes.
    pub user_sgprs: u8,
    /// The LDS the stop routine records: a compute workgroup's.
    pub lds_bytes: u32,
    /// The SGPRs a wave keeps its identity and count in; none where the program leaves no room.
    pub state: Option<u8>,
}

impl ProbePlan {
    /// The probes `probe` asks for in a compute or pixel program for gfx10.3 or gfx11, where the
    /// V# is in a known form. The identity and count get SGPRs when the translation's own
    /// reservations, `needed`, keep their room; following a wave requires them.
    pub fn new(probe: DebugProbe, stage: ShaderStage, target: TargetIsa, regs: &mut RegisterAllocator, needed: u16, user_sgprs: u8, lds_bytes: u32) -> Result<Self, CompileError> {
        if !matches!(stage, ShaderStage::Compute | ShaderStage::Fragment) {
            return Err(CompileError::InvalidOptions("breakpoints stop compute and pixel waves only"));
        }
        if !matches!(target, TargetIsa::Gfx103 | TargetIsa::Gfx11 | TargetIsa::Gfx115) {
            return Err(CompileError::InvalidOptions("breakpoints are built for gfx10.3 and gfx11"));
        }
        let (sgprs, vgprs) = (regs.translation_sgprs().start.min(crate::ir::SGPR_LIMIT) as u8, regs.scratch_base());
        let room = regs.free_sgprs() >= needed + u16::from(STATE_SGPRS) + 3;
        let state = if room { regs.reserve_sgprs(STATE_SGPRS) } else { None };
        if state.is_none() && probe.follows() {
            return Err(CompileError::InvalidOptions("the program leaves no SGPRs to follow a wave in"));
        }
        let lds_bytes = if stage == ShaderStage::Compute { lds_bytes.min(LDS_BYTES as u32) } else { 0 };
        Ok(Self { probe, stage, sgprs, vgprs, user_sgprs, lds_bytes, state })
    }
}

impl Ctx<'_> {
    /// The transient SGPRs of the check and the stop routine: the same in each.
    fn probe_sgprs(&mut self, origin: &Instruction) -> Result<u8, CompileError> {
        match self.regs.scratch_sgprs(TRANSIENT_SGPRS) {
            Some(base) => Ok(base),
            None => self
                .regs
                .top_sgprs(TRANSIENT_SGPRS + 2)
                .map(|base| (base + 3) & !3)
                .ok_or_else(|| unsupported(origin, self.target, "a breakpoint needs 20 SGPRs above the program's")),
        }
    }

    /// As the wave starts, before the translation's prologue: its identity and its count, 0 for
    /// the followed wave and every wave when none is followed, [`OTHERS`] for the rest. A
    /// compute wave is its workgroup's X, Y and Z and lane 0's thread IDs; a pixel wave the hash
    /// of its first active lane's inputs, its `prim_mask` and its EXEC. The last is the hash of
    /// the user SGPRs: which dispatch or draw.
    pub(super) fn debug_entry(&mut self, origin: &Instruction, plan: ProbePlan) -> Result<(), CompileError> {
        let Some(state) = plan.state else { return Ok(()) };
        let transient = self.probe_sgprs(origin)?;
        let ids = self.regs.entry_workgroup_id_sgprs();
        let components = self.regs.thread_id_components();
        let inputs = self.regs.vgpr_floor().min(HASHED_INPUTS);
        let (gfx103, wave64) = (self.target == TargetIsa::Gfx103, self.wave64);
        let mut e = Emit::new(self, origin);
        let s = |k: u8| Operand::Sgpr(state + k);
        let t = Operand::Sgpr(transient);
        let first_lane = |e: &mut Emit<'_, '_>, sdst: Operand, v: u8| e.op(F::Vop1, VOP1_READFIRSTLANE_B32, Fields::Vop1 { vdst: sdst, src0: Operand::Vgpr(v), ext: VopExt::None });
        match plan.stage {
            ShaderStage::Compute => {
                for (k, id) in ids.into_iter().enumerate() {
                    mov(&mut e, s(k as u8), id.map_or(Operand::InlineInt(0), Operand::Sgpr))?;
                }
                // gfx11 loads the thread IDs packed in v0; gfx10.3 one in each of v0-v2.
                first_lane(&mut e, s(3), 0)?;
                if gfx103 {
                    for (v, shift) in [(1u8, 10i8), (2, 20)].into_iter().filter(|&(v, _)| components > v) {
                        first_lane(&mut e, t, v)?;
                        sop2(&mut e, SOP2_LSHL_B32, t, t, Operand::InlineInt(shift))?;
                        sop2(&mut e, SOP2_OR_B32, s(3), s(3), t)?;
                    }
                }
            }
            _ => {
                mov(&mut e, s(0), Operand::InlineInt(0))?;
                for v in 0..inputs {
                    first_lane(&mut e, t, v as u8)?;
                    sop2(&mut e, SOP2_MUL_I32, s(0), s(0), Operand::Literal(USER_HASH_PRIME))?;
                    sop2(&mut e, SOP2_XOR_B32, s(0), s(0), t)?;
                }
                mov(&mut e, s(1), Operand::Sgpr(plan.user_sgprs))?;
                mov(&mut e, s(2), Operand::ExecLo)?;
                mov(&mut e, s(3), if wave64 { Operand::ExecHi } else { Operand::InlineInt(0) })?;
            }
        }
        // Which dispatch or draw: the user SGPRs' hash (`crate::debug_probe::user_hash`).
        mov(&mut e, s(4), Operand::InlineInt(0))?;
        for k in 0..plan.user_sgprs {
            sop2(&mut e, SOP2_MUL_I32, s(4), s(4), Operand::Literal(USER_HASH_PRIME))?;
            sop2(&mut e, SOP2_XOR_B32, s(4), s(4), Operand::Sgpr(k))?;
        }
        mov(&mut e, s(COUNT), Operand::InlineInt(0))?;
        if let Some(followed) = plan.probe.follow {
            for (k, value) in followed.into_iter().enumerate() {
                e.op(F::Sopc, SOPC_CMP_EQ_U32, Fields::Sopc { src0: s(k as u8), src1: Operand::Literal(value) })?;
                sop2(&mut e, SOP2_CSELECT_B32, s(COUNT), s(COUNT), Operand::Literal(OTHERS))?;
            }
        }
        Ok(())
    }

    /// Before the guest instruction `origin`: the wave calls the stop routine where it stops
    /// there, and counts the instruction. SCC stays the guest's.
    pub(super) fn debug_boundary(&mut self, origin: &Instruction, plan: ProbePlan) -> Result<(), CompileError> {
        let address = self.layout.guest_address(origin.pc);
        let breakpoint = plan.probe.breaks_at(address);
        if plan.state.is_none() && !breakpoint {
            return Ok(());
        }
        let t = self.probe_sgprs(origin)?;
        let s = |k: u8| Operand::Sgpr(t + k);
        let mut e = Emit::new(self, origin);
        sop2(&mut e, SOP2_CSELECT_B32, s(SAVED_SCC), Operand::InlineInt(1), Operand::InlineInt(0))?;
        let Some(state) = plan.state else {
            // No count to compare: every wave stops whenever it comes to the breakpoint.
            stop(&mut e, t, address)?;
            return e.op(F::Sopc, SOPC_CMP_LG_U32, Fields::Sopc { src0: s(SAVED_SCC), src1: Operand::InlineInt(0) });
        };
        let count = Operand::Sgpr(state + COUNT);
        let [low, high] = plan.probe.breaks;
        if breakpoint {
            // A wave stops at a breakpoint once in a run, when its count is in the range.
            let skip = e.ctx.fresh_label();
            e.op(F::Sopc, SOPC_BITCMP0_B32, Fields::Sopc { src0: count, src1: Operand::InlineInt(RECORDED.trailing_zeros() as i8) })?;
            branch(&mut e, SOPP_CBRANCH_SCC0, skip)?;
            sop2(&mut e, SOP2_SUB_U32, s(DIFFERENCE), count, Operand::Literal(low))?;
            e.op(F::Sopc, SOPC_CMP_LT_U32, Fields::Sopc { src0: s(DIFFERENCE), src1: Operand::Literal(high - low) })?;
            branch(&mut e, SOPP_CBRANCH_SCC0, skip)?;
            stop(&mut e, t, address)?;
            labelled(&mut e, skip);
        }
        if let Some(at) = plan.probe.step_at {
            let skip = e.ctx.fresh_label();
            e.op(F::Sopc, SOPC_CMP_EQ_U32, Fields::Sopc { src0: count, src1: Operand::Literal(at) })?;
            branch(&mut e, SOPP_CBRANCH_SCC0, skip)?;
            stop(&mut e, t, address)?;
            labelled(&mut e, skip);
        }
        sop2(&mut e, SOP2_ADD_U32, count, count, Operand::InlineInt(1))?;
        e.op(F::Sopc, SOPC_CMP_LG_U32, Fields::Sopc { src0: s(SAVED_SCC), src1: Operand::InlineInt(0) })
    }

    /// The stop routine: records the wave as it is before the instruction whose address the
    /// check left in the PC SGPRs (its SCC in SAVED_SCC), marks the count recorded, puts back
    /// v0 and EXEC and returns. The wave goes on: a pixel wave still exports, and the frame's
    /// later work sees what it wrote.
    pub(super) fn debug_stop(&mut self, origin: &Instruction, plan: ProbePlan) -> Result<(), CompileError> {
        let t = self.probe_sgprs(origin)?;
        let base = t + STOP;
        let target = self.target;
        let wave64 = self.wave64;
        let lanes: u8 = if wave64 { 64 } else { 32 };
        let descriptor = |address: u64, stride: u32, tid: bool| {
            let words = [address as u32, (address >> 32) as u32 & 0xffff | stride << 16, u32::MAX, WORD3 | if tid { ADD_TID } else { 0 }];
            if target.is_gfx11() { convert_vsharp(words) } else { words }
        };
        let staging = descriptor(plan.probe.buffer + STAGING_OFFSET, 4, true);
        let counter = descriptor(plan.probe.buffer, 0, false);
        let record = descriptor(plan.probe.buffer + RECORDS_OFFSET, 4, true);
        let capacity = plan.probe.capacity.max(1);
        let probe = Probe { base, wave64 };
        let mut e = Emit::new(self, origin);
        let s = |k: u8| Operand::Sgpr(base + k);
        let wait_vm = Fields::Sopp { simm16: encode_gfx10(0, GFX10_EXPCNT_MAX, GFX10_LGKMCNT_MAX) };

        // The guest's EXEC, and every memory operation of the wave done.
        probe.exec_mov(&mut e, s(EXEC), Operand::ExecLo)?;
        e.op(F::Sopp, SOPP_WAITCNT, Fields::Sopp { simm16: encode_gfx10(0, 0, 0) })?;
        // v0 to the staging place of the wave's hardware slot.
        getreg(&mut e, s(HW_ID), HWREG_HW_ID1)?;
        sop2(&mut e, SOP2_AND_B32, s(STAGING), s(HW_ID), Operand::Literal(0x1f))?;
        for (field, shift) in [(8 | 6 << 16, 5), (16 | 5 << 16, 11)] {
            sop2(&mut e, SOP2_BFE_U32, s(VALUE), s(HW_ID), Operand::Literal(field))?;
            sop2(&mut e, SOP2_LSHL_B32, s(VALUE), s(VALUE), Operand::InlineInt(shift))?;
            sop2(&mut e, SOP2_OR_B32, s(STAGING), s(STAGING), s(VALUE))?;
        }
        sop2(&mut e, SOP2_MUL_I32, s(STAGING), s(STAGING), Operand::Literal(LANE_BYTES as u32))?;
        probe.rsrc(&mut e, staging)?;
        probe.exec_mov(&mut e, Operand::ExecLo, Operand::InlineInt(-1))?;
        probe.buffer(&mut e, BUFFER_STORE_DWORD, 0, s(STAGING), false)?;
        // A record, claimed by one lane with v0.
        probe.exec_mov(&mut e, Operand::ExecLo, Operand::InlineInt(1))?;
        e.op(F::Vop1, VOP1_MOV_B32, Fields::Vop1 { vdst: Operand::Vgpr(0), src0: Operand::InlineInt(1), ext: VopExt::None })?;
        probe.rsrc(&mut e, counter)?;
        probe.buffer(&mut e, BUFFER_ATOMIC_ADD, 0, Operand::InlineInt(0), true)?;
        e.op(F::Sopp, SOPP_WAITCNT, wait_vm.clone())?;
        e.op(F::Vop1, VOP1_READFIRSTLANE_B32, Fields::Vop1 { vdst: s(VALUE), src0: Operand::Vgpr(0), ext: VopExt::None })?;
        e.op(F::Sopc, SOPC_CMP_LT_U32, Fields::Sopc { src0: s(VALUE), src1: Operand::Literal(capacity) })?;
        sop2(&mut e, if wave64 { SOP2_CSELECT_B64 } else { SOP2_CSELECT_B32 }, s(ENABLED), Operand::InlineInt(-1), Operand::InlineInt(0))?;
        sop2(&mut e, SOP2_MIN_U32, s(VALUE), s(VALUE), Operand::Literal(capacity - 1))?;
        probe.reload_v0(&mut e, staging, s(STAGING), &wait_vm)?;
        // The record's V#: its number times its size past the records' start.
        sop2(&mut e, SOP2_MUL_I32, s(VALUE), s(VALUE), Operand::Literal(RECORD_BYTES as u32))?;
        sop2(&mut e, SOP2_ADD_U32, s(RSRC), s(VALUE), Operand::Literal(record[0]))?;
        sop2(&mut e, SOP2_ADDC_U32, s(RSRC + 1), Operand::Literal(record[1]), Operand::InlineInt(0))?;
        mov(&mut e, s(RSRC + 2), Operand::Literal(record[2]))?;
        mov(&mut e, s(RSRC + 3), Operand::Literal(record[3]))?;
        probe.exec_mov(&mut e, Operand::ExecLo, s(ENABLED))?;
        // Every lane of the guest's VGPRs.
        for v in 0..plan.vgprs.min(256) {
            mov(&mut e, s(VALUE), Operand::Literal((VGPR_OFFSET + u64::from(v) * LANE_BYTES) as u32))?;
            probe.buffer(&mut e, BUFFER_STORE_DWORD, v as u8, s(VALUE), false)?;
        }
        // The workgroup's LDS, through v0: each lane reads its dword of a stretch.
        let wait_lgkm = Fields::Sopp { simm16: encode_gfx10(GFX10_VMCNT_MAX, GFX10_EXPCNT_MAX, 0) };
        for first in (0..plan.lds_bytes).step_by(usize::from(lanes) * 4) {
            let lane = Vop3::new(Operand::Vgpr(0), [Operand::InlineInt(-1), Operand::InlineInt(0), Operand::Raw(0)]);
            e.op(F::Vop3, VOP3_MBCNT_LO, Fields::Vop3(lane))?;
            if wave64 {
                let lane = Vop3::new(Operand::Vgpr(0), [Operand::InlineInt(-1), Operand::Vgpr(0), Operand::Raw(0)]);
                e.op(F::Vop3, VOP3_MBCNT_HI, Fields::Vop3(lane))?;
            }
            let bytes = Fields::Vop2 { vdst: Operand::Vgpr(0), src0: Operand::InlineInt(2), vsrc1: Operand::Vgpr(0), constant: None, ext: VopExt::None };
            e.op(F::Vop2, VOP2_LSHLREV_B32, bytes)?;
            let read = Ds {
                vdst: 0,
                addr: 0,
                data0: 0,
                data1: 0,
                offset0: first as u8,
                offset1: (first >> 8) as u8,
                gds: false,
                dst_dwords: 1,
                data0_dwords: 0,
                data1_dwords: 0,
                uses_addr: true,
                writes_addr: false,
            };
            e.op(F::Ds, DS_READ_B32, Fields::Ds(read))?;
            e.op(F::Sopp, SOPP_WAITCNT, wait_lgkm.clone())?;
            mov(&mut e, s(VALUE), Operand::Literal((LDS_OFFSET + u64::from(first)) as u32))?;
            probe.buffer(&mut e, BUFFER_STORE_DWORD, 0, s(VALUE), false)?;
        }
        // The SGPRs, through the lanes of v0.
        for first in (0..plan.sgprs).step_by(usize::from(lanes)) {
            for k in first..plan.sgprs.min(first.saturating_add(lanes)) {
                write_lane(&mut e, Operand::Sgpr(k), k - first)?;
            }
            mov(&mut e, s(VALUE), Operand::Literal(HEADER_DWORDS * 4 + u32::from(first) * 4))?;
            probe.buffer(&mut e, BUFFER_STORE_DWORD, 0, s(VALUE), false)?;
        }
        // The header, through the lanes of v0.
        let stage = match plan.stage {
            ShaderStage::Compute => header::STAGE_COMPUTE,
            _ => header::STAGE_PIXEL,
        };
        let shape = u32::from(plan.sgprs) | u32::from(plan.vgprs.min(256)) << 8 | u32::from(wave64) << 24 | stage << header::STAGE_SHIFT;
        let mut literals = vec![(header::MAGIC, MAGIC), (header::SHAPE, shape), (header::PROGRAM, plan.probe.program), (header::LDS, plan.lds_bytes)];
        if plan.state.is_none() {
            literals.extend((header::EXECUTED..header::IDENTITY + header::IDENTITY_DWORDS).map(|lane| (lane, UNKNOWN)));
        }
        for (lane, value) in literals {
            mov(&mut e, s(VALUE), Operand::Literal(value))?;
            write_lane(&mut e, s(VALUE), lane as u8)?;
        }
        let high = |operand: Operand| if wave64 { operand } else { Operand::InlineInt(0) };
        let transient = |k: u8| Operand::Sgpr(t + k);
        let mut registers = vec![
            (header::ADDRESS, transient(PC)),
            (header::ADDRESS + 1, transient(PC + 1)),
            (header::EXEC, s(EXEC)),
            (header::EXEC + 1, high(s(EXEC + 1))),
            (header::VCC, Operand::VccLo),
            (header::VCC + 1, high(Operand::VccHi)),
            (header::M0, Operand::M0),
            (header::SCC, transient(SAVED_SCC)),
            (header::HW_ID1, s(HW_ID)),
        ];
        if let Some(state) = plan.state {
            registers.extend((0..IDENTITY).map(|k| (header::IDENTITY + usize::from(k), Operand::Sgpr(state + k))));
            // The count without its marks: the followed wave's from 0, the others' from OTHERS.
            sop2(&mut e, SOP2_AND_B32, s(VALUE), Operand::Sgpr(state + COUNT), Operand::Literal(RECORDED - 1))?;
            write_lane(&mut e, s(VALUE), header::EXECUTED as u8)?;
        }
        for (lane, operand) in registers {
            write_lane(&mut e, operand, lane as u8)?;
        }
        for (lane, register) in [(header::MODE, HWREG_MODE), (header::STATUS, HWREG_STATUS)] {
            getreg(&mut e, s(VALUE), register)?;
            write_lane(&mut e, s(VALUE), lane as u8)?;
        }
        probe.buffer(&mut e, BUFFER_STORE_DWORD, 0, Operand::InlineInt(0), false)?;
        // Back as the guest had it: v0, its stores done, the count marked, EXEC; SCC is the
        // check's to put back.
        probe.reload_v0(&mut e, staging, s(STAGING), &wait_vm)?;
        e.op(F::Sopk, SOPK_WAITCNT_VSCNT, Fields::Sopk { sdst: Operand::Null, simm16: 0, imm32: None })?;
        if let Some(state) = plan.state {
            sop2(&mut e, SOP2_OR_B32, Operand::Sgpr(state + COUNT), Operand::Sgpr(state + COUNT), Operand::Literal(RECORDED))?;
        }
        probe.exec_mov(&mut e, Operand::ExecLo, s(EXEC))?;
        let back = host(target, F::Sop1, SOP1_SETPC_B64).ok_or_else(|| unsupported(origin, target, "no s_setpc_b64 on the target"))?;
        let ret = derive(&e.origin, F::Sop1, back.0, back.1 | flag::SUBROUTINE, Fields::Sop1 { sdst: Operand::Raw(0), src0: transient(RETURN) });
        e.ctx.push(ret);
        Ok(())
    }
}

/// The target's opcode and flags for a gfx1013 one.
fn host(target: TargetIsa, family: F, opcode: u16) -> Option<(u16, u64)> {
    let info = opcodes::lookup(family, opcode)?;
    match info.translate(target) {
        Xlat::Op(op) => Some((op, info.flags)),
        _ => None,
    }
}

/// The wave calls the stop routine, with the address of the instruction it stopped before in
/// the PC SGPRs, and comes back after the call.
fn stop(e: &mut Emit<'_, '_>, t: u8, address: u64) -> Result<(), CompileError> {
    mov(e, Operand::Sgpr(t + PC), Operand::Literal(address as u32))?;
    mov(e, Operand::Sgpr(t + PC + 1), Operand::Literal((address >> 32) as u32))?;
    let target = e.ctx.target;
    let (call, flags) = host(target, F::Sopk, SOPK_CALL_B64).ok_or_else(|| unsupported(&e.origin, target, "no s_call_b64 on the target"))?;
    let mut inst = derive(&e.origin, F::Sopk, call, flags | flag::JUMP | flag::SUBROUTINE, Fields::Sopk { sdst: Operand::Sgpr(t + RETURN), simm16: 0, imm32: None });
    inst.branch_target = Some(STOP_LABEL);
    e.ctx.push(inst);
    Ok(())
}

fn branch(e: &mut Emit<'_, '_>, opcode: u16, target: u32) -> Result<(), CompileError> {
    e.op(F::Sopp, opcode, Fields::Sopp { simm16: 0 })?;
    e.ctx.out.last_mut().expect("just pushed").branch_target = Some(target);
    Ok(())
}

/// Puts `label` here, on an `s_nop 0` (the same opcode on every target, pushed as it is): one
/// cycle where a wave passes, and the label clear of the instructions around it.
fn labelled(e: &mut Emit<'_, '_>, label: u32) {
    let mut nop = derive(&e.origin, F::Sopp, 0x00, 0, Fields::Sopp { simm16: 0 });
    nop.pc = label;
    e.ctx.push(nop);
}

fn mov(e: &mut Emit<'_, '_>, sdst: Operand, src0: Operand) -> Result<(), CompileError> {
    e.op(F::Sop1, SOP1_MOV_B32, Fields::Sop1 { sdst, src0 })
}

fn sop2(e: &mut Emit<'_, '_>, opcode: u16, sdst: Operand, src0: Operand, src1: Operand) -> Result<(), CompileError> {
    e.op(F::Sop2, opcode, Fields::Sop2 { sdst, src0, src1 })
}

/// `s_getreg_b32 sdst, hwreg(register, 0, 32)`.
fn getreg(e: &mut Emit<'_, '_>, sdst: Operand, register: u16) -> Result<(), CompileError> {
    e.op(F::Sopk, SOPK_GETREG_B32, Fields::Sopk { sdst, simm16: register | 31 << 11, imm32: None })
}

fn write_lane(e: &mut Emit<'_, '_>, src: Operand, lane: u8) -> Result<(), CompileError> {
    let write = Vop3::new(Operand::Vgpr(0), [src, Operand::InlineInt(lane as i8), Operand::Raw(0)]);
    e.op(F::Vop3, VOP3_WRITELANE_B32, Fields::Vop3(write))
}

/// The stop routine's registers.
struct Probe {
    base: u8,
    wave64: bool,
}

impl Probe {
    fn exec_mov(&self, e: &mut Emit<'_, '_>, sdst: Operand, src0: Operand) -> Result<(), CompileError> {
        e.op(F::Sop1, if self.wave64 { SOP1_MOV_B64 } else { SOP1_MOV_B32 }, Fields::Sop1 { sdst, src0 })
    }

    /// The V# `words` into the stop routine's RSRC SGPRs.
    fn rsrc(&self, e: &mut Emit<'_, '_>, words: [u32; 4]) -> Result<(), CompileError> {
        for (k, word) in words.into_iter().enumerate() {
            mov(e, Operand::Sgpr(self.base + RSRC + k as u8), Operand::Literal(word))?;
        }
        Ok(())
    }

    /// Every lane of v0 back from the wave's staging place.
    fn reload_v0(&self, e: &mut Emit<'_, '_>, staging: [u32; 4], place: Operand, wait: &Fields) -> Result<(), CompileError> {
        self.rsrc(e, staging)?;
        self.exec_mov(e, Operand::ExecLo, Operand::InlineInt(-1))?;
        self.buffer(e, BUFFER_LOAD_DWORD, 0, place, false)?;
        e.op(F::Sopp, SOPP_WAITCNT, wait.clone())
    }

    /// A dword buffer operation through the stop routine's V#, emitted for the target as it is:
    /// the V# is the host's already, which the lowering of a guest's buffer instruction would
    /// convert again.
    fn buffer(&self, e: &mut Emit<'_, '_>, opcode: u16, vdata: u8, soffset: Operand, glc: bool) -> Result<(), CompileError> {
        let info = memops::mubuf(opcode).expect("the probe's buffer opcodes are in the table");
        let Xlat::Op(host) = info.translate(e.ctx.target) else {
            return Err(unsupported(&e.origin, e.ctx.target, "the probe's buffer operation is not on the target"));
        };
        let fields = Fields::Mubuf(Buffer {
            vdata,
            vaddr: 0,
            srsrc: self.base + RSRC,
            soffset,
            offset: 0,
            offen: false,
            idxen: false,
            glc,
            dlc: false,
            slc: false,
            tfe: false,
            lds: false,
            format: 0,
            kind: info.kind,
            data_dwords: info.dwords,
        });
        let inst = derive(&e.origin, F::Mubuf, host, info.flags, fields);
        e.ctx.push(inst);
        Ok(())
    }
}
