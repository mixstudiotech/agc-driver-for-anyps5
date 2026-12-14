//! The SGPRs an expansion borrows from a program that has none to spare
//! (`shader::lowering::Spilling`, D128): with `Live`, only those a later instruction reads are
//! saved to lanes and restored, and the expansion takes the block that has the fewest.

use shader::ir::opcodes::flag;
use shader::ir::{Fields, Instruction, Operand};
use shader::lowering::{LoweredProgram, Spilling};
use shader::{CompileOptions, Compiler, ShaderInterface, ShaderStage, TargetIsa};

const COORDINATES: [u32; 2] = [0x7e02_0280, 0x7e04_0280]; // v_mov_b32 v1, 0; v_mov_b32 v2, 0
const LOAD_TSHARP: [u32; 2] = [0xf40c_0100, 0xfa00_0020]; // s_load_dwordx8 s[4:11], s[0:1], 0x20
const WAIT_SCALAR: u32 = 0xbf8c_c07f; // s_waitcnt lgkmcnt(0)
const IMAGE_LOAD: [u32; 2] = [0xf000_0108, 0x0001_0301]; // image_load v3, v[1:2], s[4:11] dmask:1
const SKIP_ONE: u32 = 0xbf84_0001; // s_cbranch_scc0 over the next instruction
const END: [u32; 2] = [0xbf8c_3f70, 0xbf81_0000]; // s_waitcnt vmcnt(0); s_endpgm

/// `s_mov_b32 s<to>, 1`.
fn set(to: u32) -> u32 {
    0xbe80_0381 | to << 16
}

/// `s_add_u32 s<to>, s<a>, s<b>`.
fn add(to: u32, a: u32, b: u32) -> u32 {
    0x8000_0000 | to << 16 | b << 8 | a
}

/// A program whose own SGPRs reach s105, so that the conversion of the T# its image load reads
/// borrows a block of them: `before` the load, `after` it.
fn lowered(before: &[u32], after: &[u32], spilling: Spilling) -> LoweredProgram {
    let mut words: Vec<u32> = COORDINATES.to_vec();
    words.push(set(105));
    words.extend(before);
    words.extend(LOAD_TSHARP);
    words.push(WAIT_SCALAR);
    words.extend(IMAGE_LOAD);
    words.extend(after);
    words.extend(END);
    let target = TargetIsa::Gfx115;
    let options = CompileOptions::new(target, ShaderStage::Compute, 64);
    let interface = ShaderInterface {
        guest_pgm_rsrc2: Some(2 << 1),
        descriptor_lut: Some(0x200_0000_0000),
        image_reports: Some(0x200_0010_0000),
        spilling,
        ..ShaderInterface::default()
    };
    Compiler::new(target).lower_with_interface(&words, options, &interface).unwrap()
}

/// The SGPR a marked lane move saves (`Ok`) or restores (`Err`).
fn lane_move(inst: &Instruction) -> Option<Result<u8, u8>> {
    let Fields::Vop3(lane) = &inst.fields else { return None };
    match (inst.has_flag(flag::FOLD), lane.vdst, lane.src[0]) {
        (true, Operand::Vgpr(_), Operand::Sgpr(saved)) => Some(Ok(saved)),
        (true, Operand::Sgpr(restored), Operand::Vgpr(_)) => Some(Err(restored)),
        _ => None,
    }
}

/// The SGPRs the program saves and those it restores, in order.
fn kept(program: &LoweredProgram) -> (Vec<u8>, Vec<u8>) {
    let moves: Vec<Result<u8, u8>> = program.instructions().filter_map(lane_move).collect();
    (moves.iter().filter_map(|m| m.ok()).collect(), moves.iter().filter_map(|m| m.err()).collect())
}

/// What the program does but for its lane moves and the marks of where a sequence starts.
fn without_moves(program: &LoweredProgram) -> Vec<(u32, u16, Fields, u64)> {
    let marks = flag::FOLD_HEAD | flag::COLD_HEAD;
    program.instructions().filter(|inst| lane_move(inst).is_none()).map(|inst| (inst.pc, inst.opcode, inst.fields, inst.flags & !marks)).collect()
}

#[test]
fn dead_sgprs_are_borrowed_without_a_save() {
    let all = lowered(&[], &[], Spilling::All);
    let live = lowered(&[], &[], Spilling::Live);
    // Nothing reads s80 to s103: the conversion's block, the T#, its temporaries, the table's
    // address and the report's registers.
    let (saved, restored) = kept(&all);
    assert_eq!(saved, (80..104).collect::<Vec<u8>>());
    assert_eq!(restored, saved);
    assert_eq!(kept(&live), (Vec::new(), Vec::new()));
    // The same block, the same conversion in it.
    assert_eq!(without_moves(&live), without_moves(&all));
    // The form `Live` is checked against keeps every SGPR of that block.
    assert_eq!(lowered(&[], &[], Spilling::Checked), all);
}

#[test]
fn a_live_sgpr_is_saved_and_the_block_with_the_fewest_is_taken() {
    // s83 is read after the image load: the block below the highest holds no live SGPR.
    let after = [add(105, 83, 83)];
    let (all, live) = (lowered(&[set(83)], &after, Spilling::All), lowered(&[set(83)], &after, Spilling::Live));
    assert_eq!(kept(&all).0, (80..104).collect::<Vec<u8>>());
    assert_eq!(kept(&live), (Vec::new(), Vec::new()));
    assert_ne!(without_moves(&live), without_moves(&all));
    // s35, s59 and s83 are read afterwards: every block the instruction leaves alone holds one
    // of them. The highest holds s83 only, which alone is saved and restored.
    let (before, after) = ([set(35), set(59), set(83)], [add(105, 35, 59), add(105, 105, 83)]);
    let live = lowered(&before, &after, Spilling::Live);
    assert_eq!(kept(&live), (vec![83], vec![83]));
    assert_eq!(without_moves(&live), without_moves(&lowered(&before, &after, Spilling::All)));
}

#[test]
fn a_read_on_one_path_only_keeps_the_sgpr() {
    // Of the three, s83 is read only where the branch after the image load falls through.
    let (before, after) = ([set(35), set(59), set(83)], [add(105, 35, 59), SKIP_ONE, add(105, 105, 83)]);
    assert_eq!(kept(&lowered(&before, &after, Spilling::Live)), (vec![83], vec![83]));
    // Written again on every path before it is read, it is dead at the image load.
    let after = [add(105, 35, 59), set(83), add(105, 105, 83)];
    assert_eq!(kept(&lowered(&before, &after, Spilling::Live)), (Vec::new(), Vec::new()));
}
