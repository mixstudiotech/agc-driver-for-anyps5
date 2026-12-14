//! CPU checks of the assembled utility kernel, without opening a device. The small executor
//! starts after layout-address calculation and implements only the decoded clip instructions;
//! it is not a GPU or a model of retile-address calculation.

use agcdrv::gpu::kernels::element_copy;
use shader::ir::{Fields, Instruction, Operand};
use shader::{CompileOptions, Compiler, ShaderInterface, ShaderStage, TargetIsa};

fn instructions() -> Vec<Instruction> {
    let mut result = Vec::new();
    let mut at = 0;
    while at < element_copy::WORDS.len() {
        let instruction = shader::decode::Decoder::new()
            .decode_at(&element_copy::WORDS, at)
            .unwrap();
        at += instruction.word_count();
        result.push(instruction);
    }
    result
}

fn bit_test(instruction: &Instruction, bit: i8) -> bool {
    instruction.mnemonic() == "s_bitcmp1_b32"
        && matches!(instruction.fields, Fields::Sopc {
            src0: Operand::Sgpr(75), src1: Operand::InlineInt(n)
        } if n == bit)
}

struct Clip {
    scalar: [u32; 106],
    vector: [[u32; 64]; 20],
    exec: u64,
    carry: u64,
    scc: bool,
    enters_copy: bool,
}

impl Clip {
    fn new(code: &[Instruction], params: &[u32; 68], addresses: &[u64; 64], exec: u64) -> Self {
        let mut state = Self {
            scalar: [0; 106],
            vector: [[0; 64]; 20],
            exec,
            carry: 0,
            scc: false,
            enters_copy: false,
        };
        // Load the actual assembly's parameter ranges, not an independently assumed SGPR ABI.
        for instruction in code.iter().take(5) {
            let Fields::Smem(load) = instruction.fields else {
                panic!("parameter load")
            };
            let Operand::Sgpr(destination) = load.sdata else {
                panic!("parameter SGPR")
            };
            assert_eq!(load.sbase, 0);
            let source = usize::try_from(load.offset).unwrap() / 4;
            let destination = usize::from(destination);
            let count = usize::from(load.dwords);
            state.scalar[destination..destination + count]
                .copy_from_slice(&params[source..source + count]);
        }
        for (lane, address) in addresses.iter().enumerate() {
            state.vector[14][lane] = *address as u32;
            state.vector[15][lane] = (*address >> 32) as u32;
        }
        state
    }

    fn read(&self, operand: Operand, lane: usize) -> u32 {
        match operand {
            Operand::Sgpr(n) => self.scalar[usize::from(n)],
            Operand::Vgpr(n) => self.vector[usize::from(n)][lane],
            Operand::InlineInt(n) => n as u32,
            Operand::Literal(n) => n,
            _ => panic!("unexpected clip operand {operand:?}"),
        }
    }

    fn read_pair(&self, operand: Operand, lane: usize) -> u64 {
        let high = match operand {
            Operand::Sgpr(n) => Operand::Sgpr(n + 1),
            Operand::Vgpr(n) => Operand::Vgpr(n + 1),
            _ => panic!("unexpected clip pair {operand:?}"),
        };
        u64::from(self.read(operand, lane)) | (u64::from(self.read(high, lane)) << 32)
    }

    fn run(mut self, code: &[Instruction]) -> Self {
        let mut at = code.iter().position(|i| bit_test(i, 2)).expect("clip gate");
        // The longest path is straight-line; this also rejects an accidental branch cycle.
        for _ in 0..code.len() {
            let instruction = &code[at];
            if bit_test(instruction, 0) {
                self.enters_copy = true;
                return self;
            }
            if instruction.mnemonic() == "s_endpgm" {
                return self;
            }
            let name = instruction.mnemonic();
            let mut branch = false;
            match (name.as_str(), instruction.fields) {
                ("s_bitcmp1_b32", Fields::Sopc { src0, src1 }) => {
                    self.scc = self.read(src0, 0) & (1 << self.read(src1, 0)) != 0;
                }
                ("s_cmp_ge_u32", Fields::Sopc { src0, src1 }) => {
                    self.scc = self.read(src0, 0) >= self.read(src1, 0);
                }
                (
                    "s_mov_b32",
                    Fields::Sop1 {
                        sdst: Operand::Sgpr(dst),
                        src0,
                    },
                ) => {
                    self.scalar[usize::from(dst)] = self.read(src0, 0);
                }
                (
                    "s_lshl_b32",
                    Fields::Sop2 {
                        sdst: Operand::Sgpr(dst),
                        src0,
                        src1,
                    },
                ) => {
                    self.scalar[usize::from(dst)] = self.read(src0, 0) << (self.read(src1, 0) & 31);
                }
                ("v_add_co_u32", Fields::Vop3(op)) => {
                    assert_eq!(op.sdst, Some(Operand::VccLo));
                    let Operand::Vgpr(dst) = op.vdst else {
                        panic!("vector sum")
                    };
                    self.carry = 0;
                    for lane in 0..64 {
                        if self.exec >> lane & 1 == 0 {
                            continue;
                        }
                        let sum = u64::from(self.read(op.src[0], lane))
                            + u64::from(self.read(op.src[1], lane));
                        self.vector[usize::from(dst)][lane] = sum as u32;
                        self.carry |= (sum >> 32) << lane;
                    }
                }
                (
                    "v_add_co_ci_u32",
                    Fields::Vop2 {
                        vdst: Operand::Vgpr(dst),
                        src0,
                        vsrc1,
                        ..
                    },
                ) => {
                    let carry = self.carry;
                    self.carry = 0;
                    for lane in 0..64 {
                        if self.exec >> lane & 1 == 0 {
                            continue;
                        }
                        let sum = u64::from(self.read(src0, lane))
                            + u64::from(self.read(vsrc1, lane))
                            + (carry >> lane & 1);
                        self.vector[usize::from(dst)][lane] = sum as u32;
                        self.carry |= (sum >> 32) << lane;
                    }
                }
                ("v_cmpx_le_u64" | "v_cmpx_ge_u64", Fields::Vopc { src0, vsrc1, .. }) => {
                    let mut comparison = 0;
                    for lane in 0..64 {
                        let a = self.read_pair(src0, lane);
                        let b = self.read_pair(vsrc1, lane);
                        let met = if name == "v_cmpx_le_u64" {
                            a <= b
                        } else {
                            a >= b
                        };
                        if met {
                            comparison |= 1 << lane;
                        }
                    }
                    self.exec &= comparison;
                }
                ("s_cbranch_scc0", Fields::Sopp { .. }) => branch = !self.scc,
                ("s_cbranch_scc1", Fields::Sopp { .. }) => branch = self.scc,
                ("s_cbranch_execz", Fields::Sopp { .. }) => branch = self.exec == 0,
                _ => panic!("unexpected instruction before clip exit: {instruction:?}"),
            }
            at = if branch {
                let Fields::Sopp { simm16 } = instruction.fields else {
                    unreachable!()
                };
                let target = i64::from(instruction.pc) + 4 + i64::from(simm16 as i16) * 4;
                code.iter()
                    .position(|i| i64::from(i.pc) == target)
                    .expect("branch target")
            } else {
                at + 1
            };
        }
        panic!("clip did not terminate");
    }
}

fn params(begin: u64, end: u64, log2_bytes: u32, flags: u32) -> [u32; 68] {
    let mut params = [0; 68];
    params[11..15].copy_from_slice(&[0x1234_5678, 0x89ab_cdef, 0x2468_ace0, 0xfdb9_7531]);
    params[43..47].copy_from_slice(&[
        begin as u32,
        (begin >> 32) as u32,
        end as u32,
        (end >> 32) as u32,
    ]);
    params[66] = log2_bytes;
    params[67] = flags;
    params
}

#[test]
fn generated_words_round_trip_and_translate_for_each_target_and_wave_size() {
    for instruction in instructions() {
        assert_eq!(
            shader::encode::encode_instruction(&instruction, TargetIsa::Gfx1013).unwrap(),
            instruction.words
        );
    }
    for target in TargetIsa::ALL {
        for wave in [32, 64] {
            let artifact = Compiler::new(target)
                .compile_with_interface(
                    &element_copy::WORDS,
                    CompileOptions::new(target, ShaderStage::Compute, wave),
                    &ShaderInterface {
                        guest_pgm_rsrc1: Some(element_copy::PGM_RSRC1),
                        guest_pgm_rsrc2: Some(element_copy::PGM_RSRC2),
                        ..ShaderInterface::default()
                    },
                )
                .unwrap_or_else(|error| panic!("{target:?}/wave{wave}: {error}"));
            assert!(!artifact.code.is_empty());
        }
    }
}

#[test]
fn actual_clip_isa_accepts_only_whole_nonwrapping_elements() {
    let code = instructions();
    let anchors = [
        0,
        1,
        0xff0,
        0x1_ffff_fff0,
        0xb052_374000,
        1 << 63,
        u64::MAX - 31,
    ];
    let mut intervals = vec![(0, 0), (1, 0), (u64::MAX, 0), (0, u64::MAX)];
    for anchor in anchors {
        intervals.push((anchor, anchor.saturating_add(17)));
        intervals.push((anchor.saturating_add(17), anchor));
    }
    for (begin, end) in intervals {
        let addresses =
            std::array::from_fn(|lane| begin.wrapping_add(lane as u64).wrapping_sub(24));
        for log2_bytes in 0..=4 {
            for flags in [4, 5, 6, 7] {
                for active in [u64::MAX, 0x5555_aaaa_0000_ffff, 0] {
                    let params = params(begin, end, log2_bytes, flags);
                    let result = Clip::new(&code, &params, &addresses, active).run(&code);
                    let expected = addresses
                        .iter()
                        .enumerate()
                        .fold(0, |mask, (lane, address)| {
                            let fits = address
                                .checked_add(1 << log2_bytes)
                                .is_some_and(|after| begin <= *address && after <= end);
                            mask | (u64::from(fits) << lane)
                        })
                        & active;
                    assert_eq!(
                        result.exec, expected,
                        "[{begin:#x},{end:#x}) log2={log2_bytes} flags={flags}"
                    );
                    assert_eq!(
                        result.enters_copy,
                        expected != 0,
                        "nonempty accepted EXEC must reach the copy/fill path"
                    );
                    assert_eq!(
                        &result.scalar[19..23],
                        &params[11..15],
                        "fill words survive clip"
                    );
                }
            }
        }
    }
}

#[test]
fn clip_is_optional_and_invalid_clipped_sizes_fail_closed() {
    let code = instructions();
    let addresses = std::array::from_fn(|lane| u64::MAX - lane as u64);
    let active = 0xf0f0_0123_4567_89ab;
    for log2_bytes in [0, 4, 5, 32, u32::MAX] {
        for flags in 0..4 {
            let params = params(100, 0, log2_bytes, flags);
            let result = Clip::new(&code, &params, &addresses, active).run(&code);
            assert!(result.enters_copy, "flag-off must keep the original path");
            assert_eq!(result.exec, active);
        }
        if log2_bytes > 4 {
            // Reaching END with a nonempty EXEC is legal: it still performs no memory access.
            // Assert the invalid-size branch goes straight to END, before fill or source loads.
            let params = params(0, u64::MAX, log2_bytes, 5);
            let mut state = Clip::new(&code, &params, &addresses, active);
            state.vector[16].fill(0xa5a5_a5a5);
            let result = state.run(&code);
            assert!(
                !result.enters_copy,
                "invalid size must terminate before memory access"
            );
            assert_eq!(result.vector[16], [0xa5a5_a5a5; 64]);
        }
    }
    let clip = code.iter().position(|i| bit_test(i, 2)).unwrap();
    let fill = code.iter().position(|i| bit_test(i, 0)).unwrap();
    assert!(clip < fill);
    assert!(
        !code[..fill]
            .iter()
            .any(|i| matches!(i.fields, Fields::Flat(_))),
        "no source global load or destination store may precede clip"
    );
}
