//! A T# takes its host form from the report table's converted part (`shader::image_reports`,
//! D130): the lookup a translation emits, run on the scalar unit below against a table as the
//! runtime keeps it.

use shader::decode::host::HostTables;
use shader::descriptors::HostDescriptors;
use shader::image_reports::{converted_offset, hash, CONVERTED_EMPTY, CONVERTED_ENTRY_BYTES, CONVERTED_GUEST_OFFSET, CONVERTED_OFFSET, TABLE_BYTES};
use shader::ir::{Fields, Instruction, InstructionFamily as F, Operand};
use shader::{CompileOptions, Compiler, ShaderInterface, ShaderStage, TargetIsa};

const GUEST_TABLE: u64 = 0x100_0000_0000;
const LUT: u64 = 0x200_0000_0000;
const REPORTS: u64 = 0x200_1000_0000;
/// What an entry holds for the host in these tests: not what the T# converts to, so that a
/// program that took it is told from one that converted.
const MARK: [u32; 8] = [0x1111_0000, 0x2222_0001, 0x3333_0002, 0x4444_0003, 0x5555_0004, 0x6666_0005, 0x7777_0006, 0x8888_0007];

/// The scalar unit, as far as a T# conversion uses it: SALU instructions, scalar loads from the
/// memory given, branches on SCC to labels. EXEC is zero, so that the report of an unknown image
/// finds no lane to store with and leaves. Everything else is skipped.
struct ScalarUnit {
    tables: HostTables,
    sgprs: [u32; 128],
    scc: bool,
    memory: Vec<(u64, Vec<u8>)>,
}

impl ScalarUnit {
    fn pair(&self, op: Operand) -> u64 {
        match op {
            Operand::Sgpr(n) => u64::from(self.sgprs[usize::from(n)]) | u64::from(self.sgprs[usize::from(n) + 1]) << 32,
            Operand::InlineInt(value) => value as i64 as u64,
            Operand::Literal(value) => u64::from(value),
            Operand::ExecLo | Operand::Null => 0,
            other => panic!("operand {other:?}"),
        }
    }

    fn read(&self, op: Operand) -> u32 {
        self.pair(match op {
            Operand::Sgpr(n) => return self.sgprs[usize::from(n)],
            other => other,
        }) as u32
    }

    fn write(&mut self, op: Operand, value: u64, wide: bool) {
        match op {
            Operand::Sgpr(n) => {
                self.sgprs[usize::from(n)] = value as u32;
                if wide {
                    self.sgprs[usize::from(n) + 1] = (value >> 32) as u32;
                }
            }
            // EXEC stays zero.
            Operand::ExecLo => {}
            other => panic!("destination {other:?}"),
        }
    }

    fn load(&self, address: u64) -> u32 {
        let (base, bytes) = self.memory.iter().find(|(base, bytes)| (*base..*base + bytes.len() as u64).contains(&address)).expect("a load from the memory given");
        let at = (address - base) as usize;
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    /// Runs `insts` from the first to the end.
    fn run(&mut self, insts: &[&Instruction]) {
        let mut next = 0;
        while let Some(inst) = insts.get(next) {
            next += 1;
            let Some(op) = self.tables.guest_opcode(inst.family, inst.opcode) else { continue };
            match (inst.fields, inst.family) {
                // s_cbranch_scc0 and s_cbranch_scc1.
                (Fields::Sopp { .. }, _) if matches!(op, 0x04 | 0x05) => {
                    if self.scc == (op == 0x05) {
                        let label = inst.branch_target.expect("a branch to a label");
                        next = insts.iter().position(|i| i.pc == label).expect("the label");
                    }
                }
                (Fields::Sop1 { sdst, src0 }, _) => match op {
                    0x03 => self.write(sdst, u64::from(self.read(src0)), false),
                    0x04 => self.write(sdst, self.pair(src0), true),
                    0x13 => self.write(sdst, u64::from(if self.read(src0) == 0 { u32::MAX } else { self.read(src0).trailing_zeros() }), false),
                    0x14 => self.write(sdst, u64::from(if self.pair(src0) == 0 { u32::MAX } else { self.pair(src0).trailing_zeros() }), false),
                    0x1b => self.write(sdst, u64::from(self.read(sdst) & !(1 << (self.read(src0) & 31))), false),
                    _ => panic!("SOP1 {op:#x}"),
                },
                (Fields::Sop2 { sdst, src0, src1 }, _) => {
                    let (a, b) = (self.read(src0), self.read(src1));
                    let (wide_a, wide_b) = (self.pair(src0), self.pair(src1));
                    // The result, whether it is 64 bits wide, and SCC (`None`: as it was).
                    let (result, wide, scc): (u64, bool, Option<bool>) = match op {
                        0x00 => (u64::from(a.wrapping_add(b)), false, Some(a.checked_add(b).is_none())),
                        0x01 => (u64::from(a.wrapping_sub(b)), false, Some(a < b)),
                        0x07 => (u64::from(a.min(b)), false, Some(a <= b)),
                        0x09 => (u64::from(a.max(b)), false, Some(a >= b)),
                        0x0a => (u64::from(if self.scc { a } else { b }), false, None),
                        0x0b => (if self.scc { wide_a } else { wide_b }, true, None),
                        0x0e => (u64::from(a & b), false, Some(a & b != 0)),
                        0x10 => (u64::from(a | b), false, Some(a | b != 0)),
                        0x11 => (wide_a | wide_b, true, Some(wide_a | wide_b != 0)),
                        0x12 => (u64::from(a ^ b), false, Some(a ^ b != 0)),
                        0x13 => (wide_a ^ wide_b, true, Some(wide_a ^ wide_b != 0)),
                        0x14 => (u64::from(a & !b), false, Some(a & !b != 0)),
                        0x1e => (u64::from(a << (b & 31)), false, Some(a << (b & 31) != 0)),
                        0x1f => (wide_a << (b & 63), true, Some(wide_a << (b & 63) != 0)),
                        0x20 => (u64::from(a >> (b & 31)), false, Some(a >> (b & 31) != 0)),
                        0x26 => (u64::from(a.wrapping_mul(b)), false, None),
                        0x27 => {
                            let (offset, width) = (b & 31, (b >> 16) & 0x7f);
                            let field = match width {
                                0 => 0,
                                32.. => a >> offset,
                                _ => (a >> offset) & ((1 << width) - 1),
                            };
                            (u64::from(field), false, Some(field != 0))
                        }
                        _ => panic!("SOP2 {op:#x}"),
                    };
                    self.scc = scc.unwrap_or(self.scc);
                    self.write(sdst, result, wide);
                }
                (Fields::Sopc { src0, src1 }, _) => {
                    let (a, b) = (self.read(src0), self.read(src1));
                    self.scc = match op {
                        0x04 => (a as i32) < (b as i32),
                        0x06 => a == b,
                        0x07 => a != b,
                        0x0a => a < b,
                        0x0d => a & (1 << (b & 31)) != 0,
                        0x12 => self.pair(src0) == self.pair(src1),
                        _ => panic!("SOPC {op:#x}"),
                    };
                }
                (Fields::Smem(s), _) if op <= 0x04 => {
                    let base = self.pair(Operand::Sgpr(s.sbase)) + s.offset as u64 + u64::from(self.read(s.soffset));
                    let Operand::Sgpr(first) = s.sdata else { panic!("a load into {:?}", s.sdata) };
                    // All of it at once: the base may be among what it loads.
                    let loaded: Vec<u32> = (0..u64::from(s.dwords)).map(|k| self.load(base + 4 * k)).collect();
                    self.sgprs[usize::from(first)..][..loaded.len()].copy_from_slice(&loaded);
                }
                _ => {}
            }
        }
    }
}

/// The report table with nothing known: every entry of the converted part empty.
fn empty_table() -> Vec<u8> {
    let mut table = vec![0u8; TABLE_BYTES as usize];
    for entry in (CONVERTED_OFFSET..TABLE_BYTES).step_by(CONVERTED_ENTRY_BYTES as usize) {
        let at = (entry + CONVERTED_GUEST_OFFSET) as usize;
        table[at..at + 8].copy_from_slice(&[0xff; 8]);
    }
    table
}

/// Puts an entry with `host` for the guest T# `key` into place `way` of the bucket of `guest`.
fn put(table: &mut [u8], guest: &[u32; 8], way: u32, key: &[u32; 8], host: &[u32; 8]) {
    let at = (converted_offset(hash(guest)) + way * CONVERTED_ENTRY_BYTES) as usize;
    for (k, word) in host.iter().chain(key).enumerate() {
        table[at + 4 * k..][..4].copy_from_slice(&word.to_le_bytes());
    }
}

/// One way a program converts the T# its image load reads.
#[derive(Clone, Copy, Debug)]
struct Case {
    target: TargetIsa,
    /// The T# has four dwords.
    r128: bool,
    /// The program's own SGPRs reach s105: the conversion borrows a block of them.
    spilled: bool,
    native_dcc: bool,
}

impl Case {
    fn all() -> Vec<Self> {
        let mut cases = Vec::new();
        for target in [TargetIsa::Gfx115, TargetIsa::Gfx12] {
            for (r128, spilled, native_dcc) in [(false, false, false), (true, false, false), (false, true, false), (true, true, false), (false, false, true), (false, true, true)] {
                cases.push(Self { target, r128, spilled, native_dcc });
            }
        }
        cases
    }

    /// The first four or eight dwords of `words` as a T#.
    fn tsharp(self, words: [u32; 8]) -> [u32; 8] {
        std::array::from_fn(|k| if self.r128 && k >= 4 { 0 } else { words[k] })
    }

    /// Runs the program on the guest T# `guest` with `table` as the report table and SCC as
    /// given: the T# its image load reads, and SCC afterwards.
    fn converted(self, guest: [u32; 8], table: &[u8], scc: bool) -> ([u32; 8], bool) {
        // [s_mov_b32 s105, 1;] s_load_dwordx8 s[4:11], s[0:1], 0x20; s_waitcnt lgkmcnt(0);
        // v_mov_b32 v1, 0; v_mov_b32 v2, 0; image_load v3, v[1:2], s[4:11]; s_waitcnt; s_endpgm
        let mut words: Vec<u32> = if self.spilled { vec![0xbee9_0381] } else { Vec::new() };
        let load = if self.r128 { 0xf000_8108 } else { 0xf000_0108 };
        words.extend([0xf40c_0100, 0xfa00_0020, 0xbf8c_c07f, 0x7e02_0280, 0x7e04_0280, load, 0x0001_0301, 0xbf8c_3f70, 0xbf81_0000]);
        let interface = ShaderInterface {
            guest_pgm_rsrc2: Some(2 << 1),
            descriptor_lut: Some(LUT),
            image_reports: Some(REPORTS),
            converted_images: true,
            native_dcc: self.native_dcc,
            ..ShaderInterface::default()
        };
        let options = CompileOptions::new(self.target, ShaderStage::Compute, 64);
        let program = Compiler::new(self.target).lower_with_interface(&words, options, &interface).unwrap();
        let insts: Vec<&Instruction> = program.instructions().collect();
        let image = insts.iter().position(|inst| inst.family == F::Mimg).expect("the image load");
        let Fields::Mimg(read) = insts[image].fields else { unreachable!() };
        let mut unit = ScalarUnit {
            tables: HostTables::new(self.target),
            sgprs: [0; 128],
            scc,
            memory: vec![
                (GUEST_TABLE, std::iter::repeat_n(0u8, 0x20).chain(guest.iter().flat_map(|word| word.to_le_bytes())).collect()),
                (LUT, shader::descriptors::lut()),
                (REPORTS, table.to_vec()),
            ],
        };
        (unit.sgprs[0], unit.sgprs[1]) = (GUEST_TABLE as u32, (GUEST_TABLE >> 32) as u32);
        // The conversion keeps SCC, whatever the guest's own instructions before it left.
        let conversion = insts[..image].iter().rposition(|inst| inst.family == F::Smem && matches!(inst.fields, Fields::Smem(s) if s.sbase == 0)).expect("the T#'s load") + 1;
        unit.run(&insts[..conversion]);
        unit.scc = scc;
        unit.run(&insts[conversion..image]);
        let host = std::array::from_fn(|k| unit.sgprs[usize::from(read.srsrc) + k]);
        (host, unit.scc)
    }

    /// What the program computes for a T# the table does not hold.
    fn host(self, guest: [u32; 8]) -> [u32; 8] {
        HostDescriptors::for_target(self.target).unwrap().tsharp_with(guest, self.native_dcc)
    }
}

/// T#s to try: random dwords, half of them with a format the conversion table knows.
fn tsharps(count: usize) -> Vec<[u32; 8]> {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as u32
    };
    (0..count)
        .map(|round| {
            let mut words: [u32; 8] = std::array::from_fn(|_| next());
            if round % 2 == 0 {
                words[1] = (words[1] & !(0x1ff << 20)) | (56 << 20);
            }
            words
        })
        .collect()
}

#[test]
fn an_image_the_table_does_not_hold_is_converted_in_the_program() {
    let table = empty_table();
    for case in Case::all() {
        for (round, words) in tsharps(200).into_iter().enumerate() {
            let guest = case.tsharp(words);
            let scc = round % 2 == 0;
            assert_eq!(case.converted(guest, &table, scc), (case.host(guest), scc), "{case:?} {guest:08x?}");
        }
    }
}

#[test]
fn a_known_image_takes_the_host_form_the_table_holds() {
    for case in Case::all() {
        for (round, words) in tsharps(24).into_iter().enumerate() {
            let (guest, scc) = (case.tsharp(words), round % 2 == 0);
            for way in 0..2 {
                let mut table = empty_table();
                if way == 1 {
                    // Another image has the bucket's first entry.
                    let mut other = guest;
                    other[3] ^= 1 << 5;
                    put(&mut table, &guest, 0, &other, &[0xdead_0000; 8]);
                }
                put(&mut table, &guest, way, &guest, &MARK);
                assert_eq!(case.converted(guest, &table, scc), (MARK, scc), "{case:?} entry {way} {guest:08x?}");
            }
        }
    }
}

#[test]
fn an_entry_of_another_image_is_not_taken() {
    for case in Case::all() {
        let guest = case.tsharp(tsharps(1)[0]);
        // Entries that differ from the T# in one dword each, in both places of its bucket.
        for dword in 0..8 {
            let mut other = guest;
            other[dword] ^= 1 << (3 * dword + 2);
            let mut table = empty_table();
            for way in 0..2 {
                put(&mut table, &guest, way, &other, &MARK);
            }
            assert_eq!(case.converted(guest, &table, true), (case.host(guest), true), "{case:?} dword {dword}");
        }
        // An entry without an image is none either, though its host half is not zero.
        let mut table = empty_table();
        let at = converted_offset(hash(&guest)) as usize;
        for (k, word) in MARK.iter().enumerate() {
            table[at + 4 * k..][..4].copy_from_slice(&word.to_le_bytes());
        }
        assert_eq!(&table[at + CONVERTED_GUEST_OFFSET as usize..][..8], &CONVERTED_EMPTY.map(u32::to_le_bytes).concat()[..]);
        assert_eq!(case.converted(guest, &table, false).0, case.host(guest), "{case:?} empty entry");
    }
}
