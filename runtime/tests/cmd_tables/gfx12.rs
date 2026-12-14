//! Decode the actual packets, including masked writes and LOAD companions,
//! without opening a device. Optional traces feed the bit-vector proof.
use super::*;
use agcdrv::agc::cmd::{regs::RunWriter, CommandEncoder};
use agcdrv::agc::target::{Op, Queue};
use std::collections::BTreeMap;

fn host() -> DeviceConstants {
    DeviceConstants {
        host: HostGeneration::Gfx12,
        shader_engines: 4,
        ..constants()
    }
}

type State = BTreeMap<u32, u32>;

fn apply(mut words: &[u32], memory: &Memory, state: &mut State) {
    while let Some(&header) = words.first() {
        let n = agcdrv::gpu::agc::packet_dwords(header).unwrap();
        if n == 1 {
            words = &words[1..];
            continue;
        }
        let packet = &words[..n];
        let at = 0xa000 + (packet[1] & 0xffff);
        match (header >> 8) & 255 {
            0x10 => {}
            0x51 => {
                let old = state.entry(at).or_insert(0);
                *old = (*old & !packet[2]) | (packet[3] & packet[2]);
            }
            0x69 => {
                state.insert(at, packet[2]);
            }
            0x76 => {
                state.insert(0x2c00 + packet[1], packet[2]);
            }
            0x79 | 0x7a => {
                state.insert(0xc000 + (packet[1] & 0xffff), packet[2]);
            }
            0x9f => {
                for p in memory
                    .stored(table_address(packet))
                    .iter()
                    .take(packet[4] as usize)
                {
                    state.insert(0xa000 + p.offset, p.value);
                }
            }
            op => panic!("unexpected PM4 opcode {op:x}"),
        }
        words = &words[n..];
    }
}

fn direct(tables: &TableConverter<'_>, pairs: &[ShaderRegister]) -> Vec<u32> {
    let encoder = CommandEncoder::new(tables);
    let op = Op::SetRegisterPairs {
        bank: Context,
        pairs,
    };
    let len = encoder.size(&op, Queue::Graphics).unwrap();
    assert!(len <= encoder.bound(op.kind(), Queue::Graphics).unwrap());
    let mut output = vec![u32::MAX; len as usize + 1];
    encoder
        .write(&op, Queue::Graphics, &mut output[..len as usize])
        .unwrap();
    assert_eq!(output.pop(), Some(u32::MAX));
    output
}

fn indirect(tables: &TableConverter<'_>, pairs: &[ShaderRegister]) -> Vec<u32> {
    let mut output = vec![0; tables.size(Context) as usize];
    // SAFETY: pairs is initialized, disjoint from output and live through conversion.
    unsafe {
        tables.write(
            Context,
            pairs.as_ptr() as u64,
            pairs.len() as u32,
            &mut output,
        )
    }
    .unwrap();
    output
}

#[test]
fn gfx12_direct_and_indirect_reconstruct_pal_state() {
    let constants = host();
    let memory = Memory::default();
    let images = RenderedImages::for_host(constants.host);
    let tables = TableConverter::new(&constants, &memory, &images);
    let pairs = [
        pair(0x10c, 0x44332211),
        pair(0x10d, 0x88776655),
        pair(0x002, 0x80000000 | 0x27000000 | 7 << 13 | 3),
        pair(0x31b, 5 << 26 | 9 << 13 | 2),
        pair(0x3b0, 7 << 28 | 63 << 14 | 31),
        pair(0x3b8, 1 << 24 | 27 << 14 | 10),
        pair(0x201, 2 << 4),
        pair(0x2f8, 2 | 2 << 20 | 1 << 26),
        pair(0x1b3, 0x4321),
        pair(0x1b1, 5 << 1),
        pair(0x1b6, 0x8002),
        pair(0x2d6, (4 << 14) | (3 << 8) | 1),
    ];
    for reverse in [false, true] {
        let mut pairs = pairs;
        if reverse {
            pairs.reverse();
        }
        let mut a = State::new();
        let mut b = State::new();
        apply(&direct(&tables, &pairs), &memory, &mut a);
        let mut load = indirect(&tables, &pairs);
        let patcher = Patcher::new(&tables);
        patcher.set_packet_predication(&mut load, true).unwrap();
        let mut tail = &load[..];
        while !tail.is_empty() {
            let n = agcdrv::gpu::agc::packet_dwords(tail[0]).unwrap();
            assert_eq!(tail[0] & 1, 1);
            assert_ne!(tail[0] >> 8 & 255, 0x51, "complete writes need no shadow");
            tail = &tail[n..];
        }
        apply(&load, &memory, &mut b);
        patcher.set_nop(&mut load).unwrap();
        let mut cancelled = State::new();
        apply(&load, &memory, &mut cancelled);
        assert!(cancelled.is_empty());
        assert_eq!(a, b);
        for (reg, expected) in [
            (0xa022, 0x5511),
            (0xa023, 0x8844),
            (0xa024, 0x6622),
            (0xa025, 0x7733),
            (0xa001, (0x1007 << 16) | 3),
            (0xa002, 0x27000000),
            (0xa319, 9 << 14 | 2),
            (0xa31a, 5),
            (0xa31e, 63 << 16 | 31),
            (0xa31f, 1 << 24 | 7 << 19 | 3 << 15 | 10),
            (0xa2f8, 2 << 30 | 2 << 20 | 2),
            (0xa197, 0x14321),
            (0x2c31, 2 << 11 | 5),
            (0xa190, 0x8000),
            (0xa2d6, 4 << 14 | 1),
            (0xc242, 85 << 12 | 3 << 6 | 9),
        ] {
            assert_eq!(a.get(&reg), Some(&expected), "{reg:x}");
        }
    }
}

#[test]
fn gfx12_append_and_patch_keep_the_opposite_face_and_shader_stage() {
    let constants = host();
    let memory = Memory::default();
    let images = RenderedImages::for_host(constants.host);
    let tables = TableConverter::new(&constants, &memory, &images);
    let patcher = Patcher::new(&tables);
    let mut data = [
        pair(0x1b6, 0x8003),
        pair(0x10c, 0x44332211),
        pair(0x1b1, 12),
        pair(0x10d, 0x88776655),
        pair(0x10c, 0x90919293),
        pair(0x1b6, 1),
    ];
    let mut words = vec![0; tables.size(Context) as usize];
    // SAFETY: the test owns this StateBuffer and initializes each appended pair.
    unsafe { tables.write(Context, data.as_mut_ptr() as u64, 0, &mut words) }.unwrap();
    for (count, link, stencil) in [
        (2, 3 << 11, 0x11),
        (2, 3 << 11 | 6, 0x5511),
        (2, 1 << 11 | 6, 0x5593),
    ] {
        unsafe { patcher.indirect_add_registers(&mut words, Context, count) }.unwrap();
        let mut state = State::new();
        apply(&words[5..], &memory, &mut state);
        assert_eq!(state[&0x2c31], link);
        assert_eq!(state[&0xa022], stencil);
    }
    for offset in [0x002, 0x10c, 0x10d, 0x201, 0x2d6, 0x2f8, 0x31b, 0x3b0] {
        let mut cmd = direct(&tables, &[pair(offset, 0x100)]);
        assert!(patcher
            .set_packet_predication(&mut cmd[0..3], true)
            .is_err());
        patcher.set_packet_predication(&mut cmd, true).unwrap();
        let mut tail = &cmd[..];
        while !tail.is_empty() {
            assert_eq!(tail[0] & 1, 1);
            tail = &tail[((tail[0] >> 16) & 0x3fff) as usize + 2..];
        }
        patcher.set_nop(&mut cmd).unwrap();
        let mut state = State::new();
        apply(&cmd, &memory, &mut state);
        assert!(state.is_empty());
    }
}

#[test]
fn gfx12_coverage_selector_and_pixel_inputs_survive_incremental_state() {
    let constants = host();
    let memory = Memory::default();
    let images = RenderedImages::for_host(constants.host);
    let tables = TableConverter::new(&constants, &memory, &images);
    let patcher = Patcher::new(&tables);
    let mut data = [
        pair(0x2f8, 1 << 26),
        pair(0x1b3, 0x4321),
        pair(0x2f8, 0),
        pair(0x1b3, 0),
    ];
    let mut words = vec![0; tables.size(Context) as usize];
    // SAFETY: data stays initialized and exclusively owned through all four appends.
    unsafe { tables.write(Context, data.as_mut_ptr() as u64, 0, &mut words) }.unwrap();
    for expected in [0x11234, 0x14321, 0x4321, 0] {
        unsafe { patcher.indirect_add_registers(&mut words, Context, 1) }.unwrap();
        let mut state = State::from([(0xa197, 0x1234), (0xa2f8, 2 << 30)]);
        apply(&words[5..], &memory, &mut state);
        assert_eq!(state[&0xa197], expected);
        assert_eq!(state[&0xa2f8], 2 << 30);
    }
}

#[test]
fn gfx12_partial_extent_becomes_a_full_set_and_survives_a_later_append() {
    let constants = host();
    let memory = Memory::default();
    let images = RenderedImages::for_host(constants.host);
    let tables = TableConverter::new(&constants, &memory, &images);
    let patcher = Patcher::new(&tables);
    let mut data = [
        pair(0x3b0, 7 << 28 | 63 << 14 | 31),
        pair(0x3b8, 1 << 24 | 27 << 14 | 10),
        pair(0x3b0, 63 << 14 | 31),
    ];
    let mut words = vec![0; tables.size(Context) as usize];
    // SAFETY: the writable StateBuffer remains live and exclusive for all appends.
    unsafe { tables.write(Context, data.as_mut_ptr() as u64, 0, &mut words) }.unwrap();
    for (i, expected) in [0x10380000, 0x139800a, 0x101800a].into_iter().enumerate() {
        unsafe { patcher.indirect_add_registers(&mut words, Context, 1) }.unwrap();
        let mut state = State::from([(0xa31f, 0x10000000)]);
        apply(&words[5..], &memory, &mut state);
        assert_eq!(state[&0xa31f], expected);
        let op = if i == 0 { 0xc0025100 } else { 0xc0016900 };
        assert!(words.windows(2).any(|p| p == [op, 0x31f]));
    }
}

#[test]
fn gfx12_register_basis_and_addr3_equations() {
    use agcdrv::amd::surface::tiling::{Addressing, SurfaceDesc, SurfaceLayout};
    let constants = host();
    let writer = RunWriter::new(&constants);
    let memory = Memory::default();
    let images = RenderedImages::for_host(constants.host);
    let tables = TableConverter::new(&constants, &memory, &images);
    let trace = std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some();
    for offset in [
        0x002, 0x10c, 0x10d, 0x201, 0x2f8, 0x1b3, 0x1b1, 0x1b6, 0x31b, 0x3b0,
    ] {
        for v in std::iter::once(0)
            .chain((0..32).map(|n| 1u32 << n))
            .chain([u32::MAX, 0x5a5a5a5a])
        {
            let mut pairs = vec![pair(offset, v)];
            if offset == 0x1b6 {
                pairs.push(pair(0x1b1, 0));
            }
            let words = direct(&tables, &pairs);
            let mut state = State::new();
            apply(&words, &memory, &mut state);
            assert_eq!(
                words.len(),
                writer.pairs_size(Context, &pairs).unwrap() as usize
            );
            let mut other = State::new();
            apply(&indirect(&tables, &pairs), &memory, &mut other);
            // A LOAD containing only split writes may use one unused register hole.
            for (reg, value) in state {
                assert_eq!(other.get(&reg), Some(&value), "{offset:x} -> {reg:x}");
            }
            if trace {
                println!("REG {offset} {v} {words:?}");
            }
        }
    }
    for mode in 1..=3 {
        for log2 in 0..=4 {
            let desc = SurfaceDesc {
                swizzle_mode: mode,
                width: 512,
                height: 512,
                bytes_per_element: 1 << log2,
                ..Default::default()
            };
            let layout = SurfaceLayout::with_addressing(&desc, Addressing::Gfx12).unwrap();
            if trace {
                println!("ADDR {mode} {log2} {:?}", layout.equation());
            }
        }
    }
}
