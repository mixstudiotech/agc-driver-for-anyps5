//! Offline PM4 diagnostics and replay models. All capture records are synthetic.

#[allow(dead_code)]
#[path = "../../src/bin/agc-replay/diff.rs"]
mod diff;
#[allow(dead_code)]
#[path = "../../src/bin/agc-replay/replay.rs"]
mod replay;
#[allow(dead_code)]
#[path = "../../src/bin/agc-replay/state.rs"]
mod state;

use agcdrv::agc::cmd::tables::{TableConverter, TableMemory};
use agcdrv::agc::cmd::{CommandEncoder, HostGeneration};
use agcdrv::agc::diag::validate::{FindingKind, Packets, Validator};
use agcdrv::agc::diag::{
    BufferState, CallDetail, CallRecord, CapturedOp, Cursor, Event, PatchRecord, Record, SubmittedBuffer,
};
use agcdrv::agc::target::{Draw, DrawModifier, Op, Patch, Queue};
use agcdrv::agc::{header, CommandBuffer, ShaderRegister};
use agcdrv::amd::defs::{
    cp_gfx11::pfp,
    gfx115,
    host_map::{Bank, Class, Register},
    pkt3, sid,
};
use agcdrv::gpu::agc::{shadow::ShadowedRanges, Generation, NOP_PAD};
use agcdrv::gpu::agc::surface::RenderedImages;
use agcdrv::ir::RegisterBank;
use replay::{Call, Frames, OfflineMemory, Replay, ReplayMemory};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

impl CountingAllocator {
    fn count() {
        ALLOCATIONS.with(|allocations| {
            if let Some(count) = allocations.get() {
                allocations.set(Some(count + 1));
            }
        });
    }
}

// SAFETY: performs the allocation operation using the same inputs as System.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::count();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        Self::count();
        unsafe { System.realloc(pointer, layout, size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn command_encoder_words_validate_without_allocating() {
    let user_data_ps = (gfx115::SPI_SHADER_USER_DATA_PS_0::OFFSET - sid::SI_SH_REG_OFFSET) / 4;
    let user_data_cs = (gfx115::COMPUTE_USER_DATA_0::OFFSET - sid::SI_SH_REG_OFFSET) / 4;
    let pairs = [ShaderRegister { offset: user_data_ps, value: 0x0102_0304 }];
    for host in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let constants = OfflineMemory::default().constants(host).unwrap();
        let memory = ReplayMemory::default();
        let rendered = RenderedImages::default();
        let tables = TableConverter::new(&constants, &memory, &rendered);
        let encoder = CommandEncoder::new(&tables);
        let mut words = [0; 64];
        let bottom = words.as_mut_ptr();
        let mut buffer = CommandBuffer {
            bottom,
            top: words.as_mut_ptr_range().end,
            cursor_up: bottom,
            cursor_down: std::ptr::null_mut(),
            callback: None,
            user_data: std::ptr::null_mut(),
            reserved_dw: 0,
        };
        let graphics = [
            Op::Nop { dwords: 1, payload: None },
            Op::SetRegisters { bank: RegisterBank::Shader, offset: user_data_ps, count: 1, values: Some(&[7]) },
            Op::SetRegistersIndirect { bank: RegisterBank::Shader, address: pairs.as_ptr() as u64, count: 1 },
            Op::IndexType(0),
        ];
        let compute = [
            Op::SetRegisters { bank: RegisterBank::Shader, offset: user_data_cs, count: 1, values: Some(&[17]) },
            Op::Dispatch { groups: [1, 2, 3], modifier: 0 },
        ];
        for (queue, ops) in [(Queue::Graphics, graphics.as_slice()), (Queue::Compute, compute.as_slice())] {
            buffer.cursor_up = bottom;
            let mut dwords = 0;
            for op in ops {
                dwords += encoder.size(op, queue).unwrap() as usize;
                // SAFETY: the test's buffer is live and its indirect pairs are readable.
                unsafe { encoder.record(&mut buffer, queue, op, "synthetic") }.unwrap();
            }
            ALLOCATIONS.with(|count| count.set(Some(0)));
            let findings = Validator::new(host).validate(&words[..dwords], queue);
            let allocations = ALLOCATIONS.with(|count| count.replace(None));
            assert!(findings.is_empty(), "{host:?} {queue:?}: {findings:?}");
            assert_eq!(allocations, Some(0));
        }
    }
}

#[test]
fn malformed_packets_report_kind_opcode_and_offset() {
    use FindingKind::*;
    let validator = Validator::new(HostGeneration::Gfx115);
    let set = header(pkt3::SET_CONTEXT_REG, 3, 0).unwrap();
    let load = header(pfp::LOAD_CONTEXT_REG_INDEX::OPCODE, 5, 0).unwrap();
    let ib = header(pfp::INDIRECT_BUFFER::OPCODE, 4, 0).unwrap();
    let cond = header(pfp::COND_EXEC::OPCODE, 5, 0).unwrap();
    let shadow = ShadowedRanges::of(Generation::of(agcdrv::TargetIsa::Gfx115).unwrap());
    let unshadowed_cx = (0..Bank::Context.dwords())
        .find(|&dword| {
            HostGeneration::Gfx115.register_map().name(Register { bank: Bank::Context, dword: dword as u16 }).is_some()
                && !shadow.restores(RegisterBank::Context, dword)
        })
        .unwrap();
    let cases: &[(FindingKind, Option<u32>, Queue, &[u32])] = &[
        (InvalidHeader, None, Queue::Graphics, &[0]),
        (PacketOverrun, Some(pkt3::SET_CONTEXT_REG), Queue::Graphics, &[set, 0]),
        (
            InvalidPacketLength,
            Some(pkt3::SET_CONTEXT_REG),
            Queue::Graphics,
            &[header(pkt3::SET_CONTEXT_REG, 2, 0).unwrap(), 0],
        ),
        (WrongEngine, Some(0xff), Queue::Graphics, &[header(0xff, 2, 0).unwrap(), 0]),
        (WrongEngine, Some(pkt3::PFP_SYNC_ME), Queue::Compute, &[header(pkt3::PFP_SYNC_ME, 2, 0).unwrap(), 0]),
        (UnshadowedRegister, Some(pkt3::SET_CONTEXT_REG), Queue::Graphics, &[set, unshadowed_cx, 1]),
        (UnmappedRegister, Some(pkt3::SET_CONTEXT_REG), Queue::Graphics, &[set, 0xffff, 1]),
        (InvalidLoadAddress, Some(pfp::LOAD_CONTEXT_REG_INDEX::OPCODE), Queue::Graphics, &[load, 0, 0, 0, 1]),
        (InvalidLoadAddress, Some(pfp::LOAD_CONTEXT_REG_INDEX::OPCODE), Queue::Graphics, &[load, 0x2002, 0, 0, 1]),
        (InvalidIbTarget, Some(pfp::INDIRECT_BUFFER::OPCODE), Queue::Graphics, &[ib, 0, 0, 1]),
        (InvalidIbTarget, Some(pfp::INDIRECT_BUFFER::OPCODE), Queue::Graphics, &[ib, 0x2002, 0, 1]),
        (
            ChainNotLast,
            Some(pfp::INDIRECT_BUFFER::OPCODE),
            Queue::Graphics,
            &[ib, 0x2000, 0, pfp::INDIRECT_BUFFER::CHAIN.field.put(1) | 1, NOP_PAD],
        ),
        (CondExecOverrun, Some(pfp::COND_EXEC::OPCODE), Queue::Graphics, &[cond, 0x2000, 0, 0, 2, NOP_PAD]),
    ];
    for &(kind, opcode, queue, bad) in cases {
        let words = [&[NOP_PAD], bad].concat();
        let findings = validator.validate(&words, queue);
        let finding = findings
            .iter()
            .find(|finding| finding.kind == kind)
            .unwrap_or_else(|| panic!("missing {kind:?} in {findings:?}"));
        assert_eq!((finding.offset, finding.opcode), (1, opcode));
        if kind == UnshadowedRegister {
            assert_eq!(finding.register, Some((RegisterBank::Context, unshadowed_cx)));
        }
    }
    assert!(validator.validate_fragment(&[cond, 0x2000, 0, 0, 2], Queue::Graphics).is_empty());
    assert!(validator.validate(&[cond, 0x2000, 0, 0, 1, NOP_PAD], Queue::Graphics).is_empty());
}

#[test]
fn generated_drop_hole_accepts_zero_only() {
    let host = HostGeneration::Gfx115;
    let map = host.register_map();
    let bank = Bank::UserConfig;
    let hole = (0..bank.dwords())
        .find(|&dword| {
            map.bank(bank).holes.contains(dword)
                && map.get(bank, dword).is_some_and(|entry| entry.class() == Class::Drop)
        })
        .unwrap();
    let validator = Validator::new(host);
    let set = header(pkt3::SET_UCONFIG_REG, 3, 0).unwrap();
    assert!(validator.validate(&[set, hole, 0], Queue::Graphics).is_empty());
    assert!(validator
        .validate(&[set, hole, 1], Queue::Graphics)
        .iter()
        .any(|finding| finding.kind == FindingKind::UnmappedRegister));
}

fn call(sequence: u64, address: u64, dwords: u32, op: Op<'_>) -> Record {
    let before = Cursor { bottom: 0x2000, top: 0x3000, up: address, down: 0, reserved_dwords: 0 };
    let after = Cursor { up: address + u64::from(dwords) * 4, ..before };
    Record {
        sequence,
        thread_id: 0,
        frame: 0,
        event: Event::Call(CallRecord {
            function: "synthetic".into(),
            queue: Queue::Graphics,
            buffer: Some(BufferState { object: 1, before, after }),
            address,
            dwords,
            returned_packet: Some(address),
            encoded: true,
            crc32: None,
            op: Some(CapturedOp::new(&op)),
            detail: CallDetail::Emit,
            indirect: None,
        }),
    }
}

#[test]
fn submission_matches_live_addresses_in_buffer_order() {
    let data = 0x2000;
    let base = call(1, data, 3, Op::IndexBase(0x1000));
    let draw = call(2, data + 24, 3, Op::Draw { draw: Draw::Auto { count: 3 }, modifier: DrawModifier::default() });
    let nop = call(3, data + 12, 3, Op::Nop { dwords: 3, payload: None });
    let overwritten = call(5, data, 3, Op::Nop { dwords: 3, payload: None });
    let host = HostGeneration::Gfx115;
    let constants = OfflineMemory::default().constants(host).unwrap();
    let memory = ReplayMemory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&constants, &memory, &rendered);
    let mut replay = Replay::new(&tables, &memory);
    for record in [&base, &draw, &nop] {
        assert!(replay.call(&Call::of(record).unwrap()).error.is_none());
    }
    let submitted = SubmittedBuffer { address: data, dwords: 9 };
    let matched = replay.submitted(submitted);
    assert_eq!(matched.missing_dwords, 0);
    assert_eq!(matched.calls.iter().map(|call| call.sequence).collect::<Vec<_>>(), [1, 3, 2]);
    assert_eq!(replay.words(matched.calls[0].location).len(), 10);
    let partial = replay.submitted(SubmittedBuffer { address: data + 4, dwords: 7 });
    assert_eq!(partial.missing_dwords, 4);
    assert_eq!(partial.calls[0].sequence, 3);
    let patch = PatchRecord {
        function: "synthetic predicate patch".into(),
        packet: data + 24,
        arguments: vec![1],
        operation: Some(Patch::Predicate(true)),
        range_end: None,
        applied: true,
        indirect: None,
        guest_input: None,
        companion: None,
    };
    let (location, _) = replay.patch(&patch).unwrap().unwrap();
    let packet = Packets::new(replay.words(location)).next().unwrap().unwrap_or_else(|error| panic!("{error}"));
    assert!(packet.header.predicated());
    assert!(replay.call(&Call::of(&overwritten).unwrap()).error.is_none());
    assert_eq!(replay.submitted(submitted).calls[0].sequence, 5);
}

#[test]
fn state_applies_set_and_load_in_packet_order() {
    use pfp::LOAD_SH_REG_INDEX as Load;
    let memory = ReplayMemory::default();
    let pairs = [ShaderRegister { offset: 0xc, value: 17 }, ShaderRegister { offset: 0xd, value: 23 }];
    let address = memory.store_pairs(&pairs).unwrap();
    let set = [header(pkt3::SET_SH_REG_INDEX, 4, 0).unwrap(), 0x1000_000b, 11, 13];
    let mut load = [header(Load::OPCODE, 5, 0).unwrap(), address as u32, (address >> 32) as u32, 0, 0];
    Load::DATA_FORMAT.set(&mut load, Load::enums::data_format::OFFSET_AND_DATA);
    Load::NUM_DWORDS.set(&mut load, 2);
    let words = [set.as_slice(), &load].concat();
    let mut registers = state::Registers::default();
    for packet in Packets::new(&words) {
        assert!(registers.apply(packet.unwrap(), &memory, &Default::default()));
    }
    assert_eq!(registers.values[&(RegisterBank::Shader, 0xb)], 11);
    assert_eq!(registers.values[&(RegisterBank::Shader, 0xc)], 17);
    assert_eq!(registers.values[&(RegisterBank::Shader, 0xd)], 23);
    Load::NUM_DWORDS.set(&mut load, 3);
    assert!(!registers.apply(Packets::new(&load).next().unwrap().unwrap(), &memory, &Default::default()));
}

#[cfg(all(windows, feature = "wddm"))]
#[test]
fn legacy_patched_load_keeps_host_format_and_appended_prefix() {
    use agcdrv::agc::diag::IndirectTable;
    let constants = OfflineMemory::default().constants(HostGeneration::Gfx115).unwrap();
    let memory = ReplayMemory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&constants, &memory, &rendered);
    let mut replay = Replay::new(&tables, &memory);
    let bank = RegisterBank::Context;
    let address = 0x2_3150_0000;
    let record = call(1, 0x2200, 8, Op::SetRegistersIndirect { bank, address, count: 0 });
    let location = replay.call(&Call::of(&record).unwrap()).location.unwrap();
    let patch = |first, offset, value| PatchRecord {
        function: "append".into(), packet: 0x2200, arguments: vec![1], range_end: None, applied: true,
        operation: Some(Patch::IndirectCount { bank, count: 1, add: true }),
        indirect: Some(IndirectTable { bank, address, first, count: 1, entries: Some(vec![ShaderRegister { offset, value }]) }),
        guest_input: None, companion: None,
    };
    let color = patch(0, 0x31c, 0x860a);
    let z = patch(1, 0x10, 0x8000_0183);
    replay.patch(&color).unwrap().unwrap();
    replay.patch(&z).unwrap().unwrap();
    let mut state = state::Registers::default();
    for packet in Packets::new(replay.words(location)) {
        assert!(state.apply(packet.unwrap(), &memory, &Default::default()));
    }
    assert_eq!(state.values[&(bank, 0x31c)], 0x860a);
    assert_eq!(state.values[&(bank, 0x10)], 0x8000_0183);
    assert_eq!((replay.restored_tables, replay.missing_companions), (2, 2));
    assert!(replay.patch(&z).unwrap().is_err(), "reject a tail starting at the wrong pair");

    let mut replacement = color;
    replacement.operation = Some(Patch::IndirectAddress { bank, address: address + 0x100 });
    // The driver may have moved the published host pairs to an internal copy.
    let host = replacement.indirect.as_mut().unwrap();
    host.address = address + 0x200;
    host.count = 2;
    host.entries.as_mut().unwrap().push(ShaderRegister { offset: 0x10, value: 0x8000_0181 });
    replacement.companion = Some(replay.words(location)[5..].to_vec());
    replay.patch(&replacement).unwrap().unwrap();
    let load = Packets::new(replay.words(location)).next().unwrap().unwrap().load_registers().unwrap();
    assert_eq!(load.address, address + 0x200);
    assert_eq!(memory.with_words(load.address, 4, |words| words[3]), Some(0x8000_0181));
    assert_eq!(replay.missing_companions, 2);
}

#[test]
fn crc_and_saved_words_distinguish_changes_and_missing_output() {
    let words = [header(pkt3::NOP, 2, 0).unwrap(), 0];
    let mut record = call(10, 0x2000, 2, Op::Nop { dwords: 2, payload: None });
    let Event::Call(source) = &mut record.event else { unreachable!() };
    let expected = crc32fast::hash(&words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>());
    source.crc32 = Some(expected);
    let consts = OfflineMemory::default().constants(HostGeneration::Gfx115).unwrap();
    let memory = ReplayMemory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let mut replay = Replay::new(&tables, &memory);
    let recorded = replay.call(&Call::of(&record).unwrap());
    assert!(recorded.error.is_none());
    let replayed = replay.words(recorded.location.unwrap());
    assert_eq!(diff::WordCrc::compare(Some(expected), Some(replayed)), Some((expected, Some(expected))));
    assert_ne!(diff::WordCrc::compare(Some(expected), Some(&[words[0], 1])), Some((expected, Some(expected))));
    assert_eq!(diff::WordCrc::compare(Some(expected), None), Some((expected, None)));
    assert_eq!(diff::WordCrc::compare(None, Some(replayed)), None);

    let mut saved = b"AGC-REPLAY-WORDS 1\n".to_vec();
    diff::WordFile::append(&mut saved, 3, 10, Some(replayed)).unwrap();
    diff::WordFile::append(&mut saved, 3, 11, None).unwrap();
    diff::WordFile::append(&mut saved, 3, 12, Some(&[])).unwrap();
    diff::WordFile::append(&mut saved, 4, 13, Some(replayed)).unwrap();
    let baseline = diff::WordFile::read(saved.as_slice(), &Frames::parse(Some("3..4")).unwrap()).unwrap();
    assert_eq!(baseline.len(), 3);
    assert_eq!(baseline[&(3, 10, None)].words.as_deref(), Some(replayed));
    assert_eq!(baseline[&(3, 11, None)].words, None);
    assert_eq!(baseline[&(3, 12, None)].words, Some(Vec::new()));
}
