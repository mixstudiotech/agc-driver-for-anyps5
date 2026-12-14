//! Word-level tests for the no-record encoder. Addresses are literals; no GPU is opened.

mod dma;

use agcdrv::agc::cmd::{packets::HostPackets, CpParameter, DeviceConstants, DisplaySlot, HostGeneration};
use agcdrv::agc::target::{DmaEnd, Draw, DrawModifier, MarkerKind, Notice, Op, Queue, ReleaseData};
use agcdrv::ir::RegisterBank;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

const VA: u64 = 0x0000_0001_1234_5000;
const RESTORE: u64 = 0x0000_0002_0001_0000;
const DISPLAY: u64 = 0x0000_0003_2000_0000;
const GDS: u64 = 0x0000_0004_3000_0000;
const PUSHED: u64 = 0x0000_0002_1234_7000;
const BOTTOM_OF_PIPE: u32 = 0x28;
const CS_PARTIAL_FLUSH: u32 = 0x07;
const UNWRITTEN: u32 = 0xdeaf_baad;

const UC_COPY: [u32; 9] = [0xc000_4200, 0, 0xc005_5000, 0xe030_0001, 0x1240_9000, 2, 0x1234_9000, 2, 32];
const CX_COPY: [u32; 9] = [0xc000_4200, 0, 0xc005_5000, 0xe030_0001, 0x1240_1000, 2, 0x1234_1000, 2, 32];
const SH_COPY: [u32; 9] = [0xc000_4200, 0, 0xc005_5000, 0xe030_0001, 0x1240_0020, 2, 0x1234_0020, 2, 0xa00];
const UC_LOAD: [u32; 5] = [0xc003_5e00, 0x1234_9000, 2, 0, 1];
const CX_LOAD: [u32; 5] = [0xc003_6100, 0x1234_1000, 2, 0, 1];
const SH_LOAD: [u32; 5] = [0xc003_5f00, 0x1234_0000, 2, 9, 1];
const CS_LOAD: [u32; 5] = [0xc003_5f00, 0x1234_0000, 2, 0x240, 4];

fn constants(host: HostGeneration) -> DeviceConstants {
    let save = [0xc000_4200, 0, 0xc005_5000, 0xe030_0001, 0x1234_1000, 2, 0x1234_6000, 2, 32];
    let reload = [0xc000_4200, 0, 0xc005_5000, 0xe030_0001, 0x1234_6000, 2, 0x1234_1000, 2, 32];
    let flag = |value| [0xc003_3700, 0x0010_0500, PUSHED as u32, (PUSHED >> 32) as u32, value];
    let clear = [CX_COPY.as_slice(), &CX_LOAD].concat();
    let push = [save.as_slice(), &flag(1)].concat();
    let pop = [reload.as_slice(), &CX_LOAD, &flag(0)].concat();
    let push_clear = [push.as_slice(), &clear].concat();
    DeviceConstants {
        host,
        shader_engines: 2,
        null_pixel_program: 0x100_0000,
        graphics_tmpring_size: 0,
        gds: GDS,
        restore_slot: RESTORE,
        display_slots: DISPLAY,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: [clear.into(), push.into(), pop.into(), push_clear.into()],
        reset_registers: match host {
            HostGeneration::Gfx115 => [UC_COPY.as_slice(), &CX_COPY, &SH_COPY, &UC_LOAD, &CX_LOAD, &SH_LOAD, &CS_LOAD]
                .concat()
                .into(),
            HostGeneration::Gfx12 => Box::new([
                0xc000_4200, 0, 0xc003_6400, 0x1240_9000, 2, 0, 1,
                0xc000_4200, 0, 0xc003_9f00, 0x1240_1000, 2, 0, 1,
                0xc000_4200, 0, 0xc003_6300, 0x1240_0024, 2, 9, 1,
                0xc000_4200, 0, 0xc003_6302, 0x1240_0900, 2, 0x240, 4,
            ]),
        },
    }
}

fn encode(host: &HostPackets<'_>, queue: Queue, op: Op<'_>) -> Vec<u32> {
    let len = host.size(&op, queue).unwrap_or_else(|err| panic!("size {op:?}: {err}")) as usize;
    let mut words = vec![UNWRITTEN; len];
    host.write(&op, queue, &mut words).unwrap_or_else(|err| panic!("write {op:?}: {err}"));
    assert!(words.iter().all(|&word| word != UNWRITTEN), "{op:?}");
    let mut remaining = words.as_slice();
    while let [header, ..] = remaining {
        assert_eq!(header >> 30, 3, "{op:?}: {header:#010x}");
        let count = if *header == 0xffff_1000 { 1 } else { ((header >> 16) & 0x3fff) as usize + 2 };
        assert!(count <= remaining.len(), "{op:?}: {header:#010x} consumes {count} of {} dwords", remaining.len());
        remaining = &remaining[count..];
    }
    words
}

fn acquire(pfp: bool, cb_db: u32) -> Op<'static> {
    Op::Acquire { pfp, cb_db, gcr: 0x8000, ranged: true, base: VA, size: 128, poll: 400 }
}

fn release(event: u32, data: ReleaseData) -> Op<'static> {
    Op::Release { event, gcr: 0x200, address: VA, data, interrupt: 0, context: 0x298, destination: 0, cache_policy: 3 }
}

fn wait(bits64: bool, pfp: bool) -> Op<'static> {
    Op::Wait {
        bits64,
        function: 3,
        pfp,
        address: VA,
        reference: 0x1234_5678,
        mask: u64::MAX,
        poll: 4,
        abi_control: 1 << 31,
    }
}

fn semaphore(signal: bool, set_one: bool) -> Op<'static> {
    Op::Semaphore { address: VA, signal, set_one, abi_control: 0 }
}

fn reset(operation: u32) -> Op<'static> {
    Op::Notice(Notice::ResetQueue { operation, state: 0 })
}

fn draw(draw: Draw) -> Op<'static> {
    Op::Draw { draw, modifier: DrawModifier::default() }
}

#[test]
fn every_command_uses_its_footprint() {
    use Queue::{Any, Compute, Graphics};
    let cases = [
        (Any, Op::Nop { dwords: 1, payload: None }),
        (Any, Op::Nop { dwords: 0x4001, payload: None }),
        (Graphics, Op::Marker { text: Some(b"five!"), color: 0xaa, kind: MarkerKind::Push }),
        (Compute, Op::Marker { text: None, color: 0, kind: MarkerKind::Pop }),
        (Graphics, Op::LodStats { address: VA, bytes: 160 }),
        (Graphics, Op::Notice(Notice::Flip { video_out: 1, buffer: 2, mode: 0, argument: -1 })),
        (Compute, Op::Notice(Notice::Flip { video_out: 1, buffer: 2, mode: 0, argument: -1 })),
        (Graphics, Op::Notice(Notice::WaitFlipDone { video_out: 1, buffer: 2 })),
        (Compute, Op::Notice(Notice::WaitFlipDone { video_out: 1, buffer: 2 })),
        (Graphics, reset(0xfff)),
        (Compute, reset(0x1c2)),
        (Graphics, reset(0)),
        (Graphics, Op::Notice(Notice::ContextState { operation: 3, dwords: 32 })),
        (Graphics, Op::Notice(Notice::Rewind { valid: false })),
        (Graphics, acquire(true, 0)),
        (Compute, acquire(false, 0)),
        (Graphics, acquire(true, 1 << 25)),
        (Graphics, acquire(false, 1 << 26)),
        (Graphics, acquire(false, 3 << 25)),
        (Any, release(BOTTOM_OF_PIPE, ReleaseData::None)),
        (Any, release(BOTTOM_OF_PIPE, ReleaseData::Value32(0x22))),
        (Any, release(BOTTOM_OF_PIPE, ReleaseData::Value64(VA))),
        (Any, release(BOTTOM_OF_PIPE, ReleaseData::Timestamp)),
        (Graphics, release(BOTTOM_OF_PIPE, ReleaseData::Gds { offset: 1, dwords: 0 })),
        (Graphics, Op::Event { event: 0x39, address: VA }),
        (Graphics, Op::Event { event: 0x16, address: 0 }),
        (Compute, Op::Event { event: CS_PARTIAL_FLUSH, address: 0 }),
        (
            Compute,
            Op::WriteData {
                dst: 2,
                pfp: false,
                address: VA,
                values: &[1, 2],
                increment: true,
                confirm: true,
                abi_control: 0,
            },
        ),
        (
            Graphics,
            Op::CopyData {
                src: 5,
                dst: 2,
                pfp: true,
                source: 0x44,
                destination: VA,
                item64: false,
                confirm: true,
                abi_control: 0,
            },
        ),
        (
            Graphics,
            Op::DmaData {
                pfp: true,
                source: DmaEnd::Memory(VA),
                destination: DmaEnd::Gds(16),
                bytes: 32,
                wait_previous: true,
                confirm: true,
                abi_control: 1 << 31,
            },
        ),
        (
            Compute,
            Op::DmaData {
                pfp: false,
                source: DmaEnd::Gds(16),
                destination: DmaEnd::Nowhere,
                bytes: 32,
                wait_previous: false,
                confirm: false,
                abi_control: 0,
            },
        ),
        (Any, Op::AtomicMem { op: 0x70, command: 0, address: VA, source: 1, compare: 0, interval: 4, abi_control: 0 }),
        (Graphics, wait(false, true)),
        (Compute, wait(true, false)),
        (Any, Op::CondWrite { function: 3, poll: VA, reference: 7, mask: u32::MAX, address: VA + 64, value: 8 }),
        (Any, semaphore(true, true)),
        (Graphics, semaphore(true, false)),
        (Compute, semaphore(true, false)),
        (Any, semaphore(false, false)),
        (Graphics, Op::SyncParser),
        (Compute, Op::SyncParser),
        (Graphics, Op::Jump { target: VA, dwords: 11, chain: false, abi_control: 0 }),
        (Compute, Op::Jump { target: VA, dwords: 11, chain: true, abi_control: 0 }),
        (Graphics, Op::CondExec { address: VA, dwords: 0x3fff }),
        (Graphics, Op::IndexBase(VA)),
        (Graphics, Op::IndexCount(3)),
        (Graphics, Op::IndexType(1)),
        (Graphics, Op::Instances(7)),
        (Graphics, Op::IndirectBase { dispatch: true, address: VA }),
        (Graphics, Op::IndirectBase { dispatch: false, address: VA }),
        (Graphics, Op::Predication { operation: 3, condition: true, wait: false, address: VA }),
        (Graphics, draw(Draw::Indexed { count: 3, address: VA })),
        (Graphics, draw(Draw::IndexedOffset { offset: 8, count: 3 })),
        (Graphics, draw(Draw::Auto { count: 4 })),
        (Graphics, draw(Draw::Indirect { indexed: false, offset: 20 })),
        (Graphics, draw(Draw::Indirect { indexed: true, offset: 24 })),
        (Graphics, draw(Draw::IndirectMulti { indexed: false, offset: 28, count: 2, count_address: 0, stride: 16 })),
        (Graphics, draw(Draw::IndirectMulti { indexed: true, offset: 32, count: 2, count_address: VA, stride: 20 })),
        (Any, Op::Dispatch { groups: [1, 2, 3], modifier: 0x8041 }),
        (Compute, Op::DispatchIndirect { address: VA, offset: 0, modifier: 0x41 }),
        (Graphics, Op::DispatchIndirect { address: 0, offset: 80, modifier: 0x41 }),
    ];
    for generation in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let consts = constants(generation);
        let host = HostPackets::new(&consts);
        for (queue, op) in cases {
            let words = encode(&host, queue, op);
            let mut output = [0; 0x4001];
            let output = &mut output[..words.len()];
            let ((size, write), allocations) =
                CountAllocations::run(|| (host.size(&op, queue), host.write(&op, queue, output)));
            assert_eq!(size.unwrap() as usize, words.len());
            write.unwrap();
            assert_eq!(output, words, "{op:?}");
            assert_eq!(allocations, 0, "{op:?}");
        }
    }
}

#[test]
fn payload_layout_and_d72_fixed_lengths() {
    let consts = constants(HostGeneration::Gfx115);
    let host = HostPackets::new(&consts);

    // RADV ac_emit_cp_write_data and ac_emit_cp_wait_mem (Core::waitForEvent).
    assert_eq!(
        encode(&host, Queue::Any, Op::Nop { dwords: 10, payload: Some(&[1, 2]) }),
        [0xc008_1000, 1, 2, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        encode(&host, Queue::Graphics, Op::Marker { text: Some(b"five!"), color: 0xaa, kind: MarkerKind::Push }),
        [0xc002_102c, 0xaa, 0x6576_6966, 0x21]
    );
    assert_eq!(
        encode(&host, Queue::Graphics, Op::LodStats { address: VA, bytes: 160 }),
        [0xc003_1000, 0x1234_5000, 1, 160, agcdrv::agc::cmd::lod_stats::MARKER]
    );
    assert_eq!(
        encode(
            &host,
            Queue::Graphics,
            Op::WriteData {
                dst: 2,
                pfp: true,
                address: VA,
                values: &[0xcafe],
                increment: true,
                confirm: true,
                abi_control: 0,
            }
        ),
        [0xc003_3700, 0x4010_0500, 0x1234_5000, 1, 0xcafe]
    );
    assert_eq!(
        encode(&host, Queue::Graphics, wait(false, false)),
        // Memory space, function 3 and the kNoalloc poll (D103).
        [0xc005_3c00, 0x0400_0013, 0x1234_5000, 1, 0x1234_5678, 0xffff_ffff, 4]
    );

    // PAL BuildAcquireMemInternal, with the requested RB stall and a whole-range GCR.
    assert_eq!(
        encode(&host, Queue::Graphics, acquire(false, 1 << 6)),
        [0xc006_5800, 0x8000_0040, 0xffff_ffff, 0x00ff_ffff, 0, 0, 10, 0x8000]
    );
    assert_eq!(encode(&host, Queue::Compute, acquire(false, 0)), [0xc006_5800, 0, 0xffff_ffff, 0xff, 0, 0, 10, 0x8000]);
    // D83: the SDK records a draw command buffer's CB/DB writeback through the queue-neutral
    // release (kWritebackInvalidateDbData, 0x2b); the event passes through as on graphics.
    assert_eq!(
        encode(&host, Queue::Any, release(0x2b, ReleaseData::Value64(1))),
        encode(&host, Queue::Graphics, release(0x2b, ReleaseData::Value64(1)))
    );
    // PAL BuildReleaseMemInternal with a confirmed label write.
    assert_eq!(
        encode(&host, Queue::Any, release(BOTTOM_OF_PIPE, ReleaseData::Value32(0x77))),
        [0xc006_4900, 0x0620_0528, 0x2300_0000, 0x1234_5000, 1, 0x77, 0, 0]
    );

    // RADV ac_emit_cp_indirect_buffer. The caller pads a chain's four dwords to eight.
    assert_eq!(
        encode(&host, Queue::Graphics, Op::Jump { target: VA, dwords: 9, chain: false, abi_control: 0 }),
        [0xc002_3f00, 0x1234_5000, 1, 9]
    );
    for queue in [Queue::Graphics, Queue::Compute] {
        assert_eq!(
            encode(&host, queue, Op::Jump { target: VA, dwords: 9, chain: true, abi_control: 0 }),
            [0xc002_3f00, 0x1234_5000, 1, 0x0090_0009]
        );
    }
}

#[test]
fn draw_dispatch_and_memory_words() {
    let consts = constants(HostGeneration::Gfx115);
    let host = HostPackets::new(&consts);

    // RADV radv_cs_emit_draw_packet, radv_cs_emit_draw_indexed_packet and PAL BuildDrawIndexOffset2.
    assert_eq!(encode(&host, Queue::Graphics, draw(Draw::Auto { count: 4 })), [0xc001_2d00, 4, 2]);
    assert_eq!(
        encode(&host, Queue::Graphics, draw(Draw::Indexed { count: 4, address: VA })),
        [0xc004_2700, 4, 0x1234_5000, 1, 4, 0]
    );
    assert_eq!(
        encode(&host, Queue::Graphics, draw(Draw::IndexedOffset { offset: 8, count: 4 })),
        [0xc003_3500, 12, 8, 4, 0]
    );
    // RADV radv_cs_emit_indirect_draw_packet: the host user-data bank offsets, not byte addresses.
    let modifier = DrawModifier {
        vertex_offset: Some(0x8c),
        instance_offset: Some(0x8d),
        draw_index: Some(0x8e),
        user_vgprs: true,
        fuse: false,
    };
    assert_eq!(
        encode(
            &host,
            Queue::Graphics,
            Op::Draw {
                draw: Draw::IndirectMulti { indexed: true, offset: 8, count: 12, count_address: VA, stride: 24 },
                modifier,
            }
        ),
        [0xc008_3800, 8, 0x8c, 0x8d, 0xc800_008e, 12, 0x1234_5000, 1, 24, 0]
    );

    // RADV radv_emit_dispatch_packets sets SHADER_TYPE on both and omits SET_BASE on MEC.
    assert_eq!(
        encode(&host, Queue::Any, Op::Dispatch { groups: [1, 2, 3], modifier: 0x8000 }),
        [0xc003_1502, 1, 2, 3, 0x8041]
    );
    assert_eq!(
        encode(&host, Queue::Compute, Op::DispatchIndirect { address: VA, offset: 4, modifier: 0x8000 }),
        [0xc002_1602, 0x1234_5004, 1, 0x8045]
    );
    assert_eq!(
        encode(&host, Queue::Graphics, Op::DispatchIndirect { address: 0, offset: 4, modifier: 0x8000 }),
        [0xc001_1602, 4, 0x8045]
    );

    // PAL BuildDmaData, BuildCopyData and BuildWriteDataInternal, using memory for guest GDS.
    assert_eq!(
        encode(
            &host,
            Queue::Graphics,
            Op::DmaData {
                pfp: true,
                source: DmaEnd::Gds(16),
                destination: DmaEnd::Gds(32),
                bytes: 8,
                wait_previous: true,
                confirm: true, // Raw SDK kDisable, as the ABI puts it in Op.
                abi_control: 1 << 31,
            }
        ),
        [0xc005_5000, 0xe030_0001, 0x3000_0010, 4, 0x3000_0020, 4, 0xc000_0008]
    );
    assert_eq!(
        encode(
            &host,
            Queue::Compute,
            Op::CopyData {
                src: 3,
                dst: 3,
                pfp: false,
                source: 4,
                destination: 8,
                item64: true,
                confirm: true,
                abi_control: 0,
            }
        ),
        [0xc004_4000, 0x0011_0202, 0x3000_0010, 4, 0x3000_0020, 4]
    );
    assert_eq!(
        encode(
            &host,
            Queue::Compute,
            Op::WriteData {
                dst: 3,
                pfp: false,
                address: 4,
                values: &[3, 5],
                increment: false,
                confirm: true,
                abi_control: 0,
            }
        ),
        [0xc004_3700, 0x0011_0500, 0x3000_0010, 4, 3, 5]
    );
}

#[test]
fn title_cache_policies_reach_the_gfx115_packet_fields() {
    // PAL ME/PFP/MEC packet headers, with different policies on the source and destination.
    const CACHE: u32 = 3 << 25;
    const SOURCE_CACHE: u32 = 3 << 13;
    const IB_CACHE: u32 = 3 << 28;
    const STREAM: u32 = 1;
    const NOALLOC: u32 = 2;
    const BYPASS: u32 = 3;

    for generation in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let consts = constants(generation);
        let host = HostPackets::new(&consts);
        for (queue, pfp, chain) in [(Queue::Graphics, true, false), (Queue::Graphics, false, true), (Queue::Compute, false, true)] {
            let cases = [
                (Op::WriteData { dst: 2, pfp, address: VA, values: &[3], increment: true, confirm: true, abi_control: BYPASS << 25 },
                    1, CACHE, BYPASS << 25),
                (Op::AtomicMem { op: 0x4f, command: 0, address: VA, source: 1, compare: 0, interval: 0, abi_control: NOALLOC << 25 },
                    1, CACHE, NOALLOC << 25),
                (Op::CopyData { src: 2, dst: 2, pfp, source: VA, destination: VA + 4, item64: false, confirm: true,
                    abi_control: STREAM << 13 | BYPASS << 25 }, 1, SOURCE_CACHE | CACHE, STREAM << 13 | BYPASS << 25),
                (Op::DmaData { pfp, source: DmaEnd::Memory(VA), destination: DmaEnd::Memory(VA + 4), bytes: 4,
                    wait_previous: false, confirm: false, abi_control: NOALLOC << 13 | STREAM << 25 | 1 << 31 },
                    1, SOURCE_CACHE | CACHE, NOALLOC << 13 | STREAM << 25),
                // A GDS end is the driver's stand-in memory: the title's policy for it is dropped.
                (Op::DmaData { pfp, source: DmaEnd::Gds(16), destination: DmaEnd::Memory(VA), bytes: 4,
                    wait_previous: true, confirm: false, abi_control: BYPASS << 13 | STREAM << 25 },
                    1, SOURCE_CACHE | CACHE, STREAM << 25),
                (Op::DmaData { pfp, source: DmaEnd::Data(0), destination: DmaEnd::Gds(16), bytes: 4,
                    wait_previous: true, confirm: false, abi_control: NOALLOC << 13 | BYPASS << 25 },
                    1, SOURCE_CACHE | CACHE, NOALLOC << 13),
                (Op::CopyData { src: 3, dst: 2, pfp, source: 4, destination: VA, item64: false, confirm: true,
                    abi_control: BYPASS << 13 | STREAM << 25 }, 1, SOURCE_CACHE | CACHE, STREAM << 25),
                (release(BOTTOM_OF_PIPE, ReleaseData::Value32(3)), 1, CACHE, BYPASS << 25),
                // A wait polls with kNoalloc whatever the title asked for (D103).
                (Op::Wait { bits64: false, function: 3, pfp, address: VA, reference: 1, mask: 0xff, poll: 4, abi_control: STREAM << 25 },
                    1, CACHE, NOALLOC << 25),
                (Op::Wait { bits64: true, function: 3, pfp, address: VA, reference: 1, mask: 0xff, poll: 4, abi_control: NOALLOC << 25 },
                    1, CACHE, NOALLOC << 25),
                (Op::Jump { target: VA, dwords: 9, chain, abi_control: NOALLOC << 28 }, 3, IB_CACHE, NOALLOC << 28),
            ];
            for (op, word, mask, policy) in cases {
                let expected = if generation == HostGeneration::Gfx115 { policy } else { 0 };
                assert_eq!(encode(&host, queue, op)[word] & mask, expected, "{generation:?} {queue:?} {op:?}");
            }
        }
    }
}

/// PLAN §12: a release never asks the hardware for an interrupt. Its own write is recorded as
/// without one; a guest interrupt adds two releases after it, which write the context and then
/// the GPU clock to the interrupt block.
#[test]
fn a_release_publishes_its_interrupt_after_its_own_write() {
    use agcdrv::agc::cmd::InterruptBlock;
    use agcdrv::amd::defs::cp_gfx11::meg::RELEASE_MEM as R;
    use R::enums::data_sel as Data;
    const BLOCK: u64 = 0x0000_0005_4000_0040;
    let address = |words: &[u32]| u64::from(words[3]) | u64::from(words[4]) << 32;
    for generation in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let mut consts = constants(generation);
        consts.interrupts = BLOCK;
        let host = HostPackets::new(&consts);
        for queue in [Queue::Any, Queue::Graphics, Queue::Compute] {
            for selector in 0..=4 {
                let release = |data| Op::Release { event: BOTTOM_OF_PIPE, gcr: 0, address: VA, data,
                    interrupt: selector, context: 0x298, destination: 0, cache_policy: 0 };
                let labeled = encode(&host, queue, release(ReleaseData::Value64(0x7654_3210_fedc_ba98)));
                assert_eq!(labeled[3..7], [VA as u32, (VA >> 32) as u32, 0xfedc_ba98, 0x7654_3210]);
                assert_eq!((R::INT_SEL.get(&labeled), labeled[7]), (3, 0));
                let bare = encode(&host, queue, release(ReleaseData::None));
                assert_eq!((R::DATA_SEL.get(&bare), R::INT_SEL.get(&bare), bare[7]), (0, 0, 0));
                for words in [labeled, bare] {
                    if !matches!(selector, 1 | 2 | 4) {
                        assert_eq!(words.len(), 8, "{queue:?} selector {selector}");
                        continue;
                    }
                    let [_, context, stamp] = words.chunks_exact(8).collect::<Vec<_>>()[..] else {
                        panic!("{queue:?} selector {selector}: {} dwords", words.len());
                    };
                    assert_eq!((address(context), context[5], context[6]), (BLOCK + InterruptBlock::CONTEXT, 0x298, 0));
                    assert_eq!((R::DATA_SEL.get(context), R::INT_SEL.get(context), context[7]), (Data::SEND_32_BIT_LOW, 3, 0));
                    assert_eq!(address(stamp), BLOCK + InterruptBlock::STAMP);
                    assert_eq!((R::DATA_SEL.get(stamp), R::INT_SEL.get(stamp), stamp[7]), (Data::SEND_GPU_CLOCK_COUNTER, 3, 0));
                }
            }
        }
    }
}

#[test]
fn cp_parameter_packets_and_restore_addresses() {
    let consts = constants(HostGeneration::Gfx115);
    let host = HostPackets::new(&consts);
    // PAL BuildIndexBase, BuildIndexBufferSize, BuildSetOneUConfigReg, BuildNumInstances,
    // BuildSetBase and BuildSetPredication. The WRITE_DATA body is the parameter (D75/D76).
    let cases: [(Op<'_>, CpParameter, u32, &[u32]); 7] = [
        (Op::IndexBase(VA), CpParameter::IndexBase, 10, &[0xc001_2600, 0x1234_5000, 1]),
        (Op::IndexCount(3), CpParameter::IndexCount, 8, &[0xc000_1300, 3]),
        (Op::IndexType(1), CpParameter::IndexType, 10, &[0xc001_7a00, 0x2000_0243, 1]),
        (Op::Instances(3), CpParameter::Instances, 8, &[0xc000_2f00, 3]),
        (
            Op::IndirectBase { dispatch: false, address: VA },
            CpParameter::DrawBase,
            12,
            &[0xc002_1100, 1, 0x1234_5000, 1],
        ),
        (
            Op::IndirectBase { dispatch: true, address: VA },
            CpParameter::DispatchBase,
            12,
            &[0xc002_1102, 1, 0x1234_5000, 1],
        ),
        (
            Op::Predication { operation: 1, condition: true, wait: true, address: VA },
            CpParameter::Predication,
            12,
            &[0xc002_2000, 0x0001_1100, 0x1234_5000, 1],
        ),
    ];
    for ((op, parameter, length, expected), slot_lo) in cases.into_iter().zip([
        0x0001_0000,
        0x0001_000c,
        0x0001_0014,
        0x0001_0020,
        0x0001_0028,
        0x0001_0038,
        0x0001_0048,
    ]) {
        assert_eq!(host.size(&op, Queue::Graphics).unwrap(), length);
        assert_eq!(consts.restore(parameter), 2u64 << 32 | u64::from(slot_lo));
        let words = encode(&host, Queue::Graphics, op);
        let (parameter, capture) = words.split_at(expected.len());
        assert_eq!(parameter, expected);
        assert_eq!(capture[0] & 1, parameter[0] & 1, "both headers start unpredicated before Patch");
        let capture_header = match length {
            8 => 0xc004_3700,
            10 => 0xc005_3700,
            12 => 0xc006_3700,
            _ => unreachable!(),
        };
        assert_eq!(capture[..4], [capture_header, 0x0010_0500, slot_lo, 2]);
        assert_eq!(&capture[4..], parameter);
    }
}

#[test]
fn display_slot_and_context_sequences() {
    let consts = constants(HostGeneration::Gfx115);
    let host = HostPackets::new(&consts);

    // Atomic slot claim, confirmed payload write, EOP timestamp and reuse wait.
    let flip =
        Op::Notice(Notice::Flip { video_out: 2, buffer: 3, mode: 0x82, argument: 0xfedc_ba98_7654_3210u64 as i64 });
    assert_eq!(consts.display_slot(2, 3), Some(DISPLAY + 0x460));
    assert_eq!(
        encode(&host, Queue::Graphics, flip),
        [
            0xc007_1e00,
            0x0000_0108,
            0x2000_0478,
            3,
            DisplaySlot::BUSY,
            0,
            DisplaySlot::FREE,
            0,
            10,
            0xc005_3700,
            0x0010_0500,
            0x2000_0464,
            3,
            0x82,
            0x7654_3210,
            0xfedc_ba98,
            0xc006_4900,
            0x0020_0504,
            0x6300_0000,
            0x2000_0470,
            3,
            0,
            0,
            0,
        ]
    );
    let wait_flip = Op::Notice(Notice::WaitFlipDone { video_out: 2, buffer: 3 });
    assert_eq!(
        encode(&host, Queue::Graphics, wait_flip),
        [0xc007_9300, 0x13, 0x2000_0478, 3, DisplaySlot::FREE, 0, 0xffff_ffff, 0xffff_ffff, 10]
    );

    for (operation, expected) in consts.context_ops.iter().enumerate() {
        let op = Op::Notice(Notice::ContextState { operation: operation as u32, dwords: 0 });
        assert_eq!(encode(&host, Queue::Graphics, op), expected.as_ref());
    }
    assert_eq!(encode(&host, Queue::Graphics, reset(1)), [CX_COPY.as_slice(), &CX_LOAD].concat());
    assert_eq!(encode(&host, Queue::Graphics, reset(2)), [SH_COPY.as_slice(), &SH_LOAD, &CS_LOAD].concat());
    assert_eq!(encode(&host, Queue::Graphics, reset(4)), [UC_COPY.as_slice(), &UC_LOAD].concat());
    // PAL BuildLoadShRegsIndex from the immutable defaults, with the compute shader type.
    assert_eq!(encode(&host, Queue::Compute, reset(2)), [0xc003_6302, 0x1240_0900, 2, 0x240, 4]);
    assert_eq!(encode(&host, Queue::Graphics, reset(1 << 3)), encode(&host, Queue::Graphics, Op::Instances(1)));
    assert_eq!(
        encode(&host, Queue::Graphics, reset(1 << 4)),
        [
            encode(&host, Queue::Graphics, Op::IndexBase(0)),
            encode(&host, Queue::Graphics, Op::IndexCount(0)),
            encode(&host, Queue::Graphics, Op::IndexType(0)),
        ]
        .concat()
    );
    assert_eq!(
        encode(&host, Queue::Graphics, reset(1 << 5)),
        [
            encode(&host, Queue::Graphics, Op::IndirectBase { dispatch: false, address: 0 }),
            encode(&host, Queue::Graphics, Op::IndirectBase { dispatch: true, address: 0 }),
        ]
        .concat()
    );
    // RADV ac_emit_cp_cond_exec: skip the host Pop footprint when pushed is zero.
    let pop = &consts.context_ops[2];
    let words = encode(&host, Queue::Graphics, reset(1 << 10));
    assert_eq!(words[..7], [0xc000_4200, 0, 0xc003_2200, 0x1234_7000, 2, 0, pop.len() as u32]);
    assert_eq!(&words[7..], pop.as_ref());
}

#[test]
fn engine_common_words_and_semaphore_sequences() {
    let consts = constants(HostGeneration::Gfx115);
    let host = HostPackets::new(&consts);
    let mut cs_done = release(0x2f, ReleaseData::Value32(0x77));
    if let Op::Release { ref mut gcr, .. } = cs_done {
        *gcr = 0;
    }
    // D79. Cb forms have no PFP engine selection, PWS or MEC offload bits.
    let cases = [
        Op::Nop { dwords: 4, payload: Some(&[3]) },
        release(BOTTOM_OF_PIPE, ReleaseData::Timestamp),
        cs_done,
        Op::CondWrite { function: 3, poll: VA, reference: 7, mask: u32::MAX, address: VA + 64, value: 8 },
        Op::Dispatch { groups: [1, 2, 3], modifier: 0x8041 },
        semaphore(true, true),
    ];
    for op in cases {
        let common = encode(&host, Queue::Any, op);
        assert_eq!(common, encode(&host, Queue::Graphics, op));
        assert_eq!(common, encode(&host, Queue::Compute, op));
    }
    assert_eq!(encode(&host, Queue::Any, cs_done)[1], 0x0600_062f);

    // D79: gfx11 has no MEM_SEMAPHORE. A wait is a WAIT_REG_MEM64 for a nonzero counter and
    // an atomic subtraction; an increment a flush and an atomic addition; set-one an
    // end-of-pipe write of one.
    use agcdrv::amd::defs::cp_gfx11::{meg::{ATOMIC_MEM, RELEASE_MEM}, pfp::WAIT_REG_MEM64};
    let opcodes = |words: &[u32]| -> Vec<u32> {
        let (mut at, mut found) = (0, Vec::new());
        while at < words.len() {
            found.push(words[at] >> 8 & 0xff);
            at += (words[at] >> 16 & 0x3fff) as usize + 2;
        }
        found
    };
    let atomic = |words: &[u32]| -> (u32, [u32; 4]) {
        let packet = &words[words.len() - ATOMIC_MEM::WORDS as usize..];
        (packet[1] & 0xff, [packet[2], packet[3], packet[4], packet[5]])
    };
    let counter = [VA as u32, (VA >> 32) as u32, 1, 0];
    for queue in [Queue::Graphics, Queue::Compute] {
        let wait = encode(&host, queue, semaphore(false, false));
        assert_eq!(opcodes(&wait), [WAIT_REG_MEM64::OPCODE, ATOMIC_MEM::OPCODE]);
        assert_eq!(atomic(&wait), (0x70, counter), "GL2 ATOMIC_SUB_64 of one");
        let increment = encode(&host, queue, semaphore(true, false));
        assert_eq!(opcodes(&increment).last(), Some(&ATOMIC_MEM::OPCODE));
        assert_eq!(atomic(&increment), (0x6f, counter), "GL2 ATOMIC_ADD_64 of one");
        let set = encode(&host, queue, semaphore(true, true));
        assert_eq!(opcodes(&set), [RELEASE_MEM::OPCODE]);
        assert_eq!(set[3..7], counter);
    }
    let misaligned = Op::Semaphore { address: VA + 4, signal: true, set_one: false, abi_control: 0 };
    assert!(host.size(&misaligned, Queue::Graphics).is_err());

    // RADV emit_begin_query/emit_end_query: a four-dword PIXEL_PIPE_STAT_DUMP.
    assert_eq!(
        encode(&host, Queue::Graphics, Op::Event { event: 0x39, address: VA }),
        [0xc002_4600, 0x139, 0x1234_5000, 1]
    );
    // PAL BuildNonSampleEventWrite keeps this non-timestamp flush at two dwords on gfx11.5.
    assert_eq!(encode(&host, Queue::Graphics, Op::Event { event: 0x16, address: 0 }), [0xc000_4600, 0x16]);
}

#[test]
fn rejects_unrepresentable_packets_and_wrong_footprints() {
    let mut consts = constants(HostGeneration::Gfx115);
    consts.context_ops[2] = CX_LOAD.into();
    let host = HostPackets::new(&consts);
    let cases = [
        (Queue::Graphics, Op::SetRegisters { bank: RegisterBank::Context, offset: 0, count: 1, values: Some(&[0]) }),
        (Queue::Any, Op::SetRegisterPairs { bank: RegisterBank::Shader, pairs: &[] }),
        (Queue::Graphics, Op::SetRegistersIndirect { bank: RegisterBank::Context, address: VA, count: 1 }),
        (Queue::Compute, Op::Notice(Notice::Rewind { valid: true })),
        (Queue::Any, Op::SyncParser),
        (Queue::Compute, Op::Jump { target: VA, dwords: 4, chain: false, abi_control: 0 }),
        (Queue::Graphics, Op::CondExec { address: VA, dwords: 0x4000 }),
        (Queue::Graphics, Op::Notice(Notice::Flip { video_out: 0, buffer: -3, mode: 0, argument: 0 })),
        (Queue::Graphics, reset(1 << 10)),
        (Queue::Compute, acquire(false, 1 << 25)),
        (Queue::Any, acquire(false, 1 << 26)),
        (Queue::Any, release(BOTTOM_OF_PIPE, ReleaseData::Gds { offset: 0, dwords: 1 })),
    ];
    for (queue, op) in cases {
        let size = host.size(&op, queue).unwrap_err();
        let write = host.write(&op, queue, &mut [0; 32]).unwrap_err();
        assert_eq!(size.message, write.message, "{op:?}");
    }
    let nop = Op::Nop { dwords: 2, payload: None };
    assert!(host.write(&nop, Queue::Any, &mut [0; 1]).is_err());
    assert!(host.write(&nop, Queue::Any, &mut [0; 3]).is_err());
}

struct CountAllocations;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

impl CountAllocations {
    fn run<T>(encode: impl FnOnce() -> T) -> (T, usize) {
        ALLOCATIONS.with(|count| {
            count.set(Some(0));
            let result = encode();
            (result, count.replace(None).unwrap())
        })
    }

    fn count() {
        let _ = ALLOCATIONS.try_with(|count| {
            if let Some(used) = count.get() {
                count.set(Some(used + 1));
            }
        });
    }
}

// SAFETY: all pointers and layouts are passed directly to the system allocator.
unsafe impl GlobalAlloc for CountAllocations {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::count();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        Self::count();
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountAllocations = CountAllocations;

#[test]
fn render_backend_flush_acquire() {
    let consts = constants(HostGeneration::Gfx115);
    let host = HostPackets::new(&consts);
    // RADV ac_emit_cp_release_mem_pws + ac_emit_cp_acquire_mem_pws (the gfx11 path of
    // gfx10_cs_emit_cache_flush): the flush event carries GL2_WB and SEQ, the PFP waits for it.
    let release = |event: u32| [0xc006_4900, 0x8060_0500 | event, 0, 0, 0, 0, 0, 0];
    let wait = [0xc006_5800, 0x0002_2000, 0xffff_ffff, 0x01ff_ffff, 0, 0, 0x8000_0000, 0];
    // Colour only: FLUSH_AND_INV_CB_META first, then FLUSH_AND_INV_CB_DATA_TS.
    let mut cb = vec![0xc002_1080, 0x4143_5131, 1, 22, 0xc000_4600, 0x2e];
    cb.extend(release(0x2d));
    cb.extend(wait);
    assert_eq!(encode(&host, Queue::Graphics, acquire(true, 1 << 25)), cb);
    // Depth, alone or with colour: CACHE_FLUSH_AND_INV_TS_EVENT (gfx11 cannot flush DB meta alone).
    let both: Vec<u32> = [0xc002_1080, 0x4143_5131, 0, 20].into_iter().chain(release(0x14)).chain(wait).collect();
    assert_eq!(encode(&host, Queue::Graphics, acquire(true, 1 << 26)), both);
    assert_eq!(encode(&host, Queue::Graphics, acquire(true, 3 << 25)), both);
}

/// PLAN §15: a breadcrumb writes the command's address to the word of the engine the command
/// was recorded for and to the two words of the command's page, the second at the bottom of
/// the pipe. On the graphics queue the dispatches before it end first.
#[test]
fn a_breadcrumb_writes_its_commands_address_to_its_engines_word_and_its_pages() {
    const WORDS: u64 = 0x0000_0002_0000_1000;
    const COMMAND: u64 = 0x1234_5678_9abc;
    let mut consts = constants(HostGeneration::Gfx115);
    consts.breadcrumbs = WORDS;
    let host = HostPackets::new(&consts);
    // Behind the engines' words, two words for each 4 KiB page of 256 MiB of command memory.
    assert_eq!(HostPackets::breadcrumb_page(COMMAND), 64 + 0x6789 * 16);
    assert_eq!(HostPackets::breadcrumb_page(COMMAND + 0xfff - 0xabc), HostPackets::breadcrumb_page(COMMAND));
    assert_eq!(HostPackets::breadcrumb_page(COMMAND + 0x1000), HostPackets::breadcrumb_page(COMMAND) + 16);
    assert_eq!(HostPackets::BREADCRUMB_BYTES, 64 + (16 << 16));
    let page = WORDS + HostPackets::breadcrumb_page(COMMAND);
    for (queue, offset) in [(Queue::Graphics, 0), (Queue::Compute, 8), (Queue::Any, 16)] {
        assert_eq!(HostPackets::breadcrumb_word(queue), offset);
        let mut words = vec![UNWRITTEN; HostPackets::breadcrumb_dwords(queue) as usize];
        host.breadcrumb(queue, COMMAND, &mut words).unwrap();
        let mut rest = &words[..];
        if queue == Queue::Graphics {
            assert_eq!(rest[..2], [0xc000_4600, 0x0000_0407], "an EVENT_WRITE of CS_PARTIAL_FLUSH");
            rest = &rest[2..];
        }
        assert_eq!(rest.len(), 20, "{queue:?}");
        for (packet, target) in [(&rest[..6], WORDS + offset), (&rest[6..12], page)] {
            assert_eq!(packet[0] & !1, 0xc004_3700, "{queue:?}: a WRITE_DATA of two dwords");
            assert_eq!(u64::from(packet[2]) | u64::from(packet[3]) << 32, target, "{queue:?}");
            assert_eq!(packet[4..], [0x5678_9abc, 0x1234], "{queue:?}");
        }
        let release = &rest[12..];
        assert_eq!(release[0], 0xc006_4900, "{queue:?}: a RELEASE_MEM");
        assert_eq!(release[1] & 0x3f, 0x28, "{queue:?}: at the bottom of the pipe");
        assert_eq!(u64::from(release[3]) | u64::from(release[4]) << 32, page + 8, "{queue:?}");
        assert_eq!(release[5..7], [0x5678_9abc, 0x1234], "{queue:?}");
    }
}
