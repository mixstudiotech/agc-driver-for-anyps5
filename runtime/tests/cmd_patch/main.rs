//! Patches of host words, compared with fresh recording over plain CPU memory.

mod dma;
mod acquire;

use agcdrv::agc::target::{DmaEnd, Draw, DrawModifier, Kind, Notice, Op, Patch, Queue, ReleaseData};
use agcdrv::agc::{
    cmd::{
        packets::HostPackets,
        patch::{PatchError, Patcher, SCE_AGC_ERROR_PACKET_MISMATCH},
        regs::RunWriter,
        tables::{TableConverter, TableMemory},
        view::{PacketHeader, PacketView},
        CommandEncoder, CpParameter, DeviceConstants, HostGeneration,
    },
    ShaderRegister,
};
use agcdrv::amd::defs::{cp_gfx11::pfp, gfx10, gfx115, gfx115::enums::VGT_EVENT_TYPE as Event};
use agcdrv::gpu::agc::surface::RenderedImages;
use agcdrv::ir::RegisterBank;
use agcdrv::{ErrorKind, Result};

const VA: u64 = 0x1_1234_5000;
const NEW_VA: u64 = 0x2_8765_4000;
const GDS: u64 = 0x4_3000_0000;
const COMMAND_VA: u64 = 0x5_1000_0000;
const CX_LOAD_DWORDS: usize = pfp::LOAD_CONTEXT_REG_INDEX::WORDS as usize;

struct NoTables;

impl TableMemory for NoTables {
    fn store_pairs(&self, _: &[ShaderRegister]) -> Result<u64> {
        unreachable!("these patches don't use indirect register memory");
    }
}

fn constants() -> DeviceConstants {
    DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0x100_0000,
        graphics_tmpring_size: 0,
        gds: GDS,
        restore_slot: 0x2_0001_0000,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::new([]),
    }
}

fn encode(consts: &DeviceConstants, queue: Queue, op: Op<'_>) -> Vec<u32> {
    let host = HostPackets::new(consts);
    let mut words = vec![0; host.size(&op, queue).unwrap() as usize];
    host.write(&op, queue, &mut words).unwrap();
    words
}

fn context_load(tables: &TableConverter<'_>, address: u64) -> Vec<u32> {
    let bank = RegisterBank::Context;
    let encoder = CommandEncoder::new(tables);
    let op = Op::SetRegistersIndirect { bank, address, count: 0 };
    let queue = Queue::Graphics;
    let dwords = encoder.size(&op, queue).unwrap();
    // The LOAD, the companion slot of VGT_GS_OUT_PRIM_TYPE (D84) and room for a
    // read-modify-write of each colour slot's FDCC_CONTROL (D112).
    assert_eq!(dwords as usize, CX_LOAD_DWORDS + 3 + 8 * pfp::CONTEXT_REG_RMW::WORDS as usize);
    assert_eq!(encoder.bound(Kind::SetRegistersIndirect { bank }, queue).unwrap(), dwords);
    let mut words = vec![0; dwords as usize];
    encoder.write(&op, queue, &mut words).unwrap();
    words
}

fn patch_and_compare(
    consts: &DeviceConstants,
    patcher: &Patcher<'_>,
    queue: Queue,
    words: &mut [u32],
    patch: Patch,
    expected: Op<'_>,
) {
    // SAFETY: these patches access only the command span, with no indirect guest table.
    unsafe { patcher.apply(words, queue, COMMAND_VA, patch) }.unwrap();
    assert_eq!(words, encode(consts, queue, expected), "{patch:?}");
}

#[test]
fn cond_exec_uses_host_dword_addresses() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let skipped = encode(&consts, Queue::Graphics, Op::IndexBase(VA)).len() as u32;
    for queue in [Queue::Graphics, Queue::Compute] {
        let mut words = encode(
            &consts,
            queue,
            Op::CondExec {
                address: VA,
                dwords: 0,
            },
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::CondExecAddress(NEW_VA),
            Op::CondExec {
                address: NEW_VA,
                dwords: 0,
            },
        );
        let end = COMMAND_VA + u64::from(pfp::COND_EXEC::WORDS + skipped) * 4;
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::CondExecEnd(end),
            Op::CondExec {
                address: NEW_VA,
                dwords: skipped,
            },
        );
        let expected = words.clone();
        let packet_end = COMMAND_VA + u64::from(pfp::COND_EXEC::WORDS) * 4;
        for end in [packet_end - 4, packet_end + 2, packet_end + 0x4000 * 4] {
            assert!(patcher
                .cond_exec_set_end(&mut words, COMMAND_VA, end)
                .is_err());
            assert_eq!(words, expected);
        }
    }
}

#[test]
fn rewind_valid_and_jump_target() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let rewind = |valid| Op::Notice(Notice::Rewind { valid });
    let mut words = encode(&consts, Queue::Graphics, rewind(false));
    patch_and_compare(
        &consts,
        &patcher,
        Queue::Graphics,
        &mut words,
        Patch::Rewind(true),
        rewind(true),
    );
    patch_and_compare(
        &consts,
        &patcher,
        Queue::Graphics,
        &mut words,
        Patch::Rewind(false),
        rewind(false),
    );
    assert!(
        HostPackets::new(&consts)
            .size(&rewind(false), Queue::Compute)
            .is_err(),
        "D80 disables async recording"
    );

    for (queue, chain) in [
        (Queue::Graphics, false),
        (Queue::Graphics, true),
        (Queue::Compute, true),
    ] {
        let jump = |target, dwords| Op::Jump {
            target,
            dwords,
            chain,
            abi_control: 0,
        };
        let mut words = encode(&consts, queue, jump(VA, 8));
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::JumpTarget {
                target: NEW_VA,
                dwords: 27,
            },
            jump(NEW_VA, 27),
        );
        let expected = words.clone();
        assert!(patcher.jump_set_target(&mut words, NEW_VA + 1, 0).is_err());
        assert_eq!(words, expected);
        // The `_0300` export also sets the policy the CP fetches the target with (D92).
        let with_policy = |target, dwords, policy: u32| Op::Jump { target, dwords, chain, abi_control: policy << 28 };
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::JumpTargetPolicy { target: VA, dwords: 8, policy: 1 },
            with_policy(VA, 8, 1),
        );
        let expected = words.clone();
        assert!(patcher.jump_set_target_and_policy(&mut words, VA, 8, 4).is_err());
        assert_eq!(words, expected);
    }
}

#[test]
fn write_data_patches_memory_gds_and_register_operands() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let values = [1, 2, 3];
    let write = |dst, pfp, address, abi_control| Op::WriteData {
        dst,
        pfp,
        address,
        values: &values,
        increment: true,
        confirm: true,
        abi_control,
    };
    for (queue, compute) in [(Queue::Graphics, false), (Queue::Compute, true)] {
        let recorded_policy = 2 << 25;
        let mut words = encode(&consts, queue, write(2, false, VA, recorded_policy));
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WriteDataAddress(0x108),
            write(2, false, 0x108, recorded_policy),
        );
        // The title's new policy reaches the host packet (D92).
        let recorded_policy = 3 << 25;
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WriteDataCachePolicy(3),
            write(2, false, 0x108, recorded_policy),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WriteDataDestination {
                dst: if compute { 3 } else { 6 },
                compute,
            },
            write(3, false, 0x108, recorded_policy),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WriteDataAddress(0x22c),
            write(3, false, 0x22c, recorded_policy),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WriteDataDestination {
                dst: if compute { 2 } else { 5 },
                compute,
            },
            write(2, !compute, 0x22c, recorded_policy),
        );
    }

    let queue = Queue::Graphics;
    let sh = u64::from(RegisterBank::Shader.base());
    let write_reg = |address| Op::WriteData {
        dst: 0,
        pfp: false,
        address,
        values: &values[..1],
        increment: true,
        confirm: false,
        abi_control: 0,
    };
    let mut words = encode(&consts, queue, write_reg(sh + 0xc));
    // The merged GS user-data pointer moves from SH dword 0x82 to 0x88.
    patch_and_compare(
        &consts,
        &patcher,
        queue,
        &mut words,
        Patch::WriteDataAddress(sh + 0x82),
        write_reg(sh + 0x82),
    );
    let mut words = encode(&consts, queue, write(0, false, sh + 0xc, 0));
    patch_and_compare(
        &consts,
        &patcher,
        queue,
        &mut words,
        Patch::WriteDataDestination {
            dst: 4,
            compute: false,
        },
        write(2, false, sh + 0xc, 0),
    );
}

#[test]
fn dma_patches_memory_immediates_and_gds() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let queue = Queue::Graphics;
    let dma = |source, destination, bytes| Op::DmaData {
        pfp: false,
        source,
        destination,
        bytes,
        wait_previous: true,
        confirm: false,
        abi_control: 1 << 31,
    };
    for (source, new_source, source_arg) in [
        (DmaEnd::Memory(VA), DmaEnd::Memory(NEW_VA), NEW_VA),
        (DmaEnd::Gds(0x17), DmaEnd::Gds(0x33), 0x33),
        (
            DmaEnd::Data(0x1234),
            DmaEnd::Data(0xabcd),
            0xffff_ffff_0000_abcd,
        ),
    ] {
        for (destination, new_destination, dest_arg) in [
            (DmaEnd::Memory(VA), DmaEnd::Memory(NEW_VA), NEW_VA),
            (DmaEnd::Gds(0x44), DmaEnd::Gds(0x75), 0x75),
            (DmaEnd::Nowhere, DmaEnd::Nowhere, NEW_VA),
        ] {
            let mut words = encode(&consts, queue, dma(source, destination, 64));
            patch_and_compare(
                &consts,
                &patcher,
                queue,
                &mut words,
                Patch::DmaSource(source_arg),
                dma(new_source, destination, 64),
            );
            patch_and_compare(
                &consts,
                &patcher,
                queue,
                &mut words,
                Patch::DmaDestination(dest_arg),
                dma(new_source, new_destination, 64),
            );
        }
    }
    // A zero-byte GDS DMA can name the end of the emulated buffer.
    let mut words = encode(
        &consts,
        queue,
        dma(DmaEnd::Gds(0x20000), DmaEnd::Nowhere, 0),
    );
    patch_and_compare(
        &consts,
        &patcher,
        queue,
        &mut words,
        Patch::DmaSource(0x33),
        dma(DmaEnd::Gds(0x33), DmaEnd::Nowhere, 0),
    );
}

#[test]
fn release_patches_address_data_cache_actions_and_event() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let queue = Queue::Graphics;
    let release = |event, gcr, address, data| Op::Release {
        event,
        gcr,
        address,
        data,
        interrupt: 3,
        context: 17,
        destination: 1,
        cache_policy: 3,
    };
    let event = Event::BOTTOM_OF_PIPE_TS;
    let discard_gl2 = 0x80;
    for (initial, replaced) in [
        (ReleaseData::Value32(4), ReleaseData::Value32(0x8765_4321)),
        (
            ReleaseData::Value64(4),
            ReleaseData::Value64(0x1234_5678_8765_4321),
        ),
    ] {
        let mut words = encode(&consts, queue, release(event, 0, 0, initial));
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::ReleaseAddress(NEW_VA),
            release(event, 0, NEW_VA, initial),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::ReleaseData(0x1234_5678_8765_4321),
            release(event, 0, NEW_VA, replaced),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::ReleaseCaches(discard_gl2),
            release(event, discard_gl2, NEW_VA, replaced),
        );
        let db_flush = Event::FLUSH_AND_INV_DB_DATA_TS;
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::ReleaseEvent(db_flush),
            release(db_flush, discard_gl2, NEW_VA, replaced),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::ReleaseCaches(0),
            release(db_flush, 0, NEW_VA, replaced),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::ReleaseEvent(Event::CS_DONE),
            release(Event::CS_DONE, 0, NEW_VA, replaced),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::ReleaseCaches(discard_gl2),
            release(Event::CS_DONE, discard_gl2, NEW_VA, replaced),
        );
    }
}

#[test]
fn wait_patches_32_and_64_bit_layouts() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    for (queue, bits64, pfp) in [
        (Queue::Graphics, false, true),
        (Queue::Compute, true, false),
    ] {
        let wait = |address, function, reference, mask| Op::Wait {
            bits64,
            function,
            pfp,
            address,
            reference,
            mask,
            poll: 4,
            abi_control: 0,
        };
        let mask = 0x9876_dcba_ffff_ffff;
        let reference = 0x1234_abcd_9876_5432;
        let mut words = encode(&consts, queue, wait(VA, 3, 1, mask));
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WaitAddress(NEW_VA),
            wait(NEW_VA, 3, 1, mask),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WaitFunction(6),
            wait(NEW_VA, 6, 1, mask),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WaitReference(reference),
            wait(NEW_VA, 6, reference, mask),
        );
        patch_and_compare(
            &consts,
            &patcher,
            queue,
            &mut words,
            Patch::WaitMask(0xf00d),
            wait(NEW_VA, 6, reference, 0x9876_dcba_0000_f00d),
        );
    }
}

#[test]
fn every_parameter_and_its_capture_are_patched_together() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let queue = Queue::Graphics;
    let ops = [
        Op::IndexBase(VA),
        Op::IndexCount(17),
        Op::IndexType(1),
        Op::Instances(3),
        Op::IndirectBase {
            dispatch: false,
            address: VA,
        },
        Op::IndirectBase {
            dispatch: true,
            address: VA,
        },
        Op::Predication {
            operation: 1,
            condition: true,
            wait: true,
            address: VA,
        },
    ];
    for (parameter, op) in CpParameter::ALL.into_iter().zip(ops) {
        let fresh = encode(&consts, queue, op);
        let first = parameter.dwords() as usize;
        let mut words = fresh.clone();
        patcher.set_packet_predication(&mut words, true).unwrap();
        let mut expected = fresh.clone();
        expected[0] |= 1;
        expected[first] |= 1;
        assert_eq!(words, expected, "{parameter:?}");
        patcher.set_packet_predication(&mut words, false).unwrap();
        assert_eq!(words, fresh, "{parameter:?}");

        patcher.set_nop(&mut words).unwrap();
        let mut expected = Vec::new();
        for packet in [&fresh[..first], &fresh[first..]] {
            let mut nop = encode(
                &consts,
                queue,
                Op::Nop {
                    dwords: packet.len() as u32,
                    payload: Some(&packet[1..]),
                },
            );
            nop[0] |= packet[0] & 0xff; // as with the SDK, non-opcode header flags are preserved
            expected.extend(nop);
        }
        assert_eq!(words, expected, "{parameter:?}");
    }

    // The next packet can be an ordinary WRITE_DATA even when the first packet looks like a
    // parameter. This one has the capture shape and slot but carries unrelated data.
    let mut words = encode(&consts, queue, Op::IndexBase(VA));
    let tail = CpParameter::IndexBase.dwords() as usize;
    words[tail + 5] ^= 1;
    let original = words.clone();
    patcher.set_packet_predication(&mut words, true).unwrap();
    assert_eq!(&words[tail..], &original[tail..]);
}

#[test]
fn context_load_and_slot_are_patched_together() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let bank = RegisterBank::Context;
    let mut chunk = [ShaderRegister {
        offset: gfx10::VGT_GS_OUT_PRIM_TYPE::OFFSET / 4 - bank.base(),
        value: 3,
    }];
    let address = chunk.as_mut_ptr() as u64;
    let next = encode(&consts, Queue::Graphics, Op::Instances(3));

    for populated in [false, true] {
        let mut words = context_load(&tables, address);
        let dwords = words.len();
        words.extend(&next);
        // SAFETY: the command and its slot were recorded into this writable slice.
        let command = unsafe { patcher.command(words.as_mut_ptr()) }.unwrap();
        assert_eq!(command.len(), dwords);
        if populated {
            // SAFETY: the initialized chunk is writable and disjoint from the command.
            unsafe { patcher.indirect_add_registers(command, bank, 1) }.unwrap();
        }
        let original = words.clone();
        patcher.set_packet_predication(&mut words, true).unwrap();
        let mut expected = original.clone();
        for i in [0, CX_LOAD_DWORDS, CX_LOAD_DWORDS + 3] {
            expected[i] |= 1;
        }
        assert_eq!(words, expected);
        patcher.set_packet_predication(&mut words, false).unwrap();
        assert_eq!(words, original);

        patcher.set_nop(&mut words).unwrap();
        expected = original;
        expected[0] = 0xc003_1000;
        expected[CX_LOAD_DWORDS] = 0xc001_1000;
        assert_eq!(words, expected);
    }
}

#[test]
fn patches_reject_a_missing_or_unrelated_context_slot() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let bank = RegisterBank::Context;
    let mut chunk = [ShaderRegister {
        offset: gfx10::CB_COLOR0_BASE::OFFSET / 4 - bank.base(),
        value: 7,
    }];
    let original_pair = chunk[0];
    let original = context_load(&tables, chunk.as_mut_ptr() as u64);
    let other_register = gfx115::VGT_GS_OUT_PRIM_TYPE::OFFSET / 4
        - RegisterBank::UserConfig.base()
        + 1;
    for slot in [None, Some([0xc001_7900, other_register, 3]), Some([0xc001_1000, 1, 0])] {
        let mut invalid = original[..CX_LOAD_DWORDS].to_vec();
        if let Some(slot) = slot {
            invalid.extend(slot);
        }
        for patch in [
            Patch::Nop,
            Patch::Predicate(true),
            Patch::IndirectAddress { bank, address: NEW_VA },
            Patch::IndirectCount { bank, count: 1, add: true },
            Patch::IndirectCount { bank, count: 1, add: false },
        ] {
            let mut words = invalid.clone();
            // SAFETY: the LOAD has a writable chunk, and its count is zero for setAddress.
            let result = unsafe { patcher.apply(&mut words, Queue::Graphics, COMMAND_VA, patch) };
            assert!(matches!(result, Err(PatchError::PacketMismatch)), "{patch:?}");
            assert_eq!(words, invalid);
            assert_eq!(chunk[0], original_pair);
        }
    }
}

#[test]
fn payload_addresses_and_range_predication() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let queue = Queue::Graphics;
    let pad = encode(
        &consts,
        queue,
        Op::Nop {
            dwords: 1,
            payload: None,
        },
    );
    let mut nop = encode(
        &consts,
        queue,
        Op::Nop {
            dwords: 4,
            payload: Some(&[1, 2, 3]),
        },
    );
    assert_eq!(
        patcher
            .get_data_packet_payload_address(&mut pad.clone(), 0)
            .unwrap(),
        None
    );
    assert_eq!(
        patcher
            .get_data_packet_payload_address(&mut nop, 0)
            .unwrap(),
        Some(&mut nop[1] as *mut u32)
    );

    let regs = RunWriter::new(&consts);
    let mut range = [0xbeef; 4];
    regs.range(RegisterBank::Shader, 0xc, None, &mut range)
        .unwrap();
    let payload = patcher
        .get_data_packet_payload_address(&mut range, 1)
        .unwrap()
        .unwrap();
    assert_eq!(payload, &mut range[2] as *mut u32);
    // SAFETY: the two reserved dwords belong to this late-fill range.
    unsafe { payload.copy_from_nonoverlapping([7, 8].as_ptr(), 2) };
    let mut expected_range = [0; 4];
    regs.range(
        RegisterBank::Shader,
        0xc,
        Some(&[7, 8]),
        &mut expected_range,
    )
    .unwrap();
    assert_eq!(range, expected_range);

    let parameter = encode(&consts, queue, Op::Instances(2));
    let draw = encode(
        &consts,
        queue,
        Op::Draw {
            draw: Draw::Auto { count: 3 },
            modifier: DrawModifier::default(),
        },
    );
    let context = context_load(&tables, VA);
    let packets = [pad.as_slice(), &nop, &parameter, &context, &range, &draw];
    let mut words = packets.concat();
    let mut expected = words.clone();
    let context_start = pad.len() + nop.len() + parameter.len();
    let range_start = context_start + context.len();
    for index in [
        0,
        1,
        1 + nop.len(),
        1 + nop.len() + 2,
        context_start,
        context_start + CX_LOAD_DWORDS,
        context_start + CX_LOAD_DWORDS + 3,
        range_start,
        range_start + range.len(),
    ] {
        expected[index] |= 1;
    }
    patcher.set_range_predication(&mut words, true).unwrap();
    assert_eq!(words, expected);
    patcher.set_range_predication(&mut words, false).unwrap();
    assert_eq!(words, packets.concat());
}

#[test]
fn flip_patches_the_claim_payload_and_timestamp_as_one_command() {
    let mut consts = constants();
    consts.display_slots = 0x8_0000_0000;
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let queue = Queue::Graphics;
    let mut words = encode(&consts, queue, Op::Notice(Notice::Flip {
        video_out: 1, buffer: -2, mode: 4, argument: 42,
    }));
    let length = words.len();
    let mut starts = Vec::new();
    let mut at = 0;
    while at < length {
        starts.push(at);
        at += PacketView::new(&words[at..]).unwrap().header().dwords();
    }
    assert_eq!(starts.len(), 3);
    words.extend(encode(&consts, queue, Op::IndexBase(VA)));
    let original = words.clone();
    // SAFETY: the pointer names the whole recorded flip followed by another live command.
    assert_eq!(unsafe { patcher.command(words.as_mut_ptr()) }.unwrap().len(), length);
    patcher.set_packet_predication(&mut words, true).unwrap();
    let mut expected = original.clone();
    for &i in &starts { expected[i] |= 1; }
    assert_eq!(words, expected);
    patcher.set_packet_predication(&mut words, false).unwrap();
    assert_eq!(words, original);
    patcher.set_nop(&mut words).unwrap();
    for &i in &starts {
        assert_eq!(PacketView::new(&words[i..]).unwrap().header().opcode(), 0x10);
    }
    assert_eq!(&words[length..], &original[length..]);
}

#[test]
fn maximum_packet_cancels_with_length_preserving_nop_pad() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let queue = Queue::Graphics;
    let payload = vec![0x1234; 0x3ffd];
    let mut words = encode(
        &consts,
        queue,
        Op::WriteData {
            dst: 2,
            pfp: false,
            address: VA,
            values: &payload,
            increment: true,
            confirm: false,
            abi_control: 0,
        },
    );
    let expected = encode(
        &consts,
        queue,
        Op::Nop {
            dwords: 0x4001,
            payload: Some(&words[1..0x4000]),
        },
    );
    patcher.set_nop(&mut words).unwrap();
    assert_eq!(words, expected);
}

#[test]
fn header_mismatch_and_unsupported_branch_leave_words_intact() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let mut words = encode(
        &consts,
        Queue::Graphics,
        Op::CondExec {
            address: VA,
            dwords: 2,
        },
    );
    let initial = words.clone();
    let view = PacketView::new(words.as_slice()).unwrap();
    assert_eq!(view.header().opcode(), pfp::COND_EXEC::OPCODE);
    assert_eq!(view.header().dwords(), 5);
    assert!(!view.header().predicated());
    assert!(!view.header().compute_shader());
    assert_eq!(view.field(pfp::COND_EXEC::EXEC_COUNT).unwrap(), 2);
    // SAFETY: this initialized packet is readable.
    assert_eq!(
        unsafe { PacketHeader::read(words.as_ptr()) }.unwrap(),
        view.header()
    );

    let err = patcher.wait_set_reference(&mut words, 5).unwrap_err();
    assert_eq!(err.code(), SCE_AGC_ERROR_PACKET_MISMATCH);
    let err = patcher
        .cond_exec_set_command_address(&mut words[..4], NEW_VA)
        .unwrap_err();
    assert_eq!(err.code(), SCE_AGC_ERROR_PACKET_MISMATCH);
    assert_eq!(words, initial);
    let mut incomplete = [words.as_slice(), &[0]].concat();
    let before = incomplete.clone();
    let err = patcher
        .set_range_predication(&mut incomplete, true)
        .unwrap_err();
    assert_eq!(err.code(), SCE_AGC_ERROR_PACKET_MISMATCH);
    assert_eq!(incomplete, before);

    let errors = [
        patcher
            .branch_set_compare_address(&mut words, VA)
            .unwrap_err(),
        patcher
            .branch_set_then_target(&mut words, VA, 10)
            .unwrap_err(),
        patcher
            .branch_set_else_target(&mut words, NEW_VA, 10)
            .unwrap_err(),
    ];
    for error in errors {
        assert!(
            matches!(error, agcdrv::agc::cmd::patch::PatchError::Operand(e) if e.kind == ErrorKind::Unsupported)
        );
    }
    assert_eq!(words, initial);
}

#[test]
fn standalone_atomic_claims_patch_only_their_own_short_packet() {
    let mut consts = constants();
    consts.display_slots = 0x3000_0000;
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &images);
    let patcher = Patcher::new(&tables);
    for op in [0x08, 0x48] {
        for (address, source) in [(VA, 1), (consts.display_slots + 24, 2)] {
            let mut words = encode(&consts, Queue::Graphics, Op::AtomicMem {
                op, command: 1, address: VA, source, compare: 0, interval: 10, abi_control: 0,
            }).into_boxed_slice();
            // The ABI rejects guest atomics into private display storage. A raw short
            // packet can still reach Patcher, whose bounds must not depend on that guard.
            words[2] = address as u32;
            words[3] = (address >> 32) as u32;
            assert_eq!(words.len(), 9);
            assert_eq!(unsafe { patcher.command(words.as_mut_ptr()) }.unwrap().len(), 9);
            patcher.set_packet_predication(&mut words, true).unwrap();
            assert_eq!(words[0] & 1, 1);
            patcher.set_nop(&mut words).unwrap();
            assert_eq!(PacketView::new(words.as_ref()).unwrap().header().dwords(), 9);
        }
    }
}
