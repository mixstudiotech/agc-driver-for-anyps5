use super::*;
use crate::agc::target::{DmaEnd, Draw, DrawModifier, MarkerKind, Notice, ReleaseData};

#[test]
fn round_trip() {
    let words = [0x1234_5678, 0xaabb_ccdd];
    let pairs = [
        ShaderRegister {
            offset: 0x20c,
            value: words[0],
        },
        ShaderRegister {
            offset: 0x20d,
            value: words[1],
        },
    ];
    let address = 0x12_3456_7800;
    let bank = RegisterBank::Shader;
    let cursor = Cursor {
        bottom: address,
        top: address + 256,
        up: address + 24,
        down: 0,
        reserved_dwords: 4,
    };
    let buffer = BufferState {
        object: address - 64,
        before: cursor,
        after: Cursor {
            up: cursor.up + 32,
            ..cursor
        },
    };
    let make_call = |op, detail| {
        Event::Call(CallRecord {
            function: "sceAgcExample".into(),
            queue: Queue::Compute,
            buffer: Some(buffer),
            address,
            dwords: 8,
            returned_packet: Some(address),
            encoded: true,
            crc32: Some(0x1234_abcd),
            op,
            detail,
            indirect: None,
        })
    };

    let mut ops = vec![
        Op::Nop {
            dwords: 3,
            payload: Some(&words),
        },
        Op::Nop {
            dwords: 1,
            payload: Some(&[]),
        },
        Op::SetRegisters {
            bank,
            offset: 0x20c,
            count: 2,
            values: Some(&words),
        },
        Op::SetRegisters {
            bank: RegisterBank::Context,
            offset: 6,
            count: 2,
            values: None,
        },
        Op::SetRegisterPairs {
            bank: RegisterBank::UserConfig,
            pairs: &pairs,
        },
        Op::SetRegistersIndirect {
            bank,
            address,
            count: 11,
        },
        Op::Marker {
            text: Some(b"a\0\xffb"),
            color: 0xabcdef,
            kind: MarkerKind::Push,
        },
        Op::Marker {
            text: None,
            color: 0,
            kind: MarkerKind::Pop,
        },
        Op::LodStats {
            address,
            bytes: 512,
        },
        Op::Notice(Notice::Flip {
            video_out: 6,
            buffer: -1,
            mode: 2,
            argument: -900,
        }),
        Op::Notice(Notice::WaitFlipDone {
            video_out: 6,
            buffer: 3,
        }),
        Op::Notice(Notice::ResetQueue {
            operation: 2,
            state: 1,
        }),
        Op::Notice(Notice::ContextState {
            operation: 3,
            dwords: 5,
        }),
        Op::Notice(Notice::Rewind { valid: true }),
        Op::Acquire {
            pfp: true,
            cb_db: 8,
            gcr: 9,
            ranged: false,
            base: address,
            size: u64::MAX,
            poll: 2,
        },
        Op::Event { event: 24, address },
        Op::WriteData {
            dst: 5,
            pfp: true,
            address,
            values: &words,
            increment: false,
            confirm: true,
            abi_control: 17,
        },
        Op::CopyData {
            src: 1,
            dst: 2,
            pfp: false,
            source: address,
            destination: address + 8,
            item64: true,
            confirm: false,
            abi_control: 29,
        },
        Op::DmaData {
            pfp: true,
            source: DmaEnd::Data(17),
            destination: DmaEnd::Gds(16),
            bytes: 128,
            wait_previous: true,
            confirm: false,
            abi_control: 18,
        },
        Op::DmaData {
            pfp: false,
            source: DmaEnd::Memory(address),
            destination: DmaEnd::Nowhere,
            bytes: 8,
            wait_previous: false,
            confirm: true,
            abi_control: 19,
        },
        Op::AtomicMem {
            op: 3,
            command: 2,
            address,
            source: 4,
            compare: 5,
            interval: 6,
            abi_control: 7,
        },
        Op::Wait {
            bits64: true,
            function: 6,
            pfp: false,
            address,
            reference: 0x1_2222_3333,
            mask: 0x1_4444_5555,
            poll: 16,
            abi_control: 4,
        },
        Op::CondWrite {
            function: 4,
            poll: address,
            reference: 1,
            mask: 3,
            address: address + 4,
            value: 9,
        },
        Op::Semaphore {
            address,
            signal: true,
            set_one: false,
            abi_control: 7,
        },
        Op::SyncParser,
        Op::Jump {
            target: address,
            dwords: 513,
            chain: true,
            abi_control: 12,
        },
        Op::CondExec {
            address,
            dwords: 100,
        },
        Op::IndexBase(address),
        Op::IndexCount(103),
        Op::IndexType(1),
        Op::Instances(9),
        Op::IndirectBase {
            dispatch: true,
            address,
        },
        Op::Predication {
            operation: 5,
            condition: false,
            wait: true,
            address,
        },
        Op::Dispatch {
            groups: [1, 2, 3],
            modifier: 0x9009,
        },
        Op::DispatchIndirect {
            address,
            offset: 16,
            modifier: 0x12,
        },
    ];
    for data in [
        ReleaseData::None,
        ReleaseData::Value32(11),
        ReleaseData::Value64(address),
        ReleaseData::Timestamp,
        ReleaseData::Gds {
            offset: 2,
            dwords: 7,
        },
    ] {
        ops.push(Op::Release {
            event: 5,
            gcr: 129,
            address,
            data,
            interrupt: 3,
            context: 8,
            destination: 2,
            cache_policy: 1,
        });
    }
    let modifier = DrawModifier {
        vertex_offset: Some(1),
        instance_offset: None,
        draw_index: Some(3),
        user_vgprs: true,
        fuse: false,
    };
    for draw in [
        Draw::Indexed { count: 9, address },
        Draw::IndexedOffset {
            offset: 6,
            count: 5,
        },
        Draw::Auto { count: 12 },
        Draw::Indirect {
            indexed: false,
            offset: 4,
        },
        Draw::IndirectMulti {
            indexed: true,
            offset: 8,
            count: 6,
            count_address: address,
            stride: 12,
        },
    ] {
        ops.push(Op::Draw { draw, modifier });
    }

    let mut events: Vec<_> = ops
        .iter()
        .map(|op| make_call(Some(CapturedOp::new(op)), CallDetail::Emit))
        .collect();
    let blob = BlobRef {
        address,
        bytes: 17,
        sha256: Some([0x34; 32]),
    };
    let registers = ShaderRegisters {
        sh: Some(pairs.to_vec()),
        cx: Some(Vec::new()),
        specials: None,
    };
    events.extend([
        make_call(
            None,
            CallDetail::Reserve {
                operation: 3,
                dwords: 22,
            },
        ),
        make_call(
            Some(CapturedOp::new(&ops[0])),
            CallDetail::NopData {
                data: address,
                bytes: 8,
            },
        ),
        make_call(
            None,
            CallDetail::RenderingWait {
                cursor: address,
                capacity: 10,
                mode: 1,
            },
        ),
        make_call(
            None,
            CallDetail::UserData {
                async_compute: 1,
                value: 88,
                data: address,
                bytes: 4,
                payload: Some(b"name".to_vec()),
            },
        ),
        Event::CallbackEnter(CallbackEnter {
            function: "sceAgcExample".into(),
            buffer: buffer.object,
            cursor,
            callback: address + 4,
            user_data: address + 8,
            dwords: 45,
        }),
        Event::CallbackExit(CallbackExit {
            enter_sequence: Some(17),
            buffer: buffer.object,
            cursor: buffer.after,
            grown: true,
        }),
        Event::Patch(PatchRecord {
            function: "sceAgcSetShRegIndirectPatchAddRegisters".into(),
            packet: address + 32,
            arguments: vec![2],
            operation: Some(Patch::IndirectCount {
                bank,
                count: 2,
                add: true,
            }),
            range_end: None,
            applied: true,
            guest_input: None,
            companion: Some(vec![0xc0011000, 0, 0]),
            indirect: Some(IndirectTable {
                bank,
                address,
                first: 4,
                count: 2,
                entries: Some(pairs.to_vec()),
            }),
        }),
        Event::Patch(PatchRecord {
            function: "sceAgcSetRangePredication".into(),
            packet: address,
            arguments: vec![1],
            operation: None,
            range_end: Some(address + 8),
            applied: true,
            indirect: None,
            guest_input: None,
            companion: None,
        }),
        Event::Submit(SubmitRecord {
            function: "sceAgcDriverSubmitMultiAcbs".into(),
            queue: Some(0x21),
            flags: 0,
            supported: true,
            buffers: vec![
                SubmittedBuffer {
                    address,
                    dwords: 70,
                },
                SubmittedBuffer {
                    address: address + 16,
                    dwords: 45,
                },
            ],
        }),
        Event::Shader(ShaderRecord {
            function: "sceAgcCreateShader".into(),
            object: address - 128,
            kind: 1,
            header: Some(blob),
            program: blob,
            before: registers.clone(),
            after: ShaderRegisters {
                sh: Some(pairs[..1].to_vec()),
                ..registers
            },
        }),
        Event::Flip(FlipRecord::Request {
            video_out: 4,
            buffer: -1,
            mode: 7,
            argument: -69,
            limited: true,
        }),
        Event::Flip(FlipRecord::AddEqEvent {
            queue: -5,
            id: 7,
            user_data: address,
        }),
        Event::Memory(MemoryRecord {
            operation: Mapping::MapImport,
            address,
            bytes: 65536,
            protection: Some(3),
        }),
        Event::Frame(FrameRecord { flip_count: 5 }),
    ]);
    let records: Vec<_> = events
        .into_iter()
        .enumerate()
        .map(|(index, event)| Record {
            sequence: index as u64 + 1000,
            thread_id: 11 + (index % 2) as u64,
            frame: index as u64 / 9,
            event,
        })
        .collect();

    let mut bytes = Vec::new();
    Record::write_header(&mut bytes).unwrap();
    for record in &records {
        assert!(record.append(&mut bytes));
    }
    let replay = CaptureReader::new(bytes.as_slice())
        .unwrap()
        .collect::<io::Result<Vec<_>>>()
        .unwrap();
    assert_eq!(records, replay);
}
