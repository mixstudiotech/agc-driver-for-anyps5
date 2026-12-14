//! Offline SDK-style zero count, segment change, address patch and append.
use super::*;
use agcdrv::agc::{
    cmd::CommandEncoder,
    target::{Op, Queue},
    CommandBuffer, Writer,
};
use std::ffi::c_void;

mod linear;

unsafe extern "sysv64" fn exhausted(_: *mut CommandBuffer, _: u32, _: *mut c_void) -> bool {
    false
}

struct Segment {
    data: Vec<u32>,
    cb: CommandBuffer,
}

impl Segment {
    fn new(payload: usize, prefix: usize) -> Self {
        let mut data = vec![0xfeedbeef; payload + 16];
        let bottom = data.as_mut_ptr();
        let top = bottom.wrapping_add(data.len());
        let cb = CommandBuffer {
            bottom,
            top,
            cursor_up: bottom.wrapping_add(prefix),
            cursor_down: top,
            callback: Some(exhausted),
            user_data: std::ptr::null_mut(),
            reserved_dw: 16,
        };
        Self { data, cb }
    }

    fn record(&mut self, encoder: &CommandEncoder<'_>, bank: RegisterBank) -> usize {
        self.emit(encoder, Op::SetRegistersIndirect { bank, address: 0, count: 0 })
    }

    fn emit(&mut self, encoder: &CommandEncoder<'_>, op: Op<'_>) -> usize {
        let before = self.cb.cursor_up;
        // SAFETY: data owns the complete segment and this call has exclusive access.
        let packet = unsafe { encoder.record(&mut self.cb, Queue::Graphics, &op, "test") }.unwrap();
        assert_eq!(packet, before);
        (self.cb.cursor_up as usize - before as usize) / 4
    }
}

fn on_hosts(mut test: impl FnMut(&TableConverter<'_>, &Memory)) {
    for host in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let config = DeviceConstants { host, ..constants() };
        let memory = Memory::default();
        let images = RenderedImages::for_host(host);
        let tables = TableConverter::new(&config, &memory, &images).with_offline_ring_model();
        test(&tables, &memory);
    }
}

// The queue stub is an IB1. SDK RingBuffer::submit links each successor
// with JumpMode::kChain. Only the suffix call may consume a return address.
#[test]
fn graphics_stub_and_segment_rollover_preserve_the_primary_level() {
    use agcdrv::agc::cmd::packets::HostPackets;
    use agcdrv::gpu::agc::queue::host::{BatchPolicy, HostQueue, Stub};
    use agcdrv::gpu::agc::{packet_dwords, NOP_PAD};
    use agcdrv::residency;
    use std::time::Instant;

    for host in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let config = DeviceConstants {
            host,
            ..constants()
        };
        let memory = Memory::default();
        let images = RenderedImages::for_host(host);
        let tables = TableConverter::new(&config, &memory, &images).with_offline_ring_model();
        let packets = HostPackets::new(&config);
        let mut segment = Segment::new(302, 0);
        let load = segment.record(&CommandEncoder::new(&tables), Context);
        let mut pairs = [pair(GS_OUT_PRIM, 2), CX_PAIR];
        let patch = Patcher::new(&tables);
        // SAFETY: both the segment and the private chunk are writable and live.
        unsafe {
            patch
                .indirect_set_address(
                    &mut segment.data[..load],
                    Context,
                    pairs.as_mut_ptr() as u64,
                )
                .unwrap();
            patch
                .indirect_add_registers(&mut segment.data[..load], Context, 2)
                .unwrap();
        }
        let mut queue = HostQueue::new(residency::Queue::Graphics, BatchPolicy::STANDARD);
        let start = 0x31_0000_0000u64;
        let target = start + 0x4000;
        let mut next = [0; 4];
        let jump = Op::Jump {
            target,
            dwords: load as u32,
            chain: true,
            abi_control: 0,
        };
        packets.write(&jump, Queue::Graphics, &mut next).unwrap();
        queue.submit(
            Stub {
                address: start,
                dwords: load as u32 + 4,
            },
            Instant::now(),
        );
        let images = queue.images(&packets).unwrap();
        let [stub] = images.as_slice() else {
            panic!("expected one stub")
        };
        assert!(stub[..Stub::DWORDS - 4].iter().all(|&word| word == NOP_PAD));
        let entry = &stub[Stub::DWORDS - 4..];
        for (words, address, length) in [(entry, start, load + 4), (&next[..], target, load)] {
            assert_eq!(words[0], 0xc0023f00);
            assert_eq!(u64::from(words[1]) | u64::from(words[2]) << 32, address);
            assert_eq!(words[3] & 0x1f_ffff, (1 << 20) | length as u32);
        }
        let body = expand(&segment.data[..load], &memory);
        let mut suffix = &body[5..];
        while let Some(&header) = suffix.first() {
            let count = packet_dwords(header).unwrap();
            assert_ne!((header >> 8) & 255, 0x3f, "nested IB");
            suffix = &suffix[count..];
        }
        if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
            println!("LEVEL {entry:?} {next:?} {:?}", &segment.data[5..load]);
        }
    }
}

#[test]
fn normal_driver_does_not_emit_the_experimental_ib2_on_rollover() {
    for host in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let config = DeviceConstants { host, ..constants() };
        let memory = Memory::default();
        let images = RenderedImages::for_host(host);
        let tables = TableConverter::new(&config, &memory, &images);
        let mut segment = Segment::new(302, 0);
        let n = segment.record(&CommandEncoder::new(&tables), Context);
        assert_eq!(n, tables.size(Context) as usize);
        let mut pairs = [pair(GS_OUT_PRIM, 2), CX_PAIR];
        let patch = Patcher::new(&tables);
        let words = &mut segment.data[..n];
        // SAFETY: the ordinary full-size reservation and chunk remain live.
        unsafe {
            patch.indirect_set_address(words, Context, pairs.as_mut_ptr() as u64).unwrap();
            patch.indirect_add_registers(words, Context, 2).unwrap();
        }
        let mut tail = &words[..];
        while let Some(&header) = tail.first() {
            assert_ne!(header >> 8 & 255, 0x3f);
            tail = &tail[agcdrv::gpu::agc::packet_dwords(header).unwrap()..];
        }
        let model = TableConverter::new(&config, &memory, &images).with_offline_ring_model();
        let mut imported = Segment::new(302, 0);
        assert_eq!(imported.record(&CommandEncoder::new(&model), Context), 9);
        let words = &mut imported.data[..9];
        let original = words.to_vec();
        let mut chunk = [pair(GS_OUT_PRIM, 2), CX_PAIR];
        // SAFETY: even on an unexpected successful bind the chunk remains live.
        unsafe {
            assert!(patch.indirect_set_address(words, Context, chunk.as_mut_ptr() as u64).is_err());
        }
        assert!(patch.set_packet_predication(words, true).is_err());
        assert!(patch.set_nop(words).is_err());
        assert_eq!(words, original);
        assert_eq!(tables.copy_usage().bytes, 0);
    }
}

#[test]
fn successor_fits_all_reopened_loads_and_128_pairs() {
    on_hosts(|tables, _| {
        let encoder = CommandEncoder::new(tables);
        let patcher = Patcher::new(tables);
        for payload in [302, 320] {
            for prefix in [8, 16] {
                let mut segment = Segment::new(payload, prefix);
                assert_eq!(segment.record(&encoder, Context), 9);
                assert_eq!(segment.record(&encoder, Shader), 5);
                assert_eq!(segment.record(&encoder, UserConfig), 5);
                // SAFETY: the SDK's downward allocation needs the same free range.
                unsafe { Writer.reserve(&mut segment.cb, 256, "128 pairs") }.unwrap();
                let command = unsafe { patcher.command(segment.data.as_mut_ptr().add(prefix)) }.unwrap();
                assert_eq!(command.len(), 9);
                assert_eq!(command[5..], [0xc0021000, 0, 0, 0]);
                assert!(segment.data[prefix + 19..].iter().all(|&v| v == 0xfeedbeef));
            }
        }
        let mut plain = Segment::new(512, 0);
        plain.cb.reserved_dw = 0;
        assert_eq!(plain.record(&encoder, Context), tables.size(Context) as usize);
        plain.cb.reserved_dw = 16;
        plain.cb.callback = None;
        assert_eq!(plain.record(&encoder, Context), tables.size(Context) as usize);
    });
}

#[test]
fn allocation_callback_reopens_three_banks_before_returning() {
    struct Rollover<'a> {
        encoder: CommandEncoder<'a>,
        next: Segment,
        wanted: Option<u32>,
    }

    unsafe extern "sysv64" fn reopen(cb: *mut CommandBuffer, wanted: u32, user: *mut c_void) -> bool {
        // SAFETY: the test owns the callback state for this synchronous reserve.
        let state = unsafe { &mut *user.cast::<Rollover<'_>>() };
        state.wanted = Some(wanted);
        // The new segment keeps its own non-recursive failure callback.
        unsafe { std::ptr::swap(cb, &mut state.next.cb) };
        for bank in [Context, Shader, UserConfig] {
            let op = Op::SetRegistersIndirect {
                bank,
                address: 0,
                count: 0,
            };
            // SAFETY: cb is now backed by next.data, alive through the test.
            if unsafe { state.encoder.record(cb, Queue::Graphics, &op, "reopen") }.is_err() {
                return false;
            }
        }
        true
    }

    on_hosts(|tables, _| {
        for payload in [302, 320] {
            let mut state = Rollover {
                encoder: CommandEncoder::new(tables),
                next: Segment::new(payload, 16),
                wanted: None,
            };
            let mut first = Segment::new(payload, payload - 1);
            first.cb.user_data = std::ptr::from_mut(&mut state).cast();
            first.cb.callback = Some(reopen);
            // SAFETY: both segments stay writable and live through reserve.
            unsafe { Writer.reserve(&mut first.cb, 256, "128 pairs") }.unwrap();
            assert_eq!(state.wanted, Some(272));
            assert_eq!(first.cb.cursor_up, state.next.data.as_mut_ptr().wrapping_add(16 + 19));
            assert!(first.data.iter().all(|&v| v == 0xfeedbeef));
            assert!(state.next.data[35..].iter().all(|&v| v == 0xfeedbeef));
        }
    });
}

// Decode independently of the production reverse index. Only the suffix is
// called; the LOAD retains the private chunk pointer, count and predication.
fn expand(words: &[u32], memory: &Memory) -> Vec<u32> {
    let mut out = words[..5].to_vec();
    assert_eq!(words[5], 0xc0023f00);
    assert_eq!(words[8] >> 20, 0);
    let address = u64::from(words[6]) | (u64::from(words[7]) << 32);
    out.extend(
        memory
            .stored(address)
            .iter()
            .flat_map(|p| [p.offset, p.value])
            .take(words[8] as usize),
    );
    out
}

// Synthetic first segment, not a capture. The first scratch chunk fits, but
// the second allocation changes the segment *after* opening the SH packet.
#[test]
fn first_segment_retains_the_unbound_shader_placeholder() {
    use agcdrv::agc::target::{Notice, ReleaseData};
    let config = DeviceConstants {
        host: HostGeneration::Gfx12,
        shader_engines: 4,
        display_slots: 0x3_2000_0000,
        ..constants()
    };
    let memory = Memory::default();
    let images = RenderedImages::for_host(config.host);
    let tables = TableConverter::new(&config, &memory, &images).with_offline_ring_model();
    let encoder = CommandEncoder::new(&tables);
    let patch = Patcher::new(&tables);
    let mut first = Segment::new(302, 0);
    let acquire = |pfp, gcr| Op::Acquire {
        pfp, cb_db: 0, gcr, ranged: true, base: 0x2_0000_0a90, size: 0x548, poll: 400,
    };
    let opening = |bank| Op::SetRegistersIndirect { bank, address: 8, count: 0 };
    assert_eq!(first.emit(&encoder, acquire(true, 0x280)), 8);
    assert_eq!(first.emit(&encoder, Op::Notice(Notice::WaitFlipDone { video_out: 1, buffer: 0 })), 9);
    assert_eq!(first.emit(&encoder, opening(Context)), 9);
    // Use real host conversion for one color attachment and linked shader stages.
    let guest = [
        pair(0x31b, 5 << 26 | 9 << 13 | 2),
        pair(0x3b0, 7 << 28 | 63 << 14 | 31),
        pair(0x3b8, 1 << 24 | 27 << 14 | 10),
        pair(0x1b1, 5 << 1),
        pair(0x1b6, 0x8002),
        pair(GS_OUT_PRIM, 2),
    ];
    // SAFETY: the downward allocation and the command prefix are disjoint
    // parts of the same live segment. The remaining 16 DW belong to the SDK.
    unsafe { Writer.reserve(&mut first.cb, 256, "cx") }.unwrap();
    // reserve verifies capacity. allocateTopDown in the SDK consumes it.
    first.cb.cursor_down = first.cb.cursor_down.wrapping_sub(256);
    let (prefix, data) = first.data.split_at_mut(318 - 256);
    assert_eq!(first.cb.cursor_down, data.as_mut_ptr());
    for (pair, dst) in guest.iter().zip(data.chunks_exact_mut(2)) {
        dst.copy_from_slice(&[pair.offset, pair.value]);
    }
    let cx = &mut prefix[17..26];
    unsafe {
        patch.indirect_set_address(cx, Context, data.as_mut_ptr() as u64).unwrap();
        patch.indirect_add_registers(cx, Context, 3).unwrap();
        patch.indirect_add_registers(cx, Context, 3).unwrap();
    }
    let full = expand(cx, &memory);
    assert_eq!(first.emit(&encoder, opening(Shader)), 5);
    // SAFETY: no successor is provided. Verify exactly what is left behind.
    assert!(unsafe { Writer.reserve(&mut first.cb, 256, "sh") }.is_err());
    assert_eq!(first.data[26..31], [0xc003_6300, 8, 0, 0x8000_0000, 0]);
    let mut end = Segment::new(16, 0);
    end.cb.reserved_dw = 0;
    assert_eq!(end.emit(&encoder, acquire(false, 0x1_9208)), 8);
    let signal = Op::Release {
        event: 0x28, gcr: 0, address: 0x2_0000_0a90, data: ReleaseData::Value64(1),
        interrupt: 0, context: 0, destination: 0, cache_policy: 3,
    };
    assert_eq!(end.emit(&encoder, signal), 8);
    assert!(first.data[31..62].iter().all(|&word| word == 0xfeedbeef));
    if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
        println!("ROLLOVER {:?} {:?} {:?}", &first.data[..31], full, &end.data[..16]);
    }
}

// Model handleLostSegment after a CX chunk allocation. The SDK reopens
// every active bank but may only bind the chunk that triggered rollover.
// Compare two independent edits on finalized CPU copies, never submitted.
#[test]
fn reopened_empty_loads_can_be_isolated_from_the_companion_call() {
    on_hosts(|tables, memory| {
        let encoder = CommandEncoder::new(tables);
        let mut segment = Segment::new(302, 16);
        for (bank, length) in [(Context, 9), (Shader, 5), (UserConfig, 5)] {
            assert_eq!(segment.record(&encoder, bank), length);
        }
        let words = &mut segment.data[16..35];
        let before = words.to_vec();
        let mut chunk = [pair(GS_OUT_PRIM, 2), CX_PAIR];
        let patch = Patcher::new(tables);
        // SAFETY: the callback's packet and newly allocated pairs remain live.
        unsafe {
            patch.indirect_set_address(&mut words[..9], Context, chunk.as_mut_ptr() as u64).unwrap();
            patch.indirect_add_registers(&mut words[..9], Context, 2).unwrap();
        }
        assert_eq!(words[9..], before[9..]);
        assert_eq!(words[4], 2);
        assert_eq!(words[9..14], [0xc003_6300, 0, 0, 0x8000_0000, 0]);
        assert_eq!(words[14..], [0xc003_6400, 0, 0, 0x8000_0000, 0]);

        // Suppress just the abandoned loads. Do not change the call or its target.
        let mut suppressed = words.to_vec();
        for packet in suppressed[9..].chunks_exact_mut(5) {
            patch.set_nop(packet).unwrap();
            assert_eq!(packet, [0xc003_1000, 0, 0, 0x8000_0000, 0]);
        }
        assert_eq!(suppressed[..9], words[..9]);
        // Separately inline the call in scratch, preserving both empty loads.
        let mut inline = expand(words, memory);
        assert_eq!(inline.len(), tables.size(Context) as usize);
        assert_eq!(inline[..5], words[..5]);
        let mut body = &inline[5..];
        while let Some(&header) = body.first() {
            assert_ne!(header >> 8 & 255, 0x3f);
            body = &body[agcdrv::gpu::agc::packet_dwords(header).unwrap()..];
        }
        inline.extend_from_slice(&words[9..]);
        assert_eq!(inline[inline.len() - 10..], before[9..]);
        assert!(segment.data[..16].iter().chain(&segment.data[35..]).all(|&v| v == 0xfeedbeef));
    });
}

#[test]
fn ring_append_and_copy_reproduce_inline_companions() {
    on_hosts(|tables, memory| {
        let patcher = Patcher::new(tables);
        let mut segment = Segment::new(302, 0);
        assert_eq!(segment.record(&CommandEncoder::new(tables), Context), 9);
        let ring = &mut segment.data[..9];
        let mut inline = vec![0; tables.size(Context) as usize];
        let mut data = [
            pair(GS_OUT_PRIM, 2),
            pair(0x1b6, 0x8003),
            pair(0x10c, 0x44332211),
            pair(0x1b1, 12),
            pair(0x10d, 0x88776655),
            pair(0x10c, 0x90919293),
        ];
        let mut oracle = data;
        // SAFETY: independent initialized, writable chunks remain live through all appends.
        unsafe {
            tables
                .write(Context, oracle.as_mut_ptr() as u64, 0, &mut inline)
                .unwrap();
            patcher
                .indirect_set_address(ring, Context, data.as_mut_ptr() as u64)
                .unwrap();
        }
        assert_eq!(tables.copy_usage().bytes, 0);
        assert_eq!(ring[5], 0xc0021000);
        for n in [3, 2, 1] {
            let old = ring.to_vec();
            let snapshot = (old[5] != 0xc0021000).then(|| expand(&old, memory));
            unsafe {
                patcher.indirect_add_registers(&mut inline, Context, n).unwrap();
                patcher.indirect_add_registers(ring, Context, n).unwrap();
            }
            if let Some(snapshot) = snapshot {
                assert_eq!(expand(&old, memory), snapshot, "old packet mutated");
            }
            assert_eq!(data, oracle);
            let mut expected = inline.clone();
            let address = data.as_ptr() as u64;
            assert_eq!(u64::from(ring[1]) | u64::from(ring[2]) << 32, address);
            expected[1..3].copy_from_slice(&[address as u32, (address >> 32) as u32]);
            if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
                let call = u64::from(ring[6]) | u64::from(ring[7]) << 32;
                let stored: Vec<u32> = memory.stored(call).iter().flat_map(|p| [p.offset, p.value]).collect();
                println!("RING {:?} {:?} {:?}", ring, expected, stored);
            }
            assert_eq!(expand(ring, memory), expected);
        }
        let unpredicated = ring.to_vec();
        for enabled in [true, false] {
            patcher.set_packet_predication(ring, enabled).unwrap();
            patcher.set_packet_predication(&mut inline, enabled).unwrap();
            let decoded = expand(ring, memory);
            assert_eq!(decoded[0], inline[0]);
            assert_eq!(decoded[3..], inline[3..]);
        }
        assert_eq!(ring, unpredicated, "identical companion stream should be interned");
        let mut corrupt = ring.to_vec();
        corrupt[6] ^= 4;
        assert!(patcher.set_nop(&mut corrupt).is_err());
        patcher.set_nop(ring).unwrap();
        assert_eq!((ring[0] >> 8) & 255, 0x10);
        assert_eq!((ring[5] >> 8) & 255, 0x10);
        assert_eq!(segment.data[9], 0xfeedbeef);
    });
}

#[test]
fn ring_rebind_and_resize_use_the_effective_prefix() {
    on_hosts(|tables, memory| {
        let patcher = Patcher::new(tables);
        let mut segment = Segment::new(302, 0);
        segment.record(&CommandEncoder::new(tables), Context);
        let ring = &mut segment.data[..9];
        let mut inline = vec![0; tables.size(Context) as usize];
        let a = [pair(GS_OUT_PRIM, 1), CX_PAIR, pair(GS_OUT_PRIM, 2)];
        let b = [pair(GS_OUT_PRIM, 3), CX_PAIR, pair(GS_OUT_PRIM, 1)];
        // SAFETY: both tables stay live and unchanged throughout the test.
        unsafe { tables.write(Context, 0, 0, &mut inline) }.unwrap();
        for table in [&a, &b] {
            for words in [&mut *ring, &mut inline[..]] {
                unsafe { patcher.indirect_set_address(words, Context, table.as_ptr() as u64) }.unwrap();
            }
            for n in [3, 1, 3] {
                for words in [&mut *ring, &mut inline[..]] {
                    unsafe { patcher.indirect_set_num_registers(words, Context, n) }.unwrap();
                }
                assert_eq!(expand(ring, memory), inline);
            }
        }
        let before = ring.to_vec();
        assert!(unsafe { patcher.indirect_set_num_registers(ring, Context, u32::MAX) }.is_err());
        assert_eq!(ring, before);
        unsafe { patcher.indirect_set_num_registers(ring, Context, 0) }.unwrap();
        assert_eq!(ring[5..], [0xc0021000, 0, 0, 0]);
    });
}
