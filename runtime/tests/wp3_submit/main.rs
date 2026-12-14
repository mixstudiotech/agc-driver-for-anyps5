#![cfg(all(windows, feature = "wddm"))]
//! WP3 acceptance (PLAN.html §17): the CPU cost of a submission does not depend on how much the
//! game recorded. A guest submission is a stub that chains to the game's buffer, so handing a
//! 64 MiB command stream to the kernel costs what a 1 KiB one does.
//!
//! Run on the test machine: `wp3_submit-<hash>.exe --ignored --nocapture --test-threads=1`.

use agcdrv::agc::cmd::packets::HostPackets;
use agcdrv::agc::cmd::{DeviceConstants, HostGeneration};
use agcdrv::agc::header;
use agcdrv::agc::target::{Op, Queue as Engine};
use agcdrv::backend::wddm::{Buffer, Device, MemoryKind, QueueKind};
use agcdrv::gpu::agc::queue::host::{BatchPolicy, HostQueue, Stub};
use agcdrv::gpu::agc::NOP_PAD;
use agcdrv::residency::Queue;
use std::time::{Duration, Instant};

mod capacity;

const SUBMISSIONS: usize = 64;
/// Far below the 2-second Windows GPU timeout.
const LIMIT: Duration = Duration::from_secs(1);
/// The longest NOP: a header and 0x3fff dwords.
const NOP_DWORDS: usize = 0x4000;
/// Dwords of one IB of the stream, under INDIRECT_BUFFER's 20-bit size: the game's chunks.
const SEGMENT: usize = 0xf_fff0;

fn constants() -> DeviceConstants {
    DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::new([]),
    }
}

/// NOPs over all of `words`.
fn nops(words: &mut [u32]) {
    for packet in words.chunks_mut(NOP_DWORDS) {
        packet[0] = match packet.len() {
            1 => NOP_PAD,
            len => header(agcdrv::amd::defs::pkt3::NOP, len as u32, 0).expect("NOP header"),
        };
    }
}

/// A command stream over an allocation of at least `bytes`, which the CP runs through: NOPs in
/// IBs of at most `SEGMENT` dwords, each chaining to the next as a game's chunks do. Returns the
/// buffer and the first IB's dwords, which the stub chains to.
fn stream(device: &mut Device, bytes: usize) -> (Buffer, u32) {
    let consts = constants();
    let packets = HostPackets::new(&consts);
    let mut buffer = device.allocate_kind(bytes, MemoryKind::Commands).expect("command buffer");
    let total = buffer.size() / 4;
    let segments: Vec<(usize, usize)> = (0..total).step_by(SEGMENT).map(|start| (start, SEGMENT.min(total - start))).collect();
    let mut words = vec![0u32; total];
    for (index, &(start, len)) in segments.iter().enumerate() {
        match segments.get(index + 1) {
            Some(&(next, next_len)) => {
                nops(&mut words[start..start + len - 4]);
                let chain = Op::Jump { target: buffer.address() + next as u64 * 4, dwords: next_len as u32, chain: true, abi_control: 0 };
                packets.write(&chain, Engine::Graphics, &mut words[start + len - 4..start + len]).expect("chain");
            }
            None => nops(&mut words[start..start + len]),
        }
    }
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    buffer.write(0, &bytes).expect("fill");
    (buffer, segments[0].1 as u32)
}

/// CPU time of queueing one stub to the stream and handing its batch to the kernel, per
/// submission (the median); the GPU finishes each batch before the next is timed.
fn submit_cost(device: &mut Device, buffer: &Buffer, dwords: u32, others: &[&Buffer]) -> Duration {
    let consts = constants();
    let packets = HostPackets::new(&consts);
    let held: Vec<&Buffer> = std::iter::once(buffer).chain(others.iter().copied()).collect();
    let targets = device.share_targets(&held).expect("targets");
    let _ = device.take_queue_timings();
    let mut queue = HostQueue::new(Queue::Graphics, BatchPolicy::STANDARD);
    let mut spent = Vec::with_capacity(SUBMISSIONS);
    for _ in 0..SUBMISSIONS {
        let started = Instant::now();
        queue.submit(Stub { address: buffer.address(), dwords }, started);
        let images = queue.images(&packets).expect("stub");
        let serial = device.queue_images_after(QueueKind::Graphics, &[], &images, &targets).expect("submit");
        queue.submitted(images.len(), serial, started, Instant::now()).expect("submitted");
        spent.push(started.elapsed());
        let waiting = Instant::now();
        while device.completed_on(QueueKind::Graphics) < serial {
            device.poll();
            assert!(waiting.elapsed() < LIMIT, "a batch did not finish in time");
            std::thread::yield_now();
        }
        queue.retire(serial);
    }
    let timings = device.take_queue_timings();
    let per = |nanos: u128| nanos as f64 / 1e3 / SUBMISSIONS as f64;
    println!(
        "  per submission (µs): poll {:.1}, IB {:.1}, encode {:.1}, kernel {:.1}, mark {:.1}, paging {:.1}",
        per(timings.poll_nanos),
        per(timings.ib_nanos),
        per(timings.encode_nanos),
        per(timings.kernel_nanos),
        per(timings.mark_nanos),
        per(timings.paging_nanos)
    );
    spent.sort();
    spent[spent.len() / 2]
}

#[test]
#[ignore = "requires the mix GPU"]
fn submission_cost_does_not_depend_on_the_stream_size() {
    let mut device = Device::open().expect("device");
    let (small, small_dwords) = stream(&mut device, 1 << 10);
    let (large, large_dwords) = stream(&mut device, 64 << 20);
    // Warm the IB pool and the paths once.
    submit_cost(&mut device, &small, small_dwords, &[]);
    let small_cost = submit_cost(&mut device, &small, small_dwords, &[]);
    let large_cost = submit_cost(&mut device, &large, large_dwords, &[]);
    // The small stream, with the large allocation held as well: what the allocation's size costs.
    let held_cost = submit_cost(&mut device, &small, small_dwords, &[&large]);
    println!("median CPU time per submission: 1 KiB {small_cost:?}, 64 MiB {large_cost:?}, 1 KiB holding 64 MiB {held_cost:?}");
    // A size-dependent path would cost milliseconds for 64 MiB; allow noise, not a factor.
    assert!(
        large_cost < small_cost * 2 + Duration::from_micros(50),
        "the 64 MiB submission costs {large_cost:?}, the 1 KiB one {small_cost:?}"
    );
}
