//! Cross-queue semaphores and emulated GDS through HostPackets (PLAN §12, D79).

use super::harness::{Gpu, Outcome, Readback, WaitRecovery, TIMEOUT};
use agcdrv::agc::target::{DmaEnd, Op, Queue as Engine};
use agcdrv::amd::defs::cp_gfx11::{meg::COPY_DATA, pfp::DMA_DATA};
use agcdrv::backend::wddm::MemoryKind;
use agcdrv::gpu::agc::queue::warm::WarmQueues;
use agcdrv::residency::Queue;
use std::sync::atomic::Ordering::{Acquire, SeqCst};
use std::thread;
use std::time::{Duration, Instant};

/// A queue that waits on a semaphore in its IB goes on when another queue signals it, and the
/// counter is back at zero: the wait took the one token (D79's host encoding, on both engines).
#[test]
#[ignore = "requires the mix GPU"]
fn a_semaphore_wait_holds_a_queue_until_another_signals() -> Outcome<()> {
    const VALUE: u32 = 0xfdb9_7531;
    const SOURCE: usize = 0;
    const COPIED: usize = 4;
    const REACHED: usize = 8;
    const COUNTER: usize = 32;
    let mut gpu = Gpu::open()?;
    // A queue that has not run lately is not scheduled while another waits in its IB (D90);
    // the device keeps its queues warm (D91), and so does the test.
    let mut warm = WarmQueues::open(&mut gpu.device)?;
    let memory = Readback::new(&mut gpu, 4096)?;
    let targets = &[memory.buffer()];
    let started = gpu.encode(Engine::Graphics, &[Op::Nop { dwords: 8, payload: None }])?;
    let batch = gpu.submit(Queue::Graphics, &started, targets)?;
    gpu.wait(batch, Instant::now() + TIMEOUT)?;
    let compute = warm.assign(&mut gpu.device, Queue::ComputeQueue(3))?;
    let sem = |signal| Op::Semaphore { address: memory.address(COUNTER), signal, set_one: false, abi_control: 0 };
    let ends = [(Engine::Graphics, Queue::Graphics), (Engine::Compute, compute)];
    for (waiter, signaller) in [(ends[0], ends[1]), (ends[1], ends[0])] {
        for offset in [SOURCE, COPIED, REACHED] {
            memory.word(offset).store(0, SeqCst);
        }
        memory.quad(COUNTER).store(0, SeqCst);
        warm.keep_alive(&mut gpu.device, Instant::now())?;
        let consumer = gpu.encode(waiter.0, &[
            memory.write(REACHED, &[1]),
            sem(false),
            Op::CopyData {
                src: COPY_DATA::enums::src_sel::TC_L2,
                dst: COPY_DATA::enums::dst_sel::TC_L2,
                pfp: false,
                source: memory.address(SOURCE),
                destination: memory.address(COPIED),
                item64: false,
                confirm: true,
                abi_control: 0,
            },
        ])?;
        let producer = gpu.encode(signaller.0, &[memory.write(SOURCE, &[VALUE]), sem(true)])?;
        let counter = memory.quad(COUNTER);
        thread::scope(|scope| {
            let deadline = Instant::now() + TIMEOUT;
            let recovery = WaitRecovery::arm(scope, deadline, || counter.store(1, SeqCst));
            let outcome = (|| -> Outcome<()> {
                let waiting = gpu.submit(waiter.1, &consumer, targets)?;
                Readback::observe(memory.word(REACHED), 1, deadline)?;
                thread::sleep(Duration::from_millis(20));
                if memory.word(COPIED).load(Acquire) != 0 {
                    return Err(format!("{:?} ran past its semaphore wait", waiter.1).into());
                }
                let signalled = gpu.submit(signaller.1, &producer, targets)?;
                gpu.wait(signalled, deadline)?;
                gpu.wait(waiting, deadline)
            })();
            if recovery.finish(outcome.is_ok()) {
                return Err(format!("{:?} needed the CPU to release its semaphore wait ({outcome:?})", waiter.1).into());
            }
            outcome
        })?;
        assert_eq!(memory.word(COPIED).load(Acquire), VALUE, "{:?} went on after {:?}'s signal", waiter.1, signaller.1);
        assert_eq!(memory.quad(COUNTER).load(Acquire), 0, "the wait takes the token");
        println!("{:?} waited for {:?}'s signal", waiter.1, signaller.1);
    }
    Ok(())
}

/// Signals add tokens and waits take them, on either engine by itself.
#[test]
#[ignore = "requires the mix GPU"]
fn signals_and_waits_balance_on_each_engine() -> Outcome<()> {
    const COUNTER: usize = 32;
    let mut gpu = Gpu::open()?;
    gpu.device.open_compute_queue()?;
    let memory = Readback::new(&mut gpu, 4096)?;
    let sem = |signal| Op::Semaphore { address: memory.address(COUNTER), signal, set_one: false, abi_control: 0 };
    for (engine, queue) in [(Engine::Graphics, Queue::Graphics), (Engine::Compute, Queue::Compute)] {
        memory.quad(COUNTER).store(0, SeqCst);
        for (ops, expected) in [(vec![sem(true), sem(true)], 2), (vec![sem(false)], 1), (vec![sem(true), sem(false), sem(false)], 0)] {
            let words = gpu.encode(engine, &ops)?;
            let batch = gpu.submit(queue, &words, &[memory.buffer()])?;
            gpu.wait(batch, Instant::now() + TIMEOUT)?;
            assert_eq!(memory.quad(COUNTER).load(Acquire), expected, "{queue:?}");
        }
        println!("{queue:?}: signals and waits balance");
    }
    Ok(())
}

/// `set_one` writes one at the end of the pipe whatever the counter held, and a wait that finds
/// a token does not hold its queue.
#[test]
#[ignore = "requires the mix GPU"]
fn a_set_one_signal_leaves_one_token() -> Outcome<()> {
    const COUNTER: usize = 32;
    let mut gpu = Gpu::open()?;
    gpu.device.open_compute_queue()?;
    let memory = Readback::new(&mut gpu, 4096)?;
    for (engine, queue) in [(Engine::Graphics, Queue::Graphics), (Engine::Compute, Queue::Compute)] {
        memory.quad(COUNTER).store(5, SeqCst);
        let set = Op::Semaphore { address: memory.address(COUNTER), signal: true, set_one: true, abi_control: 0 };
        let wait = Op::Semaphore { address: memory.address(COUNTER), signal: false, set_one: false, abi_control: 0 };
        let words = gpu.encode(engine, &[set])?;
        let batch = gpu.submit(queue, &words, &[memory.buffer()])?;
        gpu.wait(batch, Instant::now() + TIMEOUT)?;
        assert_eq!(memory.quad(COUNTER).load(Acquire), 1, "{queue:?}");
        let words = gpu.encode(engine, &[wait])?;
        let batch = gpu.submit(queue, &words, &[memory.buffer()])?;
        gpu.wait(batch, Instant::now() + TIMEOUT)?;
        assert_eq!(memory.quad(COUNTER).load(Acquire), 0, "{queue:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn gds_through_encoder() -> Outcome<()> {
    const PATTERN: [u32; 3] = [0x72a5_b96c, 0xfedc_0123, 0xa537_e68d];
    const GDS_BYTES: usize = 0x2_0000;
    const DWORD_OFFSET: u32 = 0x14;
    const BYTE_OFFSET: u32 = 4 * DWORD_OFFSET;
    const COPY_BYTES: usize = PATTERN.len() * std::mem::size_of::<u32>();

    let mut gpu = Gpu::open()?;
    let gds = gpu.device.allocate_kind(GDS_BYTES, MemoryKind::Device)?;
    gpu.consts.gds = gds.address();
    let memory = Readback::new(&mut gpu, 2 * COPY_BYTES)?;
    let copy = |source, offset| Op::DmaData {
        pfp: false,
        source,
        destination: DmaEnd::Memory(memory.address(offset)),
        bytes: COPY_BYTES as u32,
        wait_previous: true,
        confirm: false, // Raw SDK encoding: zero enables write confirmation.
        abi_control: DMA_DATA::CP_SYNC.field.put(1),
    };
    let words = gpu.encode(
        Engine::Graphics,
        &[
            Op::WriteData {
                dst: 3, // Guest GDS select, normalised by sceAgcDcbWriteData.
                pfp: false,
                address: u64::from(DWORD_OFFSET),
                values: &PATTERN,
                increment: true,
                confirm: true,
                abi_control: 0,
            },
            // Check the backing address independently of the GDS source translation.
            copy(DmaEnd::Memory(gds.address() + u64::from(BYTE_OFFSET)), 0),
            copy(DmaEnd::Gds(BYTE_OFFSET), COPY_BYTES),
        ],
    )?;
    let batch = gpu.submit(Queue::Graphics, &words, &[&gds, memory.buffer()])?;
    gpu.wait(batch, Instant::now() + TIMEOUT)?;
    let read = |base| std::array::from_fn(|i| memory.word(base + 4 * i).load(Acquire));
    let backing = read(0);
    let from_gds = read(COPY_BYTES);
    println!(
        "GDS at byte offset {BYTE_OFFSET:#x}: backing={backing:08x?}, DMA from GDS={from_gds:08x?}"
    );
    assert_eq!(backing, PATTERN, "WRITE_DATA at the emulated GDS address");
    assert_eq!(from_gds, PATTERN, "DMA_DATA from the guest GDS offset");
    Ok(())
}
