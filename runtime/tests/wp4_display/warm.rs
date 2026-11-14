//! The warm hardware queues a graphics batch may wait for (D90, D91), with the device thread's
//! keep-alive played by the test.

use super::harness::{Gpu, Outcome, Readback, WaitRecovery, TIMEOUT};
use agcdrv::agc::target::{Op, Queue as Engine};
use agcdrv::amd::defs::cp_gfx11::pfp::WAIT_REG_MEM;
use agcdrv::backend::wddm::QueueKind;
use agcdrv::gpu::agc::queue::warm::WarmQueues;
use agcdrv::residency::Queue;
use std::sync::atomic::Ordering::SeqCst;
use std::thread;
use std::time::{Duration, Instant};

/// How often the device thread calls `keep_alive` while nothing runs.
const TICK: Duration = Duration::from_millis(40);
/// Longer than the idle time after which a queue nobody keeps alive stops being scheduled.
const IDLE: Duration = Duration::from_secs(3);
/// A graphics batch waiting for a warm queue resumes about as fast as the queue's write lands.
const PROMPT: Duration = Duration::from_millis(20);

/// Graphics waits in its IB for a label that `writer`, the hardware queue `writer_of` gives a guest
/// queue, writes after the wait has started; how long after the write's submission graphics resumed.
fn wait_for(gpu: &mut Gpu, memory: &Readback, writer_of: impl FnOnce(&mut Gpu) -> Outcome<Queue>) -> Outcome<Duration> {
    const LABEL: usize = 0;
    const REACHED: usize = 4;
    const AFTER: usize = 8;
    for offset in [LABEL, REACHED, AFTER] {
        memory.word(offset).store(0, SeqCst);
    }
    let wait = Op::Wait {
        bits64: false,
        function: WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
        pfp: false,
        address: memory.address(LABEL),
        reference: 1,
        mask: u64::from(u32::MAX),
        poll: 10,
        abi_control: 0,
    };
    let graphics = gpu.encode(Engine::Graphics, &[memory.write(REACHED, &[1]), wait, memory.write(AFTER, &[1])])?;
    let write = gpu.encode(Engine::Compute, &[memory.write(LABEL, &[1])])?;
    let targets = &[memory.buffer()];
    let label = memory.word(LABEL);
    thread::scope(|scope| {
        let deadline = Instant::now() + TIMEOUT;
        let recovery = WaitRecovery::arm(scope, deadline, || label.store(1, SeqCst));
        let outcome = (|| -> Outcome<Duration> {
            let waiting = gpu.submit(Queue::Graphics, &graphics, targets)?;
            Readback::observe(memory.word(REACHED), 1, deadline)?;
            let writer = writer_of(gpu)?;
            let submitted = Instant::now();
            let batch = gpu.submit(writer, &write, targets)?;
            let resumed = Readback::observe(memory.word(AFTER), 1, deadline)?.duration_since(submitted);
            gpu.wait(batch, deadline)?;
            gpu.wait(waiting, deadline)?;
            Ok(resumed)
        })();
        if recovery.finish(outcome.is_ok()) {
            return Err(format!("graphics needed the CPU to write its label ({outcome:?})").into());
        }
        outcome
    })
}

#[test]
#[ignore = "requires the mix GPU"]
fn warm_queues_run_while_graphics_waits() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let mut warm = WarmQueues::open(&mut gpu.device)?;
    let memory = Readback::new(&mut gpu, 16)?;
    // Graphics has run before, as a title's queue has by the time it waits.
    let warm_up = gpu.encode(Engine::Graphics, &[memory.write(12, &[1])])?;
    let batch = gpu.submit(Queue::Graphics, &warm_up, &[memory.buffer()])?;
    gpu.wait(batch, Instant::now() + TIMEOUT)?;
    let first = warm.assign(&mut gpu.device, Queue::ComputeQueue(3))?;
    let started = Instant::now();
    let mut ticks = 0;
    while started.elapsed() < IDLE {
        warm.keep_alive(&mut gpu.device, Instant::now())?;
        ticks += 1;
        thread::sleep(TICK);
    }
    // A guest queue given its queue three seconds ago, kept alive since.
    let assigned = wait_for(&mut gpu, &memory, |_| Ok(first));
    println!("assigned queue {first:?}: {assigned:?}");
    let assigned = assigned?;
    // A guest queue's first submission while graphics waits for it: the spare kept warm meanwhile.
    let mut second = None;
    let spare = wait_for(&mut gpu, &memory, |gpu| {
        let queue = warm.assign(&mut gpu.device, Queue::ComputeQueue(12))?;
        second = Some(queue);
        Ok(queue)
    });
    println!("spare {second:?}: {spare:?}");
    let spare = spare?;
    println!(
        "Warm queues after {IDLE:?} idle ({ticks} keep-alive ticks): first submission of a new guest queue \
         ({second:?}) resumed graphics in {spare:?}; the guest queue given {first:?} resumed it in {assigned:?}"
    );
    assert_eq!(warm.guest(first), Queue::ComputeQueue(3));
    assert!(spare <= PROMPT && assigned <= PROMPT, "graphics resumed in {spare:?} and {assigned:?}");
    Ok(())
}

/// A queue the devices of [`a_warm_queue_runs_while_graphics_waits_after_the_driver_stopped_for_a_second`]
/// do not keep warm, out of the range warm queues take.
const COLD: u8 = 40;

/// Graphics has run, as a title's queue has by the time it waits.
fn graphics_has_run(gpu: &mut Gpu) -> Outcome<()> {
    let memory = Readback::new(gpu, 16)?;
    let warm_up = gpu.encode(Engine::Graphics, &[memory.write(0, &[1])])?;
    let batch = gpu.submit(Queue::Graphics, &warm_up, &[memory.buffer()])?;
    gpu.wait(batch, Instant::now() + TIMEOUT)
}

/// `queue` runs a batch; then for [`GAP`] nothing goes to any queue and nobody looks at them, as
/// when the driver's thread is stuck in the kernel (B106); then graphics waits in its IB for a
/// label `queue` writes. How long after the label's batch went in graphics went on, or `None` when
/// the CPU had to write the label (after `TIMEOUT`, inside the OS's two seconds).
fn after_the_driver_stopped(gpu: &mut Gpu, queue: Queue) -> Outcome<Option<Duration>> {
    /// As long as the driver's submissions stopped when a trace started (B106).
    const GAP: Duration = Duration::from_millis(1200);
    const LABEL: usize = 0;
    const REACHED: usize = 4;
    const AFTER: usize = 8;
    const RAN: usize = 12;
    let memory = Readback::new(gpu, 16)?;
    let wait = Op::Wait {
        bits64: false,
        function: WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
        pfp: false,
        address: memory.address(LABEL),
        reference: 1,
        mask: u64::from(u32::MAX),
        poll: 10,
        abi_control: 0,
    };
    let graphics = gpu.encode(Engine::Graphics, &[memory.write(REACHED, &[1]), wait, memory.write(AFTER, &[1])])?;
    let first = gpu.encode(Engine::Compute, &[memory.write(RAN, &[2])])?;
    let write = gpu.encode(Engine::Compute, &[memory.write(LABEL, &[1])])?;
    let targets = &[memory.buffer()];
    let ran = gpu.submit(queue, &first, targets)?;
    gpu.wait(ran, Instant::now() + TIMEOUT)?;
    // The device's last look before it stops: the keeper, where there is one, has its parks.
    gpu.device.feed_warm(Instant::now())?;
    thread::sleep(GAP);
    let label = memory.word(LABEL);
    let mut serials = Vec::new();
    let resumed = thread::scope(|scope| {
        let deadline = Instant::now() + TIMEOUT;
        let recovery = WaitRecovery::arm(scope, deadline, || label.store(1, SeqCst));
        let outcome = (|| -> Outcome<Duration> {
            serials.push(gpu.submit(Queue::Graphics, &graphics, targets)?);
            Readback::observe(memory.word(REACHED), 1, deadline)?;
            let submitted = Instant::now();
            serials.push(gpu.submit(queue, &write, targets)?);
            Ok(Readback::observe(memory.word(AFTER), 1, deadline)?.duration_since(submitted))
        })();
        (!recovery.finish(outcome.is_ok())).then_some(outcome)
    });
    for &serial in &serials {
        gpu.wait(serial, Instant::now() + TIMEOUT)?;
    }
    Ok(resumed.transpose()?)
}

/// E-park (B106): what keeps a compute queue schedulable while graphics waits for it after the
/// driver stopped for a second. With no compute queue active its batch waits until the CPU writes
/// graphics' label (B106's hang, three of three on 2026-11-24); with another compute queue parked,
/// a batch waiting in its IB for a word the CPU writes, it runs at once (eight queues of eight).
/// A park the device kept itself must not stay in flight while the device frees mirror memory (the
/// kernel waited for it forever, run 20261124-125346) nor outlive the process.
#[test]
#[ignore = "requires the mix GPU"]
fn a_parked_queue_keeps_the_other_compute_queues_schedulable() -> Outcome<()> {
    let show = |name: &str, resumed: Option<Duration>| {
        println!("{name}: {}", resumed.map_or("graphics needed the CPU to write its label".to_string(), |after| format!("graphics went on {after:?} after the label's batch went in")));
    };
    let none = {
        let mut gpu = Gpu::open()?;
        graphics_has_run(&mut gpu)?;
        gpu.device.open_guest_compute_queue(COLD)?;
        after_the_driver_stopped(&mut gpu, Queue::ComputeQueue(COLD))?
    };
    show("no compute queue active", none);
    let parked = {
        let mut gpu = Gpu::open()?;
        graphics_has_run(&mut gpu)?;
        let word = Readback::new(&mut gpu, 16)?;
        let park = gpu.encode(Engine::Compute, &[Op::Wait {
            bits64: false,
            function: WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
            pfp: false,
            address: word.address(0),
            reference: 1,
            mask: u64::from(u32::MAX),
            poll: 10,
            abi_control: 0,
        }])?;
        gpu.device.open_guest_compute_queue(COLD + 1)?;
        let parking = gpu.submit(Queue::ComputeQueue(COLD + 1), &park, &[word.buffer()])?;
        gpu.device.open_guest_compute_queue(COLD)?;
        let resumed = after_the_driver_stopped(&mut gpu, Queue::ComputeQueue(COLD));
        word.word(0).store(1, SeqCst);
        gpu.wait(parking, Instant::now() + TIMEOUT)?;
        resumed?
    };
    show("another compute queue parked", parked);
    assert!(parked.is_some_and(|after| after <= PROMPT), "a queue beside a parked one ran late or not at all");
    Ok(())
}

/// D135 (B106): the keeper's parks keep the compute engine active, so a queue the device never
/// kept warm runs at once while graphics waits for it after the driver stopped for a second. They
/// hold up no other compute queue, a park nobody ends ends at its time limit, and freeing memory
/// ends the parks at once.
#[test]
#[ignore = "requires the mix GPU"]
fn the_keepers_parks_keep_the_engine_active_and_end_by_themselves() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let isa = agcdrv::gpu::target::host_target(gpu.device.identity());
    WarmQueues::keep_engine_active(&mut gpu.device, isa)?;
    graphics_has_run(&mut gpu)?;
    gpu.device.open_guest_compute_queue(COLD)?;
    let resumed = after_the_driver_stopped(&mut gpu, Queue::ComputeQueue(COLD))?;
    println!("a queue never kept warm, beside the keeper: {}", resumed.map_or("graphics needed the CPU to write its label".to_string(), |after| format!("graphics went on {after:?} after the label's batch went in")));
    // Batches of eight other compute queues while two parks run: the queues are spread over the
    // compute engine's pipes, the keeper's among them.
    let memory = Readback::new(&mut gpu, 16)?;
    let small = gpu.encode(Engine::Compute, &[memory.write(0, &[1])])?;
    gpu.device.feed_warm(Instant::now())?;
    let mut slowest = Duration::ZERO;
    for index in COLD + 1..COLD + 9 {
        gpu.device.open_guest_compute_queue(index)?;
        let started = Instant::now();
        let batch = gpu.submit(Queue::ComputeQueue(index), &small, &[memory.buffer()])?;
        gpu.wait(batch, Instant::now() + Duration::from_secs(3))?;
        slowest = slowest.max(started.elapsed());
    }
    println!("the slowest of eight compute batches beside two parks: {slowest:?}");
    drop(memory);
    // Every park until now ended when memory was freed; two new ones go in.
    let ended = |gpu: &mut Gpu, target: u64, limit: Duration| -> Option<Duration> {
        let started = Instant::now();
        while started.elapsed() < limit {
            gpu.device.poll();
            if gpu.device.completed_on(QueueKind::Keeper) >= target {
                return Some(started.elapsed());
            }
            thread::sleep(Duration::from_millis(1));
        }
        None
    };
    gpu.device.poll();
    let target = gpu.device.completed_on(QueueKind::Keeper) + 2;
    gpu.device.feed_warm(Instant::now())?;
    let by_themselves = ended(&mut gpu, target, Duration::from_secs(5));
    println!("two parks nobody ended: ended after {by_themselves:?}");
    gpu.device.feed_warm(Instant::now())?;
    let target = target + 2;
    let memory = gpu.device.allocate_kind(4096, agcdrv::backend::MemoryKind::Readback)?;
    let freeing = Instant::now();
    drop(memory);
    let freed = freeing.elapsed();
    let by_the_free = ended(&mut gpu, target, Duration::from_secs(5));
    println!("two parks, then memory freed in {freed:?}: ended after {by_the_free:?}");
    assert!(resumed.is_some_and(|after| after <= PROMPT), "a queue beside the keeper ran late or not at all");
    assert!(slowest <= Duration::from_millis(50), "a compute batch beside the parks took {slowest:?}");
    // One after the other: 3 s.
    assert!(by_themselves.is_some_and(|after| after >= Duration::from_millis(2500) && after <= Duration::from_secs(4)), "two parks of 1.5 s ended after {by_themselves:?}");
    assert!(by_the_free.is_some_and(|after| after <= Duration::from_millis(50)), "freeing memory did not end the parks ({by_the_free:?})");
    Ok(())
}

/// E-mecwait: what a compute batch may start with and still run while a graphics batch waits
/// in its IB for the label that batch writes. A batch that does not run is let go by the CPU
/// after `TIMEOUT`, well inside the OS's two seconds.
#[test]
#[ignore = "requires the mix GPU"]
fn what_a_compute_batch_runs_while_graphics_waits() -> Outcome<()> {
    use agcdrv::agc::cmd::HostGeneration;
    use agcdrv::backend::wddm::MemoryKind;
    use agcdrv::gpu::agc::queue::state::ComputeQueueState;
    use agcdrv::gpu::packets::{event, gcr, PacketStream};
    use agcdrv::gpu::regs as host;
    use agcdrv::gpu::state_block::{AttributeRing, StateBlockConfig};
    const LABEL: usize = 0;
    const REACHED: usize = 4;
    const AFTER: usize = 8;
    let mut gpu = Gpu::open()?;
    let mut warm = WarmQueues::open(&mut gpu.device)?;
    let memory = Readback::new(&mut gpu, 16)?;
    let warm_up = gpu.encode(Engine::Graphics, &[memory.write(12, &[1])])?;
    let batch = gpu.submit(Queue::Graphics, &warm_up, &[memory.buffer()])?;
    gpu.wait(batch, Instant::now() + TIMEOUT)?;
    let compute = warm.assign(&mut gpu.device, Queue::ComputeQueue(3))?;
    let stream = |build: &dyn Fn(&mut PacketStream) -> agcdrv::Result<()>| -> Outcome<Vec<u32>> {
        let mut stream = PacketStream::new_compute();
        build(&mut stream)?;
        Ok(stream.into_words())
    };
    // What HostDevice gives a guest compute queue: its preamble and its first batch's state.
    let ring = gpu.device.allocate_attribute_ring()?;
    let scratch = gpu.device.allocate_kind(1 << 20, MemoryKind::Device)?;
    let state = ComputeQueueState::new(&StateBlockConfig::new(AttributeRing::new(ring.address)?), HostGeneration::Gfx115, scratch.address())?;
    let wait = Op::Wait {
        bits64: false,
        function: WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
        pfp: false,
        address: memory.address(LABEL),
        reference: 1,
        mask: u64::from(u32::MAX),
        poll: 10,
        abi_control: 0,
    };
    let graphics = gpu.encode(Engine::Graphics, &[memory.write(REACHED, &[1]), wait, memory.write(AFTER, &[1])])?;
    let label_write = gpu.encode(Engine::Compute, &[memory.write(LABEL, &[1])])?;
    let mut made = Vec::new();
    // The label write as a game's command buffer, behind a stub as HostDevice submits it.
    let mut commands = gpu.device.allocate_kind(4096, MemoryKind::Commands)?;
    commands.write(0, &label_write.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>())?;
    let stub = agcdrv::gpu::agc::queue::host::Stub { address: commands.address(), dwords: label_write.len() as u32 };
    let stub_image = agcdrv::gpu::agc::queue::host::HostQueue::new(compute, agcdrv::gpu::agc::queue::host::BatchPolicy::STANDARD)
        .images_for(&agcdrv::agc::cmd::packets::HostPackets::new(&gpu.consts), &[stub])?
        .remove(0);
    let padded = |words: &[u32]| {
        let mut image = words.to_vec();
        image.resize(image.len().next_multiple_of(8), agcdrv::gpu::agc::NOP_PAD);
        image
    };
    let shared = gpu.device.share_targets(&[memory.buffer(), &scratch, &commands])?;
    // How the compute batch reaches the kernel: as one IB, or as HostDevice's batch of a
    // preamble and IB images.
    enum Form<'a> { Single(&'a [u32]), Images(&'a [u32], Vec<Vec<u32>>) }
    // Whether a compute batch ran while graphics waited.
    let mut next_guest = 20u8;
    let mut case = |name: &str, form: Form<'_>, map_memory: bool| -> Outcome<bool> {
        // "opened a queue": the driver gives another guest queue its spare during the wait,
        // which opens the next spare and runs that queue's first batch.
        let open_queue = name.contains("opened a queue");
        for offset in [LABEL, REACHED, AFTER] {
            memory.word(offset).store(0, SeqCst);
        }
        warm.keep_alive(&mut gpu.device, Instant::now())?;
        let targets = &[memory.buffer(), &scratch];
        let label = memory.word(LABEL);
        let mut serials = Vec::new();
        let resumed = thread::scope(|scope| {
            let deadline = Instant::now() + TIMEOUT;
            let recovery = WaitRecovery::arm(scope, deadline, || label.store(1, SeqCst));
            let outcome = (|| -> Outcome<Duration> {
                serials.push(gpu.submit(Queue::Graphics, &graphics, targets)?);
                Readback::observe(memory.word(REACHED), 1, deadline)?;
                if map_memory {
                    let started = Instant::now();
                    made.push(gpu.device.allocate_kind(1 << 20, MemoryKind::Device)?);
                    println!("  allocating and mapping 1 MiB while graphics waits took {:?}", started.elapsed());
                }
                if open_queue {
                    let started = Instant::now();
                    next_guest += 1;
                    let given = warm.assign(&mut gpu.device, Queue::ComputeQueue(next_guest))?;
                    println!("  giving a guest queue {given:?} and opening the next spare while graphics waits took {:?}", started.elapsed());
                    if name.contains("1 ms") {
                        thread::sleep(Duration::from_millis(1));
                    }
                }
                let submitted = Instant::now();
                serials.push(match &form {
                    Form::Single(prefix) => {
                        let mut writer = prefix.to_vec();
                        writer.extend(&label_write);
                        gpu.submit(compute, &writer, targets)?
                    }
                    Form::Images(preamble, images) => agcdrv::residency::Submission {
                        queue: compute,
                        serial: gpu.device.queue_images_after(compute.into(), preamble, images, &shared)?,
                    },
                });
                Ok(Readback::observe(memory.word(AFTER), 1, deadline)?.duration_since(submitted))
            })();
            (!recovery.finish(outcome.is_ok())).then_some(outcome)
        });
        // Released or not, both batches end before the next case.
        for &serial in &serials {
            gpu.wait(serial, Instant::now() + TIMEOUT)?;
        }
        match resumed {
            Some(Ok(after)) => {
                println!("a compute batch starting with {name}: graphics went on {after:?} after its submission");
                Ok(true)
            }
            other => {
                println!("a compute batch starting with {name}: did not run while graphics waited ({other:?})");
                Ok(false)
            }
        }
    };
    assert!(case("nothing", Form::Single(&[]), false)?, "the plain case must run");
    let mut held = Vec::new();
    let cases = [
        ("SH registers", stream(&|s| {
            s.set(host::COMPUTE_PGM_HI, 0)?;
            s.set_run(host::COMPUTE_USER_ACCUM, &[0; 4])
        })?, false),
        ("a partial flush and a cache invalidation", stream(&|s| {
            s.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
            s.acquire_mem_global(gcr::INVALIDATE_ALL)
        })?, false),
        ("a uconfig register", stream(&|s| s.set_run(host::TA_CS_BC_BASE_ADDR, &[0, 0]))?, false),
        ("nothing, after the driver mapped new memory", Vec::new(), true),
        ("the device's compute preamble", state.preamble().to_vec(), false),
        ("the device's first-batch compute state", state.first_batch().to_vec(), false),
    ];
    for (name, prefix, map_memory) in &cases {
        if !case(name, Form::Single(prefix), *map_memory)? {
            held.push(name.to_string());
        }
    }
    let batches = [
        ("a stub that chains to the commands", Form::Images(&[], vec![stub_image.clone()])),
        ("the preamble and a stub", Form::Images(state.preamble(), vec![stub_image.clone()])),
        ("the preamble, the first-batch state and a stub", Form::Images(state.preamble(), vec![padded(state.first_batch()), stub_image.clone()])),
    ];
    for (name, form) in batches {
        if !case(name, form, false)? {
            held.push(name.to_string());
        }
    }
    if held.iter().any(|name| name.contains("first-batch")) {
        // Which of its packets: each alone.
        let words = state.first_batch();
        let mut at = 0;
        while at < words.len() {
            let dwords = if words[at] == 0xffff_1000 { 1 } else { (words[at] >> 16 & 0x3fff) as usize + 2 };
            let packet = &words[at..at + dwords];
            let name = format!("the first-batch packet {:08x?}", &packet[..packet.len().min(3)]);
            if !case(&name, Form::Single(packet), false)? {
                held.push(name);
            }
            at += dwords;
        }
    }
    for round in 0..4 {
        for name in ["nothing, right after the driver opened a queue", "nothing, 1 ms after the driver opened a queue"] {
            if !case(name, Form::Single(&[]), false)? {
                held.push(format!("{name} (round {round})"));
            }
        }
    }
    assert!(case("nothing, again", Form::Single(&[]), false)?, "the plain case must still run");
    println!("held while graphics waits: {held:?}");
    Ok(())
}
