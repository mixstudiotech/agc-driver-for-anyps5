//! Flip delivery and GPU buffer reuse through the display slots (PLAN §11, E-flip).

use super::harness::{Gpu, Outcome, Readback, WaitRecovery, TIMEOUT};
use super::video_out::{Delivery, TestVideoOut, BUFFERS, OUTPUT};
use agcdrv::agc::cmd::DisplaySlot;
use agcdrv::agc::driver::{flips::Flips, interface::FlipInfo};
use agcdrv::agc::target::{Notice, Op, Queue as Engine};
use agcdrv::gpu::agc::services::display::{DisplayService, DisplaySlots};
use agcdrv::residency::Queue;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{AcqRel, Acquire, Release}};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant};

const FRAMES: u32 = 100;
const HOLD: Duration = Duration::from_millis(200);
const PROMPT: Duration = Duration::from_millis(5);

struct Display {
    service: DisplayService,
    output: TestVideoOut,
    flips: Arc<Flips>,
    slots: DisplaySlots,
    memory: Readback,
}

impl Display {
    fn start(gpu: &mut Gpu, present_immediately: bool) -> Outcome<Self> {
        let memory = Readback::new(gpu, DisplaySlots::BYTES)?;
        gpu.consts.display_slots = memory.address(0);
        let (cpu, bytes) = memory
            .buffer()
            .mapping()
            .ok_or("display slots are unmapped")?;
        assert!(bytes >= DisplaySlots::BYTES && cpu.cast::<u64>().is_aligned());
        // SAFETY: the GL2-bypassing mapping lives until the service has stopped.
        let slots = unsafe { DisplaySlots::new(cpu) };
        let flips = Arc::new(Flips::default());
        let output = TestVideoOut::register(&flips, present_immediately)?;
        let service = DisplayService::start(slots, flips.clone())?;
        Ok(Self {
            service,
            output,
            flips,
            slots,
            memory,
        })
    }

    fn frame_info(frame: u32) -> FlipInfo {
        FlipInfo {
            handle: OUTPUT,
            index: (frame % BUFFERS as u32) as i32,
            mode: 0x8000_0000 | frame,
            reserved: 0,
            argument: (0xfedc_ba98_7654_0000 | u64::from(frame)) as i64,
        }
    }

    fn flip(info: FlipInfo) -> Op<'static> {
        Op::Notice(Notice::Flip {
            video_out: info.handle,
            buffer: info.index,
            mode: info.mode,
            argument: info.argument,
        })
    }

    fn wait_for_buffer(buffer: i32) -> Op<'static> {
        Op::Notice(Notice::WaitFlipDone {
            video_out: OUTPUT,
            buffer,
        })
    }

    fn next(&self, frame: u32) -> Outcome<Delivery> {
        self.output.next().map_err(|error| {
            format!(
                "flip {frame} was not delivered: {error}. Service counts {:?}, failure {:?}",
                self.service.counts(),
                self.flips.failure()
            )
            .into()
        })
    }

    fn wait_free(&self, buffer: u32) -> Outcome<()> {
        let slot = DisplaySlots::index(OUTPUT, buffer);
        let deadline = Instant::now() + TIMEOUT;
        while self.slots.busy(slot) {
            if Instant::now() >= deadline {
                return Err(format!("output {OUTPUT} buffer {buffer} stayed BUSY").into());
            }
            thread::yield_now();
        }
        Ok(())
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        self.service.stop();
        // A failure before a slot reached VideoOut must also leave its GPU waiter unblocked.
        for buffer in 0..BUFFERS as u32 {
            self.slots.free(DisplaySlots::index(OUTPUT, buffer));
        }
    }
}

#[test]
fn delayed_read_repeated_flip_and_special_buffers() -> Outcome<()> {
    let mut backing = vec![0u64; DisplaySlots::BYTES / 8];
    let cpu = backing.as_mut_ptr().cast::<u8>();
    // SAFETY: the aligned allocation outlives the service and all simulated GPU accesses.
    let slots = unsafe { DisplaySlots::new(cpu) };
    let flips = Arc::new(Flips::default());
    let output = TestVideoOut::register(&flips, false)?;
    let service = DisplayService::start(slots, flips)?;
    let write_flip = |buffer: i32, sequence: u64| {
        let slot = DisplaySlot::index(OUTPUT, buffer).unwrap();
        // SAFETY: these are the same disjoint, naturally aligned fields the CP updates.
        unsafe {
            let base = cpu.add(slot * DisplaySlot::BYTES as usize);
            let state = AtomicU64::from_ptr(base.add(DisplaySlot::STATE as usize).cast());
            if state.fetch_update(AcqRel, Acquire, |value| {
                (value as u32 == DisplaySlot::FREE).then_some(value | u64::from(DisplaySlot::BUSY))
            }).is_err() {
                return false;
            }
            AtomicU32::from_ptr(base.add(DisplaySlot::MODE as usize).cast()).store(2, Release);
            AtomicU64::from_ptr(base.add(DisplaySlot::ARGUMENT as usize).cast()).store(sequence, Release);
            AtomicU64::from_ptr(base.add(DisplaySlot::TIMESTAMP as usize).cast()).store(sequence, Release);
        }
        service.wake();
        true
    };
    let wait_free = |buffer| {
        let slot = DisplaySlot::index(OUTPUT, buffer).unwrap();
        let deadline = Instant::now() + TIMEOUT;
        while slots.busy(slot) {
            assert!(Instant::now() < deadline, "buffer {buffer} stayed busy");
            thread::yield_now();
        }
    };
    assert!(write_flip(0, 1));
    let first = output.next()?;
    assert_eq!(first.info.argument, 1);
    thread::sleep(Duration::from_millis(1100));
    let first_slot = DisplaySlot::index(OUTPUT, 0).unwrap();
    assert!(slots.busy(first_slot), "a slow read released the buffer at the old timeout");
    // The first read is still pending when the next flip reaches VideoOut.
    assert!(write_flip(0, 2));
    let second = output.next()?;
    assert_eq!(second.info.argument, 2);
    let end = Instant::now() + TIMEOUT;
    let readers = || slots.rendering_wait_value(first_slot).unwrap() >> 32;
    while readers() != 2 {
        assert!(Instant::now() < end, "the second read was not counted");
        thread::yield_now();
    }
    assert!(output.present(first));
    while readers() != 1 {
        assert!(Instant::now() < end, "the first completed read was not released");
        thread::yield_now();
    }
    assert!(slots.busy(first_slot), "the older completion exposed a buffer still being read");
    assert!(output.present(second));
    wait_free(0);
    for (buffer, sequence) in [(-1, 3), (-2, 4)] {
        assert!(write_flip(buffer, sequence));
        let delivered = output.next()?;
        assert_eq!((delivered.info.index, delivered.info.argument), (buffer, sequence as i64));
        assert!(!output.present(delivered));
        wait_free(buffer);
    }
    assert_eq!(service.delivered(), 4);
    Ok(())
}

#[test]
fn rendering_wait_shutdown_releases_all_delivered_buffers() -> Outcome<()> {
    check_rendering_wait_shutdown(false)
}

#[test]
fn shutdown_reservations_cancel_later_gpu_flips() -> Outcome<()> {
    check_rendering_wait_shutdown(true)
}

fn check_rendering_wait_shutdown(reject_flips: bool) -> Outcome<()> {
    let mut backing = vec![0u64; DisplaySlots::BYTES / 8];
    let cpu = backing.as_mut_ptr().cast::<u8>();
    let slots = unsafe { DisplaySlots::new(cpu) };
    let flips = Arc::new(Flips::default());
    let output = TestVideoOut::register(&flips, false)?;
    let service = DisplayService::start(slots, flips)?;
    for buffer in 0..BUFFERS as u32 {
        let slot = DisplaySlots::index(OUTPUT, buffer);
        unsafe {
            let base = cpu.add(slot * DisplaySlot::BYTES as usize);
            AtomicU64::from_ptr(base.add(DisplaySlot::STATE as usize).cast())
                .store(u64::from(DisplaySlot::BUSY), Release);
            AtomicU64::from_ptr(base.add(DisplaySlot::TIMESTAMP as usize).cast())
                .store(u64::from(buffer) + 1, Release);
        }
        service.wake();
        output.next()?;
    }
    let deadline = Instant::now() + TIMEOUT;
    while (0..BUFFERS as u32).any(|buffer| {
        slots.rendering_wait_value(DisplaySlots::index(OUTPUT, buffer)) != Some(1u64 << 32)
    }) {
        assert!(Instant::now() < deadline, "display reads were not installed");
        thread::yield_now();
    }
    output.stop_rendering_waits();
    if reject_flips {
        output.stop_reservations();
    }
    let deadline = Instant::now() + TIMEOUT;
    while (0..BUFFERS as u32).any(|buffer| slots.busy(DisplaySlots::index(OUTPUT, buffer))) {
        assert!(Instant::now() < deadline, "shutdown left a delivered display reader blocking the GPU");
        thread::yield_now();
    }
    for sequence in 3..6 {
        let slot = DisplaySlots::index(OUTPUT, 0);
        unsafe {
            let base = cpu.add(slot * DisplaySlot::BYTES as usize);
            AtomicU64::from_ptr(base.add(DisplaySlot::STATE as usize).cast())
                .store(u64::from(DisplaySlot::BUSY), Release);
            if sequence != 5 {
                AtomicU64::from_ptr(base.add(DisplaySlot::TIMESTAMP as usize).cast())
                    .store(sequence, Release);
            }
        }
        service.wake();
        let deadline = Instant::now() + TIMEOUT;
        while slots.busy(slot) {
            assert!(Instant::now() < deadline, "shutdown left a later GPU flip blocking the queue");
            thread::yield_now();
        }
    }
    Ok(())
}

#[test]
fn shutdown_unblocks_flips_that_reach_the_gpu_during_drain() -> Outcome<()> {
    let mut backing = vec![0u64; DisplaySlots::BYTES / 8];
    let cpu = backing.as_mut_ptr();
    // SAFETY: the aligned backing outlives the service and its scoped shutdown worker.
    let slots = unsafe { DisplaySlots::new(cpu.cast()) };
    let mut service = DisplayService::start(slots, Arc::new(Flips::default()))?;
    // Slot 0's naturally aligned state is shared with the simulated GPU.
    let state = unsafe { AtomicU64::from_ptr(cpu.cast::<u8>().add(DisplaySlot::STATE as usize).cast()) };
    service.drain_on_shutdown(|| {
        for _ in 0..3 {
            assert_eq!(state.swap(u64::from(DisplaySlot::BUSY), AcqRel), u64::from(DisplaySlot::FREE));
            let deadline = Instant::now() + TIMEOUT;
            while state.load(Acquire) != u64::from(DisplaySlot::FREE) {
                assert!(Instant::now() < deadline, "GPU flip remained blocked during shutdown");
                thread::yield_now();
            }
        }
    });
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn consecutive_flips_to_one_buffer_in_one_batch() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let display = Display::start(&mut gpu, false)?;
    let first = Display::frame_info(0);
    let second = Display::frame_info(2);
    assert_eq!(first.index, second.index);
    let words = gpu.encode(Engine::Graphics, &[Display::flip(first), Display::flip(second)])?;
    thread::scope(|scope| -> Outcome<()> {
        let deadline = Instant::now() + TIMEOUT;
        let slots = display.slots;
        let recovery = WaitRecovery::arm(scope, deadline, move || slots.free(DisplaySlots::index(OUTPUT, 0)));
        let batch = gpu.submit(Queue::Graphics, &words, &[display.memory.buffer()])?;
        let retired = gpu.wait(batch, deadline);
        let override_used = recovery.finish(retired.is_ok());
        retired?;
        assert!(!override_used);
        let slot = DisplaySlots::index(OUTPUT, 0);
        let state = slots.rendering_wait_value(slot).unwrap();
        println!("consecutive flip at retirement: state={}, readers={}, timestamp={}, payload={:?}",
            state as u32,
            state >> 32,
            slots.timestamp(slot), slots.flip(slot));
        let first_delivery = display.next(1)?;
        println!("first consecutive delivery: {:?}, service={:?}", first_delivery.info, display.service.counts());
        let second_delivery = display.next(2)?;
        assert_eq!(first_delivery.info, first);
        assert_eq!(second_delivery.info, second);
        // Delivery must reopen the mailbox before either presentation completes, while
        // the rendering wait still protects both outstanding VideoOut reads.
        let labels = Readback::new(&mut gpu, 8)?;
        let wait = gpu.encode(Engine::Graphics, &[
            labels.write(0, &[1]), Display::wait_for_buffer(0), labels.write(4, &[1]),
        ])?;
        let deadline = Instant::now() + TIMEOUT;
        let recovery = WaitRecovery::arm(scope, deadline, move || slots.free(slot));
        let waiting = gpu.submit(Queue::Graphics, &wait, &[display.memory.buffer(), labels.buffer()])?;
        Readback::observe(labels.word(0), 1, deadline)?;
        assert_eq!(labels.word(4).load(Acquire), 0);
        assert!(display.output.present(first_delivery));
        while slots.rendering_wait_value(slot).unwrap() >> 32 != 1 {
            assert!(Instant::now() < deadline, "the first completed read was not released");
            thread::yield_now();
        }
        assert_eq!(labels.word(4).load(Acquire), 0, "the second read is still protected");
        assert!(slots.busy(slot));
        assert!(display.output.present(second_delivery));
        let retired = gpu.wait(waiting, deadline);
        assert!(!recovery.finish(retired.is_ok()));
        retired?;
        assert_eq!(labels.word(4).load(Acquire), 1);
        display.wait_free(0)?;
        Ok(())
    })
}

#[test]
#[ignore = "requires the mix GPU"]
fn two_queues_deliver_every_flip_to_one_slot_before_presentation_finishes() -> Outcome<()> {
    const PER_QUEUE: u32 = 16;
    let mut gpu = Gpu::open()?;
    gpu.device.open_compute_queue()?;
    let display = Display::start(&mut gpu, false)?;
    let warm_label = Readback::new(&mut gpu, 4)?;
    for (engine, queue) in [(Engine::Graphics, Queue::Graphics), (Engine::Compute, Queue::Compute)] {
        let warm = gpu.encode(engine, &[warm_label.write(0, &[1])])?;
        let batch = gpu.submit(queue, &warm, &[warm_label.buffer()])?;
        gpu.wait(batch, Instant::now() + TIMEOUT)?;
    }
    let mut streams = Vec::new();
    let mut expected = Vec::new();
    for (which, engine) in [Engine::Graphics, Engine::Compute].into_iter().enumerate() {
        let mut ops = Vec::new();
        for i in 0..PER_QUEUE {
            let info = Display::frame_info(2 * (which as u32 * PER_QUEUE + i));
            expected.push(info);
            ops.push(Display::flip(info));
        }
        streams.push(gpu.encode(engine, &ops)?);
    }
    thread::scope(|scope| -> Outcome<()> {
        let slot = DisplaySlots::index(OUTPUT, 0);
        let slots = display.slots;
        // Windows may round the service's short park_timeout up to a 15.6 ms tick.
        // This batch needs 32 separate CPU acknowledgements, not one TIMEOUT in total.
        let started = Instant::now();
        let deadline = started + TIMEOUT + Duration::from_millis(20 * u64::from(2 * PER_QUEUE));
        let recovery = WaitRecovery::arm(scope, deadline, move || slots.free(slot));
        let graphics = gpu.submit(Queue::Graphics, &streams[0], &[display.memory.buffer()])?;
        let compute = gpu.submit(Queue::Compute, &streams[1], &[display.memory.buffer()])?;
        let retired = gpu.wait(graphics, deadline).and_then(|_| gpu.wait(compute, deadline));
        let forced = recovery.finish(retired.is_ok());
        retired?;
        assert!(!forced);
        let mut deliveries = Vec::new();
        for frame in 0..2 * PER_QUEUE { deliveries.push(display.next(frame)?); }
        let mut actual: Vec<_> = deliveries.iter().map(|delivery| delivery.info).collect();
        actual.sort_unstable_by_key(|info| info.mode);
        assert_eq!(actual, expected);
        assert!(slots.busy(slot));
        let span = deliveries.last().unwrap().at.duration_since(deliveries[0].at);
        println!("raw cross-queue flips: {} deliveries over {span:?}, before any presentation completed", deliveries.len());
        for delivery in deliveries { assert!(display.output.present(delivery)); }
        display.wait_free(0)?;
        Ok(())
    })
}

#[test]
#[ignore = "requires the mix GPU"]
fn flip_latency() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let mut display = Display::start(&mut gpu, true)?;
    let label = Readback::new(&mut gpu, 4)?;
    let targets = [display.memory.buffer(), label.buffer()];

    let observations = thread::scope(|scope| -> Outcome<Vec<Instant>> {
        let (started, running) = mpsc::channel();
        let (observed, observations) = mpsc::channel();
        let word = label.word(0);
        scope.spawn(move || {
            if started.send(()).is_err() {
                return;
            }
            for frame in 1..=FRAMES {
                let sample = Readback::observe(word, frame, Instant::now() + TIMEOUT)
                    .map_err(|error| format!("frame {frame}: {error}"));
                let missed = sample.is_err();
                if observed.send(sample).is_err() || missed {
                    break;
                }
            }
        });
        running.recv_timeout(TIMEOUT)?;
        let mut times = Vec::with_capacity(FRAMES as usize);
        for frame in 1..=FRAMES {
            let expected = Display::frame_info(frame);
            // Two frames may be pending, but a slot is not overwritten while VideoOut owns it.
            display.wait_free(expected.index as u32)?;
            let words = gpu.encode(
                Engine::Graphics,
                &[Display::flip(expected), label.release(0, frame, 0)],
            )?;
            let deadline = Instant::now() + TIMEOUT;
            let batch = gpu.submit(Queue::Graphics, &words, &targets)?;
            gpu.wait(batch, deadline)?;
            display.service.wake();
            // Allow the next submission to reuse the single label only once this write was seen.
            times.push(observations.recv_timeout(TIMEOUT)??);
        }
        Ok(times)
    })?;

    let deliveries = (1..=FRAMES)
        .map(|frame| display.next(frame))
        .collect::<Outcome<Vec<_>>>()?;
    for buffer in 0..BUFFERS as u32 {
        display.wait_free(buffer)?;
    }
    display.service.stop();
    let (delivered, forced) = display.service.counts();
    let extras = display.output.extras();

    // The flip EOP precedes the trailing label. A callback can precede CPU observation of it.
    let mut milliseconds: Vec<_> = deliveries
        .iter()
        .zip(observations)
        .map(|(flip, label_seen)| {
            if flip.at >= label_seen {
                flip.at.duration_since(label_seen).as_secs_f64() * 1000.0
            } else {
                -label_seen.duration_since(flip.at).as_secs_f64() * 1000.0
            }
        })
        .collect();
    milliseconds.sort_unstable_by(f64::total_cmp);
    let middle = milliseconds.len() / 2;
    let median = (milliseconds[middle - 1] + milliseconds[middle]) / 2.0;
    let p99 = milliseconds[(99 * milliseconds.len()).div_ceil(100) - 1];
    let max = milliseconds[milliseconds.len() - 1];
    let before_label = milliseconds.partition_point(|&ms| ms < 0.0);
    println!(
        "E-flip: {delivered}/{FRAMES} flips, {forced} forced frees, {before_label} deliveries before label observation. \
         Delivery minus label seen in ms: median {median:.3}, p99 {p99:.3}, max {max:.3}"
    );
    assert!(extras.is_empty(), "unexpected extra flips: {extras:?}");
    assert_eq!((delivered, forced), (u64::from(FRAMES), 0));
    for (frame, actual) in (1..=FRAMES).zip(deliveries) {
        assert_eq!(
            actual.frame,
            u64::from(frame),
            "delivery sequence for flip {frame}"
        );
        assert_eq!(actual.info, Display::frame_info(frame), "flip {frame}");
    }
    assert!(
        median <= 0.5,
        "E-flip median {median:.3} ms exceeds the 0.5 ms target"
    );
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn wait_until_safe_for_rendering() -> Outcome<()> {
    const REACHED: usize = 0;
    const AFTER_WAIT: usize = 4;
    const UNFLIPPED: usize = 8;

    let mut gpu = Gpu::open()?;
    let display = Display::start(&mut gpu, false)?;
    let labels = Readback::new(&mut gpu, 12)?;
    let reached = labels.word(REACHED);
    let after = labels.word(AFTER_WAIT);
    let targets = [display.memory.buffer(), labels.buffer()];
    let info = Display::frame_info(2); // Buffer 0.
    let flip = gpu.encode(Engine::Graphics, &[Display::flip(info)])?;
    let wait = gpu.encode(
        Engine::Graphics,
        &[
            labels.write(REACHED, &[1]),
            Display::wait_for_buffer(0),
            labels.release(AFTER_WAIT, 2, 0),
        ],
    )?;
    let untouched = gpu.encode(
        Engine::Graphics,
        &[Display::wait_for_buffer(1), labels.release(UNFLIPPED, 3, 0)],
    )?;

    let batch_a = gpu.submit(Queue::Graphics, &flip, &targets)?;
    gpu.wait(batch_a, Instant::now() + TIMEOUT)?;
    display.service.wake();
    let delivery = display.next(1)?;
    assert_eq!(delivery.info, info);

    thread::scope(|scope| -> Outcome<()> {
        let deadline = delivery.at + HOLD + TIMEOUT;
        let slots = display.slots;
        let recovery = WaitRecovery::arm(scope, deadline, move || {
            slots.free(DisplaySlots::index(OUTPUT, 0));
        });
        let batch_b = gpu.submit(Queue::Graphics, &wait, &targets)?;
        thread::sleep((delivery.at + HOLD / 2).saturating_duration_since(Instant::now()));
        let checked = delivery.at.elapsed();
        let entered_at_check = reached.load(Acquire);
        let label_at_check = after.load(Acquire);

        thread::sleep((delivery.at + HOLD).saturating_duration_since(Instant::now()));
        let label_before_present = after.load(Acquire);
        let presented_at = Instant::now();
        let presented = display.output.present(delivery);
        let released =
            Readback::observe(after, 2, deadline).map(|seen| seen.duration_since(presented_at));
        let retired = gpu.wait(batch_b, deadline);
        let override_used = recovery.finish(released.is_ok() && retired.is_ok());
        if override_used {
            let recovered = gpu.wait(batch_b, Instant::now() + TIMEOUT);
            eprintln!("The test wrote FREE for buffer 0. Graphics recovery {recovered:?}");
        }
        let (delivered, forced) = display.service.counts();
        println!(
            "waitUntilSafeForRendering: at {checked:?} after flip_ready, reached={entered_at_check}, \
             label={label_at_check}. Presented after {:?}, label before present={label_before_present}, \
             present to label={released:?}, delivered={delivered}, forced={forced}",
            presented_at.duration_since(delivery.at)
        );
        let resume = released?;
        retired?;
        assert!(!override_used, "buffer 0 needed a CPU override");
        assert!(presented, "VideoOut had no pending reuse ticket");
        assert_eq!(
            entered_at_check, 1,
            "submission B had not reached its GPU wait"
        );
        assert_eq!(
            label_at_check, 0,
            "submission B passed the wait while VideoOut owned the buffer"
        );
        assert_eq!(
            label_before_present, 0,
            "submission B wrote its label before present"
        );
        assert_eq!((delivered, forced), (1, 0));
        assert!(
            resume <= PROMPT,
            "GPU wait resumed in {resume:?}, expected at most {PROMPT:?}"
        );
        Ok(())
    })?;

    thread::scope(|scope| {
        let slots = display.slots;
        let slot = DisplaySlots::index(OUTPUT, 1);
        assert_eq!(slots.timestamp(slot), 0);
        let deadline = Instant::now() + TIMEOUT;
        let recovery = WaitRecovery::arm(scope, deadline, move || slots.free(slot));
        let started = Instant::now();
        let batch = gpu.submit(Queue::Graphics, &untouched, &targets)?;
        let safe = Readback::observe(labels.word(UNFLIPPED), 3, deadline)
            .map(|seen| seen.duration_since(started));
        let retired = gpu.wait(batch, deadline);
        let override_used = recovery.finish(safe.is_ok() && retired.is_ok());
        if override_used {
            let recovered = gpu.wait(batch, Instant::now() + TIMEOUT);
            eprintln!("The test wrote FREE for buffer 1. Graphics recovery {recovered:?}");
        }
        println!("Never-flipped buffer 1: submission to label={safe:?}");
        let safe = safe?;
        retired?;
        assert!(!override_used, "never-flipped buffer needed a CPU override");
        assert!(
            safe <= PROMPT,
            "never-flipped buffer took {safe:?}, expected at most {PROMPT:?}"
        );
        Ok(())
    })
}


/// D155: a buffer VideoOut never reads is given back after the read limit (500 ms), so a graphics
/// batch waiting in its IB for it goes on long before the OS's two seconds, with no CPU help.
#[test]
#[ignore = "requires the mix GPU"]
fn an_unread_buffer_is_given_back_after_the_read_limit() -> Outcome<()> {
    const LIMIT: Duration = Duration::from_millis(500);
    const SLACK: Duration = Duration::from_millis(100);
    const REACHED: usize = 0;
    const AFTER_WAIT: usize = 4;

    let mut gpu = Gpu::open()?;
    let display = Display::start(&mut gpu, false)?;
    let labels = Readback::new(&mut gpu, 8)?;
    let after = labels.word(AFTER_WAIT);
    let targets = [display.memory.buffer(), labels.buffer()];
    let info = Display::frame_info(2); // Buffer 0.
    let flip = gpu.encode(Engine::Graphics, &[Display::flip(info)])?;
    let wait = gpu.encode(
        Engine::Graphics,
        &[
            labels.write(REACHED, &[1]),
            Display::wait_for_buffer(0),
            labels.release(AFTER_WAIT, 2, 0),
        ],
    )?;

    let batch_a = gpu.submit(Queue::Graphics, &flip, &targets)?;
    gpu.wait(batch_a, Instant::now() + TIMEOUT)?;
    display.service.wake();
    let delivery = display.next(1)?;
    assert_eq!(delivery.info, info);

    thread::scope(|scope| -> Outcome<()> {
        // Well inside the OS's two seconds, past the limit and its slack.
        let deadline = delivery.at + Duration::from_millis(1500);
        let slots = display.slots;
        let recovery = WaitRecovery::arm(scope, deadline, move || {
            slots.free(DisplaySlots::index(OUTPUT, 0));
        });
        let batch_b = gpu.submit(Queue::Graphics, &wait, &targets)?;
        // The device thread's part: a graphics batch is on the GPU from now on.
        display.service.graphics_on_gpu(Some(Instant::now()));
        Readback::observe(labels.word(REACHED), 1, deadline)?;
        let released = Readback::observe(after, 2, deadline).map(|seen| seen.duration_since(delivery.at));
        let retired = gpu.wait(batch_b, deadline);
        let override_used = recovery.finish(released.is_ok() && retired.is_ok());
        if override_used {
            let recovered = gpu.wait(batch_b, Instant::now() + TIMEOUT);
            eprintln!("The test wrote FREE for buffer 0. Graphics recovery {recovered:?}");
        }
        let (delivered, forced) = display.service.counts();
        println!("an unread buffer: the waiting batch went on {released:?} after the delivery; delivered={delivered}, forced={forced}");
        let resumed = released?;
        retired?;
        assert!(!override_used, "buffer 0 needed a CPU override");
        assert_eq!((delivered, forced), (1, 1));
        assert!(resumed >= LIMIT && resumed <= LIMIT + SLACK, "the batch went on {resumed:?} after the delivery, expected {LIMIT:?} to {:?}", LIMIT + SLACK);
        Ok(())
    })
}
