use super::*;
use runtime::gpu::agc::queue::warm::WarmQueues;
use runtime::residency::Queue;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

/// Start fresh compute queues after graphics has entered its label wait. The final compute
/// queue is the producer; a CPU guard always releases graphics within 300 ms, including when
/// queue creation or submission itself stops making progress. All devices are real WDDM.
#[test]
#[ignore = "requires the dedicated mix GPU; must not overlap a game"]
fn first_compute_queue_burst_can_release_waiting_graphics() -> Result<(), Box<dyn std::error::Error>>
{
    let mut failures = Vec::new();
    for keeper in [false, true] {
        for prewarmed in [false, true] {
            let mut device = Device::open()?;
            let target = runtime::gpu::target::host_target(device.identity());
            let mut warm = WarmQueues::open(&mut device)?;
            if keeper {
                WarmQueues::keep_engine_active(&mut device, target)?;
            }
            let mut label = device.allocate_kind(4096, MemoryKind::Readback)?;
            label.fill(0)?;
            let address = label.address();
            let (cpu, _) = label.mapping().ok_or("unmapped guard label")?;
            let mut hardware = Vec::new();
            if prewarmed {
                for index in 0..8 {
                    let guest = if index == 0 {
                        Queue::Compute
                    } else {
                        Queue::ComputeQueue(index)
                    };
                    let queue = QueueKind::from(warm.assign(&mut device, guest)?);
                    let mut commands = Commands::new(queue)?;
                    commands.write(address + 0x100 + u64::from(index) * 4, &[0x55])?;
                    let serial = device.queue_host_on(
                        queue,
                        commands.stream.words(),
                        &[&label],
                        SubmitLayout::Single,
                    )?;
                    device.wait_on(queue, serial)?;
                    hardware.push(queue);
                }
            }
            let rescued = Arc::new(AtomicBool::new(false));
            let guard_rescued = rescued.clone();
            let pointer = cpu as usize;
            let guard = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                guard_rescued.store(true, Ordering::SeqCst);
                // SAFETY: label outlives this joined thread and every GPU use. No CPU reader
                // accesses the label until the join; GPU/CPU share its coherent readback pages.
                unsafe {
                    (pointer as *mut u32).write_volatile(1);
                }
                std::sync::atomic::fence(Ordering::SeqCst);
            });
            let outcome = (|| -> Result<_, Box<dyn std::error::Error>> {
                let mut graphics = Commands::new(QueueKind::Graphics)?;
                graphics.write(address + 4, &[1])?;
                graphics.wait(address, WaitKind::PLAIN, false)?;
                graphics.write(address + 8, &[2])?;
                let gfx_serial = device.queue_host_on(
                    QueueKind::Graphics,
                    graphics.stream.words(),
                    &[&label],
                    SubmitLayout::Single,
                )?;
                let mut serials = vec![(QueueKind::Graphics, gfx_serial)];
                let reached_at = Instant::now();
                loop {
                    // SAFETY: this marker is disjoint from the guard's gate word. The section
                    // remains mapped and only the GPU writes the marker.
                    if unsafe { cpu.cast::<u32>().add(1).read_volatile() } == 1 {
                        break;
                    }
                    if reached_at.elapsed() > Duration::from_millis(100) {
                        return Err("graphics did not reach the prerequisite label wait".into());
                    }
                    std::thread::yield_now();
                }
                let began = Instant::now();
                for index in 0..8u8 {
                    let queue = if prewarmed {
                        hardware[usize::from(index)]
                    } else {
                        let guest = if index == 0 {
                            Queue::Compute
                        } else {
                            Queue::ComputeQueue(index)
                        };
                        QueueKind::from(warm.assign(&mut device, guest)?)
                    };
                    let mut commands = Commands::new(queue)?;
                    commands.write(address + 0x40 + u64::from(index) * 4, &[1])?;
                    if index == 7 {
                        commands.write(address, &[1])?;
                    }
                    serials.push((
                        queue,
                        device.queue_host_on(
                            queue,
                            commands.stream.words(),
                            &[&label],
                            SubmitLayout::Single,
                        )?,
                    ));
                }
                warm.keep_alive(&mut device, Instant::now())?;
                let done = finished(&mut device, &serials, Duration::from_millis(200));
                let before_rescue = done && !rescued.load(Ordering::SeqCst);
                Ok((serials, before_rescue, began.elapsed()))
            })();
            guard.join().expect("CPU rescue thread");
            let (serials, before_rescue, elapsed) = outcome?;
            if !finished(&mut device, &serials, Duration::from_millis(500)) {
                std::mem::forget(label);
                return Err("first-use burst failed even after CPU rescue".into());
            }
            assert_eq!(word(&label, 8)?, 2);
            let reached: Vec<_> = (0..8)
                .map(|index| word(&label, 0x40 + index * 4))
                .collect::<runtime::Result<_>>()?;
            assert_eq!(reached, vec![1; 8]);
            println!("first-use burst keeper={keeper} prewarmed={prewarmed} before_cpu_rescue={before_rescue} submitted_and_checked={elapsed:?}");
            if !before_rescue {
                failures.push((keeper, prewarmed));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "first-use bursts needed CPU rescue: {failures:?}"
    );
    Ok(())
}
