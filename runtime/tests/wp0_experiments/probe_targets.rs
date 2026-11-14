use crate::harness::{Gpu, Ib, Mapped, Outcome, Words};
use agcdrv::amd::defs::cp_gfx11::pfp::WAIT_REG_MEM;
use agcdrv::backend::platform::{MemoryKind, QueueKind};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn private_probe_buffers_do_not_rebuild_the_resident_set() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let gate = gpu.memory(4096, MemoryKind::Readback)?;
    let mut resident = Vec::new();
    for _ in 0..128 {
        resident.push(gpu.memory(4096, MemoryKind::Device)?);
    }
    let mut stable: Vec<_> = resident.iter().collect();
    stable.push(&gate);
    let set = gpu.device.share_targets(&stable)?;
    let serial =
        gpu.device
            .queue_images_after(QueueKind::Graphics, &[], &[vec![0xffff_1000; 8]], &set)?;
    assert!(gpu.finished(QueueKind::Graphics, serial));
    let _ = gpu.device.take_queue_timings();

    for i in 0..32 {
        let result = gpu.memory(4096, MemoryKind::Readback)?;
        let mut branch = gpu.memory(4096, MemoryKind::Commands)?;
        let mut body = Ib::graphics();
        body.write(result.address(), &[0x7100_0000 | i])?;
        let body = body.finish();
        branch.write(0, &bytes(&body))?;
        let mut main = Ib::graphics();
        main.indirect(branch.address(), body.len() as u32, false)?;
        let serial = gpu.device.queue_images_after_with_extra(
            QueueKind::Graphics,
            &[],
            &[main.finish()],
            &set,
            &[&result, &branch],
        )?;
        assert!(gpu.finished(QueueKind::Graphics, serial));
        assert_eq!(Words::of(&result)?.u32(0), 0x7100_0000 | i);
    }
    let timings = gpu.device.take_queue_timings();
    assert_eq!(timings.submissions, 32);
    assert_eq!(timings.target_sets, 0);
    assert_eq!(timings.targets, 64);
    println!(
        "32 real IB probes, 129 resident buffers: target_sets={}, listed_private_targets={}",
        timings.target_sets, timings.targets
    );

    let baseline = gpu.device.live_allocations();
    let result = gpu.memory(4096, MemoryKind::Readback)?;
    let (result_cpu, _) = result.mapping().ok_or("probe result is not mapped")?;
    let mut branch = gpu.memory(4096, MemoryKind::Commands)?;
    let mut body = Ib::graphics();
    body.write(result.address(), &[0x1234_5678])?;
    body.write(gate.address(), &[1])?;
    let body = body.finish();
    branch.write(0, &bytes(&body))?;
    let mut main = Ib::graphics();
    main.indirect(branch.address(), body.len() as u32, false)?;
    let mut wait = [0; WAIT_REG_MEM::WORDS as usize];
    WAIT_REG_MEM::MEM_SPACE.set(&mut wait, WAIT_REG_MEM::enums::mem_space::MEMORY_SPACE);
    WAIT_REG_MEM::FUNCTION.set(
        &mut wait,
        WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
    );
    WAIT_REG_MEM::POLL_INTERVAL.set(&mut wait, 10);
    let release_address = gate.address() + 4;
    wait[2] = release_address as u32;
    wait[3] = (release_address >> 32) as u32;
    wait[4] = 1;
    wait[5] = u32::MAX;
    main.stream
        .raw_packet(WAIT_REG_MEM::OPCODE, 0, &wait[1..])?;
    let serial = gpu.device.queue_images_after_with_extra(
        QueueKind::Graphics,
        &[],
        &[main.finish()],
        &set,
        &[&result, &branch],
    )?;
    drop(result);
    drop(branch);

    let mapped = Mapped::of(&gate)?;
    let (cpu, _) = gate.mapping().ok_or("gate is not mapped")?;
    // SAFETY: the stable set and gate retain this aligned mapping until the watchdog joins.
    let release = unsafe { AtomicU32::from_ptr(cpu.add(4).cast()) };
    std::thread::scope(|scope| -> Outcome<()> {
        let (stop, request) = mpsc::channel();
        let watchdog = scope.spawn(move || {
            let _ = request.recv_timeout(Duration::from_millis(400));
            release.store(1, Ordering::SeqCst);
        });
        let started = Instant::now();
        while mapped.u32(0) != 1 && started.elapsed() < Duration::from_millis(300) {
            std::thread::yield_now();
        }
        assert_eq!(mapped.u32(0), 1, "private branch did not execute");
        assert!(
            gpu.device.live_allocations() >= baseline + 2,
            "in-flight extras were released early"
        );
        // SAFETY: Held retains this allocation while the main IB waits for release below.
        assert_eq!(
            unsafe { result_cpu.cast::<u32>().read_volatile() },
            0x1234_5678
        );
        release.store(1, Ordering::SeqCst);
        let _ = stop.send(());
        watchdog.join().map_err(|_| "probe watchdog panicked")?;
        assert!(gpu.finished(QueueKind::Graphics, serial));
        Ok(())
    })?;
    assert_eq!(gpu.device.live_allocations(), baseline);
    let timings = gpu.device.take_queue_timings();
    assert_eq!((timings.target_sets, timings.targets), (0, 2));
    println!("Dropped private result/branch survived until the fenced submission retired");
    Ok(())
}
