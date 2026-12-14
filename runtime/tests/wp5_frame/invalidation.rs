use super::*;
use agcdrv::amd::defs::cp_gfx11::pfp::WRITE_DATA;
use agcdrv::gpu::agc::queue::warm::WarmQueues;
use agcdrv::residency::Queue;

/// The guest stops using a whole image before unmapping it. Graphics retains it only through
/// the conservative resource list and waits for a compute producer submitted after unmap.
#[test]
#[ignore = "requires an idle mix GPU; must not overlap a game"]
fn mapping_invalidation_releases_unused_copies_before_the_producer_is_submitted() -> Outcome<()> {
    let mut trial = Trial::open()?;
    let output = trial.readback()?;
    let (old_guest, old_host) = trial.texture.pattern(0x1234_ab01)?;
    // SAFETY: no GPU access has been submitted yet.
    unsafe { trial.upload.write(&old_guest)?; }
    let descriptor = trial.texture.tsharp();
    trial.report(descriptor);
    trial.boundary(1)?.ok_or("no initial texture conversion")?;
    trial.compare(&output, &old_host)?;
    assert!(trial.knows(descriptor));

    let mut warm = WarmQueues::open(&mut trial.queues.device)?;
    let producer = QueueKind::from(warm.assign(&mut trial.queues.device, Queue::Compute)?);
    warm.keep_alive(&mut trial.queues.device, Instant::now())?;
    let mut gate = trial.queues.device.allocate_kind(4096, MemoryKind::Readback)?;
    gate.fill(0)?;
    let (cpu, _) = gate.mapping().ok_or("no gate CPU mapping")?;
    // SAFETY: aligned atomic words in a buffer retained through the joined guard and GPU work.
    let label = unsafe { AtomicU32::from_ptr(cpu.cast()) };
    let reached = unsafe { AtomicU32::from_ptr(cpu.add(4).cast()) };
    let write = |stream: &mut PacketStream, address: u64, value: u32| -> agcdrv::Result<()> {
        let control = WRITE_DATA::DST_SEL.field.put(WRITE_DATA::enums::dst_sel::MEMORY)
            | WRITE_DATA::WR_CONFIRM.field.put(1);
        stream.raw_packet(WRITE_DATA::OPCODE, 0, &[control, address as u32, (address >> 32) as u32, value])
    };
    let mut graphics = PacketStream::new();
    graphics.context_control_no_shadowing()?;
    write(&mut graphics, gate.address() + 4, 1)?;
    graphics.wait_memory_at_least(gate.address(), 1, 10)?;

    let outcome = std::thread::scope(|scope| -> Outcome<()> {
        let (release, request) = mpsc::channel();
        let guard = scope.spawn(move || {
            let rescued = request.recv_timeout(Duration::from_millis(600)).is_err();
            label.store(1, Ordering::SeqCst);
            rescued
        });
        let tested = (|| -> Outcome<()> {
            let serial = {
                let mut held = trial.queues.residency.mirror_memory();
                held.push(&gate);
                let targets = trial.queues.device.share_targets(&held)?;
                trial.queues.device.queue_images(QueueKind::Graphics, &[graphics.into_words()], &targets)?
            };
            let deadline = Instant::now() + Duration::from_millis(200);
            while reached.load(Ordering::Acquire) != 1 {
                trial.queues.device.poll();
                if Instant::now() >= deadline { return Err("graphics did not reach its wait".into()); }
                std::thread::yield_now();
            }
            let range = trial.texture.range();
            assert!(!trial.queues.residency.mirror_idle(range));
            let byte_partial = GuestRange::new(range.address + 1, range.bytes - 1);
            assert_eq!(trial.frame.forget(&mut trial.queues, &[byte_partial]).unwrap_err().kind, agcdrv::ErrorKind::Unsupported);
            assert!(trial.knows(descriptor), "rounding a partial release must not permit whole-page invalidation");

            let partial = GuestRange::new(range.address, va::MIRROR_PAGE_BYTES);
            let desc = trial.texture.guest.desc();
            for mip in 0..desc.mip_levels {
                for y in 0..desc.height.div_ceil(1 << mip) {
                    for x in 0..desc.width.div_ceil(1 << mip) {
                        let guest = trial.texture.guest.element_offset(x, y, 0, mip)?;
                        let host = trial.texture.host.element_offset(x, y, 0, mip)?;
                        assert_eq!(guest / partial.bytes, host / partial.bytes, "mip {mip}, ({x}, {y})");
                    }
                }
            }
            trial.frame.forget(&mut trial.queues, &[partial])?;
            assert!(trial.knows(descriptor), "a page-closed cut retains the descriptor for its other live pages");
            let mut partially_released = old_host.clone();
            partially_released[..partial.bytes as usize].copy_from_slice(&old_guest[..partial.bytes as usize]);
            let read = trial.copy_mirror(producer, &output)?;
            Trial::wait(&mut trial.queues.device, producer, read)?;
            Trial::check_bytes(&output, &partially_released)?;

            let invalidated = GuestRange::new(range.address, range.bytes.next_multiple_of(va::GUEST_PAGE_BYTES));
            let started = Instant::now();
            trial.frame.forget(&mut trial.queues, &[invalidated])?;
            let took = started.elapsed();
            assert!(took < Duration::from_millis(200), "invalidation waited for graphics: {took:?}");
            assert_eq!(label.load(Ordering::Acquire), 0, "the producer has not been submitted");
            assert!(!trial.knows(descriptor));
            assert!(!trial.queues.residency.mirror_has_private(range));
            let (new_guest, new_host) = trial.texture.pattern(0x5678_cd02)?;
            // SAFETY: the waiting graphics batch never accesses this guest range.
            unsafe { trial.upload.write(&new_guest)?; }
            let mut signal = PacketStream::new_compute();
            write(&mut signal, gate.address(), 1)?;
            let produced = trial.queues.device.queue_host_on(producer, signal.words(), &[&gate], SubmitLayout::Single)?;
            Trial::wait(&mut trial.queues.device, producer, produced)?;
            Trial::wait(&mut trial.queues.device, QueueKind::Graphics, serial)?;
            trial.compare(&output, &new_guest)?;
            trial.report(descriptor);
            trial.boundary(2)?.ok_or("no replacement texture conversion")?;
            trial.compare(&output, &new_host)?;
            println!("full invalidation {took:?}; producer submitted after invalidation; new alias and replacement copy verified");
            Ok(())
        })();
        let _ = release.send(());
        let rescued = guard.join().expect("invalidation guard");
        if rescued { return Err(format!("invalidation needed CPU rescue: {tested:?}").into()); }
        tested
    });
    outcome?;
    trial.close()
}

/// A texture conversion has not run yet: an invalidation must keep both its destination
/// mapping and its report marks until the Driver writes finish.
#[test]
#[ignore = "requires an idle mix GPU; must not overlap a game"]
fn mapping_invalidation_keeps_a_pending_driver_conversion_intact() -> Outcome<()> {
    let mut trial = Trial::open()?;
    let output = trial.readback()?;
    let (old_guest, old_host) = trial.texture.pattern(0x1234_ab01)?;
    unsafe { trial.upload.write(&old_guest)?; }
    let descriptor = trial.texture.tsharp();
    trial.report(descriptor);
    trial.boundary(1)?.ok_or("no initial conversion")?;
    trial.compare(&output, &old_host)?;
    let (new_guest, _) = trial.texture.pattern(0x5678_cd02)?;
    let new_host = trial.texture.host_texels(&new_guest, &old_host)?;
    unsafe { trial.upload.write(&new_guest)?; }
    let mut gate = trial.queues.device.allocate_kind(4096, MemoryKind::Readback)?;
    gate.fill(0)?;
    let (cpu, _) = gate.mapping().ok_or("no gate mapping")?;
    let label = unsafe { AtomicU32::from_ptr(cpu.cast()) };
    let range = trial.texture.range();
    let driver = std::thread::scope(|scope| -> Outcome<u64> {
        let (release, request) = mpsc::channel();
        let guard = scope.spawn(move || {
            let rescued = request.recv_timeout(TIMEOUT).is_err();
            label.store(1, Ordering::SeqCst);
            rescued
        });
        let tested = (|| -> Outcome<u64> {
            let mut wait = PacketStream::new_compute();
            wait.wait_memory_at_least(gate.address(), 1, 10)?;
            trial.queues.device.queue_host_on(QueueKind::Driver, wait.words(), &[&gate], SubmitLayout::Single)?;
            let serial = trial.boundary(2)?.ok_or("no pending conversion")?;
            assert_eq!(trial.frame.forget(&mut trial.queues, &[range]).unwrap_err().kind, agcdrv::ErrorKind::Busy);
            assert!(trial.knows(descriptor), "Busy must not drop the converted descriptor");
            assert!(trial.queues.residency.mirror_has_private(range));
            assert_eq!(label.load(Ordering::Acquire), 0);
            Ok(serial)
        })();
        let _ = release.send(());
        assert!(!guard.join().expect("conversion guard"), "test needed CPU rescue");
        tested
    })?;
    Trial::wait(&mut trial.queues.device, QueueKind::Driver, driver)?;
    trial.compare(&output, &new_host)?;
    trial.frame.forget(&mut trial.queues, &[range])?;
    trial.compare(&output, &new_guest)?;
    trial.close()
}
