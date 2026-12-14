//! Real WDDM page cuts. This tests VM/lifetime semantics; retile page closure is the caller's
//! separate obligation. All native tests are ignored and must be run alone on mix.
use super::*;
use runtime::gpu::agc::surface::emit_memory_copy;
use runtime::{ErrorKind, backend::SubmitLayout};

const BLOCK: u64 = 64 << 10;
use std::{
    rc::Rc,
    sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst},
    time::Duration,
};

fn image(mut stream: PacketStream) -> Vec<u32> {
    stream.pad_to(host_pm4::IB_ALIGNMENT_DWORDS, 0);
    stream.into_words()
}

fn word(buffer: &Buffer, index: usize) -> u32 {
    let (cpu, bytes) = buffer.mapping().expect("coherent readback");
    assert!(index * 4 + 4 <= bytes);
    unsafe { AtomicU32::from_ptr(cpu.cast::<u32>().add(index)).load(SeqCst) }
}

fn guarded<T>(
    gates: &Buffer,
    operation: impl FnOnce() -> Result<T, Box<dyn std::error::Error>>,
) -> Result<T, Box<dyn std::error::Error>> {
    let finished = AtomicBool::new(false);
    let rescued = AtomicBool::new(false);
    let pointer = gates.mapping().ok_or("unmapped gate")?.0 as usize;
    let outcome = std::thread::scope(|scope| {
        scope.spawn(|| {
            let began = Instant::now();
            while !finished.load(SeqCst) {
                if began.elapsed() >= Duration::from_millis(750) {
                    rescued.store(true, SeqCst);
                    unsafe { AtomicU32::from_ptr(pointer as *mut u32).store(1, SeqCst) };
                }
                if began.elapsed() >= Duration::from_millis(900) {
                    eprintln!("partial-mirror watchdog: native phase/cleanup exceeded 900 ms");
                    std::process::exit(89);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let outcome = operation();
        unsafe { AtomicU32::from_ptr(pointer as *mut u32).store(1, SeqCst) };
        finished.store(true, SeqCst);
        outcome
    });
    let value = outcome?;
    assert!(
        !rescued.load(SeqCst),
        "CPU rescue was required; this is not a progress pass"
    );
    Ok(value)
}

/// The closure owns all native objects, so its destructors finish before this watchdog stops,
/// including on an error after the inner gate fuse has already returned.
fn watched<T>(
    operation: impl FnOnce() -> Result<T, Box<dyn std::error::Error>>,
) -> Result<T, Box<dyn std::error::Error>> {
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let began = Instant::now();
            while !finished.load(SeqCst) {
                if began.elapsed() >= Duration::from_millis(900) {
                    eprintln!(
                        "partial-mirror watchdog: fixture and native cleanup exceeded 900 ms"
                    );
                    std::process::exit(90);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let result = operation();
        finished.store(true, SeqCst);
        result
    })
}

#[test]
#[ignore = "requires the dedicated mix GPU: partial VA remap while old GFX awaits a future CQ"]
fn partial_mirror_cut_keeps_both_sides_and_allows_a_future_compute_producer()
-> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    watched(|| {
        let mut device = Device::open()?;
        device.open_compute_queue()?;
        let warm = device.queue_host_on(
            QueueKind::Compute,
            &host_pm4::nop_fill(8),
            &[],
            SubmitLayout::Single,
        )?;
        device.wait_on(QueueKind::Compute, warm)?;
        // A failed/quarantined device may retain the imports until process exit. Keep their CPU
        // aliases mapped on every early return, including setup failures before the guarded phase.
        let mut source = std::mem::ManuallyDrop::new(SectionView::with_pages(3 * BLOCK / PAGE));
        let mut replacement = std::mem::ManuallyDrop::new(SectionView::with_pages(BLOCK / PAGE));
        let pattern = |page: u32, word: usize| 0x51a0_0000 ^ (page << 20) ^ word as u32 * 0x0101;
        for page in 0..3 {
            for index in 0..BLOCK as usize / 4 {
                unsafe {
                    source
                        .view
                        .Value
                        .cast::<u32>()
                        .add(page * BLOCK as usize / 4 + index)
                        .write(pattern(page as u32, index))
                };
            }
        }
        for index in 0..BLOCK as usize / 4 {
            unsafe {
                replacement
                    .view
                    .Value
                    .cast::<u32>()
                    .add(index)
                    .write(pattern(7, index))
            };
        }
        let base = va::GUEST_WINDOW_BASE;
        let cut = GuestRange::new(base + BLOCK, BLOCK);
        let mut window = device.reserve_guest_window(base, base + va::IMPORT_WINDOW_BYTES)?;
        window.reserve_mirror(&mut device)?;
        unsafe {
            window.import_backing(
                &mut device,
                1,
                base,
                3 * BLOCK,
                source.view.Value.cast(),
                ImportCache::Cached,
            )?;
            window.import_backing(
                &mut device,
                2,
                base + 4 * BLOCK,
                BLOCK,
                replacement.view.Value.cast(),
                ImportCache::Cached,
            )?;
        }
        let private_start = base + PAGE;
        let private_bytes = 3 * BLOCK - PAGE - 4096;
        window.detach_mirror(&mut device, private_start, private_bytes)?;
        let physical = window.mirror_physical_bytes();
        assert_eq!(
            physical,
            GuestWindow::mirror_allocation_bytes(private_bytes)
        );
        {
            let mut targets = window.mirror_targets(base, 3 * BLOCK).unwrap();
            targets.push(window.backing(1).unwrap());
            let mut copy = PacketStream::new();
            emit_memory_copy(
                &mut copy,
                false,
                private_start,
                va::mirror(private_start),
                private_bytes,
            )?;
            copy.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
            let serial = device.submit_host(copy.words(), &targets)?;
            device.wait(serial)?;
        }
        let mut gates = device.allocate_kind(4096, MemoryKind::Readback)?;
        gates.fill(0)?;
        gates.write(8, &1u32.to_le_bytes())?;
        let mut output = device.allocate_kind((5 * BLOCK + 4096) as usize, MemoryKind::Readback)?;
        output.fill(0xa7)?;
        let old = {
            let mut targets = window.mirror_targets(base, 3 * BLOCK).unwrap();
            targets.extend([&gates, &output]);
            device.share_targets(&targets)?
        };
        let outcome = guarded(&gates, || {
            let mut waiter = PacketStream::new();
            copy_dword(&mut waiter, gates.address() + 8, gates.address() + 4)?;
            waiter.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
            waiter.wait_memory_at_least(gates.address(), 1, 10)?;
            emit_memory_copy(
                &mut waiter,
                false,
                va::mirror(base),
                output.address(),
                BLOCK,
            )?;
            emit_memory_copy(
                &mut waiter,
                false,
                va::mirror(base + 2 * BLOCK),
                output.address() + BLOCK,
                BLOCK,
            )?;
            let graphics = device.queue_images(QueueKind::Graphics, &[image(waiter)], &old)?;
            let began = Instant::now();
            while word(&gates, 1) != 1 {
                if began.elapsed() > Duration::from_millis(150) {
                    return Err("old GFX did not reach its gate".into());
                }
                std::thread::yield_now();
            }
            assert!(!window.mirror_idle(private_start));
            assert!(!window.can_invalidate_mirror(cut.address, cut.bytes));
            assert!(window.can_invalidate_mirror_pages(cut.address, cut.bytes));
            window.split_binding(cut.address);
            window.split_binding(cut.end());
            window.release_bindings_zero(&mut device, cut.address, cut.bytes)?;
            window.bind_backing(&mut device, cut.address, cut.bytes, 2, 0)?;
            let before = Instant::now();
            assert_eq!(
                window.invalidate_mirror_pages(&mut device, cut.address, cut.bytes)?,
                BLOCK
            );
            assert!(
                before.elapsed() < Duration::from_millis(100),
                "partial cut waited for old GFX"
            );
            assert_eq!(
                window.mirror_physical_bytes(),
                physical,
                "a cut does not free its physical backing"
            );
            assert!(window.mirror_memory(cut.address).is_none());
            assert_eq!(
                window.mirror_memory(private_start).unwrap().address(),
                window.mirror_memory(cut.end()).unwrap().address()
            );
            assert_eq!(
                window
                    .attach_mirror(&mut device, private_start)
                    .unwrap_err()
                    .kind,
                ErrorKind::Busy
            );
            let current = {
                let mut targets = window.mirror_targets(base, 3 * BLOCK).unwrap();
                targets.extend([&gates, &output]);
                device.share_targets(&targets)?
            };
            assert!(!Rc::ptr_eq(&old, &current));
            let mut producer = PacketStream::new_compute();
            emit_memory_copy(
                &mut producer,
                true,
                va::mirror(base),
                output.address() + 2 * BLOCK,
                3 * BLOCK,
            )?;
            copy_dword(&mut producer, gates.address() + 8, gates.address())?;
            producer.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
            let compute = device.queue_images(QueueKind::Compute, &[image(producer)], &current)?;
            device.wait_on(QueueKind::Compute, compute)?;
            device.wait_on(QueueKind::Graphics, graphics)?;
            let bytes = output.read()?;
            for (index, bytes) in bytes.chunks_exact(4).enumerate() {
                let page = index / (BLOCK as usize / 4);
                let expected = [0, 2, 0, 7, 2].get(page).map_or(0xa7a7_a7a7, |&page| {
                    pattern(page, index % (BLOCK as usize / 4))
                });
                assert_eq!(
                    u32::from_le_bytes(bytes.try_into().unwrap()),
                    expected,
                    "pixel/guard word {index}"
                );
            }
            Ok(())
        });
        drop(old);
        outcome?;
        window.attach_mirror(&mut device, private_start)?;
        assert_eq!(
            window.mirror_physical_bytes(),
            physical,
            "suffix still owns the full allocation"
        );
        window.attach_mirror(&mut device, cut.end())?;
        window.reap_mirror_memory(&mut device)?;
        assert_eq!(window.mirror_physical_bytes(), 0);
        drop(window);
        unsafe {
            std::mem::ManuallyDrop::drop(&mut replacement);
            std::mem::ManuallyDrop::drop(&mut source);
        }
        println!(
            "partial mirror: new PA visible to future CQ; both old GFX sides unchanged; full guards; no CPU rescue; physical charge kept until last fragment"
        );
        Ok(())
    })
}

#[test]
#[ignore = "requires dedicated mix GPU: direct/shared Driver guards and generic fragment ownership"]
fn partial_mirror_driver_guards_preserve_owners_generation_and_physical_charge()
-> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    watched(|| {
        let mut device = Device::open()?;
        device.open_driver_queue()?;
        let mut residency =
            GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
        residency.set_memory(Some(Box::new(SectionMemory::with_sections(1, 3))))?;
        let whole = GuestRange::new(va::GUEST_WINDOW_BASE, 3 * PAGE);
        let cut = GuestRange::new(whole.address + PAGE, PAGE);
        let residents = residency.prepare(
            &mut device,
            Reach {
                ranges: &[whole],
                computed_addresses: false,
            },
        )?;
        assert_eq!(
            residency.mapped_parts(GuestRange::new(whole.address + 3, whole.bytes - 6)),
            [GuestRange::new(whole.address + 3, whole.bytes - 6)]
        );
        for shared in [false, true] {
            residency.detach_mirror_parts(&mut device, whole, &[whole], &[])?;
            let mut gates = device.allocate_kind(4096, MemoryKind::Readback)?;
            gates.fill(0)?;
            gates.write(8, &1u32.to_le_bytes())?;
            let held = residency
                .shared_targets_with(&device, &residents, &[&gates])?
                .clone();
            let generation = residency.mirror_generation();
            let physical = residency.host_copy_bytes();
            let mapped = residency.host_copy_mapped_bytes();
            let outcome = guarded(&gates, || {
                let mut waiter = PacketStream::new_compute();
                copy_dword(&mut waiter, gates.address() + 8, gates.address() + 4)?;
                waiter.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
                waiter.wait_memory_at_least(gates.address(), 1, 10)?;
                let words = image(waiter);
                let serial = if shared {
                    device.queue_images(QueueKind::Driver, &[words], &held)?
                } else {
                    let mut targets = residency
                        .mirror_targets(whole.address, whole.bytes)
                        .unwrap();
                    targets.push(&gates);
                    device.queue_host_on(
                        QueueKind::Driver,
                        &words,
                        &targets,
                        SubmitLayout::Single,
                    )?
                };
                let began = Instant::now();
                while word(&gates, 1) != 1 {
                    if began.elapsed() > Duration::from_millis(150) {
                        return Err("Driver did not reach its gate".into());
                    }
                    std::thread::yield_now();
                }
                assert!(!residency.can_invalidate_mirror_pages(cut));
                assert_eq!(
                    residency
                        .invalidate_mirror_pages(&mut device, cut)
                        .unwrap_err()
                        .kind,
                    ErrorKind::Busy
                );
                assert_eq!(residency.mirror_generation(), generation);
                assert_eq!(residency.host_copy_bytes(), physical);
                assert_eq!(residency.host_copy_mapped_bytes(), mapped);
                assert!(residency.mirror_detached(whole));
                assert!(
                    Rc::ptr_eq(
                        &held,
                        residency.shared_targets_with(&device, &residents, &[&gates])?
                    ),
                    "Busy must preserve the cached target set"
                );
                let (cpu, _) = gates.mapping().unwrap();
                unsafe { AtomicU32::from_ptr(cpu.cast::<u32>()).store(1, SeqCst) };
                device.wait_on(QueueKind::Driver, serial)?;
                assert!(residency.can_invalidate_mirror_pages(cut));
                assert_eq!(residency.invalidate_mirror_pages(&mut device, cut)?, PAGE);
                assert_eq!(residency.mirror_generation(), generation + 1);
                assert_eq!(residency.host_copy_mapped_bytes(), mapped - PAGE);
                assert_eq!(residency.host_copy_bytes(), physical);
                assert!(
                    !Rc::ptr_eq(
                        &held,
                        residency.shared_targets_with(&device, &residents, &[&gates])?
                    ),
                    "a successful cut must invalidate the cached target set"
                );
                assert!(!residency.mirror_detached(whole));
                assert!(residency.mirror_detached(GuestRange::new(whole.address, PAGE)));
                assert!(residency.mirror_detached(GuestRange::new(cut.end(), PAGE)));
                Ok(())
            });
            drop(held);
            outcome?;
            residency.attach_mirror(&mut device, whole)?;
            residency.reap_mirror_memory(&mut device)?;
            assert_eq!(residency.host_copy_mapped_bytes(), 0);
            assert_eq!(residency.host_copy_bytes(), 0);
        }
        let _ = residents;
        residency.close(&mut device)?;
        println!(
            "partial mirror: direct and Weak-TargetSet Driver uses reject before mutation; original whole owner releases both surviving fragments without strong-count failure"
        );
        Ok(())
    })
}
