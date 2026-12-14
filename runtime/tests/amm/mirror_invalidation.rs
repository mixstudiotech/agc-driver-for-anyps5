//! Guest mapping invalidation may retire whole mirror runs while unrelated guest work retains
//! them conservatively. These tests use actual native queues and allocation target sets.

use super::*;
use runtime::ErrorKind;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
use std::time::Duration;

const PROMPT: Duration = Duration::from_millis(100);
const FUSE: Duration = Duration::from_millis(750);

fn image(mut stream: PacketStream) -> Vec<u32> {
    stream.pad_to(host_pm4::IB_ALIGNMENT_DWORDS, 0);
    stream.into_words()
}

fn load_word(buffer: &Buffer, index: usize) -> u32 {
    let (cpu, bytes) = buffer.mapping().expect("mapped readback label");
    assert!((index + 1) * 4 <= bytes);
    // SAFETY: the readback mapping lives throughout the experiment; the GPU writes this word.
    unsafe { cpu.cast::<u32>().add(index).read_volatile() }
}

fn store_word(buffer: &Buffer, index: usize, value: u32) {
    let (cpu, bytes) = buffer.mapping().expect("mapped readback label");
    assert!((index + 1) * 4 <= bytes);
    // SAFETY: the buffer owns this aligned coherent readback word throughout its GPU uses.
    unsafe { AtomicU32::from_ptr(cpu.cast::<u32>().add(index)).store(value, SeqCst) };
}

fn reached(buffer: &Buffer, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    let began = Instant::now();
    while load_word(buffer, index) != 1 {
        if began.elapsed() > Duration::from_millis(200) {
            return Err("the queue did not reach its wait".into());
        }
        std::thread::yield_now();
    }
    Ok(())
}

/// Gate zero stays allocated until this scoped fuse joins, including an early error or panic.
/// Cleanup opens the gate only after the experiment has checked GPU completion.
fn guarded<T>(gates: &Buffer, operation: impl FnOnce() -> Result<T, Box<dyn std::error::Error>>) -> Result<T, Box<dyn std::error::Error>> {
    let finished = AtomicBool::new(false);
    let rescued = AtomicBool::new(false);
    let pointer = gates.mapping().ok_or("unmapped fuse gate")?.0 as usize;
    let outcome = std::thread::scope(|scope| {
        scope.spawn(|| {
            let began = Instant::now();
            while !finished.load(SeqCst) && began.elapsed() < FUSE {
                std::thread::sleep(Duration::from_millis(1));
            }
            if !finished.load(SeqCst) {
                rescued.store(true, SeqCst);
                // SAFETY: gates outlives the scoped thread, and this coherent dword is its gate.
                unsafe { AtomicU32::from_ptr(pointer as *mut u32).store(1, SeqCst) };
            }
        });
        let outcome = operation();
        store_word(gates, 0, 1);
        finished.store(true, SeqCst);
        outcome
    });
    let value = outcome?;
    assert!(!rescued.load(SeqCst), "the CPU fuse had to rescue a blocked native queue");
    Ok(value)
}

fn waiting(gates: &Buffer, compute: bool) -> runtime::Result<Vec<u32>> {
    let mut stream = if compute { PacketStream::new_compute() } else { PacketStream::new() };
    copy_dword(&mut stream, gates.address() + 8, gates.address() + 4)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    stream.wait_memory_at_least(gates.address(), 1, 10)?;
    Ok(image(stream))
}

#[test]
#[ignore = "requires Mix AMD WDDM and native graphics/compute queues"]
fn whole_mirror_invalidation_precedes_its_future_compute_producer() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    device.open_compute_queue()?;
    let warm = device.queue_host_on(QueueKind::Compute, &host_pm4::nop_fill(8), &[], runtime::backend::SubmitLayout::Single)?;
    device.wait_on(QueueKind::Compute, warm)?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let memory = SectionMemory::new();
    let cpu = memory.cpu();
    residency.set_memory(Some(Box::new(memory)))?;
    let range = GuestRange::new(va::GUEST_WINDOW_BASE, PAGE);
    let residents = residency.prepare(&mut device, Reach { ranges: &[range], computed_addresses: false })?;
    residency.detach_mirror(&mut device, range, &[])?;
    {
        let mut targets = residency.mirror_targets(range.address, range.bytes).unwrap();
        targets.extend(residency.targets(&residents)?);
        let serial = device.submit_host(copy_dwords(&[(range.address, va::mirror(range.address))])?.words(), &targets)?;
        device.wait(serial)?;
    }
    cpu.write_word(range.address, 0x8877_6655);
    let mut gates = device.allocate_kind(4096, MemoryKind::Readback)?;
    gates.fill(0)?;
    gates.write(8, &1u32.to_le_bytes())?;
    let output = device.allocate_kind(4096, MemoryKind::Readback)?;
    let old = residency.shared_targets_with(&device, &residents, &[&gates, &output])?.clone();
    let result = guarded(&gates, || {
        let graphics = device.queue_images(QueueKind::Graphics, &[waiting(&gates, false)?], &old)?;
        reached(&gates, 1)?;
        assert!(device.sample_completed_on(QueueKind::Graphics).unwrap_or(0) < graphics);
        assert!(!residency.mirror_idle(range));
        assert_eq!(residency.attach_mirror(&mut device, range).unwrap_err().kind, ErrorKind::Busy);
        assert!(residency.can_invalidate_mirror(range));
        let generation = residency.mirror_generation();
        let began = Instant::now();
        assert_eq!(residency.invalidate_mirror(&mut device, range)?, PAGE);
        let elapsed = began.elapsed();
        assert!(elapsed < PROMPT, "invalidation waited for old graphics: {elapsed:?}");
        assert_eq!(residency.mirror_generation(), generation + 1);
        assert!(!residency.mirror_has_private(range));
        assert!(device.sample_completed_on(QueueKind::Graphics).unwrap_or(0) < graphics);
        let mut producer = PacketStream::new_compute();
        copy_dword(&mut producer, va::mirror(range.address), output.address())?;
        copy_dword(&mut producer, gates.address() + 8, gates.address())?;
        producer.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
        let current = residency.shared_targets_with(&device, &residents, &[&gates, &output])?.clone();
        assert!(!Rc::ptr_eq(&old, &current), "invalidation must discard the cached target set");
        let compute = device.queue_images(QueueKind::Compute, &[image(producer)], &current)?;
        device.wait_on(QueueKind::Compute, compute)?;
        device.wait_on(QueueKind::Graphics, graphics)?;
        assert_eq!(words_of(&output, 1)?, [0x8877_6655]);
        println!("whole mirror invalidation: {elapsed:?}, future CQ producer released old GFX without CPU rescue");
        Ok(())
    });
    drop(old);
    result?;
    residency.close(&mut device)?;
    Ok(())
}

#[test]
#[ignore = "requires Mix AMD WDDM and native Driver queue"]
fn driver_uses_block_the_entire_invalidation_before_any_run_changes() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    device.open_driver_queue()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let memory = SectionMemory::new();
    let cpu = memory.cpu();
    residency.set_memory(Some(Box::new(memory)))?;
    let base = va::GUEST_WINDOW_BASE;
    let whole = GuestRange::new(base, PAGE * 2);
    let residents = residency.prepare(&mut device, Reach { ranges: &[whole], computed_addresses: false })?;
    for shared in [false, true] {
        for page in 0..2 { residency.detach_mirror(&mut device, GuestRange::new(base + page * PAGE, PAGE), &[])?; }
        {
            let mut targets = residency.mirror_targets(base, PAGE * 2).unwrap();
            targets.extend(residency.targets(&residents)?);
            let serial = device.submit_host(copy_dwords(&[(base, va::mirror(base)), (base + PAGE, va::mirror(base + PAGE))])?.words(), &targets)?;
            device.wait(serial)?;
        }
        let previous = cpu.word(base);
        cpu.write_word(base, previous + 1);
        let mut gates = device.allocate_kind(4096, MemoryKind::Readback)?;
        gates.fill(0)?;
        gates.write(8, &1u32.to_le_bytes())?;
        let held = {
            let mut targets = residency.mirror_targets(base + PAGE, PAGE).unwrap();
            targets.push(&gates);
            device.share_targets(&targets)?
        };
        let result = guarded(&gates, || {
            let words = waiting(&gates, true)?;
            let serial = if shared { device.queue_images(QueueKind::Driver, &[words], &held)? }
                else {
                    let mut targets = residency.mirror_targets(base + PAGE, PAGE).unwrap();
                    targets.push(&gates);
                    device.queue_host_on(QueueKind::Driver, &words, &targets, runtime::backend::SubmitLayout::Single)?
                };
            reached(&gates, 1)?;
            assert!(device.sample_completed_on(QueueKind::Driver).unwrap_or(0) < serial);
            let generation = residency.mirror_generation();
            let began = Instant::now();
            assert!(!residency.can_invalidate_mirror(whole));
            assert_eq!(residency.invalidate_mirror(&mut device, whole).unwrap_err().kind, ErrorKind::Busy);
            assert!(began.elapsed() < PROMPT);
            assert_eq!(residency.mirror_generation(), generation);
            assert!(residency.mirror_detached(whole));
            let first = residency.mirror_targets(base, PAGE).unwrap();
            assert_eq!(read_words(&mut device, &first, &[va::mirror(base)])?, [previous], "the idle first run must stay mapped when the second is Driver-busy");
            store_word(&gates, 0, 1);
            device.wait_on(QueueKind::Driver, serial)?;
            assert!(residency.can_invalidate_mirror(whole));
            assert_eq!(residency.invalidate_mirror(&mut device, whole)?, PAGE * 2);
            assert!(!residency.mirror_has_private(whole));
            Ok(())
        });
        drop(held);
        result?;
        assert_eq!(read_words(&mut device, &residency.targets(&residents)?, &[va::mirror(base)])?, [previous + 1]);
    }
    residency.close(&mut device)?;
    Ok(())
}

#[test]
#[ignore = "requires Mix AMD WDDM guest mirror mappings"]
fn a_complete_owner_cannot_invalidate_only_part_of_an_actual_private_run() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let whole = GuestRange::new(va::GUEST_WINDOW_BASE, PAGE * 2);
    let owner = GuestRange::new(whole.address + PAGE, PAGE);
    residency.detach_mirror(&mut device, whole, &[])?;
    assert!(residency.detach_mirror(&mut device, owner, &[])?.is_empty());
    let generation = residency.mirror_generation();
    assert!(!residency.can_invalidate_mirror(owner));
    assert!(!residency.window().guest_window().can_invalidate_mirror(owner.address, owner.bytes));
    assert_eq!(residency.invalidate_mirror(&mut device, owner).unwrap_err().kind, ErrorKind::Busy);
    assert_eq!(residency.mirror_generation(), generation);
    assert!(residency.mirror_detached(whole));
    assert!(residency.can_invalidate_mirror(whole));
    assert_eq!(residency.invalidate_mirror(&mut device, whole)?, whole.bytes);
    assert!(!residency.mirror_has_private(whole));
    assert_eq!(read_words(&mut device, &[], &[va::mirror(whole.address), va::mirror(owner.address)])?, [0, 0]);
    residency.close(&mut device)?;
    Ok(())
}
