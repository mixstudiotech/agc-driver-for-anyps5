//! The mirror window: every guest import mapped again at guest VA + 2^40.

use super::*;
use runtime::gpu::agc::surface::emit_memory_copy;

/// Runs `stream` on the graphics queue holding `targets`, and waits for it.
fn run(device: &mut Device, stream: PacketStream, targets: &[&Buffer]) -> runtime::Result<()> {
    let serial = device.submit_host(stream.words(), targets)?;
    device.wait(serial)
}

/// The guest window and the mirror read the same pages; a GPU write through the mirror is a write
/// to the guest page; driver memory in place of a mirror page keeps what was copied there while
/// the guest page changes and takes the GPU's writes; attached again, the page follows the guest
/// page; released, it reads zero.
#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU"]
fn the_mirror_aliases_guest_imports_and_driver_memory_takes_its_place() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let memory = SectionMemory::new();
    let cpu = memory.cpu();
    residency.set_memory(Some(Box::new(memory)))?;
    let a = va::GUEST_WINDOW_BASE;
    let pages: Vec<u64> = (0..4).map(|page| a + page * PAGE).collect();
    let mirrored: Vec<u64> = pages.iter().map(|&guest| va::mirror(guest)).collect();
    let originals = [0x1200_0000, 0x1200_0001, 0x1200_0002, 0x1200_0003];
    let residents = residency.prepare(&mut device, Reach { ranges: &[GuestRange::new(a, PAGE * 4)], computed_addresses: false })?;
    {
        let targets = residency.targets(&residents)?;
        assert_eq!(read_words(&mut device, &targets, &pages)?, originals);
        assert_eq!(read_words(&mut device, &targets, &mirrored)?, originals, "the mirror aliases the guest pages");
    }
    let mut marker = device.allocate_kind(65536, MemoryKind::Readback)?;
    marker.write(0, &0xa11a_5000u32.to_le_bytes())?;
    {
        let mut targets = residency.targets(&residents)?;
        targets.push(&marker);
        run(&mut device, copy_dwords(&[(marker.address(), mirrored[2] + 0x40)])?, &targets)?;
    }
    assert_eq!(cpu.word(pages[2] + 0x40), 0xa11a_5000, "a write through the mirror lands in the guest page");

    // Driver memory in place of page 1's mirror, filled from the guest page.
    let owner = GuestRange::new(pages[1], PAGE);
    assert_eq!(residency.detach_mirror(&mut device, owner, &[])?, [owner]);
    assert!(residency.mirror_detached(owner));
    {
        let mut fill = PacketStream::new();
        emit_memory_copy(&mut fill, false, pages[1], mirrored[1], PAGE)?;
        fill.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
        let mut targets = residency.mirror_targets(a, PAGE * 4).expect("the mirror maps all of it");
        targets.extend(residency.targets(&residents)?);
        run(&mut device, fill, &targets)?;
    }
    cpu.write_word(pages[1], 0xc0ff_ee01);
    {
        let mut targets = residency.mirror_targets(a, PAGE * 4).unwrap();
        targets.extend(residency.targets(&residents)?);
        targets.push(&marker);
        assert_eq!(read_words(&mut device, &targets, &[pages[1], mirrored[1], mirrored[0], mirrored[2]])?, [0xc0ff_ee01, 0x1200_0001, 0x1200_0000, 0x1200_0002]);
        // The GPU writes the driver memory, not the guest page.
        run(&mut device, copy_dwords(&[(marker.address(), mirrored[1] + 0x80)])?, &targets)?;
        assert_eq!(read_words(&mut device, &targets, &[mirrored[1] + 0x80, pages[1] + 0x80])?, [0xa11a_5000, 0]);
    }
    assert_eq!(cpu.word(pages[1] + 0x80), 0);

    // Attached again: the guest page, as the CPU left it.
    residency.attach_mirror(&mut device, owner)?;
    assert!(!residency.mirror_detached(owner) && residency.host_copy_bytes() == 0);
    {
        let targets = residency.targets(&residents)?;
        assert_eq!(read_words(&mut device, &targets, &[mirrored[1]])?, [0xc0ff_ee01]);
    }
    // Released: the mirror reads zero, as unmapped mirror addresses do.
    residency.release_range(&mut device, GuestRange::new(a, PAGE * 4))?;
    assert_eq!(read_words(&mut device, &[], &mirrored)?, [0; 4]);
    drop(marker);
    residency.close(&mut device)?;
    Ok(())
}

/// A program that finds an image at run time reads it through the mirror without naming it,
/// whether or not driver memory is there: the mirror of memory nothing imports reads
/// zero, and work in flight that reads those addresses keeps running while driver memory comes
/// there and goes.
#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU"]
fn mirror_addresses_stay_readable_as_driver_memory_comes_and_goes() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let owner = GuestRange::new(va::GUEST_WINDOW_BASE + (64 << 20), 64 * va::MIRROR_PAGE_BYTES);
    let mirror = va::mirror(owner.address);
    let addresses: Vec<u64> = (0..2048u64).map(|index| mirror + ((index * 0x1004) % owner.bytes & !3)).collect();
    let (probed, zero) = (&addresses[..16], [0u32; 16]);
    assert_eq!(read_words(&mut device, &[], probed)?, zero);

    // Driver memory there is what the addresses reach, and once it has gone they read zero again.
    let mut marker = device.allocate_kind(65536, MemoryKind::Readback)?;
    marker.write(0, &0x600d_c0de_u32.to_le_bytes())?;
    residency.detach_mirror(&mut device, owner, &[])?;
    let mut targets = residency.mirror_targets(owner.address, owner.bytes).expect("the driver memory was made");
    targets.push(&marker);
    let stream = copy_dwords(&probed.iter().map(|&address| (marker.address(), address)).collect::<Vec<_>>())?;
    run(&mut device, stream, &targets)?;
    assert_eq!(read_words(&mut device, &[], probed)?, [0x600d_c0de; 16]);
    residency.attach_mirror(&mut device, owner)?;
    assert_eq!(read_words(&mut device, &[], probed)?, zero);

    // Readers that do not name the memory stay in flight while it comes and goes.
    let output = [device.allocate_kind(65536, MemoryKind::Readback)?];
    let mut image = copy_words(&output[0], &addresses)?.into_words();
    image.extend(host_pm4::nop_fill((host_pm4::IB_ALIGNMENT_DWORDS - image.len() % host_pm4::IB_ALIGNMENT_DWORDS) % host_pm4::IB_ALIGNMENT_DWORDS));
    let readers = device.share_targets(&[&output[0]])?;
    let (started, mut cycles, mut queued) = (Instant::now(), 0u32, 0u32);
    while started.elapsed() < std::time::Duration::from_secs(3) {
        while device.can_queue_host_on(QueueKind::Graphics) {
            device.queue_images(QueueKind::Graphics, std::slice::from_ref(&image), &readers)?;
            queued += 1;
        }
        residency.detach_mirror(&mut device, owner, &[])?;
        residency.attach_mirror(&mut device, owner)?;
        cycles += 1;
    }
    device.wait_idle()?;
    println!("mirror driver memory came and went {cycles} times under {queued} submissions of {} reads each", addresses.len());
    assert_eq!(read_words(&mut device, &[], probed)?, zero);
    drop(readers);
    residency.close(&mut device)?;
    Ok(())
}
