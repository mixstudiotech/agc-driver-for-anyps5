//! The real WDDM eight-entry boundary, with ordered memory writes and fail-before-submit checks.
use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const GUARD: u32 = 0xa7a7_a7a7;
const SHARED: u64 = 0x100;
const SLOTS: u64 = 0x200;

fn images(queue: QueueKind, address: u64) -> runtime::Result<Vec<Vec<u32>>> {
    (0..8).map(|index| {
        let mut commands = Commands::new(queue)?;
        commands.write(address + SHARED, &[index + 1])?;
        let mut copy = [0; Copy::WORDS as usize];
        Copy::SRC_SEL.set(&mut copy, Copy::enums::src_sel::TC_L2);
        Copy::DST_SEL.set(&mut copy, Copy::enums::dst_sel::TC_L2);
        Copy::WR_CONFIRM.set(&mut copy, 1);
        copy[2] = (address + SHARED) as u32;
        copy[3] = ((address + SHARED) >> 32) as u32;
        let destination = address + SLOTS + u64::from(index) * 4;
        copy[4] = destination as u32;
        copy[5] = (destination >> 32) as u32;
        commands.stream.raw_packet(Copy::OPCODE, 0, &copy[1..])?;
        commands.stream.pad_to(8, 0);
        Ok(commands.stream.into_words())
    }).collect()
}

fn verify(buffer: &Buffer, shared: u32) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = buffer.read()?;
    for (index, bytes) in bytes.chunks_exact(4).enumerate() {
        let offset = index as u64 * 4;
        let expected = if offset == SHARED { shared }
            else if (SLOTS..SLOTS + 8 * 4).contains(&offset) { ((offset - SLOTS) / 4) as u32 + 1 }
            else { GUARD };
        let actual = u32::from_le_bytes(bytes.try_into()?);
        assert_eq!(actual, expected, "IB ordering/guard mismatch at byte {offset:#x}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the dedicated mix GPU; real 8-IB execution and 9-IB preflight rejection"]
fn eight_real_ibs_execute_in_order_and_ninth_is_rejected_without_poisoning() -> Result<(), Box<dyn std::error::Error>> {
    let done = AtomicBool::new(false);
    let began = Instant::now();
    let phase_started = AtomicU64::new(0);
    let next_phase = || phase_started.store(began.elapsed().as_millis() as u64, Ordering::Release);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Acquire) {
                let elapsed = began.elapsed().as_millis() as u64;
                if elapsed.saturating_sub(phase_started.load(Ordering::Acquire)) >= 900 {
                    eprintln!("IB-capacity watchdog: a native phase/cleanup exceeded 900 ms");
                    std::process::exit(87);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let outcome = (|| -> Result<(), Box<dyn std::error::Error>> {
            let mut device = Device::open()?;
            next_phase();
            device.open_compute_queue()?;
            for queue in [QueueKind::Graphics, QueueKind::Compute] {
                next_phase();
                let mut results = device.allocate_kind(4096, MemoryKind::Readback)?;
                results.fill(0xa7)?;
                let targets = device.share_targets(&[&results])?;
                let images = images(queue, results.address())?;
                let serial = device.queue_images(queue, &images, &targets)?;
                if !finished(&mut device, &[(queue, serial)], FINISH) {
                    eprintln!("IB-capacity: eight IBs did not retire within 500 ms");
                    std::process::exit(88);
                }
                verify(&results, 8)?;
                next_phase();
                let _ = device.take_queue_timings();
                let mut nine = images.clone();
                nine.push(images[0].clone());
                let error = device.queue_images(queue, &nine, &targets).unwrap_err();
                assert_eq!(error.kind, runtime::ErrorKind::InvalidInput);
                let error = device.queue_images_after(queue, &[runtime::gpu::agc::NOP_PAD; 8], &images, &targets).unwrap_err();
                assert_eq!(error.kind, runtime::ErrorKind::InvalidInput);
                assert_eq!(device.take_queue_timings().submissions, 0, "invalid lists reached KMT");
                verify(&results, 8)?;
                next_phase();
                let one = device.queue_images(queue, &images[..1], &targets)?;
                assert_eq!(one, serial + 1, "rejected requests consumed a serial");
                if !finished(&mut device, &[(queue, one)], FINISH) {
                    eprintln!("IB-capacity: one-IB recovery did not retire within 500 ms");
                    std::process::exit(88);
                }
                verify(&results, 1)?;
                next_phase();
                let eight = device.queue_images(queue, &images, &targets)?;
                assert_eq!(eight, one + 1);
                if !finished(&mut device, &[(queue, eight)], FINISH) {
                    eprintln!("IB-capacity: eight-IB recovery did not retire within 500 ms");
                    std::process::exit(88);
                }
                verify(&results, 8)?;
                next_phase();
                println!("IB_CAPACITY {queue:?}: 8 ordered writes/copies+full guards PASS; raw9/preamble+8 rejected before KMT; subsequent1/8 PASS serials={serial}/{one}/{eight}");
            }
            Ok(())
        })();
        done.store(true, Ordering::Release);
        outcome
    })
}
