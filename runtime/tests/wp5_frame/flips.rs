//! Cross-queue display mailboxes through the actual HostDevice submission pump.
use super::upload::{BASE, BYTES, Upload};
use agcdrv::agc::{
    cmd::Encoders,
    driver::{
        anyps5::GuestArena,
        device::{Engine, Submission},
        flips::Flips,
    },
    target::{Notice, Op, Queue},
};
use agcdrv::gpu::agc::{device::HostDevice, Amd};
use shader::TargetIsa;
use std::{
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};

mod harness {
    pub type Outcome<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;
    pub const TIMEOUT: std::time::Duration = std::time::Duration::from_millis(400);
}
#[path = "../wp4_display/video_out.rs"]
mod video_out;

/// Flips of two guest queues to one buffer are all delivered, and a wait for the buffer goes on
/// only when the last of them has been read.
#[test]
#[ignore = "requires a WDDM AMD GPU and real section-backed guest imports; not yet run since submission became direct (2026-11-21)"]
fn cross_queue_flips_are_delivered_and_the_last_reader_holds_the_buffer() -> super::Outcome<()> {
    const PER_QUEUE: u32 = 12;
    let arena = &Arc::new(Upload::new()?);
    let flips = &Arc::new(Flips::default());
    let device = &mut HostDevice::open(&Amd::new(TargetIsa::Gfx115)?, flips.clone(), arena.clone())?;
    device.synchronize()?;
    const SECOND: u64 = BASE + 0x2000;
    const ENTER: u64 = BASE + 0x4000;
    const AFTER: u64 = ENTER + 4;
    let output = video_out::TestVideoOut::register(&flips, false)
        .map_err(|error| -> Box<dyn std::error::Error> { error })?;
    let encode = |op: Op<'_>, queue| -> agcdrv::Result<Vec<u32>> {
        let encoder = Encoders::get()?.encoder();
        let mut words = vec![0; encoder.size(&op, queue)? as usize];
        encoder.write(&op, queue, &mut words)?;
        Ok(words)
    };
    let write = |address, value| {
        encode(
            Op::WriteData {
                dst: 5,
                pfp: false,
                address,
                values: &[value],
                increment: true,
                confirm: true,
                abi_control: 0,
            },
            Queue::Graphics,
        )
    };
    let view = arena
        .map_import_alias(BASE, BYTES)
        .map_err(|why| format!("test alias refused {why}"))?;
    let word = |address: u64| unsafe {
        AtomicU32::from_ptr(
            view.as_ptr()
                .cast::<u8>()
                .add((address - BASE) as usize)
                .cast(),
        )
    };
    {
        let mut bytes = vec![0; 0x4008];
        let mut expected = Vec::new();
        let mut lengths = Vec::new();
        for (which, queue) in [Queue::Graphics, Queue::Compute].into_iter().enumerate() {
            let mut stream = Vec::new();
            for i in 0..PER_QUEUE {
                let mode = which as u32 * PER_QUEUE + i;
                expected.push(mode);
                let flip = encode(
                    Op::Notice(Notice::Flip {
                        video_out: video_out::OUTPUT,
                        buffer: 0,
                        mode,
                        argument: i64::from(mode) | 0x1234_0000_0000,
                    }),
                    queue,
                )?;
                stream.extend(flip);
            }
            lengths.push(stream.len() as u32);
            let at = if which == 0 {
                0
            } else {
                (SECOND - BASE) as usize
            };
            for (target, value) in bytes[at..].chunks_exact_mut(4).zip(stream) {
                target.copy_from_slice(&value.to_le_bytes());
            }
        }
        unsafe {
            arena.write(&bytes)?;
        }
        device.submit(&Submission {
            queue: 0,
            address: BASE,
            dwords: lengths[0],
        })?;
        device.submit(&Submission {
            queue: 0x20,
            address: SECOND,
            dwords: lengths[1],
        })?;
        let mut delivered = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        let result = (|| -> super::Outcome<()> {
            while device.busy() {
                device.poll()?;
                delivered.extend(output.extras());
                assert!(
                    Instant::now() < deadline,
                    "delivered {}/{}, GPU busy {}",
                    delivered.len(),
                    expected.len(),
                    device.busy()
                );
                std::thread::yield_now();
            }
            while delivered.len() < expected.len() {
                delivered.push(output.next().map_err(|error| -> Box<dyn std::error::Error> { error })?);
            }
            assert!(delivered.windows(2).all(|pair| pair[0].frame < pair[1].frame && pair[0].at <= pair[1].at));
            let mut actual: Vec<_> = delivered
                .iter()
                .map(|delivery| {
                    assert_eq!(
                        delivery.info.argument,
                        i64::from(delivery.info.mode) | 0x1234_0000_0000
                    );
                    delivery.info.mode
                })
                .collect();
            actual.sort_unstable();
            assert_eq!(actual, expected);
            let mut wait = write(ENTER, 1)?;
            wait.extend(encode(
                Op::Notice(Notice::WaitFlipDone {
                    video_out: video_out::OUTPUT,
                    buffer: 0,
                }),
                Queue::Graphics,
            )?);
            wait.extend(write(AFTER, 1)?);
            let mut wait_bytes = vec![0; 0x4008];
            for (target, value) in wait_bytes.chunks_exact_mut(4).zip(&wait) {
                target.copy_from_slice(&value.to_le_bytes());
            }
            unsafe {
                arena.write(&wait_bytes)?;
            }
            device.submit(&Submission {
                queue: 0,
                address: BASE,
                dwords: wait.len() as u32,
            })?;
            while word(ENTER).load(Ordering::Acquire) == 0 {
                device.poll()?;
                assert!(Instant::now() < deadline, "render wait was not reached");
            }
            for &delivery in &delivered[..delivered.len() - 1] {
                assert!(output.present(delivery));
            }
            let held_until = Instant::now() + Duration::from_millis(20);
            while Instant::now() < held_until {
                device.poll()?;
                std::thread::yield_now();
            }
            assert_eq!(
                word(AFTER).load(Ordering::Acquire),
                0,
                "last read still owns the buffer"
            );
            assert!(output.present(*delivered.last().unwrap()));
            while device.busy() {
                device.poll()?;
                assert!(
                    Instant::now() < deadline,
                    "render wait did not resume after the final read"
                );
            }
            assert_eq!(word(AFTER).load(Ordering::Acquire), 1);
            println!(
                "HostDevice: {} cross-queue flips delivered before presentation; final reader protected GPU reuse",
                delivered.len()
            );
            Ok(())
        })();
        // Also release every outstanding test reservation on an assertion or I/O error.
        for delivery in delivered {
            output.present(delivery);
        }
        result?;
    }
    device.wait_idle()?;
    device.close();
    arena.unmap_import_alias(view);
    Ok(())
}
