//! Complete subpage image release must fall back to an idle shared-page restore, rather than
//! waiting forever for byte alignment that GPU retirement cannot change.

use super::*;
use agcdrv::amd::{
    defs::cp_gfx11::pfp::WRITE_DATA,
    surface::tiling::{SW_4KB_D, SW_4KB_S},
};
use agcdrv::gpu::agc::queue::warm::WarmQueues;
use agcdrv::residency::Queue;
use std::sync::atomic::AtomicBool;

const PAGE: u64 = 4096;

struct Slot {
    words: [u32; 8],
    range: GuestRange,
    guest: SurfaceLayout,
    host: SurfaceLayout,
    level: u32,
    extent: u32,
}

impl Slot {
    fn new(offset: u32, extent: u32) -> Outcome<Self> {
        let address = BASE + u64::from(offset);
        let field = extent - 1;
        let words = [
            (address >> 8) as u32,
            (address >> 40) as u32 | (71 << 20) | ((field & 3) << 30),
            (field >> 2) | (field << 14),
            (9 << 28) | (SW_4KB_S << 20),
            0,
            0,
            0,
            0,
        ];
        let slot = shader::descriptors::TailSlot::of(&words).ok_or("not a tail-slot descriptor")?;
        let desc = SurfaceDesc {
            swizzle_mode: SW_4KB_S,
            width: slot.extent(extent),
            height: slot.extent(extent),
            depth: 1,
            layers: 1,
            mip_levels: slot.levels(),
            bytes_per_element: 8,
            fragments: 0,
            pitch_elements: 0,
            volume: false,
            pipe_bank_xor: 0,
        };
        Ok(Self {
            words,
            range: GuestRange::new(address, u64::from(slot.bytes())),
            guest: SurfaceLayout::new(&desc)?,
            host: SurfaceLayout::host(&SurfaceDesc {
                swizzle_mode: SW_4KB_D,
                ..desc
            })?,
            level: slot.level,
            extent,
        })
    }

    fn write_source(&self, page: &mut [u8], seed: u64) -> Outcome<()> {
        for y in 0..self.extent {
            for x in 0..self.extent {
                let at = self.guest.element_offset(x, y, 0, self.level)? as usize;
                assert!(
                    BASE + at as u64 >= self.range.address
                        && BASE + at as u64 + 8 <= self.range.end()
                );
                let value = seed ^ (u64::from(y) << 32) ^ (u64::from(x) * 0x0101_071d);
                page[at..at + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
        Ok(())
    }

    fn overlay_host(&self, guest: &[u8], host: &mut [u8]) -> Outcome<()> {
        for y in 0..self.extent {
            for x in 0..self.extent {
                let from = self.guest.element_offset(x, y, 0, self.level)? as usize;
                let to = self.host.element_offset(x, y, 0, self.level)? as usize;
                assert!(
                    BASE + to as u64 >= self.range.address
                        && BASE + to as u64 + 8 <= self.range.end()
                );
                host[to..to + 8].copy_from_slice(&guest[from..from + 8]);
            }
        }
        Ok(())
    }
}

fn fixture() -> Outcome<(Slot, Slot, Vec<u8>, Vec<u8>)> {
    let released = Slot::new(0x500, 4)?;
    let sentinel = Slot::new(0x600, 8)?;
    let mut guest = vec![0xa5; PAGE as usize];
    released.write_source(&mut guest, 0x7321_aa53_2817_9d4b)?;
    sentinel.write_source(&mut guest, 0x63d8_12b7_84e9_3ca1)?;
    let mut host = guest.clone();
    released.overlay_host(&guest, &mut host)?;
    sentinel.overlay_host(&guest, &mut host)?;
    Ok((released, sentinel, guest, host))
}

#[test]
fn the_tail_release_fixture_has_a_256_byte_image_and_a_distinct_same_page_sentinel() -> Outcome<()>
{
    let (released, sentinel, guest, host) = fixture()?;
    assert_eq!(released.range, GuestRange::new(BASE + 0x500, 256));
    assert_eq!(sentinel.range, GuestRange::new(BASE + 0x600, 512));
    assert_ne!(
        report_offset(hash(&released.words)),
        report_offset(hash(&sentinel.words))
    );
    assert_ne!(
        &guest[0x600..0x800],
        &host[0x600..0x800],
        "the sentinel must distinguish retile from a raw alias"
    );
    assert_eq!(&guest[..0x500], &host[..0x500]);
    assert_eq!(&guest[0x800..], &host[0x800..]);
    Ok(())
}

fn write_word(stream: &mut PacketStream, address: u64, value: u32) -> agcdrv::Result<()> {
    let control = WRITE_DATA::DST_SEL
        .field
        .put(WRITE_DATA::enums::dst_sel::MEMORY)
        | WRITE_DATA::WR_CONFIRM.field.put(1);
    stream.raw_packet(
        WRITE_DATA::OPCODE,
        0,
        &[control, address as u32, (address >> 32) as u32, value],
    )
}

fn read_page(trial: &mut Trial, output: &Buffer) -> Outcome<()> {
    let mut stream = PacketStream::new();
    stream.context_control_no_shadowing()?;
    emit_memory_copy(&mut stream, false, va::mirror(BASE), output.address(), PAGE)?;
    stream.acquire_mem_global(gcr::GL2_WB)?;
    let mut targets = trial
        .queues
        .residency
        .mirror_targets(BASE, PAGE)
        .ok_or("tail page is not resident")?;
    targets.push(output);
    trial
        .frame
        .wait_for_textures(&mut trial.queues.device, QueueKind::Graphics)?;
    let serial = trial.queues.device.queue_host_on(
        QueueKind::Graphics,
        stream.words(),
        &targets,
        SubmitLayout::Single,
    )?;
    Trial::wait(&mut trial.queues.device, QueueKind::Graphics, serial)
}

fn watched(operation: impl FnOnce() -> Outcome<()>) -> Outcome<()> {
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let began = Instant::now();
            while !finished.load(Ordering::Acquire) {
                if began.elapsed() >= Duration::from_millis(900) {
                    eprintln!("tail release watchdog: setup/native work/cleanup exceeded 900ms");
                    std::process::exit(92);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let outcome = operation();
        finished.store(true, Ordering::Release);
        outcome
    })
}

#[test]
#[ignore = "requires an idle mix GPU; must not overlap a game"]
fn complete_tail_slot_release_waits_for_idle_then_restores_and_rebuilds_shared_page() -> Outcome<()>
{
    watched(native_tail_release)
}

fn native_tail_release() -> Outcome<()> {
    let (released, sentinel, mut guest, expected) = fixture()?;
    let mut trial = Trial::open()?;
    unsafe {
        trial.upload.write(&guest)?;
    }
    trial.report(released.words);
    trial.report(sentinel.words);
    let converted = trial.boundary(1)?.ok_or("tail conversions missing")?;
    Trial::wait(&mut trial.queues.device, QueueKind::Driver, converted)?;
    let output = trial
        .queues
        .device
        .allocate_kind(PAGE as usize, MemoryKind::Readback)?;
    read_page(&mut trial, &output)?;
    Trial::check_bytes(&output, &expected)?;
    assert!(trial.knows(released.words) && trial.knows(sentinel.words));
    let mut warm = WarmQueues::open(&mut trial.queues.device)?;
    let producer = QueueKind::from(warm.assign(&mut trial.queues.device, Queue::Compute)?);
    warm.keep_alive(&mut trial.queues.device, Instant::now())?;
    let mut gate = trial
        .queues
        .device
        .allocate_kind(4096, MemoryKind::Readback)?;
    gate.fill(0)?;
    let (cpu, _) = gate.mapping().ok_or("gate CPU mapping")?;
    let label = unsafe { AtomicU32::from_ptr(cpu.cast()) };
    let reached = unsafe { AtomicU32::from_ptr(cpu.add(4).cast()) };
    let sentinel_output = trial
        .queues
        .device
        .allocate_kind(sentinel.range.bytes as usize, MemoryKind::Readback)?;
    let mut graphics = PacketStream::new();
    graphics.context_control_no_shadowing()?;
    write_word(&mut graphics, gate.address() + 4, 1)?;
    graphics.wait_memory_at_least(gate.address(), 1, 10)?;
    emit_memory_copy(
        &mut graphics,
        false,
        va::mirror(sentinel.range.address),
        sentinel_output.address(),
        sentinel.range.bytes,
    )?;
    graphics.acquire_mem_global(gcr::GL2_WB)?;
    let mut graphics_serial = None;
    let outcome = std::thread::scope(|scope| -> Outcome<()> {
        let (finish, finished) = mpsc::channel();
        let guard = scope.spawn(move || {
            let rescued = finished.recv_timeout(Duration::from_millis(750)).is_err();
            label.store(1, Ordering::SeqCst);
            rescued
        });
        let tested = (|| -> Outcome<()> {
            let mut held = trial.queues.residency.mirror_memory();
            held.extend([&gate, &sentinel_output]);
            let targets = trial.queues.device.share_targets(&held)?;
            let serial = trial.queues.device.queue_images(
                QueueKind::Graphics,
                &[graphics.into_words()],
                &targets,
            )?;
            graphics_serial = Some(serial);
            let deadline = Instant::now() + Duration::from_millis(200);
            while reached.load(Ordering::Acquire) != 1 {
                trial.queues.device.poll();
                if Instant::now() >= deadline {
                    return Err("graphics did not reach its gate".into());
                }
                std::thread::yield_now();
            }
            assert_eq!(
                trial
                    .frame
                    .preflight_forget(&trial.queues, &[released.range])
                    .unwrap_err()
                    .kind,
                agcdrv::ErrorKind::Busy
            );
            assert_eq!(
                trial
                    .frame
                    .forget(&mut trial.queues, &[released.range])
                    .unwrap_err()
                    .kind,
                agcdrv::ErrorKind::Busy
            );
            assert!(
                trial.knows(released.words) && trial.knows(sentinel.words),
                "Busy must preserve both descriptor marks"
            );
            assert!(trial
                .queues
                .residency
                .mirror_detached(GuestRange::new(BASE, PAGE)));
            assert_eq!(label.load(Ordering::Acquire), 0);
            let mut signal = PacketStream::new_compute();
            write_word(&mut signal, gate.address(), 1)?;
            let produced = trial.queues.device.queue_host_on(
                producer,
                signal.words(),
                &[&gate],
                SubmitLayout::Single,
            )?;
            Trial::wait(&mut trial.queues.device, producer, produced)?;
            Trial::wait(&mut trial.queues.device, QueueKind::Graphics, serial)?;
            Trial::check_bytes(&sentinel_output, &expected[0x600..0x800])?;
            Ok(())
        })();
        let _ = finish.send(());
        let rescued = guard.join().expect("tail-slot release fuse");
        if rescued {
            return Err(format!("tail-slot release needed CPU rescue: {tested:?}").into());
        }
        tested
    });
    if let Some(serial) = graphics_serial {
        Trial::wait(&mut trial.queues.device, QueueKind::Graphics, serial)?;
    }
    outcome?;
    assert!(trial
        .queues
        .residency
        .mirror_idle(GuestRange::new(BASE, PAGE)));
    let began = Instant::now();
    trial
        .frame
        .preflight_forget(&trial.queues, &[released.range])?;
    trial.frame.forget(&mut trial.queues, &[released.range])?;
    assert!(
        began.elapsed() < Duration::from_millis(100),
        "an idle byte-sized release must not wait for impossible alignment"
    );
    assert!(!trial
        .queues
        .residency
        .mirror_has_private(GuestRange::new(BASE, PAGE)));
    assert!(
        !trial.knows(released.words) && !trial.knows(sentinel.words),
        "shared-page restore must invalidate all co-owned descriptors"
    );
    read_page(&mut trial, &output)?;
    Trial::check_bytes(&output, &guest)?;
    // The neighboring slot retains its source data. Both views can be rebuilt, including all
    // untouched bytes of the shared page, after the released slot is rewritten and reported.
    released.write_source(&mut guest, 0x91a7_dc53_24e6_02b8)?;
    let mut rebuilt = guest.clone();
    released.overlay_host(&guest, &mut rebuilt)?;
    sentinel.overlay_host(&guest, &mut rebuilt)?;
    unsafe {
        trial.upload.write(&guest)?;
    }
    trial.report(released.words);
    trial.report(sentinel.words);
    let converted = trial
        .boundary(2)?
        .ok_or("tail rebuild conversions missing")?;
    Trial::wait(&mut trial.queues.device, QueueKind::Driver, converted)?;
    read_page(&mut trial, &output)?;
    Trial::check_bytes(&output, &rebuilt)?;
    assert_eq!(
        &rebuilt[0x600..0x800],
        &expected[0x600..0x800],
        "sentinel texels must survive release and rebuild"
    );
    assert!(trial.knows(released.words) && trial.knows(sentinel.words));
    println!("256-byte complete tail-slot release restored after idle in {:?}; shared512-byte slot and page padding rebuilt exactly", began.elapsed());
    trial.close()
}
