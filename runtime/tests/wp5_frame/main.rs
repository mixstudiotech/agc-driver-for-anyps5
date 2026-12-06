#![cfg(all(windows, feature = "wddm"))]
//! Run on the verified gfx1151 WDDM device with `--ignored --nocapture --test-threads=1`.

mod upload;
mod execution;
mod flips;
mod writer;
mod invalidation;
mod partial;
mod tail_release;

use agcdrv::agc::driver::memory::Imports;
use agcdrv::amd::{
    defs::cp_gfx11::pfp::WAIT_REG_MEM,
    surface::tiling::{SurfaceDesc, SurfaceLayout, SW_64KB_D_X, SW_64KB_S_X},
};
use agcdrv::backend::{
    va,
    wddm::{Buffer, Device, MemoryKind, QueueKind, SubmitLayout},
};
use agcdrv::gpu::{
    agc::{
        frame::FrameBoundary,
        image_reports::ImageReports,
        surface::{emit_memory_copy, Rendered, RenderedImages},
        NOP_PAD,
    },
    packets::{gcr, PacketStream},
};
use agcdrv::residency::{
    GuestRange, GuestResidency, Reach, ResidencyOptions, WddmWindow,
};
use agcdrv::scheduler::gpu::LiveQueues;
use shader::{
    descriptors::samples_in_place_for_format,
    image_reports::{
        fold, hash, known_offset, report_offset, CHECK, READ_PENDING_OFFSET, REPORT_CHECK_OFFSET,
    },
    lowering::{REPORT_READY, REPORT_STATE_OFFSET},
    TargetIsa,
};
use std::sync::{
    atomic::{fence, AtomicU32, Ordering},
    mpsc, Arc,
};
use std::time::{Duration, Instant};
use upload::{Upload, BASE, BYTES};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;
const TIMEOUT: Duration = Duration::from_millis(400);

/// A 2D RGBA8 upload with pipe/bank XOR in the guest T#, mips, and untouched tile padding.
struct Texture {
    guest: SurfaceLayout,
    host: SurfaceLayout,
}

impl Texture {
    const DESC: SurfaceDesc = SurfaceDesc {
        swizzle_mode: SW_64KB_S_X,
        width: 79,
        height: 37,
        depth: 1,
        layers: 1,
        mip_levels: 4,
        bytes_per_element: 4,
        fragments: 0,
        pitch_elements: 0,
        volume: false,
        pipe_bank_xor: 5,
    };
    const FORMAT: u32 = 56; // 8_8_8_8_UNORM
    const TYPE: u32 = 9; // 2D

    fn new() -> Outcome<Self> {
        Self::with_desc(Self::DESC)
    }

    fn with_desc(desc: SurfaceDesc) -> Outcome<Self> {
        assert!(!samples_in_place_for_format(
            Self::TYPE as u8,
            desc.swizzle_mode as u8,
            Self::FORMAT as u16
        ));
        let guest = SurfaceLayout::new(&desc)?;
        let host = SurfaceLayout::host(&SurfaceDesc {
            swizzle_mode: SW_64KB_D_X,
            pipe_bank_xor: 0,
            ..desc
        })?;
        assert_eq!(guest.size_bytes(), host.size_bytes());
        assert!(guest.size_bytes() <= BYTES);
        Ok(Self { guest, host })
    }

    fn range(&self) -> GuestRange {
        GuestRange::new(BASE, self.guest.size_bytes())
    }

    fn tsharp(&self) -> [u32; 8] {
        let desc = self.guest.desc();
        let width = desc.width - 1;
        let last = desc.mip_levels - 1;
        [
            (BASE >> 8) as u32 | desc.pipe_bank_xor,
            (BASE >> 40) as u32 | (Self::FORMAT << 20) | ((width & 3) << 30),
            (width >> 2) | ((desc.height - 1) << 14),
            0xfac | (last << 16) | (desc.swizzle_mode << 20) | (Self::TYPE << 28),
            0,
            last << 4,
            0,
            0,
        ]
    }

    /// The same texels in both layouts, with the retile pass's raw-copy padding.
    fn pattern(&self, seed: u32) -> Outcome<(Vec<u8>, Vec<u8>)> {
        let mut guest = vec![seed as u8; self.range().bytes as usize];
        let desc = self.guest.desc();
        for mip in 0..desc.mip_levels {
            for y in 0..desc.height.div_ceil(1 << mip) {
                for x in 0..desc.width.div_ceil(1 << mip) {
                    let at = self.guest.element_offset(x, y, 0, mip)? as usize;
                    let value = seed ^ (mip << 27) ^ (y << 13) ^ (x * 157);
                    guest[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        let expected = self.host_texels(&guest, &guest)?;
        assert!(guest != expected, "the host and guest layouts must differ");
        Ok((guest, expected))
    }

    fn host_texels(&self, guest: &[u8], previous: &[u8]) -> Outcome<Vec<u8>> {
        let mut expected = previous.to_vec();
        let desc = self.guest.desc();
        for mip in 0..desc.mip_levels {
            for y in 0..desc.height.div_ceil(1 << mip) {
                for x in 0..desc.width.div_ceil(1 << mip) {
                    let from = self.guest.element_offset(x, y, 0, mip)? as usize;
                    let to = self.host.element_offset(x, y, 0, mip)? as usize;
                    expected[to..to + 4].copy_from_slice(&guest[from..from + 4]);
                }
            }
        }
        Ok(expected)
    }
}

#[test]
fn refresh_oracle_preserves_padding_and_changes_every_addressed_texel() -> Outcome<()> {
    let texture = Texture::new()?;
    let (_, old) = texture.pattern(0x1357_2401)?;
    let (guest, raw_initialized) = texture.pattern(0x2468_3502)?;
    let refreshed = texture.host_texels(&guest, &old)?;
    let mut addressed = vec![false; old.len()];
    let desc = texture.host.desc();
    for mip in 0..desc.mip_levels {
        for y in 0..desc.height.div_ceil(1 << mip) {
            for x in 0..desc.width.div_ceil(1 << mip) {
                let at = texture.host.element_offset(x, y, 0, mip)? as usize;
                addressed[at..at + 4].fill(true);
                assert_eq!(&refreshed[at..at + 4], &raw_initialized[at..at + 4]);
            }
        }
    }
    assert!(!addressed[0], "the observed legacy mismatch was padding, not a texel");
    assert_ne!(old[0], raw_initialized[0]);
    for (at, &is_texel) in addressed.iter().enumerate() {
        if !is_texel { assert_eq!(refreshed[at], old[at]); }
    }
    Ok(())
}

struct Trial {
    queues: LiveQueues,
    frame: FrameBoundary,
    rendered: RenderedImages,
    upload: Arc<Upload>,
    texture: Texture,
}

impl Trial {
    fn open() -> Outcome<Self> {
        let texture = Texture::new()?;
        let mut device = Device::open()?;
        let isa = agcdrv::gpu::target::host_target(device.identity());
        assert_eq!(isa, TargetIsa::Gfx115);
        let mut residency =
            GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
        let upload = Arc::new(Upload::new()?);
        residency.set_memory(Some(Box::new(Imports::new(upload.clone()))))?;
        let arena = GuestRange::new(BASE, BYTES);
        // A sampling batch would have made the source resident before writing its report.
        let _residents = residency.prepare(
            &mut device,
            Reach {
                ranges: &[arena],
                computed_addresses: false,
            },
        )?;
        device.open_driver_queue()?;
        let serial =
            device.queue_host_on(QueueKind::Driver, &[NOP_PAD; 8], &[], SubmitLayout::Single)?;
        Self::wait(&mut device, QueueKind::Driver, serial)?;
        let reports = ImageReports::new(&mut device, shader::descriptors::HostDescriptors::for_target(isa), true)?;
        let frame = FrameBoundary::new(&mut device, isa, reports)?;
        Ok(Self {
            queues: LiveQueues::new(residency, device),
            frame,
            rendered: RenderedImages::default(),
            upload,
            texture,
        })
    }

    fn wait(device: &mut Device, queue: QueueKind, serial: u64) -> Outcome<()> {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            device.poll();
            let completed = device.completed_on(queue);
            if completed >= serial {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(format!("{queue:?} serial {serial} did not retire within {TIMEOUT:?} (completed {completed})").into());
            }
            std::thread::yield_now();
        }
    }

    fn boundary(&mut self, flips: u64) -> Outcome<Option<u64>> {
        Ok(self.frame.poll(flips, &self.rendered, &mut self.queues)?)
    }

    fn report(&self, words: [u32; 8]) {
        let (cpu, bytes) = self
            .frame
            .report_buffer()
            .mapping()
            .expect("CPU-mapped reports");
        let slot = report_offset(hash(&words)) as usize;
        let check = slot + REPORT_CHECK_OFFSET as usize;
        let state = slot + REPORT_STATE_OFFSET as usize;
        assert!(state + 4 <= bytes);
        // SAFETY: these aligned words are in the live table; the test is its only reporter.
        unsafe {
            for (i, word) in words.into_iter().enumerate() {
                cpu.add(slot + i * 4).cast::<u32>().write_volatile(word);
            }
            cpu.add(check)
                .cast::<u32>()
                .write_volatile(fold(&words) ^ CHECK);
            AtomicU32::from_ptr(cpu.add(state).cast()).store(REPORT_READY, Ordering::Release);
            AtomicU32::from_ptr(cpu.add(READ_PENDING_OFFSET as usize).cast())
                .store(1, Ordering::Release);
        }
        fence(Ordering::SeqCst);
    }

    fn knows(&self, words: [u32; 8]) -> bool {
        let hash = hash(&words);
        let bucket = known_offset(hash) as usize;
        let (cpu, bytes) = self
            .frame
            .report_buffer()
            .mapping()
            .expect("CPU-mapped reports");
        assert!(bucket + 8 <= bytes);
        // SAFETY: both aligned words lie in the live table.
        unsafe {
            let pair = cpu.add(bucket).cast::<u32>();
            pair.read_volatile() == hash || pair.add(1).read_volatile() == hash
        }
    }

    fn readback(&mut self) -> Outcome<Buffer> {
        Ok(self
            .queues
            .device
            .allocate_kind(self.texture.range().bytes as usize, MemoryKind::Readback)?)
    }

    fn copy_mirror(&mut self, queue: QueueKind, output: &Buffer) -> Outcome<u64> {
        let compute = queue != QueueKind::Graphics;
        let mut commands = if compute {
            PacketStream::new_compute()
        } else {
            PacketStream::new()
        };
        let range = self.texture.range();
        emit_memory_copy(
            &mut commands,
            compute,
            va::mirror(range.address),
            output.address(),
            range.bytes,
        )?;
        commands.acquire_mem_global(gcr::GL2_WB)?;
        let mut targets = self
            .queues
            .residency
            .mirror_targets(range.address, range.bytes)
            .expect("resident mirror");
        targets.push(output);
        self.frame
            .wait_for_textures(&mut self.queues.device, queue)?;
        Ok(self.queues.device.queue_host_on(
            queue,
            commands.words(),
            &targets,
            SubmitLayout::Single,
        )?)
    }

    fn compare(&mut self, output: &Buffer, expected: &[u8]) -> Outcome<()> {
        let serial = self.copy_mirror(QueueKind::Graphics, output)?;
        Self::wait(&mut self.queues.device, QueueKind::Graphics, serial)?;
        Self::check_bytes(output, expected)
    }

    #[track_caller]
    fn check_bytes(output: &Buffer, expected: &[u8]) -> Outcome<()> {
        let actual = output.read()?;
        for (index, (&actual, &expected)) in
            actual[..expected.len()].iter().zip(expected).enumerate()
        {
            assert_eq!(actual, expected, "first mismatching byte at {index:#x}");
        }
        Ok(())
    }

    fn close(mut self) -> Outcome<()> {
        self.queues.residency.close(&mut self.queues.device)?;
        Ok(())
    }
}

#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU"]
fn converts_reports_rewrites_and_restores_the_alias() -> Outcome<()> {
    let mut trial = Trial::open()?;
    let output = trial.readback()?;
    let words = trial.texture.tsharp();
    let range = trial.texture.range();
    let (first, expected) = trial.texture.pattern(0x1357_2401)?;
    // SAFETY: the freshly opened device has no GPU access to the source in flight.
    unsafe { trial.upload.write(&first)? };
    trial.report(words);
    assert!(trial.boundary(1)?.is_some());
    assert!(trial.queues.residency.mirror_detached(range));
    trial.compare(&output, &expected)?;
    assert!(trial.knows(words));
    assert!(
        trial.boundary(1)?.is_none(),
        "the same flip does not run another boundary"
    );

    let mut lod_view = words;
    lod_view[1] |= 1 << 16; // MIN_LOD changes, the mip chain at BASE is the same.
    trial.report(lod_view);
    assert!(
        trial.boundary(2)?.is_none(),
        "a second view of the same chain reuses the copy"
    );
    assert!(trial.knows(lod_view));

    let (changed, _) = trial.texture.pattern(0x2468_3502)?;
    let expected = trial.texture.host_texels(&changed, &expected)?;
    // SAFETY: the first graphics read and the conversion it waited for have completed.
    unsafe { trial.upload.write(&changed)? };
    assert!(
        trial.boundary(3)?.is_some(),
        "the write tracker refreshes a known texture without a new report"
    );
    trial.compare(&output, &expected)?;

    // A suballocator can reuse the same VA without an OS unmap.
    let recycled = Texture::with_desc(SurfaceDesc {
        width: 81,
        height: 39,
        ..Texture::DESC
    })?;
    assert_eq!(recycled.range(), range);
    let (raw, _) = recycled.pattern(0x3579_4603)?;
    let old_layout_refresh = trial.texture.host_texels(&raw, &expected)?;
    let expected = recycled.host_texels(&raw, &old_layout_refresh)?;
    // SAFETY: the prior read and its refresh have finished.
    unsafe { trial.upload.write(&raw)? };
    assert!(
        trial.boundary(4)?.is_some(),
        "the CPU write is seen before the new view reports"
    );
    let new_words = recycled.tsharp();
    trial.report(new_words);
    assert!(
        trial.boundary(5)?.is_some(),
        "rewritten memory takes the new descriptor's layout"
    );
    trial.compare(&output, &expected)?;
    assert!(!trial.knows(words) && !trial.knows(lod_view) && trial.knows(new_words));

    trial.rendered.note(
        BASE,
        Rendered {
            host: *recycled.host.desc(),
            bytes: range.bytes, dcc: None
        },
    );
    assert!(
        trial.boundary(6)?.is_none(),
        "a render target keeps the guest backing"
    );
    assert!(!trial.queues.residency.mirror_detached(range));
    assert!(!trial.knows(new_words));
    trial.compare(&output, &raw)?;
    trial.close()
}

#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU"]
fn graphics_and_compute_wait_for_the_boundary_copy() -> Outcome<()> {
    let mut trial = Trial::open()?;
    let gfx = trial.readback()?;
    let compute = trial.readback()?;
    trial.queues.device.open_compute_queue()?;
    let (first, old_copy) = trial.texture.pattern(0x1234_ab01)?;
    // SAFETY: the freshly opened device has no GPU access to the source in flight.
    unsafe { trial.upload.write(&first)? };
    trial.report(trial.texture.tsharp());
    assert!(trial.boundary(1)?.is_some());
    trial.compare(&gfx, &old_copy)?;

    let (changed, _) = trial.texture.pattern(0x5678_cd02)?;
    let expected = trial.texture.host_texels(&changed, &old_copy)?;
    // SAFETY: the initial conversion and read have finished.
    unsafe { trial.upload.write(&changed)? };
    let mut gate = trial
        .queues
        .device
        .allocate_kind(4096, MemoryKind::Readback)?;
    gate.fill(0)?;
    let (cpu, _) = gate.mapping().expect("CPU-mapped copy gate");
    // SAFETY: the command and watchdog share the live, dword-aligned first word.
    let label = unsafe { AtomicU32::from_ptr(cpu.cast()) };
    let mut commands = PacketStream::new_compute();
    let mut wait = [0; WAIT_REG_MEM::WORDS as usize];
    WAIT_REG_MEM::MEM_SPACE.set(&mut wait, WAIT_REG_MEM::enums::mem_space::MEMORY_SPACE);
    WAIT_REG_MEM::FUNCTION.set(
        &mut wait,
        WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
    );
    WAIT_REG_MEM::POLL_INTERVAL.set(&mut wait, 10);
    wait[2] = gate.address() as u32;
    wait[3] = (gate.address() >> 32) as u32;
    wait[4] = 1;
    wait[5] = u32::MAX;
    commands.raw_packet(WAIT_REG_MEM::OPCODE, 0, &wait[1..])?;

    let (graphics, compute_serial, driver) = std::thread::scope(|scope| -> Outcome<_> {
        let (release, request) = mpsc::channel();
        let watchdog = scope.spawn(move || {
            let timed_out = request.recv_timeout(TIMEOUT).is_err();
            label.store(1, Ordering::SeqCst);
            timed_out
        });
        let queued = (|| -> Outcome<_> {
            // Block Driver in front of the refresh. The old mirror already has its pages, so
            // the refresh need not page anything while the gate is closed.
            trial.queues.device.queue_host_on(
                QueueKind::Driver,
                commands.words(),
                &[&gate],
                SubmitLayout::Single,
            )?;
            let driver = trial
                .boundary(2)?
                .expect("CPU rewrite queues a new conversion");
            let graphics = trial.copy_mirror(QueueKind::Graphics, &gfx)?;
            let compute_serial = trial.copy_mirror(QueueKind::Compute, &compute)?;
            std::thread::sleep(Duration::from_millis(10));
            trial.queues.device.poll();
            assert_eq!(label.load(Ordering::SeqCst), 0);
            assert!(trial.queues.device.completed_on(QueueKind::Driver) < driver);
            assert!(trial.queues.device.completed_on(QueueKind::Graphics) < graphics);
            assert!(trial.queues.device.completed_on(QueueKind::Compute) < compute_serial);
            Ok((graphics, compute_serial, driver))
        })();
        let _ = release.send(());
        assert!(
            !watchdog.join().expect("copy gate watchdog"),
            "copy gate timed out"
        );
        queued
    })?;
    Trial::wait(&mut trial.queues.device, QueueKind::Graphics, graphics)?;
    Trial::wait(&mut trial.queues.device, QueueKind::Compute, compute_serial)?;
    Trial::wait(&mut trial.queues.device, QueueKind::Driver, driver)?;
    Trial::check_bytes(&gfx, &expected)?;
    Trial::check_bytes(&compute, &expected)?;
    trial.close()
}
