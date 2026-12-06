//! Native sparse remapping with a distinct section/physical-page identity at the rebound VA.
//! Always-on tests check fixture geometry and section aliases; the native test stays ignored.

use super::*;
use agcdrv::agc::driver::{
    anyps5::GuestArena,
    interface::{import, GuestImportRelease, GuestSparseRange},
};
use agcdrv::amd::defs::cp_gfx11::pfp::WRITE_DATA;
use agcdrv::gpu::agc::queue::warm::WarmQueues;
use agcdrv::residency::Queue;
use std::{
    collections::BTreeMap,
    ffi::c_void,
    ptr::{self, NonNull},
    sync::{
        atomic::{AtomicBool, AtomicU64},
        Mutex,
    },
};
use windows_sys::Win32::{
    Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE},
    System::Memory::{
        CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS,
        MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READWRITE,
    },
};

const CHUNK: u64 = 0x10000;
const CUT: GuestRange = GuestRange::new(BASE + CHUNK, CHUNK);
const FUSE: Duration = Duration::from_millis(750);

fn texture() -> Outcome<Texture> {
    let desc = SurfaceDesc {
        swizzle_mode: 5,
        width: 256,
        height: 128,
        depth: 1,
        layers: 1,
        mip_levels: 9,
        bytes_per_element: 4,
        fragments: 0,
        pitch_elements: 0,
        volume: false,
        pipe_bank_xor: 0,
    };
    Ok(Texture {
        guest: SurfaceLayout::new(&desc)?,
        host: SurfaceLayout::host(&SurfaceDesc {
            swizzle_mode: 6,
            ..desc
        })?,
    })
}

struct Section(HANDLE);
impl Section {
    fn new() -> Outcome<Self> {
        // SAFETY: a committed test-owned pagefile section.
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_READWRITE,
                0,
                BYTES as u32,
                ptr::null(),
            )
        };
        if handle.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(Self(handle))
    }
    fn initialize(&self, bytes: &[u8]) -> Outcome<()> {
        assert!(bytes.len() as u64 <= BYTES);
        // SAFETY: no GPU work has used this newly allocated section.
        let view = unsafe { MapViewOfFile(self.0, FILE_MAP_ALL_ACCESS, 0, 0, BYTES as usize) };
        if view.Value.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), view.Value.cast(), bytes.len());
        }
        assert_ne!(unsafe { UnmapViewOfFile(view) }, 0);
        Ok(())
    }
}
impl Drop for Section {
    fn drop(&mut self) {
        unsafe { CloseHandle(self.0) };
    }
}

struct Alias {
    view: usize,
    page: u64,
}
struct SparseUpload {
    old: Section,
    fresh: Section,
    // 0 = old section, 1 = hole, 2 = replacement section for CUT.
    state: AtomicU32,
    generation: AtomicU64,
    dirty: AtomicU64,
    aliases: Mutex<BTreeMap<usize, Alias>>,
}
// SAFETY: content writes follow the explicit GPU-reader exclusion contract below, all state
// is atomic, and each mapped view is owned until its matching unmap callback.
unsafe impl Send for SparseUpload {}
unsafe impl Sync for SparseUpload {}

impl SparseUpload {
    fn new(old: &[u8], fresh: &[u8]) -> Outcome<Self> {
        let old_section = Section::new()?;
        let fresh_section = Section::new()?;
        old_section.initialize(old)?;
        fresh_section.initialize(fresh)?;
        Ok(Self {
            old: old_section,
            fresh: fresh_section,
            state: AtomicU32::new(0),
            generation: AtomicU64::new(1),
            dirty: AtomicU64::new(u64::MAX),
            aliases: Mutex::new(BTreeMap::new()),
        })
    }
    fn publish(&self, state: u32) {
        self.state.store(state, Ordering::Release);
        if state == 2 {
            self.dirty.fetch_or(0xffff << 16, Ordering::Release);
        }
        self.generation.fetch_add(1, Ordering::AcqRel);
    }
    /// # Safety
    /// Every GPU reader of guest source memory must have retired. The waiting graphics batch
    /// reads only its private mirror after the later compute producer signals it.
    unsafe fn rewrite_survivors(&self, bytes: &[u8]) -> Outcome<()> {
        assert!(self.state.load(Ordering::Acquire) == 1);
        assert!(bytes.len() as u64 > 2 * CHUNK && bytes.len() as u64 <= BYTES);
        let view = unsafe { MapViewOfFile(self.old.0, FILE_MAP_ALL_ACCESS, 0, 0, BYTES as usize) };
        if view.Value.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        // Identical values still cause real CPU writes and write-watch notifications. Preserve
        // the absent middle pages and all source bytes beyond this image's extent.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), view.Value.cast(), CHUNK as usize);
            ptr::copy_nonoverlapping(
                bytes.as_ptr().add(2 * CHUNK as usize),
                view.Value.cast::<u8>().add(2 * CHUNK as usize),
                bytes.len() - 2 * CHUNK as usize,
            );
        }
        assert_ne!(unsafe { UnmapViewOfFile(view) }, 0);
        let pages = (bytes.len() as u64).div_ceil(4096);
        let mask = (u64::MAX >> (64 - pages)) & !(0xffff << 16);
        self.dirty.fetch_or(mask, Ordering::Release);
        Ok(())
    }
    fn map(&self, guest: u64, bytes: u64) -> Option<NonNull<c_void>> {
        let end = guest.checked_add(bytes)?;
        if bytes == 0 || guest < BASE || end > BASE + BYTES {
            return None;
        }
        let overlaps = guest < CUT.end() && CUT.address < end;
        let state = self.state.load(Ordering::Acquire);
        if overlaps && (state == 1 || (state == 2 && (guest < CUT.address || end > CUT.end()))) {
            return None;
        }
        let replacement = overlaps && state == 2;
        let section = if replacement { &self.fresh } else { &self.old };
        let offset = guest - BASE;
        // Windows section-view offsets are 64 KiB aligned. Retain the actual view base even
        // when a physical backing callback asks for an interior 4 KiB page.
        let start = offset & !(CHUNK - 1);
        let delta = (offset - start) as usize;
        let view = unsafe {
            MapViewOfFile(
                section.0,
                FILE_MAP_ALL_ACCESS,
                (start >> 32) as u32,
                start as u32,
                delta + bytes as usize,
            )
        };
        if view.Value.is_null() {
            return None;
        }
        let alias = unsafe { view.Value.cast::<u8>().add(delta) }.cast::<c_void>();
        let page = 1
            + offset / va::GUEST_PAGE_BYTES
            + if replacement {
                BYTES / va::GUEST_PAGE_BYTES
            } else {
                0
            };
        assert!(self
            .aliases
            .lock()
            .unwrap()
            .insert(
                alias as usize,
                Alias {
                    view: view.Value as usize,
                    page
                }
            )
            .is_none());
        NonNull::new(alias)
    }
    fn unmap(&self, alias: NonNull<c_void>) {
        let owned = self
            .aliases
            .lock()
            .unwrap()
            .remove(&(alias.as_ptr() as usize))
            .expect("owned section alias");
        assert_ne!(
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: owned.view as *mut c_void,
                })
            },
            0
        );
    }
}

impl GuestArena for SparseUpload {
    fn map_import_alias(&self, guest: u64, bytes: u64) -> Result<NonNull<c_void>, u32> {
        self.map(guest, bytes).ok_or(import::NOT_GPU_VISIBLE)
    }
    fn unmap_import_alias(&self, alias: NonNull<c_void>) {
        self.unmap(alias);
    }
    fn import_alias_pages(&self, alias: NonNull<c_void>, pages: &mut [u64]) -> usize {
        let aliases = self.aliases.lock().unwrap();
        let first = aliases[&(alias.as_ptr() as usize)].page;
        for (i, page) in pages.iter_mut().enumerate() {
            *page = first + i as u64;
        }
        pages.len()
    }
    fn map_backing_alias(&self, guest: u64, bytes: u64) -> agcdrv::Result<NonNull<c_void>> {
        self.map(guest, bytes).ok_or_else(|| {
            agcdrv::Error::invalid("sparse test backing crosses a hole or section boundary")
        })
    }
    fn unmap_backing_alias(&self, alias: NonNull<c_void>) {
        self.unmap(alias);
    }
    fn gpu_visible(
        &self,
        address: u64,
        bytes: u64,
        output: &mut [agcdrv::agc::driver::interface::GuestRange],
    ) -> usize {
        let query = GuestRange::new(address, bytes);
        let mut count = 0;
        for i in 0..BYTES / CHUNK {
            let chunk = GuestRange::new(BASE + i * CHUNK, CHUNK);
            if chunk == CUT && self.state.load(Ordering::Acquire) == 1 {
                continue;
            }
            let start = query.address.max(chunk.address);
            let end = query.end().min(chunk.end());
            if start < end {
                if let Some(out) = output.get_mut(count) {
                    *out = agcdrv::agc::driver::interface::GuestRange {
                        address: start as usize,
                        bytes: (end - start) as usize,
                    };
                }
                count += 1;
            }
        }
        count
    }
    fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }
    fn arena(&self) -> (u64, u64) {
        (BASE, BYTES)
    }
    fn forget_import(&self, _: u64, _: u64) {}
    fn set_import_release(&self, _: Option<(GuestImportRelease, *mut c_void)>) {}
    fn sparse_ranges(&self, output: &mut [GuestSparseRange]) -> (usize, u64) {
        let state = self.state.load(Ordering::Acquire);
        for (i, out) in output.iter_mut().take((BYTES / CHUNK) as usize).enumerate() {
            *out = GuestSparseRange {
                address: (BASE + i as u64 * CHUNK) as usize,
                bytes: CHUNK as usize,
                resident: u32::from(i != 1 || state != 1),
                reserved: 0,
            };
        }
        ((BYTES / CHUNK) as usize, self.generation())
    }
    fn collect_writes(
        &self,
        address: u64,
        bytes: u64,
        output: &mut [*mut c_void],
        clear: bool,
    ) -> Option<usize> {
        assert!(bytes != 0 && address >= BASE && address + bytes <= BASE + BYTES);
        let first = (address - BASE) / 4096;
        let end = (address + bytes - BASE).div_ceil(4096);
        let mask = (u64::MAX << first) & (u64::MAX >> (64 - end));
        let mut dirty = self.dirty.load(Ordering::Acquire) & mask;
        let mut cleared = 0;
        let mut count = 0;
        for page in output {
            if dirty == 0 {
                break;
            }
            let i = dirty.trailing_zeros();
            let bit = 1 << i;
            *page = (BASE + u64::from(i) * 4096) as *mut c_void;
            dirty &= !bit;
            cleared |= bit;
            count += 1;
        }
        if clear {
            self.dirty.fetch_and(!cleared, Ordering::AcqRel);
        }
        Some(count)
    }
}

fn report(frame: &FrameBoundary, words: [u32; 8]) {
    let (cpu, bytes) = frame.report_buffer().mapping().expect("mapped reports");
    let slot = report_offset(hash(&words)) as usize;
    assert!(slot + REPORT_STATE_OFFSET as usize + 4 <= bytes);
    // SAFETY: the test is the only reporter, and conversions read only the separate known table.
    unsafe {
        for (i, word) in words.iter().enumerate() {
            cpu.add(slot + i * 4).cast::<u32>().write_volatile(*word);
        }
        cpu.add(slot + REPORT_CHECK_OFFSET as usize)
            .cast::<u32>()
            .write_volatile(fold(&words) ^ CHECK);
        AtomicU32::from_ptr(cpu.add(slot + REPORT_STATE_OFFSET as usize).cast())
            .store(REPORT_READY, Ordering::Release);
        AtomicU32::from_ptr(cpu.add(READ_PENDING_OFFSET as usize).cast())
            .store(1, Ordering::Release);
    }
    fence(Ordering::SeqCst);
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

/// Includes all live imported backings and private allocations; PRT zero pages are owned by
/// the window, as in amm::read_guest. Reading a zero-mapped hole needs no imported backing.
fn read_mirror(
    queues: &mut LiveQueues,
    frame: &mut FrameBoundary,
    queue: QueueKind,
    range: GuestRange,
    output: &Buffer,
    signal: Option<u64>,
) -> Outcome<u64> {
    let mut stream = PacketStream::new_compute();
    emit_memory_copy(
        &mut stream,
        true,
        va::mirror(range.address),
        output.address(),
        range.bytes,
    )?;
    stream.acquire_mem_global(gcr::GL2_WB)?;
    if let Some(gate) = signal {
        write_word(&mut stream, gate, 1)?;
    }
    let mut targets = queues.residency.mirror_memory();
    for part in queues.residency.mapped_parts(range) {
        targets.extend(
            queues
                .residency
                .guest_backings(part.address, part.bytes)
                .ok_or("mapped source backing missing")?,
        );
    }
    targets.push(output);
    frame.wait_for_textures(&mut queues.device, queue)?;
    Ok(queues
        .device
        .queue_host_on(queue, stream.words(), &targets, SubmitLayout::Single)?)
}

#[test]
fn the_partial_remap_fixture_is_page_closed_and_keeps_texels_on_both_sides() -> Outcome<()> {
    let texture = texture()?;
    assert_eq!(texture.range().bytes, 0x2c000);
    let mut sides = [0; 3];
    for level in 0..texture.guest.desc().mip_levels {
        let [width, height, depth] = texture.guest.mip_extent(level);
        assert_eq!(depth, 1);
        for y in 0..height {
            for x in 0..width {
                let source = texture.guest.element_offset(x, y, 0, level)?;
                let destination = texture.host.element_offset(x, y, 0, level)?;
                assert_eq!(source / 4096, destination / 4096);
                sides[usize::from(source >= CHUNK) + usize::from(source >= 2 * CHUNK)] += 1;
            }
        }
    }
    assert!(
        sides.iter().all(|&n| n != 0),
        "retained prefix, invalidated middle and retained suffix all contain texels: {sides:?}"
    );
    Ok(())
}

#[test]
fn aliases_keep_page_identity_across_subranges_and_rebind_to_a_distinct_section() -> Outcome<()> {
    let bytes = vec![0; BYTES as usize];
    let memory = SparseUpload::new(&bytes, &bytes)?;
    let whole = memory.map(CUT.address, CHUNK).ok_or("old chunk alias")?;
    let sub = memory
        .map(CUT.address + va::GUEST_PAGE_BYTES, va::GUEST_PAGE_BYTES)
        .ok_or("old subrange alias")?;
    let mut whole_ids = vec![0; (CHUNK / va::GUEST_PAGE_BYTES) as usize];
    memory.import_alias_pages(whole, &mut whole_ids);
    let mut sub_ids = [0];
    memory.import_alias_pages(sub, &mut sub_ids);
    assert_eq!(sub_ids[0], whole_ids[1]);
    memory.unmap(sub);
    memory.unmap(whole);
    memory.publish(1);
    assert!(
        memory.map(CUT.address, CHUNK).is_none(),
        "a hole has no CPU import alias"
    );
    memory.publish(2);
    let fresh = memory.map(CUT.address, CHUNK).ok_or("fresh chunk alias")?;
    let mut fresh_ids = whole_ids.clone();
    memory.import_alias_pages(fresh, &mut fresh_ids);
    assert!(fresh_ids.iter().all(|id| !whole_ids.contains(id)));
    memory.unmap(fresh);
    assert!(memory.aliases.lock().unwrap().is_empty());
    Ok(())
}

/// Owns the complete fixture lifetime, including setup and destructors on every error. The
/// inner fuse can rescue a valid GPU wait; this separate watchdog bounds an actual kernel hang.
fn watched(operation: impl FnOnce() -> Outcome<()>) -> Outcome<()> {
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let began = Instant::now();
            while !finished.load(Ordering::Acquire) {
                if began.elapsed() >= Duration::from_millis(900) {
                    eprintln!("partial frame watchdog: setup/native work/cleanup exceeded 900ms");
                    std::process::exit(91);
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
fn partial_sparse_invalidation_rebinds_new_physical_pages_before_the_future_producer() -> Outcome<()>
{
    watched(partial_sparse_invalidation)
}

fn partial_sparse_invalidation() -> Outcome<()> {
    let texture = texture()?;
    let range = texture.range();
    let (old_guest, old_host) = texture.pattern(0x1234_ab01)?;
    let (fresh_guest, fresh_host) = texture.pattern(0x5678_cd02)?;
    let memory = Arc::new(SparseUpload::new(&old_guest, &fresh_guest)?);
    let mut device = Device::open()?;
    let isa = agcdrv::gpu::target::host_target(device.identity());
    assert_eq!(isa, TargetIsa::Gfx115);
    device.open_driver_queue()?;
    let mut residency =
        GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    residency.set_memory(Some(Box::new(Imports::new(memory.clone()))))?;
    residency.sparse_reserve(&mut device, GuestRange::new(BASE, BYTES), true)?;
    for i in 0..BYTES / CHUNK {
        residency.sparse_bind(&mut device, GuestRange::new(BASE + i * CHUNK, CHUNK))?;
    }
    let reports = ImageReports::new(
        &mut device,
        shader::descriptors::HostDescriptors::for_target(isa),
        true,
    )?;
    let mut frame = FrameBoundary::new(&mut device, isa, reports)?;
    let rendered = RenderedImages::default();
    let mut queues = LiveQueues::new(residency, device);
    let mut warm = WarmQueues::open(&mut queues.device)?;
    let producer = QueueKind::from(warm.assign(&mut queues.device, Queue::Compute)?);
    warm.keep_alive(&mut queues.device, Instant::now())?;
    report(&frame, texture.tsharp());
    let converted = frame
        .poll(1, &rendered, &mut queues)?
        .ok_or("initial conversion missing")?;
    Trial::wait(&mut queues.device, QueueKind::Driver, converted)?;
    let output = queues
        .device
        .allocate_kind(range.bytes as usize, MemoryKind::Readback)?;
    let initial = read_mirror(&mut queues, &mut frame, producer, range, &output, None)?;
    Trial::wait(&mut queues.device, producer, initial)?;
    Trial::check_bytes(&output, &old_host)?;
    let mut retained_output = queues
        .device
        .allocate_kind(range.bytes as usize, MemoryKind::Readback)?;
    retained_output.fill(0)?;
    let mut gate = queues.device.allocate_kind(4096, MemoryKind::Readback)?;
    gate.fill(0)?;
    let (pointer, _) = gate.mapping().ok_or("gate mapping")?;
    let label = unsafe { AtomicU32::from_ptr(pointer.cast()) };
    let reached = unsafe { AtomicU32::from_ptr(pointer.add(4).cast()) };
    let mut graphics = PacketStream::new();
    graphics.context_control_no_shadowing()?;
    write_word(&mut graphics, gate.address() + 4, 1)?;
    graphics.wait_memory_at_least(gate.address(), 1, 10)?;
    emit_memory_copy(
        &mut graphics,
        false,
        va::mirror(BASE),
        retained_output.address(),
        CHUNK,
    )?;
    emit_memory_copy(
        &mut graphics,
        false,
        va::mirror(CUT.end()),
        retained_output.address() + 2 * CHUNK,
        range.end() - CUT.end(),
    )?;
    graphics.acquire_mem_global(gcr::GL2_WB)?;
    let mut graphics_serial = None;
    let outcome = std::thread::scope(|scope| -> Outcome<()> {
        let (finish, finished) = mpsc::channel();
        let guard = scope.spawn(move || {
            let rescued = finished.recv_timeout(FUSE).is_err();
            label.store(1, Ordering::SeqCst);
            rescued
        });
        let tested = (|| -> Outcome<()> {
            let mut held = queues.residency.mirror_memory();
            held.extend([&gate, &retained_output]);
            let targets = queues.device.share_targets(&held)?;
            let serial = queues.device.queue_images(
                QueueKind::Graphics,
                &[graphics.into_words()],
                &targets,
            )?;
            graphics_serial = Some(serial);
            let deadline = Instant::now() + Duration::from_millis(200);
            while reached.load(Ordering::Acquire) != 1 {
                queues.device.poll();
                if Instant::now() >= deadline {
                    return Err("graphics did not reach its gate".into());
                }
                std::thread::yield_now();
            }
            assert!(!queues.residency.mirror_idle(range));
            let began = Instant::now();
            frame.preflight_forget(&queues, &[CUT])?;
            frame.forget(&mut queues, &[CUT])?;
            assert!(
                began.elapsed() < Duration::from_millis(200),
                "partial invalidation waited for old graphics"
            );
            queues.residency.sparse_unbind(&mut queues.device, CUT)?;
            memory.publish(1);
            assert!(queues
                .residency
                .guest_backings(CUT.address, CUT.bytes)
                .is_none());
            // Exercise conversion while the source hole is zero-mapped. Zero-page reads do
            // not necessarily fault: the separate decoded-ISA test enforces clipping before
            // source loads, while this phase checks native progress and retained contents.
            unsafe {
                memory.rewrite_survivors(&old_guest)?;
            }
            let refreshed = frame
                .poll(2, &rendered, &mut queues)?
                .ok_or("live-only refresh missing")?;
            Trial::wait(&mut queues.device, QueueKind::Driver, refreshed)?;
            let hole_read = read_mirror(&mut queues, &mut frame, producer, range, &output, None)?;
            Trial::wait(&mut queues.device, producer, hole_read)?;
            let mut hole = old_host.clone();
            hole[CHUNK as usize..2 * CHUNK as usize].fill(0);
            Trial::check_bytes(&output, &hole)?;
            assert_eq!(
                label.load(Ordering::Acquire),
                0,
                "CPU rescue or early producer ended the wait"
            );

            memory.publish(2);
            queues.residency.sparse_bind(&mut queues.device, CUT)?;
            frame.refresh_mappings(&mut queues, &[CUT], &rendered)?;
            assert!(
                frame.flush_pending(&mut queues)?,
                "rebound pages must convert before admission"
            );
            // No further flip and no new image report occurs: refresh_mappings supplies the work.
            let mut targets = queues.residency.mirror_memory();
            targets.extend(
                queues
                    .residency
                    .guest_backings(CUT.address, CUT.bytes)
                    .ok_or("rebound backing missing")?,
            );
            targets.extend([&output, &gate]);
            let mut signal = PacketStream::new_compute();
            emit_memory_copy(
                &mut signal,
                true,
                va::mirror(range.address),
                output.address(),
                range.bytes,
            )?;
            signal.acquire_mem_global(gcr::GL2_WB)?;
            write_word(&mut signal, gate.address(), 1)?;
            frame.wait_for_textures(&mut queues.device, producer)?;
            let produced = queues.device.queue_host_on(
                producer,
                signal.words(),
                &targets,
                SubmitLayout::Single,
            )?;
            Trial::wait(&mut queues.device, producer, produced)?;
            Trial::wait(&mut queues.device, QueueKind::Graphics, serial)?;
            let mut expected = old_host.clone();
            expected[CHUNK as usize..2 * CHUNK as usize]
                .copy_from_slice(&fresh_host[CHUNK as usize..2 * CHUNK as usize]);
            Trial::check_bytes(&output, &expected)?;
            Trial::check_bytes(&retained_output, &hole)?;
            assert_eq!(
                label.load(Ordering::Acquire),
                1,
                "compute producer did not signal graphics"
            );
            println!("partial64KiB invalidation {:?}; distinct section/PA rebind converted without another flip or report; both retained sides/padding verified", began.elapsed());
            Ok(())
        })();
        let _ = finish.send(());
        let rescued = guard.join().expect("partial invalidation fuse");
        if rescued {
            return Err(format!("partial invalidation needed CPU rescue: {tested:?}").into());
        }
        tested
    });
    // The scoped fuse opens the gate on every error and panic, before any retained buffers can
    // drop. On ordinary errors also drain that batch with a bounded wait before returning.
    if let Some(serial) = graphics_serial {
        Trial::wait(&mut queues.device, QueueKind::Graphics, serial)?;
    }
    outcome?;
    // An interior-hole rebind keeps the same bounding owner range. Its transfer must be a
    // no-op for retained pages. A second owner can come and go without freeing A's storage.
    let shared_owner = GuestRange::new(BASE + 0xc000, 4096);
    assert!(queues
        .residency
        .detach_mirror(&mut queues.device, shared_owner, &[])?
        .is_empty());
    assert_eq!(
        queues
            .residency
            .attach_mirror(&mut queues.device, shared_owner)?,
        0,
        "releasing a temporary owner must retain the original image owner"
    );
    assert!(queues.residency.mirror_detached(shared_owner));
    let after_shared_owner = read_mirror(&mut queues, &mut frame, producer, range, &output, None)?;
    Trial::wait(&mut queues.device, producer, after_shared_owner)?;
    let mut expected = old_host;
    expected[CHUNK as usize..2 * CHUNK as usize]
        .copy_from_slice(&fresh_host[CHUNK as usize..2 * CHUNK as usize]);
    Trial::check_bytes(&output, &expected)?;
    queues.residency.close(&mut queues.device)?;
    assert!(memory.aliases.lock().unwrap().is_empty());
    Ok(())
}
