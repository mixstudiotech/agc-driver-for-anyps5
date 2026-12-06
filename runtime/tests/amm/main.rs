#![cfg(all(windows, feature = "wddm"))]

use agcdrv as runtime;
use runtime::amd::defs::cp_gfx11::pfp::COPY_DATA as Copy;
use runtime::backend::{host_pm4, va, wddm::{Buffer, Device, GuestWindow, MemoryKind, QueueKind}};
use runtime::gpu::packets::{gcr, PacketStream};
use runtime::residency::{GuestMemory, GuestRange, GuestResidency, ImportCache, ImportRefusal, Reach, ResidencyDevice, ResidencyOptions, Submission, WddmWindow};
use std::{collections::BTreeMap, ffi::c_void, ptr::{self, NonNull}, time::Instant};
use windows_sys::Win32::{Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE}, System::Memory::{CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_ALL_ACCESS, PAGE_READWRITE, MEMORY_MAPPED_VIEW_ADDRESS}};

mod mirror;
mod mirror_invalidation;
mod partial_mirror;
mod sparse_retry;
mod sparse_epoch;

const PAGE: u64 = va::GUEST_PAGE_BYTES;
static GPU_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct SectionView { section: HANDLE, view: MEMORY_MAPPED_VIEW_ADDRESS, bytes: u64 }

impl SectionView {
    fn new() -> Self {
        Self::with_pages(4)
    }

    /// A pagefile section of `pages` guest pages, mapped once; page `k` starts with 0x1200_0000 + k.
    fn with_pages(pages: u64) -> Self {
        let bytes = PAGE * pages;
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, ptr::null(), PAGE_READWRITE, 0, bytes as u32, ptr::null());
            assert!(!section.is_null(), "CreateFileMappingW: {}", std::io::Error::last_os_error());
            let view = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, bytes as usize);
            assert!(!view.Value.is_null(), "MapViewOfFile: {}", std::io::Error::last_os_error());
            for page in 0..pages as usize { (view.Value.cast::<u8>().add(page * PAGE as usize) as *mut u32).write(0x1200_0000 + page as u32); }
            Self { section, view, bytes }
        }
    }

}

/// The CPU's view of the test's guest memory, once the residency owns its [`SectionMemory`]: the
/// sections stay mapped until the residency closes.
struct GuestCpu {
    views: Vec<(u64, *mut u8, u64)>,
}

impl GuestCpu {
    fn pointer(&self, guest: u64, count: usize) -> *mut u8 {
        let &(start, view, _) = self.views.iter().find(|&&(start, _, bytes)| guest >= start && guest + count as u64 <= start + bytes).expect("guest memory of the test");
        unsafe { view.add((guest - start) as usize) }
    }

    fn write(&self, guest: u64, data: &[u8]) {
        unsafe { ptr::copy_nonoverlapping(data.as_ptr(), self.pointer(guest, data.len()), data.len()) }
    }

    fn read(&self, guest: u64, count: usize) -> Vec<u8> {
        let mut out = vec![0; count];
        unsafe { ptr::copy_nonoverlapping(self.pointer(guest, count), out.as_mut_ptr(), count) }
        out
    }

    fn write_word(&self, guest: u64, value: u32) {
        self.write(guest, &value.to_le_bytes());
    }

    fn word(&self, guest: u64) -> u32 {
        u32::from_le_bytes(self.read(guest, 4).try_into().unwrap())
    }
}

impl Drop for SectionView {
    fn drop(&mut self) { unsafe { UnmapViewOfFile(self.view); CloseHandle(self.section); } }
}

fn read_pages(device: &mut Device, window: &GuestWindow, guest: u64, pages: usize) -> runtime::Result<Vec<u32>> {
    let addresses: Vec<_> = (0..pages).map(|index| guest + index as u64 * PAGE).collect();
    read_words(device, &[window.backing(1).unwrap()], &addresses)
}

fn read_words(device: &mut Device, targets: &[&Buffer], addresses: &[u64]) -> runtime::Result<Vec<u32>> {
    let output = device.allocate_kind(65536, MemoryKind::Readback)?;
    let stream = copy_words(&output, addresses)?;
    let mut targets = targets.to_vec();
    targets.push(&output);
    let serial = device.submit_host(stream.words(), &targets)?;
    device.wait(serial)?;
    words_of(&output, addresses.len())
}

fn words_of(output: &Buffer, count: usize) -> runtime::Result<Vec<u32>> {
    Ok(output.read()?[..count * 4].chunks_exact(4).map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap())).collect())
}

/// Copies the dword at each of `addresses` into consecutive dwords of `output`.
fn copy_words(output: &Buffer, addresses: &[u64]) -> runtime::Result<PacketStream> {
    let pairs: Vec<_> = addresses.iter().enumerate().map(|(index, &source)| (source, output.address() + index as u64 * 4)).collect();
    copy_dwords(&pairs)
}

/// Copies the dword at the first address of each pair to the second.
fn copy_dwords(pairs: &[(u64, u64)]) -> runtime::Result<PacketStream> {
    let mut stream = PacketStream::new();
    for &(source, destination) in pairs {
        copy_dword(&mut stream, source, destination)?;
    }
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    Ok(stream)
}

/// COPY_DATA of one dword from `source` to `destination`, through GL2, with no cache action.
fn copy_dword(stream: &mut PacketStream, source: u64, destination: u64) -> runtime::Result<()> {
    let mut packet = [0; Copy::WORDS as usize];
    Copy::SRC_SEL.set(&mut packet, Copy::enums::src_sel::TC_L2);
    Copy::DST_SEL.set(&mut packet, Copy::enums::dst_sel::TC_L2);
    Copy::WR_CONFIRM.set(&mut packet, 1);
    packet[2] = source as u32;
    packet[3] = (source >> 32) as u32;
    packet[4] = destination as u32;
    packet[5] = (destination >> 32) as u32;
    stream.raw_packet(Copy::OPCODE, 0, &packet[1..])
}

struct Alias {
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    region: usize,
    offset: u64,
}

/// Guest memory for the tests: a section at the start of each of the first import windows of the
/// guest window.
struct SectionMemory {
    sections: Vec<SectionView>,
    aliases: BTreeMap<usize, Alias>,
    refused: std::sync::Arc<std::sync::Mutex<BTreeMap<u64, ImportRefusal>>>,
    redirected: std::sync::Arc<std::sync::Mutex<BTreeMap<usize, usize>>>,
    epoch: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl SectionMemory {
    fn new() -> Self { Self::with_sections(3, 4) }

    fn with_sections(count: usize, pages: u64) -> Self { Self { sections: (0..count).map(|_| SectionView::with_pages(pages)).collect(), aliases: BTreeMap::new(), refused: Default::default(), redirected: Default::default(), epoch: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1)) } }

    /// The CPU's view of the guest memory, for once the residency owns this.
    fn cpu(&self) -> GuestCpu {
        GuestCpu {
            views: self.sections.iter().enumerate().map(|(region, section)| (va::GUEST_WINDOW_BASE + region as u64 * va::IMPORT_WINDOW_BYTES, section.view.Value.cast::<u8>(), section.bytes)).collect(),
        }
    }

    fn map(&mut self, guest: u64, bytes: u64) -> Option<NonNull<c_void>> {
        let address = guest.checked_sub(va::GUEST_WINDOW_BASE)?;
        let region = (address / va::IMPORT_WINDOW_BYTES) as usize;
        let offset = address % va::IMPORT_WINDOW_BYTES;
        let region = self.redirected.lock().unwrap().get(&region).copied().unwrap_or(region);
        let size = self.sections.get(region)?.bytes;
        if bytes == 0 || offset + bytes > size { return None; }
        let view = unsafe { MapViewOfFile(self.sections[region].section, FILE_MAP_ALL_ACCESS, 0, 0, size as usize) };
        let base = NonNull::new(view.Value)?;
        let alias = unsafe { NonNull::new_unchecked(base.as_ptr().cast::<u8>().add(offset as usize).cast()) };
        self.aliases.insert(alias.as_ptr() as usize, Alias { view, region, offset });
        Some(alias)
    }

    fn unmap(&mut self, alias: NonNull<c_void>) {
        let alias = self.aliases.remove(&(alias.as_ptr() as usize)).unwrap();
        assert_ne!(unsafe { UnmapViewOfFile(alias.view) }, 0);
    }
}

impl GuestMemory for SectionMemory {
    fn mapping_generation(&self) -> u64 { self.epoch.load(std::sync::atomic::Ordering::Acquire) }
    fn map_import(&mut self, guest: u64, bytes: u64) -> Result<NonNull<c_void>, ImportRefusal> {
        if let Some(why) = self.refused.lock().unwrap().get(&guest).copied() { return Err(why); }
        self.map(guest, bytes).ok_or(ImportRefusal::NotGpuVisible)
    }
    fn unmap_import(&mut self, alias: NonNull<c_void>) { self.unmap(alias); }
    fn map_backing(&mut self, guest: u64, bytes: u64) -> runtime::Result<NonNull<c_void>> { self.map(guest, bytes).ok_or_else(|| runtime::Error::invalid("section alias outside test memory")) }
    fn unmap_backing(&mut self, alias: NonNull<c_void>) { self.unmap(alias); }
    fn import_pages(&self, alias: NonNull<c_void>, bytes: u64) -> runtime::Result<Vec<u64>> {
        let mapping = &self.aliases[&(alias.as_ptr() as usize)];
        let pages = va::IMPORT_WINDOW_BYTES / PAGE;
        Ok((0..bytes / PAGE).map(|page| 1 + mapping.region as u64 * pages + mapping.offset / PAGE + page).collect())
    }
    fn gpu_ranges(&mut self, range: GuestRange) -> Vec<GuestRange> {
        self.sections.iter().enumerate().filter_map(|(region, section)| {
            let start = va::GUEST_WINDOW_BASE + region as u64 * va::IMPORT_WINDOW_BYTES;
            let first = range.address.max(start);
            let end = range.end().min(start + section.bytes);
            (first < end).then_some(GuestRange::new(first, end.saturating_sub(first)))
        }).collect()
    }
}

#[test]
#[ignore = "requires the dedicated AMD WDDM test machine and its GPU gate"]
fn backing_survives_guest_unmap_and_maps_allocation_offsets() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let memory = SectionView::new();
    let mut device = Device::open()?;
    let result = (|| -> runtime::Result<()> {
        let guest = va::GUEST_WINDOW_BASE;
        let mut window = device.reserve_guest_window(guest, va::GUEST_END)?;
        unsafe { window.import_backing(&mut device, 1, guest, PAGE * 4, memory.view.Value.cast::<u8>(), ImportCache::Bypass)?; }
        assert_eq!(read_pages(&mut device, &window, guest, 4)?, [0x1200_0000, 0x1200_0001, 0x1200_0002, 0x1200_0003]);
        let physical = window.backing(1).unwrap() as *const _;
        window.release_bindings(&mut device, guest, PAGE * 4)?;
        assert_eq!(window.backing(1).unwrap() as *const _, physical);
        let second = guest + va::IMPORT_WINDOW_BYTES;
        window.bind_backing(&mut device, second, PAGE * 2, 1, PAGE)?;
        assert_eq!(read_pages(&mut device, &window, second, 2)?, [0x1200_0001, 0x1200_0002]);
        assert_eq!(window.backing(1).unwrap() as *const _, physical);
        assert!(window.release_backing(&mut device, 1).is_err());
        window.release_range(&mut device, second, PAGE * 2)?;
        window.bind_backing(&mut device, guest, PAGE, 1, PAGE * 3)?;
        assert_eq!(read_pages(&mut device, &window, guest, 1)?, [0x1200_0003]);
        window.release_bindings(&mut device, guest, PAGE)?;
        let allocations = device.live_allocations();
        window.release_backing(&mut device, 1)?;
        assert_eq!(device.live_allocations() + 1, allocations);
        device.wait_idle()
    })();
    if device.is_lost() { std::mem::forget(memory); }
    result?;
    Ok(())
}

#[test]
#[ignore = "requires the dedicated AMD WDDM test machine and its GPU gate"]
fn copy_budget_failure_preserves_protected_bindings_after_unrelated_eviction() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions { import_budget: PAGE * 12, ..Default::default() })?;
    residency.set_memory(Some(Box::new(SectionMemory::new())))?;
    let a = va::GUEST_WINDOW_BASE;
    let b = a + va::IMPORT_WINDOW_BYTES;
    let c = b + va::IMPORT_WINDOW_BYTES;
    let _unrelated = residency.prepare(&mut device, Reach { ranges: &[GuestRange::new(c, PAGE * 4)], computed_addresses: false })?;
    let residents = residency.prepare(&mut device, Reach { ranges: &[GuestRange::new(a, PAGE * 4), GuestRange::new(b, PAGE * 4)], computed_addresses: false })?;
    assert_eq!(residency.import_count(), 3);
    residency.protect(&residents)?;
    assert!(residency.detach_mirror(&mut device, GuestRange::new(a + va::IMPORT_WINDOW_BYTES * 3, PAGE * 8), &[]).is_err());
    assert_eq!(residency.import_count(), 2, "only the unrelated physical backing may be evicted");
    assert_eq!(residency.targets(&residents)?.len(), 2);
    assert_eq!(read_words(&mut device, &residency.targets(&residents)?, &[a, b])?, [0x1200_0000, 0x1200_0000]);
    residency.close(&mut device)?;
    Ok(())
}

/// The GPU reaches memory through a shared target set, a CPU read waits for the submissions that
/// used the set, and neither the cached set nor one still in flight keeps memory from being released.
#[test]
#[ignore = "requires the dedicated AMD WDDM test machine and its GPU gate"]
fn shared_targets_reach_memory_and_never_pin_a_release() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    residency.set_memory(Some(Box::new(SectionMemory::new())))?;
    let a = va::GUEST_WINDOW_BASE;
    let b = a + va::IMPORT_WINDOW_BYTES;
    let residents = residency.prepare(&mut device, Reach { ranges: &[GuestRange::new(a, PAGE * 4), GuestRange::new(b, PAGE * 4)], computed_addresses: false })?;
    let output = [device.allocate_kind(65536, MemoryKind::Readback)?];
    let mut image = copy_words(&output[0], &[a, b])?.into_words();
    image.extend(host_pm4::nop_fill((host_pm4::IB_ALIGNMENT_DWORDS - image.len() % host_pm4::IB_ALIGNMENT_DWORDS) % host_pm4::IB_ALIGNMENT_DWORDS));
    for _ in 0..3 {
        let targets = residency.shared_targets(&device, &residents, &output)?;
        let serial = device.queue_images(QueueKind::Graphics, std::slice::from_ref(&image), targets)?;
        residency.queued(&residents, Submission::graphics(serial));
    }
    assert_eq!(words_of(&output[0], 2)?, [0x1200_0000, 0x1200_0000]);
    let targets = residency.shared_targets(&device, &residents, &output)?;
    let serial = device.queue_images(QueueKind::Graphics, std::slice::from_ref(&image), targets)?;
    residency.queued(&residents, Submission::graphics(serial));
    residency.release_range(&mut device, GuestRange::new(a, PAGE * 4))?;
    residency.trim(&mut device, 0)?;
    assert_eq!(residency.import_count(), 0);
    residency.close(&mut device)?;
    Ok(())
}

#[test]
#[ignore = "requires Mix AMD WDDM and its GPU gate"]
fn logical_residency_pins_survive_a_queued_submission() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap(); let mut device = Device::open()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    residency.set_memory(Some(Box::new(SectionMemory::with_sections(1, 4))))?;
    let range = GuestRange::new(va::GUEST_WINDOW_BASE, PAGE * 4);
    let residents = residency.prepare(&mut device, Reach { ranges: &[range], computed_addresses: false })?;
    residency.retain_logical(runtime::residency::Queue::Graphics, 0, &residents)?;
    residency.queued(&residents, Submission { queue: runtime::residency::Queue::Graphics, serial: 0 });
    // The queue's next batch while the first one runs (TBDR's first frame on M1).
    residency.retain_logical(runtime::residency::Queue::Graphics, 1, &residents)?;
    residency.queued(&residents, Submission { queue: runtime::residency::Queue::Graphics, serial: 0 });
    assert_eq!(residency.trim(&mut device, 0)?, 0);
    assert_eq!(residency.release_range(&mut device, range).unwrap_err().kind, runtime::ErrorKind::Busy);
    residency.finish_logical(runtime::residency::Queue::Graphics, 0);
    assert_eq!(residency.release_range(&mut device, range).unwrap_err().kind, runtime::ErrorKind::Busy, "the second batch still holds the imports");
    residency.protect(&residents)?;
    residency.finish_logical(runtime::residency::Queue::Graphics, 1);
    // Consume the pre-submit protection too; only the logical lease is under test here.
    residency.queued(&residents, Submission { queue: runtime::residency::Queue::Graphics, serial: 0 });
    assert!(residency.trim(&mut device, 0)? > 0);
    residency.close(&mut device)?;
    Ok(())
}

/// D148 (GTA V, run 20261127-073032: a free waited 60 s while the GPU never went idle). Every batch
/// whose programs compute their addresses holds every import. Once AnyPS5 retires a range, later
/// batches leave its imports out, so it goes as soon as the batches from before it have finished,
/// while a later batch still runs. It goes one import a call (run 20261127-083458: thirty imports
/// in one go held the device thread 2.4 s), and no call waits for the GPU.
#[test]
#[ignore = "requires Mix AMD WDDM and its GPU gate"]
fn a_retiring_range_goes_while_later_batches_run() -> Result<(), Box<dyn std::error::Error>> {
    use runtime::residency::{Queue, Retirement};
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
    use std::time::Duration;
    /// Inside the OS's two seconds for the graphics queue's waits.
    const DEADLINE: Duration = Duration::from_millis(1200);
    const PROMPT: Duration = Duration::from_millis(100);

    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    residency.set_memory(Some(Box::new(SectionMemory::with_sections(3, 4))))?;
    let window = va::IMPORT_WINDOW_BYTES;
    let (a, b, c) = (va::GUEST_WINDOW_BASE, va::GUEST_WINDOW_BASE + window, va::GUEST_WINDOW_BASE + 2 * window);
    // Two imports: the sections in the first two import windows.
    let retiring = GuestRange::new(a, window + PAGE * 4);
    let computed = Reach { ranges: &[], computed_addresses: true };
    let output = [device.allocate_kind(65536, MemoryKind::Readback)?];
    let mut gates = device.allocate_kind(4096, MemoryKind::Readback)?;
    gates.fill(0)?;
    let (gate_words, _) = gates.mapping().ok_or("the gates have no CPU mapping")?;
    let gate_words = gate_words as usize;
    // The CPU opens gate `index` for the batch waiting at it; a held buffer would make the write
    // wait for that batch.
    let open = move |index: usize| unsafe { &*(gate_words as *const AtomicU32).add(index) }.store(1, SeqCst);
    // A batch on the graphics queue: waits for gate `gate` to open, then copies the first dword of
    // each of `sources` to `output` from dword `at` on.
    let batch = |gate: usize, sources: &[u64], at: u64| -> runtime::Result<Vec<u32>> {
        let mut stream = PacketStream::new();
        stream.wait_memory_at_least(gates.address() + gate as u64 * 4, 1, 10)?;
        for (index, &source) in sources.iter().enumerate() {
            copy_dword(&mut stream, source, output[0].address() + (at + index as u64) * 4)?;
        }
        stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
        let mut image = stream.into_words();
        image.extend(host_pm4::nop_fill((host_pm4::IB_ALIGNMENT_DWORDS - image.len() % host_pm4::IB_ALIGNMENT_DWORDS) % host_pm4::IB_ALIGNMENT_DWORDS));
        Ok(image)
    };
    let (first, second) = (batch(0, &[a, b, c], 0)?, batch(1, &[c], 3)?);
    let finished = AtomicBool::new(false);
    let outcome = std::thread::scope(|scope| {
        // Opens both gates at the deadline: a step that waits for the GPU shows as one that took
        // that long, and the graphics queue never meets the OS's timeout.
        scope.spawn(|| {
            let started = Instant::now();
            while !finished.load(SeqCst) && started.elapsed() < DEADLINE {
                std::thread::sleep(Duration::from_millis(1));
            }
            open(0);
            open(1);
        });
        let outcome = (|| -> Result<(u64, u64, [Duration; 2], [Retirement; 2], u64), Box<dyn std::error::Error>> {
            let held = residency.prepare(&mut device, computed)?;
            assert!([a, b, c].iter().all(|start| held.starts().contains(start)), "a computed-address batch holds every import: {:?}", held.starts());
            let targets = residency.shared_targets_with(&device, &held, &[&output[0], &gates])?;
            let one = device.queue_images(QueueKind::Graphics, std::slice::from_ref(&first), targets)?;
            residency.retain_logical(Queue::Graphics, one, &held)?;
            residency.queued(&held, Submission::graphics(one));
            let started = Instant::now();
            let refused = residency.release_retiring(&mut device, retiring)?;
            assert!(matches!(refused, Retirement::Held(_)), "{refused:?}");
            assert!(started.elapsed() < PROMPT, "a refused release took {:?}", started.elapsed());
            let later = residency.prepare(&mut device, computed)?;
            assert_eq!(later.starts(), &[c], "a batch prepared after the range began to retire leaves its imports out");
            let targets = residency.shared_targets_with(&device, &later, &[&output[0], &gates])?;
            let two = device.queue_images(QueueKind::Graphics, std::slice::from_ref(&second), targets)?;
            residency.retain_logical(Queue::Graphics, two, &later)?;
            residency.queued(&later, Submission::graphics(two));
            open(0);
            device.wait_on(QueueKind::Graphics, one)?;
            residency.finish_logical(Queue::Graphics, one);
            let mut took = [Duration::ZERO; 2];
            let mut steps = Vec::new();
            for slot in &mut took {
                let started = Instant::now();
                steps.push(residency.release_retiring(&mut device, retiring)?);
                *slot = started.elapsed();
            }
            device.poll();
            let steps: [Retirement; 2] = steps.try_into().expect("two steps");
            Ok((one, two, took, steps, device.completed_on(QueueKind::Graphics)))
        })();
        finished.store(true, SeqCst);
        outcome
    });
    open(0);
    open(1);
    let (one, two, took, steps, completed) = outcome?;
    device.wait_on(QueueKind::Graphics, two)?;
    residency.finish_logical(Queue::Graphics, two);
    println!("two imports released in two steps of {:?} and {:?} while batch #{two} still waited (graphics completed #{completed}, first batch #{one}): {steps:?}", took[0], took[1]);
    assert!(matches!(steps[0], Retirement::Step { .. }), "the first call releases one import and leaves the other: {:?}", steps[0]);
    assert!(matches!(steps[1], Retirement::Done { released: 2, times: Some(_) }), "the second releases the other and finishes: {:?}", steps[1]);
    assert!(completed < two, "the later batch had finished before the release");
    assert!(took.iter().all(|step| *step < PROMPT), "a step waited: {took:?}");
    assert_eq!(words_of(&output[0], 4)?, [0x1200_0000; 4]);
    residency.close(&mut device)?;
    Ok(())
}

/// The guest words at `addresses`, read by a GPU batch that holds every backing the residency
/// made (ids from 1): what the GPU sees there, zero where nothing is bound.
fn read_guest(device: &mut Device, residency: &GuestResidency<WddmWindow>, addresses: &[u64]) -> runtime::Result<Vec<u32>> {
    let window = residency.window().guest_window();
    let backings: Vec<&Buffer> = (1..=64).filter_map(|id| window.backing(id)).collect();
    read_words(device, &backings, addresses)
}

/// D153 (PAL's sparse remap): 2048 PRT pages bind as one import and one physical backing a
/// window, not one a page (GTA V bound 400 MiB as 25600 imports, 3.6 s; B118). A release of part
/// of them goes at once, without waiting for queued work: right after it the part reads zero and
/// its neighbours in the same import keep reading their memory. Binding a part again maps GPU
/// addresses only: its physical backing stayed. Every read is a batch queued right after the
/// change, so it also checks that a batch waits for the paging queue on the GPU (no CPU wait):
/// without that wait it would read pages not yet mapped.
#[test]
#[ignore = "requires the mix GPU"]
fn sparse_pages_bind_as_runs_and_a_part_goes_at_once() -> Result<(), Box<dyn std::error::Error>> {
    const WINDOWS: u64 = 4;
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency = GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let pages = va::IMPORT_WINDOW_BYTES / PAGE;
    residency.set_memory(Some(Box::new(SectionMemory::with_sections(WINDOWS as usize, pages))))?;
    let window = |index: u64| va::GUEST_WINDOW_BASE + index * va::IMPORT_WINDOW_BYTES;
    // Page `k` of each window starts with 0x1200_0000 + k.
    let first_word = |page: u64| 0x1200_0000 + page as u32;
    let all = GuestRange::new(window(0), WINDOWS * pages * PAGE);
    residency.sparse_reserve(&mut device, all, true)?;
    let _ = residency.take_binding_stats();

    let started = Instant::now();
    residency.sparse_bind(&mut device, all)?;
    let bound = started.elapsed();
    let made = residency.take_binding_stats();
    let probes = [window(0), window(1) + 99 * PAGE, window(1) + 100 * PAGE, window(2) + 7 * PAGE, window(3) + (pages - 1) * PAGE];
    let words = read_guest(&mut device, &residency, &probes)?;
    assert_eq!(words, [first_word(0), first_word(99), first_word(100), first_word(7), first_word(pages - 1)], "every bound page reads its memory");
    assert_eq!(made.created, WINDOWS, "one physical backing a window: {made:?}");

    // AnyPS5 releases 64 KiB inside window 1's import.
    let cut = GuestRange::new(window(1) + 100 * PAGE, 4 * PAGE);
    let started = Instant::now();
    let released = residency.release_sparse(&mut device, cut)?;
    let went = started.elapsed();
    let around = [cut.address - PAGE, cut.address, cut.address + 3 * PAGE, cut.end()];
    let words = read_guest(&mut device, &residency, &around)?;
    assert_eq!(words, [first_word(99), 0, 0, first_word(104)], "the part reads zero and its neighbours their memory");
    assert_eq!(released, 1, "one import was cut");

    // The synchronization unbinds 64 KiB of window 2 and binds it again.
    let again = GuestRange::new(window(2) + 8 * PAGE, 4 * PAGE);
    residency.sparse_unbind(&mut device, again)?;
    let words = read_guest(&mut device, &residency, &[again.address, again.end()])?;
    assert_eq!(words, [0, first_word(12)], "an unbound part reads zero");
    let _ = residency.take_binding_stats();
    let started = Instant::now();
    residency.sparse_bind(&mut device, again)?;
    let rebound = started.elapsed();
    let rebind = residency.take_binding_stats();
    let words = read_guest(&mut device, &residency, &[again.address - PAGE, again.address, again.address + 3 * PAGE])?;
    assert_eq!(words, [first_word(7), first_word(8), first_word(11)], "the part reads its memory again");
    assert_eq!((rebind.created, rebind.reused_bytes), (0, again.bytes), "binding again reuses the backing: {rebind:?}");
    println!(
        "{} sparse pages bound in {bound:?} ({} backings); 64 KiB released at once in {went:?}; bound again in {rebound:?}",
        WINDOWS * pages, made.created
    );
    residency.close(&mut device)?;
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn mec_chain_enters_a_separate_native_buffer() -> Result<(), Box<dyn std::error::Error>> {
    use runtime::agc::cmd::{packets::HostPackets, DeviceConstants, HostGeneration};
    use runtime::agc::target::{Op, Queue};
    use runtime::backend::wddm::SubmitLayout;
    use runtime::gpu::agc::NOP_PAD;

    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    device.open_compute_queue()?;
    let mut commands = device.allocate_kind(4096, MemoryKind::Commands)?;
    let mut label = device.allocate_kind(4096, MemoryKind::Readback)?;
    label.fill(0)?;
    let consts = DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 0,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::default(),
    };
    let packets = HostPackets::new(&consts);
    let write = Op::WriteData {
        dst: 5,
        pfp: false,
        address: label.address(),
        values: &[2],
        increment: true,
        confirm: true,
        abi_control: 0,
    };
    let mut target = [NOP_PAD; 8];
    let dwords = packets.size(&write, Queue::Compute)? as usize;
    packets.write(&write, Queue::Compute, &mut target[..dwords])?;
    let bytes: Vec<_> = target.iter().flat_map(|word| word.to_le_bytes()).collect();
    commands.write(0, &bytes)?;

    let mut stub = [NOP_PAD; 8];
    let jump = Op::Jump { target: commands.address(), dwords: 8, chain: true, abi_control: 0 };
    packets.write(&jump, Queue::Compute, &mut stub[4..])?;
    let serial = device.queue_host_on(QueueKind::Compute, &stub, &[&commands, &label], SubmitLayout::Single)?;
    device.wait_on(QueueKind::Compute, serial)?;
    let value = words_of(&label, 1)?[0];
    println!("MEC_CHAIN_LABEL={value}");
    assert_eq!(value, 2);
    Ok(())
}
