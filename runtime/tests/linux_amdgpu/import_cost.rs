//! What the residency's import pattern costs on the device, with no submission: one udmabuf
//! import per backing of a memfd, mapped at its guest address and in the mirror, for 8 MiB
//! backings whose pages the memfd has not allocated yet, the same backings once it has, and
//! 16 KiB backings; and what one read of `/proc/self/maps` costs in a process with thousands of
//! mappings, which the Linux `GuestAccess` reads when its cache misses.

use agcdrv as runtime;
use runtime::backend::va;
use runtime::residency::ImportCache;
use runtime::Device;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::time::{Duration, Instant};

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

const MB: u64 = 1 << 20;
const BASE: u64 = va::GUEST_WINDOW_BASE + 0x40_0000_0000;
const BACKINGS: u64 = 64;
const BACKING: u64 = 8 * MB;
const SMALL: u64 = 16 << 10;
const SMALL_BACKINGS: u64 = 512;
const END: u64 = BASE + BACKINGS * BACKING;

unsafe extern "C" {
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
    fn ftruncate(fd: c_int, length: i64) -> c_int;
    fn fcntl(fd: c_int, command: c_int, ...) -> c_int;
    fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
    fn close(fd: c_int) -> c_int;
}

/// A memfd of `bytes` whose pages nothing has touched, sealed against shrinking as AnyPS5's direct
/// memory is (udmabuf takes no other).
fn memfd(bytes: u64) -> Outcome<c_int> {
    const MFD_CLOEXEC: c_uint = 1;
    const MFD_ALLOW_SEALING: c_uint = 2;
    const F_ADD_SEALS: c_int = 1033;
    const F_SEAL_SHRINK: c_int = 2;
    let fd = unsafe { memfd_create(c"agc import cost".as_ptr(), MFD_CLOEXEC | MFD_ALLOW_SEALING) };
    if fd < 0 || unsafe { ftruncate(fd, bytes as i64) } != 0 || unsafe { fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK) } != 0 {
        return Err(format!("memfd: {}", std::io::Error::last_os_error()).into());
    }
    Ok(fd)
}

/// Imports `count` backings of `size` from the start of `fd`, each at its own guest page run and
/// in its own import window, then releases them: the time per backing.
fn import_pass(device: &mut Device, fd: c_int, count: u64, size: u64) -> Outcome<Duration> {
    let mut window = device.reserve_guest_window(BASE, END)?;
    window.reserve_mirror(device)?;
    let started = Instant::now();
    for index in 0..count {
        let guest = BASE + index * BACKING;
        window.import_backing(device, index + 1, guest, size, fd, &[(index * size, size)], ImportCache::Cached)?;
    }
    let took = started.elapsed() / count as u32;
    for index in 0..count {
        window.release_bindings(device, BASE + index * BACKING, size)?;
        window.release_backing(device, index + 1)?;
    }
    Ok(took)
}

/// One read and parse of `/proc/self/maps` (as `GuestAccess::query` does) while the process has
/// `extra` more mappings than it started with: the lines and the time of a read.
fn maps_read(extra: usize) -> Outcome<(usize, Duration)> {
    const PAGE: usize = 4096;
    // Alternating protections keep neighbouring mappings from merging into one line.
    let mut mapped = Vec::with_capacity(extra);
    for index in 0..extra {
        let protection = if index % 2 == 0 { 1 } else { 3 };
        let at = unsafe { mmap(std::ptr::null_mut(), PAGE, protection, 0x22, -1, 0) };
        if at as isize == -1 {
            return Err(format!("mmap: {}", std::io::Error::last_os_error()).into());
        }
        mapped.push(at);
    }
    let mut best = Duration::MAX;
    let mut lines = 0;
    for _ in 0..20 {
        let started = Instant::now();
        let maps = std::fs::read_to_string("/proc/self/maps")?;
        // The parse `query` does for a line, done for all of them: an address past the last one.
        let parsed = maps
            .lines()
            .filter_map(|line| {
                let mut fields = line.split_ascii_whitespace();
                let (range, permissions) = (fields.next()?, fields.next()?);
                let (start, end) = range.split_once('-')?;
                Some((u64::from_str_radix(start, 16).ok()?, u64::from_str_radix(end, 16).ok()?, permissions.as_bytes().first() == Some(&b'r')))
            })
            .filter(|&(start, end, _)| (start..end).contains(&u64::MAX))
            .count();
        best = best.min(started.elapsed());
        lines = maps.lines().count() + parsed;
    }
    for at in mapped {
        unsafe { munmap(at, PAGE) };
    }
    Ok((lines, best))
}

#[test]
#[ignore = "needs an amdgpu device and access to /dev/udmabuf"]
fn per_backing_imports_and_maps_reads_cost() -> Outcome<()> {
    let mut device = Device::open()?;
    let fd = memfd(BACKINGS * BACKING)?;
    let untouched = import_pass(&mut device, fd, BACKINGS, BACKING)?;
    let touched = import_pass(&mut device, fd, BACKINGS, BACKING)?;
    let small = import_pass(&mut device, fd, SMALL_BACKINGS.min(BACKINGS), SMALL)?;
    unsafe { close(fd) };
    let per_mib = |took: Duration| took.as_secs_f64() * 1e6 / (BACKING / MB) as f64;
    println!(
        "8 MiB backings: {:.0} µs each ({:.0} µs/MiB) with the memfd's pages not yet allocated, {:.0} µs each ({:.0} µs/MiB) once they are; 16 KiB backings: {:.0} µs each",
        untouched.as_secs_f64() * 1e6,
        per_mib(untouched),
        touched.as_secs_f64() * 1e6,
        per_mib(touched),
        small.as_secs_f64() * 1e6
    );
    for extra in [0, 2000, 5000] {
        let (lines, took) = maps_read(extra)?;
        println!("/proc/self/maps with {lines} lines: {:.2} ms a read and parse", took.as_secs_f64() * 1e3);
    }
    let first_frame = untouched.as_secs_f64() * (512 * MB / BACKING) as f64;
    println!("conclusion: importing 512 MiB this way inside a frame takes {:.0} ms; a cache miss of GuestAccess costs one maps read", first_frame * 1e3);
    Ok(())
}

/// A submission of `words` naming `targets`, waited for: its time.
fn submit_once(device: &mut Device, words: &[u32], targets: &[&runtime::Buffer]) -> Outcome<Duration> {
    let started = Instant::now();
    let serial = device.submit_host(words, targets)?;
    device.wait(serial)?;
    Ok(started.elapsed())
}

/// What the kernel charges a submission for the imports it names: the first submission that
/// names fresh imports and the ones after it, for 64 imports of 8 MiB and for one of 512 MiB.
#[test]
#[ignore = "needs an amdgpu device and access to /dev/udmabuf"]
fn naming_imports_in_a_submission_costs() -> Outcome<()> {
    use runtime::amd::defs::cp_gfx11::pfp::WRITE_DATA as Write;
    let mut device = Device::open()?;
    let target = device.allocate(64 << 10)?;
    let mut stream = runtime::gpu::packets::PacketStream::new();
    let mut packet = [0; 5];
    Write::DST_SEL.set(&mut packet, Write::enums::dst_sel::MEMORY);
    Write::WR_CONFIRM.set(&mut packet, 1);
    packet[2] = target.address() as u32;
    packet[3] = (target.address() >> 32) as u32;
    packet[4] = 1;
    stream.raw_packet(Write::OPCODE, 0, &packet[1..])?;
    let words = stream.into_words();
    let empty = submit_once(&mut device, &words, &[])?;
    let mut rows = Vec::new();
    for (count, size) in [(64u64, BACKING), (1, BACKINGS * BACKING)] {
        let fd = memfd(BACKINGS * BACKING)?;
        let imports: Vec<runtime::Buffer> = (0..count).map(|index| device.import_shared(fd, &[(index * size, size)])).collect::<Result<_, _>>()?;
        unsafe { close(fd) };
        let named: Vec<&runtime::Buffer> = imports.iter().collect();
        let first = submit_once(&mut device, &words, &named)?;
        let mut steady = Duration::MAX;
        for _ in 0..50 {
            steady = steady.min(submit_once(&mut device, &words, &named)?);
        }
        rows.push((count, size, first, steady));
    }
    println!("a submission naming nothing: {:.0} µs", empty.as_secs_f64() * 1e6);
    for (count, size, first, steady) in &rows {
        println!(
            "{count} imports of {} MiB: the first submission naming them {:.2} ms, later ones {:.0} µs",
            size / MB,
            first.as_secs_f64() * 1e3,
            steady.as_secs_f64() * 1e6
        );
    }
    let (many, one) = (rows[0], rows[1]);
    println!(
        "conclusion: the first naming costs {:.1}x as much for 64 imports as for one of the same pages; later submissions {:.1}x",
        many.2.as_secs_f64() / one.2.as_secs_f64(),
        many.3.as_secs_f64() / one.3.as_secs_f64()
    );
    Ok(())
}
