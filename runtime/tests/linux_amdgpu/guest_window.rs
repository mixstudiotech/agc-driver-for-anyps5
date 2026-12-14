//! The Linux guest window (D157) on the device: a memfd backing imported once and bound at the
//! guest's addresses and at the mirror, a second binding of the same pages, PRT pages that read
//! zero, driver memory in the mirror, and what a PRT mapping of the whole window costs.

use agcdrv as runtime;
use runtime::amd::defs::cp_gfx11::pfp::{COPY_DATA as Copy, WRITE_DATA as Write};
use runtime::backend::va;
use runtime::gpu::packets::PacketStream;
use runtime::residency::ImportCache;
use runtime::Device;
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::time::Instant;

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

const MB: u64 = 1 << 20;
/// A guest window of four 8 MiB import windows, in the guest window's address range.
const BASE: u64 = va::GUEST_WINDOW_BASE + 0x40_0000_0000;
const END: u64 = BASE + 32 * MB;
/// The memfd's pages the backing takes: two runs, out of order, as a guest range can map them.
const RUNS: [(u64, u64); 2] = [(4 * MB, 2 * MB), (1 * MB, 2 * MB)];
const BYTES: u64 = 4 * MB;
const GUEST: u64 = BASE;
const SECOND: u64 = BASE + 8 * MB;

unsafe extern "C" {
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
    fn ftruncate(fd: c_int, length: i64) -> c_int;
    fn fcntl(fd: c_int, command: c_int, ...) -> c_int;
    fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
    fn close(fd: c_int) -> c_int;
}

/// A memfd sealed against shrinking, as AnyPS5's direct memory is, and a CPU view of all of it.
struct Memory {
    fd: c_int,
    view: *mut u8,
    bytes: usize,
}

impl Memory {
    fn new(bytes: usize) -> Outcome<Self> {
        const MFD_CLOEXEC: c_uint = 1;
        const MFD_ALLOW_SEALING: c_uint = 2;
        const F_ADD_SEALS: c_int = 1033;
        const F_SEAL_SHRINK: c_int = 2;
        let fd = unsafe { memfd_create(c"agc guest window".as_ptr(), MFD_CLOEXEC | MFD_ALLOW_SEALING) };
        if fd < 0 || unsafe { ftruncate(fd, bytes as i64) } != 0 || unsafe { fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK) } != 0 {
            return Err(format!("memfd: {}", std::io::Error::last_os_error()).into());
        }
        let view = unsafe { mmap(std::ptr::null_mut(), bytes, 3, 1, fd, 0) };
        if view as isize == -1 {
            return Err(format!("mmap: {}", std::io::Error::last_os_error()).into());
        }
        Ok(Self { fd, view: view.cast(), bytes })
    }

    /// The word at memfd offset `offset`.
    fn get(&self, offset: u64) -> u32 {
        unsafe { self.view.add(offset as usize).cast::<u32>().read_volatile() }
    }

    fn set(&self, offset: u64, value: u32) {
        unsafe { self.view.add(offset as usize).cast::<u32>().write_volatile(value) };
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        unsafe {
            munmap(self.view.cast(), self.bytes);
            close(self.fd);
        }
    }
}

/// The memfd offset of byte `at` of the backing, whose runs are [`RUNS`].
fn file_offset(at: u64) -> u64 {
    let mut skipped = 0;
    for (offset, bytes) in RUNS {
        if at < skipped + bytes {
            return offset + (at - skipped);
        }
        skipped += bytes;
    }
    panic!("0x{at:x} is past the backing");
}

struct Commands(PacketStream);

impl Commands {
    fn new() -> Self {
        Self(PacketStream::new())
    }

    fn write(&mut self, address: u64, value: u32) -> Outcome<()> {
        let mut packet = [0; 5];
        Write::DST_SEL.set(&mut packet, Write::enums::dst_sel::MEMORY);
        Write::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = address as u32;
        packet[3] = (address >> 32) as u32;
        packet[4] = value;
        Ok(self.0.raw_packet(Write::OPCODE, 0, &packet[1..])?)
    }

    fn copy(&mut self, source: u64, destination: u64) -> Outcome<()> {
        let mut packet = [0; Copy::WORDS as usize];
        Copy::SRC_SEL.set(&mut packet, Copy::enums::src_sel::TC_L2);
        Copy::DST_SEL.set(&mut packet, Copy::enums::dst_sel::TC_L2);
        Copy::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = source as u32;
        packet[3] = (source >> 32) as u32;
        packet[4] = destination as u32;
        packet[5] = (destination >> 32) as u32;
        Ok(self.0.raw_packet(Copy::OPCODE, 0, &packet[1..])?)
    }

    /// Runs the stream on the graphics queue, naming `targets`, and waits for it.
    fn run(self, device: &mut Device, targets: &[&runtime::Buffer]) -> Outcome<()> {
        let serial = device.submit_host(&self.0.into_words(), targets)?;
        Ok(device.wait(serial)?)
    }
}

#[test]
#[ignore = "needs an amdgpu device and access to /dev/udmabuf"]
fn the_guest_window_binds_mirrors_and_zeroes_guest_pages() -> Outcome<()> {
    let mut device = Device::open()?;
    let memory = Memory::new(8 * MB as usize)?;
    let mut window = device.reserve_guest_window(BASE, END)?;
    let zero = window.reserve_mirror(&mut device)?;
    println!("mirror window: unbound pages read zero: {zero}");
    let mut result = device.allocate_kind(64 << 10, runtime::backend::MemoryKind::Readback)?;
    result.fill(0xee)?;

    // 1. One backing of two runs, bound at GUEST and in its mirror.
    window.import_backing(&mut device, 1, GUEST, BYTES, memory.fd, &RUNS, ImportCache::Cached)?;
    let mut commands = Commands::new();
    commands.write(GUEST + 0x100, 0x1111_0001)?;
    commands.write(GUEST + 3 * MB, 0x1111_0002)?;
    commands.write(va::mirror(GUEST) + 0x200, 0x1111_0003)?;
    let backing = window.backing(1).expect("imported");
    commands.run(&mut device, &[backing])?;
    let one = [memory.get(file_offset(0x100)), memory.get(file_offset(3 * MB)), memory.get(file_offset(0x200))];
    println!("guest and mirror writes land in the memfd: {one:08x?}");

    // 2. The same pages bound a second time, at SECOND.
    window.bind_backing(&mut device, SECOND, 2 * MB, 1, 2 * MB)?;
    let mut commands = Commands::new();
    commands.write(SECOND + 0x300, 0x2222_0001)?;
    let backing = window.backing(1).expect("imported");
    commands.run(&mut device, &[backing])?;
    let two = memory.get(file_offset(2 * MB + 0x300));
    println!("a write through the second binding lands at backing offset 2 MiB + 0x300: {two:08x}");

    // 3. PRT pages: the second binding released as PRT reads zero, GUEST still reads the memfd.
    memory.set(file_offset(2 * MB + 0x400), 0x3333_0001);
    window.release_bindings_zero(&mut device, SECOND, 2 * MB)?;
    let mut commands = Commands::new();
    commands.copy(SECOND + 0x400, result.address())?;
    commands.copy(GUEST + 2 * MB + 0x400, result.address() + 4)?;
    commands.copy(va::mirror(BASE + 16 * MB), result.address() + 8)?;
    let backing = window.backing(1).expect("imported");
    commands.run(&mut device, &[backing, &result])?;
    let read = result.read()?;
    let word = |at: usize| u32::from_le_bytes(read[at..at + 4].try_into().unwrap());
    let three = [word(0), word(4), word(8)];
    println!("released PRT page, live binding, unbound mirror page read: {three:08x?}");

    // 4. Driver memory in the mirror takes the mirror's writes; the guest pages keep theirs.
    memory.set(file_offset(0x500), 0x4444_0000);
    let detached = window.detach_mirror(&mut device, GUEST, 64 << 10)?.address();
    let mut commands = Commands::new();
    commands.write(va::mirror(GUEST) + 0x500, 0x4444_0001)?;
    let mirror = window.mirror_targets(GUEST, 64 << 10).expect("mapped");
    commands.run(&mut device, &mirror)?;
    let four_guest = memory.get(file_offset(0x500));
    window.attach_mirror(&mut device, GUEST)?;
    let mut commands = Commands::new();
    commands.copy(va::mirror(GUEST) + 0x500, result.address() + 12)?;
    let backing = window.backing(1).expect("imported");
    commands.run(&mut device, &[backing, &result])?;
    let restored = u32::from_le_bytes(result.read()?[12..16].try_into().unwrap());
    println!("driver memory at 0x{detached:x}: the guest page kept {four_guest:08x}; after attaching, the mirror reads the guest page again: {restored:08x}");

    // 5. Releases.
    window.release_bindings(&mut device, GUEST, BYTES)?;
    window.release_backing(&mut device, 1)?;
    drop(window);

    // 6. What a PRT mapping of the whole guest window costs (the mirror of a real one).
    let started = Instant::now();
    let mut whole = device.reserve_guest_window(va::GUEST_WINDOW_BASE, va::GUEST_END)?;
    let zero_whole = whole.reserve_mirror(&mut device)?;
    let mapped = started.elapsed();
    drop(whole);
    println!(
        "a PRT mirror of the whole guest window (0x{:x} bytes): {zero_whole}, mapped in {:.3} ms",
        va::GUEST_END - va::GUEST_WINDOW_BASE,
        mapped.as_secs_f64() * 1e3
    );

    let ok = one == [0x1111_0001, 0x1111_0002, 0x1111_0003]
        && two == 0x2222_0001
        && three == [0, 0x3333_0001, 0]
        && four_guest == 0x4444_0000
        && restored == 0x4444_0000
        && zero;
    println!("conclusion: {}", if ok { "the guest window maps, mirrors, zeroes and detaches as the WDDM one does" } else { "the guest window does NOT behave as the WDDM one" });
    assert!(ok);
    Ok(())
}
