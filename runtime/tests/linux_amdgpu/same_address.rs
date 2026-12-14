//! Guest memory at one address for the CPU and the GPU. AnyPS5 keeps PS5 direct memory in a
//! memfd mapped at the guest's addresses (`libkernel/DirectMemory`) and flexible memory in
//! private anonymous pages. Three ways to give such memory to the GPU at the same address, where
//! the Windows backend needs mirror windows: wrap the pages as userptr objects
//! ([`Device::import_host`]), let the GPU own them and map its buffers for the CPU at the
//! guest's addresses ([`Device::allocate_guest`]), or import the memfd once through udmabuf and
//! map its ranges for the GPU wherever the CPU maps them ([`Device::import_memfd`]).

use agcdrv as runtime;
use runtime::amd::defs::cp_gfx11::pfp::{COPY_DATA as Copy, WAIT_REG_MEM as Wait, WRITE_DATA as Write};
use runtime::gpu::packets::PacketStream;
use runtime::{Buffer, Device};
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::time::{Duration, Instant};

/// Where AnyPS5 maps PS5 direct memory, and a second view of the same pages.
const DIRECT: usize = 0x10_0000_0000;
const DIRECT_ALIAS: usize = 0x10_8000_0000;
/// Private anonymous pages, as AnyPS5's flexible memory.
const FLEXIBLE: usize = 0x11_0000_0000;
/// A page of labels the CPU writes while the GPU waits on them.
const LABELS: usize = 0x12_0000_0000;
/// The views of the submission cost probe.
const VIEWS: usize = 0x13_0000_0000;
/// Guest memory the GPU owns, its second view, and the buffers of its cost probe.
const OWNED: usize = 0x14_0000_0000;
const OWNED_ALIAS: usize = 0x14_8000_0000;
const OWNED_MANY: usize = 0x15_0000_0000;
/// An imported memfd, a view of its second half, and the big import of the cost probe.
const IMPORTED: usize = 0x16_0000_0000;
const IMPORTED_ALIAS: usize = 0x16_8000_0000;
const BYTES: usize = 64 << 20;

const PROT_READ: c_int = 0x1;
const PROT_WRITE: c_int = 0x2;
const MAP_SHARED: c_int = 0x01;
const MAP_PRIVATE: c_int = 0x02;
const MAP_ANONYMOUS: c_int = 0x20;
const MAP_FIXED_NOREPLACE: c_int = 0x10_0000;
const MFD_CLOEXEC: c_uint = 0x1;
const MFD_ALLOW_SEALING: c_uint = 0x2;
const F_ADD_SEALS: c_int = 1033;
const F_SEAL_SHRINK: c_int = 0x0002;

unsafe extern "C" {
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
    fn ftruncate(fd: c_int, length: i64) -> c_int;
    fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn fcntl(fd: c_int, command: c_int, ...) -> c_int;
}

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

/// One graphics submission, waited for.
trait Run {
    fn run(&mut self, words: &[u32], targets: &[&Buffer]) -> runtime::Result<()>;
}

impl Run for Device {
    fn run(&mut self, words: &[u32], targets: &[&Buffer]) -> runtime::Result<()> {
        let serial = self.submit_host(words, targets)?;
        self.wait(serial)
    }
}

/// A memfd, as AnyPS5's direct memory backing.
struct Memfd(c_int);

impl Memfd {
    fn new(bytes: usize) -> Outcome<Self> {
        let fd = unsafe { memfd_create(c"agc direct memory".as_ptr(), MFD_CLOEXEC | MFD_ALLOW_SEALING) };
        if fd < 0 {
            return Err(format!("memfd_create: {}", std::io::Error::last_os_error()).into());
        }
        let file = Self(fd);
        if unsafe { ftruncate(fd, bytes as i64) } != 0 {
            return Err(format!("ftruncate: {}", std::io::Error::last_os_error()).into());
        }
        Ok(file)
    }

    /// udmabuf takes only memfds that cannot shrink.
    fn seal_shrink(&self) -> Outcome<()> {
        if unsafe { fcntl(self.0, F_ADD_SEALS, F_SEAL_SHRINK) } != 0 {
            return Err(format!("F_SEAL_SHRINK: {}", std::io::Error::last_os_error()).into());
        }
        Ok(())
    }
}

impl Drop for Memfd {
    fn drop(&mut self) {
        unsafe { close(self.0) };
    }
}

/// Pages mapped at a fixed address, unmapped on drop.
struct Pages {
    at: *mut u8,
    bytes: usize,
}

impl Pages {
    fn map(at: usize, bytes: usize, flags: c_int, fd: c_int, offset: usize) -> Outcome<Self> {
        let placed = unsafe {
            mmap(at as *mut c_void, bytes, PROT_READ | PROT_WRITE, flags | MAP_FIXED_NOREPLACE, fd, offset as i64)
        };
        if placed as isize == -1 {
            return Err(format!("mmap at 0x{at:x}: {}", std::io::Error::last_os_error()).into());
        }
        let pages = Self { at: placed.cast(), bytes };
        if placed as usize != at {
            return Err(format!("mmap placed 0x{:x}, wanted 0x{at:x}", placed as usize).into());
        }
        Ok(pages)
    }

    fn shared(file: &Memfd, at: usize, bytes: usize) -> Outcome<Self> {
        Self::map(at, bytes, MAP_SHARED, file.0, 0)
    }

    /// `bytes` of the memfd from `offset`, at `at`.
    fn shared_from(file: &Memfd, offset: usize, at: usize, bytes: usize) -> Outcome<Self> {
        Self::map(at, bytes, MAP_SHARED, file.0, offset)
    }

    fn anonymous(at: usize, bytes: usize) -> Outcome<Self> {
        Self::map(at, bytes, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
    }

    fn address(&self, offset: usize) -> u64 {
        self.at as u64 + offset as u64
    }

    fn get(&self, offset: usize) -> u32 {
        unsafe { self.at.add(offset).cast::<u32>().read_volatile() }
    }

    fn set(&self, offset: usize, value: u32) {
        unsafe { self.at.add(offset).cast::<u32>().write_volatile(value) };
    }
}

impl Drop for Pages {
    fn drop(&mut self) {
        unsafe { munmap(self.at.cast(), self.bytes) };
    }
}

/// Host PM4 for the graphics ring, built with the driver's packet stream.
struct Commands(PacketStream);

impl Commands {
    fn new() -> Self {
        Self(PacketStream::new())
    }

    /// WRITE_DATA to memory, confirmed.
    fn write(&mut self, address: u64, values: &[u32]) -> Outcome<()> {
        let mut packet = vec![0; 4 + values.len()];
        Write::DST_SEL.set(&mut packet, Write::enums::dst_sel::MEMORY);
        Write::WR_CONFIRM.set(&mut packet, 1);
        packet[2] = address as u32;
        packet[3] = (address >> 32) as u32;
        packet[4..].copy_from_slice(values);
        Ok(self.0.raw_packet(Write::OPCODE, 0, &packet[1..])?)
    }

    /// COPY_DATA of 32 bits from memory to memory through GL2, confirmed.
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

    /// WAIT_REG_MEM: the micro engine polls `address` until it holds `value`.
    fn wait_equal(&mut self, address: u64, value: u32) -> Outcome<()> {
        let mut packet = [0; Wait::WORDS as usize];
        Wait::FUNCTION.set(&mut packet, Wait::enums::function::EQUAL_TO_THE_REFERENCE_VALUE);
        Wait::MEM_SPACE.set(&mut packet, Wait::enums::mem_space::MEMORY_SPACE);
        packet[2] = address as u32;
        packet[3] = (address >> 32) as u32;
        packet[4] = value;
        packet[5] = u32::MAX;
        Wait::POLL_INTERVAL.set(&mut packet, 10);
        Ok(self.0.raw_packet(Wait::OPCODE, 0, &packet[1..])?)
    }

    fn words(self) -> Vec<u32> {
        self.0.into_words()
    }
}

fn open() -> Outcome<Device> {
    let device = Device::open()?;
    let id = device.identity();
    let (start, end) = device.va_range()?;
    println!(
        "device: {} {:04x} rev {:x}, family {}, GC {}.{}.{} (shader target {:?}), amdgpu {}, {}, libdrm VA 0x{start:x}..0x{end:x}",
        id.render_node,
        id.device_id,
        id.revision,
        id.family,
        id.gc_ip.0,
        id.gc_ip.1,
        id.gc_ip.2,
        runtime::gpu::target::host_target(id),
        id.driver_string(),
        device.profile()
    );
    Ok(device)
}

/// GPU writes and a GPU copy into host pages through the CPU's addresses: a memfd view (read back
/// through a second view of the same pages too) and private anonymous pages.
#[test]
#[ignore = "needs an amdgpu device"]
fn host_pages_have_the_same_address_on_the_gpu() -> Outcome<()> {
    let mut device = open()?;
    let file = Memfd::new(BYTES)?;
    let direct = Pages::shared(&file, DIRECT, BYTES)?;
    let alias = Pages::shared(&file, DIRECT_ALIAS, BYTES)?;
    let flexible = Pages::anonymous(FLEXIBLE, BYTES)?;
    let wanted = [0xA5A5_0001, 0xA5A5_0002, 0x1234_5678, 0xA5A5_00FF];
    let mut agree = true;
    for (name, pages, second) in [("memfd", &direct, Some(&alias)), ("anonymous", &flexible, None)] {
        pages.set(0x200, 0x1234_5678);
        for offset in [0x100, 0x104, 0x300, BYTES - 4] {
            pages.set(offset, 0);
        }
        let buffer = device.import_host(pages.at, BYTES, false)?;
        let mut commands = Commands::new();
        commands.write(pages.address(0x100), &[0xA5A5_0001, 0xA5A5_0002])?;
        commands.copy(pages.address(0x200), pages.address(0x300))?;
        commands.write(pages.address(BYTES - 4), &[0xA5A5_00FF])?;
        let start = Instant::now();
        device.run(&commands.words(), &[&buffer])?;
        let took = start.elapsed();
        let read = |view: &Pages| [view.get(0x100), view.get(0x104), view.get(0x300), view.get(BYTES - 4)];
        let seen = read(pages);
        let through_alias = second.map(read);
        agree &= seen == wanted && through_alias.is_none_or(|words| words == wanted);
        println!(
            "{name}: GPU address 0x{:x} (CPU 0x{:x}), submission {:.3} ms, read back {seen:08x?}{}",
            buffer.address(),
            pages.at as usize,
            took.as_secs_f64() * 1e3,
            through_alias.map(|words| format!(", through the alias {words:08x?}")).unwrap_or_default()
        );
        drop(buffer);
    }
    println!(
        "conclusion: {}",
        if agree {
            "the GPU reads and writes host pages at the CPU's own addresses, memfd views and anonymous pages alike"
        } else {
            "host pages at the CPU's address do NOT round-trip"
        }
    );
    assert!(agree);
    Ok(())
}

/// A graphics IB waits for a label the CPU writes later: after 200 ms, and after 3 s, longer than
/// Windows lets a graphics submission run (its 2 s limit, B118). amdgpu resets a job only after
/// `lockup_timeout`, 10 s by default. The label page is mapped past GL2.
#[test]
#[ignore = "needs an amdgpu device"]
fn a_graphics_wait_on_a_host_label_ends_when_the_cpu_writes_it() -> Outcome<()> {
    let mut device = open()?;
    let labels = Pages::anonymous(LABELS, 64 << 10)?;
    let buffer = device.import_host(labels.at, 64 << 10, true)?;
    let mut all = true;
    for (round, delay) in [Duration::from_millis(200), Duration::from_secs(3)].into_iter().enumerate() {
        let (label, after) = (round * 0x40, round * 0x40 + 4);
        labels.set(label, 0);
        labels.set(after, 0);
        let mut commands = Commands::new();
        commands.wait_equal(labels.address(label), 1)?;
        commands.write(labels.address(after), &[0xD0E])?;
        let words = commands.words();
        let address = labels.at as usize + label;
        let start = Instant::now();
        let writer = std::thread::spawn(move || {
            std::thread::sleep(delay);
            unsafe { (address as *mut u32).write_volatile(1) };
        });
        let result = device.run(&words, &[&buffer]);
        let took = start.elapsed();
        writer.join().map_err(|_| "the label writer panicked")?;
        result?;
        all &= labels.get(after) == 0xD0E && took >= delay;
        println!(
            "the CPU writes the label after {delay:?}: the submission ended after {:.1} ms, the packet after the wait wrote {:#x}",
            took.as_secs_f64() * 1e3,
            labels.get(after)
        );
    }
    drop(buffer);
    println!(
        "conclusion: {}",
        if all {
            "a graphics IB waits for a host label as long as the CPU takes, past Windows' 2 s limit"
        } else {
            "the wait did not end when the CPU wrote the label"
        }
    );
    assert!(all);
    Ok(())
}

/// What listing host buffers in every submission costs: the kernel revalidates each userptr
/// object it is given. A one-packet IB, 50 times, alone and with 16 host buffers of 64 MiB.
#[test]
#[ignore = "needs an amdgpu device"]
fn listing_host_buffers_in_every_submission_costs() -> Outcome<()> {
    const COUNT: usize = 16;
    const ROUNDS: u32 = 50;
    let mut device = open()?;
    let file = Memfd::new(COUNT * BYTES)?;
    let pages = Pages::shared(&file, VIEWS, COUNT * BYTES)?;
    let target = device.allocate(64 << 10)?;
    let imports = (0..COUNT)
        .map(|index| device.import_host(unsafe { pages.at.add(index * BYTES) }, BYTES, false))
        .collect::<Result<Vec<Buffer>, _>>()?;
    let mut commands = Commands::new();
    commands.write(target.address(), &[1])?;
    let words = commands.words();
    let mut time = |list: &[&Buffer]| -> Outcome<f64> {
        device.run(&words, list)?;
        let start = Instant::now();
        for _ in 0..ROUNDS {
            device.run(&words, list)?;
        }
        Ok(start.elapsed().as_secs_f64() * 1e6 / f64::from(ROUNDS))
    };
    let alone = time(&[&target])?;
    let listed: Vec<&Buffer> = std::iter::once(&target).chain(&imports).collect();
    let with_hosts = time(&listed)?;
    println!(
        "a submission (IB allocation, list, submit, wait): {alone:.1} us alone, {with_hosts:.1} us with {COUNT} host buffers of {} MiB",
        BYTES >> 20
    );
    println!(
        "conclusion: listing {COUNT} host buffers adds {:.1} us to a submission, {:.2} us each",
        with_hosts - alone,
        (with_hosts - alone) / COUNT as f64
    );
    Ok(())
}

fn peek(address: u64) -> u32 {
    unsafe { (address as *const u32).read_volatile() }
}

fn poke(address: u64, value: u32) {
    unsafe { (address as *mut u32).write_volatile(value) };
}

/// Guest memory the GPU owns, at one address for both ([`Device::allocate_guest`]): the GPU
/// writes and copies through the guest address and through a second view, the CPU reads both
/// views, and the submission lists nothing. Then what a submission costs while 16 such buffers
/// (1 GiB) exist, none of them listed.
#[test]
#[ignore = "needs an amdgpu device"]
fn gpu_owned_guest_memory_needs_no_buffer_list() -> Outcome<()> {
    const COUNT: usize = 16;
    const ROUNDS: u32 = 50;
    let mut device = open()?;
    let start = Instant::now();
    let buffer = device.allocate_guest(OWNED as *mut u8, BYTES, false)?;
    let created = start.elapsed();
    let alias = buffer.alias(OWNED_ALIAS as *mut u8)?;
    let (base, view, last) = (OWNED as u64, alias.address(), BYTES as u64 - 4);
    poke(base + 0x200, 0x1234_5678);
    for offset in [0x100, 0x104, 0x300, 0x400, last] {
        poke(base + offset, 0);
    }
    let mut commands = Commands::new();
    commands.write(base + 0x100, &[0xA5A5_0001, 0xA5A5_0002])?;
    commands.copy(base + 0x200, base + 0x300)?;
    commands.write(view + 0x400, &[0xA5A5_0A11])?;
    commands.write(base + last, &[0xA5A5_00FF])?;
    let submitted = Instant::now();
    device.run(&commands.words(), &[])?;
    let took = submitted.elapsed();
    let read = |at: u64| [peek(at + 0x100), peek(at + 0x104), peek(at + 0x300), peek(at + 0x400), peek(at + last)];
    let wanted = [0xA5A5_0001, 0xA5A5_0002, 0x1234_5678, 0xA5A5_0A11, 0xA5A5_00FF];
    let (seen, through_alias) = (read(base), read(view));
    let agree = seen == wanted && through_alias == wanted;
    println!(
        "guest buffer of {} MiB at 0x{base:x} created in {:.3} ms; a submission listing nothing {:.3} ms; read back {seen:08x?}, through the alias at 0x{view:x} {through_alias:08x?}",
        BYTES >> 20,
        created.as_secs_f64() * 1e3,
        took.as_secs_f64() * 1e3
    );
    drop(alias);
    drop(buffer);

    let target = device.allocate(64 << 10)?;
    let mut commands = Commands::new();
    commands.write(target.address(), &[1])?;
    let words = commands.words();
    let time = |device: &mut Device| -> Outcome<f64> {
        device.run(&words, &[&target])?;
        let start = Instant::now();
        for _ in 0..ROUNDS {
            device.run(&words, &[&target])?;
        }
        Ok(start.elapsed().as_secs_f64() * 1e6 / f64::from(ROUNDS))
    };
    let before = time(&mut device)?;
    let start = Instant::now();
    let many = (0..COUNT)
        .map(|index| device.allocate_guest((OWNED_MANY + index * BYTES) as *mut u8, BYTES, false))
        .collect::<Result<Vec<Buffer>, _>>()?;
    let created = start.elapsed();
    let after = time(&mut device)?;
    println!(
        "a submission (IB allocation, list, submit, wait): {before:.1} us before, {after:.1} us while {COUNT} guest buffers of {} MiB exist (made in {:.1} ms, none listed)",
        BYTES >> 20,
        created.as_secs_f64() * 1e3
    );
    drop(many);
    println!(
        "conclusion: {}",
        if agree {
            "guest memory the GPU owns works at the guest's addresses through every view without a buffer list"
        } else {
            "guest memory the GPU owns does NOT round-trip"
        }
    );
    assert!(agree);
    Ok(())
}

/// Memfd pages as one GPU buffer through udmabuf ([`Device::import_memfd`]): the CPU maps the
/// memfd at the guest address and a view of its second half at another address, as AnyPS5 maps
/// direct memory from any offset; the GPU maps the same two ranges at the same two addresses
/// ([`Buffer::map_range`]); the submission lists the one buffer. Then what listing it costs, with
/// 64 MiB and with 1 GiB imported (udmabuf's `size_limit_mb` must allow it).
#[test]
#[ignore = "needs an amdgpu device and access to /dev/udmabuf"]
fn memfd_pages_imported_once_map_at_every_view() -> Outcome<()> {
    const ROUNDS: u32 = 200;
    const BIG: usize = 1 << 30;
    let mut device = open()?;
    let file = Memfd::new(BYTES)?;
    file.seal_shrink()?;
    let half = BYTES / 2;
    let whole = Pages::shared(&file, IMPORTED, BYTES)?;
    let second = Pages::shared_from(&file, half, IMPORTED_ALIAS, half)?;
    let start = Instant::now();
    let buffer = device.import_memfd(file.0, 0, BYTES)?;
    let imported = start.elapsed();
    let gpu_whole = buffer.map_range(0, BYTES, IMPORTED as u64, false)?;
    let gpu_second = buffer.map_range(half as u64, half, IMPORTED_ALIAS as u64, false)?;
    whole.set(0x200, 0x1234_5678);
    for offset in [0x100, half + 0x100, half + 0x300, BYTES - 4] {
        whole.set(offset, 0);
    }
    let mut commands = Commands::new();
    commands.write(gpu_whole.address() + 0x100, &[0xA5A5_0001])?;
    commands.write(gpu_second.address() + 0x100, &[0xA5A5_0002])?;
    commands.copy(gpu_whole.address() + 0x200, gpu_second.address() + 0x300)?;
    commands.write(gpu_second.address() + half as u64 - 4, &[0xA5A5_00FF])?;
    let started = Instant::now();
    device.run(&commands.words(), &[&buffer])?;
    let took = started.elapsed();
    let seen = [whole.get(0x100), whole.get(half + 0x100), whole.get(half + 0x300), whole.get(BYTES - 4)];
    let through_second = [second.get(0x100), second.get(0x300), second.get(half - 4)];
    let wanted = [0xA5A5_0001, 0xA5A5_0002, 0x1234_5678, 0xA5A5_00FF];
    let agree = seen == wanted && through_second == [wanted[1], wanted[2], wanted[3]];
    println!(
        "memfd of {} MiB imported in {:.3} ms; GPU views at 0x{:x} (all of it) and 0x{:x} (its second half, as the CPU maps them); submission {:.3} ms; the CPU reads {seen:08x?}, through its second-half view {through_second:08x?}",
        BYTES >> 20,
        imported.as_secs_f64() * 1e3,
        gpu_whole.address(),
        gpu_second.address(),
        took.as_secs_f64() * 1e3
    );
    drop(gpu_second);
    drop(gpu_whole);

    let target = device.allocate(64 << 10)?;
    let mut commands = Commands::new();
    commands.write(target.address(), &[1])?;
    let words = commands.words();
    let time = |device: &mut Device, list: &[&Buffer]| -> Outcome<f64> {
        device.run(&words, list)?;
        let start = Instant::now();
        for _ in 0..ROUNDS {
            device.run(&words, list)?;
        }
        Ok(start.elapsed().as_secs_f64() * 1e6 / f64::from(ROUNDS))
    };
    let big_file = Memfd::new(BIG)?;
    big_file.seal_shrink()?;
    let start = Instant::now();
    let big = match device.import_memfd(big_file.0, 0, BIG) {
        Ok(big) => {
            println!("memfd of {} MiB imported in {:.1} ms", BIG >> 20, start.elapsed().as_secs_f64() * 1e3);
            Some(big)
        }
        Err(error) => {
            println!("memfd of {} MiB not imported: {}", BIG >> 20, error.message);
            None
        }
    };
    // The three cases take turns, five times: the fastest of each is the cost without noise.
    let (mut alone, mut with_small, mut with_big) = (f64::MAX, f64::MAX, None::<f64>);
    for _ in 0..5 {
        alone = alone.min(time(&mut device, &[&target])?);
        with_small = with_small.min(time(&mut device, &[&target, &buffer])?);
        if let Some(big) = &big {
            let cost = time(&mut device, &[&target, big])?;
            with_big = Some(with_big.map_or(cost, |best| best.min(cost)));
        }
    }
    println!(
        "a submission (IB allocation, list, submit, wait): {alone:.1} us alone, {with_small:.1} us listing the {} MiB import{}",
        BYTES >> 20,
        with_big.map(|cost| format!(", {cost:.1} us listing a {} MiB import", BIG >> 20)).unwrap_or_default()
    );
    println!(
        "conclusion: {}",
        if agree {
            "one udmabuf import of a memfd gives the GPU every view of it at the CPU's addresses, for one buffer list entry"
        } else {
            "the imported memfd does NOT round-trip through its views"
        }
    );
    assert!(agree);
    Ok(())
}
