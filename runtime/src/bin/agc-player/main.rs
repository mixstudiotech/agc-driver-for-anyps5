//! `agc-player`: runs a frame snapshot again on the machine (PLAN.html §15.4).
//!
//! ```text
//! agc-player <snapshot directory> [--list] [--dump <directory>] [--expected] [--compare]
//!            [--until <n>] [--skip <a>..<b>] [--skip-path <text>] [--only-path <text>]
//!            [--no-warm] [--passes <n>] [--satisfy] [--no-labels] [--no-run]
//!            [--each "<name>|<option>|<option>..."]...
//! ```
//!
//! The snapshot (`APS5_AGC_SNAPSHOT`, feature `capture`) holds the batches one frame of a title
//! handed the kernel and the GPU-visible memory right after. The player maps that memory at the
//! addresses it had, through the driver's own backend, and hands the kernel the same batches in
//! the same order. No title runs, and no part of the driver decides anything: what the GPU
//! executes is what it executed then, so a wrong picture comes back in a fraction of a second,
//! and taking draws and dispatches out of the frame shows which of them it comes from.
//!
//! `--zero address+bytes` (hexadecimal) clears memory before every run, so that a dump shows
//! what the frame wrote there.
//!
//! `--local` puts the snapshot's GL2-cached guest memory and driver memory in local-heap device
//! memory instead of imported system memory, `--local-mall` also with the last-level cache on:
//! the same frame then says what the place of guest memory costs (B103, B104). Reading such
//! memory back is slow, so these runs leave out dumps.
//!
//! `--crumbs n` reads the breadcrumbs of a snapshot a device failure wrote
//! (`APS5_AGC_SNAPSHOT_AT=failure` with `APS5_AGC_BREADCRUMBS=1`): the draw or dispatch each
//! engine's parser reached last, and the draws that had not ended, each with its programs, its
//! marker path and the `n` packets from it on. Such a snapshot is read with `--no-run`.
//! `--export address+bytes=file` (hexadecimal) writes memory as the snapshot holds it to a file:
//! the words of a guest program, for `agc-replay shaders`.
//!
//! `--retranslate` makes every translation the snapshot recorded (version 3) again and compares
//! its code with the snapshot's host code.
//!
//! `--list` prints the frame: the title's markers with the numbers of the draws and dispatches
//! under them, and what the frame waits for. `--programs` prints every draw's pixel and vertex
//! programs and every dispatch's program, host and guest addresses. `--until n` lets only the draws and dispatches up to
//! number n do anything, `--skip a..b` takes those out, `--skip-path text` those under a marker
//! whose path has the text and `--only-path text` all the others (`+` in the text stands for a
//! space). `--dump` writes the targets as
//! the driver's `APS5_AGC_DUMP_TARGETS` does, and the targets the colour block compresses also
//! read through their metadata (`targets-dcc`, [`pictures`]); `--compressed-only` writes only
//! those, which makes cutting a frame at many points quick. `--expected` also dumps from the
//! snapshot's own memory (what the title's run left), and `--compare` says how far each image
//! is from that.
//!
//! The title's queues wait for each other through labels in memory. The snapshot's memory has
//! them as the frame left them, so the player first writes them as they were before the frame
//! (unless `--no-labels`), and reports the waits nothing in the frame would end: a label the
//! title's CPU wrote. `--satisfy` writes those.
//!
//! `--each` runs the frame again for every experiment it names, with the options after the name
//! (separated by `|`) added to the others: what each takes out, and with `--dump`, its targets in
//! a directory of its name. Mapping the snapshot is the slow part; this does it once. Every run,
//! the measured one and each experiment's, is `--passes` runs of the frame from the snapshot's
//! memory with nothing put back in between: temporal passes (TAA, FSR, exposure) blend in what
//! the runs before them left, and the snapshot's own history is the title's.
//!
//! The frame runs once before the measured run unless `--no-warm`: a queue keeps the state the
//! title last gave it, which the snapshot does not have. The memory is put back in between.
//!
//! `agc-player <…/replay.elf> [options]`, as psdb's loader of the replay program Razor GPU
//! uploads, is Razor's replay end instead (`replay.rs`): it runs the snapshot a capture names.

/// Writes a line to stdout and appends it to `agc-player-replay.log` in the system's temporary
/// directory: psdb shows a process's output only once the process ends.
macro_rules! note {
    ($($arg:tt)*) => {{
        let line = format!($($arg)*);
        println!("{line}");
        if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(std::env::temp_dir().join("agc-player-replay.log")) {
            let _ = std::io::Write::write_all(&mut file, format!("{line}\n").as_bytes());
        }
    }};
}

mod breakpoints;
mod frame;
mod gpusdp;
mod memory;
mod pictures;
mod replay;

use agcdrv::backend::wddm::{Device, QueueKind};
use agcdrv::gpu::agc::device::HostDevice;
use agcdrv::gpu::agc::snapshot::file::{Index, QueueId, RegionKind};
use agcdrv::gpu::agc::surface::Rendered;
use agcdrv::gpu::agc::target_dump::{dump_images, GuestBytes};
use agcdrv::{Error, ErrorKind, Result};
use frame::{Frame, Kind};
use memory::Memory;
use shader::descriptors::HostDescriptors;
use shader::image_reports::{
    converted_offset, fold, hash as image_hash, known_offset, write_known_offset, CHECK, CONVERTED_EMPTY, CONVERTED_ENTRY_BYTES, CONVERTED_GUEST_OFFSET, REPORTS_OFFSET, REPORT_BYTES,
    REPORT_CHECK_OFFSET, REPORT_SLOTS, WRITE_REPORTS_OFFSET,
};
use shader::lowering::{REPORT_READY, REPORT_STATE_OFFSET};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Default)]
struct Options {
    directory: PathBuf,
    list: bool,
    dump: Option<PathBuf>,
    /// `--dump` writes only the compressed targets' pictures.
    compressed_only: bool,
    expected: bool,
    compare: bool,
    until: Option<usize>,
    skip: Vec<(usize, usize)>,
    skip_path: Vec<String>,
    only_path: Vec<String>,
    warm: bool,
    passes: usize,
    satisfy: bool,
    labels: bool,
    programs: bool,
    /// Make every recorded translation again and compare its code with the snapshot's.
    retranslate: bool,
    /// After the measured run, the GPU clock each of the frame's timestamp writes left.
    stamps: bool,
    /// The frame's barriers and cache actions, counted by queue and kind.
    barriers: bool,
    /// Guest and driver memory in the local heap, the last-level cache on when it says so.
    local: Option<bool>,
    /// Print the snapshot's driver allocations.
    regions: bool,
    /// The image report table, and whether its pending read and write reports go into its
    /// known parts before every run.
    know: Option<(u64, bool, bool)>,
    /// `--know-written`: the image report table and hashes that go into its known-writer part.
    know_written: Option<(u64, Vec<u32>)>,
    /// The image report table whose pending reports to print.
    reports: Option<u64>,
    /// Ranges to count the dwords that are not zero of: address and bytes.
    inspect: Vec<(u64, u64)>,
    /// Memory to zero before every run: address and bytes.
    zero: Vec<(u64, u64)>,
    /// Descriptors to print: a draw or dispatch, the user-data register of a 64-bit pointer,
    /// and offsets: every one but the last names a pointer to follow.
    deref: Vec<(usize, usize, Vec<u64>)>,
    /// Images to write in row order, as the snapshot holds them: their guest bases.
    save: Vec<u64>,
    /// What the breadcrumbs say, and how many packets to print behind each command they name.
    crumbs: Option<usize>,
    /// Memory to write to files as the snapshot holds it: address, bytes and the file.
    export: Vec<(u64, u64, PathBuf)>,
    run: bool,
    /// Experiments: a name and the options it adds.
    each: Vec<(String, Vec<String>)>,
}

impl Options {
    fn parse() -> std::result::Result<Self, String> {
        let mut options = Self { warm: true, passes: 1, run: true, labels: true, ..Self::default() };
        options.read(std::env::args().skip(1), true)?;
        if options.directory.as_os_str().is_empty() {
            return Err("usage: agc-player <snapshot directory> [options]".into());
        }
        Ok(options)
    }

    /// `self` with the options of experiment `extra` added.
    fn with(&self, extra: &[String]) -> std::result::Result<Self, String> {
        let mut options = Self { directory: self.directory.clone(), until: self.until, skip: self.skip.clone(), skip_path: self.skip_path.clone(), only_path: self.only_path.clone(), zero: self.zero.clone(), ..Self::default() };
        options.read(extra.iter().cloned(), false)?;
        Ok(options)
    }

    fn read(&mut self, arguments: impl Iterator<Item = String>, top: bool) -> std::result::Result<(), String> {
        let options = self;
        let mut arguments = arguments;
        let mut directory = None;
        while let Some(argument) = arguments.next() {
            let mut value = |name: &str| arguments.next().ok_or_else(|| format!("{name} needs a value"));
            match argument.as_str() {
                "--list" => options.list = true,
                "--dump" => options.dump = Some(PathBuf::from(value("--dump")?)),
                "--compressed-only" => options.compressed_only = true,
                "--expected" => options.expected = true,
                "--compare" => options.compare = true,
                "--until" => options.until = Some(value("--until")?.parse().map_err(|_| "--until takes a number")?),
                "--skip" => {
                    let range = value("--skip")?;
                    let (first, last) = range.split_once("..").unwrap_or((&range, &range));
                    options.skip.push((first.parse().map_err(|_| "--skip takes a..b")?, last.parse().map_err(|_| "--skip takes a..b")?));
                }
                // `+` stands for a space: the runner on the test machine passes arguments unquoted.
                "--skip-path" => options.skip_path.push(value("--skip-path")?.replace('+', " ")),
                "--only-path" => options.only_path.push(value("--only-path")?.replace('+', " ")),
                "--no-warm" => options.warm = false,
                "--passes" => options.passes = value("--passes")?.parse().map_err(|_| "--passes takes a number")?,
                "--satisfy" => options.satisfy = true,
                "--no-labels" => options.labels = false,
                "--programs" => options.programs = true,
                "--retranslate" => options.retranslate = true,
                "--stamps" if top => options.stamps = true,
                "--barriers" if top => options.barriers = true,
                "--local" if top => options.local = Some(false),
                "--regions" if top => options.regions = true,
                "--know-written" if top => {
                    let spec = value("--know-written")?;
                    let (table, hashes) = spec.split_once(':').ok_or("--know-written takes table:hash,hash")?;
                    let hex = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).map_err(|_| "--know-written takes hexadecimal numbers");
                    let hashes = hashes.split(',').map(|hash| hex(hash).map(|hash| hash as u32)).collect::<std::result::Result<Vec<_>, _>>()?;
                    options.know_written = Some((hex(table)?, hashes));
                }
                "--reports" if top => options.reports = Some(u64::from_str_radix(value("--reports")?.trim_start_matches("0x"), 16).map_err(|_| "--reports takes a hexadecimal table address")?),
                "--know" if top => {
                    let spec = value("--know")?;
                    let (table, parts) = spec.split_once(':').ok_or("--know takes table:r, table:w or table:rw")?;
                    let table = u64::from_str_radix(table.trim_start_matches("0x"), 16).map_err(|_| "--know takes a hexadecimal table address")?;
                    options.know = Some((table, parts.contains('r'), parts.contains('w')));
                }
                "--inspect" if top => {
                    let range = value("--inspect")?;
                    let (address, bytes) = range.split_once('+').ok_or("--inspect takes address+bytes")?;
                    let hex = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).map_err(|_| "--inspect takes hexadecimal address+bytes");
                    options.inspect.push((hex(address)?, hex(bytes)?));
                }
                "--local-mall" if top => options.local = Some(true),
                "--save" => options.save.push(u64::from_str_radix(value("--save")?.trim_start_matches("0x"), 16).map_err(|_| "--save takes a hexadecimal image base")?),
                "--deref" => {
                    let spec = value("--deref")?;
                    let mut parts = spec.split(':');
                    let mut next = |what: &str| parts.next().ok_or_else(|| format!("--deref takes work:sgpr:offsets, no {what}"));
                    let work = next("work")?.parse().map_err(|_| "--deref: the work is a number")?;
                    let sgpr = next("sgpr")?.parse().map_err(|_| "--deref: the register is a number")?;
                    let offsets = next("offsets")?.split(',').map(|offset| offset.parse::<u64>().map_err(|_| "--deref: offsets are decimal numbers")).collect::<std::result::Result<Vec<_>, _>>()?;
                    options.deref.push((work, sgpr, offsets));
                }
                "--zero" => {
                    let range = value("--zero")?;
                    let (address, bytes) = range.split_once('+').ok_or("--zero takes address+bytes")?;
                    let hex = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).map_err(|_| "--zero takes hexadecimal address+bytes");
                    options.zero.push((hex(address)?, hex(bytes)?));
                }
                "--crumbs" if top => options.crumbs = Some(value("--crumbs")?.parse().map_err(|_| "--crumbs takes a number of packets")?),
                "--export" if top => {
                    let spec = value("--export")?;
                    let (range, path) = spec.split_once('=').ok_or("--export takes address+bytes=file")?;
                    let (address, bytes) = range.split_once('+').ok_or("--export takes address+bytes=file")?;
                    let hex = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).map_err(|_| "--export takes hexadecimal address+bytes");
                    options.export.push((hex(address)?, hex(bytes)?, PathBuf::from(path)));
                }
                "--no-run" => options.run = false,
                "--each" if top => {
                    let spec = value("--each")?;
                    let mut parts = spec.split('|').map(str::to_string);
                    let name = parts.next().filter(|name| !name.is_empty()).ok_or("--each needs a name")?;
                    options.each.push((name, parts.collect()));
                }
                other if top && directory.is_none() && !other.starts_with("--") => directory = Some(PathBuf::from(other)),
                other => return Err(format!("unknown argument {other}")),
            }
        }
        if let Some(directory) = directory {
            options.directory = directory;
        }
        Ok(())
    }
}

/// What a run changes in the command memory: packets whose headers become NOPs.
struct Patches(Vec<(u64, u32)>);

impl Patches {
    /// The draws and dispatches `options` takes out of `frame`.
    fn of(options: &Options, frame: &Frame, paths: &[(usize, String)]) -> Self {
        let path_of: HashMap<usize, &str> = paths.iter().map(|(work, path)| (*work, path.as_str())).collect();
        let out = |work: usize| {
            let path = path_of.get(&work).copied().unwrap_or("");
            options.until.is_some_and(|until| work > until)
                || options.skip.iter().any(|&(first, last)| (first..=last).contains(&work))
                || options.skip_path.iter().any(|text| path.contains(text.as_str()))
                || (!options.only_path.is_empty() && !options.only_path.iter().any(|text| path.contains(text.as_str())))
        };
        Self(frame.events.iter().filter_map(|event| event.work.filter(|&work| out(work)).map(|_| (event.address, frame::nop_header(event.dwords)))).collect())
    }

    /// Every draw and dispatch after number `last` taken out.
    fn after(frame: &Frame, last: usize) -> Self {
        Self(frame.events.iter().filter(|event| event.work.is_some_and(|work| work > last)).map(|event| (event.address, frame::nop_header(event.dwords))).collect())
    }

    /// Applies the patches inside `[address, address + bytes)`.
    fn apply(&self, memory: &Memory, address: u64, bytes: u64) {
        for &(at, header) in self.0.iter().filter(|&&(at, _)| at >= address && at < address + bytes) {
            memory.write_words(at, &[header]);
        }
    }
}

struct Player {
    device: Device,
    index: Index,
    memory: Memory,
    /// What the frame waits for in memory.
    waits: Vec<frame::Wait>,
    /// Times a wait was ended from here because a batch did not finish.
    unstuck: usize,
    /// `--know`: the report table, and which of its pending reports become known.
    know: Option<(u64, bool, bool)>,
    /// `--know-written`: hashes that become known writers.
    know_written: Option<(u64, Vec<u32>)>,
}

/// How long a batch may take before the player ends the waits it may be in. A graphics batch
/// that waits in its IB past the OS's two seconds resets the GPU.
const STUCK: Duration = Duration::from_millis(700);
/// How long a batch may take at all.
const LOST: Duration = Duration::from_secs(4);

impl Player {
    /// The snapshot `index` describes, in `file`, mapped at its addresses, with the queues its
    /// batches use open; with `debug`, the replay end's memory for the shader debugger too.
    fn open(index: Index, file: &mut std::fs::File, local: Option<bool>, debug: bool) -> Result<Self> {
        let mut device = Device::open()?;
        let memory = Memory::map(&mut device, &index, file, local, debug)?;
        device.open_driver_queue()?;
        for init in &index.queues {
            match init.queue {
                QueueId::Graphics | QueueId::Driver => {}
                QueueId::Compute => drop(device.open_compute_queue()?),
                QueueId::ComputeQueue(queue) => drop(device.open_guest_compute_queue(queue)?),
            }
        }
        Ok(Self { device, index, memory, waits: Vec::new(), unstuck: 0, know: None, know_written: None })
    }

    fn rinse(&mut self) -> Result<()> {
        let serial = HostDevice::queue_rinse(&mut self.device)?;
        self.device.wait_on(QueueKind::Driver, serial)
    }

    /// Empties the caches, the instruction cache too, after the CPU changed code the GPU runs.
    fn invalidate(&mut self) -> Result<()> {
        let serial = HostDevice::queue_invalidate(&mut self.device, agcdrv::gpu::packets::gcr::INVALIDATE_ALL)?;
        self.device.wait_on(QueueKind::Driver, serial)
    }

    /// Waits until `done` says the work waited for has finished. A batch that has not finished
    /// after [`STUCK`] may wait for a label nothing writes: every wait of the frame that memory
    /// does not satisfy then gets its value written, again and again, until the work ends.
    fn wait(&mut self, what: &str, done: impl Fn(&mut Device) -> bool) -> Result<()> {
        let started = Instant::now();
        let mut round = 0;
        loop {
            self.device.poll();
            if done(&mut self.device) {
                return Ok(());
            }
            let waited = started.elapsed();
            if waited > LOST {
                return Err(Error::new(ErrorKind::System, format!("{what} has not finished after {waited:?}")));
            }
            if waited > STUCK + Duration::from_millis(100) * round {
                round += 1;
                let mut written = 0;
                for wait in &self.waits {
                    let size = if wait.wide { 8 } else { 4 };
                    let mut bytes = [0u8; 8];
                    if self.memory.read(wait.address, &mut bytes[..size]) && !wait.satisfied(u64::from_le_bytes(bytes)) {
                        let value = (u64::from_le_bytes(bytes) & !wait.mask) | (wait.reference & wait.mask);
                        self.memory.write(wait.address, &value.to_le_bytes()[..size]);
                        written += 1;
                    }
                }
                self.unstuck += written;
                eprintln!("{what} has not finished after {waited:?}: {written} waits written from here");
                // The labels may lie in memory the GPU reads through its caches.
                let _ = HostDevice::queue_rinse(&mut self.device);
            }
            std::thread::sleep(Duration::from_micros(200));
        }
    }

    fn wait_for(&mut self, queue: QueueId, serial: u64) -> Result<()> {
        let kind: QueueKind = queue.into();
        self.wait(&format!("{queue:?} batch #{serial}"), |device| device.completed_on(kind) >= serial)
    }

    fn wait_idle(&mut self) -> Result<()> {
        self.wait("the frame", |device| device.is_idle())
    }

    /// Runs an empty batch on every compute queue and on the driver's. While a graphics batch
    /// waits in its IB, the scheduler on mix does not bring back a queue that has sat idle for
    /// about a second (the driver keeps its queues warm the same way, D91).
    fn warm(&mut self) -> Result<()> {
        let empty = [vec![agcdrv::gpu::agc::NOP_PAD; 8]];
        let queues: Vec<QueueId> = self.index.queues.iter().map(|init| init.queue).filter(|&queue| queue != QueueId::Graphics).chain([QueueId::Driver]).collect();
        for queue in queues {
            self.device.queue_images(queue.into(), &empty, &self.memory.targets)?;
        }
        self.device.wait_idle()
    }

    /// Hands `queue` a batch once it has room.
    fn submit(&mut self, queue: QueueId, preamble: &[u32], images: &[Vec<u32>]) -> Result<u64> {
        let kind: QueueKind = queue.into();
        let started = Instant::now();
        while !self.device.can_queue_host_on(kind) {
            if started.elapsed() > Duration::from_secs(5) {
                return Err(Error::new(ErrorKind::System, format!("{queue:?} has had no room for a batch for 5 s")));
            }
            std::thread::sleep(Duration::from_micros(200));
        }
        self.device.queue_images_after(kind, preamble, images, &self.memory.targets)
    }

    /// What each queue runs before a title's commands, then the memory as the snapshot had it.
    fn initialize(&mut self) -> Result<()> {
        for init in self.index.queues.clone() {
            self.submit(init.queue, &init.preamble, &init.images)?;
        }
        self.device.wait_idle()?;
        self.rinse()?;
        self.memory.restore();
        Ok(())
    }

    /// The memory as a run starts from it: the snapshot's, the labels as they were before the
    /// frame (so that a queue waits for another as it did), the display slots free (no VideoOut
    /// takes the flip and frees them), and the packets `patches` takes out.
    /// Puts the T# as the host reads it into a free entry of its bucket of the report table's
    /// converted part, as the runtime does for an image it knows (D130). A snapshot of a build
    /// without that part has no memory there.
    fn know_converted(&self, table: u64, tsharp: &[u32; 8], host: HostDescriptors) {
        let bucket = table + u64::from(converted_offset(image_hash(tsharp)));
        for way in 0..2 {
            let at = bucket + way * u64::from(CONVERTED_ENTRY_BYTES);
            let Some(guest) = self.memory.words(at + u64::from(CONVERTED_GUEST_OFFSET), 8) else { return };
            if guest == tsharp {
                return;
            }
            if guest[..2] == CONVERTED_EMPTY {
                self.memory.write_words(at, &host.tsharp_with(*tsharp, host == shader::descriptors::HostDescriptors::Gfx11));
                self.memory.write_words(at + u64::from(CONVERTED_GUEST_OFFSET), tsharp);
                return;
            }
        }
    }

    fn prepare(&self, patches: &Patches, labels: bool, zero: &[(u64, u64)]) {
        self.memory.restore();
        for &(address, bytes) in zero {
            self.memory.write(address, &vec![0u8; bytes as usize]);
        }
        if labels {
            for &(address, value) in &self.index.labels {
                self.memory.write(address, &value.to_le_bytes());
            }
        }
        if let (Some(slots), Some(bytes)) = (self.index.name("display_slots"), self.index.name("display_bytes")) {
            self.memory.write(slots, &vec![0u8; bytes as usize]);
        }
        patches.apply(&self.memory, 0, u64::MAX);
        if let Some((table, read, written)) = self.know {
            let mut known = [0usize; 2];
            let host = HostDescriptors::for_target(agcdrv::gpu::target::host_target(self.device.identity()));
            for (part, (wanted, reports, known_of)) in [(read, REPORTS_OFFSET, known_offset as fn(u32) -> u32), (written, WRITE_REPORTS_OFFSET, write_known_offset as fn(u32) -> u32)].into_iter().enumerate() {
                if !wanted {
                    continue;
                }
                for slot in 0..REPORT_SLOTS {
                    let at = table + u64::from(reports + slot * REPORT_BYTES);
                    let Some(words) = self.memory.words(at, (REPORT_STATE_OFFSET / 4 + 1) as usize) else { continue };
                    let tsharp: [u32; 8] = words[..8].try_into().expect("eight dwords");
                    if words[(REPORT_STATE_OFFSET / 4) as usize] != REPORT_READY || fold(&tsharp) ^ CHECK != words[(REPORT_CHECK_OFFSET / 4) as usize] {
                        continue;
                    }
                    let hash = image_hash(&tsharp);
                    if let (0, Some(host)) = (part, host) {
                        self.know_converted(table, &tsharp, host);
                    }
                    let bucket = table + u64::from(known_of(hash));
                    let Some(entries) = self.memory.words(bucket, 2) else { continue };
                    if hash == 0 || entries.contains(&hash) {
                        continue;
                    }
                    if let Some(place) = entries.iter().position(|&entry| entry == 0) {
                        self.memory.write_words(bucket + 4 * place as u64, &[hash]);
                        known[part] += 1;
                    }
                }
            }
            eprintln!("known before the run: {} read and {} written images put in from the pending reports", known[0], known[1]);
        }
        if let Some((table, hashes)) = &self.know_written {
            let mut put = 0;
            for &hash in hashes {
                let bucket = table + u64::from(write_known_offset(hash));
                let Some(entries) = self.memory.words(bucket, 2) else { continue };
                if hash == 0 || entries.contains(&hash) {
                    continue;
                }
                if let Some(place) = entries.iter().position(|&entry| entry == 0) {
                    self.memory.write_words(bucket + 4 * place as u64, &[hash]);
                    put += 1;
                }
            }
            eprintln!("known writers before the run: {put} of {} hashes put in", hashes.len());
        }
    }

    /// Runs the frame: its batches in order, each after the batches the title's run had seen
    /// finish before it, over the command memory it had then. Returns how many command buffers
    /// were not what the snapshot's memory holds.
    fn play(&mut self, patches: &Patches) -> Result<usize> {
        let mut played: HashMap<QueueId, Vec<(u64, u64)>> = HashMap::new();
        let mut rewritten = 0;
        for at in 0..self.index.batches.len() {
            let batch = self.index.batches[at].clone();
            for &(queue, completed) in &batch.completed {
                let earlier = played.get(&queue).and_then(|list| list.iter().rev().find(|&&(original, _)| original <= completed)).copied();
                if let Some((_, serial)) = earlier {
                    self.wait_for(queue, serial)?;
                }
            }
            for (address, words) in &batch.buffers {
                if self.memory.words(*address, words.len()).as_ref() != Some(words) {
                    // The patches make a buffer differ too; one the title wrote again is put back.
                    let mut patched = words.clone();
                    for &(patch, header) in patches.0.iter().filter(|&&(patch, _)| patch >= *address && patch < *address + words.len() as u64 * 4) {
                        patched[((patch - *address) / 4) as usize] = header;
                    }
                    if self.memory.words(*address, words.len()).as_ref() != Some(&patched) {
                        rewritten += 1;
                        self.memory.write_words(*address, &patched);
                    }
                }
            }
            let serial = self.submit(batch.queue, &batch.preamble, &batch.images)?;
            played.entry(batch.queue).or_default().push((batch.serial, serial));
        }
        self.wait_idle()?;
        self.rinse()?;
        Ok(rewritten)
    }

    fn images(&self, written: bool) -> Vec<(u64, Rendered)> {
        self.index.images.iter().filter(|image| image.written == written).map(|image| (image.base, Rendered::from_words(image.words))).collect()
    }

    /// How far each image is from what the snapshot holds.
    fn compare(&self) {
        let (now, then) = (self.memory.view(false), self.memory.view(true));
        let mut chunk = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
        let (mut same, mut different, mut unmapped) = (0, 0, 0);
        let mut lines = Vec::new();
        for image in &self.index.images {
            let rendered = Rendered::from_words(image.words);
            let (mut differing, mut first, mut at) = (0u64, None, 0u64);
            let mut mapped = true;
            while at < rendered.bytes {
                let count = ((rendered.bytes - at) as usize).min(chunk.0.len());
                if !now.read(image.base + at, &mut chunk.0[..count]) || !then.read(image.base + at, &mut chunk.1[..count]) {
                    mapped = false;
                    break;
                }
                if chunk.0[..count] != chunk.1[..count] {
                    for (offset, (a, b)) in chunk.0[..count].iter().zip(&chunk.1[..count]).enumerate() {
                        if a != b {
                            differing += 1;
                            first.get_or_insert(at + offset as u64);
                        }
                    }
                }
                at += count as u64;
            }
            if !mapped {
                unmapped += 1;
                continue;
            }
            if differing == 0 {
                same += 1;
                continue;
            }
            different += 1;
            let host = rendered.host;
            lines.push((
                differing as f64 / rendered.bytes as f64,
                format!(
                    "  {}0x{:x} {}x{}x{} of {} bytes, mode {}: {:.3} % of {} bytes differ, the first at +0x{:x}",
                    if image.written { "written " } else { "target " },
                    image.base,
                    host.width,
                    host.height,
                    host.depth.max(host.layers).max(1),
                    host.bytes_per_element,
                    host.swizzle_mode,
                    differing as f64 * 100.0 / rendered.bytes as f64,
                    rendered.bytes,
                    first.unwrap_or(0)
                ),
            ));
        }
        lines.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("compare: {same} images as the snapshot has them, {different} different, {unmapped} not mapped");
        lines.iter().for_each(|(_, line)| println!("{line}"));
    }
}

/// The marker path of every draw and dispatch, with a marker stack for each queue.
fn paths(index: &Index, frame: &Frame) -> Vec<(usize, String)> {
    let mut stacks: HashMap<QueueId, Vec<&str>> = HashMap::new();
    let mut paths = Vec::new();
    for event in &frame.events {
        let stack = stacks.entry(index.batches[event.batch].queue).or_default();
        match &event.kind {
            Kind::Push(name) => stack.push(name),
            Kind::Pop => {
                stack.pop();
            }
            Kind::Draw | Kind::Dispatch => paths.push((event.work.expect("draws and dispatches are numbered"), stack.join(" "))),
            _ => {}
        }
    }
    paths
}

/// The frame's timestamp writes in order, each with its queue and marker path.
fn stamp_paths(index: &Index, frame: &Frame) -> Vec<(u64, QueueId, usize, String)> {
    let mut stacks: HashMap<QueueId, Vec<&str>> = HashMap::new();
    let mut stamps = Vec::new();
    for event in &frame.events {
        let queue = index.batches[event.batch].queue;
        let stack = stacks.entry(queue).or_default();
        match &event.kind {
            Kind::Push(name) => stack.push(name),
            Kind::Pop => {
                stack.pop();
            }
            Kind::Stamp(address) => stamps.push((*address, queue, event.batch, stack.join(" "))),
            _ => {}
        }
    }
    stamps
}

/// The GPU clock each timestamp write of the frame left, in order, with the time since the
/// one before it on the same queue (100 MHz: ten nanoseconds a tick).
fn print_stamps(index: &Index, frame: &Frame, memory: &Memory) {
    let stamps = stamp_paths(index, frame);
    println!("timestamps: {} writes of the GPU clock in the frame", stamps.len());
    let mut last: HashMap<QueueId, u64> = HashMap::new();
    for (address, queue, batch, path) in stamps {
        let mut bytes = [0u8; 8];
        memory.read(address, &mut bytes);
        let value = u64::from_le_bytes(bytes);
        let since = last.insert(queue, value).filter(|&before| before != 0 && value >= before).map_or("-".to_string(), |before| format!("{:.1}", (value - before) as f64 / 100.0));
        println!("stamp batch {batch:>2} {queue:?} 0x{address:x} {value:>16} +{since:>9} us  {path}");
    }
}

/// The frame's barriers and cache actions by queue and kind, and the paths with the most.
fn print_barriers(index: &Index, frame: &Frame) {
    let mut kinds: std::collections::BTreeMap<(String, String), usize> = std::collections::BTreeMap::new();
    let mut work: HashMap<QueueId, usize> = HashMap::new();
    for event in &frame.events {
        let queue = index.batches[event.batch].queue;
        match &event.kind {
            Kind::Barrier(name) => *kinds.entry((format!("{queue:?}"), name.clone())).or_default() += 1,
            Kind::Draw | Kind::Dispatch => *work.entry(queue).or_default() += 1,
            _ => {}
        }
    }
    let mut queues: Vec<_> = work.iter().collect();
    queues.sort_by_key(|(queue, _)| format!("{queue:?}"));
    for (queue, count) in queues {
        println!("barriers: {queue:?} has {count} draws and dispatches");
    }
    for ((queue, name), count) in &kinds {
        println!("barriers: {count:>5} {queue:<16} {name}");
    }
}

/// The frame as its markers divide it: each run of draws and dispatches under one path.
fn list(index: &Index, frame: &Frame, paths: &[(usize, String)]) {
    println!("frame: {} batches, {} command buffers of {} dwords, {} draws and dispatches", index.batches.len(), frame.buffers, frame.dwords, frame.work);
    for (at, batch) in index.batches.iter().enumerate() {
        println!("batch {at}: {:?} #{} with {} stubs{}", batch.queue, batch.serial, batch.stubs.len(), if batch.flip { ", flips" } else { "" });
    }
    let batch_of: HashMap<usize, usize> = frame.events.iter().filter_map(|event| event.work.map(|work| (work, event.batch))).collect();
    println!("{} programs were translated when the snapshot was taken", index.programs.len());
    let kind_of: HashMap<usize, bool> = frame.events.iter().filter_map(|event| event.work.map(|work| (work, matches!(event.kind, Kind::Draw)))).collect();
    let mut run: Option<(usize, usize, &str, usize, usize, usize)> = None;
    let flush = |run: &Option<(usize, usize, &str, usize, usize, usize)>| {
        if let Some((first, last, path, batch, draws, dispatches)) = run {
            println!("  {first:>5}..{last:<5} batch {batch:>3}  {draws:>4} draws {dispatches:>4} dispatches  {path}");
        }
    };
    for (work, path) in paths {
        let batch = batch_of[work];
        let draw = kind_of[work];
        match &mut run {
            Some((_, last, current, in_batch, draws, dispatches)) if *current == path.as_str() && *in_batch == batch => {
                *last = *work;
                *draws += usize::from(draw);
                *dispatches += usize::from(!draw);
            }
            _ => {
                flush(&run);
                run = Some((*work, *work, path.as_str(), batch, usize::from(draw), usize::from(!draw)));
            }
        }
    }
    flush(&run);
    for event in &frame.events {
        if let Kind::Missing(dwords) = event.kind {
            println!("  batch {}: the snapshot has no command memory at 0x{:x} ({dwords} dwords)", event.batch, event.address);
        }
    }
}

/// Every draw's pixel and vertex programs and every dispatch's program, with the guest program
/// each translates.
/// Makes every translation the snapshot recorded again (version 3), with the snapshot's
/// switches, and compares its code with the host code the snapshot holds: the same words say a
/// replay can make a program again as the title's run made it (PLAN.html §15.7).
fn retranslate(index: &Index, memory: &Memory) {
    let Some(targets) = index.translation_targets else {
        println!("retranslate: the snapshot has no translation records (version 2)");
        return;
    };
    for (name, value) in &index.translation_switches {
        std::env::set_var(name, value);
    }
    let started = Instant::now();
    let read = |address: u64, dwords: usize| memory.words(address, dwords);
    let (mut same, mut different, mut failed) = (0, Vec::new(), Vec::new());
    for record in &index.translations {
        match record.translate(&targets, &read, |_| {}) {
            Ok(artifact) => match memory.words(record.host_address, artifact.code.len()) {
                Some(host) if host == artifact.code => same += 1,
                host => different.push(format!("host 0x{:x} (guest 0x{:x}, {:?}): {} of {} dwords differ", record.host_address, record.request.guest_address, record.request.stage,
                    host.map_or(artifact.code.len(), |host| host.iter().zip(&artifact.code).filter(|(a, b)| a != b).count()), artifact.code.len())),
            },
            Err(error) => failed.push(format!("host 0x{:x} (guest 0x{:x}): {error}", record.host_address, record.request.guest_address)),
        }
    }
    println!("retranslate: {} records, {same} the same, {} different, {} failed, in {:?}; switches {:?}", index.translations.len(), different.len(), failed.len(), started.elapsed(), index.translation_switches);
    different.iter().chain(&failed).take(20).for_each(|line| println!("  {line}"));
}

fn programs(index: &Index, frame: &Frame, paths: &[(usize, String)], _memory: &Memory) {
    println!("CX: observed host state-image/stub/IB writes; ? means unknown. Initial preamble shadow state is not reconstructed. GPU memory effects are not replayed; LOAD values are snapshot-memory observations.");
    println!("CX register layout: {}", index.translation_targets.map_or("gfx115 assumed (snapshot has no target)".to_string(), |targets| format!("{:?}", targets.isa)));
    let guests: HashMap<u64, (u64, u8)> = index.programs.iter().map(|&(host, guest, stage)| (host, (guest, stage))).collect();
    let path_of: HashMap<usize, &str> = paths.iter().map(|(work, path)| (*work, path.as_str())).collect();
    let name = |lo: u32, address: Option<u64>| -> String {
        let Some(host) = address else { return format!("lo={lo:08x} hi=?") };
        if host == 0 { return "-".into(); }
        match guests.get(&host) {
            Some(&(guest, _)) => format!("0x{host:x}=guest 0x{guest:x}"),
            None => format!("0x{host:x}=?"),
        }
    };
    for event in &frame.events {
        let Some(work) = event.work else { continue };
        // The program registers, decoded: VGPR and SGPR blocks, scratch, user SGPRs, LDS blocks.
        let rsrc = |rsrc1: u32, rsrc2: u32| format!("vgpr {} sgpr {} scratch {} user {} lds {}", rsrc1 & 0x3f, (rsrc1 >> 6) & 0xf, rsrc2 & 1, (rsrc2 >> 1) & 0x1f, (rsrc2 >> 15) & 0x1ff);
        let s = event.state;
        let what = match event.kind {
            Kind::Draw => format!("draw ps {} vs {} | ps {} rsrc3 {:08x} rsrc4 {:08x}", name(event.programs[0], event.program_addresses[0]), name(event.programs[1], event.program_addresses[1]), rsrc(s[0], s[1]), s[2], s[3]),
            _ => {
                let size = match event.command_words.as_slice() {
                    words if words.len() >= 4 && (words[0] >> 8) & 0xff == 0x15 => format!("{}x{}x{}", words[1], words[2], words[3]),
                    [] => "?".into(),
                    _ => "indirect".into(),
                };
                format!("dispatch cs {} | {} rsrc3 {:08x} limits {:08x} threads {}x{}x{} tmpring {:08x} groups {size}", name(event.programs[0], event.program_addresses[0]), rsrc(s[0], s[1]), s[2], s[3], s[4] & 0x3ff, s[5] & 0x3ff, s[6] & 0x3ff, s[7])
            }
        };
        let recorded = event.recorded_at.map_or("?".to_string(), |at| format!("0x{at:x}"));
        println!("work {work:>4} batch {:>2} actual=0x{:x} recorded_at={recorded} {what}  {}", event.batch, event.address, path_of.get(&work).copied().unwrap_or(""));
        if let Some(context) = &event.context {
            for line in context.lines() { println!("  cx {line}"); }
            println!("  vs_ud {}", event.vertex_user_data.iter().enumerate().map(|(index, value)|
                format!("{index}:{}", value.map_or("?".to_string(), |value| format!("{value:08x}")))).collect::<Vec<_>>().join(" "));
        }
    }
}

/// What the breadcrumbs of the snapshot say (`APS5_AGC_BREADCRUMBS=1`, PLAN §15): the command
/// each engine's parser reached last, and every page of command memory whose last command the
/// parser reached is not the one the end of the pipe got to. Each command with the draw or
/// dispatch it stands before. Copied recording addresses can name several execution occurrences;
/// all candidates are printed rather than choosing a batch, followed by their actual packets.
fn crumbs(index: &Index, frame: &Frame, paths: &[(usize, String)], memory: &Memory, packets: usize) {
    use agcdrv::agc::cmd::packets::HostPackets;
    use agcdrv::agc::target::Queue as Engine;
    let Some(base) = index.names.iter().find(|(name, _)| name == "breadcrumbs").map(|&(_, address)| address).filter(|&address| address != 0) else {
        println!("crumbs: the snapshot has no breadcrumbs");
        return;
    };
    let word = |offset: u64| memory.words(base + offset, 2).map_or(0, |words| u64::from(words[0]) | u64::from(words[1]) << 32);
    let path_of: HashMap<usize, &str> = paths.iter().map(|(work, path)| (*work, path.as_str())).collect();
    let guests: HashMap<u64, u64> = index.programs.iter().map(|&(host, guest, _)| (host, guest)).collect();
    let program = |lo: u32, address: Option<u64>| match address {
        Some(host) => guests.get(&host).map_or(format!("0x{host:x}=?"), |guest| format!("0x{host:x}=guest 0x{guest:x}")),
        None => format!("lo={lo:08x} hi=?"),
    };
    let candidate = |event: &frame::Event| {
        let work = event.work.expect("found by it");
        let batch = &index.batches[event.batch];
        let what = match event.kind {
            Kind::Draw => format!("draw ps {} vs {}", program(event.programs[0], event.program_addresses[0]), program(event.programs[1], event.program_addresses[1])),
            _ => format!("dispatch cs {}", program(event.programs[0], event.program_addresses[0])),
        };
        let recorded = event.recorded_at.map_or("?".to_string(), |at| format!("0x{at:x}"));
        format!("actual=0x{:x} recorded_at={recorded}: work {work} of batch {} ({:?} #{}), {what}  {}", event.address, event.batch, batch.queue, batch.serial, path_of.get(&work).copied().unwrap_or(""))
    };
    let describe = |command: u64| {
        if command == 0 { return "nothing".to_string(); }
        let candidates = frame.command_candidates(command);
        match candidates.as_slice() {
            [] => format!("0x{command:x}, which has no exact execution/recording association in the snapshot"),
            [event] => format!("0x{command:x}: {}", candidate(event)),
            _ => format!("0x{command:x}: ambiguous, {} candidates:\n{}", candidates.len(), candidates.iter()
                .map(|event| format!("crumbs:     candidate {}", candidate(event))).collect::<Vec<_>>().join("\n")),
        }
    };
    let show = |command: u64| {
        for event in frame.command_candidates(command) {
            println!("crumbs:   execution candidate {}", candidate(event));
            let mut at = event.address;
            let kept = &index.batches[event.batch].buffers;
            let read = |address: u64, count: usize| {
                kept.iter().find_map(|(base, words)| {
                    let offset = usize::try_from(address.checked_sub(*base)?).ok()?;
                    if offset % 4 != 0 { return None; }
                    let start = offset / 4;
                    words.get(start..start.checked_add(count)?).map(|words| words.to_vec())
                })
            };
            for index in 0..packets {
                let words = if index == 0 { Some(event.command_words.clone()) } else {
                    read(at, 1).and_then(|header| agcdrv::gpu::agc::packet_dwords(header[0])).and_then(|count| read(at, count))
                };
                let Some(words) = words.filter(|words| !words.is_empty()) else {
                    println!("crumbs:     0x{at:x}: no retained bytes for this execution; snapshot end memory is not substituted");
                    break;
                };
                let count = words.len();
                let shown: Vec<String> = words.iter().take(10).map(|word| format!("{word:08x}")).collect();
                println!("crumbs:     0x{at:x} opcode 0x{:02x} {count:>3} dwords: {}{}", (words[0] >> 8) & 0xff, shown.join(" "), if count > 10 { " ..." } else { "" });
                at += count as u64 * 4;
            }
        }
    };
    for (name, engine) in [("graphics", Engine::Graphics), ("compute", Engine::Compute), ("either", Engine::Any)] {
        let command = word(HostPackets::breadcrumb_word(engine));
        println!("crumbs: the parser of the {name} commands reached {}", describe(command));
        if command != 0 {
            show(command);
        }
    }
    let mut behind = 0;
    for page in 0..HostPackets::BREADCRUMB_PAGES {
        let at = HostPackets::BREADCRUMB_PAGE_WORDS + page * 16;
        let (reached, ended) = (word(at), word(at + 8));
        if reached != ended {
            behind += 1;
            println!("crumbs: every draw has ended before {}", describe(ended));
            println!("crumbs:   and none from it on in its page, where the parser reached {}", describe(reached));
            show(ended);
        }
    }
    println!("crumbs: {behind} pages of command memory with draws that had not ended");
}

/// Writes the first level and slice of the image at `base` as the snapshot holds it, its
/// elements in row order, to `elements-<base>.bin` in `directory`: a header of width, height and
/// bytes per element (three little-endian u32), then the elements.
fn save(index: &Index, memory: &Memory, base: u64, directory: &std::path::Path) -> Result<()> {
    let Some(image) = index.images.iter().find(|image| image.base == base) else {
        println!("save 0x{base:x}: no image of the snapshot starts there");
        return Ok(());
    };
    let rendered = Rendered::from_words(image.words);
    let layout = agcdrv::amd::surface::tiling::SurfaceLayout::host(&rendered.host)?;
    let (width, height, element) = (rendered.host.width, rendered.host.height, rendered.host.bytes_per_element as usize);
    let view = memory.view(true);
    let mut out = Vec::with_capacity(12 + (width * height) as usize * element);
    for value in [width, height, element as u32] {
        out.extend(value.to_le_bytes());
    }
    let mut texel = vec![0u8; element];
    for y in 0..height {
        for x in 0..width {
            let at = layout.element_offset(x, y, 0, 0)?;
            if !agcdrv::gpu::agc::target_dump::GuestBytes::read(&view, base + at, &mut texel) {
                texel.fill(0);
            }
            out.extend(&texel);
        }
    }
    std::fs::create_dir_all(directory).map_err(failed("the save directory"))?;
    let path = directory.join(format!("elements-{base:x}.bin"));
    std::fs::write(&path, out).map_err(failed("an image's elements"))?;
    println!("save 0x{base:x}: {width}x{height} elements of {element} bytes, mode {}, to {}", rendered.host.swizzle_mode, path.display());
    Ok(())
}

/// Follows the pointer in user-data registers `sgpr` and `sgpr + 1` of draw or dispatch `work`
/// through `offsets` and prints the eight dwords at the end, as the snapshot holds them.
fn deref(frame: &Frame, memory: &Memory, work: usize, sgpr: usize, offsets: &[u64]) {
    let Some(event) = frame.events.iter().find(|event| event.work == Some(work)) else {
        println!("deref {work}: no such draw or dispatch");
        return;
    };
    let view = memory.view(true);
    let read = |address: u64, out: &mut [u8]| agcdrv::gpu::agc::target_dump::GuestBytes::read(&view, address, out);
    let mut at = u64::from(event.user_data[sgpr]) | u64::from(event.user_data[sgpr + 1]) << 32;
    let mut path = format!("s[{sgpr}:{}]=0x{at:x}", sgpr + 1);
    for (place, &offset) in offsets.iter().enumerate() {
        if place + 1 == offsets.len() {
            at += offset;
            break;
        }
        let mut bytes = [0u8; 8];
        if !read(at + offset, &mut bytes) {
            println!("deref {work}: {path} +{offset}: not mapped");
            return;
        }
        at = u64::from_le_bytes(bytes) & 0xffff_ffff_ffff;
        path += &format!(" +{offset} -> 0x{at:x}");
    }
    let mut bytes = [0u8; 32];
    if !read(at, &mut bytes) {
        println!("deref {work}: {path} +{}: not mapped", offsets.last().copied().unwrap_or(0));
        return;
    }
    let words: Vec<String> = bytes.chunks_exact(4).map(|word| format!("{:08x}", u32::from_le_bytes(word.try_into().expect("four bytes")))).collect();
    println!("deref {work}: {path} +{} = 0x{at:x}: {}", offsets.last().copied().unwrap_or(0), words.join(" "));
}

/// The pending reports of the image report table at `table`: each T# as the PS5 lays it out (base
/// 47:8 in words 0 and 1, FORMAT word 1 28:20, WIDTH word 1 31:30 and word 2 11:0, HEIGHT word 2
/// 27:14, SW_MODE word 3 24:20, TYPE word 3 31:28), its known bucket's entries, and how many bytes
/// from the base the snapshot binds without a gap.
fn pending_reports(index: &Index, memory: &Memory, table: u64) {
    let mut bound: Vec<(u64, u64)> = index.bindings.iter().map(|binding| (binding.guest, binding.guest + binding.bytes)).collect();
    bound.sort_unstable();
    let contiguous = |base: u64| -> u64 {
        let mut end = base;
        for &(start, stop) in &bound {
            if start <= end && stop > end {
                end = stop;
            } else if start > end {
                break;
            }
        }
        end - base
    };
    for (name, reports, known_of) in [("read", REPORTS_OFFSET, known_offset as fn(u32) -> u32), ("written", WRITE_REPORTS_OFFSET, write_known_offset as fn(u32) -> u32)] {
        for slot in 0..REPORT_SLOTS {
            let at = table + u64::from(reports + slot * REPORT_BYTES);
            let Some(words) = memory.words(at, (REPORT_STATE_OFFSET / 4 + 1) as usize) else { continue };
            let t: [u32; 8] = words[..8].try_into().expect("eight dwords");
            if words[(REPORT_STATE_OFFSET / 4) as usize] != REPORT_READY || fold(&t) ^ CHECK != words[(REPORT_CHECK_OFFSET / 4) as usize] {
                continue;
            }
            let base = (u64::from(t[0]) << 8) | (u64::from(t[1] & 0xff) << 40);
            let width = ((t[1] >> 30) | ((t[2] & 0xfff) << 2)) + 1;
            let height = ((t[2] >> 14) & 0x3fff) + 1;
            let format = (t[1] >> 20) & 0x1ff;
            let mode = (t[3] >> 20) & 0x1f;
            let kind = t[3] >> 28;
            let hash = image_hash(&t);
            let bucket = memory.words(table + u64::from(known_of(hash)), 2).unwrap_or_default();
            println!("report {name} slot {slot}: base 0x{base:x} {width}x{height} format {format} mode {mode} type {kind} bound 0x{:x} bucket {:08x?} hash {hash:08x}", contiguous(base), bucket);
        }
    }
}

/// What the frame waits for in memory, against the memory as a run starts from it. Returns the
/// waits nothing in the frame can satisfy.
fn waits(frame: &Frame, memory: &Memory, print: bool) -> Vec<frame::Wait> {
    let mut stuck = Vec::new();
    let mut counts = [0usize; 4];
    for (event, wait, written) in frame.waits() {
        let mut bytes = [0u8; 8];
        let mapped = memory.read(wait.address, &mut bytes[..if wait.wide { 8 } else { 4 }]);
        let value = u64::from_le_bytes(bytes);
        let satisfied = mapped && wait.satisfied(value);
        counts[usize::from(!satisfied) * 2 + usize::from(!written)] += 1;
        if !satisfied && !written {
            stuck.push(wait);
        }
        if print {
            println!(
                "  batch {:>3} 0x{:x}: {} 0x{:x} {} 0x{:x} (mask 0x{:x}), now 0x{value:x}: {}, {}",
                event.batch,
                event.address,
                if matches!(event.kind, Kind::Claim(_)) { "claim" } else { "wait" },
                wait.address,
                ["always", "<", "<=", "==", "!=", ">=", ">", "always"][wait.function as usize & 7],
                wait.reference,
                wait.mask,
                if satisfied { "satisfied" } else { "not satisfied" },
                if written { "written in the frame" } else { "not written in the frame" },
            );
        }
    }
    println!(
        "waits on memory: {} satisfied at the start and written in the frame (their order is not kept), {} satisfied and not written, {} waiting for a write of the frame, {} that nothing in the frame satisfies",
        counts[0], counts[1], counts[2], counts[3]
    );
    stuck
}

fn failed(what: &'static str) -> impl Fn(std::io::Error) -> Error {
    move |error| Error::new(ErrorKind::System, format!("{what}: {error}"))
}

fn run() -> Result<()> {
    // As psdb's loader of the replay program Razor GPU uploads: its path, then its arguments.
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if let Some(program) = arguments.first().map(std::path::Path::new) {
        if program.file_name().is_some_and(|name| name.eq_ignore_ascii_case("replay.elf")) {
            return replay::ReplayEnd::serve(program, &arguments[1..]).map_err(Error::invalid);
        }
    }
    let options = Options::parse().map_err(Error::invalid)?;
    let started = Instant::now();
    let mut file = std::fs::File::open(options.directory.join("frame.bin")).map_err(failed("frame.bin"))?;
    let index = Index::read(&mut file).map_err(failed("the snapshot's index"))?;
    let total = |kind: RegionKind| index.regions.iter().filter(|region| region.kind == kind).fold((0u64, 0u64), |(count, bytes), region| (count + 1, bytes + region.kept()));
    println!(
        "snapshot: {} batches, {:?} backings, {:?} mirror runs, {:?} driver allocations (count, bytes not zero), {} bindings, {} images",
        index.batches.len(),
        total(RegionKind::Backing),
        total(RegionKind::Mirror),
        total(RegionKind::Driver),
        index.bindings.len(),
        index.images.len()
    );
    let mut player = Player::open(index, &mut file, options.local, false)?;
    (player.know, player.know_written) = (options.know, options.know_written.clone());
    if let Some(mall) = options.local {
        println!("memory: GL2-cached guest and driver memory in the local heap, last-level cache {}", if mall { "on" } else { "off" });
    }
    let (mapped, live) = player.memory.sizes();
    println!("memory: {} MiB mapped, {} MiB put back before a run, after {:?}", mapped >> 20, live >> 20, started.elapsed());
    let frame = Frame::read(&player.index, &player.memory);
    player.waits = frame.waits().into_iter().map(|(_, wait, _)| wait).collect();
    let paths = paths(&player.index, &frame);
    let patches = Patches::of(&options, &frame, &paths);
    if options.list {
        list(&player.index, &frame, &paths);
    }
    if options.programs {
        programs(&player.index, &frame, &paths, &player.memory);
    }
    if options.retranslate {
        retranslate(&player.index, &player.memory);
    }
    if options.barriers {
        print_barriers(&player.index, &frame);
    }
    for (work, sgpr, offsets) in &options.deref {
        deref(&frame, &player.memory, *work, *sgpr, offsets);
    }
    if options.regions {
        for region in player.index.regions.iter().filter(|region| region.kind == RegionKind::Driver) {
            println!("driver region 0x{:x} +0x{:x} kind {}", region.address, region.bytes, region.policy);
        }
    }
    if let Some(table) = options.reports {
        pending_reports(&player.index, &player.memory, table);
    }
    for &(address, bytes) in &options.inspect {
        let view = player.memory.view(true);
        let mut words = vec![0u8; bytes as usize];
        if GuestBytes::read(&view, address, &mut words) {
            let nonzero = words.chunks_exact(4).filter(|word| word.iter().any(|&byte| byte != 0)).count();
            // A few words (a report slot, a known bucket, a descriptor) are printed as they are.
            let shown = if bytes <= 64 {
                let dwords: Vec<String> = words.chunks_exact(4).map(|word| format!("{:08x}", u32::from_le_bytes(word.try_into().expect("four bytes")))).collect();
                format!(": {}", dwords.join(" "))
            } else {
                String::new()
            };
            println!("inspect 0x{address:x}+0x{bytes:x}: {} dwords, {nonzero} not zero{shown}", bytes / 4);
        } else {
            println!("inspect 0x{address:x}+0x{bytes:x}: not mapped");
        }
    }
    if let Some(packets) = options.crumbs {
        crumbs(&player.index, &frame, &paths, &player.memory, packets);
    }
    for (address, bytes, path) in &options.export {
        let mut out = vec![0u8; *bytes as usize];
        if GuestBytes::read(&player.memory.view(true), *address, &mut out) {
            std::fs::write(path, out).map_err(failed("an exported range"))?;
            println!("export 0x{address:x}+0x{bytes:x}: written to {}", path.display());
        } else {
            println!("export 0x{address:x}+0x{bytes:x}: not mapped");
        }
    }
    for &base in &options.save {
        save(&player.index, &player.memory, base, options.dump.as_deref().unwrap_or(std::path::Path::new(".")))?;
    }
    if options.list {
        for image in &player.index.images {
            let rendered = Rendered::from_words(image.words);
            let host = rendered.host;
            println!(
                "image 0x{:x} {}x{}x{} layers {} mips {} of {} bytes, mode {}, {} bytes{}{}",
                image.base, host.width, host.height, host.depth.max(1), host.layers.max(1), host.mip_levels.max(1), host.bytes_per_element, host.swizzle_mode, rendered.bytes,
                if image.written { ", written by shaders" } else { "" },
                rendered.dcc.map_or(String::new(), |dcc| format!(", DCC at 0x{:x}", dcc.metadata)),
            );
        }
    }
    println!("{} of the frame's {} draws and dispatches are taken out", patches.0.len(), frame.work);
    player.prepare(&patches, options.labels, &options.zero);
    let stuck = waits(&frame, &player.memory, options.list);
    if !stuck.is_empty() {
        if !options.satisfy {
            return Err(Error::invalid(format!("{} waits would never end; --satisfy writes what they wait for", stuck.len())));
        }
        for wait in &stuck {
            let mut bytes = [0u8; 8];
            let size = if wait.wide { 8 } else { 4 };
            player.memory.read(wait.address, &mut bytes[..size]);
            let value = (u64::from_le_bytes(bytes) & !wait.mask) | (wait.reference & wait.mask);
            player.memory.write(wait.address, &value.to_le_bytes()[..size]);
        }
    }
    if !options.run {
        return Ok(());
    }
    let expected = match (&options.dump, options.expected) {
        (Some(directory), true) => Some(dump_images(&player.images(false), &player.images(true), &player.memory.view(true), directory.join("expected")).1),
        _ => None,
    };
    let step = Instant::now();
    player.initialize()?;
    println!("queues initialized in {:?}", step.elapsed());
    if options.warm {
        let step = Instant::now();
        player.prepare(&patches, options.labels, &options.zero);
        player.warm()?;
        let rewritten = player.play(&patches)?;
        println!("warm run: {:?}, {rewritten} command buffers put back as the title had them", step.elapsed());
    }
    player.prepare(&patches, options.labels, &options.zero);
    for pass in 0..options.passes.max(1) {
        player.warm()?;
        let step = Instant::now();
        let rewritten = player.play(&patches)?;
        println!("run {pass}: {:?}, {rewritten} command buffers put back as the title had them", step.elapsed());
    }
    if options.stamps {
        print_stamps(&player.index, &frame, &player.memory);
    }
    if player.unstuck != 0 {
        println!("{} waits were ended from here: the order of the queues was not the title's", player.unstuck);
    }
    let mut writers: Vec<std::thread::JoinHandle<()>> = expected.into_iter().collect();
    let mut compressed = match options.dump {
        Some(_) => Some(pictures::CompressedPictures::new(&mut player.device)?),
        None => None,
    };
    let mut report = |player: &mut Player, name: &str| {
        if options.compare {
            player.compare();
        }
        if let Some(directory) = &options.dump {
            let directory = if name.is_empty() { directory.clone() } else { directory.join(name) };
            let rendered = player.images(false);
            if !options.compressed_only {
                let (count, writer) = dump_images(&rendered, &player.images(true), &player.memory.view(false), directory.clone());
                println!("{count} images read for {}", directory.display());
                writers.push(writer);
            }
            if let Some(compressed) = &mut compressed {
                match compressed.write(&mut player.device, &player.memory.targets, &rendered, &directory.join("targets-dcc")) {
                    Ok(count) => println!("{count} compressed targets read through their metadata for {}", directory.display()),
                    Err(error) => println!("compressed targets: {}", error.message),
                }
            }
        }
    };
    report(&mut player, "");
    // What the measured run itself reported: images its programs still found unknown.
    if let Some(table) = options.reports {
        println!("after run {}:", options.passes.max(1) - 1);
        pending_reports(&player.index, &player.memory, table);
    }
    for (name, extra) in &options.each {
        let variant = options.with(extra).map_err(Error::invalid)?;
        let patches = Patches::of(&variant, &frame, &paths);
        println!("experiment {name}: {} of the frame's {} draws and dispatches are taken out", patches.0.len(), frame.work);
        player.prepare(&patches, options.labels, &variant.zero);
        let step = Instant::now();
        let unstuck = player.unstuck;
        let mut rewritten = 0;
        // As many runs as the measured one: a title's temporal passes blend in what the runs
        // before left, so a change shows once the frame has run a few times with it.
        for _ in 0..options.passes.max(1) {
            player.warm()?;
            rewritten = player.play(&patches)?;
        }
        println!("experiment {name}: {} runs in {:?}, {rewritten} command buffers put back, {} waits ended from here", options.passes.max(1), step.elapsed(), player.unstuck - unstuck);
        report(&mut player, name);
    }
    for writer in writers {
        let _ = writer.join();
    }
    player.device.wait_idle()
}

fn main() {
    if let Err(error) = run() {
        eprintln!("agc-player: {}", error.message);
        std::process::exit(1);
    }
}
