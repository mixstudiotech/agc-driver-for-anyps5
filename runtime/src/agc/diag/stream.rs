//! Capture lifetime, thread-local chunks, and the single disk writer.

use super::platform::Platform;
use super::*;
use sha2::{Digest, Sha256};
use std::cell::{RefCell, UnsafeCell};
use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::PathBuf;
use std::ptr::{self, NonNull};
use std::sync::atomic::{fence, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const UNINITIALIZED: *mut Recorder = NonNull::<Recorder>::dangling().as_ptr();
static ACTIVE: AtomicPtr<Recorder> = AtomicPtr::new(UNINITIALIZED);
static SESSION: OnceLock<Option<Recorder>> = OnceLock::new();

thread_local! {
    static PRODUCER: RefCell<Option<Producer>> = const { RefCell::new(None) };
}

pub(crate) struct Recorder {
    writer: Sender<Message>,
    /// Held only during shutdown, so a host can unload the DLL after the writer returns.
    worker: Mutex<Option<JoinHandle<()>>>,
    frames: Range<u64>,
    pub(super) crc: bool,
    // One atomic linearizes sequence assignment and flip boundaries. The low 40 bits
    // number record slots, and the high 24 give the current flip count (both start at 0).
    clock: AtomicU64,
}

#[derive(Clone, Copy)]
pub(super) struct Stamp {
    pub sequence: u64,
    frame: u64,
}

impl Stamp {
    const FRAME_STEP: u64 = 1 << 40;
    const SEQUENCE_MASK: u64 = Self::FRAME_STEP - 1;

    fn from_clock(clock: u64) -> Self {
        Self {
            sequence: clock & Self::SEQUENCE_MASK,
            frame: clock / Self::FRAME_STEP,
        }
    }

    fn record(self, thread_id: u64, event: Event) -> Record {
        Record {
            sequence: self.sequence,
            thread_id,
            frame: self.frame,
            event,
        }
    }
}

impl Recorder {
    /// After initialization a disabled hook takes one relaxed load and a predicted branch.
    #[inline(always)]
    pub fn get() -> Option<&'static Self> {
        let pointer = ACTIVE.load(Ordering::Relaxed);
        if pointer.is_null() {
            return None;
        }
        if pointer == UNINITIALIZED {
            return Self::initialize();
        }
        // Pair with publication only on the enabled path (the pointer load read the store).
        fence(Ordering::Acquire);
        // SAFETY: the live session is owned permanently by SESSION, including after shutdown.
        Some(unsafe { &*pointer })
    }

    #[cold]
    fn initialize() -> Option<&'static Self> {
        let recorder = SESSION.get_or_init(|| match Self::start() {
            Ok(recorder) => recorder,
            Err(error) => {
                let _ = writeln!(io::stderr(), "[agc capture] cannot start: {error}");
                None
            }
        });
        let pointer = recorder
            .as_ref()
            .map_or(ptr::null_mut(), |value| ptr::from_ref(value).cast_mut());
        let published =
            ACTIVE.compare_exchange(UNINITIALIZED, pointer, Ordering::Release, Ordering::Relaxed);
        if published.is_err_and(|active| active.is_null()) {
            // Shutdown raced the one-time initialization and could not see the writer.
            if let Some(recorder) = recorder {
                recorder.stop();
            }
        }
        Self::get()
    }

    fn start() -> io::Result<Option<Self>> {
        let Some(directory) = std::env::var_os("APS5_AGC_CAPTURE").filter(|path| !path.is_empty())
        else {
            return Ok(None);
        };
        let frames = match std::env::var("APS5_AGC_CAPTURE_FRAMES") {
            Ok(window) => {
                let invalid = || {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "APS5_AGC_CAPTURE_FRAMES must be a..b",
                    )
                };
                let (start, end) = window.split_once("..").ok_or_else(invalid)?;
                let (start, end) = (
                    start.parse().map_err(|_| invalid())?,
                    end.parse().map_err(|_| invalid())?,
                );
                if start > end {
                    return Err(invalid());
                }
                start..end
            }
            Err(std::env::VarError::NotPresent) => 0..u64::MAX,
            Err(error) => return Err(io::Error::new(io::ErrorKind::InvalidInput, error)),
        };
        let crc = std::env::var_os("APS5_AGC_CAPTURE_CRC").is_some_and(|value| value == "1");
        let disk = DiskWriter::open(directory.into(), frames.clone(), crc)?;
        let (writer, messages) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("agc-capture".into())
            .spawn(move || disk.run(&messages))?;
        Platform::on_exit(Self::shutdown);
        Ok(Some(Self {
            writer,
            worker: Mutex::new(Some(worker)),
            frames,
            crc,
            clock: AtomicU64::new(0),
        }))
    }

    pub(super) fn stamp(&self) -> Option<Stamp> {
        self.clock
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |clock| {
                let stamp = Stamp::from_clock(clock);
                (self.frames.contains(&stamp.frame) && stamp.sequence < Stamp::SEQUENCE_MASK)
                    .then(|| clock + 1)
            })
            .ok()
            .map(Stamp::from_clock)
    }

    pub(super) fn record(&self, stamp: Stamp, event: Event) {
        let _ = PRODUCER.try_with(|producer| {
            let mut producer = producer.borrow_mut();
            let producer = producer.get_or_insert_with(Producer::new);
            producer.append(&stamp.record(producer.thread_id, event), &self.writer);
        });
    }

    pub(super) fn shader(&self, stamp: Stamp, shader: ShaderRecord, blobs: Vec<Blob>) {
        let mut bytes = Vec::new();
        if stamp
            .record(Platform::thread_id(), Event::Shader(shader))
            .append(&mut bytes)
        {
            let _ = self.writer.send(Message::Shader { bytes, blobs });
        }
    }

    /// A request handed to VideoOut, including CPU flips, EOP reservations and reached flip
    /// packets. The same reservation path handles all three, so presentation cannot count twice.
    #[cold]
    pub fn flip_request(info: &crate::agc::driver::interface::FlipInfo, limited: bool) {
        let Some(recorder) = Self::get() else { return };
        let Ok(clock) =
            recorder
                .clock
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |clock| {
                    let stamp = Stamp::from_clock(clock);
                    let slots = 1 + u64::from(recorder.frames.contains(&stamp.frame));
                    if stamp.sequence <= Stamp::SEQUENCE_MASK - slots {
                        clock.checked_add(Stamp::FRAME_STEP + slots)
                    } else {
                        None
                    }
                })
        else {
            return;
        };
        let mut stamp = Stamp::from_clock(clock);
        if recorder.frames.contains(&stamp.frame) {
            recorder.record(
                stamp,
                Event::Flip(FlipRecord::Request {
                    video_out: info.handle,
                    buffer: info.index,
                    mode: info.mode,
                    argument: info.argument,
                    limited,
                }),
            );
            stamp.sequence += 1;
        }
        stamp.frame += 1;
        recorder.record(
            stamp,
            Event::Frame(FrameRecord {
                flip_count: stamp.frame,
            }),
        );
        recorder.flush(false);
    }

    fn flush(&self, stop: bool) {
        let (complete, flushed) = mpsc::sync_channel(1);
        if self.writer.send(Message::Flush { complete, stop }).is_ok() {
            let _ = flushed.recv();
        }
    }

    fn stop(&self) {
        let mut worker = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(thread) = worker.take() {
            self.flush(true);
            let _ = thread.join();
        }
    }

    /// The host calls this after device shutdown, while the DLL and writer are still live.
    pub extern "C" fn shutdown() {
        ACTIVE.store(ptr::null_mut(), Ordering::Release);
        if let Some(recorder) = SESSION.get().and_then(Option::as_ref) {
            recorder.stop();
        }
    }
}

const CHUNK_BYTES: usize = 64 * 1024;

/// The producer may extend the committed prefix while the writer drains older bytes.
struct Chunk {
    data: Box<[UnsafeCell<u8>]>,
    published: AtomicUsize,
}

// SAFETY: the thread-local owner is the sole producer. Each byte is initialized before its
// publication with Release and immutable thereafter. The consumer reads only that prefix,
// after Acquire, and keeps the storage alive with its Arc.
unsafe impl Sync for Chunk {}

impl Chunk {
    const SEALED: usize = 1 << (usize::BITS - 1);

    fn new() -> Self {
        let data = (0..CHUNK_BYTES).map(|_| UnsafeCell::new(0)).collect();
        Self {
            data,
            published: AtomicUsize::new(0),
        }
    }

    fn append(&self, bytes: &[u8]) -> bool {
        let at = self.published.load(Ordering::Relaxed);
        if bytes.len() > self.data.len() - at {
            return false;
        }
        let dest = UnsafeCell::raw_get(self.data.as_ptr().wrapping_add(at));
        // SAFETY: the sole producer writes only the unpublished portion, which has room.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dest, bytes.len()) };
        self.published.store(at + bytes.len(), Ordering::Release);
        true
    }

    fn seal(&self) {
        self.published.fetch_or(Self::SEALED, Ordering::Release);
    }

    fn drain(&self, start: &mut usize, out: &mut impl Write) -> io::Result<bool> {
        let position = self.published.load(Ordering::Acquire);
        let end = position & !Self::SEALED;
        // SAFETY: this is a subrange of the committed prefix and remains immutable.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.data.as_ptr().add(*start).cast::<u8>(), end - *start)
        };
        out.write_all(bytes)?;
        *start = end;
        Ok(position & Self::SEALED != 0)
    }
}

struct Producer {
    chunk: Option<Arc<Chunk>>,
    scratch: Vec<u8>,
    thread_id: u64,
}

impl Producer {
    fn new() -> Self {
        Self {
            chunk: None,
            scratch: Vec::new(),
            thread_id: Platform::thread_id(),
        }
    }

    fn append(&mut self, record: &Record, writer: &Sender<Message>) {
        self.scratch.clear();
        if !record.append(&mut self.scratch) {
            return;
        }
        if self.scratch.len() > CHUNK_BYTES {
            self.seal();
            let _ = writer.send(Message::Bytes(std::mem::take(&mut self.scratch)));
        } else if !self
            .chunk
            .as_ref()
            .is_some_and(|chunk| chunk.append(&self.scratch))
        {
            self.seal();
            let chunk = Arc::new(Chunk::new());
            chunk.append(&self.scratch);
            // Publish after the first record. A frame barrier can then drain even a partially
            // filled chunk whose producer has become idle or has exited.
            let _ = writer.send(Message::Chunk(chunk.clone()));
            self.chunk = Some(chunk);
        }
    }

    fn seal(&mut self) {
        if let Some(chunk) = self.chunk.take() {
            chunk.seal();
        }
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        self.seal();
    }
}

pub(super) struct Blob {
    pub digest: [u8; 32],
    pub bytes: Vec<u8>,
}

enum Message {
    Chunk(Arc<Chunk>),
    Bytes(Vec<u8>),
    Shader {
        bytes: Vec<u8>,
        blobs: Vec<Blob>,
    },
    Flush {
        complete: SyncSender<()>,
        stop: bool,
    },
}

struct DiskWriter {
    directory: PathBuf,
    calls: BufWriter<File>,
    chunks: Vec<(Arc<Chunk>, usize)>,
    blobs: HashSet<[u8; 32]>,
    header: Header,
}

impl DiskWriter {
    fn open(directory: PathBuf, frames: Range<u64>, crc: bool) -> io::Result<Self> {
        let directory = std::path::absolute(directory)?;
        std::fs::create_dir_all(directory.join("blobs"))?;
        // Each capture has one stream. An existing stream belongs to another session.
        let mut calls = File::options()
            .create_new(true)
            .write(true)
            .open(directory.join("calls.bin"))?;
        Record::write_header(&mut calls)?;
        let header = Header::new(frames, crc);
        header.write(&directory)?;
        Ok(Self {
            directory,
            calls: BufWriter::new(calls),
            chunks: Vec::new(),
            blobs: HashSet::new(),
            header,
        })
    }

    fn run(mut self, messages: &Receiver<Message>) {
        if let Err(error) = self.receive(messages) {
            ACTIVE.store(ptr::null_mut(), Ordering::Release);
            let _ = writeln!(io::stderr(), "[agc capture] writer stopped: {error}");
        }
    }

    fn receive(&mut self, messages: &Receiver<Message>) -> io::Result<()> {
        // Periodically drain quiet threads between flips as well, including compute-only titles.
        let interval = Duration::from_millis(100);
        loop {
            match messages.recv_timeout(interval) {
                Ok(Message::Chunk(chunk)) => {
                    self.chunks.push((chunk, 0));
                    self.drain()?;
                }
                Ok(Message::Bytes(bytes)) => self.calls.write_all(&bytes)?,
                Ok(Message::Shader { bytes, blobs }) => {
                    for blob in blobs {
                        self.blob(blob)?;
                    }
                    self.calls.write_all(&bytes)?;
                }
                Ok(Message::Flush { complete, stop }) => {
                    self.flush()?;
                    let _ = complete.send(());
                    if stop {
                        return Ok(());
                    }
                }
                Err(RecvTimeoutError::Timeout) => self.flush()?,
                Err(RecvTimeoutError::Disconnected) => return self.flush(),
            }
        }
    }

    fn drain(&mut self) -> io::Result<()> {
        let mut index = 0;
        while index < self.chunks.len() {
            let (chunk, cursor) = &mut self.chunks[index];
            if chunk.drain(cursor, &mut self.calls)? {
                self.chunks.swap_remove(index);
            } else {
                index += 1;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.drain()?;
        self.calls.flush()?;
        if self.header.refresh() {
            self.header.write(&self.directory)?;
        }
        Ok(())
    }

    fn blob(&mut self, blob: Blob) -> io::Result<()> {
        if self.blobs.insert(blob.digest) {
            let destination = self.directory.join("blobs").join(Header::hex(&blob.digest));
            let temporary = destination.with_extension("tmp");
            std::fs::write(&temporary, blob.bytes)?;
            std::fs::rename(temporary, destination)?;
        }
        Ok(())
    }
}

struct Header {
    started_unix_ms: u128,
    driver_sha256: Option<String>,
    target: crate::TargetIsa,
    actual_target: bool,
    sdk_version: Option<usize>,
    frames: Range<u64>,
    crc: bool,
}

impl Header {
    fn new(frames: Range<u64>, crc: bool) -> Self {
        let started_unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        let driver_sha256 = Platform::module_path().and_then(|path| Self::image_hash(&path).ok());
        let target = match std::env::var("APS5_AGC_TARGET").as_deref() {
            Ok("gfx12") => crate::TargetIsa::Gfx12,
            _ => crate::gpu::target::DEFAULT_TARGET,
        };
        Self {
            started_unix_ms,
            driver_sha256,
            target,
            actual_target: false,
            sdk_version: super::super::abi::misc::sdk_version(),
            frames,
            crc,
        }
    }

    fn image_hash(path: &Path) -> io::Result<String> {
        let mut file = File::open(path)?;
        let mut hasher = Sha256::new();
        io::copy(&mut file, &mut hasher)?;
        Ok(Self::hex(&hasher.finalize()))
    }

    fn hex(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut hex = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }

    fn refresh(&mut self) -> bool {
        let sdk_version = super::super::abi::misc::sdk_version();
        let mut changed = sdk_version != self.sdk_version;
        self.sdk_version = sdk_version;
        if !self.actual_target {
            if let Some(target) = Self::opened_target() {
                self.target = target;
                self.actual_target = true;
                changed = true;
            }
        }
        changed
    }

    #[cfg(all(windows, feature = "wddm"))]
    fn opened_target() -> Option<crate::TargetIsa> {
        let (low, high) = crate::agc::driver::Driver::get().started()?.adapter;
        let identity = crate::Device::enumerate_adapters()
            .ok()?
            .into_iter()
            .find(|identity| (identity.luid_low, identity.luid_high) == (low, high))?;
        Some(crate::gpu::target::host_target(&identity))
    }

    #[cfg(all(target_os = "linux", feature = "libdrm-amdgpu"))]
    fn opened_target() -> Option<crate::TargetIsa> {
        let (major, minor) = crate::agc::driver::Driver::get().started()?.adapter;
        let identity = crate::Device::enumerate_adapters()
            .ok()?
            .into_iter()
            .find(|identity| identity.node == (major, minor as u32))?;
        Some(crate::gpu::target::host_target(&identity))
    }

    #[cfg(not(any(all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu"))))]
    fn opened_target() -> Option<crate::TargetIsa> {
        None
    }

    fn write(&self, directory: &Path) -> io::Result<()> {
        // All strings inserted below are fixed identifiers, a Cargo version, or lowercase hex.
        let hash = self
            .driver_sha256
            .as_ref()
            .map_or_else(|| "null".into(), |hash| format!("\"{hash}\""));
        let sdk = self
            .sdk_version
            .map_or_else(|| "null".into(), |version| version.to_string());
        let temporary = directory.join("header.json.tmp");
        let mut file = File::create(&temporary)?;
        writeln!(file, "{{")?;
        writeln!(file, "  \"format_version\": {FORMAT_VERSION},")?;
        writeln!(
            file,
            "  \"crate_version\": \"{}\",",
            env!("CARGO_PKG_VERSION")
        )?;
        writeln!(file, "  \"driver_sha256\": {hash},")?;
        writeln!(file, "  \"target_generation\": \"{}\",", self.target.name())?;
        writeln!(file, "  \"target_opened\": {},", self.actual_target)?;
        writeln!(file, "  \"sdk_version\": {sdk},")?;
        writeln!(file, "  \"process_id\": {},", std::process::id())?;
        writeln!(file, "  \"start_time_unix_ms\": {},", self.started_unix_ms)?;
        writeln!(
            file,
            "  \"frames\": [{}, {}],",
            self.frames.start, self.frames.end
        )?;
        writeln!(file, "  \"crc32\": {}", self.crc)?;
        writeln!(file, "}}")?;
        drop(file);
        std::fs::rename(temporary, directory.join("header.json"))
    }
}
