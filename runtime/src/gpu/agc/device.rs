//! Direct host PM4 execution on the device thread (PLAN.html §4.2, §7, §9, §11, §12).
//! Each guest queue has a hardware queue; a guest submission is a stub that chains to the game's
//! command buffer, and the stubs of a batch go to the kernel together. Submissions restore queue
//! state and retain the GPU-visible allocations until their fences retire. The display and EOP
//! services observe publications while work is running.

mod execution;
#[cfg(all(feature = "wddm", target_os = "windows"))]
mod low_memory;
#[cfg(test)]
#[path = "../../../tests/unit/gpu/agc/device.rs"]
mod tests;

use super::arena::{self, Bump};
use super::fields::{COMPUTE_SCRATCH_BYTES, GRAPHICS_SCRATCH_BYTES};
use super::frame::FrameBoundary;
use super::image_reports::ImageReports;
use super::link_requests::LinkRequests;
use super::present::NativeDisplay;
use super::program::{ProgramCache, TranslationTargets};
use super::queue::copies::TableCopies;
use super::queue::host::{BatchPolicy, HostQueue, Stub};
use super::queue::reach::{MemoryWait, Reach};
use super::queue::state::{ComputeQueueState, GraphicsStateBlock};
use super::queue::warm::WarmQueues;
use super::services::display::{DisplayService, DisplaySlots};
use super::services::events::{EventService, Interrupts};
#[cfg(feature = "capture")]
use super::snapshot::{file, FrameSnapshot, Hold as SnapshotHold};
use super::surface::{RenderedImages, Surfaces};
use super::{Amd, Generation, HostPrograms};
use crate::agc::cmd::packets::HostPackets;
use crate::agc::cmd::{DeviceConstants, Encoders, HostGeneration};
use crate::agc::driver::anyps5::{EventQueues, GuestArena};
use crate::agc::driver::device::{Engine, Submission};
use crate::agc::driver::wake::{FenceNotifications, WakeEvent};
use crate::agc::driver::flips::Flips;
use crate::agc::driver::interface::GuestSparseRange;
use crate::agc::driver::memory::{GuestAccess, ImportRecord, Imports};
use crate::agc::driver::TessellationRings;
use crate::agc::ShaderRegister;
use crate::backend::{MemoryKind, QueueKind, SubmitLayout};
use crate::gpu::packets::{gcr, PacketStream};
use crate::gpu::state_block::{RingLayout, StateBlockConfig};
use crate::present::handoff::{NativeFrame, NativeTarget};
use crate::present::DisplayBufferDesc;
use crate::residency::{CachedWindows, GuestRange, GuestResidency, Queue, ReleaseTimes, ResidencyOptions, Retirement, PlatformWindow};
use crate::scheduler::gpu::{GpuQueues, HostQueues, LiveQueues};
use crate::{Buffer, Device, Error, ErrorKind, Result};
use shader::TargetIsa;
use std::collections::{BTreeMap, VecDeque};
use std::sync::mpsc::SyncSender;
use std::sync::Arc;
use std::time::Instant;

/// Translated shader programs and the shader blobs they read inline data from. Ghost of Yotei
/// filled 512 MiB before its title screen (2026-11-22). The arena is one allocation and never
/// grows (B91).
const CODE_BYTES: usize = 2 << 30;
const GDS_BYTES: usize = 0x2_0000;
const TESSELLATION_RING_BYTES: usize = 0x2_0000;
/// The table converter's copies (B78: a warning above 64 MiB of copies).
const TABLE_COPY_BYTES: usize = 64 << 20;
/// Scratch each lane of a graphics wave may use: guest scratch plus what translation adds.
const GRAPHICS_SCRATCH_PER_LANE: u64 = 2 << 10;

fn range_of(buffer: &Buffer) -> Result<arena::Range> {
    let (cpu, bytes) = buffer.mapping().ok_or_else(|| Error::unsupported("driver memory has no CPU mapping"))?;
    Ok(arena::Range { cpu, gpu: buffer.address(), bytes })
}

/// A release of guest memory AnyPS5 waits for ([`HostDevice::releases`]).
struct PendingRelease {
    range: GuestRange,
    sparse: bool,
    reply: SyncSender<bool>,
    since: Instant,
    /// Whether the diagnostic of a long wait went out.
    reported: bool,
    /// Imports released so far, what their steps took in all, and the longest step.
    steps: u32,
    took: ReleaseTimes,
    longest: std::time::Duration,
}

impl PendingRelease {
    fn new(range: GuestRange, sparse: bool, reply: SyncSender<bool>) -> Self {
        Self { range, sparse, reply, since: Instant::now(), reported: false, steps: 0, took: ReleaseTimes::default(), longest: std::time::Duration::ZERO }
    }

    fn stepped(&mut self, times: ReleaseTimes) {
        self.steps += 1;
        self.took.bindings += times.bindings;
        self.took.alias += times.alias;
        self.longest = self.longest.max(times.bindings + times.alias);
    }

    /// Answers AnyPS5's wait, and says what a release of more than one step, or a long wait,
    /// cost.
    fn answer(self, released: u64) {
        if self.steps > 1 || self.reported {
            crate::diag!(
                "[agc] guest range {} released after {:?}: {} imports; GPU mapping changes {:?} and alias unmaps {:?} in all, the longest step {:?}",
                self.range, self.since.elapsed(), self.steps, self.took.bindings, self.took.alias, self.longest
            );
        }
        let _ = self.reply.send(released != 0);
    }
}

/// How long a release may wait for GPU work before the driver says what holds it.
const SLOW_RELEASE: std::time::Duration = std::time::Duration::from_secs(1);
/// How often a waiting release is tried again when none of the batches it can see finished.
const RELEASE_RECHECK: std::time::Duration = std::time::Duration::from_millis(10);
/// How long one turn of the device thread may spend releasing imports (D148): several 16 KiB
/// imports, and still short enough that display completions and submissions keep their pace. One
/// import a turn made a range of 14918 sparse pages a matter of hours (B118, run 14).
const RELEASE_SLICE: std::time::Duration = std::time::Duration::from_millis(2);
/// A device-thread step this long says where its time went (B118: a 3 s step 21 s into GTA V,
/// while a graphics batch waited for a display buffer the step kept from being released).
const SLOW_STEP: std::time::Duration = std::time::Duration::from_millis(500);
/// A display conversion that took this long on the device thread is reported with its parts (B118).
const SLOW_CONVERSION: std::time::Duration = std::time::Duration::from_millis(200);
/// A queue whose waiting buffers a batch could not take this long is reported, and a render-target
/// promotion still waiting for a texture mirror no longer holds its batch (B118): a batch on the
/// GPU may be waiting in its IB for these very buffers (D123).
const HOLD_LIMIT: std::time::Duration = std::time::Duration::from_millis(250);
const HOLD_REPORTS: u32 = 32;

/// Why a queue's waiting buffers did not go to the GPU, and since when (B118).
struct Hold {
    since: Instant,
    reason: String,
    reported: bool,
}

/// Where the device thread's current step spends its time ([`Engine::step_done`]). Each part is a
/// clock read before and after: nothing per command.
#[derive(Default)]
struct StepClock {
    synchronize: std::time::Duration,
    polls: std::time::Duration,
    submissions: u32,
    assign: std::time::Duration,
    /// Guest queues seen for the first time, and what making their host queue and state took.
    queues_opened: u32,
    new_queues: std::time::Duration,
    pumps: std::time::Duration,
}

/// How often a failing process looks at what is on the GPU (D149), and how long it waits between:
/// a wait ended can lead to the next one, within the half second the failure report waits.
const QUIESCE_LOOKS: usize = 6;
const QUIESCE_STEP: std::time::Duration = std::time::Duration::from_millis(50);

/// The device.
pub struct HostDevice {
    queues: LiveQueues,
    #[cfg(all(feature = "wddm", target_os = "windows"))]
    low_memory: low_memory::LowMemory,
    /// Host queues by hardware queue: the graphics queue, and the warm compute queues guest
    /// compute queues were given.
    hosts: BTreeMap<Queue, HostQueue>,
    /// The hardware queues a graphics batch may wait for, kept schedulable (D91).
    warm: WarmQueues,
    /// APR replies awaiting the Driver queue fence, in submission order.
    rinses: VecDeque<(u64, SyncSender<()>)>,
    /// Display conversion replies (`present` / `capture_overlay`) awaiting the Driver queue fence,
    /// in submission order, so the device worker thread never blocks on `QueueKind::Driver`.
    driver_replies: VecDeque<(u64, SyncSender<Result<()>>)>,
    /// Guest ranges AnyPS5 waits to change the mapping of while GPU work still holds their
    /// imports (D148), answered once it no longer does.
    releases: Vec<PendingRelease>,
    /// Queues whose waiting buffers a batch could not take (B118), and the holds reported.
    holds: BTreeMap<Queue, Hold>,
    hold_reports: u32,
    /// [`Self::completions`] at the last try of the waiting releases, and when it was.
    release_check: (u64, Instant),
    /// Where the current device-thread step spends its time.
    step: StepClock,
    /// The CPU address of the breadcrumb words (`APS5_AGC_BREADCRUMBS=1`), printed on failure.
    breadcrumbs: Option<usize>,
    /// The guest mapping generation [`Self::import_ahead`] last imported for.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    imported_generation: u64,
    graphics: GraphicsStateBlock,
    compute: BTreeMap<Queue, ComputeQueueState>,
    /// radv's queue state the graphics queue's first batch writes.
    config: StateBlockConfig,
    /// The graphics scratch ring, which the first batch points SPI_GFX_SCRATCH_BASE at.
    graphics_scratch: u64,
    graphics_compute_scratch: u64,
    /// The tessellation factor ring the driver provides until the title sets its own.
    tessellation_ring: u64,
    consts: &'static DeviceConstants,
    copies: &'static TableCopies,
    programs: Arc<HostPrograms>,
    /// Active shader mip statistics followed by the initialized reset table.
    /// The title's SDK version, whose console register defaults the first batch loads.
    sdk_version: usize,
    /// The tessellation rings the shadow keeps, once set.
    tessellation: super::queue::tessellation::TessellationState,
    /// Flips into VideoOut and buffers back to the title; stopped before `memory` goes, which
    /// holds its slots.
    display: DisplayService,
    events: EventService,
    /// What the display conversion reads a display buffer from.
    surfaces: Surfaces<'static>,
    /// Shader-reported textures and the device-thread work at delivered flips.
    frame: FrameBoundary,
    /// The table in which programs name the code they called and do not hold.
    links: LinkRequests,
    /// Requests read from it so far.
    link_requests: u64,
    /// `APS5_AGC_SHOW_TARGETS=n`, a diagnosis aid: presents show the render targets in turn, each
    /// for `n` presents ([`Self::shown`]).
    show_targets: Option<u64>,
    /// Presents so far, while targets are shown.
    shown: u64,
    /// `APS5_AGC_DUMP_TARGETS=seconds`, a diagnosis aid: the first present after this time
    /// writes every render target as a small picture into the trace directory
    /// ([`super::target_dump`]).
    dump_targets: Option<Instant>,
    /// The display conversion, made at the first present.
    presenter: Option<NativeDisplay>,
    isa: TargetIsa,
    /// Driver memory every submission holds.
    memory: Vec<Buffer>,
    arena: Arc<dyn GuestArena>,
    _imports: ImportRecord<dyn GuestArena>,
    sparse: SparseMappings,
    profile: Option<crate::agc::driver::profile::HostProfile>,
    // Declared after queues: its event remains alive through hardware queue/device destruction,
    // including an asynchronous registration still pending during shutdown.
    wake: Option<Arc<WakeEvent>>,
    notifications: FenceNotifications<Option<Queue>>,
    notify_enabled: bool,
    /// `APS5_AGC_SNAPSHOT`, a diagnosis aid: one frame's batches and memory for `agc-player`.
    #[cfg(feature = "capture")]
    snapshot: Option<FrameSnapshot>,
}

impl HostDevice {
    pub fn open<A: GuestArena + EventQueues + 'static>(amd: &Amd, flips: Arc<Flips>, guest: Arc<A>) -> Result<Self> {
        let arena: Arc<dyn GuestArena> = guest.clone();
        let mut device = Device::open()?;
        let isa = crate::gpu::target::host_target(device.identity());
        amd.adopt(isa)?;
        let generation = Generation::of(isa)?;
        let gpu = crate::gpu::target::GpuProperties::query(&device)?;
        let host = gpu.host;
        crate::diag!("[agc] selected {:?} topology {gpu:?}", device.identity());
        let mut residency = GuestResidency::<PlatformWindow>::open(&mut device, &ResidencyOptions::default())?;
        let imports = Imports::new(arena.clone());
        let record = imports.record();
        residency.set_memory(Some(Box::new(imports)))?;
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        let low_memory = low_memory::LowMemory::open(&mut device)?;
        let warm = WarmQueues::open(&mut device)?;
        let parks = match std::env::var("APS5_AGC_PARKS").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => isa != TargetIsa::Gfx12,
        };
        if parks {
            // The compute engine stays active while the driver's submissions stop (D135, B106).
            // RX 9070 (gfx12) does not exhibit B106, and on its 2-pipe MEC the keeper shares a
            // pipe with QueueKind::Driver where CS_PARTIAL_FLUSH waits for the 1.5 s park wave.
            WarmQueues::keep_engine_active(&mut device, isa)?;
        }

        // Driver memory.
        let code = device.allocate_executable(CODE_BYTES)?;
        let gds = device.allocate_kind(GDS_BYTES, MemoryKind::Device)?;
        let tessellation_ring = device.allocate_kind(TESSELLATION_RING_BYTES, MemoryKind::Device)?;
        let scratch_graphics = device.allocate_kind(GRAPHICS_SCRATCH_BYTES as usize, MemoryKind::Device)?;
        let scratch_compute = device.allocate_kind(COMPUTE_SCRATCH_BYTES as usize, MemoryKind::Device)?;
        let graphics_compute_scratch = scratch_compute.address();
        let ring = device.allocate_ge_rings(RingLayout::new(&gpu)?.bytes)?;
        let config = StateBlockConfig::for_gpu(gpu, ring.address)?;
        // Initialize QueueKind::Driver's compute SH registers (notably CU masks and zeroed
        // perf/accum/tunnel state on gfx12) before any copy or display-conversion dispatch.
        let driver_init = crate::gpu::state_block::build_compute(&config)?;
        let driver_serial = device.queue_host_on(QueueKind::Driver, driver_init.words(), &[], SubmitLayout::Single)?;
        device.wait_on(QueueKind::Driver, driver_serial)?;
        let attribute_ring = config.attribute_ring;
        // GL2-cached, as E-shadow measured it (D68).
        let shadow = device.allocate_kind(GraphicsStateBlock::layout(generation).bytes as usize, MemoryKind::Device)?;
        let restore = device.allocate_kind(256, MemoryKind::Commands)?;
        // The CPU reads both and writes the slots' FREE, which the GPU waits for: GL2 bypass.
        let display = device.allocate_kind(DisplaySlots::BYTES, MemoryKind::Readback)?;
        let mut interrupts = device.allocate_kind(Interrupts::BYTES, MemoryKind::Readback)?;
        interrupts.fill(0)?;
        // PLAN §15: off unless asked for; the CPU reads the words after a device failure.
        let breadcrumbs = match std::env::var("APS5_AGC_BREADCRUMBS").as_deref() {
            Ok("1") => {
                let mut words = device.allocate_kind(HostPackets::BREADCRUMB_BYTES as usize, MemoryKind::Readback)?;
                words.fill(0)?;
                Some(words)
            }
            _ => None,
        };
        let copies = device.allocate_kind(TABLE_COPY_BYTES, MemoryKind::Device)?;
        let empty_stats: Vec<u8> = shader::mip_stats::empty_table().iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut mip_stats = device.allocate_kind(empty_stats.len() * 2, MemoryKind::Device)?;
        mip_stats.write(0, &empty_stats)?;
        mip_stats.write(empty_stats.len(), &empty_stats)?;
        let reports = ImageReports::new(&mut device, shader::descriptors::HostDescriptors::for_target(isa), super::program::native_dcc(isa))?;
        // Programs name the code they call and do not hold; the CPU clears what it has read.
        let mut link_table = device.allocate_kind(LinkRequests::BYTES, MemoryKind::Readback)?;
        link_table.fill(0)?;
        let links = LinkRequests::new(&link_table)?;

        // Shader translation.
        let code_arena = Bump::new(range_of(&code)?);
        let lut: Vec<u32> = shader::descriptors::lut().chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().expect("chunks of 4"))).collect();
        let descriptor_lut = code_arena.put(&lut, 256)?;
        let targets = TranslationTargets {
            isa,
            descriptor_lut,
            gds_buffer: gds.address(),
            mip_stats_table: mip_stats.address(),
            image_reports: Some(reports.address()),
            link_table: Some(link_table.address()),
        };
        let frame = FrameBoundary::new(&mut device, isa, reports)?;
        let cache = ProgramCache::new(targets, code_arena, Arc::new(crate::agc::guest::ProcessMemory))?;
        let null_pixel_program = cache.null_pixel_program()?;
        let programs = Arc::new(HostPrograms::new(cache, attribute_ring));

        // Queue state and the encoders' constants.
        // SAFETY: both allocations stay in `memory` for the device's life, and nothing else uses
        // them yet.
        let graphics = unsafe { GraphicsStateBlock::for_gpu(generation, range_of(&shadow)?, range_of(&restore)?, &config)? };
        let (context_ops, reset_registers) = DeviceConstants::shadow_sequences(graphics.shadow());
        let consts: &'static DeviceConstants = Box::leak(Box::new(DeviceConstants {
            host,
            shader_engines: gpu.shader_engines,
            null_pixel_program,
            graphics_tmpring_size: Self::graphics_tmpring_size(gpu.shader_engines),
            gds: gds.address(),
            restore_slot: graphics.restore_slot().address(),
            display_slots: display.address(),
            interrupts: interrupts.address(),
            breadcrumbs: breadcrumbs.as_ref().map_or(0, Buffer::address),
            context_ops,
            reset_registers,
        }));
        // SAFETY: the slot's memory is live and no submission has used it yet.
        unsafe { graphics.restore_slot().initialize(consts)? };
        let (cpu, bytes) = copies.mapping().ok_or_else(|| Error::unsupported("the table copies have no CPU mapping"))?;
        // SAFETY: the mapping lives in `memory` until `close`, which closes the copies first.
        let copies_memory: &'static TableCopies = Box::leak(Box::new(unsafe { TableCopies::new(cpu, copies.address(), bytes) }));
        let rendered = Box::leak(Box::new(RenderedImages::for_host(host)));
        // SAFETY: both mappings stay in `memory`, which the services' stop in `close` (and their
        // fields' drop order) outlive.
        let display_service = DisplayService::start(unsafe { DisplaySlots::new(range_of(&display)?.cpu) }, flips)?;
        let events = EventService::new(
            crate::agc::driver::Driver::get().registrations.clone(),
            guest,
            // SAFETY: as above.
            unsafe { Interrupts::new(range_of(&interrupts)?.cpu.cast()) },
        );

        let sdk_version = crate::agc::abi::misc::sdk_version().unwrap_or(crate::agc::defaults_data::PUBLIC.len() - 1);
        let (graphics_scratch, tessellation_address) = (scratch_graphics.address(), tessellation_ring.address());
        let breadcrumb_words = breadcrumbs.as_ref().map(|words| range_of(words).map(|range| range.cpu as usize)).transpose()?;
        // Both recording entry points borrow mapped device storage. Publish only once
        // all fallible device/service initialization has completed.
        crate::agc::cmd::lod_stats::set_live_table(mip_stats.address());
        Encoders::install(consts, copies_memory, rendered)?;
        if amd.shared().programs.set(programs.clone()).is_err() {
            copies_memory.close();
            return Err(Error::invalid("the shader programs were already published"));
        }
        let mut memory = vec![code, gds, tessellation_ring, scratch_graphics, scratch_compute, ring.buffer, shadow, restore, display, interrupts, copies, mip_stats, link_table];
        memory.extend(breadcrumbs);
        let mut hosts = BTreeMap::new();
        hosts.insert(Queue::Graphics, HostQueue::new(Queue::Graphics, BatchPolicy::STANDARD));
        let profile = crate::agc::driver::profile::HostProfile::optional();
        if profile.is_some() { let _ = device.take_queue_timings(); }
        // The completion path passed the same-revision presentation/pixel gates; retain an
        // explicit diagnostic fallback to the former channel-timeout scheduler.
        let wake = match std::env::var("APS5_AGC_COMPLETION_WAKE").as_deref() {
            Ok("0") => None,
            _ => match WakeEvent::new() {
                Ok(event) => Some(Arc::new(event)),
                Err(error) => { crate::diag!("[agc] {}; using bounded channel polling", error.message); None }
            },
        };
        if let Some(wake) = &wake { device.retain_completion_event(wake.clone()); }
        Ok(Self {
            queues: GpuQueues::new(residency, device),
            #[cfg(all(feature = "wddm", target_os = "windows"))]
            low_memory,
            hosts,
            warm,
            rinses: VecDeque::new(),
            driver_replies: VecDeque::new(),
            releases: Vec::new(),
            holds: BTreeMap::new(),
            hold_reports: 0,
            release_check: (0, Instant::now()),
            step: StepClock::default(),
            breadcrumbs: breadcrumb_words,
            #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
            imported_generation: 0,
            graphics,
            compute: BTreeMap::new(),
            config,
            graphics_scratch,
            graphics_compute_scratch,
            tessellation_ring: tessellation_address,
            consts,
            copies: copies_memory,
            programs,
            sdk_version,
            tessellation: Default::default(),
            display: display_service,
            events,
            surfaces: Surfaces::new(rendered),
            frame,
            links,
            link_requests: 0,
            show_targets: std::env::var("APS5_AGC_SHOW_TARGETS").ok().and_then(|every| every.parse().ok()).filter(|&every| every > 0),
            shown: 0,
            dump_targets: std::env::var("APS5_AGC_DUMP_TARGETS").ok().and_then(|seconds| seconds.parse().ok()).map(|seconds| Instant::now() + std::time::Duration::from_secs(seconds)),
            presenter: None,
            isa,
            memory,
            arena,
            _imports: record,
            sparse: SparseMappings::default(),
            profile,
            wake,
            notifications: Default::default(),
            notify_enabled: true,
            #[cfg(feature = "capture")]
            snapshot: FrameSnapshot::from_env((consts.display_slots, DisplaySlots::BYTES as u64)),
        })
    }

    /// Whether a frame snapshot holds the next frame back while the GPU finishes the one before
    /// it: nothing of the next frame runs, and the frame boundary's work waits too, so that the
    /// memory is what the frame left. Once the queues have run dry the snapshot reads its labels
    /// or writes the memory, and the frame goes.
    #[cfg(feature = "capture")]
    fn draining(&mut self) -> Result<bool> {
        let Some(snapshot) = self.snapshot.as_mut() else { return Ok(false) };
        let Some(hold) = snapshot.held() else { return Ok(false) };
        if snapshot.overdue(Instant::now()) {
            crate::diag!("[agc] frame snapshot: given up, the queues did not run dry while the next frame was held back");
            snapshot.abandon();
            return Ok(false);
        }
        let dry = snapshot.flushed_out()
            && !self.hosts.values().any(HostQueue::running)
            && self.rinses.is_empty()
            && self.driver_replies.is_empty()
            && self.queues.device.is_idle();
        if !dry {
            // A frame that waits for a stub held back gets it (`FrameSnapshot::stalled`).
            let device = &self.queues.device;
            let progress = self.hosts.keys().map(|&queue| device.completed_on(QueueKind::from(queue))).sum::<u64>() + device.completed_on(QueueKind::Driver);
            snapshot.stalled(progress, Instant::now());
            return Ok(true);
        }
        // What the GPU wrote reaches memory.
        let serial = Self::queue_rinse(&mut self.queues.device)?;
        self.queues.device.wait_on(QueueKind::Driver, serial)?;
        match hold {
            SnapshotHold::Labels => self.snapshot.as_mut().expect("held above").read_labels(&self.arena),
            SnapshotHold::Memory => self.write_snapshot()?,
        }
        Ok(false)
    }

    #[cfg(not(feature = "capture"))]
    fn draining(&mut self) -> Result<bool> {
        Ok(false)
    }

    /// Writes the frame snapshot: what each queue runs before its first batch, the images the
    /// driver knows, and the memory.
    #[cfg(feature = "capture")]
    fn write_snapshot(&mut self) -> Result<()> {
        let mut queues = Vec::new();
        for &queue in self.hosts.keys() {
            queues.push(match queue {
                Queue::Graphics => {
                    let mut state = self.graphics.first_batch(&self.config, self.consts, self.sdk_version)?;
                    state.extend(self.graphics.keep_scratch(self.graphics_scratch, self.graphics_compute_scratch)?);
                    let rings = crate::agc::driver::Driver::get().tessellation.rings();
                    state.extend(self.graphics.keep(self.consts, &self.tessellation_pairs(rings))?);
                    state.extend(self.graphics.replay());
                    file::QueueInit { queue: file::QueueId::Graphics, preamble: self.graphics.preamble().to_vec(), images: vec![pad(state)] }
                }
                compute => match self.compute.get(&compute) {
                    Some(state) => file::QueueInit { queue: QueueKind::from(compute).into(), preamble: state.preamble().to_vec(), images: vec![pad(state.first_batch().to_vec())] },
                    None => continue,
                },
            });
        }
        let mut images = Vec::new();
        self.surfaces.rendered.for_each(|base, image| images.push(file::Image { base, words: image.words(), written: false }));
        images.extend(self.frame.written_images().0.into_iter().map(|(base, image)| file::Image { base, words: image.words(), written: true }));
        let names = vec![
            ("display_slots".to_string(), self.consts.display_slots),
            ("display_bytes".to_string(), DisplaySlots::BYTES as u64),
            ("gds".to_string(), self.consts.gds),
            ("interrupts".to_string(), self.consts.interrupts),
            ("restore_slot".to_string(), self.consts.restore_slot),
            ("breadcrumbs".to_string(), self.consts.breadcrumbs),
        ];
        // The code arena is the first of `memory`; only what it has handed out is read.
        let code = self.programs.programs.code_bytes().next_multiple_of(1 << 16);
        let driver: Vec<(&Buffer, usize)> = self.memory.iter().enumerate().map(|(place, buffer)| (buffer, if place == 0 { code } else { usize::MAX })).chain([(self.frame.report_buffer(), usize::MAX)]).collect();
        let programs = self.programs.programs.translations();
        let translations = (self.programs.programs.translation_records(), self.programs.programs.targets());
        let snapshot = self.snapshot.as_mut().expect("a snapshot holds the next frame back");
        snapshot.write(&self.queues.residency, &driver, queues, images, programs, names, translations, &self.arena)
    }

    /// SPI_TMPRING_SIZE of every draw: waves of `GRAPHICS_SCRATCH_PER_LANE` per lane (wave64)
    /// that fit the graphics ring, per shader engine.
    fn graphics_tmpring_size(shader_engines: u32) -> u32 {
        let wave_size = GRAPHICS_SCRATCH_PER_LANE * 64 / 256;
        let waves = u64::from(GRAPHICS_SCRATCH_BYTES) / (wave_size * 256 * u64::from(shader_engines));
        (waves.min(0xfff) as u32) | ((wave_size as u32) << 12)
    }

    /// The host queue of guest queue `guest`, which a guest compute queue gets with its warm
    /// hardware queue on first use.
    fn host(&mut self, guest: Queue) -> Result<&mut HostQueue> {
        let hardware = self.warm.assign(&mut self.queues.device, guest)?;
        if hardware != Queue::Graphics && !self.compute.contains_key(&hardware) {
            let scratch = self.queues.device.allocate_kind(COMPUTE_SCRATCH_BYTES as usize, MemoryKind::Device)?;
            let compute_scratch_address = scratch.address();
            let state = ComputeQueueState::new(&self.config, self.consts.host, compute_scratch_address)?;
            self.memory.push(scratch);
            self.queues.residency.driver_memory_changed();
            self.compute.insert(hardware, state);
        }
        Ok(self.hosts.entry(hardware).or_insert_with(|| HostQueue::new(hardware, BatchPolicy::STANDARD)))
    }

    /// With `APS5_AGC_SHOW_TARGETS=n`, what a present shows in place of the flip's buffer
    /// `desc`: one of the single-level render targets of 4-byte elements at least 1280 texels
    /// wide (the display conversion reads no half floats, so not the 8-byte ones), each for `n`
    /// presents in the order of their addresses, then the flip's own. The
    /// log names the target a turn starts with, by the count of presents the window title shows.
    /// Reads the render targets for [`super::target_dump`], once the queues have run dry or
    /// 300 ms have passed: nothing is submitted meanwhile, so idle queues mean whole frames.
    fn dump_render_targets(&mut self) {
        let Some(directory) = std::env::var_os("APS5_TRACE_DIR") else { return };
        let started = Instant::now();
        let idle = loop {
            self.queues.device.poll();
            if self.queues.device.is_idle() {
                break true;
            }
            if started.elapsed().as_millis() >= 300 {
                break false;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        let waited = started.elapsed().as_millis();
        let (written, held) = self.frame.written_images();
        let count = super::target_dump::dump(self.surfaces.rendered, &written, &self.queues.residency, std::path::PathBuf::from(directory));
        crate::diag!(
            "[agc] {count} render targets and written images read in {} ms after {waited} ms of waiting: {}; {held}",
            started.elapsed().as_millis() - waited,
            if idle { "the queues were idle" } else { "work was still running, a target may hold part of a frame" }
        );
    }

    fn shown(&mut self, desc: DisplayBufferDesc) -> DisplayBufferDesc {
        let Some(every) = self.show_targets else { return desc };
        let (turn, first) = (self.shown / every, self.shown % every == 0);
        self.shown += 1;
        let mut targets = Vec::new();
        self.surfaces.rendered.for_each(|base, image| {
            let host = image.host;
            if host.bytes_per_element == 4 && (1280..=desc.width).contains(&host.width) && host.height <= desc.height && host.layers <= 1 && host.mip_levels <= 1 && host.fragments <= 1 && !host.volume && base != desc.address {
                targets.push((base, host));
            }
        });
        targets.sort_unstable_by_key(|&(base, _)| base);
        let index = turn as usize % (targets.len() + 1);
        let shown = targets.get(index).map(|&(address, host)| {
            let pitch_in_pixel = if desc.pitch_in_pixel == desc.width { host.width } else { desc.pitch_in_pixel };
            (DisplayBufferDesc { address, width: host.width, height: host.height, pitch_in_pixel, dcc_address: 0, dcc_clear_color: 0, ..desc }, host)
        });
        match shown {
            Some((target, host)) if self.surfaces.display_source(target).is_ok() => {
                if first {
                    crate::diag!("[agc] present {}: render target {index} of {} at 0x{:x}, {}x{} of {} bytes in mode {}", self.shown, targets.len(), target.address, host.width, host.height, host.bytes_per_element, host.swizzle_mode);
                }
                target
            }
            other => {
                if first {
                    match other {
                        Some((target, host)) => crate::diag!("[agc] present {}: render target {index} of {} at 0x{:x} ({}x{} in mode {}) cannot be shown; the flip's buffer", self.shown, targets.len(), target.address, host.width, host.height, host.swizzle_mode),
                        None => crate::diag!("[agc] present {}: the flip's buffer 0x{:x}, after {} render targets", self.shown, desc.address, targets.len()),
                    }
                }
                desc
            }
        }
    }

    /// The programs that called code not linked into them since the last poll: one exchange
    /// while none did. Their waves ended at the call.
    fn read_link_requests(&mut self) {
        let cache = &self.programs.programs;
        for (cell, target) in self.links.take(cache.link_cells()) {
            let program = cache.link_cell_owner(cell).unwrap_or(0);
            super::state_report_once(&format!("guest program 0x{program:x} calls 0x{target:x}, code that is not linked into it: its waves end there"), 11);
            self.link_requests += 1;
            if self.link_requests.is_power_of_two() {
                crate::diag!("[agc] {} calls into code not linked so far (the last: 0x{program:x} to 0x{target:x})", self.link_requests);
            }
        }
    }

    /// Hands every due batch to the kernel.
    fn pump(&mut self, now: Instant) -> Result<()> {
        let due: Vec<Queue> = self.hosts.iter().filter(|(_, host)| host.due(now)).map(|(&queue, _)| queue).collect();
        for queue in due {
            // A queue with more waiting stubs than a batch holds sends several batches; the
            // bound gives the other queues their turn.
            for _ in 0..32 {
                match self.flush(queue, now) {
                    Ok(true) => continue,
                    Ok(false) => break,
                    Err(error) if error.kind == ErrorKind::Busy => {
                        self.held(queue, now, error.message);
                        break;
                    }
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(())
    }

    /// `queue`'s waiting buffers could not go for `reason`: since when, reported once past
    /// [`HOLD_LIMIT`].
    fn held(&mut self, queue: Queue, now: Instant, reason: String) {
        let hold = self.holds.entry(queue).or_insert_with(|| Hold { since: now, reason: String::new(), reported: false });
        hold.reason = reason;
        let held = now.saturating_duration_since(hold.since);
        if !hold.reported && held >= HOLD_LIMIT && self.hold_reports < HOLD_REPORTS {
            hold.reported = true;
            self.hold_reports += 1;
            let waiting = self.hosts.get(&queue).map_or(0, HostQueue::waiting);
            crate::diag!("[agc] {queue:?}: {waiting} buffers held for {held:?}: {}", hold.reason);
        }
    }

    /// How long `queue`'s waiting buffers have not gone (zero when they are not held).
    pub(super) fn held_for(&self, queue: Queue, now: Instant) -> std::time::Duration {
        self.holds.get(&queue).map_or(std::time::Duration::ZERO, |hold| now.saturating_duration_since(hold.since))
    }

    /// The guest uconfig registers of the tessellation rings (D45): the title's factor ring once it
    /// set one, else the driver's, and the title's off-chip parameter.
    fn tessellation_pairs(&self, rings: TessellationRings) -> Vec<ShaderRegister> {
        use crate::amd::defs::gfx10;
        let uc = |offset: u32| (offset - 0x3_0000) / 4;
        let (base, bytes) = rings.factor.unwrap_or((self.tessellation_ring, TESSELLATION_RING_BYTES as u32));
        let mut pairs = vec![
            ShaderRegister { offset: uc(gfx10::VGT_TF_RING_SIZE::OFFSET), value: bytes / 4 },
            ShaderRegister { offset: uc(gfx10::VGT_TF_MEMORY_BASE::OFFSET), value: (base >> 8) as u32 },
            ShaderRegister { offset: uc(gfx10::VGT_TF_MEMORY_BASE_HI::OFFSET), value: (base >> 40) as u32 & 0xff },
        ];
        if let Some(param) = rings.offchip {
            pairs.push(ShaderRegister { offset: uc(gfx10::VGT_HS_OFFCHIP_PARAM::OFFSET), value: param });
        }
        pairs
    }

    /// Queues a global cache rinse on the already warm Driver queue. A graphics IB can be
    /// waiting for APR, so it cannot run this packet itself.
    pub fn queue_rinse(device: &mut Device) -> Result<u64> {
        Self::queue_invalidate(device, gcr::GL2_WB | gcr::GL2_INV | gcr::GL1_INV | gcr::GLV_INV | gcr::GLK_INV)
    }

    /// [`Self::queue_rinse`] with the cache actions `gcr` (GCR_CNTL): the frame player's replay
    /// end takes [`gcr::INVALIDATE_ALL`] after it changed code.
    pub fn queue_invalidate(device: &mut Device, gcr: u32) -> Result<u64> {
        let mut stream = PacketStream::for_host(HostGeneration::for_isa(crate::gpu::target::host_target(device.identity())), true);
        stream.acquire_mem_global(gcr)?;
        device.queue_host_on(QueueKind::Driver, stream.words(), &[], SubmitLayout::Single)
    }

    /// Retires the batches the GPU has finished; a completion triggers the queue's events that an
    /// interrupt is owed to (PLAN §12), and the DisplayService looks for the flips the batches
    /// ended (PLAN §9.3).
    /// Where the GPU is, as far as the driver can tell: the display slots that are held, the
    /// breadcrumbs, and the waits of each queue's oldest batch that are not satisfied (the last
    /// two with `APS5_AGC_BREADCRUMBS=1`). After a failure, and when a batch stalls.
    fn report_position(&self) -> Vec<GuestView> {
        let mut named = Vec::new();
        let (step, since, frames) = crate::agc::driver::present::progress::current();
        crate::diag!("[agc]   presenter: in {} for {since:?}; {frames} frames presented", step.name());
        for slot in 0..crate::agc::cmd::DisplaySlot::SLOTS {
            if let Some(state) = self.display.rendering_wait_value(slot) {
                if state != 0 {
                    let (output, buffer) = crate::agc::cmd::DisplaySlot::output_buffer(slot);
                    crate::diag!(
                        "[agc]   display slot {slot} (out={output}, buf={buffer}): state=0x{state:016x} (readers={}, mailbox={})",
                        state >> 32,
                        state as u32
                    );
                }
            }
        }
        if let Some(words) = self.breadcrumbs {
            use crate::agc::target::Queue as Engine;
            // SAFETY: the breadcrumbs live in `memory` for the device's life.
            let word = |offset: u64| unsafe { std::ptr::read_volatile((words + offset as usize) as *const u64) };
            crate::diag!(
                "[agc]   breadcrumbs: the command each engine's parser reached last: graphics=0x{:x} compute=0x{:x} either=0x{:x}",
                word(HostPackets::breadcrumb_word(Engine::Graphics)),
                word(HostPackets::breadcrumb_word(Engine::Compute)),
                word(HostPackets::breadcrumb_word(Engine::Any))
            );
            // A page whose words differ holds a command the parser reached while a draw before
            // it had not ended: a few while batches run, and the draw that never ends.
            let mut behind = 0;
            for page in 0..HostPackets::BREADCRUMB_PAGES {
                let at = HostPackets::BREADCRUMB_PAGE_WORDS + page * 16;
                let (reached, ended) = (word(at), word(at + 8));
                if reached != ended {
                    behind += 1;
                    if behind <= Self::BREADCRUMB_LINES {
                        crate::diag!("[agc]   breadcrumbs: every draw before 0x{ended:x} has ended, and none from it on in its page; the parser reached 0x{reached:x}");
                    }
                    if behind <= Self::BREADCRUMB_DUMPS {
                        // The draw that has not ended, with the state set before it and what
                        // follows the last command the parser reached.
                        let mut access = crate::agc::driver::memory::GuestAccess::new(self.arena.clone());
                        let from = ended.saturating_sub(Self::BREADCRUMB_DUMP_BEFORE) & !3;
                        let to = reached.max(ended).saturating_add(Self::BREADCRUMB_DUMP_AFTER);
                        named.extend(dump_command_words(from, to, &mut access));
                    }
                }
            }
            if behind > Self::BREADCRUMB_LINES {
                crate::diag!("[agc]   breadcrumbs: and {} more pages with draws that had not ended", behind - Self::BREADCRUMB_LINES);
            }
            // Where each parser stands: the first wait from the command it reached last.
            let mut access = crate::agc::driver::memory::GuestAccess::new(self.arena.clone());
            for (engine, name) in [(Engine::Graphics, "graphics"), (Engine::Compute, "compute")] {
                let at = word(HostPackets::breadcrumb_word(engine));
                if at != 0 {
                    crate::diag!("[agc]   {name} parser: {}", next_wait(at, &mut access, self.consts, &self.display));
                }
            }
            let mut access = crate::agc::driver::memory::GuestAccess::new(self.arena.clone());
            for (&queue, host) in &self.hosts {
                for &stub in host.oldest_buffers() {
                    dump_hung_waits(queue, stub, &mut access, self.consts, &self.display);
                }
            }
        }
        named
    }

    /// What the GPU reads at the guest ranges a stall report named (and at those of
    /// `APS5_AGC_STALL_VIEW=<address>+<dwords>,...`), next to what the CPU reads: each copied by a
    /// DMA_DATA on the driver's queue into driver memory. Where the two differ and the title is
    /// not writing there, the GPU's mapping of that guest memory is not the CPU's.
    fn report_gpu_view(&mut self, mut ranges: Vec<GuestView>) {
        use crate::amd::defs::cp_gfx11::pfp::DMA_DATA as D;
        const LIMIT: std::time::Duration = std::time::Duration::from_millis(200);
        const MAX_DWORDS: u64 = 256;
        if let Ok(extra) = std::env::var("APS5_AGC_STALL_VIEW") {
            let number = |text: &str| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok();
            ranges.extend(extra.split(',').filter_map(|item| {
                let (address, dwords) = item.split_once('+')?;
                Some(GuestView { what: "APS5_AGC_STALL_VIEW".into(), address: number(address)?, dwords: number(dwords)? })
            }));
        }
        let mut access = GuestAccess::new(self.arena.clone());
        ranges.retain(|view| view.address & 3 == 0 && (1..=MAX_DWORDS).contains(&view.dwords) && access.accessible(view.address, view.dwords * 4, false));
        ranges.dedup_by_key(|view| (view.address, view.dwords));
        if ranges.is_empty() {
            return;
        }
        let device = &mut self.queues.device;
        let total: u64 = ranges.iter().map(|view| view.dwords * 4).sum();
        let copied = (|| -> Result<Option<Vec<u32>>> {
            let mut results = device.allocate_kind(total as usize, MemoryKind::Readback)?;
            results.fill(0xee)?;
            let mut stream = PacketStream::for_host(HostGeneration::for_isa(crate::gpu::target::host_target(device.identity())), true);
            let mut at = results.address();
            for view in &ranges {
                let mut packet = [0; 7];
                D::SRC_SEL.set(&mut packet, D::enums::src_sel::SRC_ADDR_USING_L2);
                D::DST_SEL.set(&mut packet, D::enums::dst_sel::DST_ADDR_USING_L2);
                D::CP_SYNC.set(&mut packet, 1);
                packet[2] = view.address as u32;
                packet[3] = (view.address >> 32) as u32;
                packet[4] = at as u32;
                packet[5] = (at >> 32) as u32;
                D::BYTE_COUNT.set(&mut packet, (view.dwords * 4) as u32);
                stream.raw_packet(D::OPCODE, 0, &packet[1..])?;
                at += view.dwords * 4;
            }
            let serial = device.queue_host_on(QueueKind::Driver, stream.words(), &[&results], SubmitLayout::Single)?;
            let started = Instant::now();
            while device.completed_on(QueueKind::Driver) < serial {
                if started.elapsed() > LIMIT {
                    // Still on the GPU: its memory stays.
                    std::mem::forget(results);
                    return Ok(None);
                }
                std::thread::yield_now();
                device.poll();
            }
            let (cpu, _) = results.mapping().ok_or_else(|| Error::invalid("the copies have no CPU mapping"))?;
            // SAFETY: the mapping holds `total` bytes, and the submission that wrote them ended.
            Ok(Some((0..total as usize / 4).map(|index| unsafe { cpu.cast::<u32>().add(index).read_volatile() }).collect()))
        })();
        let words = match copied {
            Ok(Some(words)) => words,
            Ok(None) => return crate::diag_flushed!("[agc]   GPU view: the driver's queue did not copy the guest ranges within {LIMIT:?}"),
            Err(error) => return crate::diag_flushed!("[agc]   GPU view: the guest ranges were not copied: {}", error.message),
        };
        let (mut at, mut different) = (0, 0);
        for view in &ranges {
            let gpu = &words[at..at + view.dwords as usize];
            at += view.dwords as usize;
            // SAFETY: verified readable above.
            let cpu = unsafe { std::slice::from_raw_parts(view.address as *const u32, view.dwords as usize) };
            if gpu != cpu {
                different += 1;
                let text = |words: &[u32]| words.iter().map(|word| format!("{word:08x}")).collect::<Vec<_>>().join(" ");
                crate::diag_flushed!("[agc]   GPU view differs: {} 0x{:x}: the GPU reads {}", view.what, view.address, text(gpu));
                crate::diag_flushed!("[agc]   GPU view differs: {} 0x{:x}: the CPU reads {}", view.what, view.address, text(cpu));
            }
        }
        crate::diag_flushed!("[agc]   GPU view: {} guest ranges read by the GPU, {different} differ from what the CPU reads", ranges.len());
    }

    /// Pages of command memory [`Self::report_position`] names when their draws have not ended.
    const BREADCRUMB_LINES: u32 = 24;
    /// Of those, the pages whose command words it prints, with this many bytes before the draw
    /// that has not ended and after the last command the parser reached.
    const BREADCRUMB_DUMPS: u32 = 2;
    const BREADCRUMB_DUMP_BEFORE: u64 = 0x600;
    const BREADCRUMB_DUMP_AFTER: u64 = 0x200;

    /// How long a batch is on the GPU before [`Self::notice_stalls`] says so: half the time the
    /// system gives a graphics batch on mix (B106).
    const STALL_NOTICE: std::time::Duration = std::time::Duration::from_millis(1000);

    /// Says once for each batch that it has been on the GPU for [`Self::STALL_NOTICE`], with
    /// what every queue holds then: the system resets an engine whose batch does not end, and
    /// the reset completes the batch before the failure report can name it.
    fn notice_stalls(&mut self) {
        // The display's read limit lets a buffer go only while a graphics batch waits (D155).
        self.display.graphics_on_gpu(self.hosts.get(&Queue::Graphics).and_then(|host| host.oldest_since()));
        let now = Instant::now();
        let stalled: Vec<String> = self.hosts.values_mut().filter_map(|host| host.stalled(now, Self::STALL_NOTICE)).collect();
        if stalled.is_empty() {
            return;
        }
        for line in &stalled {
            crate::diag_flushed!("[agc] stalled: {line}");
        }
        for (&queue, host) in &self.hosts {
            crate::diag_flushed!("[agc]   {}", host.report(self.queues.device.completed_on(QueueKind::from(queue))));
        }
        for (queue, hold) in &self.holds {
            crate::diag_flushed!("[agc]   {queue:?}: waiting buffers held for {:?}: {}", now.saturating_duration_since(hold.since), hold.reason);
        }
        let named = self.report_position();
        self.report_gpu_view(named);
        // While the queues still hold what stopped: the reset that ends a hang completes it.
        #[cfg(feature = "capture")]
        if self.snapshot.as_ref().is_some_and(|snapshot| snapshot.at_stall(now)) {
            if let Err(error) = self.write_snapshot() {
                crate::diag_flushed!("[agc] frame snapshot: {}", error.message);
            }
        }
    }

    fn retire(&mut self) {
        let driver = self.queues.device.completed_on(QueueKind::Driver);
        while self.rinses.front().is_some_and(|(serial, _)| *serial <= driver) {
            let (_, reply) = self.rinses.pop_front().expect("retired rinse");
            let _ = reply.send(());
        }
        while self.driver_replies.front().is_some_and(|(serial, _)| *serial <= driver) {
            let (_, reply) = self.driver_replies.pop_front().expect("retired display");
            let _ = reply.send(Ok(()));
        }
        let mut completed = false;
        for (&queue, host) in &mut self.hosts {
            let done = self.queues.device.completed_on(QueueKind::from(queue));
            let retired = host.retire(done);
            if let Some(profile) = &mut self.profile { profile.retired(retired); }
            if retired != 0 {
                self.events.completed(self.warm.guest(queue));
                completed = true;
            }
            self.queues.residency.finish_logical(queue, done);
        }
        if completed {
            self.display.wake();
        }
    }

    /// One step of releasing what AnyPS5 is changing the mapping of at `range`
    /// ([`GuestResidency::release_retiring`]). A failed release is `Done` with nothing released.
    fn release_step(&mut self, range: GuestRange, sparse: bool) -> Result<Retirement> {
        match self.frame.preflight_forget(&self.queues, &[range]) {
            Ok(()) => {}
            Err(error) if error.kind == ErrorKind::Busy => return Ok(Retirement::Held(error.message)),
            Err(error) => return Err(error),
        }
        let retirement = if sparse {
            Retirement::Done { released: self.queues.residency.release_sparse(&mut self.queues.device, range)?, times: None }
        } else {
            self.queues.residency.release_retiring(&mut self.queues.device, range)?
        };
        if matches!(retirement, Retirement::Done { .. }) {
            self.frame.forget(&mut self.queues, &[range])?;
            self.surfaces.rendered.forget(range);
        }
        Ok(retirement)
    }

    /// The sum of the completed serials of the title's queues and the driver's: it moves whenever
    /// one of their batches finishes.
    fn completions(&self) -> u64 {
        let device = &self.queues.device;
        self.hosts.keys().fold(device.completed_on(QueueKind::Driver), |sum, &queue| sum.wrapping_add(device.completed_on(QueueKind::from(queue))))
    }

    /// Goes on with the releases AnyPS5 waits for (D148), [`RELEASE_SLICE`] at a time, so that
    /// the device thread gets back to its queues between slices. A release still held only lets go
    /// when a batch finishes, so it is tried again then, and every [`RELEASE_RECHECK`] for the
    /// queues [`Self::completions`] leaves out.
    fn retry_releases(&mut self) -> Result<()> {
        if self.releases.is_empty() {
            return Ok(());
        }
        let completions = self.completions();
        let under_way = self.releases.iter().any(|pending| pending.steps != 0);
        if !under_way && completions == self.release_check.0 && self.release_check.1.elapsed() < RELEASE_RECHECK {
            return Ok(());
        }
        self.release_check = (completions, Instant::now());
        self.step_releases()
    }

    /// Steps the pending releases in turn, each until it is done or held, for one
    /// [`RELEASE_SLICE`]: a step is one import's GPU mapping change and alias unmap.
    fn step_releases(&mut self) -> Result<()> {
        let began = Instant::now();
        let mut index = 0;
        while index < self.releases.len() && began.elapsed() < RELEASE_SLICE {
            let range = self.releases[index].range;
            match self.release_step(range, self.releases[index].sparse)? {
                Retirement::Done { released, times } => {
                    let mut pending = self.releases.swap_remove(index);
                    if let Some(times) = times {
                        pending.stepped(times);
                    }
                    pending.answer(released);
                }
                Retirement::Step { times } => self.releases[index].stepped(times),
                Retirement::Held(why) => {
                    let pending = &mut self.releases[index];
                    if !pending.reported && pending.since.elapsed() >= SLOW_RELEASE {
                        pending.reported = true;
                        crate::diag!("[agc] guest range {range} waits {:?} for its release: {why}", pending.since.elapsed());
                    }
                    index += 1;
                }
            }
        }
        self.frame.set_releasing(self.releases.iter().map(|pending| pending.range));
        Ok(())
    }

    /// Ends the memory waits among `waits` that are not over (D149): per dword or qword, the value
    /// that ends the most of them, the first of them first. For each word it wrote: the first wait
    /// not over, the old value and the new one.
    fn end_waits(waits: &[MemoryWait], access: &mut GuestAccess<dyn GuestArena>) -> Vec<(MemoryWait, u64, u64)> {
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};
        let mut words: BTreeMap<(u64, bool), Vec<MemoryWait>> = BTreeMap::new();
        for &wait in waits {
            words.entry((wait.address, wait.bits64)).or_default().push(wait);
        }
        let mut ended = Vec::new();
        for ((address, bits64), waits) in words {
            if !access.accessible(address, if bits64 { 8 } else { 4 }, true) {
                continue;
            }
            // SAFETY: guest memory mapped writable, as just checked, aligned as the wait reads it.
            let value = unsafe {
                if bits64 { AtomicU64::from_ptr(address as *mut u64).load(SeqCst) } else { u64::from(AtomicU32::from_ptr(address as *mut u32).load(SeqCst)) }
            };
            let Some(&first) = waits.iter().find(|wait| !wait.met(value)) else { continue };
            let mut best: Option<(usize, u64)> = None;
            for candidate in waits.iter().filter(|wait| !wait.met(value)).filter_map(|wait| wait.ending(value)) {
                let ends = waits.iter().filter(|wait| wait.met(candidate)).count();
                if best.is_none_or(|(most, _)| ends > most) {
                    best = Some((ends, candidate));
                }
            }
            let Some((_, new)) = best else { continue };
            // SAFETY: as for the load.
            unsafe {
                if bits64 { AtomicU64::from_ptr(address as *mut u64).store(new, SeqCst) } else { AtomicU32::from_ptr(address as *mut u32).store(new as u32, SeqCst) }
            }
            ended.push((first, value, new));
        }
        ended
    }

    /// One look at the device's work ([`Engine::poll`]): completions, releases, the frame
    /// boundary, the batches due and the warm queues.
    fn poll_once(&mut self) -> Result<()> {
        let mut sample = self.profile.as_ref().map(|profile| profile.begin_poll(self.hosts.values().any(HostQueue::running)));
        let outcome = (|| {
            self.surfaces.rendered.report();
            if let Some(sample) = &mut sample { sample.mark(0); }
            self.queues.device.poll();
            self.queues.device.check_async_health()?;
            if let Some(sample) = &mut sample { sample.mark(1); }
            self.retire();
            self.retry_releases()?;
            self.notice_stalls();
            if !self.draining()? {
                self.frame.flush_pending(&mut self.queues)?;
                self.frame.observe_image_writes(&mut self.queues)?;
                if let Some(sample) = &mut sample { sample.mark(2); }
                // A conversion it submits marks the driver's queue fed (`Device::feed_warm`).
                self.frame.poll(self.display.delivered(), self.surfaces.rendered, &mut self.queues)?;
            }
            self.read_link_requests();
            if let Some(sample) = &mut sample { sample.mark(3); }
            let now = Instant::now();
            self.pump(now)?;
            #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
            self.import_ahead();
            if let Some(sample) = &mut sample { sample.mark(4); }
            self.warm.keep_alive(&mut self.queues.device, now)?;
            if let Some(sample) = &mut sample { sample.mark(5); }
            Ok(())
        })();
        if let (Some(profile), Some(sample)) = (&mut self.profile, sample) {
            profile.polled(sample, outcome.is_err());
            if profile.due() { profile.report(self.queues.device.take_queue_timings(), false); }
        }
        outcome
    }

    /// Imports what AnyPS5 has made GPU-visible as soon as it has, while no buffer of the title
    /// waits (D160). On Linux an import pins its pages, and the title's first batch would otherwise
    /// import all its GPU-visible memory at once: 6.5 GiB of pages TBDR never touched cost the first
    /// batch 577 ms, and the kernel 199 ms more to map them, past the second after which the sample
    /// rewinds its sync labels. Made here, while the title loads, the batch finds them imported.
    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn import_ahead(&mut self) {
        let generation = self.queues.residency.mapping_generation();
        if generation == self.imported_generation || self.hosts.values().any(|host| host.waiting() != 0) {
            return;
        }
        match self.queues.residency.prepare(&mut self.queues.device, crate::residency::Reach { ranges: &[], computed_addresses: true }) {
            Ok(_) => self.imported_generation = generation,
            // AnyPS5 is changing a mapping: the next poll asks again.
            Err(error) if error.kind == ErrorKind::Busy => {}
            Err(error) => {
                self.imported_generation = generation;
                crate::diag!("[agc] importing guest memory ahead of the batches that use it failed: {}", error.message);
            }
        }
    }

    /// Runs the display conversion `convert` over the source `buffer` and every driver allocation.
    fn convert<T>(
        &mut self,
        buffer: Option<DisplayBufferDesc>,
        convert: impl FnOnce(&mut NativeDisplay, &mut Device, Option<super::present::DisplaySource>, &[&Buffer]) -> Result<T>,
    ) -> Result<T> {
        let started = Instant::now();
        self.frame.observe_image_writes(&mut self.queues)?;
        let observed = Instant::now();
        let source = buffer.map(|desc| {
            let written = self.frame.written_display_layout(desc, &mut self.queues)?;
            self.surfaces.display_source_with_written(desc, written)
        }).transpose()?;
        let sourced = Instant::now();
        if self.presenter.is_none() {
            self.presenter = Some(NativeDisplay::new(&mut self.queues.device, self.isa)?);
        }
        let mut targets = match &source {
            Some(source) => Surfaces::display_targets(&self.queues.residency, source)?,
            None => Vec::new(),
        };
        targets.extend(self.memory.iter());
        targets.push(self.frame.report_buffer());
        let targeted = Instant::now();
        let converted = convert(self.presenter.as_mut().expect("made above"), &mut self.queues.device, source, &targets);
        let took = started.elapsed();
        if took >= SLOW_CONVERSION {
            crate::diag!(
                "[agc] slow display conversion {took:?}: image writes {:?}, display source {:?}, targets {:?}, conversion queued {:?}",
                observed - started,
                sourced - observed,
                targeted - sourced,
                targeted.elapsed()
            );
        }
        converted
    }

    fn finish_driver(&mut self, serial: Result<Option<u64>>, reply: SyncSender<Result<()>>) -> Result<()> {
        match serial {
            Ok(Some(serial)) if self.queues.device.completed_on(QueueKind::Driver) < serial => {
                self.driver_replies.push_back((serial, reply));
            }
            Ok(_) => { let _ = reply.send(Ok(())); }
            Err(error) => {
                let _ = reply.send(Err(Error::new(error.kind, error.message.clone())));
                return Err(error);
            }
        }
        Ok(())
    }
}

/// An IB image padded to the 8-dword granule.
fn pad(mut words: Vec<u32>) -> Vec<u32> {
    words.resize(words.len().next_multiple_of(8), super::NOP_PAD);
    words
}

impl Engine for HostDevice {
    fn submit(&mut self, submission: &Submission) -> Result<()> {
        self.poll()?;
        let now = Instant::now();
        let queue = Queue::from_guest(submission.queue);
        let stub = Stub { address: submission.address, dwords: submission.dwords };
        self.step.submissions += 1;
        let hardware = self.warm.assign(&mut self.queues.device, queue)?;
        let assigned = Instant::now();
        self.step.assign += assigned.duration_since(now);
        let scanned = assigned;
        #[cfg(feature = "capture")]
        if let Some(snapshot) = &mut self.snapshot {
            snapshot.arrived(hardware);
        }
        let new = !self.hosts.contains_key(&hardware);
        self.host(queue)?.submit(stub, now);
        let hosted = Instant::now();
        if new {
            self.step.queues_opened += 1;
            self.step.new_queues += hosted.duration_since(scanned);
        }
        let pumped = self.pump(now);
        self.step.pumps += hosted.elapsed();
        pumped
    }

    fn poll(&mut self) -> Result<()> {
        let began = Instant::now();
        let outcome = self.poll_once();
        self.step.polls += began.elapsed();
        outcome
    }

    fn step_done(&mut self, took: std::time::Duration) {
        let step = std::mem::take(&mut self.step);
        let bindings = self.queues.residency.take_binding_stats();
        if took < SLOW_STEP {
            return;
        }
        let counted = step.synchronize + step.polls + step.assign + step.new_queues + step.pumps;
        crate::diag!(
            "[agc] slow device step {took:?}: synchronize {:?}; {} submissions: hardware queue assignment {:?}, {} new queues {:?}, batches {:?}; polls {:?}; the rest {:?}",
            step.synchronize, step.submissions, step.assign, step.queues_opened, step.new_queues, step.pumps, step.polls, took.saturating_sub(counted)
        );
        crate::diag!(
            "[agc]   its imports: {} made in {:?} by AnyPS5; {} backings ({} MiB) imported and mapped in {:?}, {} MiB bound again, {} MiB unmapped, {} MiB evicted",
            bindings.imports, bindings.aliasing, bindings.created, bindings.imported_bytes >> 20, bindings.importing,
            bindings.reused_bytes >> 20, bindings.unmapped_bytes >> 20, bindings.evicted_bytes >> 20
        );
    }

    fn profile_queue_state(&self) -> Option<crate::agc::driver::profile::QueueState> {
        let profile = self.profile.as_ref()?;
        let mut state = crate::agc::driver::profile::QueueState {
            retired_total: profile.retired_total,
            ..Default::default()
        };
        let mut front = None;
        for (&queue, host) in &self.hosts {
            let running = host.running();
            state.running_queues += usize::from(running);
            state.waiting_queues += usize::from(host.next_stubs().len() != 0);
            if front.is_none() { front = host.front_serial().map(|serial| (queue, serial)); }
        }
        // One mapped AtomicU64 load, preferring the graphics queue's oldest batch.
        // This observation never changes cached completion or the receive interval.
        if let Some((queue, serial)) = front {
            if let Some(done) = self.queues.device.sample_completed_on(QueueKind::from(queue)) {
                state.fence_sampled = true;
                state.fence_ready = done >= serial;
            }
        }
        Some(state)
    }

    fn busy(&self) -> bool {
        !self.rinses.is_empty()
            || !self.driver_replies.is_empty()
            || !self.releases.is_empty()
            || self.hosts.values().any(HostQueue::busy)
    }

    fn wake_event(&self) -> Option<Arc<WakeEvent>> { self.wake.clone() }

    fn arm_wake(&mut self) -> bool {
        let Some(wake) = &self.wake else { return false; };
        if !self.notify_enabled { return false; }
        let device = &self.queues.device;
        let notifications = &mut self.notifications;
        let outcome = (|| -> Result<bool> {
            let mut ready = false;
            for (&queue, host) in &self.hosts {
                if let Some(serial) = host.front_serial() {
                    let kind = QueueKind::from(queue);
                    ready |= notifications.arm(Some(queue), serial, device.sample_completed_on(kind), || {
                        device.notify_completion_on(kind, serial, wake.handle())
                    })?;
                }
            }
            // Driver work publishes texture mirrors and APR cache rinses; it has no HostQueue.
            if let Some(serial) = device.driver_front_serial() {
                ready |= notifications.arm(None, serial, device.sample_completed_on(QueueKind::Driver), || {
                    device.notify_completion_on(QueueKind::Driver, serial, wake.handle())
                })?;
            }
            Ok(ready)
        })();
        match outcome {
            Ok(ready) => ready,
            Err(error) => {
                // Registration is an acceleration, never permission to stop checking a queue.
                // Retain the event for input and any earlier successful KMT registrations.
                self.notify_enabled = false;
                crate::diag!("[agc] completion notification failed: {}; using bounded polling", error.message);
                false
            }
        }
    }

    fn cached_windows(&self) -> Arc<CachedWindows> {
        self.queues.residency.cached_windows()
    }

    fn rinse(&mut self, reply: SyncSender<()>) -> Result<()> {
        let serial = Self::queue_rinse(&mut self.queues.device)?;
        self.rinses.push_back((serial, reply));
        Ok(())
    }

    fn release(&mut self, range: GuestRange, reply: SyncSender<bool>) -> Result<()> {
        // A request repeated after its answer timed out: nobody waits for the first one.
        self.releases.retain(|pending| pending.range != range);
        let sparse = self.queues.residency.sparse_registered(range);
        self.releases.push(PendingRelease::new(range, sparse, reply));
        self.frame.set_releasing(self.releases.iter().map(|pending| pending.range));
        self.step_releases()
    }

    fn wait_idle(&mut self) -> Result<()> {
        self.queues.wait_idle()
    }

    fn synchronize(&mut self) -> Result<()> {
        let began = Instant::now();
        let synchronized = (|| {
            let changed = self.sparse.synchronize(&mut self.queues, &*self.arena, &mut self.frame)?;
            for &range in &changed {
                self.surfaces.rendered.forget(range);
            }
            self.frame.refresh_mappings(&mut self.queues, &changed, self.surfaces.rendered)?;
            if self.sparse.deferred {
                return Err(Error::new(ErrorKind::Busy, "native sparse mapping or texture conversion remains pending"));
            }
            Ok(())
        })();
        self.step.synchronize += began.elapsed();
        synchronized
    }

    fn quiesce(&mut self) {
        const RELATIONS: [&str; 8] = ["always", "<", "<=", "==", "!=", ">=", ">", "?"];
        // The keeper's parks end now, not at their time limit.
        self.queues.device.end_parks();
        let mut access = GuestAccess::new(self.arena.clone());
        for look in 1..=QUIESCE_LOOKS {
            self.queues.device.poll();
            let mut batches = Vec::new();
            let mut waits = Vec::new();
            for (&queue, host) in &self.hosts {
                for (serial, buffers) in host.on_gpu(self.queues.device.completed_on(QueueKind::from(queue))) {
                    batches.push(format!("{queue:?} #{serial}"));
                    for stub in buffers {
                        Reach::walk(stub.address, stub.dwords, &mut access, |_, _| {}, |packet| waits.extend(MemoryWait::decode(packet)));
                    }
                }
            }
            if batches.is_empty() {
                crate::diag_flushed!("[agc] process failure: nothing of the title's is on the GPU (look {look})");
                return;
            }
            let ended = Self::end_waits(&waits, &mut access);
            let shown: Vec<String> = ended
                .iter()
                .take(8)
                .map(|(wait, old, new)| format!("0x{:x} {} 0x{:x} (was 0x{old:x}, now 0x{new:x})", wait.address, RELATIONS[wait.function as usize & 7], wait.reference))
                .collect();
            crate::diag_flushed!(
                "[agc] process failure, look {look}: on the GPU {}; {} memory waits, {} words written so that they end{}{}",
                batches.join(", "),
                waits.len(),
                ended.len(),
                if shown.is_empty() { "" } else { ": " },
                shown.join("; ")
            );
            std::thread::sleep(QUIESCE_STEP);
        }
    }

    #[cfg(all(feature = "wddm", target_os = "windows"))]
    fn adapter(&self) -> (u32, i32) {
        let identity = self.queues.device.identity();
        (identity.luid_low, identity.luid_high)
    }

    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    fn adapter(&self) -> (u32, i32) {
        let (major, minor) = self.queues.device.identity().node;
        (major, minor as i32)
    }

    fn close(&mut self) {
        if let Some(profile) = &mut self.profile { profile.report(self.queues.device.take_queue_timings(), true); }
        // Shutdown cancels pending APR and display replies before waiting for graphics, which may wait on APR.
        self.rinses.clear();
        self.releases.clear();
        for (_, reply) in self.driver_replies.drain(..) {
            let _ = reply.send(Err(Error::new(ErrorKind::Shutdown, "the device worker has stopped")));
        }
        self.copies.close();
        self.programs.close();
        // Release all display slots and flush any waiting direct-mode batches (e.g. a Graphics
        // frame deferred on a display slot while Compute batches of the same frame are already
        // on the GPU) before waiting for the hardware queues to go idle.
        self.display.free_all_on_shutdown();
        let _ = self.pump(Instant::now());
        // A backend fence failure quarantines the allocations rather than freeing memory an
        // unconfirmed submission could still fetch.
        if let Err(error) = self.display.drain_on_shutdown(|| self.queues.wait_idle()) {
            crate::diag!("[agc] close fence: {}", error.message);
            return;
        }
        for &queue in self.hosts.keys() {
            self.queues.residency.finish_logical(queue, u64::MAX);
        }
        if let Err(error) = self.queues.residency.trim(&mut self.queues.device, 0) {
            crate::diag!("[agc] close: {}", error.message);
        }
    }

    fn fail(&mut self, error: &Error) {
        crate::diag_flushed!("[agc] device execution failed: {}", error.message);
        for (&queue, host) in &self.hosts {
            crate::diag!("[agc]   {}", host.report(self.queues.device.completed_on(QueueKind::from(queue))));
        }
        crate::diag!(
            "[agc]   Driver: completed #{}, last texture conversion #{}, {} rinses waiting",
            self.queues.device.completed_on(QueueKind::Driver),
            self.frame.conversion_serial(),
            self.rinses.len()
        );
        self.report_position();
        // Before anyone hears of the failure: a thread that does may end the process.
        #[cfg(feature = "capture")]
        if self.snapshot.as_ref().is_some_and(FrameSnapshot::at_failure) {
            if let Err(error) = self.write_snapshot() {
                crate::diag_flushed!("[agc] frame snapshot: {}", error.message);
            }
        }
        self.rinses.clear();
        for (_, reply) in self.driver_replies.drain(..) {
            let _ = reply.send(Err(Error::new(error.kind, error.message.clone())));
        }
        for pending in self.releases.drain(..) {
            let _ = pending.reply.send(false);
        }
        self.programs.close();
    }

    fn present(&mut self, target: Option<NativeTarget>, frame: NativeFrame, reply: SyncSender<Result<()>>) -> Result<()> {
        if self.dump_targets.is_some_and(|at| Instant::now() >= at) {
            self.dump_targets = None;
            self.dump_render_targets();
        }
        let buffer = frame.buffer.map(|desc| self.shown(desc));
        let serial = self.convert(buffer, |display, device, source, targets| {
            display.present_async(device, target, frame, source, targets)
        }).map(Some);
        self.finish_driver(serial, reply)
    }

    fn capture_overlay(&mut self, buffer: Option<DisplayBufferDesc>, reply: SyncSender<Result<()>>) -> Result<()> {
        let serial = self.convert(buffer, |display, device, source, targets| {
            display.capture_overlay_async(device, source, targets)
        });
        self.finish_driver(serial, reply)
    }
}

/// The first wait or retried atomic at or after the command at `at` (at most 256 dwords on, in its
/// buffer), with the value its memory holds now: what a parser that reached `at` waits for.
fn next_wait<A: crate::agc::driver::anyps5::GuestArena + ?Sized>(
    at: u64,
    access: &mut crate::agc::driver::memory::GuestAccess<A>,
    consts: &DeviceConstants,
    display: &DisplayService,
) -> String {
    const DWORDS: u64 = 256;
    let readable = (1..=DWORDS).rev().map(|dwords| dwords * 4).find(|&bytes| at & 3 == 0 && access.accessible(at, bytes, false));
    let Some(bytes) = readable else { return format!("0x{at:x} is not readable guest memory") };
    // SAFETY: verified readable for `bytes`.
    let words = unsafe { std::slice::from_raw_parts(at as *const u32, (bytes / 4) as usize) };
    let value = |access: &mut crate::agc::driver::memory::GuestAccess<A>, va: u64| -> Option<u64> {
        let off = va.checked_sub(consts.display_slots);
        if let Some(off) = off.filter(|&off| off < crate::agc::cmd::DisplaySlot::SLOTS as u64 * crate::agc::cmd::DisplaySlot::BYTES && off % crate::agc::cmd::DisplaySlot::BYTES == crate::agc::cmd::DisplaySlot::STATE) {
            return display.rendering_wait_value((off / crate::agc::cmd::DisplaySlot::BYTES) as usize);
        }
        // SAFETY: read only when `accessible` says so.
        (va & 3 == 0 && access.accessible(va, 8, false)).then(|| unsafe { std::ptr::read_volatile(va as *const u64) })
    };
    let mut i = 0;
    let mut skipped = 0;
    while i < words.len() {
        let header = words[i];
        if header >> 30 != 3 {
            return format!("0x{:x}: not a type-3 packet (0x{header:08x}) after {skipped} packets", at + i as u64 * 4);
        }
        let count = ((header >> 16) & 0x3fff) as usize + 2;
        if i + count > words.len() {
            break;
        }
        let packet = &words[i..i + count];
        let va = at + i as u64 * 4;
        let op = (header >> 8) & 0xff;
        let target = |low: usize| u64::from(packet[low] & !3) | u64::from(packet[low + 1]) << 32;
        match op {
            0x3c if count >= 7 && packet[1] & 0x10 != 0 => {
                let address = target(2);
                return format!("WAIT_REG_MEM @0x{va:x} after {skipped} packets: fn={} addr=0x{address:x} ref=0x{:x} mask=0x{:x} now={:x?}", packet[1] & 7, packet[4], packet[5], value(access, address).map(|v| v & 0xffff_ffff));
            }
            0x93 if count >= 9 && packet[1] & 0x10 != 0 => {
                let address = target(2);
                let reference = u64::from(packet[4]) | u64::from(packet[5]) << 32;
                let mask = u64::from(packet[6]) | u64::from(packet[7]) << 32;
                return format!("WAIT_REG_MEM64 @0x{va:x} after {skipped} packets: fn={} addr=0x{address:x} ref=0x{reference:x} mask=0x{mask:x} now={:x?}", packet[1] & 7, value(access, address));
            }
            0x1e if count >= 9 && (packet[1] >> 8) & 0xf == 1 => {
                let address = u64::from(packet[2]) | u64::from(packet[3]) << 32;
                let compare = u64::from(packet[6]) | u64::from(packet[7]) << 32;
                return format!("ATOMIC_MEM loop @0x{va:x} after {skipped} packets: op=0x{:02x} addr=0x{address:x} cmp=0x{compare:x} now={:x?}", packet[1] & 0x7f, value(access, address));
            }
            _ => {}
        }
        skipped += 1;
        i += count;
    }
    format!("no wait in the {} dwords from 0x{at:x} ({skipped} packets)", words.len())
}

/// A guest range a stall report names: what it is, its address and its dwords.
struct GuestView {
    what: String,
    address: u64,
    dwords: u64,
}

/// Prints the command words of guest memory `[from, to)`, eight to a line, for a stall report:
/// the host packets the title's record calls wrote there, and what those packets name in guest
/// memory: the arguments of indirect draws (SET_BASE), the register tables the title's own
/// LOAD_SH_REG_INDEX loads, and what register pairs of those tables point to. Returns the ranges
/// named.
fn dump_command_words<A: crate::agc::driver::anyps5::GuestArena + ?Sized>(from: u64, to: u64, access: &mut crate::agc::driver::memory::GuestAccess<A>) -> Vec<GuestView> {
    const SET_BASE: u32 = 0xc002_1100;
    const LOAD_SH_REG_INDEX: u32 = 0xc003_6300;
    /// Dwords printed of what a register pair points to.
    const POINTED_DWORDS: u64 = 16;
    let mut named = Vec::new();
    let bytes = to.saturating_sub(from) & !3;
    if bytes == 0 || !access.accessible(from, bytes, false) {
        crate::diag!("[agc]   words 0x{from:x}..0x{to:x}: not readable guest memory");
        return named;
    }
    // SAFETY: verified readable for `bytes`.
    let words = unsafe { std::slice::from_raw_parts(from as *const u32, (bytes / 4) as usize) };
    for (row, line) in words.chunks(8).enumerate() {
        let text: Vec<String> = line.iter().map(|word| format!("{word:08x}")).collect();
        crate::diag!("[agc]   words 0x{:x}: {}", from + row as u64 * 32, text.join(" "));
    }
    let mut read = |what: String, address: u64, dwords: u64| -> Option<Vec<u32>> {
        if address & 3 != 0 || dwords == 0 || !access.accessible(address, dwords * 4, false) {
            return None;
        }
        // SAFETY: verified readable for `dwords` dwords.
        let data = unsafe { std::slice::from_raw_parts(address as *const u32, dwords as usize) }.to_vec();
        let text: Vec<String> = data.iter().map(|word| format!("{word:08x}")).collect();
        crate::diag!("[agc]   {what} 0x{address:x}: {}", text.join(" "));
        named.push(GuestView { what, address, dwords });
        Some(data)
    };
    let address = |low: u32, high: u32| u64::from(low) | u64::from(high) << 32;
    for (index, window) in words.windows(5).enumerate() {
        let at = from + index as u64 * 4;
        if window[0] == SET_BASE {
            read(format!("base {} set at 0x{at:x}:", window[1]), address(window[2], window[3]), 8);
        } else if window[0] & !3 == LOAD_SH_REG_INDEX {
            let Some(pairs) = read(format!("register pairs loaded at 0x{at:x}:"), address(window[1] & !3, window[2]), u64::from(window[4].min(32)) * 2) else { continue };
            // Two registers in a row holding the halves of a guest address: a table of resources.
            for pair in pairs.chunks_exact(2).collect::<Vec<_>>().windows(2) {
                let (low, high) = (pair[0], pair[1]);
                if high[0] == low[0] + 1 && (1..=0xff).contains(&high[1]) && low[1] & 3 == 0 {
                    read(format!("registers 0x{:x}, 0x{:x} loaded at 0x{at:x} point to", low[0], high[0]), address(low[1], high[1]), POINTED_DWORDS);
                }
            }
        }
    }
    named
}

fn dump_hung_waits<A: crate::agc::driver::anyps5::GuestArena + ?Sized>(
    queue: Queue,
    root: Stub,
    access: &mut crate::agc::driver::memory::GuestAccess<A>,
    consts: &DeviceConstants,
    display: &DisplayService,
) {
    let is_display_state = |va: u64| -> Option<usize> {
        let off = va.checked_sub(consts.display_slots)?;
        let bytes = crate::agc::cmd::DisplaySlot::BYTES;
        if off < crate::agc::cmd::DisplaySlot::SLOTS as u64 * bytes
            && off % bytes == crate::agc::cmd::DisplaySlot::STATE
        {
            Some((off / bytes) as usize)
        } else {
            None
        }
    };
    let read_u64 = |access: &mut crate::agc::driver::memory::GuestAccess<A>, va: u64| -> Option<u64> {
        if let Some(slot) = is_display_state(va) {
            return display.rendering_wait_value(slot);
        }
        if va & 3 != 0 || !access.accessible(va, 8, false) {
            return None;
        }
        // SAFETY: verified readable by `GuestAccess::accessible`.
        Some(unsafe { std::ptr::read_volatile(va as *const u64) })
    };
    let eval = |func: u32, actual: u64, reference: u64, mask: u64| -> bool {
        let lhs = actual & mask;
        match func {
            0 => true,
            1 => lhs < reference,
            2 => lhs <= reference,
            3 => lhs == reference,
            4 => lhs != reference,
            5 => lhs >= reference,
            6 => lhs > reference,
            _ => true,
        }
    };
    let mut stack = vec![(root.address, root.dwords, 0u8)];
    let mut visited = 0usize;
    let mut total_waits = 0usize;
    let mut unsatisfied = 0usize;
    let mut total_atomics = 0usize;
    while let Some((base, dwords, depth)) = stack.pop() {
        if depth > 4 || visited > 512 || dwords == 0 {
            continue;
        }
        visited += 1;
        let bytes = u64::from(dwords).saturating_mul(4);
        if base == 0 || base & 3 != 0 || !access.accessible(base, bytes, false) {
            continue;
        }
        // SAFETY: verified readable for `bytes`.
        let slice = unsafe { std::slice::from_raw_parts(base as *const u32, dwords as usize) };
        let mut i = 0usize;
        while i < slice.len() {
            let header = slice[i];
            if header >> 30 != 3 {
                break;
            }
            let count = (((header >> 16) & 0x3fff) as usize) + 2;
            let op = (header >> 8) & 0xff;
            if i + count > slice.len() {
                break;
            }
            let pkt = &slice[i..i + count];
            let pkt_va = base + (i as u64) * 4;
            match op {
                0x3f if count >= 4 => {
                    let target = u64::from(pkt[1] & !3) | (u64::from(pkt[2]) << 32);
                    let target_dw = pkt[3] & 0x000f_ffff;
                    stack.push((target, target_dw, depth + 1));
                }
                0x3c if count >= 7 && (pkt[1] & 0x10) != 0 => {
                    total_waits += 1;
                    let func = pkt[1] & 7;
                    let addr = u64::from(pkt[2] & !3) | (u64::from(pkt[3]) << 32);
                    let reference = u64::from(pkt[4]);
                    let mask = u64::from(pkt[5]);
                    let actual = read_u64(access, addr).map(|v| v & 0xffff_ffff);
                    let sat = actual.is_some_and(|v| eval(func, v, reference, mask));
                    if !sat && unsatisfied < 16 {
                        unsatisfied += 1;
                        crate::diag!(
                            "[agc]   hang-wait32 {queue:?} @0x{pkt_va:x} (d={depth}): fn={func} addr=0x{addr:x} ref=0x{reference:x} mask=0x{mask:x} actual={actual:#x?}"
                        );
                    }
                }
                0x93 if count >= 9 && (pkt[1] & 0x10) != 0 => {
                    total_waits += 1;
                    let func = pkt[1] & 7;
                    let addr = u64::from(pkt[2] & !3) | (u64::from(pkt[3]) << 32);
                    let reference = u64::from(pkt[4]) | (u64::from(pkt[5]) << 32);
                    let mask = u64::from(pkt[6]) | (u64::from(pkt[7]) << 32);
                    let actual = read_u64(access, addr);
                    let sat = actual.is_some_and(|v| eval(func, v, reference, mask));
                    if !sat && unsatisfied < 16 {
                        unsatisfied += 1;
                        crate::diag!(
                            "[agc]   hang-wait64 {queue:?} @0x{pkt_va:x} (d={depth}): fn={func} addr=0x{addr:x} ref=0x{reference:x} mask=0x{mask:x} actual={actual:#x?}"
                        );
                    }
                }
                0x1e if count >= 9 => {
                    total_atomics += 1;
                    let cmd = (pkt[1] >> 8) & 0xf;
                    let atomic_op = pkt[1] & 0x7f;
                    let addr = u64::from(pkt[2]) | (u64::from(pkt[3]) << 32);
                    let cmp = u64::from(pkt[6]) | (u64::from(pkt[7]) << 32);
                    let actual = read_u64(access, addr);
                    if cmd == 1 && unsatisfied < 16 {
                        let is_display = is_display_state(addr).is_some();
                        if is_display || actual.is_none_or(|v| (v as u32) != (cmp as u32)) {
                            unsatisfied += 1;
                            crate::diag!(
                                "[agc]   hang-atomic {queue:?} @0x{pkt_va:x} (d={depth}): op=0x{atomic_op:02x} cmd={cmd} addr=0x{addr:x} cmp=0x{cmp:x} actual={actual:#x?} display={is_display}"
                            );
                        }
                    }
                }
                _ => {}
            }
            i += count;
        }
    }
    crate::diag!(
        "[agc]   hang-scan {queue:?}: visited={visited} IBs, waits={total_waits}, atomics={total_atomics}, unsatisfied={unsatisfied}"
    );
}

/// The guest's sparse mappings as the device applied them: registered ranges in address order,
/// each resident or a hole.
#[derive(Default)]
struct SparseMappings {
    applied: Vec<GuestSparseRange>,
    generation: u64,
    synchronized: bool,
    /// A change was left for later because the GPU may still read the memory it unmaps.
    deferred: bool,
}

/// What a guest address is among the sparse ranges.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SparseState {
    Unregistered,
    Hole,
    Resident,
}

impl SparseMappings {
    fn snapshot(arena: &dyn GuestArena) -> (Vec<GuestSparseRange>, u64) {
        let mut ranges = Vec::new();
        loop {
            let (count, generation) = arena.sparse_ranges(&mut ranges);
            if count <= ranges.len() {
                ranges.truncate(count);
                ranges.sort_unstable_by_key(|range| range.address);
                return (ranges, generation);
            }
            ranges.resize(count, GuestSparseRange::default());
        }
    }

    /// The state at `at` in sorted, disjoint `ranges`; `cursor` only moves forward, so a walk in
    /// address order is linear.
    fn state_at(ranges: &[GuestSparseRange], cursor: &mut usize, at: usize) -> SparseState {
        while ranges.get(*cursor).is_some_and(|range| range.address + range.bytes <= at) {
            *cursor += 1;
        }
        match ranges.get(*cursor) {
            Some(range) if range.address <= at && range.resident != 0 => SparseState::Resident,
            Some(range) if range.address <= at => SparseState::Hole,
            _ => SparseState::Unregistered,
        }
    }

    /// The registered parts of `old` and `new` in address order, each with its state in both:
    /// O(old + new) work and no device call.
    fn transitions(old: &[GuestSparseRange], new: &[GuestSparseRange]) -> Vec<(GuestRange, SparseState, SparseState)> {
        let mut points: Vec<usize> = old.iter().chain(new).flat_map(|range| [range.address, range.address + range.bytes]).collect();
        points.sort_unstable();
        points.dedup();
        let (mut in_old, mut in_new) = (0, 0);
        let mut parts: Vec<(GuestRange, SparseState, SparseState)> = Vec::new();
        for pair in points.windows(2) {
            let (at, end) = (pair[0], pair[1]);
            let states = (Self::state_at(old, &mut in_old, at), Self::state_at(new, &mut in_new, at));
            if states == (SparseState::Unregistered, SparseState::Unregistered) {
                continue;
            }
            match parts.last_mut() {
                Some((range, before, after)) if (*before, *after) == states && range.end() == at as u64 => range.bytes += (end - at) as u64,
                _ => parts.push((GuestRange::new(at as u64, (end - at) as u64), states.0, states.1)),
            }
        }
        parts
    }

    /// Moves `range` from `old` to `new`: false when residency could not make the change now
    /// (`Busy`), so that it stays as it was until a later synchronization. An unmap does not wait
    /// for the batches that may read the memory: the guest changes a PRT mapping only once its GPU
    /// work is done with it (D153).
    fn change(queues: &mut LiveQueues, range: GuestRange, old: SparseState, new: SparseState) -> Result<bool> {
        let changed = (|| {
            if old == SparseState::Unregistered {
                queues.residency.sparse_reserve(&mut queues.device, range, true)?;
            }
            match new {
                SparseState::Unregistered => queues.residency.sparse_reserve(&mut queues.device, range, false),
                SparseState::Resident => queues.residency.sparse_bind(&mut queues.device, range),
                SparseState::Hole if old == SparseState::Resident => queues.residency.sparse_unbind(&mut queues.device, range),
                SparseState::Hole => Ok(()),
            }
        })();
        match changed {
            Ok(()) => Ok(true),
            Err(error) if error.kind == ErrorKind::Busy => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// The parts of `range` that lie in resident ranges as applied, in address order: O(log n +
    /// the ranges it meets).
    fn resident_parts(&self, range: GuestRange) -> Vec<GuestRange> {
        let (start, end) = (range.address as usize, range.end() as usize);
        let first = self.applied.partition_point(|applied| applied.address + applied.bytes <= start);
        self.applied[first..]
            .iter()
            .take_while(|applied| applied.address < end)
            .filter(|applied| applied.resident != 0)
            .map(|applied| {
                let (from, to) = (applied.address.max(start), (applied.address + applied.bytes).min(end));
                GuestRange::new(from as u64, (to - from) as u64)
            })
            .collect()
    }

    /// Applies what changed in the guest's sparse mappings since the last time (D150): only the
    /// parts registered, unregistered, bound or unbound, and the pages whose import a release took
    /// while they stayed resident. Unchanged ranges cost nothing; nothing changed costs one look
    /// at libc's generation. A part the GPU may still read is left as it was and tried again at
    /// the next synchronization. Returns the ranges whose memory changed.
    fn synchronize(&mut self, queues: &mut LiveQueues, arena: &dyn GuestArena, frame: &mut FrameBoundary) -> Result<Vec<GuestRange>> {
        let (_, generation) = arena.sparse_ranges(&mut []);
        let mut changed = Vec::new();
        if !self.synchronized || self.deferred || generation != self.generation {
            let (latest, generation) = Self::snapshot(arena);
            let mut parts = Vec::new();
            let mut deferred = false;
            for (range, old, new) in Self::transitions(&self.applied, &latest) {
                let ready = if old == new { true } else {
                    match frame.preflight_forget(queues, &[range]) {
                        Ok(()) => true,
                        Err(error) if error.kind == ErrorKind::Busy => false,
                        Err(error) => return Err(error),
                    }
                };
                let done = old == new || (ready && Self::change(queues, range, old, new)?);
                if old != new && done {
                    frame.forget(queues, &[range])?;
                    changed.push(range);
                }
                deferred |= !done;
                parts.push((range, if done { new } else { old }));
            }
            let mut applied: Vec<GuestSparseRange> = Vec::new();
            for (range, state) in parts.into_iter().filter(|&(_, state)| state != SparseState::Unregistered) {
                let resident = u32::from(state == SparseState::Resident);
                match applied.last_mut() {
                    Some(last) if last.address + last.bytes == range.address as usize && last.resident == resident => last.bytes += range.bytes as usize,
                    _ => applied.push(GuestSparseRange { address: range.address as usize, bytes: range.bytes as usize, resident, reserved: 0 }),
                }
            }
            *self = Self { applied, generation, synchronized: true, deferred };
        }
        if queues.residency.sparse_lost() {
            changed.extend(queues.residency.bind_lost_sparse(&mut queues.device, |range| self.resident_parts(range))?);
            self.deferred |= queues.residency.sparse_lost();
        }
        Ok(changed)
    }
}
