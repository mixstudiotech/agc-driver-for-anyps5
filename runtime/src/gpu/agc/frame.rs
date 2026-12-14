//! Resource work at the delivered-flip boundary (PLAN §11.4, §13.2).

#[path = "surface/textures.rs"]
mod textures;

use self::textures::{ImageView, TextureCopy, TextureKernel};
use super::{image_reports::ImageReports, surface::{Rendered, RenderedImages}};
use crate::backend::{
    platform::{Buffer, Device},
    va, QueueKind,
};
use crate::gpu::packets::{gcr, PacketStream};
use crate::residency::GuestRange;
use crate::scheduler::gpu::LiveQueues;
use crate::{Error, ErrorKind, Result};
use shader::{
    descriptors::HostDescriptors,
    image_reports::{hash, REPORT_SLOTS},
    TargetIsa,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::time::{Duration, Instant};

/// A texture with mirror pages of its own. A generation is set after its copy queues.
struct Converted {
    texture: TextureCopy,
    generation: Option<u64>,
    dirty: PageSpans,
    /// The write watch found a rewrite. A new descriptor can arrive after this frame.
    rewritten: bool,
    /// Only hashes installed by this copy. Their total count is bounded by the known table.
    known: Vec<u32>,
    /// The flip count at the copy's last report, or at its making: a copy reported lately is in
    /// use, and the probe passes it by (B113).
    reported: u64,
    /// The flip count at which the probe took the copy's marks, until a report names it again.
    probed: Option<u64>,
}

/// Executed shader image stores are distinct from CB bindings and texture reads. In particular,
/// publishing one must not attach a private texture mirror over its freshly written pixels.
struct WrittenImage {
    image: Rendered,
    generation: u64,
    known: Vec<u32>,
    known_written: Vec<u32>,
}

/// Snapshot proving that every tracked image in `written` and `converted` was armed, detached
/// (for converted), and clean at these generations. While all four counters stay equal, flip
/// boundaries skip per-image write-watch polling in O(1).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct CleanCheck {
    clean_epoch: u64,
    write_generation: u64,
    mirror_generation: u64,
    mapping_generation: u64,
}

/// The device thread's texture copies and their Driver-queue dependency.
pub struct FrameBoundary {
    host: HostDescriptors,
    reports: ImageReports,
    kernel: TextureKernel,
    converted: BTreeMap<u64, Converted>,
    copy_spans: BTreeMap<u64, (u64, u64)>,
    rendered_generation: u64,
    render_targets: PageSpans,
    /// Read marks of render targets and of views over their memory, by base. They stay while
    /// the memory does: only a release or remap ([`Self::forget`]) or a texture copy taking the
    /// pages over ([`Self::drop_marks_under`]) drops them, not the registry's momentary state,
    /// which Yotei changes several times a frame (B99; D121).
    known_rendered: BTreeMap<u64, Vec<u32>>,
    /// Known-writer marks of written images a render target took over, by base: kept like
    /// [`Self::known_rendered`], so that their programs do not report them again (B105, D121).
    written_rendered: BTreeMap<u64, Vec<u32>>,
    /// Known-writer marks of written images the runtime does not register, by base: their
    /// memory is not write-watched or not imported, or the registry is full. They are known all
    /// the same until their memory goes: a report costs every wave that writes the image a drain
    /// of its stores and an atomic on one slot (B105).
    kept_written: BTreeMap<u64, Vec<u32>>,
    /// Drops logged so far ([`Self::dropped`]): the first few name their base.
    drops_logged: u32,
    /// Textures no copy could be made of, by base, with the marks that keep their programs
    /// from reporting them again: their source was not all mapped. They are judged again when
    /// the guest's mappings change, not every frame.
    deferred: BTreeMap<u64, Vec<u32>>,
    /// The guest mapping generation `deferred` was judged at.
    deferred_mapping: u64,
    flips: u64,
    conversion_serial: u64,
    waited: Vec<QueueKind>,
    stats: FrameStats,
    written: BTreeMap<u64, WrittenImage>,
    image_writes: bool,
    trace_image_writes: bool,
    clean_check: Option<CleanCheck>,
    releasing: PageSpans,
    /// Copies whose range changed since the last [`Self::sync_rendered`] (grown with their
    /// mappings, or taken over by a rewritten view): their new pages were not checked against the
    /// render targets.
    reshaped: Vec<u64>,
    /// Written images registered or changed since the last [`Self::sync_rendered`].
    written_since_sync: Vec<u64>,
    /// Copies the probe found out of use ([`Self::probe`]): they keep their mirror pages, which
    /// still hold the texture, but no marks, no place among the copies in use, and no write
    /// watch. A report brings one back; the alias gets the pages back once no queued work holds
    /// them ([`Self::reclaim`]).
    retired: BTreeSet<u64>,
    /// Copies whose marks the probe took, with the flip count it did so at, oldest first. An
    /// entry whose copy was reported or removed since is passed over.
    probes: VecDeque<(u64, u64)>,
    /// The base of the copy the probe looked at last: it goes round the copies in address order.
    hand: u64,
}

impl FrameBoundary {
    /// Copies in use the probe keeps the registry to ([`Self::probe`]). They bound the known
    /// marks, of which more find no room in their bucket the more there are, and the write
    /// watch's walk (B113).
    const COPIES: usize = 4096;
    /// Copies in use past which a texture gets none: the probe has fallen that far behind.
    const MOST_COPIES: usize = 4 * Self::COPIES;
    /// Copies the probe takes the marks of in one boundary at most: those still in use are
    /// reported by the next frame, every wave that reads them once.
    const PROBES: usize = 64;
    /// Copies the probe looks at in one boundary at most, to find those.
    const PROBE_STEPS: usize = 8 * Self::PROBES;
    /// Flips a probed copy goes without a report before it retires: frames queued before its
    /// marks went may still be on the GPU.
    const PROBE_FLIPS: u64 = 4;

    /// Opens the conversion resources. The Driver queue is opened and kept warm by WarmQueues.
    pub fn new(device: &mut Device, isa: TargetIsa, reports: ImageReports) -> Result<Self> {
        let host = HostDescriptors::for_target(isa)
            .ok_or_else(|| Error::unsupported("frame boundary needs a host descriptor layout"))?;
        Ok(Self {
            host,
            reports,
            kernel: TextureKernel::new(device, isa)?,
            converted: BTreeMap::new(),
            copy_spans: BTreeMap::new(),
            rendered_generation: 0,
            render_targets: PageSpans::default(),
            known_rendered: BTreeMap::new(),
            written_rendered: BTreeMap::new(),
            kept_written: BTreeMap::new(),
            drops_logged: 0,
            deferred: BTreeMap::new(),
            deferred_mapping: 0,
            flips: 0,
            conversion_serial: 0,
            waited: Vec::new(),
            stats: FrameStats::default(),
            written: BTreeMap::new(),
            image_writes: std::env::var("APS5_AGC_IMAGE_WRITES").as_deref() != Ok("0"),
            trace_image_writes: std::env::var("APS5_AGC_TRACE_IMAGE_WRITES").as_deref() == Ok("1"),
            clean_check: None,
            releasing: PageSpans::default(),
            reshaped: Vec::new(),
            written_since_sync: Vec::new(),
            retired: BTreeSet::new(),
            probes: VecDeque::new(),
            hand: 0,
        })
    }

    fn clean_check_valid(&self, queues: &LiveQueues) -> bool {
        let Some(snap) = self.clean_check else { return false; };
        queues.residency.clean_write_generation() == Some(snap.clean_epoch)
            && queues.residency.write_generation() == snap.write_generation
            && queues.residency.mirror_generation() == snap.mirror_generation
            && queues.residency.mapping_generation() == snap.mapping_generation
    }

    fn remove_written(&mut self, base: u64) {
        if let Some(entry) = self.written.remove(&base) {
            self.clean_check = None;
            for hash in entry.known { self.reports.forget(hash); }
            for hash in entry.known_written { self.reports.forget_written(hash); }
        }
    }

    /// Drain after retirement and before the next batch, and before a prioritized
    /// presentation task. A read/conversion report can never enter this registry.
    pub fn observe_image_writes(&mut self, queues: &mut LiveQueues) -> Result<usize> {
        let reports = self.reports.take_written();
        if !self.image_writes { return Ok(0); }
        self.stats.writes += reports.len() as u64;
        let mut published = 0;
        for words in reports {
            let hash = hash(&words);
            let Some(view) = ImageView::decode(words) else {
                self.reports.remember_written(hash);
                continue;
            };
            if view.samples_in_place(self.host) {
                self.reports.remember_written(hash);
                continue;
            }
            let image = match view.written_layout(self.host) {
                Ok(image) => image,
                Err(error) => {
                    super::state_report_once(&format!("image writer: {}", error.message), 72);
                    self.reports.remember_written(hash);
                    continue;
                }
            };
            let range = GuestRange::new(view.base, image.bytes);
            if queues.residency.guest_backings(range.address, range.bytes).is_none() {
                self.keep_known(view.base, hash);
                continue;
            }
            if let Some(previous) = self.written.get(&view.base) {
                if !queues.residency.unchanged_since(range.address, range.bytes, previous.generation)? {
                    self.dropped(Drop::CpuAtReport, view.base);
                    self.remove_written(view.base);
                    // A pending report has no CPU timestamp: after a CPU rewrite it cannot
                    // establish a later GPU producer. A subsequent execution can report again.
                    continue;
                }
            }
            let generation = queues.residency.collect_writes(range.address, range.bytes)?;
            if generation == 0 {
                self.keep_known(view.base, hash);
                continue;
            }
            if self.written.len() >= REPORT_SLOTS as usize && !self.written.contains_key(&view.base) {
                super::state_report_once("image writer layout registry is full", 72);
                self.keep_known(view.base, hash);
                continue;
            }
            if self.trace_image_writes && self.written.get(&view.base).is_none_or(|old| old.image != image) {
                crate::diag!("[agc-image-write] guest={:#x} host={:#x} sw={} xor={} extent={}x{} bytes={} cpu_generation={generation}",
                    view.base, va::mirror(view.base), image.host.swizzle_mode, image.host.pipe_bank_xor,
                    image.host.width, image.host.height, image.bytes);
            }
            let entry = self.written.entry(view.base).or_insert_with(|| WrittenImage {
                image,
                generation,
                known: Vec::new(),
                known_written: Vec::new(),
            });
            entry.image = image;
            entry.generation = generation;
            self.clean_check = None;
            self.written_since_sync.push(view.base);
            if self.reports.remember_written(hash) {
                entry.known_written.push(hash);
            }
            published += 1;
        }
        Ok(published)
    }

    /// A texture copy now holds the mirror pages of `ranges`: images based in them that were
    /// known as render-target memory are sampled through the copy from now on, so their
    /// programs report them again (D121).
    fn drop_marks_under(&mut self, ranges: &[GuestRange]) {
        for &range in ranges {
            let read: Vec<u64> = self.known_rendered.range(range.address..range.end()).map(|(&base, _)| base).collect();
            for base in read {
                if let Some(hashes) = self.known_rendered.remove(&base) {
                    self.dropped(Drop::CopyTookOver, base);
                    for hash in hashes { self.reports.forget(hash); }
                }
            }
            let written: Vec<u64> = self.written_rendered.range(range.address..range.end()).map(|(&base, _)| base).collect();
            for base in written {
                if let Some(hashes) = self.written_rendered.remove(&base) {
                    self.dropped(Drop::CopyTookOver, base);
                    for hash in hashes { self.reports.forget_written(hash); }
                }
            }
        }
    }

    /// Counts a drop of the marks of the image at `base`, and names the first few.
    fn dropped(&mut self, why: Drop, base: u64) {
        self.stats.dropped[why as usize] += 1;
        if self.drops_logged < 32 {
            self.drops_logged += 1;
            crate::diag!("[agc] frame boundary: marks of 0x{base:x} dropped: {}", Drop::NAMES[why as usize]);
        }
    }

    /// Marks the written image at `base` known without registering it ([`Self::kept_written`]).
    fn keep_known(&mut self, base: u64, hash: u32) {
        if self.reports.remember_written(hash) {
            self.kept_written.entry(base).or_default().push(hash);
            self.stats.kept += 1;
        }
    }

    /// A later CPU rewrite uses the registered guest layout again. Check it at consumption,
    /// rather than inferring a producer from the existence of a descriptor or CPU allocation.
    pub fn written_display_layout(&mut self, desc: crate::present::DisplayBufferDesc, queues: &mut LiveQueues) -> Result<Option<Rendered>> {
        let Some(entry) = self.written.get(&desc.address) else { return Ok(None); };
        let image = entry.image;
        if !queues.residency.unchanged_since(desc.address, image.bytes, entry.generation)? {
            self.remove_written(desc.address);
            self.reports.discard(|words| ImageView::decode(words).is_some_and(|view| view.base == desc.address));
            if self.trace_image_writes { crate::diag!("[agc-image-write] guest={:#x} invalidated by CPU writes", desc.address); }
            return Ok(None);
        }
        // The native display kernel currently consumes 32-bit, non-volume mip-zero images.
        Ok((image.host.width == desc.width && image.host.height == desc.height
            && image.host.bytes_per_element == 4 && !image.host.volume
            && image.host.fragments <= 1 && image.host.mip_levels == 1
            && image.host.layers == 1 && image.host.depth == 1).then_some(image))
    }

    fn invalidate_cpu_written_images(&mut self, queues: &mut LiveQueues) -> Result<()> {
        let mut stale = Vec::new();
        for (&base, entry) in &self.written {
            if !queues.residency.unchanged_since(base, entry.image.bytes, entry.generation)? { stale.push(base); }
        }
        for base in stale {
            self.dropped(Drop::CpuAtBoundary, base);
            self.remove_written(base);
            self.reports.discard(|words| ImageView::decode(words).is_some_and(|view| view.base == base));
            if self.trace_image_writes { crate::diag!("[agc-image-write] guest={base:#x} invalidated by CPU writes"); }
        }
        Ok(())
    }

    /// Every guest batch holds the table that its translations can write.
    /// The Driver-queue serial of the last conversion batch, 0 before the first.
    pub fn conversion_serial(&self) -> u64 {
        self.conversion_serial
    }

    pub fn report_buffer(&self) -> &Buffer {
        self.reports.buffer()
    }

    /// Coalesces flips delivered since the last boundary. Returns the serial, if it sent
    /// a conversion batch. A full Driver queue leaves the reports and flip count pending.
    pub fn poll(
        &mut self,
        flips: u64,
        rendered: &RenderedImages,
        queues: &mut LiveQueues,
    ) -> Result<Option<u64>> {
        if flips <= self.flips || !queues.device.can_queue_host_on(QueueKind::Driver) {
            return Ok(None);
        }
        let started = Instant::now();
        let epoch_before = queues.residency.clean_write_generation();
        if !self.clean_check_valid(queues) {
            self.invalidate_cpu_written_images(queues)?;
        }
        self.observe_image_writes(queues)?;
        match self.sync_rendered(rendered, queues) {
            Ok(()) => {}
            Err(error) if error.kind == ErrorKind::Busy => return Ok(None),
            Err(error) => return Err(error),
        }

        let mut refresh = BTreeMap::new();
        if !self.clean_check_valid(queues) {
            let mut all_clean = epoch_before.is_some();
            for (&base, entry) in &mut self.converted {
                // A retired copy is checked when a report brings it back.
                if self.written.contains_key(&base) || self.retired.contains(&base) { continue; }
                let live = &entry.texture.live;
                if live.0.is_empty() { continue; }
                let tracked = entry
                    .generation
                    .filter(|&generation| generation != 0)
                    .filter(|_| live.0.iter().all(|&part| queues.residency.mirror_detached(part)));
                if let Some(generation) = tracked {
                    let written = match queues.residency.written_since(&live.0, generation)? {
                        Some((next, written)) => {
                            entry.generation = Some(next);
                            PageSpans::exact(written)
                        }
                        None => {
                            let mut changed = Vec::new();
                            for &part in &live.0 {
                                if !queues.residency.unchanged_since(part.address, part.bytes, generation)? { changed.push(part); }
                            }
                            PageSpans::exact(changed)
                        }
                    };
                    if !written.0.is_empty() {
                        entry.rewritten = true;
                        entry.dirty.extend(&entry.texture.dirty_pages(&written));
                    }
                    if entry.dirty.0.is_empty() {
                        all_clean &= live.0.iter().all(|part| queues.residency.is_range_clean(part.address, part.bytes));
                        continue;
                    }
                }
                all_clean = false;
                refresh.insert(base, tracked.is_some());
            }
            if all_clean {
                for (&base, entry) in &self.written {
                    if entry.generation == 0
                        || !queues.residency.is_range_clean(base, entry.image.bytes)
                    {
                        all_clean = false;
                        break;
                    }
                }
            }
            self.clean_check = if all_clean && refresh.is_empty() {
                epoch_before
                    .filter(|&e0| queues.residency.clean_write_generation() == Some(e0))
                    .map(|clean_epoch| CleanCheck {
                        clean_epoch,
                        write_generation: queues.residency.write_generation(),
                        mirror_generation: queues.residency.mirror_generation(),
                        mapping_generation: queues.residency.mapping_generation(),
                    })
            } else {
                None
            };
        }

        // Mappings changed: a texture that could not be copied may be whole now. Without its
        // marks its programs report it once more.
        let mapping = queues.residency.mapping_generation();
        if mapping != self.deferred_mapping {
            for hash in std::mem::take(&mut self.deferred).into_values().flatten() {
                self.reports.forget(hash);
            }
            // And a chain copied in part may have more levels mapped now: its views need not
            // change for the title to sample them.
            let partial: Vec<u64> = self.converted.iter().filter(|(_, entry)| entry.texture.is_partial()).map(|(&base, _)| base).collect();
            for base in partial {
                let entry = &self.converted[&base];
                let grown = match Self::mapped_more(queues, &entry.texture) {
                    Ok(Some(grown)) if !self.overlaps_copy(grown.range, Some(base)) => grown,
                    Ok(_) => continue,
                    Err(error) => {
                        super::state_report_once(&format!("frame boundary: {}", error.message), 71);
                        continue;
                    }
                };
                self.stats.grown += 1;
                let added = grown.live.not_in(&entry.texture.live);
                queues.residency.transfer_mirror(entry.texture.range, grown.range);
                let entry = self.converted.get_mut(&base).expect("listed above");
                entry.dirty = entry.dirty.intersection(&grown.live);
                entry.dirty.extend(&added);
                self.replace_texture(base, grown);
                self.clean_check = None;
                self.reshaped.push(base);
                refresh.entry(base).or_insert(false);
            }
            self.deferred_mapping = mapping;
        }
        let reports = self.reports.take();
        self.stats.reports += reports.len() as u64;
        let mut marks = Vec::new();
        let mut discovered = Vec::new();
        let mut uncopied = Vec::new();
        for words in reports {
            let hash = hash(&words);
            // Reported although the runtime had marked it known: its wave read the bucket
            // from a cache older than the mark.
            self.stats.unseen_marks += u64::from(self.reports.knows(hash));
            let Some(view) = ImageView::decode(words) else {
                self.stats.left(Reported::Undecoded);
                self.stats.unmarked += u64::from(!self.reports.remember(&words));
                continue;
            };
            if view.samples_in_place(self.host) {
                self.stats.left(Reported::InPlace);
                self.stats.unmarked += u64::from(!self.reports.remember(&words));
                continue;
            }
            if let Some(entry) = self.written.get_mut(&view.base) {
                self.stats.left(Reported::Written);
                if self.reports.remember(&words) {
                    entry.known.push(hash);
                } else {
                    self.stats.unmarked += 1;
                }
                continue;
            }
            if rendered.get(view.base).is_some() {
                self.stats.left(Reported::Rendered);
                if self.reports.remember(&words) {
                    self.known_rendered.entry(view.base).or_default().push(hash);
                } else {
                    self.stats.unmarked += 1;
                }
                continue;
            }
            let texture = match view.copy(self.host).and_then(|texture| Self::mapped(queues, texture)) {
                Ok(texture) => texture,
                Err(error) => {
                    super::state_report_once(&format!("frame boundary: {}", error.message), 71);
                    self.stats.left(Reported::Uncopyable);
                    self.stats.unmarked += u64::from(!self.reports.remember(&words));
                    continue;
                }
            };
            let range = texture.range;
            if self.render_targets.overlaps(PageSpans::pages(range)) {
                super::state_report_once(&format!("frame boundary: a view over render target pages is not a registered target and is sampled as it lies: {}", view.describe()), 72);
                self.stats.left(Reported::TargetPages);
                if self.reports.remember(&words) {
                    self.known_rendered.entry(view.base).or_default().push(hash);
                } else {
                    self.stats.unmarked += 1;
                }
                continue;
            }
            let base = range.address;
            if self.converted.get(&base).is_some_and(|entry| entry.texture.live.0.is_empty()) {
                self.remove_copy(base);
                self.retired.remove(&base);
            }
            if self.converted.contains_key(&base) {
                // Its memory is read: the copy is in use.
                self.note_use(queues, base, flips, &mut refresh)?;
            }
            if let Some(entry) = self.converted.get(&base) {
                if !entry.texture.covers(&texture)
                    && !texture.live.0.iter().any(|&part| entry.texture.live.overlaps(part))
                {
                    return Err(Error::unsupported("distinct live sparse texture layouts sharing one base require separate native views"));
                }
                if entry.texture.covers(&texture) {
                    self.stats.left(Reported::Copied);
                    marks.push((base, hash, words));
                } else if let Some(layers) = texture.covers(&entry.texture).then(|| self.layer_copies(&texture, Some(base))).flatten() {
                    // More levels of the chain are mapped than its copy holds, or more layers
                    // are sampled than views of single layers were: the copy grows over them.
                    self.stats.left(Reported::Grown);
                    let old = entry.texture.range;
                    self.merge_copies(queues, &layers, range, &mut refresh, &mut discovered);
                    queues.residency.transfer_mirror(old, range);
                    let entry = self.converted.get_mut(&base).expect("found above");
                    entry.dirty = entry.dirty.intersection(&texture.live);
                    entry.dirty.extend(&texture.live.not_in(&entry.texture.live));
                    self.replace_texture(base, texture);
                    self.clean_check = None;
                    self.reshaped.push(base);
                    refresh.entry(base).or_insert(false);
                    marks.push((base, hash, words));
                } else if self.replace_rewritten(queues, texture)? {
                    self.stats.left(Reported::Replaced);
                    self.clean_check = None;
                    self.reshaped.push(base);
                    refresh.entry(base).or_insert(false);
                    marks.retain(|&(previous, _, _)| previous != base);
                    marks.push((base, hash, words));
                } else {
                    super::state_report_once(&format!("frame boundary: a view of copied memory with another layout is sampled without a copy: {}", view.describe()), 73);
                    self.stats.left(Reported::OtherView);
                    // Reporting it every frame makes no copy, and costs every wave that reads it
                    // an atomic (B105): known with the copy, until the copy changes.
                    if self.reports.remember(&words) {
                        self.converted.get_mut(&base).expect("found above").known.push(hash);
                    } else {
                        self.stats.unmarked += 1;
                    }
                }
                continue;
            }
            // A view of layers a copy holds (a face of a cube copied whole) samples that copy.
            if let Some(owner) = self.overlapping_copy(range, None).filter(|copy| copy.texture.holds_layers_of(&texture)).map(|copy| copy.texture.range.address) {
                self.note_use(queues, owner, flips, &mut refresh)?;
                self.stats.left(Reported::Copied);
                marks.push((owner, hash, words));
                continue;
            }
            // A view whose layers views of their own were copied (a cube after its faces): its
            // copy takes theirs in.
            // Not while the registry is full: the view's copy would not be made after them.
            let room = self.converted.len() - self.retired.len() < Self::MOST_COPIES;
            if let Some(layers) = self.layer_copies(&texture, None).filter(|layers| room && !layers.is_empty()) {
                self.merge_copies(queues, &layers, range, &mut refresh, &mut discovered);
            }
            if self.overlaps_copy(range, None) {
                super::state_report_once(
                    "frame boundary: overlapping texture views need different mirror layouts",
                    71,
                );
                let other = self.overlapping_copy(range, None).map_or(String::new(), |copy| format!("; the copy is of {} ({})", copy.texture.range, copy.texture.describe()));
                super::state_report_once(&format!("frame boundary: a view overlapping another view's copy is sampled without a copy: {}{other}", view.describe()), 73);
                self.stats.left(Reported::OtherView);
                // Known with the copy it overlaps, until that copy changes (B105).
                let owner = self.overlapping_copy(range, None).map(|copy| copy.texture.range.address);
                if self.reports.remember(&words) {
                    if let Some(entry) = owner.and_then(|owner| self.converted.get_mut(&owner)) {
                        entry.known.push(hash);
                    }
                } else {
                    self.stats.unmarked += 1;
                }
                continue;
            }
            if self.converted.len() - self.retired.len() >= Self::MOST_COPIES {
                super::state_report_once("frame boundary: converted image registry is full", 71);
                self.stats.left(Reported::Full);
                self.stats.full_shown += 1;
                if self.stats.full_shown <= FrameStats::FULL_SHOWN {
                    crate::diag!("[agc] frame boundary: no room for a copy of {} (hash {hash:08x}; {} copies in use)", view.describe(), self.converted.len() - self.retired.len());
                }
                // Known until the mappings change, as a texture no copy could be made of (B105).
                if self.reports.remember(&words) {
                    self.deferred.entry(base).or_default().push(hash);
                } else {
                    self.stats.unmarked += 1;
                }
                continue;
            }
            self.stats.left(Reported::New);
            self.converted.insert(
                base,
                Converted {
                    texture,
                    generation: None,
                    dirty: PageSpans::default(),
                    rewritten: false,
                    known: Vec::new(),
                    reported: flips,
                    probed: None,
                },
            );
            self.index_copy(base);
            self.clean_check = None;
            discovered.push(base);
            marks.push((base, hash, words));
        }

        let work: Vec<_> = refresh.into_iter().chain(discovered.into_iter().map(|base| (base, false))).collect();
        let serial = self.convert_copies(queues, &work, &mut uncopied)?;
        for (base, hash, words) in marks {
            if let Some(entry) = self
                .converted
                .get_mut(&base)
                .filter(|entry| entry.generation.is_some() && entry.dirty.0.is_empty() && !entry.texture.live.0.is_empty())
            {
                if self.reports.remember(&words) {
                    entry.known.push(hash);
                }
            } else if uncopied.contains(&base) {
                if self.reports.remember(&words) {
                    // Known until the mappings change: reporting it every frame copies nothing.
                    self.deferred.entry(base).or_default().push(hash);
                    self.stats.deferred += 1;
                } else {
                    // Its programs go on reporting it: say which image and what holds its place.
                    self.stats.unmarked += 1;
                    self.stats.unmarked_shown += 1;
                    if self.stats.unmarked_shown <= FrameStats::SHOWN {
                        crate::diag!("[agc] frame boundary: no room to mark T# {words:08x?} at {base:#x} (hash {hash:08x}); its bucket holds {:08x?}",
                            self.reports.bucket(hash));
                    }
                }
            }
        }
        self.probe(flips);
        self.reclaim(queues)?;
        self.stats.cpu += started.elapsed();
        self.stats.frames += flips - self.flips;
        self.stats.in_use = (self.converted.len() - self.retired.len()) as u64;
        self.stats.idle = self.retired.len() as u64;
        // Ten times as often while profiling: a rate that changes shows.
        let interval = if crate::agc::driver::profile::enabled() { FrameStats::INTERVAL / 10 } else { FrameStats::INTERVAL };
        if flips / interval != self.flips / interval {
            let shown = self.stats.unmarked_shown;
            std::mem::take(&mut self.stats).report(flips);
            self.stats.unmarked_shown = shown;
        }
        self.flips = flips;
        Ok(serial)
    }

    fn convert_copies(&mut self, queues: &mut LiveQueues, work: &[(u64, bool)], uncopied: &mut Vec<u64>) -> Result<Option<u64>> {
        if work.is_empty() { return Ok(None); }
        self.clean_check = None;
        let mut batch = ConversionBatch::new(self.host)?;
        let mut reconverted = 0;
        let mut taken = Vec::new();
        for (base, written) in work.iter().copied()
        {
            let entry = self.converted.get_mut(&base).expect("planned texture copy");
            if self.releasing.overlaps(PageSpans::pages(entry.texture.extent)) { continue; }
            if entry.dirty.0.is_empty() { entry.dirty = entry.texture.live.clone(); }
            let dirty = if entry.dirty.0.is_empty() { entry.texture.live.clone() } else { entry.dirty.clone() };
            if batch.convert(queues, &self.kernel, &entry.texture, &dirty)? {
                reconverted += u64::from(written);
                taken.extend(dirty.0.iter().map(|&part| PageSpans::pages(part)));
            } else {
                for hash in entry.known.drain(..) {
                    self.reports.forget(hash);
                }
                super::service_trace(format_args!("texture copy deferred: {} of guest memory is not all mapped ({})",
                    entry.texture.range, queues.residency.describe_address(entry.texture.range.address)));
                let pages = PageSpans::pages(entry.texture.range);
                if let Some(gap) = queues.residency.first_gap(pages) {
                    super::state_report_once(&format!("frame boundary: no copy of the texture at {} ({}): {} at +0x{:x} has no import ({})",
                        entry.texture.range, entry.texture.describe(), gap, gap.address - pages.address, queues.residency.describe_address(gap.address)), 71);
                }
                uncopied.push(base);
                if !queues.residency.mirror_detached(entry.texture.range)
                    && !queues.residency.sparse_registered(entry.texture.extent)
                {
                    self.remove_copy(base);
                    self.retired.remove(&base);
                }
            }
        }

        self.drop_marks_under(&taken);
        let serial = batch.submit(queues, &self.kernel, self.reports.buffer())?;
        if let Some(serial) = serial {
            self.conversion_serial = serial;
            self.waited.clear();
            self.stats.converted += batch.sources.len() as u64;
            for (base, generation) in batch.copies {
                let entry = self.converted.get_mut(&base).expect("a queued texture");
                if entry.generation.is_none() { entry.generation = Some(generation); }
                entry.dirty = PageSpans::default();
            }
            self.stats.bytes += batch.bytes;
            self.stats.reconverted += reconverted;
        }
        Ok(serial)
    }

    /// Applies RT promotions at the boundary and before the first batch that can render to
    /// them (PLAN §10). The stable path is a generation read. A concurrent note missed by the
    /// scan has a later generation and will be picked up by the next batch.
    ///
    /// Nothing the last sync left meets its targets, and a copy made since was checked against
    /// them when it was made. So only pages that are targets now and were not then, copies whose
    /// range changed since, and written images registered since can meet a target: the work
    /// follows what changed, not how many copies there are (B114).
    pub(crate) fn sync_rendered(
        &mut self,
        rendered: &RenderedImages,
        queues: &mut LiveQueues,
    ) -> Result<()> {
        let generation = rendered.generation();
        if generation == self.rendered_generation {
            return Ok(());
        }
        let targets = PageSpans::rendered(rendered);
        let added = targets.not_in(&self.render_targets);
        let reshaped: Vec<u64> = self.reshaped.iter().copied()
            .filter(|base| self.converted.get(base).is_some_and(|entry| entry.texture.live.0.iter().any(|&part| targets.overlaps(PageSpans::pages(part)))))
            .collect();
        self.stats.attached += self.attach_aliases(queues, &added, &reshaped)?;
        self.reshaped.clear();
        let mut stale_written: Vec<u64> = std::mem::take(&mut self.written_since_sync).into_iter()
            .filter(|base| self.written.get(base).is_some_and(|entry| targets.overlaps(GuestRange::new(*base, entry.image.bytes))))
            .collect();
        if !added.0.is_empty() {
            stale_written.extend(self.written.iter()
                .filter(|&(&base, entry)| added.overlaps(GuestRange::new(base, entry.image.bytes)))
                .map(|(&base, _)| base));
        }
        // A render target holds the image now and its layout is the target's. Its marks go
        // with the target: what its programs read and write of it needs no report again.
        for base in stale_written {
            if let Some(entry) = self.written.remove(&base) {
                self.clean_check = None;
                self.known_rendered.entry(base).or_default().extend(entry.known);
                self.written_rendered.entry(base).or_default().extend(entry.known_written);
            }
        }
        // The marks of images over target memory stay (D121): a target leaving the registry
        // does not change how its memory is sampled, and Yotei's registry changes several
        // times a frame (B99). Dropping them there made one FSR3 history image report every
        // frame, ~53 ms of a 92 ms frame.
        self.render_targets = targets;
        self.rendered_generation = generation;
        Ok(())
    }

    /// Queues at most one scheduler wait per guest hardware queue for a conversion batch.
    /// A later Driver serial also covers all earlier conversions on that queue.
    pub fn wait_for_textures(&mut self, device: &mut Device, queue: QueueKind) -> Result<()> {
        let serial = self.conversion_serial;
        if device.completed_on(QueueKind::Driver) < serial && !self.waited.contains(&queue) {
            device.wait_for_queue(queue, QueueKind::Driver, serial)?;
            self.waited.push(queue);
        }
        Ok(())
    }

    pub fn preflight_forget(&self, queues: &LiveQueues, ranges: &[GuestRange]) -> Result<()> {
        let changed = PageSpans::exact(ranges.iter().copied().filter(|range| range.bytes != 0));
        self.invalidation_restores(queues, &changed).map(|_| ())
    }

    fn invalidation_restores(&self, queues: &LiveQueues, changed: &PageSpans) -> Result<Vec<u64>> {
        for entry in self.converted.values().filter(|entry| changed.0.iter().any(|range| entry.texture.live.overlaps(*range))) {
            if !entry.texture.closed_cut(&changed) {
                return Err(Error::unsupported("partial texture invalidation crosses native page-layout dependencies"));
            }
        }
        let mut restore = BTreeSet::new();
        for &range in &changed.0 {
            if queues.residency.mirror_has_private(range)
                && !queues.residency.can_invalidate_mirror_pages(range)
                && !queues.residency.can_invalidate_mirror(range)
            {
                let owners = self.overlapping_copies(PageSpans::pages(range));
                if owners.is_empty() {
                    return Err(Error::unsupported("texture invalidation has no owner for a partial native page"));
                }
                for owner in owners { restore.extend(self.group(owner)); }
            }
        }
        if restore.iter().any(|base| self.converted[base].texture.live.0.iter()
            .any(|&part| !queues.residency.mirror_idle(PageSpans::pages(part))))
        {
            return Err(Error::new(ErrorKind::Busy, "texture invalidation is waiting for native page owners"));
        }
        Ok(restore.into_iter().collect())
    }

    pub fn set_releasing(&mut self, ranges: impl IntoIterator<Item = GuestRange>) {
        self.releasing = PageSpans::from_ranges(ranges);
    }

    pub fn refresh_mappings(&mut self, queues: &mut LiveQueues, changed: &[GuestRange], rendered: &RenderedImages) -> Result<()> {
        if changed.is_empty() { return Ok(()); }
        let mut excluded = PageSpans::rendered(rendered);
        excluded.extend(&PageSpans::from_ranges(self.written.iter().map(|(&base, entry)| GuestRange::new(base, entry.image.bytes))));
        let bases: Vec<_> = self.converted.iter()
            .filter(|(_, entry)| changed.iter().any(|range| entry.texture.extent.intersection(*range).is_some()))
            .map(|(&base, _)| base).collect();
        for base in bases {
            let old = &self.converted[&base].texture;
            let available = PageSpans::exact(queues.residency.mapped_parts(old.extent)).not_in(&excluded);
            let mapped = old.resident_parts(available.0)?;
            if mapped.live.0 == old.live.0 { continue; }
            if !mapped.live_closed() { return Err(Error::unsupported("resident sparse tiles cross native texture page dependencies")); }
            let added = mapped.live.not_in(&old.live);
            if added.0.iter().any(|&part| self.overlapping_copy(part, Some(base)).is_some()) {
                return Err(Error::unsupported("sparse texture rebind overlaps another live native texture layout"));
            }
            queues.residency.transfer_mirror(old.range, mapped.range);
            let entry = self.converted.get_mut(&base).expect("mapped copy selected above");
            entry.dirty = entry.dirty.intersection(&mapped.live);
            entry.dirty.extend(&added);
            self.replace_texture(base, mapped);
            self.clean_check = None;
        }
        Ok(())
    }

    pub fn flush_pending(&mut self, queues: &mut LiveQueues) -> Result<bool> {
        let work: Vec<_> = self.converted.iter().filter(|(_, entry)| !entry.dirty.0.is_empty()
                && !self.releasing.overlaps(PageSpans::pages(entry.texture.extent)))
            .map(|(&base, _)| (base, false)).collect();
        if work.is_empty() { return Ok(true); }
        if !queues.device.can_queue_host_on(QueueKind::Driver) { return Ok(false); }
        let mut uncopied = Vec::new();
        self.convert_copies(queues, &work, &mut uncopied)?;
        Ok(uncopied.is_empty())
    }

    /// An unmap, remap or sparse residency change invalidates the source, including a change
    /// to only part of its mip chain. The guest must have finished accesses to the changed
    /// pages, as for sparse binds; unrelated batches may still retain their allocations.
    /// Busy leaves the image registry and report marks unchanged for a later retry.
    pub fn forget(&mut self, queues: &mut LiveQueues, ranges: &[GuestRange]) -> Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        let changed =
            PageSpans::from_ranges(ranges.iter().copied().filter(|range| range.bytes != 0));
        let invalidated = PageSpans::exact(ranges.iter().copied().filter(|range| range.bytes != 0));
        let restore = match self.invalidation_restores(queues, &invalidated) {
            Ok(restore) => restore,
            Err(error) => {
                if error.kind == ErrorKind::Busy && std::env::var_os("APS5_AGC_TRACE_FRAME_FORGET").is_some() {
                    crate::diag!("[agc-forget] changed={ranges:?}; Driver completed #{}; last texture conversion #{}",
                        queues.device.completed_on(QueueKind::Driver), self.conversion_serial);
                    let mut groups = BTreeSet::new();
                    for &span in &changed.0 {
                        for base in self.overlapping_copies(span) {
                            groups.insert(self.group(base));
                        }
                    }
                    for owners in groups {
                        let pages = self.group_pages(&owners);
                        let uncovered = pages.not_in(&invalidated);
                        crate::diag!("[agc-forget] copies={owners:x?}; pages={:?}; idle={}; not invalidated={:?}",
                            pages.0, pages.0.iter().all(|&part| queues.residency.mirror_idle(part)), uncovered.0);
                        for base in owners.into_iter().take(8) { self.converted[&base].texture.trace_layout(); }
                    }
                }
                return Err(error);
            }
        };
        self.attach_aliases(queues, &PageSpans::default(), &restore)?;
        for &range in &invalidated.0 {
            if !queues.residency.mirror_has_private(range) { continue; }
            if queues.residency.can_invalidate_mirror_pages(range) {
                queues.residency.invalidate_mirror_pages(&mut queues.device, range)?;
            } else {
                queues.residency.invalidate_mirror(&mut queues.device, range)?;
            }
        }
        let mut removed = Vec::new();
        for (&base, entry) in &mut self.converted {
            if !invalidated.0.iter().any(|range| entry.texture.live.overlaps(*range)) { continue; }
            for part in &entry.texture.live.0 { self.copy_spans.remove(&part.address); }
            entry.texture.live = entry.texture.live.not_in(&invalidated);
            for part in &entry.texture.live.0 { self.copy_spans.insert(part.address, (part.end(), base)); }
            entry.dirty = entry.dirty.not_in(&invalidated);
            self.clean_check = None;
            if entry.texture.live.0.is_empty() {
                self.retired.remove(&base);
                for hash in entry.known.drain(..) { self.reports.forget(hash); }
                entry.generation = None;
                if !queues.residency.sparse_registered(entry.texture.extent) { removed.push(base); }
            }
        }
        for base in removed {
            let entry = self.remove_copy(base).expect("empty copy selected above");
            self.retired.remove(&base);
            for hash in entry.known { self.reports.forget(hash); }
        }
        let expired: Vec<_> = self.converted.iter().filter(|(_, entry)| entry.texture.live.0.is_empty()
            && !queues.residency.sparse_registered(entry.texture.extent)
            && invalidated.overlaps(entry.texture.extent)).map(|(&base, _)| base).collect();
        for base in expired { self.remove_copy(base); }
        let stale_written: Vec<u64> = self.written.iter()
            .filter(|&(&base, entry)| ranges.iter().any(|range| range.address < base.saturating_add(entry.image.bytes) && base < range.end()))
            .map(|(&base, _)| base)
            .collect();
        for base in stale_written {
            self.dropped(Drop::Released, base);
            self.remove_written(base);
        }
        let stale_rendered: Vec<u64> = self.known_rendered.keys()
            .copied()
            .filter(|&base| ranges.iter().any(|range| base >= range.address && base < range.end()))
            .collect();
        for base in stale_rendered {
            if let Some(hashes) = self.known_rendered.remove(&base) {
                self.dropped(Drop::Released, base);
                for hash in hashes { self.reports.forget(hash); }
            }
        }
        let released = |base: u64| ranges.iter().any(|range| base >= range.address && base < range.end());
        for marks in [&mut self.written_rendered, &mut self.kept_written] {
            let stale: Vec<u64> = marks.keys().copied().filter(|&base| released(base)).collect();
            for base in stale {
                if let Some(hashes) = marks.remove(&base) {
                    for hash in hashes { self.reports.forget_written(hash); }
                }
            }
        }
        // A report can still describe the old allocation even when its address has been
        // mapped again by the next flip. Clear those slots before admitting new submissions.
        self.reports.discard(|words| {
            ImageView::decode(words).is_some_and(|view| {
                !view.samples_in_place(self.host) && changed.overlaps(view.guest_range())
            })
        });
        Ok(())
    }

    /// `texture`, or the levels of it whose guest memory is mapped when not all of it is (a
    /// streamed chain, [`TextureCopy::mapped_part`]). Mirror pages leave the alias whole, so a
    /// level counts as mapped when the pages it ends in are. With no level mapped the copy
    /// stays whole: its conversion finds the memory missing and waits for the mappings to change.
    fn mapped(queues: &LiveQueues, texture: TextureCopy) -> Result<TextureCopy> {
        texture.resident_parts(queues.residency.mapped_parts(texture.extent))
    }

    /// The copy of more levels of `texture`'s surface than it holds, when its surface is not
    /// all mapped and that many of its levels are.
    fn mapped_more(queues: &LiveQueues, texture: &TextureCopy) -> Result<Option<TextureCopy>> {
        let mapped = texture.resident_parts(queues.residency.mapped_parts(texture.extent))?;
        Ok((mapped.live.0 != texture.live.0).then_some(mapped))
    }

    /// The copies but the one at `except` that have bytes in `texture`'s range, when each copies
    /// whole layers of its surface ([`TextureCopy::holds_layers_of`]); `None` when one is
    /// something else. The copies are disjoint and sorted by base, so the walk ends at the first
    /// that ends before the range.
    fn layer_copies(&self, texture: &TextureCopy, except: Option<u64>) -> Option<Vec<u64>> {
        let range = texture.range;
        let mut layers = Vec::new();
        for base in self.overlapping_copies(range).into_iter().collect::<BTreeSet<_>>() {
            let entry = &self.converted[&base];
            if Some(base) == except { continue; }
            if !texture.holds_layers_of(&entry.texture) {
                return None;
            }
            layers.push(base);
        }
        Some(layers)
    }

    /// The copies at `bases` become part of the copy of `range`: the mirror pages they hold are
    /// held for it from now on, and their marks go, so that the programs that read them report
    /// them again and find that copy. A conversion this boundary planned for one of them
    /// (`refresh`, `discovered`) is the copy of `range`'s now.
    fn merge_copies(&mut self, queues: &mut LiveQueues, bases: &[u64], range: GuestRange, refresh: &mut BTreeMap<u64, bool>, discovered: &mut Vec<u64>) {
        discovered.retain(|base| !bases.contains(base));
        for base in bases {
            refresh.remove(base);
            let entry = self.remove_copy(*base).expect("a copy listed by layer_copies");
            self.retired.remove(base);
            queues.residency.transfer_mirror(entry.texture.range, range);
            for hash in entry.known {
                self.reports.forget(hash);
            }
        }
        self.clean_check = None;
    }

    fn overlaps_copy(&self, range: GuestRange, except: Option<u64>) -> bool {
        self.overlapping_copy(range, except).is_some()
    }

    /// The last copy that has bytes in `range`, but the one at `except`.
    fn overlapping_copy(&self, range: GuestRange, except: Option<u64>) -> Option<&Converted> {
        if range.bytes == 0 { return None; }
        let first = self.copy_spans.range(..=range.address).next_back().map_or(range.address, |(&start, _)| start);
        self.copy_spans.range(first..range.end()).filter(|(_, (end, base))| *end > range.address && Some(*base) != except)
            .find_map(|(_, (_, base))| self.converted.get(base))
    }

    /// What shaders wrote and what has a copy, for the target dump: the written images with
    /// their layouts, and a line for the log.
    pub fn written_images(&self) -> (Vec<(u64, Rendered)>, String) {
        let copied: u64 = self.converted.values().map(|entry| entry.texture.range.bytes).sum();
        (
            self.written.iter().map(|(&base, entry)| (base, entry.image)).collect(),
            format!("{} images written by shaders, {} copies of {} bytes", self.written.len(), self.converted.len(), copied),
        )
    }

    /// A rewritten allocation can be reused by a new view at the same base. A differently
    /// sized copy gives up its old pages first. A shared page or another image's bytes
    /// cannot be taken from an unrelated live copy.
    fn replace_rewritten(&mut self, queues: &mut LiveQueues, texture: TextureCopy) -> Result<bool> {
        let range = texture.range;
        let base = range.address;
        let entry = &self.converted[&base];
        let old = entry.texture.range;
        let pages = PageSpans::pages(range);
        if !entry.rewritten
            || self.overlaps_copy(range, Some(base))
            || (old != range && self.overlaps_copy(PageSpans::pages(old), Some(base)))
            || queues
                .residency
                .guest_backings(pages.address, pages.bytes)
                .is_none()
        {
            super::state_report_once(
                "frame boundary: overlapping texture views need different mirror layouts",
                71,
            );
            return Ok(false);
        }
        if old != range {
            queues.residency.attach_mirror(&mut queues.device, old)?;
        }
        let entry = self.converted.get_mut(&base).expect("the old layout");
        for hash in entry.known.drain(..) {
            self.reports.forget(hash);
        }
        entry.generation = None;
        entry.rewritten = false;
        entry.dirty = texture.live.clone();
        self.replace_texture(base, texture);
        Ok(true)
    }

    fn overlapping_copies(&self, range: GuestRange) -> Vec<u64> {
        if range.bytes == 0 { return Vec::new(); }
        let first = self.copy_spans.range(..=range.address).next_back().map_or(range.address, |(&start, _)| start);
        self.copy_spans.range(first..range.end()).filter(|(_, (end, _))| *end > range.address)
            .map(|(_, (_, base))| *base).collect()
    }

    fn index_copy(&mut self, base: u64) {
        for part in &self.converted[&base].texture.live.0 {
            self.copy_spans.insert(part.address, (part.end(), base));
        }
    }

    fn remove_copy(&mut self, base: u64) -> Option<Converted> {
        let entry = self.converted.remove(&base)?;
        self.retired.remove(&base);
        for part in &entry.texture.live.0 { self.copy_spans.remove(&part.address); }
        Some(entry)
    }

    fn replace_texture(&mut self, base: u64, texture: TextureCopy) {
        let entry = self.converted.get_mut(&base).expect("a texture copy being replaced");
        for part in &entry.texture.live.0 { self.copy_spans.remove(&part.address); }
        entry.texture = texture;
        self.index_copy(base);
    }

    /// A report named the copy at `base`: it is in use. A retired copy comes back, converted
    /// again if the guest wrote its memory meanwhile, as the write watch did not follow it.
    fn note_use(&mut self, queues: &mut LiveQueues, base: u64, flips: u64, refresh: &mut BTreeMap<u64, bool>) -> Result<()> {
        let entry = self.converted.get_mut(&base).expect("a copy at the reported base");
        entry.reported = flips;
        entry.probed = None;
        if self.retired.remove(&base) {
            let range = entry.texture.range;
            let unchanged = match entry.generation.filter(|&generation| generation != 0) {
                Some(generation) => queues.residency.unchanged_since(range.address, range.bytes, generation)?,
                None => false,
            };
            if !unchanged {
                entry.rewritten = true;
                refresh.entry(base).or_insert(true);
            }
            self.clean_check = None;
            self.stats.revived += 1;
        }
        Ok(())
    }

    /// Keeps the copies in use near [`Self::COPIES`] (B113). A copy that programs no longer
    /// read says nothing, as its marks spare them the report. So the probe takes the marks of a
    /// few copies at a time, round the registry in address order: one still read is reported
    /// within a frame or two and keeps its place, one that goes [`Self::PROBE_FLIPS`] flips
    /// without a report retires. Its mirror pages stay, so the texture still samples right if a
    /// program comes back to it. The work follows the room wanted, not the number of copies.
    fn probe(&mut self, flips: u64) {
        use std::ops::Bound::{Excluded, Unbounded};
        while let Some(&(base, at)) = self.probes.front() {
            if flips < at + Self::PROBE_FLIPS {
                break;
            }
            self.probes.pop_front();
            if let Some(entry) = self.converted.get_mut(&base).filter(|entry| entry.probed == Some(at)) {
                entry.probed = None;
                self.retired.insert(base);
                self.stats.retired += 1;
            }
        }
        let in_use = self.converted.len() - self.retired.len();
        let mut wanted = (in_use + Self::PROBES).saturating_sub(Self::COPIES + self.probes.len()).min(Self::PROBES);
        let mut steps = 0;
        while wanted != 0 && steps != Self::PROBE_STEPS {
            steps += 1;
            let next = self.converted.range((Excluded(self.hand), Unbounded)).next().or_else(|| self.converted.iter().next());
            let Some((&base, _)) = next else { break };
            self.hand = base;
            if self.retired.contains(&base) {
                continue;
            }
            let entry = self.converted.get_mut(&base).expect("found above");
            if entry.probed.is_some() || entry.generation.is_none() || entry.reported + Self::PROBE_FLIPS > flips {
                continue;
            }
            entry.probed = Some(flips);
            for hash in entry.known.drain(..) {
                self.reports.forget(hash);
            }
            self.probes.push_back((base, flips));
            self.stats.probed += 1;
            wanted -= 1;
        }
    }

    /// Gives the pages of retired copies back to the alias, and frees their memory, once no
    /// queued work holds it (B113). Every batch holds all the mirror's driver memory, so that is
    /// when the GPU has run out of the title's work, as on a loading screen. A copy sharing a
    /// mirror page with one in use waits for it.
    fn reclaim(&mut self, queues: &mut LiveQueues) -> Result<()> {
        /// Copies returned in one boundary at most: each is a mapping change and a wait for the
        /// paging queue, about 2 ms on mix (run 20261125-000058), and the device thread does
        /// nothing else meanwhile.
        const RECLAIMS: usize = 16;
        let Some(&first) = self.retired.first() else { return Ok(()) };
        if !queues.residency.mirror_idle(PageSpans::pages(self.converted[&first].texture.range)) {
            return Ok(());
        }
        let bases: Vec<u64> = self.retired.iter().copied()
            .filter(|&base| {
                self.group(base).iter().all(|member| self.retired.contains(member))
            })
            .take(RECLAIMS)
            .collect();
        match self.attach_aliases(queues, &PageSpans::default(), &bases) {
            Ok(attached) => {
                self.stats.reclaimed += attached;
                Ok(())
            }
            Err(error) if error.kind == ErrorKind::Busy => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// Returns all owners sharing live mirror pages, after checking every selected owner.
    fn attach_aliases(&mut self, queues: &mut LiveQueues, spans: &PageSpans, bases: &[u64]) -> Result<u64> {
        let mut members = BTreeSet::new();
        for &span in &spans.0 {
            for base in self.overlapping_copies(span) { members.extend(self.group(base)); }
        }
        for &base in bases {
            if self.converted.contains_key(&base) { members.extend(self.group(base)); }
        }
        for &base in &members {
            if self.converted[&base].texture.live.0.iter()
                .any(|&part| !queues.residency.mirror_idle(PageSpans::pages(part)))
            {
                return Err(Error::new(ErrorKind::Busy, "render-target promotion is waiting for a texture mirror"));
            }
        }
        let mut attached = 0;
        for base in members {
            let range = self.converted[&base].texture.range;
            attached += u64::from(self.converted[&base].texture.live.0.iter().any(|&part| queues.residency.mirror_detached(part)));
            queues.residency.attach_mirror(&mut queues.device, range)?;
            let entry = self.remove_copy(base).expect("owner selected above");
            self.retired.remove(&base);
            self.clean_check = None;
            for hash in entry.known { self.reports.forget(hash); }
        }
        Ok(attached)
    }

    fn group(&self, base: u64) -> Vec<u64> {
        let mut owners = BTreeSet::from([base]);
        let mut pending = vec![base];
        while let Some(owner) = pending.pop() {
            for part in &self.converted[&owner].texture.live.0 {
                for neighbor in self.overlapping_copies(PageSpans::pages(*part)) {
                    if owners.insert(neighbor) { pending.push(neighbor); }
                }
            }
        }
        owners.into_iter().collect()
    }

    fn group_pages(&self, owners: &[u64]) -> PageSpans {
        PageSpans::from_ranges(owners.iter().flat_map(|base| self.converted[base].texture.live.0.iter().copied()))
    }

}

/// Sorted, disjoint ranges of mirror pages. Adjacent runs with independent owners stay apart.
#[derive(Clone, Debug, Default)]
struct PageSpans(Vec<GuestRange>);

impl PageSpans {
    fn pages(range: GuestRange) -> GuestRange {
        let start = range.address & !(va::MIRROR_PAGE_BYTES - 1);
        GuestRange::new(
            start,
            range.end().next_multiple_of(va::MIRROR_PAGE_BYTES) - start,
        )
    }

    fn rendered(images: &RenderedImages) -> Self {
        let mut ranges = Vec::new();
        images.for_each(|base, image| {
            if image.bytes != 0 && base < va::GUEST_END && image.bytes <= va::GUEST_END - base {
                ranges.push(GuestRange::new(base, image.bytes));
            }
        });
        Self::from_ranges(ranges)
    }

    fn from_ranges(ranges: impl IntoIterator<Item = GuestRange>) -> Self {
        Self::exact(ranges.into_iter().map(Self::pages))
    }

    fn exact(ranges: impl IntoIterator<Item = GuestRange>) -> Self {
        let mut ranges: Vec<_> = ranges.into_iter().collect();
        ranges.sort_unstable_by_key(|span| span.address);
        let mut spans = Self::default();
        for range in ranges {
            spans.push(range);
        }
        spans
    }

    fn push(&mut self, range: GuestRange) {
        match self.0.last_mut() {
            Some(last) if last.end() > range.address => {
                last.bytes = last.end().max(range.end()) - last.address
            }
            _ => self.0.push(range),
        }
    }

    fn overlaps(&self, range: GuestRange) -> bool {
        let index = self.0.partition_point(|span| span.end() <= range.address);
        self.0
            .get(index)
            .is_some_and(|span| span.address < range.end())
    }

    fn intersection(&self, other: &Self) -> Self {
        let mut parts = Vec::new();
        let mut first = 0;
        for range in &self.0 {
            while first < other.0.len() && other.0[first].end() <= range.address { first += 1; }
            for peer in other.0[first..].iter().take_while(|peer| peer.address < range.end()) {
                if let Some(part) = range.intersection(*peer) { parts.push(part); }
            }
        }
        Self::exact(parts)
    }

    fn extend(&mut self, other: &Self) {
        *self = Self::exact(self.0.iter().chain(&other.0).copied());
    }

    /// The parts of these spans that `other` does not cover, in order.
    fn not_in(&self, other: &Self) -> Self {
        let mut left = Self::default();
        let mut covers = other.0.iter().peekable();
        for &span in &self.0 {
            let mut start = span.address;
            while let Some(cover) = covers.peek() {
                if cover.end() <= start {
                    covers.next();
                    continue;
                }
                if cover.address >= span.end() {
                    break;
                }
                if cover.address > start {
                    left.0.push(GuestRange::new(start, cover.address - start));
                }
                start = cover.end();
                if start >= span.end() {
                    break;
                }
                covers.next();
            }
            if start < span.end() {
                left.0.push(GuestRange::new(start, span.end() - start));
            }
        }
        left
    }
}

struct ConversionBatch {
    stream: PacketStream,
    sources: Vec<GuestRange>,
    copies: Vec<(u64, u64)>,
    bytes: u64,
}

impl ConversionBatch {
    fn new(layout: HostDescriptors) -> Result<Self> {
        use crate::agc::cmd::HostGeneration;
        let host = match layout {
            HostDescriptors::Gfx11 => HostGeneration::Gfx115,
            HostDescriptors::Gfx12 => HostGeneration::Gfx12,
        };
        let mut stream = PacketStream::for_host(host, true);
        // MTYPE_C sources are cached. The title's own invalidate runs before its draw, but
        // this copy runs ahead of that draw. Preserve dirty lines belonging to other work.
        stream.acquire_mem_global(
            gcr::GL2_WB | gcr::GL2_INV | gcr::GL1_INV | gcr::GLV_INV | gcr::GLK_INV,
        )?;
        Ok(Self {
            stream,
            sources: Vec::new(),
            copies: Vec::new(),
            bytes: 0,
        })
    }

    fn convert(
        &mut self,
        queues: &mut LiveQueues,
        kernel: &TextureKernel,
        texture: &TextureCopy,
        dirty: &PageSpans,
    ) -> Result<bool> {
        let range = texture.range;
        if dirty.0.is_empty() { return Ok(false); }
        // Reports can outlive the guest mapping. The sampling batch made its sources resident.
        if dirty.0.iter().any(|&part| {
            let pages = PageSpans::pages(part);
            queues.residency.guest_backings(pages.address, pages.bytes).is_none()
        })
        {
            return Ok(false);
        }
        let mut generation = u64::MAX;
        for part in &dirty.0 {
            generation = generation.min(queues.residency.collect_writes(part.address, part.bytes)?);
        }
        let mapped = match queues
            .residency
            .detach_mirror_parts(&mut queues.device, range, &dirty.0, &self.sources)
        {
            Ok(mapped) => mapped,
            Err(error) if error.kind != ErrorKind::DeviceLost && !queues.device.is_faulted() => {
                super::state_report_once(&format!("frame boundary: {}", error.message), 71);
                return Ok(false);
            }
            Err(error) => return Err(error),
        };
        kernel.emit(&mut self.stream, texture, &mapped, dirty)?;
        self.sources.extend(dirty.0.iter().map(|&part| PageSpans::pages(part)));
        self.copies.push((range.address, generation));
        self.bytes += dirty.0.iter().map(|part| part.bytes).sum::<u64>();
        Ok(true)
    }

    fn submit(
        &mut self,
        queues: &mut LiveQueues,
        kernel: &TextureKernel,
        reports: &Buffer,
    ) -> Result<Option<u64>> {
        if self.sources.is_empty() {
            return Ok(None);
        }
        let mut buffers = kernel.buffers().to_vec();
        buffers.push(reports);
        for &range in &self.sources {
            let pages = PageSpans::pages(range);
            buffers.extend(
                queues
                    .residency
                    .guest_backings(pages.address, pages.bytes)
                    .ok_or_else(|| {
                        Error::invalid("a texture source lost its residency before conversion")
                    })?,
            );
            buffers.extend(
                queues
                    .residency
                    .mirror_targets(range.address, range.bytes)
                    .ok_or_else(|| {
                        Error::invalid("a texture mirror lost its backing before conversion")
                    })?,
            );
        }
        buffers.sort_unstable_by_key(|&buffer| std::ptr::from_ref(buffer));
        buffers.dedup_by(|a, b| std::ptr::eq(*a, *b));
        self.stream.acquire_mem_global(gcr::GL2_WB)?;
        self.stream
            .pad_to(crate::backend::host_pm4::IB_ALIGNMENT_DWORDS, 0);
        let words = std::mem::take(&mut self.stream).into_words();
        let targets = queues.device.share_targets(&buffers)?;
        queues
            .device
            .queue_images(QueueKind::Driver, &[words], &targets)
            .map(Some)
    }
}

#[derive(Default)]
struct FrameStats {
    frames: u64,
    reports: u64,
    /// Reports of images the known part already held.
    unseen_marks: u64,
    /// Reports the known part took no mark for: its bucket was full, or it held the mark.
    unmarked: u64,
    /// Textures left without a copy until the guest's mappings change.
    deferred: u64,
    /// Copies that took in levels a mapping change brought, without a report.
    grown: u64,
    /// Images named so far for which the known part had no room, over the whole run.
    unmarked_shown: u64,
    /// Textures named in this interval that found the copy registry full.
    full_shown: u64,
    /// Reports by what the boundary did with them ([`Reported`]).
    left: [u64; Reported::NAMES.len()],
    /// Reports of executed image stores and atomics, and the images of them marked known without
    /// a registry entry ([`FrameBoundary::kept_written`]).
    writes: u64,
    kept: u64,
    converted: u64,
    bytes: u64,
    reconverted: u64,
    attached: u64,
    /// Copies the probe took the marks of, that retired, that a report brought back, and whose
    /// pages went back to the alias ([`FrameBoundary::probe`]).
    probed: u64,
    retired: u64,
    revived: u64,
    reclaimed: u64,
    /// Copies in use and retired at the report.
    in_use: u64,
    idle: u64,
    /// Bases whose known marks the boundary dropped, by [`Drop::NAMES`].
    dropped: [u64; Drop::NAMES.len()],
    cpu: Duration,
}

/// Why the boundary drops an image's known marks: its programs report it again after.
#[derive(Clone, Copy)]
enum Drop {
    /// A CPU write found in its range at the boundary.
    CpuAtBoundary,
    /// A CPU write found in its range when another view of it reported a write.
    CpuAtReport,
    /// A texture copy took its mirror pages over.
    CopyTookOver,
    /// Its memory was released or remapped.
    Released,
}

impl Drop {
    const NAMES: [&'static str; 4] = ["CPU write at the boundary", "CPU write at a write report", "copy took the pages", "memory released"];
}

/// What the boundary does with a reported image.
#[derive(Clone, Copy)]
enum Reported {
    /// No image descriptor the boundary reads.
    Undecoded,
    /// The host samples it where it is.
    InPlace,
    /// A shader wrote it.
    Written,
    /// A render target.
    Rendered,
    /// No host copy can be made of it.
    Uncopyable,
    /// It shares mirror pages with a render target.
    TargetPages,
    /// It has a copy.
    Copied,
    /// Its rewritten copy gets the new view.
    Replaced,
    /// Its copy takes in the levels mapped since it was made.
    Grown,
    /// Another view of the memory has the copy.
    OtherView,
    /// The registry of copies is full.
    Full,
    /// A copy is made.
    New,
}

impl Reported {
    const NAMES: [&'static str; 12] = ["undecoded", "in place", "written", "rendered", "uncopyable", "target pages", "copied", "replaced", "grown", "other view", "full", "new"];
}

impl FrameStats {
    const INTERVAL: u64 = 600;
    /// Images that could not be marked known that a run names.
    const SHOWN: u64 = 16;
    /// Textures refused for a full copy registry that an interval names.
    const FULL_SHOWN: u64 = 4;

    fn left(&mut self, way: Reported) {
        self.left[way as usize] += 1;
    }

    fn report(self, flips: u64) {
        let ways: Vec<String> = Reported::NAMES.iter().zip(self.left).filter(|&(_, count)| count != 0).map(|(name, count)| format!("{count} {name}")).collect();
        crate::diag!(
            "[agc] frame boundary: {flips} flips, {} frames, {} reports ({}; {} already known, {} left unmarked, {} deferred), {} write reports ({} kept known), {} images converted ({} bytes), {} grown with their mappings, {} CPU rewrites, {} mirrors reattached, marks dropped ({}), copies {} in use and {} retired ({} probed, {} retired, {} back in use, {} returned to the alias), {:.3} ms CPU",
            self.frames, self.reports, ways.join(", "), self.unseen_marks, self.unmarked, self.deferred, self.writes, self.kept, self.converted, self.bytes, self.grown, self.reconverted, self.attached,
            Drop::NAMES.iter().zip(self.dropped).map(|(name, count)| format!("{count} {name}")).collect::<Vec<_>>().join(", "),
            self.in_use, self.idle, self.probed, self.retired, self.revived, self.reclaimed,
            self.cpu.as_secs_f64() * 1000.0,
        );
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/gpu/agc/frame.rs"]
mod tests;
