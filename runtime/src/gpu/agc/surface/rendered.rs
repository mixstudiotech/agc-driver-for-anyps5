//! Guest memory the GPU interprets in the host's layout (PLAN §10, P5).

use crate::agc::cache;
use crate::amd::surface::tiling::SurfaceDesc;
use crate::residency::GuestRange;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering::*};

/// The DCC the colour block keeps for a target (D112): where its metadata lies and how its
/// blocks are compressed, which whatever reads the target says again in its image descriptor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetDcc {
    /// The guest address of the metadata, without the PS5's pipe/bank XOR.
    pub metadata: u64,
    /// MAX_UNCOMPRESSED_BLOCK_SIZE and MAX_COMPRESSED_BLOCK_SIZE of CB_COLORn_DCC_CONTROL.
    pub max_uncompressed: u8,
    pub max_compressed: u8,
    /// DCC_PIPE_ALIGNED of CB_COLORn_ATTRIB3.
    pub pipe_aligned: bool,
}

impl TargetDcc {
    const PRESENT: u64 = 1 << 63;

    /// The address in 256-byte units, then the fields.
    fn word(dcc: Option<Self>) -> u64 {
        dcc.map_or(0, |dcc| {
            Self::PRESENT
                | (dcc.metadata >> 8)
                | u64::from(dcc.max_uncompressed & 3) << 40
                | u64::from(dcc.max_compressed & 3) << 42
                | u64::from(dcc.pipe_aligned) << 44
        })
    }

    fn from_word(word: u64) -> Option<Self> {
        (word & Self::PRESENT != 0).then(|| Self {
            metadata: (word & ((1 << 40) - 1)) << 8,
            max_uncompressed: (word >> 40) as u8 & 3,
            max_compressed: (word >> 42) as u8 & 3,
            pipe_aligned: word >> 44 & 1 != 0,
        })
    }
}

/// The layout the GPU writes through the mirror, the guest bytes occupied by the image, and the
/// DCC of a colour target that has it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rendered {
    pub host: SurfaceDesc,
    pub bytes: u64,
    pub dcc: Option<TargetDcc>,
}

impl Rendered {
    pub const WORDS: usize = 7;

    /// The record as the registry keeps it, which a frame snapshot keeps too.
    pub fn words(self) -> [u64; Self::WORDS] {
        let d = self.host;
        let pair = |lo, hi| u64::from(lo) | (u64::from(hi) << 32);
        [
            self.bytes,
            pair(d.width, d.height),
            pair(d.depth, d.layers),
            pair(d.mip_levels, d.bytes_per_element),
            pair(d.pitch_elements, d.pipe_bank_xor),
            pair(d.swizzle_mode, u32::from(d.volume) | (d.fragments << 8)),
            TargetDcc::word(self.dcc),
        ]
    }

    pub fn from_words([bytes, extent, slices, mips, pitch, mode, dcc]: [u64; Self::WORDS]) -> Self {
        Self {
            host: SurfaceDesc {
                width: extent as u32,
                height: (extent >> 32) as u32,
                depth: slices as u32,
                layers: (slices >> 32) as u32,
                mip_levels: mips as u32,
                bytes_per_element: (mips >> 32) as u32,
                fragments: (mode >> 40) as u32,
                pitch_elements: pitch as u32,
                pipe_bank_xor: (pitch >> 32) as u32,
                swizzle_mode: mode as u32,
                volume: (mode >> 32) & 1 != 0,
            },
            bytes,
            dcc: TargetDcc::from_word(dcc),
        }
    }
}

/// A bounded open-addressed table. A mutation publishes one tagged record index into a slot.
/// The shared publication word orders probing with deletion and carries the generation. A
/// recorder that encounters a pending publication can finish it, even if its author is paused.
pub struct RenderedImages {
    pub(crate) addressing: crate::amd::surface::tiling::Addressing,
    slots: Box<[AtomicU64]>,
    records: Records,
    publication: AtomicU64,
    reports: Reports,
}

impl Default for RenderedImages {
    fn default() -> Self {
        Self {
            addressing: crate::amd::surface::tiling::Addressing::Host,
            slots: Box::from_iter((0..Self::CAPACITY).map(|_| AtomicU64::new(0))),
            records: Records::new(),
            publication: AtomicU64::new(0),
            reports: Reports::new(),
        }
    }
}

impl fmt::Debug for RenderedImages {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RenderedImages")
            .field("generation", &self.generation())
            .finish_non_exhaustive()
    }
}

impl RenderedImages {
    pub fn for_host(host: crate::agc::cmd::HostGeneration) -> Self {
        use crate::amd::surface::tiling::Addressing;
        let addressing = match host {
            crate::agc::cmd::HostGeneration::Gfx115 => Addressing::Host,
            crate::agc::cmd::HostGeneration::Gfx12 => Addressing::Gfx12,
        };
        Self { addressing, ..Self::default() }
    }

    pub const CAPACITY: usize = 4096;

    /// Records the layout a whole description of a target gives, at the unmirrored guest base.
    /// An identical note leaves the generation alone. An existing base can be replaced even when
    /// the table is full.
    pub fn note(&self, base: u64, image: Rendered) {
        self.take(base, image, true);
    }

    /// Records a layout put together from register writes of several calls, and gives what the
    /// registry holds at the base afterwards: `None` when it could not take the image.
    ///
    /// A title sends only the registers that differ from what its own state buffer last sent
    /// (the SDK's `FilteredStateBuffer`), so the registers a call leaves out are those of the
    /// buffer it records into, which the recording thread may never have written. Such a layout
    /// stays out of the way of one a whole description gave: Ghost of Yotei rebinds a display
    /// buffer by its two addresses alone, on a thread whose last target in that slot was another.
    pub fn note_guess(&self, base: u64, image: Rendered) -> Option<Rendered> {
        self.take(base, image, false)
    }

    /// Publishes `image` at `base` unless it is a guess and the base has a whole description,
    /// and gives what the base holds afterwards.
    fn take(&self, base: u64, image: Rendered, whole: bool) -> Option<Rendered> {
        let mut staged = None;
        let held = loop {
            let before = self.ready();
            let (index, old) = match self.probe(base) {
                // A whole description of the same image makes a guess of it one.
                Probe::Present(index, old, described) if (whole || !described) && (old != image || whole != described) => (index, Some(old)),
                Probe::Vacant(index) => (index, None),
                probe => {
                    if self.publication.load(Acquire) != before {
                        continue;
                    }
                    break match probe {
                        Probe::Present(_, old, _) => Some(old),
                        _ => {
                            self.reports.note(Reports::FULL);
                            None
                        }
                    };
                }
            };
            let record = match staged {
                Some(record) => record,
                None => {
                    let Some(record) = self.records.stage(base, image, whole) else {
                        self.reports.note(Reports::STAGING_FULL);
                        break None;
                    };
                    staged = Some(record);
                    record
                }
            };
            if self.publish(before, index, record) {
                if let Some(old) = old.filter(|&old| old != image) {
                    self.reports.replacement(base, old, image);
                }
                return Some(image);
            }
        };
        if let Some(record) = staged {
            self.records.release(record);
        }
        held
    }

    /// The image at this guest base, if one is registered.
    pub fn get(&self, base: u64) -> Option<Rendered> {
        loop {
            let before = self.ready();
            let found = self.probe(base);
            if self.publication.load(Acquire) == before {
                return match found {
                    Probe::Present(_, image, _) => Some(image),
                    _ => None,
                };
            }
        }
    }

    /// Forgets any image touched by a guest mapping change, including images that start before
    /// the range. Each removal is ordered with concurrent notes of the same base.
    pub fn forget(&self, range: GuestRange) {
        if range.bytes == 0 {
            return;
        }
        let end = range.end();
        for index in 0..Self::CAPACITY {
            loop {
                let before = self.ready();
                let Some((base, image)) = self.read_slot(index) else {
                    break;
                };
                if base >= end
                    || image.bytes == 0
                    || range.address >= base.saturating_add(image.bytes)
                {
                    break;
                }
                if self.publish(before, index, 0) {
                    break;
                }
            }
        }
    }

    /// Changes on every insertion, replacement, and removal.
    pub fn generation(&self) -> u64 {
        self.ready() >> Publication::SHIFT
    }

    /// Visits coherent entries. Concurrent edits can appear during the visit. A caller that
    /// needs a stable snapshot can compare generations before and after collecting the entries.
    pub fn for_each(&self, mut visit: impl FnMut(u64, Rendered)) {
        for index in 0..Self::CAPACITY {
            if let Some((base, image)) = self.read_slot(index) {
                visit(base, image);
            }
        }
    }

    pub fn len(&self) -> usize {
        let mut count = 0;
        self.for_each(|_, _| count += 1);
        count
    }

    pub fn is_empty(&self) -> bool {
        self.slots
            .iter()
            .all(|slot| Records::index(slot.load(Acquire)) == 0)
    }

    /// Prints the pending diagnostics off the recording path.
    pub fn report(&self) {
        self.reports.emit();
    }

    pub(crate) fn report_placement(&self) {
        self.reports.note(Reports::PLACEMENT);
    }

    fn probe(&self, base: u64) -> Probe {
        let mask = Self::CAPACITY - 1;
        let start = cache::mix(base) as usize & mask;
        let mut vacant = None;
        for distance in 0..Self::CAPACITY {
            let index = (start + distance) & mask;
            let slot = self.slots[index].load(Acquire);
            let record = Records::index(slot);
            if record == 0 {
                let first = *vacant.get_or_insert(index);
                if slot == 0 {
                    return Probe::Vacant(first);
                }
            } else {
                let record = self.records.at(record);
                if record.base.load(Acquire) == base {
                    return Probe::Present(index, record.image.load(), record.whole.load(Acquire));
                }
            }
        }
        vacant.map_or(Probe::Full, Probe::Vacant)
    }

    fn read_slot(&self, index: usize) -> Option<(u64, Rendered)> {
        let slot = &self.slots[index];
        loop {
            let before = slot.load(Acquire);
            let record = Records::index(before);
            if record == 0 {
                return None;
            }
            let record = self.records.at(record);
            let entry = (record.base.load(Acquire), record.image.load());
            if slot.load(Acquire) == before {
                return Some(entry);
            }
        }
    }

    fn ready(&self) -> u64 {
        loop {
            let state = self.publication.load(Acquire);
            if state & Publication::PENDING == 0 {
                return state;
            }
            self.finish(Publication(state));
        }
    }

    fn publish(&self, before: u64, slot: usize, record: usize) -> bool {
        let next = Publication::new(before, slot, record);
        if self
            .publication
            .compare_exchange(before, next.0, AcqRel, Acquire)
            .is_err()
        {
            return false;
        }
        self.finish(next);
        true
    }

    fn finish(&self, pending: Publication) {
        let slot = &self.slots[pending.slot()];
        let next = pending.slot_word();
        let old = slot.load(Acquire);
        if old != next {
            // Check after loading the slot. A stale helper sees the changed publication
            // word or loses the CAS on the slot.
            if self.publication.load(Acquire) != pending.0 {
                return;
            }
            match slot.compare_exchange(old, next, AcqRel, Acquire) {
                Ok(_) => {
                    let retired = Records::index(old);
                    if retired != 0 {
                        self.records.release(retired);
                    }
                }
                Err(actual) if actual == next => {}
                Err(_) => return,
            }
        }
        let _ = self
            .publication
            .compare_exchange(pending.0, pending.ready(), AcqRel, Acquire);
    }
}

enum Probe {
    /// The slot, its image, and whether a whole description gave it.
    Present(usize, Rendered, bool),
    Vacant(usize),
    Full,
}

/// The high bits are the publication generation. While help is needed, the low bits encode
/// the slot and the new record index (zero for a removal).
struct Publication(u64);

impl Publication {
    const PENDING: u64 = 1 << (RenderedImages::CAPACITY.ilog2() + Records::BITS);
    const SHIFT: u32 = Self::PENDING.trailing_zeros() + 1;
    const GENERATION_MASK: u64 = u64::MAX << Self::SHIFT;

    fn new(before: u64, slot: usize, record: usize) -> Self {
        let generation = before.wrapping_add(1 << Self::SHIFT);
        Self(generation | Self::PENDING | ((slot as u64) << Records::BITS) | record as u64)
    }

    fn ready(&self) -> u64 {
        self.0 & Self::GENERATION_MASK
    }

    fn slot(&self) -> usize {
        (self.0 >> Records::BITS) as usize & (RenderedImages::CAPACITY - 1)
    }

    fn slot_word(&self) -> u64 {
        // A zero record with the used bit set is a tombstone, so probing continues past it.
        self.ready() | (1 << Records::BITS) | Records::index(self.0) as u64
    }
}

struct Records {
    entries: Box<[ImageRecord]>,
    free: Box<[AtomicU64]>,
}

impl Records {
    // Extra records let writers prepare replacements even when all image slots are occupied.
    const COUNT: usize = RenderedImages::CAPACITY + 512;
    const BITS: u32 = Self::COUNT.ilog2() + 1;

    fn new() -> Self {
        Self {
            entries: Box::from_iter((0..Self::COUNT).map(|_| ImageRecord::default())),
            free: Box::from_iter((0..Self::COUNT / 64).map(|_| AtomicU64::new(u64::MAX))),
        }
    }

    fn index(word: u64) -> usize {
        (word & ((1 << Self::BITS) - 1)) as usize
    }

    fn at(&self, record: usize) -> &ImageRecord {
        &self.entries[record - 1]
    }

    fn stage(&self, base: u64, image: Rendered, whole: bool) -> Option<usize> {
        for (group, free) in self.free.iter().enumerate() {
            let mut available = free.load(Relaxed);
            while available != 0 {
                let bit = available.trailing_zeros();
                match free.compare_exchange_weak(
                    available,
                    available & !(1 << bit),
                    Acquire,
                    Relaxed,
                ) {
                    Ok(_) => {
                        let index = group * 64 + bit as usize + 1;
                        let record = self.at(index);
                        record.store(base, image);
                        record.whole.store(whole, Release);
                        return Some(index);
                    }
                    Err(current) => available = current,
                }
            }
        }
        None
    }

    fn release(&self, record: usize) {
        let index = record - 1;
        self.free[index / 64].fetch_or(1 << (index % 64), Release);
    }
}

/// Readers may race recycling. A load that observes a reused record's words also observes
/// its retirement (through the free bitmap), so validation of the tag detects the race.
#[derive(Default)]
struct ImageRecord {
    base: AtomicU64,
    image: AtomicImage,
    /// A whole description of the target gave the image, not a guess ([`RenderedImages::note_guess`]).
    whole: AtomicBool,
}

impl ImageRecord {
    fn store(&self, base: u64, image: Rendered) {
        self.base.store(base, Release);
        self.image.store(image);
    }
}

#[derive(Default)]
struct AtomicImage([AtomicU64; Rendered::WORDS]);

impl AtomicImage {
    fn store(&self, image: Rendered) {
        for (word, value) in self.0.iter().zip(image.words()) {
            word.store(value, Release);
        }
    }

    fn load(&self) -> Rendered {
        Rendered::from_words(std::array::from_fn(|i| self.0[i].load(Acquire)))
    }
}

/// An append-only once-per-reason log, like state_report_once, with printing deferred.
struct Reports {
    warnings: AtomicU8,
    replacements: Box<[ReportSlot]>,
    pending: AtomicBool,
}

impl Reports {
    const FULL: u8 = 1;
    const STAGING_FULL: u8 = 2;
    const PLACEMENT: u8 = 4;
    const DIAGNOSTICS_FULL: u8 = 8;
    const EMITTED_SHIFT: u32 = 4;
    const SLOTS: usize = 2048;

    fn new() -> Self {
        Self {
            warnings: AtomicU8::new(0),
            replacements: Box::from_iter((0..Self::SLOTS).map(|_| ReportSlot::default())),
            pending: AtomicBool::new(false),
        }
    }

    fn note(&self, reason: u8) {
        let seen = reason | (reason << Self::EMITTED_SHIFT);
        let _ = self.warnings.fetch_update(Relaxed, Relaxed, |state| {
            (state & seen == 0).then_some(state | reason)
        });
    }

    fn replacement(&self, base: u64, old: Rendered, new: Rendered) {
        let key = cache::key([base].into_iter().chain(old.words()).chain(new.words())) | 1;
        let mask = Self::SLOTS - 1;
        let start = (key >> 1) as usize & mask;
        for distance in 0..Self::SLOTS {
            let slot = &self.replacements[(start + distance) & mask];
            match slot.key.compare_exchange(0, key, Relaxed, Relaxed) {
                Ok(_) => {
                    // Only the claimant writes the payload. The flag publishes it to readers.
                    slot.old.store(base, old);
                    slot.new.store(new);
                    slot.ready.store(true, Release);
                    self.pending.store(true, Release);
                    return;
                }
                Err(seen) if seen == key => return,
                Err(_) => {}
            }
        }
        self.note(Self::DIAGNOSTICS_FULL);
    }

    fn emit(&self) {
        const WARNINGS: [(u8, &str); 4] = [
            (Reports::FULL, "rendered image registry is full"),
            (
                Reports::STAGING_FULL,
                "rendered image registry has no publication slots available",
            ),
            (
                Reports::PLACEMENT,
                "render target guest and host layouts have different placement",
            ),
            (
                Reports::DIAGNOSTICS_FULL,
                "rendered image replacement diagnostics are full",
            ),
        ];
        let pending = self.warnings.load(Relaxed) & 0xf;
        if pending != 0
            && self
                .warnings
                .fetch_update(Relaxed, Relaxed, |state| {
                    (state & pending == pending)
                        .then_some((state & !pending) | (pending << Self::EMITTED_SHIFT))
                })
                .is_ok()
        {
            for (bit, message) in WARNINGS {
                if pending & bit != 0 {
                    crate::diag!("[agc] {message}");
                }
            }
        }
        if self.pending.load(Acquire) && self.pending.swap(false, AcqRel) {
            for slot in &self.replacements {
                if slot.ready.load(Acquire) && slot.ready.swap(false, AcqRel) {
                    let base = slot.old.base.load(Relaxed);
                    let old = slot.old.image.load();
                    let new = slot.new.load();
                    crate::diag!("[agc] image {base:#x} now rendered as {new:?}, previously {old:?}");
                }
            }
        }
    }
}

#[derive(Default)]
struct ReportSlot {
    key: AtomicU64,
    ready: AtomicBool,
    old: ImageRecord,
    new: AtomicImage,
}

#[cfg(test)]
#[path = "../../../../tests/unit/gpu/agc/surface/rendered_images.rs"]
mod tests;
