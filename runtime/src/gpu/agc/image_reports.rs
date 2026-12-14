//! The runtime's side of [`shader::image_reports`]: the table translated programs report the
//! guest image descriptors they convert, read once a frame.
//!
//! The runtime makes an image known by a mark in the known part and, for programs that look
//! T#s up instead of converting them (D130), by an entry of the converted part with the T# as
//! the host reads it. Both go when the image is forgotten.
//!
//! Waves claim empty slots once, then publish them after their descriptor stores complete.
//! The device thread reads only published slots and returns them to the GPU after reading.
//! A wave that collides with an occupied slot can report again after it is drained.

use crate::backend::platform::{Buffer, Device, MemoryKind};
use crate::{Error, Result};
use shader::descriptors::HostDescriptors;
use shader::image_reports::{
    converted_offset, fold, hash, known_offset, write_known_offset, CHECK, CONVERTED_BYTES, CONVERTED_EMPTY, CONVERTED_ENTRY_BYTES,
    CONVERTED_GUEST_OFFSET, CONVERTED_OFFSET, READ_PENDING_OFFSET, REPORTS_OFFSET,
    REPORT_BYTES, REPORT_CHECK_OFFSET, REPORT_SLOTS, TABLE_BYTES, WRITE_PENDING_OFFSET,
    WRITE_REPORTS_OFFSET,
};
use shader::lowering::{REPORT_READY, REPORT_STATE_OFFSET};
use std::sync::atomic::{AtomicU32, Ordering};

pub struct ImageReports {
    /// Readback memory: the programs' stores reach it, and the CPU's writes the programs,
    /// without a cache writeback.
    table: Buffer,
    words: *mut u32,
    /// How the host reads a T#, where it differs from the guest's form: what the converted
    /// part's entries hold.
    host: Option<HostDescriptors>,
    /// The host renders the title's DCC, so a converted T# keeps its metadata.
    native_dcc: bool,
}

impl ImageReports {
    pub fn new(device: &mut Device, host: Option<HostDescriptors>, native_dcc: bool) -> Result<Self> {
        let mut table = device.allocate_kind(TABLE_BYTES as usize, MemoryKind::Readback)?;
        table.fill(0)?;
        let (memory, bytes) = table
            .mapping()
            .ok_or_else(|| Error::unsupported("the image report table has no CPU mapping"))?;
        if bytes < TABLE_BYTES as usize {
            return Err(Error::invalid("the image report table is mapped short"));
        }
        let mut reports = Self {
            words: memory.cast(),
            table,
            host,
            native_dcc,
        };
        for entry in 0..CONVERTED_BYTES / CONVERTED_ENTRY_BYTES {
            reports.write_pair(CONVERTED_OFFSET + entry * CONVERTED_ENTRY_BYTES + CONVERTED_GUEST_OFFSET, CONVERTED_EMPTY);
        }
        // The null T# is no image to report: its conversion is there from the start.
        reports.convert(&[0; 8]);
        Ok(reports)
    }

    /// The table's GPU address, which translations are built against.
    pub fn address(&self) -> u64 {
        self.table.address()
    }

    /// The table's memory: every submission whose programs report holds it.
    pub fn buffer(&self) -> &Buffer {
        &self.table
    }

    fn read(&self, offset: u32) -> u32 {
        // SAFETY: `offset` is inside the table's mapping, which lives as long as `self.table`.
        unsafe { self.words.byte_add(offset as usize).read_volatile() }
    }

    fn write(&mut self, offset: u32, value: u32) {
        // SAFETY: as `read`.
        unsafe { self.words.byte_add(offset as usize).write_volatile(value) }
    }

    /// Two dwords at once: a program sees both or neither.
    fn write_pair(&mut self, offset: u32, pair: [u32; 2]) {
        let value = u64::from(pair[0]) | u64::from(pair[1]) << 32;
        // SAFETY: as `read`; pairs lie at multiples of eight bytes.
        unsafe { self.words.byte_add(offset as usize).cast::<u64>().write_volatile(value) }
    }

    /// The guest T# of the converted part's entry at `at`, and whether the entry holds none.
    fn converted_from(&self, at: u32) -> ([u32; 8], bool) {
        let guest: [u32; 8] = std::array::from_fn(|k| self.read(at + CONVERTED_GUEST_OFFSET + k as u32 * 4));
        (guest, guest[..2] == CONVERTED_EMPTY)
    }

    /// Puts the T# as the host reads it into a free entry of its bucket of the converted part,
    /// unless it is there or the bucket is full: such an image stays reported by the programs
    /// that look it up. The host half and the rest of the guest half first, then the guest
    /// half's first two dwords at once: until then a program finds no image in the entry.
    fn convert(&mut self, tsharp: &[u32; 8]) {
        let Some(host) = self.host else { return };
        let bucket = converted_offset(hash(tsharp));
        let entries = [bucket, bucket + CONVERTED_ENTRY_BYTES];
        if entries.iter().any(|&at| self.converted_from(at) == (*tsharp, false)) {
            return;
        }
        let Some(&at) = entries.iter().find(|&&at| self.converted_from(at).1) else { return };
        for (k, word) in host.tsharp_with(*tsharp, self.native_dcc).into_iter().enumerate() {
            self.write(at + k as u32 * 4, word);
        }
        for k in 2..8 {
            self.write(at + CONVERTED_GUEST_OFFSET + k * 4, tsharp[k as usize]);
        }
        self.write_pair(at + CONVERTED_GUEST_OFFSET, [tsharp[0], tsharp[1]]);
    }

    /// Empties the converted part's entries of the images with this hash: the guest half's
    /// first two dwords first, from when on a program finds no image there.
    fn unconvert(&mut self, hash_of: u32) {
        let bucket = converted_offset(hash_of);
        for at in [bucket, bucket + CONVERTED_ENTRY_BYTES] {
            let (guest, empty) = self.converted_from(at);
            if empty || hash(&guest) != hash_of {
                continue;
            }
            self.write_pair(at + CONVERTED_GUEST_OFFSET, CONVERTED_EMPTY);
            for k in (0..8).chain(10..16) {
                self.write(at + k * 4, 0);
            }
        }
    }

    fn state(&self, at: u32) -> &AtomicU32 {
        // SAFETY: this aligned state word lies in the live mapping and is shared with the GPU.
        unsafe { AtomicU32::from_ptr(self.words.byte_add((at + REPORT_STATE_OFFSET) as usize)) }
    }

    fn report_at(&self, at: u32) -> Option<[u32; 8]> {
        let tsharp = std::array::from_fn(|k| self.read(at + k as u32 * 4));
        (fold(&tsharp) ^ CHECK == self.read(at + REPORT_CHECK_OFFSET)).then_some(tsharp)
    }

    fn recycle(&mut self, at: u32) {
        self.write(at + REPORT_CHECK_OFFSET, 0);
        self.state(at).store(0, Ordering::Release);
    }

    /// Read/conversion T#s reported since the last call. These never imply a shader write.
    pub fn take(&mut self) -> Vec<[u32; 8]> {
        let pending = unsafe { AtomicU32::from_ptr(self.words.byte_add(READ_PENDING_OFFSET as usize)) };
        if pending.swap(0, Ordering::AcqRel) == 0 {
            return Vec::new();
        }
        self.take_region(REPORTS_OFFSET)
    }

    /// T#s of executed image stores/atomics. The independent region cannot be suppressed by a
    /// read-only descriptor's known hash or a cached descriptor conversion.
    pub fn take_written(&mut self) -> Vec<[u32; 8]> {
        // The producer publishes READY before setting this flag. Clear before scanning, so
        // a racing later publication either participates in this scan or leaves the flag set.
        let pending = unsafe { AtomicU32::from_ptr(self.words.byte_add(WRITE_PENDING_OFFSET as usize)) };
        if pending.swap(0, Ordering::AcqRel) == 0 { return Vec::new(); }
        self.take_region(WRITE_REPORTS_OFFSET)
    }

    fn take_region(&mut self, region: u32) -> Vec<[u32; 8]> {
        let mut reported = Vec::new();
        for slot in 0..REPORT_SLOTS {
            let at = region + slot * REPORT_BYTES;
            if self.state(at).load(Ordering::Acquire) == REPORT_READY {
                reported.extend(self.report_at(at));
                self.recycle(at);
            }
        }
        reported
    }

    /// Drops pending reports that reference a mapping the guest is releasing or replacing.
    pub(crate) fn discard(&mut self, matches: impl Fn([u32; 8]) -> bool) {
        for region in [REPORTS_OFFSET, WRITE_REPORTS_OFFSET] {
            for slot in 0..REPORT_SLOTS {
                let at = region + slot * REPORT_BYTES;
                if self.state(at).load(Ordering::Acquire) == REPORT_READY
                    && self.report_at(at).is_none_or(&matches)
                {
                    self.recycle(at);
                }
            }
        }
    }

    /// Makes the image with this T# known: its hash into its known bucket, and its host form
    /// into the converted part. A full bucket leaves the image reportable. Returns whether this
    /// call installed the mark, so a converted image can clear the marks it owns.
    pub(crate) fn remember(&mut self, tsharp: &[u32; 8]) -> bool {
        self.convert(tsharp);
        let hash = hash(tsharp);
        self.remember_at(known_offset(hash), hash)
    }

    pub(crate) fn forget(&mut self, hash: u32) {
        self.forget_at(known_offset(hash), hash);
        self.unconvert(hash);
    }

    /// Marks an image-store/atomic T# hash as already observed in the separate known-writer
    /// bucket table so subsequent waves hit the scalar L1 fast path with zero uncached atomics.
    pub(crate) fn remember_written(&mut self, hash: u32) -> bool {
        self.remember_at(write_known_offset(hash), hash)
    }

    pub(crate) fn forget_written(&mut self, hash: u32) {
        self.forget_at(write_known_offset(hash), hash);
    }

    /// Whether the known part already holds the hash: a report of such an image comes from a
    /// wave that did not see the mark.
    pub(crate) fn knows(&self, hash: u32) -> bool {
        let bucket = known_offset(hash);
        hash != 0 && (self.read(bucket) == hash || self.read(bucket + 4) == hash)
    }

    /// The two hashes in the known bucket of `hash`, for a report of an image that found no room.
    pub(crate) fn bucket(&self, hash: u32) -> [u32; 2] {
        let bucket = known_offset(hash);
        [self.read(bucket), self.read(bucket + 4)]
    }

    fn remember_at(&mut self, bucket: u32, hash: u32) -> bool {
        if hash == 0 {
            return false;
        }
        let first = self.read(bucket);
        let second = self.read(bucket + 4);
        if first == hash || second == hash {
            return false;
        }
        if first == 0 {
            self.write(bucket, hash);
        } else if second == 0 {
            self.write(bucket + 4, hash);
        } else {
            return false;
        }
        true
    }

    fn forget_at(&mut self, bucket: u32, hash: u32) {
        for at in [bucket, bucket + 4] {
            if self.read(at) == hash {
                self.write(at, 0);
            }
        }
    }
}
