//! A frame snapshot on disk (PLAN.html §15.4), `frame.bin`.
//!
//! The file starts with `AGCFRAME`, a `u32` version and the `u64` offset of the index, which
//! is 0 until the file is complete. The pages of the regions follow, a region after the other:
//! of each region only the 4 KiB pages that are not all zero, in address order. The index at
//! the end names the regions with a bit for every page the file has, the guest bindings, the
//! queues, the frame's batches, the labels as they were before the frame and the images the
//! driver knew. Integers are little-endian;
//! vectors and strings carry a `u32` count.

use super::super::program::{PixelInterface, ProgramRequest, TranslationRecord, TranslationTargets};
use super::super::link::LinkInputs;
use crate::gpu::state_block::AttributeRing;
use shader::{EsInput, ShaderStage, TargetIsa, VertexStage};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};

pub const MAGIC: &[u8; 8] = b"AGCFRAME";
/// 5 records the attribute ring SE count. 6 adds the geometry and mesh input tags.
pub const VERSION: u32 = 6;
/// The page of a region's bitmap.
pub const PAGE: usize = 4096;
/// Where a file's regions start: past the magic, the version and the index offset.
pub const DATA_START: u64 = 20;

#[cfg(test)]
#[path = "../../../../tests/unit/gpu/agc/snapshot_file.rs"]
mod tests;

/// A hardware queue, as the backend names it.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum QueueId {
    Graphics,
    Compute,
    ComputeQueue(u8),
    Driver,
}

/// What a region of memory is.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RegionKind {
    /// A physical backing of guest memory: `id` is its identity, `address` where it was
    /// imported, `policy` its GL2 policy (0 bypass, 1 cached, 2 noncoherent, 3 coherent).
    Backing,
    /// Driver memory the mirror maps in place of guest pages: `address` is the guest address
    /// (the GPU's is that plus 2^40) and `id` the bytes of the run, which the memory rounds up.
    Mirror,
    /// One of the driver's own allocations: `id` is its place among them, `policy` its kind
    /// (0 code, 1 data, 2 device, 3 readback, 4 commands).
    Driver,
    /// Guest programs no binding covers, a title's code in its executable, which is not GPU
    /// memory: `address` is the guest address, of a page; `id` its place among them. What the
    /// frame's programs were translated from, for the tools that show them.
    Program,
}

#[derive(Clone, Debug)]
pub struct Region {
    pub kind: RegionKind,
    pub id: u64,
    pub address: u64,
    pub bytes: u64,
    pub policy: u8,
    /// Where the region's pages start in the file.
    pub data: u64,
    /// A bit for every page: whether the file has it. The others are zero.
    pub pages: Vec<u8>,
}

impl Region {
    pub fn new(kind: RegionKind, id: u64, address: u64, bytes: u64, policy: u8) -> Self {
        Self { kind, id, address, bytes, policy, data: 0, pages: vec![0; (bytes as usize).div_ceil(PAGE).div_ceil(8)] }
    }

    pub fn has(&self, page: usize) -> bool {
        self.pages[page / 8] >> (page % 8) & 1 != 0
    }

    /// Bytes of the region the file has.
    pub fn kept(&self) -> u64 {
        self.pages.iter().map(|byte| u64::from(byte.count_ones())).sum::<u64>() * PAGE as u64
    }

    /// Reads the region into `out`, which is as long as the region: the pages the file has,
    /// and with `zero` zeros for the others, which a buffer that is zero already can do without.
    pub fn read(&self, file: &mut File, out: &mut [u8], zero: bool) -> io::Result<()> {
        if out.len() as u64 != self.bytes {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "the buffer is not the region's size"));
        }
        file.seek(SeekFrom::Start(self.data))?;
        let pages = out.len().div_ceil(PAGE);
        let mut page = 0;
        while page < pages {
            let kept = self.has(page);
            let mut end = page + 1;
            while end < pages && self.has(end) == kept {
                end += 1;
            }
            let run = &mut out[page * PAGE..(end * PAGE).min(self.bytes as usize)];
            if kept {
                file.read_exact(run)?;
            } else if zero {
                run.fill(0);
            }
            page = end;
        }
        Ok(())
    }
}

/// A guest range bound to a part of a backing.
#[derive(Clone, Copy, Debug)]
pub struct Binding {
    pub guest: u64,
    pub bytes: u64,
    pub backing: u64,
    pub offset: u64,
}

/// What a hardware queue runs before its first batch of a title's commands.
#[derive(Clone, Debug)]
pub struct QueueInit {
    pub queue: QueueId,
    pub preamble: Vec<u32>,
    pub images: Vec<Vec<u32>>,
}

/// One batch as the kernel got it.
#[derive(Clone, Debug)]
pub struct Batch {
    pub queue: QueueId,
    pub serial: u64,
    pub preamble: Vec<u32>,
    pub images: Vec<Vec<u32>>,
    /// The title's command buffers its stubs chain to: address and dwords.
    pub stubs: Vec<(u64, u32)>,
    /// Whether its last stub flips.
    pub flip: bool,
    /// The serial each queue had completed when the batch was handed over.
    pub completed: Vec<(QueueId, u64)>,
    /// The command memory the stubs reach, as it was then.
    pub buffers: Vec<(u64, Vec<u32>)>,
}

/// An image the driver knew: its guest base and the registry's words for its layout.
#[derive(Clone, Copy, Debug)]
pub struct Image {
    pub base: u64,
    pub words: [u64; 7],
    /// Whether shaders stored to it (the frame boundary's list) rather than it being a target.
    pub written: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Index {
    pub regions: Vec<Region>,
    pub bindings: Vec<Binding>,
    /// The guest's partially resident ranges: address and bytes. What no binding covers reads zero.
    pub sparse: Vec<(u64, u64)>,
    pub queues: Vec<QueueInit>,
    pub batches: Vec<Batch>,
    /// The memory the title's queues wait for, in 8-byte units, as it was before the frame:
    /// address and value. The regions hold it as the frame left it.
    pub labels: Vec<(u64, u64)>,
    pub images: Vec<Image>,
    /// Every program the driver had translated: host address, guest address and stage (0
    /// compute, 1 vertex, 2 pixel).
    pub programs: Vec<(u64, u64, u8)>,
    /// Addresses by name: `display_slots` and its `display_bytes`, ...
    pub names: Vec<(String, u64)>,
    /// What each translation of a guest program was made from, the addresses they were built
    /// against and the switches the process had set (version 3; empty in older snapshots).
    pub translations: Vec<TranslationRecord>,
    pub translation_targets: Option<TranslationTargets>,
    pub translation_switches: Vec<(String, String)>,
}

struct Out(Vec<u8>);

impl Out {
    fn u8(&mut self, value: u8) {
        self.0.push(value);
    }
    fn u32(&mut self, value: u32) {
        self.0.extend(value.to_le_bytes());
    }
    fn u64(&mut self, value: u64) {
        self.0.extend(value.to_le_bytes());
    }
    fn count(&mut self, count: usize) {
        self.u32(u32::try_from(count).expect("a snapshot vector holds fewer than 2^32 elements"));
    }
    fn words(&mut self, words: &[u32]) {
        self.count(words.len());
        words.iter().for_each(|&word| self.u32(word));
    }
    fn images(&mut self, images: &[Vec<u32>]) {
        self.count(images.len());
        images.iter().for_each(|image| self.words(image));
    }
    fn string(&mut self, text: &str) {
        self.count(text.len());
        self.0.extend(text.as_bytes());
    }
    fn optional(&mut self, value: Option<u64>) {
        self.u8(u8::from(value.is_some()));
        self.u64(value.unwrap_or(0));
    }
    fn request(&mut self, request: &ProgramRequest) {
        self.u64(request.guest_address);
        self.u64(request.blob_address);
        self.u32(request.blob_bytes);
        self.u8(match request.stage {
            ShaderStage::Compute => 0,
            ShaderStage::Vertex => 1,
            ShaderStage::Fragment => 2,
        });
        self.u8(request.wave_size);
        self.u32(request.guest_rsrc1);
        self.u32(request.guest_rsrc2);
        self.u8(u8::from(request.pixel.is_some()));
        let pixel = request.pixel.unwrap_or(PixelInterface { input_ena: 0, input_addr: 0, col_format: 0, z_format: 0, dual_source_blend: false });
        [pixel.input_ena, pixel.input_addr, pixel.col_format, pixel.z_format].into_iter().for_each(|word| self.u32(word));
        self.u8(u8::from(pixel.dual_source_blend));
        self.u64(request.link.second_half);
        request.link.user_data.iter().for_each(|&word| self.u32(word));
        self.u8(request.link.user_data_sgpr);
        self.u8(request.link.user_sgprs);
        self.u32(request.link.unknown_user_data);
        self.optional(request.attribute_ring.map(|ring| ring.address));
        self.u32(request.attribute_ring.map_or(0, |ring| ring.bytes_per_se));
        self.u32(request.attribute_ring.map_or(0, |ring| ring.shader_engines));
        self.u8(u8::from(request.vertex_stage == VertexStage::LsHs));
        self.u8(request.es_input as u8);
        self.u32(request.scratch_bytes_per_lane);
    }
    fn record(&mut self, record: &TranslationRecord) {
        self.u64(record.host_address);
        self.request(&record.request);
        self.u32(record.dwords);
        self.u8(u8::from(record.stub));
        self.count(record.regions.len());
        record.regions.iter().for_each(|&(address, dwords)| {
            self.u64(address);
            self.u32(dwords);
        });
        self.optional(record.second_half);
        self.optional(record.link_cell.map(u64::from));
        self.optional(record.inline_data.map(|data| data.guest_address));
        let data = record.inline_data.unwrap_or_default();
        self.u64(data.host_address);
        self.u32(data.bytes);
        self.u8(u8::from(data.read_only));
    }
    fn targets(&mut self, targets: &TranslationTargets) {
        self.u8(TargetIsa::ALL.iter().position(|&isa| isa == targets.isa).expect("a target ISA") as u8);
        self.u64(targets.descriptor_lut);
        self.u64(targets.gds_buffer);
        self.u64(targets.mip_stats_table);
        self.optional(targets.image_reports);
        self.optional(targets.link_table);
    }
    fn queue(&mut self, queue: QueueId) {
        let (tag, index) = match queue {
            QueueId::Graphics => (0, 0),
            QueueId::Compute => (1, 0),
            QueueId::ComputeQueue(index) => (2, index),
            QueueId::Driver => (3, 0),
        };
        self.u8(tag);
        self.u8(index);
    }
}

struct In<'a>(&'a [u8]);

impl In<'_> {
    fn take(&mut self, bytes: usize) -> io::Result<&[u8]> {
        if bytes > self.0.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the snapshot index is cut short"));
        }
        let (taken, rest) = self.0.split_at(bytes);
        self.0 = rest;
        Ok(taken)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("four bytes")))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("eight bytes")))
    }
    fn count(&mut self) -> io::Result<usize> {
        Ok(self.u32()? as usize)
    }
    fn words(&mut self) -> io::Result<Vec<u32>> {
        let count = self.count()?;
        Ok(self.take(count * 4)?.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().expect("four bytes"))).collect())
    }
    fn images(&mut self) -> io::Result<Vec<Vec<u32>>> {
        (0..self.count()?).map(|_| self.words()).collect()
    }
    fn string(&mut self) -> io::Result<String> {
        let count = self.count()?;
        Ok(String::from_utf8_lossy(self.take(count)?).into_owned())
    }
    fn optional(&mut self) -> io::Result<Option<u64>> {
        let (present, value) = (self.u8()? != 0, self.u64()?);
        Ok(present.then_some(value))
    }
    fn request(&mut self, version: u32) -> io::Result<ProgramRequest> {
        let (guest_address, blob_address, blob_bytes) = (self.u64()?, self.u64()?, self.u32()?);
        let stage = match self.u8()? {
            0 => ShaderStage::Compute,
            1 => ShaderStage::Vertex,
            2 => ShaderStage::Fragment,
            other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("shader stage {other}"))),
        };
        let (wave_size, guest_rsrc1, guest_rsrc2) = (self.u8()?, self.u32()?, self.u32()?);
        let has_pixel = self.u8()? != 0;
        let pixel = PixelInterface { input_ena: self.u32()?, input_addr: self.u32()?, col_format: self.u32()?, z_format: self.u32()?, dual_source_blend: self.u8()? != 0 };
        let second_half = self.u64()?;
        let mut user_data = [0u32; 32];
        for word in &mut user_data {
            *word = self.u32()?;
        }
        let link = LinkInputs { second_half, user_data, user_data_sgpr: self.u8()?, user_sgprs: self.u8()?, unknown_user_data: self.u32()? };
        let ring = self.optional()?;
        let bytes_per_se = self.u32()?;
        let shader_engines = if version >= 5 { self.u32()? } else { 2 };
        if ring.is_some() && (!(1..=8).contains(&shader_engines) || bytes_per_se.checked_mul(shader_engines).is_none()) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid attribute ring capacity"));
        }
        Ok(ProgramRequest {
            guest_address,
            blob_address,
            blob_bytes,
            stage,
            wave_size,
            guest_rsrc1,
            guest_rsrc2,
            pixel: has_pixel.then_some(pixel),
            link,
            attribute_ring: ring.map(|address| AttributeRing { address, bytes_per_se, shader_engines }),
            vertex_stage: if self.u8()? != 0 { VertexStage::LsHs } else { VertexStage::EsGs },
            es_input: match self.u8()? {
                0 => EsInput::Vertex,
                1 => EsInput::Domain,
                2 if version >= 6 => EsInput::Geometry4,
                3 if version >= 6 => EsInput::Mesh1d,
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "ES input ABI")),
            },
            scratch_bytes_per_lane: self.u32()?,
        })
    }
    fn record(&mut self, version: u32) -> io::Result<TranslationRecord> {
        let host_address = self.u64()?;
        let request = self.request(version)?;
        let (dwords, stub) = (self.u32()?, self.u8()? != 0);
        let regions = (0..self.count()?).map(|_| Ok((self.u64()?, self.u32()?))).collect::<io::Result<_>>()?;
        let second_half = self.optional()?;
        let link_cell = self.optional()?.map(|offset| offset as u32);
        let inline_guest = self.optional()?;
        let (inline_host, inline_bytes) = (self.u64()?, self.u32()?);
        let read_only = version >= 4 && self.u8()? != 0;
        Ok(TranslationRecord { host_address, request, dwords, stub, regions, second_half, link_cell,
            inline_data: inline_guest.map(|guest_address| shader::InlineData { guest_address, host_address: inline_host, bytes: inline_bytes, read_only }) })
    }
    fn targets(&mut self) -> io::Result<TranslationTargets> {
        let isa = *TargetIsa::ALL.get(usize::from(self.u8()?)).ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "target ISA"))?;
        Ok(TranslationTargets { isa, descriptor_lut: self.u64()?, gds_buffer: self.u64()?, mip_stats_table: self.u64()?, image_reports: self.optional()?, link_table: self.optional()? })
    }
    fn queue(&mut self) -> io::Result<QueueId> {
        let (tag, index) = (self.u8()?, self.u8()?);
        match tag {
            0 => Ok(QueueId::Graphics),
            1 => Ok(QueueId::Compute),
            2 => Ok(QueueId::ComputeQueue(index)),
            3 => Ok(QueueId::Driver),
            other => Err(io::Error::new(io::ErrorKind::InvalidData, format!("queue tag {other}"))),
        }
    }
}

impl Index {
    fn encode(&self) -> Vec<u8> {
        let mut out = Out(Vec::new());
        out.count(self.regions.len());
        for region in &self.regions {
            out.u8(match region.kind {
                RegionKind::Backing => 0,
                RegionKind::Mirror => 1,
                RegionKind::Driver => 2,
                RegionKind::Program => 3,
            });
            out.u64(region.id);
            out.u64(region.address);
            out.u64(region.bytes);
            out.u8(region.policy);
            out.u64(region.data);
            out.count(region.pages.len());
            out.0.extend(&region.pages);
        }
        out.count(self.bindings.len());
        for binding in &self.bindings {
            [binding.guest, binding.bytes, binding.backing, binding.offset].into_iter().for_each(|value| out.u64(value));
        }
        out.count(self.sparse.len());
        for &(address, bytes) in &self.sparse {
            out.u64(address);
            out.u64(bytes);
        }
        out.count(self.queues.len());
        for queue in &self.queues {
            out.queue(queue.queue);
            out.words(&queue.preamble);
            out.images(&queue.images);
        }
        out.count(self.batches.len());
        for batch in &self.batches {
            out.queue(batch.queue);
            out.u64(batch.serial);
            out.words(&batch.preamble);
            out.images(&batch.images);
            out.count(batch.stubs.len());
            for &(address, dwords) in &batch.stubs {
                out.u64(address);
                out.u32(dwords);
            }
            out.u8(u8::from(batch.flip));
            out.count(batch.completed.len());
            for &(queue, serial) in &batch.completed {
                out.queue(queue);
                out.u64(serial);
            }
            out.count(batch.buffers.len());
            for (address, words) in &batch.buffers {
                out.u64(*address);
                out.words(words);
            }
        }
        out.count(self.labels.len());
        for &(address, value) in &self.labels {
            out.u64(address);
            out.u64(value);
        }
        out.count(self.images.len());
        for image in &self.images {
            out.u64(image.base);
            image.words.into_iter().for_each(|word| out.u64(word));
            out.u8(u8::from(image.written));
        }
        out.count(self.programs.len());
        for &(host, guest, stage) in &self.programs {
            out.u64(host);
            out.u64(guest);
            out.u8(stage);
        }
        out.count(self.names.len());
        for (name, value) in &self.names {
            out.string(name);
            out.u64(*value);
        }
        out.count(self.translations.len());
        self.translations.iter().for_each(|record| out.record(record));
        out.u8(u8::from(self.translation_targets.is_some()));
        if let Some(targets) = &self.translation_targets {
            out.targets(targets);
        }
        out.count(self.translation_switches.len());
        for (name, value) in &self.translation_switches {
            out.string(name);
            out.string(value);
        }
        out.0
    }

    fn decode(bytes: &[u8], version: u32) -> io::Result<Self> {
        let mut input = In(bytes);
        let mut index = Self::default();
        for _ in 0..input.count()? {
            let kind = match input.u8()? {
                0 => RegionKind::Backing,
                1 => RegionKind::Mirror,
                2 => RegionKind::Driver,
                3 => RegionKind::Program,
                other => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("region kind {other}"))),
            };
            let (id, address, bytes, policy, data) = (input.u64()?, input.u64()?, input.u64()?, input.u8()?, input.u64()?);
            let count = input.count()?;
            index.regions.push(Region { kind, id, address, bytes, policy, data, pages: input.take(count)?.to_vec() });
        }
        for _ in 0..input.count()? {
            index.bindings.push(Binding { guest: input.u64()?, bytes: input.u64()?, backing: input.u64()?, offset: input.u64()? });
        }
        for _ in 0..input.count()? {
            index.sparse.push((input.u64()?, input.u64()?));
        }
        for _ in 0..input.count()? {
            index.queues.push(QueueInit { queue: input.queue()?, preamble: input.words()?, images: input.images()? });
        }
        for _ in 0..input.count()? {
            let (queue, serial, preamble, images) = (input.queue()?, input.u64()?, input.words()?, input.images()?);
            let stubs = (0..input.count()?).map(|_| Ok((input.u64()?, input.u32()?))).collect::<io::Result<_>>()?;
            let flip = input.u8()? != 0;
            let completed = (0..input.count()?).map(|_| Ok((input.queue()?, input.u64()?))).collect::<io::Result<_>>()?;
            let buffers = (0..input.count()?).map(|_| Ok((input.u64()?, input.words()?))).collect::<io::Result<_>>()?;
            index.batches.push(Batch { queue, serial, preamble, images, stubs, flip, completed, buffers });
        }
        for _ in 0..input.count()? {
            index.labels.push((input.u64()?, input.u64()?));
        }
        for _ in 0..input.count()? {
            let base = input.u64()?;
            let mut words = [0; 7];
            for word in &mut words {
                *word = input.u64()?;
            }
            index.images.push(Image { base, words, written: input.u8()? != 0 });
        }
        for _ in 0..input.count()? {
            index.programs.push((input.u64()?, input.u64()?, input.u8()?));
        }
        for _ in 0..input.count()? {
            let name = input.string()?;
            index.names.push((name, input.u64()?));
        }
        if version >= 3 {
            for _ in 0..input.count()? {
                index.translations.push(input.record(version)?);
            }
            index.translation_targets = if input.u8()? != 0 { Some(input.targets()?) } else { None };
            for _ in 0..input.count()? {
                let name = input.string()?;
                index.translation_switches.push((name, input.string()?));
            }
        }
        Ok(index)
    }

    /// The header of a file whose regions are still to be written.
    pub fn start(file: &mut File) -> io::Result<()> {
        file.write_all(MAGIC)?;
        file.write_all(&VERSION.to_le_bytes())?;
        file.write_all(&0u64.to_le_bytes())
    }

    /// Ends a file whose regions end at `at`: the index, then its offset in the header.
    pub fn finish(&self, file: &mut File, at: u64) -> io::Result<()> {
        file.seek(SeekFrom::Start(at))?;
        file.write_all(&self.encode())?;
        file.seek(SeekFrom::Start(12))?;
        file.write_all(&at.to_le_bytes())?;
        file.flush()
    }

    pub fn read(file: &mut File) -> io::Result<Self> {
        let mut header = [0u8; DATA_START as usize];
        file.seek(SeekFrom::Start(0))?;
        file.read_exact(&mut header)?;
        let version = u32::from_le_bytes(header[8..12].try_into().expect("four bytes"));
        if &header[..8] != MAGIC || !(2..=VERSION).contains(&version) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a frame snapshot of a version this build reads"));
        }
        let at = u64::from_le_bytes(header[12..].try_into().expect("eight bytes"));
        if at == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "the snapshot was not finished"));
        }
        file.seek(SeekFrom::Start(at))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        Self::decode(&bytes, version)
    }

    pub fn name(&self, name: &str) -> Option<u64> {
        self.names.iter().find(|(known, _)| known == name).map(|&(_, value)| value)
    }
}

/// The snapshot a Razor GPU capture was made from, as the capture names it (PLAN.html §15.7): a
/// memory block of the capture's own that Razor's replay stream carries like the rest of its
/// memory, by which the replay end finds the snapshot to run. The block is "AGCRSNAP", u32
/// version 1, u32 bytes of the path, u64 bytes of the snapshot file, the SHA-256 of the file's
/// header and index, and the path (UTF-8). The digest tells a snapshot rewritten under the same
/// path from the one the capture was made from.
pub struct Identity {
    pub path: std::path::PathBuf,
    bytes: u64,
    digest: [u8; 32],
}

impl Identity {
    /// Where a capture puts the block: the start of the PS5's user window from 9 TiB.
    pub const ADDRESS: u64 = 0x0900_0000_0000;
    const MAGIC: &'static [u8; 8] = b"AGCRSNAP";
    const VERSION: u32 = 1;

    pub fn of(path: &std::path::Path) -> io::Result<Self> {
        let path = std::fs::canonicalize(path)?;
        let (bytes, digest) = Self::measure(&path)?;
        Ok(Self { path, bytes, digest })
    }

    /// The file's length and the digest of its header and index.
    fn measure(path: &std::path::Path) -> io::Result<(u64, [u8; 32])> {
        use sha2::{Digest, Sha256};
        let mut file = File::open(path)?;
        let bytes = file.metadata()?.len();
        let mut header = [0u8; DATA_START as usize];
        file.read_exact(&mut header)?;
        let index = u64::from_le_bytes(header[12..20].try_into().expect("eight bytes"));
        if &header[..8] != MAGIC || !(DATA_START..=bytes).contains(&index) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a frame snapshot"));
        }
        let mut hasher = Sha256::new();
        hasher.update(header);
        file.seek(SeekFrom::Start(index))?;
        io::copy(&mut file, &mut hasher)?;
        Ok((bytes, hasher.finalize().into()))
    }

    pub fn encode(&self) -> Vec<u8> {
        let path = self.path.to_string_lossy();
        let mut block = Vec::with_capacity(56 + path.len());
        block.extend_from_slice(Self::MAGIC);
        block.extend_from_slice(&Self::VERSION.to_le_bytes());
        block.extend_from_slice(&(path.len() as u32).to_le_bytes());
        block.extend_from_slice(&self.bytes.to_le_bytes());
        block.extend_from_slice(&self.digest);
        block.extend_from_slice(path.as_bytes());
        block
    }

    pub fn decode(block: &[u8]) -> Option<Self> {
        if block.len() < 56 || &block[..8] != Self::MAGIC || u32::from_le_bytes(block[8..12].try_into().ok()?) != Self::VERSION {
            return None;
        }
        let length = u32::from_le_bytes(block[12..16].try_into().ok()?) as usize;
        let path = std::str::from_utf8(block.get(56..56 + length)?).ok()?;
        Some(Self { path: path.into(), bytes: u64::from_le_bytes(block[16..24].try_into().ok()?), digest: block[24..56].try_into().ok()? })
    }

    /// Whether the file at the path is still the snapshot named.
    pub fn check(&self) -> io::Result<bool> {
        Ok(Self::measure(&self.path)? == (self.bytes, self.digest))
    }
}
