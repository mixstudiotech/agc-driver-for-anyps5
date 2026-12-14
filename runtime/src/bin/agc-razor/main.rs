//! `agc-razor [--view] <frame.bin> <capture.rzrgpu>`: a frame snapshot (PLAN.html §15.4) as a
//! Razor GPU capture, to look at the frame with Razor GPU.
//!
//! The capture is a normal capture (CaptureType 0): the GPU address space the frame ran in, the
//! bytes of it the snapshot has, and the title's batches as submissions of the command buffers
//! their stubs chain to, each with the history of the packets it ran as Razor's own walker finds
//! them (`history.rs`). Of a GPU mini capture, which Razor walks itself, it shows no program's
//! instructions without the program's debug file and debugs no shader. The address space is the guest's
//! bindings, the mirror's runs of driver memory and the driver's own allocations, each mapped
//! onto a physical range of its own region, so that two bindings of one backing share it. Memory
//! is the end of the frame, as the snapshot holds it, with the command memory of the batches put
//! back as they had it: a capture of this kind has one state of memory, so where two batches had
//! different bytes the later one's are kept, and the bytes that differed are counted.
//!
//! The command memory is the host's PM4, whose programs are the host's translations: Razor finds
//! a program by the PS5 compiler's footer behind it and has none for those. `--view` makes a
//! capture to look at, which no longer runs: the program registers point back at the title's own
//! programs, in the register tables the packets load them from (LOAD_SH_REG_INDEX, offset and
//! data pairs) and in SET_SH_REG; the packets the PS5 has no use for become NOPs of their size
//! (CONTEXT_REG_RMW, which only writes gfx11's FDCC_CONTROL, and the legacy register LOADs of a
//! reset); and the graphics queue's register shadow, as the frame left it, is set by a command
//! buffer of its own before the first graphics submission, since a submission's preamble loads
//! it from there and the title leaves registers it does not change to it. That buffer also sets
//! the colour slots' CMASK and FMASK registers, which Razor needs of a colour target and gfx11
//! does not have, to zero. The other registers keep the host's encodings, which Razor reads as
//! the PS5's: where the two differ (colour and depth target formats), Razor's view is wrong.
//!
//! The snapshot is guest content, and so is the capture: both stay on the machine that ran the
//! title. What this prints is counts.
//!
//! The capture names the snapshot (`Identity`) for the replay end (agc-player's `replay.rs`).

mod capture;
mod history;
mod metadata;
mod view;

use agcdrv::backend::va;
use agcdrv::gpu::agc::packet_dwords;
use agcdrv::gpu::agc::snapshot::file::{Identity, Index, QueueId, Region, RegionKind, PAGE};
use capture::{Capture, Mapping, Pipe};
use history::History;
use metadata::Metadata;
use view::TargetRegisters;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The most pages one memory block carries.
const BLOCK_PAGES: usize = 256;
/// Where `--view` puts its command buffer of the register state: the start of the PS5's user
/// window from 8 TiB, the only one above the guest's that Razor reads memory in (it finds none
/// at the driver's addresses from 2 TiB). The conversion stops if a piece is there.
const STATE_ADDRESS: u64 = 0x0800_0000_0000;

/// A part of a region at a GPU address.
#[derive(Clone, Copy)]
struct Piece {
    address: u64,
    bytes: u64,
    region: usize,
    offset: u64,
}

/// Where in the file the pages of a region the snapshot has are: the pages kept before each
/// byte of its bitmap.
struct Pages(Vec<u32>);

impl Pages {
    fn new(region: &Region) -> Self {
        Self(region.pages.iter().scan(0, |kept, byte| {
            let before = *kept;
            *kept += byte.count_ones();
            Some(before)
        }).collect())
    }

    /// The file offset of `page`, which the file has.
    fn at(&self, region: &Region, page: usize) -> u64 {
        let below = (region.pages[page / 8] & ((1u16 << (page % 8)) - 1) as u8).count_ones();
        region.data + u64::from(self.0[page / 8] + below) * PAGE as u64
    }
}

/// The snapshot's memory by GPU address: the guest's bindings, the mirror's runs of driver
/// memory and the driver's own allocations, each a part of a region whose kept pages the file
/// has.
struct Snapshot {
    file: File,
    index: Index,
    /// By address.
    pieces: Vec<Piece>,
    pages: Vec<Pages>,
}

impl Snapshot {
    fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path).map_err(io_error("opening the snapshot"))?;
        let index = Index::read(&mut file).map_err(io_error("reading the snapshot's index"))?;
        let backing_of: HashMap<u64, usize> = index.regions.iter().enumerate().filter(|(_, region)| region.kind == RegionKind::Backing).map(|(place, region)| (region.id, place)).collect();
        let mut pieces = Vec::new();
        for binding in &index.bindings {
            let region = *backing_of.get(&binding.backing).ok_or_else(|| format!("the binding at 0x{:x} names backing {} the snapshot does not have", binding.guest, binding.backing))?;
            pieces.push(Piece { address: binding.guest, bytes: binding.bytes, region, offset: binding.offset });
        }
        for (region, item) in index.regions.iter().enumerate() {
            match item.kind {
                RegionKind::Backing => {}
                RegionKind::Mirror => pieces.push(Piece { address: va::mirror(item.address), bytes: item.id.min(item.bytes), region, offset: 0 }),
                RegionKind::Driver | RegionKind::Program => pieces.push(Piece { address: item.address, bytes: item.bytes, region, offset: 0 }),
            }
        }
        pieces.sort_unstable_by_key(|piece| piece.address);
        let pages = index.regions.iter().map(Pages::new).collect();
        Ok(Self { file, index, pieces, pages })
    }

    /// The piece that has `address`.
    fn piece(&self, address: u64) -> Option<usize> {
        let after = self.pieces.partition_point(|piece| piece.address <= address);
        after.checked_sub(1).filter(|&place| address < self.pieces[place].address + self.pieces[place].bytes)
    }

    /// Pages `start..end` of a piece's region into `out`, zero where the file has none.
    fn region_pages(&mut self, piece: usize, start: usize, end: usize, out: &mut [u8]) -> io::Result<()> {
        let place = self.pieces[piece].region;
        let region = &self.index.regions[place];
        let mut at = start;
        while at < end {
            let kept = region.has(at);
            let mut stop = at + 1;
            while stop < end && region.has(stop) == kept {
                stop += 1;
            }
            let part = &mut out[(at - start) * PAGE..(stop - start) * PAGE];
            if kept {
                self.file.seek(SeekFrom::Start(self.pages[place].at(region, at)))?;
                self.file.read_exact(part)?;
            } else {
                part.fill(0);
            }
            at = stop;
        }
        Ok(())
    }

    /// Reads `out.len()` bytes at `address`; false when some of them are not mapped.
    fn read(&mut self, address: u64, out: &mut [u8]) -> io::Result<bool> {
        let page_bytes = PAGE as u64;
        let mut done = 0;
        let mut pages = vec![0u8; PAGE];
        while done < out.len() {
            let at = address + done as u64;
            let Some(piece) = self.piece(at) else { return Ok(false) };
            let in_region = self.pieces[piece].offset + (at - self.pieces[piece].address);
            let page = (in_region / page_bytes) as usize;
            self.region_pages(piece, page, page + 1, &mut pages)?;
            let from = (in_region % page_bytes) as usize;
            let piece_end = self.pieces[piece].address + self.pieces[piece].bytes;
            let count = (PAGE - from).min(out.len() - done).min((piece_end - at) as usize);
            out[done..done + count].copy_from_slice(&pages[from..from + count]);
            done += count;
        }
        Ok(true)
    }
}

/// Disjoint byte ranges, a later write over an earlier one.
#[derive(Default)]
struct Overlay {
    ranges: BTreeMap<u64, Vec<u8>>,
    /// Bytes a later write had different from an earlier one.
    differing: u64,
}

impl Overlay {
    fn write(&mut self, address: u64, bytes: Vec<u8>) {
        let end = address + bytes.len() as u64;
        let overlapping: Vec<u64> = self.within(address, end).map(|(start, _)| start).collect();
        for start in overlapping {
            let data = self.ranges.remove(&start).expect("found above");
            let stop = start + data.len() as u64;
            let (from, to) = (start.max(address), stop.min(end));
            let old = &data[(from - start) as usize..(to - start) as usize];
            let new = &bytes[(from - address) as usize..(to - address) as usize];
            self.differing += old.iter().zip(new).filter(|(a, b)| a != b).count() as u64;
            if start < address {
                self.ranges.insert(start, data[..(address - start) as usize].to_vec());
            }
            if stop > end {
                self.ranges.insert(end, data[(end - start) as usize..].to_vec());
            }
        }
        self.ranges.insert(address, bytes);
    }

    /// The ranges that meet `[start, end)`.
    fn within(&self, start: u64, end: u64) -> impl Iterator<Item = (u64, &[u8])> {
        self.ranges.range(..end).rev().take_while(move |(&at, data)| at + data.len() as u64 > start).map(|(&at, data)| (at, data.as_slice()))
    }

    /// Puts what meets `out`, which is the memory at `address`, into it. Returns the bytes put.
    fn apply(&self, address: u64, out: &mut [u8]) -> u64 {
        let end = address + out.len() as u64;
        let mut put = 0;
        for (at, data) in self.within(address, end) {
            let (from, to) = (at.max(address), (at + data.len() as u64).min(end));
            out[(from - address) as usize..(to - address) as usize].copy_from_slice(&data[(from - at) as usize..(to - at) as usize]);
            put += to - from;
        }
        put
    }

    fn bytes(&self) -> u64 {
        self.ranges.values().map(|data| data.len() as u64).sum()
    }

    /// Whether the ranges have all of `[start, end)`.
    fn covers(&self, start: u64, end: u64) -> bool {
        self.within(start, end).map(|(at, data)| (at + data.len() as u64).min(end) - at.max(start)).sum::<u64>() == end - start
    }
}

/// The capture's memory as Razor reads it: the snapshot's, with the layers the capture puts over
/// it (the command memory, the patched tables, the register state).
struct CaptureMemory<'a> {
    snapshot: &'a mut Snapshot,
    layers: [&'a Overlay; 3],
}

impl history::Memory for CaptureMemory<'_> {
    fn read(&mut self, address: u64, out: &mut [u8]) -> io::Result<bool> {
        let end = address + out.len() as u64;
        if !self.layers.iter().any(|layer| layer.covers(address, end)) && !self.snapshot.read(address, out)? {
            return Ok(false);
        }
        for layer in self.layers {
            layer.apply(address, out);
        }
        Ok(true)
    }
}

/// What `--view` changes: the program registers pointed back at the guest's programs, the
/// colour and depth target registers in the PS5's encodings, and the packets the PS5 does not
/// have.
struct View {
    /// A translation's address, the guest program's.
    programs: HashMap<u64, u64>,
    targets: TargetRegisters,
    /// The register tables patched, by address, as patched.
    tables: Overlay,
    seen: HashSet<u64>,
    back: u64,
    unknown: u64,
    split: u64,
    /// Target register values put in the PS5's encoding: in packets, in tables, in the state.
    encoded: [u64; 3],
    /// Colour infos in context tables whose DCC enable no companion said.
    unsure: u64,
    /// The SH and the context register tables loaded, in guest memory and elsewhere.
    places: [[u64; 2]; 2],
    /// The driver's own dispatches made NOPs.
    passes: u64,
    /// The guest programs the view points at.
    guest_programs: HashSet<u64>,
    /// Of those, the programs whose metadata parses, and the UsageMask data block specs hidden.
    metadata: [u64; 2],
    /// Programs without metadata: not in the snapshot, without a footer, with bad metadata, whose
    /// node tree does not parse.
    unparsed: [u64; 4],
    /// Packets made NOPs, by opcode.
    silenced: BTreeMap<u32, u64>,
}

impl View {
    /// SPI_SHADER_PGM_LO of PS, GS, ES, HS, LS and COMPUTE_PGM_LO, as SH dwords from 0x2c00.
    const PROGRAM_LO: [u32; 6] = [0x008, 0x088, 0x0c8, 0x108, 0x148, 0x20c];
    const NOP: u32 = 0x10;
    const CONTEXT_REG_RMW: u32 = 0x51;
    const LOAD_UCONFIG_REG: u32 = 0x5e;
    const LOAD_SH_REG: u32 = 0x5f;
    const LOAD_CONTEXT_REG: u32 = 0x61;
    const LOAD_SH_REG_INDEX: u32 = 0x63;
    const SET_CONTEXT_REG: u32 = 0x69;
    const SET_SH_REG: u32 = 0x76;
    const LOAD_CONTEXT_REG_INDEX: u32 = 0x9f;
    const DISPATCH_DIRECT: u32 = 0x15;
    const DISPATCH_INDIRECT: u32 = 0x16;
    /// COMPUTE_PGM_LO and COMPUTE_PGM_HI, as SH dwords from 0x2c00.
    const COMPUTE_PGM: [u32; 2] = [0x20c, 0x20d];
    /// The high half of a program address every translation has: the driver's code lies from
    /// 2 TiB (`va::RUNTIME_BASE`), where a title's program is below 1 TiB and has high half 0.
    const HOST_HIGH_HALF: u32 = (va::RUNTIME_BASE >> 40) as u32;

    fn new(index: &Index) -> Self {
        Self {
            programs: index.programs.iter().map(|&(host, guest, _)| (host, guest)).collect(),
            targets: TargetRegisters::new(),
            tables: Overlay::default(),
            seen: HashSet::new(),
            back: 0,
            unknown: 0,
            split: 0,
            encoded: [0; 3],
            unsure: 0,
            places: [[0; 2]; 2],
            passes: 0,
            guest_programs: HashSet::new(),
            metadata: [0; 2],
            unparsed: [0; 4],
            silenced: BTreeMap::new(),
        }
    }

    /// The direct address and the pairs of a LOAD_*_REG_INDEX of offset and data pairs.
    fn indexed_load(packet: &[u32]) -> Option<(u64, usize)> {
        (packet.len() >= 5 && packet[1] & 3 == 0 && packet[3] >> 31 == 1)
            .then(|| (u64::from(packet[1] & !3) | u64::from(packet[2] & 0xffff) << 32, (packet[4] & 0x3fff) as usize))
    }

    /// The guest program for the pair `lo`, `hi` names, as the pair. A guest program's high
    /// half is 0 (it lies below 1 TiB), and so is every program high half the view leaves.
    fn guest(&mut self, lo: u32, hi: u32) -> Option<(u32, u32)> {
        let host = u64::from(lo) << 8 | u64::from(hi & 0xff) << 40;
        match self.programs.get(&host) {
            Some(&guest) => {
                self.back += 1;
                self.guest_programs.insert(guest);
                Some(((guest >> 8) as u32, (hi & !0xff) | ((guest >> 40) & 0xff) as u32))
            }
            None => {
                self.unknown += 1;
                None
            }
        }
    }

    /// Walks every range of `commands` (a range starts at a packet): points back the pairs
    /// SET_SH_REG writes in place and the pairs of the tables LOAD_SH_REG_INDEX loads, puts the
    /// target registers SET_CONTEXT_REG writes and LOAD_CONTEXT_REG_INDEX's tables hold in the
    /// PS5's encodings, and makes the packets the PS5 does not have NOPs. A context LOAD's
    /// companions (CONTEXT_REG_RMW of FDCC_CONTROL, right after it) say which colour slots its
    /// table enables DCC on. The driver's own compute passes (`CopyKernel`: COMPUTE_PGM_LO and
    /// COMPUTE_PGM_HI set one at a time, to a program that is no translation of the title's)
    /// have no PS5 program and are not part of what the PS5 runs: their dispatches become NOPs.
    /// A dispatch whose program was set in another range stays.
    fn point_back(&mut self, snapshot: &mut Snapshot, commands: &mut Overlay) -> io::Result<()> {
        let word = |data: &[u8], at: usize| u32::from_le_bytes(data[at..at + 4].try_into().expect("four bytes"));
        let packet = |data: &[u8], at: usize, count: usize| -> Vec<u32> { (0..count).map(|place| word(data, at + place * 4)).collect() };
        let mut loads = Vec::new();
        let mut context_loads = Vec::new();
        for data in commands.ranges.values_mut() {
            let mut at = 0;
            // The compute program this range set, when it set one: its halves, and whether it
            // is the driver's.
            let mut halves = [None; 2];
            let mut driver_program = false;
            // The high half of each program register this range wrote alone, by stage.
            let mut high_halves: HashMap<u32, u32> = HashMap::new();
            while at + 4 <= data.len() {
                let Some(count) = packet_dwords(word(data, at)).filter(|&count| at + count * 4 <= data.len()) else { break };
                let opcode = (word(data, at) >> 8) & 0xff;
                if opcode == Self::SET_CONTEXT_REG && count >= 3 {
                    let first = word(data, at + 4) & 0xffff;
                    for place in 0..count - 2 {
                        let value_at = at + 8 + place * 4;
                        if let Some(guest) = self.targets.guest(first + place as u32, word(data, value_at), None) {
                            data[value_at..value_at + 4].copy_from_slice(&guest.to_le_bytes());
                            self.encoded[0] += 1;
                        }
                    }
                } else if opcode == Self::LOAD_CONTEXT_REG_INDEX && count >= 5 {
                    if let Some((address, pairs)) = Self::indexed_load(&packet(data, at, count)) {
                        let mut dcc = [None; 8];
                        let mut next = at + count * 4;
                        while next + 16 <= data.len() && (word(data, next) >> 8) & 0xff == Self::CONTEXT_REG_RMW {
                            let rmw = packet(data, next, 4);
                            if let Some(slot) = TargetRegisters::fdcc_slot(rmw[1] & 0xffff).filter(|_| TargetRegisters::dcc_enabled(rmw[2])) {
                                dcc[slot as usize] = Some(TargetRegisters::dcc_enabled(rmw[3]));
                            }
                            next += 16;
                        }
                        context_loads.push((address, pairs, dcc));
                    }
                } else if opcode == Self::SET_SH_REG && count >= 3 {
                    let first = word(data, at + 4) & 0xffff;
                    if let Some(half) = Self::COMPUTE_PGM.iter().position(|&register| register == first).filter(|_| count == 3) {
                        halves[half] = Some(word(data, at + 8));
                        if let [Some(lo), Some(hi)] = halves {
                            driver_program = !self.programs.contains_key(&(u64::from(lo) << 8 | u64::from(hi & 0xff) << 40));
                        }
                    }
                    // A high half written alone: the guest's, 0, once a driver program is told
                    // from the title's by it.
                    if count == 3 && Self::PROGRAM_LO.contains(&(first - 1)) {
                        let value = word(data, at + 8);
                        high_halves.insert(first - 1, value & 0xff);
                        data[at + 8..at + 12].copy_from_slice(&(value & !0xff).to_le_bytes());
                    }
                    for place in 0..count - 2 {
                        if !Self::PROGRAM_LO.contains(&(first + place as u32)) {
                            continue;
                        }
                        if place + 1 >= count - 2 {
                            // A low half alone: its high half is the last this range wrote, else
                            // the translations' (the shadow's).
                            let lo_at = at + 8 + place * 4;
                            let hi = high_halves.get(&(first + place as u32)).copied().unwrap_or(Self::HOST_HIGH_HALF);
                            match self.guest(word(data, lo_at), hi) {
                                Some((lo, _)) => data[lo_at..lo_at + 4].copy_from_slice(&lo.to_le_bytes()),
                                None => self.split += 1,
                            }
                            continue;
                        }
                        let (lo_at, hi_at) = (at + 8 + place * 4, at + 12 + place * 4);
                        if let Some((lo, hi)) = self.guest(word(data, lo_at), word(data, hi_at)) {
                            data[lo_at..lo_at + 4].copy_from_slice(&lo.to_le_bytes());
                            data[hi_at..hi_at + 4].copy_from_slice(&hi.to_le_bytes());
                        }
                        if first + place as u32 == Self::COMPUTE_PGM[0] {
                            driver_program = false;
                        }
                    }
                } else if opcode == Self::LOAD_SH_REG_INDEX && count >= 5 {
                    loads.extend(Self::indexed_load(&packet(data, at, count)));
                    // The title's programs come in its tables.
                    driver_program = false;
                } else if (opcode == Self::DISPATCH_DIRECT || opcode == Self::DISPATCH_INDIRECT) && driver_program {
                    let header = (word(data, at) & !0xff00) | Self::NOP << 8;
                    data[at..at + 4].copy_from_slice(&header.to_le_bytes());
                    self.passes += 1;
                } else if [Self::CONTEXT_REG_RMW, Self::LOAD_UCONFIG_REG, Self::LOAD_SH_REG, Self::LOAD_CONTEXT_REG].contains(&opcode) {
                    let header = (word(data, at) & !0xff00) | Self::NOP << 8;
                    data[at..at + 4].copy_from_slice(&header.to_le_bytes());
                    *self.silenced.entry(opcode).or_default() += 1;
                }
                at += count * 4;
            }
        }
        for (address, pairs) in loads {
            if !self.seen.insert(address) {
                continue;
            }
            self.places[0][usize::from(address >= va::GUEST_END)] += 1;
            let mut table = vec![0u8; pairs * 8];
            if !snapshot.read(address, &mut table)? {
                continue;
            }
            commands.apply(address, &mut table);
            let registers: HashMap<u32, usize> = (0..pairs).map(|pair| (word(&table, pair * 8) & 0xffff, pair * 8 + 4)).collect();
            let mut changed = false;
            for lo_offset in Self::PROGRAM_LO {
                let Some(&lo_at) = registers.get(&lo_offset) else { continue };
                let Some(&hi_at) = registers.get(&(lo_offset + 1)) else {
                    self.split += 1;
                    continue;
                };
                if let Some((lo, hi)) = self.guest(word(&table, lo_at), word(&table, hi_at)) {
                    table[lo_at..lo_at + 4].copy_from_slice(&lo.to_le_bytes());
                    table[hi_at..hi_at + 4].copy_from_slice(&hi.to_le_bytes());
                    changed = true;
                }
            }
            if changed {
                self.tables.write(address, table);
            }
        }
        for (address, pairs, dcc) in context_loads {
            if !self.seen.insert(address) {
                continue;
            }
            self.places[1][usize::from(address >= va::GUEST_END)] += 1;
            let mut table = vec![0u8; pairs * 8];
            if !snapshot.read(address, &mut table)? {
                continue;
            }
            commands.apply(address, &mut table);
            let mut changed = false;
            for pair in 0..pairs {
                let (register, value_at) = (word(&table, pair * 8) & 0xffff, pair * 8 + 4);
                let slot = TargetRegisters::info_slot(register);
                let enabled = slot.and_then(|slot| dcc[slot as usize]);
                if slot.is_some() && enabled.is_none() {
                    self.unsure += 1;
                }
                if let Some(guest) = self.targets.guest(register, word(&table, value_at), enabled) {
                    table[value_at..value_at + 4].copy_from_slice(&guest.to_le_bytes());
                    self.encoded[1] += 1;
                    changed = true;
                }
            }
            if changed {
                self.tables.write(address, table);
            }
        }
        // The programs' metadata, as this Razor reads it.
        let mut programs: Vec<u64> = self.guest_programs.iter().copied().collect();
        programs.sort_unstable();
        for program in programs {
            let mut metadata = match Metadata::of(snapshot, program)? {
                Ok(metadata) => metadata,
                Err(why) => {
                    self.unparsed[why] += 1;
                    continue;
                }
            };
            let Some(hidden) = metadata.hide_block_usage_masks() else {
                self.unparsed[3] += 1;
                continue;
            };
            self.metadata[0] += 1;
            if hidden > 0 {
                self.metadata[1] += hidden as u64;
                self.tables.write(metadata.address, metadata.bytes);
            }
        }
        Ok(())
    }

    /// The register state the frame starts from, as packets that set it: what the first graphics
    /// batch's preamble loads from the queue's register shadow (LOAD_CONTEXT_REG, LOAD_SH_REG
    /// and LOAD_UCONFIG_REG, each a bank's image and its ranges, Mesa's `ac_build_load_reg`),
    /// as the frame left the shadow, set with SET_CONTEXT_REG, SET_SH_REG and SET_UCONFIG_REG.
    /// Razor takes a register as known once the commands it walks write it, and a title leaves
    /// registers it does not change to the shadow. Returns the packets and the registers set.
    fn state(&mut self, snapshot: &mut Snapshot) -> io::Result<Option<(Vec<u32>, usize)>> {
        /// A LOAD and the SET of its bank.
        const BANKS: [(u32, u32); 3] = [(View::LOAD_CONTEXT_REG, 0x69), (View::LOAD_SH_REG, View::SET_SH_REG), (View::LOAD_UCONFIG_REG, 0x79)];
        let Some(batch) = snapshot.index.batches.iter().find(|batch| batch.queue == QueueId::Graphics) else { return Ok(None) };
        // The bank image and the ranges (first dword, dwords) of every LOAD.
        let mut loads = Vec::new();
        for words in std::iter::once(&batch.preamble).chain(&batch.images) {
            let mut at = 0;
            while at < words.len() {
                let Some(count) = packet_dwords(words[at]).filter(|&count| at + count <= words.len()) else { break };
                let opcode = (words[at] >> 8) & 0xff;
                if let Some(&(_, set)) = BANKS.iter().find(|&&(load, _)| load == opcode).filter(|_| count >= 5) {
                    let base = u64::from(words[at + 1] & !3) | u64::from(words[at + 2] & 0xffff) << 32;
                    let ranges: Vec<(u32, u32)> = words[at + 3..at + count].chunks_exact(2).map(|pair| (pair[0] & 0xffff, pair[1] & 0x3fff)).collect();
                    loads.push((set, base, ranges));
                }
                at += count;
            }
        }
        if loads.is_empty() {
            return Ok(None);
        }
        let mut packets = Vec::new();
        let mut set_count = 0;
        let mut banks = Vec::new();
        for (set, base, ranges) in loads {
            for (first, dwords) in ranges.into_iter().filter(|&(_, dwords)| dwords > 0) {
                let mut values = vec![0u8; dwords as usize * 4];
                if !snapshot.read(base + u64::from(first) * 4, &mut values)? {
                    continue;
                }
                let values: Vec<u32> = values.chunks_exact(4).map(|value| u32::from_le_bytes(value.try_into().expect("four bytes"))).collect();
                banks.push((set, first, values));
            }
        }
        // The context registers in the PS5's encodings, with the DCC enable of each colour slot
        // from its FDCC_CONTROL in the shadow.
        let context: HashMap<u32, u32> = banks.iter().filter(|(set, ..)| *set == Self::SET_CONTEXT_REG)
            .flat_map(|(_, first, values)| values.iter().enumerate().map(move |(place, &value)| (first + place as u32, value))).collect();
        // Registers Razor reads of a colour target that the shadow does not have, zero: each
        // slot's CB_COLORn_CMASK and FMASK (gfx11 has neither), and the context register at
        // 0xa000 plus the slot, which Razor reads as the slot's "DB render control".
        for register in (0..8u32).flat_map(|slot| [0x31f + slot * 0xf, 0x321 + slot * 0xf, slot]).filter(|register| !context.contains_key(register)) {
            packets.extend([0xc000_0000 | 1 << 16 | Self::SET_CONTEXT_REG << 8, register, 0]);
            set_count += 1;
        }
        for (set, first, values) in &mut banks {
            if *set == Self::SET_SH_REG {
                // Program high halves: the guest's, as the programs now point at the title's.
                for (place, value) in values.iter_mut().enumerate() {
                    if Self::PROGRAM_LO.contains(&(*first + place as u32).wrapping_sub(1)) {
                        *value &= !0xff;
                    }
                }
                continue;
            }
            if *set != Self::SET_CONTEXT_REG {
                continue;
            }
            for (place, value) in values.iter_mut().enumerate() {
                let register = *first + place as u32;
                let dcc = TargetRegisters::info_slot(register).and_then(|slot| context.get(&TargetRegisters::fdcc_register(slot))).map(|&fdcc| TargetRegisters::dcc_enabled(fdcc));
                if let Some(guest) = self.targets.guest(register, *value, dcc) {
                    *value = guest;
                    self.encoded[2] += 1;
                }
            }
        }
        for (set, first, values) in banks {
            packets.push(0xc000_0000 | (values.len() as u32) << 16 | set << 8);
            packets.push(first);
            set_count += values.len();
            packets.extend(values);
        }
        Ok(Some((packets, set_count)))
    }
}

/// The hardware queue of a snapshot's queue: the title's graphics queue is graphics queue 0,
/// its compute queues are the compute pipes' queues in order.
fn pipe_of(queue: QueueId) -> Option<Pipe> {
    match queue {
        QueueId::Graphics => Some(Pipe::Graphics),
        QueueId::Compute => Some(Pipe::Compute(0, 0)),
        QueueId::ComputeQueue(index) => {
            let slot = usize::from(index) + 1;
            (slot < 64).then(|| Pipe::Compute((slot / 8) as u8, (slot % 8) as u8))
        }
        QueueId::Driver => None,
    }
}

fn io_error(what: &str) -> impl Fn(io::Error) -> String + '_ {
    move |error| format!("{what}: {error}")
}

fn run() -> Result<(), String> {
    let arguments: Vec<_> = std::env::args_os().skip(1).collect();
    let mut paths = Vec::new();
    let mut view = false;
    for arg in arguments {
        match arg.to_str() {
            Some("--view") => view = true,
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    let [source, target] = <[PathBuf; 2]>::try_from(paths).map_err(|_| "usage: agc-razor [--view] <frame.bin> <capture.rzrgpu>".to_string())?;
    let mut snapshot = Snapshot::open(&source)?;

    // The physical ranges: every region after the other, and a mapping of each piece onto its
    // part of its region.
    let mut physical = Vec::with_capacity(snapshot.index.regions.len());
    let mut next = 0u64;
    for region in &snapshot.index.regions {
        physical.push(next);
        next += region.bytes.next_multiple_of(64 << 10);
    }
    let pieces = snapshot.pieces.clone();
    let overlaps = pieces.windows(2).filter(|pair| pair[0].address + pair[0].bytes > pair[1].address).count();
    let mut offsets: Vec<(u64, u64)> = pieces.iter().map(|piece| (physical[piece.region] + piece.offset, piece.bytes)).collect();
    let mut mappings: Vec<Mapping> = pieces.iter().enumerate().map(|(place, piece)| {
        let region = &snapshot.index.regions[piece.region];
        let memory_type = match region.kind {
            // A backing that bypasses GL2 is write-combined; the rest is cached.
            RegionKind::Backing if region.policy == 0 => 3,
            RegionKind::Backing => 0,
            _ => 3,
        };
        Mapping { start: piece.address, end: piece.address + piece.bytes, offset_index: place as u32, offset_count: 1, protection: 0x33, memory_type }
    }).collect();

    // The command memory of the batches, as they had it.
    let mut commands = Overlay::default();
    for batch in snapshot.index.batches.iter().filter(|batch| pipe_of(batch.queue).is_some()) {
        for (address, words) in &batch.buffers {
            commands.write(*address, words.iter().flat_map(|word| word.to_le_bytes()).collect());
        }
    }
    let differing = commands.differing;
    let mut programs = View::new(&snapshot.index);
    let mut state = None;
    if view {
        programs.point_back(&mut snapshot, &mut commands).map_err(io_error("reading the snapshot"))?;
        state = programs.state(&mut snapshot).map_err(io_error("reading the snapshot"))?;
    }
    // The capture's own memory beside the snapshot's: the snapshot's name, by which the replay
    // end finds it (`replay.rs`), and in the view the register state, each at an address of its
    // own in the PS5's user windows.
    let mut own = Overlay::default();
    own.write(Identity::ADDRESS, Identity::of(&source).map_err(io_error("naming the snapshot"))?.encode());
    let mut state_buffer = state.as_ref().map(|(words, _)| (STATE_ADDRESS, words.len() as u64 * 4));
    if let Some((words, _)) = &state {
        own.write(STATE_ADDRESS, words.iter().flat_map(|word| word.to_le_bytes()).collect());
    }
    for (&address, data) in &own.ranges {
        let bytes = (data.len() as u64).next_multiple_of(64 << 10);
        if pieces.iter().any(|piece| piece.address < address + bytes && piece.address + piece.bytes > address) {
            return Err(format!("the snapshot has memory at 0x{address:x}, where the capture's own would go"));
        }
        offsets.push((next, bytes));
        mappings.push(Mapping { start: address, end: address + bytes, offset_index: offsets.len() as u32 - 1, offset_count: 1, protection: 0x33, memory_type: 3 });
        next += bytes;
    }
    let unmapped = commands.ranges.iter().filter(|(&at, data)| snapshot.piece(at).is_none_or(|place| at + data.len() as u64 > pieces[place].address + pieces[place].bytes)).count();

    let mut capture = Capture::create(&target).map_err(io_error("creating the capture"))?;
    let write = io_error("writing the capture");
    capture.kind(Capture::NORMAL, Capture::MANUAL).map_err(&write)?;
    capture.mappings(&offsets, &mappings).map_err(&write)?;

    // The memory: of every piece, the pages the snapshot has and those the command memory or a
    // patched table meets, in blocks of up to BLOCK_PAGES pages.
    let (mut blocks, mut written, mut put) = (0u64, 0u64, 0u64);
    let mut buffer = vec![0u8; BLOCK_PAGES * PAGE];
    let page_bytes = PAGE as u64;
    for (place, piece) in pieces.iter().enumerate() {
        let region = &snapshot.index.regions[piece.region];
        let (first, last) = ((piece.offset / page_bytes) as usize, (piece.offset + piece.bytes).div_ceil(page_bytes) as usize);
        let address_of = |page: usize| (piece.address + page as u64 * page_bytes).wrapping_sub(piece.offset);
        let overlaid = |page: usize| {
            let (start, end) = (address_of(page), address_of(page) + page_bytes);
            commands.within(start, end).next().is_some() || programs.tables.within(start, end).next().is_some()
        };
        let wanted: Vec<bool> = (first..last).map(|page| region.has(page) || overlaid(page)).collect();
        let mut page = first;
        while page < last {
            if !wanted[page - first] {
                page += 1;
                continue;
            }
            let start = page;
            while page < last && page - start < BLOCK_PAGES && wanted[page - first] {
                page += 1;
            }
            let run = &mut buffer[..(page - start) * PAGE];
            snapshot.region_pages(place, start, page, run).map_err(io_error("reading the snapshot"))?;
            // Only the piece's own bytes, when it starts or ends inside a page.
            let from = (start as u64 * page_bytes).max(piece.offset);
            let to = (page as u64 * page_bytes).min(piece.offset + piece.bytes);
            let address = piece.address + from - piece.offset;
            let data = &mut run[(from - start as u64 * page_bytes) as usize..(to - start as u64 * page_bytes) as usize];
            put += commands.apply(address, data);
            programs.tables.apply(address, data);
            capture.memory(address, data).map_err(&write)?;
            blocks += 1;
            written += data.len() as u64;
        }
    }

    for (&address, data) in &own.ranges {
        capture.memory(address, data).map_err(&write)?;
    }

    let mut batches = Vec::new();
    for batch in &snapshot.index.batches {
        let Some(pipe) = pipe_of(batch.queue) else { continue };
        let mut buffers: Vec<(u64, u64)> = batch.stubs.iter().map(|&(address, dwords)| (address, u64::from(dwords) * 4)).collect();
        if pipe == Pipe::Graphics {
            buffers.splice(0..0, state_buffer.take());
        }
        batches.push((batch.queue, pipe, buffers));
    }
    let mut memory = CaptureMemory { snapshot: &mut snapshot, layers: [&commands, &programs.tables, &own] };
    let mut history = History::new(&mut memory);
    let mut submissions: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    for (queue, pipe, buffers) in &batches {
        let entries = history.submission(pipe.slot(), *pipe == Pipe::Graphics, buffers).map_err(io_error("reading the snapshot"))?;
        capture.submit(*pipe, buffers, &entries).map_err(&write)?;
        let entry = submissions.entry(format!("{queue:?}")).or_default();
        entry.0 += 1;
        entry.1 += buffers.len() as u64;
        entry.2 += buffers.iter().map(|&(_, bytes)| bytes).sum::<u64>();
    }
    let walked = history.counts;
    let bytes = capture.finish().map_err(&write)?;

    let index = &snapshot.index;
    let mut kinds: BTreeMap<String, (usize, u64, u64)> = BTreeMap::new();
    for region in &index.regions {
        let entry = kinds.entry(format!("{:?}", region.kind)).or_default();
        entry.0 += 1;
        entry.1 += region.bytes;
        entry.2 += region.kept();
    }
    for (kind, (count, bytes, kept)) in &kinds {
        println!("regions {kind}: {count}, {} MiB, {} MiB kept", bytes >> 20, kept >> 20);
    }
    println!("bindings {}, sparse ranges {} (left unmapped), programs {}, images {}", index.bindings.len(), index.sparse.len(), index.programs.len(), index.images.len());
    println!("mappings {}, of which {overlaps} overlap the next", mappings.len());
    println!("memory {blocks} blocks, {} MiB", written >> 20);
    println!("command memory {} ranges, {} KiB, {} KiB put back, {differing} bytes a later batch had different, {unmapped} ranges not inside one mapping",
        commands.ranges.len(), commands.bytes() >> 10, put >> 10);
    if view {
        println!("programs pointed back at the guest's: {}, {} translations not in the snapshot, {} low halves alone naming no translation; {} register tables loaded, {} patched",
            programs.back, programs.unknown, programs.split, programs.seen.len(), programs.tables.ranges.len());
        println!("target registers in the PS5's encodings: {} in packets, {} in tables, {} in the state; {} colour infos in tables without a DCC companion",
            programs.encoded[0], programs.encoded[1], programs.encoded[2], programs.unsure);
        println!("register tables in guest memory and outside it: SH {} and {}, context {} and {}",
            programs.places[0][0], programs.places[0][1], programs.places[1][0], programs.places[1][1]);
        println!("the driver's own dispatches made NOPs: {}", programs.passes);
        println!("guest programs {}, {} with metadata that parses, {} UsageMask data block specs hidden; without: {:?} (not in the snapshot, no footer, bad metadata, bad tree)",
            programs.guest_programs.len(), programs.metadata[0], programs.metadata[1], programs.unparsed);
        let silenced: Vec<String> = programs.silenced.iter().map(|(opcode, count)| format!("0x{opcode:x} {count}")).collect();
        println!("packets made NOPs: {}; registers set from the shadow first: {}", silenced.join(", "), state.as_ref().map_or("none found".to_string(), |(words, registers)| format!("{registers} in {} dwords", words.len())));
    }
    for (queue, (count, buffers, bytes)) in &submissions {
        println!("submissions {queue}: {count}, {buffers} command buffers, {} KiB", bytes >> 10);
    }
    println!("history {} entries: {} packets, {} of them not run; {} chains, {} calls; COND_EXECs that skipped {}, predications off {}; {} buffers cut short by memory the capture lacks, {} conditions without memory",
        walked.entries, walked.packets, walked.skipped, walked.chains, walked.calls, walked.conditions[0], walked.conditions[1], walked.cut, walked.unknown);
    let skipped = index.batches.len() - batches.len();
    println!("batches {} ({skipped} of the driver's own left out)", index.batches.len());
    println!("{}: {} MiB", target.display(), bytes >> 20);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("agc-razor: {error}");
        std::process::exit(1);
    }
}
