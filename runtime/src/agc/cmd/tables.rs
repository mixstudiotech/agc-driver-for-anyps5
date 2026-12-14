//! LOAD_*_REG_INDEX, indirect table lifetimes (D73), and context LOAD companions (D84, D112).

use super::gfx12::{ContextFields, ContextUpdate, StageLink};
use super::regs::{ColorCompression, Converted, RegisterConverter};
use super::view::{AddressFields, PacketHeader, PacketView, PatchError, PatchResult};
use super::{DeviceConstants, HostGeneration};
use crate::agc::target::{Notice, Op};
use crate::agc::{header, ShaderRegister};
use crate::amd::defs::{
    cp_gfx11::pfp,
    host_map::{Bank, Class, Register},
    pkt3, PacketField,
};
use crate::gpu::agc::nop;
use crate::gpu::agc::shadow::ContextStateOp;
use crate::gpu::agc::surface::{RenderedImages, TargetNotes};
use crate::ir::RegisterBank;
use crate::{Error, Result};
use crate::agc::cache;
use std::cell::RefCell;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

pub mod htile;
mod ring;
mod linear_ring;
pub(super) use ring::RingLoad;
use ring::RingMode;

/// Memory used by the device and by offline replay to supply indirect register tables.
pub trait TableMemory: Sync {
    /// Copies the pairs through a CPU mapping and returns their GPU address. Published copies
    /// are immutable and live until the converter and any submissions using them are retired.
    /// Each allocation has its own nonzero, dword-aligned GPU address.
    fn store_pairs(&self, pairs: &[ShaderRegister]) -> Result<u64>;

    /// The CPU pointer for `count` contiguous guest pairs. The device uses the guest VA
    /// directly. Replay can translate it into its own memory. This lookup is on the lock-free
    /// recording path. The converter's caller guarantees the range is accessible for the call.
    fn guest_pairs(&self, address: u64, _count: u32) -> Result<NonNull<ShaderRegister>> {
        NonNull::new(address as *mut ShaderRegister)
            .ok_or_else(|| Error::invalid("null indirect register table"))
    }
}

/// Append-only GPU copy usage (B78).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CopyUsage {
    pub tables: usize,
    pub bytes: usize,
}

/// Converts the StateBuffer's new pairs in place and interns immutable copies of caller tables.
/// Its address indexes describe table allocations and shader resources.
pub struct TableConverter<'a> {
    consts: &'a DeviceConstants,
    registers: RegisterConverter<'a>,
    memory: &'a dyn TableMemory,
    rendered: &'a RenderedImages,
    holes: [Option<u32>; 3],
    /// Opt-in for StateBuffer users that bind the hull state with every patch draw.
    linked_patches: bool,
    pub(crate) direct_depth: Option<htile::direct::Registry>,
    ring_mode: RingMode,
    context_slots: Box<[ContextSlot]>,
    copies: Copies,
    // The SDK chains its small primary ring segments. Their companion IBs are
    // immutable like table copies, but must never alias a register-table key.
    ring_companions: OnceLock<Copies>,
    shaders: AppendIndex<ShaderTable>,
    shader_count: AtomicUsize,
    /// Host context dwords updated after the LOAD by SET or masked writes.
    companion_registers: Box<[u32]>,
}

thread_local! {
    /// The render-target registers the recording thread has written (PLAN.html §10): a complete
    /// group registers its image's layout in `RenderedImages` at record time, as a whole
    /// description when one call wrote it all and as a guess otherwise. Nothing reads it back
    /// at submission.
    static TARGET_NOTES: RefCell<TargetNotes> = RefCell::new(TargetNotes::default());
}

impl<'a> TableConverter<'a> {
    pub const COPY_WARNING_BYTES: usize = 64 * 1024 * 1024;
    /// Ghost of Yotei creates about 28,000 shader objects with up to three arrays each.
    const SHADER_TABLE_LIMIT: usize = 1 << 18;

    pub fn new(
        consts: &'a DeviceConstants,
        memory: &'a dyn TableMemory,
        rendered: &'a RenderedImages,
    ) -> Self {
        Self::with_copy_warning_bytes(consts, memory, rendered, Self::COPY_WARNING_BYTES)
    }

    pub fn with_copy_warning_bytes(
        consts: &'a DeviceConstants,
        memory: &'a dyn TableMemory,
        rendered: &'a RenderedImages,
        bytes: usize,
    ) -> Self {
        let map = consts.host.register_map();
        let holes = Bank::ALL.map(|bank| {
            // D78 tested the host holes at guest DROP offsets, outside the shadow LOAD ranges.
            (0..bank.dwords()).find(|&dword| {
                map.bank(bank).holes.contains(dword)
                    && map
                        .get(bank, dword)
                        .is_some_and(|entry| entry.class() == Class::Drop)
            })
        });
        let mut context_slots: Vec<_> = (0..Bank::Context.dwords())
            .filter_map(|guest| {
                let host = map.get(Bank::Context, guest)?.target()?;
                (host.bank != Bank::Context).then(|| ContextSlot::new(guest, host))
            })
            .collect();
        if consts.host == HostGeneration::Gfx12 {
            context_slots.push(ContextSlot {
                guest: ContextFields::HULL,
                set: super::regs::RunWriter::set_header(RegisterBank::UserConfig, StageLink::PRIMITIVE, 1, 1)
                    .expect("indexed primitive type SET"),
            });
        }
        let context_slots = context_slots.into_boxed_slice();
        let registers = RegisterConverter::new(consts);
        let companion_registers = match consts.host {
            HostGeneration::Gfx115 => (0..ColorCompression::SLOTS).map(|slot| {
                match registers.convert(RegisterBank::Context, ColorCompression::control_dword(slot), 0) {
                    Ok(Converted::Write { bank: RegisterBank::Context, dword, .. }) => dword,
                    _ => unreachable!("gfx11 colour compression requires FDCC_CONTROL"),
                }
            }).collect(),
            HostGeneration::Gfx12 => (0..ContextFields::COUNT).map(ContextFields::register).collect(),
        };
        Self {
            consts,
            registers,
            memory,
            rendered,
            holes,
            linked_patches: consts.host == HostGeneration::Gfx12
                && std::env::var("APS5_AGC_GFX12_LINKED_PATCHES").as_deref() == Ok("1"),
            direct_depth: (consts.host == HostGeneration::Gfx12
                && cfg!(all(feature = "wddm", target_os = "windows"))
                && std::env::var("APS5_AGC_GFX12_D32_CLEAR").as_deref() == Ok("1"))
                .then(Default::default),
            ring_mode: RingMode::Inline,
            context_slots,
            copies: Copies::new(bytes),
            ring_companions: OnceLock::new(),
            shaders: AppendIndex::new(),
            shader_count: AtomicUsize::new(0),
            companion_registers,
        }
    }

    pub(super) fn constants(&self) -> &'a DeviceConstants {
        self.consts
    }

    /// Registers the render targets a direct context register write completes (PLAN.html §10).
    pub(super) fn note_targets(&self, op: &Op<'_>) {

        match *op {
            Op::SetRegisters { bank: RegisterBank::Context, offset, values: Some(values), .. } => {
                if (0..values.len() as u32).any(|i| TargetNotes::relevant(ShaderRegister::register_offset(offset.wrapping_add(i)))) {
                    TARGET_NOTES.with(|cell| {
                        let mut notes = cell.borrow_mut();
                        let touched = notes.extend(values.iter().enumerate().map(|(i, &value)| ShaderRegister {
                            offset: ShaderRegister::register_offset(offset.wrapping_add(i as u32)),
                            value,
                        }));
                        if !touched.is_empty() {
                            notes.note_rendered(self.rendered, touched);
                        }
                    });
                }
            }
            Op::SetRegisterPairs { bank: RegisterBank::Context, pairs } => self.note_pairs(pairs),
            Op::Notice(Notice::ContextState { operation, .. }) => {
                if matches!(ContextStateOp::from_guest(operation), Some(ContextStateOp::Clear)) {
                    TARGET_NOTES.with(|cell| *cell.borrow_mut() = TargetNotes::default());
                }
            }
            Op::Notice(Notice::ResetQueue { .. }) => {
                TARGET_NOTES.with(|cell| *cell.borrow_mut() = TargetNotes::default());
            }
            _ => {}
        }
    }

    /// Registers the render targets guest `pairs` complete: a target they describe by
    /// themselves whatever the thread wrote before, one they finish as a guess.
    fn note_pairs(&self, pairs: &[ShaderRegister]) {

        if !pairs.iter().any(|p| TargetNotes::relevant(ShaderRegister::register_offset(p.offset))) { return; }
        TARGET_NOTES.with(|cell| {
            let mut notes = cell.borrow_mut();
            let touched = notes.extend(pairs.iter().map(|p| ShaderRegister {
                offset: ShaderRegister::register_offset(p.offset),
                value: p.value,
            }));
            if !touched.is_empty() {
                notes.note_rendered(self.rendered, touched);
            }
        });
    }

    /// A patch can replace the table or append any subset of the split fields (D112).
    fn companion_dwords(&self, bank: RegisterBank) -> usize {
        if bank == RegisterBank::Context { self.companion_registers.len() * Companion::DWORDS } else { 0 }
    }

    fn companion(&self, pairs: &[ShaderRegister]) -> Companion {
        if self.consts.host == HostGeneration::Gfx115 {
            return Companion::of(&ColorCompression::of(pairs.iter().copied()));
        }
        let mut fields = Companion::default();
        for &pair in pairs {
            ContextFields::of(pair.offset).merge(&self.registers, pair, |slot, mask, value| {
                fields.overlay(slot, mask, value);
            });
        }
        fields
    }

    /// Recover ownership when extending an existing StateBuffer. A full SET
    /// represents all guest fields, even if some of their values are zero.
    fn companion_of(&self, region: &[u32]) -> Companion {
        use pfp::CONTEXT_REG_RMW as Rmw;
        let mut companion = Companion::default();
        let mut tail = region;
        while let Ok(packet) = PacketView::new(tail) {
            let words = packet.words();
            if packet.header().opcode() != pkt3::NOP {
                if let Some(slot) = self.companion_registers.iter().position(|&reg| reg == words[1]) {
                    let (mask, value) = if packet.header().opcode() == pkt3::SET_CONTEXT_REG {
                        (ContextFields::owned(slot), words[2])
                    } else {
                        (Rmw::REG_MASK.get(words), Rmw::REG_DATA.get(words))
                    };
                    companion.overlay(slot, mask, value);
                }
            }
            tail = &tail[words.len()..];
        }
        companion
    }

    /// Keep the fixed reservation so appends and patches never move later packets.
    fn write_companion(&self, region: &mut [u32], companion: &Companion) {
        if region.is_empty() {
            return;
        }
        // The title may have predicated the packet: its companions follow (D84).
        let predicate = region[0] & PacketHeader::PREDICATE;
        let mut tail = region;
        for (slot, &register) in self.companion_registers.iter().enumerate() {
            let update = companion.fields[slot];
            if update.mask == 0 { continue; }
            let full = self.consts.host == HostGeneration::Gfx12 && update.mask == ContextFields::owned(slot);
            let n = update.write(tail, register, full, predicate);
            tail = &mut tail[n..];
        }
        if !tail.is_empty() {
            nop(tail);
            tail[0] |= predicate;
        }
    }

    pub fn copy_usage(&self) -> CopyUsage {
        let mut usage = CopyUsage::default();
        for store in std::iter::once(&self.copies).chain(self.ring_companions.get()) {
            usage.tables += store.tables.load(Ordering::Relaxed);
            usage.bytes += store.bytes.load(Ordering::Relaxed);
        }
        usage
    }

    /// A published allocation must cover the entire requested pair range.
    /// The copy heap's used cursor alone includes alignment and in-flight stores.
    pub(crate) fn published_pairs(&self, bank: RegisterBank, address: u64, count: usize) -> bool {
        self.copies.at(address).is_some_and(|t| t.bank == bank && count <= t.count)
    }

    pub(super) fn owns_copy(&self, address: u64) -> bool {
        self.copies.at(address).is_some()
    }

    /// GetSize and the writer use the same bank-specific LOAD description.
    pub fn size(&self, bank: RegisterBank) -> u32 {
        LoadLayout::of(bank).dwords + (self.slot_dwords(bank) + self.companion_dwords(bank)) as u32
    }

    fn slots(&self, bank: RegisterBank) -> &[ContextSlot] {
        match bank {
            RegisterBank::Context => &self.context_slots,
            _ => &[],
        }
    }

    fn slot_dwords(&self, bank: RegisterBank) -> usize {
        self.slots(bank).len() * ContextSlot::DWORDS
    }

    /// The footprint of a recorded context LOAD, including its fixed companion slots.
    pub(super) fn context_load_size(
        &self,
        packet: &PacketView<&[u32]>,
    ) -> PatchResult<Option<usize>> {
        let bank = RegisterBank::Context;
        let layout = LoadLayout::of(bank);
        if packet.header().opcode() != layout.opcode {
            return Ok(None);
        }
        layout.check_packet(packet)?;
        Ok(Some(self.size(bank) as usize))
    }

    pub(super) fn check_slots(&self, bank: RegisterBank, tail: &[u32]) -> PatchResult<()> {
        let words = tail
            .get(..self.slot_dwords(bank))
            .ok_or(PatchError::PacketMismatch)?;
        for (slot, packet) in self.slots(bank).iter().zip(words.chunks_exact(ContextSlot::DWORDS)) {
            if !slot.matches(packet) {
                return Err(PatchError::PacketMismatch);
            }
        }
        // The companions are SETs, read-modify-writes and NOPs, to the end of their region.
        let mut region = tail.get(words.len()..words.len() + self.companion_dwords(bank)).ok_or(PatchError::PacketMismatch)?;
        while !region.is_empty() {
            let packet = PacketView::new(region)?;
            match packet.header().opcode() {
                pkt3::NOP => {}
                pkt3::SET_CONTEXT_REG if self.consts.host == HostGeneration::Gfx12 => {
                    packet.expect(pkt3::SET_CONTEXT_REG, 3)?;
                    if !self.companion_registers.contains(&packet.words()[1]) {
                        return Err(PatchError::PacketMismatch);
                    }
                }
                _ => packet.expect(pfp::CONTEXT_REG_RMW::OPCODE, pfp::CONTEXT_REG_RMW::WORDS)?,
            }
            region = &region[packet.header().dwords()..];
        }
        Ok(())
    }

    /// Records a direct-address LOAD with offset-and-data pairs. Count zero reserves a
    /// StateBuffer packet and permits an empty or placeholder address (D73).
    ///
    /// # Safety
    /// With nonzero `count`, the guest mapping must contain that many initialized pairs,
    /// readable for the call, disjoint from `out` and free of concurrent writes.
    pub unsafe fn write(
        &self,
        bank: RegisterBank,
        address: u64,
        count: u32,
        out: &mut [u32],
    ) -> Result<()> {
        let layout = LoadLayout::of(bank);
        let out = out
            .get_mut(..self.size(bank) as usize)
            .ok_or_else(|| Error::invalid("short LOAD output"))?;
        layout.check_count(count)?;
        layout.address.check(address)?;
        // SAFETY: the caller supplies a readable guest table of the validated length.
        let (host, guest) = unsafe { self.bind_table(bank, address, count)? };
        out.fill(0);
        let (load, tail) = out.split_at_mut(layout.dwords as usize);
        load[0] = header(layout.opcode, layout.dwords, 0)?;
        layout.index.set(load, layout.direct);
        layout.format.set(load, layout.pairs);
        layout.address.set(load, host)?;
        layout.count.set(load, count);
        let (slots, region) = tail.split_at_mut(self.slot_dwords(bank));
        self.write_slots(slots, guest, false);
        if bank == RegisterBank::Context {
            self.note_pairs(guest);
            self.write_companion(region, &self.companion(guest));
        }
        Ok(())
    }

    /// Registers a shader object's array at creation. Its original pairs remain CPU-readable
    /// in guest form. A matching bind uses the result of this conversion.
    pub fn register_shader(
        &self,
        bank: RegisterBank,
        address: u64,
        guest: &[ShaderRegister],
    ) -> Result<()> {
        if guest.is_empty() {
            return Ok(());
        }
        let layout = LoadLayout::of(bank);
        // The registration only serves a later LOAD of this array. An array no LOAD can name
        // (not dword-aligned, past the address field, too long) is bound through other calls;
        // it is not an error of the shader object.
        if u32::try_from(guest.len()).map_or(true, |count| layout.check_count(count).is_err())
            || layout.address.check(address).is_err()
        {
            return Ok(());
        }
        if address == 0 {
            return Err(Error::invalid("null shader register table"));
        }
        let key = cache::mix(address);
        if self
            .shaders
            .find(key, |table| table.matches(bank, address, guest))
            .is_some()
        {
            return Ok(());
        }
        let host = self.caller_pairs(bank, address, guest)?;
        if self
            .shader_count
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |count| {
                (count < Self::SHADER_TABLE_LIMIT).then_some(count + 1)
            })
            .is_err()
        {
            crate::agc::abi::report(
                "register shader table",
                "shader table address index is full",
            );
            return Ok(());
        }
        let table = ShaderTable {
            bank,
            address,
            guest: guest.into(),
            host,
        };
        if !self
            .shaders
            .insert(key, table, |a, b| a.matches(b.bank, b.address, &b.guest))
        {
            self.shader_count.fetch_sub(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Converts the newly copied, initialized tail of a private StateBuffer chunk. The old
    /// count identifies the first untouched pair. Publish the new count after writing the tail.
    pub(super) unsafe fn add_registers(
        &self,
        bank: RegisterBank,
        command: &mut [u32],
        added: u32,
    ) -> PatchResult<()> {
        let (layout, mut packet, slots, region) = self.patch_load(bank, command)?;
        let old_count = packet.field(layout.count)?;
        let count = old_count
            .checked_add(added)
            .ok_or_else(|| Error::invalid("indirect register count overflow"))?;
        layout.check_count(count)?;
        if added == 0 {
            return Ok(());
        }
        let address = layout.address.get(packet.words());
        if self.copies.at(address).is_some() {
            return Err(
                Error::invalid("addRegisters requires a writable StateBuffer chunk").into(),
            );
        }
        let pairs = self.guest_pointer(address, count)?.as_ptr();
        let first = old_count as usize;
        // SAFETY: the caller supplies the initialized chunk and exclusive access to its new tail.
        let previous = (first != 0).then(|| unsafe { pairs.add(first - 1).read() });
        let tail = unsafe { std::slice::from_raw_parts_mut(pairs.add(first), added as usize) };
        if bank == RegisterBank::Context {
            // The tail is still in guest form here; conversion below rewrites it in place.
            // What it leaves to the companions adds to what the packet (or the one it was
            // copied from) already has there.
            self.note_pairs(tail);
            let added = self.companion(tail);
            if !added.is_empty() {
                let mut all = self.companion_of(region);
                all.merge(&added);
                self.write_companion(region, &all);
            }
        }
        // HTILE and the clear value are lost on conversion. Keep the
        // original full DRT only for the explicitly selected sealed path.
        let depth = self.direct_depth.as_ref().filter(|_| bank == RegisterBank::Context)
            .map(|registry| (registry, htile::direct::capture(tail)));
        self.convert_pairs(bank, previous, tail, slots, true)?;
        if let Some((registry, original)) = depth {
            registry.publish(address, first, original, tail);
        }
        packet.set_field(layout.count, count)?;
        Ok(())
    }

    pub(super) unsafe fn set_address(
        &self,
        bank: RegisterBank,
        command: &mut [u32],
        address: u64,
    ) -> PatchResult<()> {
        let (layout, mut packet, slots, region) = self.patch_load(bank, command)?;
        let count = packet.field(layout.count)?;
        layout.address.check(address)?;
        // SAFETY: the caller supplies a readable replacement table for the current count.
        let (host, guest) = unsafe { self.bind_table(bank, address, count)? };
        layout.address.set(packet.words_mut(), host)?;
        self.write_slots(slots, guest, false);
        if bank == RegisterBank::Context && host != address {
            // A table used where it lies may be a StateBuffer chunk already converted in
            // place, which no longer says what it binds: the companions such a packet has stay.
            self.note_pairs(guest);
            self.write_companion(region, &self.companion(guest));
        } else if bank == RegisterBank::Context {
            self.note_pairs(guest);
        }
        Ok(())
    }

    /// Resizes a caller table. A converted copy can supply any prefix of its original input.
    /// Growth beyond that input needs a new source address because the copy is content-keyed.
    pub(super) unsafe fn set_count(
        &self,
        bank: RegisterBank,
        command: &mut [u32],
        count: u32,
    ) -> PatchResult<()> {
        let (layout, mut packet, slots, region) = self.patch_load(bank, command)?;
        layout.check_count(count)?;
        let old_count = packet.field(layout.count)?;
        if count == 0 || (count == old_count && slots.is_empty()) {
            self.write_slots(slots, &[], false);
            if count == 0 {
                self.write_companion(region, &Companion::default());
            }
            packet.set_field(layout.count, count)?;
            return Ok(());
        }
        let address = layout.address.get(packet.words());
        let (host, guest, original) = if let Some(copy) = self.copies.at(address) {
            if copy.bank != bank || count as usize > copy.guest.len() {
                return Err(Error::invalid(
                    "indirect register count exceeds the converted source table",
                )
                .into());
            }
            // A leading DROP in a prefix can require a hole even when the whole table has a
            // writable entry. Retain the original extent so the prefix can be grown again.
            let host = if count == old_count {
                address
            } else {
                self.copy(bank, &copy.guest, count as usize)?
            };
            (host, &copy.guest[..count as usize], true)
        } else if count > old_count {
            // SAFETY: the caller supplies the expanded readable range at the current guest VA.
            let (host, guest) = unsafe { self.bind_table(bank, address, count)? };
            (host, guest, true)
        } else if slots.is_empty() {
            (address, &[][..], false)
        } else {
            // SAFETY: the caller-owned table is readable for the effective count.
            (address, unsafe { self.guest_table(address, count)? }, false)
        };
        layout.address.set(packet.words_mut(), host)?;
        self.write_slots(slots, guest, false);
        packet.set_field(layout.count, count)?;
        if bank == RegisterBank::Context && original {
            self.note_pairs(guest);
            if host != address {
                self.write_companion(region, &self.companion(guest));
            }
        }
        Ok(())
    }

    fn patch_load<'w>(
        &self,
        bank: RegisterBank,
        command: &'w mut [u32],
    ) -> PatchResult<(LoadLayout, PacketView<&'w mut [u32]>, &'w mut [u32], &'w mut [u32])> {
        let layout = LoadLayout::of(bank);
        let (load, tail) = command
            .split_at_mut_checked(layout.dwords as usize)
            .ok_or(PatchError::PacketMismatch)?;
        let packet = PacketView::new(load)?;
        layout.check_packet(&packet)?;
        self.check_slots(bank, tail)?;
        let (slots, rest) = tail.split_at_mut(self.slot_dwords(bank));
        Ok((layout, packet, slots, &mut rest[..self.companion_dwords(bank)]))
    }

    unsafe fn bind_table(
        &self,
        bank: RegisterBank,
        address: u64,
        count: u32,
    ) -> Result<(u64, &[ShaderRegister])> {
        if count == 0 {
            return Ok((address, &[]));
        }
        // SAFETY: the caller supplies the readable table for this binding.
        let guest = unsafe { self.guest_table(address, count)? };
        Ok((self.caller_pairs(bank, address, guest)?, guest))
    }

    unsafe fn guest_table(&self, address: u64, count: u32) -> Result<&[ShaderRegister]> {
        let pointer = self.guest_pointer(address, count)?;
        // SAFETY: the caller ensures the initialized span is readable without concurrent writes.
        Ok(unsafe { std::slice::from_raw_parts(pointer.as_ptr(), count as usize) })
    }

    fn guest_pointer(&self, address: u64, count: u32) -> Result<NonNull<ShaderRegister>> {
        let bytes = u64::from(count) * size_of::<ShaderRegister>() as u64;
        if address == 0 || address & 3 != 0 || address.checked_add(bytes).is_none() {
            return Err(Error::invalid(
                "invalid guest indirect register table range",
            ));
        }
        let pointer = self.memory.guest_pairs(address, count)?;
        if !pointer.as_ptr().is_aligned() {
            return Err(Error::invalid(
                "misaligned CPU mapping of indirect register table",
            ));
        }
        Ok(pointer)
    }

    fn caller_pairs(
        &self,
        bank: RegisterBank,
        address: u64,
        guest: &[ShaderRegister],
    ) -> Result<u64> {
        let key = cache::mix(address);
        // The address may have been recycled. Check the original pairs before reusing its result.
        if let Some(shader) = self
            .shaders
            .find(key, |table| table.matches(bank, address, guest))
        {
            return Ok(shader.host);
        }
        let identity = self
            .consts
            .host
            .register_map()
            .bank(Self::map_bank(bank))
            .late_fill;
        if guest.iter().all(|pair| identity.contains(pair.offset)) {
            return Ok(address);
        }
        self.copy(bank, guest, guest.len())
    }

    fn copy(&self, bank: RegisterBank, guest: &[ShaderRegister], count: usize) -> Result<u64> {
        self.copies.intern(bank, guest, count, self.memory, |host| {
            self.convert_pairs(bank, None, host, &mut [], false)
        })
    }

    fn convert_pairs(
        &self,
        bank: RegisterBank,
        previous: Option<ShaderRegister>,
        pairs: &mut [ShaderRegister],
        slots: &mut [u32],
        _note_targets: bool,
    ) -> Result<()> {
        if self.linked_patches && bank == RegisterBank::UserConfig {
            Self::preserve_patch_control_points(pairs);
        }
        let convert = |pair: ShaderRegister| {
            if bank == RegisterBank::Context {
                let masked = match self.consts.host {
                    HostGeneration::Gfx115 => ColorCompression::is_control(pair.offset),
                    HostGeneration::Gfx12 => ContextFields::of(pair.offset).replaces_primary(),
                };
                if masked { return None; }
            }
            self.convert_pair(bank, pair)
        };
        let (leading, mut previous) = if let Some(previous) = previous {
            (0, previous)
        } else if let Some(first) = pairs.iter().enumerate().find_map(|(i, &pair)| {
            convert(pair).map(|write| (i + 1, write))
        }) {
            first
        } else {
            let offset = self.holes[Self::map_bank(bank) as usize].ok_or_else(|| {
                Error::unsupported("no host register hole for a discarded LOAD table")
            })?;
            (pairs.len(), ShaderRegister { offset, value: 0 })
        };

        // The private tail still has guest offsets here. Preserve any slot whose register
        // is absent from this append, then publish the LOAD count after converting the pairs.
        self.write_slots(slots, pairs, true);
        pairs[..leading].fill(previous);
        for pair in &mut pairs[leading..] {
            if let Some(write) = convert(*pair) {
                previous = write;
            }
            *pair = previous;
        }
        Ok(())
    }

    /// With linked patches the hull CX companion is the sole owner of the
    /// complete gfx12 IA word (PAL CmdSetInputAssemblyState). A later UC
    /// kPatch write would zero NUM_INPUT_CP and PRIMS_PER_SUBGROUP. Recognize
    /// only sceAgcCreatePrimState's complete three-pair group in one update.
    /// As for other dropped LOAD entries, repeat the previous register.
    /// Standalone topology changes must use the ordinary path.
    fn preserve_patch_control_points(pairs: &mut [ShaderRegister]) {
        use crate::amd::defs::gfx10::{GE_CNTL, GE_USER_VGPR_EN, VGT_PRIMITIVE_TYPE};
        let uc = |offset: u32| offset / 4 - RegisterBank::UserConfig.base();
        for i in 2..pairs.len() {
            if pairs[i].offset == uc(VGT_PRIMITIVE_TYPE::OFFSET)
                && pairs[i].value == 9
                && pairs[i - 1].offset == uc(GE_USER_VGPR_EN::OFFSET)
                && pairs[i - 2].offset == uc(GE_CNTL::OFFSET)
            {
                pairs[i] = pairs[i - 1];
            }
        }
    }

    fn write_slots(&self, words: &mut [u32], guest: &[ShaderRegister], append: bool) {
        let packets = words.chunks_exact_mut(ContextSlot::DWORDS);
        for (slot, packet) in self.context_slots.iter().zip(packets) {
            if self.consts.host == HostGeneration::Gfx12 && slot.guest == StageLink::VS {
                let previous = (append && packet[0] & !PacketHeader::PREDICATE == slot.set[0]).then_some(packet[2]);
                slot.write(packet, StageLink::combined(guest, previous));
                continue;
            }
            let pair = guest.iter().rev().find(|pair| ShaderRegister::register_offset(pair.offset) == slot.guest);
            if append && pair.is_none() {
                continue;
            }
            if self.consts.host == HostGeneration::Gfx12 && slot.guest == ContextFields::HULL {
                slot.write(packet, pair.and_then(|p| StageLink::patch_primitive(p.value)));
                continue;
            }
            // Pair conversion reports refused values. A discarded or refused slot is a NOP.
            let value = pair.and_then(|pair| {
                match self.registers.convert(RegisterBank::Context, pair.offset, pair.value) {
                    Ok(Converted::Write { value, index, .. }) if index != 2 => Some(value),
                    _ => None,
                }
            });
            slot.write(packet, value);
        }
    }

    fn convert_pair(&self, bank: RegisterBank, pair: ShaderRegister) -> Option<ShaderRegister> {
        let result = self.registers.convert(bank, pair.offset, pair.value);
        let reason = match result {
            Ok(Converted::Write {
                bank: target,
                dword,
                value,
                index,
            }) => {
                if index == 2 {
                    "a LOAD cannot write the CP's VGT_INDEX_TYPE (D82)"
                } else if target == bank {
                    return Some(ShaderRegister {
                        offset: dword,
                        value,
                    });
                } else if bank == RegisterBank::Context {
                    return None; // The companion slot carries the write (D84).
                } else {
                    "a LOAD cannot write a different register bank"
                }
            }
            Ok(Converted::Discard) => return None,
            Err(error) => {
                crate::agc::abi::report("indirect register table", &error.message);
                return None;
            }
        };
        crate::agc::abi::report(
            "indirect register table",
            &format!("{bank:?} {:#x}: {reason}", pair.offset),
        );
        None
    }

    const fn map_bank(bank: RegisterBank) -> Bank {
        match bank {
            RegisterBank::Context => Bank::Context,
            RegisterBank::Shader => Bank::Shader,
            RegisterBank::UserConfig => Bank::UserConfig,
        }
    }
}

/// Bits contributed by a context LOAD, indexed by the host's RMW register list.
#[derive(Clone, Copy, Default)]
struct Companion {
    fields: [ContextUpdate; ContextFields::COUNT],
}

impl Companion {
    /// One read-modify-write: the header, the register, the bits and their values.
    const DWORDS: usize = pfp::CONTEXT_REG_RMW::WORDS as usize;

    fn of(group: &ColorCompression) -> Self {
        let mut companion = Self::default();
        for slot in 0..ColorCompression::SLOTS {
            let (mask, data) = group.merge(slot);
            companion.fields[slot as usize] = ContextUpdate { mask, data };
        }
        companion
    }

    fn is_empty(&self) -> bool {
        self.fields.iter().all(|field| field.mask == 0)
    }

    fn overlay(&mut self, slot: usize, mask: u32, value: u32) {
        self.fields[slot].overlay(ContextUpdate { mask, data: value });
    }

    /// Adds the writes of registers written later: theirs are the values of the bits both decide.
    fn merge(&mut self, newer: &Self) {
        for (field, &later) in self.fields.iter_mut().zip(&newer.fields) {
            field.overlay(later);
        }
    }
}

/// The three dwords following a context LOAD for a register that moved to another bank (D84).
struct ContextSlot {
    guest: u32,
    set: [u32; 2],
}

impl ContextSlot {
    const DWORDS: usize = 3;

    fn new(guest: u32, host: Register) -> Self {
        let opcode = match host.bank {
            Bank::Shader => pkt3::SET_SH_REG,
            Bank::UserConfig => pkt3::SET_UCONFIG_REG,
            Bank::Context => unreachable!("context registers are written by the LOAD"),
        };
        let header = header(opcode, Self::DWORDS as u32, 0).expect("single-register SET header");
        Self {
            guest,
            set: [header, u32::from(host.dword)],
        }
    }

    fn matches(&self, words: &[u32]) -> bool {
        let header_word = words[0] & !PacketHeader::PREDICATE;
        let nop = header(pkt3::NOP, Self::DWORDS as u32, 0).expect("companion NOP header");
        [header_word, words[1]] == self.set
            || (header_word == nop && words[1..] == [0, 0])
    }

    fn write(&self, words: &mut [u32], value: Option<u32>) {
        let predicate = words[0] & PacketHeader::PREDICATE;
        if let Some(value) = value {
            words[..2].copy_from_slice(&self.set);
            words[2] = value;
        } else {
            nop(words);
        }
        words[0] |= predicate;
    }
}

/// The generated PFP LOAD layouts agree across gfx11 and gfx12. The direct address names
/// pairs in memory (PAL BuildLoadShRegsIndex, OpenAGC's three indirect builders).
struct LoadLayout {
    opcode: u32,
    dwords: u32,
    address: AddressFields,
    index: PacketField,
    direct: u32,
    format: PacketField,
    pairs: u32,
    count: PacketField,
}

impl LoadLayout {
    fn of(bank: RegisterBank) -> Self {
        macro_rules! layout {
            ($packet:ident) => {{
                use pfp::$packet as L;
                Self {
                    opcode: L::OPCODE,
                    dwords: L::WORDS,
                    address: AddressFields(L::MEM_ADDR_LO, L::MEM_ADDR_HI),
                    index: L::INDEX,
                    direct: L::enums::index::DIRECT_ADDR,
                    format: L::DATA_FORMAT,
                    pairs: L::enums::data_format::OFFSET_AND_DATA,
                    count: L::NUM_DWORDS,
                }
            }};
        }
        match bank {
            RegisterBank::Context => layout!(LOAD_CONTEXT_REG_INDEX),
            RegisterBank::Shader => layout!(LOAD_SH_REG_INDEX),
            RegisterBank::UserConfig => layout!(LOAD_UCONFIG_REG_INDEX),
        }
    }

    fn check_count(&self, count: u32) -> Result<()> {
        if count > self.count.field.get(u32::MAX) {
            return Err(Error::invalid(
                "indirect register count exceeds the LOAD field",
            ));
        }
        Ok(())
    }

    fn check_packet(&self, packet: &PacketView<impl AsRef<[u32]>>) -> PatchResult<()> {
        packet.expect(self.opcode, self.dwords)?;
        if packet.field(self.index)? != self.direct || packet.field(self.format)? != self.pairs {
            return Err(PatchError::PacketMismatch);
        }
        Ok(())
    }
}

struct ShaderTable {
    bank: RegisterBank,
    address: u64,
    guest: Box<[ShaderRegister]>,
    host: u64,
}

impl ShaderTable {
    fn matches(&self, bank: RegisterBank, address: u64, guest: &[ShaderRegister]) -> bool {
        self.address == address && self.bank == bank && self.guest.as_ref() == guest
    }
}

struct CopyTable {
    bank: RegisterBank,
    guest: Box<[ShaderRegister]>,
    count: usize,
    address: u64,
}

struct CopyAddress {
    address: u64,
    content_hash: u64,
}

struct Copies {
    content: AppendIndex<CopyTable>,
    addresses: AppendIndex<CopyAddress>,
    // Only misses take this lock, so each distinct input has a single GPU allocation.
    insert: Mutex<()>,
    tables: AtomicUsize,
    bytes: AtomicUsize,
    warning_bytes: usize,
}

impl Copies {
    fn new(warning_bytes: usize) -> Self {
        Self {
            content: AppendIndex::new(),
            addresses: AppendIndex::new(),
            insert: Mutex::new(()),
            tables: AtomicUsize::new(0),
            bytes: AtomicUsize::new(0),
            warning_bytes,
        }
    }

    fn at(&self, address: u64) -> Option<&CopyTable> {
        let found = self.addresses.find(cache::mix(address), |table| {
            table.address == address
        })?;
        self.content
            .find(found.content_hash, |table| table.address == address)
    }

    fn intern(
        &self,
        bank: RegisterBank,
        guest: &[ShaderRegister],
        count: usize,
        memory: &dyn TableMemory,
        convert: impl FnOnce(&mut [ShaderRegister]) -> Result<()>,
    ) -> Result<u64> {
        // One multiply per pair (the codebase's content key): the hot path of every bind of a
        // converted caller table (D73). Equal keys are compared in full below.
        let pairs = guest.iter().map(|pair| u64::from(pair.offset) | u64::from(pair.value) << 32);
        let key = cache::key([bank as u64, count as u64].into_iter().chain(pairs));
        let matches = |table: &CopyTable| {
            table.bank == bank && table.count == count && table.guest.as_ref() == guest
        };
        if let Some(table) = self.content.find(key, matches) {
            return Ok(table.address);
        }
        let _insert = self
            .insert
            .lock()
            .map_err(|_| Error::invalid("indirect table copy store poisoned"))?;
        if let Some(table) = self.content.find(key, matches) {
            return Ok(table.address);
        }

        let mut host = guest[..count].to_vec();
        convert(&mut host)?;
        let address = memory.store_pairs(&host)?;
        if address == 0 || address & 3 != 0 || self.at(address).is_some() {
            return Err(Error::invalid(
                "copy store returned an invalid or reused LOAD address",
            ));
        }
        let bytes = self
            .bytes
            .fetch_add(std::mem::size_of_val(host.as_slice()), Ordering::Relaxed);
        let tables = self.tables.fetch_add(1, Ordering::Relaxed) + 1;
        let used = bytes + std::mem::size_of_val(host.as_slice());
        if bytes <= self.warning_bytes && used > self.warning_bytes {
            crate::diag!("[agc] indirect table copies (B78): {tables} tables, {used} bytes over the {} byte warning threshold", self.warning_bytes);
        }
        // Publish the reverse index before the content entry hands the GPU address to readers.
        self.addresses.insert(
            cache::mix(address),
            CopyAddress {
                address,
                content_hash: key,
            },
            |a, b| a.address == b.address,
        );
        self.content.insert(
            key,
            CopyTable {
                bank,
                guest: guest.into(),
                count,
                address,
            },
            |a, b| a.bank == b.bank && a.count == b.count && a.guest == b.guest,
        );
        Ok(address)
    }
}

/// Append-only hash buckets. Acquire reads take no lock; release CAS publishes initialized
/// entries. All entries live until the owning converter can be dropped exclusively.
struct AppendIndex<T> {
    buckets: Box<[AtomicPtr<Link<T>>]>,
    entries: PhantomData<Box<T>>,
}

struct Link<T> {
    value: T,
    next: *mut Link<T>,
}

impl<T> AppendIndex<T> {
    /// Enough for a short chain at the shader table limit: a lookup's cost must not grow with
    /// the number of shader objects or table copies a title makes.
    const BUCKETS: usize = 1 << 16;

    fn new() -> Self {
        Self {
            buckets: (0..Self::BUCKETS)
                .map(|_| AtomicPtr::new(ptr::null_mut()))
                .collect(),
            entries: PhantomData,
        }
    }

    fn bucket(&self, key: u64) -> &AtomicPtr<Link<T>> {
        &self.buckets[key as usize % Self::BUCKETS]
    }

    fn find(&self, key: u64, matches: impl Fn(&T) -> bool) -> Option<&T> {
        self.find_from(self.bucket(key).load(Ordering::Acquire), matches)
    }

    fn find_from(&self, mut current: *mut Link<T>, matches: impl Fn(&T) -> bool) -> Option<&T> {
        while !current.is_null() {
            // SAFETY: the head was acquired from this index. Entries are immutable and retained
            // for its lifetime, as are the previously published entries in their links.
            let link = unsafe { &*current };
            if matches(&link.value) {
                return Some(&link.value);
            }
            current = link.next;
        }
        None
    }

    fn insert(&self, key: u64, value: T, equal: impl Fn(&T, &T) -> bool) -> bool {
        let bucket = self.bucket(key);
        let mut head = bucket.load(Ordering::Acquire);
        let entry = Box::into_raw(Box::new(Link {
            value,
            next: ptr::null_mut(),
        }));
        loop {
            // SAFETY: this thread owns the unpublished entry until a CAS succeeds.
            let link = unsafe { &mut *entry };
            if self
                .find_from(head, |other| equal(other, &link.value))
                .is_some()
            {
                drop(unsafe { Box::from_raw(entry) });
                return false;
            }
            link.next = head;
            match bucket.compare_exchange_weak(head, entry, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(found) => head = found,
            }
        }
    }
}

impl<T> Drop for AppendIndex<T> {
    fn drop(&mut self) {
        for bucket in &mut self.buckets {
            let mut head = *bucket.get_mut();
            while !head.is_null() {
                // SAFETY: exclusive access; each published allocation belongs to one bucket.
                let entry = unsafe { Box::from_raw(head) };
                head = entry.next;
            }
        }
    }
}
