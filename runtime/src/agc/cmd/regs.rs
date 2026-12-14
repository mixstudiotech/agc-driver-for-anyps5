//! Guest register conversion and direct host SET packets (PLAN §5.2, §6).

use super::{gfx12::{ContextFields, StageLink}, DeviceConstants, HostGeneration};
use crate::agc::{header, ShaderRegister};
use crate::amd::defs::{
    cp_gfx11::pfp::SET_UCONFIG_REG_INDEX,
    gfx10,
    host_map::{Bank, Class, HostMap, Rule, SetRun, PROGRAMS},
    pkt3,
};
use crate::gpu::agc::{fields, nop};
use crate::ir::RegisterBank;
use crate::{Error, Result};

/// One guest register write as the host takes it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Converted {
    /// Writes a bank-relative dword. A nonzero index selects SET_UCONFIG_REG_INDEX.
    Write { bank: RegisterBank, dword: u32, value: u32, index: u8 },
    /// The write is driver-owned, dropped, accepted by a REJECT rule, or still pending.
    /// The guest's empty shader-stage configuration also emits no write.
    Discard,
}

/// The generated register map applied to individual guest values.
pub struct RegisterConverter<'a> {
    consts: &'a DeviceConstants,
    map: &'static HostMap,
}

impl<'a> RegisterConverter<'a> {
    pub fn new(consts: &'a DeviceConstants) -> Self {
        Self { consts, map: consts.host.register_map() }
    }

    /// Converts a bank-relative guest write. Unsupported values return an error for the export
    /// to report and drop. Consumers of LOAD tables must also reject writes with index 2 (D82).
    pub fn convert(&self, bank: RegisterBank, dword: u32, value: u32) -> Result<Converted> {
        // A ShaderRegister copied before SDK init retains this placeholder. The console
        // emits it unchanged, and the C++ interpreter sees SH offset zero after removing
        // index metadata. That slot has no shader register on either supported host.
        if bank == RegisterBank::Shader && dword == 0x1000_0000 {
            return Ok(Converted::Discard);
        }
        let dword = ShaderRegister::register_offset(dword);
        let table_bank = Self::map_bank(bank);
        let Some(entry) = self.map.get(table_bank, dword) else {
            return crate::agc::trinity::Trinity::convert(self.consts.host, bank, dword, value);
        };
        let host_value = match entry.class() {
            Class::Pass | Class::Move | Class::Object => value,
            Class::Field => match entry.rule() {
                Rule::Program(program) => PROGRAMS[usize::from(program)].apply(value),
                Rule::Hook(hook) => match Self::apply_hook(hook, value, self.consts) {
                    Ok(Some(value)) => value,
                    Ok(None) => return Ok(Converted::Discard),
                    Err(reason) => return Err(Self::unsupported(bank, dword, value, reason)),
                },
                _ => unreachable!("the generator requires a field rule"),
            },
            Class::Driver | Class::Drop => return Ok(Converted::Discard),
            Class::Reject => {
                if matches!(entry.rule(), Rule::Accept(rule) if rule.accepts(value)) {
                    return Ok(Converted::Discard);
                }
                return Err(Self::unsupported(bank, dword, value, "value rejected by the host register map"));
            }
            Class::Pending => {
                Self::report_pending(table_bank, dword);
                return Ok(Converted::Discard);
            }
        };
        let host = entry.host();
        Ok(Converted::Write {
            bank: Self::register_bank(host.bank),
            dword: u32::from(host.dword),
            value: host_value,
            index: entry.flags().uconfig_index,
        })
    }

    #[cold]
    fn unsupported(bank: RegisterBank, dword: u32, value: u32, reason: &str) -> Error {
        Error::unsupported(format!("guest {bank:?} register {dword:#x} = {value:#010x}: {reason}"))
    }

    #[cold]
    fn report_pending(bank: Bank, dword: u32) {
        let name = crate::amd::defs::conversion::name(bank, dword).unwrap_or("unknown guest register");
        crate::agc::abi::report("gfx12 register conversion pending", name);
    }

    const fn map_bank(bank: RegisterBank) -> Bank {
        match bank {
            RegisterBank::Context => Bank::Context,
            RegisterBank::Shader => Bank::Shader,
            RegisterBank::UserConfig => Bank::UserConfig,
        }
    }

    const fn register_bank(bank: Bank) -> RegisterBank {
        match bank {
            Bank::Context => RegisterBank::Context,
            Bank::Shader => RegisterBank::Shader,
            Bank::UserConfig => RegisterBank::UserConfig,
        }
    }
}

/// What a group of guest context register writes says about the DCC of the colour slots (D112).
/// gfx11 has the enable in CB_COLORn_FDCC_CONTROL, where the PS5 has the fields in
/// CB_COLORn_DCC_CONTROL, the enable in CB_COLORn_INFO and the sample count in CB_COLORn_ATTRIB.
///
/// A title need not send the three together: the SDK's `FilteredStateBuffer` forwards only the
/// registers whose values differ from what the state buffer last sent, and Ghost of Yotei binds a
/// display buffer by its addresses and DCC_CONTROL alone. What the registers left out hold is
/// known to the GPU and to the title, not to the thread that records. So an indirect table's
/// writes become read-modify-writes of the bits each register decides ([`Self::merge`],
/// `tables::TableConverter`). Direct writes have no room for one: a group with all three is
/// composed ([`Self::complete`]), a split one is reported.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ColorCompression {
    /// A bit a slot: its INFO is in the group, has DCC_ENABLE, its ATTRIB is in the group, has
    /// four samples or more, and its DCC_CONTROL is in the group.
    info: u8,
    enabled: u8,
    attrib: u8,
    many_samples: u8,
    control: u8,
    /// The host fields of the DCC_CONTROLs in the group, by slot ([`fields::cb_color_fdcc_control`]).
    fields: [u32; Self::SLOTS as usize],
}

impl ColorCompression {
    pub const SLOTS: u32 = 8;
    const BASE: u32 = Self::dword(gfx10::CB_COLOR0_BASE::OFFSET);
    const STRIDE: u32 = Self::dword(gfx10::CB_COLOR1_BASE::OFFSET) - Self::BASE;
    const INFO: u32 = Self::dword(gfx10::CB_COLOR0_INFO::OFFSET) - Self::BASE;
    const ATTRIB: u32 = Self::dword(gfx10::CB_COLOR0_ATTRIB::OFFSET) - Self::BASE;
    const CONTROL: u32 = Self::dword(gfx10::CB_COLOR0_DCC_CONTROL::OFFSET) - Self::BASE;

    const fn dword(offset: u32) -> u32 {
        offset / 4 - RegisterBank::Context.base()
    }

    /// The guest context dword of colour slot `slot`'s DCC_CONTROL.
    pub const fn control_dword(slot: u32) -> u32 {
        Self::BASE + slot * Self::STRIDE + Self::CONTROL
    }

    /// The slot of guest context dword `dword` and the register within it.
    fn place(dword: u32) -> Option<(u32, u32)> {
        let at = ShaderRegister::register_offset(dword).wrapping_sub(Self::BASE);
        (at < Self::SLOTS * Self::STRIDE).then_some((at / Self::STRIDE, at % Self::STRIDE))
    }

    /// The group's writes taken in; a later write of a register replaces an earlier one.
    pub fn of(writes: impl Iterator<Item = ShaderRegister>) -> Self {
        let mut group = Self::default();
        for ShaderRegister { offset, value } in writes {
            let Some((slot, register)) = Self::place(offset) else { continue };
            let bit = 1u8 << slot;
            let set = |mask: &mut u8, on: bool| *mask = (*mask & !bit) | if on { bit } else { 0 };
            match register {
                Self::INFO => {
                    group.info |= bit;
                    set(&mut group.enabled, gfx10::CB_COLOR0_INFO::DCC_ENABLE.get(value) != 0);
                }
                Self::ATTRIB => {
                    group.attrib |= bit;
                    set(&mut group.many_samples, gfx10::CB_COLOR0_ATTRIB::NUM_SAMPLES.get(value) >= 2);
                }
                Self::CONTROL => {
                    group.control |= bit;
                    group.fields[slot as usize] = fields::cb_color_fdcc_control(value).unwrap_or(0);
                }
                _ => {}
            }
        }
        group
    }

    /// `host`, the fields of slot `slot`'s FDCC_CONTROL, with the enable the group's INFO asks for.
    fn enabled_in(&self, slot: u32, host: u32) -> u32 {
        if self.enabled >> slot & 1 == 0 {
            return host;
        }
        fields::fdcc_enabled(host, 2 * u32::from(self.many_samples >> slot & 1))
    }

    /// The host value of the guest context write at `dword`, whose own conversion gave `host`:
    /// an FDCC_CONTROL gets the enable its slot's INFO asks for.
    pub fn complete(&self, dword: u32, host: u32) -> u32 {
        match Self::place(dword) {
            Some((slot, Self::CONTROL)) => self.enabled_in(slot, host),
            _ => host,
        }
    }

    /// Whether guest context dword `dword` is a colour slot's DCC_CONTROL.
    pub fn is_control(dword: u32) -> bool {
        matches!(Self::place(dword), Some((_, Self::CONTROL)))
    }

    /// What the group's writes do to slot `slot`'s FDCC_CONTROL: the bits its registers in the
    /// group decide, and their values ([`fields::FDCC_OF_INFO`] and the two beside it).
    pub fn merge(&self, slot: u32) -> (u32, u32) {
        let has = |registers: u8| registers >> slot & 1 != 0;
        let (mut mask, mut value) = (0, 0);
        if has(self.control) {
            mask |= fields::FDCC_OF_DCC_CONTROL;
            value |= self.fields[slot as usize] & fields::FDCC_OF_DCC_CONTROL;
        }
        if has(self.info) {
            mask |= fields::FDCC_OF_INFO;
            if has(self.enabled) {
                value |= fields::fdcc_enabled(0, 0) & fields::FDCC_OF_INFO;
            }
        }
        if has(self.attrib) {
            mask |= fields::FDCC_OF_ATTRIB;
            value |= fields::fdcc_enabled(0, 2 * u32::from(has(self.many_samples))) & fields::FDCC_OF_ATTRIB;
        }
        (mask, value)
    }

    /// Reports the slots whose DCC a group of direct writes cannot follow: an INFO that turns
    /// DCC on with no DCC_CONTROL in the group to carry the enable, or a DCC_CONTROL with no
    /// INFO to say whether DCC is on.
    pub fn report_split(&self) {
        let (alone, unknown) = (self.info & self.enabled & !self.control, self.control & !self.info);
        if alone != 0 {
            crate::gpu::agc::state_report_once("direct register writes turn DCC on in CB_COLORn_INFO without the CB_COLORn_DCC_CONTROL that carries the enable on gfx11: the host keeps the FDCC_CONTROL it has", u32::from(alone));
        }
        if unknown != 0 {
            crate::gpu::agc::state_report_once("direct register writes of CB_COLORn_DCC_CONTROL come without the CB_COLORn_INFO that says whether DCC is on: the host leaves DCC off", u32::from(unknown) << 8);
        }
    }
}

/// Writes SET packets directly into the supplied command buffer.
pub struct RunWriter<'a> {
    converter: RegisterConverter<'a>,
}

impl<'a> RunWriter<'a> {
    pub fn new(consts: &'a DeviceConstants) -> Self {
        Self { converter: RegisterConverter::new(consts) }
    }

    fn split_context(&self, bank: RegisterBank) -> bool {
        bank == RegisterBank::Context && self.converter.consts.host == HostGeneration::Gfx12
    }

    pub fn single_size(&self, bank: RegisterBank, offset: u32) -> u32 {
        if self.split_context(bank) { ContextFields::of(offset).dwords() } else { 3 }
    }

    pub fn max_single_size(&self, bank: RegisterBank) -> u32 {
        if self.split_context(bank) { ContextFields::Stencil(0).dwords() } else { 3 }
    }

    pub fn pairs_size(&self, bank: RegisterBank, pairs: &[ShaderRegister]) -> Result<u32> {
        let count = if self.split_context(bank) {
            pairs.iter().try_fold(0u32, |n, pair| n.checked_add(ContextFields::of(pair.offset).dwords()))
        } else {
            u32::try_from(pairs.len()).ok().and_then(|n| n.checked_mul(3))
        };
        count.ok_or_else(|| Error::invalid("register pair count overflow"))
    }

    /// One guest write may update multiple host context registers. A rejected
    /// value leaves the entire reservation padded with NOPs.
    pub fn single(&self, bank: RegisterBank, dword: u32, value: u32, out: &mut [u32]) -> Result<()> {
        use super::gfx12::ContextUpdate;
        let fields = if self.split_context(bank) { ContextFields::of(dword) } else { ContextFields::Plain };
        let out = Self::prefix(out, fields.dwords() as usize)?;
        let converted = self.converter.convert(bank, dword, value);
        let primary = match converted {
            Ok(Converted::Write { bank, dword, value, index }) => {
                if !fields.replaces_primary() {
                    out[..2].copy_from_slice(&Self::set_header(bank, dword, 1, index)?);
                    out[2] = value;
                }
                value
            }
            Ok(Converted::Discard) if matches!(fields, ContextFields::Stencil(_)) => 0,
            discarded => {
                nop(out);
                return discarded.map(|_| ());
            }
        };
        if fields == ContextFields::Hull {
            if let Some(primitive) = StageLink::patch_primitive(value) {
                out[3..5].copy_from_slice(&Self::set_header(RegisterBank::UserConfig, StageLink::PRIMITIVE, 1, 1)?);
                out[5] = primitive;
            } else {
                nop(&mut out[3..]);
            }
            return Ok(());
        }
        let mut pos = if fields.replaces_primary() { 0 } else { 3 };
        fields.emit(value, primary, |slot, mask, data| {
            pos += ContextUpdate { mask, data }.write(
                &mut out[pos..], ContextFields::register(slot), mask == ContextFields::owned(slot), 0,
            );
        });
        debug_assert_eq!(pos, out.len());
        Ok(())
    }

    /// Dwords of one legal SH or uconfig SET segment, including its header and offset.
    pub fn range_size(&self, bank: RegisterBank, first: u32, count: u32) -> Result<u32> {
        self.set_run(bank, first, count)?;
        Ok(count + 2)
    }

    /// Writes one SET segment for a guest range. Without values, `out` is the exact packet
    /// footprint and only its header and offset are written. The game fills its payload later.
    pub fn range(&self, bank: RegisterBank, first: u32, values: Option<&[u32]>, out: &mut [u32]) -> Result<()> {
        let count = values.map_or_else(|| out.len().saturating_sub(2), <[u32]>::len);
        let count = u32::try_from(count).map_err(|_| Error::invalid("register range count overflow"))?;
        let run = self.set_run(bank, first, count)?;
        let out = Self::prefix(out, count as usize + 2)?;
        let header = Self::set_header(bank, u32::from(run.first.dword), count, run.uconfig_index)?;
        // A contiguous MOVE run changes only the packet offset. The SDK can still
        // patch its payload after recording, including the merged HS/GS pointer.
        let late_fill = u32::from(run.first.dword) != first
            || self.converter.map.bank(run.first.bank).late_fill.all_set(first, count);
        match values {
            None if !late_fill => return Err(Error::unsupported("register range does not allow late fill")),
            None => {}
            Some(values) if late_fill => out[2..].copy_from_slice(values),
            Some(values) => {
                for (offset, (&value, word)) in values.iter().zip(&mut out[2..]).enumerate() {
                    let dword = first + offset as u32;
                    match self.converter.convert(bank, dword, value) {
                        Ok(Converted::Write { value, .. }) => *word = value,
                        // The generated set bitmap allows DROP only at a host hole (D78).
                        Ok(Converted::Discard) => *word = 0,
                        Err(error) => {
                            nop(out);
                            return Err(error);
                        }
                    }
                }
            }
        }
        out[..2].copy_from_slice(&header);
        Ok(())
    }

    /// Writes pairs in guest order. An error
    /// converting any pair replaces the reserved footprint with NOP padding.
    pub fn pairs(&self, bank: RegisterBank, pairs: &[ShaderRegister], out: &mut [u32]) -> Result<()> {
        let out = Self::prefix(out, self.pairs_size(bank, pairs)? as usize)?;
        let compression = (bank == RegisterBank::Context && !self.split_context(bank))
            .then(|| ColorCompression::of(pairs.iter().copied()));
        let inputs = if self.split_context(bank) {
            StageLink::last(pairs, StageLink::PS).map(StageLink::inputs)
        } else { None };
        let mut pos = 0;
        for pair in pairs {
            let size = self.single_size(bank, pair.offset) as usize;
            let packet = &mut out[pos..pos + size];
            pos += size;
            if let Err(error) = self.single(bank, pair.offset, pair.value, packet) {
                nop(out);
                return Err(error);
            }
            if ShaderRegister::register_offset(pair.offset) == StageLink::VS {
                packet[2] |= inputs.unwrap_or(0);
            }
            if let Some(compression) = &compression {
                // A discarded pair left a NOP, whose third dword nothing reads.
                packet[2] = compression.complete(pair.offset, packet[2]);
            }
        }
        if let Some(compression) = compression {
            compression.report_split();
        }
        Ok(())
    }

    fn set_run(&self, bank: RegisterBank, first: u32, count: u32) -> Result<SetRun> {
        self.converter.map.set_run(RegisterConverter::map_bank(bank), first, count).ok_or_else(|| {
            Error::invalid(format!("guest {bank:?} register range {first:#x} + {count} cannot be one host SET segment"))
        })
    }

    pub(super) fn set_header(bank: RegisterBank, dword: u32, count: u32, index: u8) -> Result<[u32; 2]> {
        let opcode = match bank {
            RegisterBank::Context => pkt3::SET_CONTEXT_REG,
            RegisterBank::Shader => pkt3::SET_SH_REG,
            RegisterBank::UserConfig if index == 0 => pkt3::SET_UCONFIG_REG,
            RegisterBank::UserConfig => SET_UCONFIG_REG_INDEX::OPCODE,
        };
        // All three SET banks use a bank-relative dword in bits 15:0. The indexed packet's
        // offset and index fields have the same layout in the gfx11 and gfx12 PFP tables.
        let offset = dword | SET_UCONFIG_REG_INDEX::INDEX.field.put(u32::from(index));
        Ok([header(opcode, count + 2, 0)?, offset])
    }

    fn prefix(out: &mut [u32], dwords: usize) -> Result<&mut [u32]> {
        out.get_mut(..dwords).ok_or_else(|| Error::invalid("output is too short for the register packet(s)"))
    }
}
