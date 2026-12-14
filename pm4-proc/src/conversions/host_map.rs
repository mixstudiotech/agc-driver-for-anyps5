//! Derives the direct host PM4 maps from the legacy classifications and the host register files.

use super::{
    bank_named, classify, databases, guest_registers, number, program_index, strings, words, Chip,
    Entry as LegacyEntry, GuestRegisters, List, ADDR, BANKS, BANK_VARIANTS, CLASSES, DROP, FIELD, GUEST, HOSTS, LIST,
    MOVE, OBJECT, PASS, PENDING, SPLIT,
};
use regex_lite::Regex;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write;

type Slot = (usize, u64);
const CONTEXT: usize = 0;
const UCONFIG: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Pass,
    Move,
    Field,
    Object,
    Driver,
    Drop,
    Reject,
    Pending,
}

impl Class {
    fn guest_owned(self) -> bool {
        matches!(self, Self::Pass | Self::Move | Self::Field | Self::Object)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    None,
    Program(usize),
    Hook(&'static str),
    MirrorAddress(u32),
    SurfaceMode(&'static str),
    Accept { mask: u32, value: u32 },
    Default(u32),
}

impl Rule {
    const ZERO: Self = Self::Accept { mask: u32::MAX, value: 0 };

    /// The legacy hooks whose value conversion is independent of the command buffer. Index
    /// selection and the geometry limits are fixed by the register, so they become metadata.
    fn legacy_field(hook: &str, register: &str) -> Result<Self, String> {
        let hook = match (hook, register) {
            ("db_render_control", _) => "DbRenderControl",
            ("gfx12_exports", _) => "Gfx12Exports",
            ("gfx12_depth_view", _) => "Gfx12DepthView",
            ("db_count_control", _) => "DbCountControl",
            ("db_render_override", _) => "DbRenderOverride",
            ("db_shader_control", _) => "DbShaderControl",
            ("hardware_screen_offset", _) => "HardwareScreenOffset",
            ("spi_ps_input_cntl", _) => "SpiPsInputCntl",
            ("spi_ps_in_control", _) => "SpiPsInControl",
            ("cb_color_control", _) => "CbColorControl",
            ("pa_sc_shader_control", _) => "PaScShaderControl",
            ("pa_cl_vs_out_cntl", _) => "PaClVsOutCntl",
            ("pa_su_line_stipple_cntl", _) => "PaSuLineStippleCntl",
            ("pa_sc_mode_cntl_0", _) => "PaScModeCntl0",
            ("vgt_draw_payload_cntl", _) => "VgtDrawPayloadCntl",
            ("vgt_tf_param", _) => "VgtTfParam",
            ("vgt_gs_out_prim_type", _) => "VgtGsOutPrimType",
            ("cb_color_info", _) => "CbColorInfo",
            ("cb_color_attrib", _) => "CbColorAttrib",
            ("cb_color_fdcc_control", _) => "CbColorFdccControl",
            ("cb_color_dcc_base", _) => "CbColorDccBase",
            ("db_htile_surface", _) => "DbHtileSurface",
            ("ge_multi_prim_ib_reset_en", _) => "GeMultiPrimIbResetEn",
            ("ge_cntl", _) => "GeCntl",
            ("vgt_hs_offchip_param", _) => "VgtHsOffchipParam",
            ("vgt_tf_ring_size", _) => "VgtTfRingSize",
            ("pa_cl_ngg_cntl", _) => "PaClNggCntl",
            ("scissor_tl", _) => "ScissorTl",
            ("gs_instance_cnt", _) => "GsInstanceCnt",
            ("geometry_engine_limit", "GE_MAX_OUTPUT_PER_SUBGROUP") => "GeometryMaxOutput",
            ("geometry_engine_limit", "GE_NGG_SUBGRP_CNTL") => "GeometryNggSubgroup",
            ("geometry_engine_limit", "SPI_SHADER_POS_FORMAT") => "GeometryPositionFormat",
            ("vgt_shader_stages_en", _) => "VgtShaderStagesEn",
            ("vgt_primitive_type", _) => "VgtPrimitiveType",
            ("vgt_index_type", _) => "VgtIndexType",
            _ => return Err(format!("FIELD hook {hook:?} has no pure rule for {register}")),
        };
        Ok(Self::Hook(hook))
    }

    fn emit(self, out: &mut String, path: &str) {
        let _ = write!(out, "{path}::Rule::");
        match self {
            Self::None => out.push_str("None"),
            Self::Program(index) => {
                let _ = write!(out, "Program({index})");
            }
            Self::Hook(hook) => {
                let _ = write!(out, "Hook({path}::PureHook::{hook})");
            }
            Self::MirrorAddress(mask) => {
                let _ =
                    write!(out, "Hook({path}::PureHook::MirrorAddress({path}::MirrorAddress {{ mask: {mask:#x} }}))");
            }
            Self::SurfaceMode(plane) => {
                let _ = write!(out, "Hook({path}::PureHook::SurfaceMode({path}::SurfaceMode::{plane}))");
            }
            Self::Accept { mask, value } => {
                let _ = write!(out, "Accept({path}::AcceptedValue {{ mask: {mask:#x}, value: {value:#x} }})");
            }
            Self::Default(value) => {
                let _ = write!(out, "Default({value:#x})");
            }
        }
    }
}

/// A host-map-only DROP, DRIVER or REJECT decision. REJECT defaults to accepting zero.
#[derive(Clone, Copy)]
struct Decision {
    class: Class,
    rule: Rule,
}

impl Decision {
    fn parse(raw: &Value) -> Result<Self, String> {
        if raw["note"].as_str().is_none_or(|note| note.trim().is_empty()) {
            return Err(format!("missing note in {raw}"));
        }
        let (class, rule) = match raw["class"].as_str() {
            Some("DROP") => (Class::Drop, Rule::None),
            Some("DRIVER") => (Class::Driver, Rule::None),
            Some("REJECT") => {
                let value = u32::try_from(number(raw.get("accept"), 0)?)
                    .map_err(|_| format!("accepted value is out of range in {raw}"))?;
                (Class::Reject, Rule::Accept { mask: u32::MAX, value })
            }
            _ => return Err(format!("host override needs DROP, DRIVER or REJECT in {raw}")),
        };
        if class != Class::Reject && raw.get("accept").is_some() {
            return Err(format!("only REJECT takes an accepted value in {raw}"));
        }
        Ok(Self { class, rule })
    }
}

struct Override {
    pattern: Regex,
    hosts: Vec<String>,
    old_class: usize,
    decision: Decision,
    used: bool,
}

struct Policy {
    driver_drop: [Regex; 3],
    overrides: Vec<Override>,
    guest_uconfig: BTreeMap<String, Decision>,
    color_swizzles: [[u8; 32]; 2],
    depth_swizzle: u8,
}

impl Policy {
    fn parse() -> Result<Self, String> {
        let list: Value = serde_json::from_str(LIST).map_err(|error| error.to_string())?;
        let config = &list["host_map"];
        let driver_drop = config["driver_drop"].as_object().ok_or("missing driver_drop policy")?;
        let mut banks = [None, None, None];
        for (bank, pattern) in driver_drop {
            let pattern = pattern.as_str().ok_or("driver_drop patterns must be strings")?;
            banks[bank_named(bank)?] =
                Some(Regex::new(&format!("^(?:{pattern})$")).map_err(|error| error.to_string())?);
        }
        let [Some(context), Some(shader), Some(uconfig)] = banks else {
            return Err("driver_drop needs a pattern for each bank".into());
        };

        let mut overrides = Vec::new();
        for raw in config["overrides"].as_array().ok_or("missing overrides")? {
            let pattern = raw["match"].as_str().ok_or_else(|| format!("missing override pattern: {raw}"))?;
            let pattern = Regex::new(&format!("^(?:{pattern})$")).map_err(|error| error.to_string())?;
            let hosts = strings(raw.get("hosts"), "override hosts")?;
            if let Some(host) = hosts.iter().find(|host| !HOSTS.contains(&host.as_str())) {
                return Err(format!("unknown override host {host:?}"));
            }
            let old = raw["old"].as_str().unwrap_or("DROP");
            let old_class = CLASSES
                .iter()
                .position(|&class| class == old)
                .ok_or_else(|| format!("unknown legacy class {old:?} in {raw}"))?;
            overrides.push(Override { pattern, hosts, old_class, decision: Decision::parse(raw)?, used: false });
        }

        let guest_uconfig = config["guest_uconfig"]
            .as_object()
            .ok_or("missing guest_uconfig decisions")?
            .iter()
            .map(|(name, raw)| {
                Decision::parse(raw)
                    .map(|decision| (name.clone(), decision))
                    .map_err(|error| format!("{name}: {error}"))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let swizzles = &config["gfx115_swizzles"];
        let color_swizzles = [Self::swizzles(&swizzles["color_2d"])?, Self::swizzles(&swizzles["color_3d"])?];
        let depth_swizzle = Self::swizzle(&swizzles["depth"])?;
        Ok(Self { driver_drop: [context, shader, uconfig], overrides, guest_uconfig, color_swizzles, depth_swizzle })
    }

    fn swizzles(values: &Value) -> Result<[u8; 32], String> {
        let values = values.as_array().ok_or("swizzle modes must be an array")?;
        let values = values.iter().map(Self::swizzle).collect::<Result<Vec<_>, _>>()?;
        values.try_into().map_err(|_| "a swizzle map must have 32 modes".into())
    }

    fn swizzle(value: &Value) -> Result<u8, String> {
        value
            .as_u64()
            .filter(|&mode| mode < 32)
            .map(|mode| mode as u8)
            .ok_or_else(|| format!("bad five-bit swizzle mode: {value}"))
    }

    fn decision(
        &mut self,
        generation: &str,
        guest: Slot,
        name: &str,
        old_class: usize,
    ) -> Result<Option<Decision>, String> {
        // These are guest CP/firmware readbacks or unsupported direct CP and
        // GDS controls. No decision here generates a host register write.
        if guest.0 == UCONFIG && old_class == PENDING {
            return self
                .guest_uconfig
                .remove(name)
                .map(Some)
                .ok_or_else(|| format!("undecided {generation} uconfig register {name}: add a guest_uconfig decision"));
        }
        let Some(rule) = self.overrides.iter_mut().find(|rule| {
            rule.old_class == old_class
                && (rule.hosts.is_empty() || rule.hosts.iter().any(|host| host == generation))
                && rule.pattern.is_match(name)
        }) else {
            return Ok(None);
        };
        rule.used = true;
        Ok(Some(rule.decision))
    }

    fn validate(&self) -> Result<(), String> {
        let unused =
            self.overrides.iter().filter(|rule| !rule.used).map(|rule| rule.pattern.as_str()).collect::<Vec<_>>();
        if !unused.is_empty() {
            return Err(format!("unused host_map overrides: {}", unused.join(", ")));
        }
        Ok(())
    }
}

struct Mapping {
    class: Class,
    host: Slot,
    rule: Rule,
}

impl Mapping {
    fn from_legacy(
        guest: Slot,
        name: &str,
        old: &LegacyEntry,
        program: Option<usize>,
        chip: &Chip<'_>,
        policy: &Policy,
    ) -> Result<Self, String> {
        let host = (old.bank, old.dword);
        let hook = old.hook.as_deref().unwrap_or("");
        let identity = |class| Self { class, host, rule: Rule::None };
        let field = |rule| Self { class: Class::Field, host, rule };
        let reject = |rule| Self { class: Class::Reject, host: guest, rule };
        match old.class {
            PASS => Ok(identity(Class::Pass)),
            MOVE => Ok(identity(Class::Move)),
            OBJECT => Ok(identity(Class::Object)),
            FIELD => match program {
                Some(index) => Ok(field(Rule::Program(index))),
                None => Ok(field(Rule::legacy_field(hook, name)?)),
            },
            SPLIT if hook == "cb_blend_control" => Ok(field(Rule::Hook("CbBlendFactors"))),
            ADDR => match hook {
                "color_base" | "depth_base" => Ok(identity(if host == guest { Class::Pass } else { Class::Move })),
                "color_base_ext" => Ok(field(Self::mirror(chip, name, "BASE_256B")?)),
                "depth_base_hi" => Ok(field(Self::mirror(chip, name, "BASE_HI")?)),
                "color_mode" => Ok(field(Rule::SurfaceMode("Color"))),
                "depth_mode" => Ok(field(Rule::SurfaceMode("Depth"))),
                "stencil_mode" => Ok(field(Rule::SurfaceMode("Stencil"))),
                _ => Err(format!("ADDR hook {hook:?} has no pure rule")),
            },
            GUEST => match (hook, name) {
                ("tmpring_size", "SPI_TMPRING_SIZE") => Ok(field(Rule::Hook("ScratchGraphics"))),
                ("tmpring_size", "COMPUTE_TMPRING_SIZE") => Ok(field(Rule::Hook("ScratchCompute"))),
                ("pixel_program", "SPI_SHADER_PGM_LO_PS") => Ok(field(Rule::Hook("PixelProgramLo"))),
                ("pixel_program", "SPI_SHADER_PGM_HI_PS") => Ok(field(Rule::Hook("PixelProgramHi"))),
                ("unsupported" | "fsr_disabled", _) => Ok(reject(Rule::ZERO)),
                ("vgt_strmout_config", _) => Ok(reject(Rule::Accept { mask: 0x7f, value: 0 })),
                ("texture_gradient_factors", _) => Ok(reject(Rule::Accept { mask: u32::MAX, value: 0x4000_0040 })),
                _ => Err(format!("GUEST hook {hook:?} has no pure rule")),
            },
            DROP if chip.place(name).is_some() && policy.driver_drop[guest.0].is_match(name) => {
                Self::from_decision(guest, name, Decision { class: Class::Driver, rule: Rule::None }, chip)
            }
            DROP => Ok(Self { class: Class::Drop, host: guest, rule: Rule::None }),
            PENDING => Ok(Self { class: Class::Pending, host: guest, rule: Rule::None }),
            other => Err(format!("legacy {} needs a direct host map rule", CLASSES[other])),
        }
    }

    fn from_decision(guest: Slot, name: &str, decision: Decision, chip: &Chip<'_>) -> Result<Self, String> {
        let (host, rule) = if decision.class == Class::Driver {
            let (bank, dword, ty) = chip.place(name).ok_or("DRIVER has no same-name host register")?;
            let rule = if name.starts_with("SX_MRT") && name.ends_with("_BLEND_OPT") {
                Rule::Default(Self::blend_opt_default(chip, ty)?)
            } else {
                Rule::None
            };
            ((bank, dword), rule)
        } else {
            (guest, decision.rule)
        };
        Ok(Self { class: decision.class, host, rule })
    }

    fn mirror(chip: &Chip<'_>, name: &str, high_field: &str) -> Result<Rule, String> {
        // radv packs the base in 256-byte units, then shifts by 32 for its high register.
        const HIGH_ADDRESS_START: u64 = 8 + u32::BITS as u64;
        const MIRROR_ADDRESS_BIT: u64 = 40;
        let fields = chip.fields(chip.place(name).and_then(|(_, _, ty)| ty)).ok_or("no address fields on the host")?;
        let field = fields.get(high_field).ok_or_else(|| format!("no {high_field} on the host"))?;
        let bit = field.low + (MIRROR_ADDRESS_BIT - HIGH_ADDRESS_START);
        if bit > field.high {
            return Err(format!("{high_field} does not hold address bit {MIRROR_ADDRESS_BIT}"));
        }
        Ok(Rule::MirrorAddress(1 << bit))
    }

    fn blend_opt_default(chip: &Chip<'_>, ty: Option<&str>) -> Result<u32, String> {
        let fields = chip.fields(ty).ok_or("blend optimization register has no host fields")?;
        let mut value = 0;
        for name in ["COLOR_COMB_FCN", "ALPHA_COMB_FCN"] {
            let field = fields.get(name).ok_or_else(|| format!("no {name} on the host"))?;
            let none = chip
                .values(field.values)
                .and_then(|values| values.get("OPT_COMB_NONE").copied())
                .ok_or_else(|| format!("{name} has no OPT_COMB_NONE value"))?;
            if none >= 1 << (field.high - field.low + 1) {
                return Err(format!("{name} cannot hold OPT_COMB_NONE={none}"));
            }
            value |= (none << field.low) as u32;
        }
        Ok(value)
    }
}

struct Record {
    mapping: Mapping,
    late_fill: bool,
    index: u8,
    shadowed: bool,
    cp_replay: bool,
}

impl Record {
    fn new(name: &str, at: Slot, mapping: Mapping, shadow: &HashSet<u64>) -> Result<Self, String> {
        let (bank, dword) = mapping.host;
        if dword >= BANKS[bank].2 {
            return Err(format!("host dword {dword:#x} is outside its bank"));
        }
        let in_place = mapping.host == at;
        if mapping.class == Class::Pass && !in_place {
            return Err("PASS changes the register's offset or bank".into());
        }
        if mapping.class == Class::Field
            && !matches!(mapping.rule, Rule::Program(_) | Rule::Hook(_) | Rule::MirrorAddress(_) | Rule::SurfaceMode(_))
        {
            return Err("FIELD does not have a field program or pure hook".into());
        }
        let late_fill = in_place && matches!(mapping.class, Class::Pass | Class::Object);
        let shadowed = shadow.contains(&(BANKS[bank].1 + dword * 4));
        let index = match name {
            "VGT_PRIMITIVE_TYPE" => 1,
            "VGT_INDEX_TYPE" => 2,
            _ => 0,
        };
        if index != 0 && !(mapping.class.guest_owned() && bank == UCONFIG) {
            return Err("indexed register has no guest-owned uconfig target".into());
        }
        // PAL's gfx11 shadow list explicitly excludes VGT_INDEX_TYPE. The CP keeps a separate
        // copy, so the runtime captures and replays index 2 in the IndexType slot (PLAN §7.6).
        let cp_replay = index == 2 && in_place && mapping.rule == Rule::Hook("VgtIndexType");
        Ok(Self { mapping, late_fill, index, shadowed, cp_replay })
    }
}

struct Host<'a> {
    generation: &'a str,
    names: BTreeMap<Slot, &'a str>,
    entries: BTreeMap<Slot, Record>,
    pending: BTreeMap<Slot, String>,
    unshadowed: Vec<Slot>,
    engines: [u8; 256],
}

impl<'a> Host<'a> {
    fn build(
        generation: &'a str,
        chip: &Chip<'a>,
        registers: &GuestRegisters<'_>,
        legacy: BTreeMap<Slot, LegacyEntry>,
        mut notes: BTreeMap<Slot, String>,
        programs: &mut Vec<super::Program>,
        policy: &mut Policy,
    ) -> Result<Self, String> {
        let mut names = BTreeMap::new();
        for &name in &chip.order {
            if let Some((bank, dword, _)) = chip.place(name) {
                names.entry((bank, dword)).or_insert(name);
            }
        }
        let shadow = crate::shadow::addresses(generation)?;
        let mut entries = BTreeMap::new();
        let mut owners = BTreeMap::new();
        let mut unshadowed = Vec::new();
        let mut violations = Vec::new();
        for (at, old) in legacy {
            let (name, _) = &registers[&at];
            // Preserve the original program ordering even if an old FIELD is overridden.
            let program = old.program.as_ref().map(|program| program_index(programs, program));
            let mapping = match policy.decision(generation, at, name, old.class)? {
                Some(decision) => Mapping::from_decision(at, name, decision, chip),
                None => Mapping::from_legacy(at, name, &old, program, chip, policy),
            }
            .map_err(|error| format!("{generation} {name}: {error}"))?;
            let record =
                Record::new(name, at, mapping, &shadow).map_err(|error| format!("{generation} {name}: {error}"))?;
            let Mapping { class, host, .. } = record.mapping;
            if class == Class::Pending {
                return Err(format!("{generation} {name}: register is still PENDING"));
            }
            if class != Class::Pending {
                notes.remove(&at);
            }
            if class.guest_owned() || class == Class::Driver {
                let host_name =
                    names.get(&host).ok_or_else(|| format!("{generation} {name}: target is a host hole"))?;
                if let Some((previous_name, previous_class)) = owners.insert(host, (name, class)) {
                    return Err(format!("{generation} {host_name}: {previous_name} ({previous_class:?}) and {name} ({class:?}) both own the host slot"));
                }
                if class.guest_owned() && !record.shadowed {
                    unshadowed.push(at);
                    if !record.cp_replay {
                        violations.push(format!("{name} -> {host_name} {}:{:#x}", BANK_VARIANTS[host.0], host.1));
                    }
                }
            }
            entries.insert(at, record);
        }
        if !violations.is_empty() {
            let message =
                format!("{generation} guest-owned registers outside the shadow LOAD ranges: {}", violations.join(", "));
            if generation == "gfx115" {
                return Err(message);
            }
            eprintln!("warning: {message}");
        }
        let engines = Self::packet_engines(if generation == "gfx115" { "gfx11" } else { generation })?;
        Ok(Self { generation, names, entries, pending: notes, unshadowed, engines })
    }

    fn packet_engines(generation: &str) -> Result<[u8; 256], String> {
        let &(_, json, header) = crate::CP_TABLES
            .iter()
            .find(|(chip, _, _)| *chip == generation)
            .ok_or_else(|| format!("no packet data for {generation}"))?;
        let table: Value = serde_json::from_str(json).map_err(|error| format!("{generation} packet data: {error}"))?;
        let opcodes = crate::opcodes(header);
        let mut engines = [0; 256];
        for (engine, mask) in [("pfp", 1), ("meg", 2), ("mec", 4)] {
            let packets = table["pm4_packets"][engine]
                .as_object()
                .ok_or_else(|| format!("{generation} packet data has no {engine} engine"))?;
            for name in packets.keys() {
                let opcode = opcodes
                    .get(name)
                    .and_then(|&code| u8::try_from(code).ok())
                    .ok_or_else(|| format!("{generation} {engine} packet {name} has no 8-bit opcode"))?;
                engines[usize::from(opcode)] |= mask;
            }
        }
        Ok(engines)
    }

    fn register(path: &str, (bank, dword): Slot) -> String {
        format!("{path}::Register {{ bank: {path}::Bank::{}, dword: {dword:#x} }}", BANK_VARIANTS[bank])
    }

    fn emit(&self, out: &mut String, path: &str, rules: &mut Vec<Rule>) -> Result<(), String> {
        let host = self.generation.to_ascii_uppercase();
        for (bank, &(suffix, _, dwords)) in BANKS.iter().enumerate() {
            let prefix = format!("{host}_{}", suffix.to_ascii_uppercase());
            let mut holes = vec![u64::MAX; dwords as usize / 64];
            let mut late = vec![0u64; holes.len()];
            let mut set = vec![0u64; holes.len()];
            let _ = writeln!(out, "static {prefix}_ENTRIES: [{path}::Entry; {dwords}] = [");
            for dword in 0..dwords {
                let at = (bank, dword);
                let (word, bit) = (dword as usize / 64, 1u64 << (dword % 64));
                let hole = !self.names.contains_key(&at);
                if !hole {
                    holes[word] &= !bit;
                }
                let Some(record) = self.entries.get(&at) else {
                    let _ = write!(out, "{path}::Entry::EMPTY,");
                    continue;
                };
                let Mapping { class, host, rule } = record.mapping;
                if record.late_fill {
                    late[word] |= bit;
                }
                if bank != CONTEXT
                    && (class.guest_owned() && host == at && record.index == 0 || class == Class::Drop && hole)
                {
                    set[word] |= bit;
                }
                let index = match rules.iter().position(|other| *other == rule) {
                    Some(index) => index,
                    None => {
                        rules.push(rule);
                        rules.len() - 1
                    }
                };
                let index = u8::try_from(index).map_err(|_| "more than 256 direct host map rules")?;
                let _ = writeln!(
                    out,
                    "{path}::Entry::new({path}::Class::{class:?}, {}, {index}, {path}::Flags {{ late_fill: {}, uconfig_index: {}, shadowed: {}, cp_replay: {} }}),",
                    Self::register(path, host), record.late_fill, record.index, record.shadowed, record.cp_replay,
                );
            }
            out.push_str("];\n");
            for (label, bitmap) in [("HOLES", holes), ("LATE", late), ("SET", set)] {
                let _ = writeln!(out, "static {prefix}_{label}: [u64; {}] = [", bitmap.len());
                words(out, bitmap.into_iter().map(|word| format!("{word:#x}")));
                out.push_str("];\n");
            }
        }

        let _ = writeln!(out, "static {host}_ENGINES: [u8; 256] = [");
        words(out, self.engines.iter().map(u8::to_string));
        out.push_str("];\n");
        let _ = writeln!(out, "pub static {host}: {path}::HostMap = {path}::HostMap {{ banks: [");
        for &(suffix, _, _) in &BANKS {
            let prefix = format!("{host}_{}", suffix.to_ascii_uppercase());
            let _ = writeln!(out, "{path}::BankMap {{ entries: &{prefix}_ENTRIES, holes: {path}::Bitmap(&{prefix}_HOLES), late_fill: {path}::Bitmap(&{prefix}_LATE), set: {path}::Bitmap(&{prefix}_SET) }},");
        }
        let _ = writeln!(out, "], packet_engines: &{host}_ENGINES, names: &[");
        for (&slot, name) in &self.names {
            let _ = writeln!(out, "({}, {name:?}),", Self::register(path, slot));
        }
        out.push_str("], pending: &[\n");
        for (&slot, note) in &self.pending {
            let _ = writeln!(out, "({}, {note:?}),", Self::register(path, slot));
        }
        out.push_str("], unshadowed: &[\n");
        for &slot in &self.unshadowed {
            let _ = writeln!(out, "{},", Self::register(path, slot));
        }
        out.push_str("] };\n");
        Ok(())
    }
}

/// Every register the SDK's register structures set (`registerstructs.h`), in every slot, with its
/// `kDefault` value: written by `tools/sdk_register_structs.py` from the SDK's
/// `registeroffsetdefs.h` and the WP0 audit of `libSceAgc.a` (docs/sdk-audit.md §4).
const SDK_STRUCTS: &str = include_str!("../../agc/sdk_register_structs.tsv");

impl Host<'_> {
    /// PLAN §6.5: games mostly set state through the SDK's structures, so each register they hold
    /// must be a named guest register with a decided class, and a REJECT class must accept the
    /// structure's default value (else every game using the default state reports an error).
    fn check_sdk_structs(&self) -> Result<(), String> {
        let mut errors = Vec::new();
        for line in SDK_STRUCTS.lines().skip(1).filter(|line| !line.is_empty()) {
            let [structure, index, slot, bank, dword, default] = line.split('\t').collect::<Vec<_>>()[..] else {
                return Err(format!("agc/sdk_register_structs.tsv: malformed line {line:?}"));
            };
            let hex = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16);
            let (Ok(dword), Ok(default)) = (hex(dword), hex(default)) else {
                return Err(format!("agc/sdk_register_structs.tsv: malformed numbers in {line:?}"));
            };
            let place = format!("{structure}::m_regs[{index}] slot {slot} ({bank} {dword:#x})");
            match self.entries.get(&(bank_named(bank)?, dword)).map(|record| (record.mapping.class, &record.mapping.rule)) {
                None => errors.push(format!("{place} is not a named guest register")),
                Some((Class::Pending, _)) => errors.push(format!("{place} is still PENDING")),
                Some((Class::Reject, &Rule::Accept { mask, value })) if default as u32 & mask != value => {
                    errors.push(format!("{place}: REJECT does not accept the default {default:#x}"))
                }
                Some(_) => {}
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(format!("{} SDK register structures (PLAN §6.5): {}", self.generation, errors.join("; ")))
        }
    }
}

pub(crate) fn generate(path: &str) -> Result<String, String> {
    let mut policy = Policy::parse().map_err(|error| format!("agc/register_classes.json host_map: {error}"))?;
    let list = List::parse()?;
    let databases = databases()?;
    let empty = Map::new();
    let guest = Chip::new(&databases["gfx10"], &empty);
    let registers = guest_registers(&guest, &list)?;
    let mut programs = Vec::new();
    let mut rules = vec![Rule::None];
    let mut out = String::new();
    let guest_uconfig = policy.guest_uconfig.clone();
    for generation in HOSTS {
        policy.guest_uconfig.clone_from(&guest_uconfig);
        let chip = Chip::new(&databases[generation], &empty);
        let (legacy, pending) = classify(&guest, &registers, generation, &chip, &list)?;
        let host = Host::build(generation, &chip, &registers, legacy, pending, &mut programs, &mut policy)?;
        host.check_sdk_structs()?;
        if !policy.guest_uconfig.is_empty() {
            return Err(format!("{generation} unused guest uconfig decisions: {:?}", policy.guest_uconfig.keys()));
        }
        host.emit(&mut out, path, &mut rules)?;
    }
    policy.validate()?;
    let _ = writeln!(out, "static RULES: [{path}::Rule; {}] = [", rules.len());
    for rule in rules {
        rule.emit(&mut out, path);
        out.push_str(",\n");
    }
    out.push_str("];\n");
    let [thin, volume] = policy.color_swizzles;
    let _ = writeln!(out, "const GFX115_COLOR_SWIZZLE_2D: [u8; 32] = {thin:?};");
    let _ = writeln!(out, "const GFX115_COLOR_SWIZZLE_3D: [u8; 32] = {volume:?};");
    let _ = writeln!(out, "const GFX115_DEPTH_SWIZZLE: u32 = {};", policy.depth_swizzle);
    Ok(out)
}
