//! The register ranges the CP register shadow restores at the start of a submission (decisions
//! D51), per host generation, in Mesa's `ac_reg_range` form: a byte address and a size in bytes.
//!
//! gfx11.5: Mesa's tables, the ones `ac_get_reg_ranges` returns for GFX11 and GFX11.5
//! (`ac_shadowed_regs.c`), parsed from the vendored file and checked against `gfx115.json`, and
//! the guest state radv never writes ([`GUEST_UCONFIG_STATE`]).
//!
//! gfx12: Mesa has no tables (`ac_get_reg_ranges` asserts `gfx_level < GFX12`). Kernel-queue
//! shadowing (`has_kernelq_reg_shadowing`) is only enabled before gfx11, and on gfx12 radeonsi
//! shadows registers only on user queues, where the firmware owns the shadow (the queue's
//! `shadow_va`; `gfx12_init_gfx_preamble_state` writes CONTEXT_CONTROL without any LOAD packet).
//! The gfx12 ranges are derived from `gfx12.json` by the rules the gfx11 tables follow on
//! `gfx115.json`:
//! - context and SH banks: every register of the bank but the ones the gfx11 tables leave out,
//!   by name (the CP's own registers, the draw and dispatch initiators with their DMA state, the
//!   merged-stage aliases, the dispatch-time compute registers), and gfx12's new registers of
//!   those kinds ([`GFX12_NOT_STATE`]);
//! - user-config bank: the registers the gfx11 tables restore, by name, wherever gfx12 put them
//!   (VGT_PRIMITIVEID_EN and VGT_PRIMITIVEID_RESET moved there from the context bank), and
//!   gfx12's new queue state ([`GFX12_UCONFIG_STATE`]).
//!
//! Applied to `gfx115.json`, the same rules give back exactly the registers of the gfx11 tables.

use crate::cexpr::{Evaluator, Macro};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

const AC_SHADOWED_REGS_C: &str = include_str!("../mesa/ac_shadowed_regs.c");

/// Mesa's `enum ac_reg_range_type` in order, with each type's gfx11 table and register space.
const TYPES: [(&str, &str, u64, u64); 4] = [
    ("UCONFIG", "Gfx11UserConfigShadowRange", 0x3_0000, 0x4_0000),
    ("CONTEXT", "Gfx11ContextShadowRange", 0x2_8000, 0x3_0000),
    ("SH", "Gfx11ShShadowRange", 0xb000, 0xb800),
    ("CS_SH", "Gfx11CsShShadowRange", 0xb800, 0xc000),
];
const UCONFIG: usize = 0;

/// gfx12 registers of the context and SH banks that gfx11.5 does not have and that hold no state,
/// of the kinds the gfx11 tables leave out.
const GFX12_NOT_STATE: &[&str] = &[
    // CP_PIPEID and CP_VMID under their gfx12 names: the CP's own.
    "CP_CP_PIPEID",
    "CP_CP_VMID",
    // The dispatch's size as the dispatch packets write it, like COMPUTE_DIM_X..Z.
    "COMPUTE_PRESCALED_DIM_X",
    "COMPUTE_PRESCALED_DIM_Y",
    "COMPUTE_PRESCALED_DIM_Z",
    // SPI_SHADER_GS_OUT_CONFIG_PS seen from the GS block (it has that register's type), an alias
    // like gfx11's SPI_SHADER_REQ_CTRL_ESGS and SPI_SHADER_PGM_LO_ES_GS: loading it would
    // overwrite the register with a shadow slot nothing writes.
    "SPI_SHADER_GS_OUT_CONFIG_PS_GS",
];

/// gfx12 user-config registers gfx11.5 does not have that hold queue state: the ones Mesa's gfx12
/// queue preamble programs (`gfx12_init_graphics_preamble_state`, and `ac_emit_cp_gfx11_ge_rings`
/// with the attribute ring). Left out as their gfx11 counterparts are: GE_GS_ORDERED_ID_BASE (the
/// streamout ordered-ID base the GE advances itself, like the GDS_STRMOUT registers) and
/// SPI_SQG_EVENT_CTL (SPI_CONFIG_CNTL's trace-event bits).
const GFX12_UCONFIG_STATE: &[&str] = &[
    "GE_GS_THROTTLE",
    "SPI_GRP_LAUNCH_GUARANTEE_ENABLE",
    "SPI_GRP_LAUNCH_GUARANTEE_CTRL",
];

/// Queue-owned on GFX12. A legacy LOAD from a zeroed or stale image must never
/// replace the live attribute, position or primitive storage. The two four-word
/// groups are programmed together after the idle wait in the queue preamble.
const GFX12_QUEUE_RINGS: &[&str] = &[
    "SPI_GS_THROTTLE_CNTL1", "SPI_GS_THROTTLE_CNTL2",
    "SPI_ATTRIBUTE_RING_BASE", "SPI_ATTRIBUTE_RING_SIZE",
    "GE_POS_RING_BASE", "GE_POS_RING_SIZE", "GE_PRIM_RING_BASE", "GE_PRIM_RING_SIZE",
];

/// User-config registers Mesa's tables leave out that hold the guest's state: radv never writes
/// GE_USER_VGPR1..3, but the console's register defaults do, and GE_USER_VGPR_EN, which Mesa
/// restores, makes the geometry engine load them into vertex VGPRs. A title's values hold across
/// submissions on the console, so they are restored too.
const GUEST_UCONFIG_STATE: &[&str] = &["GE_USER_VGPR1", "GE_USER_VGPR2", "GE_USER_VGPR3"];

/// `size` bytes of registers from byte address `offset` (Mesa's `struct ac_reg_range`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Range {
    offset: u64,
    size: u64,
}

impl Range {
    fn addresses(self) -> impl Iterator<Item = u64> {
        (self.offset..self.offset + self.size).step_by(4)
    }
}

/// `text` without its C comments.
fn uncommented(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("/*") {
            rest = after.find("*/").map_or("", |end| &after[end + 2..]);
        } else if let Some(after) = rest.strip_prefix("//") {
            rest = after.find('\n').map_or("", |end| &after[end..]);
        } else {
            let next = rest.chars().next().expect("not empty");
            out.push(next);
            rest = &rest[next.len_utf8()..];
        }
    }
    out
}

/// `R_xxxxxx_NAME` identifiers, Mesa's register macros, with the byte address their name carries.
fn register_macros(text: &str) -> HashMap<String, Macro> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter_map(|word| {
            let hex = word.strip_prefix("R_")?.get(..6)?;
            (word.as_bytes().get(8) == Some(&b'_') && hex.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| (word.to_string(), Macro::Object(format!("0x{hex}"))))
        })
        .collect()
}

/// The entries of table `name` in `ac_shadowed_regs.c`.
fn mesa_table(name: &str) -> Result<Vec<Range>, String> {
    let start = format!("static const struct ac_reg_range {name}[]");
    let at = AC_SHADOWED_REGS_C.find(&start).ok_or_else(|| format!("no table {name} in ac_shadowed_regs.c"))?;
    let rest = &AC_SHADOWED_REGS_C[at + start.len()..];
    let open = rest.find('{').ok_or_else(|| format!("{name}: no body"))?;
    let close = rest.find("};").ok_or_else(|| format!("{name}: no end"))?;
    let body = uncommented(&rest[open + 1..close]);
    let macros = register_macros(&body);
    let evaluator = Evaluator { macros: &macros };
    let mut ranges = Vec::new();
    for entry in body.split('{').skip(1) {
        let entry = entry.split('}').next().unwrap_or_default();
        let (first, size) = entry.split_once(',').ok_or_else(|| format!("{name}: entry `{entry}` is not a pair"))?;
        let value = |text: &str| evaluator.eval(text.trim().trim_end_matches(','), &[]);
        match (value(first), value(size)) {
            (Some(offset), Some(size)) if size > 0 && offset % 4 == 0 && size % 4 == 0 => ranges.push(Range { offset, size }),
            _ => return Err(format!("{name}: entry `{}` does not evaluate", entry.trim())),
        }
    }
    if ranges.is_empty() {
        return Err(format!("{name} has no entries"));
    }
    Ok(ranges)
}

/// The registers of a regdb database: byte address and name.
fn registers(database: &str) -> Result<Vec<(u64, String)>, String> {
    let database: Value = serde_json::from_str(database).map_err(|error| error.to_string())?;
    Ok(database
        .get("register_mappings")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
        .iter()
        .filter_map(|entry| {
            let name = entry.get("name")?.as_str()?;
            let at = entry.get("map")?.get("at")?.as_u64()?;
            Some((at, name.to_string()))
        })
        .collect())
}

/// The gfx11 tables, each entry inside its type's space and naming only registers `gfx115.json`
/// has, with [`GUEST_UCONFIG_STATE`] added to the user-config one.
fn gfx11_tables(gfx115: &[(u64, String)]) -> Result<[Vec<Range>; 4], String> {
    let known: HashSet<u64> = gfx115.iter().map(|&(at, _)| at).collect();
    let mut tables: [Vec<Range>; 4] = Default::default();
    for (table, &(_, name, low, high)) in tables.iter_mut().zip(TYPES.iter()) {
        *table = mesa_table(name)?;
        for range in table.iter() {
            if range.offset < low || range.offset + range.size > high {
                return Err(format!("{name}: 0x{:x}+{} is outside its register space", range.offset, range.size));
            }
            if let Some(hole) = range.addresses().find(|at| !known.contains(at)) {
                return Err(format!("{name}: 0x{hole:x} is no gfx11.5 register"));
            }
        }
    }
    let mut uconfig: Vec<u64> = tables[UCONFIG].iter().flat_map(|range| range.addresses()).collect();
    for name in GUEST_UCONFIG_STATE {
        let &(at, _) = gfx115.iter().find(|(_, known)| known == name).ok_or_else(|| format!("{name} is no gfx11.5 register"))?;
        uconfig.push(at);
    }
    tables[UCONFIG] = runs(uconfig);
    Ok(tables)
}

/// `addresses` as maximal runs of consecutive registers.
fn runs(mut addresses: Vec<u64>) -> Vec<Range> {
    addresses.sort_unstable();
    addresses.dedup();
    let mut out: Vec<Range> = Vec::new();
    for at in addresses {
        match out.last_mut() {
            Some(last) if last.offset + last.size == at => last.size += 4,
            _ => out.push(Range { offset: at, size: 4 }),
        }
    }
    out
}

/// The gfx12 ranges, by the rules of the module documentation.
fn gfx12_tables(gfx11: &[Vec<Range>; 4], gfx115: &[(u64, String)], gfx12: &[(u64, String)]) -> Result<[Vec<Range>; 4], String> {
    let names12: HashSet<&str> = gfx12.iter().map(|(_, name)| name.as_str()).collect();
    if let Some(missing) = GFX12_NOT_STATE.iter().chain(GFX12_UCONFIG_STATE).chain(GFX12_QUEUE_RINGS).find(|name| !names12.contains(**name)) {
        return Err(format!("{missing} is no gfx12 register"));
    }
    let restored: HashSet<u64> = gfx11.iter().flatten().flat_map(|range| range.addresses()).collect();
    let restored_names: HashSet<&str> =
        gfx115.iter().filter(|(at, _)| restored.contains(at)).map(|(_, name)| name.as_str()).collect();
    let state_banks = |at: u64| TYPES.iter().skip(1).any(|&(_, _, low, high)| (low..high).contains(&at));
    let left_out: HashSet<&str> = gfx115
        .iter()
        .filter(|(at, _)| state_banks(*at) && !restored.contains(at))
        .map(|(_, name)| name.as_str())
        .chain(GFX12_NOT_STATE.iter().copied())
        .collect();
    let mut tables: [Vec<Range>; 4] = Default::default();
    for (index, (table, &(_, _, low, high))) in tables.iter_mut().zip(TYPES.iter()).enumerate() {
        let chosen = gfx12
            .iter()
            .filter(|(at, name)| {
                (low..high).contains(at)
                    && if index == UCONFIG {
                        !GFX12_QUEUE_RINGS.contains(&name.as_str())
                            && (restored_names.contains(name.as_str()) || GFX12_UCONFIG_STATE.contains(&name.as_str()))
                    } else {
                        !left_out.contains(name.as_str())
                    }
            })
            .map(|&(at, _)| at)
            .collect();
        *table = runs(chosen);
    }
    Ok(tables)
}

fn tables(generation: &str) -> Result<[Vec<Range>; 4], String> {
    let load = |chip: &str| {
        let (_, source) = crate::SOURCES.iter().find(|(name, _)| *name == chip)
            .ok_or_else(|| format!("no register database for {chip}"))?;
        registers(source)
    };
    let gfx115 = load("gfx115")?;
    let gfx11 = gfx11_tables(&gfx115)?;
    match generation {
        "gfx115" => Ok(gfx11),
        "gfx12" => gfx12_tables(&gfx11, &gfx115, &load("gfx12")?),
        other => Err(format!("no shadowed register ranges for `{other}` (have gfx115, gfx12)")),
    }
}

/// Byte addresses the runtime's four shadow LOADs restore.
pub(crate) fn addresses(generation: &str) -> Result<HashSet<u64>, String> {
    Ok(tables(generation)?.into_iter().flatten().flat_map(Range::addresses).collect())
}

/// `shadowed_<generation>`: `UCONFIG`, `CONTEXT`, `SH` and `CS_SH` as slices of the caller's
/// `RegisterRange` (`RegisterRange::new(offset, size)`, Mesa's byte address and byte size).
pub fn generate(generation: &str, path: &str) -> Result<String, String> {
    let tables = tables(generation)?;
    let source = if generation == "gfx115" {
        "Mesa's `ac_get_reg_ranges` tables for GFX11 and GFX11.5 (`ac_shadowed_regs.c`), and the guest state Mesa leaves out (`pm4-proc/src/shadow.rs`)"
    } else {
        "derived from `gfx12.json` (`pm4-proc/src/shadow.rs`)"
    };
    let mut out = String::new();
    let _ = writeln!(out, "/// The registers the CP register shadow restores on {generation}: {source}.");
    let _ = writeln!(out, "pub mod shadowed_{generation} {{");
    for (table, &(name, _, _, _)) in tables.iter().zip(TYPES.iter()) {
        let _ = write!(out, "pub const {name}: &[{path}::RegisterRange] = &[");
        for range in table {
            let _ = write!(out, "{path}::RegisterRange::new({:#x}, {}),", range.offset, range.size);
        }
        out.push_str("];\n");
    }
    out.push_str("}\n");
    Ok(out)
}
