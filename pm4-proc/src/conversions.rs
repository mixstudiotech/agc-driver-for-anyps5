//! The guest register classes of decisions D51: for every gfx10 register of the context, SH and
//! user-config banks, how it reaches each host generation (gfx11.5, gfx12).
//!
//! The comparison of Mesa's register databases decides most registers: a register the host has
//! under the same name, in the same bank, with the guest's fields at the same bits and the same
//! enum values passes (PASS, or MOVE when its offset differs), and one whose fields only moved
//! gets a field program (FIELD). The list in `agc/register_classes.json` decides the rest and
//! overrides the comparison (first matching rule wins): which conversion of the runtime (a hook)
//! a register takes, and which registers are dropped, unsupported or still pending. A rule that
//! matches nothing fails the build, as a register no rule decides and the comparison cannot is
//! PENDING (reported by the runtime when written, and listed by the generated tables).
//!
//! Each table entry is one `u32`: class [3:0], host bank [5:4], host dword [18:6], rule kind
//! [19] (0 hook, 1 field program) and rule [31:20] (its index plus one, 0 for none).

use regex_lite::Regex;
use serde_json::{Map, Value};
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;

pub(crate) mod host_map;

const LIST: &str = include_str!("../agc/register_classes.json");

/// The banks as the tables index them: name in the list, first byte, dwords.
const BANKS: [(&str, u64, u64); 3] = [("cx", 0x2_8000, 0x400), ("sh", 0xb000, 0x400), ("uc", 0x3_0000, 0x2000)];
/// The `Bank` variants of the banks above.
const BANK_VARIANTS: [&str; 3] = ["Context", "Shader", "UserConfig"];
/// Host generations: the register database of each.
const HOSTS: [&str; 2] = ["gfx115", "gfx12"];
/// The classes, in the order of their numbers.
const CLASSES: [&str; 10] = ["PASS", "MOVE", "FIELD", "SPLIT", "MERGE", "ADDR", "OBJECT", "DROP", "GUEST", "PENDING"];
const PASS: usize = 0;
const MOVE: usize = 1;
const FIELD: usize = 2;
const SPLIT: usize = 3;
const ADDR: usize = 5;
const OBJECT: usize = 6;
const DROP: usize = 7;
const GUEST: usize = 8;
const PENDING: usize = 9;
/// Classes that need a hook.
const HOOKED: [&str; 4] = ["SPLIT", "MERGE", "ADDR", "GUEST"];
const RULE_KEYS: [&str; 12] = ["match", "bank", "first", "last", "hosts", "class", "hook", "to", "drop", "same", "strict", "note"];
const NAME_KEYS: [&str; 4] = ["bank", "at", "name", "count"];

fn bank_of(at: u64) -> Option<usize> {
    BANKS.iter().position(|&(_, base, dwords)| (base..base + dwords * 4).contains(&at))
}

fn bank_named(name: &str) -> Result<usize, String> {
    BANKS.iter().position(|&(bank, _, _)| bank == name).ok_or_else(|| format!("unknown register bank `{name}`"))
}

fn number(value: Option<&Value>, default: u64) -> Result<u64, String> {
    match value {
        None => Ok(default),
        Some(Value::Number(number)) => number.as_u64().ok_or_else(|| format!("{number} is not an offset")),
        Some(Value::String(text)) => {
            let parsed = match text.strip_prefix("0x") {
                Some(hex) => u64::from_str_radix(hex, 16),
                None => text.parse(),
            };
            parsed.map_err(|_| format!("`{text}` is not a number"))
        }
        Some(other) => Err(format!("{other} is not a number")),
    }
}

fn mask(low: u64, high: u64) -> u32 {
    (((1u64 << (high - low + 1)) - 1) << low) as u32
}

/// A register field: its bits and its enum.
struct Field<'a> {
    low: u64,
    high: u64,
    values: Option<&'a str>,
}

/// One register database.
struct Chip<'a> {
    types: &'a Map<String, Value>,
    enums: &'a Map<String, Value>,
    /// Each register's first mapping: byte address and type.
    registers: HashMap<&'a str, (u64, Option<&'a str>)>,
    /// The registers in database order.
    order: Vec<&'a str>,
}

impl<'a> Chip<'a> {
    fn new(database: &'a Value, empty: &'a Map<String, Value>) -> Self {
        let mut registers = HashMap::new();
        let mut order = Vec::new();
        for mapping in database.get("register_mappings").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
            let (Some(name), Some(at)) = (
                mapping.get("name").and_then(Value::as_str),
                mapping.get("map").and_then(|map| map.get("at")).and_then(Value::as_u64),
            ) else {
                continue;
            };
            if registers.contains_key(name) {
                continue;
            }
            registers.insert(name, (at, mapping.get("type_ref").and_then(Value::as_str)));
            order.push(name);
        }
        Self {
            types: database.get("register_types").and_then(Value::as_object).unwrap_or(empty),
            enums: database.get("enums").and_then(Value::as_object).unwrap_or(empty),
            registers,
            order,
        }
    }

    /// The fields of register type `ty`, each name once, by name.
    fn fields(&self, ty: Option<&str>) -> Option<BTreeMap<&'a str, Field<'a>>> {
        let ty = self.types.get(ty?)?;
        let mut out = BTreeMap::new();
        for field in ty.get("fields").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
            let bits = field.get("bits").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
            let (Some(name), Some(low), Some(high)) = (
                field.get("name").and_then(Value::as_str),
                bits.first().and_then(Value::as_u64),
                bits.get(1).and_then(Value::as_u64),
            ) else {
                continue;
            };
            if high >= low && high < 32 && !out.contains_key(name) {
                out.insert(name, Field { low, high, values: field.get("enum_ref").and_then(Value::as_str) });
            }
        }
        Some(out)
    }

    fn values(&self, name: Option<&str>) -> Option<HashMap<&'a str, u64>> {
        let entries = self.enums.get(name?)?.get("entries")?.as_array()?;
        Some(
            entries
                .iter()
                .filter_map(|entry| Some((entry.get("name")?.as_str()?, entry.get("value")?.as_u64()?)))
                .collect(),
        )
    }

    /// The bank and dword of host register `name`.
    fn place(&self, name: &str) -> Option<(usize, u64, Option<&'a str>)> {
        let &(at, ty) = self.registers.get(name)?;
        let bank = bank_of(at)?;
        Some((bank, (at - BANKS[bank].1) / 4, ty))
    }
}

/// How the guest fields of a register lie in a host register.
struct Layout {
    reasons: Vec<String>,
    keep: u32,
    moves: Vec<(u8, u8, u8)>,
    dropped: u32,
    added: u32,
}

fn layout(guest: &Chip, guest_type: Option<&str>, host: &Chip, host_type: Option<&str>, drop: &[String], same: &[String]) -> Option<Layout> {
    let guest_fields = guest.fields(guest_type)?;
    let host_fields = host.fields(host_type)?;
    let mut fields: Vec<(&str, &Field)> = guest_fields.iter().map(|(name, field)| (*name, field)).collect();
    fields.sort_by_key(|(_, field)| field.low);
    let mut out = Layout { reasons: Vec::new(), keep: 0, moves: Vec::new(), dropped: 0, added: 0 };
    for (name, field) in fields {
        if drop.iter().any(|dropped| dropped == name) {
            out.dropped |= mask(field.low, field.high);
            continue;
        }
        let Some(host_field) = host_fields.get(name) else {
            out.reasons.push(format!("field {name} is gone"));
            continue;
        };
        if host_field.high - host_field.low < field.high - field.low {
            out.reasons.push(format!("field {name} is narrower"));
            continue;
        }
        if !same.iter().any(|kept| kept == name) {
            if let (Some(guest_values), Some(host_values)) = (guest.values(field.values), host.values(host_field.values)) {
                let mut entries: Vec<(&&str, &u64)> = guest_values.iter().collect();
                entries.sort();
                if let Some((entry, _)) = entries.into_iter().find(|(entry, value)| host_values.get(**entry) != Some(*value)) {
                    out.reasons.push(format!("enum {} of field {name} differs at {entry}", field.values.unwrap_or("")));
                }
            }
        }
        if host_field.low == field.low {
            out.keep |= mask(field.low, field.high);
        } else {
            out.moves.push((field.low as u8, host_field.low as u8, (field.high - field.low + 1) as u8));
        }
    }
    for (name, field) in &host_fields {
        if !guest_fields.contains_key(name) {
            out.added |= mask(field.low, field.high);
        }
    }
    Some(out)
}

/// What comparing the two registers says.
enum Comparison {
    Same,
    Moved(u32, Vec<(u8, u8, u8)>),
    Differs(String),
}

fn compare(guest: &Chip, guest_type: Option<&str>, host: &Chip, host_type: Option<&str>) -> Comparison {
    let Some(found) = layout(guest, guest_type, host, host_type, &[], &[]) else {
        return Comparison::Same;
    };
    if !found.reasons.is_empty() {
        Comparison::Differs(found.reasons.join("; "))
    } else if !found.moves.is_empty() {
        Comparison::Moved(found.keep, found.moves)
    } else {
        Comparison::Same
    }
}

/// One rule of the list.
struct Rule {
    label: String,
    pattern: Regex,
    bank: Option<usize>,
    first: u64,
    last: u64,
    hosts: Vec<String>,
    class: usize,
    hook: Option<String>,
    to: Option<String>,
    drop: Vec<String>,
    same: Vec<String>,
    strict: bool,
    declared: bool,
    note: Option<String>,
    used: Cell<bool>,
}

fn strings(value: Option<&Value>, what: &str) -> Result<Vec<String>, String> {
    let Some(value) = value else { return Ok(Vec::new()) };
    value
        .as_array()
        .ok_or_else(|| format!("{what} is not a list"))?
        .iter()
        .map(|item| item.as_str().map(str::to_string).ok_or_else(|| format!("{what} holds a non-string")))
        .collect()
}

impl Rule {
    fn parse(raw: &Value) -> Result<Self, String> {
        let object = raw.as_object().ok_or("a rule is not an object")?;
        let label = raw.to_string();
        if let Some(key) = object.keys().find(|key| !RULE_KEYS.contains(&key.as_str())) {
            return Err(format!("rule {label}: unknown key `{key}`"));
        }
        let text = |key: &str| object.get(key).and_then(Value::as_str).map(str::to_string);
        let pattern = text("match").unwrap_or_else(|| ".*".into());
        let bank = text("bank").map(|bank| bank_named(&bank)).transpose().map_err(|e| format!("rule {label}: {e}"))?;
        if (object.contains_key("first") || object.contains_key("last")) && bank.is_none() {
            return Err(format!("rule {label}: an offset range needs a bank"));
        }
        if !object.contains_key("match") && bank.is_none() {
            return Err(format!("rule {label}: needs a name pattern or a bank"));
        }
        let class_name = text("class").ok_or_else(|| format!("rule {label}: no class"))?;
        let class = CLASSES.iter().position(|&class| class == class_name).ok_or_else(|| format!("rule {label}: bad class {class_name}"))?;
        let hook = text("hook");
        if let Some(hook) = &hook {
            let valid = hook.starts_with(|c: char| c.is_ascii_lowercase())
                && hook.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
            if !valid {
                return Err(format!("rule {label}: bad hook name `{hook}`"));
            }
        }
        let hooked = HOOKED.contains(&class_name.as_str());
        if hooked && hook.is_none() {
            return Err(format!("rule {label}: {class_name} needs a hook"));
        }
        if hook.is_some() && !hooked && class != FIELD {
            return Err(format!("rule {label}: only SPLIT, MERGE, ADDR, GUEST and FIELD take a hook"));
        }
        let hosts = match object.get("hosts") {
            Some(_) => strings(object.get("hosts"), "hosts")?,
            None => HOSTS.iter().map(|host| host.to_string()).collect(),
        };
        if let Some(host) = hosts.iter().find(|host| !HOSTS.contains(&host.as_str())) {
            return Err(format!("rule {label}: unknown host {host}"));
        }
        let declared = ["drop", "same", "strict"].iter().any(|key| object.contains_key(*key));
        if declared && (class != FIELD || hook.is_some()) {
            return Err(format!("rule {label}: drop, same and strict describe a FIELD program, which has no hook"));
        }
        let to = text("to");
        if to.is_some() && matches!(class, DROP | PENDING) {
            return Err(format!("rule {label}: {class_name} has no host register"));
        }
        Ok(Self {
            pattern: Regex::new(&format!("^(?:{pattern})$")).map_err(|error| format!("rule {label}: {error}"))?,
            bank,
            first: number(object.get("first"), 0).map_err(|e| format!("rule {label}: {e}"))?,
            last: number(object.get("last"), 0xffff).map_err(|e| format!("rule {label}: {e}"))?,
            hosts,
            class,
            hook,
            to,
            drop: strings(object.get("drop"), "drop")?,
            same: strings(object.get("same"), "same")?,
            strict: object.get("strict").and_then(Value::as_bool).unwrap_or(false),
            declared,
            note: text("note"),
            used: Cell::new(false),
            label,
        })
    }
}

/// The list: names of PS5-only registers, the banks whose registers the comparison may decide
/// only by name, and the rules.
struct List {
    names: BTreeMap<(usize, u64), String>,
    auto: [Option<Regex>; 3],
    rules: Vec<Rule>,
}

impl List {
    fn parse() -> Result<Self, String> {
        let list: Value = serde_json::from_str(LIST).map_err(|error| format!("agc/register_classes.json: {error}"))?;
        let mut names = BTreeMap::new();
        for raw in list.get("names").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]) {
            let object = raw.as_object().ok_or("a name is not an object")?;
            if let Some(key) = object.keys().find(|key| !NAME_KEYS.contains(&key.as_str())) {
                return Err(format!("name {raw}: unknown key `{key}`"));
            }
            let bank = bank_named(object.get("bank").and_then(Value::as_str).unwrap_or(""))?;
            let first = number(object.get("at"), u64::MAX)?;
            let name = object.get("name").and_then(Value::as_str).ok_or_else(|| format!("name {raw}: no name"))?;
            let count = number(object.get("count"), 1)?;
            for index in 0..count {
                let name = if object.contains_key("count") { name.replace("%d", &index.to_string()) } else { name.to_string() };
                if names.insert((bank, first + index), name).is_some() {
                    return Err(format!("register {}:{:#x} is named twice", BANKS[bank].0, first + index));
                }
            }
        }
        let mut auto: [Option<Regex>; 3] = [None, None, None];
        for (bank, pattern) in list.get("auto").and_then(Value::as_object).into_iter().flatten() {
            let pattern = pattern.as_str().ok_or("auto patterns are strings")?;
            auto[bank_named(bank)?] = Some(Regex::new(&format!("^(?:{pattern})$")).map_err(|error| error.to_string())?);
        }
        let rules = list
            .get("rules")
            .and_then(Value::as_array)
            .ok_or("no rules")?
            .iter()
            .map(Rule::parse)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { names, auto, rules })
    }

    fn find<'a>(&'a self, name: &'a str, host: &str, bank: usize, offset: u64) -> Option<(&'a Rule, regex_lite::Captures<'a>)> {
        self.rules.iter().find_map(|rule| {
            if !rule.hosts.iter().any(|h| h == host) {
                return None;
            }
            if rule.bank.is_some_and(|b| b != bank || !(rule.first..=rule.last).contains(&offset)) {
                return None;
            }
            let found = rule.pattern.captures(name)?;
            rule.used.set(true);
            Some((rule, found))
        })
    }
}

/// A field program: the bits that stay, and the fields that move (from, to, width).
type Program = (u32, Vec<(u8, u8, u8)>);

/// How one guest register reaches one host.
#[derive(Clone)]
struct Entry {
    class: usize,
    bank: usize,
    dword: u64,
    /// A hook (by name) or a field program.
    hook: Option<String>,
    program: Option<Program>,
}

/// Every guest register's entry by bank and offset, and the notes of the PENDING ones.
type Classes = (BTreeMap<(usize, u64), Entry>, BTreeMap<(usize, u64), String>);
type GuestRegisters<'a> = BTreeMap<(usize, u64), (String, Option<&'a str>)>;

/// The classes of every guest register on `host`.
fn classify(
    guest: &Chip,
    registers: &GuestRegisters<'_>,
    host_name: &str,
    host: &Chip,
    list: &List,
) -> Result<Classes, String> {
    let mut table = BTreeMap::new();
    let mut notes = BTreeMap::new();
    for (&(bank, offset), (name, guest_type)) in registers {
        let key = (bank, offset);
        let mut entry = None;
        let gated = list.auto[bank].as_ref().is_some_and(|pattern| !pattern.is_match(name));
        match host.place(name) {
            _ if gated => {
                notes.insert(key, "a user-config register outside the state registers".to_string());
            }
            None => {
                notes.insert(key, "not defined on the host".to_string());
            }
            Some((host_bank, _, _)) if host_bank != bank => {
                notes.insert(key, "in another bank on the host".to_string());
            }
            Some((_, host_offset, host_type)) => match compare(guest, *guest_type, host, host_type) {
                Comparison::Same => {
                    let class = if host_offset == offset { PASS } else { MOVE };
                    entry = Some(Entry { class, bank, dword: host_offset, hook: None, program: None });
                }
                Comparison::Moved(keep, moves) => {
                    entry = Some(Entry { class: FIELD, bank, dword: host_offset, hook: None, program: Some((keep, moves)) });
                }
                Comparison::Differs(reasons) => {
                    notes.insert(key, reasons);
                }
            },
        }
        if let Some((rule, found)) = list.find(name, host_name, bank, offset) {
            let label = format!("rule {} for {name} on {host_name}", rule.label);
            let target = match &rule.to {
                Some(to) => {
                    let mut target = String::new();
                    found.expand(to, &mut target);
                    Some(host.place(&target).ok_or_else(|| format!("{label}: the host has no register {target}"))?)
                }
                None => host.place(name),
            };
            let mut class = rule.class;
            let mut decided = Entry { class, bank, dword: offset, hook: rule.hook.clone(), program: None };
            if let Some((host_bank, host_offset, _)) = target {
                decided.bank = host_bank;
                decided.dword = host_offset;
            }
            if matches!(class, DROP | PENDING) {
                decided = Entry { class, bank, dword: offset, hook: None, program: None };
            } else if target.is_none() && class != GUEST {
                return Err(format!("{label}: the host has no register for {}", CLASSES[class]));
            }
            if class == FIELD && rule.hook.is_none() {
                if rule.declared {
                    let host_type = target.and_then(|(_, _, ty)| ty);
                    let found = layout(guest, *guest_type, host, host_type, &rule.drop, &rule.same)
                        .ok_or_else(|| format!("{label}: a FIELD program needs the fields of both registers"))?;
                    for named in rule.drop.iter().chain(&rule.same) {
                        if guest.fields(*guest_type).is_some_and(|fields| !fields.contains_key(named.as_str())) {
                            return Err(format!("{label}: the guest register has no field {named}"));
                        }
                    }
                    if !found.reasons.is_empty() {
                        return Err(format!("{label}: {}", found.reasons.join("; ")));
                    }
                    let mut keep = found.keep;
                    if found.moves.is_empty() && !rule.strict {
                        keep |= !found.dropped & !found.added;
                    }
                    let mut taken = keep;
                    for &(_, to, width) in &found.moves {
                        let bits = mask(u64::from(to), u64::from(to + width - 1));
                        if taken & bits != 0 {
                            return Err(format!("{label}: two guest fields land on the same host bits"));
                        }
                        taken |= bits;
                    }
                    if keep == u32::MAX && found.moves.is_empty() {
                        class = PASS;
                    } else {
                        decided.program = Some((keep, found.moves));
                    }
                } else {
                    match &entry {
                        Some(Entry { program: Some(program), .. }) if rule.to.is_none() => decided.program = Some(program.clone()),
                        _ => return Err(format!("{label}: FIELD needs a hook, a declared program or fields that only moved")),
                    }
                }
            }
            if matches!(class, PASS | MOVE) {
                class = if decided.bank == bank && decided.dword == offset { PASS } else { MOVE };
            }
            decided.class = class;
            if let (PENDING, Some(note)) = (class, &rule.note) {
                notes.insert(key, note.clone());
            }
            entry = Some(decided);
        }
        let entry = entry.unwrap_or(Entry { class: PENDING, bank, dword: offset, hook: None, program: None });
        if entry.class == PENDING {
            notes.entry(key).or_insert_with(|| "undecided".into());
        } else {
            notes.remove(&key);
        }
        table.insert(key, entry);
    }
    Ok((table, notes))
}

/// `snake_case` as `CamelCase`.
fn camel(name: &str) -> String {
    name.split('_')
        .map(|part| {
            let mut chars = part.chars();
            chars.next().map(|first| first.to_ascii_uppercase().to_string() + chars.as_str()).unwrap_or_default()
        })
        .collect()
}

fn words(out: &mut String, words: impl Iterator<Item = String>) {
    for (index, word) in words.enumerate() {
        out.push_str(&word);
        out.push(',');
        if index % 16 == 15 {
            out.push('\n');
        }
    }
}

fn databases() -> Result<HashMap<&'static str, Value>, String> {
    crate::SOURCES
        .iter()
        .filter(|(name, _)| *name == "gfx10" || HOSTS.contains(name))
        .map(|&(name, text)| serde_json::from_str(text).map(|database| (name, database)).map_err(|error| format!("{name}: {error}")))
        .collect()
}

fn guest_registers<'a>(guest: &Chip<'a>, list: &List) -> Result<GuestRegisters<'a>, String> {
    let mut registers = BTreeMap::new();
    for &name in &guest.order {
        let (at, ty) = guest.registers[name];
        if let Some(bank) = bank_of(at) {
            registers.entry((bank, (at - BANKS[bank].1) / 4)).or_insert_with(|| (name.to_string(), ty));
        }
    }
    let taken: HashSet<String> = registers.values().map(|(name, _)| name.clone()).collect();
    for (&key, name) in &list.names {
        if registers.contains_key(&key) {
            return Err(format!("register {}:{:#x} is named by Mesa; the list need not name it", BANKS[key.0].0, key.1));
        }
        if key.1 >= BANKS[key.0].2 || taken.contains(name) {
            return Err(format!("name {name} is outside its bank or used twice"));
        }
        registers.insert(key, (name.clone(), None));
    }
    Ok(registers)
}

fn program_index(programs: &mut Vec<Program>, program: &Program) -> usize {
    match programs.iter().position(|other| other == program) {
        Some(index) => index,
        None => {
            programs.push(program.clone());
            programs.len() - 1
        }
    }
}

/// The generated code: the tables of both hosts with the types at `path`.
pub fn conversions(path: &str) -> Result<String, String> {
    let list = List::parse()?;
    let empty = Map::new();
    let databases = databases()?;
    let guest = Chip::new(&databases["gfx10"], &empty);
    let registers = guest_registers(&guest, &list)?;
    let mut hooks: Vec<String> = Vec::new();
    for rule in &list.rules {
        if let Some(hook) = &rule.hook {
            if !hooks.contains(hook) {
                hooks.push(hook.clone());
            }
        }
    }
    let mut programs: Vec<Program> = Vec::new();
    let mut out = String::new();
    let mut tables = Vec::new();
    for host_name in HOSTS {
        let host = Chip::new(&databases[host_name], &empty);
        let (table, notes) = classify(&guest, &registers, host_name, &host, &list)?;
        tables.push((host_name, table, notes));
    }
    let unused: Vec<&str> = list.rules.iter().filter(|rule| !rule.used.get()).map(|rule| rule.label.as_str()).collect();
    if !unused.is_empty() {
        return Err(format!("rules that match nothing: {}", unused.join(", ")));
    }
    // Hooks and field programs.
    let _ = writeln!(out, "/// The conversions of the class list (`pm4-proc/agc/register_classes.json`) the runtime implements.");
    out.push_str("#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]\npub enum Hook {\n");
    for hook in &hooks {
        let _ = writeln!(out, "{},", camel(hook));
    }
    out.push_str("}\nimpl Hook {\n");
    let _ = writeln!(out, "pub const ALL: [Hook; {}] = [{}];", hooks.len(), hooks.iter().map(|h| format!("Hook::{}", camel(h))).collect::<Vec<_>>().join(", "));
    out.push_str("pub const fn name(self) -> &'static str { match self {\n");
    for hook in &hooks {
        let _ = writeln!(out, "Hook::{} => {hook:?},", camel(hook));
    }
    out.push_str("} }\n}\n");
    let mut encoded = Vec::new();
    for (host_name, table, notes) in &tables {
        let mut banks = vec![vec![0u32; BANKS[0].2 as usize], vec![0u32; BANKS[1].2 as usize], vec![0u32; BANKS[2].2 as usize]];
        // Offsets no guest register has: PENDING, at their own place.
        for (bank, entries) in banks.iter_mut().enumerate() {
            for (offset, word) in entries.iter_mut().enumerate() {
                *word = PENDING as u32 | (bank as u32) << 4 | (offset as u32) << 6;
            }
        }
        let mut counts = [[0u32; 10]; 3];
        for (&(bank, offset), entry) in table {
            let rule = match (&entry.hook, &entry.program) {
                (Some(hook), _) => (hooks.iter().position(|h| h == hook).unwrap() as u32 + 1) << 20,
                (None, Some(program)) => 1 << 19 | (program_index(&mut programs, program) as u32 + 1) << 20,
                (None, None) => 0,
            };
            if entry.dword >= BANKS[entry.bank].2 {
                return Err(format!("{host_name}: host register {}:{:#x} is outside its bank", BANKS[entry.bank].0, entry.dword));
            }
            banks[bank][offset as usize] = entry.class as u32 | (entry.bank as u32) << 4 | (entry.dword as u32) << 6 | rule;
            counts[bank][entry.class] += 1;
        }
        encoded.push((host_name, banks, counts, notes));
    }
    if programs.len() >= 0xfff || hooks.len() >= 0xfff {
        return Err("too many hooks or field programs for the table entries".into());
    }
    out.push_str("/// The field programs of FIELD registers without a hook.\n");
    let _ = writeln!(out, "pub static PROGRAMS: [{path}::FieldProgram; {}] = [", programs.len());
    for (keep, moves) in &programs {
        let moves: Vec<String> = moves
            .iter()
            .map(|&(from, to, width)| format!("{path}::FieldMove {{ from: {from}, to: {to}, width: {width} }}"))
            .collect();
        let _ = writeln!(out, "{path}::FieldProgram {{ keep: {keep:#x}, moves: &[{}] }},", moves.join(", "));
    }
    out.push_str("];\n");
    out.push_str("/// The guest registers by bank and dword, for reports.\n");
    let _ = writeln!(out, "pub static NAMES: [({path}::Bank, u16, &str); {}] = [", registers.len());
    for (&(bank, offset), (name, _)) in &registers {
        let _ = writeln!(out, "({path}::Bank::{}, {offset:#x}, {name:?}),", BANK_VARIANTS[bank]);
    }
    out.push_str("];\n");
    for (host_name, banks, counts, notes) in &encoded {
        let upper = host_name.to_ascii_uppercase();
        for (bank, entries) in banks.iter().enumerate() {
            let suffix = BANKS[bank].0.to_ascii_uppercase();
            let _ = writeln!(out, "static {upper}_{suffix}: [u32; {}] = [", entries.len());
            words(&mut out, entries.iter().map(|word| format!("{word:#x}")));
            out.push_str("];\n");
            let bitmap = |wanted: &dyn Fn(u32, usize) -> bool| -> Vec<u64> {
                let mut words = vec![0u64; entries.len() / 64];
                for (offset, &word) in entries.iter().enumerate() {
                    if wanted(word, offset) {
                        words[offset / 64] |= 1 << (offset % 64);
                    }
                }
                words
            };
            let pass = bitmap(&|word, _| word & 0xf == PASS as u32);
            let in_place = bitmap(&|word, offset| {
                let class = (word & 0xf) as usize;
                let same_place = (word >> 4 & 3) as usize == bank && (word >> 6 & 0x1fff) as usize == offset;
                (class == PASS || class == OBJECT) && same_place
            });
            let _ = writeln!(out, "static {upper}_{suffix}_PASS: [u64; {}] = [", pass.len());
            words(&mut out, pass.iter().map(|word| format!("{word:#x}")));
            out.push_str("];\n");
            let _ = writeln!(out, "static {upper}_{suffix}_IN_PLACE: [u64; {}] = [", in_place.len());
            words(&mut out, in_place.iter().map(|word| format!("{word:#x}")));
            out.push_str("];\n");
        }
        let _ = writeln!(out, "static {upper}_PENDING: [({path}::Bank, u16, &str); {}] = [", notes.len());
        for (&(bank, offset), note) in notes.iter() {
            let _ = writeln!(out, "({path}::Bank::{}, {offset:#x}, {note:?}),", BANK_VARIANTS[bank]);
        }
        out.push_str("];\n");
        let _ = writeln!(out, "/// How the guest registers reach {host_name}.");
        let _ = writeln!(out, "pub static {upper}: {path}::HostConversions = {path}::HostConversions {{ banks: [");
        for (bank, _) in BANKS.iter().enumerate() {
            let suffix = BANKS[bank].0.to_ascii_uppercase();
            let _ = writeln!(
                out,
                "{path}::BankConversions {{ entries: &{upper}_{suffix}, pass: &{upper}_{suffix}_PASS, in_place: &{upper}_{suffix}_IN_PLACE }},"
            );
        }
        let rows: Vec<String> = counts.iter().map(|row| format!("[{}]", row.iter().map(u32::to_string).collect::<Vec<_>>().join(", "))).collect();
        let _ = writeln!(out, "], counts: [{}], pending: &{upper}_PENDING }};", rows.join(", "));
    }
    Ok(out)
}
