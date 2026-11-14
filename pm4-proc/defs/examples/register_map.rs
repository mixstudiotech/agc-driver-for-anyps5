//! Exports the legacy and direct host classes for every named guest register.

use pm4_defs::conversion::{self, HostConversions, NAMES};
use pm4_defs::host_map::{self, Bank, Class, HostMap, PureHook, Rule};
use std::fs::File;
use std::io::{self, BufWriter, Write};

struct Host {
    name: &'static str,
    old: &'static HostConversions,
    map: &'static HostMap,
}

impl Host {
    const ALL: [Self; 2] = [
        Self { name: "gfx115", old: &conversion::GFX115, map: &host_map::GFX115 },
        Self { name: "gfx12", old: &conversion::GFX12, map: &host_map::GFX12 },
    ];

    fn columns(&self, out: &mut impl Write, bank: Bank, dword: u16) -> io::Result<()> {
        let old = self.old.get(bank, dword.into()).expect("legacy entry for named register");
        let entry = self.map.get(bank, dword.into()).expect("host entry for named register");
        let host = entry.host();
        let host_name = self.map.name(host).unwrap_or_default();
        let rule = match entry.rule() {
            Rule::None => String::new(),
            Rule::Program(index) => format!("program:{index}"),
            Rule::Hook(PureHook::MirrorAddress(address)) => format!("hook:MirrorAddress(or={:#x})", address.mask),
            Rule::Hook(PureHook::SurfaceMode(plane)) => format!("hook:SurfaceMode({plane:?})"),
            Rule::Hook(hook) => format!("hook:{hook:?}"),
            Rule::Accept(accepted) if accepted.mask == u32::MAX => format!("accept:{:#x}", accepted.value),
            Rule::Accept(accepted) => format!("accept:(value&{:#x})=={:#x}", accepted.mask, accepted.value),
            Rule::Default(value) => format!("default:{value:#x}"),
        };
        let flags = entry.flags();
        write!(
            out,
            "\t{}\t{}\t{:?}\t{:#05x}\t{host_name}\t{rule}\tlate_fill={},uconfig_index={},shadowed={},cp_replay={}",
            old.class().name(),
            entry.class().name(),
            host.bank,
            host.dword,
            flags.late_fill,
            flags.uconfig_index,
            flags.shadowed,
            flags.cp_replay,
        )
    }

    fn report_counts(&self) {
        let mut counts = [[0u32; Class::ALL.len()]; Bank::ALL.len()];
        for &(bank, dword, _) in &NAMES {
            let class = self.map.get(bank, dword.into()).expect("host entry for named register").class();
            counts[bank as usize][class as usize] += 1;
        }
        for bank in Bank::ALL {
            print!("{} {bank:?}", self.name);
            for class in Class::ALL {
                print!(" {}={}", class.name(), counts[bank as usize][class as usize]);
            }
            println!();
        }
    }

    fn report(&self) {
        self.report_ranges(Bank::Shader);
        self.report_ranges(Bank::UserConfig);
        for &register in self.map.unshadowed {
            let entry = self.map.get(register.bank, register.dword.into()).expect("unshadowed guest entry");
            let host = entry.host();
            let guest_name = conversion::name(register.bank, register.dword.into()).unwrap_or_default();
            let host_name = self.map.name(host).unwrap_or_default();
            let status = if entry.flags().cp_replay { "CP replay required" } else { "WARNING missing shadow coverage" };
            println!("{} {status} for {guest_name} -> {host_name} {:?} {:#05x}", self.name, host.bank, host.dword);
        }
        println!("{} PENDING registers {}", self.name, self.map.pending.len());
        for &(register, note) in self.map.pending {
            let name = conversion::name(register.bank, register.dword.into()).unwrap_or_default();
            println!("  {:?} {:#05x} {name} ({note})", register.bank, register.dword);
        }
    }

    fn report_ranges(&self, bank: Bank) {
        let mut total = 0;
        let mut failed = 0;
        let mut blocked = Vec::new();
        let mut indexed = Vec::new();
        let spans = NAMES.chunk_by(|a, b| a.0 == b.0 && a.1 + 1 == b.1);
        for span in spans.filter(|span| span[0].0 == bank) {
            for (index, &(_, first, name)) in span.iter().enumerate() {
                if let Some(run) = self.map.set_run(bank, first.into(), 1).filter(|run| run.uconfig_index != 0) {
                    indexed.push((first, name, run.uconfig_index));
                }
                for count in 1..=span.len() - index {
                    total += 1;
                    if self.map.set_run(bank, first.into(), count as u32).is_none() {
                        failed += 1;
                    }
                }
            }
            let sets = |dword: u16| self.map.set_run(bank, dword.into(), 1).is_some();
            for range in span.chunk_by(|a, b| sets(a.1) == sets(b.1)).filter(|range| !sets(range[0].1)) {
                blocked.push(range);
            }
        }
        println!("{} {bank:?} {failed}/{total} contiguous named ranges cannot use one SET", self.name);
        println!("  {} blocked spans, largest first", blocked.len());
        blocked.sort_by_key(|range| std::cmp::Reverse(range.len()));
        for range in blocked {
            let (_, first, first_name) = range[0];
            let &(_, last, last_name) = range.last().expect("nonempty blocked range");
            println!(
                "    {:#05x}..={:#05x} ({} blocked dwords) {} through {}",
                first,
                last,
                range.len(),
                first_name,
                last_name
            );
        }
        for (dword, name, index) in indexed {
            println!("  {dword:#05x} {name} only supports a singleton SET (index {index})");
        }
    }
}

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .filter(|_| args.next().is_none())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "usage: register_map <output.tsv>"))?;
    let mut out = BufWriter::new(File::create(path)?);
    write!(out, "bank\tdword\tname")?;
    for host in &Host::ALL {
        for column in ["old_class", "new_class", "host_bank", "host_dword", "host_name", "rule", "flags"] {
            write!(out, "\t{}_{column}", host.name)?;
        }
    }
    writeln!(out)?;
    for &(bank, dword, name) in &NAMES {
        write!(out, "{bank:?}\t{dword:#05x}\t{name}")?;
        for host in &Host::ALL {
            host.columns(&mut out, bank, dword)?;
        }
        writeln!(out)?;
    }
    out.flush()?;
    for host in &Host::ALL {
        host.report_counts();
    }
    for host in &Host::ALL {
        host.report();
    }
    Ok(())
}
