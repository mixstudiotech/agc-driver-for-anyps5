//! Export shells for Linux: the `.prx` files AnyPS5's loader opens with `dlopen` and resolves
//! with `dlsym(module, nid)` (`libkernel/Module/src/DynamicLoader.cpp`).
//!
//! ELF has no export forwarders, so a shell defines each NID as a six-byte stub,
//! `jmp *[rip + got]`, whose GOT entry the dynamic loader fills with the runtime's function of the
//! same name (`R_X86_64_GLOB_DAT`): the title's call reaches the runtime's function with its
//! registers and stack untouched, whatever its signature. The shell needs the runtime
//! (`DT_NEEDED`), found beside it (`DT_RUNPATH $ORIGIN`), and binds every entry when it loads
//! (`DF_BIND_NOW`), so a missing runtime function fails the `dlopen`, not a later call.
//!
//! The image is the dynamic part of a shared object and nothing else: an ELF header, four program
//! headers (the read-only and read-write loads, the dynamic section, a non-executable stack), a
//! SysV hash table, the symbols and their names, the relocations, the stubs, the dynamic section
//! and the GOT. It has no section headers; the loader does not read them.

use super::shell::Forward;
use crate::{Error, Result};

const ELF_HEADER: usize = 64;
const PROGRAM_HEADER: usize = 56;
const PROGRAM_HEADERS: usize = 4;
const SYMBOL: usize = 24;
const RELA: usize = 24;
const DYNAMIC_ENTRY: usize = 16;
const STUB: usize = 8;
const PAGE: usize = 0x1000;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_GNU_STACK: u32 = 0x6474_e551;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const DT_NULL: u64 = 0;
const DT_NEEDED: u64 = 1;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_SONAME: u64 = 14;
const DT_RUNPATH: u64 = 29;
const DT_FLAGS: u64 = 30;
const DT_FLAGS_1: u64 = 0x6fff_fffb;
const DF_BIND_NOW: u64 = 8;
const DF_1_NOW: u64 = 1;

const STB_GLOBAL: u8 = 1;
const STT_FUNC: u8 = 2;
/// Any defined section index: the loader only tells defined symbols from undefined ones.
const DEFINED: u16 = 1;
const R_X86_64_GLOB_DAT: u64 = 6;

/// The SysV ELF hash of a symbol name.
fn elf_hash(name: &[u8]) -> u32 {
    let mut hash: u32 = 0;
    for &byte in name {
        hash = (hash << 4).wrapping_add(u32::from(byte));
        let high = hash & 0xf000_0000;
        if high != 0 {
            hash ^= high >> 24;
        }
        hash &= !high;
    }
    hash
}

/// Little-endian writes into a growing image.
#[derive(Default)]
struct Image(Vec<u8>);

impl Image {
    fn u8(&mut self, value: u8) {
        self.0.push(value);
    }
    fn u16(&mut self, value: u16) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }
    fn pad_to(&mut self, offset: usize) {
        debug_assert!(self.0.len() <= offset);
        self.0.resize(offset, 0);
    }
}

fn check_name(name: &str, what: &str) -> Result<()> {
    if name.is_empty() || name.bytes().any(|byte| byte == 0) {
        return Err(Error::invalid(format!("{what} {name:?} is empty or holds a NUL")));
    }
    Ok(())
}

/// The shell `soname` that defines every `forwards[i].name` as a stub to the function
/// `forwards[i].target` (`module.function`; the function part names the runtime's export) of
/// `runtime`, the runtime's file name beside the shell.
pub fn build(soname: &str, forwards: &[Forward], runtime: &str) -> Result<Vec<u8>> {
    check_name(soname, "shell name")?;
    check_name(runtime, "runtime name")?;
    // Each runtime function gets one GOT entry and one undefined symbol, however many NIDs
    // reach it.
    let mut functions: Vec<&str> = Vec::new();
    let mut targets = Vec::with_capacity(forwards.len());
    for forward in forwards {
        check_name(forward.name, "export")?;
        let function = forward.target.rsplit_once('.').map_or(forward.target, |(_, function)| function);
        check_name(function, "runtime function")?;
        let index = match functions.iter().position(|&known| known == function) {
            Some(index) => index,
            None => {
                functions.push(function);
                functions.len() - 1
            }
        };
        targets.push(index);
    }

    // Names: the empty string, the runtime, the shell, $ORIGIN, the NIDs, the functions.
    let mut strings = vec![0u8];
    let mut intern = |text: &str| -> u32 {
        let at = strings.len() as u32;
        strings.extend_from_slice(text.as_bytes());
        strings.push(0);
        at
    };
    let needed = intern(runtime);
    let own_name = intern(soname);
    let runpath = intern("$ORIGIN");
    let export_names: Vec<u32> = forwards.iter().map(|forward| intern(forward.name)).collect();
    let function_names: Vec<u32> = functions.iter().map(|function| intern(function)).collect();

    // Symbol 0 is null; the exports follow, then the runtime's functions (undefined).
    let symbols = 1 + forwards.len() + functions.len();
    let names: Vec<&str> = std::iter::once("")
        .chain(forwards.iter().map(|forward| forward.name))
        .chain(functions.iter().copied())
        .collect();
    let buckets = symbols.max(1);

    // Read-only part, then the read-write part on the next page.
    let hash_at = ELF_HEADER + PROGRAM_HEADER * PROGRAM_HEADERS;
    let hash_bytes = 4 * (2 + buckets + symbols);
    let symtab_at = (hash_at + hash_bytes).next_multiple_of(8);
    let strtab_at = symtab_at + SYMBOL * symbols;
    let rela_at = (strtab_at + strings.len()).next_multiple_of(8);
    let text_at = (rela_at + RELA * functions.len()).next_multiple_of(16);
    let readonly_end = text_at + STUB * forwards.len();
    let dynamic_at = readonly_end.next_multiple_of(PAGE);
    let dynamic_entries = 15;
    let got_at = dynamic_at + DYNAMIC_ENTRY * dynamic_entries;
    let end = got_at + 8 * functions.len();

    let mut image = Image::default();
    // ELF header.
    image.0.extend_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1, 1, 0]);
    image.pad_to(16);
    image.u16(3); // ET_DYN
    image.u16(62); // EM_X86_64
    image.u32(1);
    image.u64(0); // no entry point
    image.u64(ELF_HEADER as u64);
    image.u64(0); // no section headers
    image.u32(0);
    image.u16(ELF_HEADER as u16);
    image.u16(PROGRAM_HEADER as u16);
    image.u16(PROGRAM_HEADERS as u16);
    image.u16(64);
    image.u16(0);
    image.u16(0);
    // Program headers.
    let segment = |image: &mut Image, kind: u32, flags: u32, offset: usize, bytes: usize, align: u64| {
        image.u32(kind);
        image.u32(flags);
        image.u64(offset as u64);
        image.u64(offset as u64);
        image.u64(offset as u64);
        image.u64(bytes as u64);
        image.u64(bytes as u64);
        image.u64(align);
    };
    segment(&mut image, PT_LOAD, PF_R | PF_X, 0, readonly_end, PAGE as u64);
    segment(&mut image, PT_LOAD, PF_R | PF_W, dynamic_at, end - dynamic_at, PAGE as u64);
    segment(&mut image, PT_DYNAMIC, PF_R | PF_W, dynamic_at, DYNAMIC_ENTRY * dynamic_entries, 8);
    segment(&mut image, PT_GNU_STACK, PF_R | PF_W, 0, 0, 16);
    // SysV hash table over every symbol.
    image.pad_to(hash_at);
    let mut bucket = vec![0u32; buckets];
    let mut chain = vec![0u32; symbols];
    for (index, name) in names.iter().enumerate().skip(1) {
        let slot = elf_hash(name.as_bytes()) as usize % buckets;
        chain[index] = bucket[slot];
        bucket[slot] = index as u32;
    }
    image.u32(buckets as u32);
    image.u32(symbols as u32);
    bucket.iter().chain(&chain).for_each(|&entry| image.u32(entry));
    // Symbols.
    image.pad_to(symtab_at);
    image.0.extend_from_slice(&[0; SYMBOL]);
    for (index, &name) in export_names.iter().enumerate() {
        image.u32(name);
        image.u8(STB_GLOBAL << 4 | STT_FUNC);
        image.u8(0);
        image.u16(DEFINED);
        image.u64((text_at + STUB * index) as u64);
        image.u64(STUB as u64);
    }
    for &name in &function_names {
        image.u32(name);
        image.u8(STB_GLOBAL << 4 | STT_FUNC);
        image.u8(0);
        image.u16(0);
        image.u64(0);
        image.u64(0);
    }
    image.pad_to(strtab_at);
    image.0.extend_from_slice(&strings);
    // Each GOT entry gets its function's address.
    image.pad_to(rela_at);
    for index in 0..functions.len() {
        let symbol = (1 + forwards.len() + index) as u64;
        image.u64((got_at + 8 * index) as u64);
        image.u64(symbol << 32 | R_X86_64_GLOB_DAT);
        image.u64(0);
    }
    // Stubs: jmp *[rip + disp32] to the GOT entry, then two int3.
    image.pad_to(text_at);
    for (index, &target) in targets.iter().enumerate() {
        let next = text_at + STUB * index + 6;
        let displacement = (got_at + 8 * target) as i64 - next as i64;
        let displacement = i32::try_from(displacement).map_err(|_| Error::invalid("a shell too large for rip-relative stubs"))?;
        image.0.extend_from_slice(&[0xff, 0x25]);
        image.0.extend_from_slice(&displacement.to_le_bytes());
        image.0.extend_from_slice(&[0xcc, 0xcc]);
    }
    // Dynamic section.
    image.pad_to(dynamic_at);
    let entries = [
        (DT_NEEDED, u64::from(needed)),
        (DT_SONAME, u64::from(own_name)),
        (DT_RUNPATH, u64::from(runpath)),
        (DT_HASH, hash_at as u64),
        (DT_STRTAB, strtab_at as u64),
        (DT_SYMTAB, symtab_at as u64),
        (DT_STRSZ, strings.len() as u64),
        (DT_SYMENT, SYMBOL as u64),
        (DT_RELA, rela_at as u64),
        (DT_RELASZ, (RELA * functions.len()) as u64),
        (DT_RELAENT, RELA as u64),
        (DT_FLAGS, DF_BIND_NOW),
        (DT_FLAGS_1, DF_1_NOW),
        (DT_NULL, 0),
        (DT_NULL, 0),
    ];
    debug_assert_eq!(entries.len(), dynamic_entries);
    for (tag, value) in entries {
        image.u64(tag);
        image.u64(value);
    }
    image.pad_to(end);
    Ok(image.0)
}

#[cfg(test)]
#[path = "../../tests/unit/agc/shell_elf.rs"]
mod tests;
