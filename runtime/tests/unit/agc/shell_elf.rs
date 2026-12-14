//! The Linux shell's image read back: what the dynamic loader looks at.

use super::*;

fn u16_at(image: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(image[at..at + 2].try_into().unwrap())
}
fn u32_at(image: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(image[at..at + 4].try_into().unwrap())
}
fn u64_at(image: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(image[at..at + 8].try_into().unwrap())
}
fn name_at(image: &[u8], strtab: usize, offset: u32) -> String {
    let start = strtab + offset as usize;
    let end = start + image[start..].iter().position(|&byte| byte == 0).unwrap();
    String::from_utf8(image[start..end].to_vec()).unwrap()
}

/// The dynamic section's entries, from PT_DYNAMIC.
fn dynamic(image: &[u8]) -> Vec<(u64, u64)> {
    let count = u16_at(image, 56) as usize;
    let header = (0..count).map(|index| ELF_HEADER + PROGRAM_HEADER * index).find(|&at| u32_at(image, at) == PT_DYNAMIC).unwrap();
    let (offset, bytes) = (u64_at(image, header + 8) as usize, u64_at(image, header + 32) as usize);
    (0..bytes / DYNAMIC_ENTRY).map(|index| (u64_at(image, offset + 16 * index), u64_at(image, offset + 16 * index + 8))).collect()
}

fn entry(image: &[u8], tag: u64) -> u64 {
    dynamic(image).into_iter().find(|&(found, _)| found == tag).map(|(_, value)| value).unwrap()
}

#[test]
fn every_nid_is_a_stub_through_the_got_entry_of_its_function() {
    let forwards = [
        Forward { name: "nidA", target: "agcdrv.sceAgcDcbDrawIndex" },
        Forward { name: "nidB", target: "agcdrv.sceAgcDcbSetCxRegistersIndirect" },
        Forward { name: "nidC", target: "agcdrv.sceAgcDcbDrawIndex" },
    ];
    let image = build("libSceAgc.prx", &forwards, "libagcdrv.so").unwrap();
    assert_eq!(&image[..4], b"\x7fELF");
    assert_eq!(u16_at(&image, 16), 3, "a shared object");
    assert_eq!(u16_at(&image, 18), 62, "x86-64");
    let strtab = entry(&image, DT_STRTAB) as usize;
    let symtab = entry(&image, DT_SYMTAB) as usize;
    assert_eq!(name_at(&image, strtab, entry(&image, DT_NEEDED) as u32), "libagcdrv.so");
    assert_eq!(name_at(&image, strtab, entry(&image, DT_RUNPATH) as u32), "$ORIGIN");
    assert_eq!(name_at(&image, strtab, entry(&image, DT_SONAME) as u32), "libSceAgc.prx");
    assert_eq!(entry(&image, DT_FLAGS) & DF_BIND_NOW, DF_BIND_NOW);

    // The symbols the hash table names: the three NIDs defined, the two functions undefined.
    let symbols = u32_at(&image, entry(&image, DT_HASH) as usize + 4) as usize;
    assert_eq!(symbols, 1 + 3 + 2);
    let symbol = |index: usize| {
        let at = symtab + SYMBOL * index;
        (name_at(&image, strtab, u32_at(&image, at)), u16_at(&image, at + 6), u64_at(&image, at + 8))
    };
    let rela = entry(&image, DT_RELA) as usize;
    let relocations: Vec<(u64, String)> = (0..entry(&image, DT_RELASZ) as usize / RELA)
        .map(|index| {
            let at = rela + RELA * index;
            let info = u64_at(&image, at + 8);
            assert_eq!(info & 0xffff_ffff, R_X86_64_GLOB_DAT);
            (u64_at(&image, at), symbol((info >> 32) as usize).0)
        })
        .collect();
    for (index, forward) in forwards.iter().enumerate() {
        let (name, section, stub) = symbol(1 + index);
        assert_eq!(name, forward.name);
        assert_ne!(section, 0, "the NID is defined");
        let stub = stub as usize;
        assert_eq!(&image[stub..stub + 2], &[0xff, 0x25], "jmp *[rip + disp32]");
        let got = (stub + 6) as i64 + i64::from(i32::from_le_bytes(image[stub + 2..stub + 6].try_into().unwrap()));
        let function = forward.target.rsplit_once('.').unwrap().1;
        assert!(relocations.contains(&(got as u64, function.to_string())), "{} jumps through {function}'s GOT entry", forward.name);
    }
    assert_eq!(relocations.len(), 2, "one GOT entry a function");
    assert_eq!(image.len() % 8, 0);
}

#[test]
fn the_hash_table_finds_every_symbol() {
    let forwards = [Forward { name: "Xb5k8Gq3Ff0", target: "agcdrv.f" }, Forward { name: "Zz", target: "agcdrv.g" }];
    let image = build("shell.prx", &forwards, "libagcdrv.so").unwrap();
    let (strtab, symtab, hash) = (entry(&image, DT_STRTAB) as usize, entry(&image, DT_SYMTAB) as usize, entry(&image, DT_HASH) as usize);
    let buckets = u32_at(&image, hash) as usize;
    let find = |wanted: &str| -> bool {
        let mut index = u32_at(&image, hash + 8 + 4 * (elf_hash(wanted.as_bytes()) as usize % buckets)) as usize;
        while index != 0 {
            if name_at(&image, strtab, u32_at(&image, symtab + SYMBOL * index)) == wanted {
                return true;
            }
            index = u32_at(&image, hash + 8 + 4 * (buckets + index)) as usize;
        }
        false
    };
    for name in ["Xb5k8Gq3Ff0", "Zz", "f", "g"] {
        assert!(find(name), "{name}");
    }
    assert!(!find("absent"));
}

#[test]
fn names_with_a_nul_are_refused() {
    assert!(build("shell.prx", &[Forward { name: "a\0b", target: "agcdrv.f" }], "libagcdrv.so").is_err());
    assert!(build("", &[], "libagcdrv.so").is_err());
}
