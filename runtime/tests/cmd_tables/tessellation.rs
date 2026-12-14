//! Exercise the two independently scheduled StateBuffer LOADs. The SDK
//! appends HS to the already opened context table after setting UC state.
use super::*;
use std::process::Command;

fn ia_in_cx(mut words: &[u32]) -> Option<u32> {
    let mut value = None;
    while let Some(&header) = words.first() {
        let n = agcdrv::gpu::agc::packet_dwords(header).unwrap();
        if matches!(header >> 8 & 255, 0x79 | 0x7a) && words[1] & 0xffff == 0x242 {
            value = Some(words[2]);
        }
        words = &words[n..];
    }
    value
}

fn uc_copy(
    tables: &TableConverter<'_>,
    memory: &Memory,
    pairs: &[ShaderRegister],
) -> Vec<ShaderRegister> {
    let mut words = [0; 5];
    // SAFETY: input and output are live, initialized and disjoint.
    unsafe {
        tables
            .write(
                UserConfig,
                pairs.as_ptr() as u64,
                pairs.len() as u32,
                &mut words,
            )
            .unwrap();
    }
    assert_eq!(words[0] >> 8 & 255, 0x64);
    memory.stored(table_address(&words))
}

#[test]
fn linked_patch_topology() {
    let Ok(selected) = std::env::var("APS5_TEST_LINKED_CHILD") else {
        for mode in ["0", "1"] {
            let status = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "tessellation::linked_patch_topology",
                    "--nocapture",
                ])
                .env("APS5_TEST_LINKED_CHILD", mode)
                .env("APS5_AGC_GFX12_LINKED_PATCHES", mode)
                .status()
                .unwrap();
            assert!(status.success());
        }
        return;
    };
    for host in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let config = DeviceConstants {
            host,
            ..constants()
        };
        let images = RenderedImages::for_host(host);
        let memory = Memory::default();
        let tables = TableConverter::new(&config, &memory, &images);
        let linked = host == HostGeneration::Gfx12 && selected == "1";
        let uc = [pair(0x25b, 0x8040), pair(0x262, 0), pair(0x242, 9)];
        let before = uc;
        let copied = uc_copy(&tables, &memory, &uc);
        assert_eq!(uc, before);
        assert_eq!(copied.len(), 3);
        assert_eq!(copied[0..2], uc_copy(&tables, &memory, &uc[..2]));
        if linked {
            assert_eq!(copied[2], copied[1]);
        } else {
            assert_eq!(copied[2].offset, 0x242);
        }
        for incomplete in [&uc[2..], &uc[1..]] {
            assert_eq!(
                uc_copy(&tables, &memory, incomplete).last().unwrap().offset,
                0x242
            );
        }
        let mut triangle = uc;
        triangle[2].value = 4;
        let other = uc_copy(&tables, &memory, &triangle);
        assert_eq!(other.last().unwrap().offset, 0x242);
        assert_eq!(other.last().unwrap().value & 63, 4);

        // Test an in-place append too. These are private StateBuffer pairs.
        let mut chunk = uc;
        let mut load = [0; 5];
        unsafe {
            tables
                .write(UserConfig, chunk.as_mut_ptr() as u64, 0, &mut load)
                .unwrap();
            Patcher::new(&tables)
                .indirect_add_registers(&mut load, UserConfig, 3)
                .unwrap();
        }
        assert_eq!(chunk.as_slice(), copied);
        if host != HostGeneration::Gfx12 {
            continue;
        }
        let uc_word = copied
            .iter()
            .rev()
            .find(|p| p.offset == 0x242)
            .map(|p| p.value);
        for points in 1..=32 {
            let mut cx = [
                pair(0x2d5, 0x0200_210d),
                pair(0x2d6, (points << 8) | 0x40ff),
            ];
            let mut words = vec![0; tables.size(Context) as usize];
            // SAFETY: the initialized private tail and the full LOAD stay
            // alive and exclusively writable for the entire patch sequence.
            unsafe {
                tables
                    .write(Context, cx.as_mut_ptr() as u64, 0, &mut words)
                    .unwrap();
                for _ in 0..2 {
                    Patcher::new(&tables)
                        .indirect_add_registers(&mut words, Context, 1)
                        .unwrap();
                }
            }
            let cx_word = ia_in_cx(&words);
            let pal = 9 | (points << 6) | ((256 / points) << 12);
            assert_eq!(cx_word, Some(pal));
            let forward = uc_word.or(cx_word).unwrap();
            let reverse = cx_word.or(uc_word).unwrap();
            assert_eq!(forward, if linked { pal } else { 9 });
            assert_eq!(reverse, pal);
            if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
                println!("TESS {selected} {points} {forward} {reverse}");
            }
        }
    }
}
