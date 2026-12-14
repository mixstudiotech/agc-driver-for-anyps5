//! A pair of SDK-shaped segments, never submitted. Decode the resulting
//! image independently of the driver's command walker.
use super::*;
use agcdrv::agc::target::{Notice, ReleaseData};
use agcdrv::gpu::agc::packet_dwords;

const FIRST: u64 = 0x2_0000_0ae0;
const SECOND: u64 = 0x2_0000_0598;
const INVALIDATE: [u32; 8] = [0xc0065800, 0, u32::MAX, 0x00ff_ffff, 0, 0, 10, 0x80];

fn fixture(test: impl FnOnce(&TableConverter<'_>)) {
    let config = DeviceConstants {
        host: HostGeneration::Gfx12,
        shader_engines: 4,
        display_slots: 0x3_2000_0000,
        ..constants()
    };
    let memory = Memory::default();
    let images = RenderedImages::for_host(config.host);
    let tables = TableConverter::new(&config, &memory, &images).with_linear_ring();
    test(&tables);
}

fn image(tables: &TableConverter<'_>, a: &[u32], b: &[u32]) -> Result<Vec<u32>> {
    tables.linear_ring_image(FIRST, a.len() as u32, |addr, dst| {
        let src = match addr {
            FIRST => a,
            SECOND => b,
            _ => return Err(agcdrv::Error::invalid("unknown test segment")),
        };
        if dst.len() != src.len() {
            return Err(agcdrv::Error::invalid("bad extent"));
        }
        dst.copy_from_slice(src);
        Ok(())
    })
}

#[test]
fn sealed_segments_reproduce_inline_cx_including_large_stencil_updates() {
    fixture(|tables| {
        let patch = Patcher::new(tables);
        let encoder = CommandEncoder::new(tables);
        let mut segment = Segment::new(302, 8);
        segment.data[..8].copy_from_slice(&INVALIDATE);
        assert_eq!(
            segment.emit(
                &encoder,
                Op::Notice(Notice::WaitFlipDone {
                    video_out: 1,
                    buffer: 0
                })
            ),
            9
        );
        assert_eq!(segment.record(&encoder, Context), 9);
        assert_eq!(
            segment.emit(
                &encoder,
                Op::SetRegistersIndirect {
                    bank: Shader,
                    address: 8,
                    count: 0
                }
            ),
            5
        );
        let mut next = Segment::new(302, 8);
        next.data[..8].copy_from_slice(&INVALIDATE);
        assert_eq!(next.record(&encoder, UserConfig), 5);
        assert_eq!(
            next.emit(
                &encoder,
                Op::Notice(Notice::Flip {
                    video_out: 1,
                    buffer: 0,
                    mode: 0,
                    argument: 3,
                })
            ),
            24
        );
        assert_eq!(
            next.emit(
                &encoder,
                Op::Release {
                    event: 0x28,
                    gcr: 0,
                    address: SECOND - 0x50,
                    data: ReleaseData::Value64(1),
                    interrupt: 0,
                    context: 0,
                    destination: 1,
                    cache_policy: 3,
                }
            ),
            8
        );
        let b = &next.data[..45];
        assert_eq!(
            segment.emit(
                &encoder,
                Op::Jump {
                    target: SECOND,
                    dwords: b.len() as u32,
                    chain: true,
                    abi_control: 0,
                }
            ),
            4
        );
        let a = &mut segment.data[..35];
        assert_eq!(
            tables.linear_ring_wait(a),
            agcdrv::agc::cmd::DisplaySlot::index(1, 0)
        );
        assert_eq!(tables.linear_ring_wait(&a[..16]), None);
        for index in [0, 6, 7, 8, 9, 14, 16] {
            let mut other = a.to_vec();
            other[index] ^= 1;
            assert_eq!(tables.linear_ring_wait(&other), None);
        }
        let mut data = [
            pair(GS_OUT_PRIM, 2),
            pair(0x1b6, 0x8003),
            pair(0x10c, 0x44332211),
            pair(0x1b1, 12),
            pair(0x10d, 0x88776655),
            pair(0x10c, 0x90919293),
        ];
        let mut oracle = data;
        let mut full = vec![0; tables.size(Context) as usize];
        // SAFETY: both private tables are disjoint from their packets and live throughout.
        unsafe {
            tables
                .write(Context, oracle.as_mut_ptr() as u64, 0, &mut full)
                .unwrap();
            patch
                .indirect_set_address(&mut a[17..26], Context, data.as_mut_ptr() as u64)
                .unwrap();
        }
        for added in [3, 2, 1] {
            // SAFETY: only the newly appended initialized pairs will be converted.
            unsafe {
                patch
                    .indirect_add_registers(&mut full, Context, added)
                    .unwrap();
                patch
                    .indirect_add_registers(&mut a[17..26], Context, added)
                    .unwrap();
            }
            assert_eq!(data, oracle);
            assert_eq!(a[22], 0xc0021000);
            let (before_a, before_b, before_data) = (a.to_vec(), b.to_vec(), data);
            let flat = image(tables, a, b).unwrap();
            assert_eq!(a, before_a);
            assert_eq!(b, before_b);
            assert_eq!(data, before_data);
            let noop = [0xc0031000, 0, 0, 0, 0];
            let mut expected = full.clone();
            expected[1..3].copy_from_slice(&a[18..20]);
            assert_eq!(
                flat,
                [&a[..17], &expected, &noop, &b[..8], &noop, &b[13..]].concat()
            );
            let mut rest = &flat[..];
            while let Some(&header) = rest.first() {
                let op = header >> 8 & 255;
                assert_ne!(op, 0x3f);
                if matches!(op, 0x63 | 0x64 | 0x9f) {
                    assert_ne!(rest[4], 0);
                }
                rest = &rest[packet_dwords(header).unwrap()..];
            }
            if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
                println!("LINEAR {a:?} {b:?} {expected:?} {flat:?}");
            }
        }
        let mut bad = a.to_vec();
        bad[23] ^= 4;
        assert!(image(tables, &bad, b).is_err());
        bad.copy_from_slice(a);
        bad[21] = 0;
        assert!(image(tables, &bad, b).is_err());
        patch.set_packet_predication(&mut a[17..26], true).unwrap();
        assert_eq!(image(tables, a, b).unwrap()[17] & 1, 1);
        patch.set_nop(&mut a[17..26]).unwrap();
        let cancelled = image(tables, a, b).unwrap();
        assert_eq!(cancelled[17] & !1, 0xc0031000);
        assert_eq!(cancelled[22..26], [0xc0021000, 0, 0, 0]);
    });
}

#[test]
fn invalid_chains_and_self_modifying_commands_never_return_a_partial_image() {
    fixture(|tables| {
        let link = [0xc0023f00, SECOND as u32, 2, 0x900008];
        let back = [0xc0023f00, FIRST as u32, 2, 0x90000c];
        let write = [0xc0033700, 0x00100500, SECOND as u32, 2, 1];
        for bad in [
            vec![0xc0021000, 0],
            vec![0xc0023f00, SECOND as u32, 2, 8],
            vec![0xc0021000, 0, 0, u32::from_le_bytes(*b"CX12")],
            vec![0xc0036300, 8, 0, 0x80000000, 1],
            vec![0xc0032200, 0, 0, 0, 1],
            back.to_vec(),
            [&link[..], &[0xffff1000]].concat(),
            [&write[..], &link].concat(),
        ] {
            assert!(image(tables, &[&INVALIDATE[..], &bad].concat(), &INVALIDATE).is_err());
        }
        let mut cycle = link;
        cycle[3] = 0x90000c;
        assert!(image(
            tables,
            &[&INVALIDATE[..], &cycle].concat(),
            &[&INVALIDATE[..], &back].concat()
        )
        .is_err());
        assert!(tables
            .linear_ring_image(FIRST, 0x100000, |_, _| panic!("no read"))
            .is_err());
    });
}
