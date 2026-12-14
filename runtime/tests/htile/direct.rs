use super::*;
use agcdrv::agc::cmd::tables::htile::direct::Prefix;

const CODE: u64 = 0x200_0060_8f00;
const COMMANDS: u64 = 0x2_0625_0000;

fn prefix(meta: u64) -> Vec<u32> {
    let mut w = vec![
        0xc0079300,
        0x13,
        0x84310238,
        0x200,
        0,
        0,
        u32::MAX,
        u32::MAX,
        10,
    ];
    for (at, records, value) in [
        (0x2_01fe_0000, 0x1fe000, 0x80bcbcbc),
        (meta, 0xa000, 0xfffffff0),
    ] {
        w.extend([
            0xc0087600,
            0x240,
            at as u32,
            (at >> 32) as u32 | 0x100000,
            records,
            0x4bfac,
            value,
            value,
            value,
            value,
            0xc0017600,
            0x20c,
            0x608f,
            0xc0017600,
            0x20d,
            2,
            0xc0011000,
            0,
            0,
            0xc0011000,
            0,
            0,
            0xc0017600,
            0x212,
            0x400c0001,
            0xc0017600,
            0x213,
            0x90,
            0xc0011000,
            0,
            0,
            0xc0017600,
            0x207,
            64,
            0xc0017600,
            0x208,
            1,
            0xc0017600,
            0x209,
            1,
            0xc0031502,
            records,
            1,
            1,
            0x61,
        ]);
    }
    w.extend([
        0xc0004600,
        0x407,
        0xc0065800,
        0,
        u32::MAX,
        0xffffff,
        0,
        0,
        10,
        0x100,
        0xc0039f00,
        0x634f800,
        2,
        0x80000000,
        17,
    ]);
    w
}

fn converted() -> [ShaderRegister; 17] {
    [
        (6, 0x33),
        (7, 0x20000030),
        (8, 0x203fc00),
        (12, 0),
        (10, 0x203fc00),
        (14, 0),
        (9, 1),
        (13, 1),
        (11, 1),
        (15, 1),
        (15, 1),
        (1, 0),
        (1, 0),
        (1, 0),
        (5, 0x86f0eff),
        (5, 0x86f0eff),
        (5, 0x86f0eff),
    ]
    .map(|(offset, value)| ShaderRegister { offset, value })
}

#[test]
fn sealed_z32_fill_preserves_all_bits_and_covers_only_the_depth_allocation() {
    let w = prefix(BINDING.htile.address);
    let prefix = Prefix::decode(COMMANDS, 170279, &w, CODE).unwrap();
    let table = converted();
    let live: Vec<_> = table.iter().flat_map(|r| [r.offset, r.value]).collect();
    for z in [1.0f32, 0.99999] {
        let clear = prefix.resolve(&target(z), &table, 0, &live, 42).unwrap();
        assert_eq!(clear.binding, BINDING);
        let mut stale = BINDING;
        stale.generation += 1;
        assert!(clear.packets(stale).is_err());
        let packets = clear.packets(BINDING).unwrap();
        let mut words = &packets[..];
        let mut at = va::mirror(BINDING.depth.address);
        let mut ops = Vec::new();
        let mut ranges = Vec::new();
        while !words.is_empty() {
            let head = words[0];
            let n = agcdrv::gpu::agc::packet_dwords(head).unwrap();
            let (p, rest) = words.split_at(n);
            words = rest;
            let op = head >> 8 & 255;
            if ops.last() != Some(&op) {
                ops.push(op);
            }
            if op == 0x50 {
                assert_eq!(n, 7);
                assert_eq!(p[1], 1 << 31 | 2 << 29 | 3 << 20);
                assert_eq!(p[2], z.to_bits());
                assert_eq!(p[3], 0);
                assert_eq!(at, u64::from(p[4]) | u64::from(p[5]) << 32);
                assert!(p[6] > 0 && p[6] <= 32764 && p[6] % 4 == 0);
                at += u64::from(p[6]);
                ranges.push(p[6]);
            }
        }
        assert_eq!(ops, [0x49, 0x58, 0x50, 0x49, 0x58]);
        assert_eq!(at, va::mirror(BINDING.depth.end()));
        if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
            println!(
                "D32_CLEAR {} {} {} {} {} {} {}",
                z.to_bits(),
                BINDING.depth.address,
                BINDING.depth.bytes,
                ranges.len(),
                ranges[0],
                ranges.last().unwrap(),
                at
            );
        }
    }
}

#[test]
fn unproven_z32_prefix_is_rejected() {
    let host = converted();
    let live: Vec<_> = host.iter().flat_map(|r| [r.offset, r.value]).collect();
    let guest = target(1.0);
    let w = prefix(BINDING.htile.address);
    let accepts = |w: &[u32], live: &[u32], program| {
        Prefix::decode(COMMANDS, 170279, w, program)
            .and_then(|p| p.resolve(&guest, &host, 0, live, 42))
            .is_some()
    };
    assert!(accepts(&w, &live, CODE));
    assert!(!accepts(&w, &live, CODE + 256));
    assert!(!accepts(&w, &live[..32], CODE));
    assert!(!accepts(&w[..113], &live, CODE));
    assert!(!accepts(&prefix(BINDING.depth.address), &live, CODE));
    for at in [
        0, 9, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 66, 78, 86, 94, 95, 98, 99, 101, 108, 109,
        112, 113,
    ] {
        let mut bad = w.clone();
        bad[at] ^= 1;
        assert!(!accepts(&bad, &live, CODE), "accepted mutation at {at}");
    }
    for i in 0..live.len() {
        let mut changed = live.clone();
        changed[i] ^= 1;
        assert!(!accepts(&w, &changed, CODE));
    }
}

#[test]
fn state_buffer_append_matches_live_z32_registers() {
    use agcdrv::agc::cmd::{
        patch::Patcher,
        tables::{TableConverter, TableMemory},
        DeviceConstants, HostGeneration,
    };
    use agcdrv::gpu::agc::surface::RenderedImages;
    use agcdrv::ir::RegisterBank::Context;
    struct Local;
    impl TableMemory for Local {
        fn store_pairs(&self, _: &[ShaderRegister]) -> agcdrv::Result<u64> {
            panic!("unexpected copy")
        }
    }
    let constants = DeviceConstants {
        host: HostGeneration::Gfx12,
        shader_engines: 4,
        null_pixel_program: 0x1234567800,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::new([]),
    };
    let rendered = RenderedImages::for_host(constants.host);
    let tables = TableConverter::new(&constants, &Local, &rendered);
    let mut data = target(1.0);
    let mut packet = vec![0; tables.size(Context) as usize];
    // SAFETY: the local array outlives both commands and all pairs are initialized.
    unsafe {
        tables
            .write(Context, data.as_mut_ptr() as u64, 0, &mut packet)
            .unwrap();
        Patcher::new(&tables)
            .indirect_add_registers(&mut packet, Context, 17)
            .unwrap();
    }
    assert_eq!(data, converted());
}
