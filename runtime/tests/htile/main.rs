//! AGC Core::Encoder::encodeHtileZ / encodeHtileZS, including bin boundaries.
mod direct;

use agcdrv::agc::{
    cmd::tables::htile::{DepthBinding, DepthTarget},
    ShaderRegister,
};
use agcdrv::amd::surface::metadata::{classify_htile, HtileState, PlaneState};
use agcdrv::backend::va;
use agcdrv::residency::GuestRange;

// Independent SDK pair order. Use separated allocations so no implementation
// can get the correct destination by subtracting a guessed extent.
const BINDING: DepthBinding = DepthBinding {
    generation: 42,
    depth: GuestRange::new(0x2_03fc_0000, 33_423_360),
    htile: GuestRange::new(0x3_4000_0000, 655_360),
};

fn target(depth: f32) -> [ShaderRegister; 17] {
    let base = (BINDING.depth.address >> 8) as u32;
    let meta = (BINDING.htile.address >> 8) as u32;
    [
        (0x10, 0xa000_0183),
        (0x11, 0x2000_0180),
        (0x12, base),
        (0x13, 0),
        (0x14, base),
        (0x15, 0),
        (0x1a, 0),
        (0x1b, 0),
        (0x1c, 0),
        (0x1d, 0),
        (0x1e, 0),
        (0x02, 0),
        (0x05, meta),
        (0x2af, 0x40000),
        (0x07, 0x086f_0eff),
        (0x0b, depth.to_bits()),
        (0x0a, 0),
    ]
    .map(|(offset, value)| ShaderRegister { offset, value })
}

#[test]
fn full_clear_preserves_exact_register_bits_and_uses_the_bound_host_plane() {
    for (depth, word) in [
        (0.0, 0),
        (0.5, depth_word(8192)),
        (0.99999, 0xffff_fff0),
        (1.0, 0xffff_fff0),
    ] {
        let plan = DepthTarget::from_guest(&target(depth), BINDING).unwrap();
        let pass = plan.materialize(BINDING, BINDING.htile, [word; 4]).unwrap();
        let p = pass.params;
        assert_eq!(pass.groups, [60, 2160, 1]);
        assert_eq!(p[11], depth.to_bits());
        assert_eq!(
            u64::from(p[32]) | u64::from(p[33]) << 32,
            va::mirror(BINDING.depth.address)
        );
        assert_eq!(p[34], BINDING.depth.bytes as u32);
        assert_eq!(&p[64..], &[3840, 2160, 2, 1]);
    }
}

#[test]
fn mismatched_or_unsupported_target_never_yields_a_depth_fill() {
    let pairs = target(1.0);
    assert!(DepthTarget::from_guest(&pairs[..16], BINDING).is_none());
    for i in 0..17 {
        let mut corrupted = pairs;
        corrupted[i].offset ^= 1;
        assert!(DepthTarget::from_guest(&corrupted, BINDING).is_none());
    }
    for (i, bit) in [
        (0, 0),
        (0, 2),
        (0, 12),
        (0, 16),
        (0, 29),
        (1, 0),
        (1, 29),
        (2, 8),
        (4, 8),
        (6, 0),
        (8, 0),
        (10, 0),
        (11, 0),
        (12, 7),
        (13, 18),
    ] {
        let mut bad = pairs;
        bad[i].value ^= 1 << bit;
        assert!(
            DepthTarget::from_guest(&bad, BINDING).is_none(),
            "pair {i}, bit {bit}"
        );
    }
    let mut overlap = pairs;
    overlap[12].value = pairs[2].value;
    let mut aliased = BINDING;
    aliased.htile.address = aliased.depth.address;
    assert!(DepthTarget::from_guest(&overlap, aliased).is_none());
    let mut short = BINDING;
    short.depth.bytes -= 4;
    assert!(DepthTarget::from_guest(&pairs, short).is_none());
}

#[test]
fn remap_partial_fill_and_wrong_clear_codes_do_not_touch_depth() {
    let plan = DepthTarget::from_guest(&target(1.0), BINDING).unwrap();
    let clear = [0xffff_fff0; 4];
    let h = BINDING.htile;
    let mut changed = BINDING;
    changed.generation += 1;
    assert!(plan.materialize(changed, h, clear).is_none());
    for region in [
        BINDING.depth,
        GuestRange::new(h.address + 16, h.bytes),
        GuestRange::new(h.address, h.bytes - 16),
        GuestRange::new(h.address, h.bytes + 16),
    ] {
        assert!(plan.materialize(BINDING, region, clear).is_none());
    }
    for i in 0..4 {
        let mut nonuniform = clear;
        nonuniform[i] ^= 1;
        assert!(plan.materialize(BINDING, h, nonuniform).is_none());
    }
    for word in [0, 0xffff_ffff, 0xfffc_000f, 0x3f80_0000, 0xffff_ffd0] {
        assert!(plan.materialize(BINDING, h, [word; 4]).is_none());
    }
}

fn depth_word(bin: u32) -> u32 {
    (bin << 18) | (bin << 4)
}

#[test]
fn every_guest_bin_includes_its_first_and_last_binary32_values() {
    for bin in 0..0x4000 {
        let first = bin as f32 / 16384.0;
        let end = (bin + 1) as f32 / 16384.0;
        let last = f32::from_bits(end.to_bits() - 1);
        for depth in [first, last] {
            for (word, depth_only) in [(depth_word(bin), true), ((bin << 18) | 0xf0, false)] {
                let state = classify_htile(&[word], depth_only, depth, 0).unwrap();
                assert_eq!(
                    state,
                    HtileState {
                        depth: PlaneState::Clear,
                        stencil: (!depth_only).then_some(PlaneState::Clear),
                    }
                );
            }
        }
        if bin < 0x3fff {
            assert!(classify_htile(&[depth_word(bin)], true, end, 0).is_err());
        }
    }
    assert!(classify_htile(&[0xffff_fff0], true, 1.0, 0).is_ok());
    assert!(classify_htile(&[0], true, -0.0, 0).is_ok());
}

#[test]
fn depth_clear_is_authoritative_even_when_two_values_share_a_bin() {
    let just_below_one = f32::from_bits(1.0f32.to_bits() - 1);
    for depth in [0.99999, just_below_one, 1.0] {
        assert_eq!(
            classify_htile(&[0xffff_fff0], true, depth, 0)
                .unwrap()
                .depth,
            PlaneState::Clear
        );
    }
    // The nearest-UNORM14 rule would accept bin 1 here. AGC uses bin 0.
    let below_first_boundary = 0.75 / 16384.0;
    assert!(classify_htile(&[depth_word(1)], true, below_first_boundary, 0).is_err());
    assert!(classify_htile(&[0], true, below_first_boundary, 0).is_ok());
    for depth in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
        assert!(classify_htile(&[0], true, depth, 0).is_err());
    }
}
