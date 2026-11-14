//! Surface layouts against AMD's address library: sizes, slice strides, mip tails and element
//! addresses of host-layout (gfx11) surfaces and of guest (PS5) volumes, from
//! `tiling_known_answers.rs` (written by `driver/tools/surface-tables/generate.py`).

use super::*;

#[path = "tiling_known_answers.rs"]
mod known_answers;

#[path = "msaa_known_answers.rs"]
mod msaa_answers;

#[test]
fn multisample_allocation_bounds_match_both_addrlib_generations() {
    for &[gpu, mode, bpe, fragments, valid, width, height, pitch, padded_height, bytes] in msaa_answers::CASES {
        let addressing = if gpu == 0 { Addressing::Guest } else { Addressing::Host };
        let desc = SurfaceDesc { swizzle_mode: mode as u32, width: 1920, height: 1080,
            bytes_per_element: bpe as u32, fragments: fragments as u32, ..SurfaceDesc::default() };
        let result = MsaaFootprint::new(&desc, addressing);
        if valid == 0 { assert!(result.is_err(), "{desc:?}"); continue; }
        let layout = result.unwrap();
        assert_eq!(layout.block, [width as u32, height as u32], "{desc:?}");
        assert_eq!((layout.pitch, layout.height, layout.slice_bytes, layout.bytes),
            (pitch as u32, padded_height as u32, bytes, bytes), "{desc:?}");
        assert!(SurfaceLayout::with_addressing(&desc, addressing).is_err(),
            "a single-sample element equation must not silently address MSAA");
    }
}

/// A surface and what addrlib computes for it.
struct Case {
    name: &'static str,
    mode: u32,
    bytes_per_element: u32,
    /// Width, height, and the depth slices of a volume or the array layers of a thin surface.
    extent: [u32; 3],
    volume: bool,
    mip_levels: u32,
    /// The first level in the mip tail; the level count when none is.
    first_tail: u32,
    size: u64,
    /// Bytes between layers, or between slabs of block-depth slices of a thick volume.
    slice_stride: u64,
    pipe_bank_xor: u32,
    /// Mip, x, y, slice and the byte address.
    elements: &'static [[u64; 5]],
}

fn check(cases: &[Case], addressing: Addressing) {
    for case in cases {
        let [width, height, slices] = case.extent;
        let desc = SurfaceDesc {
            swizzle_mode: case.mode,
            width,
            height,
            depth: if case.volume { slices } else { 1 },
            layers: if case.volume { 1 } else { slices },
            mip_levels: case.mip_levels,
            bytes_per_element: case.bytes_per_element,
            volume: case.volume,
            pipe_bank_xor: case.pipe_bank_xor,
            ..SurfaceDesc::default()
        };
        let layout = SurfaceLayout::with_addressing(&desc, addressing)
            .unwrap_or_else(|error| panic!("{}: {}", case.name, error.message));
        assert_eq!(layout.size_bytes(), case.size, "{}: size", case.name);
        assert_eq!(layout.slice_stride(), case.slice_stride, "{}: slice stride", case.name);
        if case.mip_levels > 1 {
            let tail = (0..case.mip_levels)
                .find(|&level| layout.mip_level(level).is_some_and(|mip| mip.tail_origin.is_some()));
            assert_eq!(tail.unwrap_or(case.mip_levels), case.first_tail, "{}: first level in the tail", case.name);
        }
        for &[mip, x, y, slice, address] in case.elements {
            let offset = layout.element_offset(x as u32, y as u32, slice as u32, mip as u32).unwrap();
            assert_eq!(offset, address, "{}: mip {mip} element ({x}, {y}) of slice {slice}", case.name);
        }
    }
}

#[test]
fn host_layouts_match_addrlib() {
    check(known_answers::HOST_CASES, Addressing::Host);
}

#[test]
fn guest_volumes_match_addrlib() {
    check(known_answers::GUEST_CASES, Addressing::Guest);
}
