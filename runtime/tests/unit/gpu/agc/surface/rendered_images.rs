//! Which images the GPU keeps in place in the host's layout.

use super::{Rendered, RenderedImages, Reports};
use crate::amd::surface::tiling::{
    host_swizzle_mode, SurfaceDesc, SurfaceLayout, SurfaceUse, SW_64KB_R_X, SW_64KB_Z_X,
};
use crate::residency::GuestRange;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Barrier;

const GBUFFER: u64 = 0x70_0216_0000;

#[test]
fn multisample_publication_preserves_fragment_count_and_volume_flag() {
    let image = Rendered { host: SurfaceDesc { swizzle_mode: SW_64KB_R_X, width: 1920, height: 1080,
        fragments: 4, bytes_per_element: 4, ..SurfaceDesc::default() }, bytes: 33_423_360 , dcc: None};
    let images = RenderedImages::default();
    images.note(GBUFFER, image);
    assert_eq!(images.get(GBUFFER), Some(image));
    assert!(!images.get(GBUFFER).unwrap().host.volume);
}

fn desc(mode: u32, width: u32, height: u32, bytes: u32) -> SurfaceDesc {
    SurfaceDesc {
        swizzle_mode: mode,
        width,
        height,
        depth: 1,
        layers: 1,
        mip_levels: 1,
        bytes_per_element: bytes,
        ..SurfaceDesc::default()
    }
}

/// The guest layout of `desc` and the host's layout of it in the mode the host picks for `usage`.
fn layouts(desc: SurfaceDesc, usage: SurfaceUse) -> (SurfaceLayout, SurfaceLayout) {
    let host = SurfaceDesc {
        swizzle_mode: host_swizzle_mode(desc.swizzle_mode, usage),
        ..desc
    };
    (
        SurfaceLayout::new(&desc).unwrap(),
        SurfaceLayout::host(&host).unwrap(),
    )
}

/// TBDR's 4K G-buffers and depth: the host's layouts place them in the guest's bytes, so they can
/// be kept in place at all.
#[test]
fn the_4k_targets_of_tbdr_keep_their_placement_in_the_host_layout() {
    for (desc, usage) in [
        (desc(SW_64KB_R_X, 3840, 2160, 8), SurfaceUse::Thin2d),
        (desc(SW_64KB_R_X, 3840, 2160, 4), SurfaceUse::Thin2d),
        (desc(SW_64KB_Z_X, 3840, 2160, 4), SurfaceUse::Depth),
    ] {
        let (guest, host) = layouts(desc, usage);
        assert!(
            guest.same_placement(&host),
            "{desc:?} in host mode {}",
            host.desc().swizzle_mode
        );
    }
}

/// A layout put together from several calls stays out of the way of one a whole description
/// gave, and a whole description takes the place of either.
#[test]
fn a_guess_gives_way_to_a_whole_description() {
    let display = Rendered { host: desc(SW_64KB_R_X, 3840, 2160, 4), bytes: 0x1fe_0000, dcc: None };
    let mixed = Rendered { host: desc(SW_64KB_R_X, 3328, 1872, 8), bytes: 0x30c_0000, dcc: None };
    let images = RenderedImages::default();
    assert_eq!(images.note_guess(GBUFFER, mixed), Some(mixed));
    assert_eq!(images.note_guess(GBUFFER, display), Some(display), "a guess replaces a guess");
    // The same image, described whole: a later guess leaves it and changes nothing.
    images.note(GBUFFER, display);
    let described = images.generation();
    assert_eq!(images.note_guess(GBUFFER, mixed), Some(display));
    assert_eq!(images.note_guess(GBUFFER, display), Some(display));
    assert_eq!((images.get(GBUFFER), images.generation()), (Some(display), described));
    images.note(GBUFFER, mixed);
    assert_eq!(images.get(GBUFFER), Some(mixed), "a whole description replaces one");
}

#[test]
fn capacity_forgets_any_overlap_and_reuses_slots() {
    let (guest, host) = layouts(desc(SW_64KB_R_X, 3840, 2160, 8), SurfaceUse::Thin2d);
    let image = Rendered {
        host: *host.desc(),
        bytes: guest.size_bytes(), dcc: None
    };
    let other = Rendered {
        host: SurfaceDesc {
            width: 256,
            ..image.host
        },
        bytes: 0x1_0000, dcc: None
    };
    let images = RenderedImages::default();
    for index in 0..RenderedImages::CAPACITY {
        images.note(GBUFFER + index as u64 * image.bytes, image);
    }
    let overflow = GBUFFER + RenderedImages::CAPACITY as u64 * image.bytes;
    let full = images.generation();
    assert_eq!(full, RenderedImages::CAPACITY as u64);
    images.note(overflow, image);
    images.note(GBUFFER, image);
    assert_eq!(images.generation(), full);
    assert_eq!(images.get(overflow), None);
    assert_eq!(images.len(), RenderedImages::CAPACITY);
    assert_eq!(images.reports.warnings.load(Relaxed), Reports::FULL);

    images.note(GBUFFER + image.bytes, other);
    assert_eq!(images.get(GBUFFER + image.bytes), Some(other));
    assert_eq!(images.generation(), full + 1);
    // Forget the last byte of the first image. Its neighbour starts immediately after it.
    images.forget(GuestRange::new(GBUFFER + image.bytes - 1, 1));
    assert_eq!(images.get(GBUFFER), None);
    assert_eq!(images.get(GBUFFER + image.bytes), Some(other));
    assert_eq!(images.generation(), full + 2);
    images.note(overflow, image);
    assert_eq!(images.get(overflow), Some(image));
    assert_eq!(images.len(), RenderedImages::CAPACITY);
    assert_eq!(images.generation(), full + 3);

    images.report();
    images.note(GBUFFER, image);
    assert_eq!(
        images.reports.warnings.load(Relaxed),
        Reports::FULL << Reports::EMITTED_SHIFT,
    );
}

#[test]
fn concurrent_notes_publish_complete_images_without_duplicate_keys() {
    const SHARED: u64 = 0x20_0000;
    const PER_THREAD: usize = 512;
    let a = Rendered {
        host: desc(SW_64KB_R_X, 256, 256, 4),
        bytes: 0x4_0000, dcc: None
    };
    let b = Rendered {
        host: desc(SW_64KB_Z_X, 1024, 512, 2),
        bytes: 0x10_0000, dcc: None
    };
    let images = RenderedImages::default();
    let start = Barrier::new(3);
    std::thread::scope(|scope| {
        let record = |lane, image| {
            let images = &images;
            let start = &start;
            scope.spawn(move || {
                start.wait();
                for i in 0..PER_THREAD {
                    images.note(SHARED, image);
                    images.note(GBUFFER + ((2 * i + lane) as u64) * 0x10_0000, image);
                }
            })
        };
        let first = record(0, a);
        let second = record(1, b);
        start.wait();
        while !first.is_finished() || !second.is_finished() {
            if let Some(observed) = images.get(SHARED) {
                assert!(observed == a || observed == b, "{observed:?}");
            }
        }
        first.join().unwrap();
        second.join().unwrap();
    });
    assert_eq!(images.len(), 2 * PER_THREAD + 1);
    let mut shared = 0;
    images.for_each(|base, _| shared += usize::from(base == SHARED));
    assert_eq!(shared, 1);
    for i in 0..2 * PER_THREAD {
        assert_eq!(
            images.get(GBUFFER + (i as u64) * 0x10_0000),
            Some(if i % 2 == 0 { a } else { b })
        );
    }
}
