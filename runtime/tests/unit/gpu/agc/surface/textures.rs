use super::*;
use crate::amd::surface::tiling::{SW_64KB_D_X, SW_64KB_S_X};

#[test]
fn a_sparse_cut_inside_a_mip_cannot_be_replaced_by_a_shorter_mip_chain() -> Result<()> {
    let base = va::GUEST_WINDOW_BASE;
    let desc = SurfaceDesc {
        swizzle_mode: 5, width: 128, height: 128, depth: 1, layers: 1, mip_levels: 8,
        bytes_per_element: 16, fragments: 0, pitch_elements: 0, volume: false, pipe_bank_xor: 0,
    };
    let guest = SurfaceLayout::new(&desc)?;
    let host = SurfaceLayout::host(&SurfaceDesc { swizzle_mode: 6, ..desc })?;
    let bytes = guest.size_bytes().max(host.size_bytes());
    let texture = TextureCopy {
        range: GuestRange::new(base, bytes),
        extent: GuestRange::new(base, bytes),
        live: PageSpans::exact([GuestRange::new(base, bytes)]),
        dispatches: copy_dispatches(&guest, base, &host, va::mirror(base), 0..8)?,
        guest, host, origin: base, whole: 0..8, levels: 0..8,
    };
    let partial = texture.mapped_part(base + 0x16000)?.expect("small mips fit");
    assert_eq!(partial.levels, 1..8);
    assert_eq!(partial.range.bytes, 0x16000);
    let shortened = partial.mapped_part(base + 0xc000)?.expect("smaller mips fit");
    assert_eq!(shortened.levels, 2..8);
    assert_eq!(shortened.range.bytes, 0x6000);
    let mut retained_larger_mip_elements = 0;
    let mut invalidated_elements = 0;
    for level in partial.levels.clone() {
        let [width, height, depth] = partial.guest.mip_extent(level);
        assert_eq!(depth, 1);
        for y in 0..height {
            for x in 0..width {
                let source = partial.guest.element_offset(x, y, 0, level)?;
                let destination = partial.host.element_offset(x, y, 0, level)?;
                assert_eq!(source / 4096, destination / 4096);
                let source_lost = (0xc000..0x2c000).contains(&source);
                assert_eq!(source_lost, (0xc000..0x2c000).contains(&destination));
                invalidated_elements += usize::from(source_lost);
                if level == 1 && !source_lost {
                    assert!(destination >= shortened.range.bytes);
                    retained_larger_mip_elements += 1;
                }
            }
        }
    }
    assert_eq!(invalidated_elements, 2560);
    assert_eq!(retained_larger_mip_elements, 1536);
    Ok(())
}

#[test]
fn six_e_four_writers_keep_native_storage_without_software_float_repacking() -> Result<()> {
    use crate::amd::surface::formats::TexelFormat;
    let base = va::GUEST_WINDOW_BASE;
    let words = [(base >> 8) as u32, (131 << 20) | (3 << 30), 15 | (15 << 14),
        (9 << 28) | (SW_64KB_S_X << 20) | 0xfac, 0, 0, 0, 0];
    let format = TexelFormat::from_gfx10(131)?;
    assert_eq!(format.bits, [10, 10, 10, 2]);
    assert_eq!((format.bytes_per_element(), format.block_extent()), (4, (1, 1)));
    let view = ImageView::decode(words).unwrap();
    let written = view.written_layout(HostDescriptors::Gfx11)?;
    let copy = view.copy(HostDescriptors::Gfx11)?;
    assert_eq!(written.host.bytes_per_element, 4);
    assert_eq!(written.host, *copy.host.desc());
    assert_eq!((HostDescriptors::Gfx11.tsharp(words)[1] >> 20) & 0x1ff, 227);
    let mut output = [0xa5; 4];
    assert!(format.encode([1.0f32.to_bits(); 4], &mut output).is_err());
    assert_eq!(output, [0xa5; 4], "an unsupported numeric clear must not corrupt storage");
    Ok(())
}

#[test]
fn a_report_names_the_xor_free_host_copy_of_the_entire_mip_chain() -> Result<()> {
    let base = va::GUEST_WINDOW_BASE;
    let words = [
        (base >> 8) as u32 | 5,
        (56 << 20) | (2 << 30), // RGBA8, width-1 = 78
        19 | (36 << 14),
        (9 << 28) | (SW_64KB_S_X << 20) | (2 << 16) | (1 << 12),
        0,
        3 << 4, // The view selects levels 1..=2. The allocation has four.
        0,
        0,
    ];
    let host = HostDescriptors::Gfx11;
    let view = ImageView::decode(words).expect("valid image report");
    assert!(!view.samples_in_place(host));
    let copy = view.copy(host)?;
    let written = view.written_layout(host)?;
    assert_eq!(written.host, *copy.host.desc());
    assert_eq!(written.bytes, copy.range.bytes);
    assert_eq!(copy.range.address, base);
    assert_eq!(copy.guest.desc().pipe_bank_xor, 5);
    assert_eq!(copy.host.desc().pipe_bank_xor, 0);
    assert_eq!(copy.host.desc().swizzle_mode, SW_64KB_D_X);
    let addr3 = view.copy(HostDescriptors::Gfx12)?;
    assert_eq!(addr3.host.desc().pipe_bank_xor, 5);
    assert_eq!(view.written_layout(HostDescriptors::Gfx12)?.host, *addr3.host.desc());
    let t12 = HostDescriptors::Gfx12.tsharp(words);
    assert_eq!(t12[0], words[0]);
    assert_eq!(t12[1] & 0xff, (va::mirror(base) >> 40) as u32);
    assert_eq!(copy.dispatches.len(), 4);

    let translated = host.tsharp(words);
    let address = (u64::from(translated[0]) | (u64::from(translated[1] & 0xff) << 32)) << 8;
    assert_eq!(address, va::mirror(base));
    assert_eq!((translated[3] >> 20) & 31, copy.host.desc().swizzle_mode);
    for (mip, dispatch) in copy.dispatches.iter().enumerate() {
        let destination = u64::from(dispatch.params[32]) | (u64::from(dispatch.params[33]) << 32);
        assert_eq!(
            destination,
            address + copy.host.mip_level(mip as u32).unwrap().offset
        );
    }
    Ok(())
}

#[test]
fn a_multisample_writer_reports_native_storage_without_retiling_its_samples() -> Result<()> {
    let base = va::GUEST_WINDOW_BASE;
    // SDK shading-sample targets: 1920x1080 RGBA8, four stored samples. LAST_LEVEL
    // encodes the sample count for MSAA; it must not create a three-level mip chain.
    for (ty, layers) in [(14, 1), (15, 3)] {
        let words = [
            (base >> 8) as u32 | 5,
            (56 << 20) | (3 << 30),
            479 | (1079 << 14),
            (ty << 28) | (27 << 20) | (2 << 16),
            layers - 1,
            0, 0, 0,
        ];
        let view = ImageView::decode(words).expect("MSAA image report");
        let image = view.written_layout(HostDescriptors::Gfx11)?;
        assert_eq!(image.host.width, 1920);
        assert_eq!(image.host.height, 1080);
        assert_eq!(image.host.bytes_per_element, 4);
        assert_eq!(image.host.fragments, 4);
        assert_eq!(image.host.mip_levels, 1);
        assert_eq!(image.host.layers, layers);
        assert_eq!(image.host.swizzle_mode, 27);
        assert_eq!(image.host.pipe_bank_xor, 0);
        // Independent gfx10/gfx11 Addrlib oracle: 1920x1088x4 fragmentsx4 bytes.
        assert_eq!(image.bytes, 33_423_360 * u64::from(layers));
        assert_eq!(view.guest_range().bytes, image.bytes);
        assert!(view.copy(HostDescriptors::Gfx11).is_err(), "a native writer is not a CPU retile");
        let addr3 = view.written_layout(HostDescriptors::Gfx12)?;
        assert_eq!(addr3.bytes, image.bytes);
        assert_eq!(addr3.host.swizzle_mode, 3);
        assert_eq!(addr3.host.pipe_bank_xor, 5);
        assert_eq!(HostDescriptors::Gfx12.tsharp(words)[0], words[0]);
        assert_eq!(addr3.host.fragments, 4);
        let translated = HostDescriptors::Gfx11.tsharp(words);
        let address = (u64::from(translated[0]) | (u64::from(translated[1] & 0xff) << 32)) << 8;
        assert_eq!(address, va::mirror(base));
        assert_eq!((translated[3] >> 16) & 15, 2);

        let mut unsupported = words;
        unsupported[3] = (unsupported[3] & !(31 << 20)) | (31 << 20);
        assert!(ImageView::decode(unsupported).unwrap().written_layout(HostDescriptors::Gfx11).is_err());
    }
    Ok(())
}

/// Ghost of Yotei binds each level of its bloom chains alone (4KB_S, 8 and 16-byte elements):
/// a level in the chain's tail has the address of its slot there. The view is that level of a
/// chain in the tail block, on both sides, and its bytes are the slot's.
#[test]
fn a_view_at_a_tail_slot_is_its_level_inside_the_slot() -> Result<()> {
    use crate::amd::surface::tiling::{SW_4KB_D, SW_4KB_S};
    let block = va::GUEST_WINDOW_BASE + 0x6e000;
    let host = HostDescriptors::Gfx11;
    // 16_16_16_16_FLOAT and 32_32_32_32_FLOAT: the slot's offset, the level's extent, its level
    // in the made-up chain and the slot's bytes.
    let views = [
        (71, 8, 0x800, 16, 0, 0x800), (71, 8, 0x600, 8, 1, 0x200), (71, 8, 0x500, 4, 2, 0x100), (71, 8, 0x400, 2, 3, 0x100),
        (77, 16, 0x800, 8, 0, 0x800), (77, 16, 0x600, 4, 1, 0x200), (77, 16, 0x500, 2, 2, 0x100),
    ];
    for (format, element, offset, extent, level, bytes) in views {
        let address = block + offset;
        let field = extent - 1;
        let words = [(address >> 8) as u32, (address >> 40) as u32 | (format << 20) | ((field & 3) << 30), (field >> 2) | (field << 14),
            (9 << 28) | (SW_4KB_S << 20), 0, 0, 0, 0];
        let view = ImageView::decode(words).expect("a level view");
        assert_eq!(view.base, address);
        let copy = view.copy(host)?;
        assert_eq!((copy.range.address, copy.range.bytes), (address, bytes));
        assert_eq!((view.guest_range().address, view.guest_range().bytes), (address, bytes));
        let written = view.written_layout(host)?;
        assert_eq!((written.host, written.bytes), (*copy.host.desc(), bytes));
        assert_eq!(copy.host.desc().swizzle_mode, SW_4KB_D);
        // One dispatch moves the level, between the tail block and its mirror.
        let [dispatch] = copy.dispatches.as_slice() else { panic!("one level, not {}", copy.dispatches.len()) };
        let start = |at: usize| u64::from(dispatch.params[at]) | (u64::from(dispatch.params[at + 1]) << 32);
        assert_eq!((start(0), start(32)), (block, va::mirror(block)));
        assert_eq!((dispatch.params[64], dispatch.params[65]), (extent, extent));
        // The PS5 reads the level in the block's swizzle from the slot on. Both layouts keep
        // every element inside the slot, at bytes of its own.
        let alone = SurfaceLayout::new(&SurfaceDesc {
            swizzle_mode: SW_4KB_S, width: extent, height: extent, depth: 1, layers: 1, mip_levels: 1, bytes_per_element: element,
            ..SurfaceDesc::default()
        })?;
        let mut taken = std::collections::BTreeSet::new();
        for (x, y) in (0..extent).flat_map(|y| (0..extent).map(move |x| (x, y))) {
            let guest = copy.guest.element_offset(x, y, 0, level)?;
            assert_eq!(guest, offset + alone.element_offset(x, y, 0, 0)?, "{extent}x{extent} of {element} bytes at ({x}, {y})");
            let native = copy.host.element_offset(x, y, 0, level)?;
            assert!(native >= offset && native + u64::from(element) <= offset + bytes, "({x}, {y}) at {native:#x} outside the slot at {offset:#x}");
            assert!(taken.insert(native));
        }
        // The translated T# selects the same level of the same chain, at the block's mirror.
        let translated = host.tsharp(words);
        assert_eq!((u64::from(translated[0]) | (u64::from(translated[1] & 0xff) << 32)) << 8, va::mirror(block));
        let (base_level, last_level, max_mip) = ((translated[3] >> 12) & 15, (translated[3] >> 16) & 15, (translated[1] >> 16) & 15);
        assert_eq!((base_level, last_level, max_mip + 1), (level, level, copy.host.desc().mip_levels));
        let width = ((translated[1] >> 30) | ((translated[2] & 0xfff) << 2)) + 1;
        assert_eq!((width, ((translated[2] >> 14) & 0x3fff) + 1), (copy.host.desc().width, copy.host.desc().height));
    }
    // A view at the block itself is a surface of its own, as before.
    let words = [(block >> 8) as u32, (block >> 40) as u32 | (71 << 20) | (3 << 30), 3 | (15 << 14), (9 << 28) | (SW_4KB_S << 20), 0, 0, 0, 0];
    let copy = ImageView::decode(words).expect("a view").copy(host)?;
    assert_eq!((copy.range.address, copy.range.bytes, copy.host.desc().mip_levels), (block, 4096, 1));
    Ok(())
}

/// Ghost of Yotei's reflection probes are BC6H cubes of 64x64 blocks (4KB_S), sampled whole as a
/// six-layer array and face by face as 2D views. A face's view is a layer of the cube in both
/// layouts: a copy of the cube holds it, and takes in copies made of faces before it.
#[test]
fn a_cube_copy_holds_its_faces() -> Result<()> {
    use crate::amd::surface::tiling::SW_4KB_S;
    let host = HostDescriptors::Gfx11;
    let base = va::GUEST_WINDOW_BASE + 0x40_0000;
    let view = |address: u64, ty: u32, layers: u32| {
        let words = [(address >> 8) as u32, (address >> 40) as u32 | (179 << 20) | (3 << 30), 63 | (255 << 14), (ty << 28) | (SW_4KB_S << 20), layers - 1, 0, 0, 0];
        ImageView::decode(words).expect("a view").copy(host)
    };
    let cube = view(base, 13, 6)?;
    assert_eq!((cube.range.address, cube.range.bytes), (base, 6 * 0x1_0000));
    for face in 0..6u64 {
        let one = view(base + face * 0x1_0000, 9, 1)?;
        assert!(cube.holds_layers_of(&one), "face {face}");
        assert!(!one.holds_layers_of(&cube), "face {face}");
        assert_eq!(cube.covers(&one), face == 0, "face {face}");
    }
    // Not at a layer's start, or a different surface: not a layer of the cube.
    let shifted = view(base + 0x8000, 9, 1)?;
    assert!(!cube.holds_layers_of(&shifted));
    let other = {
        let words = [(base >> 8) as u32, (base >> 40) as u32 | (179 << 20) | (3 << 30), 31 | (127 << 14), (9 << 28) | (SW_4KB_S << 20), 0, 0, 0, 0];
        ImageView::decode(words).expect("a view").copy(host)?
    };
    assert!(!cube.holds_layers_of(&other));
    Ok(())
}

/// Ghost of Yotei streams its 2048x2048 block-compressed chains (512x512 blocks of 8 bytes,
/// twelve levels, 4KB_S): the small levels are mapped first, the allocation's start, and the
/// mapping ends at a multiple of 128 KiB past the largest level it holds. The copy takes the
/// levels that lie whole in the mapped part.
#[test]
fn a_chain_mapped_in_part_copies_the_levels_it_has() -> Result<()> {
    use crate::amd::surface::tiling::SW_4KB_S;
    let base = va::GUEST_WINDOW_BASE + 0x38_0000;
    let words = [(base >> 8) as u32, (base >> 40) as u32 | (169 << 20) | (3 << 30), 511 | (2047 << 14), (9 << 28) | (SW_4KB_S << 20) | (11 << 16), 0, 11 << 4, 0, 0];
    let whole = ImageView::decode(words).expect("a chain").copy(HostDescriptors::Gfx11)?;
    assert_eq!((whole.range.address, whole.range.bytes, whole.whole_bytes(), whole.dispatches.len()), (base, 0x2a_b000, 0x2a_b000, 12));
    assert!(!whole.is_partial());
    // The tail block, then 32x32, 64x64, 128x128, 256x256 and 512x512 blocks end at these bytes.
    for (mapped, first, bytes) in [(0x2_0000, 3, 0xb000), (0x4_0000, 2, 0x2_b000), (0xc_0000, 1, 0xa_b000), (0x2a_b000, 0, 0x2a_b000)] {
        let part = whole.mapped_part(base + mapped)?.expect("levels in the mapped part");
        assert_eq!((part.range.address, part.range.bytes, part.dispatches.len()), (base, bytes, 12 - first), "{mapped:#x} bytes mapped");
        assert_eq!(part.is_partial(), first != 0);
        assert_eq!(part.whole_bytes(), 0x2a_b000);
        // The first dispatch is the largest level copied, at its place in both layouts.
        let start = |at: usize| u64::from(part.dispatches[0].params[at]) | (u64::from(part.dispatches[0].params[at + 1]) << 32);
        let offset = part.guest.mip_level(first as u32).unwrap().offset;
        assert_eq!((start(0), start(32)), (base + offset, va::mirror(base) + part.host.mip_level(first as u32).unwrap().offset));
        // A copy of more levels serves the views of one of fewer, and takes its place.
        assert!(whole.covers(&part) && (first == 0 || !part.covers(&whole)));
        // What a part grows to when more is mapped is what the whole gives for that much.
        let grown = part.mapped_part(base + 0xc_0000)?.expect("more levels");
        assert_eq!((grown.range.bytes, grown.dispatches.len()), (0xa_b000, 11));
    }
    // Less than the tail block: no level. A view at a tail slot and an array are never partial.
    assert!(whole.mapped_part(base + 0x800)?.is_none());
    let mut array = words;
    array[3] = (array[3] & 0x0fff_ffff) | (13 << 28);
    array[4] = 1;
    let layers = ImageView::decode(array).expect("an array").copy(HostDescriptors::Gfx11)?;
    assert!(layers.mapped_part(base + 0x4_0000)?.is_none());
    Ok(())
}
