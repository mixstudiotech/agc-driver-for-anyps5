//! Record-time layout registration through the SDK's context register groups (PLAN §10): the
//! record call that completes a render target's registers registers the memory's host layout.
//! Nothing is kept per command, and submission looks nothing up.

use super::{companions, constants, dword, pair, record, Memory, CONTEXT_LOAD};
use agcdrv::agc::cmd::{patch::Patcher, tables::TableConverter, CommandEncoder};
use agcdrv::agc::target::{Notice, Op, Queue};
use agcdrv::agc::ShaderRegister;
use agcdrv::amd::defs::{gfx10, gfx115};
use agcdrv::amd::surface::tiling::{SurfaceDesc, SW_4KB_D, SW_64KB_D_X, SW_64KB_S_X, SW_64KB_Z_X};
use agcdrv::backend::va;
use agcdrv::gpu::agc::surface::{Rendered, RenderedImages, TargetDcc};
use agcdrv::ir::RegisterBank::Context;
use agcdrv::residency::GuestRange;
use std::hint::black_box;
use std::time::Instant;

const COLOR_BASE: u64 = 0x70_0216_0000;
const DEPTH_BASE: u64 = 0x70_0300_0000;
const STENCIL_BASE: u64 = 0x70_0400_0000;
const XOR: u32 = 0x5a;

fn write(tables: &TableConverter<'_>, op: Op<'_>) -> Vec<u32> {
    let encoder = CommandEncoder::new(tables);
    let mut words = vec![0; encoder.size(&op, Queue::Graphics).unwrap() as usize];
    encoder.write(&op, Queue::Graphics, &mut words).unwrap();
    words
}

#[test]
fn four_fragment_sdk_shading_targets_keep_their_full_native_allocation() {
    use gfx10::*;
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let mut pairs = color_table(0, COLOR_BASE);
    for pair in &mut pairs {
        pair.value = match pair.offset {
            at if at == dword(Context, CB_COLOR0_ATTRIB::OFFSET) =>
                CB_COLOR0_ATTRIB::NUM_SAMPLES.put(2) | CB_COLOR0_ATTRIB::NUM_FRAGMENTS.put(2),
            at if at == dword(Context, CB_COLOR0_ATTRIB2::OFFSET) =>
                CB_COLOR0_ATTRIB2::MIP0_WIDTH.put(1919) | CB_COLOR0_ATTRIB2::MIP0_HEIGHT.put(1079),
            at if at == dword(Context, CB_COLOR0_ATTRIB3::OFFSET) =>
                CB_COLOR0_ATTRIB3::COLOR_SW_MODE.put(27) | CB_COLOR0_ATTRIB3::RESOURCE_TYPE.put(1),
            _ => pair.value,
        };
    }
    record(&tables, Context, &pairs);
    let image = images.get(COLOR_BASE).unwrap();
    assert_eq!(image.bytes, 33_423_360);
    assert_eq!((image.host.width, image.host.height, image.host.bytes_per_element, image.host.fragments), (1920, 1080, 4, 4));
    let depth = [
        cx(DB_DEPTH_VIEW::OFFSET, 0),
        cx(DB_DEPTH_SIZE_XY::OFFSET, DB_DEPTH_SIZE_XY::X_MAX.put(1919) | DB_DEPTH_SIZE_XY::Y_MAX.put(1079)),
        cx(DB_Z_INFO::OFFSET, DB_Z_INFO::FORMAT.put(3) | DB_Z_INFO::SW_MODE.put(SW_64KB_Z_X) | DB_Z_INFO::NUM_SAMPLES.put(2)),
        cx(DB_STENCIL_INFO::OFFSET, DB_STENCIL_INFO::FORMAT.put(1) | DB_STENCIL_INFO::SW_MODE.put(SW_64KB_Z_X)),
        cx(DB_Z_WRITE_BASE::OFFSET, (DEPTH_BASE >> 8) as u32),
        cx(DB_Z_WRITE_BASE_HI::OFFSET, (DEPTH_BASE >> 40) as u32),
        cx(DB_STENCIL_WRITE_BASE::OFFSET, (STENCIL_BASE >> 8) as u32),
        cx(DB_STENCIL_WRITE_BASE_HI::OFFSET, (STENCIL_BASE >> 40) as u32),
    ];
    record(&tables, Context, &depth);
    for (base, bytes, element) in [(DEPTH_BASE, 33_423_360, 4), (STENCIL_BASE, 8_847_360, 1)] {
        let image = images.get(base).unwrap();
        assert_eq!((image.bytes, image.host.fragments, image.host.bytes_per_element), (bytes, 4, element));
    }
    // gfx11 cannot render EQAA with different coverage and storage samples: no layout for it.
    let eqaa_base = COLOR_BASE + (64 << 20);
    let mut eqaa = color_table(1, eqaa_base);
    let block = CB_COLOR1_BASE::OFFSET - CB_COLOR0_BASE::OFFSET;
    eqaa.iter_mut().find(|pair| pair.offset == dword(Context, CB_COLOR0_ATTRIB::OFFSET + block)).unwrap().value =
        CB_COLOR0_ATTRIB::NUM_SAMPLES.put(2) | CB_COLOR0_ATTRIB::NUM_FRAGMENTS.put(1);
    record(&tables, Context, &eqaa);
    assert_eq!(images.get(eqaa_base), None);
}

const fn cx(register: u32, value: u32) -> ShaderRegister {
    pair(dword(Context, register), value)
}

/// CxRenderTarget's 16 register pairs, including its separate address extension and extent.
fn color_table(slot: u32, base: u64) -> [ShaderRegister; 16] {
    use gfx10::*;
    let block = (CB_COLOR1_BASE::OFFSET - CB_COLOR0_BASE::OFFSET) * slot;
    let array = 4 * slot;
    let address = base | (u64::from(XOR) << 8);
    [
        cx(CB_COLOR0_BASE::OFFSET + block, (address >> 8) as u32),
        cx(
            CB_COLOR0_VIEW::OFFSET + block,
            CB_COLOR0_VIEW::SLICE_MAX.put(1),
        ),
        cx(
            CB_COLOR0_INFO::OFFSET + block,
            CB_COLOR0_INFO::FORMAT.put(10),
        ), // RGBA8
        cx(CB_COLOR0_ATTRIB::OFFSET + block, 0), // 1 sample, 1 fragment
        cx(CB_COLOR0_DCC_CONTROL::OFFSET + block, 0),
        cx(CB_COLOR0_CMASK::OFFSET + block, 0),
        cx(CB_COLOR0_FMASK::OFFSET + block, 0),
        cx(CB_COLOR0_CLEAR_WORD0::OFFSET + block, 0),
        cx(CB_COLOR0_CLEAR_WORD1::OFFSET + block, 0),
        cx(CB_COLOR0_DCC_BASE::OFFSET + block, 0),
        cx(CB_COLOR0_BASE_EXT::OFFSET + array, (address >> 40) as u32),
        cx(CB_COLOR0_CMASK_BASE_EXT::OFFSET + array, 0),
        cx(CB_COLOR0_FMASK_BASE_EXT::OFFSET + array, 0),
        cx(CB_COLOR0_DCC_BASE_EXT::OFFSET + array, 0),
        cx(
            CB_COLOR0_ATTRIB2::OFFSET + array,
            CB_COLOR0_ATTRIB2::MIP0_WIDTH.put(255) | CB_COLOR0_ATTRIB2::MIP0_HEIGHT.put(127),
        ),
        cx(
            CB_COLOR0_ATTRIB3::OFFSET + array,
            CB_COLOR0_ATTRIB3::COLOR_SW_MODE.put(SW_64KB_S_X)
                | CB_COLOR0_ATTRIB3::MIP0_DEPTH.put(1)
                | CB_COLOR0_ATTRIB3::RESOURCE_TYPE.put(1),
        ),
    ]
}

fn color_image() -> Rendered {
    Rendered {
        host: SurfaceDesc {
            swizzle_mode: SW_64KB_D_X,
            width: 256,
            height: 128,
            depth: 1,
            layers: 2,
            mip_levels: 1,
            bytes_per_element: 4,
            pipe_bank_xor: XOR,
            ..SurfaceDesc::default()
        },
        // Each layer occupies two 128x128 blocks of 64 KiB.
        bytes: 4 * 65536, dcc: None
    }
}

#[test]
fn direct_and_indirect_register_writes_register_the_same_layout() {
    for indirect in [false, true] {
        let consts = constants();
        let memory = Memory::default();
        let images = RenderedImages::default();
        let tables = TableConverter::new(&consts, &memory, &images);
        let mut guest = color_table(0, COLOR_BASE);
        for pair in &mut guest { pair.offset |= 0x1000_0000; }
        if indirect {
            record(&tables, Context, &guest);
        } else {
            write(&tables, Op::SetRegisterPairs { bank: Context, pairs: &guest });
        }
        assert_eq!(images.get(COLOR_BASE), Some(color_image()), "indirect={indirect}");
    }
}

/// A group written by several calls is registered by the call that completes it, and a reset
/// of the queue's state forgets what the thread wrote before.
#[test]
fn a_group_split_over_calls_registers_when_it_is_complete() {
    use gfx10::*;
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let color = color_table(0, COLOR_BASE);
    let base = dword(Context, CB_COLOR0_BASE::OFFSET);
    let (address, rest): (Vec<_>, Vec<_>) = color.iter().partition(|pair| pair.offset == base);
    write(&tables, Op::SetRegisterPairs { bank: Context, pairs: &rest });
    assert!(images.is_empty(), "no address yet");
    write(&tables, Op::SetRegisters { bank: Context, offset: base, count: 1, values: Some(&[address[0].value]) });
    assert_eq!(images.get(COLOR_BASE), Some(color_image()));

    images.forget(GuestRange::new(COLOR_BASE, 1));
    write(&tables, Op::Notice(Notice::ResetQueue { operation: 0, state: 0 }));
    write(&tables, Op::SetRegisters { bank: Context, offset: base, count: 1, values: Some(&[address[0].value]) });
    assert!(images.is_empty(), "the reset dropped the rest of the group");
}

/// A title that filters its writes (the SDK's `FilteredStateBuffer`, Ghost of Yotei) sends the
/// registers that differ from what its state buffer last sent, and the recording thread's last
/// target in the slot may be another one: a call that names a target by its address alone does
/// not change what a whole description said of it.
#[test]
fn a_filtered_rebind_leaves_a_whole_description_alone() {
    use gfx10::*;
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    write(&tables, Op::Notice(Notice::ResetQueue { operation: 0, state: 0 }));
    let base = dword(Context, CB_COLOR0_BASE::OFFSET);
    let rebind = |target: u64| {
        let address = [((target | u64::from(XOR) << 8) >> 8) as u32];
        write(&tables, Op::SetRegisters { bank: Context, offset: base, count: 1, values: Some(&address) })
    };
    // Two targets described whole in slot 0, the second four times as wide.
    let (wide_base, new) = (COLOR_BASE + (64 << 20), COLOR_BASE + (128 << 20));
    record(&tables, Context, &color_table(0, COLOR_BASE));
    let mut wide = color_table(0, wide_base);
    wide.iter_mut().find(|pair| pair.offset == dword(Context, CB_COLOR0_ATTRIB2::OFFSET)).unwrap().value =
        CB_COLOR0_ATTRIB2::MIP0_WIDTH.put(1023) | CB_COLOR0_ATTRIB2::MIP0_HEIGHT.put(127);
    record(&tables, Context, &wide);
    let wide_image = images.get(wide_base).unwrap();
    assert_eq!(wide_image.host.width, 1024);
    // The first target again by its address, as a state buffer that last sent its other
    // registers does: this thread's notes hold the second target's extent.
    rebind(COLOR_BASE);
    assert_eq!(images.get(COLOR_BASE), Some(color_image()));
    // A target no call described takes the guess, until one does.
    rebind(new);
    assert_eq!(images.get(new), Some(wide_image));
    record(&tables, Context, &color_table(0, new));
    assert_eq!(images.get(new), Some(color_image()));
}

/// Ghost of Yotei renders a G-buffer plane into the memory of the display buffer it later
/// renders the frame into: the display conversion reads the buffer in the layout that has the
/// extent and texel size VideoOut was told, whatever the memory was described as last.
#[cfg(all(feature = "wddm", target_os = "windows"))]
#[test]
fn a_display_buffer_keeps_its_layout_while_its_memory_is_another_target() {
    use agcdrv::gpu::agc::surface::Surfaces;
    use agcdrv::present::DisplayBufferDesc;
    let images = RenderedImages::default();
    let mut surfaces = Surfaces::new(&images);
    let desc = DisplayBufferDesc {
        address: COLOR_BASE,
        width: 256,
        height: 128,
        pixel_format: 0x8000_0000_2200_0000,
        ..DisplayBufferDesc::default()
    };
    let display = Rendered {
        host: SurfaceDesc { layers: 1, ..color_image().host },
        bytes: 2 * 65536,
        dcc: Some(TargetDcc { metadata: 0x50_8ea2_a000, max_uncompressed: 2, max_compressed: 0, pipe_aligned: true }),
    };
    let tenant = Rendered {
        host: SurfaceDesc { width: 128, height: 64, bytes_per_element: 8, ..display.host },
        bytes: 65536,
        dcc: None,
    };
    // Until the registry has held the buffer's own layout, there is only the tenant's.
    images.note(COLOR_BASE, tenant);
    assert_eq!(surfaces.display_source(desc).unwrap().image, None);
    images.note(COLOR_BASE, display);
    let shown = surfaces.display_source(desc).unwrap().image;
    assert!(shown.is_some());
    images.note(COLOR_BASE, tenant);
    let source = surfaces.display_source(desc).unwrap();
    assert!(!source.in_guest);
    assert_eq!(source.image, shown);
    // Unmapped memory is no render target, and what was kept of it goes with it.
    images.forget(GuestRange::new(COLOR_BASE, 1));
    assert!(surfaces.display_source(desc).unwrap().in_guest);
    images.note(COLOR_BASE, tenant);
    assert_eq!(surfaces.display_source(desc).unwrap().image, None);
}

#[test]
fn caller_tables_register_color_slots_in_host_layout() {
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let second = COLOR_BASE + (1 << 20);
    let guest = [color_table(0, COLOR_BASE), color_table(7, second)].concat();
    let packet = record(&tables, Context, &guest);
    let usage = tables.copy_usage();
    for base in [COLOR_BASE, second] {
        assert_eq!(images.get(base), Some(color_image()));
        assert_eq!(images.get(va::mirror(base)), None);
        assert_eq!(images.get(base | (u64::from(XOR) << 8)), None);
    }
    assert_eq!(images.generation(), 2);
    assert_eq!(record(&tables, Context, &guest), packet);
    assert_eq!(images.generation(), 2, "a layout that is already registered changes nothing");

    images.forget(GuestRange::new(second, 1));
    assert_eq!(record(&tables, Context, &guest), packet);
    assert_eq!(tables.copy_usage(), usage);
    assert_eq!(images.get(second), Some(color_image()));
    assert_eq!(images.generation(), 4);

    #[cfg(all(feature = "wddm", target_os = "windows"))]
    {
        use agcdrv::amd::surface::tiling::SurfaceLayout;
        use agcdrv::gpu::agc::surface::Surfaces;
        use agcdrv::present::DisplayBufferDesc;

        let mut surfaces = Surfaces::new(&images);
        let desc = DisplayBufferDesc {
            address: COLOR_BASE,
            width: 256,
            height: 128,
            pixel_format: 0x8000_0000_2200_0000,
            ..DisplayBufferDesc::default()
        };
        let source = surfaces.display_source(desc).unwrap();
        assert!(!source.in_guest);
        assert_eq!(source.address, va::mirror(COLOR_BASE));
        let layout = SurfaceLayout::host(&color_image().host).unwrap();
        for (x, y) in [(0, 0), (17, 125), (128, 0), (255, 127)] {
            assert_eq!(
                source.layout.offset(x, y),
                layout.element_offset(x, y, 0, 0).unwrap()
            );
        }
        images.forget(GuestRange::new(COLOR_BASE, 1));
        assert!(surfaces.display_source(desc).unwrap().in_guest);
    }
}

#[test]
fn state_buffer_registers_depth_and_stencil_planes() {
    use gfx10::*;
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let patcher = Patcher::new(&tables);
    let read_depth = DEPTH_BASE + 0x10_0000;
    let mut chunk = [
        cx(DB_DEPTH_VIEW::OFFSET, DB_DEPTH_VIEW::SLICE_MAX.put(1)),
        cx(
            DB_DEPTH_SIZE_XY::OFFSET,
            DB_DEPTH_SIZE_XY::X_MAX.put(255) | DB_DEPTH_SIZE_XY::Y_MAX.put(255),
        ),
        cx(
            DB_Z_INFO::OFFSET,
            DB_Z_INFO::FORMAT.put(3) | DB_Z_INFO::SW_MODE.put(SW_64KB_Z_X),
        ),
        cx(
            DB_STENCIL_INFO::OFFSET,
            DB_STENCIL_INFO::FORMAT.put(1) | DB_STENCIL_INFO::SW_MODE.put(SW_64KB_Z_X),
        ),
        cx(DB_Z_READ_BASE::OFFSET, (read_depth >> 8) as u32),
        cx(DB_Z_READ_BASE_HI::OFFSET, (read_depth >> 40) as u32),
        cx(DB_Z_WRITE_BASE::OFFSET, (DEPTH_BASE >> 8) as u32),
        cx(DB_Z_WRITE_BASE_HI::OFFSET, (DEPTH_BASE >> 40) as u32),
        cx(DB_STENCIL_WRITE_BASE::OFFSET, (STENCIL_BASE >> 8) as u32),
        cx(
            DB_STENCIL_WRITE_BASE_HI::OFFSET,
            (STENCIL_BASE >> 40) as u32,
        ),
    ];
    let mut packet = [0; CONTEXT_LOAD];
    // SAFETY: the packet reserves a count-zero LOAD for the exclusively owned chunk. All
    // pairs in the append are initialized.
    unsafe {
        tables
            .write(Context, chunk.as_mut_ptr() as u64, 0, &mut packet)
            .unwrap();
        patcher
            .indirect_add_registers(&mut packet, Context, chunk.len() as u32)
            .unwrap();
    }
    let host = SurfaceDesc {
        swizzle_mode: SW_64KB_Z_X,
        width: 256,
        height: 256,
        depth: 1,
        layers: 2,
        mip_levels: 1,
        bytes_per_element: 4,
        ..SurfaceDesc::default()
    };
    let depth = Rendered {
        host,
        bytes: 8 * 65536, dcc: None
    };
    let stencil = Rendered {
        host: SurfaceDesc {
            bytes_per_element: 1,
            ..host
        },
        bytes: 2 * 65536, dcc: None
    };
    assert_eq!(images.get(DEPTH_BASE), Some(depth));
    assert_eq!(images.get(read_depth), Some(depth));
    assert_eq!(images.get(STENCIL_BASE), Some(stencil));
    assert_eq!(images.generation(), 3);
    assert_eq!(
        chunk[7].value, 1,
        "the appended high address was converted in place"
    );
}

/// The host cannot place a depth plane the way this guest mode does: its memory keeps the
/// guest layout, and the registry reports nothing.
#[test]
fn a_depth_binding_with_different_host_placement_is_skipped() {
    use gfx10::*;
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let depth = [
        cx(
            DB_Z_INFO::OFFSET,
            DB_Z_INFO::FORMAT.put(3) | DB_Z_INFO::SW_MODE.put(SW_4KB_D),
        ),
        cx(DB_DEPTH_VIEW::OFFSET, 0),
        cx(
            DB_DEPTH_SIZE_XY::OFFSET,
            DB_DEPTH_SIZE_XY::X_MAX.put(255) | DB_DEPTH_SIZE_XY::Y_MAX.put(255),
        ),
        cx(DB_Z_WRITE_BASE::OFFSET, (DEPTH_BASE >> 8) as u32),
        cx(DB_Z_WRITE_BASE_HI::OFFSET, (DEPTH_BASE >> 40) as u32),
    ];
    record(&tables, Context, &depth);
    assert_eq!(images.generation(), 0);
    assert!(images.is_empty());
}

/// The SDK copies a recorded LOAD (memcpy) and appends through the copy: the host packet holds
/// nothing that depends on where it lies, and the appended pairs complete the group.
/// The host renders with the title's DCC (D112): the registers of a target that has it turn it
/// on in FDCC_CONTROL, by a read-modify-write after the table, and name the metadata where the
/// title put it, in a caller's table and in a StateBuffer chunk converted where it lies.
#[test]
fn a_target_with_dcc_keeps_its_metadata_on_the_host() {
    use gfx10::{CB_COLOR0_DCC_BASE, CB_COLOR0_DCC_BASE_EXT, CB_COLOR0_DCC_CONTROL, CB_COLOR0_INFO};
    use gfx115::CB_COLOR0_FDCC_CONTROL as fdcc;
    const METADATA: u64 = 0x50_8ea2_a000;
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let mut guest = color_table(0, COLOR_BASE);
    for pair in &mut guest {
        pair.value = match pair.offset {
            at if at == dword(Context, CB_COLOR0_INFO::OFFSET) => pair.value | CB_COLOR0_INFO::DCC_ENABLE.put(1),
            at if at == dword(Context, CB_COLOR0_DCC_CONTROL::OFFSET) => {
                CB_COLOR0_DCC_CONTROL::MAX_UNCOMPRESSED_BLOCK_SIZE.put(2) | CB_COLOR0_DCC_CONTROL::INDEPENDENT_64B_BLOCKS.put(1)
            }
            // The PS5's pipe/bank XOR sits in the low bits of the metadata address too.
            at if at == dword(Context, CB_COLOR0_DCC_BASE::OFFSET) => (METADATA >> 8) as u32 | (XOR & 0xf),
            at if at == dword(Context, CB_COLOR0_DCC_BASE_EXT::OFFSET) => (METADATA >> 40) as u32,
            _ => pair.value,
        };
    }
    let host = |pairs: &[ShaderRegister], byte_offset: u32| {
        pairs.iter().rev().find(|pair| pair.offset == dword(Context, byte_offset)).map(|pair| pair.value)
    };
    let control = fdcc::MAX_UNCOMPRESSED_BLOCK_SIZE.put(2) | fdcc::INDEPENDENT_64B_BLOCKS.put(1) | fdcc::DISABLE_CONSTANT_ENCODE_REG.put(1)
        | fdcc::FDCC_ENABLE.put(1) | fdcc::ENABLE_MAX_COMP_FRAG_OVERRIDE.put(1);
    // The table has the slot's INFO, ATTRIB and DCC_CONTROL: every bit the three decide.
    const DECIDED: u32 = 0x000c_07fc | 1 << 22 | 1 << 23 | 1 << 26 | 7 << 27;
    let check = |pairs: &[ShaderRegister], packet: &[u32]| {
        assert_eq!(host(pairs, fdcc::OFFSET), None, "the table has no FDCC_CONTROL write of its own");
        assert_eq!(companions(packet), [[dword(Context, fdcc::OFFSET), DECIDED, control]]);
        assert_eq!(host(pairs, CB_COLOR0_DCC_BASE::OFFSET), Some((METADATA >> 8) as u32));
        assert_eq!(host(pairs, CB_COLOR0_DCC_BASE_EXT::OFFSET), Some((METADATA >> 40) as u32));
    };

    let packet = record(&tables, Context, &guest);
    check(&memory.stored(super::table_address(&packet)), &packet);
    // The registry says how the target is compressed, for whatever reads it afterwards.
    let dcc = TargetDcc { metadata: METADATA, max_uncompressed: 2, max_compressed: 0, pipe_aligned: false };
    assert_eq!(images.get(COLOR_BASE).and_then(|image| image.dcc), Some(dcc));

    let mut chunk = guest;
    let mut packet = [0; CONTEXT_LOAD];
    let patcher = Patcher::new(&tables);
    // SAFETY: the packet reserves a count-zero LOAD for the exclusively owned chunk, whose
    // pairs are all initialized.
    unsafe {
        tables.write(Context, chunk.as_mut_ptr() as u64, 0, &mut packet).unwrap();
        patcher.indirect_add_registers(&mut packet, Context, chunk.len() as u32).unwrap();
    }
    check(&chunk, &packet);
}

/// A title that filters its writes sends a colour slot's registers one at a time (the SDK's
/// `FilteredStateBuffer`; Ghost of Yotei binds a display buffer by its addresses and DCC_CONTROL
/// alone). gfx11 has in one register, FDCC_CONTROL, what the PS5 has in the slot's DCC_CONTROL,
/// INFO and ATTRIB: a table writes the bits its own registers decide and leaves the others as
/// the GPU has them, whatever the recording thread wrote before (D112).
#[test]
fn a_slot_s_registers_one_at_a_time_write_the_bits_each_decides() {
    use gfx10::{CB_COLOR0_ATTRIB as attrib, CB_COLOR0_DCC_CONTROL as control, CB_COLOR0_INFO as info};
    use gfx115::CB_COLOR0_FDCC_CONTROL as fdcc;
    const OF_CONTROL: u32 = 0x000c_07fc;
    const OF_INFO: u32 = 1 << 22 | 1 << 23 | 1 << 26;
    const OF_ATTRIB: u32 = 7 << 27;
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let slot = |byte_offset: u32, slot: u32| dword(Context, byte_offset) + 15 * slot;
    let register = slot(fdcc::OFFSET, 5);
    // The title asks for clear colours written to the register gfx11 does not have.
    let fields = control::MAX_UNCOMPRESSED_BLOCK_SIZE.put(2) | control::MAX_COMPRESSED_BLOCK_SIZE.put(2)
        | control::ENABLE_CONSTANT_ENCODE_REG_WRITE.put(1);
    let host_fields = fdcc::MAX_UNCOMPRESSED_BLOCK_SIZE.put(2) | fdcc::MAX_COMPRESSED_BLOCK_SIZE.put(2)
        | fdcc::DISABLE_CONSTANT_ENCODE_REG.put(1);
    let enable = fdcc::FDCC_ENABLE.put(1) | fdcc::ENABLE_MAX_COMP_FRAG_OVERRIDE.put(1);
    let enabled = info::FORMAT.put(10) | info::DCC_ENABLE.put(1);

    // The INFO alone turns the slot's DCC on or off.
    let packet = record(&tables, Context, &[pair(slot(info::OFFSET, 5), enabled)]);
    assert_eq!(companions(&packet), [[register, OF_INFO, enable]]);
    let packet = record(&tables, Context, &[pair(slot(info::OFFSET, 5), info::FORMAT.put(10))]);
    assert_eq!(companions(&packet), [[register, OF_INFO, 0]]);
    // The DCC_CONTROL alone gives the fields, and the table has no write that would clear the enable.
    let packet = record(&tables, Context, &[pair(slot(control::OFFSET, 5), fields)]);
    assert_eq!(companions(&packet), [[register, OF_CONTROL, host_fields]]);
    assert!(memory.stored(super::table_address(&packet)).iter().all(|pair| pair.offset != register));
    // The ATTRIB alone names the compressed fragments of four samples.
    let samples = attrib::NUM_SAMPLES.put(2) | attrib::NUM_FRAGMENTS.put(2);
    let packet = record(&tables, Context, &[pair(slot(attrib::OFFSET, 5), samples)]);
    assert_eq!(companions(&packet), [[register, OF_ATTRIB, fdcc::MAX_COMP_FRAGS.put(1)]]);
    // Two slots in one table: one write each, in slot order.
    let packet = record(&tables, Context, &[pair(slot(info::OFFSET, 5), enabled), pair(slot(control::OFFSET, 2), fields)]);
    assert_eq!(companions(&packet), [[slot(fdcc::OFFSET, 2), OF_CONTROL, host_fields], [register, OF_INFO, enable]]);

    // A StateBuffer that gets a slot's registers in separate appends ends with one write of
    // all their bits, the later append deciding the bits both have.
    let mut chunk = [
        pair(slot(control::OFFSET, 5), fields),
        pair(slot(info::OFFSET, 5), info::FORMAT.put(10)),
        pair(slot(info::OFFSET, 5), enabled),
    ];
    let mut packet = [0; CONTEXT_LOAD];
    let patcher = Patcher::new(&tables);
    // SAFETY: the packet reserves a count-zero LOAD for the exclusively owned chunk, whose
    // pairs are all initialized.
    unsafe {
        tables.write(Context, chunk.as_mut_ptr() as u64, 0, &mut packet).unwrap();
        assert_eq!(companions(&packet), [[0; 3]; 0]);
        patcher.indirect_add_registers(&mut packet, Context, 2).unwrap();
        assert_eq!(companions(&packet), [[register, OF_CONTROL | OF_INFO, host_fields]]);
        patcher.indirect_add_registers(&mut packet, Context, 1).unwrap();
    }
    assert_eq!(companions(&packet), [[register, OF_CONTROL | OF_INFO, host_fields | enable]]);
}

#[test]
fn a_copied_state_buffer_registers_what_it_appends() {
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let mut chunk = color_table(0, COLOR_BASE);
    let mut original = [0; CONTEXT_LOAD];
    let patcher = Patcher::new(&tables);
    // SAFETY: each append owns the initialized tail; the old pairs are already host encoded.
    unsafe {
        tables
            .write(Context, chunk.as_mut_ptr() as u64, 0, &mut original)
            .unwrap();
        patcher
            .indirect_add_registers(&mut original, Context, 5)
            .unwrap();
    }
    assert!(images.is_empty());
    let mut copied = original;
    unsafe { patcher.indirect_add_registers(&mut copied, Context, (chunk.len() - 5) as u32) }
        .unwrap();
    assert_eq!(images.get(COLOR_BASE), Some(color_image()));
}

#[test]
#[ignore = "D101: interleaved StateBuffer appends lose the guest layout prefix during in-place conversion"]
fn interleaved_state_buffers_register_their_own_layouts() {
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let patcher = Patcher::new(&tables);
    let second = COLOR_BASE + (1 << 20);
    let mut a = color_table(0, COLOR_BASE);
    let mut b = color_table(0, second);
    let mut load_a = [0; CONTEXT_LOAD];
    let mut load_b = [0; CONTEXT_LOAD];
    // Both LOADs use the same color slot. A's consumed prefix is already host PM4 data
    // when recording returns to it, and its command may have moved in the meantime.
    unsafe {
        tables.write(Context, a.as_mut_ptr() as u64, 0, &mut load_a).unwrap();
        patcher.indirect_add_registers(&mut load_a, Context, 5).unwrap();
        tables.write(Context, b.as_mut_ptr() as u64, 0, &mut load_b).unwrap();
        patcher.indirect_add_registers(&mut load_b, Context, b.len() as u32).unwrap();
        let mut relocated = load_a;
        patcher.indirect_add_registers(&mut relocated, Context, a.len() as u32 - 5).unwrap();
    }
    assert_eq!(images.get(second), Some(color_image()));
    assert_eq!(images.get(COLOR_BASE), Some(color_image()));
}

#[test]
fn context_table_conversion_cost() {
    const ITERATIONS: usize = 30_000;
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let patcher = Patcher::new(&tables);
    let color = color_table(0, COLOR_BASE);
    let mut without_base = color;
    without_base[0] = color[1];

    let measure = |source: &[ShaderRegister; 16]| {
        let mut chunk = *source;
        let mut empty = [0; CONTEXT_LOAD];
        // SAFETY: a zero-count packet does not read any pairs.
        unsafe {
            tables
                .write(Context, chunk.as_mut_ptr() as u64, 0, &mut empty)
                .unwrap()
        };
        let start = Instant::now();
        for _ in 0..ITERATIONS {
            chunk.copy_from_slice(black_box(source));
            let mut packet = empty;
            // SAFETY: the loop just initialized this exclusively owned StateBuffer tail.
            unsafe {
                patcher
                    .indirect_add_registers(&mut packet, Context, chunk.len() as u32)
                    .unwrap()
            };
            black_box((&packet, &chunk));
        }
        start.elapsed().as_secs_f64() * 1e9 / ITERATIONS as f64
    };
    let without = measure(&without_base);
    assert_eq!(images.generation(), 0);
    let with = measure(&color);
    record(&tables, Context, &color);
    assert_eq!(images.generation(), 1);
    assert_eq!(images.get(COLOR_BASE), Some(color_image()));
    println!("WP5-A StateBuffer 16-pair conversion took {without:.1} ns without a target and {with:.1} ns with one colour target");
}

#[test]
fn gfx12_rendered_color_keeps_all_addr3_xor_bits() {
    use agcdrv::agc::cmd::HostGeneration::Gfx12;
    let consts = agcdrv::agc::cmd::DeviceConstants { host: Gfx12, shader_engines: 4, ..constants() };
    let memory = Memory::default();
    let images = RenderedImages::for_host(Gfx12);
    let tables = TableConverter::new(&consts, &memory, &images);
    let pairs = color_table(0, COLOR_BASE);
    write(&tables, Op::SetRegisterPairs { bank: Context, pairs: &pairs });
    let color = images.get(COLOR_BASE).unwrap();
    assert_eq!(color.host.swizzle_mode, 3);
    assert_eq!(color.host.pipe_bank_xor, XOR);
    assert_eq!(color.bytes, 256 * 128 * 4 * 2);
    assert_eq!(color.dcc, None);
}
