//! Direct register encoding against the generated gfx11.5 and gfx12 maps.

use agcdrv::agc::{
    cmd::{
        regs::{Converted, RegisterConverter, RunWriter},
        DeviceConstants, HostGeneration,
    },
    ShaderRegister,
};
use agcdrv::amd::defs::{
    gfx10 as guest, gfx115 as host, gfx12,
    host_map::{Bank, Class, Rule},
};
use agcdrv::ir::RegisterBank::{self, Context, Shader, UserConfig};
use agcdrv::ErrorKind;

const VALUE: u32 = 0x1234_5678;
const NOP: [u32; 3] = [0xc001_1000, 0, 0];

fn constants(host: HostGeneration) -> DeviceConstants {
    DeviceConstants {
        host,
        shader_engines: 2,
        null_pixel_program: 0x0000_1234_5678_9a00,
        graphics_tmpring_size: 0x0014_0001,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::new([]),
    }
}

const fn dword(bank: RegisterBank, byte_offset: u32) -> u32 {
    byte_offset / 4 - bank.base()
}

fn write(bank: RegisterBank, dword: u32, value: u32) -> Converted {
    Converted::Write { bank, dword, value, index: 0 }
}

#[test]
fn register_classes() {
    let consts = constants(HostGeneration::Gfx115);
    let map = consts.host.register_map();
    let converter = RegisterConverter::new(&consts);

    // SPI_SHADER_USER_DATA_PS_0, the merged GS user-data pointer, and PS RSRC1.
    for (class, guest, host) in [(Class::Pass, 0xc, 0xc), (Class::Move, 0x82, 0x88), (Class::Object, 0xa, 0xa)] {
        assert_eq!(map.get(Bank::Shader, guest).unwrap().class(), class);
        assert_eq!(converter.convert(Shader, guest, VALUE).unwrap(), write(Shader, host, VALUE));
    }

    let stereo = dword(Context, guest::PA_STEREO_CNTL::OFFSET);
    let entry = map.get(Bank::Context, stereo).unwrap();
    assert_eq!(entry.class(), Class::Field);
    assert!(matches!(entry.rule(), Rule::Program(_)));
    assert_eq!(converter.convert(Context, stereo, u32::MAX).unwrap(), write(Context, stereo, 0x007f_0ffe));

    // The host keeps the title's HTILE at its guest address (D111): the base passes, and the
    // surface register is radv's (the whole cache, pipe aligned) with the title's
    // DST_OUTSIDE_ZERO_TO_ONE.
    let htile = dword(Context, guest::DB_HTILE_DATA_BASE::OFFSET);
    assert_eq!(map.get(Bank::Context, htile).unwrap().class(), Class::Pass);
    assert_eq!(converter.convert(Context, htile, VALUE).unwrap(), write(Context, htile, VALUE));
    let surface = dword(Context, guest::DB_HTILE_SURFACE::OFFSET);
    assert_eq!(converter.convert(Context, surface, u32::MAX).unwrap(), write(Context, surface, 0x0005_0002));
    assert_eq!(converter.convert(Context, surface, 0).unwrap(), write(Context, surface, 0x0004_0002));

    // And its DCC (D112): the metadata address without the PS5's pipe/bank XOR in its low bits.
    let dcc = dword(Context, guest::CB_COLOR0_DCC_BASE::OFFSET);
    assert_eq!(converter.convert(Context, dcc, VALUE).unwrap(), write(Context, dcc, VALUE & !0xf));
    let dcc_high = dword(Context, guest::CB_COLOR0_DCC_BASE_EXT::OFFSET);
    assert_eq!(converter.convert(Context, dcc_high, 0x50).unwrap(), write(Context, dcc_high, 0x50));

    // gfx11 has no CMASK, FMASK or clear colour register.
    let cmask = dword(Context, guest::CB_COLOR0_CMASK::OFFSET);
    assert_eq!(converter.convert(Context, cmask, VALUE).unwrap(), Converted::Discard);

    let sh_nop = 0x280;
    assert_eq!(map.get(Bank::Shader, sh_nop).unwrap().class(), Class::Drop);
    assert_eq!(converter.convert(Shader, sh_nop, VALUE).unwrap(), Converted::Discard);

    let gradients = 0x383;
    assert_eq!(map.get(Bank::UserConfig, gradients).unwrap().class(), Class::Reject);
    assert_eq!(converter.convert(UserConfig, gradients, 0x4000_0040).unwrap(), Converted::Discard);
    assert_eq!(converter.convert(UserConfig, gradients, 0).unwrap_err().kind, ErrorKind::Unsupported);
}

#[test]
fn gfx115_context_hooks() {
    let consts = constants(HostGeneration::Gfx115);
    let converter = RegisterConverter::new(&consts);
    for (register, input, expected) in [
        // The clear, resummarize and decompress bits stay; PS_INVOKE_DISABLE moves up.
        (guest::DB_RENDER_CONTROL::OFFSET, 0x3013, 0x5013),
        (guest::DB_COUNT_CONTROL::OFFSET, 7, 6),
        (guest::DB_RENDER_OVERRIDE::OFFSET, 0x8001, 1),
        (guest::DB_SHADER_CONTROL::OFFSET, 0x0033_0081, 0x0e01_0001),
        (guest::PA_SU_HARDWARE_SCREEN_OFFSET::OFFSET, 0x0103_0105, 0x0102_0104),
        (guest::SPI_PS_INPUT_CNTL_0::OFFSET, 0x0006_1c05, 0x0006_0405),
        (guest::SPI_PS_IN_CONTROL::OFFSET, 0xf0c3, 0x8003),
        // A DCC decompress pass is one on the host; a fast clear eliminate draws nothing.
        (guest::CB_COLOR_CONTROL::OFFSET, 0x00cc_0069, 0x00cc_0039),
        (guest::CB_COLOR_CONTROL::OFFSET, 0x00cc_0029, 0x00cc_0009),
        (guest::PA_SC_SHADER_CONTROL::OFFSET, 0xf, 3),
        (guest::PA_CL_VS_OUT_CNTL::OFFSET, 0x0600_0021, 0x21),
        (guest::PA_SU_LINE_STIPPLE_CNTL::OFFSET, 0x13, 3),
        (guest::PA_SC_MODE_CNTL_0::OFFSET, 0x13, 3),
        (guest::VGT_DRAW_PAYLOAD_CNTL::OFFSET, 7, 2),
        (guest::VGT_TF_PARAM::OFFSET, 0x0018_0333, 0x33),
        (guest::CB_COLOR0_INFO::OFFSET, 0x1000_6245, 0x211),
        (guest::CB_COLOR0_ATTRIB::OFFSET, 0x000b_8000, 0x17),
        // The fields; constants are encoded without the clear colour register gfx11 lacks.
        (guest::CB_COLOR0_DCC_CONTROL::OFFSET, 0x0018_0303, 0x0004_0700),
        (guest::PA_CL_NGG_CNTL::OFFSET, 3, 0x7b),
        (guest::GE_MAX_OUTPUT_PER_SUBGROUP::OFFSET, 0, 128),
        (guest::GE_NGG_SUBGRP_CNTL::OFFSET, 0x200, 0x201),
        (guest::SPI_SHADER_POS_FORMAT::OFFSET, 0x50, 0x54),
        (guest::VGT_SHADER_STAGES_EN::OFFSET, 0x0080_2200, 0x0001_2010),
        // BOTH_SRC_ALPHA on RGB forces the opposite destination factor. Alpha enums move.
        (guest::CB_BLEND0_CONTROL::OFFSET, 0x7410_010b, 0x720e_0504),
        // A larger guest stride is preserved: 192 KiB per wave on each of two engines.
        (guest::SPI_TMPRING_SIZE::OFFSET, 0x000c_0040, 0x0030_0020),
        // A smaller guest stride keeps the translator's minimum.
        (guest::SPI_TMPRING_SIZE::OFFSET, 0, 0x0014_0001),
    ] {
        let at = dword(Context, register);
        let entry = consts.host.register_map().get(Bank::Context, at).unwrap();
        assert!(matches!(entry.rule(), Rule::Hook(_)), "register byte offset {register:#x}");
        assert_eq!(converter.convert(Context, at, input).unwrap(), write(Context, at, expected), "{register:#x}");
    }

    let stages = dword(Context, guest::VGT_SHADER_STAGES_EN::OFFSET);
    assert_eq!(converter.convert(Context, stages, 0).unwrap(), Converted::Discard);
    assert!(converter.convert(Context, stages, 1).is_err());

    let primitive = dword(Context, guest::VGT_GS_OUT_PRIM_TYPE::OFFSET);
    let target = dword(UserConfig, host::VGT_GS_OUT_PRIM_TYPE::OFFSET);
    assert_eq!(converter.convert(Context, primitive, 0x43).unwrap(), write(UserConfig, target, 3));
}

#[test]
fn scratch_program_and_uconfig_hooks() {
    let consts = constants(HostGeneration::Gfx115);
    let converter = RegisterConverter::new(&consts);
    for (bank, register, guest, host) in [
        (Shader, guest::COMPUTE_TMPRING_SIZE::OFFSET, 0x3005, 0xc003),
        // 32 KiB/wave in a 16 MiB backing, divided between two shader engines.
        (Shader, guest::COMPUTE_TMPRING_SIZE::OFFSET, 0x20400, 0x80100),
        (Shader, guest::SPI_SHADER_PGM_LO_PS::OFFSET, 0, 0x3456_789a),
        (Shader, guest::SPI_SHADER_PGM_HI_PS::OFFSET, 0, 0x12),
        (Shader, guest::SPI_SHADER_PGM_HI_PS::OFFSET, 3, 3),
        (UserConfig, guest::VGT_TF_RING_SIZE::OFFSET, 17, 8),
        (UserConfig, guest::VGT_HS_OFFCHIP_PARAM::OFFSET, 0x407, 0x803),
        (UserConfig, guest::GE_MULTI_PRIM_IB_RESET_EN::OFFSET, 1, 5),
    ] {
        let at = dword(bank, register);
        assert_eq!(converter.convert(bank, at, guest).unwrap(), write(bank, at, host), "{register:#x}");
    }
}

#[test]
fn surface_addresses_and_modes() {
    let consts = constants(HostGeneration::Gfx115);
    let converter = RegisterConverter::new(&consts);

    let base = dword(Context, guest::CB_COLOR0_BASE::OFFSET);
    assert_eq!(converter.convert(Context, base, VALUE).unwrap(), write(Context, base, VALUE));
    let high = dword(Context, guest::CB_COLOR0_BASE_EXT::OFFSET);
    assert_eq!(converter.convert(Context, high, 0x10).unwrap(), write(Context, high, 0x11));

    use guest::CB_COLOR0_ATTRIB3 as source;
    use host::CB_COLOR0_ATTRIB3 as target;
    let attrib3 = dword(Context, source::OFFSET);
    // D81 maps 4KB_Z (4) to 4KB_D (6) for 2D colour surfaces.
    let keep = source::MIP0_DEPTH.put(5) | source::RESOURCE_TYPE.put(1) | source::DCC_PIPE_ALIGNED.put(1);
    let input = keep | source::COLOR_SW_MODE.put(4) | source::FMASK_SW_MODE.put(7) | source::RESOURCE_LEVEL.put(2);
    assert_eq!(
        converter.convert(Context, attrib3, input).unwrap(),
        write(Context, attrib3, keep | target::COLOR_SW_MODE.put(6)),
    );

    // The HTILE fields (TILE_SURFACE_ENABLE, the plane count, ALLOW_EXPCLEAR) are the title's;
    // gfx11 iterates every depth and stencil surface in 256-byte blocks.
    const ITERATE_256: u32 = 1 << 20;
    let depth = dword(Context, guest::DB_Z_INFO::OFFSET);
    assert_eq!(converter.convert(Context, depth, 0x2000_0082).unwrap(), write(Context, depth, 0x2000_0182 | ITERATE_256));
    assert_eq!(converter.convert(Context, depth, 0xaa91_0882).unwrap(), write(Context, depth, 0xaa91_0982 | ITERATE_256));
    assert_eq!(converter.convert(Context, depth, 0).unwrap(), write(Context, depth, 0xc | ITERATE_256));
    // TILE_STENCIL_DISABLE is the title's.
    let stencil = dword(Context, guest::DB_STENCIL_INFO::OFFSET);
    assert_eq!(converter.convert(Context, stencil, 0x51).unwrap(), write(Context, stencil, 0x181 | ITERATE_256));
    assert_eq!(converter.convert(Context, stencil, 0x2000_0051).unwrap(), write(Context, stencil, 0x2000_0181 | ITERATE_256));
    assert_eq!(converter.convert(Context, stencil, 0).unwrap(), write(Context, stencil, ITERATE_256));
}

#[test]
fn gfx12_only_hooks_and_depth_control() {
    let consts = constants(HostGeneration::Gfx12);
    let converter = RegisterConverter::new(&consts);

    let scissor = dword(Context, guest::PA_SC_WINDOW_SCISSOR_TL::OFFSET);
    assert_eq!(converter.convert(Context, scissor, 0x8001_0002).unwrap(), write(Context, scissor, 0x0001_0002));

    let gs_instances = dword(Context, guest::VGT_GS_INSTANCE_CNT::OFFSET);
    let target = dword(Context, gfx12::VGT_GS_INSTANCE_CNT::OFFSET);
    assert_eq!(converter.convert(Context, gs_instances, 0xfd).unwrap(), write(Context, target, 0xfd));
    assert_eq!(converter.convert(Context, gs_instances, 0x101).unwrap_err().kind, ErrorKind::Unsupported);

    let render_control = dword(Context, guest::DB_RENDER_CONTROL::OFFSET);
    assert_eq!(consts.host.register_map().get(Bank::Context, render_control).unwrap().class(), Class::Field);
    assert_eq!(converter.convert(Context, render_control, 0x2013).unwrap(), write(Context, 0, 0x4002));
    assert_eq!(converter.convert(Context, render_control, 4).unwrap_err().kind, ErrorKind::Unsupported);
}

#[test]
fn indexed_uconfig_writes() {
    let consts = constants(HostGeneration::Gfx115);
    let converter = RegisterConverter::new(&consts);
    let writer = RunWriter::new(&consts);

    for (register, value, host_value, index) in
        [(guest::VGT_PRIMITIVE_TYPE::OFFSET, 7, 17, 1), (guest::VGT_INDEX_TYPE::OFFSET, 0xffff_0001, 1, 2)]
    {
        let at = dword(UserConfig, register);
        assert_eq!(
            converter.convert(UserConfig, at, value).unwrap(),
            Converted::Write { bank: UserConfig, dword: at, value: host_value, index },
        );
        let expected = [0xc001_7a00, (u32::from(index) << 28) | at, host_value];
        let mut out = [0; 3];
        writer.single(UserConfig, at, value, &mut out).unwrap();
        assert_eq!(out, expected);
        assert_eq!(writer.range_size(UserConfig, at, 1).unwrap(), 3);
        writer.range(UserConfig, at, Some(&[value]), &mut out).unwrap();
        assert_eq!(out, expected);
    }
}

#[test]
fn single_set_and_discard() {
    let consts = constants(HostGeneration::Gfx115);
    let writer = RunWriter::new(&consts);
    let mut out = [u32::MAX; 3];

    writer.single(Context, 2, VALUE, &mut out).unwrap();
    assert_eq!(out, [0xc001_6900, 2, VALUE]);
    writer.single(UserConfig, 0x249, VALUE, &mut out).unwrap();
    assert_eq!(out, [0xc001_7900, 0x249, VALUE]);
    writer.single(Shader, 0x280, VALUE, &mut out).unwrap();
    assert_eq!(out, NOP);

    // The unsupported texture gradient value returns an error with a safe footprint.
    out.fill(u32::MAX);
    assert!(writer.single(UserConfig, 0x383, 0, &mut out).is_err());
    assert_eq!(out, NOP);
}

#[test]
fn ranges_use_one_segment_and_zero_host_holes() {
    let consts = constants(HostGeneration::Gfx115);
    let writer = RunWriter::new(&consts);
    let first = dword(Shader, guest::SPI_SHADER_USER_DATA_PS_0::OFFSET);
    let mut sh = [0; 5];
    assert_eq!(writer.range_size(Shader, first, 3).unwrap(), 5);
    writer.range(Shader, first, Some(&[1, 2, 3]), &mut sh).unwrap();
    assert_eq!(sh, [0xc003_7600, first, 1, 2, 3]);

    // VGT_OBJECT_ID is a DROP at a host hole, followed by GE_MIN_VTX_INDX.
    let hole = 0x248;
    assert!(consts.host.register_map().bank(Bank::UserConfig).holes.contains(hole));
    let mut uc = [0; 4];
    assert_eq!(writer.range_size(UserConfig, hole, 2).unwrap(), 4);
    writer.range(UserConfig, hole, Some(&[VALUE, 2]), &mut uc).unwrap();
    assert_eq!(uc, [0xc002_7900, hole, 0, 2]);
    assert!(writer.range(UserConfig, hole, None, &mut uc).is_err());

    let moved = dword(Shader, guest::SPI_SHADER_USER_DATA_ADDR_LO_GS::OFFSET);
    assert!(writer.range_size(Shader, moved, 3).is_err());
    assert!(writer.range(Shader, moved, Some(&[1, 2, 3]), &mut [0; 5]).is_err());
    assert!(writer.range_size(Context, 2, 1).is_err());
}

#[test]
fn late_fill_preserves_the_payload() {
    let consts = constants(HostGeneration::Gfx115);
    let writer = RunWriter::new(&consts);
    // This range starts with two OBJECT slots, then a PASS user-data slot.
    let first = dword(Shader, guest::SPI_SHADER_PGM_RSRC1_PS::OFFSET);
    let mut out = [0, 0, 0x1111, 0x2222, 0x3333];
    writer.range(Shader, first, None, &mut out).unwrap();
    assert_eq!(out, [0xc003_7600, first, 0x1111, 0x2222, 0x3333]);

    let program = dword(Shader, guest::SPI_SHADER_PGM_LO_PS::OFFSET);
    assert!(writer.range(Shader, program, None, &mut [0; 4]).is_err());
    let mut out = [0; 4];
    writer.range(Shader, program, Some(&[0, 0]), &mut out).unwrap();
    assert_eq!(out, [0xc002_7600, program, 0x3456_789a, 0x12]);
}

#[test]
fn merged_stage_pointer_pairs_move_together_and_support_late_fill() {
    for (host, hs, gs) in [(HostGeneration::Gfx115, 0x108, 0x088), (HostGeneration::Gfx12, 0x104, 0x084)] {
        let consts = constants(host);
        let writer = RunWriter::new(&consts);
        for (guest, target) in [(0x102, hs), (0x082, gs)] {
            let mut packet = [0, 0, 11, 12];
            assert_eq!(writer.range_size(Shader, guest, 2).unwrap(), 4);
            writer.range(Shader, guest, None, &mut packet).unwrap();
            assert_eq!(packet, [0xc002_7600, target, 11, 12]);
            writer.range(Shader, guest, Some(&[17, 18]), &mut packet).unwrap();
            assert_eq!(packet, [0xc002_7600, target, 17, 18]);
            assert!(writer.range_size(Shader, guest, 3).is_err());
        }
    }
}

#[test]
fn pairs_keep_order_and_three_dwords_each() {
    let consts = constants(HostGeneration::Gfx115);
    let writer = RunWriter::new(&consts);
    let pairs = [
        ShaderRegister { offset: 0x82, value: 10 },
        ShaderRegister { offset: 0x280, value: 20 },
        ShaderRegister { offset: 0xc, value: 30 },
    ];
    let mut out = [0; 9];
    writer.pairs(Shader, &pairs, &mut out).unwrap();
    assert_eq!(out, [0xc001_7600, 0x88, 10, 0xc001_1000, 0, 0, 0xc001_7600, 0xc, 30]);
}

/// gfx11 turns DCC on in CB_COLORn_FDCC_CONTROL; the PS5 says it in CB_COLORn_INFO, and the
/// sample count that picks the compressed fragments is in CB_COLORn_ATTRIB (D112).
#[test]
fn a_target_s_registers_turn_its_dcc_on_in_fdcc_control() {
    use guest::{CB_COLOR0_ATTRIB as attrib, CB_COLOR0_DCC_CONTROL as control, CB_COLOR0_INFO as info};
    let consts = constants(HostGeneration::Gfx115);
    let writer = RunWriter::new(&consts);
    let slot = |register: u32, slot: u32| dword(Context, register) + 15 * slot;
    let pair = |offset, value| ShaderRegister { offset, value };
    // 256-byte uncompressed blocks, independent 64- and 128-byte blocks, clear colours written out.
    let fields = control::MAX_UNCOMPRESSED_BLOCK_SIZE.put(2) | control::INDEPENDENT_64B_BLOCKS.put(1)
        | control::ENABLE_CONSTANT_ENCODE_REG_WRITE.put(1) | control::INDEPENDENT_128B_BLOCKS.put(1);
    let off = host::CB_COLOR0_FDCC_CONTROL::MAX_UNCOMPRESSED_BLOCK_SIZE.put(2) | host::CB_COLOR0_FDCC_CONTROL::INDEPENDENT_64B_BLOCKS.put(1)
        | host::CB_COLOR0_FDCC_CONTROL::DISABLE_CONSTANT_ENCODE_REG.put(1) | host::CB_COLOR0_FDCC_CONTROL::INDEPENDENT_128B_BLOCKS.put(1);
    let on = |many: u32| {
        use host::CB_COLOR0_FDCC_CONTROL as fdcc;
        fdcc::MAX_UNCOMPRESSED_BLOCK_SIZE.put(2) | fdcc::INDEPENDENT_64B_BLOCKS.put(1) | fdcc::INDEPENDENT_128B_BLOCKS.put(1)
            | fdcc::DISABLE_CONSTANT_ENCODE_REG.put(1) | fdcc::FDCC_ENABLE.put(1) | fdcc::ENABLE_MAX_COMP_FRAG_OVERRIDE.put(1) | fdcc::MAX_COMP_FRAGS.put(many)
    };
    let format = info::FORMAT.put(10);
    let pairs = [
        // Slot 1: DCC and four samples. Slot 2: DCC and one sample. Slot 3: no DCC.
        pair(slot(control::OFFSET, 1), fields),
        pair(slot(info::OFFSET, 1), format | info::DCC_ENABLE.put(1)),
        pair(slot(attrib::OFFSET, 1), attrib::NUM_SAMPLES.put(2) | attrib::NUM_FRAGMENTS.put(2)),
        pair(slot(info::OFFSET, 2), format | info::DCC_ENABLE.put(1)),
        pair(slot(control::OFFSET, 2), fields),
        pair(slot(info::OFFSET, 3), format),
        pair(slot(control::OFFSET, 3), fields),
    ];
    let mut out = [0; 21];
    writer.pairs(Context, &pairs, &mut out).unwrap();
    let written = |index: usize| (out[3 * index + 1], out[3 * index + 2]);
    assert_eq!(written(0), (slot(host::CB_COLOR0_FDCC_CONTROL::OFFSET, 1), on(1)));
    assert_eq!(written(4), (slot(host::CB_COLOR0_FDCC_CONTROL::OFFSET, 2), on(0)));
    assert_eq!(written(6), (slot(host::CB_COLOR0_FDCC_CONTROL::OFFSET, 3), off));
    // The INFO itself has no DCC bit on gfx11.
    assert_eq!(written(1), (slot(host::CB_COLOR0_INFO::OFFSET, 1), 10));

    // A DCC_CONTROL on its own does not say whether DCC is on: the host leaves it off.
    let mut alone = [0; 3];
    writer.pairs(Context, &pairs[..1], &mut alone).unwrap();
    assert_eq!(alone[2], off);
    writer.single(Context, slot(control::OFFSET, 1), fields, &mut alone).unwrap();
    assert_eq!(alone[2], off);
}

#[test]
fn register_list_metadata_is_not_part_of_the_register_number() {
    for host in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let consts = constants(host);
        let converter = RegisterConverter::new(&consts);
        assert_eq!(converter.convert(Shader, 0x1000_0000, 0).unwrap(), Converted::Discard);
        assert!(converter.convert(Shader, 0, 0).is_err(), "only the known SDK placeholder is discarded");
        for (bank, offset, value) in [(Shader, 0xc, VALUE),
            (Context, dword(Context, guest::DB_RENDER_CONTROL::OFFSET), 0x3013),
            (UserConfig, dword(UserConfig, guest::VGT_PRIMITIVE_TYPE::OFFSET), 3)] {
            let expected = converter.convert(bank, offset, value).unwrap();
            for index in 0..8 {
                assert_eq!(converter.convert(bank, offset | index << 28, value).unwrap(), expected);
            }
            for invalid in [0x8000_0000, 0x0001_0000] {
                assert!(converter.convert(bank, offset | invalid, value).is_err());
            }
        }
    }
}
