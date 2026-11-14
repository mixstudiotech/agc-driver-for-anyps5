//! SDK-visible primitive state stays gfx10; the recorded PM4 gets host geometry controls.

use agcdrv::agc::{
    abi::shader::{sceAgcCreatePrimState, Shader, ShaderSpecialRegs},
    cmd::{
        regs::{Converted, RegisterConverter, RunWriter},
        DeviceConstants, HostGeneration,
    },
    ShaderRegister,
};
use agcdrv::gpu::agc::fields;
use agcdrv::ir::RegisterBank::UserConfig;
use shader::TargetIsa;

fn constants(host: HostGeneration) -> DeviceConstants {
    DeviceConstants {
        host,
        shader_engines: 2,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Default::default(),
    }
}

#[test]
fn primitive_state_satisfies_sdk_reserved_bits_and_records_exact_host_groups() {
    // Two objects can have identical original GE_CNTL but different on-chip LDS contracts.
    for (guest, onchip) in [
        (0, 0),
        (0, 100 | (120 << 11) | (120 << 22)),
        (0, 90 | (110 << 11) | (110 << 22)),
        (0, 1 << 22), // Explicit on-chip counts of zero must not get a second fallback.
        (7 | (9 << 9) | (1 << 18), 100 | (120 << 11)),
        (64 | (96 << 9), 0),
    ] {
        let folded = fields::guest_ge_cntl(guest, onchip).unwrap();
        assert_eq!(
            folded & 0xfff8_0000,
            0,
            "UcGeCntl::init must accept the shader special"
        );
        assert_eq!(
            fields::guest_ge_cntl(folded, onchip).unwrap(),
            folded,
            "cached/fused shader publication is idempotent"
        );
        // SAFETY: shader ABI records contain only integers and nullable raw pointers.
        let mut specials: ShaderSpecialRegs = unsafe { std::mem::zeroed() };
        specials.ge_cntl = ShaderRegister {
            offset: 0x25b,
            value: folded,
        };
        specials.ge_user_vgpr_en = ShaderRegister {
            offset: 0x25c,
            value: 0,
        };
        specials.vgt_shader_stages_en = ShaderRegister {
            offset: 0x2d5,
            value: 0x20,
        };
        specials.vgt_gs_out_prim_type = ShaderRegister {
            offset: 0x29b,
            value: 2,
        };
        let mut shader: Shader = unsafe { std::mem::zeroed() };
        shader.kind = 2;
        shader.specials = &mut specials;
        let mut cx = [ShaderRegister {
            offset: 0,
            value: 0,
        }; 2];
        let mut uc = [ShaderRegister {
            offset: 0,
            value: 0,
        }; 3];
        // SAFETY: the shader/specials and the two complete destination arrays are live.
        assert_eq!(
            unsafe {
                sceAgcCreatePrimState(
                    cx.as_mut_ptr(),
                    uc.as_mut_ptr(),
                    std::ptr::null(),
                    &shader,
                    4,
                )
            },
            0
        );
        assert_eq!(uc[0], specials.ge_cntl);
        assert_eq!(uc[0].value & 0xfff8_0000, 0);
        for (host, target) in [
            (HostGeneration::Gfx115, TargetIsa::Gfx115),
            (HostGeneration::Gfx12, TargetIsa::Gfx12),
        ] {
            let consts = constants(host);
            let expected = fields::ge_cntl(target, guest, onchip).unwrap();
            let converter = RegisterConverter::new(&consts);
            let Converted::Write { value, .. } = converter
                .convert(UserConfig, uc[0].offset, uc[0].value)
                .unwrap()
            else {
                panic!("GE_CNTL was discarded");
            };
            assert_eq!(value, expected);
            let mut packet = [0; 3];
            RunWriter::new(&consts)
                .single(UserConfig, uc[0].offset, uc[0].value, &mut packet)
                .unwrap();
            assert_eq!(packet[2], expected);
            assert_eq!(
                uc[0].value, folded,
                "emission never mutates the guest primitive state"
            );
            if guest == 0 && onchip == 0 && host == HostGeneration::Gfx115 {
                assert_eq!(folded, 0x0001_0080);
                assert_eq!(
                    value, 0x1f81_0080,
                    "the measured graphics baseline stays on the GPU"
                );
            }
        }
    }
}

#[test]
fn onchip_group_overflow_rejects_instead_of_truncating_the_guest_lds_contract() {
    assert!(fields::guest_ge_cntl(0, 512).is_err());
    assert!(fields::guest_ge_cntl(0, 512 << 11).is_err());
    let a = fields::guest_ge_cntl(0, 100 | (120 << 11)).unwrap();
    let b = fields::guest_ge_cntl(0, 90 | (110 << 11)).unwrap();
    assert_ne!(
        a, b,
        "different on-chip groups must not collide in a value-keyed side table"
    );
}
