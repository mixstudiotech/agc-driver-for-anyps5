//! Compile the same guest programs as the device comparison, without opening a queue.
use super::kernels;
use shader::{CompileOptions, Compiler, RayUnit, ShaderInterface, ShaderStage, TargetIsa};

#[test]
fn gfx12_ray_kernels_use_the_ray_unit_and_wait_before_repairing_misses() {
    let target = TargetIsa::Gfx12;
    let compiler = Compiler::new(target);
    let interface = ShaderInterface {
        guest_pgm_rsrc2: Some(12 << 1),
        ..ShaderInterface::default()
    };
    for (name, guest, op) in [
        ("wide", kernels::WIDE, 0x1a),
        ("scattered", kernels::SCATTERED, 0x19),
        ("contiguous", kernels::CONTIGUOUS, 0x19),
        ("halves", kernels::HALVES, 0x19),
    ] {
        for wave in [32, 64] {
            let options = CompileOptions::new(target, ShaderStage::Compute, wave)
                .with_ray_unit(RayUnit::Host);
            let shader = compiler
                .compile_with_interface(guest, options, &interface)
                .unwrap();
            let code = &shader.code[..shader.program_words];
            // Each fixture has one three-word VIMAGE followed by s_wait_bvhcnt 0.
            let mut rays = code.iter().enumerate().filter_map(|(i, &word)| {
                (word & 0xffff_c000 == (0xd3c0_0000 | (op << 14))).then_some(i)
            });
            let at = rays
                .next()
                .unwrap_or_else(|| panic!("{name} wave{wave} {code:08x?}"));
            assert_eq!(rays.next(), None, "{name} wave{wave}");
            assert_eq!(code.get(at + 3), Some(&0xbfc3_0000), "{name} wave{wave}");
            if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
                println!("RAY_KERNEL {name} {wave} {at} {code:?}");
            }
        }
    }
}
