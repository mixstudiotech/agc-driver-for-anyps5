use shader::ir::{DescriptorSource, ResourceKind};
use shader::{CompileOptions, Compiler, ShaderArtifact, ShaderInterface, ShaderStage, TargetIsa};

mod converted;

#[test]
fn guest_address_alias_does_not_rewrite_host_report_memory() {
    let target = TargetIsa::Gfx115;
    let compiler = Compiler::new(target);
    for wave in [32, 64] {
        let options = CompileOptions::new(target, ShaderStage::Compute, wave);
        let interface = ShaderInterface { guest_pgm_rsrc2: Some(3 << 1),
            descriptor_lut: Some(0x200_0000_0000), image_reports: Some(0x200_0010_0000),
            ..Default::default() };
        let original = compiler.compile_with_interface(&FOUND, options, &interface).unwrap();
        let aliased = compiler.compile_with_interface(&FOUND, options,
            &ShaderInterface { low_address_alias: Some((2, 0x300)), ..interface }).unwrap();
        assert_eq!(original.code, aliased.code, "report addresses and live expansion registers are host-owned");
    }
}
#[cfg(all(windows, feature = "wddm"))]
mod gpu;

/// Reads an image whose T# it loads from the table in s[0:1] at the offset in s2: where the T#
/// lies is not known before the program runs.
const FOUND: [u32; 9] = [0xf40c_0100, 0x0400_0000, 0xbf8c_c07f, 0x7e02_0280, 0x7e04_0280, 0xf000_0108, 0x0001_0301, 0xbf8c_3f70, 0xbf81_0000];
/// The same with the T# at a fixed place in the table.
const NAMED: [u32; 9] = [0xf40c_0100, 0xfa00_0020, 0xbf8c_c07f, 0x7e02_0280, 0x7e04_0280, 0xf000_0108, 0x0001_0301, 0xbf8c_3f70, 0xbf81_0000];

/// Three user SGPRs, descriptors converted through the table at `lut`, reports to `reports`.
fn compile(words: &[u32], target: TargetIsa, wave: u8, lut: u64, reports: Option<u64>) -> ShaderArtifact {
    compile_with(words, target, wave, lut, reports, false)
}

/// [`compile`]; with `converted`, T#s take their host form from the report table (D130).
fn compile_with(words: &[u32], target: TargetIsa, wave: u8, lut: u64, reports: Option<u64>, converted: bool) -> ShaderArtifact {
    let interface = ShaderInterface {
        guest_pgm_rsrc2: Some(3 << 1),
        descriptor_lut: Some(lut),
        image_reports: reports,
        converted_images: converted,
        ..ShaderInterface::default()
    };
    Compiler::new(target).compile_with_interface(words, CompileOptions::new(target, ShaderStage::Compute, wave), &interface).unwrap()
}

#[test]
fn both_dynamic_and_fixed_table_images_are_reported() {
    let (lut, reports) = (0x200_0000_0000, 0x200_0010_0000);
    let compile = |words: &[u32], reports| compile(words, TargetIsa::Gfx115, 64, lut, reports);
    let source = |artifact: &ShaderArtifact| artifact.descriptor_uses.iter().find(|u| u.kind == ResourceKind::ImageDescriptor).unwrap().source.clone();
    let (found, named) = (compile(&FOUND, Some(reports)), compile(&NAMED, Some(reports)));
    assert_eq!(source(&found), DescriptorSource::Dynamic);
    assert!(matches!(source(&named), DescriptorSource::Table(_)));
    // Both paths report the guest T# where it is converted.
    assert!(found.code_bytes().len() > compile(&FOUND, None).code_bytes().len());
    assert!(named.code_bytes().len() > compile(&NAMED, None).code_bytes().len());
    assert_eq!(found.missed_image_reports + named.missed_image_reports, 0);
}

#[test]
fn image_reporting_keeps_user_tsharps_in_the_shader() {
    // image_load v3, v[1:2], s[0:7] dmask:1; s_endpgm
    let words = [0xf000_0108, 0x0000_0301, 0xbf81_0000];
    for target in [TargetIsa::Gfx115, TargetIsa::Gfx12] {
        let options = CompileOptions::new(target, ShaderStage::Compute, 64);
        let mut interface = ShaderInterface {
            guest_pgm_rsrc2: Some(8 << 1),
            descriptor_lut: Some(0x200_0000_0000),
            preconvert_user_descriptors: true,
            ..ShaderInterface::default()
        };
        let compiler = Compiler::new(target);
        let preconverted = compiler.compile_with_interface(&words, options, &interface).unwrap();
        assert!(preconverted.preconverted_descriptors.iter().any(|b| b.kind == ResourceKind::ImageDescriptor));

        interface.image_reports = Some(0x200_0010_0000);
        let reported = compiler.compile_with_interface(&words, options, &interface).unwrap();
        assert!(reported.preconverted_descriptors.is_empty());
        assert_eq!(reported.missed_image_reports, 0);
        assert!(reported.program_words > preconverted.program_words);
    }
}

#[test]
fn image_writers_report_with_spilled_descriptors_on_both_wave_sizes() {
    // A load, store and atomic using s[84:91] leave no descriptor slot above the guest's
    // registers. Writer reporting must reuse the conversion's spilled space after the op.
    let words = [0xf40c_1500, 0x0400_0000, 0xbf8c_c07f, 0x7e02_0280, 0x7e04_0280,
        0xf000_0108, 0x0015_0301, 0xbf8c_3f70, 0x7e06_02ff, 0x3f80_0000,
        0xf020_0108, 0x0015_0301, 0xf03c_0108, 0x0015_0301, 0xbf81_0000];
    for target in [TargetIsa::Gfx115, TargetIsa::Gfx12] {
        for wave in [32, 64] {
            let artifact = compile(&words, target, wave, 0x200_0000_0000, Some(0x200_0010_0000));
            assert_eq!(artifact.missed_image_reports, 0);
            assert!(artifact.code.contains(&shader::image_reports::WRITE_REPORTS_OFFSET));
        }
    }
}
