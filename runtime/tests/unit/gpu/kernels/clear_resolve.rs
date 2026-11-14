use super::*;

/// The fields land where `clear_resolve.cl`'s structures have them.
#[test]
fn the_arguments_are_laid_out_as_the_kernel_reads_them() {
    let mut patterns = [[0; 4]; PATTERNS];
    patterns[2] = [0x11, 0x22, 0x33, 0x44];
    let first = Target { metadata: 0x12_3456_7800, pixels: 0x80_0000_1000, stencil: 0x80_0000_2000, records: 100, spans: 130, span: 1024, clear_mask: 0x1f, pattern_shift: 5,
        patterns_valid: 4, plane: 0, resolved: u32::MAX, stencil_mask: 0x300, stencil_resolved: 0x300, stencil_spans: 7, stencil_span: 64, stencil_value: 0x0505_0505, patterns };
    let second = Target { records: 64, span: 256, ..Target::default() };
    let mut arguments = Arguments::default();
    assert!(arguments.push(first) && arguments.push(second));
    // A target without records or pixels takes no place.
    assert!(arguments.push(Target::default()));
    assert_eq!(arguments.targets().len(), 2);

    let words = arguments.words();
    assert_eq!(&words[..2], &[2, 0]);
    let target = &words[2..2 + Target::DWORDS];
    // Three addresses in 24 bytes, then the scalars from byte 24, the patterns from byte 80.
    assert_eq!(&target[..6], &[0x3456_7800, 0x12, 0x0000_1000, 0x80, 0x0000_2000, 0x80]);
    assert_eq!(&target[6..20], &[0, 100, 130, 1024, 0x1f, 5, 4, 0, u32::MAX, 0x300, 0x300, 7, 64, 0x0505_0505]);
    assert_eq!(&target[20 + 2 * 4..20 + 3 * 4], &[0x11, 0x22, 0x33, 0x44]);
    assert_eq!(Target::DWORDS * 4, 208);
    // The second target starts at the next whole group after the first's 100 records.
    assert_eq!(words[2 + Target::DWORDS + 6], 128);
    assert_eq!(arguments.groups(), 3);
}

#[test]
fn a_run_takes_nine_targets() {
    let mut arguments = Arguments::default();
    let target = Target { records: 1, span: 4, ..Target::default() };
    assert!((0..TARGETS).all(|_| arguments.push(target)));
    assert!(!arguments.push(target));
    assert_eq!(arguments.groups(), TARGETS as u32);
}

#[test]
fn the_code_is_padded_for_the_prefetch() {
    for gfx12 in [false, true] {
        let kernel = Kernel::of(gfx12);
        let bytes = kernel.code_bytes();
        assert_eq!(bytes.len() % 64, 0);
        assert!(bytes.len() >= kernel.code.len() * 4 + 3 * 64);
        assert_eq!(&bytes[bytes.len() - 4..], &shader::encode::S_CODE_END.to_le_bytes());
        // Two user data registers for the argument, the group id along x, no scratch.
        assert!(kernel.argument < 15);
        assert_eq!(kernel.rsrc[1] & 1, 0);
        assert_eq!(kernel.rsrc[1] >> 7 & 1, 1);
    }
}
