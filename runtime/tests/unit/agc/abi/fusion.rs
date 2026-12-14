use super::*;
use crate::agc::target::{ShaderObject, Target};

struct TranslationTarget { fail: bool }

impl Target for TranslationTarget {
    fn shader_created(&self, shader: ShaderObject<'_>) -> crate::Result<()> {
        shader.sh.iter_mut().find(|pair| pair.offset == if shader.kind == kind::GS { 0xc8 } else { 0x148 }).unwrap().value = 0x5000;
        shader.cx[0].value = 88;
        shader.ge_cntl.unwrap().value = 99;
        if self.fail { Err(crate::Error::unsupported("test translation failure")) } else { Ok(()) }
    }
}

fn header(kind: u8, sh: &mut [ShaderRegister], cx: &mut [ShaderRegister], specials: &mut ShaderSpecialRegs, code: &[u32]) -> Shader {
    // SAFETY: the ABI record contains only integers and nullable raw pointers.
    let mut shader: Shader = unsafe { std::mem::zeroed() };
    shader.file_header = 0x3433_3231;
    shader.version = 0x18;
    shader.kind = kind;
    shader.sh_registers = sh.as_mut_ptr();
    shader.num_sh_registers = sh.len() as u8;
    shader.cx_registers = cx.as_mut_ptr();
    shader.num_cx_registers = cx.len() as u8;
    shader.specials = specials;
    shader.special_sizes_bytes = std::mem::size_of::<ShaderSpecialRegs>() as u16;
    shader.code = code.as_ptr() as u64;
    shader.shader_size = std::mem::size_of_val(code) as u32;
    shader
}

#[test]
fn hull_failure_preserves_halves_output_and_scratch_before_retry() {
    for use_scratch in [false, true] {
        let pair = |offset, value| ShaderRegister { offset, value };
        let mut front_sh = [pair(CHKSUM_HS, 1), pair(CHKSUM_HS, 2), pair(RSRC1_HS, 3), pair(RSRC2_HS, 4)];
        let mut back_sh = [pair(CHKSUM_HS, 5), pair(CHKSUM_HS, 6), pair(RSRC1_HS, 7), pair(RSRC2_HS, 8), pair(PGM_LO_LS, 9), pair(PGM_LO_LS + 1, 0)];
        let (original_front, original_back) = (front_sh, back_sh);
        let mut front_cx = [pair(0x191, 7)];
        let mut back_cx = front_cx;
        // SAFETY: specials contain only integer register records.
        let mut front_specials: ShaderSpecialRegs = unsafe { std::mem::zeroed() };
        let mut back_specials = front_specials;
        let code = [0xbf81_0000];
        let front = header(kind::HS_FRONT, &mut front_sh, &mut front_cx, &mut front_specials, &code);
        let back = header(kind::HS_BACK, &mut back_sh, &mut back_cx, &mut back_specials, &code);
        let mut result = back;
        result.code = 0x1234;
        let mut scratch = [pair(0x77, 0x88); 6];
        let scratch_pointer = if use_scratch { scratch.as_mut_ptr() } else { std::ptr::null_mut() };
        // SAFETY: the fixtures own all half storage and the complete scratch/output records.
        assert_eq!(unsafe { fuse_shader_halves(&mut result, &front, &back, scratch_pointer, &TranslationTarget { fail: true }) }, error::INVALID_SHADER_PROGRAM);
        assert_eq!(result.code, 0x1234);
        assert_eq!(result.kind, kind::HS_BACK);
        assert_eq!(front_sh, original_front);
        assert_eq!(back_sh, original_back);
        assert_eq!(scratch, [pair(0x77, 0x88); 6]);
        assert_eq!(back_cx[0].value, 7);
        assert_eq!(back_specials.ge_cntl.value, 0);
        // SAFETY: failure preserved the halves and both output allocations for a retry.
        assert_eq!(unsafe { fuse_shader_halves(&mut result, &front, &back, scratch_pointer, &TranslationTarget { fail: false }) }, 0);
        assert_eq!(result.kind, kind::HS);
        assert_eq!(result.sh_registers, if use_scratch { scratch.as_mut_ptr() } else { back_sh.as_mut_ptr() });
        let published = if use_scratch { &scratch } else { &back_sh };
        assert_eq!(published[4].value, 0x5000);
        assert_eq!(back_cx[0].value, 88);
        assert_eq!(back_specials.ge_cntl.value, 99);
    }
}

#[test]
fn geometry_failure_preserves_cached_guest_program_before_retry() {
    let pair = |offset, value| ShaderRegister { offset, value };
    let mut front_code = vec![S_NOP, S_SETPC_S6];
    front_code.extend(TRAILER_MAGIC.chunks_exact(4).map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap())));
    front_code.extend([0, 0, 0, 8]);
    let back_code = [0xbf81_0000];
    let mut front_sh = [pair(RSRC1_GS, 0), pair(RSRC2_GS, 0)];
    let mut back_sh = [pair(0xc8, 0), pair(0xc9, 0), pair(PGM_LO_GS, 0), pair(PGM_LO_GS + 1, 0), pair(RSRC1_GS, 0), pair(RSRC2_GS, 0)];
    let original_back = back_sh;
    let mut front_cx = [pair(0x191, 7)];
    let mut back_cx = front_cx;
    // SAFETY: specials contain only integer register records.
    let mut front_specials: ShaderSpecialRegs = unsafe { std::mem::zeroed() };
    let mut back_specials = front_specials;
    let front = header(kind::GS_FRONT, &mut front_sh, &mut front_cx, &mut front_specials, &front_code);
    let back = header(kind::GS_BACK, &mut back_sh, &mut back_cx, &mut back_specials, &back_code);
    let mut result = back;
    result.code = 0x1234;
    let mut scratch = [pair(0x77, 0x88); 6];
    // SAFETY: all half, trailer, scratch and output storage remains live for both calls.
    assert_eq!(unsafe { fuse_shader_halves(&mut result, &front, &back, scratch.as_mut_ptr(), &TranslationTarget { fail: true }) }, error::INVALID_SHADER_PROGRAM);
    assert_eq!(result.code, 0x1234);
    assert_eq!(back_sh, original_back);
    assert_eq!(back_cx[0].value, 7);
    assert_eq!(scratch, [pair(0x77, 0x88); 6]);
    // SAFETY: the failed translation published none of its changes to the cached guest data.
    assert_eq!(unsafe { fuse_shader_halves(&mut result, &front, &back, scratch.as_mut_ptr(), &TranslationTarget { fail: false }) }, 0);
    assert_eq!(result.kind, kind::GS);
    assert_eq!(scratch[0].value, 0x5000);
    // SAFETY: success retains the fused allocation for the lifetime of its published header.
    assert_eq!(unsafe { (*result.cx_registers).value }, 88);
}

#[test]
fn cached_geometry_context_is_immutable_across_failures_and_concurrent_bindings() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    struct CachedTarget { translations: AtomicU32, fail: AtomicBool }
    impl Target for CachedTarget {
        fn shader_created(&self, shader: ShaderObject<'_>) -> crate::Result<()> {
            if self.fail.load(Ordering::Acquire) {
                shader.cx[0].value = 0xffff;
                shader.ge_cntl.unwrap().value = 0xffff;
                return Err(crate::Error::unsupported("cached creation failure"));
            }
            let pgm = shader.sh.iter_mut().find(|pair| pair.offset == 0xc8).unwrap();
            if pgm.value == 0x5000 {
                return Ok(()); // ProgramCache recognizes an already translated host PGM.
            }
            pgm.value = 0x5000;
            let count = self.translations.fetch_add(1, Ordering::Relaxed) + 1;
            shader.cx[0].value = 100 + count;
            shader.ge_cntl.unwrap().value = 200 + count;
            Ok(())
        }
    }

    struct Halves { front: Shader, back: Shader }
    // SAFETY: this test's geometry half headers and all referenced arrays are read-only;
    // each worker owns its output header and SH scratch, and the scope holds the inputs alive.
    unsafe impl Sync for Halves {}

    let pair = |offset, value| ShaderRegister { offset, value };
    let mut front_code = vec![S_NOP, S_SETPC_S6];
    front_code.extend(TRAILER_MAGIC.chunks_exact(4).map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap())));
    front_code.extend([0, 0, 0, 8]);
    let back_code = [0xbf81_0000];
    let mut front_sh = [pair(RSRC1_GS, 0), pair(RSRC2_GS, 0)];
    let mut back_sh = [pair(0xc8, 0), pair(0xc9, 0), pair(PGM_LO_GS, 0), pair(PGM_LO_GS + 1, 0), pair(RSRC1_GS, 0), pair(RSRC2_GS, 0)];
    let mut front_cx = [pair(0x191, 7)];
    let mut back_cx = front_cx;
    // SAFETY: specials contain only integer register records.
    let mut front_specials: ShaderSpecialRegs = unsafe { std::mem::zeroed() };
    let mut back_specials = front_specials;
    let halves = Halves {
        front: header(kind::GS_FRONT, &mut front_sh, &mut front_cx, &mut front_specials, &front_code),
        back: header(kind::GS_BACK, &mut back_sh, &mut back_cx, &mut back_specials, &back_code),
    };
    let target = CachedTarget { translations: AtomicU32::new(0), fail: AtomicBool::new(false) };
    let mut result = halves.back;
    let mut scratch = [ShaderRegister::default(); 6];
    // SAFETY: these fixtures hold every input and output for the duration of the calls.
    assert_eq!(unsafe { fuse_shader_halves(&mut result, &halves.front, &halves.back, scratch.as_mut_ptr(), &target) }, 0);
    let shared_context = result.cx_registers as usize;
    let shared_specials = result.specials as usize;
    assert_eq!(target.translations.load(Ordering::Relaxed), 1);

    target.fail.store(true, Ordering::Release);
    let mut rejected = halves.back;
    // SAFETY: the already cached program and fixture allocations remain live.
    assert_eq!(unsafe { fuse_shader_halves(&mut rejected, &halves.front, &halves.back, scratch.as_mut_ptr(), &target) }, error::INVALID_SHADER_PROGRAM);
    assert_eq!(rejected.kind, kind::GS_BACK);
    // SAFETY: successful creation retained this immutable cached allocation.
    assert_eq!(unsafe { (*result.cx_registers).value }, 101);
    assert_eq!(unsafe { (*result.specials).ge_cntl.value }, 201);
    target.fail.store(false, Ordering::Release);

    std::thread::scope(|scope| {
        for _ in 0..8 {
            let (halves, target) = (&halves, &target);
            scope.spawn(move || {
                for _ in 0..32 {
                    let mut result = halves.back;
                    let mut scratch = [ShaderRegister::default(); 6];
                    // SAFETY: inputs are read-only and each worker owns its complete outputs.
                    assert_eq!(unsafe { fuse_shader_halves(&mut result, &halves.front, &halves.back, scratch.as_mut_ptr(), target) }, 0);
                    assert_eq!(result.cx_registers as usize, shared_context);
                    assert_eq!(result.specials as usize, shared_specials);
                    assert_eq!(unsafe { (*result.cx_registers).value }, 101);
                    assert_eq!(unsafe { (*result.specials).ge_cntl.value }, 201);
                }
            });
        }
    });
    assert_eq!(target.translations.load(Ordering::Relaxed), 1);
    assert_eq!(back_cx[0].value, 7);
    assert_eq!(back_specials.ge_cntl.value, 0);
}
