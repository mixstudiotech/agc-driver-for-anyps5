use super::*;
use crate::agc::target::{ShaderObject, Target};

struct TranslationTarget { fail: bool }

impl Target for TranslationTarget {
    fn shader_created(&self, shader: ShaderObject<'_>) -> crate::Result<()> {
        assert_eq!(shader.sh[0].value, 0x103, "the original relative PGM is rebased exactly once");
        shader.sh[0].value = 0x5000;
        shader.cx[0].value = 88;
        shader.ge_cntl.unwrap().value = 99;
        if self.fail { Err(crate::Error::unsupported("test translation failure")) } else { Ok(()) }
    }
}

#[repr(C)]
struct Binary {
    shader: Shader,
    sh: [ShaderRegister; 2],
    cx: [ShaderRegister; 1],
    specials: ShaderSpecialRegs,
    user: ShaderUserData,
    offsets: [u16; 2],
}

impl Binary {
    fn new() -> Box<Self> {
        // SAFETY: these ABI records consist entirely of integers and nullable raw pointers.
        let mut binary: Box<Self> = Box::new(unsafe { std::mem::zeroed() });
        binary.sh = [ShaderRegister { offset: 0x20c, value: 3 }, ShaderRegister { offset: 0x20d, value: 0x5500 }];
        binary.cx[0] = ShaderRegister { offset: 0x191, value: 7 };
        binary.specials.ge_cntl = ShaderRegister { offset: 0x25b, value: 8 };
        binary.shader.file_header = SHADER_MAGIC;
        binary.shader.version = SHADER_VERSION;
        binary.shader.shader_size = 4;
        binary.shader.num_sh_registers = 2;
        binary.shader.num_cx_registers = 1;
        binary.shader.sh_registers = (binary.sh.as_ptr() as usize - std::ptr::addr_of!(binary.shader.sh_registers) as usize) as *mut ShaderRegister;
        binary.shader.cx_registers = (binary.cx.as_ptr() as usize - std::ptr::addr_of!(binary.shader.cx_registers) as usize) as *mut ShaderRegister;
        binary.shader.specials = (std::ptr::addr_of!(binary.specials) as usize - std::ptr::addr_of!(binary.shader.specials) as usize) as *mut ShaderSpecialRegs;
        binary.shader.user_data = (std::ptr::addr_of!(binary.user) as usize - std::ptr::addr_of!(binary.shader.user_data) as usize) as *mut ShaderUserData;
        binary.user.direct_resource_offset = (binary.offsets.as_ptr() as usize - std::ptr::addr_of!(binary.user.direct_resource_offset) as usize) as *mut u16;
        binary.user.sharp_resource_offset[0] = (binary.offsets.as_ptr() as usize - std::ptr::addr_of!(binary.user.sharp_resource_offset[0]) as usize) as *mut u16;
        binary
    }
}

#[test]
fn translation_failure_preserves_binary_and_retry_relocates_once() {
    let mut binary = Binary::new();
    let original = binary.shader;
    let original_user = binary.user;
    let original_sh = binary.sh;
    let mut destination = std::ptr::dangling_mut();
    // SAFETY: the fixture supplies the complete binary and a writable destination.
    let outcome = unsafe { create_shader(&mut destination, &mut binary.shader, 0x10000, &TranslationTarget { fail: true }) };
    assert_eq!(outcome, error::INVALID_SHADER_PROGRAM);
    assert!(destination.is_null());
    assert_eq!(binary.shader.sh_registers, original.sh_registers);
    assert_eq!(binary.shader.cx_registers, original.cx_registers);
    assert_eq!(binary.shader.user_data, original.user_data);
    assert_eq!(binary.shader.code, original.code);
    assert_eq!(binary.user.direct_resource_offset, original_user.direct_resource_offset);
    assert_eq!(binary.user.sharp_resource_offset, original_user.sharp_resource_offset);
    assert_eq!(binary.sh, original_sh);
    assert_eq!(binary.cx[0].value, 7);
    assert_eq!(binary.specials.ge_cntl.value, 8);

    // SAFETY: the failed call left the exact same binary ready for another attempt.
    assert_eq!(unsafe { create_shader(&mut destination, &mut binary.shader, 0x10000, &TranslationTarget { fail: false }) }, 0);
    assert_eq!(destination, std::ptr::addr_of_mut!(binary.shader));
    assert_eq!(binary.shader.sh_registers, binary.sh.as_mut_ptr());
    assert_eq!(binary.shader.user_data, std::ptr::addr_of_mut!(binary.user));
    assert_eq!(binary.user.direct_resource_offset, binary.offsets.as_mut_ptr());
    assert_eq!(binary.user.sharp_resource_offset[0], binary.offsets.as_mut_ptr());
    assert_eq!(binary.sh[0].value, 0x5000);
    assert_eq!(binary.cx[0].value, 88);
    assert_eq!(binary.specials.ge_cntl.value, 99);
}

#[test]
fn invalid_program_registers_leave_binary_retryable() {
    let mut binary = Binary::new();
    let relative = binary.shader.sh_registers;
    binary.sh[1].offset = 0;
    let mut destination = std::ptr::null_mut();
    // SAFETY: the fixture's storage is live; only its register offset is intentionally invalid.
    assert_eq!(unsafe { create_shader(&mut destination, &mut binary.shader, 0x10000, &TranslationTarget { fail: false }) }, error::INVALID_SHADER_PROGRAM);
    assert!(destination.is_null());
    assert_eq!(binary.shader.sh_registers, relative);
    assert_eq!(binary.sh[0].value, 3);
    binary.sh[1].offset = 0x20d;
    // SAFETY: repairing that offset makes the unchanged binary valid.
    assert_eq!(unsafe { create_shader(&mut destination, &mut binary.shader, 0x10000, &TranslationTarget { fail: false }) }, 0);
}
