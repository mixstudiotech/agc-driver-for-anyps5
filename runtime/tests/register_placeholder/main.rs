//! The TBDR call observed in run01 passes SDK pre-init register entries with offset
//! 0x10000000. One such entry must not cancel the valid shader writes beside it.
use agcdrv::agc::{
    CommandBuffer, ShaderRegister,
    abi::{sceAgcCbSetShRegistersDirect, sceAgcCbSetShRegistersDirectGetSize},
    cmd::{DeviceConstants, Encoders, HostGeneration, tables::TableMemory},
};
use agcdrv::gpu::agc::surface::RenderedImages;

struct NoTables;
impl TableMemory for NoTables {
    fn store_pairs(&self, _: &[ShaderRegister]) -> agcdrv::Result<u64> {
        unreachable!()
    }
}

// run02/agc-calls, frame 0, first sequence 767: all 425 matching calls contain exactly
// this one pair (captured encoded=true). Neighbouring valid writes below are an additional
// regression case, rather than a claim about the sample's original list contents.
const TBDR_PLACEHOLDER: ShaderRegister = ShaderRegister {
    offset: 0x1000_0000,
    value: 0,
};

#[test]
fn tbdr_placeholder_does_not_cancel_the_rest_of_the_shader_register_list() {
    let constants = DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::default(),
    };
    Encoders::install(
        Box::leak(Box::new(constants)),
        &NoTables,
        Box::leak(Box::new(RenderedImages::default())),
    )
    .unwrap();
    let mut words = [0xfeed_feed; 32];
    let mut buffer = CommandBuffer {
        bottom: words.as_mut_ptr(),
        top: unsafe { words.as_mut_ptr().add(words.len()) },
        cursor_up: words.as_mut_ptr(),
        cursor_down: unsafe { words.as_mut_ptr().add(words.len()) },
        callback: None,
        user_data: std::ptr::null_mut(),
        reserved_dw: 0,
    };
    assert_eq!(unsafe { sceAgcCbSetShRegistersDirectGetSize(1) }, 12);
    assert_eq!(
        unsafe { sceAgcCbSetShRegistersDirect(&mut buffer, &TBDR_PLACEHOLDER, 1) },
        words.as_mut_ptr()
    );
    assert_eq!(&words[..3], &[0xc001_1000, 0, 0]);
    assert_eq!(unsafe { buffer.cursor_up.offset_from(words.as_ptr()) }, 3);
    assert_eq!(words[3], 0xfeed_feed);
    buffer.cursor_up = words.as_mut_ptr();
    words.fill(0xfeed_feed);
    let pairs = [
        ShaderRegister {
            offset: 0xc,
            value: 0x1122_3344,
        },
        TBDR_PLACEHOLDER,
        ShaderRegister {
            offset: 0xd,
            value: 0x5566_7788,
        },
    ];
    let original = pairs;
    assert_eq!(
        unsafe { sceAgcCbSetShRegistersDirectGetSize(pairs.len() as u32) },
        36
    );
    assert_eq!(
        unsafe { sceAgcCbSetShRegistersDirect(&mut buffer, pairs.as_ptr(), pairs.len() as u32) },
        words.as_mut_ptr()
    );
    assert_eq!(unsafe { buffer.cursor_up.offset_from(words.as_ptr()) }, 9);
    assert_eq!(
        &words[..9],
        &[
            0xc001_7600,
            0xc,
            0x1122_3344,
            0xc001_1000,
            0,
            0,
            0xc001_7600,
            0xd,
            0x5566_7788
        ]
    );
    assert_eq!(words[9], 0xfeed_feed);
    assert_eq!(
        pairs, original,
        "normalization must not mutate guest register structs"
    );

    // Metadata is not part of the register number, including when it accompanies a
    // real write. Unsupported bits do not silently truncate to register zero.
    for metadata in 0..8 {
        buffer.cursor_up = words.as_mut_ptr();
        let pair = ShaderRegister {
            offset: 0xc | metadata << 28,
            value: 7,
        };
        assert_eq!(
            unsafe { sceAgcCbSetShRegistersDirect(&mut buffer, &pair, 1) },
            words.as_mut_ptr()
        );
        assert_eq!(&words[..3], &[0xc001_7600, 0xc, 7]);
    }
    for offset in [0x8000_000c, 0x0001_000c, u32::MAX] {
        buffer.cursor_up = words.as_mut_ptr();
        let pair = ShaderRegister { offset, value: 7 };
        assert!(unsafe { sceAgcCbSetShRegistersDirect(&mut buffer, &pair, 1) }.is_null());
        assert_eq!(&words[..3], &[0xc001_1000, 0, 0]);
    }
}
