use super::*;
use agcdrv::amd::defs::cp_gfx11::pfp::ACQUIRE_MEM as A;

fn acquire(pfp: bool, cb_db: u32) -> Op<'static> {
    Op::Acquire { pfp, cb_db, gcr: 0xc201, ranged: true, base: VA, size: 256, poll: 400 }
}

#[test]
fn acquire_engine_matches_fresh_recording_for_both_host_layouts() {
    for generation in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let mut consts = constants();
        consts.host = generation;
        let rendered = RenderedImages::default();
        let tables = TableConverter::new(&consts, &NoTables, &rendered);
        let patcher = Patcher::new(&tables);
        let next = encode(&consts, Queue::Graphics, Op::WriteData { dst: 5, pfp: false, address: VA,
            values: &[0x1234_9876], increment: true, confirm: true, abi_control: 0 });
        for cb_db in [0, 1 << 25, 1 << 26, 3 << 25] {
            let mut words = encode(&consts, Queue::Graphics, acquire(false, cb_db));
            let length = words.len();
            words.extend_from_slice(&next);
            for engine in 0..=255 {
                let command = unsafe { patcher.command(words.as_mut_ptr()) }.unwrap();
                assert_eq!(command.len(), length);
                unsafe { patcher.apply(command, Queue::Any, COMMAND_VA, Patch::AcquireEngine(engine)) }.unwrap();
                assert_eq!(command, encode(&consts, Queue::Graphics, acquire(engine & 1 == 0, cb_db)));
                assert_eq!(&words[length..], &next);
            }
        }
    }
}

#[test]
fn compound_acquire_predication_and_cancellation_cover_every_companion() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    for cb_db in [1 << 25, 1 << 26] {
        let mut words = encode(&consts, Queue::Graphics, acquire(true, cb_db));
        let original = words.clone();
        let length = words.len();
        words.extend_from_slice(&[0xc000_1000, 0x7182_39ab]);
        let command = unsafe { patcher.command(words.as_mut_ptr()) }.unwrap();
        patcher.set_packet_predication(command, true).unwrap();
        let mut tail = &*command;
        while !tail.is_empty() {
            let packet = PacketView::new(tail).unwrap();
            assert!(packet.header().predicated());
            tail = &tail[packet.header().dwords()..];
        }
        patcher.set_packet_predication(command, false).unwrap();
        assert_eq!(command, original);
        patcher.set_nop(command).unwrap();
        let mut tail = &*command;
        while !tail.is_empty() {
            let packet = PacketView::new(tail).unwrap();
            assert_eq!(packet.header().opcode(), 0x10);
            tail = &tail[packet.header().dwords()..];
        }
        assert_eq!(unsafe { patcher.command(words.as_mut_ptr()) }.unwrap().len(), length);
        let cancelled = words.clone();
        assert!(patcher.acquire_set_engine(&mut words[..length], Queue::Any, 0).is_err());
        assert_eq!(words, cancelled);
        assert_eq!(&words[length..], &[0xc000_1000, 0x7182_39ab]);
    }
}

#[test]
fn bad_acquire_operands_and_companions_leave_every_word_intact() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    for cb_db in [0, 1 << 25, 1 << 26] {
        let mut words = encode(&consts, Queue::Graphics, acquire(true, cb_db));
        let original = words.clone();
        assert!(patcher.acquire_set_engine(&mut words, Queue::Compute, 0).is_err());
        assert_eq!(words, original);
        if cb_db != 0 {
            let end = words.len();
            words[end - 2] = 0; // Missing PWS_ENA.
            let malformed = words.clone();
            assert!(patcher.acquire_set_engine(&mut words, Queue::Any, 1).is_err());
            assert_eq!(words, malformed);
            assert!(patcher.set_packet_predication(&mut words, true).is_err());
            assert_eq!(words, malformed);
            assert!(patcher.set_nop(&mut words).is_err());
            assert_eq!(words, malformed);
        }
    }
    let mut mec = encode(&consts, Queue::Compute, acquire(false, 0));
    let original = mec.clone();
    patcher.acquire_set_engine(&mut mec, Queue::Any, 0).unwrap();
    patcher.acquire_set_engine(&mut mec, Queue::Compute, 2).unwrap();
    assert!(patcher.acquire_set_engine(&mut mec, Queue::Any, 1).is_err());
    assert_eq!(mec, original);
    let mut plain = encode(&consts, Queue::Graphics, Op::Nop { dwords: 4, payload: Some(&[0x4143_5131, 1, 22]) });
    assert_eq!(unsafe { patcher.command(plain.as_mut_ptr()) }.unwrap().len(), 4);
    let original = plain.clone();
    assert!(matches!(patcher.acquire_set_engine(&mut plain, Queue::Any, 0), Err(PatchError::PacketMismatch)));
    assert_eq!(plain, original);
}

#[test]
fn a_bare_pws_acquire_changes_its_stage_without_changing_its_counter() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    let compound = encode(&consts, Queue::Graphics, acquire(true, 1 << 25));
    let mut words = compound[compound.len() - A::WORDS as usize..].to_vec();
    A::PWS_COUNTER_SEL.set(&mut words, 2);
    A::PWS_COUNT.set(&mut words, 17);
    let before = words.clone();
    patcher.acquire_set_engine(&mut words, Queue::Any, 1).unwrap();
    assert_eq!(A::PWS_STAGE_SEL.get(&words), A::enums::pws_stage_sel::CP_ME);
    let mut expected = before;
    A::PWS_STAGE_SEL.set(&mut expected, A::enums::pws_stage_sel::CP_ME);
    assert_eq!(words, expected);
}

#[test]
fn sdk_acquire_patch_abi_returns_real_status_and_preserves_copied_commands() {
    use agcdrv::agc::abi::commands::{sceAgcAcbAcquireMem, sceAgcAcbAcquireMemGetSize, sceAgcDcbAcquireMem, sceAgcDcbAcquireMemGetSize};
    use agcdrv::agc::abi::patch::{sceAgcAcquireMemSetEngine, sceAgcSetNop, sceAgcSetPacketPredication, INVALID, NOT_AN_ACQUIRE};
    use agcdrv::agc::{cmd::Encoders, CommandBuffer};
    let consts = Box::leak(Box::new(constants()));
    Encoders::install(consts, Box::leak(Box::new(NoTables)), Box::leak(Box::new(RenderedImages::default()))).unwrap();
    let buffer = |storage: &mut [u32]| CommandBuffer { bottom: storage.as_mut_ptr(),
        top: unsafe { storage.as_mut_ptr().add(storage.len()) }, cursor_up: storage.as_mut_ptr(),
        cursor_down: std::ptr::null_mut(), callback: None, user_data: std::ptr::null_mut(), reserved_dw: 0 };
    unsafe {
        assert_eq!(sceAgcDcbAcquireMemGetSize(), 22 * 4);
        assert_eq!(sceAgcAcbAcquireMemGetSize(), 8 * 4);
        for cb_db in [0, 1 << 25, 1 << 26, 3 << 25] {
            let mut storage = vec![0; 26];
            let mut cb = buffer(&mut storage);
            let packet = sceAgcDcbAcquireMem(&mut cb, 1, cb_db, 0xc201, VA, 256, 400);
            assert_eq!(packet, storage.as_mut_ptr());
            let length = cb.cursor_up.offset_from(packet) as usize;
            let original = storage.clone();
            assert_eq!(sceAgcAcquireMemSetEngine(packet, 0), 0);
            assert_eq!(&storage[..length], encode(consts, Queue::Graphics, acquire(true, cb_db)));
            assert_eq!(storage[length..], original[length..]);
            let mut copied = storage[..length].to_vec();
            assert_eq!(sceAgcAcquireMemSetEngine(copied.as_mut_ptr(), 1), 0);
            assert_eq!(copied, encode(consts, Queue::Graphics, acquire(false, cb_db)));
            for engine in [2, 3, 4, 255] {
                assert_eq!(sceAgcAcquireMemSetEngine(copied.as_mut_ptr(), engine), 0);
                assert_eq!(copied, encode(consts, Queue::Graphics, acquire(engine & 1 == 0, cb_db)));
            }
            assert_eq!(sceAgcSetPacketPredication(copied.as_mut_ptr(), 1), 0);
            assert_eq!(sceAgcSetNop(copied.as_mut_ptr()), 0);
            let before = copied.clone();
            assert_eq!(sceAgcAcquireMemSetEngine(copied.as_mut_ptr(), 0), NOT_AN_ACQUIRE);
            assert_eq!(copied, before);
        }
        let mut storage = vec![0; 12];
        let mut cb = buffer(&mut storage);
        let packet = sceAgcAcbAcquireMem(&mut cb, 0x8000, VA, 256, 400);
        assert_eq!(packet, storage.as_mut_ptr());
        let before = storage.clone();
        assert_eq!(sceAgcAcquireMemSetEngine(packet, 0), 0);
        assert_eq!(sceAgcAcquireMemSetEngine(packet, 2), 0);
        assert_eq!(sceAgcAcquireMemSetEngine(packet, 1), INVALID);
        assert_eq!(storage, before);
    }
}

#[cfg(all(windows, feature = "wddm"))]
#[test]
fn compound_acquire_metadata_cannot_cross_an_inaccessible_mapping() {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
    const SPAN: usize = 65536;
    struct Guarded(*mut std::ffi::c_void);
    impl Drop for Guarded { fn drop(&mut self) { unsafe { VirtualFree(self.0, 0, MEM_RELEASE); } } }
    let allocation = Guarded(unsafe { VirtualAlloc(std::ptr::null(), 2 * SPAN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) });
    assert!(!allocation.0.is_null());
    let boundary = unsafe { allocation.0.cast::<u8>().add(SPAN) };
    let mut old = 0;
    assert_ne!(unsafe { VirtualProtect(boundary.cast(), SPAN, PAGE_NOACCESS, &mut old) }, 0);
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    for cb_db in [1 << 25, 1 << 26] {
        let words = encode(&consts, Queue::Graphics, acquire(true, cb_db));
        let at = unsafe { boundary.sub(words.len() * 4).cast::<u32>() };
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), at, words.len()) };
        let command = unsafe { patcher.command(at) }.unwrap();
        assert_eq!(command.len(), words.len());
        patcher.acquire_set_engine(command, Queue::Any, 1).unwrap();
        let at = unsafe { boundary.sub(16).cast::<u32>() };
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), at, 4) };
        assert!(unsafe { patcher.command(at) }.is_err(), "full footprint must be checked before reading companions");
        unsafe { at.add(3).write(0xffff_ffff) };
        assert!(unsafe { patcher.command(at) }.is_err(), "metadata can only describe fixed 20/22 dword layouts");
        unsafe { at.write(0xc002_1000) };
        assert_eq!(unsafe { patcher.command(at) }.unwrap().len(), 4, "plain NOP payload is not compound metadata");
        let at = unsafe { boundary.sub(4).cast::<u32>() };
        unsafe { at.write(words[0]) };
        assert!(unsafe { patcher.command(at) }.is_err(), "prefix must be mapped before reading its payload");
    }
}
