//! CommandEncoder through a game command buffer (PLAN §5, WP2 acceptance): the up cursor
//! advances by GetSize, the words are the encoders', a failure leaves NOPs, and the game's
//! allocation callback may move the buffer to a new chunk.

mod dma;
mod acquire;

use agcdrv::agc::cmd::packets::HostPackets;
use agcdrv::agc::cmd::tables::{TableConverter, TableMemory};
use agcdrv::agc::cmd::{CommandEncoder, DeviceConstants, HostGeneration};
use agcdrv::agc::target::{Draw, DrawModifier, Kind, Notice, Op, Queue, ReleaseData};
use agcdrv::agc::{CommandBuffer, ShaderRegister};
use agcdrv::gpu::agc::surface::RenderedImages;
use agcdrv::ir::RegisterBank::{Shader, UserConfig};
use agcdrv::ErrorKind;
use std::ffi::c_void;
use std::sync::Mutex;

const VA: u64 = 0x0000_0001_1234_5000;
/// SPI_SHADER_USER_DATA_PS_0, a PASS register with late fill.
const USER_DATA_PS: u32 = 0xc;

#[test]
fn maximum_write_data_size_matches_recording() {
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let encoder = CommandEncoder::new(&tables);
    let values = vec![1; 0x3ffd];
    for queue in [Queue::Compute, Queue::Graphics] {
        let op = Op::WriteData { dst: 5, pfp: false, address: VA, values: &values,
            increment: true, confirm: true, abi_control: 0 };
        let bound = encoder.bound(Kind::WriteData { dwords: values.len() as u32 }, queue).unwrap();
        assert_eq!(bound, 0x4001);
        let mut words = vec![0; bound as usize];
        encoder.write(&op, queue, &mut words).unwrap();
        assert_eq!(&words[4..], values.as_slice());
        assert!(encoder.bound(Kind::WriteData { dwords: 0x3ffe }, queue).is_err());
    }

    use agcdrv::agc::abi::commands::{sceAgcDcbWriteData, sceAgcDcbWriteDataGetSize};
    agcdrv::agc::cmd::Encoders::install(
        Box::leak(Box::new(constants())), Box::leak(Box::new(Memory::default())),
        Box::leak(Box::new(RenderedImages::default())),
    ).unwrap();
    // SAFETY: the data and command buffer live through each synchronous ABI call.
    unsafe {
        let bytes = sceAgcDcbWriteDataGetSize(0x3ffd);
        assert_eq!(bytes, 0x10004);
        let mut storage = vec![0; bytes as usize / 4];
        let mut cb = command_buffer(&mut storage);
        let packet = sceAgcDcbWriteData(&mut cb, 4, 0, VA, values.as_ptr(), values.len() as u32, 0, 1);
        assert_eq!(packet, storage.as_mut_ptr());
        assert_eq!(cb.cursor_up, cb.top);
        assert_eq!(&storage[4..], values.as_slice());
        assert_eq!(sceAgcDcbWriteDataGetSize(0x3ffe), 0);
    }
}

/// Plain memory for the table converter's copies.
#[derive(Default)]
struct Memory(Mutex<Vec<Box<[ShaderRegister]>>>);

impl TableMemory for Memory {
    fn store_pairs(&self, pairs: &[ShaderRegister]) -> agcdrv::Result<u64> {
        let copy: Box<[ShaderRegister]> = pairs.into();
        let address = copy.as_ptr() as u64;
        self.0.lock().unwrap().push(copy);
        Ok(address)
    }
}

fn constants() -> DeviceConstants {
    DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0x100_0000,
        graphics_tmpring_size: 0,
        gds: 0x0000_0004_3000_0000,
        restore_slot: 0x0000_0002_0001_0000,
        display_slots: 0x0000_0003_2000_0000,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::new([]),
    }
}

/// A game command buffer over `storage`, packets going up from its start.
fn command_buffer(storage: &mut [u32]) -> CommandBuffer {
    let bottom = storage.as_mut_ptr();
    CommandBuffer {
        bottom,
        // SAFETY: one past the end of `storage`.
        top: unsafe { bottom.add(storage.len()) },
        cursor_up: bottom,
        cursor_down: std::ptr::null_mut(),
        callback: None,
        user_data: std::ptr::null_mut(),
        reserved_dw: 0,
    }
}

fn record(encoder: &CommandEncoder<'_>, buffer: &mut CommandBuffer, queue: Queue, op: &Op<'_>) -> agcdrv::Result<*mut u32> {
    // SAFETY: `buffer` is a live command buffer over storage the test owns.
    unsafe { encoder.record(buffer, queue, op, "test") }
}

#[test]
fn cursor_advances_by_size() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let encoder = CommandEncoder::new(&tables);
    let mut storage = vec![0u32; 1024];
    let mut buffer = command_buffer(&mut storage);
    let pairs = [ShaderRegister { offset: USER_DATA_PS, value: 1 }, ShaderRegister { offset: USER_DATA_PS + 1, value: 2 }];
    let ops = [
        (Queue::Graphics, Op::SetRegisters { bank: Shader, offset: USER_DATA_PS, count: 1, values: Some(&[7]) }),
        (Queue::Any, Op::SetRegisters { bank: Shader, offset: USER_DATA_PS, count: 4, values: Some(&[1, 2, 3, 4]) }),
        (Queue::Any, Op::SetRegisters { bank: Shader, offset: USER_DATA_PS, count: 4, values: None }),
        (Queue::Any, Op::SetRegisterPairs { bank: Shader, pairs: &pairs }),
        (Queue::Graphics, Op::SetRegistersIndirect { bank: Shader, address: pairs.as_ptr() as u64, count: 2 }),
        (Queue::Graphics, Op::IndexBase(VA)),
        (Queue::Graphics, Op::Draw { draw: Draw::Auto { count: 3 }, modifier: DrawModifier::default() }),
        (Queue::Graphics, Op::Acquire { pfp: true, cb_db: 3 << 25, gcr: 0x8000, ranged: false, base: 0, size: 0, poll: 400 }),
        (Queue::Any, Op::Release {
            event: 0x28,
            gcr: 0,
            address: VA,
            data: ReleaseData::Value32(5),
            interrupt: 0,
            context: 0,
            destination: 0,
            cache_policy: 0,
        }),
        (Queue::Graphics, Op::Notice(Notice::Flip { video_out: 0, buffer: 1, mode: 0, argument: 9 })),
        (Queue::Any, Op::Nop { dwords: 6, payload: Some(&[1, 2]) }),
        // No host form on the MEC: nothing is taken.
        (Queue::Compute, Op::SyncParser),
    ];
    for (queue, op) in ops {
        let size = encoder.size(&op, queue).unwrap_or_else(|error| panic!("{op:?}: {error}"));
        let before = buffer.cursor_up;
        let start = record(&encoder, &mut buffer, queue, &op).unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert_eq!(start, before, "{op:?}");
        // SAFETY: both pointers are in `storage`.
        assert_eq!(unsafe { buffer.cursor_up.offset_from(start) }, size as isize, "{op:?}");
        let mut expected = vec![0; size as usize];
        encoder.write(&op, queue, &mut expected).unwrap();
        // SAFETY: `record` wrote `size` dwords at `start`.
        assert_eq!(unsafe { std::slice::from_raw_parts(start, size as usize) }, expected, "{op:?}");
    }
}

#[test]
fn failure_leaves_nops() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let encoder = CommandEncoder::new(&tables);
    let mut storage = vec![u32::MAX; 16];
    let mut buffer = command_buffer(&mut storage);
    // A REJECT register (uconfig 0x383) with a value its rule refuses.
    let op = Op::SetRegisters { bank: UserConfig, offset: 0x383, count: 1, values: Some(&[0]) };
    let error = record(&encoder, &mut buffer, Queue::Graphics, &op).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Unsupported);
    // SAFETY: the cursor is in `storage`.
    assert_eq!(unsafe { buffer.cursor_up.offset_from(buffer.bottom) }, 3);
    assert_eq!(storage[..4], [0xc001_1000, 0, 0, u32::MAX]);
}

/// The game's allocation callback, as the SDK's allocators do it: moves the buffer to the chunk
/// `user` points at.
unsafe extern "sysv64" fn next_chunk(buffer: *mut CommandBuffer, dwords: u32, user: *mut c_void) -> bool {
    // SAFETY: the test passes a live buffer and its next chunk.
    let (buffer, chunk) = unsafe { (&mut *buffer, &mut *(user as *mut Vec<u32>)) };
    if chunk.len() < dwords as usize {
        return false;
    }
    *buffer = CommandBuffer { callback: None, user_data: std::ptr::null_mut(), ..command_buffer(chunk) };
    true
}

#[test]
fn callback_moves_to_a_new_chunk() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let encoder = CommandEncoder::new(&tables);
    let mut first = vec![0u32; 4];
    let mut second = vec![0u32; 64];
    let mut buffer =
        CommandBuffer { callback: Some(next_chunk), user_data: &mut second as *mut Vec<u32> as *mut c_void, ..command_buffer(&mut first) };
    // IndexBase with its capture is 10 host dwords: more than the first chunk holds.
    let start = record(&encoder, &mut buffer, Queue::Graphics, &Op::IndexBase(VA)).unwrap();
    assert_eq!(start, second.as_mut_ptr());
    assert_eq!(buffer.bottom, second.as_mut_ptr());
    // SAFETY: both pointers are in `second`.
    assert_eq!(unsafe { buffer.cursor_up.offset_from(start) }, 10);
    assert_eq!(second[0] >> 8 & 0xff, 0x26, "INDEX_BASE");
}

#[test]
fn get_size_bounds_every_form() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let encoder = CommandEncoder::new(&tables);
    let acquire = |cb_db| Op::Acquire { pfp: true, cb_db, gcr: 0x8000, ranged: false, base: 0, size: 0, poll: 0 };
    // The longest acquire is a colour writeback on graphics; no render backends elsewhere.
    assert_eq!(encoder.bound(Kind::Acquire, Queue::Graphics).unwrap(), 22);
    assert_eq!(encoder.bound(Kind::Acquire, Queue::Compute).unwrap(), 8);
    let modifier = DrawModifier::default();
    let forms = [
        (Queue::Graphics, acquire(0)),
        (Queue::Graphics, acquire(1 << 26)),
        (Queue::Graphics, acquire(1 << 25)),
        (Queue::Graphics, Op::Event { event: 0x16, address: 0 }),
        (Queue::Graphics, Op::WriteData { dst: 5, pfp: true, address: VA, values: &[1, 2, 3], increment: false, confirm: false, abi_control: 0 }),
        (Queue::Compute, Op::Wait { bits64: true, function: 4, pfp: false, address: VA, reference: 1, mask: 1, poll: 10, abi_control: 0 }),
        (Queue::Graphics, Op::Draw { draw: Draw::IndirectMulti { indexed: false, offset: 0, count: 4, count_address: 0, stride: 32 }, modifier }),
        (Queue::Compute, Op::DispatchIndirect { address: VA, offset: 16, modifier: 0 }),
        (Queue::Graphics, Op::DispatchIndirect { address: 0, offset: 16, modifier: 0 }),
        (Queue::Graphics, Op::Predication { operation: 0, condition: false, wait: false, address: 0 }),
    ];
    for (queue, op) in forms {
        let size = encoder.size(&op, queue).unwrap_or_else(|error| panic!("{op:?}: {error}"));
        let bound = encoder.bound(op.kind(), queue).unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert!(size <= bound, "{op:?}: {size} > {bound}");
    }
}

/// `Core::waitForEvent` (SDK `src/agc/core/sync.cpp`): records a NOP for the label, a WRITE_DATA,
/// an end-of-pipe action and a wait with null addresses into a temporary buffer, copies them into
/// the DCB with `insertPackets`, and patches the copies (PLAN §5.3). Host packets hold no
/// addresses of their own, so the patched copy equals a fresh recording with the label.
#[test]
fn sdk_copies_patch_like_fresh_recordings() {
    use agcdrv::agc::cmd::patch::Patcher;
    use agcdrv::agc::target::Patch;
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let encoder = CommandEncoder::new(&tables);
    let patcher = Patcher::new(&tables);
    let commands = |label: u64| {
        [
            (Queue::Graphics, Op::Nop { dwords: 10, payload: None }),
            (Queue::Graphics, Op::WriteData { dst: 5, pfp: false, address: label, values: &[0], increment: true, confirm: true, abi_control: 0 }),
            (Queue::Any, Op::Release {
                event: 0x28,
                gcr: 0,
                address: label,
                data: ReleaseData::Value32(1),
                interrupt: 0,
                context: 0,
                destination: 1,
                cache_policy: 0,
            }),
            (Queue::Graphics, Op::Wait { bits64: false, function: 3, pfp: false, address: label, reference: 1, mask: 0xffff_ffff, poll: 10, abi_control: 0 }),
        ]
    };
    let record_all = |buffer: &mut CommandBuffer, label: u64| -> Vec<*mut u32> {
        commands(label).iter().map(|(queue, op)| record(&encoder, buffer, *queue, op).unwrap()).collect()
    };
    // Recorded with null addresses on the stack, then copied into the DCB behind other commands.
    let mut temporary = vec![0u32; 64];
    let mut staged = command_buffer(&mut temporary);
    let packets = record_all(&mut staged, 0);
    // SAFETY: both pointers are in `temporary`.
    let used = unsafe { staged.cursor_up.offset_from(staged.bottom) } as usize;
    let mut dcb = vec![0u32; 128];
    let at = 7;
    dcb[at..at + used].copy_from_slice(&temporary[..used]);
    let (dcb_base, temporary_base) = (dcb.as_mut_ptr(), temporary.as_ptr());
    let copy = |packet: *mut u32| -> *mut u32 {
        // SAFETY: `packet` is in `temporary`, and `dcb` holds the same words from `at`.
        unsafe { dcb_base.add(at + packet.offset_from(temporary_base) as usize) }
    };
    let label = copy(packets[0]) as u64 + 8;
    for (packet, patch) in [(1, Patch::WriteDataAddress(label)), (2, Patch::ReleaseAddress(label)), (3, Patch::WaitAddress(label))] {
        let command = copy(packets[packet]);
        // SAFETY: a command the encoder wrote (copied), which nothing else writes now.
        unsafe { patcher.command(command).and_then(|words| patcher.apply(words, Queue::Any, command as u64, patch)) }.unwrap();
    }
    let mut fresh_words = vec![0u32; 64];
    let mut fresh = command_buffer(&mut fresh_words);
    record_all(&mut fresh, label);
    assert_eq!(dcb[at..at + used], fresh_words[..used]);
}

#[test]
fn breadcrumbs_preserve_fixed_sdk_release_buffers_and_patch_neighbors() {
    use agcdrv::agc::cmd::patch::Patcher;
    let mut consts = constants();
    consts.breadcrumbs = 0x0000_0002_0000_1000;
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let encoder = CommandEncoder::new(&tables);
    let patcher = Patcher::new(&tables);
    assert_eq!(encoder.bound(Kind::Release, Queue::Any).unwrap(), 8);
    for interrupt in [0, 1, 2, 3, 4] {
        let op = Op::Release { event: 0x28, gcr: 0, address: VA,
            data: ReleaseData::Value64(17), interrupt, context: 0x123,
            destination: 0, cache_policy: 0 };
        // The SDK's stack temporary is exactly one native RELEASE_MEM (8 DW).
        let mut exact = [0u32; 8];
        let mut cb = command_buffer(&mut exact);
        assert_eq!(record(&encoder, &mut cb, Queue::Any, &op).unwrap(), exact.as_mut_ptr());
        assert_eq!(cb.cursor_up, cb.top);
        assert_eq!(exact[0] >> 8 & 0xff, 0x49);
        // Two releases fit a fixed 64-byte SDK buffer even with diagnostics enabled.
        let mut storage = [0xfeed_face; 16];
        let mut cb = command_buffer(&mut storage);
        record(&encoder, &mut cb, Queue::Any, &op).unwrap();
        record(&encoder, &mut cb, Queue::Any, &op).unwrap();
        assert_eq!(cb.cursor_up, cb.top);
        let neighbor = storage[8..].to_vec();
        let command = unsafe { patcher.command(storage.as_mut_ptr()) }.unwrap();
        assert_eq!(command.len(), 8);
        patcher.set_packet_predication(command, true).unwrap();
        assert_eq!(&storage[8..], neighbor);
        let command = unsafe { patcher.command(storage.as_mut_ptr()) }.unwrap();
        patcher.set_nop(command).unwrap();
        assert_eq!(&storage[8..], neighbor);
    }
}

/// PLAN §15: with breadcrumbs on, every draw and dispatch is recorded behind a breadcrumb of
/// its own address. The game gets the command's address, GetSize grows by the breadcrumb, and
/// nothing else changes.
#[test]
fn breadcrumbs_go_before_draws_and_dispatches_only() {
    const WORDS: u64 = 0x0000_0002_0000_1000;
    let plain_consts = constants();
    let mut marked_consts = constants();
    marked_consts.breadcrumbs = WORDS;
    let memory = Memory::default();
    let images = RenderedImages::default();
    let plain_tables = TableConverter::new(&plain_consts, &memory, &images);
    let marked_tables = TableConverter::new(&marked_consts, &memory, &images);
    let (plain, marked) = (CommandEncoder::new(&plain_tables), CommandEncoder::new(&marked_tables));
    let draw = Op::Draw { draw: Draw::Auto { count: 3 }, modifier: DrawModifier::default() };
    let dispatch = Op::Dispatch { groups: [1, 2, 3], modifier: 0 };
    for (queue, op, crumb) in [(Queue::Graphics, draw, 22), (Queue::Compute, dispatch, 20), (Queue::Any, dispatch, 20)] {
        let bare = plain.size(&op, queue).unwrap() as usize;
        assert_eq!(marked.size(&op, queue).unwrap() as usize, bare + crumb, "{queue:?}");
        let mut storage = vec![0u32; 64];
        let mut buffer = command_buffer(&mut storage);
        let command = record(&marked, &mut buffer, queue, &op).unwrap();
        assert_eq!(command, storage[crumb..].as_mut_ptr(), "the game patches the command, not its breadcrumb");
        assert_eq!(buffer.cursor_up, storage[crumb + bare..].as_mut_ptr());
        let mut expected = vec![0; crumb];
        HostPackets::new(&marked_consts).breadcrumb(queue, command as u64, &mut expected).unwrap();
        assert_eq!(storage[..crumb], expected, "{queue:?}: the breadcrumb of the command's own address");
        let mut expected = vec![0; bare];
        plain.write(&op, queue, &mut expected).unwrap();
        assert_eq!(storage[crumb..crumb + bare], expected, "{queue:?}");
    }
    let nop = Op::Nop { dwords: 4, payload: None };
    assert_eq!(marked.size(&nop, Queue::Graphics).unwrap(), plain.size(&nop, Queue::Graphics).unwrap());
}
