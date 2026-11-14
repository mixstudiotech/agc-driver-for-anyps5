//! The GDS counter chain as a title records it: DMA_DATA clears a counter, `ds_append` counts in
//! it, DMA_DATA copies the count to the arguments of an indirect dispatch, and that dispatch
//! runs as many groups. The host has no GDS, so both DMA ends and the programs work on the
//! driver's GL2-cached stand-in.

#![cfg(all(windows, feature = "wddm"))]

use agcdrv::agc::{
    cmd::{packets::HostPackets, DeviceConstants, HostGeneration},
    target::{DmaEnd, Op, Queue},
};
use agcdrv::amd::defs::{cp_gfx11::pfp::DMA_DATA as D, pkt3};
use agcdrv::backend::wddm::{Device, MemoryKind, QueueKind, SubmitLayout};
use agcdrv::gpu::{
    packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE},
    regs as host,
};
use shader::{CompileOptions, Compiler, ShaderInterface, ShaderStage};

const WAVE: u8 = 64;
/// Thread groups of the frames: every group is one wave that appends its lanes.
const GROUPS: [u32; 4] = [1, 3, 5, 2];
const PROGRAM_BYTES: usize = 4096;
/// The SDK's `CachePolicy` values Ghost of Yotei records: kBypass for the GDS end of a clear and
/// of a copy, kNoalloc for the immediate of a clear.
const BYPASS: u32 = 3;
const NOALLOC: u32 = 2;
/// Where the readback buffer holds the counts of the indirect dispatches and their arguments.
const INDIRECT_COUNTS: usize = 0x40;
const ARGUMENTS: usize = 0x100;
/// Groups of the dispatch whose program addresses its range from zero.
const RANGE_GROUPS: u32 = 2;

/// `s_mov_b32 m0, counter << 16 | 0xffff; ds_append v1 gds; s_endpgm`.
fn counting_program(counter: u32) -> [u32; 5] {
    [0xbefc_03ff, counter << 16 | 0xffff, 0xd8fa_0000, 0x0100_0000, 0xbf81_0000]
}

/// `s_mov_b32 m0, range << 16 | 0xffff; v_mov_b32 v0, 0; v_mov_b32 v1, 1; ds_add_u32 v0, v1 gds;
/// s_endpgm`: every lane adds one to the first dword of the range M0 names, which it addresses
/// from zero as a title's programs do.
fn adding_program(range: u32) -> [u32; 7] {
    [0xbefc_03ff, range << 16 | 0xffff, 0x7e00_0280, 0x7e02_0281, 0xd802_0000, 0x0000_0100, 0xbf81_0000]
}

/// Four frames of clear, count and copy in one submission of each queue kind, as consecutive
/// passes of a title's command buffer are: no frame may see the frame before it. On the compute
/// queue, where a title's tile lists run, each count is also the group count of an indirect
/// dispatch right after its copy: the dispatch must see this frame's count, which it does only
/// if the copy has finished when the next packet starts.
#[test]
#[ignore = "requires the dedicated AMD WDDM device"]
fn a_copied_count_is_what_the_program_counted_since_the_clear() -> Result<(), Box<dyn std::error::Error>> {
    let mut device = Device::open()?;
    device.open_compute_queue()?;
    let mut code = device.allocate_executable(PROGRAM_BYTES * 6)?;
    let mut gds = device.allocate_kind(0x2_0000, MemoryKind::Device)?;
    gds.fill(0)?;
    let mut out = device.allocate_kind(4096, MemoryKind::Readback)?;
    let constants = DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: gds.address(),
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Default::default(),
    };
    let encoder = HostPackets::new(&constants);
    let target = agcdrv::gpu::target::host_target(device.identity());
    let options = CompileOptions::new(target, ShaderStage::Compute, WAVE);
    let interface = ShaderInterface { gds_buffer: Some(gds.address()), ..ShaderInterface::default() };
    let expected: Vec<u32> = GROUPS.iter().map(|groups| groups * u32::from(WAVE)).collect();
    let word = |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());

    for (slot, queue) in [QueueKind::Graphics, QueueKind::Compute].into_iter().enumerate() {
        let counter = 0x1000 * (slot as u32 + 1);
        let (indirect_counter, range) = (counter + 0x100, counter + 0x200);
        let compiler = Compiler::new(target);
        let mut programs = Vec::new();
        for (index, words) in [&counting_program(counter)[..], &counting_program(indirect_counter)[..], &adding_program(range)[..]].into_iter().enumerate() {
            let compiled = compiler.compile_with_interface(words, options, &interface)?;
            let at = (slot * 3 + index) * PROGRAM_BYTES;
            code.write(at, &compiled.code_bytes())?;
            programs.push((code.address() + at as u64, compiled.pgm_rsrc1, compiled.pgm_rsrc2));
        }
        out.fill(0xa5)?;
        // The arguments of the indirect dispatches: the copies write the first of {x, 1, 1}.
        out.write(ARGUMENTS, &[0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0])?;
        let arguments = out.address() + ARGUMENTS as u64;

        let graphics = queue == QueueKind::Graphics;
        let guest_queue = if graphics { Queue::Graphics } else { Queue::Compute };
        let sync = D::CP_SYNC.field.put(u32::from(graphics));
        let emit = |stream: &mut PacketStream, op: Op<'_>| -> agcdrv::Result<()> {
            let mut words = vec![0; encoder.size(&op, guest_queue)? as usize];
            encoder.write(&op, guest_queue, &mut words)?;
            stream.extend(&words);
            Ok(())
        };
        // As a title records them on a compute command buffer: with the write confirm, which
        // has the console's MEC wait for the transfer.
        let dma = |stream: &mut PacketStream, source, destination, policy: u32| {
            emit(stream, Op::DmaData { pfp: false, source, destination, bytes: 4, wait_previous: true, confirm: false, abi_control: sync | policy })
        };
        let bind = |stream: &mut PacketStream, &(program, rsrc1, rsrc2): &(u64, u32, u32)| -> agcdrv::Result<()> {
            stream.set(host::COMPUTE_PGM_LO, (program >> 8) as u32)?;
            stream.set(host::COMPUTE_PGM_HI, (program >> 40) as u32)?;
            stream.set(host::COMPUTE_PGM_RSRC1, rsrc1)?;
            stream.set(host::COMPUTE_PGM_RSRC2, rsrc2)
        };
        let clear = D::SRC_CACHE_POLICY.field.put(NOALLOC) | D::DST_CACHE_POLICY.field.put(BYPASS);
        let copy = D::SRC_CACHE_POLICY.field.put(BYPASS);

        let mut stream = PacketStream::new_compute();
        stream.acquire_mem_global(gcr::GLK_INV | gcr::GLV_INV | gcr::GL1_INV | gcr::GL2_INV)?;
        stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
        stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
        stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
        stream.set_run(host::COMPUTE_START, &[0, 0, 0])?;
        stream.set_run(host::COMPUTE_NUM_THREAD, &[u32::from(WAVE), 1, 1])?;
        stream.set_run(host::COMPUTE_USER_DATA, &[0; 16])?;
        // A program's range starts at the base it has in M0, not at the start of the GDS.
        bind(&mut stream, &programs[2])?;
        dma(&mut stream, DmaEnd::Data(0), DmaEnd::Gds(range), clear)?;
        stream.raw_packet(pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[RANGE_GROUPS, 1, 1, 1])?;
        stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
        for (frame, &groups) in GROUPS.iter().enumerate() {
            bind(&mut stream, &programs[0])?;
            dma(&mut stream, DmaEnd::Data(0), DmaEnd::Gds(counter), clear)?;
            stream.raw_packet(pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[groups, 1, 1, 1])?;
            // The title's own sequence between its count and its copy.
            stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
            stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
            stream.acquire_mem_global(gcr::GLV_INV | gcr::GL1_INV)?;
            let cell = out.address() + frame as u64 * 4;
            dma(&mut stream, DmaEnd::Gds(counter), DmaEnd::Memory(cell), copy)?;
            if graphics {
                continue;
            }
            // The count as the groups of the next dispatch, with nothing between the copy and
            // its reader but the reader's own state.
            dma(&mut stream, DmaEnd::Data(0), DmaEnd::Gds(indirect_counter), clear)?;
            dma(&mut stream, DmaEnd::Gds(counter), DmaEnd::Memory(arguments), copy)?;
            bind(&mut stream, &programs[1])?;
            emit(&mut stream, Op::DispatchIndirect { address: arguments, offset: 0, modifier: 0 })?;
            stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
            let cell = out.address() + (INDIRECT_COUNTS + frame * 4) as u64;
            dma(&mut stream, DmaEnd::Gds(indirect_counter), DmaEnd::Memory(cell), copy)?;
        }
        // The CPU reads the counter's last value from memory.
        stream.acquire_mem_global(gcr::GL2_WB)?;
        let serial = device.queue_host_on(queue, stream.words(), &[&code, &gds, &out], SubmitLayout::Single)?;
        device.wait_on(queue, serial)?;

        let read = out.read()?;
        let copied: Vec<u32> = (0..GROUPS.len()).map(|frame| word(&read, frame * 4)).collect();
        let indirect: Vec<u32> = (0..GROUPS.len()).map(|frame| word(&read, INDIRECT_COUNTS + frame * 4)).collect();
        let share = gds.read()?;
        let (last, ranged, start) = (word(&share, counter as usize), word(&share, range as usize), word(&share, 0));
        println!("gds-chain queue={queue:?} copied={copied:?} indirect={indirect:?} last={last} range={ranged} start={start} expected={expected:?}");
        assert_eq!(copied, expected, "{queue:?}: the counts the copies delivered");
        assert_eq!(last, expected[GROUPS.len() - 1], "{queue:?}: the counter after the last frame");
        assert_eq!((ranged, start), (RANGE_GROUPS * u32::from(WAVE), 0), "{queue:?}: a program counts in the range M0 names");
        if !graphics {
            let groups: Vec<u32> = expected.iter().map(|count| count * u32::from(WAVE)).collect();
            assert_eq!(indirect, groups, "{queue:?}: each indirect dispatch ran the groups its frame counted");
        }
    }
    device.wait_idle()?;
    Ok(())
}
