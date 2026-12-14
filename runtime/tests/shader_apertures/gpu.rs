use super::*;
use agcdrv::backend::wddm::{Buffer, Device, MemoryKind};
use agcdrv::gpu::{packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE}, regs as host};
use shader::lowering::apertures::{PRIVATE_APERTURE, SHARED_APERTURE};

#[path = "kernels.rs"]
mod kernels;

/// Lanes whose address is in the shared aperture, then those in the private one; the others
/// name global memory.
const SHARED_LANES: std::ops::Range<u32> = 0..16;
const PRIVATE_LANES: std::ops::Range<u32> = 16..32;
/// The offset in a lane's scratch the kernel uses.
const SCRATCH_OFFSET: u32 = 8;
/// What a lane's scratch takes: the kernel's word and the ones below it.
const SCRATCH_BYTES_PER_LANE: u32 = 16;

fn words(buffer: &Buffer, count: usize) -> agcdrv::Result<Vec<u32>> {
    Ok(buffer.read()?[..count * 4].chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect())
}

/// A guest V# of `count` records of `stride` bytes.
fn buffer(address: u64, stride: u32, count: u32) -> [u32; 4] {
    [address as u32, (address >> 32) as u32 | (stride << 16), count, 0xfac | (22 << 12)]
}

#[test]
#[ignore = "requires mix AMD WDDM and a clear GPU gate"]
fn a_flat_store_reaches_the_lds_the_scratch_and_global_memory_by_its_address() -> Result<(), Box<dyn std::error::Error>> {
    const LANES: u32 = 64;
    let mut device = Device::open()?;
    let target = agcdrv::gpu::target::host_target(device.identity());
    assert!(target.is_gfx11_plus());
    let mut code = device.allocate_executable(65536)?;
    let mut output = device.allocate_kind(65536, MemoryKind::Readback)?;
    let mut global = device.allocate_kind(65536, MemoryKind::Readback)?;
    // Scratch for 16 waves on each of two shader engines, 1 KiB a wave.
    let scratch = device.allocate_kind(1 << 20, MemoryKind::Device)?;
    let wave_bytes = LANES * SCRATCH_BYTES_PER_LANE;
    let tmpring = (wave_bytes / 256) << 12 | 16;
    assert!(global.address() as u32 <= u32::MAX - LANES * 4, "the kernel adds to the low half only");

    let options = CompileOptions::new(target, ShaderStage::Compute, LANES as u8);
    // 16 user SGPRs, scratch, and one LDS block of 512 bytes.
    let interface = ShaderInterface { guest_pgm_rsrc1: Some(0), guest_pgm_rsrc2: Some(16 << 1 | 1 | 1 << 15), scratch_bytes_per_lane: SCRATCH_BYTES_PER_LANE, ..ShaderInterface::default() };
    let compiled = Compiler::new(target).compile_with_interface(kernels::STACK, options, &interface)?;
    code.write(0, &compiled.code_bytes())?;
    output.fill(0xcd)?;
    global.fill(0xcd)?;
    let mut user = [0u32; 16];
    user[..4].copy_from_slice(&buffer(output.address(), 16, LANES));
    user[4..6].copy_from_slice(&[global.address() as u32, (global.address() >> 32) as u32]);

    let mut stream = PacketStream::new_compute();
    stream.acquire_mem_global(gcr::GLK_INV | gcr::GLV_INV | gcr::GL1_INV | gcr::GL2_INV)?;
    stream.set(host::COMPUTE_PGM_LO, (code.address() >> 8) as u32)?;
    stream.set(host::COMPUTE_PGM_HI, (code.address() >> 40) as u32)?;
    stream.set(host::COMPUTE_PGM_RSRC1, compiled.pgm_rsrc1)?;
    stream.set(host::COMPUTE_PGM_RSRC2, compiled.pgm_rsrc2)?;
    stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
    stream.set(host::COMPUTE_TMPRING_SIZE, tmpring)?;
    stream.set_run(host::COMPUTE_DISPATCH_SCRATCH_BASE_LO, &[(scratch.address() >> 8) as u32, (scratch.address() >> 40) as u32])?;
    stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
    stream.set_run(host::COMPUTE_START, &[0, 0, 0])?;
    stream.set_run(host::COMPUTE_NUM_THREAD, &[LANES, 1, 1])?;
    stream.set_run(host::COMPUTE_USER_DATA, &user)?;
    stream.raw_packet(agcdrv::amd::defs::pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[1, 1, 1, 1])?;
    stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    let serial = device.submit_host(stream.words(), &[&code, &output, &global, &scratch])?;
    device.wait(serial)?;

    let (read, written) = (words(&output, LANES as usize * 4)?, words(&global, LANES as usize)?);
    for lane in 0..LANES {
        let (pushed, lds, private) = (0x1000 + lane, 0xdead_0000 | lane, 0xbeef_0000 | lane);
        let row = &read[lane as usize * 4..][..4];
        let global_address = global.address() + u64::from(lane) * 4;
        // What the lane read back from its LDS word and its scratch word, the address it
        // stored through, and its dword of the global buffer.
        let expected = if SHARED_LANES.contains(&lane) {
            ([pushed, private, lane * 4, SHARED_APERTURE << 16], 0xcdcd_cdcd)
        } else if PRIVATE_LANES.contains(&lane) {
            ([lds, pushed, SCRATCH_OFFSET, PRIVATE_APERTURE << 16], 0xcdcd_cdcd)
        } else {
            ([lds, private, global_address as u32, (global_address >> 32) as u32], pushed)
        };
        assert_eq!((row, written[lane as usize]), (&expected.0[..], expected.1), "lane {lane}");
    }
    println!("flat aperture store: {LANES} lanes checked");
    Ok(())
}
