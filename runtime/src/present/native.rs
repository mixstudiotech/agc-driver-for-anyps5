//! GPU display-conversion packets: the main image and the immutable overlay snapshot.
use super::kernels::display_convert;
use crate::{amd::defs::pkt3, gpu::{packets::{PacketStream, SHADER_TYPE_COMPUTE}, regs as host}, Error, Result};
use shader::ShaderArtifact;

/// Every CU of every shader engine may run the dispatch.
const ALL_CUS: u32 = 0xffff_ffff;
/// COMPUTE_DISPATCH_INITIATOR: COMPUTE_SHADER_EN, FORCE_START_AT_000 and CS_W32_EN.
const CS_SHADER_EN: u32 = 1 << 0;
const CS_FORCE_START_AT_000: u32 = 1 << 2;
const CS_W32_EN: u32 = 1 << 15;
/// EVENT_WRITE CS_PARTIAL_FLUSH.
const EVENT_CS_PARTIAL_FLUSH: u32 = 0x07;
const EVENT_INDEX_PARTIAL_FLUSH: u32 = 4;
/// ACQUIRE_MEM GCR_CNTL: invalidate the instruction, scalar, vector, GL1 and GL2 caches before
/// the kernel reads its code, parameters and source; write back and invalidate GL2 and the
/// metadata cache after it, so D3D12's copy sees the pixels.
const GCR_GLI_INV: u32 = 1 << 0;
const GCR_GLM_WB: u32 = 1 << 4;
const GCR_GLK_INV: u32 = 1 << 7;
const GCR_GLV_INV: u32 = 1 << 8;
const GCR_GL1_INV: u32 = 1 << 9;
const GCR_GL2_INV: u32 = 1 << 14;
const GCR_GL2_WB: u32 = 1 << 15;
const INVALIDATE_READ_CACHES: u32 =
    GCR_GLI_INV | GCR_GLK_INV | GCR_GLV_INV | GCR_GL1_INV | GCR_GL2_INV;
const WRITE_BACK: u32 = GCR_GLM_WB | GCR_GL2_WB | GCR_GL2_INV | GCR_GLV_INV | GCR_GL1_INV;

/// The host PM4 of one conversion on the graphics ring: invalidate the read caches, dispatch the
/// translated kernel at `code` with the parameter block at `params`, wait for it and write its
/// pixels back. The caller signals F_ready after the submission.
pub fn conversion_stream(
    artifact: &ShaderArtifact,
    code: u64,
    params: u64,
    groups: [u32; 3],
) -> Result<Vec<u32>> {
    conversion_passes(artifact, code, &[(params, groups)], false)
}

/// [`conversion_stream`] with one dispatch per pass, in order (the main buffer, then the overlay
/// plane over it): each pass waits for the one before and reads its pixels through invalidated
/// vector and GL1 caches.
pub fn conversion_passes(
    artifact: &ShaderArtifact,
    code: u64,
    passes: &[(u64, [u32; 3])],
    compute: bool,
) -> Result<Vec<u32>> {
    conversion_passes_with_masks(artifact, code, passes, compute, &[ALL_CUS, ALL_CUS, ALL_CUS, ALL_CUS, 0, 0, 0, 0])
}

/// [`conversion_passes`] using the adapter's per-SE compute CU masks (and clean GFX12 SH defaults).
pub fn conversion_passes_with_masks(
    artifact: &ShaderArtifact,
    code: u64,
    passes: &[(u64, [u32; 3])],
    compute: bool,
    compute_masks: &[u32; 8],
) -> Result<Vec<u32>> {
    let Some(&(first, _)) = passes.first() else {
        return Err(Error::invalid("present: a conversion needs a pass"));
    };
    let host_gen = crate::agc::cmd::HostGeneration::for_isa(artifact.options.target);
    let mut stream = PacketStream::for_host(host_gen, compute);
    // One dispatch needs 62 dwords (plus extra SH clears on gfx12). Each extra plane adds 19.
    stream.reserve(84 + 19 * (passes.len() - 1));
    stream.acquire_mem_global(INVALIDATE_READ_CACHES)?;
    stream.set_run(host::COMPUTE_START, &[0; 3])?;
    stream.set_run(host::COMPUTE_NUM_THREAD, &[display_convert::GROUP_THREADS, 1, 1])?;
    stream.set_run(host::COMPUTE_PGM_LO, &[(code >> 8) as u32, (code >> 40) as u32 & 0xff])?;
    stream.set_run(host::COMPUTE_PGM_RSRC1, &[artifact.pgm_rsrc1, artifact.pgm_rsrc2])?;
    stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
    stream.set_run(host::COMPUTE_STATIC_THREAD_MGMT_SE0, &compute_masks[..2])?;
    stream.set_run(host::COMPUTE_STATIC_THREAD_MGMT_SE2, &compute_masks[2..4])?;
    if host_gen == crate::agc::cmd::HostGeneration::Gfx12 {
        use crate::amd::defs::gfx12;
        stream.set(host::HostRegister::new(gfx12::COMPUTE_PERFCOUNT_ENABLE::OFFSET), 0)?;
        stream.set_run(host::HostRegister::new(gfx12::COMPUTE_DISPATCH_PKT_ADDR_LO::OFFSET), &[0, 0])?;
        stream.set(host::HostRegister::new(gfx12::COMPUTE_STATIC_THREAD_MGMT_SE8::OFFSET), 0)?;
        stream.set_run(host::COMPUTE_STATIC_THREAD_MGMT_SE4, &compute_masks[4..])?;
        stream.set_run(host::COMPUTE_USER_ACCUM, &[0; 4])?;
        stream.set(host::COMPUTE_DISPATCH_TUNNEL, 0)?;
    }
    stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
    stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
    stream.set_run(host::COMPUTE_USER_DATA, &[first as u32, (first >> 32) as u32])?;
    let wave32 = if artifact.options.wave64() { 0 } else { CS_W32_EN };
    for (index, &(params, [x, y, z])) in passes.iter().enumerate() {
        if index > 0 {
            stream.event_write(EVENT_CS_PARTIAL_FLUSH, EVENT_INDEX_PARTIAL_FLUSH)?;
            stream.acquire_mem_global(GCR_GLV_INV | GCR_GL1_INV)?;
            stream.set_run(host::COMPUTE_USER_DATA, &[params as u32, (params >> 32) as u32])?;
        }
        let initiator = CS_SHADER_EN | CS_FORCE_START_AT_000 | wave32;
        stream.raw_packet(pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[x, y, z, initiator])?;
    }
    stream.event_write(EVENT_CS_PARTIAL_FLUSH, EVENT_INDEX_PARTIAL_FLUSH)?;
    stream.acquire_mem_global(WRITE_BACK)?;
    Ok(stream.into_words())
}
