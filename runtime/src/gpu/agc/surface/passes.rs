//! GPU copies and fills for the resource side.

use crate::amd::surface::retile::{CopyDispatch, COPY_GROUP_THREADS, COPY_PARAM_DWORDS};
use crate::gpu::packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE};
use crate::gpu::regs as host;
use crate::{Error, Result};

/// Bytes each dispatch's parameter block takes in the parameter memory of a pass.
pub const PARAM_STRIDE: u64 = 512;

/// What one DMA_DATA moves, as radv's `cp_dma_max_byte_count`, word aligned.
const DMA_MAX_BYTES: u64 = 32764;

/// The element-copy kernel as the host runs it: its code address and resource registers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CopyKernel {
    pub address: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    /// Waves of 32 lanes (`CS_W32_EN`) rather than 64.
    pub wave32: bool,
}

/// WRITE_DATA control: the memory destination, write confirmed.
const WRITE_DATA_MEMORY_CONFIRMED: u32 = (5 << 8) | (1 << 20);
const COMPUTE_SHADER_EN: u32 = 1;
const CS_W32_EN: u32 = 1 << 15;
const INVALIDATE: u32 = gcr::GLK_INV | gcr::GLV_INV | gcr::GL1_INV;

/// Waits until the work before is idle on the queue, with what it rendered visible to the copy
/// kernel: a PWS CACHE_FLUSH_AND_INV_TS release and wait on graphics, CS_PARTIAL_FLUSH on compute.
fn wait_idle(stream: &mut PacketStream, compute: bool) -> Result<()> {
    if compute {
        return stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH);
    }
    stream.release_mem_pws(event::CACHE_FLUSH_AND_INV_TS_EVENT, gcr::RELEASE_GLM_WB | gcr::RELEASE_GLM_INV | gcr::RELEASE_SEQ_FORWARD)?;
    stream.acquire_mem_pws_wait()
}

/// WRITE_DATA of `words` to memory at `address`.
fn write_words(stream: &mut PacketStream, address: u64, words: &[u32]) -> Result<()> {
    let mut body = Vec::with_capacity(3 + words.len());
    body.extend([WRITE_DATA_MEMORY_CONFIRMED, address as u32, (address >> 32) as u32]);
    body.extend_from_slice(words);
    stream.raw_packet(crate::amd::defs::pkt3::WRITE_DATA, 0, &body)
}

impl CopyKernel {
    /// Sets the kernel's program registers (the user data and the dispatch follow per block).
    pub fn emit_program(&self, stream: &mut PacketStream) -> Result<()> {
        stream.set(host::COMPUTE_PGM_LO, (self.address >> 8) as u32)?;
        stream.set(host::COMPUTE_PGM_HI, (self.address >> 40) as u32 & 0xff)?;
        stream.set(host::COMPUTE_PGM_RSRC1, self.rsrc1)?;
        stream.set(host::COMPUTE_PGM_RSRC2, self.rsrc2)?;
        stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
        stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
        stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
        stream.set_run(host::COMPUTE_START, &[0, 0, 0])?;
        stream.set_run(host::COMPUTE_NUM_THREAD, &[COPY_GROUP_THREADS, 1, 1])
    }

    /// One dispatch of the kernel over the parameter block at `params`.
    pub fn emit_dispatch(&self, stream: &mut PacketStream, params: u64, groups: [u32; 3]) -> Result<()> {
        let initiator = COMPUTE_SHADER_EN | if self.wave32 { CS_W32_EN } else { 0 };
        stream.set_run(host::COMPUTE_USER_DATA, &[params as u32, (params >> 32) as u32])?;
        let [x, y, z] = groups;
        stream.raw_packet(crate::amd::defs::pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[x, y, z, initiator])
    }

    /// PM4 of a copy pass: after earlier work is idle, each dispatch's parameter block goes to
    /// `params` by WRITE_DATA, the shader caches are invalidated and the kernel runs; work after
    /// the pass waits for it with the same caches invalidated. The parameter memory is written on
    /// the queue's own timeline, so every pass of a queue can use the same blocks.
    pub fn emit_pass(&self, stream: &mut PacketStream, compute: bool, dispatches: &[CopyDispatch], params: u64) -> Result<()> {
        if params % 256 != 0 {
            return Err(Error::invalid(format!("copy-pass parameters at {params:#x} are not 256-byte aligned")));
        }
        wait_idle(stream, compute)?;
        for (index, dispatch) in dispatches.iter().enumerate() {
            write_words(stream, params + PARAM_STRIDE * index as u64, &dispatch.params)?;
        }
        stream.acquire_mem_global(INVALIDATE)?;
        self.emit_program(stream)?;
        for (index, dispatch) in dispatches.iter().enumerate() {
            self.emit_dispatch(stream, params + PARAM_STRIDE * index as u64, dispatch.groups)?;
        }
        wait_idle(stream, compute)?;
        stream.acquire_mem_global(INVALIDATE)
    }
}

const _: () = assert!(PARAM_STRIDE as usize >= COPY_PARAM_DWORDS * 4);

/// Fills guest memory at `address` with the 32-bit `pattern`, through L2 at both ends as radv's
/// CP DMA does.
pub fn emit_memory_fill(stream: &mut PacketStream, compute: bool, address: u64, bytes: u64, pattern: u32) -> Result<()> {
    emit_dma(stream, compute, None, address, bytes, pattern)
}

/// An explicit clear on a graphics queue after the last writer, with
/// the depth caches flushed and invalidated at both boundaries.
pub fn clear_depth_plane(stream: &mut PacketStream, address: u64, bytes: u64, bits: u32) -> Result<()> {
    wait_idle(stream, false)?;
    emit_memory_fill(stream, false, address, bytes, bits)?;
    wait_idle(stream, false)
}

/// Copies `bytes` (whole dwords) from `source` to `destination` by CP DMA, through L2 at both
/// ends; on graphics the CP waits for each copy (CP_SYNC).
pub fn emit_memory_copy(stream: &mut PacketStream, compute: bool, source: u64, destination: u64, bytes: u64) -> Result<()> {
    emit_dma(stream, compute, Some(source), destination, bytes, 0)
}

fn emit_dma(stream: &mut PacketStream, compute: bool, source: Option<u64>, address: u64, bytes: u64, pattern: u32) -> Result<()> {
    use crate::amd::defs::cp_gfx11::meg::DMA_DATA as D;
    let end = address + (bytes & !3);
    let mut cursor = address;
    while cursor < end {
        let count = (end - cursor).min(DMA_MAX_BYTES);
        let mut packet = [0u32; D::WORDS as usize];
        match source {
            Some(source) => {
                let from = source + (cursor - address);
                D::SRC_SEL.set(&mut packet, D::enums::src_sel::SRC_ADDR_USING_L2);
                packet[2] = from as u32;
                packet[3] = (from >> 32) as u32;
            }
            None => {
                D::SRC_SEL.set(&mut packet, D::enums::src_sel::DATA);
                packet[2] = pattern;
            }
        }
        D::DST_SEL.set(&mut packet, D::enums::dst_sel::DST_ADDR_USING_L2);
        if !compute {
            D::CP_SYNC.set(&mut packet, 1);
        }
        packet[4] = cursor as u32;
        packet[5] = (cursor >> 32) as u32;
        D::BYTE_COUNT.set(&mut packet, count as u32);
        stream.raw_packet(D::OPCODE, 0, &packet[1..])?;
        cursor += count;
    }
    Ok(())
}
