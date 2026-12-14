//! Ordered publication of the software texture LOD counters at getMipStats().

use super::packets::HostPackets;
use crate::agc::{
    header,
    target::{DmaEnd, Op, Queue},
};
use crate::amd::defs::{cp_gfx11::pfp, pkt3};
use crate::gpu::packets::{event, gcr};
use crate::{Error, Result};
use std::sync::atomic::{AtomicU64, Ordering};

pub const MARKER: u32 = 0x4150_534c;
pub const DWORDS: usize = 5;

static LIVE_TABLE: AtomicU64 = AtomicU64::new(0);

/// Publishes the live device's private LOD statistics table address, so that recording can
/// encode `getMipStats` as the copies that publish it.
pub fn set_live_table(address: u64) {
    LIVE_TABLE.store(address, Ordering::Release);
}

pub fn live_table() -> Option<u64> {
    let address = LIVE_TABLE.load(Ordering::Acquire);
    (address != 0).then_some(address)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Report {
    pub address: u64,
    pub bytes: u32,
}

impl Report {
    fn validate(self, queue: Queue) -> Result<Self> {
        if queue != Queue::Graphics {
            return Err(Error::invalid("LOD statistics require the graphics queue"));
        }
        if self.address == 0 && self.bytes == 0 {
            return Ok(self);
        }
        if self.address == 0
            || self.address & 63 != 0
            || self.bytes < shader::mip_stats::REPORT_SLOTS_OFFSET
            || self.bytes > shader::mip_stats::REPORT_BYTES
            || (self.bytes - shader::mip_stats::REPORT_SLOTS_OFFSET) % 8 != 0
            || self.address.checked_add(u64::from(self.bytes)).is_none()
        {
            return Err(Error::invalid("invalid LOD statistics report range"));
        }
        Ok(self)
    }

    pub fn words(self, queue: Queue) -> Result<[u32; DWORDS]> {
        self.validate(queue)?;
        Ok([
            header(pkt3::NOP, DWORDS as u32, 0)?,
            self.address as u32,
            (self.address >> 32) as u32,
            self.bytes,
            MARKER,
        ])
    }

    /// `table` contains the live shader counters followed by an immutable empty table.
    /// CP_SYNC and write confirmation finish each copy before reset or label publication.
    /// The caller retains these private words and both source tables through its fence.
    pub fn expand(self, packets: &HostPackets<'_>, queue: Queue, table: u64) -> Result<Vec<u32>> {
        self.validate(queue)?;
        if self.address == 0 {
            return Ok(self.words(queue)?.to_vec());
        }
        if table == 0
            || table & 7 != 0
            || table
                .checked_add(u64::from(shader::mip_stats::TABLE_BYTES) * 2)
                .is_none()
        {
            return Err(Error::invalid("invalid private LOD statistics table"));
        }
        let mut words = Vec::new();
        let mut emit = |op| -> Result<()> {
            let start = words.len();
            words.resize(start + packets.size(&op, queue)? as usize, 0);
            packets.write(&op, queue, &mut words[start..])
        };
        for kind in [event::PS_PARTIAL_FLUSH, event::CS_PARTIAL_FLUSH] {
            emit(Op::Event {
                event: kind,
                address: 0,
            })?;
        }
        emit(Op::Acquire {
            pfp: false,
            cb_db: 0,
            gcr: gcr::INVALIDATE_ALL,
            ranged: false,
            base: 0,
            size: 0,
            poll: 0,
        })?;
        let dma = |source, destination, bytes| Op::DmaData {
            pfp: false,
            source: DmaEnd::Memory(source),
            destination: DmaEnd::Memory(destination),
            bytes,
            wait_previous: true,
            confirm: false,
            abi_control: pfp::DMA_DATA::CP_SYNC.field.put(1),
        };
        let bytes = self.bytes - shader::mip_stats::REPORT_SLOTS_OFFSET;
        if bytes != 0 {
            emit(dma(
                table,
                self.address + u64::from(shader::mip_stats::REPORT_SLOTS_OFFSET),
                bytes,
            ))?;
        }
        emit(dma(
            table + u64::from(shader::mip_stats::TABLE_BYTES),
            table,
            shader::mip_stats::TABLE_BYTES,
        ))?;
        // Flush the copied report before exposing its completion word to the CPU or another queue.
        emit(Op::Acquire {
            pfp: false,
            cb_db: 0,
            gcr: gcr::GL2_WB,
            ranged: false,
            base: 0,
            size: 0,
            poll: 0,
        })?;
        emit(Op::WriteData {
            dst: 2,
            pfp: false,
            address: self.address,
            values: &[1],
            increment: true,
            confirm: true,
            abi_control: 0,
        })?;
        Ok(words)
    }
}
