//! The host queue of one guest queue (PLAN.html §9). Every guest submission becomes a stub, an
//! INDIRECT_BUFFER chain to the game's command buffer, and the stubs of a batch go to the kernel as
//! one submission, [preamble, stub × n]. A stub is an address and a length: nothing about the
//! commands is kept.

use crate::agc::cmd::packets::HostPackets;
use crate::agc::target::{Op, Queue as Engine};
use crate::gpu::agc::NOP_PAD;
use crate::residency::Queue;
use crate::{Error, Result};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// One guest submission: the game's command buffer, which a stub IB chains to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Stub {
    pub address: u64,
    pub dwords: u32,
}

impl Stub {
    /// Dwords of a stub IB: the chain and padding to the 8-dword IB granule.
    pub const DWORDS: usize = 8;
}

/// When the waiting stubs go to the kernel (PLAN §9.1): at once while the queue runs nothing;
/// otherwise when its batch has finished, when the batch is full, or when the oldest stub has
/// waited `max_wait`, so that work another queue waits for in the GPU is late by at most that
/// much (B77).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BatchPolicy {
    pub max_wait: Duration,
    pub max_stubs: usize,
}

impl BatchPolicy {
    /// The verified WDDM KMD takes eight IBs; preamble and main state setup occupy two. Other
    /// backends retain their existing admission policy, with flush applying its own final bound.
    #[cfg(all(feature = "wddm", target_os = "windows"))]
    pub const STANDARD: Self = Self { max_wait: Duration::from_micros(500), max_stubs: 6 };
    #[cfg(not(all(feature = "wddm", target_os = "windows")))]
    pub const STANDARD: Self = Self { max_wait: Duration::from_micros(500), max_stubs: 63 };

    /// Whether `waiting` stubs, the oldest queued at `oldest`, go now while `running` batches of
    /// the queue are on the GPU.
    pub fn due(&self, waiting: usize, oldest: Option<Instant>, running: usize, now: Instant) -> bool {
        waiting != 0
            && (running == 0
                || waiting >= self.max_stubs
                || oldest.is_some_and(|oldest| now.saturating_duration_since(oldest) >= self.max_wait))
    }
}

/// A batch on the GPU. Its stub count and the game buffers it starts and ends with are only
/// reported after a device failure (PLAN §15).
#[derive(Clone, Debug)]
struct Batch {
    serial: u64,
    /// The batch's game buffers: where a hung queue is, and the waits a process failure ends
    /// (D149).
    buffers: Vec<Stub>,
    /// When the kernel took it, and whether [`HostQueue::stalled`] has said that it stays.
    since: Instant,
    noticed: bool,
}

impl std::fmt::Display for Batch {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "#{} ({} buffers, 0x{:x}..0x{:x})",
            self.serial, self.buffers.len(), self.buffers[0].address,
            self.buffers.last().expect("nonempty host batch").address)
    }
}

/// The stubs of one guest queue and its batches on the GPU.
pub struct HostQueue {
    queue: Queue,
    policy: BatchPolicy,
    waiting: VecDeque<Stub>,
    oldest: Option<Instant>,
    running: VecDeque<Batch>,
    started: bool,
}

impl HostQueue {
    pub fn new(queue: Queue, policy: BatchPolicy) -> Self {
        Self { queue, policy, waiting: VecDeque::new(), oldest: None, running: VecDeque::new(), started: false }
    }

    /// Queues a guest submission.
    pub fn submit(&mut self, stub: Stub, now: Instant) {
        self.oldest.get_or_insert(now);
        self.waiting.push_back(stub);
    }

    /// Whether the waiting stubs go to the kernel now.
    pub fn due(&self, now: Instant) -> bool {
        self.policy.due(self.waiting.len(), self.oldest, self.running.len(), now)
    }

    /// Whether the queue's first batch is still to go: it carries the queue's initial state.
    pub fn first(&self) -> bool {
        !self.started
    }

    /// The stub IBs of the next batch, at most a batch's worth of the waiting stubs: an
    /// INDIRECT_BUFFER chain to each game buffer (the encoder's `Jump`, with the chain form each
    /// engine takes) as the IB's last packet, the padding before it, as radv and PAL
    /// (`GfxCmdStream::EndCommandBlock`) place a chain. The MEC hangs on a chain followed by
    /// padding (E-ibfetch); the PFP runs either. Hand them to the kernel and report the serial
    /// with [`Self::submitted`].
    pub fn images(&self, packets: &HostPackets<'_>) -> Result<Vec<Vec<u32>>> {
        self.images_for(packets, &self.next_stubs().collect::<Vec<_>>())
    }

    /// Build native stubs for the specified guest ranges. A range retains its original GPU VA.
    pub fn images_for(&self, packets: &HostPackets<'_>, stubs: &[Stub]) -> Result<Vec<Vec<u32>>> {
        let engine = match self.queue {
            Queue::Graphics => Engine::Graphics,
            Queue::Compute | Queue::ComputeQueue(_) => Engine::Compute,
        };
        stubs
            .iter()
            .take(self.policy.max_stubs)
            .map(|stub| {
                let mut image = vec![NOP_PAD; Stub::DWORDS];
                let chain = Op::Jump { target: stub.address, dwords: stub.dwords, chain: true, abi_control: 0 };
                let dwords = packets.size(&chain, engine)? as usize;
                packets.write(&chain, engine, &mut image[Stub::DWORDS - dwords..])?;
                Ok(image)
            })
            .collect()
    }

    /// The waiting stubs [`Self::images`] chains to, in order.
    pub fn next_stubs(&self) -> impl ExactSizeIterator<Item = Stub> + '_ {
        self.waiting.iter().copied().take(self.policy.max_stubs)
    }

    /// The first `stubs` waiting stubs went to the kernel as the batch with `serial`: `now` is
    /// the time the flush started with, which the stubs left behind wait from, and `sent` when
    /// the kernel took the batch (making its memory resident can take seconds before that).
    pub fn submitted(&mut self, stubs: usize, serial: u64, now: Instant, sent: Instant) -> Result<()> {
        if stubs == 0 || stubs > self.waiting.len() {
            return Err(Error::invalid("a host batch must carry waiting stubs"));
        }
        let buffers: Vec<Stub> = self.waiting.drain(..stubs).collect();
        self.oldest = (!self.waiting.is_empty()).then_some(now);
        self.running.push_back(Batch { serial, buffers, since: sent, noticed: false });
        self.started = true;
        Ok(())
    }

    /// The queue's oldest batch when it has been on the GPU for `after`, once for each batch:
    /// what a hang looks like before the system resets the engine, which completes the batch
    /// and leaves the failure report nothing to show (B110).
    pub fn stalled(&mut self, now: Instant, after: Duration) -> Option<String> {
        let behind = self.running.len().saturating_sub(1);
        let waiting = self.waiting.len();
        let batch = self.running.front_mut()?;
        let age = now.saturating_duration_since(batch.since);
        if batch.noticed || age < after {
            return None;
        }
        batch.noticed = true;
        Some(format!(
            "{:?}: batch {batch} has been on the GPU for {:.1} s; {behind} batches behind it, {waiting} buffers waiting",
            self.queue,
            age.as_secs_f64(),
        ))
    }

    /// After a device failure: the batches still on the GPU past `completed` and the stubs
    /// still waiting.
    pub fn report(&self, completed: u64) -> String {
        let running: Vec<String> = self
            .running
            .iter()
            .map(ToString::to_string)
            .collect();
        format!(
            "{:?}: completed #{completed}, on the GPU [{}], {} buffers waiting",
            self.queue,
            running.join(", "),
            self.waiting.len()
        )
    }

    /// Retires the batches the hardware queue has completed through `completed`; how many.
    pub fn retire(&mut self, completed: u64) -> usize {
        let before = self.running.len();
        while self.running.front().is_some_and(|batch| batch.serial <= completed) {
            self.running.pop_front();
        }
        before - self.running.len()
    }

    /// Whether stubs wait or batches run.
    pub fn busy(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    /// Buffers waiting to go to the GPU.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Whether batches of the queue are on the GPU.
    pub fn running(&self) -> bool {
        !self.running.is_empty()
    }

    /// When the oldest batch on the GPU was sent.
    pub fn oldest_since(&self) -> Option<Instant> {
        self.running.front().map(|batch| batch.since)
    }

    /// The game buffers of the oldest batch on the GPU: where a hung queue is.
    pub fn oldest_buffers(&self) -> &[Stub] {
        self.running.front().map_or(&[], |batch| &batch.buffers)
    }

    /// The batches on the GPU past `completed`, oldest first: their serials and game buffers.
    pub fn on_gpu(&self, completed: u64) -> impl Iterator<Item = (u64, &[Stub])> + '_ {
        self.running.iter().filter(move |batch| batch.serial > completed).map(|batch| (batch.serial, batch.buffers.as_slice()))
    }

    /// The oldest batch on the GPU, for mapped-fence diagnostics without retirement.
    pub fn front_serial(&self) -> Option<u64> { self.running.front().map(|batch| batch.serial) }
}
