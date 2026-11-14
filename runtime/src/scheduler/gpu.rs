//! The host queues, device and guest residency for GPU execution.

use crate::{
    residency::{GuestResidency, Queue, ResidencyDevice, ResidencyWindow},
    Result,
};

/// The device as GPU execution uses it beyond residency: its host queues.
pub trait HostQueues: ResidencyDevice {
    fn open_queue(&mut self, _queue: Queue) -> Result<()> { Ok(()) }
    fn available(&mut self, _queue: Queue) -> bool { true }
}

/// GPU execution on one device.
pub struct GpuQueues<W: ResidencyWindow> {
    pub residency: GuestResidency<W>,
    pub device: W::Device,
}

impl<W> GpuQueues<W>
where
    W: ResidencyWindow,
    W::Device: HostQueues,
{
    pub fn new(residency: GuestResidency<W>, device: W::Device) -> Self {
        Self { residency, device }
    }

    pub fn wait_idle(&mut self) -> Result<()> {
        self.device.wait_idle()
    }
}

/// The device's queues.
#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
mod platform {
    use super::*;
    use crate::{backend::QueueKind, residency::PlatformWindow, Device};

    fn kind(queue: Queue) -> QueueKind {
        match queue {
            Queue::Graphics => QueueKind::Graphics,
            Queue::Compute => QueueKind::Compute,
            Queue::ComputeQueue(index) => QueueKind::ComputeQueue(index),
        }
    }

    impl HostQueues for Device {
        fn open_queue(&mut self, queue: Queue) -> Result<()> {
            match queue {
                Queue::Graphics => Ok(()),
                Queue::Compute => self.open_compute_queue().map(|_| ()),
                Queue::ComputeQueue(index) => self.open_guest_compute_queue(index).map(|_| ()),
            }
        }

        fn available(&mut self, queue: Queue) -> bool {
            self.can_queue_host_on(kind(queue))
        }
    }

    /// GPU execution on this platform's device.
    pub type LiveQueues = GpuQueues<PlatformWindow>;
}

#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
pub use platform::LiveQueues;
