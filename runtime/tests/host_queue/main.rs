//! The host queue's batching (PLAN §9.1): when waiting stubs go to the kernel, the stub IBs, and
//! retiring batches by the hardware queue's serial. The kernel submission itself is a device test.

use agcdrv::agc::cmd::packets::HostPackets;
use agcdrv::agc::cmd::{DeviceConstants, HostGeneration};
use agcdrv::gpu::agc::queue::host::{BatchPolicy, HostQueue, Stub};
use agcdrv::gpu::agc::NOP_PAD;
use agcdrv::residency::Queue;
use std::time::{Duration, Instant};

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

#[test]
fn batches_go_when_the_queue_is_idle_full_or_waited_long_enough() {
    let policy = BatchPolicy::STANDARD;
    let now = Instant::now();
    let young = now - Duration::from_micros(100);
    let old = now - policy.max_wait;
    assert!(!policy.due(0, None, 0, now), "nothing waits");
    assert!(policy.due(1, Some(young), 0, now), "an idle queue takes work at once");
    assert!(!policy.due(1, Some(young), 1, now), "a running batch lets new stubs gather");
    assert!(policy.due(1, Some(old), 1, now), "but not past the longest wait (B77)");
    assert!(policy.due(policy.max_stubs, Some(young), 1, now), "a full batch goes");
}

#[test]
fn stubs_chain_to_the_game_buffers_and_retire_by_serial() {
    let consts = constants();
    let packets = HostPackets::new(&consts);
    let now = Instant::now();
    let mut graphics = HostQueue::new(Queue::Graphics, BatchPolicy::STANDARD);
    assert!(graphics.first() && !graphics.busy());
    for (index, dwords) in [16u32, 32, 48].into_iter().enumerate() {
        graphics.submit(Stub { address: 0x2_0000_0000 + index as u64 * 0x1000, dwords }, now);
    }
    let images = graphics.images(&packets).unwrap();
    assert_eq!(images.len(), 3);
    for (index, image) in images.iter().enumerate() {
        assert_eq!(image.len(), Stub::DWORDS);
        // Padding, then INDIRECT_BUFFER as the IB's last packet: a chain (bit 20) with VALID
        // (bit 23), as radv and PAL chain IBs. The MEC hangs on a chain followed by padding.
        assert_eq!(image[..4], [NOP_PAD; 4], "{image:x?}");
        assert_eq!(image[4], 0xc002_3f00, "{image:x?}");
        assert_eq!(u64::from(image[5]) | u64::from(image[6]) << 32, 0x2_0000_0000 + index as u64 * 0x1000);
        assert_eq!(image[7] & 0xfffff, 16 * (index as u32 + 1));
        assert_eq!(image[7] & (1 << 20 | 1 << 23), 1 << 20 | 1 << 23);
    }
    graphics.submitted(2, 5, now, now).unwrap();
    assert_eq!(graphics.report(0), "Graphics: completed #0, on the GPU [#5 (2 buffers, 0x200000000..0x200001000)], 1 buffers waiting");
    assert_eq!(graphics.stalled(now + Duration::from_secs(2), Duration::from_secs(1)).unwrap(),
        "Graphics: batch #5 (2 buffers, 0x200000000..0x200001000) has been on the GPU for 2.0 s; 0 batches behind it, 1 buffers waiting");
    assert!(graphics.stalled(now + Duration::from_secs(3), Duration::from_secs(1)).is_none());
    assert!(!graphics.first() && graphics.running());
    assert_eq!(graphics.images(&packets).unwrap().len(), 1, "one stub still waits");
    assert_eq!(graphics.retire(4), 0);
    assert_eq!(graphics.retire(5), 1);
    assert!(!graphics.running() && graphics.busy());
    graphics.submitted(1, 6, now, now).unwrap();
    assert_eq!(graphics.retire(6), 1);
    assert!(!graphics.busy());
    assert!(graphics.submitted(1, 7, now, now).is_err(), "a batch must carry waiting stubs");

    // The MEC has no IB2: its stubs are chains too.
    let mut compute = HostQueue::new(Queue::ComputeQueue(1), BatchPolicy::STANDARD);
    compute.submit(Stub { address: 0x3_0000_0000, dwords: 8 }, now);
    let image = &compute.images(&packets).unwrap()[0];
    assert_eq!((&image[..4], image[4]), (&[NOP_PAD; 4][..], 0xc002_3f00), "{image:x?}");
}
#[test]
fn tessellation_busy_retry_keeps_the_last_successfully_submitted_rings() {
    use agcdrv::agc::driver::TessellationRings;
    use agcdrv::gpu::agc::queue::tessellation::TessellationState;
    use agcdrv::{Error, ErrorKind};
    let initial = TessellationRings { factor: None, offchip: None };
    let changed = TessellationRings { factor: Some((0x20_0000, 0x2_0000)), offchip: Some(0x407) };
    let mut state = TessellationState::default();
    assert!(state.needs(initial));
    assert_eq!(state.submit(initial, || Err(Error::new(ErrorKind::Busy, "guest mappings changed during prepare"))).unwrap_err().kind, ErrorKind::Busy);
    assert!(state.needs(initial), "a first-batch retry still installs the driver's factor ring");
    assert_eq!(state.submit(initial, || Ok(1)).unwrap(), 1);
    assert!(!state.needs(initial));
    assert!(state.needs(changed));
    assert!(state.submit(changed, || Err(Error::new(ErrorKind::Busy, "queue admission deferred"))).is_err());
    assert!(!state.needs(initial));
    assert!(state.needs(changed), "a failed update must be emitted again on retry");
    assert_eq!(state.submit(changed, || Ok(2)).unwrap(), 2);
    assert!(!state.needs(changed));
}
