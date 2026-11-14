//! The whole HostDevice on the GPU: two guest queues, a semaphore between them, a nested call,
//! a conditional end-of-pipe action and the event its interrupt triggers when the batch completes.
use super::upload::{Upload, BASE, BYTES};
use agcdrv::agc::{
    cmd::Encoders,
    driver::{
        anyps5::{EventQueues, GuestArena},
        device::{Engine, Submission},
        flips::Flips,
        Driver,
    },
    target::{Op, Queue, ReleaseData},
};
use agcdrv::gpu::{
    agc::{device::HostDevice, Amd},
    packets::event,
};
use shader::TargetIsa;
use std::{
    ffi::c_void,
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

/// Triggers of the graphics queue's event, and the data of the last.
static TRIGGERS: AtomicU64 = AtomicU64::new(0);
static DATA: AtomicU64 = AtomicU64::new(0);
impl EventQueues for Upload {
    fn add_data_event(&self, _: i64, _: u64, _: i16, _: u16, _: i64, _: *mut c_void) -> i32 {
        0
    }
    fn delete(&self, _: i64, _: u64, _: i16) -> i32 {
        0
    }
    fn trigger(&self, _: i64, _: u64, _: i16, data: &mut u64) -> i32 {
        DATA.store(*data, Ordering::Release);
        TRIGGERS.fetch_add(1, Ordering::Release);
        0
    }
}

/// Graphics waits on a semaphore in its command buffer, then calls a buffer whose end-of-pipe
/// action runs only if a word the compute queue writes is set. Compute writes the word and
/// signals. The label is written, the graphics queue's event is triggered when its batch
/// completes, and the semaphore is back at zero. The compute queue has run a batch before, as
/// a title's queue has by the time another waits for it.
#[test]
#[ignore = "requires a WDDM AMD GPU and real section-backed guest imports"]
fn a_semaphore_a_nested_call_and_a_conditional_eop_run_through_the_device() -> super::Outcome<()> {
    scenario(true)
}

/// The same with the compute queue's first batch arriving while graphics already waits for it.
/// On mix that batch often does not run until graphics goes on (5 runs of 6 on 2026-11-21,
/// Bottleneck B88): the test lets graphics go after 1.5 s and fails, without a GPU timeout.
#[test]
#[ignore = "requires a WDDM AMD GPU; known to fail on mix (B88): a guest queue's first batch while graphics waits for it"]
fn a_compute_queues_first_batch_runs_while_graphics_waits_for_it() -> super::Outcome<()> {
    scenario(false)
}

fn scenario(compute_has_run: bool) -> super::Outcome<()> {
    const CALLED: u64 = BASE + 0x800;
    const PRODUCER: u64 = BASE + 0xc00;
    const COUNT: u64 = BASE + 0x1000;
    const LABEL: u64 = COUNT + 8;
    const DONE: u64 = LABEL + 8;
    const CONDITION: u64 = DONE + 8;
    TRIGGERS.store(0, Ordering::Release);
    DATA.store(0, Ordering::Release);
    let arena = Arc::new(Upload::new()?);
    let flips = Arc::new(Flips::default());
    let mut device = HostDevice::open(&Amd::new(TargetIsa::Gfx115)?, flips.clone(), arena.clone())?;
    let registrations = &Driver::get().registrations;
    registrations.add(&*arena, 1, 0, 1, std::ptr::null_mut()).unwrap();
    let encode = |op: Op<'_>, queue| -> agcdrv::Result<Vec<u32>> {
        let encoder = Encoders::get()?.encoder();
        let mut words = vec![0; encoder.size(&op, queue)? as usize];
        encoder.write(&op, queue, &mut words)?;
        Ok(words)
    };
    let write = |address, words: &[u32], queue| {
        encode(
            Op::WriteData {
                dst: 5,
                pfp: false,
                address,
                values: words,
                increment: true,
                confirm: true,
                abi_control: 0,
            },
            queue,
        )
    };
    let semaphore = |signal, queue| encode(Op::Semaphore { address: COUNT, signal, set_one: false, abi_control: 0 }, queue);
    let eop = encode(
        Op::Release {
            event: event::BOTTOM_OF_PIPE_TS,
            gcr: 0,
            address: LABEL,
            data: ReleaseData::Value64(0xfedc_ba98_7654_3210),
            interrupt: 2,
            context: 0x31,
            destination: 0,
            cache_policy: 0,
        },
        Queue::Graphics,
    )?;
    // The called buffer: the end-of-pipe action, skipped while the condition word is zero.
    let mut called = encode(Op::CondExec { address: CONDITION, dwords: eop.len() as u32 }, Queue::Graphics)?;
    called.extend(&eop);
    let mut graphics = semaphore(false, Queue::Graphics)?;
    graphics.extend(encode(
        Op::Jump { target: CALLED, dwords: called.len() as u32, chain: false, abi_control: 0 },
        Queue::Graphics,
    )?);
    graphics.extend(write(DONE, &[0xfeed], Queue::Graphics)?);
    let mut producer = write(CONDITION, &[1], Queue::Compute)?;
    producer.extend(semaphore(true, Queue::Compute)?);
    let mut bytes = vec![0u8; 0x1020];
    for (address, words) in [(BASE, &graphics), (CALLED, &called), (PRODUCER, &producer)] {
        let offset = (address - BASE) as usize;
        for (dst, value) in bytes[offset..].chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
    }
    unsafe {
        arena.write(&bytes)?;
    }
    let view = arena.map_import_alias(BASE, BYTES).unwrap();
    let dword = |address| {
        unsafe { AtomicU32::from_ptr(view.as_ptr().cast::<u8>().add((address - BASE) as usize).cast()) }
            .load(Ordering::Acquire)
    };
    device.synchronize()?;
    let word = |address: u64| unsafe { AtomicU32::from_ptr(view.as_ptr().cast::<u8>().add((address - BASE) as usize).cast()) };
    if compute_has_run {
        // The producer's first five dwords: its write of the condition word.
        device.submit(&Submission { queue: 0x20, address: PRODUCER, dwords: 5 })?;
        let deadline = Instant::now() + Duration::from_millis(1000);
        while device.busy() {
            device.poll()?;
            if Instant::now() >= deadline {
                return Err("the compute queue's first batch did not finish".into());
            }
        }
        word(CONDITION).store(0, Ordering::Release);
    }
    device.submit(&Submission { queue: 0, address: BASE, dwords: graphics.len() as u32 })?;
    assert!(device.busy());
    assert_eq!(dword(DONE), 0);
    device.submit(&Submission { queue: 0x20, address: PRODUCER, dwords: producer.len() as u32 })?;
    // A graphics batch must end within the OS's two seconds: fail before that.
    let deadline = Instant::now() + Duration::from_millis(1500);
    while device.busy() || TRIGGERS.load(Ordering::Acquire) == 0 {
        device.poll()?;
        if Instant::now() >= deadline {
            // Let the waiting queue go before reporting.
            word(COUNT).store(1, Ordering::Release);
            return Err(format!(
                "pending work: {}, counter {}, condition {}, label {:x}, done {:x}, triggers {}",
                device.busy(),
                dword(COUNT),
                dword(CONDITION),
                dword(LABEL),
                dword(DONE),
                TRIGGERS.load(Ordering::Acquire)
            )
            .into());
        }
        std::thread::yield_now();
    }
    assert_eq!((dword(COUNT), dword(CONDITION), dword(DONE)), (0, 1, 0xfeed));
    assert_eq!((dword(LABEL), dword(LABEL + 4)), (0x7654_3210, 0xfedc_ba98));
    // The event of guest queue 0, once, with the context of the interrupt that the label's end
    // of pipe carried; the compute queue's batches executed none.
    assert_eq!((TRIGGERS.load(Ordering::Acquire), DATA.load(Ordering::Acquire)), (1, 0x31 << 16));
    device.wait_idle()?;
    device.close();
    arena.unmap_import_alias(view);
    Ok(())
}
