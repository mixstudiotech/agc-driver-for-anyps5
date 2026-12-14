use super::*;
use runtime::agc::cmd::HostGeneration;
use runtime::backend::{host_pm4, va, wddm::ReadOnlyWindow};
use runtime::gpu::agc::queue::{state::ComputeQueueState, warm::WarmQueues};
use runtime::gpu::packets::{event, gcr, SHADER_TYPE_COMPUTE};
use runtime::gpu::{regs as host, state_block::{AttributeRing, StateBlockConfig}};
use runtime::residency::Queue;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

const PAGE: usize = 4096;
const DELAY: Duration = Duration::from_millis(250);
const MEASURE: Duration = Duration::from_millis(600);
const FUSE: Duration = Duration::from_millis(700);
const WATCHDOG: Duration = Duration::from_millis(900);
const INPUT: u64 = 0;
const DONE: u64 = 4;
const GFX_ENTERED: u64 = 8;
const GFX_AFTER: u64 = 12;
const CS_ENTERED: u64 = 16;
const STATE_AFTER: u64 = 20;
const DISPATCH_AFTER: u64 = 24;
const PRIMED: u64 = 28;

#[derive(Clone, Copy, Debug)]
enum Prime { DirectWrite, WarmNop }

fn image(mut stream: PacketStream) -> Vec<u32> {
    stream.pad_to(host_pm4::IB_ALIGNMENT_DWORDS, 0);
    stream.into_words()
}

fn copy_word(stream: &mut PacketStream, source: u64, destination: u64) -> runtime::Result<()> {
    let mut packet = [0; Copy::WORDS as usize];
    Copy::SRC_SEL.set(&mut packet, Copy::enums::src_sel::TC_L2);
    Copy::DST_SEL.set(&mut packet, Copy::enums::dst_sel::TC_L2);
    Copy::WR_CONFIRM.set(&mut packet, 1);
    packet[2] = source as u32;
    packet[3] = (source >> 32) as u32;
    packet[4] = destination as u32;
    packet[5] = (destination >> 32) as u32;
    stream.raw_packet(Copy::OPCODE, 0, &packet[1..])
}

fn producer(code: &Buffer, artifact: &shader::ShaderArtifact, source: u64, label: u64) -> runtime::Result<Vec<u32>> {
    let mut stream = PacketStream::new_compute();
    copy_word(&mut stream, source, label + INPUT)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    stream.set(host::COMPUTE_PGM_LO, (code.address() >> 8) as u32)?;
    stream.set(host::COMPUTE_PGM_HI, (code.address() >> 40) as u32)?;
    stream.set(host::COMPUTE_PGM_RSRC1, artifact.pgm_rsrc1)?;
    stream.set(host::COMPUTE_PGM_RSRC2, artifact.pgm_rsrc2)?;
    stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
    stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
    stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
    stream.set_run(host::COMPUTE_START, &[0; 3])?;
    stream.set_run(host::COMPUTE_NUM_THREAD, &[1; 3])?;
    // The existing park kernel immediately sees INPUT >= ticket and stores ticket at DONE.
    // Its independent 100 ms shader limit also bounds the unexpected INPUT < ticket path.
    stream.set_run(host::COMPUTE_USER_DATA, &[label as u32, (label >> 32) as u32, 1, 10_000_000])?;
    stream.raw_packet(runtime::amd::defs::pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[1, 1, 1, 1])?;
    stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    let mut after = Commands::new(QueueKind::Compute)?;
    after.write(label + DISPATCH_AFTER, &[1])?;
    stream.extend(after.stream.words());
    Ok(image(stream))
}

fn experiment(prime: Prime, deferred: bool, keeper: bool) -> Result<bool, Box<dyn std::error::Error>> {
    let mut device = Device::open()?;
    let window = ReadOnlyWindow::open(&mut device)?;
    let isa = runtime::gpu::target::host_target(device.identity());
    if !matches!(isa, shader::TargetIsa::Gfx115) { return Err("this probe uses the production gfx11.5 compute state".into()); }
    let mut warm = WarmQueues::open(&mut device)?;
    if keeper { WarmQueues::keep_engine_active(&mut device, isa)?; }
    if keeper && device.sample_completed_on(QueueKind::Keeper).is_none() {
        return Err("the keeper case requires APS5_AGC_PARKS to be enabled".into());
    }
    let artifact = runtime::gpu::kernels::park::compile(isa)?;
    let mut code = device.allocate_executable(65536)?;
    code.write(0, &artifact.code_bytes())?;
    let scratch = device.allocate_kind(1 << 20, MemoryKind::Device)?;
    let ring = device.allocate_attribute_ring()?;
    let state = ComputeQueueState::new(&StateBlockConfig::new(AttributeRing::new(ring.address)?), HostGeneration::Gfx115, scratch.address())?;
    let mut original = device.allocate_kind(PAGE, MemoryKind::Readback)?;
    let mut replacement = device.allocate_kind(PAGE, MemoryKind::Readback)?;
    original.fill(0xa5)?;
    replacement.fill(0x5a)?;
    original.write(64, &0x1111_1111u32.to_le_bytes())?;
    replacement.write(64, &0x2468_ace1u32.to_le_bytes())?;
    let mut label = device.allocate_kind(PAGE, MemoryKind::Readback)?;
    label.fill(0xcd)?;
    label.write(0, &[0; 32])?;
    let address = label.address();
    let (cpu, _) = label.mapping().ok_or("unmapped dispatch probe labels")?;
    let guest = va::GUEST_BASE;
    window.map(&mut device, guest, PAGE as u64, Some(&original))?;
    device.settle_paging()?;
    let source = va::LOW_GUEST_OFFSET + guest + 64;
    let dispatch = producer(&code, &artifact, source, address)?;
    let mut commands = device.allocate_kind(dispatch.len() * 4, MemoryKind::Commands)?;
    commands.write(0, &dispatch.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>())?;
    // HostQueue::images_for puts its MEC CHAIN last, after four NOP dwords.
    use runtime::amd::defs::cp_gfx11::{mec, pfp};
    let control = pfp::INDIRECT_BUFFER::IB_SIZE.field.put(dispatch.len() as u32)
        | pfp::INDIRECT_BUFFER::CHAIN.field.put(1)
        | mec::INDIRECT_BUFFER::VALID.field.put(1);
    let mut stub = PacketStream::new_compute();
    stub.extend(&[runtime::gpu::agc::NOP_PAD; 4]);
    stub.raw_packet(pfp::INDIRECT_BUFFER::OPCODE, 0, &[commands.address() as u32, (commands.address() >> 32) as u32, control])?;
    let stub = stub.into_words();
    let targets = device.share_targets(&[&code, &commands, &scratch, &ring.buffer, &original, &replacement, &label])?;
    let mut first = image({ let mut s = PacketStream::new_compute(); s.extend(state.first_batch()); s });
    let mut after_state = Commands::new(QueueKind::Compute)?;
    after_state.write(address + STATE_AFTER, &[1])?;
    first.extend(image(after_state.stream));
    let mut preamble = Commands::new(QueueKind::Compute)?;
    preamble.write(address + CS_ENTERED, &[1])?;
    preamble.stream.extend(state.preamble());
    let preamble = image(preamble.stream);
    let mut graphics = Commands::new(QueueKind::Graphics)?;
    graphics.write(address + GFX_ENTERED, &[1])?;
    graphics.wait(address + DONE, WaitKind::PLAIN, false)?;
    graphics.write(address + GFX_AFTER, &[1])?;
    let graphics = image(graphics.stream);
    let began = Instant::now();
    let finished_guard = AtomicBool::new(false);
    let rescued = AtomicBool::new(false);
    let pointer = cpu as usize;
    let mut submitted = Vec::new();
    let result = std::thread::scope(|scope| -> Result<bool, Box<dyn std::error::Error>> {
        scope.spawn(|| {
            while !finished_guard.load(Ordering::Acquire) {
                let elapsed = began.elapsed();
                if elapsed >= FUSE {
                    rescued.store(true, Ordering::Release);
                    // SAFETY: label remains mapped until this scoped thread has joined.
                    unsafe { AtomicU32::from_ptr((pointer + DONE as usize) as *mut u32) }.store(1, Ordering::SeqCst);
                }
                if elapsed >= WATCHDOG {
                    eprintln!("dispatch-first watchdog: a native call or cleanup exceeded 900 ms");
                    std::process::exit(86);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let measured = (|| -> Result<bool, Box<dyn std::error::Error>> {
            submitted.push((QueueKind::Graphics, device.queue_images(QueueKind::Graphics, &[graphics], &targets)?));
            while word(&label, GFX_ENTERED)? != 1 {
                if began.elapsed() >= Duration::from_millis(100) { return Err("graphics did not reach its label wait".into()); }
                device.poll();
                std::thread::yield_now();
            }
            // CQ1 already ran at open. Assign it only now, creating the genuinely fresh CQ2;
            // the following assignment gives CQ2 to this producer and creates the next spare.
            warm.assign(&mut device, Queue::Compute)?;
            let queue = QueueKind::from(warm.assign(&mut device, Queue::ComputeQueue(1))?);
            if deferred {
                window.map(&mut device, guest, PAGE as u64, Some(&replacement))?;
                device.defer_paging();
            }
            let prime_serial = match prime {
                Prime::DirectWrite => {
                    let mut commands = Commands::new(queue)?;
                    commands.write(address + PRIMED, &[1])?;
                    device.queue_host_on(queue, commands.stream.words(), &[&label], SubmitLayout::Single)?
                }
                Prime::WarmNop => { warm.keep_alive(&mut device, Instant::now())?; 1 }
            };
            submitted.push((queue, prime_serial));
            let delayed = Instant::now();
            while delayed.elapsed() < DELAY {
                warm.keep_alive(&mut device, Instant::now())?;
                std::thread::sleep(Duration::from_millis(1));
            }
            let prior_completed = device.sample_completed_on(queue);
            let before = (0..8).map(|n| word(&label, n * 4)).collect::<runtime::Result<Vec<_>>>()?;
            if before[DONE as usize / 4] != 0 || before[GFX_AFTER as usize / 4] != 0 {
                return Err("graphics passed its wait before the CS producer was submitted".into());
            }
            let serial = device.queue_images_after(queue, &preamble, &[first, stub], &targets)?;
            submitted.push((queue, serial));
            while began.elapsed() < MEASURE {
                device.poll();
                if submitted.iter().all(|&(q, n)| device.completed_on(q) >= n) { break; }
                warm.keep_alive(&mut device, Instant::now())?;
                std::thread::yield_now();
            }
            let values = (0..8).map(|n| word(&label, n * 4)).collect::<runtime::Result<Vec<_>>>()?;
            let complete = submitted.iter().all(|&(q, n)| device.completed_on(q) >= n);
            println!("dispatch-first prime={prime:?} defer={deferred} keeper={keeper} queue={queue:?} prime_serial={prime_serial} prior_completed={prior_completed:?} before={before:08x?} dispatch_serial={serial} completed={:?} markers={values:08x?} complete={complete} rescued={} elapsed={:?}", device.sample_completed_on(queue), rescued.load(Ordering::Acquire), began.elapsed());
            Ok(complete && !rescued.load(Ordering::Acquire))
        })();
        if !matches!(measured, Ok(true)) { rescued.store(true, Ordering::Release); }
        // SAFETY: the aligned coherent label is disjoint from all source and sentinel bytes.
        unsafe { AtomicU32::from_ptr(cpu.add(DONE as usize).cast()) }.store(1, Ordering::SeqCst);
        device.end_parks();
        // is_idle excludes the keeper. A tail fence also retires its already queued parks.
        let keeper_tail = if keeper {
            Some(device.queue_host_on(QueueKind::Keeper, &[runtime::gpu::agc::NOP_PAD; 8], &[], SubmitLayout::Single)?)
        } else { None };
        let cleanup = Instant::now();
        loop {
            device.poll();
            if device.is_idle() && keeper_tail.is_none_or(|serial| device.completed_on(QueueKind::Keeper) >= serial) { break; }
            if cleanup.elapsed() >= Duration::from_millis(180) {
                eprintln!("dispatch-first did not retire all queues after CPU rescue; stop before the GPU timeout");
                std::process::exit(87);
            }
            std::thread::yield_now();
        }
        finished_guard.store(true, Ordering::Release);
        measured
    })?;
    device.check_async_health()?;
    let expected = if deferred { 0x2468_ace1 } else { 0x1111_1111 };
    if result {
        assert_eq!(word(&label, INPUT)?, expected, "the CS input must come from the current GVA mapping");
        for offset in [DONE, GFX_ENTERED, GFX_AFTER, CS_ENTERED, STATE_AFTER, DISPATCH_AFTER] { assert_eq!(word(&label, offset)?, 1, "marker {offset}"); }
        assert_eq!(word(&label, PRIMED)?, if matches!(prime, Prime::DirectWrite) { 1 } else { 0 });
    }
    for (buffer, fill, value) in [(&original, 0xa5u8, 0x1111_1111u32), (&replacement, 0x5au8, 0x2468_ace1u32)] {
        let mut expected = vec![fill; buffer.size()];
        expected[64..68].copy_from_slice(&value.to_le_bytes());
        assert_eq!(buffer.read()?, expected, "source and surrounding bytes must stay unchanged");
    }
    assert!(label.read()?[32..].iter().all(|&byte| byte == 0xcd), "the dispatch must preserve every target sentinel");
    Ok(result)
}

/// A real CS store is the only GPU producer of the old graphics batch's label. Deferred
/// remapping and an initial warm NOP distinguish this from the earlier WRITE_DATA burst.
#[test]
#[ignore = "requires the dedicated mix GPU; contains a 700 ms CPU fuse and 900 ms process watchdog"]
fn fresh_compute_dispatch_after_a_warm_nop_and_deferred_mapping() -> Result<(), Box<dyn std::error::Error>> {
    let mut failed = Vec::new();
    for keeper in [false, true] {
        for deferred in [false, true] {
            for prime in [Prime::DirectWrite, Prime::WarmNop] {
                if !experiment(prime, deferred, keeper)? { failed.push((prime, deferred, keeper)); }
            }
        }
    }
    assert!(failed.is_empty(), "real dispatch cases required CPU rescue: {failed:?}");
    Ok(())
}
