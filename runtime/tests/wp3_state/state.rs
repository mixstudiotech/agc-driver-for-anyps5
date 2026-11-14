use crate::harness::{Graphics, Outcome, Probe, Words, LIMIT};
use agcdrv::agc::cmd::regs::RunWriter;
use agcdrv::amd::defs::gfx10;
use agcdrv::backend::wddm::{Device, QueueKind, SubmitLayout};
use agcdrv::gpu::agc::shadow::ContextStateOp::{Clear, Pop, Push, PushThenClear};
use agcdrv::gpu::packets::PacketStream;
use agcdrv::gpu::regs as host;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

const BLEND_RED: Probe = Probe {
    guest_byte: gfx10::CB_BLEND_RED::OFFSET,
    host: host::CB_BLEND_RED,
};
const VIEWPORT_SCALE: Probe = Probe {
    guest_byte: gfx10::PA_CL_VPORT_XSCALE::OFFSET,
    host: host::PA_CL_VPORT_XSCALE,
};
const USER_DATA: Probe = Probe {
    guest_byte: gfx10::SPI_SHADER_USER_DATA_PS_0::OFFSET,
    host: host::SPI_SHADER_USER_DATA_PS,
};
// The border-colour low address can be read with COPY_DATA (E-cb). The test dispatches no work.
const BORDER_BASE: Probe = Probe {
    guest_byte: gfx10::TA_CS_BC_BASE_ADDR::OFFSET,
    host: host::TA_CS_BC_BASE_ADDR,
};
const BANKS: [Probe; 3] = [VIEWPORT_SCALE, USER_DATA, BORDER_BASE];
const CONTEXT: [Probe; 2] = [BLEND_RED, VIEWPORT_SCALE];
const CONTEXT_PUSH: u32 = 1 << 10;

struct Registers<const N: usize>([Probe; N]);

impl<const N: usize> Registers<N> {
    fn set(&self, stream: &mut PacketStream, queue: &Graphics, values: [u32; N]) -> Outcome<()> {
        let writer = RunWriter::new(&queue.consts);
        for (probe, value) in self.0.into_iter().zip(values) {
            probe.set(stream, &writer, value)?;
        }
        Ok(())
    }

    fn read(&self, stream: &mut PacketStream, address: u64) -> Outcome<()> {
        for (i, probe) in self.0.into_iter().enumerate() {
            probe.read(stream, address + i as u64 * 4)?;
        }
        Ok(())
    }

    fn snapshot(&self, stream: &mut PacketStream, queue: &Graphics, base: u64, row: u64) -> Outcome<()> {
        let address = base + row * (N as u64 + 1) * 4;
        self.read(stream, address)?;
        queue.read_flag(stream, address + N as u64 * 4)
    }
}

#[test]
#[ignore = "requires the mix GPU"]
fn registers_survive_kernel_submissions() -> Outcome<()> {
    const ROUNDS: u32 = 32;
    let mut queue = Graphics::open()?;
    let registers = Registers(BANKS);
    for probe in BANKS {
        assert!(queue.state.shadow().restores(probe.host.bank, probe.host.dword));
    }
    let results = queue.readback(4 * BANKS.len() * ROUNDS as usize)?;
    let stop = AtomicBool::new(false);
    let competing = AtomicU32::new(0);
    let expected = |round: u32| [0x3e80_0000 | round, 0x5a00_0000 | round, 0x0012_3400 | round];

    std::thread::scope(|scope| -> Outcome<()> {
        let contender = scope.spawn(|| compete(&stop, &competing).map_err(|error| error.to_string()));
        let run = (|| -> Outcome<()> {
            wait_for_competitor(&competing, 1)?;
            for round in 0..ROUNDS {
                let mut set = PacketStream::new();
                registers.set(&mut set, &queue, expected(round))?;
                queue.submit(set, &[])?;

                // With at most one IB in flight on the other device, two completions place
                // at least one contender submission strictly between the SETs and readback.
                let before = competing.load(Ordering::Acquire);
                wait_for_competitor(&competing, before + 2)?;

                let mut read = PacketStream::new();
                registers.read(
                    &mut read,
                    results.address() + u64::from(round) * 4 * BANKS.len() as u64,
                )?;
                queue.submit(read, &[&results])?;
            }
            Ok(())
        })();
        stop.store(true, Ordering::Release);
        contender
            .join()
            .map_err(|_| "the competing graphics context panicked")??;
        run
    })?;

    let words = Words::of(&results)?;
    println!(
        "{ROUNDS} sets and reads across kernel submissions, {} competing IBs",
        competing.load(Ordering::Acquire)
    );
    for round in 0..ROUNDS {
        let row = words.row::<3>(round as usize);
        println!("round {round:02} (CX, SH, UC) {row:08x?}");
        assert_eq!(row, expected(round), "round {round}");
    }
    Ok(())
}

fn compete(stop: &AtomicBool, completed: &AtomicU32) -> Outcome<()> {
    let mut device = Device::open()?;
    let mut stream = PacketStream::new();
    stream.context_control_no_shadowing()?;
    for (probe, value) in BANKS.into_iter().zip([0x3f80_0000, 0xdead_0042, 0x0065_4321]) {
        stream.set(probe.host, value)?;
    }
    stream.pad_to(8, 0);
    while !stop.load(Ordering::Acquire) {
        let serial = device.queue_host_on(QueueKind::Graphics, stream.words(), &[], SubmitLayout::Single)?;
        Graphics::wait(&mut device, serial)?;
        completed.fetch_add(1, Ordering::Release);
    }
    Ok(())
}

fn wait_for_competitor(completed: &AtomicU32, target: u32) -> Outcome<()> {
    let started = Instant::now();
    while completed.load(Ordering::Acquire) < target {
        if started.elapsed() >= LIMIT {
            return Err(format!("the competing graphics context did not reach submission {target}").into());
        }
        std::thread::yield_now();
    }
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn context_state_operations() -> Outcome<()> {
    let mut queue = Graphics::open()?;
    let results = queue.readback(4096)?;
    let registers = Registers(CONTEXT);
    let mut stream = PacketStream::new();
    let base = results.address();
    let a = [0x3f00_0000, 0x3f40_0000];
    let b = [0x3e80_0000, 0x4000_0000];

    registers.snapshot(&mut stream, &queue, base, 0)?;
    registers.set(&mut stream, &queue, a)?;
    queue.context_op(&mut stream, Push)?;
    registers.snapshot(&mut stream, &queue, base, 1)?;
    registers.set(&mut stream, &queue, b)?;
    queue.context_op(&mut stream, Pop)?;
    registers.snapshot(&mut stream, &queue, base, 2)?;
    registers.set(&mut stream, &queue, b)?;
    queue.context_op(&mut stream, PushThenClear)?;
    registers.snapshot(&mut stream, &queue, base, 3)?;
    registers.set(&mut stream, &queue, a)?;
    queue.context_op(&mut stream, Clear)?;
    registers.snapshot(&mut stream, &queue, base, 4)?;
    queue.context_op(&mut stream, Pop)?;
    registers.snapshot(&mut stream, &queue, base, 5)?;

    queue.submit(stream, &[&results])?;
    let words = Words::of(&results)?;
    let [r, scale, flag] = words.row::<3>(0);
    assert_eq!([r, scale, flag], [0, 1.0f32.to_bits(), 0], "first batch defaults");
    let expected = [
        ("Push", [a[0], a[1], 1]),
        ("Pop", [a[0], a[1], 0]),
        ("PushThenClear", [r, scale, 1]),
        ("Clear", [r, scale, 1]),
        ("Pop after Clear", [b[0], b[1], 0]),
    ];
    println!(
        "first batch (blend red, viewport scale, pushed) {:08x?}",
        [r, scale, flag]
    );
    for (i, (name, expected)) in expected.into_iter().enumerate() {
        let actual = words.row::<3>(i + 1);
        println!("{name} {actual:08x?}");
        assert_eq!(actual, expected, "{name}");
    }
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn reset_queue_banks_and_conditional_pop() -> Outcome<()> {
    let mut queue = Graphics::open()?;
    let results = queue.readback(4096)?;
    let registers = Registers(BANKS);
    let mut stream = PacketStream::new();
    let base = results.address();
    let a = [0x3f00_0000, 0x5a00_0001, 0x0012_3456];
    let b = [0x3e80_0000, 0x5a00_0002, 0x0065_4321];

    registers.snapshot(&mut stream, &queue, base, 0)?;
    registers.set(&mut stream, &queue, a)?;
    queue.reset(&mut stream, CONTEXT_PUSH)?;
    registers.snapshot(&mut stream, &queue, base, 1)?;
    queue.context_op(&mut stream, Push)?;
    registers.set(&mut stream, &queue, b)?;
    queue.reset(&mut stream, CONTEXT_PUSH)?;
    registers.snapshot(&mut stream, &queue, base, 2)?;
    registers.set(&mut stream, &queue, b)?;
    queue.reset(&mut stream, CONTEXT_PUSH)?;
    registers.snapshot(&mut stream, &queue, base, 3)?;
    queue.context_op(&mut stream, Push)?;
    queue.reset(&mut stream, 1 << 1)?;
    registers.snapshot(&mut stream, &queue, base, 4)?;
    queue.reset(&mut stream, 1 << 2)?;
    registers.snapshot(&mut stream, &queue, base, 5)?;
    queue.reset(&mut stream, 1 << 0)?;
    registers.snapshot(&mut stream, &queue, base, 6)?;
    registers.set(&mut stream, &queue, b)?;
    queue.context_op(&mut stream, Push)?;
    stream.extend(queue.state.shadow().reset_with_pushed());
    registers.snapshot(&mut stream, &queue, base, 7)?;

    queue.submit(stream, &[&results])?;
    let words = Words::of(&results)?;
    let [cx, sh, uc, flag] = words.row::<4>(0);
    assert_eq!(
        [cx, sh, uc, flag],
        [1.0f32.to_bits(), 0, 0, 0],
        "first batch defaults"
    );
    assert!(b
        .into_iter()
        .zip([cx, sh, uc])
        .all(|(changed, default)| changed != default));
    let expected = [
        ("conditional pop before Push", [a[0], a[1], a[2], 0]),
        ("conditional pop after Push", [a[0], b[1], b[2], 0]),
        ("conditional pop twice", [b[0], b[1], b[2], 0]),
        ("ResetQueue SH", [b[0], sh, b[2], 1]),
        ("ResetQueue UC", [b[0], sh, uc, 1]),
        ("ResetQueue CX", [cx, sh, uc, 0]),
        ("full shadow reset after Push", [cx, sh, uc, 0]),
    ];
    println!("first batch (CX, SH, UC, pushed) {:08x?}", [cx, sh, uc, flag]);
    for (i, (name, expected)) in expected.into_iter().enumerate() {
        let actual = words.row::<4>(i + 1);
        println!("{name} {actual:08x?}");
        assert_eq!(actual, expected, "{name}");
    }
    Ok(())
}
