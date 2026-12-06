//! Native parser ordering for the engine patch, including the compound PWS acquire.

use super::harness::{Gpu, Outcome, Readback, WaitRecovery};
use agcdrv::agc::cmd::{patch::Patcher, tables::{TableConverter, TableMemory}};
use agcdrv::agc::target::{DmaEnd, Op, Queue as Engine};
use agcdrv::agc::ShaderRegister;
use agcdrv::amd::defs::cp_gfx11::pfp::{DMA_DATA, WAIT_REG_MEM};
use agcdrv::gpu::agc::surface::RenderedImages;
use agcdrv::residency::Queue;
use std::sync::atomic::Ordering::{Acquire, SeqCst};
use std::thread;
use std::time::{Duration, Instant};

struct NoIndirectTables;
impl TableMemory for NoIndirectTables {
    fn store_pairs(&self, _: &[ShaderRegister]) -> agcdrv::Result<u64> {
        Err(agcdrv::Error::invalid("the acquire ordering probe uses no indirect register tables"))
    }
}

/// ME stops at a CPU-released gate. A PFP acquire must prevent the following PFP DMA
/// from running past that gate. A ME acquire permits parser progress but need not cause it;
/// that control's observation is recorded separately. A process watchdog covers broken PWS.
#[test]
#[ignore = "requires an idle mix GPU; includes CPU gate rescue and an isolated-process watchdog"]
fn patched_acquire_engine_orders_pfp_dma_across_a_me_gate() -> Outcome<()> {
    const GATE: usize = 0;
    const REACHED: usize = 4;
    const PROBE: usize = 8;
    const VALUE: u32 = 0x7164_a5b9;
    const HOLD: Duration = Duration::from_millis(40);
    const RESCUE: Duration = Duration::from_millis(300);
    let watchdog = super::dma_limits::Watchdog::new();
    let mut gpu = Gpu::open()?;
    let memory = Readback::new(&mut gpu, 4096)?;
    for cb_db in [0, 1 << 25, 1 << 26, 3 << 25] {
        for engine in [0, 1] {
            for offset in [GATE, REACHED, PROBE] { memory.word(offset).store(0, SeqCst); }
            let mut acquire = gpu.encode(Engine::Graphics, &[Op::Acquire { pfp: false, cb_db,
                gcr: 0x8001, ranged: false, base: 0, size: 0, poll: 400 }])?;
            {
                let rendered = RenderedImages::default();
                let tables = TableConverter::new(&gpu.consts, &NoIndirectTables, &rendered);
                let patcher = Patcher::new(&tables);
                let words = unsafe { patcher.command(acquire.as_mut_ptr()) }?;
                patcher.acquire_set_engine(words, Engine::Any, engine)?;
            }
            let mut commands = gpu.encode(Engine::Graphics, &[
                memory.write(REACHED, &[1]),
                Op::Wait { bits64: false, function: WAIT_REG_MEM::enums::function::EQUAL_TO_THE_REFERENCE_VALUE,
                    pfp: false, address: memory.address(GATE), reference: 1, mask: u64::from(u32::MAX), poll: 10, abi_control: 0 },
            ])?;
            commands.extend_from_slice(&acquire);
            commands.extend(gpu.encode(Engine::Graphics, &[Op::DmaData {
                pfp: true, source: DmaEnd::Data(VALUE), destination: DmaEnd::Memory(memory.address(PROBE)),
                bytes: 4, wait_previous: true, confirm: false, abi_control: DMA_DATA::CP_SYNC.field.put(1),
            }])?);
            let stage = format!("acquire cb_db={cb_db:#x} sdk_engine={engine} acquire_dwords={}", acquire.len());
            watchdog.arm(stage.clone());
            let mut batch = None;
            let gate = memory.word(GATE);
            let observed = thread::scope(|scope| -> Outcome<u32> {
                let deadline = Instant::now() + RESCUE;
                let rescue = WaitRecovery::arm(scope, deadline, || gate.store(1, SeqCst));
                let observed = (|| -> Outcome<u32> {
                    batch = Some(gpu.submit(Queue::Graphics, &commands, &[memory.buffer()])?);
                    Readback::observe(memory.word(REACHED), 1, deadline)?;
                    thread::sleep(HOLD);
                    if memory.word(GATE).load(Acquire) != 0 {
                        return Err("CPU rescue opened the gate before the measurement".into());
                    }
                    Ok(memory.word(PROBE).load(Acquire))
                })();
                memory.word(GATE).store(1, SeqCst);
                let drained = if let Some(batch) = batch { gpu.wait(batch, Instant::now() + Duration::from_millis(500)) } else { Ok(()) };
                if drained.is_ok() { watchdog.done(); }
                let rescued = rescue.finish(drained.is_ok());
                drained?;
                if rescued { return Err("the CPU gate rescue fired before the probe drained".into()); }
                observed
            })?;
            if engine == 0 && observed != 0 {
                return Err(format!("{stage}: PFP DMA ran past a blocked PFP acquire: {observed:#x}").into());
            }
            let after = memory.word(PROBE).load(Acquire);
            if after != VALUE { return Err(format!("{stage}: after the gate DMA left {after:#x}, expected {VALUE:#x}").into()); }
            println!("ACQUIRE_NATIVE_PASS {stage} probe_before_cpu_release={observed:#x} after={after:#x} cpu_rescue=false");
        }
    }
    Ok(())
}
