//! E-shadow: what one register write costs with the CP register shadow on (PLAN.html §7.8, B58).
//! Another tool measured 3.5 ns unshadowed and 72 ns shadowed for a context register; this
//! measures it with the runtime's own shadow block, in GL2-cached and in GL2-bypass memory.
//!
//! Not tried: SET_CONTEXT_REG_PAIRS_PACKED. Mesa enables the packed pairs only on GFX11 dGPUs
//! (`ac_gpu_info.c`: `has_dedicated_vram`), whose PFP firmware has them; on this APU an unknown
//! packet could hang the CP.

use crate::harness::{Gpu, Ib, Outcome, Register, Words, TICK_NS};
use agcdrv::backend::platform::{MemoryKind, QueueKind};

/// Register writes per measurement.
const WRITES: u32 = 20_000;

#[derive(Clone, Copy, Debug)]
enum Shadow {
    Off,
    /// The shadow block in GL2-cached memory, as the runtime allocates it.
    Cached,
    /// The shadow block in GL2-bypass memory.
    Bypass,
}

/// A run of consecutive registers the case writes over and over, and the packet sizes it uses.
struct Case {
    name: &'static str,
    first: Register,
    registers: u32,
    runs: &'static [u32],
}

const CASES: &[Case] = &[
    // PA_CL_VPORT_XSCALE .. PA_CL_VPORT_ZOFFSET_15: 96 context registers.
    Case { name: "context", first: Register(0xA10F), registers: 96, runs: &[1, 8, 64] },
    // SPI_SHADER_USER_DATA_PS_0 .. _31.
    Case { name: "SH", first: Register(0x2C0C), registers: 32, runs: &[1, 8, 32] },
    // PA_SU_LINE_STIPPLE_VALUE, PA_SC_LINE_STIPPLE_STATE.
    Case { name: "uconfig", first: Register(0xC280), registers: 2, runs: &[1, 2] },
];

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_shadow() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let mut results = gpu.memory(4096, MemoryKind::Readback)?;
    println!("E-shadow: ns per register write, {WRITES} writes per row (CP timestamps, {TICK_NS} ns per tick)");
    println!("{:<8} {:<8} {:>5} {:>10} {:>10}", "shadow", "bank", "run", "ticks", "ns/reg");
    let mut summary = Vec::new();
    for mode in [Shadow::Off, Shadow::Cached, Shadow::Bypass] {
        let block = match mode {
            Shadow::Off => None,
            Shadow::Cached => Some(gpu.shadow(MemoryKind::Device)?),
            Shadow::Bypass => Some(gpu.shadow(MemoryKind::Readback)?),
        };
        let empty = measure(&mut gpu, &mut results, block.as_ref(), None)?;
        for case in CASES {
            for &run in case.runs {
                let Some(ticks) = measure(&mut gpu, &mut results, block.as_ref(), Some((case, run)))? else {
                    println!("{:<8} {:<8} {:>5}  did not finish in time: stopping", format!("{mode:?}"), case.name, run);
                    return Ok(());
                };
                let ticks = ticks.saturating_sub(empty.unwrap_or(0));
                let ns = ticks as f64 * TICK_NS / f64::from(WRITES / run * run);
                println!("{:<8} {:<8} {:>5} {:>10} {:>10.2}", format!("{mode:?}"), case.name, run, ticks, ns);
                if run == 1 {
                    summary.push(format!("{} {:?} {ns:.1} ns", case.name, mode));
                }
                if let Some((_, shadow)) = &block {
                    // The last packets wrote 0..run from the last slot: the shadow must hold them,
                    // or the cost above is of writes the shadow never saw.
                    let slots = case.registers / run;
                    let last = (WRITES / run - 1) % slots * run;
                    let held = (0..run).filter(|&i| {
                        let register = case.first.offset(last + i);
                        shadow.read(register.bank(), register.in_bank()) == Some(i)
                    }).count();
                    println!("{:<8} {:<8} {:>5}   shadow holds {held} of the last {run} values", "", "", "");
                }
            }
        }
    }
    println!("E-shadow: single-register packets: {}", summary.join(", "));
    Ok(())
}

/// CP ticks between two timestamps around `case` (or nothing), after the shadow's preamble.
fn measure(
    gpu: &mut Gpu,
    results: &mut agcdrv::backend::platform::Buffer,
    shadow: Option<&(agcdrv::backend::platform::Buffer, agcdrv::gpu::agc::shadow::RegisterShadow)>,
    case: Option<(&Case, u32)>,
) -> Outcome<Option<u64>> {
    results.fill(0)?;
    let mut ib = match shadow {
        None => Ib::graphics_unshadowed()?,
        Some((_, shadow)) => {
            let mut ib = Ib::graphics();
            ib.stream.extend(shadow.preamble());
            ib
        }
    };
    let base = results.address();
    ib.timestamp(base)?;
    if let Some((case, run)) = case {
        let slots = case.registers / run;
        let values: Vec<u32> = (0..run).collect();
        for packet in 0..WRITES / run {
            let first = case.first.offset(packet % slots * run);
            ib.set(first, &values)?;
        }
    }
    ib.timestamp(base + 8)?;
    // Write GL2 back so the CPU sees what the CP shadowed into GL2-cached memory.
    ib.stream.acquire_mem_global(agcdrv::gpu::packets::gcr::GL2_WB)?;
    let words = ib.finish();
    let finished = match shadow {
        None => gpu.run(QueueKind::Graphics, &words, &[results])?,
        Some((block, _)) => gpu.run(QueueKind::Graphics, &words, &[results, block])?,
    };
    if !finished {
        return Ok(None);
    }
    let read = Words::of(results)?;
    Ok(Some(read.u64(8).wrapping_sub(read.u64(0))))
}
