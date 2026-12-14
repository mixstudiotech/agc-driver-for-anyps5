//! E-preamble (PLAN.html §7.5, B59): what each part of the per-batch preamble costs on the CP,
//! and so which parts are worth removing. The parts, in the runtime's order (`gpu/agc/shadow`):
//! the drain (VS_PARTIAL_FLUSH, VGT_FLUSH, a bottom-of-pipe event and the PFP's wait for it), the
//! cache actions of that wait (invalidate everything, write GL2 back), CONTEXT_CONTROL, the four
//! LOADs from the shadow, the pipeline statistics events; then what the plan adds: PFP_SYNC_ME
//! and the IB2 of the restore slot.
//!
//! Here the pipe is idle, so the drain shows its fixed cost only; what it costs behind a batch's
//! last draws is measured in the title runs (B59: GPU idle gaps). The GL2 writeback is also
//! timed with GL2 full of dirty lines (a CP DMA fill of local memory just before).

use crate::harness::{Gpu, Ib, Outcome, Words, TICK_NS};
use agcdrv::agc::cmd::{DeviceConstants, HostGeneration};
use agcdrv::amd::defs::gfx115::enums::VGT_EVENT_TYPE::{VGT_FLUSH, VS_PARTIAL_FLUSH};
use agcdrv::amd::defs::{cp_gfx11 as cp, sid};
use agcdrv::backend::platform::{Buffer, MemoryKind, QueueKind};
use agcdrv::gpu::agc::queue::restore::RestoreSlots;
use agcdrv::gpu::agc::shadow::{RegisterShadow, ShadowedRanges};
use agcdrv::gpu::packets::{event, gcr};
use agcdrv::gpu::agc::Generation;

const REPETITIONS: usize = 50;
/// Bytes of local memory the CP DMA dirties before the GL2 writeback is timed.
const DIRTY: u32 = 16 << 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Part {
    Nothing,
    Drain,
    InvalidateAll,
    Gl2WritebackClean,
    Gl2WritebackDirty,
    ContextControl,
    Loads,
    PipelineStats,
    RestoreCall,
    RestoreCallSynced,
    Whole,
    WholeWithRestore,
}

const PARTS: [Part; 12] = [
    Part::Nothing, Part::Drain, Part::InvalidateAll, Part::Gl2WritebackClean, Part::Gl2WritebackDirty,
    Part::ContextControl, Part::Loads, Part::PipelineStats, Part::RestoreCall, Part::RestoreCallSynced,
    Part::Whole, Part::WholeWithRestore,
];

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_preamble() -> Outcome<()> {
    let mut gpu = Gpu::open()?;
    let mut results = gpu.memory(4096, MemoryKind::Readback)?;
    let dirty = gpu.memory(DIRTY as usize, MemoryKind::Device)?;
    let mut restore = gpu.memory(4096, MemoryKind::Commands)?;
    let (block, shadow) = gpu.shadow(MemoryKind::Device)?;
    let consts = DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 0,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: restore.address(),
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::default(),
    };
    let slot = RestoreSlots::default_words(&consts)?;
    restore.write(0, &slot.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>())?;
    println!("E-preamble: CP time of each part, {REPETITIONS} runs each, idle pipe (CP timestamps, {TICK_NS} ns per tick)");
    println!("{:<22} {:>7} {:>9} {:>9} {:>9}", "part", "dwords", "min ns", "median ns", "max ns");
    let mut empty = 0.0;
    let mut summary = Vec::new();
    for part in PARTS {
        let mut samples = Vec::with_capacity(REPETITIONS);
        let mut dwords = 0;
        for _ in 0..REPETITIONS {
            results.fill(0)?;
            let mut ib = Ib::graphics();
            // Shadowing on, as every batch runs.
            ib.stream.extend(shadow.preamble());
            if part == Part::Gl2WritebackDirty {
                dma_fill(&mut ib, dirty.address(), DIRTY)?;
            }
            ib.timestamp(results.address())?;
            let before = ib.dwords();
            emit(&mut ib, part, &shadow, gpu.generation, restore.address(), slot.len() as u32)?;
            dwords = ib.dwords() - before;
            ib.timestamp(results.address() + 8)?;
            let targets: [&Buffer; 4] = [&results, &dirty, &restore, &block];
            if !gpu.run(QueueKind::Graphics, &ib.finish(), &targets)? {
                return Err(format!("{part:?}: the IB did not finish in time").into());
            }
            let words = Words::of(&results)?;
            samples.push(words.u64(8).wrapping_sub(words.u64(0)) as f64 * TICK_NS);
        }
        samples.sort_by(f64::total_cmp);
        let median = samples[REPETITIONS / 2];
        if part == Part::Nothing {
            empty = median;
        }
        let net = |ns: f64| ns - empty;
        println!("{:<22} {:>7} {:>9.0} {:>9.0} {:>9.0}", format!("{part:?}"), dwords, net(samples[0]), net(median), net(samples[REPETITIONS - 1]));
        if part != Part::Nothing {
            summary.push(format!("{part:?} {:.1} µs", net(median) / 1000.0));
        }
    }
    println!("E-preamble (median, timestamps subtracted): {}", summary.join(", "));
    Ok(())
}

fn emit(ib: &mut Ib, part: Part, shadow: &RegisterShadow, generation: &Generation, restore: u64, restore_dwords: u32) -> Outcome<()> {
    match part {
        Part::Nothing => {}
        Part::Drain => {
            ib.stream.event_write(VS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
            ib.stream.event_write(VGT_FLUSH, 0)?;
            ib.stream.release_mem_pws_bottom_of_pipe()?;
            pws_wait(ib, 0)?;
        }
        Part::InvalidateAll => ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?,
        Part::Gl2WritebackClean | Part::Gl2WritebackDirty => ib.stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?,
        Part::ContextControl => context_control(ib)?,
        Part::Loads => loads(ib, shadow, generation)?,
        Part::PipelineStats => {
            ib.stream.pixel_pipe_stat_control(agcdrv::gpu::state_block::RENDER_BACKENDS)?;
            ib.stream.event_write(event::PIPELINESTAT_START, 0)?;
        }
        Part::RestoreCall => ib.indirect(restore, restore_dwords, false)?,
        Part::RestoreCallSynced => {
            ib.pfp_sync_me()?;
            ib.indirect(restore, restore_dwords, false)?;
        }
        Part::Whole => ib.stream.extend(shadow.preamble()),
        Part::WholeWithRestore => {
            ib.stream.extend(shadow.preamble());
            ib.pfp_sync_me()?;
            ib.indirect(restore, restore_dwords, false)?;
        }
    }
    Ok(())
}

/// ACQUIRE_MEM waiting at the PFP for the last bottom-of-pipe event, with `gcr_cntl`: the
/// shadow preamble's wait (`gpu/agc/shadow` `acquire_mem_pws`) with its cache actions apart.
fn pws_wait(ib: &mut Ib, gcr_cntl: u32) -> Outcome<()> {
    use cp::pfp::ACQUIRE_MEM as A;
    let mut packet = [0; A::WORDS as usize];
    A::PWS_STAGE_SEL.set(&mut packet, A::enums::pws_stage_sel::CP_PFP);
    A::PWS_COUNTER_SEL.set(&mut packet, A::enums::pws_counter_sel::TS_SELECT);
    A::PWS_ENA2.set(&mut packet, 1);
    packet[2] = 0xffff_ffff;
    packet[3] = 0x01ff_ffff;
    A::PWS_ENA.set(&mut packet, 1);
    packet[7] = gcr_cntl;
    Ok(ib.stream.raw_packet(A::OPCODE, 0, &packet[1..])?)
}

/// CONTEXT_CONTROL loading and shadowing every bank, as the shadow preamble writes it.
fn context_control(ib: &mut Ib) -> Outcome<()> {
    use cp::pfp::CONTEXT_CONTROL as C;
    let mut packet = [0; 3];
    for field in [
        C::UPDATE_LOAD_ENABLES, C::LOAD_PER_CONTEXT_STATE, C::LOAD_CS_SH_REGS, C::LOAD_GFX_SH_REGS, C::LOAD_GLOBAL_UCONFIG,
        C::UPDATE_SHADOW_ENABLES, C::SHADOW_PER_CONTEXT_STATE, C::SHADOW_CS_SH_REGS, C::SHADOW_GFX_SH_REGS,
        C::SHADOW_GLOBAL_UCONFIG, C::SHADOW_GLOBAL_CONFIG,
    ] {
        field.set(&mut packet, 1);
    }
    Ok(ib.stream.raw_packet(C::OPCODE, 0, &packet[1..])?)
}

/// The shadow preamble's four LOADs (`ac_build_load_reg`), from the same block.
fn loads(ib: &mut Ib, shadow: &RegisterShadow, generation: &Generation) -> Outcome<()> {
    let ranges = ShadowedRanges::of(generation);
    let banks = [
        (cp::pfp::LOAD_UCONFIG_REG::OPCODE, sid::CIK_UCONFIG_REG_OFFSET, sid::SI_SHADOWED_UCONFIG_REG_OFFSET, ranges.uconfig),
        (cp::pfp::LOAD_CONTEXT_REG::OPCODE, sid::SI_CONTEXT_REG_OFFSET, sid::SI_SHADOWED_CONTEXT_REG_OFFSET, ranges.context),
        (cp::pfp::LOAD_SH_REG::OPCODE, sid::SI_SH_REG_OFFSET, sid::SI_SHADOWED_SH_REG_OFFSET, ranges.sh),
        (cp::pfp::LOAD_SH_REG::OPCODE, sid::SI_SH_REG_OFFSET, sid::SI_SHADOWED_SH_REG_OFFSET, ranges.cs_sh),
    ];
    for (opcode, base, image, list) in banks {
        let address = shadow.address() + u64::from(image);
        let mut body = vec![address as u32, (address >> 32) as u32];
        for range in list {
            body.extend([(range.offset - base) / 4, range.size / 4]);
        }
        ib.stream.raw_packet(opcode, 0, &body)?;
    }
    Ok(())
}

/// CP DMA fill of `bytes` at `address` through GL2, which leaves its lines dirty; the PFP waits
/// for the DMA to finish (CP_SYNC).
fn dma_fill(ib: &mut Ib, address: u64, bytes: u32) -> Outcome<()> {
    use cp::pfp::DMA_DATA as D;
    const CHUNK: u32 = 1 << 20;
    for offset in (0..bytes).step_by(CHUNK as usize) {
        let mut packet = [0; 7];
        D::ENGINE_SEL.set(&mut packet, D::enums::engine_sel::PREFETCH_PARSER);
        D::SRC_SEL.set(&mut packet, D::enums::src_sel::DATA);
        D::DST_SEL.set(&mut packet, D::enums::dst_sel::DST_ADDR_USING_L2);
        D::CP_SYNC.set(&mut packet, 1);
        packet[2] = 0x5A5A_5A5A;
        let destination = address + u64::from(offset);
        packet[4] = destination as u32;
        packet[5] = (destination >> 32) as u32;
        D::BYTE_COUNT.set(&mut packet, CHUNK.min(bytes - offset));
        ib.stream.raw_packet(D::OPCODE, 0, &packet[1..])?;
    }
    Ok(())
}
