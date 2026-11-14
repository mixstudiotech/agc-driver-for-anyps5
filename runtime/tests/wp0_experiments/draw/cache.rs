//! B62. Both arms import two views of the same physical pages at the same guest and mirror VAs.
//! Only the mirror import's GL2 policy changes. The workload owns the pages for the entire run.
use super::*;
use crate::mapped_section::Section;
use agcdrv::backend::{va, wddm::ImportCache};

#[test]
#[ignore = "requires gfx1151/WDDM"]
fn color_target_mirror_cache_policy() -> Outcome<()> {
    const GUEST: u64 = 0x0060_0000_0000;
    const DRAWS: usize = 16;
    const REWRITE: u32 = 0x1515_1515;
    for policy in [
        ImportCache::Bypass,
        ImportCache::Cached,
        ImportCache::Cached,
        ImportCache::Bypass,
    ] {
        let section = Section::new(SURFACE as u64);
        let primary = section.map();
        let alias = section.map();
        let mut bench = Bench::new()?;
        let gpu = &mut bench.gpu;
        let guest_va = gpu.device.reserve_va(GUEST, SURFACE as u64)?;
        let mirror_va = gpu.device.reserve_va(va::mirror(GUEST), SURFACE as u64)?;
        // SAFETY: each page-aligned section view outlives its pinned allocation.
        let guest = unsafe {
            gpu.device.import_host_memory_with(
                primary.pointer(),
                SURFACE,
                GUEST,
                &guest_va,
                ImportCache::Bypass,
            )?
        };
        let mirror = unsafe {
            gpu.device.import_host_memory_with(
                alias.pointer(),
                SURFACE,
                va::mirror(GUEST),
                &mirror_va,
                policy,
            )?
        };
        let timing = gpu.memory(16, MemoryKind::Readback)?;
        let mut alias_texels = gpu.memory(SURFACE, MemoryKind::Readback)?;
        alias_texels.fill(0xff)?;
        let mut resident = bench.res.targets().to_vec();
        resident.extend([&guest, &mirror, &timing, &alias_texels]);
        let target = Target {
            address: mirror.address(),
            xor: 0,
            mode: 27,
        };
        let mut ib = begin(bench.res.ring)?;
        pipeline(
            &mut ib,
            bench.res.programs.vs_quad,
            bench.res.programs.ps_pattern,
            true,
        )?;
        targets(&mut ib, Some(target), None)?;
        set_indexed(&mut ib, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, 4)?;
        ib.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[1])?;
        ib.timestamp(timing.address())?;
        for _ in 0..DRAWS {
            ib.stream.raw_packet(
                pkt3::DRAW_INDEX_AUTO,
                0,
                &[6, g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2)],
            )?;
        }
        finish_draw(&mut ib)?;
        ib.timestamp(timing.address() + 8)?;
        let draw = ib.finish();
        let mut ticks = Vec::new();
        for _ in 0..6 {
            assert!(gpu.run(QueueKind::Graphics, &draw, &resident)?);
            let words = Words::of(&timing)?;
            let elapsed = words
                .u64(8)
                .checked_sub(words.u64(0))
                .filter(|&n| n != 0)
                .ok_or("invalid GPU timestamps")?;
            ticks.push(elapsed);
        }
        // The same rendered pattern must be visible from both aliases after writeback.
        for (address, out) in [
            (guest.address(), &bench.res.texels),
            (mirror.address(), &alias_texels),
        ] {
            let read = read_ib(
                &bench.res.programs,
                tsharp(address, 0, 27, 20),
                out.address(),
            )?;
            assert!(gpu.run(QueueKind::Graphics, &read, &resident)?);
            assert_eq!(
                pattern_mismatches(&Words::of(out)?),
                0,
                "{policy:?} at {address:#x}"
            );
        }
        // All GPU work has retired. Rewrite the section from its other CPU view, then let
        // the read IB perform its explicit invalidate before checking every sampled texel.
        unsafe {
            std::ptr::write_bytes(primary.pointer(), 0x15, SURFACE);
        }
        let read = read_ib(
            &bench.res.programs,
            tsharp(mirror.address(), 0, 27, 20),
            bench.res.texels.address(),
        )?;
        assert!(gpu.run(QueueKind::Graphics, &read, &resident)?);
        let texels = Words::of(&bench.res.texels)?;
        assert!(
            (0..SIZE * SIZE).all(|i| texels.u32(u64::from(i) * 4) == REWRITE),
            "{policy:?} CPU rewrite"
        );
        println!(
            "mirror={policy:?} draws={DRAWS} texels={} gpu_ticks={ticks:?} (first sample warmup)",
            SIZE * SIZE
        );
    }
    Ok(())
}
