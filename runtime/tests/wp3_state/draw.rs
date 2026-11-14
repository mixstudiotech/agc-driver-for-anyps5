//! The E-idx VertexID probe, with a draw that takes its index base from the CP (D76, D82).

use crate::harness::{Graphics, Outcome, Words};
use crate::shaders::{PS_PATTERN, VS_RECORD};
use agcdrv::agc::cmd::CpParameter;
use agcdrv::agc::target::Op;
use agcdrv::amd::defs::{cp_gfx11::pfp, gfx115 as g, pkt3};
use agcdrv::backend::wddm::Buffer;
use agcdrv::gpu::packets::{gcr, PacketStream};
use agcdrv::gpu::regs as host;
use agcdrv::ir::RegisterBank;

struct Pipeline(Buffer);

impl Pipeline {
    const PIXEL_OFFSET: usize = 512;
    /// The result words counted by vs_record.s in WP0.
    const PRIMITIVES: usize = 1020;

    fn new(queue: &mut Graphics, target: u64) -> Outcome<Self> {
        let mut code = queue.device.allocate_executable(4096)?;
        let mut vs = VS_RECORD;
        let low = vs
            .iter()
            .position(|&word| word == 0xa5a5_a5a5)
            .ok_or("missing probe address low")?;
        let high = vs
            .iter()
            .position(|&word| word == 0x5a5a_5a5a)
            .ok_or("missing probe address high")?;
        vs[low] = target as u32;
        vs[high] = (target >> 32) as u32;
        code.write(0, &vs.map(u32::to_le_bytes).concat())?;
        code.write(Self::PIXEL_OFFSET, &PS_PATTERN.map(u32::to_le_bytes).concat())?;
        Ok(Self(code))
    }

    /// The raw gfx11.5 NGG passthrough pipeline from WP0 E-idx. Rasterization is killed, with
    /// colour and depth targets disabled, so only the vertex shader's counters are written.
    fn install(&self, stream: &mut PacketStream) -> Outcome<()> {
        let vertex = self.0.address();
        let pixel = vertex + Self::PIXEL_OFFSET as u64;
        let mut set = |byte: u32, values: &[u32]| -> Outcome<()> {
            let bank = match byte {
                0x30000.. => RegisterBank::UserConfig,
                0x28000.. => RegisterBank::Context,
                _ => RegisterBank::Shader,
            };
            stream.set_registers(bank, byte / 4 - bank.base(), values)?;
            Ok(())
        };
        use g::SPI_SHADER_PGM_RSRC1_GS as Gs;
        let gs = Gs::VGPRS.put(7)
            | Gs::FLOAT_MODE.put(0xc0)
            | Gs::DX10_CLAMP.put(1)
            | Gs::MEM_ORDERED.put(1)
            | Gs::GS_VGPR_COMP_CNT.put(1);
        set(
            g::SPI_SHADER_PGM_LO_ES::OFFSET,
            &[(vertex >> 8) as u32, (vertex >> 40) as u32],
        )?;
        set(Gs::OFFSET, &[gs, g::SPI_SHADER_PGM_RSRC2_GS::USER_SGPR.put(2)])?;
        set(g::SPI_SHADER_USER_DATA_GS_0::OFFSET, &[0, 0])?;
        use g::SPI_SHADER_PGM_RSRC1_PS as Ps;
        let ps = Ps::VGPRS.put(7) | Ps::FLOAT_MODE.put(0xc0) | Ps::DX10_CLAMP.put(1) | Ps::MEM_ORDERED.put(1);
        set(
            g::SPI_SHADER_PGM_LO_PS::OFFSET,
            &[(pixel >> 8) as u32, (pixel >> 40) as u32],
        )?;
        set(Ps::OFFSET, &[ps, 0])?;
        use g::VGT_SHADER_STAGES_EN as S;
        set(
            S::OFFSET,
            &[S::ES_EN.put(2)
                | S::PRIMGEN_EN.put(1)
                | S::MAX_PRIMGRP_IN_WAVE.put(2)
                | S::PRIMGEN_PASSTHRU_EN.put(1)
                | S::PRIMGEN_PASSTHRU_NO_MSG.put(1)],
        )?;
        set(
            g::SPI_VS_OUT_CONFIG::OFFSET,
            &[g::SPI_VS_OUT_CONFIG::NO_PC_EXPORT.put(1)],
        )?;
        set(g::PA_CL_VS_OUT_CNTL::OFFSET, &[0])?;
        set(g::VGT_REUSE_OFF::OFFSET, &[0])?;
        use g::SPI_PS_INPUT_ENA as I;
        let inputs = I::PERSP_CENTER_ENA.put(1) | I::POS_X_FLOAT_ENA.put(1) | I::POS_Y_FLOAT_ENA.put(1);
        set(I::OFFSET, &[inputs, inputs])?;
        set(g::SPI_PS_IN_CONTROL::OFFSET, &[0])?;
        set(
            g::SPI_SHADER_Z_FORMAT::OFFSET,
            &[0, g::SPI_SHADER_COL_FORMAT::COL0_EXPORT_FORMAT.put(1)],
        )?;
        set(
            g::DB_SHADER_CONTROL::OFFSET,
            &[g::DB_SHADER_CONTROL::Z_ORDER.put(1)],
        )?;
        use g::PA_CL_CLIP_CNTL as C;
        set(
            C::OFFSET,
            &[C::DX_CLIP_SPACE_DEF.put(1)
                | C::DX_LINEAR_ATTR_CLIP_ENA.put(1)
                | C::DX_RASTERIZATION_KILL.put(1)],
        )?;
        set(g::PA_SU_SC_MODE_CNTL::OFFSET, &[0])?;
        use g::PA_SC_MODE_CNTL_0 as M;
        set(
            M::OFFSET,
            &[M::VPORT_SCISSOR_ENABLE.put(1) | M::ALTERNATE_RBS_PER_TILE.put(1)],
        )?;
        set(g::PA_SC_AA_CONFIG::OFFSET, &[0])?;
        set(g::PA_SC_AA_MASK_X0Y0_X1Y0::OFFSET, &[u32::MAX; 2])?;
        use g::DB_EQAA as E;
        set(
            E::OFFSET,
            &[E::HIGH_QUALITY_INTERSECTIONS.put(1)
                | E::INCOHERENT_EQAA_READS.put(1)
                | E::STATIC_ANCHOR_ASSOCIATIONS.put(1)],
        )?;
        let half = 128.0f32.to_bits();
        set(
            g::PA_CL_VPORT_XSCALE::OFFSET,
            &[half, half, half, half, 1.0f32.to_bits(), 0],
        )?;
        let br = 256 | 256 << 16;
        set(g::PA_SC_VPORT_SCISSOR_0_TL::OFFSET, &[1 << 31, br])?;
        set(g::PA_SC_WINDOW_OFFSET::OFFSET, &[0, 1 << 31, br])?;
        set(g::PA_SC_SCREEN_SCISSOR_BR::OFFSET, &[br])?;
        set(g::PA_SC_CLIPRECT_RULE::OFFSET, &[0xffff])?;
        set(g::PA_SU_HARDWARE_SCREEN_OFFSET::OFFSET, &[0])?;

        // The title's default GE_CNTL is 0. Install the E-idx geometry config and disable targets.
        stream.set(host::GE_CNTL, 0x1f81_0080)?;
        stream.set(host::CB_TARGET_MASK, 0)?;
        stream.set(host::DB_DEPTH_CONTROL, 0)?;
        stream.set(host::DB_RENDER_CONTROL, 0)?;
        stream.set(host::DB_HTILE_SURFACE, 0)?;
        let prim = pfp::SET_UCONFIG_REG_INDEX::INDEX.field.put(1) | host::VGT_PRIMITIVE_TYPE.dword;
        stream.raw_packet(pfp::SET_UCONFIG_REG_INDEX::OPCODE, 0, &[prim, 4])?; // triangle list
        Ok(())
    }
}

#[test]
#[ignore = "requires the mix GPU"]
fn restore_slot_replays_indexed_draw_parameters() -> Outcome<()> {
    let mut queue = Graphics::open()?;
    let counters = queue.readback(16 << 10)?;
    let pipeline = Pipeline::new(&mut queue, counters.address())?;
    let mut indices = queue.readback(4096)?;
    // One skipped index, then six vertices. The same bytes read as 16-bit values at offset 1
    // yield 0, 5, 0, 6, 0, 7.
    let data = [3u32, 5, 6, 7, 8, 9, 10];
    indices.write(0, &data.map(u32::to_le_bytes).concat())?;
    const DECOY_OFFSET: usize = 256;
    indices.write(
        DECOY_OFFSET,
        &[3u32, 1, 2, 3, 4, 1, 2].map(u32::to_le_bytes).concat(),
    )?;
    let instances = 2;
    let parameters = [
        (CpParameter::IndexType, Op::IndexType(1)),
        (CpParameter::IndexBase, Op::IndexBase(indices.address())),
        (CpParameter::IndexCount, Op::IndexCount(data.len() as u32)),
        (CpParameter::Instances, Op::Instances(instances)),
    ];
    let targets = [&pipeline.0, &indices, &counters];
    let mut capture = PacketStream::new();
    pipeline.install(&mut capture)?;
    for (_, op) in parameters {
        queue.record(&mut capture, op)?;
    }
    // Leave different live CP state after the captures, with a valid index address in case
    // replay fails. A kernel submission that happens to retain CP state must still fail the check.
    for (parameter, op) in [
        (CpParameter::IndexType, Op::IndexType(0)),
        (
            CpParameter::IndexBase,
            Op::IndexBase(indices.address() + DECOY_OFFSET as u64),
        ),
        (CpParameter::IndexCount, Op::IndexCount(1)),
        (CpParameter::Instances, Op::Instances(1)),
    ] {
        capture.extend(&queue.encode(op)?[..parameter.dwords() as usize]);
    }
    queue.submit(capture, &targets)?;

    let slot = Words::of(&queue.restore)?;
    for (parameter, op) in parameters {
        let encoded = queue.encode(op)?;
        let words = (0..parameter.dwords())
            .map(|i| slot.dword((parameter.offset() + i) as usize))
            .collect::<Vec<_>>();
        println!("{parameter:?} captured {words:08x?}");
        assert_eq!(words, encoded[..parameter.dwords() as usize]);
    }

    let mut draw = PacketStream::new();
    let initiator = g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(g::enums::VGT_DI_SOURCE_SELECT::DI_SRC_SEL_DMA);
    // PAL's BuildDrawIndexOffset2 uses the remaining buffer length in MAX_SIZE.
    draw.raw_packet(pkt3::DRAW_INDEX_OFFSET_2, 0, &[6, 1, 6, initiator])?;
    draw.release_mem_pws_bottom_of_pipe()?;
    draw.acquire_mem_pws_wait()?;
    draw.acquire_mem_global(gcr::INVALIDATE_ALL)?;
    queue.submit(draw, &targets)?;

    let counters = Words::of(&counters)?;
    let seen = (0..64)
        .filter_map(|id| {
            let count = counters.dword(id);
            (count != 0).then_some((id, count))
        })
        .collect::<Vec<_>>();
    let primitives = counters.dword(Pipeline::PRIMITIVES);
    println!("VertexID counts {seen:?}, primitives {primitives}");
    assert_eq!(seen, (5..=10).map(|id| (id, instances)).collect::<Vec<_>>());
    assert_eq!(primitives, 2 * instances);
    Ok(())
}

/// Where the draw of `replay_variants` gets its parameters from.
#[derive(Clone, Copy, Debug)]
enum Variant {
    /// Captures, then the slot called as an IB2 as the preamble does, then the draw: one kernel
    /// submission.
    SameSubmission,
    /// The draw alone in the next kernel submission, after the preamble (the queue's way).
    NextSubmission,
    /// As `NextSubmission`, with INDEX_BASE given again right before the draw.
    ExplicitBase,
    /// As `NextSubmission`, with DRAW_INDEX_2, which carries the index address itself.
    DrawIndex2,
}

/// Diagnosis of the restore slot replay: which of the replayed parameters reach a draw.
#[test]
#[ignore = "requires the mix GPU"]
fn replay_variants() -> Outcome<()> {
    let mut queue = Graphics::open()?;
    for variant in [Variant::SameSubmission, Variant::NextSubmission, Variant::ExplicitBase, Variant::DrawIndex2] {
        let counters = queue.readback(16 << 10)?;
        let pipeline = Pipeline::new(&mut queue, counters.address())?;
        let mut indices = queue.readback(4096)?;
        indices.write(0, &[3u32, 5, 6, 7, 8, 9, 10].map(u32::to_le_bytes).concat())?;
        indices.write(256, &[3u32, 1, 2, 3, 4, 1, 2].map(u32::to_le_bytes).concat())?;
        let targets = [&pipeline.0, &indices, &counters];
        let mut stream = PacketStream::new();
        pipeline.install(&mut stream)?;
        for op in [Op::IndexType(1), Op::IndexBase(indices.address()), Op::IndexCount(7), Op::Instances(2)] {
            queue.record(&mut stream, op)?;
        }
        for (parameter, op) in [
            (CpParameter::IndexType, Op::IndexType(0)),
            (CpParameter::IndexBase, Op::IndexBase(indices.address() + 256)),
            (CpParameter::IndexCount, Op::IndexCount(1)),
            (CpParameter::Instances, Op::Instances(1)),
        ] {
            stream.extend(&queue.encode(op)?[..parameter.dwords() as usize]);
        }
        if matches!(variant, Variant::SameSubmission) {
            stream.raw_packet(pfp::PFP_SYNC_ME::OPCODE, 0, &[0])?;
            let call = Op::Jump { target: queue.state.restore_slot().address(), dwords: 24, chain: false, abi_control: 0 };
            stream.extend(&queue.encode(call)?);
        } else {
            queue.submit(stream, &targets)?;
            stream = PacketStream::new();
        }
        if matches!(variant, Variant::ExplicitBase) {
            stream.extend(&queue.encode(Op::IndexBase(indices.address()))?[..CpParameter::IndexBase.dwords() as usize]);
        }
        let initiator = g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(g::enums::VGT_DI_SOURCE_SELECT::DI_SRC_SEL_DMA);
        match variant {
            Variant::DrawIndex2 => {
                let base = indices.address() + 4;
                stream.raw_packet(pkt3::DRAW_INDEX_2, 0, &[6, base as u32, (base >> 32) as u32, 6, initiator])?
            }
            _ => stream.raw_packet(pkt3::DRAW_INDEX_OFFSET_2, 0, &[6, 1, 6, initiator])?,
        }
        stream.release_mem_pws_bottom_of_pipe()?;
        stream.acquire_mem_pws_wait()?;
        stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        queue.submit(stream, &targets)?;
        let counters = Words::of(&counters)?;
        let seen = (0..64)
            .filter_map(|id| {
                let count = counters.dword(id);
                (count != 0).then_some((id, count))
            })
            .collect::<Vec<_>>();
        println!("{variant:?}: VertexID counts {seen:?}, primitives {}", counters.dword(Pipeline::PRIMITIVES));
    }
    Ok(())
}

/// E-idxbase (WP3): which CP draw parameters survive which boundary inside one kernel submission.
/// The restore slot replay in the preamble IB reached NUM_INSTANCES but not INDEX_BASE
/// (`replay_variants`), so the parameters are set on one side of each boundary and drawn on the
/// other: in one IB (control), in the next IB entry, in a preamble entry before the main one, and
/// across an INDIRECT_BUFFER chain.
#[derive(Clone, Copy, Debug)]
enum Boundary {
    SameIb,
    NextEntry,
    Preamble,
    Chain,
}

/// Sets 32-bit indices at `indices`, 7 of them, and two instances, as raw parameter packets
/// (no captures; the restore slot is not involved).
fn set_parameters(queue: &Graphics, stream: &mut PacketStream, indices: u64) -> Outcome<()> {
    for (parameter, op) in [
        (CpParameter::IndexType, Op::IndexType(1)),
        (CpParameter::IndexBase, Op::IndexBase(indices)),
        (CpParameter::IndexCount, Op::IndexCount(7)),
        (CpParameter::Instances, Op::Instances(2)),
    ] {
        stream.extend(&queue.encode(op)?[..parameter.dwords() as usize]);
    }
    Ok(())
}

/// One draw of six indices from index 1, with the base from INDEX_BASE (`offset`) or in the
/// packet, then a wait for the GPU and cache invalidation.
fn draw_tail(stream: &mut PacketStream, packet_address: Option<u64>) -> Outcome<()> {
    let initiator = g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(g::enums::VGT_DI_SOURCE_SELECT::DI_SRC_SEL_DMA);
    match packet_address {
        Some(base) => stream.raw_packet(pkt3::DRAW_INDEX_2, 0, &[6, base as u32, (base >> 32) as u32, 6, initiator])?,
        None => stream.raw_packet(pkt3::DRAW_INDEX_OFFSET_2, 0, &[6, 1, 6, initiator])?,
    }
    stream.release_mem_pws_bottom_of_pipe()?;
    stream.acquire_mem_pws_wait()?;
    stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
    Ok(())
}

/// Runs one boundary and prints what the draw saw: VertexIDs (index base and type) and
/// primitives (instances). With `packet_base` the draw carries its own index address, so a lost
/// INDEX_BASE cannot fault.
fn boundary(boundary: Boundary, packet_base: bool) -> Outcome<()> {
    let mut queue = Graphics::open()?;
    let counters = queue.readback(16 << 10)?;
    let pipeline = Pipeline::new(&mut queue, counters.address())?;
    let mut indices = queue.readback(4096)?;
    indices.write(0, &[3u32, 5, 6, 7, 8, 9, 10].map(u32::to_le_bytes).concat())?;
    let address = packet_base.then(|| indices.address() + 4);
    let mut chained = queue.device.allocate_kind(4096, agcdrv::backend::wddm::MemoryKind::Commands)?;
    let mut set = PacketStream::new();
    set_parameters(&queue, &mut set, indices.address())?;
    let mut pipe = PacketStream::new();
    pipeline.install(&mut pipe)?;
    let mut draw = PacketStream::new();
    draw_tail(&mut draw, address)?;
    // The chained IB holds the draw for `Chain`.
    let mut chained_words = draw.words().to_vec();
    chained_words.resize(chained_words.len().next_multiple_of(8), 0xffff_1000);
    chained.write(0, &chained_words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>())?;
    let targets = [&pipeline.0, &indices, &counters, &chained];
    match boundary {
        Boundary::SameIb => {
            pipe.extend(set.words());
            pipe.extend(draw.words());
            queue.submit_images(&[], vec![pipe], &targets)?;
        }
        Boundary::NextEntry => {
            pipe.extend(set.words());
            queue.submit_images(&[], vec![pipe, draw], &targets)?;
        }
        Boundary::Preamble => {
            set.pad_to(8, 0);
            pipe.extend(draw.words());
            queue.submit_images(&set.into_words(), vec![pipe], &targets)?;
        }
        Boundary::Chain => {
            pipe.extend(set.words());
            let chain = Op::Jump { target: chained.address(), dwords: chained_words.len() as u32, chain: true, abi_control: 0 };
            pipe.extend(&queue.encode(chain)?);
            queue.submit_images(&[], vec![pipe], &targets)?;
        }
    }
    let counters = Words::of(&counters)?;
    let seen = (0..64)
        .filter_map(|id| {
            let count = counters.dword(id);
            (count != 0).then_some((id, count))
        })
        .collect::<Vec<_>>();
    let base = if packet_base { "base in the packet" } else { "base from INDEX_BASE" };
    println!("E-idxbase {boundary:?} ({base}): VertexID counts {seen:?}, primitives {}", counters.dword(Pipeline::PRIMITIVES));
    Ok(())
}

/// Index type and instances across every boundary; the draw carries its own base.
#[test]
#[ignore = "requires the mix GPU"]
fn e_idxbase_type_and_instances() -> Outcome<()> {
    for kind in [Boundary::SameIb, Boundary::NextEntry, Boundary::Preamble, Boundary::Chain] {
        boundary(kind, true)?;
    }
    Ok(())
}

// INDEX_BASE across one boundary each: a lost base reads address 0 and faults the context, so
// each runs in its own process.
#[test]
#[ignore = "requires the mix GPU"]
fn e_idxbase_same_ib() -> Outcome<()> {
    boundary(Boundary::SameIb, false)
}
#[test]
#[ignore = "requires the mix GPU"]
fn e_idxbase_next_entry() -> Outcome<()> {
    boundary(Boundary::NextEntry, false)
}
#[test]
#[ignore = "requires the mix GPU"]
fn e_idxbase_preamble() -> Outcome<()> {
    boundary(Boundary::Preamble, false)
}
#[test]
#[ignore = "requires the mix GPU"]
fn e_idxbase_chain() -> Outcome<()> {
    boundary(Boundary::Chain, false)
}
