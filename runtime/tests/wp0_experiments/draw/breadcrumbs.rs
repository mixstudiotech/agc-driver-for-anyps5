use super::*;
use agcdrv::agc::cmd::{
    packets::HostPackets,
    tables::{TableConverter, TableMemory},
    CommandEncoder, DeviceConstants, HostGeneration,
};
use agcdrv::agc::target::{Draw, DrawModifier, Op, Queue};
use agcdrv::agc::ShaderRegister;
use agcdrv::gpu::agc::surface::RenderedImages;

struct NoTables;
impl TableMemory for NoTables {
    fn store_pairs(&self, _: &[ShaderRegister]) -> agcdrv::Result<u64> {
        Err(agcdrv::Error::invalid(
            "the breadcrumb workload uses no indirect register tables",
        ))
    }
}

#[test]
#[ignore = "requires gfx1151/WDDM"]
fn copied_draw_and_dispatch_publish_recording_addresses() -> Outcome<()> {
    let mut bench = Bench::new()?;
    let mut marks = bench
        .gpu
        .memory(HostPackets::BREADCRUMB_BYTES as usize, MemoryKind::Readback)?;
    marks.fill(0)?;
    let constants = DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: marks.address(),
        context_ops: Default::default(),
        reset_registers: Box::default(),
    };
    let images = RenderedImages::default();
    let tables = TableConverter::new(&constants, &NoTables, &images);
    let encoder = CommandEncoder::new(&tables);
    let target = Target {
        address: bench.res.color.address(),
        xor: 0,
        mode: 27,
    };
    let mut expected = [0u64; 3];
    assert!(bench.gpu.has(QueueKind::Compute));
    for (index, (encoding, queue)) in [
        (Queue::Graphics, QueueKind::Graphics),
        (Queue::Compute, QueueKind::Compute),
        (Queue::Any, QueueKind::Graphics),
    ]
    .into_iter()
    .enumerate()
    {
        if encoding != Queue::Graphics {
            bench.res.texels.fill(0xff)?;
        }
        let mut ib = Ib::on(queue);
        let op = if encoding == Queue::Graphics {
            ib = begin(bench.res.ring)?;
            pipeline(
                &mut ib,
                bench.res.programs.vs_quad,
                bench.res.programs.ps_pattern,
                true,
            )?;
            targets(&mut ib, Some(target), None)?;
            set_indexed(&mut ib, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, 4)?;
            ib.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[1])?;
            Op::Draw {
                draw: Draw::Auto { count: 6 },
                modifier: DrawModifier::default(),
            }
        } else {
            prepare_read(
                &mut ib,
                &bench.res.programs,
                tsharp(target.address, 0, 27, 20),
                bench.res.texels.address(),
            )?;
            Op::Dispatch {
                groups: [SIZE * SIZE / 64, 1, 1],
                modifier: 0,
            }
        };
        let mut source = vec![0; encoder.size(&op, encoding)? as usize];
        encoder.write(&op, encoding, &mut source)?;
        let command = source[HostPackets::breadcrumb_dwords(encoding) as usize..].as_ptr() as u64;
        expected[index] = command;
        ib.stream.extend(&source);
        if encoding == Queue::Graphics {
            finish_draw(&mut ib)?;
        } else {
            ib.stream
                .event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
            ib.stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
        }
        let mut resident = bench.res.targets().to_vec();
        resident.push(&marks);
        assert!(
            bench.gpu.run(queue, &ib.finish(), &resident)?,
            "{queue:?} did not retire"
        );
        let words = Words::of(&marks)?;
        assert_eq!(
            [words.u64(0), words.u64(8), words.u64(16)],
            expected,
            "{encoding:?}"
        );
        // The parser reached the command, and what came before it ended.
        let page = HostPackets::breadcrumb_page(command);
        assert_eq!(
            [words.u64(page), words.u64(page + 8)],
            [command; 2],
            "{encoding:?}"
        );
        if encoding != Queue::Graphics {
            assert_eq!(pattern_mismatches(&Words::of(&bench.res.texels)?), 0);
        }
        println!("{encoding:?} on {queue:?}: {expected:x?}");
    }
    Ok(())
}
