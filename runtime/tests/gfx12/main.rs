use agcdrv::gpu::target::{gfx_ip_for_device, target_for_gfx_ip};
use shader::TargetIsa;

mod bindings;

#[test]
fn rx9070_uses_the_gfx12_compiler_and_8060s_keeps_gfx115() {
    assert_eq!(gfx_ip_for_device(0x1002, 0x7550), Some((12, 0, 1)));
    assert_eq!(
        target_for_gfx_ip(gfx_ip_for_device(0x1002, 0x7550)),
        TargetIsa::Gfx12
    );
    assert_eq!(
        target_for_gfx_ip(gfx_ip_for_device(0x1002, 0x1586)),
        TargetIsa::Gfx115
    );
}

#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the RX 9070 on mix under its GPU owner lock"]
fn rx9070_opens_without_falling_back_and_maps_device_memory() -> agcdrv::Result<()> {
    use agcdrv::backend::wddm::{Device, MemoryKind};
    let mut device = Device::open_for_device(0x7550)?;
    assert_eq!(device.identity().device_id, 0x7550);
    assert_eq!(
        agcdrv::gpu::target::host_target(device.identity()),
        TargetIsa::Gfx12
    );
    let topology = device.topology()?;
    assert_eq!(topology.shader_engines, 4);
    println!("RX9070_TOPOLOGY {topology:?}");
    let mut memory = device.allocate_kind(65536, MemoryKind::Device)?;
    let expected: Vec<u8> = (0..65536).map(|n| (n ^ (n >> 8)) as u8).collect();
    memory.write(0, &expected)?;
    assert_eq!(memory.read()?, expected);
    println!(
        "RX9070_DEVICE_MEMORY_OK identity={:?} bytes={}",
        device.identity(),
        expected.len()
    );
    Ok(())
}

#[cfg(all(windows, feature = "wddm"))]
fn cp_write(queue: agcdrv::backend::wddm::QueueKind) -> agcdrv::Result<()> {
    use agcdrv::amd::defs::cp_gfx12;
    use agcdrv::backend::wddm::{Device, MemoryKind, QueueKind, SubmitLayout};
    use agcdrv::gpu::packets::PacketStream;
    let mut device = Device::open_for_device(0x7550)?;
    if queue == QueueKind::Compute {
        device.open_compute_queue()?;
    }
    let mut memory = device.allocate_kind(65536, MemoryKind::Readback)?;
    memory.fill(0)?;
    let expected: Vec<u32> = (0..64).map(|n| 0x9070_0000 | n).collect();
    let mut packet = vec![0; 4 + expected.len()];
    let opcode = match queue {
        QueueKind::Graphics => {
            use cp_gfx12::pfp::WRITE_DATA as W;
            W::DST_SEL.set(&mut packet, W::enums::dst_sel::MEMORY);
            W::WR_CONFIRM.set(&mut packet, 1);
            W::ENGINE_SEL.set(&mut packet, W::enums::engine_sel::PREFETCH_PARSER);
            W::OPCODE
        }
        QueueKind::Compute => {
            use cp_gfx12::mec::WRITE_DATA as W;
            W::DST_SEL.set(&mut packet, W::enums::dst_sel::MEMORY);
            W::WR_CONFIRM.set(&mut packet, 1);
            W::OPCODE
        }
        _ => unreachable!(),
    };
    packet[2] = memory.address() as u32;
    packet[3] = (memory.address() >> 32) as u32;
    packet[4..].copy_from_slice(&expected);
    let mut stream = PacketStream::new();
    stream.raw_packet(opcode, 0, &packet[1..])?;
    stream.pad_to(8, 0);
    let serial = device.queue_host_on(queue, stream.words(), &[&memory], SubmitLayout::Single)?;
    device.wait_on(queue, serial)?;
    let actual = memory.read()?;
    for (index, expected) in expected.iter().enumerate() {
        assert_eq!(
            u32::from_le_bytes(actual[index * 4..index * 4 + 4].try_into().unwrap()),
            *expected
        );
    }
    println!(
        "RX9070_CP_WRITE_OK queue={queue:?} serial={serial} words={} state={:?}",
        expected.len(),
        device.query_device_state()
    );
    Ok(())
}

#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the RX 9070 on mix under its GPU owner lock"]
fn rx9070_graphics_write_retires_and_reaches_cpu() -> agcdrv::Result<()> {
    cp_write(agcdrv::backend::wddm::QueueKind::Graphics)
}

#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the RX 9070 on mix under its GPU owner lock"]
fn rx9070_compute_write_retires_and_reaches_cpu() -> agcdrv::Result<()> {
    cp_write(agcdrv::backend::wddm::QueueKind::Compute)
}

#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the RX 9070 on mix under its GPU owner lock"]
fn rx9070_translated_compute_stores_the_expected_value() -> Result<(), Box<dyn std::error::Error>> {
    use agcdrv::amd::defs::{cp_gfx12, pkt3::dwords::GCR_CNTL as G};
    use agcdrv::backend::wddm::{Device, MemoryKind};
    use agcdrv::gpu::{
        packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE},
        regs,
    };
    use shader::ir::{Fields, Flat, FlatSegment, Instruction, InstructionFamily, MemKind, Operand};
    let mut guest = vec![0x7e00_0280, 0x7e02_02ff, 0x9070_1201];
    let store = Instruction {
        pc: 12,
        family: InstructionFamily::Flat,
        opcode: 0x1c,
        flags: 0,
        fields: Fields::Flat(Flat {
            segment: FlatSegment::Global,
            vdst: 0,
            vdata: 1,
            vaddr: 0,
            saddr: Some(Operand::Sgpr(0)),
            uses_vaddr: true,
            offset: 0,
            glc: false,
            dlc: false,
            slc: false,
            lds: false,
            kind: MemKind::Store,
            data_dwords: 1,
        }),
        branch_target: None,
        words: Vec::new(),
    };
    guest.extend(shader::encode::encode_instruction(
        &store,
        TargetIsa::Gfx1013,
    )?);
    guest.push(0xbf81_0000);
    let interface = shader::ShaderInterface {
        guest_pgm_rsrc1: Some(0x000c_0000),
        guest_pgm_rsrc2: Some(2 << 1),
        ..Default::default()
    };
    let artifact = shader::Compiler::new(TargetIsa::Gfx12).compile_with_interface(
        &guest,
        shader::CompileOptions::new(TargetIsa::Gfx12, shader::ShaderStage::Compute, 32),
        &interface,
    )?;
    let mut device = Device::open_for_device(0x7550)?;
    let mut code = device.allocate_executable(artifact.code.len() * 4)?;
    code.write(0, &artifact.code_bytes())?;
    let mut output = device.allocate_kind(65536, MemoryKind::Readback)?;
    output.fill(0)?;
    let mut stream = PacketStream::new();
    let invalidation =
        gcr::INVALIDATE_ALL & !(G::GLM_WB.mask() | G::GLM_INV.mask() | G::GL1_INV.mask());
    stream.acquire_mem_global(invalidation)?;
    let topology = device.topology()?;
    for (se, byte) in [
        (0, 0xb858),
        (1, 0xb85c),
        (2, 0xb864),
        (3, 0xb868),
        (4, 0xb8ac),
        (5, 0xb8b0),
        (6, 0xb8b4),
        (7, 0xb8b8),
        (8, 0xb88c),
    ] {
        stream.set_registers(
            agcdrv::ir::RegisterBank::Shader,
            (byte - 0xb000) / 4,
            &[topology.compute_mask(se)],
        )?;
    }
    stream.set_run(
        regs::COMPUTE_PGM_LO,
        &[(code.address() >> 8) as u32, (code.address() >> 40) as u32],
    )?;
    stream.set_run(
        regs::COMPUTE_PGM_RSRC1,
        &[artifact.pgm_rsrc1, artifact.pgm_rsrc2],
    )?;
    stream.set(regs::COMPUTE_PGM_RSRC3, 0)?;
    stream.set(regs::COMPUTE_TMPRING_SIZE, 0)?;
    stream.set(regs::COMPUTE_RESOURCE_LIMITS, 0)?;
    stream.set_run(regs::COMPUTE_START, &[0; 3])?;
    stream.set_run(regs::COMPUTE_NUM_THREAD, &[1; 3])?;
    stream.set_run(
        regs::COMPUTE_USER_DATA,
        &[output.address() as u32, (output.address() >> 32) as u32],
    )?;
    stream.raw_packet(
        cp_gfx12::pfp::DISPATCH_DIRECT::OPCODE,
        SHADER_TYPE_COMPUTE,
        &[1, 1, 1, 1 | 1 << 15],
    )?;
    stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    stream.pad_to(8, 0);
    let serial = device.submit_host(stream.words(), &[&code, &output])?;
    device.wait(serial)?;
    let data = output.read()?;
    assert_eq!(
        u32::from_le_bytes(data[..4].try_into().unwrap()),
        0x9070_1201
    );
    println!(
        "RX9070_SHADER_STORE_OK value=90701201 shader_dwords={} state={:?}",
        artifact.code.len(),
        device.query_device_state()
    );
    Ok(())
}

#[test]
fn adapter_generation_is_fixed_for_the_lifetime_of_the_driver() {
    let driver = agcdrv::gpu::agc::Amd::new(TargetIsa::Gfx12).unwrap();
    driver.adopt(TargetIsa::Gfx12).unwrap();
    assert!(driver.adopt(TargetIsa::Gfx115).is_err());
    driver.adopt(TargetIsa::Gfx12).unwrap();
}

#[test]
fn addr3_2d_blocks_cover_each_element_exactly_once() -> agcdrv::Result<()> {
    use agcdrv::amd::surface::tiling::{Addressing, SurfaceDesc, SurfaceLayout};
    for (mode, bits) in [(1, 8u32), (2, 12), (3, 16)] {
        for log2 in 0..=4 {
            let width = 1 << (bits - log2).div_ceil(2);
            let height = 1 << ((bits - log2) / 2);
            let xor = (1 << (bits - 8)) - 1;
            let desc = SurfaceDesc {
                swizzle_mode: mode,
                width,
                height,
                bytes_per_element: 1 << log2,
                layers: 2,
                pipe_bank_xor: xor,
                ..Default::default()
            };
            let layout = SurfaceLayout::with_addressing(&desc, Addressing::Gfx12)?;
            assert_eq!(layout.block_extent(), [width, height, 1]);
            assert_eq!(layout.slice_stride(), 1 << bits);
            assert_eq!(
                layout.element_offset(0, 0, 1, 0)?,
                (1 << bits) + u64::from(xor << 8)
            );
            let mut used = vec![false; (width * height) as usize];
            for y in 0..height {
                for x in 0..width {
                    let addr = layout.element_offset(x, y, 0, 0)?;
                    assert_eq!(addr & ((1 << log2) - 1), 0);
                    assert!(!std::mem::replace(&mut used[(addr >> log2) as usize], true));
                }
            }
            assert!(used.into_iter().all(|v| v));
        }
    }
    Ok(())
}

#[test]
fn addr3_known_addresses_mip_tail_and_msaa_dimensions() -> agcdrv::Result<()> {
    use agcdrv::amd::surface::tiling::{
        Addressing::Gfx12, MsaaFootprint, SurfaceDesc, SurfaceLayout,
    };
    let desc = SurfaceDesc {
        swizzle_mode: 3,
        width: 256,
        height: 128,
        bytes_per_element: 4,
        ..Default::default()
    };
    let layout = SurfaceLayout::with_addressing(&desc, Gfx12)?;
    for (x, y, byte) in [
        (1, 0, 4),
        (0, 1, 8),
        (8, 0, 512),
        (0, 8, 256),
        (128, 0, 65536),
    ] {
        assert_eq!(layout.element_offset(x, y, 0, 0)?, byte);
    }
    assert_eq!(Gfx12.split_base(3, 0x1234_5a00), (0x1234_0000, 0x5a));
    assert_eq!(Gfx12.split_base(2, 0x1234_5a00), (0x1234_5000, 0xa));
    assert_eq!(Gfx12.split_base(1, 0x1234_5a00), (0x1234_5a00, 0));
    let mip = SurfaceLayout::with_addressing(
        &SurfaceDesc {
            mip_levels: 9,
            ..desc
        },
        Gfx12,
    )?;
    assert_eq!(mip.size_bytes(), 4 * 65536);
    assert_eq!(mip.mip_level(2).unwrap().tail_origin, Some([64, 0]));
    assert_eq!(mip.element_offset(0, 0, 0, 2)?, 32768);
    for (fragments, block) in [(2, [128, 64]), (4, [64, 64]), (8, [64, 32])] {
        let msaa = SurfaceDesc { fragments, ..desc };
        assert_eq!(MsaaFootprint::new(&msaa, Gfx12)?.block, block);
        assert!(SurfaceLayout::with_addressing(&msaa, Gfx12).is_err());
    }
    assert!(SurfaceLayout::with_addressing(
        &SurfaceDesc {
            swizzle_mode: 4,
            ..desc
        },
        Gfx12
    )
    .is_err());
    Ok(())
}

#[cfg(all(windows, feature = "wddm"))]
#[path = "../support/mapped_section.rs"]
mod mapped_section;

/// A single Addr3 tile in an imported pagefile section. Exercise the actual
/// display kernel and driver queue without relying on a desktop screenshot.
#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the RX 9070 on mix under its GPU owner lock"]
fn rx9070_imported_addr3_display_tile() -> Result<(), Box<dyn std::error::Error>> {
    use agcdrv::amd::surface::tiling::{Addressing, SurfaceDesc, SurfaceLayout};
    use agcdrv::backend::wddm::{Device, ImportCache, MemoryKind, QueueKind, SubmitLayout};
    use agcdrv::present::{
        kernels::display_convert, native::conversion_passes, Canvas, KernelLayout,
    };
    let tile = SurfaceLayout::with_addressing(
        &SurfaceDesc {
            width: 128,
            height: 128,
            bytes_per_element: 4,
            swizzle_mode: 3,
            pipe_bank_xor: 0x5a,
            ..Default::default()
        },
        Addressing::Gfx12,
    )?;
    let section = mapped_section::Section::new(65536).map();
    let mut expected = Vec::with_capacity(65536);
    for y in 0..128 {
        for x in 0..128 {
            let pixel = 0xff000000u32 | x | (y << 8) | ((x ^ y) << 16);
            let offset = tile.element_offset(x, y, 0, 0)? as usize;
            assert!(offset <= 65532 && offset % 4 == 0);
            // SAFETY: the checked dword belongs to the initialized 64 KiB mapping.
            unsafe { section.pointer().add(offset).cast::<u32>().write(pixel) };
            expected.extend_from_slice(&pixel.to_le_bytes());
        }
    }
    let mut device = Device::open_for_device(0x7550)?;
    device.open_driver_queue()?;
    let address = 0x0700_0000_0000;
    let reservation = device.reserve_va(address, 65536)?;
    // SAFETY: import drops before reservation and section, after the queue retires.
    let source = unsafe {
        device.import_host_memory_with(
            section.pointer(),
            65536,
            address,
            &reservation,
            ImportCache::Cached,
        )?
    };
    let mut output = device.allocate_kind(65536, MemoryKind::Readback)?;
    output.fill(0)?;
    let layout = KernelLayout {
        pitch: 1,
        log2_block_width: 7,
        log2_block_height: 7,
        log2_block_bytes: 16,
        xor: tile.pipe_bank_xor_bytes(),
        masks: tile.equation(),
        mode: 0,
    };
    let params = display_convert::ConvertParams::new(
        &layout,
        source.address(),
        output.address(),
        512,
        &Canvas::fit(128, 128, 128, 128)?,
        None,
    )?;
    let artifact = display_convert::host_artifact(TargetIsa::Gfx12, 32)?;
    let mut code = device.allocate_executable(artifact.code.len() * 4)?;
    code.write(0, &artifact.code_bytes())?;
    let mut block = device.allocate_kind(256, MemoryKind::Commands)?;
    block.write(0, &params.bytes())?;
    let words = conversion_passes(
        &artifact,
        code.address(),
        &[(block.address(), params.groups())],
        true,
    )?;
    let serial = device.queue_host_on(
        QueueKind::Driver,
        &words,
        &[&source, &code, &block, &output],
        SubmitLayout::Single,
    )?;
    device.wait_on(QueueKind::Driver, serial)?;
    let actual = output.read()?;
    assert_eq!(actual.len(), expected.len());
    let first = actual.iter().zip(&expected).position(|(a, b)| a != b);
    assert_eq!(first, None, "first incorrect display byte");
    println!("RX9070_DISPLAY_IMPORT_OK pixels=16384 bytes=65536");
    Ok(())
}

/// Read the three live register banks and all three ring pointers across
/// kernel submissions and an explicit ResetQueue, without shaders or draws.
#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the RX 9070 on mix under its GPU owner lock"]
fn rx9070_graphics_shadow_banks_before_draw() -> agcdrv::Result<()> {
    use agcdrv::amd::defs::gfx12;
    use agcdrv::backend::wddm::{Buffer, Device, MemoryKind, QueueKind};
    use agcdrv::gpu::agc::{arena::Range, queue::state::GraphicsStateBlock, Generation};
    use agcdrv::gpu::packets::{gcr, PacketStream};
    use agcdrv::gpu::state_block::{RingLayout, StateBlockConfig};
    use agcdrv::gpu::target::GpuProperties;
    use agcdrv::ir::RegisterBank::{Context, Shader, UserConfig};

    fn mapped(buffer: &Buffer) -> Range {
        let (cpu, bytes) = buffer.mapping().expect("mapped queue allocation");
        Range {
            cpu,
            gpu: buffer.address(),
            bytes,
        }
    }

    let mut device = Device::open_for_device(0x7550)?;
    let gpu = GpuProperties::query(&device)?;
    let generation = Generation::of(TargetIsa::Gfx12)?;
    let rings = device.allocate_ge_rings(RingLayout::new(&gpu)?.bytes)?;
    let config = StateBlockConfig::for_gpu(gpu, rings.address)?;
    let layout = GraphicsStateBlock::layout(generation);
    let image = device.allocate_kind(layout.bytes as usize, MemoryKind::Device)?;
    let slot = device.allocate_kind(256, MemoryKind::Commands)?;
    // SAFETY: the test owns both unused mappings until all work has retired.
    let state =
        unsafe { GraphicsStateBlock::for_gpu(generation, mapped(&image), mapped(&slot), &config)? };
    use agcdrv::amd::defs::cp_gfx12::pfp::COPY_DATA as Copy;
    let mut readback = device.allocate_kind(65536, MemoryKind::Readback)?;
    readback.fill(0xcd)?;
    let targets = device.share_targets(&[&rings.buffer, &image, &slot, &readback])?;
    let probes = [
        (Context, gfx12::PA_CL_VPORT_XSCALE::OFFSET, 0x3f000000),
        (Shader, gfx12::SPI_SHADER_USER_DATA_PS_0::OFFSET, 0x12017550),
        (UserConfig, gfx12::TA_CS_BC_BASE_ADDR::OFFSET, 0x123400),
        (Shader, gfx12::COMPUTE_USER_DATA_0::OFFSET, 0x02051000),
    ];
    let defaults = probes.map(|(bank, byte, value)| (bank, byte / 4 - bank.base(), value));
    let mut regs = probes.map(|(_, byte, value)| (byte / 4, value)).to_vec();
    let ge = RingLayout::new(&gpu)?;
    regs.extend([
        (
            gfx12::SPI_ATTRIBUTE_RING_BASE::OFFSET / 4,
            (rings.address >> 16) as u32,
        ),
        (
            gfx12::GE_POS_RING_BASE::OFFSET / 4,
            ((rings.address + u64::from(ge.position_offset)) >> 16) as u32,
        ),
        (
            gfx12::GE_PRIM_RING_BASE::OFFSET / 4,
            ((rings.address + u64::from(ge.primitive_offset)) >> 16) as u32,
        ),
    ]);
    use agcdrv::gpu::agc::shadow::ContextStateOp;
    for round in 0..5 {
        let mut s = PacketStream::for_host(gpu.host, false);
        match round {
            0 => {
                s.extend(&state.shadow().initial_state(&config, &defaults)?);
                for (bank, offset, value) in defaults {
                    s.set_registers(bank, offset, &[value | 8])?;
                }
            }
            1 => {
                // Simulate a driver dispatch changing compute user data on the graphics queue.
                let [save, restore] = state.shadow().driver_dispatch();
                s.extend(save);
                s.set_registers(Shader, defaults[3].1, &[0x175])?;
                s.extend(restore);
            }
            2 => s.extend(state.shadow().context_op(ContextStateOp::PushThenClear)),
            3 => s.extend(state.shadow().context_op(ContextStateOp::Pop)),
            _ => s.extend(state.shadow().reset_with_pushed()),
        }
        let ctrl = Copy::SRC_SEL
            .field
            .put(Copy::enums::src_sel::MEM_MAPPED_REGISTER)
            | Copy::DST_SEL.field.put(Copy::enums::dst_sel::TC_L2)
            | Copy::WR_CONFIRM.field.put(1);
        for (i, &(reg, _)) in regs.iter().enumerate() {
            let dst = readback.address() + (i * 4) as u64;
            s.raw_packet(
                Copy::OPCODE,
                0,
                &[ctrl, reg, 0, dst as u32, (dst >> 32) as u32],
            )?;
        }
        s.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        s.pad_to(8, 0);
        let serial = device.queue_images_after(
            QueueKind::Graphics,
            state.preamble(),
            &[s.into_words()],
            &targets,
        )?;
        device.wait_on(QueueKind::Graphics, serial)?;
        let actual: Vec<u32> = readback.read()?[..regs.len() * 4]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let expected: Vec<u32> = regs
            .iter()
            .enumerate()
            .map(|(i, &(_, v))| if i < defaults.len() && round != 4 && !(round == 2 && i == 0) { v | 8 } else { v })
            .collect();
        println!(
            "RX9070_BANKS serial={serial} CX/SH/UC/CS/ATTR/POS/PRIM={actual:x?} wanted={expected:x?}"
        );
        assert_eq!(actual, expected);
        readback.fill(0xcd)?;
    }
    Ok(())
}

/// Isolate WDDM's firmware-managed shadow from legacy application image writes.
/// No shader or drawing. Match the three registers read in wp3_state.
#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the RX 9070 on mix under its GPU owner lock"]
fn rx9070_firmware_context_retention() -> agcdrv::Result<()> {
    use agcdrv::amd::defs::{cp_gfx12::pfp, gfx12 as g};
    use agcdrv::backend::wddm::{Device, MemoryKind, QueueKind};
    use agcdrv::gpu::packets::{gcr, PacketStream};
    use agcdrv::gpu::target::GpuProperties;
    use agcdrv::ir::RegisterBank::{Context, Shader, UserConfig};
    use pfp::COPY_DATA as Copy;

    let mut device = Device::open_for_device(0x7550)?;
    let gpu = GpuProperties::query(&device)?;
    let mut readback = device.allocate_kind(65536, MemoryKind::Readback)?;
    readback.fill(0xcd)?;
    let mut tables = device.allocate_kind(65536, MemoryKind::Device)?;
    let probes = [
        (
            Context,
            g::PA_CL_VPORT_XSCALE::OFFSET,
            0x3f000000,
            pfp::LOAD_CONTEXT_REG_INDEX::OPCODE,
        ),
        (
            Shader,
            g::SPI_SHADER_USER_DATA_PS_0::OFFSET,
            0x12017550,
            pfp::LOAD_SH_REG_INDEX::OPCODE,
        ),
        (
            UserConfig,
            g::TA_CS_BC_BASE_ADDR::OFFSET,
            0x123400,
            pfp::LOAD_UCONFIG_REG_INDEX::OPCODE,
        ),
    ];
    for (i, &(bank, byte, value, _)) in probes.iter().enumerate() {
        tables.write(8 * i, &(byte / 4 - bank.base()).to_le_bytes())?;
        tables.write(8 * i + 4, &(value | 8u32).to_le_bytes())?;
    }
    let targets = device.share_targets(&[&readback, &tables])?;
    let mut pre = PacketStream::for_host(gpu.host, false);
    pre.raw_packet(pfp::CONTEXT_CONTROL::OPCODE, 0, &[0x81018002, 0x81018003])?;
    let read = |s: &mut PacketStream, row: usize| -> agcdrv::Result<()> {
        let ctrl = Copy::SRC_SEL
            .field
            .put(Copy::enums::src_sel::MEM_MAPPED_REGISTER)
            | Copy::DST_SEL.field.put(Copy::enums::dst_sel::TC_L2)
            | Copy::WR_CONFIRM.field.put(1);
        for (i, &(_, byte, _, _)) in probes.iter().enumerate() {
            let dst = readback.address() + ((row * 3 + i) * 4) as u64;
            s.raw_packet(
                Copy::OPCODE,
                0,
                &[ctrl, byte / 4, 0, dst as u32, (dst >> 32) as u32],
            )?;
        }
        Ok(())
    };
    for round in 0..2 {
        let mut s = PacketStream::for_host(gpu.host, false);
        if round == 0 {
            for (bank, byte, value, _) in probes {
                s.set_registers(bank, byte / 4 - bank.base(), &[value])?;
            }
            read(&mut s, 0)?;
            s.acquire_mem_global(gcr::INVALIDATE_ALL)?;
            for (i, &(_, _, _, op)) in probes.iter().enumerate() {
                let addr = tables.address() + 8 * i as u64;
                s.raw_packet(op, 0, &[addr as u32, (addr >> 32) as u32, 0x80000000, 1])?;
            }
            read(&mut s, 1)?;
        } else {
            read(&mut s, 2)?;
        }
        s.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        s.pad_to(8, 0);
        let serial = device.queue_images_after(
            QueueKind::Graphics,
            pre.words(),
            &[s.into_words()],
            &targets,
        )?;
        device.wait_on(QueueKind::Graphics, serial)?;
    }
    let observed: Vec<u32> = readback.read()?[..36]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    println!("RX9070_FIRMWARE SET / INDEX / next IB CX SH UC={observed:08x?}");
    assert_eq!(observed[..3], probes.map(|p| p.2));
    assert_eq!(observed[3..6], probes.map(|p| p.2 | 8));
    assert_eq!(observed[6..9], observed[3..6]);
    Ok(())
}
