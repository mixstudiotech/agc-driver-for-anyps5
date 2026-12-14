use super::*;
use agcdrv::amd::defs::pkt3;
use agcdrv::backend::wddm::{Buffer, Device, MemoryKind, QueueKind, SubmitLayout};
use agcdrv::gpu::{
    packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE},
    regs,
};
use shader::ir::{Flat, FlatSegment, MemKind};

fn dispatch(
    device: &mut Device,
    targets: [&Buffer; 3],
    wave: u8,
    address: u64,
    artifact: &shader::ShaderArtifact,
    user: &[u32; 16],
) -> agcdrv::Result<()> {
    let mut stream = PacketStream::new_compute();
    stream.acquire_mem_global(gcr::GLK_INV | gcr::GLV_INV | gcr::GL1_INV | gcr::GL2_INV)?;
    stream.set(regs::COMPUTE_PGM_RSRC3, 0)?;
    stream.set(regs::COMPUTE_TMPRING_SIZE, 0)?;
    stream.set(regs::COMPUTE_RESOURCE_LIMITS, 0)?;
    stream.set_run(regs::COMPUTE_START, &[0, 0, 0])?;
    stream.set_run(regs::COMPUTE_NUM_THREAD, &[u32::from(wave), 1, 1])?;
    stream.set_run(regs::COMPUTE_USER_DATA, user)?;
    stream.set_run(
        regs::COMPUTE_PGM_LO,
        &[(address >> 8) as u32, (address >> 40) as u32],
    )?;
    stream.set(regs::COMPUTE_PGM_RSRC1, artifact.pgm_rsrc1)?;
    stream.set(regs::COMPUTE_PGM_RSRC2, artifact.pgm_rsrc2)?;
    stream.raw_packet(
        pkt3::DISPATCH_DIRECT,
        SHADER_TYPE_COMPUTE,
        &[1, 1, 1, 1 | if wave == 32 { 1 << 15 } else { 0 }],
    )?;
    stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    let serial = device.queue_host_on(
        QueueKind::Compute,
        stream.words(),
        &targets,
        SubmitLayout::Single,
    )?;
    device.wait_on(QueueKind::Compute, serial)
}

#[test]
#[ignore = "requires the native AMD WDDM device"]
fn hardware_calls_returns_and_zero_exec_preserve_the_register_file(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut device = Device::open()?;
    device.open_compute_queue()?;
    let target = agcdrv::gpu::target::host_target(device.identity());
    let mut code = device.allocate_executable(0x10000 * 128)?;
    let mut output = device.allocate_kind(4096, MemoryKind::Readback)?;
    let mut links = device.allocate_kind(4096, MemoryKind::Readback)?;
    links.fill(0)?;
    let mut cases = 0;
    for wave in [32, 64] {
        for wide in [false, true] {
            for linked in [false, true] {
                for (source, destination) in [(102, 102), (104, 102), (102, 104), (2, 90)] {
                    for direct in [false, true] {
                        for zero_exec in [false, true] {
                            let guest_base = if wide && !linked {
                                0xffff_ffe0
                            } else {
                                kernel::BASE
                            };
                            let k = kernel::Kernel::at(source, destination, guest_base);
                            let mut prefix = Vec::new();
                            for r in 2..106 {
                                if !(12..16).contains(&r) {
                                    kernel::literal(&mut prefix, r, 0x1743_0000 | u32::from(r));
                                }
                            }
                            kernel::literal(&mut prefix, destination, k.return_pc as u32);
                            kernel::literal(
                                &mut prefix,
                                destination + 1,
                                (k.return_pc >> 32) as u32,
                            );
                            kernel::literal(&mut prefix, 106, 0x1234_5678);
                            kernel::literal(
                                &mut prefix,
                                107,
                                if wave == 64 { 0x8765_4321 } else { 0 },
                            );
                            kernel::literal(&mut prefix, 126, if zero_exec { 0 } else { 1 });
                            kernel::literal(&mut prefix, 127, 0);
                            prefix.push(0xbf06_800f);
                            let base = guest_base - prefix.len() as u64 * 4;
                            let mut words = prefix;
                            words.extend_from_slice(&k.words[..k.words.len() - 1]);
                            words.extend([
                                0x850f_8081,
                                0xbe90_046a,
                                0xbe92_047e,
                                0xbefe_0481,
                                0x7e00_0280,
                            ]);
                            for r in 0u8..106 {
                                words.push(0x7e02_0200 | u32::from(r));
                                let flat = Flat {
                                    segment: FlatSegment::Global,
                                    vdst: 0,
                                    vdata: 1,
                                    vaddr: 0,
                                    saddr: Some(Operand::Sgpr(0)),
                                    uses_vaddr: true,
                                    offset: i32::from(r) * 4,
                                    glc: false,
                                    dlc: false,
                                    slc: false,
                                    lds: false,
                                    kind: MemKind::Store,
                                    data_dwords: 1,
                                };
                                let store = Instruction {
                                    pc: 0,
                                    family: shader::ir::InstructionFamily::Flat,
                                    opcode: 0x1c,
                                    flags: 0,
                                    fields: Fields::Flat(flat),
                                    branch_target: None,
                                    words: Vec::new(),
                                };
                                words.extend(shader::encode::encode_instruction(
                                    &store,
                                    TargetIsa::Gfx1013,
                                )?);
                            }
                            words.push(kernel::END);
                            let interface = ShaderInterface {
                                guest_code_address: Some(base),
                                guest_pgm_rsrc2: Some(16 << 1),
                                link_cell: wide.then_some(shader::link_requests::LinkCell {
                                    table: links.address(),
                                    offset: 64,
                                }),
                                ..ShaderInterface::default()
                            };
                            let options = CompileOptions::new(target, ShaderStage::Compute, wave);
                            let linked_address = guest_base + 0x1_0000_1000;
                            let helper = &k.words[k.callee as usize / 4..k.words.len() - 1];
                            let regions = if linked {
                                vec![shader::CodeRegion {
                                    address: linked_address,
                                    words: helper,
                                }]
                            } else {
                                Vec::new()
                            };
                            let linkage = shader::Linkage {
                                regions: &regions,
                                second_half: None,
                            };
                            let artifact = Compiler::new(target)
                                .compile_linked(&words, options, &interface, &linkage)?;
                            let bytes: Vec<_> =
                                artifact.code.iter().flat_map(|w| w.to_le_bytes()).collect();
                            assert!(bytes.len() < 0x10000);
                            let at = cases * 0x10000;
                            code.write(at, &bytes)?;
                            output.fill(0xcd)?;
                            let address = code.address() + at as u64;
                            let mut user = [0u32; 16];
                            user[0] = output.address() as u32;
                            user[1] = (output.address() >> 32) as u32;
                            let offset = k.offset
                                + if linked {
                                    linked_address - (guest_base + u64::from(k.callee))
                                } else {
                                    0
                                };
                            user[12] = offset as u32;
                            user[13] = (offset >> 32) as u32;
                            user[14] = u32::from(zero_exec);
                            user[15] = u32::from(!direct);
                            let ir = Compiler::new(target)
                                .analyze_linked(&words, options, &interface, &linkage)?;
                            let labels = ir
                                .instructions
                                .iter()
                                .enumerate()
                                .map(|(i, x)| (x.pc, i))
                                .collect();
                            let mut expected = Wave::new();
                            expected.base = base;
                            expected.scalar[..16].copy_from_slice(&user);
                            expected.guest_pcs = ir
                                .instructions
                                .iter()
                                .map(|i| ir.layout.guest_address(i.pc))
                                .collect();
                            execute(
                                &mut expected,
                                &ir.instructions,
                                &labels,
                                &BTreeMap::new(),
                                TargetIsa::Gfx1013,
                                true,
                                ir.code_words as u32 * 4,
                            );
                            let wanted: Vec<_> = (0..106)
                                .map(|r| expected.stores[&(output.address() + r * 4)])
                                .collect();
                            dispatch(
                                &mut device,
                                [&code, &output, &links],
                                wave,
                                address,
                                &artifact,
                                &user,
                            )?;
                            let bytes = output.read()?;
                            let actual: Vec<_> = bytes[..106 * 4]
                                .chunks_exact(4)
                                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                                .collect();
                            assert_eq!(actual,wanted,"wave={wave} wide={wide} linked={linked} source={source} destination={destination} direct={direct} zero_exec={zero_exec}");
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    device.wait_idle()?;
    println!(
        "native computed cases={cases}, scalar comparisons={}",
        cases * 106
    );
    Ok(())
}

#[test]
#[ignore = "requires the native AMD WDDM device"]
fn hardware_special_sources_and_null_destinations_keep_the_full_miss_target(
) -> Result<(), Box<dyn std::error::Error>> {
    let mut device = Device::open()?;
    device.open_compute_queue()?;
    let target = agcdrv::gpu::target::host_target(device.identity());
    let mut code = device.allocate_executable(0x10000 * 256)?;
    let output = device.allocate_kind(4096, MemoryKind::Readback)?;
    let mut links = device.allocate_kind(4096, MemoryKind::Readback)?;
    let cell = shader::link_requests::LinkCell {
        table: links.address(),
        offset: 64,
    };
    let mut cases = 0;
    for wave in [32, 64] {
        for source in [
            Operand::VccZ,
            Operand::ExecZ,
            Operand::Scc,
            Operand::VccLo,
            Operand::ExecLo,
            Operand::InlineInt(-1),
            Operand::InlineInt(0),
            Operand::Null,
        ] {
            for destination in [102u8, 125] {
                for zero in [false, true] {
                    for scc in [false, true] {
                        let mask = if zero { 0 } else { 1 };
                        let vcc = if zero { 0 } else { 0x1234_5678u64 };
                        let mut words = vec![kernel::mov(105, 105)];
                        kernel::literal(&mut words, 106, vcc as u32);
                        kernel::literal(&mut words, 107, 0);
                        kernel::literal(&mut words, 126, mask);
                        kernel::literal(&mut words, 127, 0);
                        kernel::literal(&mut words, 10, u32::from(scc));
                        words.push(0xbf07_800a);
                        words.extend([
                            0xbe80_2100
                                | u32::from(destination) << 16
                                | u32::from(source.code(TargetIsa::Gfx1013).unwrap()),
                            kernel::END,
                        ]);
                        let interface = ShaderInterface {
                            guest_code_address: Some(kernel::BASE),
                            guest_pgm_rsrc2: Some(16 << 1),
                            link_cell: Some(cell),
                            ..ShaderInterface::default()
                        };
                        let artifact = Compiler::new(target).compile_with_interface(
                            &words,
                            CompileOptions::new(target, ShaderStage::Compute, wave),
                            &interface,
                        )?;
                        let bytes: Vec<_> =
                            artifact.code.iter().flat_map(|w| w.to_le_bytes()).collect();
                        let at = cases * 0x10000;
                        code.write(at, &bytes)?;
                        links.fill(0)?;
                        dispatch(
                            &mut device,
                            [&code, &output, &links],
                            wave,
                            code.address() + at as u64,
                            &artifact,
                            &[0; 16],
                        )?;
                        let data = links.read()?;
                        let word =
                            |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
                        let reported = u64::from(word(64)) | u64::from(word(68)) << 32;
                        let expected = match source {
                            Operand::VccZ | Operand::ExecZ => u64::from(zero),
                            Operand::Scc => u64::from(scc),
                            Operand::VccLo => vcc,
                            Operand::ExecLo => u64::from(mask),
                            Operand::InlineInt(-1) => u64::MAX,
                            _ => 0,
                        };
                        assert_eq!(reported,expected,"wave={wave} source={source:?} destination={destination} zero={zero} scc={scc}");
                        assert_eq!((word(0), word(72)), (1, shader::link_requests::REQUESTED));
                        cases += 1;
                    }
                }
            }
        }
    }
    device.wait_idle()?;
    println!("native special/miss cases={cases}");
    Ok(())
}
