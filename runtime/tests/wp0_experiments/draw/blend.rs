use super::*;

const ENABLE: u32 = 1 << 30;
const MODES: [(&str, u32); 8] = [
    ("disabled", 0),
    ("alpha", ENABLE | 4 | (5 << 8)),
    ("add", ENABLE | 1 | (1 << 8)),
    ("subtract", ENABLE | 1 | (1 << 8) | (1 << 5)),
    ("reverse-subtract", ENABLE | 1 | (1 << 8) | (4 << 5)),
    ("min", ENABLE | 1 | (1 << 8) | (2 << 5)),
    ("max", ENABLE | 1 | (1 << 8) | (3 << 5)),
    (
        "separate-alpha",
        ENABLE | (1 << 29) | 4 | (5 << 8) | (1 << 16) | (1 << 24),
    ),
];

fn pixel_program(fp16: bool) -> Vec<u32> {
    if fp16 {
        vec![
            0x7e00_02ff,
            0x3000_3a00,
            0x7e02_02ff,
            0x3800_3800,
            0xf800_0003,
            0x0000_0100,
            0xf800_0813,
            0x0000_0100,
            0xbfb0_0000,
        ]
    } else {
        vec![
            0x7e00_02ff,
            0x3f40_0000,
            0x7e02_02ff,
            0x3e00_0000,
            0x7e04_02ff,
            0x3f00_0000,
            0x7e06_02ff,
            0x3f00_0000,
            0xf800_000f,
            0x0302_0100,
            0xf800_081f,
            0x0302_0100,
            0xbfb0_0000,
        ]
    }
}

#[test]
fn native_pixel_exports_use_the_gfx11_packed_pair_layout() {
    use shader::{decode::host::HostDecoder, ir::Fields, ShaderStage, TargetIsa};
    for fp16 in [false, true] {
        let program = HostDecoder::new(TargetIsa::Gfx115)
            .unwrap()
            .decode(&pixel_program(fp16), ShaderStage::Fragment)
            .unwrap();
        let exports: Vec<_> = program
            .instructions
            .iter()
            .filter_map(|instruction| match instruction.fields {
                Fields::Exp(export) => Some(export),
                _ => None,
            })
            .collect();
        assert_eq!(exports.len(), 2);
        for export in exports {
            assert!(!export.compr);
            assert_eq!(export.en, if fp16 { 3 } else { 15 });
            assert_eq!(export.vsrc, if fp16 { [0, 1, 0, 0] } else { [0, 1, 2, 3] });
        }
    }
}

fn target_rgba(ib: &mut Ib, slot: u32, address: u64, fp16: bool) -> Outcome<()> {
    let offset = slot * 0x3c;
    let size = if fp16 { 256 } else { 128 };
    ib.set(
        reg(g::CB_COLOR0_BASE::OFFSET + offset),
        &[(address >> 8) as u32],
    )?;
    ib.set(
        reg(g::CB_COLOR0_VIEW::OFFSET + offset),
        &[
            0,
            g::CB_COLOR0_INFO::FORMAT.put(if fp16 { 10 } else { 14 })
                | g::CB_COLOR0_INFO::NUMBER_TYPE.put(if fp16 { 0 } else { 7 })
                | g::CB_COLOR0_INFO::BLEND_CLAMP.put(u32::from(fp16)),
            0,
            0,
        ],
    )?;
    ib.set(reg(g::CB_COLOR0_DCC_BASE::OFFSET + offset), &[0])?;
    ib.set(
        reg(g::CB_COLOR0_BASE_EXT::OFFSET + slot * 4),
        &[(address >> 40) as u32],
    )?;
    ib.set(
        reg(g::CB_COLOR0_ATTRIB2::OFFSET + slot * 4),
        &[g::CB_COLOR0_ATTRIB2::MIP0_HEIGHT.put(size - 1)
            | g::CB_COLOR0_ATTRIB2::MIP0_WIDTH.put(size - 1)],
    )?;
    ib.set(
        reg(g::CB_COLOR0_ATTRIB3::OFFSET + slot * 4),
        &[
            g::CB_COLOR0_ATTRIB3::COLOR_SW_MODE.put(27)
                | g::CB_COLOR0_ATTRIB3::RESOURCE_TYPE.put(1),
        ],
    )?;
    Ok(())
}

fn draw_matrix(
    bench: &mut Bench,
    code: &Buffer,
    fp16: bool,
    companion: Option<u32>,
) -> Outcome<[Vec<u8>; 2]> {
    let size = if fp16 { 256 } else { 128 };
    bench.res.color.buffer.fill(64)?;
    bench.res.depth.buffer.fill(64)?;
    if !fp16 {
        let clear: Vec<u8> = (0..SURFACE / 4)
            .flat_map(|_| 0.25f32.to_le_bytes())
            .collect();
        bench.res.color.buffer.write(bench.res.color.at, &clear)?;
        bench.res.depth.buffer.write(bench.res.depth.at, &clear)?;
    }
    bench.res.records.fill(0)?;
    let mut ib = begin(bench.res.ring)?;
    ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
    pipeline(&mut ib, bench.res.programs.vs_quad, code.address(), true)?;
    targets(&mut ib, None, None)?;
    target_rgba(&mut ib, 0, bench.res.color.address(), fp16)?;
    target_rgba(&mut ib, 1, bench.res.depth.address(), fp16)?;
    ib.set(reg(g::DB_ALPHA_TO_MASK::OFFSET), &[0])?;
    ib.set(
        reg(g::DB_SHADER_CONTROL::OFFSET),
        &[g::DB_SHADER_CONTROL::Z_ORDER.put(1)
            | g::DB_SHADER_CONTROL::ALPHA_TO_MASK_DISABLE.put(1)],
    )?;
    ib.set(
        reg(g::SPI_SHADER_COL_FORMAT::OFFSET),
        &[if fp16 { 0x44 } else { 0x99 }],
    )?;
    ib.set(
        reg(g::SX_PS_DOWNCONVERT::OFFSET),
        &[if fp16 { 0x55 } else { 0 }, if fp16 { 0x66 } else { 0 }, 0],
    )?;
    ib.set(
        reg(g::SX_MRT0_BLEND_OPT::OFFSET),
        &[companion.unwrap_or(0); 8],
    )?;
    set_indexed(&mut ib, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, 4)?;
    ib.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[1])?;
    for (index, &(_, first)) in MODES.iter().enumerate() {
        let second = MODES[(index + 3) % MODES.len()].1;
        ib.set(reg(g::CB_BLEND0_CONTROL::OFFSET), &[first, second])?;
        if companion.is_none() {
            ib.set(
                reg(g::SX_MRT0_BLEND_OPT::OFFSET),
                &[
                    agcdrv::gpu::agc::fields::sx_mrt_blend_opt(first),
                    agcdrv::gpu::agc::fields::sx_mrt_blend_opt(second),
                ],
            )?;
        }
        let mask = match index % 3 {
            0 => 0xff,
            1 => 0x0f,
            _ => 0xf0,
        };
        ib.set(reg(g::CB_TARGET_MASK::OFFSET), &[mask, 0xff])?;
        let opt_control =
            if mask & 0xf == 0 { 3 } else { 0 } | if mask & 0xf0 == 0 { 0x30 } else { 0 };
        ib.set(reg(g::SX_BLEND_OPT_CONTROL::OFFSET), &[opt_control])?;
        ib.pfp_sync_me()?;
        for (field, register) in [
            g::CB_BLEND0_CONTROL::OFFSET,
            g::CB_BLEND1_CONTROL::OFFSET,
            g::SX_MRT0_BLEND_OPT::OFFSET,
            g::SX_MRT1_BLEND_OPT::OFFSET,
        ]
        .into_iter()
        .enumerate()
        {
            ib.copy_register(
                reg(register),
                bench.res.records.address() + (index * 16 + field * 4) as u64,
            )?;
        }
        let x = index as u32 * (size / MODES.len() as u32);
        ib.set(
            reg(g::PA_SC_VPORT_SCISSOR_0_TL::OFFSET),
            &[0x8000_0000 | x, (x + size / 8) | (size << 16)],
        )?;
        ib.stream.raw_packet(
            pkt3::DRAW_INDEX_AUTO,
            0,
            &[6, g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2)],
        )?;
    }
    finish_draw(&mut ib)?;
    let mut buffers = bench.res.targets().to_vec();
    buffers.push(code);
    if !bench.gpu.run(QueueKind::Graphics, &ib.finish(), &buffers)? {
        return Err("blend matrix did not retire".into());
    }
    let registers = Words::of(&bench.res.records)?;
    for index in 0..MODES.len() {
        let captured: [u32; 4] =
            std::array::from_fn(|field| registers.u32((index * 16 + field * 4) as u64));
        println!("registers fp16={fp16} companion={companion:08x?} stripe={index} CB0/CB1/SX0/SX1={captured:08x?}");
        assert_eq!(captured[0], MODES[index].1);
        assert_eq!(captured[1], MODES[(index + 3) % MODES.len()].1);
    }
    Ok([
        bench.res.color.buffer.read()?[bench.res.color.at..bench.res.color.at + SURFACE].to_vec(),
        bench.res.depth.buffer.read()?[bench.res.depth.at..bench.res.depth.at + SURFACE].to_vec(),
    ])
}

fn expected(index: usize, slot: usize, fp16: bool) -> [f64; 4] {
    let destination = if fp16 { 64.0 / 255.0 } else { 0.25 };
    let mask = match index % 3 {
        0 => 3,
        1 => 1,
        _ => 2,
    };
    if mask & (1 << slot) == 0 {
        return [destination; 4];
    }
    let mode = if slot == 0 {
        index
    } else {
        (index + 3) % MODES.len()
    };
    let source = [0.75f64, 0.125, 0.5, 0.5];
    std::array::from_fn(|channel| {
        let source = source[channel];
        let value = match mode {
            0 => source,
            1 => source * 0.5 + destination * 0.5,
            2 => source + destination,
            3 => source - destination,
            4 => destination - source,
            5 => source.min(destination),
            6 => source.max(destination),
            7 if channel == 3 => source + destination,
            7 => source * 0.5 + destination * 0.5,
            _ => unreachable!(),
        };
        if fp16 {
            value.clamp(0.0, 1.0)
        } else {
            value
        }
    })
}

fn inspect_pixels(
    label: &str,
    images: &[Vec<u8>; 2],
    reference: &[Vec<u8>; 2],
    fp16: bool,
) -> Outcome<(usize, usize)> {
    use agcdrv::amd::surface::tiling::{SurfaceDesc, SurfaceLayout};
    let size = if fp16 { 256 } else { 128 };
    let layout = SurfaceLayout::host(&SurfaceDesc {
        swizzle_mode: 27,
        width: size,
        height: size,
        depth: 1,
        layers: 1,
        mip_levels: 1,
        bytes_per_element: if fp16 { 4 } else { 16 },
        fragments: 0,
        pitch_elements: 0,
        volume: false,
        pipe_bank_xor: 0,
    })?;
    let (mut different_total, mut math_total) = (0, 0);
    for slot in 0..2 {
        for (index, &(name, _)) in MODES.iter().enumerate() {
            let wanted = expected(index, slot, fp16);
            let (mut different, mut math) = (0, 0);
            let mut first = None;
            for y in 0..size {
                for x in index as u32 * (size / 8)..(index as u32 + 1) * (size / 8) {
                    let at = layout.element_offset(x, y, 0, 0)? as usize;
                    let read = |image: &[u8]| -> [f64; 4] {
                        std::array::from_fn(|channel| {
                            if fp16 {
                                f64::from(image[at + channel]) / 255.0
                            } else {
                                f64::from(f32::from_le_bytes(
                                    image[at + channel * 4..at + channel * 4 + 4]
                                        .try_into()
                                        .unwrap(),
                                ))
                            }
                        })
                    };
                    let actual = read(&images[slot]);
                    let exact = read(&reference[slot]);
                    if actual != exact {
                        different += 1;
                        first.get_or_insert((x, y, actual, exact, wanted));
                    }
                    let tolerance = if fp16 { 1.0 / 255.0 + 1e-6 } else { 1e-6 };
                    if actual
                        .iter()
                        .zip(wanted)
                        .any(|(&a, e)| !a.is_finite() || (a - e).abs() > tolerance)
                    {
                        math += 1;
                        first.get_or_insert((x, y, actual, exact, wanted));
                    }
                }
            }
            println!("{label} fp16={fp16} MRT{slot} stripe={name} expected={wanted:?} different_pixels={different} math_failures={math} first={first:?}");
            different_total += different;
            math_total += math;
        }
    }
    Ok((different_total, math_total))
}

#[test]
#[ignore = "requires Mix AMD WDDM; compares native neutral SX against PAL/RADV companions"]
fn neutral_sx_matches_equations_while_blend_modes_and_mrt_masks_change() -> Outcome<()> {
    let mut bench = Bench::new()?;
    let mut code = bench.gpu.device.allocate_executable(65536)?;
    let mut failures = Vec::new();
    for fp16 in [false, true] {
        code.write(
            0,
            &pixel_program(fp16)
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
        let reference = draw_matrix(&mut bench, &code, fp16, None)?;
        let zero = draw_matrix(&mut bench, &code, fp16, Some(0))?;
        let neutral = draw_matrix(
            &mut bench,
            &code,
            fp16,
            Some(agcdrv::gpu::agc::fields::SX_BLEND_NO_OPT),
        )?;
        let (_, reference_math) = inspect_pixels("exact", &reference, &reference, fp16)?;
        let (zero_different, _) = inspect_pixels("zero-control", &zero, &reference, fp16)?;
        let (different, math) = inspect_pixels("no-opt", &neutral, &reference, fp16)?;
        if let Some(directory) = std::env::var_os("APS5_AGC_BLEND_DUMP") {
            let directory = std::path::PathBuf::from(directory);
            std::fs::create_dir_all(&directory)?;
            for (label, images) in [("exact", &reference), ("zero", &zero), ("no-opt", &neutral)] {
                for (slot, image) in images.iter().enumerate() {
                    std::fs::write(
                        directory.join(format!("fp16-{fp16}-mrt{slot}-{label}.bin")),
                        image,
                    )?;
                }
            }
        }
        if reference_math != 0 || different != 0 || math != 0 {
            failures.push((fp16, reference_math, different, math, zero_different));
        }
        println!("SX matrix: fp16={fp16}, two MRTs, {} equations, changing target masks in one physical submission, no_opt_differences={different}, math_failures={math}", MODES.len());
    }
    assert!(failures.is_empty(), "(fp16, exact_math_failures, no_opt_different_pixels, no_opt_math_failures, zero_different_pixels)={failures:?}");
    Ok(())
}
