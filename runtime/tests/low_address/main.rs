#![cfg(all(windows, feature = "wddm"))]

use agcdrv::backend::{va, wddm::{Buffer, Device, MemoryKind, ReadOnlyWindow}};
use agcdrv::gpu::{packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE}, regs};
use shader::{CompileOptions, Compiler, ShaderInterface, ShaderStage, TargetIsa};
use shader::ir::{opcodes, Fields, Flat, FlatSegment, Instruction, InstructionFamily as F, MemKind, Operand, VopExt};

fn bytes(words: &[u32]) -> Vec<u8> { words.iter().flat_map(|word| word.to_le_bytes()).collect() }

#[test]
fn address_alias_changes_the_shader_cache_key() {
    let compiler = Compiler::new(TargetIsa::Gfx115);
    let mut cache = shader::cache::ArtifactCache::new();
    for alias in [None, Some((2, 0x300)), Some((1, 0x300)), Some((2, 0x400))] {
        let interface = ShaderInterface { low_address_alias: alias, ..Default::default() };
        cache.get_or_compile_with_interface(&compiler, &[0xbf81_0000],
            CompileOptions::new(TargetIsa::Gfx115, ShaderStage::Compute, 32), &interface).unwrap();
    }
    assert_eq!(cache.stats().entries, 4);
}

#[test]
fn protected_shader_literals_remain_readable_when_other_buffers_are_written() {
    let words = [0xbe83_03ff, 0x1000_5004, 0xb002_0090, 0xbe80_1f00,
        0x8000_ff00, 0x140, 0x8201_0180, 0xe03c_1000, 0x8000_0000,
        0xbf8c_3f70, 0xe07c_1000, 0x8001_0000, 0xbf81_0000];
    let data = shader::InlineData { guest_address: 0x58_4100, host_address: 0x2_7000_0000,
        bytes: 0x400, read_only: false };
    let interface = ShaderInterface { guest_code_address: Some(data.guest_address),
        guest_pgm_rsrc2: Some(8 << 1), descriptor_lut: Some(0x200_0080_0000),
        inline_data: Some(data), ..Default::default() };
    let target = TargetIsa::Gfx115;
    let compiler = Compiler::new(target);
    let options = CompileOptions::new(target, ShaderStage::Compute, 64);
    let mut cache = shader::cache::ArtifactCache::new();
    let mutable = cache.get_or_compile_with_interface(&compiler, &words, options, &interface).unwrap().clone();
    let protected = cache.get_or_compile_with_interface(&compiler, &words, options,
        &ShaderInterface { inline_data: Some(shader::InlineData { read_only: true, ..data }), ..interface }).unwrap();
    let alias = (data.host_address + 0x150) as u32;
    assert!(!mutable.code.contains(&alias), "unproven GPU-writable memory must retain read-after-write semantics");
    assert!(protected.code.contains(&alias), "the protected PC-relative table must use its complete copy");
    let ir = shader::decode::host::HostDecoder::new(target).unwrap()
        .decode(&protected.code[..protected.program_words], ShaderStage::Compute).unwrap();
    assert_eq!(ir.instructions.iter().filter(|i| matches!(i.fields, Fields::Mubuf(b) if b.kind == MemKind::Store)).count(), 1);
    assert_eq!(cache.stats().entries, 2, "the protection proof is part of the executable cache key");
}

#[test]
fn raw_pointer_writes_cannot_read_a_stale_unproven_literal_copy() {
    let prefix = [0xbe83_03ff, 0x1000_5004, 0xb002_0090, 0xbe80_1f00,
        0x8000_ff00, 0x140, 0x8201_0180, 0xe03c_1000, 0x8000_0000, 0xbf8c_3f70];
    let data = shader::InlineData { guest_address: 0x58_4100, host_address: 0x2_7000_0000,
        bytes: 0x400, read_only: false };
    let compiler = Compiler::new(TargetIsa::Gfx115);
    for (segment, kind, opcode) in [(FlatSegment::Global, MemKind::Store, 0x1c),
        (FlatSegment::Global, MemKind::Atomic, 0x32), (FlatSegment::Flat, MemKind::Store, 0x1c)] {
        let operation = Instruction { pc: 0, family: F::Flat, opcode,
            flags: shader::ir::memops::flat(opcode).unwrap().flags, branch_target: None, words: Vec::new(),
            fields: Fields::Flat(Flat { segment, kind, vaddr: 3, vdata: 0, vdst: 0,
                saddr: None, uses_vaddr: true, offset: 0, glc: true, dlc: false,
                slc: false, lds: false, data_dwords: 1 }) };
        let mut words = prefix.to_vec();
        words.extend(shader::encode::encode_instruction(&operation, TargetIsa::Gfx1013).unwrap());
        words.push(0xbf81_0000);
        for read_only in [false, true] {
            let interface = ShaderInterface { guest_code_address: Some(data.guest_address),
                guest_pgm_rsrc2: Some(8 << 1), descriptor_lut: Some(0x200_0080_0000),
                inline_data: Some(shader::InlineData { read_only, ..data }), ..Default::default() };
            let artifact = compiler.compile_with_interface(&words,
                CompileOptions::new(TargetIsa::Gfx115, ShaderStage::Compute, 64), &interface).unwrap();
            assert_eq!(artifact.code.contains(&((data.host_address + 0x150) as u32)), read_only,
                "{segment:?} {kind:?}: an unknown writable pointer can alias the original blob");
        }
    }
}

fn kernel(offset: i32) -> Vec<u32> {
    let mut words = Vec::new();
    let mut emit = |family, opcode, fields| {
        let flags = opcodes::lookup(family, opcode).map_or(0, |info| info.flags);
        let instruction = Instruction { pc: 0, family, opcode, flags, fields, branch_target: None, words: Vec::new() };
        words.extend(shader::encode::encode_instruction(&instruction, TargetIsa::Gfx1013).unwrap());
    };
    let v = |n| Operand::Vgpr(n);
    let s = |n| Operand::Sgpr(n);
    let k = |n| Operand::InlineInt(n);
    let v2 = |dst, a, b| Fields::Vop2 { vdst: v(dst), src0: a, vsrc1: v(b), constant: None, ext: VopExt::None };
    let mem = |dst, data, addr, base, off, kind, count| Fields::Flat(Flat {
        segment: FlatSegment::Global, vdst: dst, vdata: data, vaddr: addr, saddr: base,
        uses_vaddr: true, offset: off, glc: false, dlc: false, slc: false, lds: false,
        kind, data_dwords: count,
    });
    // Per lane: fetch its guest pointer from the high table, then read through that pointer.
    emit(F::Vop2, 0x1a, v2(1, k(3), 0));
    emit(F::Flat, 0x0d, mem(3, 0, 1, Some(s(0)), 0, MemKind::Load, 2));
    emit(F::Sopp, 0x0c, Fields::Sopp { simm16: 0x3f70 });
    emit(F::Vop2, 0x1b, v2(2, k(1), 0));
    emit(F::Vopc, 0xc2, Fields::Vopc { sdst: Operand::VccLo, src0: k(0), vsrc1: v(2), ext: VopExt::None });
    emit(F::Sopc, 0x06, Fields::Sopc { src0: s(6), src1: s(6) });
    emit(F::Flat, 0x0c, mem(5, 0, 3, None, offset, MemKind::Load, 1));
    emit(F::Sopp, 0x0c, Fields::Sopp { simm16: 0x3f70 });
    // Record the original pointer, loaded value, VCC, SCC and lane identity.
    emit(F::Vop1, 0x01, Fields::Vop1 { vdst: v(6), src0: k(1), ext: VopExt::None });
    emit(F::Vop2, 0x01, v2(6, k(0), 6));
    emit(F::Sop2, 0x0a, Fields::Sop2 { sdst: s(7), src0: k(17), src1: k(34) });
    emit(F::Vop1, 0x01, Fields::Vop1 { vdst: v(7), src0: s(7), ext: VopExt::None });
    emit(F::Vop1, 0x01, Fields::Vop1 { vdst: v(8), src0: v(0), ext: VopExt::None });
    emit(F::Vop2, 0x1a, v2(1, k(1), 0));
    emit(F::Vop2, 0x25, v2(1, v(0), 1));
    emit(F::Vop2, 0x1a, v2(1, k(3), 1));
    emit(F::Flat, 0x1e, mem(0, 3, 1, Some(s(4)), 0, MemKind::Store, 4));
    emit(F::Flat, 0x1d, mem(0, 7, 1, Some(s(4)), 16, MemKind::Store, 2));
    emit(F::Sopp, 0x01, Fields::Sopp { simm16: 0 });
    words
}

fn dispatch(device: &mut Device, code: &Buffer, output: &Buffer, input: &Buffer,
    artifact: &shader::ShaderArtifact, wave: u8, sources: &[&Buffer]) -> agcdrv::Result<()> {
    let mut stream = PacketStream::new_compute();
    stream.acquire_mem_global(gcr::GLK_INV | gcr::GLV_INV | gcr::GL1_INV | gcr::GL2_INV)?;
    stream.set(regs::COMPUTE_PGM_LO, (code.address() >> 8) as u32)?;
    stream.set(regs::COMPUTE_PGM_HI, (code.address() >> 40) as u32)?;
    stream.set(regs::COMPUTE_PGM_RSRC1, artifact.pgm_rsrc1)?;
    stream.set(regs::COMPUTE_PGM_RSRC2, artifact.pgm_rsrc2)?;
    stream.set(regs::COMPUTE_PGM_RSRC3, 0)?;
    stream.set(regs::COMPUTE_TMPRING_SIZE, 0)?;
    stream.set(regs::COMPUTE_RESOURCE_LIMITS, 0)?;
    stream.set_run(regs::COMPUTE_START, &[0, 0, 0])?;
    stream.set_run(regs::COMPUTE_NUM_THREAD, &[u32::from(wave), 1, 1])?;
    stream.set_run(regs::COMPUTE_USER_DATA, &[input.address() as u32, (input.address() >> 32) as u32,
        0, 0, output.address() as u32, (output.address() >> 32) as u32, 0, 0])?;
    stream.raw_packet(agcdrv::amd::defs::pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE,
        &[1, 1, 1, 1 | if wave == 32 { 1 << 15 } else { 0 }])?;
    stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    let mut targets = vec![code, input, output];
    targets.extend_from_slice(sources);
    let serial = device.submit_host(stream.words(), &targets)?;
    device.wait(serial)
}

#[test]
#[ignore = "requires a real AMD WDDM GPU"]
fn mixed_low_high_addresses_preserve_pointers_vcc_scc_and_exec() -> Result<(), Box<dyn std::error::Error>> {
    let mut device = Device::open()?;
    let alias = ReadOnlyWindow::open(&mut device)?;
    let target = agcdrv::gpu::target::host_target(device.identity());
    let mut first = device.allocate_kind(131072, MemoryKind::Data)?;
    let mut second = device.allocate_kind(65536, MemoryKind::Data)?;
    let mut high = device.allocate_kind(65536, MemoryKind::Data)?;
    let values = |seed: u32| bytes(&(0..64u32).map(|lane| seed + lane).collect::<Vec<_>>());
    first.write(0xfff8, &values(0x12340000))?;
    second.write(0, &values(0x56780000))?;
    high.write(0, &values(0x9abc0000))?;
    alias.map(&mut device, 0xffff0000, 131072, Some(&first))?;
    alias.map(&mut device, 0x1_00100000, 65536, Some(&second))?;
    device.settle_paging()?;
    let mut code = device.allocate_executable(65536)?;
    let mut input = device.allocate_kind(65536, MemoryKind::Data)?;
    let mut output = device.allocate_kind(65536, MemoryKind::Readback)?;
    for wave in [32, 64] {
        for offset in [0, 12, -12] {
            let mut pointers = Vec::new();
            let mut expected = Vec::new();
            for lane in 0..u32::from(wave) {
                let (base, seed) = match lane % 3 { 0 => (0xfffffff8, 0x12340000),
                    1 => (0x1_00100000, 0x56780000), _ => (high.address(), 0x9abc0000) };
                let pointer = base + u64::from(lane) * 4;
                let pointer = pointer.wrapping_add_signed(-i64::from(offset));
                pointers.extend([pointer as u32, (pointer >> 32) as u32]);
                expected.extend([pointer as u32, (pointer >> 32) as u32, seed + lane,
                    u32::from(lane % 2 == 0), 17, lane]);
            }
            input.write(0, &bytes(&pointers))?;
            output.fill(0xcd)?;
            let interface = ShaderInterface { guest_pgm_rsrc2: Some(8 << 1),
                low_address_alias: Some(((va::GUEST_WINDOW_BASE >> 32) as u32, (va::LOW_GUEST_OFFSET >> 32) as u32)),
                ..Default::default() };
            let artifact = Compiler::new(target).compile_with_interface(&kernel(offset),
                CompileOptions::new(target, ShaderStage::Compute, wave), &interface)?;
            code.write(0, &artifact.code_bytes())?;
            dispatch(&mut device, &code, &output, &input, &artifact, wave, &[&first, &second, &high])?;
            let actual: Vec<_> = output.read()?[..expected.len() * 4].chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
            assert_eq!(actual, expected, "wave{wave}, offset {offset}");
        }
    }
    Ok(())
}
