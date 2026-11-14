use super::*;
use agcdrv::backend::wddm::{Buffer, Device, MemoryKind};
use agcdrv::gpu::{
    packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE},
    regs as host,
};
use shader::image_reports::{fold, hash, known_offset, report_offset, CHECK, REPORT_CHECK_OFFSET, TABLE_BYTES};
use shader::lowering::{REPORT_READY, REPORT_STATE_OFFSET};

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn words(buffer: &Buffer, offset: u32, count: usize) -> agcdrv::Result<Vec<u32>> {
    let offset = offset as usize;
    Ok(buffer.read()?[offset..offset + count * 4].chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect())
}

/// One wave of the program at `code`, with `user` as its user data.
fn dispatch(device: &mut Device, code: &Buffer, artifact: &ShaderArtifact, wave: u8, user: &[u32], targets: &[&Buffer]) -> agcdrv::Result<()> {
    let mut stream = PacketStream::new_compute();
    stream.acquire_mem_global(gcr::GLK_INV | gcr::GLV_INV | gcr::GL1_INV | gcr::GL2_INV)?;
    stream.set(host::COMPUTE_PGM_LO, (code.address() >> 8) as u32)?;
    stream.set(host::COMPUTE_PGM_HI, (code.address() >> 40) as u32)?;
    stream.set(host::COMPUTE_PGM_RSRC1, artifact.pgm_rsrc1)?;
    stream.set(host::COMPUTE_PGM_RSRC2, artifact.pgm_rsrc2)?;
    stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
    stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
    stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
    stream.set_run(host::COMPUTE_START, &[0, 0, 0])?;
    stream.set_run(host::COMPUTE_NUM_THREAD, &[u32::from(wave), 1, 1])?;
    stream.set_run(host::COMPUTE_USER_DATA, user)?;
    stream.raw_packet(agcdrv::amd::defs::pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[1, 1, 1, 1 | if wave == 32 { 1 << 15 } else { 0 }])?;
    stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    let mut all = vec![code];
    all.extend_from_slice(targets);
    let serial = device.submit_host(stream.words(), &all)?;
    device.wait(serial)
}

#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU"]
fn a_found_image_is_reported_until_the_runtime_knows_it() -> Result<(), Box<dyn std::error::Error>> {
    // The same dynamic T# load into s[84:91] forces descriptor SGPR spilling. In wave32
    // this exercises reporting after the conversion, with its temporary SGPRs reused.
    const SPILLED: [u32; 9] = [0xf40c_1500, 0x0400_0000, 0xbf8c_c07f, 0x7e02_0280, 0x7e04_0280, 0xf000_0108, 0x0015_0301, 0xbf8c_3f70, 0xbf81_0000];
    let mut device = Device::open()?;
    let target = agcdrv::gpu::target::host_target(device.identity());
    let mut code = device.allocate_executable(65536)?;
    let mut lut = device.allocate_kind(65536, MemoryKind::Data)?;
    lut.write(0, &shader::descriptors::lut())?;
    let mut table = device.allocate_kind(TABLE_BYTES as usize, MemoryKind::Readback)?;
    let mut found = device.allocate_kind(65536, MemoryKind::Data)?;
    let mut texels = device.allocate_kind(65536, MemoryKind::Data)?;
    texels.fill(0)?;
    // Two linear images of 32-bit elements over the same memory, four wide, four and two high:
    // they differ in one dword that is not their address.
    let tsharp = |height: u32| {
        let address = texels.address();
        [(address >> 8) as u32, (address >> 40) as u32 | (22 << 20) | (3 << 30), (height - 1) << 14, 0xfac | (9 << 28), 0, 0, 0, 0]
    };
    let (first, second) = (tsharp(4), tsharp(2));
    found.write(0, &bytes(&first))?;
    found.write(64, &bytes(&second))?;
    let slot = report_offset(hash(&first));
    for (program, wave) in [&FOUND, &SPILLED].into_iter().flat_map(|program| [32, 64].into_iter().map(move |wave| (program, wave))) {
        let artifact = compile(program, target, wave, lut.address(), Some(table.address()));
        assert_eq!(artifact.missed_image_reports, 0);
        code.write(0, &artifact.code_bytes())?;
        let run = |device: &mut Device, table: &Buffer, offset: u32| {
            let user = [found.address() as u32, (found.address() >> 32) as u32, offset];
            dispatch(device, &code, &artifact, wave, &user, &[&lut, table, &found, &texels])
        };
        // Unknown to the runtime: its slot gets the T#, the check word and its published state.
        table.fill(0)?;
        run(&mut device, &table, 0)?;
        assert_eq!(words(&table, slot, 8)?, first, "wave{wave}");
        assert_eq!(words(&table, slot + REPORT_CHECK_OFFSET, 1)?, [fold(&first) ^ CHECK], "wave{wave}");
        assert_eq!(words(&table, slot + REPORT_STATE_OFFSET, 1)?, [REPORT_READY], "wave{wave}");
        // The wave also raises the flag that tells the runtime there is a report to read.
        assert_eq!(words(&table, shader::image_reports::READ_PENDING_OFFSET, 1)?, [1], "wave{wave}");
        let occupied = bytes(&first).into_iter().chain((fold(&first) ^ CHECK).to_le_bytes()).chain(REPORT_READY.to_le_bytes()).chain([1]);
        assert_eq!(table.read()?.iter().filter(|&&byte| byte != 0).count(), occupied.filter(|&byte| byte != 0).count(), "wave{wave}");
        // Another view of the same memory takes a slot of its own (its hash picks it): the first
        // report stays as the runtime is entitled to read it, and the second is published too.
        let second_slot = report_offset(hash(&second));
        assert_ne!(second_slot, slot, "the two views must not share a slot in this test");
        run(&mut device, &table, 64)?;
        assert_eq!(words(&table, slot, 8)?, first, "wave{wave}");
        assert_eq!(words(&table, second_slot, 8)?, second, "wave{wave}");
        assert_eq!(words(&table, second_slot + REPORT_STATE_OFFSET, 1)?, [REPORT_READY], "wave{wave}");
        // Known: the program stores nothing.
        table.fill(0)?;
        // In the second place of its bucket: a program looks at both.
        table.write(known_offset(hash(&first)) as usize + 4, &hash(&first).to_le_bytes())?;
        run(&mut device, &table, 0)?;
        assert_eq!(words(&table, slot, 10)?, [0; 10], "wave{wave}");
        // Another image at the known one's address is not the known one: reported in its slot.
        run(&mut device, &table, 64)?;
        assert_eq!(words(&table, second_slot, 8)?, second, "wave{wave}");
        assert_eq!(words(&table, second_slot + REPORT_CHECK_OFFSET, 1)?, [fold(&second) ^ CHECK], "wave{wave}");
        assert_eq!(words(&table, second_slot + REPORT_STATE_OFFSET, 1)?, [REPORT_READY], "wave{wave}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU"]
fn executed_image_writes_report_even_when_the_texture_is_known() -> Result<(), Box<dyn std::error::Error>> {
    use shader::image_reports::{write_report_offset, WRITE_PENDING_OFFSET};
    let mut device = Device::open()?;
    let target = agcdrv::gpu::target::host_target(device.identity());
    let mut code = device.allocate_executable(65536)?;
    let mut lut = device.allocate_kind(65536, MemoryKind::Data)?;
    lut.write(0, &shader::descriptors::lut())?;
    let mut table = device.allocate_kind(TABLE_BYTES as usize, MemoryKind::Readback)?;
    let mut found = device.allocate_kind(65536, MemoryKind::Data)?;
    let mut texels = device.allocate_kind(65536, MemoryKind::Data)?;
    let address = texels.address();
    let tsharp = [(address >> 8) as u32, (address >> 40) as u32 | (22 << 20) | (3 << 30), 3 << 14, 0xfac | (9 << 28), 0, 0, 0, 0];
    found.write(0, &bytes(&tsharp))?;
    let slot = write_report_offset(hash(&tsharp));
    for wave in [32, 64] {
        for spilled in [false, true] {
            let (load, descriptor) = if spilled { (0xf40c_1500, 0x0015_0301) } else { (0xf40c_0100, 0x0001_0301) };
            for mode in 0..3 {
                let mut program = vec![load, 0x0400_0000, 0xbf8c_c07f, 0x7e02_0280, 0x7e04_0280];
                if mode == 1 {
                    // Load first so both writers reuse an already converted and known T#.
                    program.extend([0xf000_0108, descriptor, 0xbf8c_3f70, 0x7e06_02ff, 0x3f80_0000,
                        0xf020_0108, descriptor, 0xf03c_0108, descriptor]);
                } else if mode == 2 {
                    // A vector store with EXEC=0 is not a GPU producer.
                    program.extend([0xbefe_0480, 0xf020_0108, descriptor]);
                } else {
                    program.extend([0xf000_0108, descriptor]);
                }
                program.push(0xbf81_0000);
                let artifact = compile(&program, target, wave, lut.address(), Some(table.address()));
                table.fill(0)?;
                texels.fill(0)?;
                table.write(known_offset(hash(&tsharp)) as usize, &hash(&tsharp).to_le_bytes())?;
                code.write(0, &artifact.code_bytes())?;
                let user = [found.address() as u32, (found.address() >> 32) as u32, 0];
                dispatch(&mut device, &code, &artifact, wave, &user, &[&lut, &table, &found, &texels])?;
                if mode == 1 {
                    assert_eq!(words(&table, slot, 8)?, tsharp, "wave{wave} spilled={spilled}");
                    assert_eq!(words(&table, slot + REPORT_STATE_OFFSET, 1)?, [REPORT_READY]);
                    assert_eq!(words(&table, slot + REPORT_CHECK_OFFSET, 1)?, [fold(&tsharp) ^ CHECK]);
                    assert_eq!(words(&texels, 0, 1)?, [0x3f80_0000]);
                    assert_eq!(words(&table, WRITE_PENDING_OFFSET, 1)?, [1]);
                } else {
                    assert_eq!(words(&table, slot, 10)?, [0; 10], "read-only/empty EXEC: wave{wave} spilled={spilled} mode={mode}");
                    assert_eq!(words(&texels, 0, 1)?, [0]);
                    assert_eq!(words(&table, WRITE_PENDING_OFFSET, 1)?, [0]);
                }
                assert_eq!(words(&table, report_offset(hash(&tsharp)), 10)?, [0; 10], "known reads remain silent");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU"]
fn a_known_image_is_read_through_the_host_form_the_table_holds() -> Result<(), Box<dyn std::error::Error>> {
    use shader::descriptors::HostDescriptors;
    use shader::image_reports::{converted_offset, CONVERTED_ENTRY_BYTES, CONVERTED_GUEST_OFFSET, CONVERTED_OFFSET};
    let mut device = Device::open()?;
    let target = agcdrv::gpu::target::host_target(device.identity());
    let host = HostDescriptors::for_target(target).expect("a host that converts descriptors");
    let mut code = device.allocate_executable(65536)?;
    let mut lut = device.allocate_kind(65536, MemoryKind::Data)?;
    lut.write(0, &shader::descriptors::lut())?;
    let mut table = device.allocate_kind(TABLE_BYTES as usize, MemoryKind::Readback)?;
    let mut found = device.allocate_kind(65536, MemoryKind::Data)?;
    // The image the program reads, another one, and the one it stores what it read into.
    let mut read = device.allocate_kind(65536, MemoryKind::Data)?;
    let mut other = device.allocate_kind(65536, MemoryKind::Data)?;
    let mut written = device.allocate_kind(65536, MemoryKind::Data)?;
    read.fill(0)?;
    other.fill(0)?;
    read.write(0, &0x1234_5678u32.to_le_bytes())?;
    other.write(0, &0x0bad_cafeu32.to_le_bytes())?;
    // Linear images of 32-bit elements, four wide and four high.
    let tsharp = |buffer: &Buffer| {
        let address = buffer.address();
        [(address >> 8) as u32, (address >> 40) as u32 | (22 << 20) | (3 << 30), 3 << 14, 0xfac | (9 << 28), 0, 0, 0, 0]
    };
    let (source, elsewhere, destination) = (tsharp(&read), tsharp(&other), tsharp(&written));
    found.write(0, &bytes(&source))?;
    found.write(0x80, &bytes(&destination))?;
    // The report table with no image known, and with entries of its converted part set.
    let empty = || {
        let mut table = vec![0u8; TABLE_BYTES as usize];
        for entry in (CONVERTED_OFFSET..TABLE_BYTES).step_by(CONVERTED_ENTRY_BYTES as usize) {
            let at = (entry + CONVERTED_GUEST_OFFSET) as usize;
            table[at..at + 8].copy_from_slice(&[0xff; 8]);
        }
        table
    };
    let put = |table: &mut [u8], bucket_of: &[u32; 8], way: u32, guest: &[u32; 8], form: [u32; 8]| {
        let at = (converted_offset(hash(bucket_of)) + way * CONVERTED_ENTRY_BYTES) as usize;
        table[at..at + 64].copy_from_slice(&bytes(&[form, *guest].concat()));
    };
    let slot = report_offset(hash(&source));
    for wave in [32, 64] {
        for spilled in [false, true] {
            // s_load_dwordx8 s[4:11] (spilled: s[84:91]), s[0:1], s2; s_load_dwordx8 s[12:19], s[0:1], 0x80;
            // s_waitcnt lgkmcnt(0); v_mov_b32 v1, 0; v_mov_b32 v2, 0; image_load v3, v[1:2], the first;
            // s_waitcnt vmcnt(0); image_store v3, v[1:2], s[12:19]; s_endpgm
            let (load, descriptor) = if spilled { (0xf40c_1500, 0x0015_0301) } else { (0xf40c_0100, 0x0001_0301) };
            let program = [load, 0x0400_0000, 0xf40c_0300, 0xfa00_0080, 0xbf8c_c07f, 0x7e02_0280, 0x7e04_0280,
                0xf000_0108, descriptor, 0xbf8c_3f70, 0xf020_0108, 0x0003_0301, 0xbf81_0000];
            let artifact = compile_with(&program, target, wave, lut.address(), Some(table.address()), true);
            assert_eq!(artifact.missed_image_reports, 0);
            code.write(0, &artifact.code_bytes())?;
            let mut run = |device: &mut Device, table: &mut Buffer, contents: &[u8]| -> agcdrv::Result<u32> {
                table.write(0, contents)?;
                written.fill(0)?;
                let user = [found.address() as u32, (found.address() >> 32) as u32, 0];
                dispatch(device, &code, &artifact, wave, &user, &[&lut, table, &found, &read, &other, &written])?;
                Ok(words(&written, 0, 1)?[0])
            };
            let case = format!("wave{wave} spilled={spilled}");
            // Not in the table: the program converts the T# itself, reads the image, and reports it.
            assert_eq!(run(&mut device, &mut table, &empty())?, 0x1234_5678, "{case}: converted in the program");
            assert_eq!(words(&table, slot, 8)?, source, "{case}");
            assert_eq!(words(&table, slot + REPORT_STATE_OFFSET, 1)?, [REPORT_READY], "{case}");
            // In either place of its bucket: read through the entry's host form, and not reported.
            for way in 0..2 {
                let mut known = empty();
                if way == 1 {
                    put(&mut known, &source, 0, &elsewhere, host.tsharp_with(elsewhere, false));
                }
                put(&mut known, &source, way, &source, host.tsharp_with(source, false));
                assert_eq!(run(&mut device, &mut table, &known)?, 0x1234_5678, "{case}: entry {way}");
                assert_eq!(words(&table, slot, 10)?, [0; 10], "{case}: entry {way}, a known image is not reported");
            }
            // The entry's host form is what the program reads through: with another image's
            // there, it reads that image.
            let mut swapped = empty();
            put(&mut swapped, &source, 0, &source, host.tsharp_with(elsewhere, false));
            assert_eq!(run(&mut device, &mut table, &swapped)?, 0x0bad_cafe, "{case}: the entry's host form is used");
            // An entry of another image in both places is not this image's.
            let mut others = empty();
            for way in 0..2 {
                put(&mut others, &source, way, &elsewhere, host.tsharp_with(elsewhere, false));
            }
            assert_eq!(run(&mut device, &mut table, &others)?, 0x1234_5678, "{case}: another image's entries");
            assert_eq!(words(&table, slot, 8)?, source, "{case}: reported again");
        }
    }
    Ok(())
}
