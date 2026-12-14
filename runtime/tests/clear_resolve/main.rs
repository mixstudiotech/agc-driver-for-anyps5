//! The clear-resolve kernel on the GPU (PLAN §13.3): what a title's clear codes in a render
//! target's metadata stand for reaches the pixels, and the records are marked expanded.

#[cfg(all(target_os = "windows", feature = "wddm"))]
mod device {
    use agcdrv::backend::wddm::{Buffer, Device, MemoryKind};
    use agcdrv::gpu::kernels::clear_resolve::{Arguments, Kernel, Target, PATTERNS};
    use agcdrv::gpu::{packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE}, regs as host};
    use std::time::{Duration, Instant};

    const GUARD: usize = 0x1000;
    const UNTOUCHED: u8 = 0x11;
    /// A colour target: 100 records, pixels that run 30 spans further, 64 bytes to a span.
    const COLOR_RECORDS: usize = 100;
    const COLOR_SPANS: usize = 130;
    const COLOR_SPAN: usize = 64;
    /// A depth target: 70 records of four tiles, 256 bytes of depth and 64 of stencil to a span.
    const DEPTH_RECORDS: usize = 70;
    const DEPTH_SPAN: usize = 256;
    const STENCIL_SPAN: usize = 64;
    const PATTERN: [u32; 4] = [0xa3a2_a1a0, 0xa7a6_a5a4, 0xabaa_a9a8, 0xafae_adac];

    struct Rig {
        device: Device,
        kernel: Kernel,
        code: Buffer,
        arguments: Buffer,
        cell: Buffer,
    }

    impl Rig {
        fn new() -> Result<Self, Box<dyn std::error::Error>> {
            let mut device = Device::open()?;
            let kernel = Kernel::of(agcdrv::gpu::target::host_target(device.identity()) == shader::TargetIsa::Gfx12);
            let bytes = kernel.code_bytes();
            let mut code = device.allocate_executable(bytes.len())?;
            code.write(0, &bytes)?;
            let arguments = device.allocate_kind(Arguments::DWORDS * 4, MemoryKind::Readback)?;
            let mut cell = device.allocate_kind(4096, MemoryKind::Readback)?;
            cell.write(0, &arguments.address().to_le_bytes())?;
            Ok(Self { device, kernel, code, arguments, cell })
        }

        /// Runs the kernel over `arguments`, and gives up when it has not finished in time.
        fn run(&mut self, arguments: &Arguments, held: &[&Buffer]) -> Result<(), Box<dyn std::error::Error>> {
            let words: Vec<u8> = arguments.words().into_iter().flat_map(u32::to_le_bytes).collect();
            self.arguments.write(0, &words)?;
            let (code, cell) = (self.code.address(), self.cell.address());
            let mut stream = PacketStream::new();
            stream.acquire_mem_global(gcr::GLK_INV | gcr::GLV_INV | gcr::GL1_INV | gcr::GL2_INV)?;
            stream.set(host::COMPUTE_PGM_LO, (code >> 8) as u32)?;
            stream.set(host::COMPUTE_PGM_HI, (code >> 40) as u32 & 0xff)?;
            stream.set(host::COMPUTE_PGM_RSRC1, self.kernel.rsrc[0])?;
            stream.set(host::COMPUTE_PGM_RSRC2, self.kernel.rsrc[1])?;
            stream.set(host::COMPUTE_PGM_RSRC3, self.kernel.rsrc[2])?;
            stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
            stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
            stream.set_run(host::COMPUTE_START, &[0, 0, 0])?;
            stream.set_run(host::COMPUTE_NUM_THREAD, &[64, 1, 1])?;
            stream.set_registers(host::COMPUTE_USER_DATA.bank, host::COMPUTE_USER_DATA.dword + self.kernel.argument, &[cell as u32, (cell >> 32) as u32])?;
            let initiator = 1 | if self.kernel.wave32 { 1 << 15 } else { 0 };
            stream.raw_packet(agcdrv::amd::defs::pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[arguments.groups(), 1, 1, initiator])?;
            stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
            stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
            let mut all = vec![&self.code, &self.arguments, &self.cell];
            all.extend_from_slice(held);
            let serial = self.device.submit_host(stream.words(), &all)?;
            let started = Instant::now();
            while self.device.poll() < serial {
                if started.elapsed() > Duration::from_millis(1500) {
                    return Err("the kernel did not finish in 1.5 s".into());
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Ok(())
        }
    }

    fn dwords(buffer: &Buffer) -> agcdrv::Result<Vec<u32>> {
        Ok(buffer.read()?.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect())
    }

    fn fill_dwords(buffer: &mut Buffer, at: usize, count: usize, value: u32) -> agcdrv::Result<()> {
        buffer.write(at * 4, &value.to_le_bytes().repeat(count))
    }

    fn color(metadata: &Buffer, pixels: &Buffer) -> Target {
        let mut patterns = [[0; 4]; PATTERNS];
        patterns[2] = PATTERN;
        Target {
            metadata: metadata.address(), pixels: pixels.address(), records: COLOR_RECORDS as u32, spans: COLOR_SPANS as u32, span: (COLOR_SPAN / 4) as u32,
            clear_mask: 0x1f, pattern_shift: 5, patterns_valid: 1 << 2, resolved: u32::MAX, patterns, ..Target::default()
        }
    }

    #[test]
    #[ignore = "requires Mix AMD WDDM and an idle GPU"]
    fn clear_codes_in_the_metadata_reach_the_pixels_once() -> Result<(), Box<dyn std::error::Error>> {
        let mut rig = Rig::new()?;
        let mut metadata = rig.device.allocate_kind(COLOR_RECORDS * 16 + GUARD, MemoryKind::Readback)?;
        let mut pixels = rig.device.allocate_kind(COLOR_SPANS * COLOR_SPAN + GUARD, MemoryKind::Readback)?;
        let mut arguments = Arguments::default();
        arguments.push(color(&metadata, &pixels));
        let expected: Vec<u8> = PATTERN.into_iter().flat_map(u32::to_le_bytes).collect();
        let pixel_bytes = COLOR_SPANS * COLOR_SPAN;

        // Keys of 0x40 in every record: the pattern over every span, also those past the
        // records; the records expanded; nothing after either.
        metadata.fill(0x40)?;
        pixels.fill(UNTOUCHED)?;
        rig.run(&arguments, &[&metadata, &pixels])?;
        let filled = pixels.read()?;
        let wrong = filled[..pixel_bytes].iter().enumerate().find(|&(at, &byte)| byte != expected[at % 16]);
        assert!(wrong.is_none(), "pixel byte {wrong:x?} is not the pattern");
        assert!(filled[pixel_bytes..pixel_bytes + GUARD].iter().all(|&byte| byte == UNTOUCHED), "a store past the pixels");
        let keys = metadata.read()?;
        assert!(keys[..COLOR_RECORDS * 16].iter().all(|&key| key == 0xff), "the records are expanded");
        assert!(keys[COLOR_RECORDS * 16..COLOR_RECORDS * 16 + GUARD].iter().all(|&key| key == 0x40), "a store past the records");

        // Expanded records, a key that is no clear code and a code the target has no pixels
        // for leave everything as it is.
        for key in [0xffu8, 0x48, 0x80] {
            metadata.fill(key)?;
            pixels.fill(UNTOUCHED)?;
            rig.run(&arguments, &[&metadata, &pixels])?;
            assert!(pixels.read()?[..pixel_bytes + GUARD].iter().all(|&byte| byte == UNTOUCHED), "key {key:#x} moved pixels");
            assert!(metadata.read()?[..COLOR_RECORDS * 16 + GUARD].iter().all(|&held| held == key), "key {key:#x} changed the metadata");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Mix AMD WDDM and an idle GPU"]
    fn a_run_resolves_depth_planes_and_stencil_of_its_targets() -> Result<(), Box<dyn std::error::Error>> {
        let mut rig = Rig::new()?;
        let mut keys = rig.device.allocate_kind(COLOR_RECORDS * 16 + GUARD, MemoryKind::Readback)?;
        let mut color_pixels = rig.device.allocate_kind(COLOR_SPANS * COLOR_SPAN + GUARD, MemoryKind::Readback)?;
        let mut htile = rig.device.allocate_kind(DEPTH_RECORDS * 16 + GUARD, MemoryKind::Readback)?;
        let mut depth = rig.device.allocate_kind(DEPTH_RECORDS * DEPTH_SPAN + GUARD, MemoryKind::Readback)?;
        let mut stencil = rig.device.allocate_kind(DEPTH_RECORDS * STENCIL_SPAN + GUARD, MemoryKind::Readback)?;
        let mut patterns = [[0; 4]; PATTERNS];
        patterns[0] = [1.0f32.to_bits(); 4];
        let mut arguments = Arguments::default();
        arguments.push(color(&keys, &color_pixels));
        arguments.push(Target {
            metadata: htile.address(), pixels: depth.address(), stencil: stencil.address(), records: DEPTH_RECORDS as u32, spans: DEPTH_RECORDS as u32,
            span: (DEPTH_SPAN / 4) as u32, clear_mask: 0xf, patterns_valid: 1, plane: 1, resolved: 0xf, stencil_mask: 0x300, stencil_resolved: 0x300,
            stencil_spans: DEPTH_RECORDS as u32, stencil_span: (STENCIL_SPAN / 4) as u32, stencil_value: 0x0505_0505, patterns, ..Target::default()
        });
        assert_eq!(arguments.groups(), 2 + 2);

        keys.fill(0x40)?;
        color_pixels.fill(UNTOUCHED)?;
        depth.fill(UNTOUCHED)?;
        stencil.fill(UNTOUCHED)?;
        htile.fill(UNTOUCHED)?;
        // Records 0..20 cleared in depth and stencil; 20..40 one plane of 0.5 with the stencil
        // expanded; 40..60 depth uncompressed and stencil cleared; 60..70 expanded in both.
        const STATES: [(usize, u32); 4] = [(0, 0x0000_0000), (20, 0x0000_0301), (40, 0x0000_000f), (60, 0x0000_030f)];
        for (first, state) in STATES {
            fill_dwords(&mut htile, first * 4, (DEPTH_RECORDS - first) * 4, state | 0xabcd_0000)?;
        }
        // The toolkit's plane of a constant 0.5: an exponent of 126 - 7 and a fraction of 1.0.
        for record in 20..40 {
            depth.write(record * DEPTH_SPAN, &[0u32, 119 << 24, 1 << 29].into_iter().flat_map(u32::to_le_bytes).collect::<Vec<u8>>())?;
        }
        rig.run(&arguments, &[&keys, &color_pixels, &htile, &depth, &stencil])?;

        // The colour target of the same run, in the groups before the depth target's.
        let expected: Vec<u8> = PATTERN.into_iter().flat_map(u32::to_le_bytes).collect();
        assert!(color_pixels.read()?[..COLOR_SPANS * COLOR_SPAN].iter().enumerate().all(|(at, &byte)| byte == expected[at % 16]), "the colour target's pixels");
        let untouched = u32::from_le_bytes([UNTOUCHED; 4]);
        let (tiles, depths, stencils) = (dwords(&htile)?, dwords(&depth)?, dwords(&stencil)?);
        for record in 0..DEPTH_RECORDS {
            let state = STATES.iter().rev().find(|&&(first, _)| record >= first).unwrap().1;
            let wanted_depth = match state & 0xf {
                0 => 1.0f32.to_bits(),
                1 => 0.5f32.to_bits(),
                _ => untouched,
            };
            let wanted_stencil = if state & 0x300 == 0 { 0x0505_0505 } else { untouched };
            let span = &depths[record * DEPTH_SPAN / 4..(record + 1) * DEPTH_SPAN / 4];
            // An untouched plane record still has the plane's three dwords at its start.
            assert!(span.iter().skip(3).all(|&texel| texel == wanted_depth), "record {record}: depth {:#x}, not {wanted_depth:#x}", span[3]);
            assert!(stencils[record * STENCIL_SPAN / 4..(record + 1) * STENCIL_SPAN / 4].iter().all(|&texel| texel == wanted_stencil), "record {record}: stencil");
            assert!(tiles[record * 4..record * 4 + 4].iter().all(|&tile| tile == 0xabcd_030f), "record {record}: the HTILE dwords are {:#x}", tiles[record * 4]);
        }
        assert!(depths[DEPTH_RECORDS * DEPTH_SPAN / 4..].iter().take(GUARD / 4).all(|&texel| texel == untouched), "a store past the depth");
        assert!(stencils[DEPTH_RECORDS * STENCIL_SPAN / 4..].iter().take(GUARD / 4).all(|&texel| texel == untouched), "a store past the stencil");
        assert!(tiles[DEPTH_RECORDS * 4..].iter().take(GUARD / 4).all(|&tile| tile == untouched), "a store past the HTILE");
        Ok(())
    }
}
