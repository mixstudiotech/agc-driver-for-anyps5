//! First-draw bindings seen on RX 9070. Rebuild only the register tables
//! with test-owned addresses. No captured IB, guest executable, or draw.
use agcdrv::agc::cmd::HostGeneration::Gfx12;
use agcdrv::amd::defs::cp_gfx12::pfp;
use agcdrv::gpu::packets::PacketStream;
use agcdrv::ir::RegisterBank::{Context, Shader, UserConfig};

struct Bindings {
    table: Vec<u32>,
    packets: Vec<u32>,
}

impl Bindings {
    fn new(table: u64, color: u64, es: u64, ps: u64) -> agcdrv::Result<Self> {
        assert_eq!(table & 255, 0);
        for address in [color, es, ps] {
            assert_eq!(address & 255, 0);
            assert!(address < 1 << 48);
        }
        let mut s = PacketStream::for_host(Gfx12, false);
        let mut words = Vec::with_capacity(190);
        let mut load = |s: &mut PacketStream, opcode, fields: &[(u32, u32)]| {
            let address = table + words.len() as u64 * 4;
            for &(reg, value) in fields {
                words.extend([reg, value]);
            }
            s.raw_packet(
                opcode,
                0,
                &[
                    address as u32,
                    (address >> 32) as u32,
                    0x8000_0000,
                    fields.len() as u32,
                ],
            )
        };
        // Preserve the original 80/12/3 pair counts, including alias padding.
        let mut cx = vec![(0x318, (color >> 8) as u32), (0x319, 0), (0x3b0, 0x860a)];
        cx.extend([(0x31b, 0); 7]);
        cx.extend([(0x390, (color >> 40) as u32); 4]);
        cx.extend([(0x31e, 0x0eff_086f); 2]);
        cx.extend([
            (0x214, 15),
            (0x10f, 0x44f00000),
            (0x111, 0xc4870000),
            (0x113, 0x3f800000),
            (0x110, 0x44f00000),
            (0x112, 0x44870000),
            (0x114, 0),
            (0x94, 0),
            (0x95, 0x08700f00),
            (0x115, 0xbf800000),
            (0x116, 0x3f800000),
            (0x199, 0x400),
        ]);
        cx.extend((1..32).map(|i| (0x199 + i, i)));
        cx.extend([
            (0x2a6, 0),
            (0x2a6, 0),
            (0x2a6, 0),
            (0x193, 4),
            (0x192, 1),
            (0x206, 0),
            (0x2d3, 1),
            (0x2cf, 0),
            (0x2cf, 0),
            (0x1ff, 0x40),
            (0x1ff, 0x40),
            (0x2ce, 0),
            (0x194, 0),
            (0x195, 4),
            (0x197, 2),
            (0x198, 2),
            (0x190, 0),
            (0x196, 0x1000000),
            (0x1b, 0x10),
            (0x215, 15),
            (0x316, 0),
        ]);
        load(&mut s, pfp::LOAD_CONTEXT_REG_INDEX::OPCODE, &cx)?;
        s.set_registers(Shader, 0x31, &[0x1001])?;
        s.set_registers(UserConfig, 0x266, &[2])?;
        s.set_registers(Context, 0x31a, &[0])?;
        s.set_registers(Context, 0x31f, &[0x101_8000])?;
        let es_hi = (es >> 40) as u32;
        let ps_hi = (ps >> 40) as u32;
        load(
            &mut s,
            pfp::LOAD_SH_REG_INDEX::OPCODE,
            &[
                (0x89, (es >> 8) as u32),
                (0x86, es_hi),
                (0x86, es_hi),
                (0x86, es_hi),
                (0x8a, 0x400c0004),
                (0x8b, 0x10002),
                (8, (ps >> 8) as u32),
                (9, ps_hi),
                (9, ps_hi),
                (9, ps_hi),
                (10, 0xc0003),
                (11, 0),
            ],
        )?;
        load(
            &mut s,
            pfp::LOAD_UCONFIG_REG_INDEX::OPCODE,
            &[(0x25b, 0xa0008040), (0x260, 0), (0x242, 4)],
        )?;
        s.set_registers(Shader, 0x8c, &[u32::MAX])?;
        Ok(Self {
            table: words,
            packets: s.into_words(),
        })
    }
}

#[test]
fn first_draw_tables_are_register_only() {
    let fixture = Bindings::new(
        0x200_8466_0100,
        0x102_0002_0000,
        0x200_0082_8c00,
        0x200_0082_9000,
    )
    .unwrap();
    let mut cursor = fixture.packets.as_slice();
    let mut indirect = Vec::new();
    while !cursor.is_empty() {
        let (packet, rest) = cursor.split_at(agcdrv::gpu::agc::packet_dwords(cursor[0]).unwrap());
        match (packet[0] >> 8) & 0xff {
            0x9f | 0x63 | 0x64 => {
                assert_eq!(packet.len(), 5);
                assert_eq!(packet[2..4], [0x200, 0x80000000]);
                indirect.push((packet[1], packet[4]));
            }
            0x69 | 0x76 | 0x79 => assert_eq!(packet.len(), 3),
            op => panic!("unexpected opcode {op:#x}"),
        }
        cursor = rest;
    }
    assert_eq!(
        indirect,
        [(0x84660100, 80), (0x84660380, 12), (0x846603e0, 3)]
    );
    assert_eq!(fixture.table.len(), 190);
    if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
        println!("BINDINGS {:?}", fixture.packets);
        println!("PAIRS {:?}", fixture.table);
    }
}

#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the RX 9070 on mix under its GPU owner lock"]
fn rx9070_program_bindings_before_draw() -> agcdrv::Result<()> {
    use agcdrv::agc::{cmd::DeviceConstants, defaults_data};
    use agcdrv::backend::wddm::{Buffer, Device, MemoryKind, QueueKind};
    use agcdrv::gpu::agc::{arena::Range, queue::state::GraphicsStateBlock, Generation};
    use agcdrv::gpu::packets::gcr;
    use agcdrv::gpu::state_block::{RingLayout, StateBlockConfig};
    use agcdrv::gpu::target::GpuProperties;
    use pfp::COPY_DATA as Copy;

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
    let generation = Generation::of(shader::TargetIsa::Gfx12)?;
    let ge = RingLayout::new(&gpu)?;
    let rings = device.allocate_ge_rings(ge.bytes)?;
    let config = StateBlockConfig::for_gpu(gpu, rings.address)?;
    let layout = GraphicsStateBlock::layout(generation);
    let image = device.allocate_kind(layout.bytes as usize, MemoryKind::Device)?;
    let slot = device.allocate_kind(256, MemoryKind::Commands)?;
    let mut table = device.allocate_kind(65536, MemoryKind::Device)?;
    let color = device.allocate_kind(32 << 20, MemoryKind::Device)?;
    let code = device.allocate_executable(65536)?;
    let mut rb = device.allocate_kind(65536, MemoryKind::Readback)?;
    rb.fill(0xcd)?;
    // SAFETY: these private mappings remain alive until the test queue retires.
    let state =
        unsafe { GraphicsStateBlock::for_gpu(generation, mapped(&image), mapped(&slot), &config)? };
    let (context_ops, reset_registers) = DeviceConstants::shadow_sequences(state.shadow());
    let constants = DeviceConstants {
        host: gpu.host,
        shader_engines: gpu.shader_engines,
        null_pixel_program: code.address(),
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: state.restore_slot().address(),
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops,
        reset_registers,
    };
    // SAFETY: the queue is idle and the test owns the restore slot.
    unsafe { state.restore_slot().initialize(&constants)? };
    let es = code.address() + 0xc00;
    let ps = code.address() + 0x1000;
    let cb = color.address();
    let bindings = Bindings::new(table.address() + 256, cb, es, ps)?;
    table.write(
        256,
        &bindings
            .table
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let targets =
        device.share_targets(&[&rings.buffer, &image, &slot, &table, &color, &code, &rb])?;
    let mut initial = PacketStream::for_host(gpu.host, false);
    initial.extend(state.replay());
    initial.extend(&state.first_batch(&config, &constants, defaults_data::PUBLIC.len() - 1)?);
    initial.pad_to(8, 0);
    let regs = [
        (0x2c89, (es >> 8) as u32),
        (0x2c86, (es >> 40) as u32),
        (0x2c08, (ps >> 8) as u32),
        (0x2c09, (ps >> 40) as u32),
        (0x2c8a, 0x400c0004),
        (0x2c8b, 0x10002),
        (0x2c0a, 0xc0003),
        (0x2c0b, 0),
        (0x2c07, 0x7ff),
        (0x2c88, 0x7f0bff),
        (0x2d08, 0xbff),
        (0x2c31, 0x1001),
        (0xa318, (cb >> 8) as u32),
        (0xa390, (cb >> 40) as u32),
        (0xa31e, 0x0eff086f),
        (0xa31f, 0x1018000),
        (0xa3b0, 0x860a),
        (0xa1b8, 31),
        (0xa199, 0x400),
        (0xa198, 2),
        (0xa197, 2),
        (0xc25b, 0xa0008040),
        (0xa0f4, 0),
        (0xa212, 0),
        (0xa2e5, 0),
        (0xa311, 0x19fc0123),
        (0xa31c, 0x09000004),
        (0xa08c, 0xaa99aaaa),
        (0xa20e, 0x78),
        (0xc446, (rings.address >> 16) as u32),
        (
            0xc268,
            ((rings.address + u64::from(ge.position_offset)) >> 16) as u32,
        ),
        (
            0xc26a,
            ((rings.address + u64::from(ge.primitive_offset)) >> 16) as u32,
        ),
    ];
    let control = Copy::SRC_SEL
        .field
        .put(Copy::enums::src_sel::MEM_MAPPED_REGISTER)
        | Copy::DST_SEL.field.put(Copy::enums::dst_sel::TC_L2)
        | Copy::WR_CONFIRM.field.put(1);
    let mut s = PacketStream::for_host(gpu.host, false);
    s.extend(&bindings.packets);
    for (i, (reg, _)) in regs.iter().enumerate() {
        let dst = rb.address() + (i * 4) as u64;
        s.raw_packet(
            Copy::OPCODE,
            0,
            &[control, *reg, 0, dst as u32, (dst >> 32) as u32],
        )?;
    }
    s.acquire_mem_global(gcr::INVALIDATE_ALL)?;
    s.pad_to(8, 0);
    let serial = device.queue_images_after(
        QueueKind::Graphics,
        state.preamble(),
        &[initial.into_words(), s.into_words()],
        &targets,
    )?;
    device.wait_on(QueueKind::Graphics, serial)?;
    let bytes = rb.read()?;
    let mut mismatches = 0;
    for ((reg, expected), raw) in regs.iter().zip(bytes.chunks_exact(4)) {
        let actual = u32::from_le_bytes(raw.try_into().unwrap());
        println!("RX9070_BIND {reg:04x} {actual:08x} expected {expected:08x}");
        mismatches += usize::from(actual != *expected);
    }
    assert_eq!(mismatches, 0);
    Ok(())
}
