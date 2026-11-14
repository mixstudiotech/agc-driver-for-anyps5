//! A mip report publishes real counter words before its completion label.

use agcdrv::agc::{
    cmd::{
        lod_stats::{Report, DWORDS},
        packets::HostPackets,
        DeviceConstants, HostGeneration,
    },
    target::{Op, Queue},
};
use agcdrv::amd::defs::cp_gfx11::pfp;
use agcdrv::gpu::agc::packet_dwords;
use agcdrv::Result;

fn constants() -> DeviceConstants {
    DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Default::default(),
    }
}

/// Without a statistics table (no device) the command is a NOP of the guest's length; with
/// one it is the copies that publish the counters.
#[test]
fn a_report_without_a_table_is_a_nop() {
    let constants = constants();
    let op = Op::LodStats { address: 0x200003fc0, bytes: 160 };
    let host = HostPackets::new(&constants);
    assert_eq!(host.size(&op, Queue::Graphics).unwrap(), DWORDS as u32);
    let mut words = [0; DWORDS];
    host.write(&op, Queue::Graphics, &mut words).unwrap();
    assert_eq!(words[0], 0xc003_1000);
    let with_table = HostPackets::new(&constants).with_mip_stats_table(Some(0x500000000));
    let size = with_table.size(&op, Queue::Graphics).unwrap() as usize;
    let mut words = vec![0; size];
    with_table.write(&op, Queue::Graphics, &mut words).unwrap();
    assert_eq!(words, Report { address: 0x200003fc0, bytes: 160 }.expand(&host, Queue::Graphics, 0x500000000).unwrap());
    assert!(host.size(&op, Queue::Compute).is_err(), "LOD statistics belong to the graphics queue");
}

#[test]
fn report_copies_only_requested_slots_then_resets_and_publishes() {
    let constants = constants();
    let host = HostPackets::new(&constants);
    for bytes in [64, 160, shader::mip_stats::REPORT_BYTES] {
        let report = Report {
            address: 0x200003fc0,
            bytes,
        };
        let words = report.expand(&host, Queue::Graphics, 0x500000000).unwrap();
        let mut packets = Vec::new();
        let mut at = 0;
        while at < words.len() {
            let count = packet_dwords(words[at]).unwrap();
            packets.push(&words[at..at + count]);
            at += count;
        }
        let dma: Vec<_> = packets
            .iter()
            .filter(|p| p[0] >> 8 & 255 == pfp::DMA_DATA::OPCODE)
            .collect();
        assert_eq!(dma.len(), if bytes == 64 { 1 } else { 2 });
        if bytes > 64 {
            assert_eq!(pfp::DMA_DATA::BYTE_COUNT.get(dma[0]), bytes - 64);
            assert_eq!(dma[0][4], (report.address + 64) as u32);
        }
        for copy in &dma {
            assert_eq!(pfp::DMA_DATA::CP_SYNC.get(copy), 1);
            assert_eq!(pfp::DMA_DATA::DISABLE_WR_CONFIRM.get(copy), 0);
        }
        assert_eq!(
            pfp::DMA_DATA::BYTE_COUNT.get(dma[dma.len() - 1]),
            shader::mip_stats::TABLE_BYTES
        );
        let label = packets.last().unwrap();
        assert_eq!(label[0] >> 8 & 255, pfp::WRITE_DATA::OPCODE);
        assert_eq!(label[2], report.address as u32);
        assert_eq!(label[4], 1);
    }
    for bytes in [0, 63, 65, 2116, 2120] {
        assert!(Report {
            address: 0x200003fc0,
            bytes
        }
        .words(Queue::Graphics)
        .is_err());
    }
    assert!(Report {
        address: 0x200003fc4,
        bytes: 2112
    }
    .words(Queue::Graphics)
    .is_err());
    let initialization = Report {
        address: 0,
        bytes: 0,
    };
    assert_eq!(
        initialization
            .expand(&host, Queue::Graphics, 0)
            .unwrap()
            .len(),
        DWORDS
    );
}

#[cfg(all(windows, feature = "wddm"))]
#[test]
#[ignore = "requires the dedicated AMD WDDM device"]
fn gpu_report_wait_reads_exact_counters_across_a_16k_boundary_and_resets_for_reuse() -> Result<()> {
    use agcdrv::backend::wddm::{Device, MemoryKind, QueueKind, SubmitLayout};
    let mut device = Device::open()?;
    let constants = constants();
    let host = HostPackets::new(&constants);
    let empty = shader::mip_stats::empty_table();
    let mut tables = device.allocate_kind(
        (shader::mip_stats::TABLE_BYTES * 2) as usize,
        MemoryKind::Device,
    )?;
    let bytes: Vec<_> = empty.iter().flat_map(|word| word.to_le_bytes()).collect();
    tables.write(0, &bytes)?;
    tables.write(bytes.len(), &bytes)?;
    let mut output = device.allocate_kind(32768, MemoryKind::Readback)?;
    let mut reset = device.allocate_kind(
        shader::mip_stats::TABLE_BYTES as usize,
        MemoryKind::Readback,
    )?;
    let emit = |words: &mut Vec<u32>, op| -> Result<()> {
        let start = words.len();
        words.resize(start + host.size(&op, Queue::Graphics)? as usize, 0);
        host.write(&op, Queue::Graphics, &mut words[start..])
    };
    let measured = [(7 << 24) | 345, (3 << 24) | 789];
    for requested in [160, shader::mip_stats::REPORT_BYTES] {
        output.fill(0xa5)?;
        reset.fill(0)?;
        let report = Report {
            address: output.address() + 16384 - 64,
            bytes: requested,
        };
        let mut words = Vec::new();
        emit(
            &mut words,
            Op::WriteData {
                dst: 2,
                pfp: false,
                address: tables.address() + 7 * 8,
                values: &measured,
                increment: true,
                confirm: true,
                abi_control: 0,
            },
        )?;
        words.extend(report.expand(&host, Queue::Graphics, tables.address())?);
        emit(
            &mut words,
            Op::Wait {
                bits64: false,
                function: 3,
                pfp: false,
                address: report.address,
                reference: 1,
                mask: u32::MAX as u64,
                poll: 0,
                abi_control: 0,
            },
        )?;
        emit(
            &mut words,
            Op::WriteData {
                dst: 2,
                pfp: false,
                address: output.address(),
                values: &[0x12345678],
                increment: true,
                confirm: true,
                abi_control: 0,
            },
        )?;
        emit(
            &mut words,
            Op::DmaData {
                pfp: false,
                source: agcdrv::agc::target::DmaEnd::Memory(tables.address()),
                destination: agcdrv::agc::target::DmaEnd::Memory(reset.address()),
                bytes: shader::mip_stats::TABLE_BYTES,
                wait_previous: true,
                confirm: false,
                abi_control: pfp::DMA_DATA::CP_SYNC.field.put(1),
            },
        )?;
        let serial = device.queue_host_on(
            QueueKind::Graphics,
            &words,
            &[&tables, &output, &reset],
            SubmitLayout::Single,
        )?;
        device.wait_on(QueueKind::Graphics, serial)?;
        let actual = output.read()?;
        assert_eq!(&actual[..4], &0x12345678u32.to_le_bytes());
        let at = 16384 - 64;
        assert_eq!(&actual[at..at + 4], &1u32.to_le_bytes());
        assert!(actual[at + 4..at + 64].iter().all(|&byte| byte == 0xa5));
        let mut expected = empty.clone();
        expected[14] = measured[0];
        expected[15] = measured[1];
        let expected: Vec<_> = expected
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let copied = (requested - 64) as usize;
        assert_eq!(&actual[at + 64..at + 64 + copied], &expected[..copied]);
        assert!(actual[at + requested as usize..at + 2112 + 16]
            .iter()
            .all(|&byte| byte == 0xa5));
        let reset_image = reset.read()?;
        assert_eq!(&reset_image[..bytes.len()], bytes.as_slice());
        println!("report bytes={requested}: copied {copied} exact counter bytes, completed wait, preserved padding/tail, reset all 256 slots");
    }
    device.wait_idle()
}
