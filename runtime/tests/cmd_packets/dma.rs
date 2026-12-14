use super::*;
use agcdrv::amd::defs::cp_gfx11::pfp::DMA_DATA as D;

#[test]
fn dma_uses_the_full_pal_byte_count_without_changing_packet_size() {
    for generation in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let consts = constants(generation);
        let host = HostPackets::new(&consts);
        for (queue, pfp) in [(Queue::Graphics, false), (Queue::Graphics, true), (Queue::Compute, false)] {
            for bytes in [0, 32767, 32768, 65536, 1 << 20, 8 << 20, 0x3ff_ffff] {
                for source in [DmaEnd::Memory(VA), DmaEnd::Data(0x72a5_b96c)] {
                    let op = Op::DmaData { pfp, source, destination: DmaEnd::Memory(VA + 0x1000_0000),
                        bytes, wait_previous: true, confirm: false, abi_control: D::CP_SYNC.field.put(1) };
                    let words = encode(&host, queue, op);
                    assert_eq!(words.len(), D::WORDS as usize);
                    assert_eq!(D::BYTE_COUNT.get(&words), bytes);
                    assert_eq!(D::RAW_WAIT.get(&words), 1);
                    assert_eq!(D::DISABLE_WR_CONFIRM.get(&words), 0);
                    assert_eq!(D::CP_SYNC.get(&words), 1);
                }
            }
            let oversized = Op::DmaData { pfp, source: DmaEnd::Memory(VA), destination: DmaEnd::Memory(VA + 4),
                bytes: 0x400_0000, wait_previous: false, confirm: false, abi_control: 0 };
            assert!(host.size(&oversized, queue).is_err());
        }
    }
}

#[test]
fn a_large_dma_cannot_underflow_the_gds_bounds_check() {
    let consts = constants(HostGeneration::Gfx115);
    let host = HostPackets::new(&consts);
    for queue in [Queue::Graphics, Queue::Compute] {
        let dma = |source, destination, bytes| Op::DmaData { pfp: false, source, destination,
            bytes, wait_previous: false, confirm: false, abi_control: 0 };
        for op in [
            dma(DmaEnd::Gds(0), DmaEnd::Memory(VA), 0x20000),
            dma(DmaEnd::Data(0x1234_5678), DmaEnd::Gds(0), 0x20000),
            dma(DmaEnd::Gds(0x20000), DmaEnd::Nowhere, 0),
        ] {
            assert_eq!(host.size(&op, queue).unwrap(), D::WORDS);
        }
        for op in [
            dma(DmaEnd::Gds(0), DmaEnd::Memory(VA), 0x20001),
            dma(DmaEnd::Memory(VA), DmaEnd::Gds(0), 0x20001),
            dma(DmaEnd::Gds(1), DmaEnd::Memory(VA), 0x20000),
            dma(DmaEnd::Data(0), DmaEnd::Gds(1), 0x20000),
            dma(DmaEnd::Gds(0), DmaEnd::Nowhere, 0x3ff_ffff),
        ] {
            assert!(host.size(&op, queue).is_err());
        }
    }
}
