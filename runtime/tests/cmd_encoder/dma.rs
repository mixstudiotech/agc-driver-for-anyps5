use super::*;
use agcdrv::agc::target::DmaEnd;
use agcdrv::amd::defs::cp_gfx11::pfp::DMA_DATA as D;

#[test]
fn large_dma_keeps_get_size_and_recorded_patch_addresses() {
    let consts = constants();
    let memory = Memory::default();
    let images = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &images);
    let encoder = CommandEncoder::new(&tables);
    for queue in [Queue::Graphics, Queue::Compute] {
        let bound = encoder.bound(Kind::DmaData, queue).unwrap() as usize;
        assert_eq!(bound, D::WORDS as usize);
        for bytes in [32768, 8 << 20, 0x3ff_ffff] {
            let mut storage = vec![0; bound + 3];
            let mut buffer = command_buffer(&mut storage);
            let op = Op::DmaData { pfp: false, source: DmaEnd::Memory(VA), destination: DmaEnd::Memory(VA + 0x1000_0000),
                bytes, wait_previous: true, confirm: false, abi_control: 1 << 31 };
            assert_eq!(encoder.size(&op, queue).unwrap() as usize, bound);
            let address = record(&encoder, &mut buffer, queue, &op).unwrap();
            assert_eq!(address, storage.as_mut_ptr());
            assert_eq!(unsafe { buffer.cursor_up.offset_from(address) }, bound as isize);
            assert_eq!(D::BYTE_COUNT.get(&storage[..bound]), bytes);
            assert_eq!(storage[bound..], [0; 3]);
        }
    }
}
