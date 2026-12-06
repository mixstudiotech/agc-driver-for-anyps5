use super::*;
use agcdrv::amd::defs::cp_gfx11::pfp::DMA_DATA as D;

#[test]
fn large_dma_patches_keep_the_count_and_the_following_command() {
    let consts = constants();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &NoTables, &rendered);
    let patcher = Patcher::new(&tables);
    for queue in [Queue::Graphics, Queue::Compute] {
        let dma = |source, destination| Op::DmaData { pfp: false, source, destination, bytes: 8 << 20,
            wait_previous: true, confirm: false, abi_control: 1 << 31 };
        let next = encode(&consts, queue, Op::Nop { dwords: 3, payload: Some(&[0x7143_98ba, 0x9275_2abc]) });
        for (source, new_source, argument) in [
            (DmaEnd::Memory(VA), DmaEnd::Memory(NEW_VA), NEW_VA),
            (DmaEnd::Data(0x1234_5678), DmaEnd::Data(0x9876_5432), 0xffff_ffff_9876_5432),
        ] {
            let mut words = encode(&consts, queue, dma(source, DmaEnd::Memory(VA + 0x1000_0000)));
            words.extend_from_slice(&next);
            let command = unsafe { patcher.command(words.as_mut_ptr()) }.unwrap();
            assert_eq!(command.len(), D::WORDS as usize);
            patch_and_compare(&consts, &patcher, queue, command, Patch::DmaSource(argument), dma(new_source, DmaEnd::Memory(VA + 0x1000_0000)));
            patch_and_compare(&consts, &patcher, queue, command, Patch::DmaDestination(NEW_VA + 0x1000_0000), dma(new_source, DmaEnd::Memory(NEW_VA + 0x1000_0000)));
            patcher.set_packet_predication(command, true).unwrap();
            assert_eq!(D::BYTE_COUNT.get(command), 8 << 20);
            patcher.set_nop(command).unwrap();
            assert_eq!(PacketView::new(&*command).unwrap().header().dwords(), D::WORDS as usize);
            assert_eq!(&words[D::WORDS as usize..], &next);
        }
    }
}
