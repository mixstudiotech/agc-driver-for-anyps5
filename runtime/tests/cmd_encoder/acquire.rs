use super::*;

#[test]
fn acquire_get_size_covers_the_complete_driver_compound() {
    for generation in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        let mut consts = constants();
        consts.host = generation;
        let memory = Memory::default();
        let images = RenderedImages::default();
        let tables = TableConverter::new(&consts, &memory, &images);
        let encoder = CommandEncoder::new(&tables);
        let bound = encoder.bound(Kind::Acquire, Queue::Graphics).unwrap();
        assert_eq!(bound, if generation == HostGeneration::Gfx115 { 22 } else { 20 });
        assert_eq!(encoder.bound(Kind::Acquire, Queue::Compute).unwrap(), 8);
        for cb_db in [0, 1 << 25, 1 << 26, 3 << 25] {
            let op = Op::Acquire { pfp: true, cb_db, gcr: 0x8001, ranged: true, base: VA, size: 256, poll: 400 };
            let size = encoder.size(&op, Queue::Graphics).unwrap();
            assert!(size <= bound);
            let expected = if cb_db == 0 { 8 } else if cb_db == 1 << 25 && generation == HostGeneration::Gfx115 { 22 } else { 20 };
            assert_eq!(size, expected);
            let mut storage = vec![0xdead_beef; size as usize + 4];
            let mut buffer = command_buffer(&mut storage);
            let packet = record(&encoder, &mut buffer, Queue::Graphics, &op).unwrap();
            assert_eq!(packet, storage.as_mut_ptr());
            assert_eq!(unsafe { buffer.cursor_up.offset_from(packet) }, size as isize);
            assert_eq!(storage[size as usize..], [0xdead_beef; 4]);
        }
    }
}
