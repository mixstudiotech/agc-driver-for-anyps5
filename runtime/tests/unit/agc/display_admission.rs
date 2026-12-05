use super::*;

#[test]
fn admission_recognizes_only_the_exact_unconditional_private_wait_at_the_start() {
    let constants = DeviceConstants { host: HostGeneration::Gfx115, shader_engines: 2,
        null_pixel_program: 0, graphics_tmpring_size: 0, gds: 0, restore_slot: 0,
        display_slots: 0x3_0000_0000, interrupts: 0, breadcrumbs: 0,
        context_ops: std::array::from_fn(|_| Box::default()), reset_registers: Box::default() };
    let packets = HostPackets::new(&constants);
    let op = Op::Notice(Notice::WaitFlipDone { video_out: 1, buffer: 2 });
    let mut words = vec![0; packets.size(&op, Queue::Graphics).unwrap() as usize];
    packets.write(&op, Queue::Graphics, &mut words).unwrap();
    let slot = DisplaySlot::index(1, 2).unwrap();
    assert_eq!(packets.leading_display_wait(&words), Some(slot));
    let mut followed = words.clone();
    followed.extend([0xc000_1000, 0]);
    assert_eq!(packets.leading_display_wait(&followed), Some(slot));
    // Defer only a leading wait: no scan past earlier work, even a NOP.
    let mut later = vec![0xc000_1000, 0];
    later.extend(&words);
    assert_eq!(packets.leading_display_wait(&later), None);
    for (index, value) in [
        (0, words[0] | 1), // Predicated waits may be skipped by the GPU.
        (1, words[1] | 0x100), // A PFP wait is a different protocol.
        (1, words[1] ^ 1), // A different comparison.
        (2, words[2] + 4), // Not the private 64-bit STATE.
        (3, 0), // An ordinary guest address, not a driver slot.
        (4, 1), // Not waiting for zero.
        (7, 0), // Must include every outstanding high-half reader.
    ] {
        let mut other = words.clone();
        other[index] = value;
        assert_eq!(packets.leading_display_wait(&other), None, "changed word {index}");
    }
    assert_eq!(packets.leading_display_wait(&words[..8]), None);
    packets.write(&op, Queue::Compute, &mut words).unwrap();
    assert_eq!(packets.leading_display_wait(&words), None);
}
