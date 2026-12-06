//! CPU-only PM4 fixtures: no Memory::map, Device::open or native GPU command execution.
use super::*;
use agcdrv::gpu::agc::snapshot::file::QueueId;

#[derive(Default)]
struct Fixture(BTreeMap<u64, u32>);

impl Fixture {
    fn put(&mut self, address: u64, words: &[u32]) {
        for (index, &word) in words.iter().enumerate() { self.0.insert(address + index as u64 * 4, word); }
    }
}

impl CommandMemory for Fixture {
    fn words(&self, address: u64, dwords: usize) -> Option<Vec<u32>> {
        (0..dwords).map(|index| self.0.get(&(address + index as u64 * 4)).copied()).collect()
    }
}

fn packet(opcode: u32, body: &[u32]) -> Vec<u32> {
    let mut words = vec![agcdrv::agc::header(opcode, body.len() as u32 + 1, 0).unwrap()];
    words.extend_from_slice(body);
    words
}

fn set(first: u32, values: &[u32]) -> Vec<u32> {
    let mut body = vec![first];
    body.extend_from_slice(values);
    packet(pkt3::SET_CONTEXT_REG, &body)
}

fn draw() -> Vec<u32> { packet(pkt3::DRAW_INDEX_AUTO, &[3, 2]) }

fn walk(frame: &mut Frame, fixture: &mut Fixture, batch: usize, queue: QueueId, address: u64, words: &[u32]) {
    fixture.put(address, words);
    frame.walk(fixture, batch, queue, address, words.len() as u32, 0);
}

#[test]
fn direct_context_writes_keep_zero_distinct_from_unknown_and_survive_batches() {
    let mut fixture = Fixture::default();
    let mut frame = Frame::default();
    let offsets = context_offsets(false);
    let mut words = set(offsets[0], &[960f32.to_bits(), 0]);
    words.extend(draw());
    walk(&mut frame, &mut fixture, 0, QueueId::Graphics, 0x1000, &words);
    walk(&mut frame, &mut fixture, 1, QueueId::Graphics, 0x2000, &draw());
    walk(&mut frame, &mut fixture, 2, QueueId::Compute, 0x3000, &draw());
    for event in &frame.events[..2] {
        let context = event.context.as_ref().unwrap();
        assert_eq!(&context.values[..3], &[Some(960f32.to_bits()), Some(0), None]);
        assert!(context.lines()[0].contains("VPORT0_XOFFSET=00000000(0)"));
        assert!(context.lines()[0].contains("VPORT0_YSCALE=?"));
    }
    assert!(frame.events[2].context.as_ref().unwrap().values.iter().all(Option::is_none));
}

#[test]
fn plain_context_load_uses_the_banks_offsets_for_each_range() {
    let offsets = context_offsets(false);
    let base = 0x1_0000;
    let mut fixture = Fixture::default();
    fixture.put(base + u64::from(offsets[0]) * 4, &[1920f32.to_bits(), 1920f32.to_bits()]);
    fixture.put(base + u64::from(offsets[15]) * 4, &[0x43f]);
    let load = packet(pkt3::LOAD_CONTEXT_REG, &[base as u32, 0, offsets[0], 2, offsets[15], 1]);
    let mut state = ContextState::default();
    state.packet(&load, &fixture);
    let snapshot = state.snapshot(false);
    assert_eq!(snapshot.values[0], Some(1920f32.to_bits()));
    assert_eq!(snapshot.values[15], Some(0x43f));
    assert_eq!(snapshot.values[2], None);
}

#[test]
fn indexed_context_load_decodes_pairs_and_contiguous_data_and_forgets_missing_values() {
    use pfp::LOAD_CONTEXT_REG_INDEX as L;
    let offsets = context_offsets(false);
    let mut fixture = Fixture::default();
    fixture.put(0x1_0000, &[offsets[0], 960f32.to_bits(), offsets[2], (-540f32).to_bits()]);
    let mut load = packet(L::OPCODE, &[0x1_0000, 0, 0, 2]);
    L::DATA_FORMAT.set(&mut load, L::enums::data_format::OFFSET_AND_DATA);
    let mut state = ContextState::default();
    state.packet(&load, &fixture);
    assert_eq!(state.snapshot(false).values[2], Some((-540f32).to_bits()));
    fixture.put(0x2_0000, &[1920f32.to_bits(), 1920f32.to_bits(), (-1080f32).to_bits()]);
    load = packet(L::OPCODE, &[0x2_0000, 0, offsets[0], 3]);
    state.packet(&load, &fixture);
    assert_eq!(&state.snapshot(false).values[..3], &[Some(1920f32.to_bits()), Some(1920f32.to_bits()), Some((-1080f32).to_bits())]);
    load[1] = 0x3_0000;
    state.packet(&load, &fixture);
    assert!(state.snapshot(false).values[..3].iter().all(Option::is_none));
    L::INDEX.set(&mut load, L::enums::index::OFFSET);
    state.packet(&load, &fixture);
    assert!(state.notes.iter().any(|note| note.contains("address-offset")));
}

#[test]
fn context_pairs_and_packed_pairs_follow_mesa_sid_layout_and_reject_truncation() {
    let offsets = context_offsets(false);
    let fixture = Fixture::default();
    let mut state = ContextState::default();
    state.packet(&packet(pkt3::SET_CONTEXT_REG_PAIRS, &[offsets[15], 0x43f, offsets[16], 0x80000]), &fixture);
    state.packet(&packet(pkt3::SET_CONTEXT_REG_PAIRS_PACKED, &[2, offsets[0] | offsets[2] << 16, 960f32.to_bits(), (-540f32).to_bits()]), &fixture);
    assert_eq!(state.snapshot(false).values[15], Some(0x43f));
    assert_eq!(state.snapshot(false).values[0], Some(960f32.to_bits()));
    state.packet(&packet(pkt3::SET_CONTEXT_REG_PAIRS_PACKED, &[2, offsets[0]]), &fixture);
    assert!(state.values.is_empty());
    assert!(state.notes.contains(&"malformed context packet"));
}

#[test]
fn indirect_buffers_keep_the_context_at_the_exact_draw_and_on_return() {
    let mut fixture = Fixture::default();
    let mut frame = Frame::default();
    let offset = context_offsets(false)[0];
    let mut inner = set(offset, &[123f32.to_bits()]);
    inner.extend(draw());
    fixture.put(0x2000, &inner);
    let mut outer = set(offset, &[42f32.to_bits()]);
    outer.extend(packet(pkt3::INDIRECT_BUFFER, &[0x2000, 0, inner.len() as u32]));
    outer.extend(draw());
    walk(&mut frame, &mut fixture, 0, QueueId::Graphics, 0x1000, &outer);
    assert_eq!(frame.work, 2);
    for event in &frame.events { assert_eq!(event.context.as_ref().unwrap().values[0], Some(123f32.to_bits())); }
}

#[test]
fn a_gpu_write_to_a_load_table_is_unknown_instead_of_reading_end_of_frame_bytes() {
    let mut fixture = Fixture::default();
    let mut frame = Frame::default();
    let offset = context_offsets(false)[0];
    let table = 0x1_0000;
    fixture.put(table, &[1920f32.to_bits()]);
    let mut words = packet(WRITE_DATA, &[5 << 8, table as u32, 0, 960f32.to_bits()]);
    words.extend(packet(pkt3::LOAD_CONTEXT_REG_INDEX, &[table as u32, 0, offset, 1]));
    words.extend(draw());
    walk(&mut frame, &mut fixture, 0, QueueId::Graphics, 0x1000, &words);
    let context = frame.events.last().unwrap().context.as_ref().unwrap();
    assert_eq!(context.values[0], None);
    assert!(context.notes.iter().any(|note| note.contains("written by GPU")));
}

#[test]
fn preamble_literals_are_tracked_but_end_of_frame_shadow_does_not_replace_queue_history() {
    let mut fixture = Fixture::default();
    let mut frame = Frame::default();
    let offset = context_offsets(false)[0];
    frame.context_prelude(&fixture, QueueId::Graphics, &set(offset, &[960f32.to_bits()]));
    let base = 0x1_0000;
    fixture.put(base + u64::from(offset) * 4, &[1920f32.to_bits()]);
    frame.context_prelude(&fixture, QueueId::Graphics, &packet(pkt3::LOAD_CONTEXT_REG, &[base as u32, 0, offset, 1]));
    walk(&mut frame, &mut fixture, 1, QueueId::Graphics, 0x1000, &draw());
    assert_eq!(frame.events[0].context.as_ref().unwrap().values[0], Some(960f32.to_bits()));
    assert!(frame.events[0].context.as_ref().unwrap().notes.iter().any(|note| note.contains("preamble shadow")));
}

#[test]
fn unhandled_register_copy_and_predication_do_not_leave_stale_known_values() {
    let fixture = Fixture::default();
    let mut state = ContextState::default();
    let offset = context_offsets(false)[0];
    state.packet(&set(offset, &[960f32.to_bits()]), &fixture);
    let mut copy = packet(pfp::COPY_DATA::OPCODE, &[0; 5]);
    pfp::COPY_DATA::DST_REG_OFFSET.set(&mut copy, SI_CONTEXT_REG_OFFSET / 4 + offset);
    state.packet(&copy, &fixture);
    assert_eq!(state.snapshot(false).values[0], None);
    state.packet(&set(offset, &[960f32.to_bits()]), &fixture);
    let mut predicated = set(offset, &[1920f32.to_bits()]);
    predicated[0] |= 1;
    state.packet(&predicated, &fixture);
    assert_eq!(state.snapshot(false).values[0], None);
}

fn breadcrumb(queue: agcdrv::agc::target::Queue, base: u64, recorded: u64) -> Vec<u32> {
    use agcdrv::agc::cmd::{DeviceConstants, HostGeneration, packets::HostPackets};
    let constants = DeviceConstants {
        host: HostGeneration::Gfx115, shader_engines: 2, null_pixel_program: 0,
        graphics_tmpring_size: 0, gds: 0, restore_slot: 0, display_slots: 0, interrupts: 0,
        breadcrumbs: base, context_ops: std::array::from_fn(|_| Vec::new().into_boxed_slice()),
        reset_registers: Vec::new().into_boxed_slice(),
    };
    let mut words = vec![0; HostPackets::breadcrumb_dwords(queue) as usize];
    HostPackets::new(&constants).breadcrumb(queue, recorded, &mut words).unwrap();
    words
}

#[test]
fn copied_breadcrumb_associates_actual_work_even_when_the_recording_address_is_payload() {
    use agcdrv::agc::target::Queue;
    let private = 0x2_0000_0000;
    let recorded = 0x5000;
    let mut frame = Frame { breadcrumbs: Some(private), ..Frame::default() };
    let mut fixture = Fixture::default();
    fixture.put(recorded, &[0x410, 0, 0]);
    let mut copied = breadcrumb(Queue::Graphics, private, recorded);
    let actual = 0x1000 + copied.len() as u64 * 4;
    let work = draw();
    copied.extend(&work);
    walk(&mut frame, &mut fixture, 0, QueueId::Graphics, 0x1000, &copied);
    let candidates = frame.command_candidates(recorded);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].address, actual);
    assert_eq!(candidates[0].recorded_at, Some(recorded));
    assert_eq!(candidates[0].command_words, work);
    assert_eq!(fixture.words(recorded, 1), Some(vec![0x410]));
    assert_eq!(frame.command_candidates(actual).len(), 1);
    assert!(frame.command_candidates(recorded + 4).is_empty(), "nearby addresses are not exact associations");
}

#[test]
fn repeated_recording_origin_keeps_all_execution_candidates() {
    use agcdrv::agc::target::Queue;
    let private = 0x2_0000_0000;
    let recorded = 0x5000;
    let mut frame = Frame { breadcrumbs: Some(private), ..Frame::default() };
    let mut fixture = Fixture::default();
    for (batch, address) in [(0, 0x1000), (1, 0x3000)] {
        let mut words = breadcrumb(Queue::Compute, private, recorded);
        words.extend(packet(DISPATCH_DIRECT, &[2, 3, 4, 1]));
        walk(&mut frame, &mut fixture, batch, QueueId::Compute, address, &words);
    }
    let candidates = frame.command_candidates(recorded);
    assert_eq!(candidates.len(), 2);
    assert_eq!(candidates.iter().map(|event| event.batch).collect::<Vec<_>>(), [0, 1]);
    assert_ne!(candidates[0].address, candidates[1].address);
}

#[test]
fn a_release_alone_or_a_corrupted_or_foreign_prefix_is_not_a_driver_breadcrumb() {
    use agcdrv::agc::target::Queue;
    let private = 0x2_0000_0000;
    let recorded = 0x5000;
    let original = breadcrumb(Queue::Graphics, private, recorded);
    assert_eq!(recorded_command(&original, Some(private), false), Some(recorded));
    assert_eq!(recorded_command(&original[original.len() - 8..], Some(private), false), None);
    assert_eq!(recorded_command(&original, Some(private + 0x1000), false), None);
    assert_eq!(recorded_command(&original, None, false), None);
    for word in [1, 3, 8, original.len() - 8 + 1, original.len() - 8 + 3, original.len() - 1] {
        let mut changed = original.clone();
        changed[word] ^= 1;
        assert_eq!(recorded_command(&changed, Some(private), false), None, "corrupted prefix word {word}");
    }
}

#[test]
fn ngg_uses_the_es_address_halves_and_gs_user_data_from_actual_host_state() {
    use agcdrv::amd::defs::gfx115 as g;
    let mut frame = Frame::default();
    let mut fixture = Fixture::default();
    let sh = |offset: u32, value| packet(SET_SH_REG, &[(offset - SI_SH_REG_OFFSET) / 4, value]);
    let mut prefix = sh(g::SPI_SHADER_PGM_LO_GS::OFFSET, 0xdead);
    prefix.extend(sh(g::SPI_SHADER_PGM_LO_ES::OFFSET, 0x1234_5678));
    prefix.extend(sh(g::SPI_SHADER_PGM_HI_ES::OFFSET, 2));
    prefix.extend(sh(g::SPI_SHADER_USER_DATA_GS_0::OFFSET, 0x8899_aabb));
    frame.context_prelude(&fixture, QueueId::Graphics, &prefix);
    walk(&mut frame, &mut fixture, 0, QueueId::Graphics, 0x1000, &draw());
    let event = frame.events.last().unwrap();
    assert_eq!(event.programs[1], 0x1234_5678);
    assert_eq!(event.program_addresses[1], Some(0x212_3456_7800));
    assert_eq!(event.vertex_user_data[0], Some(0x8899_aabb));
    assert_eq!(event.vertex_user_data[1], None);
    assert_eq!(event.program_addresses[0], None, "unobserved PS HI is not invented as zero");
}

#[test]
fn gfx12_ngg_high_half_does_not_assume_the_register_after_the_low_half() {
    use agcdrv::amd::defs::gfx12 as g;
    let mut frame = Frame { gfx12: true, ..Frame::default() };
    let mut fixture = Fixture::default();
    let mut words = packet(SET_SH_REG, &[(g::SPI_SHADER_PGM_LO_ES::OFFSET - SI_SH_REG_OFFSET) / 4, 0x1234_5678]);
    words.extend(packet(SET_SH_REG, &[(g::SPI_SHADER_PGM_HI_ES::OFFSET - SI_SH_REG_OFFSET) / 4, 3]));
    words.extend(draw());
    walk(&mut frame, &mut fixture, 0, QueueId::Graphics, 0x1000, &words);
    assert_eq!(frame.events.last().unwrap().program_addresses[1], Some(0x312_3456_7800));
}
