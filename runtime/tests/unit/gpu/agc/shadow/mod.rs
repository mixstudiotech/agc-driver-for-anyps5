use super::*;
use crate::gpu::state_block::AttributeRing;
use shader::TargetIsa;
use std::collections::HashMap;

/// The address the packets name for the block (4 KiB aligned, above 4 GiB).
const GPU: u64 = 0x0000_00f1_2345_0000;

/// `PKT3(op, count, 0)`.
fn pkt3(op: u32, count: u32) -> u32 {
    0xc000_0000 | count << 16 | op << 8
}

/// A queue's block in plain memory, filled with garbage `new` has to clear.
fn shadow(isa: TargetIsa, memory: &mut Vec<u64>) -> RegisterShadow {
    let generation = Generation::of(isa).unwrap();
    let layout = RegisterShadow::layout(generation);
    *memory = vec![u64::MAX; layout.bytes as usize / 8];
    let range = Range { cpu: memory.as_mut_ptr().cast(), gpu: GPU, bytes: layout.bytes as usize };
    RegisterShadow::new(generation, range).unwrap()
}

/// `ac_build_load_reg` of `ranges` from the bank at `address`.
fn mesa_load(op: u32, address: u64, base: u32, ranges: &[RegisterRange]) -> Vec<u32> {
    let mut words = vec![pkt3(op, 1 + 2 * ranges.len() as u32), address as u32, (address >> 32) as u32];
    for range in ranges {
        words.extend([(range.offset - base) / 4, range.size / 4]);
    }
    words
}

fn mesa_loads(ranges: &ShadowedRanges) -> Vec<u32> {
    let mut words = mesa_load(0x5e, GPU + 0x9000, 0x3_0000, ranges.uconfig);
    words.extend(mesa_load(0x61, GPU + 0x1000, 0x2_8000, ranges.context));
    words.extend(mesa_load(0x5f, GPU, 0xb000, ranges.sh));
    words.extend(mesa_load(0x5f, GPU, 0xb000, ranges.cs_sh));
    words
}

/// `ac_create_shadowing_ib_preamble(info with 8 render backends, GPU, false)` as Mesa writes it,
/// with GCR_CNTL `gcr`, then EVENT_WRITE PIPELINESTAT_START.
fn mesa_preamble(ranges: &ShadowedRanges, gcr: u32) -> Vec<u32> {
    let mut words = vec![
        pkt3(0x46, 0), 0x0f | 4 << 8, // VS_PARTIAL_FLUSH
        pkt3(0x46, 0), 0x24, // VGT_FLUSH
        pkt3(0x46, 2), 0x38 | 1 << 8, 2 << 9 | 0xff << 11, 0, // PIXEL_PIPE_STAT_CONTROL
        pkt3(0x49, 6), 0x28 | 5 << 8 | 1 << 31, 0, 0, 0, 0, 0, 0, // RELEASE_MEM BOTTOM_OF_PIPE_TS, PWS
        pkt3(0x58, 6), 4 << 11 | 1 << 17, 0xffff_ffff, 0x01ff_ffff, 0, 0, 1 << 31, gcr, // ACQUIRE_MEM PWS at the PFP
        pkt3(0x28, 1), 0x8101_8002, 0x8101_8003, // CONTEXT_CONTROL
    ];
    if gcr == 0xc3b1 {
        words.extend(mesa_loads(ranges));
    }
    words.extend([pkt3(0x46, 0), 0x19]);
    words
}

/// PFP_SYNC_ME, then DMA_DATA from `source` to `destination` on the PFP through L2, synced.
fn mesa_copy(destination: u64, source: u64, bytes: u32) -> Vec<u32> {
    vec![
        pkt3(0x42, 0), 0,
        pkt3(0x50, 5), 0xe030_0001, source as u32, (source >> 32) as u32, destination as u32, (destination >> 32) as u32, bytes,
    ]
}

#[test]
fn preamble_is_mesas_shadowing_preamble() {
    let mut memory = Vec::new();
    // GL2_INV, GL2_WB, GLV_INV, GLK_INV, GLI_INV = ALL, and on gfx11.5 GLM_INV, GLM_WB, GL1_INV.
    assert_eq!(shadow(TargetIsa::Gfx115, &mut memory).preamble(), mesa_preamble(ShadowedRanges::of(Generation::of(TargetIsa::Gfx115).unwrap()), 0xc3b1));
    assert_eq!(shadow(TargetIsa::Gfx12, &mut memory).preamble(), mesa_preamble(ShadowedRanges::of(Generation::of(TargetIsa::Gfx12).unwrap()), 0xc181));
}

#[test]
fn reset_copies_the_default_image_back_and_reloads() {
    let mut memory = Vec::new();
    let shadow = shadow(TargetIsa::Gfx115, &mut memory);
    let ranges = ShadowedRanges::of(Generation::of(TargetIsa::Gfx115).unwrap());
    let mut expected = mesa_copy(GPU + 0x9900, GPU + 0x19000 + 0x9900, 0x820);
    expected.extend(mesa_copy(GPU + 0x1000, GPU + 0x19000 + 0x1000, 0xf00));
    expected.extend(mesa_copy(GPU, GPU + 0x19000, 0xa00));
    expected.extend(mesa_loads(ranges));
    assert_eq!(shadow.reset(), expected);
}

#[test]
fn context_ops_copy_between_the_shadow_and_the_save_area() {
    let mut memory = Vec::new();
    let shadow = shadow(TargetIsa::Gfx115, &mut memory);
    let ranges = ShadowedRanges::of(Generation::of(TargetIsa::Gfx115).unwrap());
    let (context, defaults, saved) = (GPU + 0x1000, GPU + 0x19000 + 0x1000, GPU + 0x32000);
    let load = mesa_load(0x61, context, 0x2_8000, ranges.context);
    let expected = |copies: &[(u64, u64)], reload: bool| -> Vec<u32> {
        let mut words: Vec<u32> = copies.iter().flat_map(|&(to, from)| mesa_copy(to, from, 0xf00)).collect();
        if reload {
            words.extend(&load);
        }
        words
    };
    assert_eq!(shadow.context_op(ContextStateOp::Clear), expected(&[(context, defaults)], true));
    assert_eq!(shadow.context_op(ContextStateOp::Push), expected(&[(saved, context)], false));
    assert_eq!(shadow.context_op(ContextStateOp::Pop), expected(&[(context, saved)], true));
    assert_eq!(shadow.context_op(ContextStateOp::PushThenClear), expected(&[(saved, context), (context, defaults)], true));
    assert_eq!(ContextStateOp::from_guest(3), Some(ContextStateOp::PushThenClear));
    assert_eq!(ContextStateOp::from_guest(4), None);
}

/// The SET_*_REG writes of a stream, last value per register, and the opcodes of every packet.
fn writes(words: &[u32]) -> (HashMap<(RegisterBank, u32), u32>, Vec<u32>) {
    let (mut registers, mut opcodes, mut at) = (HashMap::new(), Vec::new(), 0);
    while at < words.len() {
        let dwords = packet_dwords(words[at]).unwrap();
        let opcode = (words[at] >> 8) & 0xff;
        let bank = [RegisterBank::Shader, RegisterBank::Context, RegisterBank::UserConfig].into_iter().find(|bank| bank.set_opcode() == opcode);
        if let Some(bank) = bank {
            for (index, &value) in words[at + 2..at + dwords].iter().enumerate() {
                registers.insert((bank, words[at + 1] + index as u32), value);
            }
        }
        opcodes.push(opcode);
        at += dwords;
    }
    (registers, opcodes)
}

#[test]
fn initialize_writes_the_queue_state_through_the_shadow() {
    let mut memory = Vec::new();
    let shadow = shadow(TargetIsa::Gfx115, &mut memory);
    let ring = AttributeRing::new(0x0000_0080_0000_0000).unwrap();
    // CB_BLEND_RED and CB_BLEND_GREEN, GE_CNTL.
    let defaults = [(RegisterBank::Context, 0x105, 0x11), (RegisterBank::Context, 0x106, 0x22), (RegisterBank::UserConfig, 0x25b, 0x1f81_0080)];
    let words = shadow.initialize(&StateBlockConfig::new(ring), &defaults).unwrap();
    assert!(words.starts_with(shadow.preamble()));
    let (registers, opcodes) = writes(&words);
    assert_eq!(opcodes.iter().filter(|&&opcode| opcode == 0x28).count(), 1, "shadowing stays on");
    // From the queue preamble state: SPI_ATTRIBUTE_RING_BASE, PA_SC_EDGERULE; then the defaults.
    assert_eq!(registers[&(RegisterBank::UserConfig, 0x446)], ring.base_register());
    assert_eq!(registers[&(RegisterBank::Context, 0x8c)], 0xaaaa_aaaa);
    assert_eq!(registers[&(RegisterBank::Context, 0x105)], 0x11);
    assert_eq!(registers[&(RegisterBank::UserConfig, 0x25b)], 0x1f81_0080);
    let mut tail = vec![pkt3(0x69, 2), 0x105, 0x11, 0x22, pkt3(0x79, 1), 0x25b, 0x1f81_0080];
    tail.extend(mesa_copy(GPU + 0x19000 + 0x9900, GPU + 0x9900, 0x820));
    tail.extend(mesa_copy(GPU + 0x19000 + 0x1000, GPU + 0x1000, 0xf00));
    tail.extend(mesa_copy(GPU + 0x19000, GPU, 0xa00));
    tail.extend(mesa_copy(GPU + 0x32000, GPU + 0x1000, 0xf00));
    assert!(words.ends_with(&tail));
    // VGT_INDEX_TYPE is written by every indexed draw and not restored.
    assert!(shadow.initialize(&StateBlockConfig::new(ring), &[(RegisterBank::UserConfig, 0x243, 0)]).is_err());
    let mut gfx12 = Vec::new();
    assert!(self::shadow(TargetIsa::Gfx12, &mut gfx12).initialize(&StateBlockConfig::new(ring), &[]).is_err());
}

#[test]
fn every_register_of_the_default_state_is_restored_across_submissions() {
    use crate::agc::cmd::{DeviceConstants, HostGeneration};

    let consts = DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0x0000_0201_2345_6700,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::default(),
    };
    let ranges = ShadowedRanges::of(Generation::of(TargetIsa::Gfx115).unwrap());
    for version in 0..crate::agc::defaults_data::PUBLIC.len() {
        let lost: Vec<String> = consts
            .graphics_default_state(version)
            .unwrap()
            .into_iter()
            .filter(|&(bank, dword, _)| !ranges.restores(bank, dword))
            .map(|(bank, dword, _)| format!("{bank:?} 0x{:x}", u64::from(BankImage::of(bank).base) + u64::from(dword) * 4))
            .collect();
        assert!(lost.is_empty(), "gfx11.5 SDK version {version}: {lost:?}");
    }
}

#[test]
fn the_tessellation_rings_are_set_and_kept_in_the_default_image() {
    let mut memory = Vec::new();
    let shadow = shadow(TargetIsa::Gfx115, &mut memory);
    use crate::amd::defs::gfx115;

    let uc = |byte: u32| (byte - 0x3_0000) / 4;
    let host = |byte: u32, value: u32| (RegisterBank::UserConfig, uc(byte), value);
    let writes = [
        host(gfx115::VGT_TF_RING_SIZE::OFFSET, 32_767),
        host(gfx115::VGT_HS_OFFCHIP_PARAM::OFFSET, 127),
        host(gfx115::VGT_TF_MEMORY_BASE::OFFSET, 0x5000_0110),
        host(gfx115::VGT_TF_MEMORY_BASE_HI::OFFSET, 0),
    ];
    // Set through the shadow, then stored at the same places in the default image, which a
    // `ResetQueue` copies back.
    let (ring, high) = (uc(gfx115::VGT_TF_RING_SIZE::OFFSET), uc(gfx115::VGT_TF_MEMORY_BASE_HI::OFFSET));
    let mut expected = vec![pkt3(0x79, 3), ring, 32_767, 127, 0x5000_0110, pkt3(0x79, 1), high, 0];
    for &(_, dword, value) in &writes {
        let target = GPU + 0x19000 + 0x9000 + u64::from(dword) * 4;
        expected.extend([pkt3(0x37, 3), 5 << 8 | 1 << 20, target as u32, (target >> 32) as u32, value]);
    }
    assert_eq!(shadow.keep(&writes).unwrap(), expected);
    // VGT_INDEX_TYPE is not restored across submissions, so it cannot be kept.
    assert!(shadow.keep(&[(RegisterBank::UserConfig, 0x243, 0)]).is_err());
}

#[test]
fn the_block_is_cleared_and_read_from_the_shadow() {
    let mut memory = Vec::new();
    let shadow = shadow(TargetIsa::Gfx115, &mut memory);
    assert_eq!(
        RegisterShadow::layout(Generation::of(TargetIsa::Gfx115).unwrap()),
        ShadowLayout { shadow: 0, defaults: 0x19000, saved: 0x32000, compute_saved: 0x33000, bytes: 0x34000 }
    );
    assert!(memory.iter().all(|&word| word == 0));
    // CB_BLEND_RED, at the context bank's 0x414 in the shadow.
    let words = memory.as_mut_ptr().cast::<u32>();
    // SAFETY: inside the block.
    unsafe { words.add((0x1000 + 0x414) / 4).write_volatile(0x3f80_0000) };
    assert_eq!(shadow.read(RegisterBank::Context, 0x105), Some(0x3f80_0000));
    assert_eq!(shadow.read(RegisterBank::UserConfig, 0x3fff), Some(0));
    assert_eq!(shadow.read(RegisterBank::UserConfig, 0x4000), None);
    assert_eq!(shadow.address(), GPU);
    let generation = Generation::of(TargetIsa::Gfx115).unwrap();
    let small = Range { cpu: memory.as_mut_ptr().cast(), gpu: GPU, bytes: 0x32000 };
    assert!(RegisterShadow::new(generation, small).is_err());
    let misaligned = Range { cpu: memory.as_mut_ptr().cast(), gpu: GPU + 0x100, bytes: memory.len() * 8 };
    assert!(RegisterShadow::new(generation, misaligned).is_err());
}

/// The packets around a dispatch of the driver's in a title's stream: every one a graphics
/// queue packet of whole length, the compute registers saved before and loaded back after.
#[test]
fn a_driver_dispatch_is_framed_by_a_save_and_a_reload_of_the_compute_registers() {
    use crate::agc::cmd::HostGeneration;
    use crate::agc::diag::validate::Validator;
    use crate::agc::target::Queue;

    let mut memory = Vec::new();
    let shadow = shadow(TargetIsa::Gfx115, &mut memory);
    let layout = RegisterShadow::layout(Generation::of(TargetIsa::Gfx115).unwrap());
    let [before, after] = shadow.driver_dispatch();
    let validator = Validator::new(HostGeneration::Gfx115);
    for words in [before, after] {
        let findings = validator.validate_fragment(words, Queue::Graphics);
        assert!(findings.is_empty(), "{}", findings.iter().map(ToString::to_string).collect::<Vec<_>>().join("; "));
    }
    let ranges = ShadowedRanges::of(Generation::of(TargetIsa::Gfx115).unwrap());
    let span = ranges.compute_span();
    assert!(span.start % 32 == 0 && span.len() % 32 == 0 && u64::from(span.end) <= ShadowLayout::COMPUTE_BYTES);
    let (image, saved) = (GPU + u64::from(span.start), GPU + layout.compute_saved + u64::from(span.start));
    // The save is the last thing before the dispatch, the restore and the reload the last after.
    assert!(before.ends_with(&mesa_copy(saved, image, span.len() as u32)));
    let mut tail = mesa_copy(image, saved, span.len() as u32);
    tail.extend(mesa_load(0x5f, GPU, 0xb000, ranges.cs_sh));
    assert!(after.ends_with(&tail));
    println!("before: {before:08x?}\nafter: {after:08x?}");
}
