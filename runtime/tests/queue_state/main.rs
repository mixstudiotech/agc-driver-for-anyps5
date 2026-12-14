//! Word-level checks of the WP3 queue state. The memory here is ordinary CPU storage.

use agcdrv::agc::cmd::{
    packets::HostPackets,
    regs::{Converted, RegisterConverter},
    CpParameter, DeviceConstants, HostGeneration, RESTORE_SLOT_DWORDS,
};
use agcdrv::agc::target::{Notice, Op, Queue};
use agcdrv::agc::{defaults_data, header, ShaderRegister};
use agcdrv::amd::defs::{
    cp_gfx11::{mec, pfp},
    gfx10, gfx115,
    host_map::{Bank, Class},
    pkt3,
};
use agcdrv::gpu::agc::{
    arena::Range,
    packet_dwords,
    queue::{
        restore::RestoreSlots,
        state::{ComputeQueueState, GraphicsStateBlock},
    },
    shadow::{ContextStateOp, ShadowLayout},
    Generation, NOP_PAD,
};
use agcdrv::gpu::packets::{event, gcr, SHADER_TYPE_COMPUTE};
use agcdrv::gpu::regs as host;
use agcdrv::gpu::state_block::{AttributeRing, StateBlockConfig};
use agcdrv::ir::RegisterBank;

const SHADOW: u64 = 0x0000_0020_1000_0000;
const SLOT: u64 = 0x0000_0020_2000_0000;
const NULL_PS: u64 = 0x0000_21ab_3456_7800;
const TMPRING: u32 = 0x1001;
const LATEST: usize = defaults_data::PUBLIC.len() - 1;
const CONTEXT_PUSH: u32 = 1 << 10;

struct State {
    block: GraphicsStateBlock,
    consts: DeviceConstants,
    shadow: Vec<u64>,
    slot: Box<[u32; RESTORE_SLOT_DWORDS as usize]>,
}

impl State {
    fn new() -> Self {
        Self::for_gpu(agcdrv::gpu::target::GpuProperties::GFX1151)
    }

    fn for_gpu(gpu: agcdrv::gpu::target::GpuProperties) -> Self {
        let generation = Generation::of(match gpu.host {
            HostGeneration::Gfx115 => shader::TargetIsa::Gfx115,
            HostGeneration::Gfx12 => shader::TargetIsa::Gfx12,
        }).unwrap();
        let bytes = GraphicsStateBlock::layout(generation).bytes as usize;
        let mut shadow = vec![u64::MAX; bytes.div_ceil(8)];
        let shadow_range = Range {
            cpu: shadow.as_mut_ptr().cast(),
            gpu: SHADOW,
            bytes,
        };
        let mut slot = Box::new([u32::MAX; RESTORE_SLOT_DWORDS as usize]);
        let slot_range = Range {
            cpu: slot.as_mut_ptr().cast(),
            gpu: SLOT,
            bytes: RestoreSlots::BYTES,
        };
        // SAFETY: the test owns both mappings and keeps the allocations with the block.
        let config = StateBlockConfig::for_gpu(gpu, 0x2040000000).unwrap();
        let block = unsafe { GraphicsStateBlock::for_gpu(generation, shadow_range, slot_range, &config) }.unwrap();
        let (context_ops, reset_registers) = DeviceConstants::shadow_sequences(block.shadow());
        let consts = DeviceConstants {
            host: gpu.host,
            shader_engines: gpu.shader_engines,
            null_pixel_program: NULL_PS,
            graphics_tmpring_size: TMPRING,
            gds: 0,
            restore_slot: block.restore_slot().address(),
            display_slots: 0,
            interrupts: 0,
            breadcrumbs: 0,
            context_ops,
            reset_registers,
        };
        // SAFETY: the box owns the mapped words and there is no GPU using them.
        unsafe { block.restore_slot().initialize(&consts) }.unwrap();
        Self {
            block,
            consts,
            shadow,
            slot,
        }
    }

    fn reset(&self, operation: u32) -> Vec<u32> {
        let packets = HostPackets::new(&self.consts);
        let op = Op::Notice(Notice::ResetQueue { operation, state: 0 });
        let mut words = vec![0; packets.size(&op, Queue::Graphics).unwrap() as usize];
        packets.write(&op, Queue::Graphics, &mut words).unwrap();
        words
    }

    fn config() -> StateBlockConfig {
        StateBlockConfig::new(AttributeRing::new(0x0000_0020_4000_0000).unwrap())
    }
}

fn opcode(packet: &[u32]) -> u32 {
    (packet[0] >> 8) & 0xff
}

fn packets(mut words: &[u32]) -> impl Iterator<Item = &[u32]> {
    std::iter::from_fn(move || {
        let dwords = packet_dwords(*words.first()?).unwrap();
        let (packet, tail) = words.split_at(dwords);
        words = tail;
        Some(packet)
    })
}

fn address(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | u64::from(hi) << 32
}

fn flag_write(packet: &[u32], flag: u64, value: u32) {
    use pfp::WRITE_DATA as W;
    assert_eq!(packet.len(), 5);
    assert_eq!(packet[0], header(W::OPCODE, 5, 0).unwrap());
    assert_eq!(W::DST_SEL.get(packet), W::enums::dst_sel::MEMORY);
    assert_eq!(W::WR_CONFIRM.get(packet), 1);
    assert_eq!(address(packet[2], packet[3]), flag);
    assert_eq!(packet[4], value);
}

#[test]
fn context_pushed_flag() {
    use ContextStateOp::*;
    let state = State::new();
    let layout = GraphicsStateBlock::layout(Generation::of(shader::TargetIsa::Gfx115).unwrap());
    let offset = layout.pushed().unwrap();
    let flag = state.block.shadow().pushed_address().unwrap();
    assert_eq!(flag, SHADOW + offset);
    assert!(offset >= layout.compute_saved + ShadowLayout::COMPUTE_BYTES);
    assert_eq!(state.shadow[offset as usize / 8] as u32, 0);
    let sequence = |op: ContextStateOp| &state.consts.context_ops[op as usize];
    for (op, value) in [(Push, 1), (Pop, 0)] {
        flag_write(packets(sequence(op)).last().unwrap(), flag, value);
    }
    assert_eq!(
        sequence(PushThenClear).as_ref(),
        [sequence(Push).as_ref(), sequence(Clear).as_ref()].concat()
    );
    assert!(!packets(sequence(Clear)).any(|packet| opcode(packet) == pfp::WRITE_DATA::OPCODE));
    let shadow = state.block.shadow();
    let reset_flag = &shadow.reset_with_pushed()[shadow.reset().len()..];
    flag_write(reset_flag, flag, 0);

    let words = state.reset(CONTEXT_PUSH);
    let mut reset = packets(&words);
    assert_eq!(opcode(reset.next().unwrap()), pfp::PFP_SYNC_ME::OPCODE);
    let cond = reset.next().unwrap();
    assert_eq!(opcode(cond), pfp::COND_EXEC::OPCODE);
    assert_eq!(address(cond[1], cond[2]), flag);
    assert_eq!(pfp::COND_EXEC::EXEC_COUNT.get(cond) as usize, sequence(Pop).len());
    assert_eq!(&words[7..], sequence(Pop).as_ref());
}

#[test]
fn graphics_replay_calls_the_slot_before_starting_statistics() {
    let state = State::new();
    let old = state.block.shadow().preamble();
    let split = old.len() - 2; // Non-sample EVENT_WRITE, just the event control.
    // The preamble entry restores registers only; the replay leads the main IB (D85).
    assert_eq!(state.block.preamble(), &old[..split]);
    let tail = packets(state.block.replay()).collect::<Vec<_>>();
    assert_eq!(tail.len(), 3);
    assert_eq!(tail[0], [header(pfp::PFP_SYNC_ME::OPCODE, 2, 0).unwrap(), 0]);
    let call = tail[1];
    assert_eq!(call[0], header(pfp::INDIRECT_BUFFER::OPCODE, 4, 0).unwrap());
    assert_eq!(address(call[1], call[2]), SLOT);
    assert_eq!(call[3], RESTORE_SLOT_DWORDS, "CHAIN and VALID are clear");
    assert_eq!(tail[2], &old[split..]);
    assert_eq!(
        pfp::EVENT_WRITE::EVENT_TYPE.get(tail[2]),
        event::PIPELINESTAT_START
    );
}

#[test]
fn restore_slot_contains_only_executable_parameter_packets() {
    use CpParameter::*;
    let state = State::new();
    let words = state.slot.as_slice();
    let index_type = (gfx115::VGT_INDEX_TYPE::OFFSET / 4 - RegisterBank::UserConfig.base())
        | pfp::SET_UCONFIG_REG_INDEX::INDEX.field.put(2);
    let expected: [(CpParameter, u32, u32, &[u32]); 7] = [
        (IndexBase, pfp::INDEX_BASE::OPCODE, 0, &[0, 0]),
        (IndexCount, pfp::INDEX_BUFFER_SIZE::OPCODE, 0, &[0]),
        (IndexType, pfp::SET_UCONFIG_REG_INDEX::OPCODE, 0, &[index_type, 0]),
        (Instances, pfp::NUM_INSTANCES::OPCODE, 0, &[1]),
        (DrawBase, pfp::SET_BASE::OPCODE, 0, &[1, 0, 0]),
        (
            DispatchBase,
            pfp::SET_BASE::OPCODE,
            SHADER_TYPE_COMPUTE,
            &[1, 0, 0],
        ),
        (Predication, pfp::SET_PREDICATION::OPCODE, 0, &[0, 0, 0]),
    ];
    for (parameter, opcode, flags, body) in expected {
        let at = parameter.offset() as usize;
        assert_eq!(
            words[at],
            header(opcode, parameter.dwords(), flags).unwrap(),
            "{parameter:?}"
        );
        assert_eq!(
            &words[at + 1..at + parameter.dwords() as usize],
            body,
            "{parameter:?}"
        );
    }
    assert_eq!(&words[22..], &[NOP_PAD; 2]);
}

#[test]
fn graphics_defaults_leave_sx_neutral_for_every_mrt() {
    let state = State::new();
    let defaults = state.consts.graphics_default_state(LATEST).unwrap();
    let first = (agcdrv::amd::defs::gfx115::SX_MRT0_BLEND_OPT::OFFSET - 0x28000) / 4;
    for mrt in 0..8 {
        assert_eq!(defaults.iter().find_map(|&(bank, dword, value)| {
            (bank == RegisterBank::Context && dword == first + mrt).then_some(value)
        }), Some(agcdrv::gpu::agc::fields::SX_BLEND_NO_OPT));
    }
}

#[test]
fn sdk_defaults_use_the_recording_map_and_survive_the_preamble() {
    let state = State::new();
    let defaults = state.consts.graphics_default_state(LATEST).unwrap();
    for &(bank, dword, _) in &defaults {
        assert!(state.block.shadow().restores(bank, dword), "{bank:?} {dword:#x}");
    }
    let value = |register: host::HostRegister| {
        defaults.iter().find_map(|&(bank, dword, value)| {
            (bank == register.bank && dword == register.dword).then_some(value)
        })
    };
    assert_eq!(value(host::SPI_SHADER_PGM_LO_PS), Some((NULL_PS >> 8) as u32));
    assert_eq!(value(host::SPI_SHADER_PGM_HI_PS), Some((NULL_PS >> 40) as u32));
    assert_eq!(value(host::SPI_TMPRING_SIZE), Some(TMPRING));
    assert_eq!(value(host::GE_MULTI_PRIM_IB_RESET_EN), Some(4));
    assert_eq!(value(host::VGT_GS_OUT_PRIM_TYPE), Some(2));

    // The SDK's DRIVER entries can never override any of the host baseline values.
    let baseline = state.consts.host.graphics_baseline();
    let map = state.consts.host.register_map();
    for (bank, registers) in [Bank::Context, Bank::Shader, Bank::UserConfig, Bank::UserConfig]
        .into_iter()
        .zip(&defaults_data::PUBLIC[LATEST].banks)
    {
        let Some(registers) = registers else { continue };
        for &(dword, _) in registers.registers {
            let Some(entry) = map
                .get(bank, dword)
                .filter(|entry| entry.class() == Class::Driver)
            else {
                continue;
            };
            let target = entry.host();
            let bank = match target.bank {
                Bank::Context => RegisterBank::Context,
                Bank::Shader => RegisterBank::Shader,
                Bank::UserConfig => RegisterBank::UserConfig,
            };
            let target_value = |writes: &[(RegisterBank, u32, u32)]| {
                writes
                    .iter()
                    .find(|write| (write.0, write.1) == (bank, u32::from(target.dword)))
                    .map(|&(_, _, value)| value)
            };
            assert_eq!(
                target_value(&defaults),
                baseline.get(&(bank, u32::from(target.dword))).copied(),
                "guest DRIVER {bank:?} {dword:#x}"
            );
        }
    }

    let first = state
        .block
        .first_batch(&State::config(), &state.consts, LATEST)
        .unwrap();
    assert!(!packets(&first).any(|packet| opcode(packet) == pfp::CONTEXT_CONTROL::OPCODE));

    // The device test relies on this readable uconfig register accepting ordinary guest SETs.
    let border = host::TA_CS_BC_BASE_ADDR;
    assert_eq!(
        RegisterConverter::new(&state.consts)
            .convert(
                border.bank,
                gfx10::TA_CS_BC_BASE_ADDR::OFFSET / 4 - border.bank.base(),
                0x0012_3456
            )
            .unwrap(),
        Converted::Write {
            bank: border.bank,
            dword: border.dword,
            value: 0x0012_3456,
            index: 0
        },
    );
}

#[test]
fn graphics_queue_keeps_compute_scratch_through_reset() {
    let state = State::new();
    let compute = 0x0000_abbc_1234_5600;
    let words = state.block.keep_scratch(0x0000_1256_3456_7800, compute).unwrap();
    let reg = host::COMPUTE_DISPATCH_SCRATCH_BASE_LO.dword;
    let packets = packets(&words).collect::<Vec<_>>();
    assert!(packets.iter().any(|p| p[0] == header(pkt3::SET_SH_REG, 4, 0).unwrap() &&
        p[1..] == [reg, (compute >> 8) as u32, (compute >> 40) as u32]));
    let layout = GraphicsStateBlock::layout(Generation::of(shader::TargetIsa::Gfx115).unwrap());
    let addr = SHADOW + layout.defaults + u64::from(agcdrv::amd::defs::sid::SI_SHADOWED_SH_REG_OFFSET) + u64::from(reg) * 4;
    let last = packets.len();
    flag_write(packets[last - 2], addr, (compute >> 8) as u32);
    flag_write(packets[last - 1], addr + 4, (compute >> 40) as u32);
}

#[test]
fn tessellation_keep_stores_the_converted_value_in_both_images() {
    let state = State::new();
    let bank = RegisterBank::UserConfig;
    let pairs = [
        ShaderRegister {
            offset: gfx10::VGT_TF_RING_SIZE::OFFSET / 4 - bank.base(),
            value: 65_534,
        },
        ShaderRegister {
            offset: gfx10::VGT_HS_OFFCHIP_PARAM::OFFSET / 4 - bank.base(),
            value: 0xff,
        },
    ];
    let words = state.block.keep(&state.consts, &pairs).unwrap();
    let packets = packets(&words).collect::<Vec<_>>();
    let first = host::VGT_TF_RING_SIZE.dword;
    assert_eq!(
        packets[0],
        [header(pkt3::SET_UCONFIG_REG, 4, 0).unwrap(), first, 32_767, 127]
    );
    let layout = GraphicsStateBlock::layout(Generation::of(shader::TargetIsa::Gfx115).unwrap());
    let defaults =
        SHADOW + layout.defaults + u64::from(agcdrv::amd::defs::sid::SI_SHADOWED_UCONFIG_REG_OFFSET);
    flag_write(packets[1], defaults + u64::from(first) * 4, 32_767);
    flag_write(packets[2], defaults + u64::from(first + 1) * 4, 127);
    assert_eq!(packets.len(), 3);
}

#[test]
fn compute_preamble_programs_only_driver_constants_and_barriers() {
    let scratch = 0x0000_2131_aabb_0000;
    let state = ComputeQueueState::new(&State::config(), HostGeneration::Gfx115, scratch).unwrap();
    let preamble = packets(state.preamble()).collect::<Vec<_>>();
    assert_eq!(preamble.len(), 6);
    for (packet, (register, values)) in preamble[..4].iter().zip([
        (
            host::COMPUTE_DISPATCH_SCRATCH_BASE_LO,
            &[(scratch >> 8) as u32, (scratch >> 40) as u32][..],
        ),
        (host::COMPUTE_STATIC_THREAD_MGMT_SE0, &[u32::MAX; 2]),
        (host::COMPUTE_STATIC_THREAD_MGMT_SE2, &[0; 2]),
        (host::COMPUTE_STATIC_THREAD_MGMT_SE4, &[0; 4]),
    ]) {
        assert_eq!(opcode(packet), pkt3::SET_SH_REG);
        assert_eq!(packet[1], register.dword);
        assert_eq!(&packet[2..], values);
    }
    assert_eq!(opcode(preamble[4]), mec::EVENT_WRITE::OPCODE);
    assert_eq!(
        mec::EVENT_WRITE::EVENT_TYPE.get(preamble[4]),
        event::CS_PARTIAL_FLUSH
    );
    assert_eq!(mec::EVENT_WRITE::OFFLOAD_ENABLE.get(preamble[4]), 1);
    assert_eq!(opcode(preamble[5]), mec::ACQUIRE_MEM::OPCODE);
    assert_eq!(preamble[5][7], gcr::INVALIDATE_ALL);
    assert!(packets(state.first_batch()).any(|packet| {
        opcode(packet) == pkt3::SET_SH_REG && packet[1..] == [host::COMPUTE_PGM_RSRC3.dword, 0]
    }));
}

#[test]
fn navi48_queues_use_all_four_engines_and_keep_ge_rings_together() {
    use agcdrv::gpu::{state_block::RingLayout, target::GpuProperties};
    let gpu = GpuProperties {
        host: HostGeneration::Gfx12,
        shader_engines: 4,
        render_backend_mask: 0xffff,
        compute_masks: [0x003f00ff, 0x00fc00ff, 0x003f00ff, 0x003f00ff, 0, 0, 0, 0],
        gb_addr_config: 0x08200545,
    };
    let state = State::for_gpu(gpu);
    let config = StateBlockConfig::for_gpu(gpu, 0x2040000000).unwrap();
    let layout = RingLayout::new(&gpu).unwrap();
    assert_eq!(layout.position_offset, 0x580000);
    assert_eq!(layout.primitive_offset, 0x980000);
    assert_eq!(layout.bytes, 0xa80000);
    assert_eq!(config.attribute_ring.total_bytes(), layout.position_offset);
    let graphics = state.block.first_batch(&config, &state.consts, LATEST).unwrap();
    let preamble = state.block.preamble();
    let restore: Vec<_> = packets(preamble).collect();
    assert!(restore.iter().all(|packet| !matches!(opcode(packet), 0x5e | 0x5f | 0x61)));
    // Every startup SET must populate the reset image at the correct bank offset.
    let startup: Vec<_> = packets(&graphics).collect();
    // On GFX12, startup must zero-load all shadowed ranges before writing non-zero defaults.
    let first_set = startup.iter().position(|p| matches!(opcode(p), 0x69 | 0x76 | 0x79)).unwrap();
    let zero_loads: Vec<_> = startup[..first_set].iter().filter(|p| matches!(opcode(p), 0x63 | 0x64 | 0x9f)).collect();
    assert!(!zero_loads.is_empty(), "GFX12 startup must zero-load shadowed banks before SETs");
    let mut checked = 0;
    for pair in startup.windows(2) {
        let base = match opcode(pair[0]) {
            0x69 => 0x1000,
            0x76 => 0,
            0x79 => 0x9000,
            _ => continue,
        };
        assert_eq!(opcode(pair[1]), 0x37);
        let saved = address(pair[1][2], pair[1][3]);
        assert_eq!(saved, SHADOW + ShadowLayout::IMAGE_BYTES + base + u64::from(pair[0][1])*4);
        assert_eq!(pair[0][2..], pair[1][4..]);
        checked += 1;
    }
    assert!(checked > 50);
    for (offset, value) in [(0x07, 0x7ff), (0x88, 0x007f_0bff), (0x108, 0xbff)] {
        let actual = startup.iter()
            .filter(|p| opcode(p) == 0x76 && p[1] <= offset)
            .filter_map(|p| p.get(2 + (offset - p[1]) as usize))
            .next_back();
        assert_eq!(actual, Some(&value), "GFX12 SH {offset:#x}");
    }
    for (offset, value) in [
        (0x08c, 0xaa99_aaaa),
        (0x0f4, 0),
        (0x0fc, 0),
        (0x20e, 0x78),
        (0x212, 0),
        (0x2e5, 0),
        (0x311, 0x19fc_0123),
        (0x31c, 0x0900_0004),
    ] {
        let actual = startup.iter()
            .filter(|p| opcode(p) == 0x69 && p[1] <= offset)
            .filter_map(|p| p.get(2 + (offset - p[1]) as usize))
            .next_back();
        assert_eq!(actual, Some(&value), "GFX12 CX {offset:#x}");
    }
    let pushed = state.block.shadow().context_op(ContextStateOp::Push);
    for packet in packets(pushed).filter(|p| opcode(p) == 0x40) {
        assert!((0xa000..0xa400).contains(&packet[2]));
        let saved = address(packet[4], packet[5]);
        assert_eq!(saved, SHADOW + 2 * ShadowLayout::IMAGE_BYTES + u64::from(packet[2] - 0xa000) * 4);
    }
    assert!(packets(pushed).filter(|p| opcode(p) == 0x40).count() > 100);
    let last = restore.len() - 1;
    assert_eq!(restore[last - 1], &[0xc0047900, 0x444, 0x12355123, 0x1544d, 0x204000, 0x20015]);
    assert_eq!(restore[last], &[0xc0047900, 0x268, 0x204058, 8192, 0x204098, 0x0c6e07fe]);
    assert!(restore[..last - 1].iter().any(|p| opcode(p) == 0x58 && p[6] == 0x80000000));
    let shadow = state.block.shadow();
    let reset = shadow.reset();
    assert_eq!(state.reset(7), shadow.reset_with_pushed());
    for mask in 1..=7 {
        let words = state.reset(mask);
        let mut seen = 0;
        for p in packets(&words) {
            match opcode(p) {
                0x64 => seen |= 4,
                0x9f => seen |= 1,
                0x63 => seen |= 2,
                0x37 => assert_ne!(mask & 1, 0),
                0x42 => {}
                op => panic!("unexpected bank reset {op:#x}"),
            }
        }
        assert_eq!(seen, mask);
    }
    let host = HostPackets::new(&state.consts);
    let op = Op::Notice(Notice::ResetQueue { operation: 2, state: 0 });
    let mut cs = vec![0; host.size(&op, Queue::Compute).unwrap() as usize];
    host.write(&op, Queue::Compute, &mut cs).unwrap();
    let cs_expected: Vec<_> = packets(reset).filter(|p| opcode(p) == 0x63 && p[0] & 2 != 0).flatten().copied().collect();
    assert!(!cs_expected.is_empty());
    assert_eq!(cs, cs_expected);
    for packet in packets(reset) {
        let base = match opcode(packet) {
            0x42 => continue, // PFP_SYNC_ME
            0x64 => {
                for reg in (0x268..0x26c).chain(0x444..0x448) {
                    assert!(!(packet[3]..packet[3] + packet[4]).contains(&reg));
                }
                0x9000
            }
            0x9f => {
                assert!((1..=8).contains(&packet[4]));
                0x1000
            }
            0x63 => {
                assert_eq!(packet[0] & 2 != 0, packet[3] >= 0x200);
                0
            }
            op => panic!("unexpected gfx12 reset opcode {op:#x}"),
        };
        assert_eq!(packet.len(), 5);
        assert_eq!(address(packet[1], packet[2]), SHADOW + ShadowLayout::IMAGE_BYTES + base + u64::from(packet[3])*4);
    }
    let other = StateBlockConfig::for_gpu(gpu, 0x2060000000).unwrap();
    assert!(state.block.first_batch(&other, &state.consts, LATEST).is_err());
    if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
        println!("RINGS {preamble:?}");
        println!("DEFAULTS {graphics:?}");
        println!("PUSH {pushed:?}");
        println!("RESET {reset:?}");
        println!("POP {:?}", shadow.context_op(ContextStateOp::Pop));
        println!("CLEAR {:?}", shadow.context_op(ContextStateOp::Clear));
        let [save, restore] = shadow.driver_dispatch();
        println!("CS_SAVE {save:?}");
        println!("CS_RESTORE {restore:?}");
    }
    assert!(packets(state.block.preamble()).any(|p| opcode(p) == 0x46 && p[2..] == [0xffff << 11 | 0x400, 0]));
    let compute = ComputeQueueState::new(&config, gpu.host, 0x2012345600).unwrap();
    for stream in [graphics.as_slice(), compute.first_batch(), compute.preamble()] {
        assert!(packets(stream).any(|p| opcode(p) == 0x76 && p[1..] == [0x216, 0x003f00ff, 0x00fc00ff]));
        assert!(packets(stream).any(|p| opcode(p) == 0x76 && p[1..] == [0x219, 0x003f00ff, 0x003f00ff]));
        assert!(packets(stream).any(|p| opcode(p) == 0x58 && p[7] == 0xc181));
    }
    assert!(ComputeQueueState::new(&config, HostGeneration::Gfx115, 0x10000).is_err());
    assert!(RingLayout::new(&GpuProperties {shader_engines: 2, ..gpu}).is_err());
}
