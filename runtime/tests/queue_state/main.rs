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
        let generation = Generation::of(shader::TargetIsa::Gfx115).unwrap();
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
        let block = unsafe { GraphicsStateBlock::new(generation, shadow_range, slot_range) }.unwrap();
        let (context_ops, reset_registers) = DeviceConstants::shadow_sequences(block.shadow());
        let consts = DeviceConstants {
            host: HostGeneration::Gfx115,
            shader_engines: 2,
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
