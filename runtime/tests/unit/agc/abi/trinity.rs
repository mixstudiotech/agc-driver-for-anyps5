//! Test the real public ABI in fresh processes. Never open the device or
//! mutate the SDK version or cached mode of unrelated tests.
use super::*;
use crate::agc::cmd::{
    regs::{Converted, RegisterConverter, RunWriter},
    tables::{TableConverter, TableMemory},
    DeviceConstants, HostGeneration,
};
use crate::gpu::agc::surface::RenderedImages;
use crate::ir::RegisterBank::{self, Context, UserConfig};
use std::process::Command;
use std::sync::Mutex;

#[derive(Default)]
struct Memory(Mutex<Vec<ShaderRegister>>);

impl TableMemory for Memory {
    fn store_pairs(&self, pairs: &[ShaderRegister]) -> crate::Result<u64> {
        let mut stored = self.0.lock().unwrap();
        let address = 0x1000_0000 + stored.len() as u64 * 8;
        stored.extend_from_slice(pairs);
        Ok(address)
    }
}

fn verify_registers(host: HostGeneration, enabled: bool) {
    let newer = host == HostGeneration::Gfx12;
    let constants = DeviceConstants {
        host,
        shader_engines: if newer { 4 } else { 2 },
        null_pixel_program: 0x12_3456_7800,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::new([]),
    };
    let convert = RegisterConverter::new(&constants);
    let direct = RunWriter::new(&constants);
    let images = RenderedImages::for_host(host);
    let memory = Memory::default();
    let tables = TableConverter::new(&constants, &memory, &images);
    let check = |bank: RegisterBank, offset, value, target, translated| {
        if !enabled {
            assert!(convert.convert(bank, offset, value).is_err());
            return;
        }
        let mut set = [0; 3];
        direct.single(bank, offset, value, &mut set).unwrap();
        assert_eq!(&set[1..], &[target, translated]);
        let guest = ShaderRegister { offset, value };
        let mut load = vec![0; tables.size(bank) as usize];
        // SAFETY: this single initialized pair remains live and read-only.
        unsafe { tables.write(bank, std::ptr::addr_of!(guest) as u64, 1, &mut load) }.unwrap();
        let index = ((load[1] - 0x1000_0000) / 8) as usize;
        let stored = memory.0.lock().unwrap()[index];
        assert_eq!([stored.offset, stored.value], [target, translated]);
        if std::env::var_os("APS5_GFX12_PROOF_TRACE").is_some() {
            println!(
                "VRS {host:?} {bank:?} {offset} {value} {} {} {} {}",
                set[1], set[2], stored.offset, stored.value
            );
        }
    };
    for center in [0, 0x89ab_cdef].into_iter().chain((0..32).map(|bit| 1u32 << bit)) {
        check(Context, 0x18, center, if newer { 0x1a } else { 0x18 }, center);
    }
    for mode in 0..4 {
        check(
            Context,
            0x1b7,
            mode,
            if newer { 0x1b9 } else { 0x1b7 },
            if newer { mode | 4 } else { mode },
        );
    }
    for word in [0, 0x2000, 0x68d1, 0x4000]
        .into_iter()
        .chain((0..12).map(|bit| 1u32 << bit))
    {
        check(
            Context,
            0x212,
            word,
            0x212,
            if newer { word | (word & 0x2000) << 2 } else { word },
        );
    }
    for (word, rate) in [(0, 0), (1, 1), (16, 16), (17, 17), (3, 18), (51, 2)] {
        check(UserConfig, 0x263, word, 0x263, rate);
    }
    if enabled {
        for word in 0..32 {
            check(
                Context,
                0x2a6,
                word,
                if newer { 0x2a8 } else { 0x2a6 },
                (word & 0x1a) | 0x40,
            );
        }
    }
    for (bank, offset, value) in [
        (Context, 0x1b7, 4),
        (Context, 0x212, 5),
        (Context, 0x212, 0x8000),
        (UserConfig, 0x263, 2),
    ] {
        assert!(convert.convert(bank, offset, value).is_err());
    }
    assert_eq!(convert.convert(Context, 0xdb, 0x2000).unwrap(), Converted::Discard);
    assert_eq!(convert.convert(UserConfig, 0xa2, 17).unwrap(), Converted::Discard);
    let state = constants.graphics_default_state(13).unwrap();
    if enabled {
        let bit = if newer { 0xa000 } else { 0x2000 };
        assert!(state.contains(&(Context, 0x212, bit)));
        assert!(state.contains(&(UserConfig, 0x263, 0)));
    }
    let payload = if newer { 0x2a8 } else { 0x2a6 };
    assert!(state.contains(&(Context, payload, if enabled { 0x40 } else { 0 })));
    // Make sure the new defaults also reach the real initial queue stream.
    // No GPU allocation, WDDM connection or submission is involved.
    use crate::gpu::{
        agc::{arena::Range, shadow::RegisterShadow, Generation},
        state_block::StateBlockConfig,
        target::GpuProperties,
    };
    let gpu = if newer {
        GpuProperties {
            host,
            shader_engines: 4,
            render_backend_mask: 0xffff,
            compute_masks: [0x003f00ff, 0x00fc00ff, 0x003f00ff, 0x003f00ff, 0, 0, 0, 0],
            gb_addr_config: 0x08200545,
        }
    } else {
        GpuProperties::GFX1151
    };
    let generation = Generation::of(if newer {
        shader::TargetIsa::Gfx12
    } else {
        shader::TargetIsa::Gfx115
    })
    .unwrap();
    let bytes = RegisterShadow::direct_layout(generation).bytes as usize;
    let mut shadow = vec![0u64; bytes.div_ceil(8)];
    let range = Range {
        cpu: shadow.as_mut_ptr().cast(),
        gpu: 0x2080000000,
        bytes,
    };
    let config = StateBlockConfig::for_gpu(gpu, 0x2040000000).unwrap();
    let block = RegisterShadow::direct(generation, range, gpu.render_backend_mask, newer.then_some(&config)).unwrap();
    assert!(!block.initial_state(&config, &state).unwrap().is_empty());
}

#[test]
fn sdk_mode_and_registers() {
    let Ok(mode) = std::env::var("APS5_TEST_VRS_CHILD") else {
        for mode in ["0", "1"] {
            let result = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "agc::abi::misc::trinity_tests::sdk_mode_and_registers",
                    "--nocapture",
                ])
                .env("APS5_TEST_VRS_CHILD", mode)
                .env("APS5_AGC_TRINITY", mode)
                .output()
                .unwrap();
            let output = String::from_utf8_lossy(&result.stdout);
            print!("{output}");
            assert!(
                result.status.success() && output.contains("1 passed"),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        return;
    };
    let requested = mode == "1";
    for version in [10, 11, 12, 13] {
        SDK_VERSION.store(version, Ordering::Release);
        let enabled = requested && matches!(version, 11 | 13);
        let mut flags = [true, !enabled, true];
        // SAFETY: flags has room for the output byte and both adjacent canaries.
        assert_eq!(unsafe { sceAgcGetIsTrinityMode(&mut flags[1]) }, 0);
        assert_eq!(flags, [true, enabled, true]);
        // SAFETY: ABI defaults are process-lifetime tables for supported versions.
        let table = unsafe { &*sceAgcGetRegisterDefaults2(version).cast::<RegisterDefaults>() };
        for (index, bank) in PUBLIC[version as usize].banks.iter().enumerate() {
            let Some(bank) = bank else { continue };
            for (pointer, &at) in bank.pointers.iter().enumerate() {
                let (offset, value) = bank.registers[usize::from(at)];
                let target = match (enabled, index, pointer) {
                    (true, 0, 15) => 0x18,
                    (true, 0, 25) => 0x212,
                    (true, 0, 48) => 0x1b7,
                    (true, 2, 8) => 0x263,
                    _ => offset,
                };
                // SAFETY: the pointer list above is exactly this bank's ABI length.
                let pair = unsafe { **table.tables[index].add(pointer) };
                assert_eq!([pair.offset, pair.value], [target, value]);
            }
        }
    }
    for host in [HostGeneration::Gfx115, HostGeneration::Gfx12] {
        verify_registers(host, requested);
    }
}
