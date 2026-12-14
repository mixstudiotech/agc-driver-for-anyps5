//! The PS5's flat address apertures (`shader::lowering::apertures`): a flat store whose address
//! names the LDS or the private segment by its high half, on hosts that have no such apertures.

use shader::ir::{Fields, FlatSegment, InstructionFamily as F, MemKind};
use shader::lowering::Lowerer;
use shader::regalloc::RegisterAllocator;
use shader::{CompileOptions, Compiler, PrecisionMode, ShaderInterface, ShaderStage, TargetIsa};

#[cfg(all(windows, feature = "wddm"))]
mod gpu;

/// `flat_store_dword v[2:3], v4; s_endpgm`.
const STORE: [u32; 3] = [0xdc70_0000, 0x007d_0402, 0xbf81_0000];
/// `flat_load_dword v4, v[2:3] offset:16; s_waitcnt vmcnt(0); s_endpgm`.
const LOAD: [u32; 4] = [0xdc30_0010, 0x047d_0002, 0xbf8c_3f70, 0xbf81_0000];

#[test]
fn a_flat_store_goes_to_the_memory_its_address_names_on_hosts_without_the_apertures() {
    for target in TargetIsa::ALL {
        for wave in [32, 64] {
            let options = CompileOptions::new(target, ShaderStage::Compute, wave);
            let compiler = Compiler::new(target);
            let interface = ShaderInterface::default();
            let ir = compiler.analyze(&STORE, options, &interface).unwrap();
            let mut registers = RegisterAllocator::new(&ir.metadata, options, &interface);
            let lowered = Lowerer::new(options, PrecisionMode::Exact).lower(&ir, &mut registers).unwrap();
            let stores: Vec<_> = lowered
                .instructions()
                .filter_map(|inst| match inst.fields {
                    Fields::Flat(flat) if flat.kind == MemKind::Store => Some(Ok(flat)),
                    Fields::Ds(ds) => Some(Err(ds)),
                    _ => None,
                })
                .collect();
            if !target.is_gfx11_plus() {
                // The guest's own hardware decides by the address.
                assert!(matches!(stores[..], [Ok(flat)] if flat.segment == FlatSegment::Flat), "{target:?} wave{wave}: {stores:?}");
                continue;
            }
            // The LDS word at the address's low half, the scratch word at that offset, and
            // the global dword at the whole address, in that order.
            let [Err(lds), Ok(private), Ok(global)] = stores[..] else { panic!("{target:?} wave{wave}: {stores:?}") };
            assert_eq!((lds.addr, lds.data0, lds.data0_dwords, lds.offset0), (2, 4, 1, 0), "{target:?} wave{wave}");
            assert_eq!((private.segment, private.vaddr, private.vdata, private.uses_vaddr), (FlatSegment::Scratch, 2, 4, true), "{target:?} wave{wave}");
            assert_eq!((global.segment, global.vaddr, global.vdata), (FlatSegment::Global, 2, 4), "{target:?} wave{wave}");
            // Each under the lanes whose address is its own: four compares that write EXEC,
            // and EXEC put back after each store.
            let compares = lowered.instructions().filter(|inst| inst.family == F::Vopc).count();
            let restores = lowered.instructions().filter(|inst| matches!(inst.fields, Fields::Sop1 { sdst: shader::ir::Operand::ExecLo, .. })).count();
            assert_eq!((compares, restores), (4, 3), "{target:?} wave{wave}");
            compiler.compile(&STORE, options).unwrap();
        }
    }
}

#[test]
fn another_flat_access_is_refused_on_hosts_without_the_apertures() {
    for target in TargetIsa::ALL {
        let compiled = Compiler::new(target).compile(&LOAD, CompileOptions::new(target, ShaderStage::Compute, 64));
        if target.is_gfx11_plus() {
            let error = compiled.unwrap_err().to_string();
            assert!(error.contains("address apertures"), "{target:?}: {error}");
        } else {
            compiled.unwrap();
        }
    }
}
