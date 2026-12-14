//! The libSceAgc patch and predication functions (PLAN §5.3, decisions D75 and D84): they
//! change host packets a title recorded earlier, at the address the record export returned. The
//! arguments are checked as the console library checks them; where the console library throws,
//! these report and return [`INVALID`], or `SCE_AGC_ERROR_PACKET_MISMATCH` for a packet of
//! another kind.

use super::{guard, report};
use crate::agc::cmd::Encoders;
use crate::agc::diag::PatchCapture;
use crate::agc::target::{Patch, Queue};
use crate::agc::{check_address, check_bits, ShaderRegister};
use crate::agc_export;
use crate::ir::RegisterBank;
use crate::Result;
use std::ffi::c_void;

/// What a patch returns when it cannot apply (the console library throws instead).
pub const INVALID: i32 = 0x8a6c_0001_u32 as i32;
/// What `sceAgcAcquireMemSetEngine` returns for a command that is not an acquire.
pub const NOT_AN_ACQUIRE: i32 = 0x8a6c_000c_u32 as i32;

/// Applies the patch `build` makes after checking its arguments; 0 on success.
fn apply(function: &str, command: *mut u32, arguments: &[u64], build: impl FnOnce() -> Result<Patch>) -> i32 {
    apply_with_error(function, command, arguments, INVALID, build)
}

fn apply_with_error(function: &str, command: *mut u32, arguments: &[u64], fallback: i32, build: impl FnOnce() -> Result<Patch>) -> i32 {
    let mut capture = PatchCapture::begin(function, command, arguments);
    let result = guard(function, fallback, || {
        let patch = build()?;
        PatchCapture::operation(&mut capture, patch);
        let patcher = Encoders::get()?.patcher();
        // The asynchronous forms patch compute packets; the others may be on either queue.
        let queue = if function.contains("Async") { Queue::Compute } else { Queue::Any };
        // SAFETY: the title passes a command returned by a record export. Its entire packet
        // footprint is readable and exclusively writable for the patch.
        let applied = unsafe { patcher.command(command).and_then(|words| {
            PatchCapture::before_table(&mut capture, patch, words, &patcher);
            patcher.apply(words, queue, command as u64, patch)?;
            PatchCapture::after_table(&mut capture, patch, words);
            Ok(())
        }) };
        Ok(match applied {
            Ok(()) => 0,
            Err(error) => {
                report(function, &error.to_string());
                error.code()
            }
        })
    });
    PatchCapture::finish(capture, None, result == 0);
    result
}

macro_rules! indirect_patches {
    ($bank:expr, $add:ident, $address:ident, $count:ident) => {
        agc_export! { fn $add(command: *mut u32, count: u32) -> i32 {
            apply(stringify!($add), command, &[count.into()], || Ok(Patch::IndirectCount { bank: $bank, count, add: true }))
        } }
        agc_export! { fn $address(command: *mut u32, registers: *const ShaderRegister) -> i32 {
            apply(stringify!($address), command, &[registers as u64], || {
                check_address(registers as u64, 4, stringify!($address))?;
                Ok(Patch::IndirectAddress { bank: $bank, address: registers as u64 })
            })
        } }
        agc_export! { fn $count(command: *mut u32, count: u32) -> i32 {
            apply(stringify!($count), command, &[count.into()], || {
                check_bits(count.into(), 0x3fff, stringify!($count))?;
                Ok(Patch::IndirectCount { bank: $bank, count, add: false })
            })
        } }
    };
}

indirect_patches!(
    RegisterBank::Context,
    sceAgcSetCxRegIndirectPatchAddRegisters,
    sceAgcSetCxRegIndirectPatchSetAddress,
    sceAgcSetCxRegIndirectPatchSetNumRegisters
);
indirect_patches!(
    RegisterBank::Shader,
    sceAgcSetShRegIndirectPatchAddRegisters,
    sceAgcSetShRegIndirectPatchSetAddress,
    sceAgcSetShRegIndirectPatchSetNumRegisters
);
indirect_patches!(
    RegisterBank::UserConfig,
    sceAgcSetUcRegIndirectPatchAddRegisters,
    sceAgcSetUcRegIndirectPatchSetAddress,
    sceAgcSetUcRegIndirectPatchSetNumRegisters
);

fn cond_exec_address(command: *mut u32, address: *const u32, function: &str) -> i32 {
    apply(function, command, &[address as u64], || {
        check_address(address as u64, 4, function)?;
        Ok(Patch::CondExecAddress(address as u64))
    })
}

fn cond_exec_end(command: *mut u32, end: *const u32, function: &str) -> i32 {
    apply(function, command, &[end as u64], || {
        check_address(end as u64, 4, function)?;
        Ok(Patch::CondExecEnd(end as u64))
    })
}

agc_export! { fn sceAgcCondExecPatchSetCommandAddress(command: *mut u32, address: *const u32) -> i32 {
    cond_exec_address(command, address, "sceAgcCondExecPatchSetCommandAddress")
} }
agc_export! { fn sceAgcCondExecPatchSetEnd(command: *mut u32, end: *const u32) -> i32 {
    cond_exec_end(command, end, "sceAgcCondExecPatchSetEnd")
} }
agc_export! { fn sceAgcAsyncCondExecPatchSetCommandAddress(command: *mut u32, address: *const u32) -> i32 {
    cond_exec_address(command, address, "sceAgcAsyncCondExecPatchSetCommandAddress")
} }
agc_export! { fn sceAgcAsyncCondExecPatchSetEnd(command: *mut u32, end: *const u32) -> i32 {
    cond_exec_end(command, end, "sceAgcAsyncCondExecPatchSetEnd")
} }

agc_export! { fn sceAgcDmaDataPatchSetDstAddressOrOffset(command: *mut u32, address: u64) -> i32 {
    apply("sceAgcDmaDataPatchSetDstAddressOrOffset", command, &[address], || Ok(Patch::DmaDestination(address)))
} }
agc_export! { fn sceAgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate(command: *mut u32, address: u64) -> i32 {
    apply("sceAgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate", command, &[address], || Ok(Patch::DmaSource(address)))
} }

/// A jump's new target, and with the `_0300` export the cache policy the CP fetches it with.
fn jump(command: *mut u32, cache_policy: Option<u64>, target: *const u32, dwords: u32, function: &str) -> i32 {
    let arguments = [cache_policy.unwrap_or_default(), target as u64, dwords.into()];
    apply(function, command, &arguments[usize::from(cache_policy.is_none())..], || {
        check_bits(arguments[0], 3, function)?;
        check_address(target as u64, 4, function)?;
        check_bits(dwords.into(), 0xf_ffff, function)?;
        let target = target as u64;
        Ok(match cache_policy {
            Some(policy) => Patch::JumpTargetPolicy { target, dwords, policy: policy as u32 },
            None => Patch::JumpTarget { target, dwords },
        })
    })
}

agc_export! { fn sceAgcJumpPatchSetTarget(command: *mut u32, target: *const u32, dwords: u32) -> i32 {
    jump(command, None, target, dwords, "sceAgcJumpPatchSetTarget")
} }
agc_export! { fn sceAgcJumpPatchSetTarget_0300(command: *mut u32, cache_policy: u64, target: *const u32, dwords: u32) -> i32 {
    jump(command, Some(cache_policy), target, dwords, "sceAgcJumpPatchSetTarget_0300")
} }

agc_export! { fn sceAgcSetNop(command: *mut u32) -> i32 {
    apply("sceAgcSetNop", command, &[], || Ok(Patch::Nop))
} }

agc_export! { fn sceAgcQueueEndOfPipeActionPatchAddress(command: *mut u32, label: *const u64) -> i32 {
    apply("sceAgcQueueEndOfPipeActionPatchAddress", command, &[label as u64], || Ok(Patch::ReleaseAddress(label as u64)))
} }
agc_export! { fn sceAgcQueueEndOfPipeActionPatchData(command: *mut u32, data: u64) -> i32 {
    apply("sceAgcQueueEndOfPipeActionPatchData", command, &[data], || Ok(Patch::ReleaseData(data)))
} }
agc_export! { fn sceAgcQueueEndOfPipeActionPatchGcrCntl(command: *mut u32, gcr: u16) -> i32 {
    const F: &str = "sceAgcQueueEndOfPipeActionPatchGcrCntl";
    apply(F, command, &[gcr.into()], || {
        check_bits(gcr.into(), 0xfff, F)?;
        // An L2 invalidate writes back first, as `sceAgcCbReleaseMem`.
        let mut gcr = u32::from(gcr);
        if gcr & 0x300 == 0x100 {
            gcr |= 0x200;
        }
        Ok(Patch::ReleaseCaches(gcr))
    })
} }
agc_export! { fn sceAgcQueueEndOfPipeActionPatchType(command: *mut u32, action: u8) -> i32 {
    const F: &str = "sceAgcQueueEndOfPipeActionPatchType";
    apply(F, command, &[action.into()], || {
        check_bits(action.into(), 0x3f, F)?;
        Ok(Patch::ReleaseEvent(action.into()))
    })
} }

fn rewind(command: *mut u32, state: u8, function: &str) -> i32 {
    apply(function, command, &[state.into()], || {
        check_bits(state.into(), 1, function)?;
        Ok(Patch::Rewind(state != 0))
    })
}

agc_export! { fn sceAgcRewindPatchSetRewindState(command: *mut u32, state: u8) -> i32 {
    rewind(command, state, "sceAgcRewindPatchSetRewindState")
} }
agc_export! { fn sceAgcAsyncRewindPatchSetRewindState(command: *mut u32, state: u8) -> i32 {
    rewind(command, state, "sceAgcAsyncRewindPatchSetRewindState")
} }

agc_export! { fn sceAgcWaitRegMemPatchAddress(command: *mut u32, address: *const c_void) -> i32 {
    apply("sceAgcWaitRegMemPatchAddress", command, &[address as u64], || Ok(Patch::WaitAddress(address as u64)))
} }
agc_export! { /// The 64-bit reference; the SDK's `setMask` calls this too.
fn sceAgcWaitRegMemPatchReference(command: *mut u32, reference: u64) -> i32 {
    apply("sceAgcWaitRegMemPatchReference", command, &[reference], || Ok(Patch::WaitReference(reference)))
} }
agc_export! { fn sceAgcWaitRegMemPatchMask(command: *mut u32, mask: u32) -> i32 {
    apply("sceAgcWaitRegMemPatchMask", command, &[mask.into()], || Ok(Patch::WaitMask(mask)))
} }
agc_export! { fn sceAgcWaitRegMemPatchCompareFunction(command: *mut u32, function: u8) -> i32 {
    apply("sceAgcWaitRegMemPatchCompareFunction", command, &[function.into()], || Ok(Patch::WaitFunction(function.into())))
} }

agc_export! { fn sceAgcWriteDataPatchSetAddressOrOffset(command: *mut u32, address: u64) -> i32 {
    apply("sceAgcWriteDataPatchSetAddressOrOffset", command, &[address], || Ok(Patch::WriteDataAddress(address)))
} }
agc_export! { fn sceAgcAsyncWriteDataPatchSetAddressOrOffset(command: *mut u32, address: u64) -> i32 {
    apply("sceAgcAsyncWriteDataPatchSetAddressOrOffset", command, &[address], || Ok(Patch::WriteDataAddress(address)))
} }
agc_export! { fn sceAgcWriteDataPatchSetDst(command: *mut u32, dst: u8) -> i32 {
    const F: &str = "sceAgcWriteDataPatchSetDst";
    apply(F, command, &[dst.into()], || {
        check_bits(dst.into(), 0x1f, F)?;
        Ok(Patch::WriteDataDestination { dst: dst.into(), compute: false })
    })
} }
agc_export! { fn sceAgcAsyncWriteDataPatchSetDst(command: *mut u32, dst: u8) -> i32 {
    const F: &str = "sceAgcAsyncWriteDataPatchSetDst";
    apply(F, command, &[dst.into()], || {
        check_bits(dst.into(), 0xf, F)?;
        Ok(Patch::WriteDataDestination { dst: dst.into(), compute: true })
    })
} }
agc_export! { fn sceAgcWriteDataPatchSetCachePolicy(command: *mut u32, policy: u8) -> i32 {
    const F: &str = "sceAgcWriteDataPatchSetCachePolicy";
    apply(F, command, &[policy.into()], || {
        check_bits(policy.into(), 3, F)?;
        Ok(Patch::WriteDataCachePolicy(u32::from(policy)))
    })
} }
agc_export! { fn sceAgcAsyncWriteDataPatchSetCachePolicy(command: *mut u32, policy: u8) -> i32 {
    const F: &str = "sceAgcAsyncWriteDataPatchSetCachePolicy";
    apply(F, command, &[policy.into()], || {
        check_bits(policy.into(), 3, F)?;
        Ok(Patch::WriteDataCachePolicy(u32::from(policy)))
    })
} }

agc_export! { /// The only patch that returns an error code on the console: [`NOT_AN_ACQUIRE`].
fn sceAgcAcquireMemSetEngine(command: *mut u32, engine: u8) -> i32 {
    apply_with_error("sceAgcAcquireMemSetEngine", command, &[engine.into()], NOT_AN_ACQUIRE, || Ok(Patch::AcquireEngine(engine.into())))
} }

agc_export! { fn sceAgcSetPacketPredication(command: *mut u32, predication: u32) -> i32 {
    const F: &str = "sceAgcSetPacketPredication";
    apply(F, command, &[predication.into()], || {
        check_bits(predication.into(), 1, F)?;
        Ok(Patch::Predicate(predication != 0))
    })
} }
agc_export! { fn sceAgcSetRangePredication(start: *mut u32, end: *const u32, predication: u32) -> i32 {
    const F: &str = "sceAgcSetRangePredication";
    let capture = PatchCapture::begin(F, start, &[predication.into()]);
    let result = guard(F, INVALID, || {
        check_bits(predication.into(), 1, F)?;
        if start.is_null() || end < start.cast_const() || (end as usize - start as usize) % 4 != 0 {
            return Err(crate::Error::invalid(format!("{F}: invalid command range")));
        }
        // SAFETY: the title passes a range of commands it recorded, which nothing else writes now.
        let words = unsafe { std::slice::from_raw_parts_mut(start, (end as usize - start as usize) / 4) };
        Ok(match Encoders::get()?.patcher().set_range_predication(words, predication != 0) {
            Ok(()) => 0,
            Err(error) => {
                report(F, &error.to_string());
                error.code()
            }
        })
    });
    PatchCapture::finish(capture, Some(end as u64), result == 0);
    result
} }

// Patches of `sceAgcCbBranch`, which records nothing yet: there is no branch to find.
macro_rules! branch_patches {
    ($($name:ident($($argument:ident: $ty:ty),+)),+ $(,)?) => {
        $(agc_export! { fn $name(command: *mut u32, $($argument: $ty),+) -> i32 {
            PatchCapture::finish(PatchCapture::begin(stringify!($name), command, &[$($argument as u64),+]), None, false);
            report(stringify!($name), "not a branch packet");
            INVALID
        } })*
    };
}

branch_patches!(
    sceAgcBranchPatchSetCompareAddress(address: *const u64),
    sceAgcBranchPatchSetThenTarget(target: *const u32, dwords: u32),
    sceAgcBranchPatchSetElseTarget(target: *const u32, dwords: u32),
    sceAgcBranchPatchSetThenTarget_0300(cache_policy: u8, target: *const u32, dwords: u32),
    sceAgcBranchPatchSetElseTarget_0300(cache_policy: u8, target: *const u32, dwords: u32),
);

/// Exports for `agc::exports` (40 patches, the two predication functions).
pub const PATCHES: &[&str] = &[
    "sceAgcBranchPatchSetCompareAddress", "sceAgcBranchPatchSetThenTarget", "sceAgcBranchPatchSetElseTarget",
    "sceAgcBranchPatchSetThenTarget_0300", "sceAgcBranchPatchSetElseTarget_0300",
    "sceAgcSetCxRegIndirectPatchAddRegisters", "sceAgcSetCxRegIndirectPatchSetAddress", "sceAgcSetCxRegIndirectPatchSetNumRegisters",
    "sceAgcSetShRegIndirectPatchAddRegisters", "sceAgcSetShRegIndirectPatchSetAddress", "sceAgcSetShRegIndirectPatchSetNumRegisters",
    "sceAgcSetUcRegIndirectPatchAddRegisters", "sceAgcSetUcRegIndirectPatchSetAddress", "sceAgcSetUcRegIndirectPatchSetNumRegisters",
    "sceAgcCondExecPatchSetCommandAddress", "sceAgcCondExecPatchSetEnd", "sceAgcAsyncCondExecPatchSetCommandAddress",
    "sceAgcAsyncCondExecPatchSetEnd", "sceAgcDmaDataPatchSetDstAddressOrOffset", "sceAgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate",
    "sceAgcJumpPatchSetTarget", "sceAgcJumpPatchSetTarget_0300", "sceAgcSetNop",
    "sceAgcQueueEndOfPipeActionPatchAddress", "sceAgcQueueEndOfPipeActionPatchData", "sceAgcQueueEndOfPipeActionPatchGcrCntl",
    "sceAgcQueueEndOfPipeActionPatchType", "sceAgcRewindPatchSetRewindState", "sceAgcAsyncRewindPatchSetRewindState",
    "sceAgcWaitRegMemPatchAddress", "sceAgcWaitRegMemPatchReference", "sceAgcWaitRegMemPatchMask",
    "sceAgcWaitRegMemPatchCompareFunction", "sceAgcWriteDataPatchSetAddressOrOffset", "sceAgcAsyncWriteDataPatchSetAddressOrOffset",
    "sceAgcWriteDataPatchSetDst", "sceAgcAsyncWriteDataPatchSetDst", "sceAgcWriteDataPatchSetCachePolicy",
    "sceAgcAsyncWriteDataPatchSetCachePolicy", "sceAgcAcquireMemSetEngine", "sceAgcSetPacketPredication",
    "sceAgcSetRangePredication",
];
