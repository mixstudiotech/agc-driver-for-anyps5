//! E-cb (PLAN.html §5.4): `sceAgcCb*` commands do not know which queue they will be submitted
//! to, so their host packets must run on the graphics queue's ME and on a compute queue's MEC.
//! The Cb family (OpenAGC's NID table): Nop, Set{Sh,Uc}RegisterRangeDirect, Set{Sh,Uc}RegistersDirect,
//! SetCxRegistersDirect (context registers exist on the graphics queue only, on the console too),
//! ReleaseMem and CondWrite. Memory semaphores require the execution cursor and are tested
//! with its mixed-consumer path. Dispatch, MemsetExclusive and the console's Branch form of
//! INDIRECT_BUFFER are outside this experiment.
//!
//! Each case checks a memory or register readback. CondWrite packets use
//! the production host packet encoder.

use crate::harness::{Gpu, Ib, Outcome, Register, Words};
use agcdrv::agc::cmd::{packets::HostPackets, DeviceConstants, HostGeneration};
use agcdrv::agc::target::{Op, Queue};
use agcdrv::amd::defs::cp_gfx11::{mec::RELEASE_MEM as MecRelease, meg::RELEASE_MEM as Release};
use agcdrv::amd::defs::pkt3::dwords::RELEASE_MEM_OP_gfx11 as ReleaseOp;
use agcdrv::backend::platform::{Buffer, MemoryKind, QueueKind};
use agcdrv::gpu::packets::event;

/// COMPUTE_USER_DATA_0 .. _7: compute state of the queue itself.
const USER_DATA: Register = Register(0x2E40);
/// TA_CS_BC_BASE_ADDR and _HI: user config, restored by the shadow on graphics; saved and put
/// back around the test on both queues.
const BORDER_BASE: Register = Register(0xC380);

struct Case {
    name: &'static str,
    ok: bool,
    detail: String,
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_cb() -> Outcome<()> {
    let consts = DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 0,
        null_pixel_program: 0,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::default(),
    };
    let packets = HostPackets::new(&consts);
    let mut gpu = Gpu::open()?;
    let mut results = gpu.memory(4096, MemoryKind::Readback)?;
    let mut local = gpu.memory(4096, MemoryKind::Device)?;
    println!("E-cb: the host packets of sceAgcCb* on the graphics queue (ME) and a compute queue (MEC)");
    let mut summary = Vec::new();
    let mut passed = true;
    for queue in [QueueKind::Graphics, QueueKind::Compute] {
        if !gpu.has(queue) {
            return Err(format!("{queue:?}: no such queue on this device").into());
        }
        let host = if queue == QueueKind::Graphics { Queue::Graphics } else { Queue::Compute };
        results.fill(0)?;
        local.fill(0)?;
        let r = |dword: u64| results.address() + dword * 4;
        let l = |dword: u64| local.address() + dword * 4;
        let mut ib = if queue == QueueKind::Graphics { Ib::graphics_unshadowed()? } else { Ib::compute() };
        // Nop with a payload, then a write: the CP skipped the payload.
        ib.nop(4, &[0x1111_1111, 0x2222_2222, 0x3333_3333])?;
        ib.write(r(0), &[0xC0])?;
        // SH range and pairs.
        ib.set(USER_DATA, &[0xC1, 0xC2, 0xC3, 0xC4])?;
        ib.set(USER_DATA.offset(4), &[0xC5])?;
        ib.set(USER_DATA.offset(6), &[0xC6])?;
        for i in 0..7 {
            ib.copy_register(USER_DATA.offset(i), r(1 + u64::from(i)))?;
        }
        // User config range and pairs, the old values saved first and put back last.
        ib.copy_register(BORDER_BASE, r(10))?;
        ib.copy_register(BORDER_BASE.offset(1), r(11))?;
        ib.set(BORDER_BASE, &[0x0012_3456, 0x0000_0001])?;
        ib.copy_register(BORDER_BASE, r(12))?;
        ib.copy_register(BORDER_BASE.offset(1), r(13))?;
        ib.set(BORDER_BASE, &[0x0065_4321])?;
        ib.set(BORDER_BASE.offset(1), &[0x0000_0002])?;
        ib.copy_register(BORDER_BASE, r(14))?;
        ib.copy_register(BORDER_BASE.offset(1), r(15))?;
        ib.copy_to_register(r(10), BORDER_BASE)?;
        ib.copy_to_register(r(11), BORDER_BASE.offset(1))?;
        // RELEASE_MEM: data and interrupt selects, a cache action, a shader-done event.
        let releases: [(&str, u32, u32, u32, u32, u64); 6] = [
            ("BOTTOM_OF_PIPE_TS 32-bit, no interrupt", event::BOTTOM_OF_PIPE_TS, 0, 1, 0, 0x0000_00D0),
            ("BOTTOM_OF_PIPE_TS 32-bit, write confirm", event::BOTTOM_OF_PIPE_TS, 0, 1, 3, 0x0000_00D1),
            ("BOTTOM_OF_PIPE_TS 64-bit", event::BOTTOM_OF_PIPE_TS, 0, 2, 3, 0xD2D2_D2D2_0000_00D2),
            ("BOTTOM_OF_PIPE_TS GPU clock", event::BOTTOM_OF_PIPE_TS, 0, 3, 3, 0),
            ("BOTTOM_OF_PIPE_TS + GL2 writeback", event::BOTTOM_OF_PIPE_TS, ReleaseOp::GL2_WB.mask(), 1, 3, 0x0000_00D4),
            ("CS_DONE (shader done)", event::CS_DONE, 0, 1, 3, 0x0000_00D5),
        ];
        for (index, &(_, event_type, actions, data, interrupt, value)) in releases.iter().enumerate() {
            release(&mut ib, queue, event_type, actions, data, interrupt, r(20 + 2 * index as u64), value)?;
        }
        // CondWrite: the poll value is 7.
        ib.write(l(0), &[7])?;
        for (at, reference, value) in [(40u64, 7u32, 0xE0u32), (41, 8, 0xE1)] {
            encoded(&mut ib, &packets, host, &Op::CondWrite { function: 3, poll: l(0), reference, mask: !0, address: r(at), value })?;
        }
        // Keep COPY_DATA coverage independent of the semaphore execution cursor tests.
        ib.write(l(8), &[0x7654_3210, 0xfedc_ba98])?;
        ib.copy_memory64(l(8), r(52))?;
        let targets: [&Buffer; 2] = [&results, &local];
        if !gpu.run(queue, &ib.finish(), &targets)? {
            return Err(format!("{queue:?}: the IB did not finish in time").into());
        }
        let words = Words::of(&results)?;
        let w = |dword: u64| words.u32(dword * 4);
        let q = |dword: u64| words.u64(dword * 4);
        let mut cases = vec![
            Case { name: "NOP with payload", ok: w(0) == 0xC0, detail: format!("{:#x}", w(0)) },
            Case { name: "SET_SH_REG range", ok: (1..5).all(|i| w(i) == 0xC0 + i as u32), detail: format!("{:x?}", (1..5).map(w).collect::<Vec<_>>()) },
            Case { name: "SET_SH_REG pairs", ok: w(5) == 0xC5 && w(7) == 0xC6, detail: format!("{:#x} {:#x}", w(5), w(7)) },
            Case { name: "SET_UCONFIG_REG range", ok: w(12) == 0x0012_3456 && w(13) & 0xff == 1, detail: format!("{:#x} {:#x} (was {:#x} {:#x})", w(12), w(13), w(10), w(11)) },
            Case { name: "SET_UCONFIG_REG pairs", ok: w(14) == 0x0065_4321 && w(15) & 0xff == 2, detail: format!("{:#x} {:#x}", w(14), w(15)) },
        ];
        for (index, &(name, _, _, data, _, value)) in releases.iter().enumerate() {
            let at = 20 + 2 * index as u64;
            let (ok, detail) = match data {
                1 => (w(at) == value as u32, format!("{:#x}", w(at))),
                2 => (q(at) == value, format!("{:#x}", q(at))),
                _ => (q(at) != 0, format!("clock {:#x}", q(at))),
            };
            cases.push(Case { name, ok, detail });
        }
        cases.push(Case { name: "COND_WRITE equal", ok: w(40) == 0xE0, detail: format!("{:#x}", w(40)) });
        cases.push(Case { name: "COND_WRITE not equal", ok: w(41) == 0, detail: format!("{:#x}", w(41)) });
        cases.push(Case { name: "COPY_DATA 64-bit memory", ok: q(52) == 0xfedc_ba98_7654_3210, detail: format!("{:#x}", q(52)) });
        println!("{queue:?}:");
        for case in &cases {
            println!("  {:<40} {:<5} {}", case.name, if case.ok { "ok" } else { "FAIL" }, case.detail);
        }
        let failed: Vec<&str> = cases.iter().filter(|case| !case.ok).map(|case| case.name).collect();
        passed &= failed.is_empty();
        summary.push(format!("{queue:?}: {}", if failed.is_empty() { format!("all {} ok", cases.len()) } else { format!("failed {}", failed.join(", ")) }));
    }
    println!("E-cb: {}", summary.join("; "));
    assert!(passed, "E-cb checks failed");
    Ok(())
}

/// RELEASE_MEM in the host form for `queue` (gfx11 ME or MEC), writing to memory past GL2.
#[allow(clippy::too_many_arguments)]
fn release(ib: &mut Ib, queue: QueueKind, event_type: u32, actions: u32, data: u32, interrupt: u32, address: u64, value: u64) -> Outcome<()> {
    let mut packet = [0; Release::WORDS as usize];
    let index = if event_type == event::CS_DONE { Release::enums::event_index::SHADER_DONE } else { Release::enums::event_index::END_OF_PIPE };
    if queue == QueueKind::Graphics {
        Release::EVENT_TYPE.set(&mut packet, event_type);
        Release::EVENT_INDEX.set(&mut packet, index);
        Release::DATA_SEL.set(&mut packet, data);
        Release::INT_SEL.set(&mut packet, interrupt);
    } else {
        MecRelease::EVENT_TYPE.set(&mut packet, event_type);
        MecRelease::EVENT_INDEX.set(&mut packet, index);
        MecRelease::DATA_SEL.set(&mut packet, data);
        MecRelease::INT_SEL.set(&mut packet, interrupt);
    }
    packet[1] |= actions;
    packet[3] = address as u32;
    packet[4] = (address >> 32) as u32;
    packet[5] = value as u32;
    packet[6] = (value >> 32) as u32;
    Ok(ib.stream.raw_packet(Release::OPCODE, 0, &packet[1..])?)
}

/// Appends the direct host encoding of `op` for `queue`.
fn encoded(ib: &mut Ib, packets: &HostPackets<'_>, queue: Queue, op: &Op<'_>) -> Outcome<()> {
    let mut words = [0u32; 64];
    let dwords = packets.size(op, queue)? as usize;
    packets.write(op, queue, &mut words[..dwords])?;
    ib.stream.extend(&words[..dwords]);
    Ok(())
}
