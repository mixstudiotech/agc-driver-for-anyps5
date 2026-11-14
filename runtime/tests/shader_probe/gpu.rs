use super::*;
use agcdrv::backend::wddm::{Buffer, Device, MemoryKind};
use agcdrv::gpu::{
    packets::{event, gcr, PacketStream, SHADER_TYPE_COMPUTE},
    regs as host,
};
use shader::debug_probe::{user_hash, Stopped, OTHERS, RECORDS_OFFSET, RECORD_BYTES};

const GROUPS: u32 = 3;

/// [`GROUPS`] workgroups of one wave of the program at `code`, with `user` as their user data.
fn dispatch(device: &mut Device, code: &Buffer, artifact: &ShaderArtifact, wave: u8, user: &[u32], targets: &[&Buffer]) -> agcdrv::Result<()> {
    let mut stream = PacketStream::new_compute();
    stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
    stream.set(host::COMPUTE_PGM_LO, (code.address() >> 8) as u32)?;
    stream.set(host::COMPUTE_PGM_HI, (code.address() >> 40) as u32)?;
    stream.set(host::COMPUTE_PGM_RSRC1, artifact.pgm_rsrc1)?;
    stream.set(host::COMPUTE_PGM_RSRC2, artifact.pgm_rsrc2)?;
    stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
    stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
    stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
    stream.set_run(host::COMPUTE_START, &[0, 0, 0])?;
    stream.set_run(host::COMPUTE_NUM_THREAD, &[u32::from(wave), 1, 1])?;
    stream.set_run(host::COMPUTE_USER_DATA, user)?;
    stream.raw_packet(agcdrv::amd::defs::pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[GROUPS, 1, 1, 1 | if wave == 32 { 1 << 15 } else { 0 }])?;
    stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
    stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    let mut all = vec![code];
    all.extend_from_slice(targets);
    let serial = device.submit_host(stream.words(), &all)?;
    device.wait(serial)
}

/// The test's buffers, and the V# of the output the program stores to.
struct Rig {
    device: Device,
    code: Buffer,
    probes: Buffer,
    output: Buffer,
    vsharp: [u32; 4],
}

impl Rig {
    fn new(capacity: u32) -> agcdrv::Result<Self> {
        let mut device = Device::open()?;
        let target = agcdrv::gpu::target::host_target(device.identity());
        let code = device.allocate_executable(65536)?;
        let probes = device.allocate_kind(DebugProbe::bytes(capacity) as usize, MemoryKind::Readback)?;
        let output = device.allocate_kind(GROUPS as usize * 64 * 4, MemoryKind::Readback)?;
        // Dwords, four apart, as many as the output holds.
        let address = output.address();
        let words = [address as u32, (address >> 32) as u32 | 4 << 16, GROUPS * 64, 0xfac | 22 << 12 | 1 << 24];
        let vsharp = if target.is_gfx11() { shader::descriptors::convert_vsharp(words) } else { words };
        Ok(Self { device, code, probes, output, vsharp })
    }

    /// The program translated with `probe` runs: how many waves came to a stop, the records, and
    /// the output.
    fn run(&mut self, wave: u8, probe: DebugProbe) -> Result<(u32, Vec<Stopped>, Vec<u32>), Box<dyn std::error::Error>> {
        let target = agcdrv::gpu::target::host_target(self.device.identity());
        let artifact = compile(target, wave, Some(probe));
        self.code.write(0, &artifact.code_bytes())?;
        self.probes.fill(0)?;
        self.output.fill(0)?;
        dispatch(&mut self.device, &self.code, &artifact, wave, &self.vsharp, &[&self.probes, &self.output])?;
        let memory = self.probes.read()?;
        let came = u32::from_le_bytes(memory[..4].try_into()?);
        let stopped = (0..u64::from(came.min(probe.capacity)))
            .map(|k| {
                let at = (RECORDS_OFFSET + k * RECORD_BYTES) as usize;
                Stopped::decode(&memory[at..at + RECORD_BYTES as usize]).ok_or(format!("wave{wave}: record {k} not written"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let output = self.output.read()?.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().expect("four bytes"))).collect();
        Ok((came, stopped, output))
    }
}

#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU"]
fn waves_stop_at_breakpoints_step_and_go_on() -> Result<(), Box<dyn std::error::Error>> {
    let capacity = 4;
    let mut rig = Rig::new(capacity)?;
    let buffer = rig.probes.address();
    let hash = user_hash(&rig.vsharp);
    for wave in [32, 64] {
        let lanes = u32::from(wave);
        // What every thread stores once its wave went on from a stop with its registers back.
        let stored = |output: &[u32], what: &str| {
            for group in 0..GROUPS as usize {
                assert_eq!(output[group * 64..group * 64 + lanes as usize], (12..12 + lanes).collect::<Vec<u32>>()[..], "wave{wave} {what}: group {group}'s output");
            }
        };
        // Every wave stops at the breakpoint, six instructions in, and goes on.
        let (came, stopped, output) = rig.run(wave, probe(buffer, capacity))?;
        assert_eq!(came, GROUPS, "wave{wave}: waves that came");
        stored(&output, "breakpoint");
        let mut groups = Vec::new();
        for stopped in &stopped {
            assert_eq!((stopped.address, stopped.executed, stopped.stage), (BREAK, BEFORE, 0), "wave{wave}");
            assert_eq!(stopped.wave64, wave == 64, "wave{wave}");
            assert_eq!(stopped.exec, if wave == 64 { u64::MAX } else { u64::from(u32::MAX) }, "wave{wave}: EXEC");
            assert!(stopped.scc, "wave{wave}: SCC from s_cmp_eq_u32");
            assert_eq!(stopped.sgprs[..4], rig.vsharp, "wave{wave}: the user SGPRs");
            assert_eq!(stopped.sgprs[5], 0x1234_5678, "wave{wave}: s5");
            assert_eq!(stopped.vgprs[0], (0..lanes).collect::<Vec<u32>>(), "wave{wave}: v0, the thread IDs back from the staging place");
            assert_eq!(stopped.vgprs[1], vec![0xabcd_0000; lanes as usize], "wave{wave}: v1");
            assert_eq!(stopped.vgprs[2], (7..lanes + 7).collect::<Vec<u32>>(), "wave{wave}: v2");
            assert_eq!(stopped.identity, [stopped.sgprs[4], 0, 0, 0, hash], "wave{wave}: the workgroup's X, lane 0's thread IDs, the user SGPRs' hash");
            assert_eq!(stopped.lds.len(), 512, "wave{wave}: the workgroup's LDS");
            let lds: Vec<u32> = stopped.lds.chunks_exact(4).take(lanes as usize).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
            assert_eq!(lds, (7..lanes + 7).collect::<Vec<u32>>(), "wave{wave}: what ds_write_b32 put in the LDS");
            groups.push(stopped.sgprs[4]);
        }
        groups.sort_unstable();
        assert_eq!(groups, [0, 1, 2], "wave{wave}: s4, the workgroup's X");

        // One step of the wave of workgroup 1 from there: s6 set from the SCC it kept.
        let followed = Some([1, 0, 0, 0, hash]);
        let step = DebugProbe { breaks: [0, 0], follow: followed, step_at: Some(BEFORE + 1), program: 7, ..probe(buffer, capacity) };
        let (came, stopped, output) = rig.run(wave, step)?;
        assert_eq!(came, 1, "wave{wave}: one wave steps");
        assert_eq!((stopped[0].address, stopped[0].executed, stopped[0].program), (BREAK + 4, BEFORE + 1, 7), "wave{wave}");
        assert_eq!(stopped[0].identity, [1, 0, 0, 0, hash], "wave{wave}");
        assert_eq!(stopped[0].sgprs[6], 5, "wave{wave}: s6");
        stored(&output, "step");

        // That wave alone, on from its stop: no breakpoint after it.
        let onward = DebugProbe { breaks: [BEFORE + 1, OTHERS], follow: followed, ..probe(buffer, capacity) };
        let (came, _, output) = rig.run(wave, onward)?;
        assert_eq!(came, 0, "wave{wave}: nothing stops");
        stored(&output, "run");
    }
    Ok(())
}
