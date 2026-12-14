//! gfx12 direct, one-dimensional, wave64 mesh workgroups. This is the
//! recording boundary for callers with a verified layout and an unpredicated,
//! base-zero launch. It does not infer the workgroup size from output limits.
use crate::amd::defs::cp_gfx11::{meg, pfp};
use crate::backend::host_pm4::{IB_ALIGNMENT_DWORDS, MAX_IB_DWORDS};
use crate::gpu::agc::packet_dwords;
use crate::ir::RegisterBank;

use crate::agc::header;
use crate::amd::defs::{gfx12, pkt3};
use crate::{Error, Result};
use shader::EsInput;

/// The input ABI and state must travel together. One API instance is a row
/// of groups. No task shader, base instance, draw ID or indirect dimensions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DirectMesh {
    dimensions: u32,
    allocation: u32,
}

impl DirectMesh {
    const LAUNCH_DWORDS: usize = 13;

    /// Validate the guest's local X size and the two independent export
    /// limits. Restrict the first implementation to complete wave64 groups
    /// that need no additional waves for their exports.
    pub fn wave64(local_x: u32, vertices: u32, primitives: u32) -> Result<Self> {
        use gfx12::{SPI_SHADER_GS_MESHLET_DIM as dim, SPI_SHADER_GS_MESHLET_EXP_ALLOC as alloc};
        if !(64..=256).contains(&local_x)
            || local_x % 64 != 0
            || !(1..=local_x).contains(&vertices)
            || !(1..=local_x).contains(&primitives)
        {
            return Err(Error::unsupported("invalid direct wave64 mesh layout"));
        }
        // RADV radv_precompute_registers_hw_ms and PAL gfx12GraphicsPipeline.
        Ok(Self {
            dimensions: dim::MESHLET_NUM_THREAD_X.put(local_x - 1)
                | dim::MESHLET_THREADGROUP_SIZE.put(local_x - 1),
            allocation: alloc::MAX_EXP_VERTS.put(vertices) | alloc::MAX_EXP_PRIMS.put(primitives),
        })
    }

    pub const fn input(self) -> EsInput {
        EsInput::Mesh1d
    }

    /// The caller binds the compiled program and the regular NGG output
    /// state first. Emit the mesh-only state and dispatch in fresh space.
    /// A DRAW_INDEX_AUTO reservation cannot hold these packets.
    pub fn launch(self, groups: u32, instances: u32) -> Result<[u32; Self::LAUNCH_DWORDS]> {
        use gfx12::{SPI_SHADER_GS_MESHLET_DIM as dim, VGT_SHADER_STAGES_EN as stages};
        if !(1..=65535).contains(&groups) || !(1..=65535).contains(&instances) {
            return Err(Error::unsupported(
                "mesh dimensions outside packed XY range",
            ));
        }
        // On gfx12 a mesh stage has fast launch and no geometry stage.
        // s4 holds group X in the low half and group Y in the high half.
        // See RADV radv_pipeline_graphics and PAL BuildDispatchMeshDirect.
        Ok([
            header(pkt3::SET_CONTEXT_REG, 3, 0)?,
            (stages::OFFSET - 0x28000) / 4,
            stages::GS_FAST_LAUNCH.put(1),
            header(pkt3::SET_SH_REG, 5, 0)?,
            (dim::OFFSET - 0xb000) / 4,
            self.dimensions,
            self.allocation,
            0, // SPI_SHADER_GS_MESHLET_CTRL, no derivative quad interleave
            header(pkt3::DISPATCH_MESH_DIRECT, 5, 0)?,
            groups,
            instances,
            1,
            gfx12::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2),
        ])
    }
}

/// Only the direct graphics subset used by sealed SDK command buffers.
/// Require an explicit stage and a complete shader address in this image.
/// No previous DCB, task shader or arbitrary guest pointer is consulted.
#[derive(Default)]
struct DrawState {
    stages: Option<u32>,
    low: Option<u32>,
    high: Option<u32>,
    instances: u32,
}

impl DrawState {
    fn set(&mut self, bank: RegisterBank, offset: u32, value: u32) {
        use RegisterBank::{Context, Shader};
        const LOW: u32 = (gfx12::SPI_SHADER_PGM_LO_ES::OFFSET - 0xb000) / 4;
        const HIGH: u32 = (gfx12::SPI_SHADER_PGM_HI_ES::OFFSET - 0xb000) / 4;
        const STAGES: u32 = (gfx12::VGT_SHADER_STAGES_EN::OFFSET - 0x28000) / 4;
        match (bank, offset) {
            (Shader, LOW) => self.low = Some(value),
            (Shader, HIGH) => self.high = Some(value),
            (Context, STAGES) => self.stages = Some(value),
            _ => {}
        }
    }

    fn mesh(&self, registered: &impl Fn(u64) -> bool) -> Result<bool> {
        let (Some(low), Some(high), Some(stages)) = (self.low, self.high, self.stages) else {
            return Err(Error::unsupported(
                "inherited graphics state in direct mesh image",
            ));
        };
        if high > 255 {
            return Err(Error::invalid("invalid graphics program address"));
        }
        let mesh = registered(u64::from(low) << 8 | u64::from(high) << 40);
        if (mesh && stages != 0x80020) || (!mesh && stages & (3 << 19) != 0) {
            return Err(Error::unsupported("mesh program and stage mismatch"));
        }
        Ok(mesh)
    }
}

const LIMIT: usize = MAX_IB_DWORDS / IB_ALIGNMENT_DWORDS * IB_ALIGNMENT_DWORDS;

fn checked_range(address: u64, bytes: u64) -> Result<std::ops::Range<u64>> {
    if address < 0x10000 || address & 3 != 0 || bytes == 0 || address > (1 << 48) - bytes {
        return Err(Error::invalid("invalid direct mesh command or table range"));
    }
    Ok(address..address + bytes)
}

impl DirectMesh {
    /// Offline replay and the opt-in submission path share this lowering.
    /// Both command and table data must be CPU-final and immutable until
    /// retirement. Each resolver returns the exact requested number of pairs.
    pub fn image<T: AsRef<[u32]>>(
        self,
        address: u64,
        mut words: &[u32],
        registered: impl Fn(u64) -> bool,
        mut read: impl FnMut(RegisterBank, u64, usize) -> Result<T>,
    ) -> Result<Vec<u32>> {
        use RegisterBank::{Context, Shader};
        if words.len() > LIMIT {
            return Err(Error::invalid("direct mesh IB too large"));
        }
        let mut commands = checked_range(address, words.len() as u64 * 4)?;
        let mut protected = Vec::new();
        let mut writes = Vec::new();
        // queue/restore.rs initializes CP NUM_INSTANCES to one. Every
        // accepted sealed image has to return it to one before it ends.
        let mut draw = DrawState {
            instances: 1,
            ..Default::default()
        };
        // Reserve one expansion without a pre-scan. Subsequent launches
        // use amortized growth, subject to the same per-packet IB limit.
        let extra = Self::LAUNCH_DWORDS - 3; // DRAW_INDEX_AUTO
        let mut out = Vec::with_capacity((words.len() + extra).min(LIMIT));
        let addr = |w: &[u32]| u64::from(w[0]) | u64::from(w[1]) << 32;
        while let Some(&head) = words.first() {
            let n = packet_dwords(head)
                .filter(|&n| n <= words.len())
                .ok_or_else(|| Error::invalid("truncated direct mesh packet"))?;
            let (p, tail) = words.split_at(n);
            words = tail;
            let op = head >> 8 & 255;
            if head & 1 != 0 {
                return Err(Error::unsupported("predicated direct mesh image"));
            }
            match op {
                pfp::LOAD_CONTEXT_REG_INDEX::OPCODE
                | pfp::LOAD_SH_REG_INDEX::OPCODE
                | pfp::LOAD_UCONFIG_REG_INDEX::OPCODE
                    if n == 5 && p[3] == 0x8000_0000 && (1..=0x3fff).contains(&p[4]) =>
                {
                    let table = addr(&p[1..]);
                    let count = p[4] as usize;
                    protected.push(checked_range(table, count as u64 * 8)?);
                    if op != pfp::LOAD_UCONFIG_REG_INDEX::OPCODE {
                        let bank = if op == pfp::LOAD_SH_REG_INDEX::OPCODE {
                            Shader
                        } else {
                            Context
                        };
                        let pairs = read(bank, table, count)?;
                        let pairs = pairs.as_ref();
                        if pairs.len() != count * 2 {
                            return Err(Error::invalid("short mesh register table"));
                        }
                        for pair in pairs.chunks_exact(2) {
                            if pair[0] > 0xffff {
                                return Err(Error::invalid("invalid register offset"));
                            }
                            draw.set(bank, pair[0], pair[1]);
                        }
                    }
                }
                pkt3::SET_SH_REG | pkt3::SET_CONTEXT_REG if n >= 3 && p[1] <= 0xffff => {
                    let bank = if op == pkt3::SET_SH_REG {
                        Shader
                    } else {
                        Context
                    };
                    for (i, &value) in p[2..].iter().enumerate() {
                        draw.set(bank, p[1] + i as u32, value);
                    }
                }
                pfp::NUM_INSTANCES::OPCODE if head == 0xc0002f00 => draw.instances = p[1],
                pkt3::DRAW_INDEX_AUTO if head == 0xc0012d00 && p[2] == 2 => {
                    if draw.mesh(&registered)? {
                        let launch = self.launch(p[1], draw.instances)?;
                        if launch.len() > LIMIT - out.len() {
                            return Err(Error::invalid("expanded mesh IB too large"));
                        }
                        out.extend(launch);
                        continue;
                    }
                }
                pkt3::DRAW_INDEX_OFFSET_2 if n == 5 && !draw.mesh(&registered)? => {}
                pfp::WRITE_DATA::OPCODE if n >= 5 && (p[1] >> 8) & 15 == 5 => {
                    writes.push(checked_range(addr(&p[2..]), (n - 4) as u64 * 4)?)
                }
                meg::ATOMIC_MEM::OPCODE if n == 9 => writes.push(checked_range(addr(&p[2..]), 8)?),
                meg::RELEASE_MEM::OPCODE if n == 8 => writes.push(checked_range(addr(&p[3..]), 8)?),
                // The SDK puts a synchronization label in a ten-word NOP.
                // Its WRITE_DATA, RELEASE_MEM and WAIT_REG_MEM keep the guest
                // VA. Only the unused payload can change, never the header.
                pkt3::NOP if head == 0xc0081000 => {
                    let next = commands.end - words.len() as u64 * 4;
                    protected.push(commands.start..next - 8 * 4);
                    commands.start = next;
                }
                pkt3::NOP => {}
                pkt3::DISPATCH_DIRECT if n == 5 => {}
                pfp::INDEX_BASE::OPCODE if n == 3 => {}
                meg::EVENT_WRITE::OPCODE if n == 2 => {}
                pfp::WAIT_REG_MEM::OPCODE if n == 7 => {}
                pfp::WAIT_REG_MEM64::OPCODE if n == 9 => {}
                pfp::ACQUIRE_MEM::OPCODE if n == 8 => {}
                pkt3::SET_UCONFIG_REG | pkt3::SET_UCONFIG_REG_INDEX if n >= 3 => {}
                _ => {
                    return Err(Error::unsupported(format!(
                        "unsupported direct mesh packet {head:#x}"
                    )))
                }
            }
            if n > LIMIT - out.len() {
                return Err(Error::invalid("expanded mesh IB too large"));
            }
            out.extend_from_slice(p);
        }
        if draw.instances != 1 {
            return Err(Error::unsupported(
                "mesh image leaves an inherited instance count",
            ));
        }
        if !commands.is_empty() {
            protected.push(commands);
        }
        protected.sort_unstable_by_key(|r| r.start);
        writes.sort_unstable_by_key(|r| r.start);
        let mut ranges = protected.into_iter().peekable();
        for write in writes {
            while ranges.peek().is_some_and(|r| r.end <= write.start) {
                ranges.next();
            }
            if ranges.peek().is_some_and(|r| r.start < write.end) {
                return Err(Error::unsupported("self-modifying mesh commands or tables"));
            }
        }
        Ok(out)
    }
}
