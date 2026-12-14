#![forbid(unsafe_code)]

pub mod cache;
pub mod cfg;
pub mod clear_table;
pub mod debug_probe;
pub mod decode;
pub mod descriptors;
pub mod encode;
pub mod gds;
pub mod image_reports;
pub mod ir;
pub mod isa;
pub mod link_requests;
pub mod lowering;
pub mod mip_stats;
pub mod ngg;
pub mod regalloc;

use std::fmt;

pub use cache::{ArtifactCache, CacheKey};
pub use ir::{ExportInfo, InstructionFamily, ResourceBinding, ResourceKind, ShaderIr};

/// Part of every translation's cache key: 5 since lowered blocks are split at their local
/// labels before the waits and hazard fixes go in, and equal sequences can share a subroutine
/// (D127).
pub const COMPILER_VERSION: u32 = 5;

/// Host instruction set a shader is translated for.
///
/// gfx11.0 and gfx11.5 share every encoding but need different hardware-bug workarounds (see
/// [`encode::hazards`]), so they are separate targets.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum TargetIsa {
    Gfx1013,
    Gfx103,
    /// gfx11.0 (gfx1100-gfx1103).
    Gfx11,
    /// gfx11.5 (gfx1150-gfx1153), e.g. the Radeon 8060S (gfx1151).
    Gfx115,
    Gfx12,
}

impl TargetIsa {
    pub const ALL: [Self; 5] = [
        Self::Gfx1013,
        Self::Gfx103,
        Self::Gfx11,
        Self::Gfx115,
        Self::Gfx12,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Gfx1013 => "gfx1013",
            Self::Gfx103 => "gfx10.3",
            Self::Gfx11 => "gfx11",
            Self::Gfx115 => "gfx11.5",
            Self::Gfx12 => "gfx12",
        }
    }

    pub fn from_gfx_ip(major: u32, minor: u32, stepping: u32) -> Option<Self> {
        match (major, minor, stepping) {
            (10, 1, 3) => Some(Self::Gfx1013),
            (10, 3, _) => Some(Self::Gfx103),
            (11, 5, _) => Some(Self::Gfx115),
            (11, _, _) => Some(Self::Gfx11),
            (12, _, _) => Some(Self::Gfx12),
            _ => None,
        }
    }

    pub fn is_gfx11_plus(self) -> bool {
        matches!(self, Self::Gfx11 | Self::Gfx115 | Self::Gfx12)
    }

    /// The gfx11 encoding family: gfx11.0 and gfx11.5.
    pub fn is_gfx11(self) -> bool {
        matches!(self, Self::Gfx11 | Self::Gfx115)
    }

    pub fn is_gfx12(self) -> bool {
        self == Self::Gfx12
    }

    pub fn instruction_cache_line_bytes(self) -> usize {
        if self.is_gfx11_plus() {
            128
        } else {
            64
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ShaderStage {
    Compute,
    Vertex,
    Fragment,
}

/// What runs the gfx1013 ray intersections (`image_bvh_intersect_ray`,
/// `image_bvh64_intersect_ray`).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum RayUnit {
    /// The target's ray unit: it reads the same nodes and descriptor as gfx1013.
    #[default]
    Host,
    /// The gfx1013 reference model, expanded into vector and scalar code that reproduces the
    /// gfx1013 unit bit for bit: what a target's unit is checked against.
    Reference,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CompileOptions {
    pub target: TargetIsa,
    pub stage: ShaderStage,
    pub wave_size: u8,
    pub ray_unit: RayUnit,
}

impl CompileOptions {
    pub fn new(target: TargetIsa, stage: ShaderStage, wave_size: u8) -> Self {
        Self {
            target,
            stage,
            wave_size,
            ray_unit: RayUnit::default(),
        }
    }

    pub fn with_ray_unit(mut self, ray_unit: RayUnit) -> Self {
        self.ray_unit = ray_unit;
        self
    }

    pub fn wave64(self) -> bool {
        self.wave_size == 64
    }

    pub fn validate(self) -> Result<(), CompileError> {
        if self.wave_size != 32 && self.wave_size != 64 {
            return Err(CompileError::InvalidOptions("wave_size must be 32 or 64"));
        }
        Ok(())
    }
}

/// How unfused gfx10 multiply-adds (`v_mad_f32`, `v_mac_f32`, `v_madmk/madak_f32`) translate on
/// targets without them: `Exact` reproduces them (multiply, then add), `Fused` uses one FMA,
/// which rounds once and differs in the last bit.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum PrecisionMode {
    Fused,
    #[default]
    Exact,
}

impl PrecisionMode {
    /// The switch as the runtime and the tools read it from `APS5_AGC_PRECISION`: `exact`
    /// reproduces the PS5's rounding with a multiply and an add; anything else, or no value,
    /// translates a multiply-add to one FMA (D129).
    pub fn from_switch(value: Option<&str>) -> Self {
        match value {
            Some("exact") => Self::Exact,
            _ => Self::Fused,
        }
    }
}

/// An immutable copy of exactly captured guest shader bytes. Only proven PC-relative,
/// read-only memory operands entirely contained in this range may use the copy.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Hash)]
pub struct InlineData {
    pub guest_address: u64,
    pub host_address: u64,
    pub bytes: u32,
    /// The original shader binary cannot be written by the GPU. CPU-writable input is captured
    /// at shader translation, as the other shader bytes are. This proof permits buffer writers
    /// to read literals without turning a valid GPU read-after-write into a stale snapshot.
    pub read_only: bool,
}

impl InlineData {
    /// The native V# for a proven PC-relative buffer read. A copy is usable only for a
    /// linear descriptor whose entire declared span was captured, preserving its OOB bound.
    /// Callers must separately prove a read-only memory operand and PC-relative provenance.
    pub fn buffer_descriptor(self, guest: [u32; 4]) -> Option<[u32; 4]> {
        if guest[1] & (1 << 31) != 0 { return None; }
        let stride = (guest[1] >> 16) & 0x3fff;
        let bytes = u64::from(guest[2]).checked_mul(u64::from(stride.max(1)))?;
        let address = u64::from(guest[0]) | (u64::from(guest[1] & 0xffff) << 32);
        let offset = address.checked_sub(self.guest_address)?;
        if bytes == 0 || offset.checked_add(bytes)? > u64::from(self.bytes) { return None; }
        let host = self.host_address.checked_add(offset)?;
        if host.checked_add(bytes)? > (1 << 48) { return None; }
        let mut words = descriptors::convert_vsharp(guest);
        words[0] = host as u32;
        words[1] = (words[1] & 0xffff_0000) | (host >> 32) as u32;
        Some(words)
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct ShaderInterface {
    pub user_sgpr_count: Option<u8>,
    pub guest_pgm_rsrc1: Option<u32>,
    pub guest_pgm_rsrc2: Option<u32>,
    pub lds_bytes: u32,
    pub scratch_bytes_per_lane: u32,
    /// Guest virtual address of the first code word. Translated code hands the program guest
    /// PCs (`s_getpc_b64`, call return addresses). Data at these addresses must either be
    /// mapped for the GPU or have an exact immutable copy supplied in `inline_data`. Required by
    /// `s_getpc_b64`; without it, call and jump targets are numbered from zero.
    pub guest_code_address: Option<u64>,
    pub inline_data: Option<InlineData>,
    /// GLOBAL effective addresses below `end` use `address + offset`. The tuple stores the
    /// high DWORDs of `end` and `offset`, in units of 4 GiB. The runtime owns that alias; pointer values
    /// themselves, and addresses at or above `end`, remain unchanged.
    pub low_address_alias: Option<(u32, u32)>,
    /// Pixel shaders: guest SPI_PS_INPUT_ENA and SPI_PS_INPUT_ADDR. The hardware loads the
    /// inputs ENA enables into the VGPR slots ADDR lays out (sizes 2,2,2,3,2,2,2,1 then 1 each),
    /// the same on gfx10 and gfx11.
    pub ps_input_ena: Option<u32>,
    pub ps_input_addr: Option<u32>,
    /// Pixel shaders: guest SPI_SHADER_COL_FORMAT and SPI_SHADER_Z_FORMAT.
    pub ps_col_format: Option<u32>,
    pub ps_z_format: Option<u32>,
    /// Pixel shaders feeding dual-source blending (a separate pipeline variant).
    pub dual_source_blend: bool,
    /// NGG (vertex) shaders: the number of vertex parameters, SPI_VS_OUT_CONFIG
    /// VS_EXPORT_COUNT + 1 (0 when NO_PC_EXPORT is set).
    pub param_exports: Option<u8>,
    /// GPU address of the runtime's copy of [`descriptors::lut`]. With it the translation
    /// converts every guest V#, T# and S# where a gfx11 or gfx11.5 instruction uses it;
    /// without it descriptors must already be in the target's format.
    pub descriptor_lut: Option<u64>,
    /// With [`Self::descriptor_lut`]: the runtime converts the user-SGPR descriptors listed in
    /// [`ShaderArtifact::preconverted_descriptors`] before the dispatch or draw, and the
    /// translation uses them as they are. With [`Self::image_reports`], T#s are always converted
    /// by the shader so the frame boundary receives their guest descriptors.
    pub preconvert_user_descriptors: bool,
    /// NGG vertex programs on gfx11+: the attribute ring their parameter exports are stored to.
    /// Without it, parameter exports are dropped.
    pub attribute_ring: Option<AttributeRingAbi>,
    /// GPU address of the runtime's GDS buffer ([`gds::BUFFER_BYTES`]): with it, GDS accesses
    /// become global memory accesses to it on every host target ([`gds`]); without it they stay
    /// GDS instructions, which gfx12 rejects.
    pub gds_buffer: Option<u64>,
    /// GPU address of the runtime's texture LOD statistics table ([`mip_stats::TABLE_BYTES`]):
    /// with it, pixel shaders count the samples of textures whose T# asks for it.
    pub mip_stats_table: Option<u64>,
    /// GPU address of the runtime's image report table ([`image_reports::TABLE_BYTES`]): with
    /// it, the program reports the guest T#s it converts, so the runtime can update their host
    /// copies at the frame boundary.
    pub image_reports: Option<u64>,
    /// GPU address of the runtime's clear table ([`clear_table::TABLE_BYTES`]), for a program
    /// the runtime identified as one of the SDK toolkit's fills: its prologue also fills the
    /// pixels of the render target the filled buffer is the compression metadata of. Only a
    /// program recognised as a fill ([`ShaderArtifact::buffer_fill`]) gets the prologue.
    pub clear_table: Option<u64>,
    /// A program recognised as a fill ([`ShaderArtifact::buffer_fill`]) stores the host's DCC
    /// clear code where its record is one of the PS5's (`lowering::clear_codes`).
    pub clear_codes: bool,
    /// Diagnostics: how many times each T# conversion runs (0 and 1 mean once). The extra passes
    /// come first and give the same descriptor, so a program costs what its conversions cost
    /// that many times more and computes the same.
    pub descriptor_passes: u8,
    /// With [`Self::descriptor_lut`]: a descriptor the program loads and then reads only as that
    /// descriptor is converted once where loaded, when that converts less often than at every
    /// use ([`lowering::in_place`], D124). Without it every descriptor is converted where used.
    pub in_place_descriptors: bool,
    /// Equal sequences of the program (descriptor conversions, their rarely run paths) share a
    /// subroutine ([`encode::outline`], D127).
    pub outline: encode::outline::Outline,
    /// Which of the SGPRs an expansion borrows from the guest keep their values: all of them,
    /// or only those a later instruction reads (`lowering::spill`, D128).
    pub spilling: lowering::Spilling,
    /// With [`Self::image_reports`]: a T# conversion first looks the T# up in the table's
    /// converted part ([`image_reports`]), where the runtime keeps the host form of every image
    /// it knows, and converts and reports only what it does not find there (D130).
    pub converted_images: bool,
    /// gfx12 compute loads of FMASK8_S4_F4 with four expanded samples per
    /// pixel and in-bounds coordinates. Requires guest-form descriptors.
    pub expanded_msaa4: bool,
    /// The program's cell in the runtime's link request table ([`link_requests`]): with it, a
    /// computed jump to code the translation does not hold reports its target there before
    /// the wave ends.
    pub link_cell: Option<link_requests::LinkCell>,
    /// With [`Self::descriptor_lut`] on gfx11 and gfx11.5: the host renders the title's DCC
    /// natively, so a T# with COMPRESSION_EN keeps its DCC fields and metadata address
    /// ([`descriptors::convert_tsharp_native_dcc`]). Without it the conversion drops them and the
    /// surface is sampled uncompressed. gfx12 reads no metadata from a T#.
    pub native_dcc: bool,
    /// [`ShaderStage::Vertex`] programs: the merged hardware stage they run in.
    pub vertex_stage: VertexStage,
    /// [`VertexStage::EsGs`] programs: what feeds their ES part (the guest's
    /// VGT_SHADER_STAGES_EN.ES_EN), which decides the input VGPRs gfx12 loads.
    pub es_input: EsInput,
    /// The shader debugger's breakpoints: a probe before each stops and records the waves that
    /// reach it ([`debug_probe`]). Only a replay sets it, on a translation made again.
    pub debug_probe: Option<debug_probe::DebugProbe>,
}

/// The ES part of an NGG program ([`VertexStage::EsGs`]). gfx10 and gfx11 load either kind's
/// inputs into v5-v8; gfx12 loads them from v3, and a vertex's instance ID right after its
/// vertex ID (radv `declare_vs_input_vgprs`), so the translation lays them out again there.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum EsInput {
    /// A vertex shader: v5 the vertex ID, v8 the instance ID (ES_EN = ES_STAGE_OFF or REAL).
    #[default]
    Vertex = 0,
    /// A domain shader when the draw tessellates (ES_EN = ES_STAGE_DS): v5-v8 the domain
    /// coordinates u and v, the relative patch ID and the patch ID.
    Domain = 1,
    /// Vertex ES with a non-passthrough GS, four DWORDs per vertex,
    /// at most three input vertices and up to 256 output vertices.
    Geometry4 = 2,
    /// A direct gfx12 mesh dispatch. s4 holds the packed workgroup X and Y.
    Mesh1d = 3,
}

/// The merged hardware stage of a [`ShaderStage::Vertex`] program. Both have the same eight
/// system SGPRs before the user data (s8 on); they differ in the rest of their inputs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum VertexStage {
    /// ES and GS in one NGG program: a vertex shader, or a domain shader when the draw
    /// tessellates (VGT_SHADER_STAGES_EN.ES_EN = DS), with or without a geometry shader.
    #[default]
    EsGs,
    /// LS and HS in one program ahead of the tessellator: a vertex shader (its local part)
    /// and a hull shader. s2 holds the off-chip ring offset, s3 the merged wave info, s4 the
    /// tessellation factor ring offset and s5 the scratch wave offset (gfx11: the wave's index
    /// in its threadgroup); v0 the patch ID, v1 the relative patch ID (bits 7:0) and control
    /// point ID (bits 12:8), v2 the vertex ID, v3 the LS thread's index in its threadgroup
    /// (which gfx11 does not load; the translation computes it) and v5 the instance ID.
    LsHs,
}

/// Guest code outside a shader's own words that its translation includes.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CodeRegion<'a> {
    /// Guest address of the first word.
    pub address: u64,
    pub words: &'a [u32],
}

/// What [`Compiler::compile_linked`] translates beyond the shader's own words.
///
/// - A merged-stage front half (the program at guest SPI_SHADER_PGM_LO_ES that ends with
///   `s_setpc_b64 s[6:7]` or `s_swappc_b64 null, s[6:7]`, reported as
///   [`ShaderArtifact::user_data_tail_sgpr`] 6) continues into its back half: link the code at
///   guest SPI_SHADER_PGM_LO/HI_GS and set [`Self::second_half`] to its address.
/// - A jump or call to code outside the program ([`ir::ComputedFlow::external`], e.g. a fetch
///   subroutine whose address is in user data) reaches a linked region through the dispatch
///   stub, so the region must hold the address the wave computes at run time.
///
/// Regions must not overlap each other or the shader's words, and neither may cross a 4 GiB
/// boundary. The shader's guest address ([`ShaderInterface::guest_code_address`]) is required.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct Linkage<'a> {
    pub regions: &'a [CodeRegion<'a>],
    /// The guest address PS5 hardware gives a merged-stage front half in `s[6:7]`: its back
    /// half's. gfx11 leaves `s[6:7]` undefined, so the translation branches to the linked back
    /// half and sets `s[6:7]` for guest code that reads them. Must be a region's address.
    pub second_half: Option<u64>,
}

/// The NGG attribute ring as the runtime allocates it and programs SPI_ATTRIBUTE_RING_BASE and
/// SPI_ATTRIBUTE_RING_SIZE. Translated programs build the ring descriptor from it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AttributeRingAbi {
    /// GPU address of the ring, 64 KiB aligned.
    pub address: u64,
    /// The ring's size over all shader engines in bytes (the descriptor's NUM_RECORDS).
    pub bytes: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompileError {
    Unsupported,
    InvalidOptions(&'static str),
    TargetMismatch {
        compiler: TargetIsa,
        requested: TargetIsa,
    },
    EmptyProgram,
    Truncated {
        pc: u32,
    },
    InvalidEncoding {
        pc: u32,
        word: u32,
    },
    UnknownOpcode {
        pc: u32,
        family: InstructionFamily,
        opcode: u16,
    },
    InvalidOperand {
        pc: u32,
        reason: &'static str,
    },
    InvalidBranch {
        pc: u32,
        target: u32,
    },
    MissingEndProgram,
    UnsupportedInstruction {
        pc: u32,
        family: InstructionFamily,
        opcode: u16,
        target: TargetIsa,
        reason: &'static str,
    },
    BranchOutOfRange {
        pc: u32,
    },
    OutOfRegisters {
        vgprs: u16,
    },
}

impl CompileError {
    pub fn is_unsupported(&self) -> bool {
        matches!(
            self,
            Self::Unsupported | Self::UnsupportedInstruction { .. } | Self::UnknownOpcode { .. }
        )
    }

    pub fn pc(&self) -> Option<u32> {
        match *self {
            Self::Truncated { pc }
            | Self::InvalidEncoding { pc, .. }
            | Self::UnknownOpcode { pc, .. }
            | Self::InvalidOperand { pc, .. }
            | Self::InvalidBranch { pc, .. }
            | Self::UnsupportedInstruction { pc, .. }
            | Self::BranchOutOfRange { pc } => Some(pc),
            _ => None,
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("unsupported shader"),
            Self::InvalidOptions(reason) => write!(f, "invalid compile options: {reason}"),
            Self::TargetMismatch {
                compiler,
                requested,
            } => write!(
                f,
                "compiler targets {} but {} was requested",
                compiler.name(),
                requested.name()
            ),
            Self::EmptyProgram => f.write_str("shader code is empty"),
            Self::Truncated { pc } => write!(f, "instruction at {pc:#x} is truncated"),
            Self::InvalidEncoding { pc, word } => {
                write!(f, "invalid encoding {word:#010x} at {pc:#x}")
            }
            Self::UnknownOpcode { pc, family, opcode } => {
                write!(f, "unknown {} opcode {opcode:#x} at {pc:#x}", family.name())
            }
            Self::InvalidOperand { pc, reason } => {
                write!(f, "invalid operand at {pc:#x}: {reason}")
            }
            Self::InvalidBranch { pc, target } => {
                write!(f, "branch at {pc:#x} targets invalid address {target:#x}")
            }
            Self::MissingEndProgram => f.write_str("code ends before a reachable s_endpgm"),
            Self::UnsupportedInstruction {
                pc,
                family,
                opcode,
                target,
                reason,
            } => write!(
                f,
                "{} at {pc:#x} is unsupported on {}: {reason}",
                ir::opcodes::mnemonic(*family, *opcode),
                target.name()
            ),
            Self::BranchOutOfRange { pc } => {
                write!(f, "branch at {pc:#x} is out of range after lowering")
            }
            Self::OutOfRegisters { vgprs } => {
                write!(
                    f,
                    "lowering needs {vgprs} VGPRs, exceeding the register file"
                )
            }
        }
    }
}

impl std::error::Error for CompileError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShaderArtifact {
    pub code: Vec<u32>,
    pub options: CompileOptions,
    pub precision: PrecisionMode,
    pub pgm_rsrc1: u32,
    pub pgm_rsrc2: u32,
    pub num_sgprs: u16,
    pub num_vgprs: u16,
    pub lds_bytes: u32,
    pub scratch_bytes_per_lane: u32,
    pub user_sgpr_count: u8,
    pub program_words: usize,
    pub guest_words: usize,
    pub guest_hash: u64,
    pub bindings: Vec<ResourceBinding>,
    pub exports: ExportInfo,
    pub user_data_tail_sgpr: Option<u8>,
    pub uses_pc_relative: bool,
    /// With [`ShaderInterface::preconvert_user_descriptors`]: the user-SGPR descriptors the
    /// program uses unconverted. The runtime writes their gfx11 form
    /// ([`descriptors::convert_vsharp`] and siblings) before the dispatch or draw.
    pub preconverted_descriptors: Vec<ResourceBinding>,
    /// T# conversions that had a report table but could not obtain report registers.
    pub missed_image_reports: usize,
    /// gfx11+ pixel shaders: the SPI_SHADER_COL_FORMAT to program instead of the guest's. Set
    /// when a guest null export became an MRT0 export without data while MRT0 has no export
    /// memory (format ZERO, and no depth export memory to take it instead): MRT0 becomes 32_R
    /// so EXEC still kills pixels. `None` keeps the guest's value.
    pub spi_shader_col_format: Option<u32>,
    /// gfx11+ NGG vertex programs: what the runtime programs for the translation.
    pub ngg: Option<ngg::NggState>,
    /// Jumps and calls to code outside the program and the linked regions: at run time they
    /// end the wave unless their target lies in a region linked into the translation (see
    /// [`Linkage`]). [`ir::ExternalTarget::sgpr`] names the input SGPRs holding the target.
    pub external_targets: Vec<ir::ExternalTarget>,
    /// Every descriptor use with its access and where the guest descriptor came from (user
    /// SGPRs, a chain of table loads from user data, or dynamic): the guest surfaces and
    /// buffers a draw or dispatch reads and writes.
    pub descriptor_uses: Vec<ir::DescriptorUse>,
    pub pointer_uses: Vec<ir::DescriptorUse>,
    /// The program does nothing but fill a buffer with user data ([`ir::BufferFill`]).
    pub buffer_fill: Option<ir::BufferFill>,
}

impl ShaderArtifact {
    pub fn code_bytes(&self) -> Vec<u8> {
        self.code.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    pub fn program(&self) -> &[u32] {
        &self.code[..self.program_words]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Compiler {
    target: TargetIsa,
    precision: PrecisionMode,
}

impl Compiler {
    pub fn new(target: TargetIsa) -> Self {
        Self {
            target,
            precision: PrecisionMode::default(),
        }
    }

    pub fn with_precision(mut self, precision: PrecisionMode) -> Self {
        self.precision = precision;
        self
    }

    pub fn target(&self) -> TargetIsa {
        self.target
    }

    pub fn precision(&self) -> PrecisionMode {
        self.precision
    }

    pub fn compile(
        &self,
        words: &[u32],
        options: CompileOptions,
    ) -> Result<ShaderArtifact, CompileError> {
        self.compile_with_interface(words, options, &ShaderInterface::default())
    }

    pub fn analyze(
        &self,
        words: &[u32],
        options: CompileOptions,
        interface: &ShaderInterface,
    ) -> Result<ShaderIr, CompileError> {
        self.analyze_linked(words, options, interface, &Linkage::default())
    }

    /// [`Self::analyze`] with linked code regions; instruction pcs past the shader's own
    /// words address the regions in order (see [`ir::CodeLayout`]).
    pub fn analyze_linked(
        &self,
        words: &[u32],
        options: CompileOptions,
        interface: &ShaderInterface,
        linkage: &Linkage<'_>,
    ) -> Result<ShaderIr, CompileError> {
        self.check(options)?;
        let (words, layout) = link_layout(words, interface, linkage)?;
        let mut ir = decode_program(&words, &layout)?;
        regalloc::analyze(&mut ir, options, interface);
        Ok(ir)
    }

    pub fn compile_with_interface(
        &self,
        words: &[u32],
        options: CompileOptions,
        interface: &ShaderInterface,
    ) -> Result<ShaderArtifact, CompileError> {
        self.compile_linked(words, options, interface, &Linkage::default())
    }

    /// Translates `words` together with the guest code `linkage` names, as one program: a
    /// merged-stage front half continues into its back half, and calls into a linked fetch
    /// subroutine run its translation instead of ending the wave.
    pub fn compile_linked(
        &self,
        words: &[u32],
        options: CompileOptions,
        interface: &ShaderInterface,
        linkage: &Linkage<'_>,
    ) -> Result<ShaderArtifact, CompileError> {
        let ir = self.analyze_linked(words, options, interface, linkage)?;
        let mut registers = regalloc::RegisterAllocator::new(&ir.metadata, options, interface);
        let (program, missed_image_reports) = self.lowerer(&ir, options, interface).lower_with_report_count(&ir, &mut registers)?;
        let null_exports = ir
            .instructions
            .iter()
            .any(|i| matches!(i.fields, ir::Fields::Exp(e) if e.target == ir::EXP_TARGET_NULL));
        let spi_shader_col_format = match options.stage {
            ShaderStage::Fragment if options.target.is_gfx11_plus() => {
                lowering::pixel::col_format_for(
                    interface.ps_col_format,
                    interface.ps_z_format,
                    null_exports,
                )
            }
            _ => None,
        };
        let encoded = encode::Encoder::new(options).with_outline(interface.outline).encode(&program)?;
        let ngg = match options.stage {
            ShaderStage::Vertex
                if options.target.is_gfx11_plus()
                    && interface.vertex_stage == VertexStage::EsGs =>
            {
                let param_count = ir.metadata.exports.param_count();
                let program_code = &encoded.code[..encoded.program_words];
                let relocations = match program.attribute_ring {
                    Some(ring) => Some(ring_relocations(&program, program_code, ring)?),
                    None => None,
                };
                Some(ngg::NggState {
                    param_count,
                    spi_vs_out_config: ngg::spi_vs_out_config(param_count),
                    attribute_ring_relocations: relocations,
                    registers: ngg::PROGRAM_REGISTERS,
                })
            }
            _ => None,
        };
        let config = registers.finish(&ir.metadata, options, interface);
        Ok(ShaderArtifact {
            code: encoded.code,
            options,
            precision: self.precision,
            pgm_rsrc1: config.pgm_rsrc1,
            pgm_rsrc2: config.pgm_rsrc2,
            num_sgprs: config.num_sgprs,
            num_vgprs: config.num_vgprs,
            lds_bytes: config.lds_bytes,
            scratch_bytes_per_lane: config.scratch_bytes_per_lane,
            user_sgpr_count: config.user_sgpr_count,
            program_words: encoded.program_words,
            guest_words: ir.code_words.min(words.len()),
            guest_hash: cache::hash_words(&words[..ir.code_words.min(words.len())]),
            bindings: ir.metadata.bindings.clone(),
            exports: ir.metadata.exports,
            user_data_tail_sgpr: ir.metadata.user_data_tail_sgpr,
            uses_pc_relative: ir.metadata.uses_pc_relative,
            preconverted_descriptors: program.preconverted,
            missed_image_reports,
            spi_shader_col_format,
            ngg,
            external_targets: ir.flow.external.clone(),
            descriptor_uses: ir.metadata.descriptor_uses.clone(),
            pointer_uses: ir.metadata.pointer_uses.clone(),
            buffer_fill: ir.metadata.buffer_fill,
        })
    }

    /// The program as the lowering leaves it, before the encoder's passes: every expansion in
    /// place, its region marks on. For tools and tests that count what a translation holds.
    pub fn lower_with_interface(
        &self,
        words: &[u32],
        options: CompileOptions,
        interface: &ShaderInterface,
    ) -> Result<lowering::LoweredProgram, CompileError> {
        let ir = self.analyze(words, options, interface)?;
        let mut registers = regalloc::RegisterAllocator::new(&ir.metadata, options, interface);
        self.lowerer(&ir, options, interface).lower(&ir, &mut registers)
    }

    /// The lowering `interface` asks for.
    fn lowerer(&self, ir: &ShaderIr, options: CompileOptions, interface: &ShaderInterface) -> lowering::Lowerer {
        let user_sgprs_known =
            interface.user_sgpr_count.is_some() || interface.guest_pgm_rsrc2.is_some();
        lowering::Lowerer::new(options, self.precision)
            .with_guest_code_address(interface.guest_code_address)
            .with_inline_data(interface.inline_data)
            .with_low_address_alias(interface.low_address_alias)
            .with_descriptor_conversion(
                interface.descriptor_lut,
                interface.preconvert_user_descriptors,
            )
            .with_native_dcc(interface.native_dcc)
            .with_pixel_interface(
                user_sgprs_known.then_some(ir.metadata.user_sgpr_count),
                interface.ps_col_format,
                interface.ps_z_format,
                interface.dual_source_blend,
            )
            .with_attribute_ring(interface.attribute_ring)
            .with_gds_buffer(interface.gds_buffer)
            .with_mip_stats_table(interface.mip_stats_table)
            .with_image_reports(interface.image_reports)
            .with_clear_table(interface.clear_table)
            .with_clear_codes(interface.clear_codes)
            .with_descriptor_passes(interface.descriptor_passes)
            .with_in_place_descriptors(interface.in_place_descriptors)
            .with_spilling(interface.spilling)
            .with_converted_images(interface.converted_images)
            .with_expanded_msaa4(interface.expanded_msaa4)
            .with_link_cell(interface.link_cell)
            .with_vertex_stage(interface.vertex_stage)
            .with_es_input(interface.es_input)
            .with_debug_probe(interface.debug_probe, regalloc::lds_bytes(options, interface))
    }

    fn check(&self, options: CompileOptions) -> Result<(), CompileError> {
        options.validate()?;
        if options.target != self.target {
            return Err(CompileError::TargetMismatch {
                compiler: self.target,
                requested: options.target,
            });
        }
        Ok(())
    }
}

/// Dword offsets in the encoded program of the literals the prologue moves into words 0 and 1
/// of the attribute ring descriptor.
fn ring_relocations(
    program: &lowering::LoweredProgram,
    code: &[u32],
    (sgpr, words): (Option<u8>, [u32; 4]),
) -> Result<[u32; 2], CompileError> {
    let mut offsets = [0; 2];
    for (k, offset) in offsets.iter_mut().enumerate() {
        // The prologue initializes the descriptor once, into reserved SGPRs or persistent
        // spill lanes. Every store reads that same descriptor, so one relocation pair suffices.
        let wanted = |fields: &ir::Fields| match (fields, sgpr) {
            (ir::Fields::Sop1 { sdst, src0 }, Some(sgpr)) => {
                *sdst == ir::Operand::Sgpr(sgpr + k as u8)
                    && *src0 == ir::Operand::Literal(words[k])
            }
            (ir::Fields::Sop1 { src0, .. }, None) => *src0 == ir::Operand::Literal(words[k]),
            _ => false,
        };
        let found = program
            .instructions()
            .find(|i| wanted(&i.fields))
            .ok_or(CompileError::Unsupported)?;
        let encoded = encode::encode_instruction(found, program.target)?;
        let at = code
            .windows(encoded.len())
            .position(|w| w == encoded.as_slice())
            .ok_or(CompileError::Unsupported)?;
        *offset = (at + encoded.len() - 1) as u32;
    }
    Ok(offsets)
}

/// The shader's own words followed by every linked region, and where they lie in guest memory.
fn link_layout(
    words: &[u32],
    interface: &ShaderInterface,
    linkage: &Linkage<'_>,
) -> Result<(Vec<u32>, ir::CodeLayout), CompileError> {
    let own_bytes = 4 * words.len() as u64;
    let mut layout = ir::CodeLayout {
        base: interface.guest_code_address,
        own_bytes: own_bytes as u32,
        regions: Vec::new(),
        second_half: linkage.second_half,
    };
    if linkage.regions.is_empty() && linkage.second_half.is_none() {
        return Ok((words.to_vec(), layout));
    }
    let base = interface
        .guest_code_address
        .ok_or(CompileError::InvalidOptions(
            "linked code needs ShaderInterface::guest_code_address",
        ))?;
    let mut spans = vec![(base, own_bytes)];
    let mut linked = words.to_vec();
    for region in linkage.regions {
        let bytes = 4 * region.words.len() as u64;
        let end = region.address.checked_add(bytes);
        if region.words.is_empty() || region.address % 4 != 0 || end.is_none() {
            return Err(CompileError::InvalidOptions(
                "a linked region must be non-empty, dword aligned words",
            ));
        }
        layout.regions.push(ir::LinkedRegion {
            address: region.address,
            start: 4 * linked.len() as u32,
            bytes: bytes as u32,
        });
        linked.extend_from_slice(region.words);
        spans.push((region.address, bytes));
    }
    for (k, &(address, bytes)) in spans.iter().enumerate() {
        if address >> 32 != (address + bytes - 1) >> 32 {
            return Err(CompileError::InvalidOptions(
                "linked code must not cross a 4 GiB boundary",
            ));
        }
        let overlaps = spans[..k]
            .iter()
            .any(|&(other, len)| address < other + len && other < address + bytes);
        if overlaps {
            return Err(CompileError::InvalidOptions("linked code regions overlap"));
        }
    }
    let half_linked = linkage
        .second_half
        .is_none_or(|h| layout.regions.iter().any(|r| r.address == h));
    if !half_linked {
        return Err(CompileError::InvalidOptions(
            "Linkage::second_half must be the address of a linked region",
        ));
    }
    Ok((linked, layout))
}

/// Decodes a program with its blocks and computed control flow. Computed jumps can reveal
/// more code (callees after `s_endpgm`, jump-table cases after `s_setpc_b64`), so decoding,
/// block building and jump classification repeat until the classification settles. Linked
/// regions are decoded from their first words on.
fn decode_program(words: &[u32], layout: &ir::CodeLayout) -> Result<ShaderIr, CompileError> {
    const ROUNDS: usize = 8;
    let decoder = decode::Decoder::new();
    let mut flow = ir::ComputedFlow::default();
    let mut last_jump = 0;
    for _ in 0..ROUNDS {
        let mut scope = cfg::computed::decode_scope(&flow);
        scope.entries.extend(layout.regions.iter().map(|r| r.start));
        let mut ir = decoder.decode_scoped(words, &scope)?;
        ir.layout = layout.clone();
        cfg::computed::apply(&mut ir, &flow)?;
        cfg::ControlFlowBuilder::new().build(&mut ir)?;
        let next = cfg::computed::analyze(&ir, layout.base, words.len());
        if next == flow {
            return Ok(ir);
        }
        last_jump = next.jumps.keys().next_back().copied().unwrap_or(0);
        flow = next;
    }
    Err(CompileError::InvalidOperand {
        pc: last_jump,
        reason: "computed jump targets do not settle",
    })
}
