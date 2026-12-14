//! A guest program is translated when its
//! shader object is made (`sceAgcCreateShader`, `sceAgcFuseShaderHalves`), from what the object
//! holds, placed in the runtime's code arena and cached by everything the translation depends on.
//! The object's program registers then hold host values for the title to write into the command buffer.
//!
//! A function shader (`ShaderType::kFs`) is code other programs call through a pointer the title
//! gives them when they run (`sce::Agc::Core::FunctionShaderBindings`; libScePsr's BVH builders
//! call a title's vertex and triangle functions so). It has no program of its own: the programs
//! with such calls take in every function shader made so far as linked code, and one made
//! later translates them again and puts the new values into their objects' registers, which a
//! title reads each time it binds the shader ([`ProgramCache::add_function`]).

use super::arena::Bump;
mod inline_data;
use inline_data::InlineCopies;
use super::link::{self, LinkInputs, Linked};
use crate::agc::guest::GuestMemoryReader;
use crate::gpu::state_block::AttributeRing;
use shader::ir::{BufferAccess, DescriptorAccess, DescriptorSource};
use shader::{
    cache::hash_words, AttributeRingAbi, EsInput, CompileError, CompileOptions, Compiler, Linkage, ResourceKind, ShaderArtifact, ShaderInterface, ShaderStage,
    TargetIsa, VertexStage,
};
use std::collections::BTreeMap;
use std::sync::atomic::{fence, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Guest program dwords read when a program is not registered, before growing the window.
const PROGRAM_WINDOW_DWORDS: usize = 256;
/// Ghost of Yotei has a compute program of more than 1 MiB (a switch over many variants).
const PROGRAM_LIMIT_DWORDS: usize = 1 << 22;

/// Guest SPI_PS_INPUT_ENA/ADDR, SPI_SHADER_COL_FORMAT/Z_FORMAT and whether MRT0 blends with a
/// second source, at the draw.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct PixelInterface {
    pub input_ena: u32,
    pub input_addr: u32,
    pub col_format: u32,
    pub z_format: u32,
    pub dual_source_blend: bool,
}

/// A guest program the host needs translated code for.
#[derive(Clone, Copy, Debug)]
pub struct ProgramRequest {
    pub guest_address: u64,
    /// Original shader blob base, which can precede a nonzero program entry offset.
    pub blob_address: u64,
    /// Full ABI-declared immutable blob size, zero without declared embedded constants.
    pub blob_bytes: u32,
    pub stage: ShaderStage,
    pub wave_size: u8,
    pub guest_rsrc1: u32,
    pub guest_rsrc2: u32,
    pub pixel: Option<PixelInterface>,
    pub link: LinkInputs,
    pub attribute_ring: Option<AttributeRing>,
    pub vertex_stage: VertexStage,
    /// What the ES part of an NGG program takes in: a domain shader's inputs when the draw
    /// tessellates, which gfx12 loads elsewhere than a vertex shader's.
    pub es_input: EsInput,
    pub scratch_bytes_per_lane: u32,
}

/// What a translation was made from, for a frame snapshot (PLAN.html §15.4), so that a replay
/// can make it again with a probe for the shader debugger (§15.7). The guest code is in the
/// snapshot's memory: `dwords` of the program at the request's address (a stubbed program is one
/// `s_endpgm` instead) and the linked regions.
#[derive(Clone, Debug)]
pub struct TranslationRecord {
    pub host_address: u64,
    pub request: ProgramRequest,
    pub dwords: u32,
    pub stub: bool,
    /// Linked regions (guest address and dwords) and where a merged program's second half is.
    pub regions: Vec<(u64, u32)>,
    pub second_half: Option<u64>,
    /// The offset in the link table of the cell the program was given.
    pub link_cell: Option<u32>,
    /// The program's inline data copy: guest address, host address and bytes.
    pub inline_data: Option<shader::InlineData>,
}

impl TranslationRecord {
    /// Whether the guest code the translation was made from holds `address`: the program's
    /// words or a linked region.
    pub fn covers(&self, address: u64) -> bool {
        let within = |start: u64, dwords: u32| (start..start + 4 * u64::from(dwords)).contains(&address);
        !self.stub && (within(self.request.guest_address, self.dwords) || self.regions.iter().any(|&(start, dwords)| within(start, dwords)))
    }

    /// Makes the translation again, as [`ProgramCache`] made it, against `targets`, with the guest
    /// code `read` gives (dwords at an address) and the interface `adjust` changes: a probe for
    /// the shader debugger. The process must have the snapshot's [`TRANSLATION_SWITCHES`] set.
    pub fn translate(&self, targets: &TranslationTargets, read: &dyn Fn(u64, usize) -> Option<Vec<u32>>, adjust: impl FnOnce(&mut ShaderInterface)) -> Result<ShaderArtifact, String> {
        let request = &self.request;
        let missing = |address: u64| format!("guest code at 0x{address:x} is not in memory");
        let words = match self.stub {
            true => vec![0xbf81_0000],
            false => read(request.guest_address, self.dwords as usize).ok_or_else(|| missing(request.guest_address))?,
        };
        let regions = self.regions.iter().map(|&(address, dwords)| Ok((address, read(address, dwords as usize).ok_or_else(|| missing(address))?))).collect::<Result<Vec<_>, String>>()?;
        let code = link::LinkedCode { regions, second_half: self.second_half };
        let mut interface = targets.interface(request);
        interface.inline_data = self.inline_data;
        interface.link_cell = self.link_cell.zip(targets.link_table).map(|(offset, table)| shader::link_requests::LinkCell { table, offset });
        adjust(&mut interface);
        let compiler = Compiler::new(targets.isa).with_precision(precision());
        let options = CompileOptions::new(targets.isa, request.stage, request.wave_size);
        let code_regions = code.code_regions();
        let linkage = Linkage { regions: &code_regions, second_half: code.second_half };
        match compiler.compile_linked(&words, options, &interface, &linkage) {
            Err(CompileError::InvalidOptions(_)) if !code.is_empty() => compiler.compile_with_interface(&words, options, &interface),
            compiled => compiled,
        }
        .map_err(|error| error.to_string())
    }
}

/// The switches a translation reads from the environment. A replay that makes translations
/// again sets them as the snapshot's process had them ([`translation_switches`]).
pub const TRANSLATION_SWITCHES: [&str; 9] = [
    "APS5_AGC_CONVERTED_IMAGES",
    "APS5_AGC_DCC_CLEAR_CODES",
    "APS5_AGC_DESCRIPTOR_PASSES",
    "APS5_AGC_GFX12_EXPANDED_MSAA4",
    "APS5_AGC_IN_PLACE",
    "APS5_AGC_OUTLINE",
    "APS5_AGC_PRECISION",
    "APS5_AGC_SPILL",
    "APS5_AGC_STUB_PROGRAMS",
];

/// The [`TRANSLATION_SWITCHES`] this process has set, with their values.
pub fn translation_switches() -> Vec<(String, String)> {
    TRANSLATION_SWITCHES.iter().filter_map(|&name| std::env::var(name).ok().map(|value| (name.to_string(), value))).collect()
}

/// An image a translated program samples, loads or stores, and where its T# comes from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImageUse {
    pub source: DescriptorSource,
    pub dword_count: u8,
    pub written: bool,
}

/// A buffer descriptor or pointer a translated program uses.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BufferUse {
    pub source: DescriptorSource,
    pub access: BufferAccess,
    pub written: bool,
    pub pointer: bool,
}

/// Translated code placed in the code arena, and what the runtime needs to know about it.
#[derive(Debug)]
pub struct Program {
    pub host_address: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
    /// Parameter exports of a vertex program.
    pub parameters: u32,
    pub scratch_bytes_per_lane: u32,
    /// The SPI_SHADER_COL_FORMAT to program instead of the guest's.
    pub spi_shader_col_format: Option<u32>,
    /// Whether the program sends GS_ALLOC_REQ; `None` when unknown.
    pub gs_alloc_req: Option<bool>,
    /// A vertex program whose translation dropped its parameter exports.
    pub drops_parameters: bool,
    /// The user-data registers (bit `n` for the `n`th) linking read as code addresses.
    pub pointer_user_data: u32,
    pub images: Vec<ImageUse>,
    pub buffers: Vec<BufferUse>,
    /// The program jumps or calls through addresses the title names when it runs.
    pub calls_out: bool,
}

/// A compute program that calls code the title names when it runs, and where its shader object
/// keeps its SH registers: what a function shader made later is linked into.
#[derive(Clone, Copy, Debug)]
struct Caller {
    request: ProgramRequest,
    /// The object's SH register array in the title's memory, and its length.
    registers: (u64, usize),
    /// The host program address, RSRC1 and RSRC2 the object holds.
    host: (u64, u32, u32),
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct CacheKey {
    address: u64,
    hash: u64,
    stage: u8,
    wave_size: u8,
    rsrc1: u32,
    rsrc2: u32,
    pixel: Option<PixelInterface>,
    regions: Vec<(u64, u64)>,
    second_half: Option<u64>,
    hull: bool,
    es_input: EsInput,
    scratch_bytes_per_lane: u32,
    inline_data: Option<shader::InlineData>,
}

/// The fixed addresses every translation is built against.
#[derive(Clone, Copy, Debug)]
pub struct TranslationTargets {
    pub isa: TargetIsa,
    pub descriptor_lut: u64,
    pub gds_buffer: u64,
    /// The texture LOD statistics table pixel shaders update.
    pub mip_stats_table: u64,
    /// GPU address of the image-report table, when the device enables image reporting.
    pub image_reports: Option<u64>,
    /// GPU address of the link request table ([`super::link_requests::LinkRequests`]).
    pub link_table: Option<u64>,
}

impl TranslationTargets {
    /// The interface a translation of `request` is built with.
    pub fn interface(&self, request: &ProgramRequest) -> ShaderInterface {
        let pixel = request.pixel;
        ShaderInterface {
            guest_pgm_rsrc1: Some(request.guest_rsrc1),
            guest_pgm_rsrc2: Some(request.guest_rsrc2),
            guest_code_address: (request.guest_address != 0).then_some(request.guest_address),
            descriptor_lut: Some(self.descriptor_lut),
            low_address_alias: cfg!(all(feature = "wddm", target_os = "windows")).then_some((
                (crate::backend::va::GUEST_WINDOW_BASE >> 32) as u32,
                (crate::backend::va::LOW_GUEST_OFFSET >> 32) as u32,
            )),
            ps_input_ena: pixel.map(|p| p.input_ena),
            ps_input_addr: pixel.map(|p| p.input_addr),
            ps_col_format: pixel.map(|p| p.col_format),
            ps_z_format: pixel.map(|p| p.z_format),
            dual_source_blend: pixel.is_some_and(|p| p.dual_source_blend),
            gds_buffer: Some(self.gds_buffer),
            mip_stats_table: pixel.map(|_| self.mip_stats_table),
            image_reports: self.image_reports,
            clear_table: None,
            // Fill programs store the host's DCC clear codes for the PS5's (D122, B97); `0` keeps
            // the PS5's codes for A/B comparisons.
            clear_codes: native_dcc(self.isa) && std::env::var("APS5_AGC_DCC_CLEAR_CODES").as_deref() != Ok("0"),
            // Diagnostics: each T# conversion runs this many times, to measure their cost (B102).
            descriptor_passes: std::env::var("APS5_AGC_DESCRIPTOR_PASSES").ok().and_then(|passes| passes.trim().parse().ok()).unwrap_or(1),
            // Descriptors converted once where loaded (D124); `0` converts every one where used,
            // for A/B comparisons.
            in_place_descriptors: std::env::var("APS5_AGC_IN_PLACE").as_deref() != Ok("0"),
            // Equal sequences of a program share a subroutine (D127): `all`, or `cold` for the
            // rare paths only. Off unless asked for, until a run on the GPU has passed with it.
            outline: shader::encode::outline::Outline::from_switch(std::env::var("APS5_AGC_OUTLINE").ok().as_deref()),
            // An expansion that borrows guest SGPRs saves only the live ones (D128); `all` saves
            // every one, for A/B comparisons.
            spilling: shader::lowering::Spilling::from_switch(std::env::var("APS5_AGC_SPILL").ok().as_deref()),
            // A T# takes its host form from the report table, where the runtime keeps it for
            // every image it knows (D130); `0` converts it in the program, for A/B comparisons.
            converted_images: std::env::var("APS5_AGC_CONVERTED_IMAGES").as_deref() != Ok("0"),
            expanded_msaa4: self.isa.is_gfx12() && request.stage == ShaderStage::Compute
                && std::env::var("APS5_AGC_GFX12_EXPANDED_MSAA4").as_deref() == Ok("1"),
            // The host renders with the title's DCC and HTILE (D111, D112): a T# that names
            // either keeps it.
            native_dcc: native_dcc(self.isa),
            attribute_ring: request.attribute_ring.map(|ring| AttributeRingAbi { address: ring.address, bytes: ring.total_bytes() }),
            vertex_stage: request.vertex_stage,
            es_input: request.es_input,
            scratch_bytes_per_lane: request.scratch_bytes_per_lane,
            ..ShaderInterface::default()
        }
    }

}

#[derive(Default)]
struct Translator {
    analyses: link::Analyses,
    /// Guest code read before, by address: reused while memory still holds the same words.
    loaded: BTreeMap<u64, Vec<u32>>,
    cache: BTreeMap<CacheKey, Arc<Program>>,
    inline_data: InlineCopies,
    /// The code address of every function shader made, in the order they were.
    functions: Vec<u64>,
    callers: Vec<Caller>,
    /// What each translation of a guest program was made from, for a frame snapshot.
    #[cfg(feature = "capture")]
    records: Vec<TranslationRecord>,
}

/// Every translated program of the process.
pub struct ProgramCache {
    pub(crate) mesh: Option<MeshPrograms>,
    /// Address of the first verified full-record toolkit fill. Program
    /// allocations are immutable and cannot be recycled in this cache.
    pub(crate) record_fill: AtomicU64,
    targets: TranslationTargets,
    code: Bump,
    memory: Arc<dyn GuestMemoryReader + Send + Sync>,
    translator: Mutex<Translator>,
    compiled: AtomicU64,
    /// Guest dwords of the programs placed, for the usage line.
    guest_dwords: std::sync::atomic::AtomicU64,
    /// Since the last usage line: nanoseconds the title's threads spent translating, all of it
    /// under `translator`, and waiting for it while another thread translated (B118).
    translating_nanos: AtomicU64,
    waiting_nanos: AtomicU64,
    /// The guest program of each link cell given out, by cell, and how many were given out.
    /// The device thread reads both on every poll: never through `translator`, which a title's
    /// thread holds for as long as a translation takes.
    link_owners: Box<[AtomicU64]>,
    link_count: AtomicU32,
}

/// Only allocated for explicit CPU-final direct mesh submissions. The
/// translation lock is never acquired by the device submission thread.
pub(crate) struct MeshPrograms {
    layout: crate::agc::cmd::mesh::DirectMesh,
    threads: u32,
    addresses: std::sync::RwLock<std::collections::BTreeSet<u64>>,
}

impl MeshPrograms {
    fn configured(isa: TargetIsa) -> crate::Result<Option<Self>> {
        if !isa.is_gfx12() || !cfg!(all(feature = "wddm", target_os = "windows")) {
            return Ok(None);
        }
        let Some(value) = std::env::var_os("APS5_AGC_GFX12_MESH_THREADS") else { return Ok(None) };
        let threads = match value.to_str() {
            Some("64") => 64,
            Some("256") => 256,
            _ => return Err(crate::Error::unsupported("expected direct mesh layout 64 or 256")),
        };
        let layout = crate::agc::cmd::mesh::DirectMesh::wave64(threads, threads, threads)?;
        Ok(Some(Self { layout, threads, addresses: Default::default() }))
    }
}

fn stage_code(stage: ShaderStage) -> u8 {
    match stage {
        ShaderStage::Compute => 0,
        ShaderStage::Vertex => 1,
        ShaderStage::Fragment => 2,
    }
}

impl ProgramCache {
    /// How many placed programs apart the usage line is printed.
    const USAGE_EVERY: usize = 2048;

    pub fn new(targets: TranslationTargets, code: Bump, memory: Arc<dyn GuestMemoryReader + Send + Sync>) -> crate::Result<Self> {
        let link_owners = (0..super::link_requests::LinkRequests::CELLS).map(|_| AtomicU64::new(0)).collect();
        let mesh = MeshPrograms::configured(targets.isa)?;
        Ok(Self { targets, code, memory, mesh, record_fill: AtomicU64::new(0), translator: Mutex::default(), compiled: AtomicU64::new(0), guest_dwords: Default::default(), translating_nanos: AtomicU64::new(0), waiting_nanos: AtomicU64::new(0), link_owners, link_count: AtomicU32::new(0) })
    }

    pub(crate) fn direct_mesh_image(&self, address: u64, count: u32,
        tables: &crate::agc::cmd::tables::TableConverter<'_>,
        copies: &super::queue::copies::TableCopies,
    ) -> crate::Result<Vec<u32>> {
        use std::borrow::Cow;
        let mesh = self.mesh.as_ref().ok_or_else(|| crate::Error::invalid("no mesh configuration"))?;
        if count == 0 || count as usize > crate::backend::host_pm4::MAX_IB_DWORDS
            || address >= 1 << 40 || address + u64::from(count) * 4 > 1 << 40 {
            return Err(crate::Error::invalid("invalid mesh submission"));
        }
        let words = self.memory.read_words(address, count as usize)?;
        mesh.layout.image(address, &words,
            |addr| mesh.addresses.read().unwrap_or_else(std::sync::PoisonError::into_inner).contains(&addr),
            |bank, addr, pairs| {
                if addr + pairs as u64 * 8 <= 1 << 40 {
                    return self.memory.read_words(addr, pairs * 2).map(Cow::Owned);
                }
                if tables.published_pairs(bank, addr, pairs) {
                    if let Some(src) = copies.published(addr, pairs * 2) {
                        // Published copies remain immutable throughout image lowering.
                        return Ok(Cow::Borrowed(src));
                    }
                }
                Err(crate::Error::invalid("unpublished mesh register table"))
            })
    }

    /// Successful program variants placed in this cache, including runtime kernels. Cache hits
    /// and failed translations do not count. Reading progress never takes the translator lock.
    pub fn compiled_shaders(&self) -> u64 {
        self.compiled.load(Ordering::Relaxed)
    }

    /// RADV's valid null pixel program, translated: what a guest SPI_SHADER_PGM_LO_PS of 0
    /// becomes. It has nothing to do with failed translations.
    pub fn null_pixel_program(&self) -> crate::Result<u64> {
        use super::link::LinkInputs;
        use shader::{ShaderStage, VertexStage};
        const WORDS: [u32; 3] = [0xf800_1890, 0, 0xbf81_0000];
        let pixel = PixelInterface { input_ena: 1 << 1, input_addr: 1 << 1, ..PixelInterface::default() };
        let request = ProgramRequest {
            guest_address: 0,
            blob_address: 0,
            blob_bytes: 0,
            stage: ShaderStage::Fragment,
            wave_size: 64,
            guest_rsrc1: 0xc0 << 12,
            guest_rsrc2: 0,
            pixel: Some(pixel),
            link: LinkInputs::default(),
            attribute_ring: None,
            vertex_stage: VertexStage::EsGs,
            es_input: shader::EsInput::Vertex,
            scratch_bytes_per_lane: 0,
        };
        self.resolve_runtime(&WORDS, &request).map(|program| program.host_address).map_err(crate::Error::unsupported)
    }

    /// Bytes of the code arena handed out so far, for a frame snapshot.
    #[cfg(feature = "capture")]
    pub fn code_bytes(&self) -> usize {
        self.code.usage().0
    }

    /// Every program translated so far: its host address, the guest program it translates and
    /// its stage (0 compute, 1 vertex, 2 pixel), for a frame snapshot.
    #[cfg(feature = "capture")]
    pub fn translations(&self) -> Vec<(u64, u64, u8)> {
        let translator = self.translator.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        translator.cache.iter().map(|(key, program)| (program.host_address, key.address, key.stage)).collect()
    }

    /// What each translation of a guest program was made from, for a frame snapshot.
    #[cfg(feature = "capture")]
    pub fn translation_records(&self) -> Vec<TranslationRecord> {
        self.translator.lock().unwrap_or_else(std::sync::PoisonError::into_inner).records.clone()
    }

    /// The fixed addresses the translations are built against.
    pub fn targets(&self) -> TranslationTargets {
        self.targets
    }

    /// Cells given out so far ([`super::link_requests::LinkRequests::take`]).
    pub fn link_cells(&self) -> u32 {
        self.link_count.load(Ordering::Acquire)
    }

    /// The guest program that has link cell `cell`.
    pub fn link_cell_owner(&self, cell: u32) -> Option<u64> {
        (cell < self.link_cells()).then(|| self.link_owners[cell as usize].load(Ordering::Acquire))
    }

    /// A link cell for the translation of the guest program at `address`, while the table has
    /// one left. Called with `translator` held, so that cells are given out one at a time.
    fn link_cell(&self, address: u64) -> Option<shader::link_requests::LinkCell> {
        use super::link_requests::LinkRequests;
        use shader::link_requests::{LinkCell, CELL_BYTES, HEADER_BYTES};
        let table = self.targets.link_table?;
        let cell = self.link_count.load(Ordering::Relaxed);
        if cell == LinkRequests::CELLS {
            super::state_report_once("the link request table is full: further programs end their waves at calls into code not linked, unreported", 11);
            return None;
        }
        self.link_owners[cell as usize].store(address, Ordering::Release);
        self.link_count.store(cell + 1, Ordering::Release);
        Some(LinkCell { table, offset: HEADER_BYTES + cell * CELL_BYTES })
    }

    /// Guest program dwords at `address`, to the end of everything the program can reach.
    fn read_program(memory: &dyn GuestMemoryReader, address: u64) -> Result<Vec<u32>, String> {
        if address == 0 {
            return Err("shader program address is null".into());
        }
        let interface = ShaderInterface { guest_code_address: Some(address), ..ShaderInterface::default() };
        let mut window = PROGRAM_WINDOW_DWORDS;
        let mut words: Vec<u32> = Vec::new();
        loop {
            if words.len() < window {
                let at = address + (words.len() * 4) as u64;
                match memory.read_up_to(at, window - words.len()) {
                    Ok(more) => words.extend(more),
                    Err(error) if words.is_empty() => return Err(error.message),
                    Err(_) => {}
                }
            }
            let extent = Compiler::new(TargetIsa::Gfx1013).analyze(&words, CompileOptions::new(TargetIsa::Gfx1013, ShaderStage::Compute, 64), &interface);
            match extent {
                Ok(ir) => {
                    words.truncate(ir.code_words);
                    return Ok(words);
                }
                Err(CompileError::Truncated { .. } | CompileError::MissingEndProgram | CompileError::InvalidBranch { .. })
                    if words.len() == window && window < PROGRAM_LIMIT_DWORDS =>
                {
                    window *= 2;
                }
                Err(error) => {
                    Self::keep(address, &words, "refused");
                    return Err(format!("guest program at 0x{address:x}: {error}"));
                }
            }
        }
    }

    /// Keeps the words of a program the translator refused (`kind` "refused") or one that calls
    /// code it could not link ("calling"), for offline analysis, when the run has a trace
    /// directory (`APS5_TRACE_DIR`).
    fn keep(address: u64, words: &[u32], kind: &str) {
        let Some(directory) = std::env::var_os("APS5_TRACE_DIR") else { return };
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let path = std::path::PathBuf::from(directory).join(format!("{kind}-program-{address:x}.bin"));
        if let Err(error) = std::fs::write(&path, bytes) {
            crate::diag!("[agc] the {kind} program at 0x{address:x} was not kept: {error}");
        }
    }

    /// Guest code at `address`: the copy read before while memory still holds those words.
    fn load_code(memory: &dyn GuestMemoryReader, loaded: &mut BTreeMap<u64, Vec<u32>>, address: u64) -> Result<Vec<u32>, String> {
        if let Some(words) = loaded.get(&address) {
            if memory.read_words(address, words.len()).ok().as_ref() == Some(words) {
                return Ok(words.clone());
            }
        }
        let words = Self::read_program(memory, address)?;
        loaded.insert(address, words.clone());
        Ok(words)
    }

    /// Whether the compute program at `address` is one `APS5_AGC_STUB_PROGRAMS` names (guest
    /// addresses in hex, comma separated): a whole-frame comparison that takes a pass of a title
    /// out of its frame, to find the pass a wrong picture comes from. Nothing is decided at
    /// record time; the program's translation is an empty one.
    fn stubbed(address: u64) -> bool {
        static STUBBED: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
        let stubbed = STUBBED.get_or_init(|| {
            let list = std::env::var("APS5_AGC_STUB_PROGRAMS").unwrap_or_default();
            let programs: Vec<u64> = list.split(',').filter_map(|text| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()).collect();
            if !programs.is_empty() {
                crate::diag!("[agc] APS5_AGC_STUB_PROGRAMS: {} compute programs do nothing: {programs:x?}", programs.len());
            }
            programs
        });
        stubbed.contains(&address)
    }

    /// Loads, links and translates the guest program `request` names. One thread at a time: the
    /// usage line says how long they took and waited.
    pub fn resolve(&self, request: &ProgramRequest) -> Result<Arc<Program>, String> {
        let asked = std::time::Instant::now();
        let mut guard = self.translator.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let held = std::time::Instant::now();
        self.waiting_nanos.fetch_add(held.duration_since(asked).as_nanos() as u64, Ordering::Relaxed);
        let program = self.resolve_held(&mut guard, request);
        self.translating_nanos.fetch_add(held.elapsed().as_nanos() as u64, Ordering::Relaxed);
        program
    }

    fn resolve_held(&self, translator: &mut Translator, request: &ProgramRequest) -> Result<Arc<Program>, String> {
        if request.stage == ShaderStage::Compute && Self::stubbed(request.guest_address) {
            // `s_endpgm`: the program's dispatches run and do nothing.
            return self.place(translator, &[0xbf81_0000], request, &Linked::default(), None);
        }
        let words = Self::load_code(&*self.memory, &mut translator.loaded, request.guest_address)?;
        let interface = self.targets.interface(request);
        let program = link::Program {
            address: request.guest_address,
            words: &words,
            hash: None,
            options: CompileOptions::new(self.targets.isa, request.stage, request.wave_size),
            interface: &interface,
        };
        let memory = self.memory.clone();
        let loaded = &mut translator.loaded;
        let linked = link::link(&Compiler::new(self.targets.isa), &program, &request.link, &translator.functions, &mut translator.analyses, &mut |address| {
            Self::load_code(&*memory, loaded, address)
        });
        // Unresolved calls can write too. Only a proven non-writer or a GPU-protected source
        // binary may read an immutable copy in place of the title's original literal storage.
        let inline_data = if (linked.stores == Some(false) || self.memory.read_only(request.blob_address, u64::from(request.blob_bytes)))
            && InlineCopies::needed(request.blob_address, request.blob_bytes, &linked.inline_buffers) {
            Some(translator.inline_data.capture(&self.code, &*self.memory, request.blob_address, request.blob_bytes).map_err(|error| error.message)?)
                .filter(|data| linked.stores == Some(false) || data.read_only)
        } else { None };
        self.place(translator, &words, request, &linked, inline_data)
    }

    /// Host code for a runtime-owned gfx1013 program of `request`'s stage and interface, translated
    /// as guest programs are (the no-op pixel program of draws without one).
    pub fn resolve_runtime(&self, words: &[u32], request: &ProgramRequest) -> Result<Arc<Program>, String> {
        let mut guard = self.translator.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let translator = &mut *guard;
        self.place(translator, words, request, &Linked::default(), None)
    }

    /// Host code for a runtime-owned gfx1013 compute kernel.
    pub fn resolve_kernel(&self, words: &[u32], rsrc1: u32, rsrc2: u32, wave_size: u8) -> Result<Arc<Program>, String> {
        let request = ProgramRequest {
            guest_address: 0,
            blob_address: 0,
            blob_bytes: 0,
            stage: ShaderStage::Compute,
            wave_size,
            guest_rsrc1: rsrc1,
            guest_rsrc2: rsrc2,
            pixel: None,
            link: LinkInputs::default(),
            attribute_ring: None,
            vertex_stage: VertexStage::EsGs,
            es_input: EsInput::Vertex,
            scratch_bytes_per_lane: 0,
        };
        self.resolve_runtime(words, &request)
    }

    fn place(&self, translator: &mut Translator, words: &[u32], request: &ProgramRequest, linked: &Linked, inline_data: Option<shader::InlineData>) -> Result<Arc<Program>, String> {
        let (regions, second_half) = linked.code.key();
        let key = CacheKey {
            address: request.guest_address,
            hash: hash_words(words),
            stage: stage_code(request.stage),
            wave_size: request.wave_size,
            rsrc1: request.guest_rsrc1,
            rsrc2: request.guest_rsrc2,
            pixel: request.pixel,
            regions,
            second_half,
            hull: request.vertex_stage == VertexStage::LsHs,
            es_input: request.es_input,
            scratch_bytes_per_lane: request.scratch_bytes_per_lane,
            inline_data,
        };
        if let Some(program) = translator.cache.get(&key) {
            return Ok(program.clone());
        }
        let mut interface = self.targets.interface(request);
        interface.inline_data = inline_data;
        // A call into code the title names only when the program runs reports its target.
        interface.link_cell = if linked.unlinked { self.link_cell(request.guest_address) } else { None };
        let compiler = Compiler::new(self.targets.isa).with_precision(precision());
        let options = CompileOptions::new(self.targets.isa, request.stage, request.wave_size);
        let code_regions = linked.code.code_regions();
        let linkage = Linkage { regions: &code_regions, second_half: linked.code.second_half };
        let mut used = linked.code.clone();
        let artifact = match compiler.compile_linked(words, options, &interface, &linkage) {
            Err(CompileError::InvalidOptions(_)) if !linked.code.is_empty() => {
                used = link::LinkedCode::default();
                compiler.compile_with_interface(words, options, &interface)
            }
            compiled => compiled,
        }
        .map_err(|error| {
            Self::keep(request.guest_address, words, "refused");
            if let Some(directory) = std::env::var_os("APS5_TRACE_DIR") {
                let stem = std::path::PathBuf::from(directory).join(format!("refused-program-{:x}", request.guest_address));
                let metadata = format!("guest=0x{:x}\nerror={error}\nrequest={request:#?}\ninterface={interface:#?}\noptions={options:#?}\nregions={:?}\nsecond_half={:?}\n", request.guest_address, used.regions.iter().map(|(address, words)| (*address, words.len())).collect::<Vec<_>>(), used.second_half);
                if let Err(failure) = std::fs::write(stem.with_extension("txt"), metadata) {
                    crate::diag!("[agc] failed translation metadata was not kept: {failure}");
                }
                for (address, words) in &used.regions {
                    Self::keep(*address, words, "linked");
                }
            }
            error.to_string()
        })?;
        if link::coverage(&artifact.external_targets, &request.link, &used) != artifact.external_targets.len() {
            // A jump to another program through user data is not linked; the
            // translation's dispatch stub reports it when a wave takes it.
            let targets: Vec<String> = artifact.external_targets.iter().map(|target| {
                let through = target.sgpr.map_or("a computed address".to_string(), |sgpr| format!("s[{sgpr}:{}]", sgpr + 1));
                format!("{} at +0x{:x} through {through}", if target.call { "call" } else { "jump" }, target.pc)
            }).collect();
            super::state_report_once(&format!("guest program 0x{:x} ({:?}, wave{}, {} dwords) jumps to code outside it that only user data names: {}{}",
                request.guest_address, request.stage, request.wave_size, words.len(), targets.join(", "),
                if linked.notes.is_empty() { String::new() } else { format!("; {}", linked.notes.join("; ")) }), 10);
            Self::keep(request.guest_address, words, "calling");
        }
        let host_address = self.code.put(&artifact.code, 256).map_err(|error| error.message)?;
        // The arena is CPU write-combined memory the GPU reads as code once a submission refers
        // to it: drain the write-combining buffers now.
        fence(Ordering::SeqCst);
        if interface.clear_codes && artifact.buffer_fill.is_some() {
            crate::diag!("[agc] guest program 0x{:x} is a buffer fill: it stores the host's DCC clear codes for the PS5's", request.guest_address);
        }
        if artifact.missed_image_reports != 0 {
            crate::diag!(
                "[agc] guest program 0x{:x} ({:?}, wave{}) has {} T# conversions without report registers",
                request.guest_address, request.stage, request.wave_size, artifact.missed_image_reports,
            );
        }
        if let Some(directory) = std::env::var_os("APS5_AGC_SHADER_DUMP") {
            let directory = std::path::PathBuf::from(directory);
            let dump = || -> std::io::Result<()> {
                std::fs::create_dir_all(&directory)?;
                let stem = directory.join(format!("{host_address:x}"));
                let guest: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                std::fs::write(stem.with_extension("guest.bin"), guest)?;
                std::fs::write(stem.with_extension("host.bin"), artifact.code_bytes())?;
                // `program_words`: the instructions; the words after them are the translation's data.
                let metadata = format!("guest=0x{:x}\nhost=0x{host_address:x}\nrsrc1=0x{:x}\nrsrc2=0x{:x}\nprogram_words={}\noptions={:#?}\nlinked_region_count={}\nguest_bin_contains_entry_only=true\nrequest={request:#?}\ninterface={interface:#?}\ndescriptors={:#?}\npointers={:#?}\n",
                    request.guest_address, artifact.pgm_rsrc1, artifact.pgm_rsrc2, artifact.program().len(), artifact.options, used.code_regions().len(), artifact.descriptor_uses, artifact.pointer_uses);
                std::fs::write(stem.with_extension("txt"), metadata)
            };
            if let Err(error) = dump() {
                crate::diag!("[shader-map] dump failed for 0x{host_address:x}: {error}");
            }
            crate::diag!("[shader-map] host=0x{host_address:x} guest=0x{:x} stage={:?} wave={} code_dwords={} user_sgprs={} rsrc1=0x{:x} rsrc2=0x{:x}",
                request.guest_address, request.stage, request.wave_size, artifact.code.len(), artifact.user_sgpr_count, artifact.pgm_rsrc1, artifact.pgm_rsrc2);
        }
        let program = Arc::new(Program {
            host_address,
            rsrc1: artifact.pgm_rsrc1,
            rsrc2: artifact.pgm_rsrc2,
            parameters: artifact.exports.param_count(),
            scratch_bytes_per_lane: artifact.scratch_bytes_per_lane,
            spi_shader_col_format: artifact.spi_shader_col_format,
            gs_alloc_req: linked.gs_alloc_req,
            drops_parameters: artifact.ngg.as_ref().is_some_and(|ngg| ngg.param_count > 0 && ngg.attribute_ring_relocations.is_none()),
            pointer_user_data: linked
                .pointer_sgprs
                .iter()
                .filter_map(|&sgpr| sgpr.checked_sub(request.link.user_data_sgpr))
                .filter(|&register| register < 32)
                .fold(0u64, |mask, register| mask | 3 << register) as u32,
            images: image_uses(&artifact),
            buffers: buffer_uses(&artifact),
            calls_out: linked.unlinked,
        });
        #[cfg(feature = "capture")]
        if request.guest_address != 0 {
            translator.records.push(TranslationRecord {
                host_address,
                request: *request,
                dwords: words.len() as u32,
                stub: words == [0xbf81_0000] && request.stage == ShaderStage::Compute && Self::stubbed(request.guest_address),
                regions: used.regions.iter().map(|(address, words)| (*address, words.len() as u32)).collect(),
                second_half: used.second_half,
                link_cell: interface.link_cell.map(|cell| cell.offset),
                inline_data: interface.inline_data,
            });
        }
        if self.targets.isa.is_gfx12() && request.stage == ShaderStage::Compute
            && request.wave_size == 64 && request.link.user_sgprs == 8
            && request.guest_rsrc1 == 0x402c0041 && request.guest_rsrc2 == 0x90
            && artifact.pgm_rsrc1 == 0x400c0001 && artifact.pgm_rsrc2 == 0x90
            && used.is_empty() && crate::agc::cmd::tables::htile::direct::uniform_fill(words)
        {
            let _ = self.record_fill.compare_exchange(0, host_address, Ordering::Release, Ordering::Relaxed);
        }
        if request.es_input == EsInput::Mesh1d {
            if let Some(mesh) = &self.mesh {
                mesh.addresses.write().unwrap_or_else(std::sync::PoisonError::into_inner).insert(host_address);
            }
        }
        translator.cache.insert(key, program.clone());
        self.compiled.fetch_add(1, Ordering::Relaxed);
        let cache = &translator.cache;
        let guest = self.guest_dwords.fetch_add(words.len() as u64, Ordering::Relaxed) + words.len() as u64;
        if cache.len() % Self::USAGE_EVERY == 0 {
            let (used, bytes) = self.code.usage();
            let seconds = |nanos: &AtomicU64| nanos.swap(0, Ordering::Relaxed) as f64 * 1e-9;
            crate::diag!("[agc] programs: {} translated from {} MiB of guest code, {} of {} MiB of the code arena used; the last {} took {:.2} s of translation, and the threads that asked waited {:.2} s for one another",
                cache.len(), guest * 4 >> 20, used >> 20, bytes >> 20, Self::USAGE_EVERY, seconds(&self.translating_nanos), seconds(&self.waiting_nanos));
        }
        Ok(program)
    }
}

/// The host renders with the title's DCC and HTILE (D111, D112): a T# that names either keeps
/// it, in the translated programs and in the report table's converted part alike.
pub fn native_dcc(isa: TargetIsa) -> bool {
    isa == TargetIsa::Gfx115
}

#[cfg(test)]
#[path = "../../../tests/unit/gpu/agc/program_progress.rs"]
mod progress_tests;

#[cfg(test)]
#[path = "../../../tests/unit/gpu/agc/program_geometry.rs"]
mod geometry_tests;

/// How the guest's unfused multiply-adds (`v_mad_f32`, `v_mac_f32`, `v_madak`/`v_madmk`)
/// translate: as one FMA, which rounds once (D129), or with `APS5_AGC_PRECISION=exact` as the
/// PS5 rounds them (a multiply, then an add).
fn precision() -> shader::PrecisionMode {
    static PRECISION: std::sync::OnceLock<shader::PrecisionMode> = std::sync::OnceLock::new();
    *PRECISION.get_or_init(|| {
        let precision = shader::PrecisionMode::from_switch(std::env::var("APS5_AGC_PRECISION").ok().as_deref());
        if precision == shader::PrecisionMode::Exact {
            crate::diag!("[agc] APS5_AGC_PRECISION=exact: unfused multiply-adds translate to a multiply and an add");
        }
        precision
    })
}

/// The image uses of an artifact, each once; `image_get_resinfo` reads only the descriptor.
fn image_uses(artifact: &ShaderArtifact) -> Vec<ImageUse> {
    let mut images: Vec<ImageUse> = Vec::new();
    for used in &artifact.descriptor_uses {
        if used.kind != ResourceKind::ImageDescriptor || used.access == DescriptorAccess::Queried {
            continue;
        }
        let image = ImageUse { source: used.source.clone(), dword_count: used.dword_count, written: used.access == DescriptorAccess::Written };
        if !images.contains(&image) {
            images.push(image);
        }
    }
    images
}

fn buffer_uses(artifact: &ShaderArtifact) -> Vec<BufferUse> {
    artifact
        .descriptor_uses
        .iter()
        .filter(|used| used.kind == ResourceKind::BufferDescriptor)
        .filter_map(|used| Some(BufferUse { source: used.source.clone(), access: used.buffer_access?, written: used.access == DescriptorAccess::Written, pointer: false }))
        .chain(artifact.pointer_uses.iter().filter_map(|used| {
            Some(BufferUse { source: used.source.clone(), access: used.buffer_access?, written: used.access == DescriptorAccess::Written, pointer: true })
        }))
        .collect()
}

/// SH and context dwords of a shader object's registers, from the guest's definitions.
mod object {
    use crate::amd::defs::gfx10 as g;
    const fn sh(offset: u32) -> u32 {
        (offset - 0xb000) / 4
    }
    const fn cx(offset: u32) -> u32 {
        (offset - 0x2_8000) / 4
    }
    /// Per stage: program address (LO, HI follows), RSRC1, RSRC2, and the back half's address of
    /// a merged stage.
    pub const COMPUTE: [u32; 3] = [sh(g::COMPUTE_PGM_LO::OFFSET), sh(g::COMPUTE_PGM_RSRC1::OFFSET), sh(g::COMPUTE_PGM_RSRC2::OFFSET)];
    pub const PIXEL: [u32; 3] = [sh(g::SPI_SHADER_PGM_LO_PS::OFFSET), sh(g::SPI_SHADER_PGM_RSRC1_PS::OFFSET), sh(g::SPI_SHADER_PGM_RSRC2_PS::OFFSET)];
    pub const GEOMETRY: [u32; 4] = [sh(g::SPI_SHADER_PGM_LO_ES::OFFSET), sh(g::SPI_SHADER_PGM_RSRC1_GS::OFFSET), sh(g::SPI_SHADER_PGM_RSRC2_GS::OFFSET), sh(g::SPI_SHADER_PGM_LO_GS::OFFSET)];
    pub const HULL: [u32; 4] = [sh(g::SPI_SHADER_PGM_LO_LS::OFFSET), sh(g::SPI_SHADER_PGM_RSRC1_HS::OFFSET), sh(g::SPI_SHADER_PGM_RSRC2_HS::OFFSET), sh(g::SPI_SHADER_PGM_LO_HS::OFFSET)];
    pub const PS_INPUT_ENA: u32 = cx(g::SPI_PS_INPUT_ENA::OFFSET);
    pub const PS_INPUT_ADDR: u32 = cx(g::SPI_PS_INPUT_ADDR::OFFSET);
    pub const PS_IN_CONTROL: u32 = cx(g::SPI_PS_IN_CONTROL::OFFSET);
    pub const Z_FORMAT: u32 = cx(g::SPI_SHADER_Z_FORMAT::OFFSET);
    pub const COL_FORMAT: u32 = cx(g::SPI_SHADER_COL_FORMAT::OFFSET);
    pub const VS_OUT_CONFIG: u32 = cx(g::SPI_VS_OUT_CONFIG::OFFSET);
    pub const GS_ONCHIP_CNTL: u32 = cx(g::VGT_GS_ONCHIP_CNTL::OFFSET);
    pub const ESGS_ITEM: u32 = cx(g::VGT_ESGS_RING_ITEMSIZE::OFFSET);
    pub const OUTPUT_LIMIT: u32 = cx(g::GE_MAX_OUTPUT_PER_SUBGROUP::OFFSET);

    pub fn direct_mesh(stages: u32, regs: &[crate::agc::ShaderRegister], threads: u32) -> bool {
        // The local size is asserted by the caller. These registers bound
        // exports independently and must corroborate that specific layout.
        stages == 0x82030
            && super::register(regs, GS_ONCHIP_CNTL) == Some(0x400801)
            && super::register(regs, OUTPUT_LIMIT) == Some(threads)
            && super::register(regs, cx(g::VGT_GS_MAX_VERT_OUT::OFFSET)) == Some(threads)
            && super::register(regs, cx(g::GE_NGG_SUBGRP_CNTL::OFFSET)) == Some(threads)
    }

    /// Restrict the optional four-DWORD ABI to non-passthrough PRIMGEN.
    /// Reject fast launch, tessellation and unknown stage routes before
    /// looking up registers. A missing output bound is not a zero bound.
    pub fn geometry4(stages: u32, cx: &[crate::agc::ShaderRegister]) -> bool {
        const WAVE32: u32 = 1 << 22;
        const PRIMGEN: u32 = 1 << 13;
        const REAL_ES_GS: u32 = (2 << 3) | (1 << 5);
        let route = stages & !WAVE32;
        (route == PRIMGEN || route == (PRIMGEN | REAL_ES_GS))
            && super::register(cx, ESGS_ITEM) == Some(4)
            && matches!(super::register(cx, OUTPUT_LIMIT), Some(1..=256))
    }
}

fn register(registers: &[crate::agc::ShaderRegister], offset: u32) -> Option<u32> {
    registers.iter().find(|register| register.offset == offset).map(|register| register.value)
}

fn set(registers: &mut [crate::agc::ShaderRegister], offset: u32, value: u32) -> bool {
    match registers.iter_mut().find(|register| register.offset == offset) {
        Some(register) => {
            register.value = value;
            true
        }
        None => false,
    }
}

impl ProgramCache {
    /// Translates the program of a new shader object and puts host values into its registers: the program address, RSRC1 and RSRC2, and per stage the colour export
    /// formats and parameter count. GE_CNTL keeps a valid guest layout, with the shader's
    /// on-chip subgroup counts folded in. The ABI stages these edits privately and
    /// publishes the shader object only after this method succeeds.
    pub fn translate_object(
        &self,
        object: crate::agc::target::ShaderObject<'_>,
        attribute_ring: AttributeRing,
        translation_scratch: &std::sync::atomic::AtomicU32,
    ) -> Result<(), String> {
        use crate::agc::target::ShaderObject;
        const GS_W32_EN: u32 = 1 << 22;
        const HS_W32_EN: u32 = 1 << 21;
        const CS_W32_EN: u32 = 1 << 15;
        const NGG_USER_DATA_SGPR: u8 = 8;
        // VGT_SHADER_STAGES_EN.ES_EN [4:3] = ES_STAGE_DS: the NGG program's ES part is a domain
        // shader.
        const ES_STAGE_DS: u32 = 1;
        let ShaderObject { kind, code_address, code_bytes, embedded_constant_bytes, sh, sh_address, cx, ge_cntl, stages, dispatch_modifier, scratch_bytes_per_lane } = object;
        if kind == 2 {
            if let Some(ge_cntl) = ge_cntl {
                let onchip = register(cx, object::GS_ONCHIP_CNTL).unwrap_or(0);
                ge_cntl.value = super::fields::guest_ge_cntl(ge_cntl.value, onchip)?;
            }
        }
        let es_input = if let Some(mesh) = self.mesh.as_ref().filter(|_| kind == 2 && stages & (3 << 19) != 0) {
            if !object::direct_mesh(stages, cx, mesh.threads) {
                return Err("shader does not match the selected direct mesh layout".into());
            }
            mesh.layout.input()
        } else if kind == 2 && (stages >> 3) & 3 == ES_STAGE_DS {
            EsInput::Domain
        } else if kind == 2 && self.targets.isa.is_gfx12() && object::geometry4(stages, cx)
            && std::env::var("APS5_AGC_GFX12_GEOMETRY4").as_deref() == Ok("1")
        {
            EsInput::Geometry4
        } else {
            EsInput::Vertex
        };
        let (registers, stage, wave, user_data_sgpr, vertex_stage, second): (&[u32], ShaderStage, u8, u8, VertexStage, Option<u32>) = match kind {
            0 => (&object::COMPUTE, ShaderStage::Compute, if dispatch_modifier & CS_W32_EN != 0 { 32 } else { 64 }, 0, VertexStage::EsGs, None),
            1 => {
                let control = register(cx, object::PS_IN_CONTROL).unwrap_or(0);
                (&object::PIXEL, ShaderStage::Fragment, if control & (1 << 15) != 0 { 32 } else { 64 }, 0, VertexStage::EsGs, None)
            }
            2 => (&object::GEOMETRY, ShaderStage::Vertex, if stages & GS_W32_EN != 0 { 32 } else { 64 }, NGG_USER_DATA_SGPR, VertexStage::EsGs, Some(object::GEOMETRY[3])),
            3 => (&object::HULL, ShaderStage::Vertex, if stages & HS_W32_EN != 0 { 32 } else { 64 }, NGG_USER_DATA_SGPR, VertexStage::LsHs, Some(object::HULL[3])),
            _ => return Ok(()),
        };
        let (lo, rsrc1_at, rsrc2_at) = (registers[0], registers[1], registers[2]);
        let address = |sh: &[crate::agc::ShaderRegister], at: u32| -> Option<u64> {
            Some(u64::from(register(sh, at)?) << 8 | u64::from(register(sh, at + 1).unwrap_or(0) & 0xff) << 40)
        };
        let guest = address(sh, lo).ok_or("the object has no program address")?;
        {
            let translator = self.translator.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if translator.cache.values().any(|program| program.host_address == guest) { return Ok(()); }
        }
        if code_address == 0 || code_address % 4 != 0 || code_bytes == 0 || code_bytes % 4 != 0 || embedded_constant_bytes > code_bytes {
            return Err("the shader object has an invalid inline data extent".into());
        }
        let place = |sh: &mut [crate::agc::ShaderRegister], host: u64| {
            set(sh, lo, (host >> 8) as u32);
            set(sh, lo + 1, (host >> 40) as u32 & 0xff);
        };
        let rsrc1 = register(sh, rsrc1_at).unwrap_or(0);
        let rsrc2 = register(sh, rsrc2_at).unwrap_or(0);
        let pixel = (stage == ShaderStage::Fragment).then(|| PixelInterface {
            input_ena: register(cx, object::PS_INPUT_ENA).unwrap_or(0),
            input_addr: register(cx, object::PS_INPUT_ADDR).unwrap_or(0),
            col_format: register(cx, object::COL_FORMAT).unwrap_or(0),
            z_format: register(cx, object::Z_FORMAT).unwrap_or(0),
            dual_source_blend: false,
        });
        // USER_SGPR [5:1]; the graphics stages' 32 registers need USER_SGPR_MSB [27] too.
        let loaded = if stage == ShaderStage::Compute { ((rsrc2 >> 1) & 0x1f).min(16) } else { ((rsrc2 >> 1) & 0x1f) | ((rsrc2 >> 27) & 1) << 5 };
        let request = ProgramRequest {
            guest_address: guest,
            blob_address: code_address,
            blob_bytes: if embedded_constant_bytes != 0 { code_bytes } else { 0 },
            stage,
            wave_size: wave,
            guest_rsrc1: rsrc1,
            guest_rsrc2: rsrc2,
            pixel,
            link: LinkInputs {
                second_half: second.and_then(|at| address(sh, at)).unwrap_or(0),
                user_data: [0; 32],
                user_data_sgpr,
                user_sgprs: loaded.min(32) as u8,
                // User data is not known when the object is made.
                unknown_user_data: u32::MAX,
            },
            attribute_ring: (kind == 2).then_some(attribute_ring),
            vertex_stage,
            es_input,
            scratch_bytes_per_lane,
        };
        let program = self.resolve(&request)?;
        if kind == 2 {
            if program.gs_alloc_req == Some(false) {
                return Err("the NGG vertex program never sends GS_ALLOC_REQ".into());
            }
            if program.drops_parameters {
                return Err("the vertex translation lost parameter exports".into());
            }
        }
        let extra = program.scratch_bytes_per_lane.saturating_sub(scratch_bytes_per_lane);
        translation_scratch.fetch_max(extra, Ordering::AcqRel);
        match kind {
            1 => {
                if let Some(format) = program.spi_shader_col_format {
                    set(cx, object::COL_FORMAT, format);
                }
            }
            2 => {
                let parameters = program.parameters;
                if !set(cx, object::VS_OUT_CONFIG, (parameters.max(1) - 1) << 1 | u32::from(parameters == 0) << 7) && parameters != 0 {
                    return Err("the vertex program exports parameters but its object sets no SPI_VS_OUT_CONFIG".into());
                }
                if program.gs_alloc_req == Some(false) {
                    return Err("the NGG vertex program never sends GS_ALLOC_REQ, so the geometry engine would wait for it forever".into());
                }
                if program.drops_parameters {
                    return Err("the translated vertex program dropped its parameter exports, which had no attribute ring".into());
                }
            }
            _ => {}
        }
        place(sh, program.host_address);
        set(sh, rsrc1_at, program.rsrc1);
        set(sh, rsrc2_at, program.rsrc2);
        // A function shader made later is linked into this program too.
        if kind == 0 && program.calls_out && sh_address != 0 {
            let caller = Caller { request, registers: (sh_address, sh.len()), host: (program.host_address, program.rsrc1, program.rsrc2) };
            let mut translator = self.translator.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            translator.callers.retain(|held| held.registers.0 != sh_address);
            translator.callers.push(caller);
        }
        Ok(())
    }

    /// A function shader was made, with its code at `address`: every program that calls code
    /// the title names when it runs is translated again with it linked, and its shader object
    /// gets the new program. Programs made from now on take it in when they are translated.
    /// The work is one translation per such program, where the function shader is made.
    pub fn add_function(&self, address: u64, _bytes: u32, translation_scratch: &std::sync::atomic::AtomicU32) -> Result<(), String> {
        let callers = {
            let mut translator = self.translator.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if address == 0 || translator.functions.contains(&address) {
                return Ok(());
            }
            translator.functions.push(address);
            translator.callers.clone()
        };
        let mut linked = 0;
        for caller in &callers {
            let program = match self.resolve(&caller.request) {
                Ok(program) => program,
                Err(error) => {
                    super::state_report_once(&format!("the function shader at 0x{address:x} is not linked into guest program 0x{:x}: {error}", caller.request.guest_address), 12);
                    continue;
                }
            };
            let host = (program.host_address, program.rsrc1, program.rsrc2);
            if host == caller.host || !self.rebind(caller, host) {
                continue;
            }
            translation_scratch.fetch_max(program.scratch_bytes_per_lane.saturating_sub(caller.request.scratch_bytes_per_lane), Ordering::AcqRel);
            let mut translator = self.translator.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(held) = translator.callers.iter_mut().find(|held| held.registers == caller.registers) {
                held.host = host;
            }
            linked += 1;
        }
        crate::diag!("[agc] function shader at 0x{address:x}: linked into {linked} of {} programs that call functions", callers.len());
        Ok(())
    }

    /// Puts the program `host` (address, RSRC1, RSRC2) into the SH registers of `caller`'s
    /// shader object, where the title keeps them, and makes their host form known to the
    /// encoders as `sceAgcCreateShader` did. `false` when the array no longer holds what this
    /// cache put there: the title took the memory for something else.
    fn rebind(&self, caller: &Caller, (address, rsrc1, rsrc2): (u64, u32, u32)) -> bool {
        let (at, count) = caller.registers;
        let Ok(words) = self.memory.read_words(at, 2 * count) else { return false };
        let mut pairs: Vec<crate::agc::ShaderRegister> = words.chunks_exact(2).map(|pair| crate::agc::ShaderRegister { offset: pair[0], value: pair[1] }).collect();
        let [lo, rsrc1_at, rsrc2_at] = object::COMPUTE;
        let halves = |address: u64| ((address >> 8) as u32, (address >> 40) as u32 & 0xff);
        let (old, old_rsrc1, old_rsrc2) = caller.host;
        let held = [lo, lo + 1, rsrc1_at, rsrc2_at].map(|offset| register(&pairs, offset));
        if held != [Some(halves(old).0), Some(halves(old).1), Some(old_rsrc1), Some(old_rsrc2)] {
            return false;
        }
        // RSRC first: the old program runs with the registers of the new one, which holds its
        // code and more, but not the new program with the old registers.
        for (offset, value) in [(rsrc1_at, rsrc1), (rsrc2_at, rsrc2), (lo + 1, halves(address).1), (lo, halves(address).0)] {
            let index = pairs.iter().position(|pair| pair.offset == offset).expect("found above");
            pairs[index].value = value;
            // SAFETY: the value of a pair of the object's array, which held this cache's values
            // when it was read above.
            unsafe { ((at + index as u64 * 8 + 4) as *mut u32).write_volatile(value) };
        }
        if let Ok(encoders) = crate::agc::cmd::Encoders::get() {
            if let Err(error) = encoders.tables().register_shader(crate::ir::RegisterBank::Shader, at, &pairs) {
                super::state_report_once(&format!("the linked program of the shader object at 0x{at:x} is not registered: {}", error.message), 12);
            }
        }
        true
    }
}
