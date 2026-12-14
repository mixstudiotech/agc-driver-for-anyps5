//! The AMD AGC target, its graphics queue state, and its shader and resource objects.

pub mod arena;
#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
pub mod device;
pub mod fields;
#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
pub mod frame;
#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
pub mod image_reports;
pub mod link_requests;
#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
pub mod target_dump;
pub mod link;
#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
pub mod present;
pub mod program;
pub mod queue;
mod registers;
#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
pub mod services;
pub mod shadow;
#[cfg(all(feature = "wddm", feature = "capture", target_os = "windows"))]
pub mod snapshot;
pub mod surface;
pub mod sync;

use crate::agc::header;
use crate::agc::target::{ShaderObject, Target};
use crate::amd::defs::pkt3;
use crate::ir::RegisterBank;
use crate::{Error, Result};
use shader::TargetIsa;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock, RwLock};

/// A one-dword NOP: PKT3 NOP with the reserved count 0x3fff, as radv pads command buffers.
pub const NOP_PAD: u32 = 0xffff_1000;
/// The largest NOP with a body: count 0x3ffe (0x3fff means the one-dword form).
const NOP_MAX_DWORDS: usize = 0x4000;

/// The host GPU generation used by the queue preamble and register shadow.
#[derive(Clone, Copy, Debug)]
pub struct Generation {
    gfx12: bool,
}

static GFX115: Generation = Generation { gfx12: false };
static GFX12: Generation = Generation { gfx12: true };

impl Generation {
    /// The generation of host `isa`.
    pub fn of(isa: TargetIsa) -> Result<&'static Self> {
        match isa {
            TargetIsa::Gfx115 => Ok(&GFX115),
            TargetIsa::Gfx12 => Ok(&GFX12),
            other => Err(Error::unsupported(format!(
                "Agc targets gfx11.5 (RDNA3.5) and gfx12 hosts, not {}",
                other.name()
            ))),
        }
    }

}

/// Fills `out` with NOP packets.
pub fn nop(out: &mut [u32]) {
    let mut rest = out;
    while !rest.is_empty() {
        let chunk = rest.len().min(NOP_MAX_DWORDS);
        let (packet, tail) = rest.split_at_mut(chunk);
        if chunk == 1 {
            packet[0] = NOP_PAD;
        } else {
            packet[0] = header(pkt3::NOP, chunk as u32, 0).expect("NOP sizes are in range");
            packet[1..].fill(0);
        }
        rest = tail;
    }
}

/// Dwords of the type-3 packet with this header (1 for the one-dword NOP).
pub fn packet_dwords(header: u32) -> Option<usize> {
    if header >> 30 != 3 {
        return None;
    }
    let count = (header >> 16) & 0x3fff;
    let opcode = (header >> 8) & 0xff;
    if opcode == pkt3::NOP && count == 0x3fff {
        return Some(1);
    }
    Some(count as usize + 2)
}

/// Defer automatic selection until the platform opens the adapter. Encoders and shader
/// programs remain unpublished until its identity and generation have been checked.
pub fn default_target() -> Box<dyn Target> {
    let amd = Amd { isa: OnceLock::new(), shared: AmdShared::default() };
    if let Ok(name) = std::env::var("APS5_AGC_TARGET") {
        match name.as_str() {
            "gfx12" => { let _ = amd.isa.set(TargetIsa::Gfx12); }
            "gfx115" | "gfx1151" => { let _ = amd.isa.set(TargetIsa::Gfx115); }
            _ => {}
        }
    }
    Box::new(amd)
}

pub struct Amd {
    isa: OnceLock<TargetIsa>,
    shared: AmdShared,
}

impl Amd {
    pub fn new(isa: TargetIsa) -> Result<Self> {
        Generation::of(isa)?;
        Ok(Self { isa: OnceLock::from(isa), shared: AmdShared::default() })
    }

    pub fn shared(&self) -> &AmdShared {
        &self.shared
    }

    /// A later open must never reinterpret already recorded PM4 or compiled programs.
    pub fn adopt(&self, isa: TargetIsa) -> Result<()> {
        Generation::of(isa)?;
        let expected = *self.isa.get_or_init(|| isa);
        if expected != isa {
            return Err(Error::unsupported(format!(
                "AGC target {} conflicts with selected adapter {}", expected.name(), isa.name()
            )));
        }
        Ok(())
    }
}

impl Target for Amd {
    fn compiled_shaders(&self) -> u64 {
        self.shared.programs.get().map_or(0, |programs| programs.programs.compiled_shaders())
    }

    #[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
    fn open(&self, flips: Arc<crate::agc::driver::flips::Flips>, arena: Arc<crate::agc::driver::anyps5::Anyps5>) -> Result<Box<dyn crate::agc::driver::device::Engine>> {
        Ok(Box::new(device::HostDevice::open(self, flips, arena)?))
    }

    fn shader_created(&self, shader: ShaderObject<'_>) -> Result<()> {
        self.shared.programs.get()
            .ok_or_else(|| Error::unsupported("AGC device has not initialized"))?
            .translate(shader)
    }

    fn function_created(&self, code_address: u64, code_bytes: u32) -> Result<()> {
        let programs = self.shared.programs.get().ok_or_else(|| Error::unsupported("AGC device has not initialized"))?;
        programs.programs.add_function(code_address, code_bytes, &programs.translation_scratch).map_err(Error::unsupported)
    }
}

/// Shader translation shared by the device and the game's shader-creation calls.
#[derive(Default)]
pub struct AmdShared {
    pub programs: OnceLock<Arc<HostPrograms>>,
}

/// Shader translation as the host device provides it: the program cache and the attribute
/// ring translated vertex programs export through. `sceAgcCreateShader` translates each object's
/// program here; the object's registers then hold host values the conversion passes through.
pub struct HostPrograms {
    active: RwLock<bool>,
    pub programs: program::ProgramCache,
    pub attribute_ring: crate::gpu::state_block::AttributeRing,
    /// The most scratch a translation added per lane so far.
    pub translation_scratch: std::sync::atomic::AtomicU32,
}

impl HostPrograms {
    pub fn new(programs: program::ProgramCache, attribute_ring: crate::gpu::state_block::AttributeRing) -> Self {
        Self {
            active: RwLock::new(true),
            programs,
            attribute_ring,
            translation_scratch: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// The device is closing or has failed: no more translations.
    pub fn close(&self) {
        *self.active.write().expect("shader program lifetime") = false;
    }

    fn translate(&self, shader: ShaderObject<'_>) -> Result<()> {
        // The translation can be running on a guest thread when the device closes.
        // Retain the mapping until the final program upload finishes.
        let active = self.active.read().expect("shader program lifetime");
        if !*active {
            return Err(Error::new(crate::ErrorKind::DeviceLost, "the device is closed or has failed"));
        }
        self.programs.translate_object(shader, self.attribute_ring, &self.translation_scratch).map_err(Error::unsupported)
    }
}

/// Prints each reason `what` once per process. The reasons seen are kept in a table that is only
/// added to, so one that was printed never prints again, however many others there are; once the
/// table is full, new reasons are not printed either. (A printed line is a write to the log file:
/// a reason that kept returning once cost the device thread most of its time on Yotei.)
pub(crate) fn state_report_once(what: &str, seed: u32) {
    use std::sync::atomic::AtomicU64;
    const SLOTS: usize = 2048;
    static SEEN: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
    let tag = crate::agc::cache::key(what.bytes().map(u64::from).chain([u64::from(seed)]));
    let mut index = tag as usize % SLOTS;
    for _ in 0..SLOTS {
        match SEEN[index].compare_exchange(0, tag, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                crate::diag!("[agc] {what}");
                return;
            }
            Err(seen) if seen == tag => return,
            Err(_) => index = (index + 1) % SLOTS,
        }
    }
}

/// With `APS5_AGC_TRACE_SERVICE=1`, traces WDDM paging fences and mirror mappings.
pub(crate) fn service_trace(step: std::fmt::Arguments<'_>) {
    static START: OnceLock<Option<std::time::Instant>> = OnceLock::new();
    let start = START.get_or_init(|| (std::env::var("APS5_AGC_TRACE_SERVICE").as_deref() == Ok("1")).then(std::time::Instant::now));
    if let Some(start) = start {
        crate::diag!("[agc-service {:>9.3} ms] {step}", start.elapsed().as_secs_f64() * 1000.0);
    }
}

/// LOAD_*_REG_INDEX of `bank`: the console's packets and the host's are the same three opcodes.
pub fn load_opcode(bank: RegisterBank) -> u32 {
    match bank {
        RegisterBank::Shader => pkt3::LOAD_SH_REG_INDEX,
        RegisterBank::Context => pkt3::LOAD_CONTEXT_REG_INDEX,
        RegisterBank::UserConfig => crate::amd::defs::cp_gfx11::pfp::LOAD_UCONFIG_REG_INDEX::OPCODE,
    }
}
