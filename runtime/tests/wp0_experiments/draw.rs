//! The experiments that need the graphics pipeline: E-xor and E-idx (PLAN.html §6.2, §8, §18).
//!
//! A minimal host draw from raw PM4: radv's queue state (`gpu::state_block`), the gfx11.5 draw
//! defaults the runtime verified on mix (`gpu/agc/registers/defaults.rs`), then the
//! pipeline of one draw as radv programs it for gfx11 (`radv_cmd_buffer.c`: an NGG passthrough
//! vertex program, `radv_emit_hw_ngg`, `radv_emit_vgt_shader_config_gfx6`; one colour target and
//! optionally a depth target). The shaders are host gfx11.5 assembly (`shaders/`).
//!
//! E-xor: the recording keeps a render target's address bits below its swizzle block (the
//! guest's pipe/bank XOR) and passes them to the host as its XOR. CB and DB write with them, TA
//! reads with them: do the three agree texel by texel, and does nothing land outside the
//! surface? Every XOR swizzle mode the colour mapping produces is drawn (host modes 16-31 of
//! `register_classes.json` `gfx115_swizzles.color_2d`), and the depth mode (64KB_Z_X).
//!
//! E-idx: VGT_PRIMITIVE_TYPE and VGT_INDEX_TYPE are written with SET_UCONFIG_REG_INDEX (radv:
//! index 1 and 2), because the CP keeps its own copy. Does a LOAD_UCONFIG_REG_INDEX of the two,
//! as an indirect table holding them becomes, act the same?

use crate::harness::{Gpu, Ib, Outcome, Register, Words};
use crate::shaders_words as code;
use agcdrv::amd::defs::{cp_gfx11 as cp, gfx115 as g, gfx115_rsrc as rsrc, pkt3};
use agcdrv::backend::platform::{Buffer, MemoryKind, QueueKind};
use agcdrv::gpu::packets::{event, gcr, SHADER_TYPE_COMPUTE};
use agcdrv::gpu::regs as host;
use agcdrv::gpu::state_block::{self, AttributeRing, StateBlockConfig, ATTRIBUTE_RING_BYTES};

#[path = "draw/blend.rs"]
mod blend;
#[path = "draw/breadcrumbs.rs"]
mod breadcrumbs;
#[cfg(windows)]
#[path = "draw/cache.rs"]
mod cache;
#[path = "draw/tail.rs"]
mod tail;

/// Width and height of every surface: 256 x 256 texels of 4 bytes is 256 KiB, whole blocks in
/// every swizzle mode drawn (4 KiB, 64 KiB and 256 KiB blocks).
const SIZE: u32 = 256;
const SURFACE: usize = (SIZE * SIZE * 4) as usize;
/// Bytes on each side of a surface that must stay as they were.
const GUARD: usize = 256 << 10;
const ALIGN: u64 = 256 << 10;
const FILL: u8 = 0xcd;

/// Host colour modes the gfx11.5 mapping produces for the guest's 2D modes 1-11 and 16-31
/// (`shader::descriptors::host_swizzle_mode`, which `gfx115_swizzles.color_2d` must equal):
/// 64KB_R_X and 64KB_D_X first, then the other XOR modes, then the plain block modes. Linear (0)
/// addresses the same on both and is left out, as are the reserved 12-15.
fn color_modes() -> Vec<u32> {
    let mut modes: Vec<u32> = (1..32u8).filter(|sw| !(12..=15).contains(sw))
        .map(|sw| u32::from(shader::descriptors::host_swizzle_mode(9, sw))).collect();
    modes.sort_by_key(|&mode| (mode != 27, mode != 26, xor_mask(mode) == 0, std::cmp::Reverse(mode)));
    modes.dedup();
    modes
}
const DEPTH_MODE: u32 = 24;

/// The address bits below the swizzle block that hold the XOR (`shader::descriptors::xor_bits`).
fn xor_mask(mode: u32) -> u32 {
    match mode {
        20..=23 => 0x0f,
        16..=19 | 24..=31 => 0xff,
        _ => 0,
    }
}

/// The register at byte address `byte`, as the register database gives it.
fn reg(byte: u32) -> Register {
    Register(byte / 4)
}

fn f(value: f32) -> u32 {
    value.to_bits()
}

/// The code of the four programs in one executable buffer, 256-byte aligned.
struct Programs {
    buffer: Buffer,
    vs_quad: u64,
    ps_pattern: u64,
    vs_record: u64,
    cs_read: u64,
    /// vs_quad that first stores what each lane was launched with (diagnostics).
    vs_probe: u64,
}

impl Programs {
    fn place(gpu: &mut Gpu, record_target: u64) -> Outcome<Self> {
        let mut buffer = gpu.device.allocate_executable(64 << 10)?;
        let patch = |words: &[u32]| -> Outcome<Vec<u32>> {
            let mut words = words.to_vec();
            let low = words.iter().position(|&w| w == 0xa5a5_a5a5).ok_or("no low address literal")?;
            let high = words.iter().position(|&w| w == 0x5a5a_5a5a).ok_or("no high address literal")?;
            words[low] = record_target as u32;
            words[high] = (record_target >> 32) as u32;
            Ok(words)
        };
        let record = patch(&code::VS_RECORD)?;
        let probe = patch(&code::VS_PROBE)?;
        let mut at = 0usize;
        let mut addresses = Vec::new();
        for words in [&code::VS_QUAD[..], &code::PS_PATTERN[..], &record[..], &code::CS_READ[..], &probe[..]] {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            buffer.write(at, &bytes)?;
            addresses.push(buffer.address() + at as u64);
            // The shader prefetch reads past s_endpgm: keep 256 bytes between programs.
            at = (at + bytes.len() + 256).next_multiple_of(256);
        }
        Ok(Self { vs_quad: addresses[0], ps_pattern: addresses[1], vs_record: addresses[2], cs_read: addresses[3],
            vs_probe: addresses[4], buffer })
    }
}

/// A surface and the guard memory around it, in one allocation.
struct Surface {
    buffer: Buffer,
    /// Offset of the surface in the buffer.
    at: usize,
}

#[cfg(windows)]
struct SharedSurface {
    section: windows_sys::Win32::Foundation::HANDLE,
    view: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    retired: bool,
}

#[cfg(windows)]
impl SharedSurface {
    const BYTES: usize = GUARD + SURFACE + GUARD;

    fn new() -> Outcome<Self> {
        use windows_sys::Win32::{
            Foundation::{CloseHandle, INVALID_HANDLE_VALUE},
            System::Memory::{
                CreateFileMappingW, MapViewOfFile, FILE_MAP_ALL_ACCESS, PAGE_READWRITE,
            },
        };
        // SAFETY: the section has no external handle or initial pointer.
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                Self::BYTES as u32,
                std::ptr::null(),
            )
        };
        if section.is_null() {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: the live section contains the entire requested mapping.
        let view = unsafe { MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, Self::BYTES) };
        if view.Value.is_null() {
            let error = std::io::Error::last_os_error();
            // SAFETY: this function owns the handle and no mapping was created.
            unsafe { CloseHandle(section) };
            return Err(error.into());
        }
        // SAFETY: this function exclusively owns the whole committed read-write mapping.
        unsafe { std::ptr::write_bytes(view.Value.cast::<u8>(), 0x80, Self::BYTES) };
        Ok(Self {
            section,
            view,
            retired: false,
        })
    }

    fn read(&self) -> Vec<u8> {
        // SAFETY: the caller retires the GPU work before reading the retained section view.
        (0..Self::BYTES)
            .map(|i| unsafe { self.view.Value.cast::<u8>().add(i).read_volatile() })
            .collect()
    }

    /// Imports the surface's pages as backing 1 of `window`, at the window's base.
    fn import(
        &self,
        window: &mut agcdrv::backend::platform::GuestWindow,
        device: &mut agcdrv::backend::platform::Device,
        cache: agcdrv::residency::ImportCache,
    ) -> Outcome<()> {
        // SAFETY: the read-write section view outlives the import, which the caller releases
        // before this surface.
        unsafe {
            window.import_backing(device, 1, agcdrv::backend::va::GUEST_WINDOW_BASE, Self::BYTES as u64, self.view.Value.cast(), cache)?
        };
        Ok(())
    }
}

#[cfg(windows)]
impl Drop for SharedSurface {
    fn drop(&mut self) {
        // Keep the CPU pages pinned until process exit if GPU work failed to retire.
        if !self.retired {
            return;
        }
        // SAFETY: the guest window and every GPU reference were released before this view.
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(self.view);
            windows_sys::Win32::Foundation::CloseHandle(self.section);
        }
    }
}

/// Guest-like memory the GPU imports: a memfd, as AnyPS5's direct memory is, mapped for the CPU.
#[cfg(target_os = "linux")]
struct SharedSurface {
    file: std::os::fd::OwnedFd,
    view: *mut u8,
    retired: bool,
}

#[cfg(target_os = "linux")]
impl SharedSurface {
    const BYTES: usize = GUARD + SURFACE + GUARD;

    fn new() -> Outcome<Self> {
        use std::ffi::{c_char, c_int, c_uint, c_void};
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        unsafe extern "C" {
            fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
            fn ftruncate(fd: c_int, length: i64) -> c_int;
            fn fcntl(fd: c_int, command: c_int, ...) -> c_int;
            fn mmap(address: *mut c_void, length: usize, protection: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        }
        const MFD_CLOEXEC: c_uint = 1;
        const MFD_ALLOW_SEALING: c_uint = 2;
        const F_ADD_SEALS: c_int = 1033;
        const F_SEAL_SHRINK: c_int = 2;
        const PROT_READ_WRITE: c_int = 3;
        const MAP_SHARED: c_int = 1;
        // SAFETY: a new descriptor, owned from here on.
        let fd = unsafe { memfd_create(c"wp0 shared surface".as_ptr(), MFD_CLOEXEC | MFD_ALLOW_SEALING) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: `fd` is the descriptor just made.
        let file = unsafe { OwnedFd::from_raw_fd(fd) };
        // udmabuf takes a memfd sealed against shrinking only.
        // SAFETY: plain calls on the owned descriptor.
        if unsafe { ftruncate(file.as_raw_fd(), Self::BYTES as i64) } != 0 || unsafe { fcntl(file.as_raw_fd(), F_ADD_SEALS, F_SEAL_SHRINK) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: a new shared mapping of the whole memfd.
        let view = unsafe { mmap(std::ptr::null_mut(), Self::BYTES, PROT_READ_WRITE, MAP_SHARED, file.as_raw_fd(), 0) };
        if view as isize == -1 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: this function exclusively owns the whole read-write mapping.
        unsafe { std::ptr::write_bytes(view.cast::<u8>(), 0x80, Self::BYTES) };
        Ok(Self { file, view: view.cast(), retired: false })
    }

    fn read(&self) -> Vec<u8> {
        // SAFETY: the caller retires the GPU work before reading the mapping.
        (0..Self::BYTES).map(|i| unsafe { self.view.add(i).read_volatile() }).collect()
    }

    /// Imports the surface's pages as backing 1 of `window`, at the window's base.
    fn import(
        &self,
        window: &mut agcdrv::backend::platform::GuestWindow,
        device: &mut agcdrv::backend::platform::Device,
        cache: agcdrv::residency::ImportCache,
    ) -> Outcome<()> {
        use std::os::fd::AsRawFd;
        let bytes = Self::BYTES as u64;
        window.import_backing(device, 1, agcdrv::backend::va::GUEST_WINDOW_BASE, bytes, self.file.as_raw_fd(), &[(0, bytes)], cache)?;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Drop for SharedSurface {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn munmap(address: *mut std::ffi::c_void, length: usize) -> std::ffi::c_int;
        }
        // Keep the CPU pages mapped until process exit if GPU work failed to retire.
        if self.retired {
            // SAFETY: the guest window and every GPU reference were released before this mapping.
            unsafe { munmap(self.view.cast(), Self::BYTES) };
        }
    }
}

impl Surface {
    fn new(gpu: &mut Gpu) -> Outcome<Self> {
        let buffer = gpu.memory(GUARD + SURFACE + GUARD + ALIGN as usize, MemoryKind::Device)?;
        let at = ((buffer.address() + GUARD as u64).next_multiple_of(ALIGN) - buffer.address()) as usize;
        Ok(Self { buffer, at })
    }

    fn address(&self) -> u64 {
        self.buffer.address() + self.at as u64
    }

    /// Bytes of the guards that changed, and surface dwords still holding the fill.
    fn check(&self) -> Outcome<(usize, usize, Vec<u8>)> {
        let bytes = self.buffer.read()?;
        let guards = bytes[self.at - GUARD..self.at].iter().chain(&bytes[self.at + SURFACE..self.at + SURFACE + GUARD])
            .filter(|&&b| b != FILL).count();
        let surface = bytes[self.at..self.at + SURFACE].to_vec();
        let unwritten = surface.chunks_exact(4).filter(|w| w.iter().all(|&b| b == FILL)).count();
        Ok((guards, unwritten, surface))
    }
}

/// What a draw renders to.
#[derive(Clone, Copy)]
struct Target {
    address: u64,
    xor: u32,
    mode: u32,
}

/// The state every draw starts from: radv's queue state and the mix-verified draw defaults.
fn begin(ring: AttributeRing) -> Outcome<Ib> {
    let mut ib = Ib::graphics();
    ib.stream.extend(state_block::build(&StateBlockConfig::new(ring))?.words());
    // radv's queue preamble starts the pipeline statistics (`radv_update_preamble_cs`).
    ib.stream.event_write(event::PIPELINESTAT_START, 0)?;
    // gpu/agc/registers/defaults.rs GFX115_DEFAULTS (verified on mix).
    let defaults: &[(host::HostRegister, u32)] = &[
        (host::GE_CNTL, 0x1f81_0080),
        (host::GE_PC_ALLOC, 0x7fe),
        (host::GE_MAX_OUTPUT_PER_SUBGROUP, 0x80),
        (host::GE_NGG_SUBGRP_CNTL, 1),
        (host::VGT_GS_INSTANCE_CNT, 4),
        (host::VGT_GS_OUT_PRIM_TYPE, 2),
        (host::SPI_SHADER_IDX_FORMAT, 1),
        (host::SPI_SHADER_POS_FORMAT, 4),
        (host::SPI_SHADER_PGM_RSRC3_GS, 0x003f_ffff),
        (host::SPI_SHADER_PGM_RSRC4_GS, 1),
        (host::PA_SC_BINNER_CNTL_0, 0x1004_0123),
        (host::PA_CL_GB_VERT_CLIP_ADJ, 0x3f80_0000),
        (host::PA_CL_GB_VERT_DISC_ADJ, 0x3f80_0000),
        (host::PA_CL_GB_HORZ_CLIP_ADJ, 0x3f80_0000),
        (host::PA_CL_GB_HORZ_DISC_ADJ, 0x3f80_0000),
        (host::PA_SC_MODE_CNTL_1, 0),
        (host::DB_COUNT_CONTROL, 0),
        (host::PA_SU_PRIM_FILTER_CNTL, 0xc000_0000),
        (host::PA_SU_LINE_CNTL, 8),
        (host::PA_SC_LINE_STIPPLE, 0x4000_0000),
        (host::VGT_DRAW_PAYLOAD_CNTL, 0),
        (host::VGT_PRIMITIVEID_EN, 0),
        (host::PA_SC_CENTROID_PRIORITY_0, 0),
        (host::PA_SC_CENTROID_PRIORITY_1, 0),
        (host::PA_SC_LINE_CNTL, 0),
        (host::PA_SC_VRS_OVERRIDE_CNTL, 0),
        (host::SPI_BARYC_CNTL, 0),
    ];
    for &(register, value) in defaults {
        ib.stream.set(register, value)?;
    }
    Ok(ib)
}

/// The vertex and pixel programs, rasterizer, viewport and scissors of a 256 x 256 draw
/// (radv's NGG passthrough vertex program on gfx11, one 32-bit colour export).
fn pipeline(ib: &mut Ib, vertex: u64, pixel: u64, rasterize: bool) -> Outcome<()> {
    // Vertex program on the merged ES-GS stage, wave64: v0..v31 (VGPRS counts 4-register granules
    // in wave64). s[0:1] come from SPI_SHADER_PGM_LO/HI_GS (cleared by the state block), the
    // system SGPRs sit at s2..s7 and the two user SGPRs at s8, s9 (radv_shader_args.c); VGPR1 is
    // loaded (vertex offset 2).
    let rsrc1 = g::SPI_SHADER_PGM_RSRC1_GS::VGPRS.put(7) | g::SPI_SHADER_PGM_RSRC1_GS::FLOAT_MODE.put(0xc0)
        | g::SPI_SHADER_PGM_RSRC1_GS::DX10_CLAMP.put(1) | g::SPI_SHADER_PGM_RSRC1_GS::MEM_ORDERED.put(1)
        | g::SPI_SHADER_PGM_RSRC1_GS::GS_VGPR_COMP_CNT.put(1);
    let rsrc2 = g::SPI_SHADER_PGM_RSRC2_GS::USER_SGPR.put(2);
    ib.set(reg(g::SPI_SHADER_PGM_LO_ES::OFFSET), &[(vertex >> 8) as u32, (vertex >> 40) as u32])?;
    ib.set(reg(g::SPI_SHADER_PGM_RSRC1_GS::OFFSET), &[rsrc1, rsrc2])?;
    ib.set(reg(g::SPI_SHADER_USER_DATA_GS_0::OFFSET), &[0, 0])?;
    let rsrc1 = g::SPI_SHADER_PGM_RSRC1_PS::VGPRS.put(7) | g::SPI_SHADER_PGM_RSRC1_PS::FLOAT_MODE.put(0xc0)
        | g::SPI_SHADER_PGM_RSRC1_PS::DX10_CLAMP.put(1) | g::SPI_SHADER_PGM_RSRC1_PS::MEM_ORDERED.put(1);
    ib.set(reg(g::SPI_SHADER_PGM_LO_PS::OFFSET), &[(pixel >> 8) as u32, (pixel >> 40) as u32])?;
    ib.set(reg(g::SPI_SHADER_PGM_RSRC1_PS::OFFSET), &[rsrc1, 0])?;
    // radv_emit_vgt_shader_config_gfx6 for NGG: ES_EN = REAL, PRIMGEN, passthrough without the
    // GS_ALLOC_REQ message (has_ngg_passthru_no_msg), MAX_PRIMGRP_IN_WAVE 2, wave64.
    use g::VGT_SHADER_STAGES_EN as S;
    ib.set(reg(S::OFFSET), &[S::ES_EN.put(2) | S::PRIMGEN_EN.put(1) | S::MAX_PRIMGRP_IN_WAVE.put(2)
        | S::PRIMGEN_PASSTHRU_EN.put(1) | S::PRIMGEN_PASSTHRU_NO_MSG.put(1)])?;
    ib.set(reg(g::SPI_VS_OUT_CONFIG::OFFSET), &[g::SPI_VS_OUT_CONFIG::NO_PC_EXPORT.put(1)])?;
    ib.set(reg(g::PA_CL_VS_OUT_CNTL::OFFSET), &[0])?;
    ib.set(reg(g::VGT_REUSE_OFF::OFFSET), &[0])?;
    // Pixel inputs: the barycentrics radv always enables, and the pixel position.
    use g::SPI_PS_INPUT_ENA as I;
    let inputs = I::PERSP_CENTER_ENA.put(1) | I::POS_X_FLOAT_ENA.put(1) | I::POS_Y_FLOAT_ENA.put(1);
    ib.set(reg(I::OFFSET), &[inputs, inputs])?;
    ib.set(reg(g::SPI_PS_IN_CONTROL::OFFSET), &[0])?;
    ib.set(reg(g::SPI_SHADER_Z_FORMAT::OFFSET), &[0, g::SPI_SHADER_COL_FORMAT::COL0_EXPORT_FORMAT.put(1)])?;
    ib.set(reg(g::DB_SHADER_CONTROL::OFFSET), &[g::DB_SHADER_CONTROL::Z_ORDER.put(1)])?;
    use g::PA_CL_CLIP_CNTL as C;
    ib.set(reg(C::OFFSET), &[C::DX_CLIP_SPACE_DEF.put(1) | C::DX_LINEAR_ATTR_CLIP_ENA.put(1)
        | C::DX_RASTERIZATION_KILL.put(u32::from(!rasterize))])?;
    ib.set(reg(g::PA_SU_SC_MODE_CNTL::OFFSET), &[0])?;
    ib.set(reg(g::PA_SC_MODE_CNTL_0::OFFSET), &[g::PA_SC_MODE_CNTL_0::VPORT_SCISSOR_ENABLE.put(1)
        | g::PA_SC_MODE_CNTL_0::ALTERNATE_RBS_PER_TILE.put(1)])?;
    ib.set(reg(g::PA_SC_AA_CONFIG::OFFSET), &[0])?;
    ib.set(reg(g::PA_SC_AA_MASK_X0Y0_X1Y0::OFFSET), &[0xffff_ffff, 0xffff_ffff])?;
    ib.set(reg(g::DB_EQAA::OFFSET), &[g::DB_EQAA::HIGH_QUALITY_INTERSECTIONS.put(1)
        | g::DB_EQAA::INCOHERENT_EQAA_READS.put(1) | g::DB_EQAA::STATIC_ANCHOR_ASSOCIATIONS.put(1)])?;
    let half = SIZE as f32 / 2.0;
    ib.set(reg(g::PA_CL_VPORT_XSCALE::OFFSET), &[f(half), f(half), f(half), f(half), f(1.0), f(0.0)])?;
    let br = SIZE | SIZE << 16;
    ib.set(reg(g::PA_SC_VPORT_SCISSOR_0_TL::OFFSET), &[1 << 31, br])?;
    ib.set(reg(g::PA_SC_WINDOW_OFFSET::OFFSET), &[0, 1 << 31, br])?;
    ib.set(reg(g::PA_SC_SCREEN_SCISSOR_BR::OFFSET), &[br])?;
    ib.set(reg(g::PA_SC_CLIPRECT_RULE::OFFSET), &[0xffff])?;
    ib.set(reg(g::PA_SU_HARDWARE_SCREEN_OFFSET::OFFSET), &[0])?;
    Ok(())
}

/// Colour target 0 (32-bit unsigned, one channel), or none, and the depth target, or none.
fn targets(ib: &mut Ib, color: Option<Target>, depth: Option<Target>) -> Outcome<()> {
    ib.set(reg(g::CB_COLOR_CONTROL::OFFSET), &[g::CB_COLOR_CONTROL::MODE.put(1) | g::CB_COLOR_CONTROL::ROP3.put(0xcc)])?;
    ib.set(reg(g::CB_BLEND0_CONTROL::OFFSET), &[0; 8])?;
    // SX_PS_DOWNCONVERT MRT0 = 32_R; no blend optimisation for any MRT.
    ib.set(reg(g::SX_PS_DOWNCONVERT::OFFSET), &[1, 0, 0x3333_3333])?;
    for target in 1..8u32 {
        ib.set(reg(g::CB_COLOR0_INFO::OFFSET + target * 0x3c), &[0])?;
    }
    match color {
        Some(t) => {
            use g::CB_COLOR0_INFO as I;
            ib.set(reg(g::CB_COLOR0_BASE::OFFSET), &[(t.address >> 8) as u32 | t.xor])?;
            ib.set(reg(g::CB_COLOR0_VIEW::OFFSET), &[0, I::FORMAT.put(4) | I::NUMBER_TYPE.put(4) | I::BLEND_BYPASS.put(1)
                | I::ROUND_MODE.put(1), 0, 0])?;
            ib.set(reg(g::CB_COLOR0_DCC_BASE::OFFSET), &[0])?;
            ib.set(reg(g::CB_COLOR0_BASE_EXT::OFFSET), &[(t.address >> 40) as u32])?;
            ib.set(reg(g::CB_COLOR0_ATTRIB2::OFFSET), &[g::CB_COLOR0_ATTRIB2::MIP0_HEIGHT.put(SIZE - 1)
                | g::CB_COLOR0_ATTRIB2::MIP0_WIDTH.put(SIZE - 1)])?;
            ib.set(reg(g::CB_COLOR0_ATTRIB3::OFFSET), &[g::CB_COLOR0_ATTRIB3::COLOR_SW_MODE.put(t.mode)
                | g::CB_COLOR0_ATTRIB3::RESOURCE_TYPE.put(1)])?;
            ib.set(reg(g::CB_TARGET_MASK::OFFSET), &[1, 1])?;
        }
        None => {
            ib.set(reg(g::CB_COLOR0_INFO::OFFSET), &[0])?;
            ib.set(reg(g::CB_TARGET_MASK::OFFSET), &[0, 1])?;
        }
    }
    use g::DB_RENDER_OVERRIDE as O;
    ib.set(reg(g::DB_RENDER_CONTROL::OFFSET), &[0])?;
    ib.set(reg(O::OFFSET), &[O::FORCE_HIS_ENABLE0.put(2) | O::FORCE_HIS_ENABLE1.put(2)])?;
    ib.set(reg(g::DB_HTILE_SURFACE::OFFSET), &[0])?;
    match depth {
        Some(t) => {
            let base = (t.address >> 8) as u32 | t.xor;
            let high = (t.address >> 40) as u32;
            ib.set(reg(g::DB_DEPTH_VIEW::OFFSET), &[0])?;
            ib.set(reg(g::DB_DEPTH_SIZE_XY::OFFSET), &[g::DB_DEPTH_SIZE_XY::X_MAX.put(SIZE - 1) | g::DB_DEPTH_SIZE_XY::Y_MAX.put(SIZE - 1)])?;
            // DB_Z_INFO, DB_STENCIL_INFO, DB_Z_READ_BASE, DB_STENCIL_READ_BASE, DB_Z_WRITE_BASE,
            // DB_STENCIL_WRITE_BASE.
            ib.set(reg(g::DB_Z_INFO::OFFSET), &[g::DB_Z_INFO::FORMAT.put(3) | g::DB_Z_INFO::SW_MODE.put(t.mode),
                g::DB_STENCIL_INFO::TILE_STENCIL_DISABLE.put(1), base, base, base, base])?;
            ib.set(reg(g::DB_Z_READ_BASE_HI::OFFSET), &[high, high, high, high])?;
            use g::DB_DEPTH_CONTROL as D;
            ib.set(reg(D::OFFSET), &[D::Z_ENABLE.put(1) | D::Z_WRITE_ENABLE.put(1) | D::ZFUNC.put(7)])?;
        }
        None => {
            ib.set(reg(g::DB_Z_INFO::OFFSET), &[0xc, g::DB_STENCIL_INFO::TILE_STENCIL_DISABLE.put(1)])?;
            ib.set(reg(g::DB_DEPTH_CONTROL::OFFSET), &[0])?;
        }
    }
    Ok(())
}

/// SET_UCONFIG_REG_INDEX of one register with `index` (radv's `radeon_set_uconfig_reg_idx`).
fn set_indexed(ib: &mut Ib, byte: u32, index: u32, value: u32) -> Outcome<()> {
    use cp::pfp::SET_UCONFIG_REG_INDEX as S;
    let mut packet = [0; 3];
    S::REG_OFFSET.set(&mut packet, (byte - 0x3_0000) / 4);
    S::INDEX.set(&mut packet, index);
    packet[2] = value;
    Ok(ib.stream.raw_packet(S::OPCODE, 0, &packet[1..])?)
}

/// After the draw: CB and DB caches flushed at the end of the pipe, everything written back to
/// memory, every cache invalidated.
fn finish_draw(ib: &mut Ib) -> Outcome<()> {
    ib.stream.release_mem_pws(event::CACHE_FLUSH_AND_INV_TS_EVENT, 0)?;
    ib.stream.acquire_mem_pws_wait()?;
    ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
    Ok(())
}

/// An 8-dword gfx11 T# of a 256 x 256 2D image (radv `ac_build_texture_descriptor`, gfx10+
/// layout): `xor` in the low bits of BASE_ADDRESS as radv puts `tile_swizzle` there.
fn tsharp(address: u64, xor: u32, mode: u32, format: u32) -> [u32; 8] {
    let width = SIZE - 1;
    [
        (address >> 8) as u32 | xor,
        rsrc::SQ_IMG_RSRC_WORD1::BASE_ADDRESS_HI.put((address >> 40) as u32) | rsrc::SQ_IMG_RSRC_WORD1::FORMAT.put(format)
            | rsrc::SQ_IMG_RSRC_WORD1::WIDTH_LO.put(width & 3),
        rsrc::SQ_IMG_RSRC_WORD2::WIDTH_HI.put(width >> 2) | rsrc::SQ_IMG_RSRC_WORD2::HEIGHT.put(SIZE - 1),
        // DST_SEL X, 0, 0, 1; one level; TYPE 2D (9).
        rsrc::SQ_IMG_RSRC_WORD3::DST_SEL_X.put(4) | rsrc::SQ_IMG_RSRC_WORD3::DST_SEL_W.put(1)
            | rsrc::SQ_IMG_RSRC_WORD3::SW_MODE.put(mode) | rsrc::SQ_IMG_RSRC_WORD3::TYPE.put(9),
        0, 0, 0, 0,
    ]
}

/// Reads every texel of a 256 x 256 image through `descriptor` into `out` (the TA path).
fn read_ib(programs: &Programs, descriptor: [u32; 8], out: u64) -> Outcome<Vec<u32>> {
    let mut ib = Ib::graphics();
    prepare_read(&mut ib, programs, descriptor, out)?;
    ib.stream.raw_packet(pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[SIZE * SIZE / 64, 1, 1, 1])?;
    ib.stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
    ib.stream.acquire_mem_global(gcr::GL2_WB | gcr::GL2_INV)?;
    Ok(ib.finish())
}

fn prepare_read(ib: &mut Ib, programs: &Programs, descriptor: [u32; 8], out: u64) -> Outcome<()> {
    ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
    let cs = programs.cs_read;
    ib.stream.set(host::COMPUTE_PGM_LO, (cs >> 8) as u32)?;
    ib.stream.set(host::COMPUTE_PGM_HI, (cs >> 40) as u32)?;
    use g::COMPUTE_PGM_RSRC2 as R2;
    let rsrc1 = g::COMPUTE_PGM_RSRC1::VGPRS.put(7) | g::COMPUTE_PGM_RSRC1::FLOAT_MODE.put(0xc0)
        | g::COMPUTE_PGM_RSRC1::DX10_CLAMP.put(1) | g::COMPUTE_PGM_RSRC1::MEM_ORDERED.put(1);
    ib.stream.set(host::COMPUTE_PGM_RSRC1, rsrc1)?;
    ib.stream.set(host::COMPUTE_PGM_RSRC2, R2::USER_SGPR.put(10) | R2::TGID_X_EN.put(1))?;
    ib.stream.set(host::COMPUTE_PGM_RSRC3, 0)?;
    ib.stream.set(host::COMPUTE_TMPRING_SIZE, 0)?;
    ib.stream.set(host::COMPUTE_RESOURCE_LIMITS, 0)?;
    ib.stream.set_run(host::COMPUTE_START, &[0, 0, 0])?;
    ib.stream.set_run(host::COMPUTE_NUM_THREAD, &[64, 1, 1])?;
    let mut user = descriptor.to_vec();
    user.extend([out as u32, (out >> 32) as u32]);
    ib.stream.set_run(host::COMPUTE_USER_DATA, &user)?;
    Ok(())
}

/// The buffers the draw experiments share.
struct Resources {
    programs: Programs,
    ring: AttributeRing,
    ring_buffer: Buffer,
    color: Surface,
    depth: Surface,
    texels: Buffer,
    records: Buffer,
}

impl Resources {
    fn targets(&self) -> [&Buffer; 6] {
        [&self.programs.buffer, &self.ring_buffer, &self.color.buffer, &self.depth.buffer, &self.texels, &self.records]
    }
}

/// The device and the buffers, apart so that a run can borrow both.
struct Bench {
    gpu: Gpu,
    res: Resources,
}

impl Bench {
    fn new() -> Outcome<Self> {
        let mut gpu = Gpu::open()?;
        let records = gpu.memory(16 << 10, MemoryKind::Readback)?;
        let programs = Programs::place(&mut gpu, records.address())?;
        let ring_buffer = gpu.memory(ATTRIBUTE_RING_BYTES as usize + (2 << 20), MemoryKind::Device)?;
        let ring = AttributeRing::new(ring_buffer.address().next_multiple_of(state_block::ATTRIBUTE_RING_ALIGNMENT))?;
        let color = Surface::new(&mut gpu)?;
        let depth = Surface::new(&mut gpu)?;
        let texels = gpu.memory(SURFACE, MemoryKind::Readback)?;
        Ok(Self { gpu, res: Resources { programs, ring, ring_buffer, color, depth, texels, records } })
    }

    /// Draws the pattern into `color` (and the plane into `depth`). `false` if it did not finish.
    fn draw(&mut self, color: Option<Target>, depth: Option<Target>) -> Outcome<bool> {
        self.draw_with(self.res.programs.vs_quad, color, depth, None)
    }

    /// [`Self::draw`] with vertex program `vertex`, sampling the pipeline statistics into
    /// `statistics` (two blocks of 14 counters) before and after the draw.
    fn draw_with(&mut self, vertex: u64, color: Option<Target>, depth: Option<Target>, statistics: Option<&Buffer>) -> Outcome<bool> {
        let mut ib = begin(self.res.ring)?;
        if let Some(buffer) = statistics {
            sample_statistics(&mut ib, buffer.address())?;
        }
        pipeline(&mut ib, vertex, self.res.programs.ps_pattern, true)?;
        targets(&mut ib, color, depth)?;
        set_indexed(&mut ib, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, 4)?;
        ib.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[1])?;
        ib.stream.raw_packet(pkt3::DRAW_INDEX_AUTO, 0, &[6, g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2)])?;
        finish_draw(&mut ib)?;
        let mut targets = self.res.targets().to_vec();
        if let Some(buffer) = statistics {
            sample_statistics(&mut ib, buffer.address() + STATISTICS_BYTES)?;
            targets.push(buffer);
        }
        self.gpu.run(QueueKind::Graphics, &ib.finish(), &targets)
    }

    /// Every texel of the image through `descriptor`, or `None` if the read did not finish.
    fn read(&mut self, descriptor: [u32; 8]) -> Outcome<Option<Words>> {
        self.res.texels.fill(0xee)?;
        let words = read_ib(&self.res.programs, descriptor, self.res.texels.address())?;
        if !self.gpu.run(QueueKind::Graphics, &words, &self.res.targets())? {
            return Ok(None);
        }
        Ok(Some(Words::of(&self.res.texels)?))
    }
}

/// One SAMPLE_PIPELINESTAT block: 14 64-bit counters on gfx11.
const STATISTICS_BYTES: u64 = 14 * 8;
/// The counters in the order the hardware writes them (radv `pipeline_statistics_indices`).
const STATISTICS: [&str; 14] = ["PS invocations", "C primitives", "C invocations", "VS invocations", "GS invocations",
    "GS primitives", "IA primitives", "IA vertices", "HS invocations", "DS invocations", "CS invocations", "MS 11", "MS 12", "TS 13"];

/// EVENT_WRITE SAMPLE_PIPELINESTAT (EVENT_INDEX 2) to `address`, as radv's query begin/end.
fn sample_statistics(ib: &mut Ib, address: u64) -> Outcome<()> {
    let sample = agcdrv::amd::defs::gfx115::enums::VGT_EVENT_TYPE::SAMPLE_PIPELINESTAT | 2 << 8;
    Ok(ib.stream.raw_packet(pkt3::EVENT_WRITE, 0, &[sample, address as u32, (address >> 32) as u32])?)
}

/// Texels that differ from the pattern (y << 16) | x.
fn pattern_mismatches(texels: &Words) -> usize {
    (0..SIZE * SIZE).filter(|&i| texels.u32(u64::from(i) * 4) != (i / SIZE) << 16 | (i % SIZE)).count()
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_xor_smoke() -> Outcome<()> {
    let mut bench = Bench::new()?;
    bench.res.color.buffer.fill(FILL)?;
    let target = Target { address: bench.res.color.address(), xor: 0, mode: 27 };
    if !bench.draw(Some(target), None)? {
        println!("E-xor smoke: the draw did not finish in time: stopping");
        return Ok(());
    }
    let (guards, unwritten, _) = bench.res.color.check()?;
    let Some(texels) = bench.read(tsharp(target.address, 0, 27, 20))? else {
        println!("E-xor smoke: the read did not finish in time: stopping");
        return Ok(());
    };
    println!("E-xor smoke (64KB_R_X, no XOR): guard bytes changed {guards}, surface dwords unwritten {unwritten}, texels differing from the pattern {}",
        pattern_mismatches(&texels));
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_submission_pixel_paths() -> Outcome<()> {
    use agcdrv::agc::cmd::{DeviceConstants, HostGeneration};
    use agcdrv::gpu::agc::{
        arena::Range,
        queue::{restore::RestoreSlots, state::GraphicsStateBlock},
    };

    let registers = [
        ("CB_COLOR0_BASE", g::CB_COLOR0_BASE::OFFSET),
        ("CB_COLOR0_INFO", g::CB_COLOR0_INFO::OFFSET),
        ("CB_COLOR0_ATTRIB2", g::CB_COLOR0_ATTRIB2::OFFSET),
        ("CB_COLOR0_ATTRIB3", g::CB_COLOR0_ATTRIB3::OFFSET),
        ("CB_COLOR_CONTROL", g::CB_COLOR_CONTROL::OFFSET),
        ("CB_BLEND0_CONTROL", g::CB_BLEND0_CONTROL::OFFSET),
        ("CB_TARGET_MASK", g::CB_TARGET_MASK::OFFSET),
        ("CB_SHADER_MASK", g::CB_SHADER_MASK::OFFSET),
        ("DB_DEPTH_CONTROL", g::DB_DEPTH_CONTROL::OFFSET),
        ("PA_CL_VPORT_XSCALE", g::PA_CL_VPORT_XSCALE::OFFSET),
        ("PA_CL_VPORT_YSCALE", g::PA_CL_VPORT_YSCALE::OFFSET),
        (
            "PA_SC_SCREEN_SCISSOR_BR",
            g::PA_SC_SCREEN_SCISSOR_BR::OFFSET,
        ),
        ("SPI_SHADER_COL_FORMAT", g::SPI_SHADER_COL_FORMAT::OFFSET),
        ("SPI_PS_INPUT_ENA", g::SPI_PS_INPUT_ENA::OFFSET),
        ("DB_SHADER_CONTROL", g::DB_SHADER_CONTROL::OFFSET),
        ("VGT_SHADER_STAGES_EN", g::VGT_SHADER_STAGES_EN::OFFSET),
        ("GE_CNTL", g::GE_CNTL::OFFSET),
        ("PA_CL_CLIP_CNTL", g::PA_CL_CLIP_CNTL::OFFSET),
        ("PA_SU_SC_MODE_CNTL", g::PA_SU_SC_MODE_CNTL::OFFSET),
    ];
    let mut failures = Vec::new();
    for route in [
        "host-single",
        "images-single",
        "images-split",
        "shadow-images",
        "shadow-submissions",
        "production-defaults",
    ] {
        let mut bench = Bench::new()?;
        let statistics = bench.gpu.memory(4096, MemoryKind::Readback)?;
        let mut shadow_buffer = bench.gpu.memory(
            GraphicsStateBlock::layout(bench.gpu.generation).bytes as usize,
            MemoryKind::Device,
        )?;
        let mut restore_buffer = bench
            .gpu
            .memory(RestoreSlots::BYTES, MemoryKind::Commands)?;
        let memory = |buffer: &mut Buffer| -> Outcome<Range> {
            let (cpu, bytes) = buffer
                .mapping()
                .ok_or("state allocation has no CPU mapping")?;
            Ok(Range {
                cpu,
                gpu: buffer.address(),
                bytes,
            })
        };
        // SAFETY: the buffers are unused and retained until this route's GPU work finishes.
        let state = unsafe {
            GraphicsStateBlock::new(
                bench.gpu.generation,
                memory(&mut shadow_buffer)?,
                memory(&mut restore_buffer)?,
            )?
        };
        let (context_ops, reset_registers) = DeviceConstants::shadow_sequences(state.shadow());
        let consts = DeviceConstants {
            host: HostGeneration::Gfx115,
            shader_engines: 2,
            null_pixel_program: 0,
            graphics_tmpring_size: 0,
            gds: 0,
            restore_slot: state.restore_slot().address(),
            display_slots: 0,
            interrupts: 0,
            breadcrumbs: 0,
            context_ops,
            reset_registers,
        };
        // SAFETY: this allocation is mapped and has never been submitted.
        unsafe { state.restore_slot().initialize(&consts)? };
        bench.res.color.buffer.fill(FILL)?;
        let target = Target {
            address: bench.res.color.address(),
            xor: 0,
            mode: 27,
        };
        let mut initial = begin(bench.res.ring)?.finish();
        if route.starts_with("shadow-") || route == "production-defaults" {
            let first = state.first_batch(
                &StateBlockConfig::new(bench.res.ring),
                &consts,
                agcdrv::agc::defaults_data::PUBLIC.len() - 1,
            )?;
            assert_eq!((initial[0] >> 8) & 0xff, cp::pfp::CONTEXT_CONTROL::OPCODE);
            initial = if route == "production-defaults" {
                first
            } else {
                [first, initial[3..].to_vec()].concat()
            };
        }
        let mut setup = Ib::graphics();
        pipeline(
            &mut setup,
            bench.res.programs.vs_quad,
            bench.res.programs.ps_pattern,
            true,
        )?;
        targets(&mut setup, Some(target), None)?;
        set_indexed(&mut setup, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, 4)?;
        setup.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[1])?;
        let setup = setup.finish();
        let mut draw = Ib::graphics();
        draw.stream.extend(state.replay());
        draw.pfp_sync_me()?;
        for (i, &(_, register)) in registers.iter().enumerate() {
            draw.copy_register(reg(register), statistics.address() + 512 + i as u64 * 4)?;
        }
        sample_statistics(&mut draw, statistics.address())?;
        draw.stream.raw_packet(
            pkt3::DRAW_INDEX_AUTO,
            0,
            &[6, g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2)],
        )?;
        finish_draw(&mut draw)?;
        sample_statistics(&mut draw, statistics.address() + STATISTICS_BYTES)?;
        let draw = draw.finish();
        let mut targets = bench.res.targets().to_vec();
        targets.extend([&statistics, &shadow_buffer, &restore_buffer]);
        let completed = match route {
            "host-single" => bench.gpu.run(
                QueueKind::Graphics,
                &[initial, setup, draw].concat(),
                &targets,
            )?,
            "images-single" => bench.gpu.run_images(
                QueueKind::Graphics,
                &[],
                &[vec![initial, setup, draw].concat()],
                &targets,
            )?,
            "images-split" => {
                bench
                    .gpu
                    .run_images(QueueKind::Graphics, &[], &[initial, setup, draw], &targets)?
            }
            "shadow-images" | "production-defaults" => bench.gpu.run_images(
                QueueKind::Graphics,
                state.preamble(),
                &[initial, setup, draw],
                &targets,
            )?,
            "shadow-submissions" => {
                if !bench.gpu.run_images(
                    QueueKind::Graphics,
                    state.preamble(),
                    &[initial, setup],
                    &targets,
                )? {
                    return Err(format!("{route}: setup did not finish").into());
                }
                bench
                    .gpu
                    .run_images(QueueKind::Graphics, state.preamble(), &[draw], &targets)?
            }
            _ => unreachable!(),
        };
        if !completed {
            return Err(format!("{route}: draw did not finish").into());
        }
        let stats = Words::of(&statistics)?;
        let actual: Vec<String> = registers
            .iter()
            .enumerate()
            .map(|(i, (name, _))| format!("{name}={:08x}", stats.u32(512 + i as u64 * 4)))
            .collect();
        let deltas: Vec<String> = STATISTICS
            .iter()
            .enumerate()
            .map(|(i, name)| {
                format!(
                    "{name}={}",
                    stats
                        .u64(STATISTICS_BYTES + i as u64 * 8)
                        .wrapping_sub(stats.u64(i as u64 * 8))
                )
            })
            .collect();
        let (guards, unwritten, _) = bench.res.color.check()?;
        let texels = bench
            .read(tsharp(target.address, 0, target.mode, 20))?
            .ok_or("texture read did not finish")?;
        let mismatches = pattern_mismatches(&texels);
        println!(
            "{route}: guards={guards}, unwritten={unwritten}, mismatches={mismatches}\n  {}\n  {}",
            actual.join(" "),
            deltas.join(", ")
        );
        if guards != 0 || unwritten != 0 || mismatches != 0 {
            failures.push(route);
        }
    }
    assert!(
        failures.is_empty(),
        "pixel submission paths failed: {failures:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU (gfx1151)"]
fn e_translated_occlusion_clear() -> Outcome<()> {
    use agcdrv::agc::cmd::{DeviceConstants, HostGeneration};
    use agcdrv::gpu::agc::{
        arena::Range,
        queue::{restore::RestoreSlots, state::GraphicsStateBlock},
    };
    use shader::{
        AttributeRingAbi, CompileOptions, Compiler, ShaderInterface, ShaderStage, TargetIsa,
    };

    let mut failures = Vec::new();
    let mut routes = vec![
        "translated-host",
        "translated-production",
        "translated-lut-host",
        "translated-lut-production",
        "translated-lut-table-same",
        "translated-lut-table-split",
        "translated-lut-mirror-cached",
        "translated-lut-mirror-bypass",
    ];
    // The inline routes put zero pages at a low guest address, which only the WDDM device
    // reserves so far.
    if cfg!(windows) {
        routes.extend(["translated-lut-inline-control", "translated-lut-inline-host", "translated-lut-inline-production"]);
    }
    for route in routes {
        let mut bench = Bench::new()?;
        let statistics = bench.gpu.memory(4096, MemoryKind::Readback)?;
        let with_lut = route.starts_with("translated-lut-");
        let inline = route.contains("-inline-");
        let control = route.ends_with("-control");
        let low_address = 0x4000_0000;
        #[cfg(windows)]
        let _low_zero = if inline {
            Some(bench.gpu.device.reserve_va_zero(low_address, 64 << 10)?)
        } else {
            None
        };
        let table = route.contains("-table-");
        let mirror = route.contains("-mirror-");
        let production = route.ends_with("-production") || table || mirror;
        let mut shared = if mirror {
            Some(SharedSurface::new()?)
        } else {
            None
        };
        let mut guest_window = if mirror {
            let base = agcdrv::backend::va::GUEST_WINDOW_BASE;
            Some(
                bench
                    .gpu
                    .device
                    .reserve_guest_window(base, base + agcdrv::backend::va::IMPORT_WINDOW_BYTES)?,
            )
        } else {
            None
        };
        if let Some(window) = &mut guest_window {
            window.reserve_mirror(&mut bench.gpu.device)?;
            let cache = if route.ends_with("-bypass") {
                agcdrv::residency::ImportCache::Bypass
            } else {
                agcdrv::residency::ImportCache::Cached
            };
            // `shared` was declared before the window and keeps its pages until every import is
            // released.
            shared.as_ref().unwrap().import(window, &mut bench.gpu.device, cache)?;
        }
        let mut indirect = bench.gpu.memory(16 << 10, MemoryKind::Commands)?;
        let lut_bytes = shader::descriptors::lut();
        let mut lut = bench.gpu.memory(lut_bytes.len(), MemoryKind::Device)?;
        lut.write(0, &lut_bytes)?;
        let gds = bench.gpu.memory(64 << 10, MemoryKind::Device)?;
        let mut mip_stats = bench
            .gpu
            .memory(shader::mip_stats::TABLE_BYTES as usize, MemoryKind::Device)?;
        let empty_stats: Vec<_> = shader::mip_stats::empty_table()
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        mip_stats.write(0, &empty_stats)?;
        let reports = bench.gpu.memory(
            shader::image_reports::TABLE_BYTES as usize,
            MemoryKind::Device,
        )?;
        let mut guest = bench.gpu.device.allocate_executable(16 << 10)?;
        let mut host_code = bench.gpu.device.allocate_executable(16 << 10)?;
        let mut artifacts = Vec::new();
        for (i, bytes) in [
            include_bytes!("fixtures/occlusion_clear_gs.bin").as_slice(),
            include_bytes!("fixtures/occlusion_clear_ps.bin").as_slice(),
        ]
        .into_iter()
        .enumerate()
        {
            let offset = i * 4096;
            guest.write(offset, bytes)?;
            let words: Vec<_> = bytes
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            let pixel = i == 1;
            let stage = if pixel {
                ShaderStage::Fragment
            } else {
                ShaderStage::Vertex
            };
            let original = if inline {
                low_address + if pixel { 0 } else { 256 }
            } else {
                guest.address() + offset as u64
            };
            let interface = ShaderInterface {
                guest_pgm_rsrc1: Some(if pixel { 0x022c_0001 } else { 0x622c_0042 }),
                guest_pgm_rsrc2: Some(if pixel { 0 } else { 0x0003_0002 }),
                guest_code_address: Some(original),
                inline_data: (inline && !control).then_some(shader::InlineData {
                    guest_address: original,
                    host_address: guest.address() + offset as u64,
                    bytes: bytes.len() as u32, read_only: false,
                }),
                ps_input_ena: pixel.then_some(2),
                ps_input_addr: pixel.then_some(2),
                ps_col_format: pixel.then_some(4),
                ps_z_format: pixel.then_some(0),
                attribute_ring: (!pixel).then_some(AttributeRingAbi {
                    address: bench.res.ring.address,
                    bytes: bench.res.ring.total_bytes(),
                }),
                descriptor_lut: with_lut.then_some(lut.address()),
                gds_buffer: with_lut.then_some(gds.address()),
                mip_stats_table: (pixel && with_lut).then_some(mip_stats.address()),
                image_reports: with_lut.then_some(reports.address()),
                ..ShaderInterface::default()
            };
            let artifact = Compiler::new(TargetIsa::Gfx115).compile_with_interface(
                &words,
                CompileOptions::new(TargetIsa::Gfx115, stage, 64),
                &interface,
            )?;
            let code: Vec<_> = artifact
                .program()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            host_code.write(offset, &code)?;
            println!(
                "{route} {stage:?}: rsrc1={:#x}, rsrc2={:#x}, words={}, exports={}",
                artifact.pgm_rsrc1,
                artifact.pgm_rsrc2,
                artifact.program_words,
                artifact.exports.param_count()
            );
            artifacts.push(artifact);
        }
        let [gs, ps] = artifacts.as_slice() else {
            unreachable!()
        };
        let mut shadow_buffer = bench.gpu.memory(
            GraphicsStateBlock::layout(bench.gpu.generation).bytes as usize,
            MemoryKind::Device,
        )?;
        let mut restore_buffer = bench
            .gpu
            .memory(RestoreSlots::BYTES, MemoryKind::Commands)?;
        let memory = |buffer: &mut Buffer| -> Outcome<Range> {
            let (cpu, bytes) = buffer
                .mapping()
                .ok_or("state allocation has no CPU mapping")?;
            Ok(Range {
                cpu,
                gpu: buffer.address(),
                bytes,
            })
        };
        // SAFETY: the buffers are unused and retained until this route's GPU work finishes.
        let state = unsafe {
            GraphicsStateBlock::new(
                bench.gpu.generation,
                memory(&mut shadow_buffer)?,
                memory(&mut restore_buffer)?,
            )?
        };
        let (context_ops, reset_registers) = DeviceConstants::shadow_sequences(state.shadow());
        let consts = DeviceConstants {
            host: HostGeneration::Gfx115,
            shader_engines: 2,
            null_pixel_program: 0,
            graphics_tmpring_size: 0,
            gds: 0,
            restore_slot: state.restore_slot().address(),
            display_slots: 0,
            interrupts: 0,
            breadcrumbs: 0,
            context_ops,
            reset_registers,
        };
        // SAFETY: this allocation is mapped and has never been submitted.
        unsafe { state.restore_slot().initialize(&consts)? };
        bench.res.color.buffer.fill(0x80)?;
        let target = Target {
            address: if mirror {
                agcdrv::backend::va::mirror(agcdrv::backend::va::GUEST_WINDOW_BASE + GUARD as u64)
            } else {
                bench.res.color.address()
            },
            xor: 0,
            mode: 27,
        };
        let initial = if production {
            state.first_batch(
                &StateBlockConfig::new(bench.res.ring),
                &consts,
                agcdrv::agc::defaults_data::PUBLIC.len() - 1,
            )?
        } else {
            begin(bench.res.ring)?.finish()
        };
        let mut setup = Ib::graphics();
        pipeline(
            &mut setup,
            host_code.address(),
            host_code.address() + 4096,
            true,
        )?;
        setup.set(
            reg(g::SPI_SHADER_PGM_RSRC1_GS::OFFSET),
            &[gs.pgm_rsrc1, gs.pgm_rsrc2],
        )?;
        setup.set(
            reg(g::SPI_SHADER_PGM_RSRC1_PS::OFFSET),
            &[ps.pgm_rsrc1, ps.pgm_rsrc2],
        )?;
        setup.set(reg(g::SPI_SHADER_USER_DATA_GS_0::OFFSET), &[0xffff_ffff, 0])?;
        setup.set(
            reg(g::SPI_VS_OUT_CONFIG::OFFSET),
            &[gs.ngg
                .as_ref()
                .ok_or("translated GS has no NGG metadata")?
                .spi_vs_out_config],
        )?;
        setup.set(reg(g::SPI_PS_INPUT_ENA::OFFSET), &[2, 2])?;
        setup.set(reg(g::SPI_PS_IN_CONTROL::OFFSET), &[1])?;
        setup.set(reg(g::SPI_PS_INPUT_CNTL_0::OFFSET), &[0])?;
        setup.set(reg(g::SPI_SHADER_COL_FORMAT::OFFSET), &[4])?;
        setup.set(reg(g::VGT_SHADER_STAGES_EN::OFFSET), &[0x0201_2010])?;
        setup.set(reg(g::PA_CL_CLIP_CNTL::OFFSET), &[0])?;
        setup.set(reg(g::PA_SU_SC_MODE_CNTL::OFFSET), &[0x240])?;
        setup.set(reg(g::PA_SC_MODE_CNTL_0::OFFSET), &[2, 0x0602_0000])?;
        setup.set(reg(g::DB_EQAA::OFFSET), &[0x0001_0000])?;
        setup.set(reg(g::GE_MAX_OUTPUT_PER_SUBGROUP::OFFSET), &[0x40])?;
        setup.set(reg(g::GE_CNTL::OFFSET), &[0x1f80_8040])?;
        targets(&mut setup, Some(target), None)?;
        setup.set(reg(g::CB_COLOR0_INFO::OFFSET), &[0x860a])?;
        setup.set(reg(g::CB_TARGET_MASK::OFFSET), &[0xf, 0xf])?;
        setup.set(reg(g::SX_PS_DOWNCONVERT::OFFSET), &[0, 0, 0])?;
        setup.set(reg(g::SX_PS_DOWNCONVERT_CONTROL::OFFSET), &[0xff])?;
        setup.set(reg(g::SX_MRT0_BLEND_OPT::OFFSET), &[0x0600_0600])?;
        set_indexed(&mut setup, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, 6)?;
        setup.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[1])?;
        let mut setup = setup.finish();
        if table {
            let mut pairs = Vec::<u32>::new();
            let mut loads = Ib::graphics();
            let mut at = 0;
            while at < setup.len() {
                let header = setup[at];
                let count =
                    agcdrv::gpu::agc::packet_dwords(header).ok_or("invalid setup packet")?;
                let packet = &setup[at..at + count];
                let opcode = (header >> 8) & 0xff;
                let load = match opcode {
                    pkt3::SET_CONTEXT_REG => Some(cp::pfp::LOAD_CONTEXT_REG_INDEX::OPCODE),
                    pkt3::SET_SH_REG => Some(cp::pfp::LOAD_SH_REG_INDEX::OPCODE),
                    pkt3::SET_UCONFIG_REG => Some(cp::pfp::LOAD_UCONFIG_REG_INDEX::OPCODE),
                    _ => None,
                };
                if let Some(load) = load {
                    let address = indirect.address() + pairs.len() as u64 * 4;
                    for (i, &value) in packet[2..].iter().enumerate() {
                        pairs.extend([packet[1] + i as u32, value]);
                    }
                    loads.stream.raw_packet(
                        load,
                        header & 3,
                        &[
                            address as u32,
                            (address >> 32) as u32,
                            0x8000_0000,
                            (count - 2) as u32,
                        ],
                    )?;
                } else {
                    loads.stream.extend(packet);
                }
                at += count;
            }
            let bytes: Vec<_> = pairs.iter().flat_map(|word| word.to_le_bytes()).collect();
            indirect.write(0, &bytes)?;
            setup = loads.finish();
        }
        let mut draw = Ib::graphics();
        draw.stream.extend(state.replay());
        sample_statistics(&mut draw, statistics.address())?;
        draw.stream.raw_packet(
            pkt3::DRAW_INDEX_AUTO,
            0,
            &[3, g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2)],
        )?;
        finish_draw(&mut draw)?;
        sample_statistics(&mut draw, statistics.address() + STATISTICS_BYTES)?;
        let draw = draw.finish();
        let mut targets = bench.res.targets().to_vec();
        targets.extend([
            &statistics,
            &shadow_buffer,
            &restore_buffer,
            &guest,
            &host_code,
            &lut,
            &gds,
            &mip_stats,
            &reports,
            &indirect,
        ]);
        if let Some(window) = &guest_window {
            targets.push(window.backing(1).ok_or("mirror backing missing")?);
        }
        if production && route.ends_with("-same") {
            if !bench.gpu.run_images(
                QueueKind::Graphics,
                state.preamble(),
                &[initial, setup, draw],
                &targets,
            )? {
                return Err("translated table draw did not finish".into());
            }
        } else if production {
            if !bench.gpu.run_images(
                QueueKind::Graphics,
                state.preamble(),
                &[initial, setup],
                &targets,
            )? {
                return Err("translated setup did not finish".into());
            }
            if !bench
                .gpu
                .run_images(QueueKind::Graphics, state.preamble(), &[draw], &targets)?
            {
                return Err("translated draw did not finish".into());
            }
        } else if !bench.gpu.run(
            QueueKind::Graphics,
            &[initial, setup, draw].concat(),
            &targets,
        )? {
            return Err("translated draw did not finish".into());
        }
        if let Some(shared) = &mut shared {
            shared.retired = true;
        }
        let bytes = if let Some(window) = &guest_window {
            let alias = shared.as_ref().unwrap().read();
            // A WDDM import has a CPU mapping of its own; an amdgpu import of a memfd has only
            // the memfd's.
            #[cfg(windows)]
            {
                let imported = window.backing(1).ok_or("mirror backing missing")?.read()?;
                assert_eq!(imported, alias, "CPU alias differs from imported allocation");
            }
            let _ = window;
            alias
        } else {
            bench.res.color.buffer.read()?
        };
        let at = if mirror { GUARD } else { bench.res.color.at };
        let guards = bytes[at - GUARD..at]
            .iter()
            .chain(&bytes[at + SURFACE..at + SURFACE + GUARD])
            .filter(|&&b| b != 0x80)
            .count();
        let raw = &bytes[at..at + SURFACE];
        let unwritten = raw
            .chunks_exact(4)
            .filter(|pixel| *pixel == [0x80; 4])
            .count();
        let mismatches = raw
            .chunks_exact(4)
            .filter(|pixel| *pixel != [188, 188, 188, 255])
            .count();
        let stats = Words::of(&statistics)?;
        let deltas: Vec<String> = STATISTICS
            .iter()
            .enumerate()
            .map(|(i, name)| {
                format!(
                    "{name}={}",
                    stats
                        .u64(STATISTICS_BYTES + i as u64 * 8)
                        .wrapping_sub(stats.u64(i as u64 * 8))
                )
            })
            .collect();
        println!("{route}: guards={guards}, unwritten={unwritten}, mismatches={mismatches}, first={:?}\n  {}", &raw[..16], deltas.join(", "));
        let failed = if control {
            guards != 0
                || unwritten != (SIZE * SIZE) as usize
                || stats.u64(STATISTICS_BYTES).wrapping_sub(stats.u64(0)) != 0
        } else {
            guards != 0 || unwritten != 0 || mismatches != 0
        };
        if failed {
            failures.push(route);
        }
    }
    assert!(
        failures.is_empty(),
        "translated fullscreen clear failed: {failures:?}"
    );
    Ok(())
}

/// Diagnostics for the draw: what the vertex program's lanes were launched with, the pipeline
/// statistics around the draw, and the first texels the target and the TA read hold.
#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_draw_probe() -> Outcome<()> {
    let mut bench = Bench::new()?;
    let statistics = bench.gpu.memory(4096, MemoryKind::Readback)?;
    bench.res.color.buffer.fill(FILL)?;
    bench.res.records.fill(0xee)?;
    let target = Target { address: bench.res.color.address(), xor: 0, mode: 27 };
    let probe = bench.res.programs.vs_probe;
    if !bench.draw_with(probe, Some(target), None, Some(&statistics))? {
        println!("E-draw probe: the draw did not finish in time: stopping");
        return Ok(());
    }
    let res = &bench.res;
    println!("  addresses: code {:#x} (vs {:#x} ps {:#x} probe {:#x} cs {:#x}), ring {:#x}, color {:#x}, depth {:#x}, texels {:#x}, records {:#x}, statistics {:#x}",
        res.programs.buffer.address(), res.programs.vs_quad, res.programs.ps_pattern, res.programs.vs_probe, res.programs.cs_read,
        res.ring.address, res.color.address(), res.depth.address(), res.texels.address(), res.records.address(), statistics.address());
    let records = Words::of(&bench.res.records)?;
    for lane in 0..8u64 {
        let base = lane * 128;
        let s: Vec<String> = (0..16).map(|i| format!("{:08x}", records.u32(base + i * 4))).collect();
        let v: Vec<String> = (16..26).map(|i| format!("{:08x}", records.u32(base + i * 4))).collect();
        println!("  lane {lane}: exec {:08x}{:08x} s0..s15 {}  v0..v9 {}", records.u32(base + 27 * 4), records.u32(base + 26 * 4), s.join(" "), v.join(" "));
    }
    let stats = Words::of(&statistics)?;
    let deltas: Vec<String> = STATISTICS.iter().enumerate()
        .map(|(i, name)| format!("{name} {}", stats.u64(STATISTICS_BYTES + i as u64 * 8).wrapping_sub(stats.u64(i as u64 * 8))))
        .collect();
    println!("  pipeline statistics over the draw: {}", deltas.join(", "));
    let (guards, unwritten, raw) = bench.res.color.check()?;
    let first: Vec<String> = raw.chunks_exact(4).take(8).map(|w| format!("{:08x}", u32::from_le_bytes(w.try_into().unwrap()))).collect();
    println!("  target: guard bytes changed {guards}, unwritten dwords {unwritten}, first dwords {}", first.join(" "));
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_xor() -> Outcome<()> {
    let mut bench = Bench::new()?;
    println!("E-xor: CB writes (y << 16) | x into a 256 x 256 32-bit target whose base carries the XOR; TA reads it back with the same base");
    println!("{:>4} {:>5} {:>7} {:>10} {:>9} {:>14} {:>14}", "mode", "xor", "guards", "unwritten", "TA wrong", "vs xor 0 raw", "read w/o xor");
    let mut failures = Vec::new();
    let modes = color_modes();
    println!("host modes the mapping produces: {modes:?}");
    for mode in modes {
        let mask = xor_mask(mode);
        let mut plain: Option<Vec<u8>> = None;
        let xors: &[u32] = if mask == 0 { &[0] } else { &[0, 1, 0x5a & mask, mask] };
        for &xor in xors {
            bench.res.color.buffer.fill(FILL)?;
            let target = Target { address: bench.res.color.address(), xor, mode };
            if !bench.draw(Some(target), None)? {
                println!("mode {mode} xor {xor:#x}: the draw did not finish in time: stopping");
                return Ok(());
            }
            let (guards, unwritten, raw) = bench.res.color.check()?;
            let Some(texels) = bench.read(tsharp(target.address, xor, mode, 20))? else {
                println!("mode {mode} xor {xor:#x}: the read did not finish in time: stopping");
                return Ok(());
            };
            let wrong = pattern_mismatches(&texels);
            let moved = plain.as_ref().map(|p| p.chunks_exact(4).zip(raw.chunks_exact(4)).filter(|(a, b)| a != b).count());
            // The same memory read without the XOR: differs when the XOR moved the texels.
            let without = if xor == 0 { None } else {
                match bench.read(tsharp(target.address, 0, mode, 20))? {
                    Some(texels) => Some(pattern_mismatches(&texels)),
                    None => {
                        println!("mode {mode} xor {xor:#x}: the read without XOR did not finish in time: stopping");
                        return Ok(());
                    }
                }
            };
            if xor == 0 {
                plain = Some(raw);
            }
            let shown = |v: Option<usize>| v.map_or("-".to_string(), |v| v.to_string());
            println!("{:>4} {:>5} {:>7} {:>10} {:>9} {:>14} {:>14}", mode, format!("{xor:#x}"), guards, unwritten, wrong, shown(moved), shown(without));
            if guards != 0 || unwritten != 0 || wrong != 0 {
                failures.push(format!("mode {mode} xor {xor:#x}"));
            }
        }
    }
    // Depth: DB writes the plane z = 0.5 + x/4 + y/8 (in clip space) with the XOR; TA reads the
    // 32-bit float depth back with it. Every XOR must give the texels the plain target gives.
    println!("E-xor depth (64KB_Z_X, 32-bit float): DB writes with the XOR, TA reads with it");
    let mut reference: Option<Vec<u32>> = None;
    for xor in [0, 1, 0x5a, 0xff] {
        bench.res.color.buffer.fill(FILL)?;
        bench.res.depth.buffer.fill(FILL)?;
        let color = Target { address: bench.res.color.address(), xor: 0, mode: 27 };
        let depth = Target { address: bench.res.depth.address(), xor, mode: DEPTH_MODE };
        if !bench.draw(Some(color), Some(depth))? {
            println!("depth xor {xor:#x}: the draw did not finish in time: stopping");
            return Ok(());
        }
        let (guards, unwritten, _) = bench.res.depth.check()?;
        let Some(texels) = bench.read(tsharp(depth.address, xor, DEPTH_MODE, 22))? else {
            println!("depth xor {xor:#x}: the read did not finish in time: stopping");
            return Ok(());
        };
        let values: Vec<u32> = (0..SIZE * SIZE).map(|i| texels.u32(u64::from(i) * 4)).collect();
        let range = values.iter().map(|&v| f32::from_bits(v)).fold((f32::MAX, f32::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)));
        let differ = reference.as_ref().map(|r| r.iter().zip(&values).filter(|(a, b)| a != b).count());
        println!("  xor {:>5}: guard bytes changed {guards}, unwritten {unwritten}, depth range {:.4}..{:.4}, texels differing from xor 0: {}",
            format!("{xor:#x}"), range.0, range.1, differ.map_or("-".to_string(), |d| d.to_string()));
        if guards != 0 || unwritten != 0 || differ.is_some_and(|d| d != 0) {
            failures.push(format!("depth xor {xor:#x}"));
        }
        if xor == 0 {
            reference = Some(values);
        }
    }
    println!("E-xor: {}", if failures.is_empty() { "every mode and XOR consistent, nothing outside the surface".to_string() } else { format!("failed: {}", failures.join(", ")) });
    Ok(())
}

/// How E-idx programs the primitive and index types before the draw.
#[derive(Clone, Copy, Debug)]
enum Types {
    /// SET_UCONFIG_REG_INDEX: 32-bit indices, triangles.
    Indexed32,
    /// SET_UCONFIG_REG_INDEX: 16-bit indices, points.
    Indexed16,
    /// SET_UCONFIG_REG_INDEX to 16-bit points, then a LOAD_UCONFIG_REG_INDEX table of 32-bit
    /// triangles.
    LoadOverIndexed,
    /// The same with plain SET_UCONFIG_REG instead of the LOAD.
    SetOverIndexed,
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_idx() -> Outcome<()> {
    let mut bench = Bench::new()?;
    let mut indices = bench.gpu.memory(4096, MemoryKind::Readback)?;
    indices.write(0, &[5u32, 6, 7, 8, 9, 10].map(u32::to_le_bytes).concat())?;
    let mut table = bench.gpu.memory(4096, MemoryKind::Readback)?;
    let prim = (g::VGT_PRIMITIVE_TYPE::OFFSET - 0x3_0000) / 4;
    let index = (g::VGT_INDEX_TYPE::OFFSET - 0x3_0000) / 4;
    table.write(0, &[index, 1, prim, 4].map(u32::to_le_bytes).concat())?;
    println!("E-idx: DRAW_INDEX_2 of six indices 5..10 stored as 32-bit (as 16-bit: 5 0 6 0 7 0); the vertex program counts VertexIDs and primitives");
    let mut rows = Vec::new();
    for types in [Types::Indexed32, Types::Indexed16, Types::LoadOverIndexed, Types::SetOverIndexed] {
        bench.res.records.fill(0)?;
        let mut ib = begin(bench.res.ring)?;
        pipeline(&mut ib, bench.res.programs.vs_record, bench.res.programs.ps_pattern, false)?;
        targets(&mut ib, None, None)?;
        let (index_type, prim_type) = match types {
            Types::Indexed32 => (1, 4),
            _ => (0, 1),
        };
        set_indexed(&mut ib, g::VGT_INDEX_TYPE::OFFSET, 2, index_type)?;
        set_indexed(&mut ib, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, prim_type)?;
        match types {
            Types::LoadOverIndexed => {
                let address = table.address();
                ib.stream.raw_packet(cp::pfp::LOAD_UCONFIG_REG_INDEX::OPCODE, 0, &[address as u32, (address >> 32) as u32, 0x8000_0000, 2])?;
            }
            Types::SetOverIndexed => {
                ib.set(reg(g::VGT_INDEX_TYPE::OFFSET), &[1])?;
                ib.set(reg(g::VGT_PRIMITIVE_TYPE::OFFSET), &[4])?;
            }
            _ => {}
        }
        ib.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[1])?;
        let base = indices.address();
        ib.stream.raw_packet(pkt3::DRAW_INDEX_2, 0, &[6, base as u32, (base >> 32) as u32, 6, 0])?;
        ib.stream.release_mem_pws_bottom_of_pipe()?;
        ib.stream.acquire_mem_pws_wait()?;
        ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        let words = ib.finish();
        let mut targets = bench.res.targets().to_vec();
        targets.extend([&indices, &table]);
        if !bench.gpu.run(QueueKind::Graphics, &words, &targets)? {
            println!("{types:?}: the draw did not finish in time: stopping");
            return Ok(());
        }
        let records = Words::of(&bench.res.records)?;
        let seen: Vec<String> = (0..64u64).filter_map(|id| {
            let count = records.u32(id * 4);
            (count != 0).then(|| if count == 1 { id.to_string() } else { format!("{id}x{count}") })
        }).collect();
        let primitives = records.u32(1020 * 4);
        println!("  {:<16} VertexIDs {:<24} primitives {primitives}", format!("{types:?}"), seen.join(" "));
        rows.push((types, seen.join(" "), primitives));
    }
    let same = |a: usize, b: usize| rows[a].1 == rows[b].1 && rows[a].2 == rows[b].2;
    println!("E-idx: LOAD after indexed writes {} the indexed writes; plain SET after them {}",
        if same(2, 0) { "acts like" } else if same(2, 1) { "leaves the stale state of" } else { "differs from both of" },
        if same(3, 0) { "acts like them" } else if same(3, 1) { "leaves the stale state" } else { "differs from both" });
    Ok(())
}

/// How E-forms issues its draw of six vertices.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Form {
    /// DRAW_INDEX_2: the index buffer and the count in the packet.
    Index2,
    /// DRAW_INDEX_INDIRECT with INDEX_BASE, INDEX_BUFFER_SIZE and SET_BASE, the arguments in
    /// memory. The packet names the SH registers that take the base vertex and the start
    /// instance: a vertex user data register (radv's way) where the flag is set, SH register 0
    /// where it is not, as a title passes them when its vertex program takes neither.
    IndexIndirect { vertex_located: bool, instance_located: bool },
    /// DRAW_INDIRECT without indices, the first vertex 5 in the arguments. It reaches the
    /// vertex program through the base vertex register, so the VertexIDs counted are 0..5.
    Indirect,
    /// DRAW_INDEX_AUTO of this many vertices, 0 up: more than one subgroup without instances.
    Auto { vertices: u32 },
}

/// E-forms: do the draw packets a title records end, and do they draw what their arguments say?
/// Six vertices as two triangles, once and with more instances, with 16-bit and 32-bit indices,
/// alone and after a compute dispatch on the same queue; the vertex program counts VertexIDs and
/// primitives. `WP0_FORMS=<case>,...` runs only those cases (numbered from 0): a draw that does
/// not end loses the device, so the cases after it need a run of their own.
#[test]
#[ignore = "requires the mix GPU (gfx1151)"]
fn e_draw_forms() -> Outcome<()> {
    const DRAW_INDIRECT: u32 = 0x24;
    const DRAW_INDEX_INDIRECT: u32 = 0x25;
    const INDEX_BASE: u32 = 0x26;
    const INDEX_BUFFER_SIZE: u32 = 0x13;
    const SET_BASE: u32 = 0x11;
    const ZERO: Form = Form::IndexIndirect { vertex_located: false, instance_located: false };
    const LOCATED: Form = Form::IndexIndirect { vertex_located: true, instance_located: true };
    let cases = [
        (Form::Index2, true, 1u32, false),
        (Form::Index2, false, 1, false),
        (Form::Index2, false, 73, false),
        (Form::Indirect, true, 1, false),
        (Form::Indirect, true, 73, false),
        (LOCATED, true, 1, false),
        (LOCATED, false, 73, false),
        (ZERO, true, 1, false),
        (ZERO, false, 1, false),
        (ZERO, false, 2, false),
        (Form::IndexIndirect { vertex_located: true, instance_located: false }, false, 73, false),
        (Form::IndexIndirect { vertex_located: false, instance_located: true }, false, 73, false),
        (ZERO, true, 73, false),
        (ZERO, false, 73, false),
        (ZERO, false, 73, true),
        (Form::Auto { vertices: 6 }, true, 1, false),
        (Form::Auto { vertices: 438 }, true, 1, false),
        (Form::Auto { vertices: 6 }, true, 73, false),
        (Form::Index2, true, 73, false),
    ];
    let only: Option<Vec<usize>> = std::env::var("WP0_FORMS").ok().map(|list| list.split(',').filter_map(|case| case.trim().parse().ok()).collect());
    let mut bench = Bench::new()?;
    let mut indices32 = bench.gpu.memory(4096, MemoryKind::Readback)?;
    indices32.write(0, &[5u32, 6, 7, 8, 9, 10].map(u32::to_le_bytes).concat())?;
    let mut indices16 = bench.gpu.memory(4096, MemoryKind::Readback)?;
    indices16.write(0, &[5u16, 6, 7, 8, 9, 10].map(u16::to_le_bytes).concat())?;
    let mut arguments = bench.gpu.memory(4096, MemoryKind::Readback)?;
    println!("E-forms: six vertices 5..10 as two triangles; the vertex program counts VertexIDs and primitives");
    let mut failures = Vec::new();
    for (case, &(form, wide, instances, after_dispatch)) in cases.iter().enumerate() {
        if only.as_ref().is_some_and(|only| !only.contains(&case)) {
            continue;
        }
        bench.res.records.fill(0)?;
        // An indexed draw's arguments: index count, instance count, first index, base vertex,
        // start instance; a plain one's: vertex count, instance count, first vertex, start instance.
        let words: [u32; 5] = if form == Form::Indirect { [6, instances, 5, 0, 0] } else { [6, instances, 0, 0, 0] };
        arguments.write(0, &words.map(u32::to_le_bytes).concat())?;
        let mut ib = Ib::graphics();
        // The programs were just written: no cache may hold what their pages held before.
        if std::env::var_os("WP0_FORMS_STALE").is_none() {
            ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        }
        if after_dispatch {
            let descriptor = tsharp(bench.res.color.address(), 0, 27, 39);
            prepare_read(&mut ib, &bench.res.programs, descriptor, bench.res.texels.address())?;
            ib.stream.raw_packet(pkt3::DISPATCH_DIRECT, SHADER_TYPE_COMPUTE, &[4, 1, 1, 1])?;
            ib.stream.event_write(event::CS_PARTIAL_FLUSH, event::INDEX_PARTIAL_FLUSH)?;
        }
        ib.stream.extend(begin(bench.res.ring)?.stream.words());
        pipeline(&mut ib, bench.res.programs.vs_record, bench.res.programs.ps_pattern, false)?;
        targets(&mut ib, None, None)?;
        set_indexed(&mut ib, g::VGT_INDEX_TYPE::OFFSET, 2, u32::from(wide))?;
        set_indexed(&mut ib, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, 4)?;
        let base = if wide { indices32.address() } else { indices16.address() };
        let at = arguments.address();
        let user = (g::SPI_SHADER_USER_DATA_GS_0::OFFSET - 0xb000) / 4;
        match form {
            Form::Index2 => {
                ib.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[instances])?;
                ib.stream.raw_packet(pkt3::DRAW_INDEX_2, 0, &[6, base as u32, (base >> 32) as u32, 6, 0])?;
            }
            Form::IndexIndirect { vertex_located, instance_located } => {
                ib.stream.raw_packet(INDEX_BASE, 0, &[base as u32, (base >> 32) as u32])?;
                ib.stream.raw_packet(INDEX_BUFFER_SIZE, 0, &[6])?;
                ib.stream.raw_packet(SET_BASE, 0, &[1, at as u32, (at >> 32) as u32])?;
                let (vertex, instance) = (if vertex_located { user } else { 0 }, if instance_located { user + 1 } else { 0 });
                ib.stream.raw_packet(DRAW_INDEX_INDIRECT, 0, &[0, vertex, instance, 0])?;
            }
            Form::Auto { vertices } => {
                ib.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[instances])?;
                ib.stream.raw_packet(pkt3::DRAW_INDEX_AUTO, 0, &[vertices, g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2)])?;
            }
            Form::Indirect => {
                ib.stream.raw_packet(SET_BASE, 0, &[1, at as u32, (at >> 32) as u32])?;
                ib.stream.raw_packet(DRAW_INDIRECT, 0, &[0, user, user + 1, g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2)])?;
            }
        }
        ib.stream.release_mem_pws_bottom_of_pipe()?;
        ib.stream.acquire_mem_pws_wait()?;
        ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        let name = format!("{case:>2} {form:?} {} x{instances}{}", if wide { "32-bit" } else { "16-bit" }, if after_dispatch { " after a dispatch" } else { "" });
        let mut targets = bench.res.targets().to_vec();
        targets.extend([&indices32, &indices16, &arguments]);
        if !bench.gpu.run(QueueKind::Graphics, &ib.finish(), &targets)? {
            println!("  {name:<88} did not finish in time: stopping");
            return Err(format!("E-forms: {name} did not end").into());
        }
        let records = Words::of(&bench.res.records)?;
        let seen: Vec<String> = (0..64u64).filter_map(|id| {
            let count = records.u32(id * 4);
            (count != 0).then(|| if count == 1 { id.to_string() } else { format!("{id}x{count}") })
        }).collect();
        let primitives = records.u32(1020 * 4);
        let (ids, triangles) = match form {
            Form::Indirect => (0..=5, 2),
            Form::Auto { vertices } => (0..=vertices.min(64) - 1, vertices / 3),
            _ => (5..=10, 2),
        };
        let wanted = ids.map(|id| if instances == 1 { id.to_string() } else { format!("{id}x{instances}") }).collect::<Vec<_>>().join(" ");
        let right = seen.join(" ") == wanted && primitives == triangles * instances;
        println!("  {name:<88} VertexIDs {:<36} primitives {primitives}{}", seen.join(" "), if right { "" } else { "  <- not what the arguments say" });
        if !right {
            failures.push(name);
        }
    }
    println!("E-forms: {}", if failures.is_empty() { "every case run ends and draws what its arguments say".into() } else { format!("wrong: {failures:?}") });
    Ok(())
}

/// E-forms, repeated: one draw of 438 vertices (several subgroups) as `WP0_REPEAT` submissions of
/// one process (40 without it). Which submission, if any, does not end?
#[test]
#[ignore = "requires the mix GPU (gfx1151)"]
fn e_draw_repeat() -> Outcome<()> {
    let repeats: u32 = std::env::var("WP0_REPEAT").ok().and_then(|count| count.trim().parse().ok()).unwrap_or(40);
    let vertices: u32 = std::env::var("WP0_VERTICES").ok().and_then(|count| count.trim().parse().ok()).unwrap_or(438);
    let mut bench = Bench::new()?;
    for round in 1..=repeats {
        bench.res.records.fill(0)?;
        let mut ib = Ib::graphics();
        ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        ib.stream.extend(begin(bench.res.ring)?.stream.words());
        pipeline(&mut ib, bench.res.programs.vs_record, bench.res.programs.ps_pattern, false)?;
        targets(&mut ib, None, None)?;
        set_indexed(&mut ib, g::VGT_PRIMITIVE_TYPE::OFFSET, 1, 4)?;
        ib.stream.raw_packet(pkt3::NUM_INSTANCES, 0, &[1])?;
        ib.stream.raw_packet(pkt3::DRAW_INDEX_AUTO, 0, &[vertices, g::VGT_DRAW_INITIATOR::SOURCE_SELECT.put(2)])?;
        ib.stream.release_mem_pws_bottom_of_pipe()?;
        ib.stream.acquire_mem_pws_wait()?;
        ib.stream.acquire_mem_global(gcr::INVALIDATE_ALL)?;
        if !bench.gpu.run(QueueKind::Graphics, &ib.finish(), &bench.res.targets())? {
            println!("E-repeat: submission {round} of {repeats} ({vertices} vertices) did not end");
            return Err("E-repeat: a draw did not end".into());
        }
        let primitives = Words::of(&bench.res.records)?.u32(1020 * 4);
        if primitives != vertices / 3 {
            println!("E-repeat: submission {round} counted {primitives} primitives, not {}", vertices / 3);
        }
    }
    println!("E-repeat: {repeats} submissions of {vertices} vertices ended");
    Ok(())
}
