//! Guest (gfx10) resource descriptors in host (gfx11 or gfx12) form.
//!
//! The translation converts a guest V#, T# or S# where an instruction uses it (12, 38 and 8
//! SALU instructions on gfx11, a T# at a tail slot some forty more; 12, 45 and 15 on gfx12;
//! `lowering::descriptors`), reading formats
//! and swizzle modes from a table the runtime places in GPU memory ([`lut`],
//! [`crate::ShaderInterface::descriptor_lut`]). [`HostDescriptors`] computes the same
//! conversions on the CPU: the runtime uses them for descriptors it converts itself, and the
//! tests check the emitted code against them.
//!
//! gfx11 field changes (Mesa `gfx10-rsrc.json` / `gfx11-rsrc.json`): V# word1 SWIZZLE_ENABLE
//! moves to bits 31:30 and CACHE_SWIZZLE goes; word3 FORMAT shrinks to 6 bits (renumbered) and
//! RESOURCE_LEVEL goes. T# word1 loses MIN_LOD (to word5 bits 31:27 and word6 bits 6:0) and
//! gains MAX_MIP from word5; FORMAT shrinks to 8 bits; word6 metadata fields go; word4 pitch
//! is cleared for redirected 1D, 2D and MSAA copies. Direct linear pitch is preserved.
//! S# BORDER_COLOR_PTR moves from bits 11:0 to 29:18 and
//! MIP_POINT_PRECLAMP goes. T# addresses of non-linear surfaces move 1 TiB up, to the host
//! layout copies the runtime keeps there. Host copies have no pipe/bank XOR, so the guest's
//! (the BASE_ADDRESS bits below the block size in XOR swizzle modes, [`xor_bits`]) is cleared:
//! the PS5 applies XOR bits gfx11 does not. In the 2D modes without an XOR those bits name a
//! slot of a mip tail, and the view becomes a level of a chain ([`TailSlot`]).
//!
//! A host that renders the title's DCC natively ([`crate::ShaderInterface::native_dcc`]) keeps
//! the metadata of a gfx11 T# with COMPRESSION_EN instead ([`convert_tsharp_native_dcc`]; seven
//! more SALU instructions).
//!
//! gfx12 (`gfx12-rsrc.json`, Mesa `ac_build_gfx12_texture_descriptor` and the gfx12 branch of
//! `ac_build_sampler_descriptor`) keeps the gfx11 V# and the gfx11 format numbers. The T# moves
//! again: word1 holds MAX_MIP (16:12), FORMAT (24:17) and BASE_LEVEL (29:25); word3 LAST_LEVEL
//! is 19:15; DEPTH and BASE_ARRAY widen in place; word5 has UAV3D (4, gfx10's nonzero
//! ARRAY_PITCH), MIN_LOD_WARN (17:5) and MIN_LOD bits 5:0 (31:26), word6 MIN_LOD bits 12:6;
//! LOD_HDW_CNT_EN and PRT_DEFAULT go. SW_MODE takes gfx12's own numbers, which only name a block
//! size and 2D or 3D ([`HostDescriptors::host_swizzle_mode`]); every non-linear surface goes to
//! its host copy 1 TiB up, without the guest's XOR. The S# widens MIN_LOD and MAX_LOD to 13 bits
//! and splits PERF_MIP into word2 bits 31:30 and word3 bits 1:0, where gfx10 had
//! BLEND_ZERO_PRT and the low BORDER_COLOR_PTR bits.

use crate::TargetIsa;

/// Bytes of [`lut`]: 512 image formats, 4096 gfx11 T# swizzle entries, 128 buffer formats and
/// 4096 gfx12 T# swizzle entries.
pub const LUT_BYTES: usize = 35_328;
/// Image format entries: `gfx11 FORMAT << 20` at `4 * gfx10 FORMAT`; bit2 marks a
/// 64/128-bit uncompressed element whose thin plain-D equations match both profiles. gfx12
/// reads the same entries shifted right by 3: its FORMAT field is 24:17 and the mark falls off.
pub const LUT_IMAGE_FORMATS: u32 = 0;
/// T# entries at `4 * word3[31:20]` (TYPE, BC_SWIZZLE, SW_MODE): host `SW_MODE << 20`, bit 0
/// to redirect the address to the host copy, bit 1 to clear word4 bits 13:0, bits 15:8 the
/// word0 bits to clear (the guest's pipe/bank XOR, [`xor_bits`]); bit2 marks thin plain-D.
/// With bit 3 the cleared bits name a slot of a mip tail instead, and bits 19:16 are the last
/// slot of the mode's tails ([`TailSlot`]).
pub const LUT_SWIZZLE_MODES: u32 = 2048;
/// Buffer format entries: `gfx11 FORMAT << 12` at `4 * gfx10 FORMAT`, for gfx11 and gfx12.
pub const LUT_BUFFER_FORMATS: u32 = 2048 + 16_384;
/// gfx12 T# entries, laid out as [`LUT_SWIZZLE_MODES`] with gfx12 swizzle modes (and no
/// thin plain-D mark: no gfx10 layout is proven to equal a gfx12 one).
pub const LUT_GFX12_SWIZZLE_MODES: u32 = 2048 + 16_384 + 512;

const IMAGE_ENTRIES: usize = 512;
const MODE_ENTRIES: usize = 4096;
const BUFFER_ENTRIES: usize = 128;
const SHADOW_REDIRECT: u32 = 1;
const CLEAR_PITCH: u32 = 2;
pub(crate) const DIRECT_D: u32 = 4;
/// The address bits below the block name a slot of a mip tail ([`TailSlot`]).
pub(crate) const TAIL_SLOTS: u32 = 8;
pub(crate) const XOR_SHIFT: u32 = 8;
/// Where an entry with [`TAIL_SLOTS`] holds the last slot of its tails.
pub(crate) const TAIL_LAST_SHIFT: u32 = 16;
/// gfx12 reads [`LUT_IMAGE_FORMATS`] entries shifted right by this.
pub(crate) const GFX12_FORMAT_SHIFT: u32 = 3;
/// T# TYPE values with a pitch in word4 when linear, cleared for their host copies.
const PITCHED_TYPES: [u8; 3] = [8, 9, 14];
/// T# word6 COMPRESSION_EN (Mesa `S_00A018_COMPRESSION_EN`, gfx10 to gfx11).
pub const COMPRESSION_EN: u32 = 1 << 21;
/// The T# word6 fields a host rendering the title's DCC natively keeps from a guest T# with
/// [`COMPRESSION_EN`] (Mesa `S_00A018_*`, at the same bits on gfx10, gfx10.3 and gfx11):
/// ITERATE_256 (10), MAX_UNCOMPRESSED_BLOCK_SIZE (16:15), MAX_COMPRESSED_BLOCK_SIZE (18:17),
/// META_PIPE_ALIGNED (19), WRITE_COMPRESS_ENABLE (20), COMPRESSION_EN (21), COLOR_TRANSFORM (23)
/// and META_DATA_ADDRESS_LO (31:24, metadata address bits 15:8). ALPHA_IS_ON_MSB (22) stays 0:
/// the host's CB writes gfx11 DCC, for which Mesa never sets it (`ac_alpha_is_on_msb` is false
/// from gfx11 on). Bits 9:0 and 14:11 are gfx10's COUNTER_BANK_ID and LLC_NOALLOC but gfx11's
/// MIN_LOD_HI and SAMPLE_PATTERN_OFFSET, and stay as [`convert_tsharp`] sets them.
pub const DCC_WORD6_FIELDS: u32 = 0xffbf_8400;
/// T# word6 ALPHA_IS_ON_MSB (Mesa `S_00A018_ALPHA_IS_ON_MSB`).
#[cfg(test)]
const ALPHA_IS_ON_MSB: u32 = 1 << 22;
/// The T# swizzle-mode entry bits (of the guest's XOR, [`XOR_SHIFT`]) that the DCC metadata
/// address holds too: those below its 4 KiB alignment ([`convert_tsharp_native_dcc`]).
pub(crate) const DCC_XOR_BITS: u32 = 4;

/// The descriptor layout of a host target that does not read PS5 descriptors as they are.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum HostDescriptors {
    /// gfx11 and gfx11.5.
    Gfx11,
    Gfx12,
}

impl HostDescriptors {
    /// The conversion `target` needs; `None` where guest descriptors are read as they are
    /// (gfx1013 and gfx10.3).
    pub fn for_target(target: TargetIsa) -> Option<Self> {
        match target {
            TargetIsa::Gfx11 | TargetIsa::Gfx115 => Some(Self::Gfx11),
            TargetIsa::Gfx12 => Some(Self::Gfx12),
            TargetIsa::Gfx1013 | TargetIsa::Gfx103 => None,
        }
    }

    /// Where this layout's T# entries start in [`lut`].
    pub fn swizzle_modes(self) -> u32 {
        match self {
            Self::Gfx11 => LUT_SWIZZLE_MODES,
            Self::Gfx12 => LUT_GFX12_SWIZZLE_MODES,
        }
    }

    /// The swizzle mode of the host copy of a guest surface with T# TYPE `ty` and SW_MODE `sw`,
    /// which the runtime creates its copies with. gfx11: [`host_swizzle_mode`]. gfx12 has one
    /// layout per block size, 2D or 3D: the guest's block size is kept (256 B, 4 KiB, 64 KiB; the
    /// variable-size modes 28-31 take 256 KiB as on gfx11), and 3D surfaces whose guest mode is
    /// thick (Z or S micro tiles) take the 3D layout, where 256 B blocks do not exist.
    pub fn host_swizzle_mode(self, ty: u8, sw: u8) -> u8 {
        match self {
            Self::Gfx11 => host_swizzle_mode(ty, sw),
            Self::Gfx12 => Self::gfx12_swizzle_mode(ty, sw),
        }
    }

    /// Whether a guest surface is sampled where it lies, at its guest address and layout,
    /// rather than through its host copy.
    pub fn samples_in_place(self, ty: u8, sw: u8, format: u16) -> bool {
        match self {
            Self::Gfx11 => samples_in_place_for_format(ty, sw, format),
            Self::Gfx12 => sw == 0,
        }
    }

    /// A gfx10 V# as the host reads it: gfx12 keeps gfx11's buffer descriptor.
    pub fn vsharp(self, g: [u32; 4]) -> [u32; 4] {
        convert_vsharp(g)
    }

    /// A gfx10 T# (`r128`: words 4-7 zero) as the host reads it.
    pub fn tsharp(self, g: [u32; 8]) -> [u32; 8] {
        match self {
            Self::Gfx11 => convert_tsharp(g),
            Self::Gfx12 => Self::gfx12_tsharp(g),
        }
    }

    /// [`Self::tsharp`] for a host that renders the title's DCC natively or not
    /// ([`crate::ShaderInterface::native_dcc`]): gfx11 then keeps a compressed T#'s metadata
    /// ([`convert_tsharp_native_dcc`]); gfx12 reads none from a T#.
    pub fn tsharp_with(self, g: [u32; 8], native_dcc: bool) -> [u32; 8] {
        match self {
            Self::Gfx11 if native_dcc => convert_tsharp_native_dcc(g),
            _ => self.tsharp(g),
        }
    }

    /// A gfx10 S# as the host reads it.
    pub fn ssharp(self, g: [u32; 4]) -> [u32; 4] {
        match self {
            Self::Gfx11 => convert_ssharp(g),
            Self::Gfx12 => Self::gfx12_ssharp(g),
        }
    }

    /// The [`lut`] entry for `word3[31:20]` of a guest T#.
    fn swizzle_entry(self, index: usize) -> u32 {
        match self {
            Self::Gfx11 => swizzle_entry(index),
            Self::Gfx12 => Self::gfx12_swizzle_entry(index),
        }
    }

    /// gfx12's swizzle mode for the host copy ([`Self::host_swizzle_mode`]).
    fn gfx12_swizzle_mode(ty: u8, sw: u8) -> u8 {
        const TYPE_3D: u8 = 10;
        // Mesa addrlib `Addr3SwizzleMode`.
        const SW_256B_2D: u8 = 1;
        const SW_4KB_2D: u8 = 2;
        const SW_64KB_2D: u8 = 3;
        const SW_256KB_2D: u8 = 4;
        const SW_4KB_3D: u8 = 5;
        const SW_64KB_3D: u8 = 6;
        const SW_256KB_3D: u8 = 7;
        if sw == 0 {
            return 0;
        }
        // gfx10 micro tiles: Z (0) and S (1) are thick on 3D surfaces, D (2) and R (3) thin.
        let micro = if sw < 4 { sw } else { sw % 4 };
        match (ty == TYPE_3D, micro <= 1, GuestBlock::of(sw)) {
            (true, true, GuestBlock::B256 | GuestBlock::K4) => SW_4KB_3D,
            (true, true, GuestBlock::K64) => SW_64KB_3D,
            (true, true, GuestBlock::K256) => SW_256KB_3D,
            (true, false, GuestBlock::B256) | (_, _, GuestBlock::K4) => SW_4KB_2D,
            (false, _, GuestBlock::B256) => SW_256B_2D,
            (_, _, GuestBlock::K64) => SW_64KB_2D,
            (_, _, GuestBlock::K256) => SW_256KB_2D,
        }
    }

    /// A [`LUT_GFX12_SWIZZLE_MODES`] entry: every non-linear surface goes to its host copy.
    fn gfx12_swizzle_entry(index: usize) -> u32 {
        let (ty, sw) = ((index >> 8) as u8, (index & 0x1f) as u8);
        let mut entry = u32::from(Self::gfx12_swizzle_mode(ty, sw)) << 20;
        if sw != 0 {
            entry |= SHADOW_REDIRECT | (xor_bits(sw) << XOR_SHIFT);
            if PITCHED_TYPES.contains(&ty) {
                entry |= CLEAR_PITCH;
            }
        }
        entry
    }

    /// A gfx10 T# as gfx12 reads it ([`Self::tsharp`]).
    fn gfx12_tsharp(g: [u32; 8]) -> [u32; 8] {
        let format = image_entry(bfe(g[1], 20, 9)) >> GFX12_FORMAT_SHIFT;
        let mode = Self::gfx12_swizzle_entry((g[3] >> 20) as usize);
        let min_lod = bfe(g[1], 8, 12);
        let pitch_mask = if mode & CLEAR_PITCH != 0 {
            0xffff_c000
        } else {
            u32::MAX
        };
        let uav3d = bfe(g[5], 0, 4).min(1) << 4;
        [
            g[0] & !bfe(mode, XOR_SHIFT, 8),
            (g[1] & 0xc000_00ff)
                | (bfe(g[5], 4, 4) << 12)
                | format
                | (bfe(g[3], 12, 4) << 25)
                | (mode & SHADOW_REDIRECT),
            g[2] & 0x0fff_cfff,
            (g[3] & 0xfe00_0fff) | (bfe(g[3], 16, 4) << 15) | (mode & 0x01f0_0000),
            g[4] & 0x1fff_3fff & pitch_mask,
            (bfe(g[5], 8, 12) << 5) | (g[5] & 0x00f0_0000) | uav3d | (min_lod << 26),
            min_lod >> 6,
            0,
        ]
    }

    /// A gfx10 S# as gfx12 reads it ([`Self::ssharp`]).
    fn gfx12_ssharp(g: [u32; 4]) -> [u32; 4] {
        let perf_mip = bfe(g[1], 24, 4);
        [
            g[0],
            (g[1] & 0xf000_0fff) | (bfe(g[1], 12, 12) << 13),
            (g[2] & 0x2fff_ffff) | (perf_mip << 30),
            (perf_mip >> 2) | ((g[3] << 18) & 0x3ffc_0000) | (g[3] & 0xc000_0000),
        ]
    }
}

/// gfx10 FORMAT and gfx11 FORMAT of every format both generations have, from Mesa's register
/// database (MIT). The 32 others have no gfx11 equivalent and convert to FORMAT_INVALID (0).
#[rustfmt::skip]
const FORMATS: [(u16, u8); 128] = [
    (0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 8), (9, 9), (10, 10),
    (11, 11), (12, 12), (13, 13), (14, 14), (15, 15), (16, 16), (17, 17), (18, 18), (19, 19),
    (20, 20), (21, 21), (22, 22), (23, 23), (24, 24), (25, 25), (26, 26), (27, 27), (28, 28),
    (29, 29), (36, 30), (43, 31), (44, 32), (45, 33), (48, 34), (49, 35), (50, 36), (51, 37),
    (52, 38), (53, 39), (54, 40), (55, 41), (56, 42), (57, 43), (58, 44), (59, 45), (60, 46),
    (61, 47), (62, 48), (63, 49), (64, 50), (65, 51), (66, 52), (67, 53), (68, 54), (69, 55),
    (70, 56), (71, 57), (72, 58), (73, 59), (74, 60), (75, 61), (76, 62), (77, 63), (128, 64),
    (129, 65), (130, 66), (131, 227), (132, 67), (133, 68), (134, 69), (135, 70), (136, 71),
    (137, 72), (138, 73), (139, 74), (140, 75), (141, 76), (142, 77), (143, 78), (144, 79),
    (145, 80), (146, 81), (147, 82), (148, 83), (149, 84), (150, 85), (151, 86), (152, 87),
    (153, 88), (154, 89), (169, 109), (170, 110), (171, 111), (172, 112), (173, 113), (174, 114),
    (175, 115), (176, 116), (177, 117), (178, 118), (179, 119), (180, 120), (181, 121),
    (182, 122), (265, 207), (266, 208), (267, 209), (268, 210), (269, 211), (270, 212),
    (271, 213), (272, 214), (273, 215), (274, 216), (275, 217), (276, 218), (277, 219),
    (278, 220), (279, 90), (280, 91), (281, 92), (282, 93), (283, 94), (284, 95), (285, 228),
    (286, 205), (292, 206),
];

pub fn gfx11_format(gfx10: u16) -> Option<u8> {
    FORMATS
        .iter()
        .find(|&&(old, _)| old == gfx10)
        .map(|&(_, new)| new)
}

/// gfx11 3D surfaces accept these swizzle modes (`Gfx11Rsrc3dSwModeMask`).
const GFX11_3D_MODES: [u8; 12] = [0, 5, 9, 17, 21, 24, 25, 26, 27, 28, 29, 31];

/// Whether the modeled gfx10 guest layout can be addressed in place on this gfx11 host.
/// Sharing a SW_MODE number does not prove this: Mesa addrlib gives different addresses even
/// for the accepted 3D S modes under guest GB_ADDR_CONFIG 0x44 and host 0x343. Until an exact
/// layout/type/element-size proof is available only linear images pass this coarse predicate.
/// [`samples_in_place_for_format`] additionally admits the proven thin-D element sizes.
pub fn samples_in_place(_ty: u8, sw: u8) -> bool {
    sw == 0
}

/// The complete GFX10/16-pipe and GFX11/0x343 equations are equal for thin plain
/// 64KB_D with 64/128-bit uncompressed elements. It has no pipe/bank XOR; both
/// layouts use the same block/mip/slice placement. Other element sizes differ.
pub fn samples_in_place_for_format(ty: u8, sw: u8, format: u16) -> bool {
    samples_in_place(ty, sw) || (direct_d_type(ty, sw) && direct_d_format(format))
}

fn direct_d_type(ty: u8, sw: u8) -> bool {
    matches!(ty, 9 | 11 | 13) && sw == 10
}
fn direct_d_format(format: u16) -> bool {
    matches!(format,62..=71|75..=77)
}

/// The gfx11 swizzle mode of the host copy of a guest surface with T# TYPE `ty` and SW_MODE
/// `sw`, which is also the mode the host renders a guest colour target with
/// (`pm4-proc/agc/register_classes.json` `gfx115_swizzles.color_2d` must equal the 2D column).
/// 2D surfaces: the S modes and the Z modes other than 64KB_Z_X and 256KB_Z_X take the D mode of
/// the same block size and XOR kind; the gfx11.5 CB renders those S and Z modes wrong (WP0
/// E-xor, decisions D81). 1D and MSAA surfaces take R_X unless they are Z_X; 3D surfaces keep
/// their mode when gfx11 has it, else 64KB_S.
pub fn host_swizzle_mode(ty: u8, sw: u8) -> u8 {
    const TYPE_3D: u8 = 10;
    const Z_X_64KB: u8 = 24;
    const R_X_64KB: u8 = 27;
    const S_64KB: u8 = 9;
    match (ty, sw) {
        (_, 0) => 0,
        (TYPE_3D, sw) if GFX11_3D_MODES.contains(&sw) => sw,
        (TYPE_3D, _) => S_64KB,
        (8 | 12 | 14 | 15, Z_X_64KB) => Z_X_64KB,
        (8 | 12 | 14 | 15, _) => R_X_64KB,
        // S: 256B, 4KB, 64KB, 64KB_T, 4KB_X, 64KB_X, 256KB_X.
        (_, 1 | 5 | 9 | 17 | 21 | 25 | 29) => sw + 1,
        // Z: 4KB, 64KB, 64KB_T, 4KB_X.
        (_, 4 | 8 | 16 | 20) => sw + 2,
        (_, sw) => sw,
    }
}

/// The T# BASE_ADDRESS (word0) bits that hold the pipe/bank XOR in swizzle mode `sw`: those
/// below the block size in the XOR modes (`_T` and `_X`), 3:0 for 4 KiB blocks and 7:0 for
/// larger ones. Other modes have none; their surfaces are block aligned.
pub fn xor_bits(sw: u8) -> u32 {
    match sw {
        20..=23 => 0x0f,
        16..=19 | 24..=31 => 0xff,
        _ => 0,
    }
}

/// The conversion table the translation reads (little-endian dwords, [`LUT_BYTES`] bytes), for
/// gfx11 and gfx12 alike.
pub fn lut() -> Vec<u8> {
    let mut words = vec![0u32; LUT_BYTES / 4];
    for &(old, new) in &FORMATS {
        words[usize::from(old)] = image_entry(u32::from(old));
        if usize::from(old) < BUFFER_ENTRIES {
            words[IMAGE_ENTRIES + MODE_ENTRIES + usize::from(old)] = u32::from(new) << 12;
        }
    }
    for layout in [HostDescriptors::Gfx11, HostDescriptors::Gfx12] {
        let first = layout.swizzle_modes() as usize / 4;
        for index in 0..MODE_ENTRIES {
            words[first + index] = layout.swizzle_entry(index);
        }
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The size of a guest swizzle mode's blocks, as gfx12 names its layouts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GuestBlock {
    B256,
    K4,
    K64,
    K256,
}

impl GuestBlock {
    /// gfx10 modes: 1-3 256 B; 4-7 and the 4 KiB XOR modes 20-23 4 KiB; 8-19 and 24-27 64 KiB;
    /// the variable-size modes 28-31, which gfx11 reads as 256 KiB.
    fn of(sw: u8) -> Self {
        match sw {
            0..=3 => Self::B256,
            4..=7 | 20..=23 => Self::K4,
            28..=31 => Self::K256,
            _ => Self::K64,
        }
    }
}

/// A view of one level of a mip tail that its address names (gfx11 hosts).
///
/// The levels of a tiled chain that are small enough share one block, the chain's tail, each at
/// a slot of its own: the tail's first level in the last slot, at byte `16 << slot` of the block
/// from slot 7 up and `slot << 8` below (addrlib `ComputeSurfaceInfoMacroTiled`, the same on
/// gfx10 and gfx11). A PS5 title binds such a level alone with a T# of one level whose address
/// is the block's plus the slot's offset, and the PS5 reads the level there. gfx11 ignores the
/// address bits below the block in the modes without an XOR (WP0 E-tail on the 8060S: every
/// such view read the first bytes of its block). A level of a chain it does read where the
/// chain's tail has it, so the view becomes that: the level its slot holds in a chain that lies
/// all in the tail, at the block's address, BASE_LEVEL and LAST_LEVEL that level, the view's
/// extent shifted up by it. An extent of 1 stays 1 (the 1x1 level of a 16x32 chain of 4-byte
/// elements shifted up is 32x32, wider than that tail) and the chain has two levels at least (a
/// surface of one level has no tail). E-tail read 142 of 142 levels so, of 4, 8 and 16-byte
/// elements in 4KB_D and 64KB_D, at the bytes the level has in the chain it belongs to.
///
/// 2D views in the guest's 4 KiB and 64 KiB Z, S and D modes have slots: their host mode is the
/// D mode of the same block, whose tail has the same slots. Views with an XOR in those address
/// bits, array layers and volumes are not covered.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TailSlot {
    /// The level the view is in the chain made up for it.
    pub level: u32,
    /// Bytes from the tail block to the view's address.
    pub offset: u32,
}

impl TailSlot {
    const TYPE_2D: u8 = 9;

    /// The address bits below the block (256-byte units) and the last slot of the tails of
    /// views with TYPE `ty` in guest mode `sw`, where their addresses name slots.
    fn of_mode(ty: u8, sw: u8) -> Option<(u32, u32)> {
        match (ty, sw) {
            (Self::TYPE_2D, 4..=6) => Some((0x0f, 7)),
            (Self::TYPE_2D, 8..=10) => Some((0xff, 11)),
            _ => None,
        }
    }

    /// The slot the guest T# `g` names: none in other modes, or at a block's first byte.
    pub fn of(g: &[u32; 8]) -> Option<Self> {
        Self::of_entry(swizzle_entry((g[3] >> 20) as usize), g[0])
    }

    fn of_entry(mode: u32, word0: u32) -> Option<Self> {
        let low = word0 & bfe(mode, XOR_SHIFT, 8);
        (mode & TAIL_SLOTS != 0 && low != 0).then(|| {
            let slot = if low < 8 { low } else { low.trailing_zeros() + 4 };
            Self {
                level: bfe(mode, TAIL_LAST_SHIFT, 4).wrapping_sub(slot) & 0xf,
                offset: low << 8,
            }
        })
    }

    /// Levels of the made-up chain.
    pub fn levels(self) -> u32 {
        self.level.max(1) + 1
    }

    /// The made-up chain's extent at level 0 for the view's `extent`, in texels.
    pub fn extent(self, extent: u32) -> u32 {
        if extent == 1 {
            1
        } else {
            extent << self.level
        }
    }

    /// Bytes of the slot: up to the next one.
    pub fn bytes(self) -> u32 {
        match self.offset >> 8 {
            0..=5 => 0x100,
            6 | 7 => 0x200,
            _ => 1 << self.offset.trailing_zeros(),
        }
    }

    /// The converted T# `host` as the level of the made-up chain: WIDTH and HEIGHT (14-bit
    /// fields holding the extent less one), MAX_MIP, BASE_LEVEL and LAST_LEVEL.
    fn apply(self, host: &mut [u32; 8]) {
        let up = |field: u32| {
            if field == 0 {
                0
            } else {
                (((field + 1) << self.level) - 1) & 0x3fff
            }
        };
        let width = up((host[1] >> 30) | ((host[2] & 0xfff) << 2));
        let height = up(bfe(host[2], 14, 14));
        host[1] = (host[1] & 0x3ff0_ffff) | (width << 30) | (self.level.max(1) << 16);
        host[2] = (width >> 2) | (height << 14);
        host[3] = (host[3] & 0xfff0_0fff) | (self.level << 12) | (self.level << 16);
    }
}

fn swizzle_entry(index: usize) -> u32 {
    let (ty, sw) = ((index >> 8) as u8, (index & 0x1f) as u8);
    let mut entry = u32::from(host_swizzle_mode(ty, sw)) << 20;
    if !samples_in_place(ty, sw) {
        entry |= SHADOW_REDIRECT | (xor_bits(sw) << XOR_SHIFT);
    }
    if let Some((low, last)) = TailSlot::of_mode(ty, sw) {
        entry |= TAIL_SLOTS | (low << XOR_SHIFT) | (last << TAIL_LAST_SHIFT);
    }
    if !samples_in_place(ty, sw) && PITCHED_TYPES.contains(&ty) {
        entry |= CLEAR_PITCH;
    }
    if direct_d_type(ty, sw) {
        entry |= DIRECT_D;
    }
    entry
}

fn image_entry(format: u32) -> u32 {
    let format = format as u16;
    gfx11_format(format).map_or(0, |f| {
        (u32::from(f) << 20) | if direct_d_format(format) { DIRECT_D } else { 0 }
    })
}

fn buffer_entry(format: u32) -> u32 {
    let format = format as u16;
    match gfx11_format(format) {
        Some(f) if format < BUFFER_ENTRIES as u16 => u32::from(f) << 12,
        _ => 0,
    }
}

fn bfe(value: u32, offset: u32, width: u32) -> u32 {
    (value >> offset) & ((1 << width) - 1)
}

/// A gfx10 V# as gfx11 reads it.
pub fn convert_vsharp(g: [u32; 4]) -> [u32; 4] {
    let format = buffer_entry(bfe(g[3], 12, 7));
    let swizzle = (g[1] >> 1) & 0x4000_0000;
    [
        g[0],
        (g[1] & 0x3fff_ffff) | swizzle,
        g[2],
        (g[3] & 0xf0e0_0fff) | format,
    ]
}

/// A gfx10 T# (`r128`: only words 0-3) as gfx11 reads it.
pub fn convert_tsharp(g: [u32; 8]) -> [u32; 8] {
    let format = image_entry(bfe(g[1], 20, 9));
    let mut mode = swizzle_entry((g[3] >> 20) as usize);
    if format & mode & DIRECT_D != 0 {
        mode &= !(SHADOW_REDIRECT | CLEAR_PITCH);
    }
    let min_lod = bfe(g[1], 8, 12);
    let max_mip = bfe(g[5], 4, 4);
    let pitch_mask = if mode & CLEAR_PITCH != 0 {
        0xffff_c000
    } else {
        u32::MAX
    };
    let mut host = [
        g[0] & !bfe(mode, XOR_SHIFT, 8),
        (g[1] & 0xc000_00ff) | (max_mip << 16) | (format & !DIRECT_D) | (mode & SHADOW_REDIRECT),
        g[2] & 0x0fff_cfff,
        (g[3] & 0xfe0f_ffff) | (mode & 0x01f0_0000),
        g[4] & pitch_mask,
        (g[5] & 0x04ff_ff0f) | (min_lod << 27),
        min_lod >> 5,
        0,
    ];
    if let Some(slot) = TailSlot::of_entry(mode, g[0]) {
        slot.apply(&mut host);
    }
    host
}

/// [`convert_tsharp`] for a host that renders the title's DCC natively
/// ([`crate::ShaderInterface::native_dcc`]). A T# with [`COMPRESSION_EN`] keeps
/// [`DCC_WORD6_FIELDS`] and word7 (META_DATA_ADDRESS_HI, metadata address bits 47:16): the host's
/// colour blocks and texture units use the title's own metadata at its guest address, which does
/// not move 1 TiB up with the surface (D54). The guest's pipe/bank XOR comes off that address as
/// it comes off the surface's, where Mesa ORs the surface's tile swizzle into it: below the
/// metadata's alignment (`ac_set_mutable_tex_desc_fields`, `dcc_tile_swizzle`). The PS5's DCC
/// metadata is 4 KiB aligned (gfx10 addrlib `GetMetaBlkSize` for a colour surface with 16 pipes,
/// a 256 B pipe interleave and two compressed fragments, GB_ADDR_CONFIG 0x44), so of the XOR the
/// surface's swizzle mode clears from word0, bits 3:0 come off META_DATA_ADDRESS_LO.
pub fn convert_tsharp_native_dcc(g: [u32; 8]) -> [u32; 8] {
    let mut host = convert_tsharp(g);
    if g[6] & COMPRESSION_EN != 0 {
        let xor = bfe(swizzle_entry((g[3] >> 20) as usize), XOR_SHIFT, DCC_XOR_BITS);
        host[6] |= g[6] & DCC_WORD6_FIELDS & !(xor << 24);
        host[7] = g[7];
    }
    host
}

/// A gfx10 S# as gfx11 reads it.
pub fn convert_ssharp(g: [u32; 4]) -> [u32; 4] {
    let border_color_ptr = (g[3] << 18) & 0x3ffc_0000;
    [
        g[0],
        g[1],
        g[2] & !(1 << 28),
        (g[3] & 0xc000_0000) | border_color_ptr,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn pick<T: Copy>(&mut self, items: &[T]) -> T {
            items[self.below(items.len() as u64) as usize]
        }
    }

    fn put(value: u64, lo: u32, width: u32) -> u32 {
        ((value & ((1 << width) - 1)) as u32) << lo
    }

    /// V# fields placed the way Mesa's `ac_build_buffer_descriptor` places them.
    fn build_v(gfx11: bool, s: &[u64; 11]) -> [u32; 4] {
        let [va, stride, swz, cache_swz, size, dsel, fmt10, istride, tid, oob, ty] = *s;
        let mut w1 = put(va >> 32, 0, 16) | put(stride, 16, 14);
        let fmt = if gfx11 {
            w1 |= put(swz, 30, 2);
            u64::from(gfx11_format(fmt10 as u16).unwrap())
        } else {
            w1 |= put(swz, 31, 1) | put(cache_swz, 30, 1);
            fmt10
        };
        let mut w3 = put(dsel, 0, 12)
            | put(fmt, 12, if gfx11 { 6 } else { 7 })
            | put(istride, 21, 2)
            | put(tid, 23, 1)
            | put(oob, 28, 2)
            | put(ty, 30, 2);
        if !gfx11 {
            w3 |= put(1, 24, 1);
        }
        [va as u32, w1, size as u32, w3]
    }

    struct Image {
        va: u64,
        xor: u64,
        fmt10: u16,
        width: u64,
        height: u64,
        dsel: u64,
        base_level: u64,
        last_level: u64,
        sw: u8,
        bc: u64,
        ty: u8,
        depth: u64,
        base_array: u64,
        array_pitch: u64,
        min_lod_warn: u64,
        perf_mod: u64,
        corner: u64,
        prt_default: u64,
        min_lod: u64,
        max_mip: u64,
        lod_cnt_en: u64,
        bank_id: u64,
        comp: u64,
        wce: u64,
        meta: u64,
        it256: u64,
    }

    /// T# fields placed the way Mesa's `ac_build_gfx10_texture_descriptor` places them; the
    /// gfx11 form addresses the XOR-free host copy of non-linear surfaces.
    fn build_t(gfx11: bool, s: &Image) -> [u32; 8] {
        let host_copy = gfx11 && !samples_in_place_for_format(s.ty, s.sw, s.fmt10);
        let shadow = if host_copy { 1 << 40 } else { 0 };
        let xor = if host_copy { 0 } else { s.xor };
        let va = s.va + shadow;
        let (sw, fmt) = if gfx11 {
            (
                u64::from(host_swizzle_mode(s.ty, s.sw)),
                u64::from(gfx11_format(s.fmt10).unwrap()),
            )
        } else {
            (u64::from(s.sw), u64::from(s.fmt10))
        };
        let mut w = [0u32; 8];
        w[0] = ((va >> 8) as u32) | xor as u32;
        w[1] =
            put(va >> 40, 0, 8) | put(fmt, 20, if gfx11 { 8 } else { 9 }) | put(s.width - 1, 30, 2);
        w[2] = put((s.width - 1) >> 2, 0, 12) | put(s.height - 1, 14, 14);
        if !gfx11 {
            w[2] |= put(1, 31, 1);
        }
        w[3] = put(s.dsel, 0, 12)
            | put(s.base_level, 12, 4)
            | put(s.last_level, 16, 4)
            | put(sw, 20, 5)
            | put(s.bc, 25, 3)
            | put(u64::from(s.ty), 28, 4);
        let flat = host_copy && matches!(s.ty, 8 | 9 | 14);
        w[4] = put(if flat { 0 } else { s.depth }, 0, 13) | put(s.base_array, 16, 13);
        w[5] = put(s.array_pitch, 0, 4)
            | put(s.min_lod_warn, 8, 12)
            | put(s.perf_mod, 20, 3)
            | put(s.corner, 23, 1)
            | put(s.prt_default, 26, 1);
        if gfx11 {
            w[1] |= put(s.max_mip, 16, 4);
            w[5] |= put(s.min_lod, 27, 5);
            w[6] = put(s.min_lod >> 5, 0, 7);
        } else {
            w[1] |= put(s.min_lod, 8, 12);
            w[5] |= put(s.max_mip, 4, 4) | put(s.lod_cnt_en, 25, 1);
            w[6] = put(s.bank_id, 0, 8)
                | put(s.comp, 21, 1)
                | put(s.wce, 20, 1)
                | put(s.meta >> 8, 24, 8)
                | put(s.it256, 10, 1);
            w[7] = if s.comp != 0 {
                (s.meta >> 16) as u32
            } else {
                0
            };
        }
        w
    }

    /// T# fields placed the way Mesa's `ac_build_gfx12_texture_descriptor` and the gfx12 parts
    /// of `ac_set_mutable_tex_desc_fields` place them, for the host copy of every non-linear
    /// surface (gfx12 samples none in place).
    fn build_t12(s: &Image) -> [u32; 8] {
        let host_copy = s.sw != 0;
        let va = s.va + if host_copy { 1 << 40 } else { 0 };
        let xor = if host_copy { 0 } else { s.xor };
        let sw = u64::from(HostDescriptors::Gfx12.host_swizzle_mode(s.ty, s.sw));
        let fmt = u64::from(gfx11_format(s.fmt10).unwrap());
        let flat = host_copy && PITCHED_TYPES.contains(&s.ty);
        [
            ((va >> 8) as u32) | xor as u32,
            put(va >> 40, 0, 8)
                | put(s.max_mip, 12, 5)
                | put(fmt, 17, 8)
                | put(s.base_level, 25, 5)
                | put(s.width - 1, 30, 2),
            put((s.width - 1) >> 2, 0, 14) | put(s.height - 1, 14, 16),
            put(s.dsel, 0, 12)
                | put(s.last_level, 15, 5)
                | put(sw, 20, 5)
                | put(s.bc, 25, 3)
                | put(u64::from(s.ty), 28, 4),
            put(if flat { 0 } else { s.depth }, 0, 14) | put(s.base_array, 16, 14),
            put(u64::from(s.array_pitch != 0), 4, 1)
                | put(s.min_lod_warn, 5, 13)
                | put(s.perf_mod, 20, 3)
                | put(s.corner, 23, 1)
                | put(s.min_lod, 26, 6),
            put(s.min_lod >> 6, 0, 7),
            0,
        ]
    }

    /// S# fields placed the way the gfx12 branch of Mesa's `ac_build_sampler_descriptor`
    /// places them, from the fields of a gfx10 S# ([`build_s`]): word1 holds MIN_LOD, MAX_LOD,
    /// PERF_MIP and PERF_Z there.
    fn build_s12(s: &[u64; 10]) -> [u32; 4] {
        let [w0, w1, lod_bias, lod_bias_sec, filter, aniso, _blend_prt, _preclamp, bc_ptr, bc_type] =
            *s;
        let (min_lod, max_lod) = (w1 & 0xfff, (w1 >> 12) & 0xfff);
        let (perf_mip, perf_z) = ((w1 >> 24) & 0xf, (w1 >> 28) & 0xf);
        [
            w0 as u32,
            put(min_lod, 0, 13) | put(max_lod, 13, 13) | put(perf_z, 28, 4),
            put(lod_bias, 0, 14)
                | put(lod_bias_sec, 14, 6)
                | put(filter, 20, 8)
                | put(aniso, 29, 1)
                | put(perf_mip, 30, 2),
            put(perf_mip >> 2, 0, 2) | put(bc_ptr, 18, 12) | put(bc_type, 30, 2),
        ]
    }

    /// S# fields placed the way Mesa's `ac_build_sampler_descriptor` places them.
    fn build_s(gfx11: bool, s: &[u64; 10]) -> [u32; 4] {
        let [w0, w1, lod_bias, lod_bias_sec, filter, aniso, blend_prt, preclamp, bc_ptr, bc_type] =
            *s;
        let mut w2 = put(lod_bias, 0, 14)
            | put(lod_bias_sec, 14, 6)
            | put(filter, 20, 8)
            | put(aniso, 29, 1)
            | put(blend_prt, 30, 1);
        let w3 = if gfx11 {
            put(bc_ptr, 18, 12) | put(bc_type, 30, 2)
        } else {
            w2 |= put(preclamp, 28, 1);
            put(bc_ptr, 0, 12) | put(bc_type, 30, 2)
        };
        [w0 as u32, w1 as u32, w2, w3]
    }

    const GUEST_ARENA: u64 = 0xfc_0000_0000;

    #[test]
    fn the_table_has_its_documented_layout() {
        let lut = lut();
        assert_eq!(lut.len(), LUT_BYTES);
        let word =
            |offset: u32| u32::from_le_bytes(lut[offset as usize..][..4].try_into().unwrap());
        assert_eq!(word(LUT_IMAGE_FORMATS + 4 * 36), 30 << 20);
        assert_eq!(word(LUT_BUFFER_FORMATS + 4 * 77), 63 << 12);
        // TYPE 2D (9), SW_MODE 64KB_S (9): the host copy is 64KB_D, redirected, pitch cleared;
        // its address bits below the block name one of the tail's slots, the last of them 11.
        assert_eq!(word(LUT_SWIZZLE_MODES + 4 * ((9 << 8) | 9)), (10 << 20) | (11 << 16) | (0xff << 8) | 8 | 3);
        // 4KB_S (5): 4KB_D, eight slots. A 2D array (13) has none.
        assert_eq!(word(LUT_SWIZZLE_MODES + 4 * ((9 << 8) | 5)), (6 << 20) | (7 << 16) | (0x0f << 8) | 8 | 3);
        assert_eq!(word(LUT_SWIZZLE_MODES + 4 * ((13 << 8) | 5)), (6 << 20) | 1);
        // XOR modes also clear the XOR: 2D 64KB_S_X (25) and 4KB_D_X (22), 3D 64KB_S_X.
        let mode = |ty: u32, sw: u32| word(LUT_SWIZZLE_MODES + 4 * ((ty << 8) | sw));
        assert_eq!(mode(9, 25), (26 << 20) | (0xff << 8) | 3);
        assert_eq!(mode(9, 22), (22 << 20) | (0x0f << 8) | 3);
        assert_eq!(mode(10, 25), (25 << 20) | (0xff << 8) | 1);
        // A same-number 3D S mode still redirects: guest/host addrlib equations differ.
        assert_eq!(mode(10, 5), (5 << 20) | 1);
        assert_eq!(mode(10, 9), (9 << 20) | 1);
        assert!(!samples_in_place(10, 5));
        assert!(!samples_in_place(10, 9));
        assert!(samples_in_place(10, 0));
    }

    #[test]
    fn host_copies_drop_the_guest_xor_with_ps5_only_bits() {
        // The PS5 applies XOR bits 0xcf to 64 KiB blocks where gfx11 (GB_ADDR_CONFIG 0x343)
        // applies 0xe7, and 0x0f to 4 KiB blocks against 0x07: bit 3 exists only on the PS5.
        // A 2D 8_8_8_8_UNORM T# at `base` with `xor` in BASE_ADDRESS.
        let tsharp = |base: u64, sw: u32, xor: u32| {
            let mut t = [0u32; 8];
            t[0] = (base >> 8) as u32 | xor;
            t[1] = (base >> 40) as u32 | (56 << 20);
            t[3] = (sw << 20) | (9 << 28);
            t
        };
        let base_of = |t: [u32; 8]| (u64::from(t[0]) | (u64::from(t[1] & 0xff) << 32)) << 8;
        let host = 1 << 40;
        for (base, sw, xor) in [
            (0x12_3456_0000, 25, 0xcf), // 64KB_S_X, every PS5 bit
            (0x12_3456_0000, 24, 0x08), // 64KB_Z_X, only the PS5's bit
            (0x12_3456_0000, 17, 0x45), // 64KB_S_T, valid on both
            (0x12_3456_7000, 21, 0x0f), // 4KB_S_X: address bits 15:12 stay
        ] {
            let converted = convert_tsharp(tsharp(base, sw, xor));
            assert_eq!(base_of(converted), base + host, "mode {sw}, XOR {xor:#x}");
        }
        // Without an XOR mode the low bits are address bits: kept, and linear stays put.
        let linear = tsharp(0x12_3456_7800, 0, 0);
        assert_eq!(base_of(convert_tsharp(linear)), 0x12_3456_7800);
        let plain = tsharp(0x12_3456_7000, 5, 0);
        assert_eq!(base_of(convert_tsharp(plain)), 0x12_3456_7000 + host);
    }

    /// A 2D 8_8_8_8_UNORM 64KB_R_X (27) T# with tile swizzle 0xa5 in BASE_ADDRESS and DCC: its
    /// metadata at 0x12_3456_7000 with the swizzle's bits below the metadata's 4 KiB alignment
    /// ORed in (0x500), as Mesa's `dcc_tile_swizzle` does, and every kept field set.
    fn compressed_tsharp() -> [u32; 8] {
        let mut t = [0u32; 8];
        let (base, meta) = (0x12_3450_0000u64, 0x12_3456_7000u64 | (0x05 << 8));
        t[0] = (base >> 8) as u32 | 0xa5;
        t[1] = (base >> 40) as u32 | (56 << 20);
        t[3] = (27 << 20) | (9 << 28);
        // COUNTER_BANK_ID and LLC_NOALLOC (9:0) and bits 14:11, which gfx11 reads otherwise, and
        // the guest's ALPHA_IS_ON_MSB.
        t[6] = DCC_WORD6_FIELDS & !(0xff << 24) | ((meta >> 8) as u32 & 0xff) << 24 | 0x7bff | ALPHA_IS_ON_MSB;
        t[7] = (meta >> 16) as u32;
        t
    }

    #[test]
    fn native_dcc_keeps_the_metadata_of_a_compressed_tsharp_at_its_guest_address() {
        let guest = compressed_tsharp();
        let plain = convert_tsharp(guest);
        let host = convert_tsharp_native_dcc(guest);
        assert_eq!(host[..6], plain[..6], "words 0-5 convert as they do without DCC");
        // META_DATA_ADDRESS_LO 0x75 loses the swizzle's low nibble: 0x70.
        let kept = DCC_WORD6_FIELDS & !(0xff << 24) | 0x70 << 24;
        assert_eq!(host[6], plain[6] | kept, "word6: {:08x}", host[6]);
        assert_eq!(host[6] & ALPHA_IS_ON_MSB, 0, "ALPHA_IS_ON_MSB is 0 for the host's gfx11 DCC");
        assert_eq!(host[7], 0x0012_3456, "word7: META_DATA_ADDRESS_HI as the guest's");
        let meta = (u64::from(host[7]) << 16) | (u64::from(host[6] >> 24) << 8);
        assert_eq!(meta, 0x12_3456_7000, "the metadata stays at its guest address");
        assert_eq!(HostDescriptors::Gfx11.tsharp_with(guest, true), host);
        // Without the flag, the metadata goes as before.
        assert_eq!(HostDescriptors::Gfx11.tsharp_with(guest, false), plain);
        assert_eq!(plain[6] & !0x7f, 0);
        assert_eq!(plain[7], 0);
        // Not compressed: nothing is kept.
        let mut uncompressed = guest;
        uncompressed[6] &= !COMPRESSION_EN;
        assert_eq!(convert_tsharp_native_dcc(uncompressed), convert_tsharp(uncompressed));
        // gfx12 reads no metadata from a T#.
        assert_eq!(HostDescriptors::Gfx12.tsharp_with(guest, true), HostDescriptors::Gfx12.tsharp(guest));
    }

    #[test]
    fn native_dcc_takes_only_an_xor_off_the_metadata_address() {
        // The swizzle's high nibble is above the metadata's alignment: the address's own bits
        // 15:12 stay whatever the swizzle; a mode without an XOR clears nothing.
        let mut guest = compressed_tsharp();
        let lo = |t: [u32; 8]| t[6] >> 24;
        guest[6] = (guest[6] & 0x00ff_ffff) | 0x95 << 24;
        assert_eq!(lo(convert_tsharp_native_dcc(guest)), 0x90);
        let mut plain_mode = guest;
        plain_mode[0] &= !0xff;
        plain_mode[3] = (plain_mode[3] & !(0x1f << 20)) | (11 << 20); // 64KB_R
        assert_eq!(lo(convert_tsharp_native_dcc(plain_mode)), 0x95);
        // A 4 KiB XOR mode (4KB_R_X, 23) clears the same nibble.
        let mut small = guest;
        small[3] = (small[3] & !(0x1f << 20)) | (23 << 20);
        assert_eq!(lo(convert_tsharp_native_dcc(small)), 0x90);
    }

    #[test]
    fn buffer_formats_agree_with_the_instruction_format_remap() {
        for format in 0..128u8 {
            let table = gfx11_format(u16::from(format)).filter(|&f| f < 64);
            let remap = crate::ir::memops::remap_buffer_format(format, crate::TargetIsa::Gfx11);
            assert_eq!(table, remap.filter(|_| format <= 77), "format {format}");
        }
    }

    impl Rng {
        fn buffer(&mut self) -> [u64; 11] {
            let buffer_formats: Vec<u16> =
                FORMATS.iter().map(|f| f.0).filter(|&f| f < 128).collect();
            [
                self.below(GUEST_ARENA),
                self.below(1 << 14),
                self.below(2),
                self.below(2),
                self.below(1 << 32),
                self.below(1 << 12),
                u64::from(self.pick(&buffer_formats)),
                self.below(4),
                self.below(2),
                self.below(4),
                self.pick(&[0, 0, 0, 2, 3]),
            ]
        }

        /// Surfaces are aligned to their block; the XOR modes put a pipe/bank XOR below it.
        fn image(&mut self) -> Image {
            let image_formats: Vec<u16> = FORMATS.iter().map(|f| f.0).collect();
            let sw = self.pick(&[0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 17, 18, 21, 22, 24, 25, 26, 27]);
            let (block, xor_mask) = match sw {
                0..=3 => (256, 0),
                4..=7 => (4096, 0),
                21 | 22 => (4096, 0x0f),
                8..=11 => (65536, 0),
                _ => (65536, 0xff),
            };
            Image {
                va: self.below(GUEST_ARENA) & !(block - 1),
                xor: self.below(256) & xor_mask,
                fmt10: self.pick(&image_formats),
                width: self.below(16384) + 1,
                height: self.below(16384) + 1,
                dsel: self.below(1 << 12),
                base_level: self.below(16),
                last_level: self.below(16),
                sw,
                bc: self.below(6),
                ty: self.pick(&[8, 9, 10, 11, 12, 13, 14, 15]),
                depth: self.below(1 << 13),
                base_array: self.below(1 << 13),
                array_pitch: self.pick(&[0, 0, 1, 1, 2, 15]),
                min_lod_warn: self.below(1 << 12),
                perf_mod: self.below(8),
                corner: self.below(2),
                prt_default: self.below(2),
                min_lod: self.below(1 << 12),
                max_mip: self.below(16),
                lod_cnt_en: self.below(2),
                bank_id: self.below(256),
                comp: self.below(2),
                wce: self.below(2),
                meta: self.below(GUEST_ARENA) & !0xff,
                it256: self.below(2),
            }
        }

        fn sampler(&mut self) -> [u64; 10] {
            [
                self.below(1 << 32),
                self.below(1 << 32),
                self.below(1 << 14),
                self.below(64),
                self.below(256),
                self.below(2),
                self.below(2),
                self.below(2),
                self.below(4096),
                self.below(4),
            ]
        }
    }

    #[test]
    fn conversions_match_descriptors_built_for_gfx11() {
        let mut rng = Rng(1013);
        for _ in 0..20_000 {
            let v = rng.buffer();
            assert_eq!(
                convert_vsharp(build_v(false, &v)),
                build_v(true, &v),
                "{v:x?}"
            );
            let image = rng.image();
            assert_eq!(
                convert_tsharp(build_t(false, &image)),
                build_t(true, &image)
            );
            let s = rng.sampler();
            assert_eq!(
                convert_ssharp(build_s(false, &s)),
                build_s(true, &s),
                "{s:x?}"
            );
        }
    }

    #[test]
    fn conversions_match_descriptors_built_for_gfx12() {
        let gfx12 = HostDescriptors::Gfx12;
        let mut rng = Rng(1200);
        for _ in 0..20_000 {
            // gfx12 keeps gfx11's V# layout and format numbers.
            let v = rng.buffer();
            assert_eq!(gfx12.vsharp(build_v(false, &v)), build_v(true, &v), "{v:x?}");
            let image = rng.image();
            let guest = build_t(false, &image);
            assert_eq!(gfx12.tsharp(guest), build_t12(&image), "{guest:08x?}");
            // An r128 T# is its first four dwords: the fields of words 4 to 7 read as zero.
            let mut r128 = guest;
            r128[4..].fill(0);
            let short = Image {
                depth: 0,
                base_array: 0,
                array_pitch: 0,
                max_mip: 0,
                min_lod_warn: 0,
                perf_mod: 0,
                corner: 0,
                ..image
            };
            assert_eq!(gfx12.tsharp(r128), build_t12(&short));
            let s = rng.sampler();
            assert_eq!(gfx12.ssharp(build_s(false, &s)), build_s12(&s), "{s:x?}");
        }
    }

    #[test]
    fn gfx12_host_copies_keep_the_guest_block_size() {
        let gfx12 = HostDescriptors::Gfx12;
        // 2D: 256B_S, 4KB_D_X, 64KB_R_X and VAR_Z_X take 256B_2D, 4KB_2D, 64KB_2D, 256KB_2D.
        for (sw, host) in [(0, 0), (1, 1), (22, 2), (27, 3), (28, 4)] {
            assert_eq!(gfx12.host_swizzle_mode(9, sw), host, "2D mode {sw}");
        }
        // 3D: thick guest modes (Z, S) take the 3D layouts, where 256 B blocks do not exist;
        // thin ones (D, R) the 2D layouts.
        for (sw, host) in [(1, 5), (2, 2), (5, 5), (8, 6), (25, 6), (26, 3), (29, 7), (31, 4)] {
            assert_eq!(gfx12.host_swizzle_mode(10, sw), host, "3D mode {sw}");
        }
        let lut = lut();
        let word =
            |offset: u32| u32::from_le_bytes(lut[offset as usize..][..4].try_into().unwrap());
        let mode = |ty: u32, sw: u32| word(LUT_GFX12_SWIZZLE_MODES + 4 * ((ty << 8) | sw));
        // 2D 64KB_S_X: 64KB_2D, redirected, its XOR and pitch cleared; linear stays put.
        assert_eq!(mode(9, 25), (3 << 20) | (0xff << 8) | 3);
        assert_eq!(mode(9, 0), 0);
        // gfx12 samples no tiled surface in place, not even the gfx11 plain-D ones.
        assert_eq!(mode(9, 10), (3 << 20) | 3);
        assert!(!gfx12.samples_in_place(9, 10, 65));
        assert!(HostDescriptors::Gfx11.samples_in_place(9, 10, 65));
        // The gfx11 entries are where they were.
        assert_eq!(word(LUT_SWIZZLE_MODES + 4 * ((9 << 8) | 9)), (10 << 20) | (11 << 16) | (0xff << 8) | 8 | 3);
    }

    /// A guest T# of one level of `width` x `height` texels at `address`: 2D, FORMAT 71.
    fn level_tsharp(address: u64, sw: u32, width: u32, height: u32) -> [u32; 8] {
        let (w, h) = (width - 1, height - 1);
        [
            (address >> 8) as u32,
            ((address >> 40) as u32) | (71 << 20) | ((w & 3) << 30),
            (w >> 2) | (h << 14),
            0xfac | (sw << 20) | (9 << 28),
            0, 0, 0, 0,
        ]
    }

    /// What a host T# selects: (address, WIDTH, HEIGHT, MAX_MIP, BASE_LEVEL, LAST_LEVEL, SW_MODE).
    fn selection(host: [u32; 8]) -> (u64, u32, u32, u32, u32, u32, u32) {
        (
            (u64::from(host[0]) | (u64::from(host[1] & 0xff) << 32)) << 8,
            ((host[1] >> 30) | (bfe(host[2], 0, 12) << 2)) + 1,
            bfe(host[2], 14, 14) + 1,
            bfe(host[1], 16, 4),
            bfe(host[3], 12, 4),
            bfe(host[3], 16, 4),
            bfe(host[3], 20, 5),
        )
    }

    /// The levels Ghost of Yotei binds alone from the tails of its 4KB_S chains: 16x16 to 2x2
    /// of 8-byte elements at slots 7 to 4 (a 256x256 chain), and 8x8 at slot 7 of a chain of
    /// 16-byte elements. Each is the slot's level of a chain in the tail of the host copy.
    #[test]
    fn a_view_at_a_tail_slot_is_a_level_of_a_chain_in_the_tail() {
        const BLOCK: u64 = 0x50_32c6_e000;
        const COPY: u64 = BLOCK + (1 << 40);
        for (offset, extent, level, levels) in [(0x800, 16, 0, 2), (0x600, 8, 1, 2), (0x500, 4, 2, 3), (0x400, 2, 3, 4)] {
            let guest = level_tsharp(BLOCK + offset, 5, extent, extent);
            let slot = TailSlot::of(&guest).expect("a slot");
            assert_eq!((slot.level, u64::from(slot.offset), slot.levels()), (level, offset, levels));
            assert_eq!(selection(convert_tsharp(guest)), (COPY, 16, 16, levels - 1, level, level, 6), "{extent}x{extent} at +{offset:#x}");
        }
        assert_eq!(selection(convert_tsharp(level_tsharp(BLOCK + 0x800, 5, 8, 8))), (COPY, 8, 8, 1, 0, 0, 6));
        // An extent of 1 stays 1: the 1x2 and 1x1 levels of a 16x32 chain.
        assert_eq!(selection(convert_tsharp(level_tsharp(BLOCK + 0x300, 5, 1, 2))), (COPY, 1, 32, 4, 4, 4, 6));
        assert_eq!(selection(convert_tsharp(level_tsharp(BLOCK + 0x200, 5, 1, 1))), (COPY, 1, 1, 5, 5, 5, 6));
        // A 64 KiB tail has twelve slots: its first level is at 0x8000, the level at 0x600 the sixth.
        assert_eq!(selection(convert_tsharp(level_tsharp(0x50_3200_8000, 9, 64, 64))), (0x150_3200_0000, 64, 64, 1, 0, 0, 10));
        assert_eq!(selection(convert_tsharp(level_tsharp(0x50_3200_0600, 9, 2, 2))), (0x150_3200_0000, 64, 64, 5, 5, 5, 10));
        // A slot's bytes end where the next slot starts.
        let bytes = |offset: u32| TailSlot::of(&level_tsharp(BLOCK + u64::from(offset), 5, 2, 2)).unwrap().bytes();
        assert_eq!([bytes(0x100), bytes(0x500), bytes(0x600), bytes(0x800)], [0x100, 0x100, 0x200, 0x800]);
        // A block-aligned view names no slot, nor does an XOR mode's or an array's.
        assert_eq!(TailSlot::of(&level_tsharp(BLOCK, 5, 16, 16)), None);
        assert_eq!(TailSlot::of(&level_tsharp(BLOCK + 0x800, 21, 16, 16)), None);
        let mut array = level_tsharp(BLOCK + 0x800, 5, 16, 16);
        array[3] = (array[3] & 0x0fff_ffff) | (13 << 28);
        assert_eq!(TailSlot::of(&array), None);
        assert_eq!(selection(convert_tsharp(level_tsharp(BLOCK, 5, 16, 16))), (COPY, 16, 16, 0, 0, 0, 6));
    }
}

#[cfg(test)]
mod direct_descriptor_tests {
    use super::*;
    #[test]
    fn direct_d_requires_large_elements_and_linear_keeps_pitch_and_feedback_fields() {
        for ty in [9, 11, 13] {
            for format in [56, 62, 65, 71, 72, 75, 77] {
                let expected = matches!(format,62..=71|75..=77);
                let mut descriptor = [0u32; 8];
                descriptor[0] = 0x10000000;
                descriptor[1] = u32::from(format) << 20;
                descriptor[3] = (ty << 28) | (10 << 20) | 0xfac;
                descriptor[5] = (1 << 26) | (0x123 << 8);
                let converted = convert_tsharp(descriptor);
                assert_eq!(converted[1] & 1 == 0, expected, "type{ty} format{format}");
                assert_eq!(samples_in_place_for_format(ty as u8, 10, format), expected);
                assert_eq!(converted[5] & 0x04ffff00, descriptor[5] & 0x04ffff00);
                assert_eq!(converted[1] & DIRECT_D, 0, "LUT property leaked into T#");
            }
        }
        let mut descriptor = [0u32; 8];
        descriptor[1] = 20 << 20;
        descriptor[3] = 9 << 28;
        descriptor[4] = (1 << 13) | 1023;
        descriptor[5] = (1 << 26) | (0x321 << 8);
        let converted = convert_tsharp(descriptor);
        assert_eq!(converted[4], descriptor[4]);
        assert_eq!(converted[5] & 0x04ffff00, descriptor[5] & 0x04ffff00);
    }
}
