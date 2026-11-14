//! The table through which a translated fill program learns that the buffer it fills is the
//! compression metadata of a render target (PLAN §13.3, phase one).
//!
//! The host renders with DCC and HTILE off, so a title's fast clear, which only writes clear
//! codes into the metadata, would leave the pixels as they were. The runtime enters every
//! render target with metadata here when its registers are recorded: the metadata's guest
//! address, the pixels' address and size, and the sixteen bytes every clear code stands for.
//! The prologue of a fill program the runtime identified ([`crate::ir::BufferFill`]) looks the
//! address of the buffer it fills up, a wave at a time; on a hit each of its threads fills
//! its share of the pixels first.
//! A uniform fill does not depend on how the surface is laid out, so no layout is in the table.
//!
//! Two entries share a bucket and the program compares both, so that two targets whose
//! metadata hash alike both clear. The runtime is the only writer.

/// Buckets of the table.
pub const BUCKET_BITS: u32 = 10;
pub const BUCKETS: u32 = 1 << BUCKET_BITS;
/// Entries of a bucket.
pub const WAYS: u32 = 2;
/// Bytes of an entry: the header and the patterns.
pub const ENTRY_BYTES: u32 = PATTERNS_OFFSET + PATTERNS * PATTERN_BYTES;
pub const BUCKET_BYTES: u32 = WAYS * ENTRY_BYTES;
pub const TABLE_BYTES: u32 = BUCKETS * BUCKET_BYTES;

/// The metadata's guest address (64 bits), which the filled V#'s base address is compared
/// with; 0 in an empty entry.
pub const KEY_OFFSET: u32 = 0;
/// The address the pixels are filled at (64 bits).
pub const DATA_OFFSET: u32 = 8;
/// Bytes of pixels, a multiple of [`STEP_BYTES`].
pub const DATA_BYTES_OFFSET: u32 = 16;
/// Bytes of pixels the thread that fills one metadata record fills, a multiple of
/// [`STEP_BYTES`]: thread `i` fills `[i * span, (i + 1) * span)`, cut at the pixels' end.
pub const SPAN_OFFSET: u32 = 20;
/// Bits of the filled value's first dword that are zero in every clear code of the entry.
pub const LOW_MASK_OFFSET: u32 = 24;
/// One bit per pattern: the clear codes whose pixels the entry knows.
pub const VALID_OFFSET: u32 = 28;
/// The patterns: sixteen bytes of pixels per clear code, indexed by [`pattern_index`].
pub const PATTERNS_OFFSET: u32 = 32;
pub const PATTERNS: u32 = 8;
pub const PATTERN_BYTES: u32 = 16;

/// Bytes a thread fills per loop iteration (four pattern stores).
pub const STEP_BYTES: u32 = 64;
/// Metadata lies on pages of at least this size; the hash leaves the bits below out.
pub const KEY_SHIFT: u32 = 12;
/// The bits of a V#'s second dword that belong to its base address.
pub const KEY_HIGH_MASK: u32 = 0xffff;
/// Which bits of the filled value's first dword pick the pattern.
pub const PATTERN_SHIFT: u32 = 5;

/// The byte offset of the bucket of the metadata at guest address `key`, as the program
/// computes it from the V#.
pub fn bucket_offset(key: u64) -> u32 {
    let folded = (key >> KEY_SHIFT) as u32;
    (folded.wrapping_mul(crate::image_reports::SPREAD) >> (32 - BUCKET_BITS)) * BUCKET_BYTES
}

/// The pattern a fill of `value` (the first dword of the record) selects.
pub fn pattern_index(value: u32) -> u32 {
    (value >> PATTERN_SHIFT) & (PATTERNS - 1)
}
