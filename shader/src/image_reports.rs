//! The table through which translated programs tell the runtime which images they found at run
//! time ([`crate::ir::DescriptorSource::Dynamic`]): the T# of a light picked by a loop, of a
//! material picked by a lane's index. No work names such an image, so the runtime cannot bring
//! its host copy up to date ahead of the program; it does so for the next frame, from what the
//! program reported.
//!
//! The table has four parts. The runtime writes the images it already knows into the first, a
//! [`hash`] per image, two to a bucket, and a program looks its T# up there with one scalar
//! load: a known image costs it nothing more. An unknown one it stores into the second part, a
//! T# and a check word per slot; the slot is picked by the T#'s [`hash`], so storing an image
//! again changes nothing, and views of one memory in other formats or layouts take slots of
//! their own: picked by the base address alone, one view's pending report kept the others from
//! ever being reported, and every wave that used them paid the slow path each frame (Ghost of
//! Yotei writes one address as R32F and RGBA16F, another as R8 sRGB and two R8 views; B107).
//! A separate third part records stores and atomics after they
//! execute. Those reports bypass the known-image cache: knowing an image's identity does not
//! mean knowing which layout its latest producer wrote. An operation with no active lanes
//! produces no write report.
//!
//! A fourth part holds the known images' T#s as the host reads them, for programs translated
//! to look them up ([`crate::ShaderInterface::converted_images`], D130): two entries to a
//! bucket, as in the first part, an entry a cache line with the host T# in dwords 0 to 7 and
//! the guest T# it was converted from in dwords 8 to 15. A program loads the first entry of its
//! T#'s bucket whole, and where the guest half is its T# the host half is the conversion: it
//! neither computes it nor looks the image up in the first part. Else it tries the second
//! entry, and only then converts the T# itself and reports it. The conversion depends on
//! nothing but the T#, so an entry is right for as long as it is there; what the runtime
//! decides by writing and clearing entries is, as in the first part, which images are
//! reported. An entry without an image has [`CONVERTED_EMPTY`] where a guest T# starts and
//! zeros elsewhere: the runtime sets those two dwords last and clears them first, so a
//! program that loads an entry while it changes finds no image in it.
//!
//! Only the runtime can make an image known. A program's waves do not see each other's stores
//! through scalar loads: on gfx11.5, of 200,000 waves that each stored a mark where they found
//! none, every one found none; with GLC on the load 41 to 84 did, at the price of a load that
//! goes past the scalar cache every time.

/// Buckets of the known part: two hashes each. A third image in a bucket finds no room and is
/// reported every frame, so the buckets are many: of n known images about n³/(2·buckets²) find
/// none, 0.1 of 1,000 and 15 of 5,000 here (with 8,192 buckets 3 of TBDR's 850 did, and 930 of
/// 5,000 would). A lookup costs the same whatever the number.
pub const KNOWN_BUCKETS: u32 = 1 << 16;
/// Bytes of a bucket.
pub const KNOWN_BUCKET_BYTES: u32 = 8;
pub const KNOWN_BYTES: u32 = KNOWN_BUCKETS * KNOWN_BUCKET_BYTES;
/// Slots of the report part.
pub const REPORT_SLOTS: u32 = 1 << 12;
/// Bytes of a report slot: the T#'s eight dwords, the check word, and padding to a cache line.
pub const REPORT_BYTES: u32 = 64;
/// Where the check word lies in a report slot.
pub const REPORT_CHECK_OFFSET: u32 = 32;
/// Where the report part starts in the table.
pub const REPORTS_OFFSET: u32 = KNOWN_BYTES;
/// A separate set of slots records executed image stores and atomics. Read discovery must
/// never occupy their slots or suppress them through the known-image table.
pub const WRITE_REPORTS_OFFSET: u32 = REPORTS_OFFSET + REPORT_SLOTS * REPORT_BYTES;
/// Writers set this after publishing a slot. The CPU clears it before draining the write
/// region, so a concurrent publication either joins that drain or requests another one.
pub const WRITE_PENDING_OFFSET: u32 = WRITE_REPORTS_OFFSET + REPORT_SLOTS * REPORT_BYTES;
/// Read-discovery waves set this after publishing a read-report slot so `ImageReports::take`
/// skips scanning all 4096 uncached report slots in O(1) steady state.
pub const READ_PENDING_OFFSET: u32 = WRITE_PENDING_OFFSET + 16;
/// Separate known-writer bucket table (same geometry as [`KNOWN_BUCKETS`]) so steady-state
/// GPU image stores/atomics hit the scalar cache and skip uncached write-report atomics.
pub const WRITE_KNOWN_OFFSET: u32 = WRITE_PENDING_OFFSET + 64;
/// Bytes of an entry of the converted part: a cache line, which a program loads at once.
pub const CONVERTED_ENTRY_BYTES: u32 = 64;
/// Bytes of a bucket of the converted part: two entries.
pub const CONVERTED_BUCKET_BYTES: u32 = 2 * CONVERTED_ENTRY_BYTES;
/// Where the converted part starts in the table, on a cache line.
pub const CONVERTED_OFFSET: u32 = (WRITE_KNOWN_OFFSET + KNOWN_BYTES).next_multiple_of(CONVERTED_ENTRY_BYTES);
pub const CONVERTED_BYTES: u32 = KNOWN_BUCKETS * CONVERTED_BUCKET_BYTES;
/// Where an entry of the converted part holds the guest T#, after the host's.
pub const CONVERTED_GUEST_OFFSET: u32 = 32;
/// Dwords 0 and 1 of the guest half of an entry that holds no image: a base address of all
/// ones and FORMAT 0x1ff, which no T# a title samples has.
pub const CONVERTED_EMPTY: [u32; 2] = [u32::MAX; 2];
pub const TABLE_BYTES: u32 = CONVERTED_OFFSET + CONVERTED_BYTES;
/// A report slot's check word is the T#'s [`fold`] with this: a slot nothing was stored in, or
/// one read while a program is storing into it, does not check.
pub const CHECK: u32 = 0x5a3c_a5c3;
/// Spreads hashes over the buckets and the report slots (the 32-bit golden ratio).
pub const SPREAD: u32 = 0x9e37_79b9;

/// Dwords 1 to 5 of a T# in one: with dword 0, the base address, what tells the images a title
/// has at one address apart. Dwords 6 and 7 hold only metadata addresses.
pub fn fold(tsharp: &[u32; 8]) -> u32 {
    tsharp[1] ^ tsharp[2] ^ tsharp[3] ^ tsharp[4] ^ tsharp[5]
}

/// What the known part holds for an image. Two images of one bucket with one hash would pass
/// for each other; 0 is an empty place in a bucket, and the hash of the null T#.
pub fn hash(tsharp: &[u32; 8]) -> u32 {
    (tsharp[0].wrapping_mul(SPREAD) ^ fold(tsharp)).wrapping_mul(SPREAD)
}

/// Byte offset of the bucket of the image with this hash.
pub fn known_offset(hash: u32) -> u32 {
    (hash >> (32 - KNOWN_BUCKETS.trailing_zeros())) * KNOWN_BUCKET_BYTES
}

/// Byte offset of the known-writer bucket of the image with this hash.
pub fn write_known_offset(hash: u32) -> u32 {
    WRITE_KNOWN_OFFSET + known_offset(hash)
}

/// Byte offset in the table of the bucket of the converted part for the image with this hash.
pub fn converted_offset(hash: u32) -> u32 {
    CONVERTED_OFFSET + (hash >> (32 - KNOWN_BUCKETS.trailing_zeros())) * CONVERTED_BUCKET_BYTES
}

/// Byte offset of a report slot in its part: bits 31:20 of the image's [`hash`].
fn slot_offset(hash: u32) -> u32 {
    (hash >> 14) & ((REPORT_SLOTS - 1) << 6)
}

/// Byte offset in the table of the read report slot of the image with this [`hash`].
pub fn report_offset(hash: u32) -> u32 {
    REPORTS_OFFSET + slot_offset(hash)
}

/// Byte offset in the table of the write report slot of the image with this [`hash`].
pub fn write_report_offset(hash: u32) -> u32 {
    WRITE_REPORTS_OFFSET + slot_offset(hash)
}
