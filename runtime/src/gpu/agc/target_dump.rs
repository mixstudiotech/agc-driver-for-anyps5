//! A diagnosis aid: every render target as a small picture (`APS5_AGC_DUMP_TARGETS=seconds`).
//!
//! At the first present that many seconds after the device was made, the device thread reads
//! each registered single-level target from the guest memory the host renders it in, in its
//! host layout, shrunk to at most [`MAX_WIDTH`] texels across. A thread of its own then writes
//! them as BMP files into `targets` in the run's trace directory (`APS5_TRACE_DIR`).
//! The registry keeps a target's layout and element size but not its format, so a target is
//! written once per reading its element size allows: eight bytes as four half floats (the first three as a colour, the fourth as `alpha`), four
//! bytes as RGBA8, as three ten-bit channels, as R11G11B10 floats, as RGB9E5 and as one float,
//! two bytes as one 16-bit value and one byte as a grey. The floats are tone-mapped (x / (1 + x)) and the single-channel readings
//! are stretched to the range the target holds.
//!
//! The device thread waits a short time for the queues to run dry first, so the targets hold
//! whole frames; what it read says whether they did.
//!
//! The images shaders stored to (the frame boundary's `written`) are read the same way, down to
//! 32 texels across, into pictures whose names start with `w`: a title's own probe faces, lookup
//! tables and filter chains. Images of 16-byte elements are a title's block-compressed data as
//! it writes it; the log says of each how many of its blocks are zero and how many have a mode
//! BC6H does not define, which tells encoded blocks from memory nothing meaningful was written to.
//! A volume a shader stored to is written with its slices side by side (names start with `v`).
//!
//! `statistics.txt` beside the pictures has a line for every channel of every reading: the
//! range, the median, the 99th percentile and the mean of its finite values, and how many
//! were negative or not finite. The tone mapping hides all of that.
//!
//! The colour block's compressed blocks are read as the bytes they are (the host renders a
//! title's DCC, D112): a target that looks like noise is compressed. A run with
//! `APS5_AGC_COMPRESSION=blocks-off` has every block written uncompressed.
//!
//! `agc-player` writes the same pictures of a frame it ran again ([`dump_images`] over its own
//! mapping of the snapshot's memory, [`GuestBytes`]).
//!
//! `APS5_AGC_DUMP_CROP=x,y` also writes, into `targets-crop`, a part of every target at one
//! texel a sample, centred on that point of its extent (0 to 1). A title that uses memory as
//! targets of two extents leaves the registry with the one it recorded last, which need not
//! be the one the memory was drawn with: `APS5_AGC_DUMP_EXTENT=WxH` reads every larger target
//! with that extent as well.

use super::surface::{Rendered, RenderedImages};
use crate::amd::surface::tiling::SurfaceLayout;
use crate::residency::{GuestResidency, PlatformWindow};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Guest memory as the dump reads it.
pub trait GuestBytes {
    /// Copies the bytes at guest address `address` into `out`; false when they are not mapped.
    fn read(&self, address: u64, out: &mut [u8]) -> bool;
}

/// The guest memory of the title this driver runs in: mapped at its own addresses.
struct Mapped;

impl GuestBytes for Mapped {
    fn read(&self, address: u64, out: &mut [u8]) -> bool {
        // SAFETY: `dump` reads only ranges the residency has imported, which the title has mapped.
        unsafe { std::ptr::copy_nonoverlapping(address as *const u8, out.as_mut_ptr(), out.len()) };
        true
    }
}

/// The widest picture written; larger targets are sampled every few texels.
const MAX_WIDTH: u32 = 960;
/// The tallest picture of a part of a target.
const MAX_HEIGHT: u32 = 540;

/// What the environment asks for besides the whole targets.
struct Options {
    /// The centre of the part shown at one texel a sample, in parts of the extent.
    crop: Option<(f32, f32)>,
    /// A second extent to read larger targets with.
    extent: Option<(u32, u32)>,
}

impl Options {
    fn from_env() -> Self {
        fn pair<T: std::str::FromStr>(name: &str, between: char) -> Option<(T, T)> {
            let value = std::env::var(name).ok()?;
            let (first, second) = value.split_once(between)?;
            Some((first.trim().parse().ok()?, second.trim().parse().ok()?))
        }
        Self { crop: pair("APS5_AGC_DUMP_CROP", ','), extent: pair("APS5_AGC_DUMP_EXTENT", 'x') }
    }
}

/// The texels of a target a picture samples: `count` of them along each axis, `step` apart,
/// from `origin`.
#[derive(Clone, Copy)]
struct Window {
    origin: [u32; 2],
    count: [u32; 2],
    step: u32,
}

impl Window {
    /// The whole target, shrunk to [`MAX_WIDTH`].
    fn whole(width: u32, height: u32) -> Self {
        let step = width.div_ceil(MAX_WIDTH).max(1);
        Self { origin: [0, 0], count: [width / step, height / step], step }
    }

    /// The part around `centre` at one texel a sample.
    fn part(width: u32, height: u32, centre: (f32, f32)) -> Self {
        let count = [width.min(MAX_WIDTH), height.min(MAX_HEIGHT)];
        let origin = |extent: u32, shown: u32, centre: f32| ((extent as f32 * centre.clamp(0.0, 1.0)) as u32).saturating_sub(shown / 2).min(extent - shown);
        Self { origin: [origin(width, count[0], centre.0), origin(height, count[1], centre.1)], count, step: 1 }
    }
}

/// Where the sampled elements of a target's first level lie, in bytes from its base.
///
/// A tiled layout's offset is a block's place, which adds up from the column's and the row's,
/// and a place in the block, which is the exclusive or of theirs (and of the pipe/bank XOR,
/// which element (0, 0) has alone). So one row and one column of [`SurfaceLayout`]'s offsets
/// give every element's.
struct Placement {
    columns: Vec<u64>,
    rows: Vec<u64>,
    /// Bytes of a block less one; 0 for a linear layout, whose offsets simply add up.
    in_block: u64,
    origin: u64,
}

impl Placement {
    fn of(image: &Rendered, window: Window) -> Option<Self> {
        let layout = SurfaceLayout::host(&image.host).ok()?;
        let along = |axis: usize, offset: &dyn Fn(u32) -> crate::Result<u64>| {
            (0..window.count[axis]).map(|at| offset(window.origin[axis] + at * window.step).ok()).collect::<Option<Vec<u64>>>()
        };
        Some(Self {
            columns: along(0, &|x| layout.element_offset(x, 0, 0, 0))?,
            rows: along(1, &|y| layout.element_offset(0, y, 0, 0))?,
            in_block: layout.block_bytes().saturating_sub(1),
            origin: layout.element_offset(0, 0, 0, 0).ok()?,
        })
    }

    fn offset(&self, column: usize, row: usize) -> u64 {
        let (x, y) = (self.columns[column], self.rows[row]);
        if self.in_block == 0 {
            return x + y;
        }
        (x & !self.in_block) + (y & !self.in_block) + ((x ^ y ^ self.origin) & self.in_block)
    }
}

/// A float of `mantissa` and five exponent bits without a sign, as R11G11B10 has them.
fn small_float(bits: u32, mantissa: u32) -> f32 {
    let (exponent, fraction) = (bits >> mantissa, (bits & ((1 << mantissa) - 1)) as f32 / (1u32 << mantissa) as f32);
    match exponent {
        0 => fraction * 2f32.powi(-14),
        31 => f32::MAX,
        _ => (1.0 + fraction) * 2f32.powi(exponent as i32 - 15),
    }
}

/// The nine-bit channel at bit `at` of an RGB9E5 texel: its mantissa by the exponent the three share.
fn shared_exponent(bits: u32, at: u32) -> f32 {
    ((bits >> at) & 0x1ff) as f32 * 2f32.powi((bits >> 27) as i32 - 24)
}

fn half(bits: u16) -> f32 {
    let value = small_float(u32::from(bits & 0x7fff), 10);
    if bits >> 15 != 0 { -value } else { value }
}

/// A linear value as a display byte: tone-mapped, then a gamma of two.
fn tone(value: f32) -> u8 {
    let value = if value.is_finite() { value.max(0.0) } else { 0.0 };
    ((value / (1.0 + value)).sqrt() * 255.0) as u8
}

/// What one channel of a picture's samples holds: the pictures are tone-mapped, so a channel
/// that is negative, far above one or not a number looks like one that is merely dark or bright.
struct Channel {
    name: &'static str,
    /// The finite values, in order.
    values: Vec<f32>,
    negative: usize,
    /// Infinities and NaNs.
    other: usize,
}

impl Channel {
    fn of(name: &'static str, values: impl Iterator<Item = f32>) -> Self {
        let mut channel = Self { name, values: Vec::new(), negative: 0, other: 0 };
        for value in values {
            if value.is_finite() {
                channel.negative += usize::from(value < 0.0);
                channel.values.push(value);
            } else {
                channel.other += 1;
            }
        }
        channel.values.sort_unstable_by(f32::total_cmp);
        channel
    }
}

impl std::fmt::Display for Channel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let at = |part: usize| self.values.get(self.values.len().saturating_sub(1) * part / 100).copied().unwrap_or(f32::NAN);
        let mean = self.values.iter().map(|&value| f64::from(value)).sum::<f64>() / self.values.len().max(1) as f64;
        write!(f, "{} {:.3e} to {:.3e}, median {:.3e}, 99th {:.3e}, mean {:.3e}", self.name, at(0), at(100), at(50), at(99), mean)?;
        if self.negative != 0 {
            write!(f, ", {} negative", self.negative)?;
        }
        if self.other != 0 {
            write!(f, ", {} not finite", self.other)?;
        }
        Ok(())
    }
}

/// The sampled texels of one target.
struct Samples {
    name: String,
    element: u32,
    width: u32,
    height: u32,
    texels: Vec<[u8; 8]>,
}

impl Samples {
    fn read(memory: &dyn GuestBytes, prefix: &str, base: u64, image: &Rendered, window: Window) -> Option<Self> {
        let host = image.host;
        let placement = Placement::of(image, window)?;
        let element = host.bytes_per_element.min(8);
        let mut texels = Vec::with_capacity(placement.columns.len() * placement.rows.len());
        for row in 0..placement.rows.len() {
            for column in 0..placement.columns.len() {
                let at = placement.offset(column, row);
                if at + u64::from(element) > image.bytes {
                    return None;
                }
                let mut texel = [0u8; 8];
                if !memory.read(base + at, &mut texel[..element as usize]) {
                    return None;
                }
                texels.push(texel);
            }
        }
        Some(Self {
            name: format!("{prefix}{base:x}-{}x{}-{}b-m{}", host.width, host.height, host.bytes_per_element, host.swizzle_mode),
            element: host.bytes_per_element,
            width: placement.columns.len() as u32,
            height: placement.rows.len() as u32,
            texels,
        })
    }

    /// The slices of a volume side by side, in rows when it has more than [`MAX_WIDTH`] has room
    /// for: a lookup table or a grid as a title's shaders stored it.
    fn read_volume(memory: &dyn GuestBytes, base: u64, image: &Rendered) -> Option<Self> {
        let host = image.host;
        let layout = SurfaceLayout::host(&host).ok()?;
        let element = host.bytes_per_element.min(8);
        let columns = (MAX_WIDTH / host.width).clamp(1, host.depth);
        let (width, height) = (columns * host.width, host.depth.div_ceil(columns) * host.height);
        let mut texels = vec![[0u8; 8]; (width * height) as usize];
        for slice in 0..host.depth {
            let (left, top) = ((slice % columns) * host.width, (slice / columns) * host.height);
            for y in 0..host.height {
                for x in 0..host.width {
                    let at = layout.element_offset(x, y, slice, 0).ok()?;
                    if at + u64::from(element) > image.bytes {
                        return None;
                    }
                    let texel = &mut texels[((top + y) * width + left + x) as usize];
                    if !memory.read(base + at, &mut texel[..element as usize]) {
                        return None;
                    }
                }
            }
        }
        Some(Self {
            name: format!("v{base:x}-{}x{}x{}-{}b-m{}", host.width, host.height, host.depth, host.bytes_per_element, host.swizzle_mode),
            element: host.bytes_per_element,
            width,
            height,
            texels,
        })
    }

    /// What every channel of every reading holds, a line each.
    fn statistics(&self) -> String {
        let word = |texel: &[u8; 8]| u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
        let short = |texel: &[u8; 8], at: usize| u16::from_le_bytes([texel[at], texel[at + 1]]);
        // An exponent of all ones is an infinity or a NaN; the pictures show it as white.
        let half_of = |bits: u16| if bits & 0x7c00 == 0x7c00 { f32::NAN } else { half(bits) };
        let small = |bits: u32, mantissa: u32| if bits >> mantissa == 31 { f32::NAN } else { small_float(bits, mantissa) };
        let texels = || self.texels.iter();
        let channels: Vec<(&str, Channel)> = match self.element {
            8 => ["red", "green", "blue", "alpha"].into_iter().enumerate().map(|(index, name)| ("half", Channel::of(name, texels().map(|texel| half_of(short(texel, index * 2)))))).collect(),
            4 => vec![
                ("r11g11b10", Channel::of("red", texels().map(|texel| small(word(texel) & 0x7ff, 6)))),
                ("r11g11b10", Channel::of("green", texels().map(|texel| small((word(texel) >> 11) & 0x7ff, 6)))),
                ("r11g11b10", Channel::of("blue", texels().map(|texel| small(word(texel) >> 22, 5)))),
                ("rgb9e5", Channel::of("red", texels().map(|texel| shared_exponent(word(texel), 0)))),
                ("rgb9e5", Channel::of("green", texels().map(|texel| shared_exponent(word(texel), 9)))),
                ("rgb9e5", Channel::of("blue", texels().map(|texel| shared_exponent(word(texel), 18)))),
                ("float", Channel::of("value", texels().map(|texel| f32::from_bits(word(texel))))),
                ("rgba8", Channel::of("red", texels().map(|texel| f32::from(texel[0])))),
                ("rgba8", Channel::of("green", texels().map(|texel| f32::from(texel[1])))),
                ("rgba8", Channel::of("blue", texels().map(|texel| f32::from(texel[2])))),
                ("rgba8", Channel::of("alpha", texels().map(|texel| f32::from(texel[3])))),
            ],
            2 => vec![
                ("r16", Channel::of("value", texels().map(|texel| f32::from(short(texel, 0))))),
                ("half", Channel::of("value", texels().map(|texel| half_of(short(texel, 0))))),
            ],
            1 => vec![("r8", Channel::of("value", texels().map(|texel| f32::from(texel[0]))))],
            _ => Vec::new(),
        };
        channels.iter().map(|(reading, channel)| format!("{} {reading} {channel}\n", self.name)).collect()
    }

    /// A 24-bit BMP of the texels as `colour` reads them.
    fn write(&self, directory: &Path, reading: &str, colour: impl Fn(&[u8; 8]) -> [u8; 3]) -> std::io::Result<()> {
        let row = (self.width as usize * 3).next_multiple_of(4);
        let size = 54 + row * self.height as usize;
        let mut file = std::io::BufWriter::new(std::fs::File::create(directory.join(format!("{}-{reading}.bmp", self.name)))?);
        file.write_all(b"BM")?;
        for value in [size as u32, 0, 54, 40, self.width, self.height, 1 | 24 << 16, 0, (size - 54) as u32, 2835, 2835, 0, 0] {
            file.write_all(&value.to_le_bytes())?;
        }
        let mut line = vec![0u8; row];
        for y in (0..self.height).rev() {
            for x in 0..self.width {
                let [red, green, blue] = colour(&self.texels[(y * self.width + x) as usize]);
                line[x as usize * 3..x as usize * 3 + 3].copy_from_slice(&[blue, green, red]);
            }
            file.write_all(&line)?;
        }
        file.flush()
    }

    /// A reading of one value per texel, stretched over the range the target holds.
    fn stretched(&self, value: impl Fn(&[u8; 8]) -> f32) -> impl Fn(&[u8; 8]) -> [u8; 3] {
        let values = self.texels.iter().map(&value).filter(|value| value.is_finite());
        let (low, high) = values.fold((f32::MAX, f32::MIN), |(low, high), value| (low.min(value), high.max(value)));
        let span = if high > low { high - low } else { 1.0 };
        move |texel| [(((value(texel) - low) / span).clamp(0.0, 1.0) * 255.0) as u8; 3]
    }

    /// Every reading the element size allows.
    fn write_readings(&self, directory: &Path) -> std::io::Result<()> {
        let word = |texel: &[u8; 8]| u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
        let short = |texel: &[u8; 8], at: usize| u16::from_le_bytes([texel[at], texel[at + 1]]);
        match self.element {
            8 => {
                self.write(directory, "half", |texel| [0, 2, 4].map(|at| tone(half(short(texel, at)))))?;
                // The fourth half as it is between 0 and 1: a coverage or a transmittance.
                self.write(directory, "alpha", |texel| [(half(short(texel, 6)).clamp(0.0, 1.0) * 255.0) as u8; 3])
            }
            4 => {
                self.write(directory, "rgba8", |texel| [texel[0], texel[1], texel[2]])?;
                self.write(directory, "rgb10", |texel| [0, 10, 20].map(|at| (word(texel) >> (at + 2)) as u8))?;
                self.write(directory, "rgb9e5", |texel| [0, 9, 18].map(|at| tone(shared_exponent(word(texel), at))))?;
                self.write(directory, "r11g11b10", |texel| {
                    let bits = word(texel);
                    [tone(small_float(bits & 0x7ff, 6)), tone(small_float((bits >> 11) & 0x7ff, 6)), tone(small_float(bits >> 22, 5))]
                })?;
                self.write(directory, "float", self.stretched(|texel| f32::from_bits(word(texel))))
            }
            2 => self.write(directory, "r16", self.stretched(|texel| f32::from(short(texel, 0)))),
            1 => self.write(directory, "r8", |texel| [texel[0]; 3]),
            _ => Ok(()),
        }
    }
}

/// What the 16-byte elements of an image a shader wrote look like as BC6H blocks: how many
/// there are, how many are zero, and how many start with a mode BC6H leaves undefined (a
/// quarter of the five-bit modes that end in 11; an encoder writes none, noise one in eight).
fn block_statistics(memory: &dyn GuestBytes, base: u64, image: &Rendered) -> [u64; 3] {
    let blocks = image.bytes / 16;
    let (mut zero, mut undefined) = (0, 0);
    for block in 0..blocks {
        let mut bytes = [0u8; 16];
        if !memory.read(base + block * 16, &mut bytes) {
            continue;
        }
        let words = [u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes")), u64::from_le_bytes(bytes[8..].try_into().expect("eight bytes"))];
        zero += u64::from(words == [0, 0]);
        undefined += u64::from(matches!(words[0] & 0x1f, 0x13 | 0x17 | 0x1b | 0x1f));
    }
    [blocks, zero, undefined]
}

/// Reads every registered single-level target at least 256 texels wide, and every image of
/// `written` (what shaders stored to) at least 32 wide, and starts the thread that writes them
/// into `targets` (and `targets-crop`) of `directory`. Returns how many it read.
pub fn dump(rendered: &RenderedImages, written: &[(u64, Rendered)], residency: &GuestResidency<PlatformWindow>, directory: PathBuf) -> usize {
    let imported = |&(base, image): &(u64, Rendered)| residency.guest_backings(base, image.bytes).is_some();
    let mut targets = Vec::new();
    rendered.for_each(|base, image| targets.push((base, image)));
    targets.retain(imported);
    let written: Vec<(u64, Rendered)> = written.iter().copied().filter(imported).collect();
    dump_images(&targets, &written, &Mapped, directory).0
}

/// [`dump`] of the targets `rendered` and the images `written`, all of them readable through
/// `memory`. Returns how many it read and the thread that writes the pictures.
pub fn dump_images(rendered: &[(u64, Rendered)], written: &[(u64, Rendered)], memory: &dyn GuestBytes, directory: PathBuf) -> (usize, std::thread::JoinHandle<()>) {
    let options = Options::from_env();
    let mut targets = Vec::new();
    let single = |host: &crate::amd::surface::tiling::SurfaceDesc| host.layers <= 1 && host.mip_levels <= 1 && host.fragments <= 1 && !host.volume;
    for &(base, image) in rendered {
        let host = image.host;
        if host.width < 256 || !single(&host) {
            continue;
        }
        targets.push(("", base, image));
        if let Some((width, height)) = options.extent.filter(|&(width, height)| width >= 256 && width < host.width && height < host.height) {
            targets.push(("", base, Rendered { host: crate::amd::surface::tiling::SurfaceDesc { width, height, ..host }, ..image }));
        }
    }
    let mut compressed = [0u64; 4];
    let mut volumes = Vec::new();
    for &(base, image) in written {
        let host = image.host;
        if host.volume && host.mip_levels <= 1 && host.bytes_per_element <= 8 && host.width <= MAX_WIDTH && host.depth <= 256 {
            volumes.extend(Samples::read_volume(memory, base, &image));
            continue;
        }
        if !single(&host) {
            continue;
        }
        if image.host.bytes_per_element == 16 {
            let [blocks, zero, undefined] = block_statistics(memory, base, &image);
            compressed = [compressed[0] + 1, compressed[1] + blocks, compressed[2] + zero, compressed[3] + undefined];
        } else if image.host.width >= 32 {
            targets.push(("w", base, image));
        }
    }
    if compressed[0] != 0 {
        crate::diag!("[agc] {} written images of 16-byte elements: {} blocks, {} zero, {} with an undefined BC6H mode", compressed[0], compressed[1], compressed[2], compressed[3]);
    }
    targets.sort_unstable_by_key(|&(prefix, base, image)| (prefix, base, image.host.width));
    let count = targets.len();
    let mut whole: Vec<Samples> = targets.iter().filter_map(|&(prefix, base, image)| Samples::read(memory, prefix, base, &image, Window::whole(image.host.width, image.host.height))).collect();
    whole.append(&mut volumes);
    let parts: Vec<Samples> = match options.crop {
        Some(centre) => targets.iter().filter(|(prefix, ..)| prefix.is_empty()).filter_map(|&(prefix, base, image)| Samples::read(memory, prefix, base, &image, Window::part(image.host.width, image.host.height, centre))).collect(),
        None => Vec::new(),
    };
    let writer = std::thread::spawn(move || {
        let write = |name: &str, pictures: &[Samples]| {
            let directory = directory.join(name);
            std::fs::create_dir_all(&directory)?;
            pictures.iter().try_for_each(|picture| picture.write_readings(&directory))?;
            std::fs::write(directory.join("statistics.txt"), pictures.iter().map(Samples::statistics).collect::<String>())
        };
        match write("targets", &whole).and_then(|()| if parts.is_empty() { Ok(()) } else { write("targets-crop", &parts) }) {
            Ok(()) => crate::diag!("[agc] {count} render targets written to {}", directory.display()),
            Err(error) => crate::diag!("[agc] the render targets were not written to {}: {error}", directory.display()),
        }
    });
    (count, writer)
}
