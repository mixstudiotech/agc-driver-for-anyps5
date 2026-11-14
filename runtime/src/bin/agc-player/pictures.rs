//! Pictures of the targets the colour block compresses (D112), for `--dump`: the dump reads a
//! target's bytes as they lie, and a compressed block's bytes are not its texels. These are read
//! as the display conversion reads a compressed display buffer: through the host's image
//! descriptor of the target with DCC, whose loads the texture unit decompresses (`DisplayImage`),
//! point-sampled to at most [`MAX_WIDTH`] texels across by the display conversion kernel on the
//! driver's queue. The descriptor's channels are unsigned integers of the stored widths, which
//! only an 8:8:8:8 or 2:10:10:10 target reads right; the registry does not say which a target
//! is, so each gets both readings (`dcc-rgba8`, `dcc-rgb10`), as the dump gives every target
//! all the readings of its element size.

use agcdrv::backend::wddm::{Buffer, Device, MemoryKind, QueueKind, TargetSet};
use agcdrv::gpu::agc::present::DisplayImage;
use agcdrv::gpu::agc::surface::Rendered;
use agcdrv::present::canvas::PlaneRect;
use agcdrv::present::kernels::display_convert::{self, CanvasTarget, ConvertParams, PlaneDraw};
use agcdrv::present::{Canvas, KernelLayout};
use agcdrv::{Error, ErrorKind, Result};
use shader::ShaderArtifact;
use std::io::Write;
use std::path::Path;
use std::rc::Rc;

/// The widest picture written.
const MAX_WIDTH: u32 = 960;

/// The display conversion kernel and the memory its passes use.
pub struct CompressedPictures {
    artifact: ShaderArtifact,
    code: Buffer,
    params: Buffer,
    pixels: Buffer,
}

impl CompressedPictures {
    /// The readings: the kernel's mode (R8G8B8A8, A2B10G10R10, red low) and the picture's name.
    const READINGS: [(u32, bool, &'static str); 2] = [(1, false, "dcc-rgba8"), (2, true, "dcc-rgb10")];

    pub fn new(device: &mut Device) -> Result<Self> {
        let isa = agcdrv::gpu::target::host_target(device.identity());
        let artifact = display_convert::host_artifact(isa, 32)?;
        let mut code = device.allocate_executable(artifact.code.len() * 4)?;
        let bytes: Vec<u8> = artifact.code.iter().flat_map(|word| word.to_le_bytes()).collect();
        code.write(0, &bytes)?;
        let params = device.allocate_kind(display_convert::PARAM_DWORDS * 4, MemoryKind::Commands)?;
        let pixels = device.allocate_kind((MAX_WIDTH * MAX_WIDTH * 4) as usize, MemoryKind::Readback)?;
        Ok(Self { artifact, code, params, pixels })
    }

    /// Writes the pictures of every compressed single-level target of 4-byte texels among
    /// `images` into `directory`, reading the memory `targets` holds. Returns how many targets.
    pub fn write(&mut self, device: &mut Device, targets: &Rc<TargetSet>, images: &[(u64, Rendered)], directory: &Path) -> Result<usize> {
        let compressed: Vec<(u64, Rendered)> = images.iter().copied()
            .filter(|(_, image)| image.dcc.is_some() && image.host.bytes_per_element == 4 && image.host.mip_levels == 1 && image.host.layers == 1 && !image.host.volume)
            .collect();
        if compressed.is_empty() {
            return Ok(0);
        }
        std::fs::create_dir_all(directory).map_err(|error| Error::new(ErrorKind::System, format!("{}: {error}", directory.display())))?;
        for (base, image) in &compressed {
            let host = &image.host;
            let step = host.width.div_ceil(MAX_WIDTH).max(host.height.div_ceil(MAX_WIDTH));
            let (width, height) = ((host.width / step).max(1), (host.height / step).max(1));
            for (mode, ten_bit, reading) in Self::READINGS {
                let Some(source) = DisplayImage::new(*base, image, image.dcc.expect("filtered"), ten_bit) else { continue };
                let canvas = Canvas::exact(width, height)?;
                let target = CanvasTarget { destination: self.pixels.address(), row_pitch: u64::from(width * 4), canvas };
                let draw = PlaneDraw { rect: PlaneRect { x: 0, y: 0, width, height }, width: host.width, height: host.height, blend: false };
                // Read through the descriptor: only the mode of the layout is used.
                let layout = KernelLayout { pitch: 0, log2_block_width: 0, log2_block_height: 0, log2_block_bytes: 2, xor: 0, masks: [0; 16], mode };
                let params = ConvertParams::plane(&layout, 0, &target, &draw, None)?.through_image(source.descriptor);
                self.params.write(0, &params.bytes())?;
                let words = agcdrv::present::native::conversion_passes(&self.artifact, self.code.address(), &[(self.params.address(), params.groups())], true)?;
                let serial = device.queue_images_after_with_extra(QueueKind::Driver, &[], &[words], targets, &[&self.code, &self.params, &self.pixels])?;
                device.wait_on(QueueKind::Driver, serial)?;
                let bytes = self.pixels.read()?;
                let name = format!("{base:x}-{}x{}-{reading}.bmp", host.width, host.height);
                bmp(&directory.join(name), width, height, &bytes[..(width * height * 4) as usize])
                    .map_err(|error| Error::new(ErrorKind::System, format!("{}: {error}", directory.display())))?;
            }
        }
        Ok(compressed.len())
    }
}

/// A 24-bit BMP of `width` x `height` B8G8R8A8 pixels, rows top first.
fn bmp(path: &Path, width: u32, height: u32, pixels: &[u8]) -> std::io::Result<()> {
    let row = (width as usize * 3).next_multiple_of(4);
    let size = 54 + row * height as usize;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    file.write_all(b"BM")?;
    for value in [size as u32, 0, 54, 40, width, height, 1 | 24 << 16, 0, (size - 54) as u32, 2835, 2835, 0, 0] {
        file.write_all(&value.to_le_bytes())?;
    }
    let mut line = vec![0u8; row];
    for y in (0..height as usize).rev() {
        for x in 0..width as usize {
            let at = (y * width as usize + x) * 4;
            line[x * 3..x * 3 + 3].copy_from_slice(&pixels[at..at + 3]);
        }
        file.write_all(&line)?;
    }
    file.flush()
}
