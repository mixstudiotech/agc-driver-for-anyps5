//! Surface layout state shared by rendering and display.

use super::rendered::{Rendered, RenderedImages};
use crate::amd::surface::tiling::{host_pipe_bank_xor, Addressing};
use crate::backend::{platform::Buffer, va};
use crate::gpu::agc::present::{DisplayImage, DisplaySource};
use crate::present::DisplayBufferDesc;
use crate::residency::{GuestResidency, PlatformWindow};
use crate::{Error, Result};

/// Surface state keyed by guest memory, used to select the layout for display conversion.
#[derive(Debug)]
pub struct Surfaces<'a> {
    pub rendered: &'a RenderedImages,
    /// The layout each display buffer was rendered in when the registry last held it, by the
    /// buffer's address.
    displays: Vec<(u64, Rendered)>,
}

impl<'a> Surfaces<'a> {
    /// A VideoOut port has 16 buffers; the layouts of more addresses than a few sets of them
    /// are those of buffers long gone.
    const DISPLAYS: usize = 64;

    pub fn new(rendered: &'a RenderedImages) -> Self {
        Self { rendered, displays: Vec::new() }
    }

    /// What the display conversion reads: a buffer the GPU rendered in place in the host's layout
    /// through its mirror, anything else in the guest's display layout in guest memory.
    pub fn display_source(&mut self, desc: DisplayBufferDesc) -> Result<DisplaySource> {
        self.display_source_with_written(desc, None)
    }

    /// The layout the colour block rendered display buffer `desc` in, if it did, and where the
    /// layout is from.
    ///
    /// The registry says how the memory at the buffer's address was last described as a target,
    /// and that need not be as this display buffer: a title's frame graph gives the memory to
    /// other targets within a frame (Ghost of Yotei renders a G-buffer plane into it at render
    /// resolution), and a guess can hold another target's registers. VideoOut was told the
    /// buffer's extent and texel size, so a layout that has them is the buffer's own. It is kept
    /// for the presents at which the registry holds another.
    fn rendered_display(&mut self, desc: &DisplayBufferDesc) -> Option<(Rendered, &'static str)> {
        let kept = self.displays.iter().position(|&(address, _)| address == desc.address);
        let Some(noted) = self.rendered.get(desc.address) else {
            // The memory is no render target (any more): what was kept is of an older mapping.
            if let Some(kept) = kept {
                self.displays.swap_remove(kept);
            }
            return None;
        };
        if crate::present::is_display_layout(desc, &noted.host) {
            match kept {
                Some(kept) => self.displays[kept].1 = noted,
                None => {
                    if self.displays.len() == Self::DISPLAYS {
                        self.displays.clear();
                    }
                    self.displays.push((desc.address, noted));
                }
            }
            return Some((noted, "CB"));
        }
        let kept = kept.map(|kept| self.displays[kept].1).filter(|kept| crate::present::is_display_layout(desc, &kept.host));
        // Until the registry has held the buffer's own layout once, what it holds has to do.
        Some(kept.map_or((noted, "CB, as another target"), |kept| (kept, "CB, as last registered")))
    }

    pub(crate) fn display_source_with_written(&mut self, desc: DisplayBufferDesc, written: Option<Rendered>) -> Result<DisplaySource> {
        let bytes = crate::present::display_buffer_size(&desc)? as u64;
        let rendered = match written {
            Some(written) => Some((written, "shader")),
            None => self.rendered_display(&desc),
        };
        if let Some((rendered, producer)) = rendered {
            let mut layout = crate::present::host_kernel_layout(&desc, rendered.host.swizzle_mode, self.rendered.addressing)?;
            if desc.tiling_mode == 0 {
                // VideoOut names the block-aligned base. CB carries its pipe/bank XOR in
                // the low address bits, which become part of the kernel's in-block offset.
                let xor = rendered.host.pipe_bank_xor;
                layout.xor ^= match self.rendered.addressing {
                    Addressing::Gfx12 => xor,
                    _ => host_pipe_bank_xor(layout.log2_block_bytes, xor),
                } << 8;
            }
            // What the colour block compresses (D112) is read through its metadata.
            let image = match rendered.dcc.filter(|_| written.is_none()) {
                Some(dcc) => Some(DisplayImage::new(desc.address, &rendered, dcc, layout.mode >= 2)
                    .ok_or_else(|| Error::unsupported("present: no image descriptor for the display buffer the colour block compresses"))?),
                None => None,
            };
            super::super::service_trace(format_args!("display source guest={:#x} source={:#x} producer={producer} format={:#x} dcc={:#x} host={:?}", desc.address, va::mirror(desc.address), desc.pixel_format, desc.dcc_address, rendered.host));
            return Ok(DisplaySource { desc, address: va::mirror(desc.address), layout, bytes, in_guest: false, image });
        }
        super::super::service_trace(format_args!("display source guest={:#x} source={:#x} producer=guest", desc.address, desc.address));
        Ok(DisplaySource { desc, address: desc.address, layout: crate::present::guest_kernel_layout(&desc)?, bytes, in_guest: true, image: None })
    }

    pub fn display_targets<'r>(residency: &'r GuestResidency<PlatformWindow>, source: &DisplaySource) -> Result<Vec<&'r Buffer>> {
        let mut targets = if source.in_guest { residency.guest_backings(source.desc.address, source.bytes) }
        else { residency.mirror_targets(source.desc.address, source.bytes) }
            .ok_or_else(|| Error::invalid("native display source is not resident"))?;
        if let Some(image) = &source.image {
            targets.extend(residency.guest_backings(image.metadata.address, image.metadata.bytes)
                .ok_or_else(|| Error::invalid("the DCC metadata of the native display source is not resident"))?);
        }
        Ok(targets)
    }
}

#[cfg(test)]
mod shader_writer_tests {
    use super::*;
    use crate::amd::surface::tiling::{SurfaceDesc, SurfaceLayout, SW_64KB_R_X};

    #[test]
    fn shader_only_videoout_source_uses_the_producers_host_equation() -> Result<()> {
        let rendered = RenderedImages::default();
        let mut surfaces = Surfaces::new(&rendered);
        let desc = DisplayBufferDesc {
            address: va::GUEST_WINDOW_BASE,
            pixel_format: 0x8000_0000_0000_0000,
            width: 1920, height: 1080,
            ..Default::default()
        };
        let layout = SurfaceLayout::host(&SurfaceDesc {
            swizzle_mode: SW_64KB_R_X, width: desc.width, height: desc.height,
            bytes_per_element: 4, ..SurfaceDesc::default()
        })?;
        let guest_source = surfaces.display_source(desc)?;
        assert!(guest_source.in_guest);
        assert_eq!(guest_source.address, desc.address);
        let writer = Rendered { host: *layout.desc(), bytes: layout.size_bytes(), dcc: None };
        let written_source = surfaces.display_source_with_written(desc, Some(writer))?;
        assert!(!written_source.in_guest);
        assert_eq!(written_source.address, va::mirror(desc.address));
        let mut wrong_guest_offsets = 0;
        for y in (0..desc.height).step_by(53) {
            for x in (0..desc.width).step_by(37) {
                let expected = layout.element_offset(x, y, 0, 0)?;
                assert_eq!(written_source.layout.offset(x, y), expected, "host ({x},{y})");
                wrong_guest_offsets += usize::from(guest_source.layout.offset(x, y) != expected);
            }
        }
        assert!(wrong_guest_offsets > 0, "the previous fallback must expose the cross-generation mismatch");
        assert!(rendered.is_empty(), "a shader producer must not become a CB alias promotion");
        Ok(())
    }
}
