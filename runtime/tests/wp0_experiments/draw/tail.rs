//! E-tail: how the gfx11.5 texture unit addresses a small 2D view whose base is not aligned to
//! its swizzle block. A PS5 title binds single levels of a mip tail that way: Ghost of Yotei's
//! exposure pyramids are 4KB_S chains whose 2x2 to 16x16 levels are read and written through
//! views based at the level's own bytes inside the tail block.
//!
//! Every dword of the memory holds its own byte offset, so a view read through the texture path
//! shows where each texel came from.
use super::*;

/// A gfx11 T# of a `size` x `size` 2D image with one level.
fn view(address: u64, mode: u32, format: u32, size: u32) -> [u32; 8] {
    let width = size - 1;
    [
        (address >> 8) as u32,
        rsrc::SQ_IMG_RSRC_WORD1::BASE_ADDRESS_HI.put((address >> 40) as u32) | rsrc::SQ_IMG_RSRC_WORD1::FORMAT.put(format)
            | rsrc::SQ_IMG_RSRC_WORD1::WIDTH_LO.put(width & 3),
        rsrc::SQ_IMG_RSRC_WORD2::WIDTH_HI.put(width >> 2) | rsrc::SQ_IMG_RSRC_WORD2::HEIGHT.put(size - 1),
        rsrc::SQ_IMG_RSRC_WORD3::DST_SEL_X.put(4) | rsrc::SQ_IMG_RSRC_WORD3::DST_SEL_W.put(1)
            | rsrc::SQ_IMG_RSRC_WORD3::SW_MODE.put(mode) | rsrc::SQ_IMG_RSRC_WORD3::TYPE.put(9),
        0, 0, 0, 0,
    ]
}

#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_tail_views() -> Outcome<()> {
    /// The memory the views lie in: one 64 KiB block of the larger modes.
    const ZONE: u32 = 64 << 10;
    let mut bench = Bench::new()?;
    let base = bench.res.color.address();
    let pattern: Vec<u8> = (0..ZONE / 4).flat_map(|index| (index * 4).to_le_bytes()).collect();
    bench.res.color.buffer.write(bench.res.color.at, &pattern)?;
    let mut inside = 0;
    let mut cases = 0;
    // GFX11_FORMAT 32_UINT, 32_32_UINT and 32_32_32_32_UINT: the load returns the first dword.
    for (format, element) in [(20u32, 4u32), (48, 8), (61, 16)] {
        // 4KB_S, 4KB_D, 64KB_S, 64KB_D.
        for mode in [5u32, 6, 9, 10] {
            for size in [2u32, 4, 8, 16] {
                let bytes = size * size * element;
                // A level in a tail starts at a multiple of its own size and of 256 bytes.
                let step = bytes.max(256);
                if step > 2048 {
                    continue;
                }
                for offset in [0, step, 2048, 2048 + step] {
                    let Some(texels) = bench.read(view(base + u64::from(offset), mode, format, size))? else {
                        return Err(format!("the read of mode {mode} at +{offset:#x} did not finish").into());
                    };
                    let fetched: Vec<u32> = (0..size * size).map(|i| texels.u32(u64::from((i / size) * SIZE + i % size) * 4)).collect();
                    let (low, high) = (*fetched.iter().min().unwrap(), *fetched.iter().max().unwrap() + element);
                    let own = low >= offset && high <= offset + bytes;
                    let mut sorted = fetched.clone();
                    sorted.sort_unstable();
                    let exact = own && sorted.iter().enumerate().all(|(index, &at)| at == offset + index as u32 * element);
                    // The offsets of texels (1, 0), (0, 1), (2, 0), (0, 2), ... name the equation.
                    let bits: Vec<String> = (0..size.trailing_zeros())
                        .flat_map(|bit| [fetched[1 << bit], fetched[(size << bit) as usize]])
                        .map(|at| format!("{:#x}", at.wrapping_sub(offset)))
                        .collect();
                    println!(
                        "{element:>2}-byte mode {mode:>2} {size:>2}x{size:<2} at +{offset:#06x}: fetched [{low:#06x}, {high:#06x}) {}; x/y bit offsets {}",
                        if exact { "its own bytes, each once" } else if own { "inside its own bytes" } else { "OUTSIDE its own bytes" },
                        bits.join(" "),
                    );
                    cases += 1;
                    inside += u32::from(exact);
                }
            }
        }
    }
    println!("E-tail: {inside} of {cases} views read exactly their own bytes");
    Ok(())
}

/// A gfx11 T# that selects level `level` of a 2D chain with `levels` levels.
fn level_view(address: u64, mode: u32, format: u32, [width, height]: [u32; 2], levels: u32, level: u32) -> [u32; 8] {
    use rsrc::{SQ_IMG_RSRC_WORD1 as W1, SQ_IMG_RSRC_WORD2 as W2, SQ_IMG_RSRC_WORD3 as W3};
    [
        (address >> 8) as u32,
        W1::BASE_ADDRESS_HI.put((address >> 40) as u32) | W1::MAX_MIP.put(levels - 1) | W1::FORMAT.put(format)
            | W1::WIDTH_LO.put((width - 1) & 3),
        W2::WIDTH_HI.put((width - 1) >> 2) | W2::HEIGHT.put(height - 1),
        W3::DST_SEL_X.put(4) | W3::DST_SEL_W.put(1) | W3::BASE_LEVEL.put(level) | W3::LAST_LEVEL.put(level)
            | W3::SW_MODE.put(mode) | W3::TYPE.put(9),
        0, 0, 0, 0,
    ]
}

/// E-tail, second part: a level of a mip tail read as a level of a chain made up for it. The
/// chain a guest view at a tail slot becomes on the host has the view's extent shifted up by
/// its level and no level after it (two levels at least: a surface of one has no tail); does
/// the texture unit then read the bytes the level has in the tail of the chain it really
/// belongs to (`SurfaceLayout::host`)? Three forms of each level: the real chain, the made-up
/// one, and the made-up one with an extent of 1 left at 1, which stays inside the tail whatever
/// the level is (a 1x1 level of a 16x32 chain shifted up is 32x32, wider than the tail).
#[test]
#[ignore = "requires the mix GPU (gfx1151, WDDM)"]
fn e_tail_levels() -> Outcome<()> {
    use agcdrv::amd::surface::tiling::{SurfaceDesc, SurfaceLayout};
    const ZONE: u32 = 64 << 10;
    let mut bench = Bench::new()?;
    let base = bench.res.color.address();
    let pattern: Vec<u8> = (0..ZONE / 4).flat_map(|index| (index * 4).to_le_bytes()).collect();
    bench.res.color.buffer.write(bench.res.color.at, &pattern)?;
    let mut totals = [[0u32; 2]; 3];
    for (format, element) in [(20u32, 4u32), (48, 8), (61, 16)] {
        // 4KB_D and 64KB_D: what the guest's plain 2D modes become.
        for (mode, block_log2) in [(6u32, 12u32), (10, 16)] {
            let log2 = block_log2 - element.trailing_zeros();
            let tail = [(1u32 << log2.div_ceil(2)) / 2, 1u32 << (log2 / 2)];
            for chain in [tail, [tail[0] / 2, tail[1] / 2], [1, tail[1]], [tail[0], 1]] {
                let levels = chain[0].max(chain[1]).ilog2() + 1;
                let real = SurfaceLayout::host(&SurfaceDesc {
                    swizzle_mode: mode, width: chain[0], height: chain[1], depth: 1, layers: 1, mip_levels: levels,
                    bytes_per_element: element, ..SurfaceDesc::default()
                })?;
                for level in 0..levels {
                    let [w, h] = chain.map(|extent| (extent >> level).max(1));
                    let up = |extent: u32| extent << level;
                    let one = |extent: u32| if extent == 1 { 1 } else { extent << level };
                    // A surface of one level has no tail: the made-up chain has two at least.
                    let made_up = (level + 1).max(2);
                    let forms = [(chain, levels), ([up(w), up(h)], made_up), ([one(w), one(h)], made_up)];
                    for (form, &(extent, count)) in forms.iter().enumerate() {
                        let Some(texels) = bench.read(level_view(base, mode, format, extent, count, level))? else {
                            return Err(format!("the read of mode {mode} level {level} did not finish").into());
                        };
                        let wrong = (0..w * h).find(|i| {
                            let (x, y) = (i % w, i / w);
                            let expected = real.element_offset(x, y, 0, level).expect("an element of the level");
                            u64::from(texels.u32(u64::from(y * SIZE + x) * 4)) != expected
                        });
                        totals[form][usize::from(wrong.is_some())] += 1;
                        if let Some(i) = wrong {
                            let (x, y) = (i % w, i / w);
                            println!(
                                "{element:>2}-byte mode {mode:>2} chain {}x{} level {level} ({w}x{h}) as {}x{} with {count} levels: ({x}, {y}) read from {:#x}, the chain has it at {:#x}",
                                chain[0], chain[1], extent[0], extent[1], texels.u32(u64::from(y * SIZE + x) * 4),
                                real.element_offset(x, y, 0, level).expect("an element of the level"),
                            );
                        }
                    }
                }
            }
        }
    }
    for (name, [right, wrong]) in ["the real chain", "the made-up chain", "the made-up chain, 1 kept"].into_iter().zip(totals) {
        println!("E-tail levels as {name}: {right} read the bytes of the real chain's level, {wrong} did not");
    }
    Ok(())
}
