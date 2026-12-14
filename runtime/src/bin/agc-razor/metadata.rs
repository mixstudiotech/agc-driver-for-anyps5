//! The metadata the PS5 compiler leaves behind a program, as Razor GPU 10.0.0.26 reads it
//! (`gcr_host_backend_clr`): the footer is at the first 8-byte step from the program that holds
//! "barefoot", within 0x9fff8 bytes; the metadata size is at footer + 28, and the metadata lies
//! right before the footer, 16-byte aligned: "sl00", the root node's offset, its own size, then
//! nodes and their abbreviations, every offset from the metadata's start.
//!
//! A node is the ULEB offset of its abbreviation, the ULEB offset of its next sibling when the
//! abbreviation's flags have bit 0, of its first child when they have bit 1, then its attribute
//! values. An abbreviation is a ULEB of tag << 2 | flags, then two-byte attribute specs (tag in
//! [11:0], form in [15:12]) up to a zero byte.
//!
//! Titles built with a later compiler give a UsageMask (tag 0x41) as a data block (form 6), where
//! this Razor reads a ULEB: it reports "Unexpected attribute form" and goes on as if the node had
//! no mask, as it does for a node without one. `--view` gives those specs a tag Razor does not
//! know, which it passes over in silence; the values, and every offset, stay as they are.

use crate::Snapshot;
use std::collections::HashSet;
use std::io;

const FOOTER_MAGIC: &[u8; 8] = b"barefoot";
const FOOTER_BYTES: usize = 48;
/// How far behind a program Razor looks for its footer.
const FOOTER_REACH: u64 = 0x9fff8;
const METADATA_MAGIC: &[u8; 4] = b"sl00";
const USAGE_MASK: u16 = 0x41;
const DATA_BLOCK: u16 = 6;
/// A tag no Razor reader asks for, whose low byte does not end a spec list.
const UNKNOWN_TAG: u16 = 0xfff;
/// What is read at a time while looking for the footer.
const STEP: usize = 16 << 10;

/// One program's metadata, at `address`.
pub struct Metadata {
    pub address: u64,
    pub bytes: Vec<u8>,
}

fn uleb(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*at)?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
    }
    None
}

impl Metadata {
    /// The metadata of the program at `program`, or why there is none: 0 the program's memory is
    /// not in the snapshot, 1 no footer, 2 the metadata is not "sl00" of the footer's size.
    pub fn of(snapshot: &mut Snapshot, program: u64) -> io::Result<Result<Self, usize>> {
        let mut chunk = vec![0u8; STEP + FOOTER_BYTES];
        let mut offset = 0u64;
        while offset <= FOOTER_REACH {
            if !snapshot.read(program + offset, &mut chunk)? {
                return Ok(Err(0));
            }
            if let Some(found) = (0..STEP).step_by(8).find(|&at| &chunk[at..at + 8] == FOOTER_MAGIC) {
                let footer = program + offset + found as u64;
                let size = u32::from_le_bytes(chunk[found + 28..found + 32].try_into().expect("four bytes")) as usize;
                let address = footer - (size as u64).next_multiple_of(16);
                let mut bytes = vec![0u8; size];
                if size < 12 || !snapshot.read(address, &mut bytes)? || &bytes[..4] != METADATA_MAGIC || u32::from_le_bytes(bytes[8..12].try_into().expect("four bytes")) as usize != size {
                    return Ok(Err(2));
                }
                return Ok(Ok(Self { address, bytes }));
            }
            offset += STEP as u64;
        }
        Ok(Err(1))
    }

    /// Gives every UsageMask data block spec of every abbreviation the node tree uses a tag Razor
    /// does not know. Returns how many specs changed; `None` when the tree does not parse.
    pub fn hide_block_usage_masks(&mut self) -> Option<usize> {
        let root = u32::from_le_bytes(self.bytes[4..8].try_into().expect("four bytes")) as usize;
        let mut nodes = vec![root];
        let mut seen = HashSet::new();
        let mut abbreviations = HashSet::new();
        while let Some(node) = nodes.pop() {
            if node == 0 || !seen.insert(node) {
                continue;
            }
            let mut at = node;
            let abbreviation = uleb(&self.bytes, &mut at)? as usize;
            let mut specs = abbreviation;
            let flags = uleb(&self.bytes, &mut specs)? & 3;
            if flags & 1 != 0 {
                nodes.push(uleb(&self.bytes, &mut at)? as usize);
            }
            if flags & 2 != 0 {
                nodes.push(uleb(&self.bytes, &mut at)? as usize);
            }
            abbreviations.insert(specs);
        }
        let mut changed = 0;
        for mut spec in abbreviations {
            while *self.bytes.get(spec)? != 0 {
                let value = u16::from_le_bytes(self.bytes.get(spec..spec + 2)?.try_into().expect("two bytes"));
                if value & 0xfff == USAGE_MASK && value >> 12 == DATA_BLOCK {
                    self.bytes[spec..spec + 2].copy_from_slice(&(UNKNOWN_TAG | DATA_BLOCK << 12).to_le_bytes());
                    changed += 1;
                }
                spec += 2;
            }
        }
        Some(changed)
    }
}
