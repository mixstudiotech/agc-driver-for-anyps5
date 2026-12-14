//! Materialize a full Z32 clear in a sealed graphics prefix. The host no
//! longer interprets guest HTILE. A full clear requires all three pieces:
//! the original DRT, its still-current converted table and a proven uniform
//! fill of its complete metadata allocation. No address inference.
use super::{DepthBinding, DepthTarget};
use crate::agc::ShaderRegister;
use crate::backend::va;
use crate::gpu::{agc::surface, packets::PacketStream};
use crate::residency::GuestRange;
use crate::{Error, Result};
use std::{collections::BTreeMap, sync::RwLock};

type Drt = [ShaderRegister; 17];

#[derive(Clone, Copy)]
struct Entry {
    first: usize,
    guest: Drt,
    host: Drt,
}

/// Only the opt-in StateBuffer path keeps these registrations. The device
/// thread releases the read lock before checking the live allocations.
#[derive(Default)]
pub struct Registry(RwLock<BTreeMap<u64, Entry>>);

pub(crate) fn capture(tail: &[ShaderRegister]) -> Option<(usize, Drt)> {
    let mut candidates = tail
        .windows(17)
        .enumerate()
        .filter(|(_, w)| ShaderRegister::register_offset(w[0].offset) == 0x10);
    let (at, words) = candidates.next()?;
    if candidates.next().is_some() {
        return None;
    }
    Some((at, words.try_into().ok()?))
}

impl Registry {
    /// Called before publishing the new LOAD count. Discard entries on
    /// first use of a recycled StateBuffer chunk.
    pub(crate) fn publish(
        &self,
        address: u64,
        first: usize,
        original: Option<(usize, Drt)>,
        converted: &[ShaderRegister],
    ) {
        if first != 0 && original.is_none() {
            return;
        }
        let mut entries = self
            .0
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if first == 0 {
            entries.remove(&address);
        }
        if let Some((offset, guest)) = original {
            let host = converted[offset..offset + 17].try_into().unwrap();
            if entries.len() >= 4096 {
                entries.clear();
            }
            entries.insert(
                address,
                Entry {
                    first: first + offset,
                    guest,
                    host,
                },
            );
        }
    }

    pub(crate) fn lookup(&self, prefix: &Prefix, table: &[u32], generation: u64) -> Option<Clear> {
        let entry = *self
            .0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&prefix.table.address)?;
        prefix.resolve(&entry.guest, &entry.host, entry.first, table, generation)
    }
}

/// Match the complete 64-lane, 16-byte-stride fill program, including
/// termination. The first instruction computes group * 64 + lane. Each
/// following move takes one component from s4..7 and the store uses s0..3.
pub(crate) fn uniform_fill(code: &[u32]) -> bool {
    code == [
        0xd7460004, 0x04010c08, 0x7e000204, 0x7e020205, 0x7e040206, 0x7e060207, 0xe01c2000,
        0x80000004, 0xbf810000,
    ]
}

struct Fill {
    destination: GuestRange,
    record: [u32; 4],
}

fn fill(p: &[u32], program: u64) -> Option<Fill> {
    // The SETs here are the converted ABI of the toolkit fill, not an
    // arbitrary compute invocation with a coincidentally identical pattern.
    if program == 0
        || program & 255 != 0
        || program >= 1 << 48
        || p.len() != 45
        || p[..2] != [0xc0087600, 0x240]
        || p[3] >> 16 != 16
        || p[4] == 0
        || p[5] != 0x4bfac
        || p[10..]
            != [
                0xc0017600,
                0x20c,
                (program >> 8) as u32,
                0xc0017600,
                0x20d,
                (program >> 40) as u32,
                0xc0011000,
                0,
                0,
                0xc0011000,
                0,
                0,
                0xc0017600,
                0x212,
                0x400c0001,
                0xc0017600,
                0x213,
                0x90,
                0xc0011000,
                0,
                0,
                0xc0017600,
                0x207,
                64,
                0xc0017600,
                0x208,
                1,
                0xc0017600,
                0x209,
                1,
                0xc0031502,
                p[4],
                1,
                1,
                0x61,
            ]
    {
        return None;
    }
    let address = u64::from(p[2]) | u64::from(p[3] & 0xffff) << 32;
    let destination = GuestRange::new(address, u64::from(p[4]) * 16);
    if address < va::GUEST_WINDOW_BASE || address % 16 != 0 || destination.end() > va::GUEST_END {
        return None;
    }
    Some(Fill {
        destination,
        record: p[6..10].try_into().ok()?,
    })
}

/// One leading display wait, a color fill, a metadata fill, CS completion
/// and invalidate, then the first context LOAD. No conditional commands.
pub struct Prefix {
    pub table: GuestRange,
    commands: GuestRange,
    color: Fill,
    meta: Fill,
}

impl Prefix {
    pub const END: usize = 109;
    pub const WORDS: usize = Self::END + 5;

    pub fn decode(address: u64, dwords: u32, p: &[u32], program: u64) -> Option<Self> {
        let commands = GuestRange::new(address, u64::from(dwords) * 4);
        if p.len() != Self::WORDS
            || dwords < Self::WORDS as u32
            || address % 4 != 0
            || address < va::GUEST_WINDOW_BASE
            || address >= va::GUEST_END
            || commands.end() > va::GUEST_END
            || p[..2] != [0xc0079300, 0x13]
            || p[2] & 7 != 0
            || p[3] > 0xffff
            || p[4..9] != [0, 0, u32::MAX, u32::MAX, 10]
            || p[99..110]
                != [
                    0xc0004600,
                    0x407,
                    0xc0065800,
                    0,
                    u32::MAX,
                    0xffffff,
                    0,
                    0,
                    10,
                    0x100,
                    0xc0039f00,
                ]
            || p[110] & 3 != 0
            || p[111] > 0xff
            || p[112] != 0x80000000
            || !(17..=0x3fff).contains(&p[113])
        {
            return None;
        }
        let table = GuestRange::new(
            u64::from(p[110]) | u64::from(p[111]) << 32,
            u64::from(p[113]) * 8,
        );
        if table.address < va::GUEST_WINDOW_BASE || table.end() > va::GUEST_END {
            return None;
        }
        let color = fill(&p[9..54], program)?;
        let meta = fill(&p[54..99], program)?;
        Some(Self {
            commands,
            table,
            color,
            meta,
        })
    }

    pub fn resolve(
        &self,
        guest: &Drt,
        converted: &Drt,
        first: usize,
        live: &[u32],
        generation: u64,
    ) -> Option<Clear> {
        if live.len() as u64 * 4 != self.table.bytes || first > live.len() / 2 {
            return None;
        }
        let bound = live.get(first * 2..first * 2 + 34)?;
        if !converted
            .iter()
            .flat_map(|r| [r.offset, r.value])
            .eq(bound.iter().copied())
        {
            return None;
        }
        // A later base, format or extent write overrides this description.
        if live[first * 2 + 34..]
            .chunks_exact(2)
            .any(|pair| matches!(pair[0], 1 | 5..=15))
        {
            return None;
        }
        let target = DepthTarget::decode(guest, generation)?;
        let binding = target.binding;
        if binding.depth.end() > va::GUEST_END || binding.htile.end() > va::GUEST_END {
            return None;
        }
        if target
            .materialize(binding, self.meta.destination, self.meta.record)
            .is_none()
        {
            return None;
        }
        let ranges = [
            self.commands,
            self.table,
            self.color.destination,
            binding.depth,
            binding.htile,
        ];
        for (i, r) in ranges.iter().enumerate() {
            if ranges[..i]
                .iter()
                .any(|other| r.intersection(*other).is_some())
            {
                return None;
            }
        }
        Some(Clear {
            binding,
            bits: target.clear.to_bits(),
        })
    }
}

/// The checked 64 KiB layout covers exactly the same padded allocation in
/// the guest and host. A uniform D32 bit pattern is invariant under tiling.
pub struct Clear {
    pub binding: DepthBinding,
    bits: u32,
}

impl Clear {
    pub fn packets(&self, live: DepthBinding) -> Result<Vec<u32>> {
        if self.binding != live {
            return Err(Error::invalid("depth clear binding changed"));
        }
        let mut stream = PacketStream::new();
        surface::clear_depth_plane(
            &mut stream,
            va::mirror(live.depth.address),
            live.depth.bytes,
            self.bits,
        )?;
        Ok(stream.into_words())
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/agc/cmd/htile_direct.rs"]
mod tests;
