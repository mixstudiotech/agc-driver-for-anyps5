//! What a guest window keeps track of, the same on every backend: the bindings of physical
//! backings at guest addresses and the pieces of the mirror they alias. The backends' guest
//! windows (`wddm::GuestWindow`, `libdrm_amdgpu::GuestWindow`) only map what this decides, each
//! with its own kernel's VA calls.

use crate::backend::va::{GUEST_PAGE_BYTES, IMPORT_WINDOW_BYTES};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};

/// `bytes` of backing `backing` from `offset`, bound at a guest address.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BackingBinding {
    pub bytes: u64,
    pub backing: u64,
    pub offset: u64,
}

/// The bindings by guest address. They never overlap one another.
#[derive(Default)]
pub struct Bindings(BTreeMap<u64, BackingBinding>);

impl Deref for Bindings {
    type Target = BTreeMap<u64, BackingBinding>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for Bindings {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Bindings {
    /// The bindings that overlap `[guest, end)`, in address order. Only the last one starting
    /// below `guest` can reach into the range: O(log n + overlapping), not the bindings below
    /// `end`.
    pub fn over(&self, guest: u64, end: u64) -> impl Iterator<Item = (u64, BackingBinding)> + '_ {
        let first = self.0.range(..guest).next_back().filter(|(&start, binding)| start + binding.bytes > guest).map_or(guest, |(&start, _)| start);
        self.0.range(first..end).filter(move |(&start, binding)| start + binding.bytes > guest).map(|(&start, &binding)| (start, binding))
    }

    /// Cuts the binding that straddles `at` into two that meet there, each mapping what it did.
    pub fn split(&mut self, at: u64) {
        let Some((&start, &binding)) = self.0.range(..at).next_back() else { return };
        if start + binding.bytes <= at {
            return;
        }
        let head = at - start;
        self.0.insert(start, BackingBinding { bytes: head, ..binding });
        self.0.insert(at, BackingBinding { bytes: binding.bytes - head, backing: binding.backing, offset: binding.offset + head });
    }

    /// The physical backings the bindings of `[guest, guest + bytes)` map, each once.
    pub fn backings(&self, guest: u64, bytes: u64) -> Vec<u64> {
        let mut ids: Vec<u64> = self.over(guest, guest.saturating_add(bytes)).map(|(_, binding)| binding.backing).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// `[guest, guest + bytes)` is whole guest pages inside one import window of the window
    /// `[base, end)` and overlaps no binding.
    pub fn check_import(&self, base: u64, end: u64, guest: u64, bytes: u64) -> Result<()> {
        let window = guest & !(IMPORT_WINDOW_BYTES - 1);
        let stop = guest.saturating_add(bytes);
        if bytes == 0 || guest % GUEST_PAGE_BYTES != 0 || bytes % GUEST_PAGE_BYTES != 0 || stop > window + IMPORT_WINDOW_BYTES || guest < base || stop > end {
            return Err(Error::invalid(format!(
                "guest import 0x{guest:x}+0x{bytes:x} is not whole 16 KiB pages inside one 8 MiB window of 0x{base:x}..0x{end:x}"
            )));
        }
        if self.0.range(..stop).next_back().is_some_and(|(&start, binding)| start + binding.bytes > guest) {
            return Err(Error::invalid("guest import overlaps an existing physical binding"));
        }
        Ok(())
    }
}

/// A piece of the mirror and what maps there.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MirrorPiece {
    /// `bytes` from guest address `guest` alias backing `backing` from `offset` into it.
    Alias { guest: u64, bytes: u64, backing: u64, offset: u64 },
    /// No binding: the zero page.
    Unbound { guest: u64, bytes: u64 },
}

impl MirrorPiece {
    /// The mirror of `[guest, guest + bytes)` in address order, without the runs of driver
    /// memory in `private` (each `run_bytes` long): the aliases of `bindings`, and the parts no
    /// binding covers.
    pub fn cover<R>(bindings: &BTreeMap<u64, BackingBinding>, private: &BTreeMap<u64, R>, run_bytes: impl Fn(&R) -> u64, guest: u64, bytes: u64) -> Vec<Self> {
        let end = guest + bytes;
        let mut pieces = Vec::new();
        // `[from, to)`, cut around driver memory; `alias` is the backing and the offset at `from`.
        let mut push = |from: u64, to: u64, alias: Option<(u64, u64)>| {
            let piece = |at: u64, stop: u64| match alias {
                Some((backing, offset)) => Self::Alias { guest: at, bytes: stop - at, backing, offset: offset + (at - from) },
                None => Self::Unbound { guest: at, bytes: stop - at },
            };
            let mut at = from;
            let lower = private.range(..=at).next_back().map_or(at, |(&start, _)| start);
            for (&start, run) in private.range(lower..to) {
                let stop = start + run_bytes(run);
                if stop <= at {
                    continue;
                }
                if start > at {
                    pieces.push(piece(at, start));
                }
                at = stop.min(to);
            }
            if at < to {
                pieces.push(piece(at, to));
            }
        };
        let first = bindings.range(..=guest).next_back().map_or(guest, |(&start, _)| start);
        let mut cursor = guest;
        for (&start, binding) in bindings.range(first..end).filter(|(&start, binding)| start + binding.bytes > guest) {
            let (from, to) = (start.max(guest), (start + binding.bytes).min(end));
            if from > cursor {
                push(cursor, from, None);
            }
            push(from, to, Some((binding.backing, binding.offset + (from - start))));
            cursor = to;
        }
        if cursor < end {
            push(cursor, end, None);
        }
        pieces
    }
}
