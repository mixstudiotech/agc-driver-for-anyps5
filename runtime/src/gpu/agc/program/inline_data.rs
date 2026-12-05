use crate::agc::guest::GuestMemoryReader;
use crate::gpu::agc::arena::Bump;
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::sync::atomic::{fence, Ordering};

struct Blob {
    words: Box<[u32]>,
    host_address: u64,
}

#[derive(Default)]
pub(super) struct InlineCopies {
    blobs: BTreeMap<u64, Vec<Blob>>,
}

impl InlineCopies {
    pub(super) fn needed(address: u64, bytes: u32, reads: &[[u32; 4]]) -> bool {
        let window = crate::backend::va::GUEST_WINDOW_BASE;
        if address >= window || bytes == 0 {
            return false;
        }
        let captured = shader::InlineData {
            guest_address: address,
            host_address: address,
            bytes,
            read_only: false,
        };
        reads.iter().any(|&words| {
            let base = u64::from(words[0]) | (u64::from(words[1] & 0xffff) << 32);
            base < window && captured.buffer_descriptor(words).is_some()
        })
    }

    pub(super) fn capture(
        &mut self,
        arena: &Bump,
        memory: &dyn GuestMemoryReader,
        address: u64,
        bytes: u32,
    ) -> Result<shader::InlineData> {
        if address == 0
            || address % 4 != 0
            || bytes == 0
            || bytes % 4 != 0
            || address.checked_add(u64::from(bytes)).is_none()
        {
            return Err(Error::invalid("invalid inline shader data range"));
        }
        let words = memory.read_words(address, bytes as usize / 4)?;
        if words.len() != bytes as usize / 4 {
            return Err(Error::invalid("truncated inline shader data"));
        }
        let copies = self
            .blobs
            .entry(shader::cache::hash_words(&words))
            .or_default();
        let host_address =
            if let Some(blob) = copies.iter().find(|blob| blob.words.as_ref() == words) {
                blob.host_address
            } else {
                let host_address = arena.put(&words, 256)?;
                fence(Ordering::SeqCst);
                copies.push(Blob {
                    words: words.into_boxed_slice(),
                    host_address,
                });
                host_address
            };
        Ok(shader::InlineData {
            guest_address: address,
            host_address,
            bytes,
            read_only: memory.read_only(address, u64::from(bytes)),
        })
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/gpu/agc/program_inline.rs"]
mod tests;
