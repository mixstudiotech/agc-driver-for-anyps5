//! The clear-resolve kernel (PLAN §13.3): the clears a title left in a render target's
//! compression metadata, moved into the pixels when the target is bound. The host renders
//! without DCC and HTILE, so a clear code in the guest's metadata is a clear that has not
//! reached the pixels yet; `clear_resolve.cl` describes what a thread does with one record.
//!
//! The kernel is host code (`clear_resolve_words.rs`, built from the OpenCL source by
//! `build_clear_resolve.py`), not a guest program: it runs from the title's own command stream,
//! between the packets [`crate::gpu::agc::shadow::RegisterShadow::driver_dispatch`] gives.

use super::clear_resolve_words as words;

/// Threads of a thread group, along x.
pub const GROUP_THREADS: u32 = 64;
/// Targets one run takes: eight colour targets and the depth target.
pub const TARGETS: usize = 9;
/// Clear codes a target can have pixels for.
pub const PATTERNS: usize = 8;
/// Bytes of a metadata record: what one thread reads.
pub const RECORD_BYTES: u32 = 16;

/// One render target of a run, as the kernel reads it. Spans are counted in dwords.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Target {
    /// The GPU addresses of the metadata, the pixels and the stencil plane (0: none to clear).
    pub metadata: u64,
    pub pixels: u64,
    pub stencil: u64,
    /// Records the metadata certainly has; each gets a thread.
    pub records: u32,
    /// Spans the pixels have. Record `k` stands for spans `k`, `k + records` and so on: after a
    /// title's fill every record is in the same state.
    pub spans: u32,
    /// Dwords of pixels in a span.
    pub span: u32,
    /// Bits of a record's first dword that are zero in every clear code.
    pub clear_mask: u32,
    /// The pattern of a clear code is three bits of the dword from this one.
    pub pattern_shift: u32,
    /// One bit for every entry of `patterns` that holds pixels.
    pub patterns_valid: u32,
    /// The code of a tile that holds one plane of constant depth, 0 when the target has none.
    pub plane: u32,
    /// ORed into every dword of a record whose pixels have been filled.
    pub resolved: u32,
    /// Bits that are zero while a record's stencil is cleared, and what marks it filled.
    pub stencil_mask: u32,
    pub stencil_resolved: u32,
    pub stencil_spans: u32,
    pub stencil_span: u32,
    /// The stencil clear value in each of the four bytes.
    pub stencil_value: u32,
    /// Sixteen bytes of pixels for each clear code.
    pub patterns: [[u32; 4]; PATTERNS],
}

impl Target {
    pub const DWORDS: usize = 52;

    /// Threads the target takes in a dispatch: its records in whole groups, so that a wave
    /// belongs to one target.
    fn threads(&self) -> u32 {
        self.records.next_multiple_of(GROUP_THREADS)
    }

    /// The target `words` describe; its place in the dispatch is not part of it.
    fn from_words(words: &[u32]) -> Self {
        let address = |at: usize| u64::from(words[at]) | u64::from(words[at + 1]) << 32;
        let mut patterns = [[0; 4]; PATTERNS];
        for (pattern, held) in patterns.iter_mut().zip(words[20..].chunks_exact(4)) {
            pattern.copy_from_slice(held);
        }
        Self {
            metadata: address(0), pixels: address(2), stencil: address(4), records: words[7], spans: words[8], span: words[9], clear_mask: words[10],
            pattern_shift: words[11], patterns_valid: words[12], plane: words[13], resolved: words[14], stencil_mask: words[15],
            stencil_resolved: words[16], stencil_spans: words[17], stencil_span: words[18], stencil_value: words[19], patterns,
        }
    }

    fn words(&self, first: u32) -> [u32; Self::DWORDS] {
        let mut words = [0; Self::DWORDS];
        let halves = |address: u64| [address as u32, (address >> 32) as u32];
        let scalars = [
            first, self.records, self.spans, self.span, self.clear_mask, self.pattern_shift, self.patterns_valid, self.plane, self.resolved,
            self.stencil_mask, self.stencil_resolved, self.stencil_spans, self.stencil_span, self.stencil_value,
        ];
        let fields = [self.metadata, self.pixels, self.stencil].into_iter().flat_map(halves).chain(scalars).chain(self.patterns.into_iter().flatten());
        for (word, field) in words.iter_mut().zip(fields) {
            *word = field;
        }
        words
    }
}

/// The arguments of one run: the targets a register table binds.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Arguments {
    count: usize,
    targets: [Target; TARGETS],
}

impl Arguments {
    /// The count, a reserved dword and the targets.
    pub const DWORDS: usize = 2 + TARGETS * Target::DWORDS;

    /// Adds a target with records to read. Returns whether there was room.
    pub fn push(&mut self, target: Target) -> bool {
        if target.records == 0 || target.span == 0 {
            return true;
        }
        let Some(slot) = self.targets.get_mut(self.count) else { return false };
        *slot = target;
        self.count += 1;
        true
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The arguments `words` hold ([`Self::words`]).
    pub fn from_words(words: &[u32; Self::DWORDS]) -> Self {
        let mut arguments = Self::default();
        for target in words[2..].chunks_exact(Target::DWORDS).take(words[0] as usize) {
            arguments.push(Target::from_words(target));
        }
        arguments
    }

    /// These targets with those of `newer`: a target of the same metadata takes the place of
    /// the one held, others follow while there is room.
    pub fn merged(mut self, newer: &Self) -> Self {
        for target in newer.targets() {
            match self.targets[..self.count].iter_mut().find(|held| held.metadata == target.metadata) {
                Some(held) => *held = *target,
                None => {
                    self.push(*target);
                }
            }
        }
        self
    }

    pub fn targets(&self) -> &[Target] {
        &self.targets[..self.count]
    }

    /// Thread groups of the dispatch.
    pub fn groups(&self) -> u32 {
        self.targets().iter().map(Target::threads).sum::<u32>() / GROUP_THREADS
    }

    pub fn words(&self) -> [u32; Self::DWORDS] {
        let mut words = [0; Self::DWORDS];
        words[0] = self.count as u32;
        let mut first = 0;
        for (target, out) in self.targets().iter().zip(words[2..].chunks_exact_mut(Target::DWORDS)) {
            out.copy_from_slice(&target.words(first));
            first += target.threads();
        }
        words
    }
}

/// The kernel as one host runs it.
#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    pub code: &'static [u32],
    /// COMPUTE_PGM_RSRC1, RSRC2 and RSRC3.
    pub rsrc: [u32; 3],
    /// The first of the two user data registers that hold the address of a cell with the
    /// arguments' address in it.
    pub argument: u32,
    /// Waves of 32 lanes (`CS_W32_EN`) rather than 64.
    pub wave32: bool,
}

impl Kernel {
    pub fn of(gfx12: bool) -> Self {
        if gfx12 {
            Self { code: words::GFX12, rsrc: words::GFX12_RSRC, argument: words::GFX12_ARGUMENT, wave32: words::GFX12_WAVE32 }
        } else {
            Self { code: words::GFX115, rsrc: words::GFX115_RSRC, argument: words::GFX115_ARGUMENT, wave32: words::GFX115_WAVE32 }
        }
    }

    /// The code followed by what the instruction prefetch may read past its end, as the
    /// translator pads a guest program.
    pub fn code_bytes(&self) -> Vec<u8> {
        const LINE_DWORDS: usize = 16;
        let padded = self.code.len().next_multiple_of(LINE_DWORDS) + shader::encode::PREFETCH_PADDING_LINES * LINE_DWORDS;
        let padding = std::iter::repeat_n(shader::encode::S_CODE_END, padded - self.code.len());
        self.code.iter().copied().chain(padding).flat_map(u32::to_le_bytes).collect()
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/gpu/kernels/clear_resolve.rs"]
mod tests;
