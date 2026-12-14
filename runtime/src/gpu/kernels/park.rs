//! The park kernel (D135): one wave that keeps a compute queue running while the driver cannot
//! submit, so that the compute engine always has an active queue (B106), and that ends by itself
//! after a time limit, so that it never outlives the process. As it ends it writes its ticket to
//! the word after the CPU's, which the queue's CP waits for. The gfx1013 words (`park_words.rs`)
//! are assembled from `park.s` and translated for the host like guest shaders.

pub use super::park_words::WORDS;

use crate::Result;

/// COMPUTE_PGM_RSRC1: 4 VGPRs (one granule), 16 SGPRs, FLOAT_MODE 0xc0.
pub const PGM_RSRC1: u32 = 0x000c_0000 | (1 << 6);
/// COMPUTE_PGM_RSRC2: four user SGPRs (the CPU's word, with the done word after it, the ticket,
/// the time limit).
pub const PGM_RSRC2: u32 = 4 << 1;
/// The ticks of `s_memrealtime` in a second: the 100 MHz reference clock.
pub const TICKS_PER_SECOND: u64 = 100_000_000;

/// The kernel translated for `target`.
pub fn compile(target: shader::TargetIsa) -> Result<shader::ShaderArtifact> {
    let interface = shader::ShaderInterface {
        guest_pgm_rsrc1: Some(PGM_RSRC1),
        guest_pgm_rsrc2: Some(PGM_RSRC2),
        ..shader::ShaderInterface::default()
    };
    shader::Compiler::new(target)
        .compile_with_interface(&WORDS, shader::CompileOptions::new(target, shader::ShaderStage::Compute, 64), &interface)
        .map_err(|e| crate::Error::invalid(format!("park kernel: {e}")))
}

#[cfg(test)]
#[path = "../../../tests/unit/gpu/kernels/park.rs"]
mod tests;
