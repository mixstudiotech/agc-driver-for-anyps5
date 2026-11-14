//! Runtime-owned GPU programs (`FINAL-REPORT.md` §5): gfx1013 code generated and assembled by
//! `driver/tools/kernels`, kept beside its assembly and translated for the host like guest shaders.

pub mod clear_resolve;
mod clear_resolve_words;
pub mod element_copy;
mod element_copy_words;
pub mod park;
mod park_words;
