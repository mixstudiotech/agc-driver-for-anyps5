//! Surface layout tracking and GPU copy passes.

#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
mod model;
mod passes;
mod rendered;
mod targets;

#[cfg(any(all(feature = "wddm", target_os = "windows"), all(feature = "libdrm-amdgpu", target_os = "linux")))]
pub use model::Surfaces;
pub use passes::{clear_depth_plane, emit_memory_copy, emit_memory_fill, CopyKernel, PARAM_STRIDE};
pub use rendered::{Rendered, RenderedImages, TargetDcc};
pub(crate) use targets::TargetNotes;
