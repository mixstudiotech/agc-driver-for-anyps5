//! The host's ray unit against the gfx1013 reference model, both run on the GPU with the same
//! nodes and rays.

#[cfg(all(windows, feature = "wddm"))]
mod gpu;
#[cfg(all(windows, feature = "wddm"))]
mod kernels;
#[cfg(all(windows, feature = "wddm"))]
mod gfx12;
