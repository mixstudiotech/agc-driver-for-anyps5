#![cfg(all(target_os = "linux", feature = "libdrm-amdgpu"))]
//! Device experiments of the amdgpu (DRM) backend on mix's Ubuntu (Radeon 8060S, gfx1151). They
//! decide how the Linux backend holds guest memory, so each prints its data and a one-line
//! conclusion. Run them one at a time:
//! `cargo test -p runtime --features libdrm-amdgpu --test linux_amdgpu -- --ignored --nocapture
//! --test-threads=1 --exact <name>`.

mod guest_window;
mod import_cost;
mod same_address;
mod submit_cost;
