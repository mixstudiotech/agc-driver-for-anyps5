#![cfg(any(all(windows, feature = "wddm"), all(target_os = "linux", feature = "libdrm-amdgpu")))]
//! The device experiments of work package WP0 (PLAN.html §18). They decide the shape of the
//! no-record design, so each prints its data and a one-line conclusion and fails only when the
//! harness itself breaks, never because the answer is negative.
//!
//! Run on mix, one at a time: `wp0_experiments-<hash>.exe --ignored --nocapture --test-threads=1
//! --exact <name>`. Every submission stays far below the two-second Windows GPU timeout.

mod cb;
mod draw;
#[cfg(windows)]
#[path = "../support/mapped_section.rs"]
mod mapped_section;
mod harness;
mod hole;
mod merge;
mod preamble;
mod pred;
mod probe_targets;
mod restore;
mod rewind;
mod shadow;
#[path = "shaders_words.rs"]
mod shaders_words;

pub use harness::Gpu;
