//! WP3 state checks for mix. Run one ignored test at a time.

#![cfg(all(windows, feature = "wddm"))]

mod draw;
mod harness;
mod state;

#[allow(dead_code)]
#[path = "../wp0_experiments/shaders_words.rs"]
mod shaders;
