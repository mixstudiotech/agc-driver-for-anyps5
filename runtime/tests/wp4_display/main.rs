#![cfg(all(windows, feature = "wddm"))]
//! WP4's display, event and memory paths on the real WDDM device (PLAN §§11–12).

mod display;
mod acquire;
mod dma_limits;
mod events;
mod harness;
mod memory;
mod release;
mod video_out;
mod warm;
