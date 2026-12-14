//! Host GPU execution: PM4 for driver-owned work, queue preambles, and register shadowing.

pub mod agc;
pub mod kernels;
pub mod packets;
pub mod regs;
pub mod state_block;
pub mod target;
