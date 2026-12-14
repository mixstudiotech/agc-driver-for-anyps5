//! Direct host PM4 recording (PLAN.html §4.1, §5–§8; decisions D72–D82).
//!
//! A record export encodes its call into host packets in the game's command buffer and returns;
//! the encoder keeps no per-command state. Each part is stateless apart from
//! the process constants ([`DeviceConstants`]) and the generated register tables:
//!
//! - [`packets::HostPackets`]: every command that is not a register write (§5.2);
//! - [`regs::RunWriter`]: register writes, one guest range as one host SET segment (§6.3), with
//!   [`regs::RegisterConverter`] applying `pm4_defs::host_map` and the pure hooks of [`hooks`];
//! - [`tables::TableConverter`]: indirect register tables (§8, D73);
//! - [`view::PacketView`] and [`patch::Patcher`]: the Patch exports on host packets (§5.3);
//! - [`encoder::CommandEncoder`]: one call from size to words, through the game's buffer.

mod consts;
mod cursor;
pub mod encoder;
mod encoders;
pub(crate) mod gfx12;
pub mod hooks;
pub mod lod_stats;
pub mod mesh;
pub mod packets;
pub mod patch;
pub mod regs;
pub mod tables;
pub mod view;

pub use consts::{CpParameter, DeviceConstants, DisplaySlot, HostGeneration, InterruptBlock, RESTORE_SLOT_DWORDS};
pub use cursor::CbCursor;
pub use encoder::CommandEncoder;
pub use encoders::Encoders;
