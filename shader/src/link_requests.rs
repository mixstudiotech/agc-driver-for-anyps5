//! Calls into code a translation does not hold.
//!
//! A program can call a subroutine whose address the title gives it when it runs: in user data,
//! or computed from it (a kernel that takes the function fetching its vertices as a pointer).
//! A translation is made when the shader object is, before any such address exists, so the call
//! reaches the dispatch stub ([`crate::lowering`]) with a target its table does not map. With a
//! link cell ([`crate::ShaderInterface::link_cell`]) the miss stub then stores the target into
//! the cell and marks the table pending before the wave ends, and the runtime reads which code
//! the program needs linked.
//!
//! The table is [`HEADER_BYTES`] of header, the pending word first, and one [`CELL_BYTES`] cell
//! per program that has one.

/// Bytes of the table before its cells.
pub const HEADER_BYTES: u32 = 16;
/// The word a wave sets to 1 after it stored a request; the runtime clears it before it reads
/// the cells.
pub const PENDING_OFFSET: u32 = 0;
/// Bytes of a cell.
pub const CELL_BYTES: u32 = 16;
/// The guest address the program jumped to (two dwords), in a cell.
pub const CELL_TARGET: u32 = 0;
/// Set to [`REQUESTED`] with the target; the runtime clears it when it has read the cell.
pub const CELL_STATE: u32 = 8;
pub const REQUESTED: u32 = 1;

/// A program's link cell.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct LinkCell {
    /// GPU address of the table.
    pub table: u64,
    /// The cell's byte offset in the table.
    pub offset: u32,
}
