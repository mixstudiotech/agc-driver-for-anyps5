//! The game's command buffer as an encoder writes into it (PLAN.html §4.1 CbCursor).

use crate::agc::{CommandBuffer, Writer};
use crate::Result;

/// One record call's view of the game's `CommandBuffer`: packets go at its up cursor, and when the
/// buffer runs short the game's allocation callback grows it (the callback may itself record and
/// submit, as on the console). Every bit of state stays in the game's object.
pub struct CbCursor<'f> {
    buffer: *mut CommandBuffer,
    function: &'f str,
}

impl<'f> CbCursor<'f> {
    /// # Safety
    /// `buffer` is the live command buffer the record export `function` was given, and nothing
    /// else writes it during the call.
    pub unsafe fn new(buffer: *mut CommandBuffer, function: &'f str) -> Self {
        Self { buffer, function }
    }

    /// Takes `dwords` dwords at the up cursor for the encoder to fill; the cursor is already past
    /// them. Zero dwords (a command with no host form on this queue) take nothing and start at
    /// the up cursor.
    pub fn take(&mut self, dwords: u32) -> Result<&mut [u32]> {
        // SAFETY: `new`'s contract; `allocate` proved `dwords` free at the old up cursor and moved
        // the cursor past them, so the slice is the call's own.
        unsafe {
            let start = if dwords == 0 {
                (*self.buffer).cursor_up
            } else {
                Writer.allocate(self.buffer, dwords, self.function)?
            };
            Ok(std::slice::from_raw_parts_mut(start, dwords as usize))
        }
    }
}
