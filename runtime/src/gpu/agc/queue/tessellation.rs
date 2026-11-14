//! The tessellation ring configuration installed by a successful hardware submission.

use crate::agc::driver::TessellationRings;
use crate::Result;

#[derive(Default)]
pub struct TessellationState {
    installed: Option<TessellationRings>,
}

impl TessellationState {
    pub fn needs(&self, rings: TessellationRings) -> bool {
        self.installed != Some(rings)
    }

    /// Residency or queue admission may defer a batch. Only a successful queue operation
    /// makes its register writes part of the graphics queue's installed state.
    pub fn submit(
        &mut self,
        rings: TessellationRings,
        submit: impl FnOnce() -> Result<u64>,
    ) -> Result<u64> {
        let serial = submit()?;
        self.installed = Some(rings);
        Ok(serial)
    }
}
