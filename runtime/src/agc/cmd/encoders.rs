//! The record path's process state (PLAN.html §4.1): the device constants and the table
//! converter, installed once the device has made the memory they name (WP3).

use super::patch::Patcher;
use super::tables::{TableConverter, TableMemory};
use super::{CommandEncoder, DeviceConstants};
use crate::gpu::agc::surface::RenderedImages;
use crate::{Error, Result};
use std::sync::OnceLock;

/// What the record exports encode and patch with. The constants and the table memory live as
/// long as the process; reads take no lock.
pub struct Encoders {
    tables: TableConverter<'static>,
}

static ENCODERS: OnceLock<Encoders> = OnceLock::new();

impl Encoders {
    /// Installs the process's constants, table copy memory and rendered image registry. A
    /// second call is an error.
    pub fn install(
        consts: &'static DeviceConstants,
        memory: &'static dyn TableMemory,
        rendered: &'static RenderedImages,
    ) -> Result<&'static Self> {
        let mut installed = false;
        let encoders = ENCODERS.get_or_init(|| {
            installed = true;
            let tables = TableConverter::new(consts, memory, rendered);
            #[cfg(all(feature = "wddm", target_os = "windows"))]
            let tables = if std::env::var("APS5_AGC_GFX12_LINEAR_RING").as_deref() == Ok("1") {
                tables.with_linear_ring()
            } else {
                tables
            };
            Self { tables }
        });
        if !installed {
            return Err(Error::invalid("the host PM4 encoders are already installed"));
        }
        Ok(encoders)
    }

    /// The installed encoders, or an error until a device has installed them.
    #[inline]
    pub fn get() -> Result<&'static Self> {
        ENCODERS.get().ok_or_else(Self::missing)
    }

    #[cold]
    fn missing() -> Error {
        Error::unsupported("the host PM4 encoders are not installed: no device is open")
    }

    pub fn encoder(&self) -> CommandEncoder<'_> {
        CommandEncoder::new(&self.tables).with_mip_stats_table(super::lod_stats::live_table())
    }

    pub fn patcher(&self) -> Patcher<'_> {
        Patcher::new(&self.tables)
    }

    pub fn tables(&self) -> &TableConverter<'static> {
        &self.tables
    }
}
