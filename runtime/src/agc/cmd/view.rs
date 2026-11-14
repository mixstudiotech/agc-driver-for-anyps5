//! Header and field access for direct host PM4 (PLAN §5.3).

use crate::amd::defs::PacketField;
use crate::gpu::agc::packet_dwords;
use crate::gpu::packets::SHADER_TYPE_COMPUTE;
use crate::Error;
use std::fmt;

pub const SCE_AGC_ERROR_PACKET_MISMATCH: i32 = 0x8a6c_000c_u32 as i32;

/// A patch can fail because its packet does not match or because an operand is invalid.
#[derive(Debug)]
pub enum PatchError {
    PacketMismatch,
    Operand(Error),
}

impl PatchError {
    /// The status returned by the patch export.
    pub fn code(&self) -> i32 {
        match self {
            Self::PacketMismatch => SCE_AGC_ERROR_PACKET_MISMATCH,
            Self::Operand(_) => crate::agc::abi::patch::INVALID,
        }
    }
}

impl From<Error> for PatchError {
    fn from(error: Error) -> Self {
        Self::Operand(error)
    }
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PacketMismatch => f.write_str("host PM4 packet does not match the patch"),
            Self::Operand(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for PatchError {}

pub type PatchResult<T> = Result<T, PatchError>;

/// A type-3 header, including the one-dword NOP form.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PacketHeader {
    raw: u32,
    dwords: usize,
}

impl PacketHeader {
    pub(super) const PREDICATE: u32 = 1;

    pub fn decode(raw: u32) -> PatchResult<Self> {
        let dwords = packet_dwords(raw).ok_or(PatchError::PacketMismatch)?;
        Ok(Self { raw, dwords })
    }

    /// Reads just the header at a packet address.
    ///
    /// # Safety
    /// A non-null, aligned address must point to a readable, initialized command dword.
    pub unsafe fn read(address: *const u32) -> PatchResult<Self> {
        if address.is_null() || !address.is_aligned() {
            return Err(PatchError::PacketMismatch);
        }
        // SAFETY: alignment checked above, and the caller guarantees a readable dword.
        Self::decode(unsafe { address.read() })
    }

    pub fn opcode(self) -> u32 {
        (self.raw >> 8) & 0xff
    }

    pub fn dwords(self) -> usize {
        self.dwords
    }

    pub fn predicated(self) -> bool {
        self.raw & Self::PREDICATE != 0
    }

    pub fn compute_shader(self) -> bool {
        self.raw & SHADER_TYPE_COMPUTE != 0
    }
}

/// The first packet in a bounded command span. Fields are named constants of the generated
/// `cp_gfx11`/`cp_gfx12` engine modules. Every access is bounded by the packet's own length.
pub struct PacketView<W> {
    words: W,
    header: PacketHeader,
}

impl<W: AsRef<[u32]>> PacketView<W> {
    pub fn new(words: W) -> PatchResult<Self> {
        let first = *words.as_ref().first().ok_or(PatchError::PacketMismatch)?;
        let header = PacketHeader::decode(first)?;
        if header.dwords() > words.as_ref().len() {
            return Err(PatchError::PacketMismatch);
        }
        Ok(Self { words, header })
    }

    pub fn header(&self) -> PacketHeader {
        self.header
    }

    pub fn words(&self) -> &[u32] {
        &self.words.as_ref()[..self.header.dwords()]
    }

    pub fn expect(&self, opcode: u32, dwords: u32) -> PatchResult<()> {
        if self.header.opcode() == opcode && self.header.dwords() == dwords as usize {
            Ok(())
        } else {
            Err(PatchError::PacketMismatch)
        }
    }

    pub fn field(&self, field: PacketField) -> PatchResult<u32> {
        let word = self
            .words()
            .get(field.dword as usize)
            .ok_or(PatchError::PacketMismatch)?;
        Ok(field.field.get(*word))
    }
}

impl<W: AsRef<[u32]> + AsMut<[u32]>> PacketView<W> {
    pub(super) fn words_mut(&mut self) -> &mut [u32] {
        &mut self.words.as_mut()[..self.header.dwords()]
    }

    pub fn set_field(&mut self, field: PacketField, value: u32) -> PatchResult<()> {
        if field.dword == 0 {
            return Err(PatchError::PacketMismatch);
        }
        let word = self
            .words_mut()
            .get_mut(field.dword as usize)
            .ok_or(PatchError::PacketMismatch)?;
        if value > field.field.get(u32::MAX) {
            return Err(Error::invalid("patch value exceeds the host PM4 field").into());
        }
        *word = field.field.set(*word, value);
        Ok(())
    }
}

/// The low and high fields of an address or other two-dword operand. The low field's shift
/// gives the alignment, and the high field's width gives the supported address size.
#[derive(Clone, Copy)]
pub(super) struct AddressFields(pub PacketField, pub PacketField);

impl AddressFields {
    pub fn get(self, words: &[u32]) -> u64 {
        u64::from(self.0.get(words) << self.0.field.shift) | (u64::from(self.1.get(words)) << 32)
    }

    pub fn check(self, address: u64) -> crate::Result<()> {
        let mask = u64::from(self.0.field.mask()) | (u64::from(self.1.field.get(u32::MAX)) << 32);
        if address & !mask != 0 {
            return Err(Error::invalid(
                "misaligned or out-of-range host PM4 address",
            ));
        }
        Ok(())
    }

    pub fn set(self, words: &mut [u32], address: u64) -> crate::Result<()> {
        self.check(address)?;
        self.0.set(words, (address as u32) >> self.0.field.shift);
        self.1.set(words, (address >> 32) as u32);
        Ok(())
    }
}
