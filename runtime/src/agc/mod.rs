//! The Agc modules (`libSceAgc`, `libSceAgcDriver` and the rest) implemented in the runtime.
//!
//! A record export encodes its command as host PM4 into the game's command buffer and keeps
//! nothing ([`cmd`], PLAN §5). The title links against [`shell`] modules whose exports forward
//! here; [`nid`] names them.

use crate::{Error, Result};
use std::ffi::c_void;

pub mod abi;
pub mod cache;
pub mod cmd;
pub mod defaults_data;
pub mod diag;
pub mod driver;
pub mod exports;
pub mod guest;
pub mod nid;
pub mod shell;
pub mod shell_elf;

pub mod target;
pub(crate) mod trinity;
pub mod workloads;

/// The title's allocation callback: grows `buffer` to hold at least `dwords` more dwords.
pub type Grow = unsafe extern "sysv64" fn(buffer: *mut CommandBuffer, dwords: u32, user: *mut c_void) -> bool;

/// `CommandBuffer` (AnyPS5 `SceTypes.hpp`): packets go up from `cursor_up`; `cursor_down` (or
/// `top` when null) bounds them; `reserved_dw` dwords stay free for the library.
#[repr(C)]
#[derive(Debug)]
pub struct CommandBuffer {
    pub bottom: *mut u32,
    pub top: *mut u32,
    pub cursor_up: *mut u32,
    pub cursor_down: *mut u32,
    pub callback: Option<Grow>,
    pub user_data: *mut c_void,
    pub reserved_dw: u32,
}

/// `ShaderRegister`: a register offset and its value.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ShaderRegister {
    pub offset: u32,
    pub value: u32,
}

impl ShaderRegister {
    /// The register number in a guest list entry. Bits 28..30 are packet index metadata,
    /// including the SDK's pre-init 0x10000000 placeholder. The C++ PM4 interpreter uses
    /// this same mask; other high bits remain invalid rather than wrapping to a register.
    pub const fn register_offset(encoded: u32) -> u32 {
        encoded & !0x7000_0000
    }
}

fn require(condition: bool, function: &str, reason: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::invalid(format!("{function}: {reason}")))
    }
}

/// A type-3 packet header of `count` dwords (the header included).
pub fn header(opcode: u32, count: u32, flags: u32) -> Result<u32> {
    require(
        (2..=0x4001).contains(&count) && opcode <= 0xff && flags <= 0xff,
        "Header",
        "invalid packet header",
    )?;
    Ok(0xc000_0000 | ((count - 2) << 16) | (opcode << 8) | flags)
}

/// Rejects `address` when null or not aligned to `alignment`.
pub fn check_address(address: u64, alignment: u64, function: &str) -> Result<()> {
    if address != 0 && address & (alignment - 1) == 0 {
        return Ok(());
    }
    Err(Error::invalid(format!(
        "{function}: null or misaligned address 0x{address:x}"
    )))
}

/// Rejects `value` with bits outside `mask`.
pub fn check_bits(value: u64, mask: u64, function: &str) -> Result<()> {
    if value & !mask == 0 {
        return Ok(());
    }
    Err(Error::invalid(format!(
        "{function}: reserved bits are set (value 0x{value:x}, allowed 0x{mask:x})"
    )))
}

/// Writes packets into title command buffers.
#[derive(Clone, Copy, Debug, Default)]
pub struct Writer;

impl Writer {
    /// Dwords free between the cursors, less the reserved ones.
    fn available(buffer: &CommandBuffer, function: &str) -> Result<u32> {
        let bottom = buffer.bottom as usize;
        let top = buffer.top as usize;
        let up = buffer.cursor_up as usize;
        let down = if buffer.cursor_down.is_null() {
            top
        } else {
            buffer.cursor_down as usize
        };
        require((bottom | top | up | down) & 3 == 0, function, "misaligned command buffer")?;
        require(
            bottom <= up && up <= down && down <= top,
            function,
            "invalid command buffer cursors",
        )?;
        require(bottom != 0 || top == 0, function, "null command buffer storage")?;
        let count = ((down - up) / 4) as u64;
        let reserved = u64::from(buffer.reserved_dw);
        if count <= reserved {
            return Ok(0);
        }
        u32::try_from(count - reserved)
            .map_err(|_| Error::invalid(format!("{function}: command buffer capacity overflow")))
    }

    /// Makes room for `count` dwords, through the title's callback when the buffer is short.
    ///
    /// # Safety
    /// `buffer` points to a live command buffer whose cursors bound memory the caller may write;
    /// its callback, when called, keeps that true.
    pub unsafe fn reserve(&self, buffer: *mut CommandBuffer, count: u32, function: &str) -> Result<()> {
        require(!buffer.is_null() && count != 0, function, "null command buffer or empty allocation")?;
        // SAFETY: the caller's contract.
        let current = unsafe { &*buffer };
        if Self::available(current, function)? >= count {
            return Ok(());
        }
        let callback = current.callback;
        require(callback.is_some(), function, "command buffer exhausted")?;
        let wanted = count.checked_add(current.reserved_dw);
        require(wanted.is_some(), function, "command buffer allocation overflow")?;
        let user = current.user_data;
        let capture = diag::Callback::enter(buffer, current, wanted.unwrap(), function);
        // SAFETY: the title's callback with its own buffer and user data, as the console
        // library calls it.
        let grown = unsafe { callback.unwrap()(buffer, wanted.unwrap(), user) };
        unsafe { diag::Callback::exit(capture, buffer, grown) };
        if !grown {
            // SAFETY: the callback left a live command buffer behind.
            let after = unsafe { &*buffer };
            return Err(Error::invalid(format!(
                "{function}: command buffer allocation callback failed: {count} dwords wanted, buffer {:p}..{:p}, up cursor {:p}, down cursor {:p}, {} reserved",
                after.bottom, after.top, after.cursor_up, after.cursor_down, after.reserved_dw
            )));
        }
        // SAFETY: the callback left a live command buffer behind.
        let after = unsafe { &*buffer };
        require(
            Self::available(after, function)? >= count,
            function,
            "command buffer allocation callback returned insufficient space",
        )
    }

    /// Takes `count` dwords at the up cursor and returns where they start.
    ///
    /// # Safety
    /// As [`Self::reserve`].
    pub unsafe fn allocate(&self, buffer: *mut CommandBuffer, count: u32, function: &str) -> Result<*mut u32> {
        // SAFETY: the caller's contract.
        unsafe { self.reserve(buffer, count, function)? };
        // SAFETY: reserve proved `count` dwords free at the up cursor.
        let buffer = unsafe { &mut *buffer };
        let start = buffer.cursor_up;
        // SAFETY: within the reserved range.
        buffer.cursor_up = unsafe { start.add(count as usize) };
        Ok(start)
    }
}

/// The front end's GPU target, which opens the device and translates shader objects.
pub struct Agc {
    pub target: Box<dyn target::Target>,
}

impl Agc {
    pub fn new(target: Box<dyn target::Target>) -> Self {
        Self { target }
    }
}
