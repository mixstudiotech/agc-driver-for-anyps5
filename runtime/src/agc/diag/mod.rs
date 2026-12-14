//! AGC call-stream capture, independent of the target's command storage.
//!
//! `calls.bin` starts with the eight bytes `AGCCALL\0` and a `u32` format version. Each
//! record starts with a `u32` byte length (excluding the length itself), followed by `u64`
//! sequence, OS thread id, and frame index, a `u8` kind tag, and its payload. Integers are
//! little-endian, booleans and option discriminants are single bytes (0 or 1), and strings
//! and vectors carry a `u32` element count. Strings are UTF-8. `codec.rs` declares the field
//! order and stable tags. Version 2 adds patch inputs and LOAD companion words. The reader
//! also accepts version 1. Pointers are `u64` addresses in the captured process.
//!
//! Records on disk follow chunk publication order. Use sequence numbers for replay order
//! and the recorded frame index for grouping. A frame marker is stamped with the new frame
//! index. The flip request that precedes it belongs to the frame it ends. A frame flush
//! includes records completed by other producers before the request; overlapping calls can
//! finish and reach disk later. The CRC, when present, covers the words written to the title's
//! command buffer in little-endian byte order.
//!
//! `header.json` describes the capture. `blobs/<sha256>` contains the exact bytes of readable
//! shader inputs, with a lowercase hexadecimal digest as the name. Guest memory mappings
//! carry ranges only. A table or shader input that could not be read has no snapshot/hash.
//! An orderly host shutdown drains the writer before the runtime DLL can unload. When the
//! process is terminated without that shutdown, the last completed frame flush is the
//! boundary through which completed records are guaranteed to be on disk.

mod codec;
mod hooks;
mod operation;
mod platform;
mod stream;
pub mod validate;

use super::target::{Op, Patch, Queue};
use super::ShaderRegister;
use operation::Operation;
use crate::ir::RegisterBank;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::Path;

pub use codec::{CaptureReader, FORMAT_VERSION};
pub(crate) use hooks::{CallCapture, Callback, PatchCapture, ShaderCapture};
pub(crate) use stream::Recorder;

/// A decoded record. Sequence numbers order events across threads, including callbacks.
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub sequence: u64,
    pub thread_id: u64,
    pub frame: u64,
    pub event: Event,
}

/// The events that describe command construction, publication, and use.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Call(CallRecord),
    CallbackEnter(CallbackEnter),
    CallbackExit(CallbackExit),
    Patch(PatchRecord),
    Submit(SubmitRecord),
    Shader(ShaderRecord),
    Flip(FlipRecord),
    Memory(MemoryRecord),
    Frame(FrameRecord),
}

/// Both cursors and allocation bounds at an AGC boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cursor {
    pub bottom: u64,
    pub top: u64,
    pub up: u64,
    pub down: u64,
    pub reserved_dwords: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferState {
    pub object: u64,
    pub before: Cursor,
    pub after: Cursor,
}

/// A typed AGC operation with owned copies of the data borrowed at the call site.
#[derive(Clone, Debug)]
pub struct CapturedOp(Operation);

impl CapturedOp {
    pub fn new(op: &Op<'_>) -> Self {
        Self(Operation::new(op))
    }

    /// Borrows the original operation for analysis or replay.
    pub fn op(&self) -> Op<'_> {
        self.0.op()
    }
}

impl PartialEq for CapturedOp {
    fn eq(&self, other: &Self) -> bool {
        self.op() == other.op()
    }
}

/// A call that emits or reserves command-buffer space, or writes a standalone packet.
#[derive(Clone, Debug, PartialEq)]
pub struct CallRecord {
    pub function: String,
    pub queue: Queue,
    pub buffer: Option<BufferState>,
    pub address: u64,
    pub dwords: u32,
    pub returned_packet: Option<u64>,
    pub encoded: bool,
    pub crc32: Option<u32>,
    pub op: Option<CapturedOp>,
    pub detail: CallDetail,
    pub indirect: Option<IndirectTable>,
}

/// ABI arguments in addition to those represented by the operation itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CallDetail {
    Emit,
    Reserve {
        operation: u32,
        dwords: u32,
    },
    NopData {
        data: u64,
        bytes: u32,
    },
    RenderingWait {
        cursor: u64,
        capacity: u32,
        mode: u32,
    },
    UserData {
        async_compute: u32,
        value: u32,
        data: u64,
        bytes: u32,
        payload: Option<Vec<u8>>,
    },
    Unsupported,
}

/// A snapshot of the indicated part of a register list, when the CPU could read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndirectTable {
    pub bank: RegisterBank,
    pub address: u64,
    pub first: u32,
    pub count: u32,
    pub entries: Option<Vec<ShaderRegister>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallbackEnter {
    pub function: String,
    pub buffer: u64,
    pub cursor: Cursor,
    pub callback: u64,
    pub user_data: u64,
    pub dwords: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallbackExit {
    pub enter_sequence: Option<u64>,
    pub buffer: u64,
    pub cursor: Cursor,
    pub grown: bool,
}

/// A patch attempt, including the ABI values before validation or normalization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatchRecord {
    pub function: String,
    pub packet: u64,
    pub arguments: Vec<u64>,
    pub operation: Option<Patch>,
    pub range_end: Option<u64>,
    pub applied: bool,
    /// Host-form table read from the patched LOAD.
    pub indirect: Option<IndirectTable>,
    /// Caller-form pairs before replacing, expanding, or appending to a caller table.
    pub guest_input: Option<IndirectTable>,
    /// Host SET/NOP words accompanying the patched LOAD. Empty for a LOAD without companions.
    pub companion: Option<Vec<u32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubmittedBuffer {
    pub address: u64,
    pub dwords: u32,
}

/// One submission export. A multi-submit preserves ABI array order in `buffers`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubmitRecord {
    pub function: String,
    pub queue: Option<u32>,
    pub buffers: Vec<SubmittedBuffer>,
    pub flags: u8,
    pub supported: bool,
}

/// An address and extent from the shader object, with a digest when bytes were readable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlobRef {
    pub address: u64,
    pub bytes: u32,
    pub sha256: Option<[u8; 32]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderRegisters {
    pub sh: Option<Vec<ShaderRegister>>,
    pub cx: Option<Vec<ShaderRegister>>,
    pub specials: Option<Vec<u8>>,
}

/// The guest binary and before/after register lists for a created or fused shader object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderRecord {
    pub function: String,
    pub object: u64,
    pub kind: u8,
    pub header: Option<BlobRef>,
    pub program: BlobRef,
    pub before: ShaderRegisters,
    pub after: ShaderRegisters,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlipRecord {
    Request {
        video_out: u32,
        buffer: i32,
        mode: u32,
        argument: i64,
        limited: bool,
    },
    AddEqEvent {
        queue: i64,
        id: i32,
        user_data: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mapping {
    MapImport,
    ReleaseImport,
    GuestRelease,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryRecord {
    pub operation: Mapping,
    pub address: u64,
    pub bytes: u64,
    pub protection: Option<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRecord {
    pub flip_count: u64,
}

impl CaptureReader<BufReader<File>> {
    /// Opens the record stream in a capture directory.
    pub fn open(directory: impl AsRef<Path>) -> io::Result<Self> {
        Self::new(BufReader::new(File::open(
            directory.as_ref().join("calls.bin"),
        )?))
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/agc/diag/mod.rs"]
mod tests;
