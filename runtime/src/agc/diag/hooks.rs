//! Takes diagnostic snapshots at the ABI boundaries. The driver never uses their results.

use super::platform::Platform;
use super::stream::{Blob, Stamp};
use super::*;
use crate::agc::abi::shader::Shader;
use crate::agc::CommandBuffer;
use crate::residency::GuestRange;
use sha2::{Digest, Sha256};

impl Cursor {
    fn of(buffer: &CommandBuffer) -> Self {
        Self {
            bottom: buffer.bottom as u64,
            top: buffer.top as u64,
            up: buffer.cursor_up as u64,
            down: buffer.cursor_down as u64,
            reserved_dwords: buffer.reserved_dw,
        }
    }
}

/// An operation snapshotted before encoding. Commit it with the actual return and CRC.
pub(crate) struct CallCapture {
    recorder: &'static Recorder,
    stamp: Stamp,
    call: CallRecord,
}

impl CallCapture {
    /// `buffer` is a live command buffer, and allocation (including any callback) is complete.
    #[inline]
    pub unsafe fn emit(
        buffer: *const CommandBuffer,
        queue: Queue,
        op: &Op<'_>,
        function: &str,
        address: u64,
        dwords: u32,
    ) -> Option<Self> {
        let recorder = Recorder::get()?;
        let stamp = recorder.stamp()?;
        // SAFETY: the caller's contract.
        let after = Cursor::of(unsafe { &*buffer });
        let before = Cursor {
            up: address,
            ..after
        };
        let state = BufferState {
            object: buffer as u64,
            before,
            after,
        };
        let mut call = Self::call(function, queue, address, dwords, op, CallDetail::Emit);
        call.buffer = Some(state);
        Some(Self {
            recorder,
            stamp,
            call,
        })
    }

    /// The arguments and intended footprint of a standalone packet writer.
    #[inline]
    pub fn packet(
        function: &str,
        queue: Queue,
        out: &[u32],
        op: &Op<'_>,
        detail: impl FnOnce() -> CallDetail,
    ) -> Option<Self> {
        let recorder = Recorder::get()?;
        let stamp = recorder.stamp()?;
        let call = Self::call(
            function,
            queue,
            out.as_ptr() as u64,
            out.len() as u32,
            op,
            detail(),
        );
        Some(Self {
            recorder,
            stamp,
            call,
        })
    }

    #[cold]
    fn call(
        function: &str,
        queue: Queue,
        address: u64,
        dwords: u32,
        op: &Op<'_>,
        detail: CallDetail,
    ) -> CallRecord {
        let indirect = match *op {
            Op::SetRegistersIndirect {
                bank,
                address,
                count,
            } => Some(IndirectTable::snapshot(bank, address, 0, count)),
            _ => None,
        };
        CallRecord {
            function: function.into(),
            queue,
            address,
            dwords,
            detail,
            indirect,
            buffer: None,
            returned_packet: None,
            encoded: false,
            crc32: None,
            op: Some(CapturedOp::new(op)),
        }
    }

    #[inline]
    pub fn finish(capture: Option<Self>, words: &[u32], encoded: bool) {
        if let Some(capture) = capture {
            capture.complete(words, encoded);
        }
    }

    #[cold]
    fn complete(mut self, words: &[u32], encoded: bool) {
        let emit = self.call.detail == CallDetail::Emit;
        self.call.encoded = encoded;
        if emit {
            self.call.returned_packet = Some(if encoded { self.call.address } else { 0 });
        }
        // An emit failure writes defined filler. A standalone writer's failure need not
        // have produced a packet, so leave its CRC absent.
        if self.recorder.crc && !words.is_empty() && (encoded || emit) {
            self.call.crc32 = Some(Crc32::of(words));
        }
        self.recorder.record(self.stamp, Event::Call(self.call));
    }
}

struct Crc32;

impl Crc32 {
    fn of(words: &[u32]) -> u32 {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: u32 has no padding and the byte view stays within this live slice.
            crc32fast::hash(unsafe {
                std::slice::from_raw_parts(
                    words.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(words),
                )
            })
        }
        #[cfg(target_endian = "big")]
        {
            let mut hash = crc32fast::Hasher::new();
            for word in words {
                hash.update(&word.to_le_bytes());
            }
            hash.finalize()
        }
    }
}

pub(crate) struct Callback {
    recorder: &'static Recorder,
    enter_sequence: Option<u64>,
}

impl Callback {
    pub fn enter(
        buffer: *const CommandBuffer,
        current: &CommandBuffer,
        wanted: u32,
        function: &str,
    ) -> Option<Self> {
        let recorder = Recorder::get()?;
        let stamp = recorder.stamp();
        if let Some(stamp) = stamp {
            recorder.record(
                stamp,
                Event::CallbackEnter(CallbackEnter {
                    function: function.into(),
                    buffer: buffer as u64,
                    cursor: Cursor::of(current),
                    callback: current.callback.map_or(0, |callback| callback as u64),
                    user_data: current.user_data as u64,
                    dwords: wanted,
                }),
            );
        }
        Some(Self {
            recorder,
            enter_sequence: stamp.map(|stamp| stamp.sequence),
        })
    }

    /// `buffer` is still live after the callback returned.
    pub unsafe fn exit(capture: Option<Self>, buffer: *const CommandBuffer, grown: bool) {
        let Some(capture) = capture else { return };
        let Some(stamp) = capture.recorder.stamp() else {
            return;
        };
        // SAFETY: the caller's contract.
        let cursor = Cursor::of(unsafe { &*buffer });
        capture.recorder.record(
            stamp,
            Event::CallbackExit(CallbackExit {
                enter_sequence: capture.enter_sequence,
                buffer: buffer as u64,
                cursor,
                grown,
            }),
        );
    }
}

pub(crate) struct PatchCapture {
    recorder: &'static Recorder,
    stamp: Stamp,
    record: PatchRecord,
}

impl PatchCapture {
    pub fn begin(function: &str, packet: *mut u32, arguments: &[u64]) -> Option<Self> {
        let recorder = Recorder::get()?;
        let stamp = recorder.stamp()?;
        let record = PatchRecord {
            function: function.into(),
            packet: packet as u64,
            arguments: arguments.into(),
            operation: None,
            range_end: None,
            applied: false,
            indirect: None,
            guest_input: None,
            companion: None,
        };
        Some(Self {
            recorder,
            stamp,
            record,
        })
    }

    pub fn operation(capture: &mut Option<Self>, patch: Patch) {
        if let Some(capture) = capture {
            capture.record.operation = Some(patch);
        }
    }

    pub fn before_table(capture: &mut Option<Self>, patch: Patch, words: &[u32], patcher: &crate::agc::cmd::patch::Patcher<'_>) {
        let Some(capture) = capture else { return };
        let Some(load) = validate::Packets::new(words).next().and_then(Result::ok).and_then(|p| p.load_registers()) else { return };
        let (bank, address, first, count) = match patch {
            Patch::IndirectAddress { bank, address } => (bank, address, 0, load.count),
            Patch::IndirectCount { bank, count, add: true } => (bank, load.address, load.count, count),
            Patch::IndirectCount { bank, count, add: false } if count > load.count && !patcher.resizes_copy(load.address) => {
                (bank, load.address, 0, count)
            }
            _ => return,
        };
        if bank == load.bank && load.pairs && load.direct && first.checked_add(count).is_some_and(|n| n <= 0x3fff) {
            capture.record.guest_input = Some(IndirectTable::snapshot(bank, address, first, count));
        }
    }

    pub fn after_table(capture: &mut Option<Self>, patch: Patch, words: &[u32]) {
        let Some(capture) = capture else { return };
        if matches!(patch, Patch::IndirectAddress { .. } | Patch::IndirectCount { .. }) {
            capture.record.companion = words.get(5..).map(<[u32]>::to_vec);
        }
    }

    pub fn finish(capture: Option<Self>, range_end: Option<u64>, applied: bool) {
        let Some(mut capture) = capture else { return };
        capture.record.range_end = range_end;
        capture.record.applied = applied;
        if applied {
            capture.record.indirect =
                IndirectTable::after_patch(capture.record.packet, capture.record.operation);
        }
        capture
            .recorder
            .record(capture.stamp, Event::Patch(capture.record));
    }
}

impl IndirectTable {
    fn snapshot(bank: RegisterBank, address: u64, first: u32, count: u32) -> Self {
        let entries = address
            .checked_add(u64::from(first) * 8)
            .and_then(|start| ShaderRegisters::pairs(start, count as usize));
        Self {
            bank,
            address,
            first,
            count,
            entries,
        }
    }

    fn after_patch(packet: u64, operation: Option<Patch>) -> Option<Self> {
        // The SDK's SH, context and UCONFIG indirect lists have this same field layout.
        use crate::amd::defs::cp_gfx11::pfp::LOAD_SH_REG_INDEX as Fields;
        let (bank, added) = match operation? {
            Patch::IndirectAddress { bank, .. } => (bank, None),
            Patch::IndirectCount { bank, count, add } => (bank, add.then_some(count)),
            _ => return None,
        };
        let bytes = Platform::snapshot(packet, 5 * 4)?;
        let words: [u32; 5] = std::array::from_fn(|index| {
            u32::from_le_bytes(bytes[index * 4..][..4].try_into().unwrap())
        });
        let address = u64::from(Fields::MEM_ADDR_LO.get(&words)) << 2
            | u64::from(Fields::MEM_ADDR_HI.get(&words)) << 32;
        let total = Fields::NUM_DWORDS.get(&words);
        let count = added.unwrap_or(total);
        Some(Self::snapshot(
            bank,
            address,
            total.checked_sub(count)?,
            count,
        ))
    }
}

impl ShaderRegisters {
    fn pairs(address: u64, count: usize) -> Option<Vec<ShaderRegister>> {
        let bytes = Platform::snapshot(address, count.checked_mul(8)?)?;
        Some(
            bytes
                .chunks_exact(8)
                .map(|register| ShaderRegister {
                    offset: u32::from_le_bytes(register[..4].try_into().unwrap()),
                    value: u32::from_le_bytes(register[4..].try_into().unwrap()),
                })
                .collect(),
        )
    }

    fn snapshot(shader: &Shader, relative: bool) -> Self {
        let address = |value: u64, field: u64| {
            if relative && value != 0 {
                field.wrapping_add(value)
            } else {
                value
            }
        };
        let sh = address(
            shader.sh_registers as u64,
            &shader.sh_registers as *const _ as u64,
        );
        let cx = address(
            shader.cx_registers as u64,
            &shader.cx_registers as *const _ as u64,
        );
        let specials = address(shader.specials as u64, &shader.specials as *const _ as u64);
        Self {
            sh: Self::pairs(sh, usize::from(shader.num_sh_registers)),
            cx: Self::pairs(cx, usize::from(shader.num_cx_registers)),
            specials: Platform::snapshot(specials, usize::from(shader.special_sizes_bytes)),
        }
    }
}

pub(crate) struct ShaderCapture {
    recorder: &'static Recorder,
    stamp: Stamp,
    function: &'static str,
    header: Option<BlobRef>,
    program: BlobRef,
    before: ShaderRegisters,
    blobs: Vec<Blob>,
}

impl ShaderCapture {
    pub fn create(shader: &Shader, code: u64) -> Option<Self> {
        Self::begin(shader, code, "sceAgcCreateShader", true)
    }

    pub fn fused(shader: &Shader) -> Option<Self> {
        Self::begin(shader, shader.code, "sceAgcFuseShaderHalves_0200", false)
    }

    fn begin(shader: &Shader, code: u64, function: &'static str, relative: bool) -> Option<Self> {
        let recorder = Recorder::get()?;
        let stamp = recorder.stamp()?;
        let mut blobs = Vec::new();
        let header = relative.then(|| {
            Self::blob(
                shader as *const Shader as u64,
                shader.header_size,
                &mut blobs,
            )
        });
        let program = Self::blob(code, shader.shader_size, &mut blobs);
        let before = ShaderRegisters::snapshot(shader, relative);
        Some(Self {
            recorder,
            stamp,
            function,
            header,
            program,
            before,
            blobs,
        })
    }

    fn blob(address: u64, bytes: u32, blobs: &mut Vec<Blob>) -> BlobRef {
        let sha256 = Platform::snapshot(address, bytes as usize).map(|contents| {
            let digest = Sha256::digest(&contents).into();
            blobs.push(Blob {
                digest,
                bytes: contents,
            });
            digest
        });
        BlobRef {
            address,
            bytes,
            sha256,
        }
    }

    pub fn finish(capture: Option<Self>, shader: &Shader) {
        let Some(capture) = capture else { return };
        let after = ShaderRegisters::snapshot(shader, false);
        capture.recorder.shader(
            capture.stamp,
            ShaderRecord {
                function: capture.function.into(),
                object: shader as *const Shader as u64,
                kind: shader.kind,
                header: capture.header,
                program: capture.program,
                before: capture.before,
                after,
            },
            capture.blobs,
        );
    }
}

impl CallDetail {
    pub(crate) fn user_data(
        async_compute: u32,
        value: u32,
        data: *const std::ffi::c_void,
        bytes: u32,
    ) -> Self {
        let data = data as u64;
        Self::UserData {
            async_compute,
            value,
            data,
            bytes,
            payload: Platform::snapshot(data, bytes as usize),
        }
    }
}

impl Recorder {
    pub fn unsupported_submit(function: &str) {
        Self::submit(function, None, 0, false, []);
    }

    pub fn unsupported_packet(function: &str) {
        let Some(recorder) = Self::get() else { return };
        let Some(stamp) = recorder.stamp() else {
            return;
        };
        recorder.record(
            stamp,
            Event::Call(CallRecord {
                function: function.into(),
                queue: Queue::Any,
                buffer: None,
                address: 0,
                dwords: 0,
                returned_packet: None,
                encoded: false,
                crc32: None,
                op: None,
                detail: CallDetail::Unsupported,
                indirect: None,
            }),
        );
    }

    pub fn submit(
        function: &str,
        queue: Option<u32>,
        flags: u8,
        supported: bool,
        buffers: impl IntoIterator<Item = SubmittedBuffer>,
    ) {
        let Some(recorder) = Self::get() else { return };
        let Some(stamp) = recorder.stamp() else {
            return;
        };
        recorder.record(
            stamp,
            Event::Submit(SubmitRecord {
                function: function.into(),
                queue,
                flags,
                supported,
                buffers: buffers.into_iter().collect(),
            }),
        );
    }

    pub fn add_eq_event(queue: i64, id: i32, user_data: u64) {
        let Some(recorder) = Self::get() else { return };
        if let Some(stamp) = recorder.stamp() {
            recorder.record(
                stamp,
                Event::Flip(FlipRecord::AddEqEvent {
                    queue,
                    id,
                    user_data,
                }),
            );
        }
    }

    pub fn mapping(operation: Mapping, range: GuestRange) {
        let Some(recorder) = Self::get() else { return };
        if let Some(stamp) = recorder.stamp() {
            recorder.record(
                stamp,
                Event::Memory(MemoryRecord {
                    operation,
                    address: range.address,
                    bytes: range.bytes,
                    protection: None,
                }),
            );
        }
    }
}
