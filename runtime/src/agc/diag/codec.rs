//! Length-prefixed capture records. Version 2 adds guest input and companion words to patches.

use super::*;
use crate::agc::target::{DmaEnd, Draw, DrawModifier, MarkerKind, Notice, ReleaseData};

pub const FORMAT_VERSION: u32 = 2;
const MAGIC: [u8; 8] = *b"AGCCALL\0";

/// Reads typed records in file order. A malformed payload with an intact length prefix can
/// be skipped by continuing the iteration. A truncated record ends the stream with an error.
pub struct CaptureReader<R> {
    reader: R,
    body: Vec<u8>,
    done: bool,
    version: u32,
}

impl<R: Read> CaptureReader<R> {
    /// Reads and checks the stream header.
    pub fn new(mut reader: R) -> io::Result<Self> {
        let mut header = [0; 12];
        reader.read_exact(&mut header)?;
        let version = u32::from_le_bytes(header[8..].try_into().unwrap());
        if header[..8] != MAGIC || !(1..=FORMAT_VERSION).contains(&version) {
            return Err(Decoder::invalid("unknown AGC capture format or version"));
        }
        Ok(Self {
            reader,
            body: Vec::new(),
            done: false,
            version,
        })
    }

    fn read_record(&mut self) -> io::Result<Option<Record>> {
        let mut length = [0; 4];
        // Distinguish clean EOF from a partial length prefix.
        loop {
            match self.reader.read(&mut length[..1]) {
                Ok(0) => return Ok(None),
                Ok(_) => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
        self.reader.read_exact(&mut length[1..])?;
        let length = u32::from_le_bytes(length);
        self.body.clear();
        (&mut self.reader)
            .take(u64::from(length))
            .read_to_end(&mut self.body)?;
        if self.body.len() != length as usize {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated AGC capture record",
            ));
        }
        Ok(Some(Decoder(&self.body, self.version).record()?))
    }
}

impl<R: Read> Iterator for CaptureReader<R> {
    type Item = io::Result<Record>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.read_record() {
            Ok(Some(record)) => Some(Ok(record)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(error) => {
                self.done = error.kind() != io::ErrorKind::InvalidData;
                Some(Err(error))
            }
        }
    }
}

impl Record {
    pub(super) fn write_header(out: &mut impl io::Write) -> io::Result<()> {
        out.write_all(&MAGIC)?;
        out.write_all(&FORMAT_VERSION.to_le_bytes())
    }

    pub(super) fn append(&self, out: &mut Vec<u8>) -> bool {
        let start = out.len();
        0u32.encode(out);
        self.encode(out);
        let Ok(length) = u32::try_from(out.len() - start - 4) else {
            out.truncate(start);
            return false;
        };
        out[start..start + 4].copy_from_slice(&length.to_le_bytes());
        true
    }
}

struct Decoder<'a>(&'a [u8], u32);

impl<'a> Decoder<'a> {
    fn invalid(message: &'static str) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, message)
    }

    fn take(&mut self, count: usize) -> io::Result<&'a [u8]> {
        let (head, tail) = self
            .0
            .split_at_checked(count)
            .ok_or_else(|| Self::invalid("AGC record field exceeds its payload"))?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }

    fn record(mut self) -> io::Result<Record> {
        let record = Record::decode(&mut self)?;
        if !self.0.is_empty() {
            return Err(Self::invalid("trailing bytes in AGC record"));
        }
        Ok(record)
    }
}

trait Encode {
    fn encode(&self, out: &mut Vec<u8>);
}

trait Decode: Sized {
    fn decode(input: &mut Decoder<'_>) -> io::Result<Self>;
}

macro_rules! integers {
    ($($integer:ty),+ $(,)?) => {$(
        impl Encode for $integer {
            fn encode(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }

        impl Decode for $integer {
            fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
                Ok(Self::from_le_bytes(input.array()?))
            }
        }
    )+};
}

integers!(u8, u16, u32, u64, i32, i64);

impl Encode for bool {
    fn encode(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
}

impl Decode for bool {
    fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
        match u8::decode(input)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Decoder::invalid("invalid AGC boolean or option tag")),
        }
    }
}

impl<T: Encode> Encode for Option<T> {
    fn encode(&self, out: &mut Vec<u8>) {
        self.is_some().encode(out);
        if let Some(value) = self {
            value.encode(out);
        }
    }
}

impl<T: Decode> Decode for Option<T> {
    fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
        bool::decode(input)?.then(|| T::decode(input)).transpose()
    }
}

impl<T: Encode, const N: usize> Encode for [T; N] {
    fn encode(&self, out: &mut Vec<u8>) {
        for value in self {
            value.encode(out);
        }
    }
}

impl<T: Copy + Default + Decode, const N: usize> Decode for [T; N] {
    fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
        let mut values = [T::default(); N];
        for value in &mut values {
            *value = T::decode(input)?;
        }
        Ok(values)
    }
}

impl<T: Encode> Encode for &[T] {
    fn encode(&self, out: &mut Vec<u8>) {
        (self.len() as u32).encode(out);
        for value in *self {
            value.encode(out);
        }
    }
}

impl<T: Encode> Encode for Vec<T> {
    fn encode(&self, out: &mut Vec<u8>) {
        self.as_slice().encode(out);
    }
}

impl<T: Decode> Decode for Vec<T> {
    fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
        let count = u32::decode(input)? as usize;
        if count > input.0.len() {
            return Err(Decoder::invalid("AGC vector count exceeds its payload"));
        }
        // Grow as items are decoded. A count from a corrupt record must not reserve memory
        // proportional to the size of the decoded type before any elements are validated.
        let mut values = Vec::new();
        for _ in 0..count {
            values.push(T::decode(input)?);
        }
        Ok(values)
    }
}

impl Encode for String {
    fn encode(&self, out: &mut Vec<u8>) {
        (self.len() as u32).encode(out);
        out.extend_from_slice(self.as_bytes());
    }
}

impl Decode for String {
    fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
        let count = u32::decode(input)? as usize;
        let text = std::str::from_utf8(input.take(count)?)
            .map_err(|_| Decoder::invalid("AGC string is not UTF-8"))?;
        Ok(text.to_owned())
    }
}

macro_rules! wire_struct {
    ($ty:ident { $($field:ident),* $(,)? } $(since $version:literal { $($extra:ident),+ })?) => {
        impl Encode for $ty {
            fn encode(&self, out: &mut Vec<u8>) {
                $(self.$field.encode(out);)*
                $($(self.$extra.encode(out);)+)?
            }
        }

        impl Decode for $ty {
            fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
                Ok(Self { $($field: Decode::decode(input)?,)*
                    $($($extra: if input.1 >= $version { Decode::decode(input)? } else { None },)+)?
                })
            }
        }
    };
}

// The same field list drives encoding and decoding, including nested AGC enums.
macro_rules! wire_enum {
    ($ty:ident { $($tag:literal => $variant:ident $(($($item:ident),+))? $({$($field:ident),+})?),+ $(,)? }) => {
        impl Encode for $ty {
            fn encode(&self, out: &mut Vec<u8>) {
                match self {
                    $(Self::$variant $(($($item),+))? $({$($field),+})? => {
                        out.push($tag);
                        $($($item.encode(out);)+)?
                        $($($field.encode(out);)+)?
                    })+
                }
            }
        }

        impl Decode for $ty {
            fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
                Ok(match u8::decode(input)? {
                    $($tag => Self::$variant $(($(wire_enum!(@value $item, input)),+))?
                        $({$($field: Decode::decode(input)?),+})?,)+
                    _ => return Err(Decoder::invalid(concat!("unknown AGC ", stringify!($ty), " tag"))),
                })
            }
        }
    };
    (@value $item:ident, $input:ident) => { Decode::decode($input)? };
}

wire_struct!(Record {
    sequence,
    thread_id,
    frame,
    event
});
wire_enum!(Event {
    1 => Call(value),
    2 => CallbackEnter(value),
    3 => CallbackExit(value),
    4 => Patch(value),
    5 => Submit(value),
    6 => Shader(value),
    7 => Flip(value),
    8 => Memory(value),
    9 => Frame(value),
});
wire_struct!(Cursor {
    bottom,
    top,
    up,
    down,
    reserved_dwords
});
wire_struct!(BufferState {
    object,
    before,
    after
});
wire_struct!(CallRecord {
    function,
    queue,
    buffer,
    address,
    dwords,
    returned_packet,
    encoded,
    crc32,
    op,
    detail,
    indirect,
});
wire_enum!(CallDetail {
    1 => Emit,
    2 => Reserve { operation, dwords },
    3 => NopData { data, bytes },
    4 => RenderingWait { cursor, capacity, mode },
    5 => UserData { async_compute, value, data, bytes, payload },
    6 => Unsupported,
});
wire_struct!(IndirectTable {
    bank,
    address,
    first,
    count,
    entries
});
wire_struct!(CallbackEnter {
    function,
    buffer,
    cursor,
    callback,
    user_data,
    dwords
});
wire_struct!(CallbackExit {
    enter_sequence,
    buffer,
    cursor,
    grown
});
wire_struct!(PatchRecord {
    function,
    packet,
    arguments,
    operation,
    range_end,
    applied,
    indirect
} since 2 { guest_input, companion });
wire_struct!(SubmittedBuffer { address, dwords });
wire_struct!(SubmitRecord {
    function,
    queue,
    buffers,
    flags,
    supported
});
wire_struct!(BlobRef {
    address,
    bytes,
    sha256
});
wire_struct!(ShaderRegisters { sh, cx, specials });
wire_struct!(ShaderRecord {
    function,
    object,
    kind,
    header,
    program,
    before,
    after
});
wire_enum!(FlipRecord {
    1 => Request { video_out, buffer, mode, argument, limited },
    2 => AddEqEvent { queue, id, user_data },
});
wire_enum!(Mapping {
    1 => MapImport,
    2 => ReleaseImport,
    3 => GuestRelease,
});
wire_struct!(MemoryRecord {
    operation,
    address,
    bytes,
    protection
});
wire_struct!(FrameRecord { flip_count });

wire_struct!(ShaderRegister { offset, value });
wire_enum!(RegisterBank {
    1 => Shader,
    2 => Context,
    3 => UserConfig,
});
wire_enum!(Queue {
    1 => Graphics,
    2 => Compute,
    3 => Any,
});
wire_enum!(MarkerKind {
    1 => Set,
    2 => Push,
    3 => Pop,
});
wire_enum!(Notice {
    1 => Flip { video_out, buffer, mode, argument },
    2 => WaitFlipDone { video_out, buffer },
    3 => ResetQueue { operation, state },
    4 => ContextState { operation, dwords },
    5 => Rewind { valid },
});
wire_enum!(DmaEnd {
    1 => Memory(address),
    2 => Data(word),
    3 => Gds(offset),
    4 => Nowhere,
});
wire_enum!(ReleaseData {
    1 => None,
    2 => Value32(value),
    3 => Value64(value),
    4 => Timestamp,
    5 => Gds { offset, dwords },
});
wire_enum!(Draw {
    1 => Indexed { count, address },
    2 => IndexedOffset { offset, count },
    3 => Auto { count },
    4 => Indirect { indexed, offset },
    5 => IndirectMulti { indexed, offset, count, count_address, stride },
});
wire_struct!(DrawModifier {
    vertex_offset,
    instance_offset,
    draw_index,
    user_vgprs,
    fuse
});
wire_enum!(Patch {
    1 => IndirectAddress { bank, address },
    2 => IndirectCount { bank, count, add },
    3 => CondExecAddress(address),
    4 => CondExecEnd(end),
    5 => DmaDestination(address),
    6 => DmaSource(address),
    7 => JumpTarget { target, dwords },
    8 => ReleaseAddress(address),
    9 => ReleaseData(value),
    10 => ReleaseCaches(value),
    11 => ReleaseEvent(value),
    12 => Rewind(valid),
    13 => WaitAddress(address),
    14 => WaitReference(value),
    15 => WaitMask(value),
    16 => WaitFunction(value),
    17 => WriteDataAddress(address),
    18 => WriteDataDestination { dst, compute },
    19 => WriteDataCachePolicy(value),
    20 => AcquireEngine(value),
    21 => Nop,
    22 => Predicate(value),
    23 => JumpTargetPolicy { target, dwords, policy },
});

/// Decodes borrowed operation fields into temporaries that CapturedOp copies into owned storage.
macro_rules! op_field {
    ($input:ident, maybe_words) => {
        Option::<Vec<u32>>::decode($input)?.as_deref()
    };
    ($input:ident, maybe_bytes) => {
        Option::<Vec<u8>>::decode($input)?.as_deref()
    };
    ($input:ident, words) => {
        &Vec::<u32>::decode($input)?
    };
    ($input:ident, pairs) => {
        &Vec::<ShaderRegister>::decode($input)?
    };
    ($input:ident) => {
        Decode::decode($input)?
    };
}

macro_rules! wire_op {
    ($($tag:literal => $variant:ident $(($value:ident))? $({$($field:ident $(:$mode:ident)?),+})?),+ $(,)?) => {
        impl Encode for CapturedOp {
            fn encode(&self, out: &mut Vec<u8>) {
                match self.op() {
                    $(Op::$variant $(($value))? $({$($field),+})? => {
                        out.push($tag);
                        $($value.encode(out);)?
                        $($($field.encode(out);)+)?
                    })+
                }
            }
        }

        impl Decode for CapturedOp {
            fn decode(input: &mut Decoder<'_>) -> io::Result<Self> {
                Ok(match u8::decode(input)? {
                    $($tag => Self::new(&Op::$variant $((wire_enum!(@value $value, input)))?
                        $({$($field: op_field!(input $(, $mode)?)),+})?),)+
                    _ => return Err(Decoder::invalid("unknown AGC Op tag")),
                })
            }
        }

        impl CapturedOp {
            /// The variant name of the operation.
            pub fn variant(&self) -> &'static str {
                #[allow(unused_variables)]
                match self.op() {
                    $(Op::$variant $(($value))? $({$($field),+})? => stringify!($variant),)+
                }
            }
        }
    };
}

wire_op! {
    1 => Nop { dwords, payload:maybe_words },
    2 => SetRegisters { bank, offset, count, values:maybe_words },
    3 => SetRegisterPairs { bank, pairs:pairs },
    4 => SetRegistersIndirect { bank, address, count },
    5 => Marker { text:maybe_bytes, color, kind },
    6 => LodStats { address, bytes },
    7 => Notice(notice),
    8 => Acquire { pfp, cb_db, gcr, ranged, base, size, poll },
    9 => Release { event, gcr, address, data, interrupt, context, destination, cache_policy },
    10 => Event { event, address },
    11 => WriteData { dst, pfp, address, values:words, increment, confirm, abi_control },
    12 => CopyData { src, dst, pfp, source, destination, item64, confirm, abi_control },
    13 => DmaData { pfp, source, destination, bytes, wait_previous, confirm, abi_control },
    14 => AtomicMem { op, command, address, source, compare, interval, abi_control },
    15 => Wait { bits64, function, pfp, address, reference, mask, poll, abi_control },
    16 => CondWrite { function, poll, reference, mask, address, value },
    17 => Semaphore { address, signal, set_one, abi_control },
    18 => SyncParser,
    19 => Jump { target, dwords, chain, abi_control },
    20 => CondExec { address, dwords },
    21 => IndexBase(address),
    22 => IndexCount(count),
    23 => IndexType(kind),
    24 => Instances(count),
    25 => IndirectBase { dispatch, address },
    26 => Predication { operation, condition, wait, address },
    27 => Draw { draw, modifier },
    28 => Dispatch { groups, modifier },
    29 => DispatchIndirect { address, offset, modifier },
}
