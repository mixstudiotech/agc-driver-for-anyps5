use crate::agc::target::Op;
use crate::agc::ShaderRegister;

/// Owns the variable-length inputs borrowed by an AGC call.
#[derive(Clone, Debug)]
pub(super) struct Operation {
    // Borrowed fields use empty slices here. The boxes own their contents.
    scalar: Op<'static>,
    words: Box<[u32]>,
    pairs: Box<[ShaderRegister]>,
    text: Option<Box<[u8]>>,
}

impl Operation {
    pub(super) fn new(op: &Op<'_>) -> Self {
        let mut words = Box::<[u32]>::default();
        let mut pairs = Box::<[ShaderRegister]>::default();
        let mut text = None;
        let scalar = match *op {
            Op::Nop { dwords, payload } => {
                words = payload.unwrap_or(&[]).into();
                Op::Nop { dwords, payload: payload.map(|_| &[][..]) }
            }
            Op::SetRegisters { bank, offset, count, values } => {
                words = values.unwrap_or(&[]).into();
                Op::SetRegisters { bank, offset, count, values: values.map(|_| &[][..]) }
            }
            Op::SetRegisterPairs { bank, pairs: source } => {
                pairs = source.into();
                Op::SetRegisterPairs { bank, pairs: &[] }
            }
            Op::Marker { text: source, color, kind } => {
                text = source.map(Into::into);
                Op::Marker { text: source.map(|_| &[][..]), color, kind }
            }
            Op::SetRegistersIndirect { bank, address, count } => Op::SetRegistersIndirect { bank, address, count },
            Op::LodStats { address, bytes } => Op::LodStats { address, bytes },
            Op::Notice(notice) => Op::Notice(notice),
            Op::Acquire { pfp, cb_db, gcr, ranged, base, size, poll } => Op::Acquire { pfp, cb_db, gcr, ranged, base, size, poll },
            Op::Release { event, gcr, address, data, interrupt, context, destination, cache_policy } => Op::Release { event, gcr, address, data, interrupt, context, destination, cache_policy },
            Op::Event { event, address } => Op::Event { event, address },
            Op::WriteData { dst, pfp, address, values, increment, confirm, abi_control } => {
                words = values.into();
                Op::WriteData { dst, pfp, address, values: &[], increment, confirm, abi_control }
            }
            Op::CopyData { src, dst, pfp, source, destination, item64, confirm, abi_control } => Op::CopyData { src, dst, pfp, source, destination, item64, confirm, abi_control },
            Op::DmaData { pfp, source, destination, bytes, wait_previous, confirm, abi_control } => Op::DmaData { pfp, source, destination, bytes, wait_previous, confirm, abi_control },
            Op::AtomicMem { op, command, address, source, compare, interval, abi_control } => Op::AtomicMem { op, command, address, source, compare, interval, abi_control },
            Op::Wait { bits64, function, pfp, address, reference, mask, poll, abi_control } => Op::Wait { bits64, function, pfp, address, reference, mask, poll, abi_control },
            Op::CondWrite { function, poll, reference, mask, address, value } => Op::CondWrite { function, poll, reference, mask, address, value },
            Op::Semaphore { address, signal, set_one, abi_control } => Op::Semaphore { address, signal, set_one, abi_control },
            Op::SyncParser => Op::SyncParser,
            Op::Jump { target, dwords, chain, abi_control } => Op::Jump { target, dwords, chain, abi_control },
            Op::CondExec { address, dwords } => Op::CondExec { address, dwords },
            Op::IndexBase(value) => Op::IndexBase(value),
            Op::IndexCount(value) => Op::IndexCount(value),
            Op::IndexType(value) => Op::IndexType(value),
            Op::Instances(value) => Op::Instances(value),
            Op::IndirectBase { dispatch, address } => Op::IndirectBase { dispatch, address },
            Op::Predication { operation, condition, wait, address } => Op::Predication { operation, condition, wait, address },
            Op::Draw { draw, modifier } => Op::Draw { draw, modifier },
            Op::Dispatch { groups, modifier } => Op::Dispatch { groups, modifier },
            Op::DispatchIndirect { address, offset, modifier } => Op::DispatchIndirect { address, offset, modifier },
        };
        Self { scalar, words, pairs, text }
    }

    pub(super) fn op(&self) -> Op<'_> {
        match self.scalar {
            Op::Nop { dwords, payload } => Op::Nop { dwords, payload: payload.map(|_| self.words.as_ref()) },
            Op::SetRegisters { bank, offset, count, values } => Op::SetRegisters { bank, offset, count, values: values.map(|_| self.words.as_ref()) },
            Op::SetRegisterPairs { bank, .. } => Op::SetRegisterPairs { bank, pairs: &self.pairs },
            Op::Marker { color, kind, .. } => Op::Marker { text: self.text.as_deref(), color, kind },
            Op::WriteData { dst, pfp, address, increment, confirm, abi_control, .. } => Op::WriteData { dst, pfp, address, values: &self.words, increment, confirm, abi_control },
            other => other,
        }
    }
}
