//! The shader debugger's breakpoints and steps in the replay (PLAN §15.7, D143, D144).
//!
//! The Shader Debugger sets a breakpoint by writing `s_trap 3` (4 and 6 for its conditional and
//! pixel-filtered kinds) over the first dword of a guest instruction, through TMAPI memory that
//! psdb hands to the replay end. The replay still runs the guest's own code: before a run, each
//! translation that holds a breakpoint, and the program of a wave being stepped, is made again
//! from its record with probes (`shader::debug_probe`), the new code goes into the debug memory,
//! and the translation's first dwords become a jump to it. When waves stop is the run's
//! [`Stops`]. After the run the probes' buffer holds the waves that stopped.

use super::memory::{DebugMemory, Memory};
use agcdrv::gpu::agc::program::{TranslationRecord, TranslationTargets};
use agcdrv::gpu::agc::target_dump::GuestBytes;
use shader::debug_probe::{DebugProbe, Stopped, BREAKPOINTS, OTHERS, RECORDS_OFFSET, RECORD_BYTES, UNKNOWN};
use std::collections::BTreeMap;

/// `s_trap`, and the trap ids of the debugger's breakpoints (§7.3).
const S_TRAP: u32 = 0xbf92_0000;
const TRAPS: [u32; 3] = [3, 4, 6];
/// What a translation is placed on in the debug memory, as in the code arena.
const CODE_ALIGNMENT: usize = 256;
/// COMPUTE_PGM_RSRC1 VGPRS: the blocks the dispatch gives each wave.
const RSRC1_VGPRS: u32 = 0x3f;

/// A breakpoint: the guest instruction's address and the `s_trap` operand the debugger wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Breakpoint {
    pub address: u64,
    pub trap: u8,
}

impl Breakpoint {
    /// The breakpoints of what the debugger wrote over `memory`: each dword it made an
    /// `s_trap` 3, 4 or 6.
    pub fn all(written: &BTreeMap<u64, u8>, memory: &Memory) -> Vec<Self> {
        let mut dwords: Vec<u64> = written.keys().map(|&at| at & !3).collect();
        dwords.dedup();
        dwords
            .into_iter()
            .filter_map(|address| {
                let mut bytes = [0u8; 4];
                if !memory.read(address, &mut bytes) {
                    return None;
                }
                for (k, byte) in bytes.iter_mut().enumerate() {
                    if let Some(&value) = written.get(&(address + k as u64)) {
                        *byte = value;
                    }
                }
                let word = u32::from_le_bytes(bytes);
                (word & 0xffff_ff00 == S_TRAP && TRAPS.contains(&(word & 0xff))).then_some(Self { address, trap: word as u8 })
            })
            .collect()
    }
}

/// A stopped wave the replay follows: who it is, how far it had run, which translation (the
/// record's number) it runs.
#[derive(Clone, Copy, Debug)]
pub struct Followed {
    pub identity: [u32; shader::debug_probe::header::IDENTITY_DWORDS],
    pub executed: u32,
    pub program: usize,
}

impl Followed {
    /// The wave `stopped` is, when its probe could count and know it.
    pub fn of(stopped: &Stopped) -> Option<Self> {
        (stopped.executed != UNKNOWN).then_some(Self { identity: stopped.identity, executed: stopped.executed, program: stopped.program as usize })
    }
}

/// When the waves of a run stop.
#[derive(Clone, Copy, Debug)]
pub enum Stops {
    /// Every wave at the first breakpoint it comes to.
    Breakpoints,
    /// The wave one instruction on; the others do not stop.
    Step(Followed),
    /// The wave at the next breakpoint it comes to, the others at the first.
    Continue(Followed),
    /// The wave alone at the next breakpoint it comes to.
    Run(Followed),
}

impl Stops {
    fn probe(&self, debug: &DebugMemory, breakpoints: [u64; BREAKPOINTS], program: usize) -> DebugProbe {
        let mut probe = DebugProbe { breaks: [0, u32::MAX], program: program as u32, ..debug.probe(breakpoints) };
        match *self {
            Self::Breakpoints => {}
            Self::Step(wave) => {
                probe.breaks = [0, 0];
                probe.follow = Some(wave.identity);
                probe.step_at = Some(wave.executed + 1);
            }
            Self::Continue(wave) => {
                probe.breaks = [wave.executed + 1, u32::MAX];
                probe.follow = Some(wave.identity);
            }
            Self::Run(wave) => {
                probe.breaks = [wave.executed + 1, OTHERS];
                probe.follow = Some(wave.identity);
            }
        }
        probe
    }

    fn followed(&self) -> Option<Followed> {
        match *self {
            Self::Breakpoints => None,
            Self::Step(wave) | Self::Continue(wave) | Self::Run(wave) => Some(wave),
        }
    }
}

/// The translations a run makes again.
pub struct Probes {
    /// The jumps to write over the translations' first dwords: where, and the words.
    pub jumps: Vec<(u64, [u32; 5])>,
    /// The breakpoints, or the followed wave's program, no translation stops at, with why.
    pub refused: Vec<(u64, String)>,
}

impl Probes {
    /// Makes the translations of `records` that hold `breakpoints`, and the followed wave's, again
    /// with probes for `stops`, from the snapshot's guest code in `memory`, and puts them in
    /// `debug`'s code memory. A step stops nothing at breakpoints, so only the stepped wave's
    /// program is made again.
    pub fn make(records: &[TranslationRecord], targets: &TranslationTargets, breakpoints: &[Breakpoint], stops: Stops, memory: &Memory, debug: &DebugMemory) -> Self {
        let mut held: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
        let mut refused = Vec::new();
        if !matches!(stops, Stops::Step(_)) {
            for breakpoint in breakpoints {
                let holders: Vec<usize> = records.iter().enumerate().filter(|(_, record)| record.covers(breakpoint.address)).map(|(k, _)| k).collect();
                if holders.is_empty() {
                    refused.push((breakpoint.address, "no translation of the frame holds it".to_string()));
                }
                for k in holders {
                    held.entry(k).or_default().push(breakpoint.address);
                }
            }
        }
        if let Some(wave) = stops.followed() {
            held.entry(wave.program).or_default();
        }
        let snapshot = memory.view(true);
        let read = |address: u64, dwords: usize| {
            let mut bytes = vec![0u8; 4 * dwords];
            snapshot.read(address, &mut bytes).then(|| bytes.chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().expect("four bytes"))).collect())
        };
        let (mut jumps, mut offset) = (Vec::new(), 0);
        for (k, addresses) in held {
            let Some(record) = records.get(k) else {
                refused.push((0, format!("the followed wave's program {k} is not a translation of the frame")));
                continue;
            };
            let mut list = [0u64; BREAKPOINTS];
            for (slot, &address) in list.iter_mut().zip(&addresses) {
                *slot = address;
            }
            let at = addresses.first().copied().unwrap_or(record.request.guest_address);
            let refuse = |why: String| (at, why);
            if addresses.len() > BREAKPOINTS {
                refused.push(refuse(format!("more than {BREAKPOINTS} breakpoints in one program")));
            }
            let probe = stops.probe(debug, list, k);
            // Descriptors converted where used rather than in place, so that the SGPRs keep the
            // guest's T#s and V#s for the debugger's views at every instruction.
            let probed = record.translate(targets, &read, |interface| {
                interface.debug_probe = Some(probe);
                interface.in_place_descriptors = false;
            });
            let original = record.translate(targets, &read, |_| {});
            let artifact = match (probed, original) {
                // The dispatch gives the waves the original's registers: the probes may not ask
                // for more.
                (Ok(probed), Ok(original)) if probed.pgm_rsrc1 & RSRC1_VGPRS <= original.pgm_rsrc1 & RSRC1_VGPRS && probed.pgm_rsrc2 == original.pgm_rsrc2 => probed,
                (Ok(probed), Ok(original)) => {
                    refused.push(refuse(format!("with probes the program asks rsrc1 0x{:x} rsrc2 0x{:x} where the dispatch gives 0x{:x} 0x{:x}", probed.pgm_rsrc1, probed.pgm_rsrc2, original.pgm_rsrc1, original.pgm_rsrc2)));
                    continue;
                }
                (Err(error), _) | (_, Err(error)) => {
                    refused.push(refuse(error));
                    continue;
                }
            };
            let placed = debug.put_code(offset, &artifact.code).and_then(|at| Some((at, DebugProbe::entry_jump(targets.isa, at)?)));
            match placed {
                Some((code, jump)) => {
                    note!("{stops:?}: guest program 0x{:x} made again with probes at {addresses:x?}, {} dwords at 0x{code:x}, entered from 0x{:x}", record.request.guest_address, artifact.code.len(), record.host_address);
                    jumps.push((record.host_address, jump));
                    offset = (offset + 4 * artifact.code.len()).next_multiple_of(CODE_ALIGNMENT);
                }
                None => refused.push(refuse(format!("no room in the debug code memory ({} bytes) or no jump for {:?}", debug.code_bytes(), targets.isa))),
            }
        }
        Self { jumps, refused }
    }

    /// What the probes stopped in the run: how many waves came to a stop, and the records of
    /// the first of them.
    pub fn stopped(debug: &DebugMemory) -> (u32, Vec<Stopped>) {
        let mut count = [0u8; 4];
        if !debug.read_probes(0, &mut count) {
            return (0, Vec::new());
        }
        let count = u32::from_le_bytes(count);
        let mut record = vec![0u8; RECORD_BYTES as usize];
        let stopped = (0..u64::from(count.min(DebugMemory::CAPACITY)))
            .filter_map(|k| debug.read_probes(RECORDS_OFFSET + k * RECORD_BYTES, &mut record).then(|| Stopped::decode(&record)).flatten())
            .collect();
        (count, stopped)
    }
}
