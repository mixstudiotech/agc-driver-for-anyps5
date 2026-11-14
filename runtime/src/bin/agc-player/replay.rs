//! The replay end (PLAN.html §15.7, R-C): Razor GPU's replay program, on the host.
//!
//! Razor uploads replay.elf to the target and starts it suspended. psdb runs a guest ELF through
//! the loader its `PSDB_LOADER` names, and `agc-player` is that loader: `agc-player <…/replay.elf>
//! [options]` does on the host what replay.elf does on a PS5. Like replay.elf (0x42D7A0) it opens
//! the DECI5 replay channels, 0x30004 for commands and 0x30010 for immediate commands, here
//! through psdb's channel socket (`PSDB_DECI5`; frames `u32 size, u32 type, payload`, size counting
//! type and payload; type 1 open, 2 data, 3 close). On each channel Razor's messages are a 24-byte
//! header {request id, command, payload size, status, 0} and the payload; the answer has the
//! request's id and command, the answer's size and status, then its payload (replay.elf 0x42D640).
//! The channels are byte streams: a message can arrive in pieces, or several in one piece.
//!
//! What runs is the snapshot the capture names (`Identity`), not Razor's replay stream: loading
//! the stream (command 2) finds the name, checks the file and maps the snapshot as the player does
//! (`Replay`); a position (EnableUpToBatchN, command 6) runs the frame up to that batch once it is
//! answered. Answered so far besides: the status (0), the SoC id (31), the view mode (7) and the
//! display settings (27, 28, 29). Every other command gets the status replay.elf gives a command
//! it does not support, 0x80001, after its payload is read and dropped. Each command is logged
//! once by number and size.
//!
//! The Shader Debugger reads and writes the debugged process's memory at GPU addresses through
//! TMAPI: shader code to disassemble, and `s_trap` dwords over it for breakpoints. Here those
//! addresses are the snapshot's, not this process's, so the replay end offers psdb its memory
//! (channel frame type 4) and serves the reads from the snapshot. What the debugger writes stays
//! beside the snapshot (`ReplayEnd::written`), and reads see it.

use super::breakpoints::{Breakpoint, Followed, Probes, Stops};
use super::frame::Frame;
use super::gpusdp::{self, Action, Gpusdp};
use super::{Patches, Player};
use agcdrv::gpu::agc::program::TranslationRecord;
use agcdrv::gpu::agc::snapshot::file::{Identity, Index, QueueId};
use shader::debug_probe::Stopped;
use std::collections::{BTreeMap, HashMap};
use std::io::{self, Read, Seek, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::{Duration, Instant};

const COMMANDS: u32 = 0x30004;
const IMMEDIATE: u32 = 0x30010;
const OPEN: u32 = 1;
const DATA: u32 = 2;
const CLOSE: u32 = 3;
/// psdb's memory requests (psdb `channels.rs`): number 0 offers this process's memory, numbers
/// from 1 are psdb's requests {u32 operation (0 read, 1 write), u64 address, u64 bytes to read or
/// the bytes to write}, answered with the number, a u32 result and the bytes or the u64 count.
const MEMORY: u32 = 4;
/// The most one memory request reads (TMAPI asks for 16 KiB at a time; psdb allows 64 KiB).
const MEMORY_RANGE: u64 = 64 << 10;
const HEADER: usize = 24;
/// replay.elf's status for a command it does not support (8 and 9); 0x80000 is an unknown one.
const UNSUPPORTED: u32 = 0x80001;
/// replay.elf's status for a command whose payload has the wrong size (0x427FC0).
const MALFORMED: u32 = 0x80002;
/// The view mode replay.elf rejects (0x4261D0, "Unrecognized view mode").
const BAD_VIEW_MODE: u32 = 0x8000F;
/// The base PS5's main SoC id (sceKernelGetMainSocId on a CFI-2014 console, firmware 13.60;
/// AnyPS5 docs/dev/debt/libkernel.md): Razor GPU gets it with command 31, and a PS5 Pro would
/// have 0x840FC0 with the low five bits cleared. The frames replayed here are a base PS5's.
const MAIN_SOC_ID: u32 = 0x840F80;
/// Payloads up to this size are kept for the command; larger ones are read and dropped.
const KEPT_PAYLOAD: u64 = 64 << 10;
/// The settings of what the replay shows, which replay.elf hands to its core, with their payload
/// sizes: SetVisualization (10, 0x426240: u32 to vfunc +360, the visualization object),
/// SetChannelMask (17, 0x4267A0: a target of 0 to 2 and four channel bytes to +432),
/// SetSdrTvEmulation (27, 0x426910: bool and f32 to +280), SetHdrTonemapping (28, 0x426940: u32
/// to +288), SetOverlays (29, 0x426960: to +552 and +560), SetRtVisualization (11, 0x4262A0: 92
/// bytes to +376) and the two 84-byte target visualizations (12, 0x4263B0, to +384; 13, 0x4264D0,
/// to +392). SetBatchTextures (15, 0x422B50: {u32, u32 count, u32 mask} and 40 bytes for each set
/// bit, to +416) is one of them too. Razor drops the replay when one is refused.
const SETTINGS: [(u32, usize); 8] = [(10, 4), (11, 92), (12, 84), (13, 84), (17, 8), (27, 8), (28, 4), (29, 48)];
const SET_BATCH_TEXTURES: u32 = 15;
/// replay.elf's answers to a load that failed (0x58F6A0, by ReplayApp_LoadReplay's result):
/// the stream could not be read (4), it is malformed (5).
const LOAD_UNREADABLE: u32 = 0x80008;
const LOAD_MALFORMED: u32 = 0x80009;
/// replay.elf's answer to a load whose replay core failed (6).
const LOAD_FAILED: u32 = 0x8000A;
/// replay.elf's answer to a position it cannot take (EnableUpToBatchN, 0x4260F0).
const BAD_POSITION: u32 = 0x8000E;

/// LZ4's block format, which the capture's and the replay stream's memory chunks use: sequences
/// of a token (literals in the high nibble, match length less 4 in the low; 15 continues in
/// bytes that add up to one below 255), the literals, then a u16 offset back into the output and
/// the match, except in the last sequence.
struct Lz4;

impl Lz4 {
    fn block(input: &[u8], bytes: usize) -> Option<Vec<u8>> {
        let mut output = Vec::with_capacity(bytes);
        let mut at = 0;
        let length = |at: &mut usize, nibble: usize| -> Option<usize> {
            let mut length = nibble;
            if nibble == 15 {
                loop {
                    let byte = *input.get(*at)?;
                    *at += 1;
                    length += usize::from(byte);
                    if byte != 255 {
                        break;
                    }
                }
            }
            Some(length)
        };
        while at < input.len() {
            let token = usize::from(input[at]);
            at += 1;
            let literals = length(&mut at, token >> 4)?;
            output.extend_from_slice(input.get(at..at + literals)?);
            at += literals;
            if at == input.len() {
                break;
            }
            let offset = usize::from(u16::from_le_bytes(input.get(at..at + 2)?.try_into().ok()?));
            at += 2;
            let matched = length(&mut at, token & 15)? + 4;
            let start = output.len().checked_sub(offset).filter(|_| offset > 0)?;
            for place in 0..matched {
                output.push(output[start + place]);
            }
        }
        (output.len() == bytes).then_some(output)
    }
}

/// The loaded snapshot, mapped as the player maps it, and how Razor numbers its batches.
struct Replay {
    player: Player,
    frame: Frame,
    /// The frame's draws and dispatches by Razor's queue slot, in the order Razor numbers the
    /// batches of the queue: graphics 0, the first compute queue 3, guest compute queue i 4 + i
    /// (as agc-razor writes the capture).
    batches: HashMap<u8, Vec<usize>>,
}

impl Replay {
    fn open(identity: &Identity) -> agcdrv::Result<Self> {
        let mut file = std::fs::File::open(&identity.path).map_err(|error| agcdrv::Error::invalid(format!("{}: {error}", identity.path.display())))?;
        let index = Index::read(&mut file).map_err(|error| agcdrv::Error::invalid(format!("the snapshot's index: {error}")))?;
        let mut player = Player::open(index, &mut file, None, true)?;
        // Translations made again for breakpoints come out as the snapshot's did.
        for (name, value) in &player.index.translation_switches {
            std::env::set_var(name, value);
        }
        let frame = Frame::read(&player.index, &player.memory);
        player.waits = frame.waits().into_iter().map(|(_, wait, _)| wait).collect();
        let mut batches: HashMap<u8, Vec<usize>> = HashMap::new();
        for event in &frame.events {
            let (Some(work), Some(slot)) = (event.work, Self::slot(player.index.batches[event.batch].queue)) else { continue };
            batches.entry(slot).or_default().push(work);
        }
        player.initialize()?;
        Ok(Self { player, frame, batches })
    }

    /// The PS5 programs the draw or dispatch `work` runs: the translation records of its host
    /// programs.
    fn programs(&self, work: usize) -> impl Iterator<Item = &TranslationRecord> {
        let event = self.frame.events.iter().find(|event| event.work == Some(work));
        // The frame keeps bits 39:8 of each host address (PGM_LO); host programs are at 2 TiB.
        event.into_iter().flat_map(|event| event.programs).filter(|&program| program != 0).filter_map(|program| {
            self.player.index.translations.iter().find(|record| (record.host_address >> 8) as u32 == program)
        })
    }

    fn slot(queue: QueueId) -> Option<u8> {
        match queue {
            QueueId::Graphics => Some(0),
            QueueId::Compute => Some(3),
            QueueId::ComputeQueue(index) => u8::try_from(4 + usize::from(index)).ok().filter(|&slot| slot < 67),
            QueueId::Driver => None,
        }
    }

    /// Runs the frame from the snapshot's memory with everything after `last` (a draw or
    /// dispatch, all of the frame when none) taken out, the translations that hold
    /// `breakpoints` (or the followed wave's) made again with probes that stop waves as `stops`
    /// says (`breakpoints`). Returns how long it took and, when probes ran, how many waves came
    /// to a stop and the records of the first.
    fn run(&mut self, last: Option<usize>, breakpoints: &[Breakpoint], stops: Stops) -> agcdrv::Result<(Duration, Option<(u32, Vec<Stopped>)>)> {
        let started = Instant::now();
        let patches = last.map_or(Patches(Vec::new()), |last| Patches::after(&self.frame, last));
        let probes = match (&self.player.memory.debug, &self.player.index.translation_targets) {
            (Some(debug), Some(targets)) if !breakpoints.is_empty() || !matches!(stops, Stops::Breakpoints) => {
                Some(Probes::make(&self.player.index.translations, targets, breakpoints, stops, &self.player.memory, debug))
            }
            _ => None,
        };
        self.player.prepare(&patches, true, &[]);
        let probed = probes.as_ref().is_some_and(|probes| !probes.jumps.is_empty());
        if let Some(probes) = &probes {
            for (address, why) in &probes.refused {
                note!("breakpoint 0x{address:x} cannot stop waves: {why}");
            }
            for (address, jump) in &probes.jumps {
                self.player.memory.write_words(*address, jump);
            }
        }
        if probed {
            if let Some(debug) = &self.player.memory.debug {
                debug.clear_probes();
            }
            self.player.invalidate()?;
        }
        self.player.warm()?;
        self.player.play(&patches)?;
        let stopped = self.player.memory.debug.as_ref().filter(|_| probed).map(Probes::stopped);
        Ok((started.elapsed(), stopped))
    }
}

pub struct ReplayEnd {
    link: TcpStream,
    channels: [Channel; 2],
    logged: Vec<u32>,
    /// Set by command 7, reported by the status; replay.elf's core starts with 1 (0x430C40).
    view_mode: u32,
    /// The snapshot the loaded replay stream names, mapped.
    loaded: Option<Replay>,
    /// Whether the memory is not yet what the position says.
    stale: bool,
    /// Where Razor asked the replay to run to (command 6): the queue's slot, the batch and the
    /// command's other two fields.
    position: Option<(u8, u32, u32, bool)>,
    /// The display settings Razor sent (`SETTINGS`), by command, for the replay to come.
    settings: HashMap<u32, Vec<u8>>,
    /// The Shader Debugger's channel.
    gpusdp: Gpusdp,
    /// The bytes the Shader Debugger wrote that differ from the snapshot's, by GPU address: its
    /// `s_trap` breakpoints.
    written: BTreeMap<u64, u8>,
    /// The breakpoints the last run had probes at.
    breakpoints: Vec<Breakpoint>,
    /// Memory requests served, for the log.
    memory_reads: u64,
}

/// Razor's messages on one channel: the header being read, then the payload still to come.
struct Channel {
    protocol: u32,
    header: Vec<u8>,
    request: Option<Request>,
}

struct Request {
    id: u32,
    command: u32,
    size: u64,
    remaining: u64,
    payload: Vec<u8>,
}

impl ReplayEnd {
    pub fn serve(program: &Path, options: &[String]) -> Result<(), String> {
        let address = std::env::var("PSDB_DECI5")
            .map_err(|_| "PSDB_DECI5 is not set: agc-razor runs Razor's replay program only as psdb's loader".to_string())?;
        note!("replay end for {}, options {options:?}", program.display());
        let link = TcpStream::connect(&address).map_err(|error| format!("psdb channels at {address}: {error}"))?;
        link.set_nodelay(true).map_err(|error| error.to_string())?;
        let channel = |protocol| Channel { protocol, header: Vec::with_capacity(HEADER), request: None };
        let mut end = Self {
            link,
            channels: [channel(COMMANDS), channel(IMMEDIATE)],
            logged: Vec::new(),
            view_mode: 1,
            loaded: None,
            stale: false,
            position: None,
            settings: HashMap::new(),
            gpusdp: Gpusdp::default(),
            written: BTreeMap::new(),
            breakpoints: Vec::new(),
            memory_reads: 0,
        };
        for protocol in [COMMANDS, IMMEDIATE, gpusdp::PROTOCOL] {
            end.open(protocol).map_err(|error| format!("opening {protocol:#x}: {error}"))?;
        }
        end.send(MEMORY, 0, &std::process::id().to_le_bytes()).map_err(|error| format!("offering the memory: {error}"))?;
        note!("replay channels {COMMANDS:#x} and {IMMEDIATE:#x} open");
        loop {
            let Some((kind, protocol, bytes)) = end.frame().map_err(|error| error.to_string())? else {
                note!("psdb closed the channels");
                return Ok(());
            };
            match kind {
                DATA if protocol == gpusdp::PROTOCOL => end.debugger(&bytes).map_err(|error| format!("channel {protocol:#x}: {error}"))?,
                DATA => end.received(protocol, &bytes).map_err(|error| format!("channel {protocol:#x}: {error}"))?,
                MEMORY => {
                    end.memory(protocol, &bytes).map_err(|error| format!("memory request {protocol}: {error}"))?;
                    end.catch_up();
                }
                CLOSE => {
                    note!("psdb closed channel {protocol:#x}");
                    return Ok(());
                }
                _ => return Err(format!("unexpected channel frame type {kind}")),
            }
        }
    }

    /// replay.elf's DECI5 open: the protocol, 1, 1 and the name "ReplayProtocol".
    fn open(&mut self, protocol: u32) -> io::Result<()> {
        let mut body = [1u32, 1].iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>();
        let mut name = [0u8; 32];
        name[..14].copy_from_slice(b"ReplayProtocol");
        body.extend_from_slice(&name);
        self.send(OPEN, protocol, &body)?;
        match self.frame()? {
            Some((OPEN, answered, result)) if answered == protocol && result == [0; 4] => Ok(()),
            Some((_, _, result)) => Err(io::Error::other(format!("psdb refused it: {result:02x?}"))),
            None => Err(io::ErrorKind::UnexpectedEof.into()),
        }
    }

    fn frame(&mut self) -> io::Result<Option<(u32, u32, Vec<u8>)>> {
        let mut size = [0u8; 4];
        match self.link.read_exact(&mut size) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(error) => return Err(error),
        }
        let size = u32::from_le_bytes(size) as usize;
        if size < 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "channel frame too short"));
        }
        let mut body = vec![0; size];
        self.link.read_exact(&mut body)?;
        let word = |at: usize| u32::from_le_bytes(body[at..at + 4].try_into().unwrap());
        Ok(Some((word(0), word(4), body[8..].to_vec())))
    }

    fn send(&mut self, kind: u32, protocol: u32, bytes: &[u8]) -> io::Result<()> {
        let mut frame = Vec::with_capacity(12 + bytes.len());
        frame.extend_from_slice(&((8 + bytes.len()) as u32).to_le_bytes());
        frame.extend_from_slice(&kind.to_le_bytes());
        frame.extend_from_slice(&protocol.to_le_bytes());
        frame.extend_from_slice(bytes);
        self.link.write_all(&frame)
    }

    /// The Shader Debugger's bytes: each command it completes is answered, the header and each
    /// payload unit as a write of its own (`gpusdp`).
    fn debugger(&mut self, bytes: &[u8]) -> io::Result<()> {
        for command in self.gpusdp.received(bytes) {
            let (units, action) = self.gpusdp.answer(&command);
            for unit in units {
                self.send(DATA, gpusdp::PROTOCOL, &unit)?;
            }
            if let Some(action) = action {
                self.act(action)?;
            }
        }
        Ok(())
    }

    /// Steps, resumes or runs a wave as the Shader Debugger asked: runs the frame again with the
    /// stops that make, puts what stopped in the overview and sends a STOP notification. After a
    /// step or a run the debugger waits for it whatever came of it; after resuming, only when
    /// some wave stopped.
    fn act(&mut self, action: Action) -> io::Result<()> {
        let one = |wave: u32, state: Stopped, how: fn(Followed) -> Stops| (wave, state.clone(), Followed::of(&state).map(how));
        let (wave, state, stops) = match action {
            Action::Step(wave, state) => one(wave, state, Stops::Step),
            Action::Run(wave, state) => one(wave, state, Stops::Run),
            Action::Resume(followed) => {
                let stops = followed.as_ref().and_then(Followed::of).map_or(Stops::Breakpoints, Stops::Continue);
                if let Some(stopped) = self.debug_run(stops).filter(|stopped| !stopped.is_empty()) {
                    let halted = stopped.into_iter().map(|wave| (self.trap(&wave), wave)).collect();
                    self.gpusdp.halt(halted);
                    self.stop()?;
                }
                return Ok(());
            }
        };
        match stops {
            Some(stops) => {
                // The wave's new stop, if it came to one; else it ended.
                let next = self.debug_run(stops).and_then(|stopped| stopped.into_iter().find(|next| next.identity == state.identity));
                note!("{stops:?}: wave {wave:#x} from 0x{:x} ({} instructions) {}", state.address, state.executed, next.as_ref().map_or("ended".to_string(), |next| format!("stopped at 0x{:x} ({} instructions)", next.address, next.executed)));
                let next = next.map(|next| (self.trap(&next), next));
                self.gpusdp.set(wave, next);
            }
            None => note!("wave {wave:#x} cannot go on: its program left no SGPRs to count its instructions in"),
        }
        self.stop()
    }

    /// The STOP notification: the overview changed.
    fn stop(&mut self) -> io::Result<()> {
        let stop = self.gpusdp.stop(std::process::id());
        self.send(DATA, gpusdp::PROTOCOL, &stop)
    }

    /// The `s_trap` operand of the breakpoint a wave stopped at; 0 where it stopped after a step.
    fn trap(&self, stopped: &Stopped) -> u8 {
        self.breakpoints.iter().find(|breakpoint| breakpoint.address == stopped.address).map_or(0, |breakpoint| breakpoint.trap)
    }

    /// psdb's memory request `number`: a read sees what the debugger wrote over the snapshot's
    /// memory as it is now, and returns the bytes mapped from the address on; a write keeps the
    /// bytes that differ from the snapshot's. Without a loaded snapshot both fail.
    fn memory(&mut self, number: u32, request: &[u8]) -> io::Result<()> {
        let field = |at: usize| request.get(at..at + 8).map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap()));
        let operation = request.get(..4).map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()));
        let mut answer = 0u32.to_le_bytes().to_vec();
        match (operation, field(4), &self.loaded) {
            (Some(0), Some(address), Some(replay)) if request.len() == 20 => {
                let asked = field(12).unwrap();
                let mut bytes = vec![0; asked.min(MEMORY_RANGE) as usize];
                let count = replay.player.memory.read_mapped(address, &mut bytes);
                bytes.truncate(count);
                for (&at, &byte) in self.written.range(address..address + count as u64) {
                    bytes[(at - address) as usize] = byte;
                }
                self.memory_reads += 1;
                if self.memory_reads.is_power_of_two() {
                    note!("the debugger read {count} of {asked} bytes at {address:#x} (read {} times)", self.memory_reads);
                }
                answer.extend_from_slice(&bytes);
            }
            (Some(1), Some(address), Some(replay)) => {
                let data = &request[12..];
                let mut held = vec![0; data.len()];
                let count = replay.player.memory.read_mapped(address, &mut held);
                for (offset, (&byte, &snapshot)) in data[..count].iter().zip(&held).enumerate() {
                    let at = address + offset as u64;
                    if byte == snapshot {
                        self.written.remove(&at);
                    } else {
                        self.written.insert(at, byte);
                    }
                }
                note!("the debugger wrote {count} of {} bytes at {address:#x}: {:02x?} over {:02x?}", data.len(), &data[..count.min(16)], &held[..count.min(16)]);
                answer.extend_from_slice(&(count as u64).to_le_bytes());
                // A new breakpoint is hit when the replay runs the work again, as on a PS5 that
                // replays the frame over and over.
                // While waves are halted a new breakpoint waits for them to go on, as on a PS5.
                let breakpoints = Breakpoint::all(&self.written, &replay.player.memory);
                if breakpoints.iter().any(|breakpoint| !self.breakpoints.contains(breakpoint)) && !self.gpusdp.has_halted() {
                    self.stale = true;
                }
            }
            _ => {
                note!("memory request {number} refused: {} bytes, {}", request.len(), if self.loaded.is_some() { "malformed" } else { "no snapshot loaded" });
                answer = 1u32.to_le_bytes().to_vec();
            }
        }
        self.send(MEMORY, number, &answer)
    }

    fn received(&mut self, protocol: u32, mut bytes: &[u8]) -> io::Result<()> {
        let index = self.channels.iter().position(|channel| channel.protocol == protocol)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "data on a channel this end did not open"))?;
        while !bytes.is_empty() {
            let channel = &mut self.channels[index];
            match &mut channel.request {
                None => {
                    let take = (HEADER - channel.header.len()).min(bytes.len());
                    channel.header.extend_from_slice(&bytes[..take]);
                    bytes = &bytes[take..];
                    if channel.header.len() == HEADER {
                        let word = |at: usize| u32::from_le_bytes(channel.header[at..at + 4].try_into().unwrap());
                        let size = word(8) as u64;
                        channel.request = Some(Request { id: word(0), command: word(4), size, remaining: size, payload: Vec::new() });
                        channel.header.clear();
                    }
                }
                Some(request) => {
                    let take = (request.remaining as usize).min(bytes.len());
                    if request.size <= KEPT_PAYLOAD {
                        request.payload.extend_from_slice(&bytes[..take]);
                    }
                    request.remaining -= take as u64;
                    bytes = &bytes[take..];
                }
            }
            let channel = &mut self.channels[index];
            if channel.request.as_ref().is_some_and(|request| request.remaining == 0) {
                let request = channel.request.take().unwrap();
                self.answer(protocol, request)?;
                self.catch_up();
            }
        }
        Ok(())
    }

    fn answer(&mut self, protocol: u32, request: Request) -> io::Result<()> {
        let (status, payload) = match request.command {
            0 => (0, self.status()),
            2 => self.load_from_file(protocol, &request)?,
            6 => (self.run_to(&request), Vec::new()),
            7 => (self.set_view_mode(&request), Vec::new()),
            command if SETTINGS.contains(&(command, request.payload.len()))
                || (command == SET_BATCH_TEXTURES && request.payload.len() >= 12 && (request.payload.len() - 12) % 40 == 0) =>
            {
                self.settings.insert(command, request.payload.clone());
                (0, Vec::new())
            }
            // replay.elf 0x4269E0 (handler class 0x59CB78: no input, 4 bytes out).
            31 => (0, MAIN_SOC_ID.to_le_bytes().to_vec()),
            _ => (UNSUPPORTED, Vec::new()),
        };
        if !self.logged.contains(&request.command) {
            self.logged.push(request.command);
            let what = if status == UNSUPPORTED { "not done yet: answered unsupported" } else { "answered" };
            note!("replay command {} on {protocol:#x}, {} bytes, {what} (status {status:#x})", request.command, request.size);
        }
        let mut answer = Vec::with_capacity(HEADER + payload.len());
        for word in [request.id, request.command, payload.len() as u32, status, 0, 0] {
            answer.extend_from_slice(&word.to_le_bytes());
        }
        answer.extend_from_slice(&payload);
        self.send(DATA, protocol, &answer)
    }

    /// replay.elf 0x425F50, 32 bytes (0x427CD0): the application state less one, then the replay
    /// core's fields as its constructor (0x430C40) leaves them: +7924 = 0, +9576 = 1 (set through
    /// vfunc 264 with 1), +10840 = 0, +10848 = 0, +10852 = 0, the application's byte +2528 = 0,
    /// the core's byte +10844 = 0. The application state is 1 once its initialization finished
    /// (0x425080, "Replay app initialized") and 2 once a replay is loaded (ReplayApp_LoadReplay
    /// 0x427500). Razor GPU (gcr_host_replay_core 0x180174900) accepts states 0 to 6 only; -1,
    /// what replay.elf gives before its initialization finished, is "Error retrieving GPU Replay
    /// app status". The view mode (+9576) is command 7's; the batch (+10848), its sub-draw
    /// (+10852, -1 for all of it) and the queue slot (+10844) are EnableUpToBatchN's (0x438DC0).
    fn status(&self) -> Vec<u8> {
        let mut status = Vec::with_capacity(32);
        let (slot, batch, subdraw, _) = self.position.unwrap_or((0, 0, 0, false));
        for word in [u32::from(self.loaded.is_some()), 0, self.view_mode, 0, batch, subdraw, 0, u32::from(slot)] {
            status.extend_from_slice(&word.to_le_bytes());
        }
        status
    }

    /// Command 2, load the replay stream Razor wrote to a file (replay.elf 0x421C70): the payload
    /// is a NUL-terminated path of at least 268 bytes, opened with sceKernelOpen (a /host/ path
    /// here). While it parses, replay.elf writes bare u32s every 500 ms or more, the percentage
    /// read plus one (0x421B20); when parsing ends, 0 or -1 (0x421BF0); then the answer: status
    /// and 16 bytes {err.code, flags, err.detail} (err.code starts at 38). Loading here is
    /// finding the snapshot the capture names in the stream and checking that the file is still
    /// that snapshot; the stream's other chunks are counted by tag (sizes only, they are guest
    /// content). A stream without the name (a capture this end did not make) or naming a
    /// snapshot that changed is malformed; one that cannot be read is unreadable.
    fn load_from_file(&mut self, protocol: u32, request: &Request) -> io::Result<(u32, Vec<u8>)> {
        let answer = |code: u32| [code, 0, 0, 0].iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<u8>>();
        if request.payload.len() < 268 {
            return Ok((MALFORMED, answer(38)));
        }
        let end = request.payload.iter().position(|&byte| byte == 0).unwrap_or(request.payload.len());
        let path = String::from_utf8_lossy(&request.payload[..end]).into_owned();
        let found = match self.scan(protocol, path.strip_prefix("/host/").unwrap_or(&path)) {
            Ok((census, identity)) => {
                note!("replay stream {path}: {census}");
                identity
            }
            Err(error) => {
                note!("replay stream {path}: {error}");
                self.send(DATA, protocol, &(-1i32).to_le_bytes())?;
                return Ok((LOAD_UNREADABLE, answer(38)));
            }
        };
        let checked = match &found {
            Some(identity) => identity.check().map_err(|error| format!("{}: {error}", identity.path.display())).and_then(|same| same.then_some(()).ok_or_else(|| format!("{} is no longer the snapshot the capture was made from", identity.path.display()))),
            None => Err("the stream names no snapshot".to_string()),
        };
        if let Err(why) = checked {
            note!("not loaded: {why}");
            self.send(DATA, protocol, &(-1i32).to_le_bytes())?;
            return Ok((LOAD_MALFORMED, answer(38)));
        }
        let identity = found.expect("checked above");
        let started = Instant::now();
        match Replay::open(&identity) {
            Ok(replay) => {
                let counts: Vec<String> = replay.batches.iter().map(|(slot, works)| format!("slot {slot}: {}", works.len())).collect();
                note!("loaded: snapshot {} mapped in {:?}, {} draws and dispatches ({})", identity.path.display(), started.elapsed(), replay.frame.work, counts.join(", "));
                self.loaded = Some(replay);
                self.refresh_gds();
                self.send(DATA, protocol, &0u32.to_le_bytes())?;
                Ok((0, answer(0)))
            }
            Err(error) => {
                note!("not loaded: {}", error.message);
                self.send(DATA, protocol, &(-1i32).to_le_bytes())?;
                Ok((LOAD_FAILED, answer(38)))
            }
        }
    }

    /// Reads the replay stream at `path`: its header (magic 0x67D28ADD84D247CA, version 14), then
    /// chunks {u32 tag, u32 size, bytes} until ENDS (psdb analysis/razor-gpu/replay-elf/
    /// capture-format.md A.2, A.3), counting them by tag and decoding the memory chunk (DATC: u64
    /// address, u32 bytes, u32, an LZ4 block) at `Identity::ADDRESS`. Sends the progress as it goes.
    fn scan(&mut self, protocol: u32, path: &str) -> io::Result<(String, Option<Identity>)> {
        let mut file = io::BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
        let length = file.get_ref().metadata()?.len();
        let mut header = [0u8; 16];
        file.read_exact(&mut header)?;
        let magic = u64::from_le_bytes(header[..8].try_into().expect("eight bytes"));
        let version = u32::from_le_bytes(header[8..12].try_into().expect("four bytes"));
        let mut chunks = std::collections::BTreeMap::<String, (u64, u64)>::new();
        let (mut ended, mut identity) = (false, None);
        let mut reported = Instant::now();
        while !ended {
            let mut chunk = [0u8; 8];
            if file.read_exact(&mut chunk).is_err() {
                break;
            }
            let tag = String::from_utf8_lossy(&chunk[..4]).into_owned();
            let size = u64::from(u32::from_le_bytes(chunk[4..].try_into().expect("four bytes")));
            let mut skip = size;
            if tag == "DATC" && size >= 16 && identity.is_none() {
                let mut memory = [0u8; 16];
                file.read_exact(&mut memory)?;
                skip -= 16;
                let address = u64::from_le_bytes(memory[..8].try_into().expect("eight bytes"));
                let bytes = u32::from_le_bytes(memory[8..12].try_into().expect("four bytes")) as usize;
                if address == Identity::ADDRESS {
                    let mut block = vec![0; skip as usize];
                    file.read_exact(&mut block)?;
                    skip = 0;
                    identity = Lz4::block(&block, bytes).as_deref().and_then(Identity::decode);
                }
            }
            file.seek_relative(skip as i64)?;
            ended = tag == "ENDS";
            let entry = chunks.entry(tag).or_default();
            entry.0 += 1;
            entry.1 += size;
            if reported.elapsed().as_millis() >= 500 {
                let read = file.stream_position()?;
                self.send(DATA, protocol, &((read * 100 / length.max(1)) as u32 + 1).to_le_bytes())?;
                reported = Instant::now();
            }
        }
        if !ended {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the stream ends before ENDS"));
        }
        let tags: Vec<String> = chunks.iter().map(|(tag, (count, bytes))| format!("{tag} {count}x {bytes} B")).collect();
        Ok((format!("{length} bytes, magic {magic:#x}, version {version}; {}", tags.join(", ")), identity))
    }

    /// Command 6, where to run the replay to (replay.elf 0x4260F0): 24 bytes, {u32 batch, u32,
    /// u8 queue slot at 8, …, u32 flag at 20}. A slot of 67 or more is no queue; graphics slots 1
    /// and 2 are refused (0x8000E); slot 0 goes to the replay core's vfunc +320 (batch, the second
    /// u32, flag), a compute slot to vfunc +568 (slot, batch); replay.elf then marks the replay as
    /// to be run (application byte +2529). Here the replay runs once the answer is out
    /// (`catch_up`).
    fn run_to(&mut self, request: &Request) -> u32 {
        let Ok(payload) = <[u8; 24]>::try_from(request.payload.as_slice()) else {
            return MALFORMED;
        };
        let word = |at: usize| u32::from_le_bytes(payload[at..at + 4].try_into().expect("four bytes"));
        let slot = payload[8];
        let Some(replay) = &self.loaded else { return BAD_POSITION };
        let batch = word(0);
        // A batch of -1 is no batch; one past the queue's last is "Batch index out of range".
        let known = replay.batches.get(&slot).map_or(0, Vec::len);
        if slot >= 67 || slot == 1 || slot == 2 || (batch != u32::MAX && batch as usize >= known) {
            return BAD_POSITION;
        }
        let position = (slot, batch, word(4), word(20) != 0);
        if self.position != Some(position) {
            self.stale = true;
        }
        self.position = Some(position);
        0
    }

    /// Runs the frame up to the position, once it changed or a breakpoint came: the batch's
    /// draw or dispatch and everything the frame ran before it; all of the frame for batch -1.
    /// Waves stopped at a breakpoint go to the Shader Debugger with a STOP notification.
    fn catch_up(&mut self) {
        if !self.stale || self.loaded.is_none() || self.position.is_none() {
            return;
        }
        self.stale = false;
        if let Some(stopped) = self.debug_run(Stops::Breakpoints).filter(|stopped| !stopped.is_empty()) {
            let halted = stopped.into_iter().map(|wave| (self.trap(&wave), wave)).collect();
            self.gpusdp.halt(halted);
            if let Err(error) = self.stop() {
                note!("the STOP notification did not go out: {error}");
            }
        }
    }

    /// Runs the frame up to the position (all of it without one), with the debugger's breakpoints
    /// and `stops`. Returns the waves that stopped, when probes ran.
    fn debug_run(&mut self, stops: Stops) -> Option<Vec<Stopped>> {
        let replay = self.loaded.as_mut()?;
        let (slot, batch) = self.position.map_or((0, u32::MAX), |(slot, batch, _, _)| (slot, batch));
        let last = (batch != u32::MAX).then(|| replay.batches.get(&slot).and_then(|works| works.get(batch as usize)).copied()).flatten();
        let breakpoints = Breakpoint::all(&self.written, &replay.player.memory);
        let result = match replay.run(last, &breakpoints, stops) {
            Ok((took, stopped)) => {
                let programs: Vec<String> = last.map_or_else(Vec::new, |work| {
                    replay.programs(work).map(|record| format!("{:?} {:#x} ({} dwords)", record.request.stage, record.request.guest_address, record.dwords)).collect()
                });
                note!("ran to slot {slot} batch {batch} (work {last:?}) in {took:?}; its programs {programs:?}");
                stopped.map(|(came, waves)| {
                    note!("{came} waves came to a stop ({stops:?}, breakpoints {:x?}); {} recorded", breakpoints.iter().map(|breakpoint| breakpoint.address).collect::<Vec<_>>(), waves.len());
                    waves
                })
            }
            Err(error) => {
                note!("running to slot {slot} batch {batch} failed: {}", error.message);
                None
            }
        };
        self.breakpoints = breakpoints;
        self.refresh_gds();
        result
    }

    /// The GDS as the replay's memory holds it now (the translation's GDS buffer, `shader::gds`),
    /// for the Shader Debugger's READ_GDS.
    fn refresh_gds(&mut self) {
        let Some(replay) = &self.loaded else { return };
        let Some(address) = replay.player.index.translation_targets.as_ref().map(|targets| targets.gds_buffer) else { return };
        let mut bytes = vec![0u8; shader::gds::GDS_BYTES as usize];
        if replay.player.memory.read(address, &mut bytes) {
            self.gpusdp.gds = bytes;
        }
    }

    /// Command 7, the view mode (replay.elf 0x4261D0, handler class 0x59C8F8: exactly 4 bytes in,
    /// nothing out): modes 0 to 4 are kept, others are 0x8000F. With nothing replayed yet the
    /// mode only changes what the status reports.
    fn set_view_mode(&mut self, request: &Request) -> u32 {
        let Ok(mode) = <[u8; 4]>::try_from(request.payload.as_slice()) else {
            return MALFORMED;
        };
        let mode = u32::from_le_bytes(mode);
        if mode as i32 >= 5 {
            return BAD_VIEW_MODE;
        }
        self.view_mode = mode;
        0
    }
}
