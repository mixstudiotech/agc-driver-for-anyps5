//! Offline replay of an AGC call capture (PLAN.html §15.3). No GPU and no game: the captured
//! calls run through the driver's own encoders, table conversion and Patch code.
//!
//! - `stats <capture>`: what each frame holds.
//! - `check <capture> [a..b]`: every call through the encoders; the errors by export.
//! - `dump <capture> [a..b] [--address X]`: host packets and source calls per submission.
//! - `diff <capture> [a..b] [--save FILE] [--against FILE]`: compare record-time host words.
//! - `state <capture> --frame N --draw K [--bank cx|sh|uc] [--register R]`: registers at a draw.
//! - `outline <capture> [a..b]`: the markers, draws and dispatches of the frames (b exclusive), a
//!   draw with its targets and a dispatch with its program.
//! - `targets <capture> [a..b]`: the calls that write colour target registers, in call order with
//!   their threads and the draws between them.
//! - `shaders <directory> [--address X]`: the wave-wide and atomic instructions of the guest
//!   programs a run dumped (`APS5_AGC_SHADER_DUMP`); with an address, where one program has them.
//! - `expansion <directory> [--work FILE]`: what translation adds to the dumped programs, by
//!   instruction class; with an agc-player `--programs` listing of the same run, weighed by waves.
//!   With `--address X`, the time each phase of one program's translation takes.
//! - `bench <capture> [a..b]`: per frame, the calls, register writes, nanoseconds a call and heap
//!   allocations of the record path (PLAN §5.5: at most 50 ns a call on average, none).

mod bench;
mod causes;
mod check;
mod diff;
mod dump;
mod expansion;
mod heap;
mod replay;
mod shaders;
mod spills;
mod state;
mod stats;
mod targets;

use agcdrv::ir::RegisterBank;
use replay::{AddressRange, Frames};
use std::error::Error;
use std::path::Path;
use std::process::ExitCode;

// A heap for each thread, and a count of the record path's allocations for `bench`.
#[global_allocator]
static ALLOCATOR: bench::CountingAllocator = bench::CountingAllocator;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match Invocation::parse(&args) {
        Ok(invocation) => invocation.run(),
        Err(error) => {
            eprintln!("agc-replay: {error}");
            eprintln!(concat!(
                "usage: agc-replay stats <capture>\n",
                "       agc-replay check|bench <capture> [a..b]\n",
                "       agc-replay dump <capture> [a..b] [--address X]\n",
                "       agc-replay diff <capture> [a..b] [--save FILE] [--against FILE]\n",
                "       agc-replay state <capture> --frame N --draw K [--bank cx|sh|uc] [--register R]\n",
                "       agc-replay outline|targets <capture> [a..b]\n",
                "       agc-replay shaders <directory> [--address X]\n",
                "       agc-replay expansion <directory> [--work FILE | --address X]\n",
                "Draw numbers start at 1. Register filters accept host names, bank-relative dwords or byte addresses.",
            ));
            ExitCode::from(2)
        }
    }
}

struct Invocation<'a> {
    mode: &'a str,
    directory: &'a Path,
    frames: Frames,
    address: Option<u64>,
    save: Option<&'a Path>,
    against: Option<&'a Path>,
    work: Option<&'a Path>,
    state: Option<state::Selection<'a>>,
}

impl<'a> Invocation<'a> {
    fn parse(args: &'a [String]) -> Result<Self, String> {
        let [mode, directory, options @ ..] = args else { return Err("expected a mode and capture directory".into()) };
        let mode = mode.as_str();
        if !matches!(mode, "stats" | "check" | "bench" | "dump" | "diff" | "state" | "outline" | "targets" | "shaders" | "expansion") {
            return Err(format!("unknown mode {mode}"));
        }
        let (mut frames, mut address, mut save, mut against, mut work) = (None, None, None, None, None);
        let (mut frame, mut draw, mut bank, mut register) = (None, None, None, None);
        let mut options = options.iter().map(String::as_str);
        while let Some(option) = options.next() {
            let mut value = || options.next().ok_or_else(|| format!("{option} needs a value"));
            match option {
                "--address" if matches!(mode, "dump" | "shaders" | "expansion") && address.is_none() => {
                    address = Some(AddressRange::parse_number(value()?).map_err(|_| "invalid address")?);
                }
                "--save" if mode == "diff" && save.is_none() => save = Some(Path::new(value()?)),
                "--against" if mode == "diff" && against.is_none() => against = Some(Path::new(value()?)),
                "--work" if mode == "expansion" && work.is_none() => work = Some(Path::new(value()?)),
                "--frame" if mode == "state" && frame.is_none() => {
                    frame = Some(value()?.parse().map_err(|_| "invalid frame number")?)
                }
                "--draw" if mode == "state" && draw.is_none() => {
                    draw = Some(value()?.parse().map_err(|_| "invalid draw number")?)
                }
                "--bank" if mode == "state" && bank.is_none() => {
                    bank = Some(match value()? {
                        "cx" => RegisterBank::Context,
                        "sh" => RegisterBank::Shader,
                        "uc" => RegisterBank::UserConfig,
                        _ => return Err("bank must be cx, sh or uc".into()),
                    })
                }
                "--register" if mode == "state" && register.is_none() => register = Some(value()?),
                argument
                    if matches!(mode, "check" | "bench" | "dump" | "diff" | "outline" | "targets")
                        && !argument.starts_with('-')
                        && frames.is_none() =>
                {
                    frames = Some(argument)
                }
                _ => return Err(format!("unexpected {mode} argument {option}")),
            }
        }
        let state = if mode == "state" {
            Some(state::Selection {
                frame: frame.ok_or("state needs --frame N")?,
                draw: draw.filter(|&draw| draw != 0).ok_or("state needs --draw K (K >= 1)")?,
                bank,
                register,
            })
        } else {
            None
        };
        Ok(Self {
            mode,
            directory: Path::new(directory),
            frames: Frames::parse(frames)?,
            address,
            save,
            against,
            work,
            state,
        })
    }

    fn run(self) -> ExitCode {
        match self.mode {
            "stats" => stats::run(self.directory),
            "check" => check::run(self.directory, &self.frames),
            "bench" => bench::run(self.directory, &self.frames),
            "dump" => Self::report(dump::run(self.directory, &self.frames, self.address)),
            "diff" => Self::report(diff::run(self.directory, &self.frames, self.save, self.against)),
            "state" => Self::report(state::run(self.directory, self.state.expect("state options were required"))),
            "outline" => Self::report(state::outline(self.directory, &self.frames)),
            "targets" => Self::report(targets::run(self.directory, &self.frames)),
            "shaders" => Self::report(shaders::run(self.directory, self.address)),
            "expansion" => Self::report(match self.address {
                Some(address) => expansion::time_one(self.directory, address),
                None => expansion::run(self.directory, self.work),
            }),
            _ => unreachable!("validated replay mode"),
        }
    }

    fn report(result: Result<bool, Box<dyn Error>>) -> ExitCode {
        match result {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(error) => {
                eprintln!("agc-replay: {error}");
                ExitCode::FAILURE
            }
        }
    }
}
