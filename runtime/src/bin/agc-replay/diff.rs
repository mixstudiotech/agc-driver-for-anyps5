//! Compares record-time CRCs and saves the words at record and submission boundaries.

use crate::replay::{Call, Capture, Frames, OfflineMemory, Replay, ReplayMemory};
use agcdrv::agc::cmd::tables::TableConverter;
use agcdrv::agc::diag::Event;
use agcdrv::gpu::agc::surface::RenderedImages;
use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const SHOWN: u64 = 10;

/// CRCs are over the little-endian dwords, as in the capture writer.
pub struct WordCrc;

impl WordCrc {
    pub fn of(words: &[u32]) -> u32 {
        let mut hash = crc32fast::Hasher::new();
        for word in words {
            hash.update(&word.to_le_bytes());
        }
        hash.finalize()
    }

    pub fn compare(expected: Option<u32>, words: Option<&[u32]>) -> Option<(u32, Option<u32>)> {
        expected.map(|expected| (expected, words.map(Self::of)))
    }
}

/// Frame, sequence, and buffer number for a submission. Calls have no buffer number.
type EntryKey = (u64, u64, Option<usize>);
type SavedEntries = BTreeMap<EntryKey, SavedWords>;

pub struct SavedWords {
    pub missing_dwords: u32,
    /// An absent payload means the call produced no replayable output. An empty payload is
    /// a successful zero-dword command.
    pub words: Option<Vec<u32>>,
}

pub struct WordFile;

impl WordFile {
    const HEADER: &str = "AGC-REPLAY-WORDS 1";

    fn open(path: &Path) -> io::Result<BufWriter<File>> {
        let mut out = BufWriter::new(File::create(path)?);
        writeln!(out, "{}", Self::HEADER)?;
        Ok(out)
    }

    pub fn read(reader: impl BufRead, frames: &Frames) -> io::Result<SavedEntries> {
        let mut lines = reader.lines();
        if lines.next().transpose()?.as_deref() != Some(Self::HEADER) {
            return Err(io::Error::other("unknown agc-replay word file format"));
        }
        let mut calls = BTreeMap::new();
        for (index, line) in lines.enumerate() {
            let line = line?;
            let invalid = || io::Error::other(format!("invalid agc-replay word file line {}", index + 2));
            let mut columns = line.split_ascii_whitespace();
            let first = columns.next().ok_or_else(invalid)?;
            let submit = first == "submit";
            let frame: u64 =
                if submit { columns.next().ok_or_else(invalid)? } else { first }.parse().map_err(|_| invalid())?;
            let sequence = columns.next().and_then(|sequence| sequence.parse().ok()).ok_or_else(invalid)?;
            if !frames.contains(frame) {
                continue;
            }
            let (buffer, missing_dwords) = if submit {
                let buffer = columns.next().and_then(|index| index.parse().ok()).ok_or_else(invalid)?;
                let missing = columns.next().and_then(|count| count.parse().ok()).ok_or_else(invalid)?;
                (Some(buffer), missing)
            } else {
                (None, 0)
            };
            let words = if columns.clone().next() == Some("-") {
                if columns.count() != 1 {
                    return Err(invalid());
                }
                None
            } else {
                let words = columns
                    .map(|word| u32::from_str_radix(word, 16))
                    .collect::<Result<_, _>>()
                    .map_err(|_| invalid())?;
                Some(words)
            };
            if calls.insert((frame, sequence, buffer), SavedWords { missing_dwords, words }).is_some() {
                return Err(invalid());
            }
        }
        Ok(calls)
    }

    pub fn append(out: &mut impl Write, frame: u64, sequence: u64, words: Option<&[u32]>) -> io::Result<()> {
        write!(out, "{frame} {sequence}")?;
        Self::write_words(out, words)
    }

    fn append_submission(
        out: &mut impl Write,
        frame: u64,
        sequence: u64,
        buffer: usize,
        missing: u32,
        words: &[u32],
    ) -> io::Result<()> {
        write!(out, "submit {frame} {sequence} {buffer} {missing}")?;
        Self::write_words(out, Some(words))
    }

    fn write_words(out: &mut impl Write, words: Option<&[u32]>) -> io::Result<()> {
        match words {
            Some(words) => {
                for word in words {
                    write!(out, " {word:08x}")?;
                }
            }
            None => write!(out, " -")?,
        }
        writeln!(out)
    }
}

#[derive(Default)]
struct Comparison {
    crc_checks: u64,
    crc_differences: u64,
    saved_differences: u64,
    encoding_errors: u64,
    patch_errors: u64,
    incomplete_submissions: u64,
    shown: u64,
}

impl Comparison {
    fn crc(&mut self, frame: u64, sequence: u64, function: &str, expected: Option<u32>, words: Option<&[u32]>) {
        let Some((expected, actual)) = WordCrc::compare(expected, words) else { return };
        self.crc_checks += 1;
        if actual == Some(expected) {
            return;
        }
        self.crc_differences += 1;
        if self.example() {
            let actual = actual.map_or_else(|| "unavailable".into(), |crc| format!("{crc:08x}"));
            println!("frame {frame} call #{sequence} {function} capture CRC {expected:08x} replay CRC {actual}");
            Self::words("replay", words);
        }
    }

    fn saved(
        &mut self,
        (frame, sequence, buffer): EntryKey,
        function: &str,
        expected: Option<SavedWords>,
        words: Option<&[u32]>,
        missing: u32,
    ) {
        if expected
            .as_ref()
            .is_some_and(|expected| expected.words.as_deref() == words && expected.missing_dwords == missing)
        {
            return;
        }
        self.saved_differences += 1;
        if self.example() {
            match buffer {
                Some(index) => {
                    println!("frame {frame} submit #{sequence} buffer {index} {function} differs from saved replay")
                }
                None => println!("frame {frame} call #{sequence} {function} differs from saved replay"),
            }
            if let Some(expected) = &expected {
                if expected.missing_dwords != missing {
                    println!("  unmatched captured dwords  saved {} replay {missing}", expected.missing_dwords);
                }
                if let (Some(old), Some(new), Some(_)) = (expected.words.as_deref(), words, buffer) {
                    Self::buffer_difference(old, new);
                    return;
                }
                Self::words("saved ", expected.words.as_deref());
            } else {
                println!("  saved  <missing sequence>");
            }
            if buffer.is_none() {
                Self::words("replay", words);
            }
        }
    }

    fn buffer_difference(old: &[u32], new: &[u32]) {
        let shorter = old.len().min(new.len());
        let first = old.iter().zip(new).position(|(old, new)| old != new).unwrap_or(shorter);
        if first < old.len().max(new.len()) {
            println!(
                "  first different dword {first:#x}  saved {:08x?} replay {:08x?}",
                old.get(first),
                new.get(first)
            );
        }
        println!("  buffer lengths  saved {} dw replay {} dw", old.len(), new.len());
    }

    fn example(&mut self) -> bool {
        if self.shown >= SHOWN {
            return false;
        }
        self.shown += 1;
        true
    }

    fn words(label: &str, words: Option<&[u32]>) {
        match words {
            Some(words) => println!("  {label} {words:08x?}"),
            None => println!("  {label} <unavailable>"),
        }
    }
}

pub fn run(
    directory: &Path,
    frames: &Frames,
    save: Option<&Path>,
    against: Option<&Path>,
) -> Result<bool, Box<dyn Error>> {
    let capture = Capture::read(directory, &frames.with_history())?;
    let mut baseline = against.map(|path| WordFile::read(BufReader::new(File::open(path)?), frames)).transpose()?;
    let mut out = save.map(WordFile::open).transpose()?;
    let constants = OfflineMemory::default().constants(capture.host)?;
    let memory = ReplayMemory::for_capture(&capture);
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&constants, &memory, &rendered);
    let mut replay = Replay::new(&tables, &memory);
    let mut comparison = Comparison::default();
    for (&frame, records) in &capture.frames {
        for record in records {
            let selected = frames.contains(frame);
            let sequence = record.sequence;
            if let Event::Patch(patch) = &record.event {
                let failed = replay.patch(patch).is_some_and(|result| result.is_err());
                comparison.patch_errors += u64::from(selected && failed);
            }
            if let Event::Submit(submit) = &record.event {
                if selected
                    && (out.is_some() || baseline.is_some())
                    && submit.supported
                    && submit.flags == 0
                    && submit.queue.is_some()
                {
                    for (index, &buffer) in submit.buffers.iter().enumerate() {
                        let submitted = replay.submitted(buffer);
                        let missing = submitted.missing_dwords;
                        comparison.incomplete_submissions += u64::from(missing != 0);
                        let words = submitted.words(&replay);
                        if let Some(baseline) = &mut baseline {
                            let key = (frame, sequence, Some(index));
                            comparison.saved(key, &submit.function, baseline.remove(&key), Some(&words), missing);
                        }
                        if let Some(out) = &mut out {
                            WordFile::append_submission(out, frame, sequence, index, missing, &words)?;
                        }
                    }
                }
            }
            let Event::Call(source) = &record.event else { continue };
            let recorded = Call::of(record).map(|call| replay.call(&call));
            if !selected {
                continue;
            }
            let words = recorded.as_ref().and_then(|recorded| recorded.location).map(|location| replay.words(location));
            if recorded.as_ref().is_some_and(|recorded| recorded.error.is_some()) {
                comparison.encoding_errors += 1;
            }
            comparison.crc(frame, sequence, &source.function, source.crc32, words);
            if let Some(baseline) = &mut baseline {
                let key = (frame, sequence, None);
                comparison.saved(key, &source.function, baseline.remove(&key), words, 0);
            }
            if let Some(out) = &mut out {
                WordFile::append(out, frame, sequence, words)?;
            }
        }
    }
    if let Some(out) = &mut out {
        out.flush()?;
    }
    for ((frame, sequence, buffer), _) in baseline.into_iter().flatten() {
        comparison.saved_differences += 1;
        if comparison.example() {
            match buffer {
                Some(index) => println!("frame {frame} submit #{sequence} buffer {index} is only in the saved replay"),
                None => println!("frame {frame} call #{sequence} is only in the saved replay"),
            }
        }
    }
    println!(
        "capture CRCs checked {} differences {} | saved differences {} | replay encoding errors {} | patch errors {} | decode errors {}",
        comparison.crc_checks, comparison.crc_differences, comparison.saved_differences,
        comparison.encoding_errors, comparison.patch_errors, capture.decode_errors,
    );
    if comparison.incomplete_submissions != 0 || replay.stale().values().sum::<u64>() != 0 {
        println!(
            "incomplete submitted buffers {}, patches without a replayed target {}",
            comparison.incomplete_submissions,
            replay.stale().values().sum::<u64>()
        );
    }
    if comparison.crc_differences != 0 {
        println!("Capture CRCs may describe PS5 words. The replay uses offline device addresses and constants.");
    }
    Ok(comparison.crc_differences == 0
        && comparison.saved_differences == 0
        && comparison.encoding_errors == 0
        && comparison.patch_errors == 0
        && capture.decode_errors == 0)
}
