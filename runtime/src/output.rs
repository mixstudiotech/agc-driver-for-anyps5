//! The driver's diagnostic lines, written to stderr by a thread of their own.
//!
//! A thread the GPU depends on must not wait for a write: while a title streams its assets,
//! Windows throttles writes to the log file, and one `eprintln!` on the device thread took 555 ms
//! (Bottleneck B106). The threads that print only format a line and queue it ([`diag!`]); the
//! writer thread takes them in order. A line that must reach the file before the process may end
//! (a device failure) waits until the writer has written it and everything queued before it
//! ([`diag_flushed!`]).

use std::io::Write;
use std::sync::mpsc::{self, Sender};
use std::sync::OnceLock;
use std::time::Duration;

enum Entry {
    Line(String),
    /// Answered once everything queued before it is written.
    Flush(Sender<()>),
}

/// How long a flushed line waits for the writer before writing past it.
const FLUSH_WAIT: Duration = Duration::from_secs(2);

/// The writer thread's queue, or `None` when the thread could not start.
fn queue() -> Option<&'static Sender<Entry>> {
    static QUEUE: OnceLock<Option<Sender<Entry>>> = OnceLock::new();
    QUEUE
        .get_or_init(|| {
            let (sender, receiver) = mpsc::channel::<Entry>();
            let writer = move || {
                for entry in receiver {
                    match entry {
                        Entry::Line(text) => {
                            let _ = std::io::stderr().lock().write_all(text.as_bytes());
                        }
                        Entry::Flush(done) => {
                            let _ = done.send(());
                        }
                    }
                }
            };
            std::thread::Builder::new().name("agc-log".into()).spawn(writer).ok().map(|_| sender)
        })
        .as_ref()
}

fn text(args: std::fmt::Arguments<'_>) -> String {
    let mut text = std::fmt::format(args);
    text.push('\n');
    text
}

/// Writes `text` to stderr from the calling thread.
fn write_now(text: &str) {
    let _ = std::io::stderr().lock().write_all(text.as_bytes());
}

/// Queues a line for stderr; written at once when there is no writer thread.
pub fn line(args: std::fmt::Arguments<'_>) {
    let text = text(args);
    match queue() {
        Some(queue) => {
            if let Err(mpsc::SendError(Entry::Line(text))) = queue.send(Entry::Line(text)) {
                write_now(&text);
            }
        }
        None => write_now(&text),
    }
}

/// Queues a line and waits until it is written, at most [`FLUSH_WAIT`]; past that it is written
/// at once.
pub fn line_flushed(args: std::fmt::Arguments<'_>) {
    let text = text(args);
    let (done, written) = mpsc::channel();
    let queued = queue().is_some_and(|queue| queue.send(Entry::Line(text.clone())).is_ok() && queue.send(Entry::Flush(done)).is_ok());
    if !queued || written.recv_timeout(FLUSH_WAIT).is_err() {
        write_now(&text);
    }
}

/// `eprintln!` for the driver: the line is queued for the writer thread ([`line`]).
#[macro_export]
macro_rules! diag {
    ($($arg:tt)*) => { $crate::output::line(format_args!($($arg)*)) };
}

/// [`diag!`] for a line that must be written before the process may end ([`line_flushed`]).
#[macro_export]
macro_rules! diag_flushed {
    ($($arg:tt)*) => { $crate::output::line_flushed(format_args!($($arg)*)) };
}
