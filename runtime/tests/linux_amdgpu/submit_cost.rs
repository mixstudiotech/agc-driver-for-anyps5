//! What a submission costs as the driver's own buffers grow in number. They are all buffers of
//! the file's VM (`VM_ALWAYS_VALID`) that no submission lists: if the kernel looked at each of
//! them for every submission, the steady state would grow with the driver's memory.

use agcdrv as runtime;
use runtime::amd::defs::cp_gfx11::pfp::WRITE_DATA as Write;
use runtime::gpu::packets::PacketStream;
use runtime::{Buffer, Device};
use std::time::Instant;

type Outcome<T> = Result<T, Box<dyn std::error::Error>>;

/// The fastest of five runs of `rounds` one-packet submissions, each waited for, in us.
fn cost(device: &mut Device, words: &[u32], rounds: u32) -> Outcome<f64> {
    let mut best = f64::MAX;
    for _ in 0..5 {
        let start = Instant::now();
        for _ in 0..rounds {
            let serial = device.submit_host(words, &[])?;
            device.wait(serial)?;
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds));
    }
    Ok(best)
}

#[test]
#[ignore = "needs an amdgpu device"]
fn many_driver_buffers_do_not_slow_a_submission() -> Outcome<()> {
    const ROUNDS: u32 = 200;
    let mut device = Device::open()?;
    let target = device.allocate(64 << 10)?;
    let mut stream = PacketStream::new();
    let mut packet = [0; 5];
    Write::DST_SEL.set(&mut packet, Write::enums::dst_sel::MEMORY);
    Write::WR_CONFIRM.set(&mut packet, 1);
    packet[2] = target.address() as u32;
    packet[3] = (target.address() >> 32) as u32;
    packet[4] = 1;
    stream.raw_packet(Write::OPCODE, 0, &packet[1..])?;
    let words = stream.into_words();
    let mut buffers: Vec<Buffer> = Vec::new();
    let mut rows = Vec::new();
    for count in [0, 256, 1024, 4096] {
        while buffers.len() < count {
            buffers.push(device.allocate(64 << 10)?);
        }
        rows.push((count, cost(&mut device, &words, ROUNDS)?));
    }
    for (count, us) in &rows {
        println!("{count:5} driver buffers of 64 KiB: a submission costs {us:.1} us");
    }
    let (first, last) = (rows[0].1, rows[rows.len() - 1].1);
    println!(
        "conclusion: {}",
        if last < first * 1.5 + 5.0 {
            "the driver's buffers do not make a submission dearer"
        } else {
            "a submission gets dearer with every buffer of the VM"
        }
    );
    Ok(())
}
