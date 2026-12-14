//! Runtime consumer regression. Report injection isolates provenance/layout handling; the
//! shader_reports suite separately verifies that real executed image stores emit these reports.

use super::*;
use agcdrv::present::DisplayBufferDesc;
use shader::image_reports::{write_report_offset, WRITE_PENDING_OFFSET};

fn writer_report(trial: &Trial, words: [u32; 8]) {
    let (cpu, bytes) = trial.frame.report_buffer().mapping().unwrap();
    let slot = write_report_offset(hash(&words)) as usize;
    assert!(slot + REPORT_STATE_OFFSET as usize + 4 <= bytes);
    assert!(WRITE_PENDING_OFFSET as usize + 4 <= bytes);
    // SAFETY: this test serializes its synthetic reporter with the CPU consumer and GPU work.
    unsafe {
        for (index, word) in words.into_iter().enumerate() {
            cpu.add(slot + index * 4).cast::<u32>().write_volatile(word);
        }
        cpu.add(slot + REPORT_CHECK_OFFSET as usize)
            .cast::<u32>()
            .write_volatile(fold(&words) ^ CHECK);
        AtomicU32::from_ptr(cpu.add(slot + REPORT_STATE_OFFSET as usize).cast())
            .store(REPORT_READY, Ordering::Release);
        AtomicU32::from_ptr(cpu.add(WRITE_PENDING_OFFSET as usize).cast())
            .store(1, Ordering::Release);
    }
}

#[test]
#[ignore = "requires Mix AMD WDDM and an idle GPU; synthetic reports test the runtime consumer"]
fn writer_layout_requires_an_executed_write_report_and_expires_after_cpu_rewrite() -> Outcome<()> {
    let mut trial = Trial::open()?;
    trial.texture = Texture::with_desc(SurfaceDesc {
        mip_levels: 1,
        ..Texture::DESC
    })?;
    let (raw, _) = trial.texture.pattern(0x1357_2468)?;
    // SAFETY: no GPU reads or writes are in flight.
    unsafe {
        trial.upload.write(&raw)?;
    }
    let desc = DisplayBufferDesc {
        address: BASE,
        pixel_format: 0x8000_0000_0000_0000,
        width: trial.texture.guest.desc().width,
        height: trial.texture.guest.desc().height,
        ..Default::default()
    };
    let words = trial.texture.tsharp();
    trial.report(words);
    assert_eq!(trial.frame.observe_image_writes(&mut trial.queues)?, 0);
    assert!(
        trial
            .frame
            .written_display_layout(desc, &mut trial.queues)?
            .is_none(),
        "a texture read is not a producer"
    );
    writer_report(&trial, words);
    assert_eq!(trial.frame.observe_image_writes(&mut trial.queues)?, 1);
    let written = trial
        .frame
        .written_display_layout(desc, &mut trial.queues)?
        .expect("executed writer layout");
    assert_eq!(written.host, *trial.texture.host.desc());
    assert!(
        trial.rendered.is_empty(),
        "UAV writes must not promote private mirrors as CB aliases"
    );
    assert_eq!(
        trial.frame.observe_image_writes(&mut trial.queues)?,
        0,
        "the report was recycled"
    );
    // SAFETY: no GPU reads or writes are in flight.
    unsafe {
        trial.upload.write(&raw)?;
    }
    assert!(
        trial
            .frame
            .written_display_layout(desc, &mut trial.queues)?
            .is_none(),
        "CPU bytes revert to the registered guest layout"
    );
    trial.close()
}
