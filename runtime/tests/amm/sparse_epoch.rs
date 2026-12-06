//! A sparse import retry must observe a completed CPU mapping mutation before a submission's
//! `prepare`: admission itself can be waiting for these imports to become ready.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[test]
fn section_memory_mapping_epoch_defaults_to_one_and_can_advance_independently() {
    let memory = SectionMemory::with_sections(1, 4);
    let epoch = memory.epoch.clone();
    assert_eq!(memory.mapping_generation(), 1);
    epoch.store(2, Ordering::Release);
    assert_eq!(memory.mapping_generation(), 2);
}

fn watched(
    operation: impl FnOnce() -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let finished = AtomicBool::new(false);
    let result = std::thread::scope(|scope| {
        scope.spawn(|| {
            let began = Instant::now();
            while !finished.load(Ordering::Acquire) {
                if began.elapsed() >= Duration::from_millis(900) {
                    eprintln!("sparse epoch watchdog: native work/cleanup exceeded 900ms");
                    std::process::exit(93);
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        // Keep the watchdog alive through fixture unwinding, then join its scoped thread
        // before propagating an ordinary test panic.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation));
        finished.store(true, Ordering::Release);
        outcome
    });
    match result {
        Ok(outcome) => outcome,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

#[test]
#[ignore = "requires an idle mix GPU; must not overlap a game"]
fn released_sparse_epoch_rebinds_without_prepare_or_new_sparse_snapshot(
) -> Result<(), Box<dyn std::error::Error>> {
    watched(native_epoch_rebind)
}

fn native_epoch_rebind() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    eprintln!("[sparse-epoch] opening device");
    let mut device = Device::open()?;
    eprintln!("[sparse-epoch] device opened; creating section-backed residency");
    let mut residency =
        GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let memory = SectionMemory::with_sections(4, 4);
    let epoch = memory.epoch.clone();
    let redirected = memory.redirected.clone();
    // The replacement is a separate real section with a disjoint physical-identity namespace.
    for page in 0..4usize {
        unsafe {
            memory.sections[3]
                .view
                .Value
                .cast::<u8>()
                .add(page * PAGE as usize)
                .cast::<u32>()
                .write(0x5a7c_0000 + page as u32);
        }
    }
    residency.set_memory(Some(Box::new(memory)))?;
    let runs: Vec<_> = (0..3)
        .map(|i| {
            GuestRange::new(
                va::GUEST_WINDOW_BASE + i * va::IMPORT_WINDOW_BYTES,
                4 * PAGE,
            )
        })
        .collect();
    for &range in &runs {
        residency.sparse_reserve(&mut device, range, true)?;
        residency.sparse_bind(&mut device, range)?;
    }
    eprintln!("[sparse-epoch] initial three runs bound; reading GPU guards");
    assert!(!residency.sparse_lost());
    let probes: Vec<_> = runs
        .iter()
        .flat_map(|range| (0..4).map(move |page| range.address + page * PAGE))
        .collect();
    let initial: Vec<_> = (0..3)
        .flat_map(|_| (0..4).map(|page| 0x1200_0000 + page))
        .collect();
    assert_eq!(read_guest(&mut device, &residency, &probes)?, initial);
    eprintln!("[sparse-epoch] initial GPU guards verified; releasing middle");
    let _ = residency.take_binding_stats();
    let middle = runs[1];
    assert_eq!(residency.release_sparse(&mut device, middle)?, 1);
    assert!(residency.sparse_lost());
    assert!(residency
        .guest_backings(middle.address, middle.bytes)
        .is_none());
    for _ in 0..3 {
        assert!(
            residency
                .bind_lost_sparse(&mut device, |range| vec![range])?
                .is_empty(),
            "a released range must remain excluded until its mapping epoch changes"
        );
        assert!(residency.sparse_lost());
    }
    let mut zero = initial.clone();
    zero[4..8].fill(0);
    assert_eq!(
        read_guest(&mut device, &residency, &probes)?,
        zero,
        "same-epoch middle stays zero while both neighboring runs retain their values"
    );
    assert_eq!(residency.take_binding_stats().created, 0);
    eprintln!("[sparse-epoch] same-epoch exclusion/zero/neighbors verified");

    redirected.lock().unwrap().insert(1, 3);
    epoch.store(2, Ordering::Release);
    // Deliberately no prepare, sparse_bind, sparse snapshot change, or new submission import
    // between the CPU mapping publication and the admission-time lost retry.
    let began = Instant::now();
    let bound = residency.bind_lost_sparse(&mut device, |range| vec![range])?;
    eprintln!(
        "[sparse-epoch] epoch2 direct retry: bound={bound:?}, lost={}",
        residency.sparse_lost()
    );
    if bound != [middle] {
        let failure = format!("new mapping epoch did not retire the old exclusion without prepare: bound={bound:?}, expected={middle:?}, lost={}", residency.sparse_lost());
        // The intended old-implementation failure has no GPU work pending. Close the real
        // aliases/window before returning Err so a cleanup timeout cannot hide this result.
        residency.close(&mut device)?;
        return Err(failure.into());
    }
    assert!(
        !residency.sparse_lost(),
        "successful retry must let admission proceed"
    );
    assert!(residency.guest_backings(middle.address, middle.bytes).is_some(),
        "the rebound logical range must be fully backed; older physical allocations may stay cached");
    let stats = residency.take_binding_stats();
    assert_eq!(
        stats.created, 1,
        "fresh section requires a new physical backing"
    );
    assert_eq!(
        stats.reused_bytes, 0,
        "the released physical backing must not be reused at the same VA"
    );
    let mut expected = initial;
    expected[4..8].copy_from_slice(&[0x5a7c_0000, 0x5a7c_0001, 0x5a7c_0002, 0x5a7c_0003]);
    assert_eq!(
        read_guest(&mut device, &residency, &probes)?,
        expected,
        "GPU must see the new section at the rebound VA and unchanged pages in both neighbors"
    );
    eprintln!("[sparse-epoch] fresh physical section and both GPU guards verified");
    assert!(residency
        .bind_lost_sparse(&mut device, |range| vec![range])?
        .is_empty());
    assert_eq!(
        residency.take_binding_stats().created,
        0,
        "a clean retry must not import twice"
    );
    println!("sparse epoch retry completed in {:?}, same epoch refused then epoch2 mapped new physical section without prepare or snapshot change", began.elapsed());
    residency.close(&mut device)?;
    Ok(())
}
