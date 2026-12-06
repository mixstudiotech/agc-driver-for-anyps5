use super::*;

/// libc can refuse a PRT snapshot's still-resident range while the CPU mapping changes.
/// Use actual section imports and GPU reads: independently bindable runs must make progress,
/// refused pages must stay zero, and a later poll must restore them without a new generation.
#[test]
#[ignore = "requires the mix GPU"]
fn transient_sparse_refusal_preserves_runs_and_retries_without_a_new_snapshot(
) -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency =
        GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let memory = SectionMemory::with_sections(3, va::IMPORT_WINDOW_BYTES / PAGE);
    let refused = memory.refused.clone();
    let start = va::GUEST_WINDOW_BASE;
    let run = |index| {
        GuestRange::new(
            start + index * va::IMPORT_WINDOW_BYTES,
            va::IMPORT_WINDOW_BYTES,
        )
    };
    let all = GuestRange::new(start, 3 * va::IMPORT_WINDOW_BYTES);
    refused
        .lock()
        .unwrap()
        .insert(run(1).address, ImportRefusal::NotGpuVisible);
    residency.set_memory(Some(Box::new(memory)))?;
    residency.sparse_reserve(&mut device, all, true)?;
    residency.sparse_bind(&mut device, all)?;
    assert!(residency.sparse_lost());
    assert_eq!(residency.take_binding_stats().created, 2);
    let probes = [run(0).address, run(1).address, run(2).address];
    assert_eq!(
        read_guest(&mut device, &residency, &probes)?,
        [0x1200_0000, 0, 0x1200_0000]
    );
    for _ in 0..3 {
        assert!(residency
            .bind_lost_sparse(&mut device, |range| vec![range])?
            .is_empty());
        assert!(
            residency.sparse_lost(),
            "the unchanged snapshot still needs a retry"
        );
        assert_eq!(residency.take_binding_stats().created, 0);
    }
    refused.lock().unwrap().clear();
    assert_eq!(
        residency.bind_lost_sparse(&mut device, |range| vec![range])?,
        [run(1)]
    );
    assert_eq!(residency.take_binding_stats().created, 1);
    assert!(!residency.sparse_lost());
    assert_eq!(
        read_guest(&mut device, &residency, &probes)?,
        [0x1200_0000; 3]
    );
    residency.close(&mut device)?;
    println!("sparse retry: 2 successful runs kept, 1 zero run deferred over 3 unchanged polls, then restored");
    Ok(())
}

/// A hard refusal remains an error. It must preserve all unvisited lost ranges even after an
/// earlier one succeeded, so the next attempt completes the remaining imports exactly once.
#[test]
#[ignore = "requires the mix GPU"]
fn hard_sparse_refusal_preserves_the_unvisited_retry_ranges(
) -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency =
        GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let memory = SectionMemory::with_sections(3, 4);
    let refused = memory.refused.clone();
    let start = va::GUEST_WINDOW_BASE;
    let runs: Vec<_> = (0..3)
        .map(|index| GuestRange::new(start + index * va::IMPORT_WINDOW_BYTES, 4 * PAGE))
        .collect();
    residency.set_memory(Some(Box::new(memory)))?;
    residency.sparse_reserve(
        &mut device,
        GuestRange::new(start, 3 * va::IMPORT_WINDOW_BYTES),
        true,
    )?;
    for range in &runs {
        refused
            .lock()
            .unwrap()
            .insert(range.address, ImportRefusal::NotGpuVisible);
        residency.sparse_bind(&mut device, *range)?;
    }
    {
        let mut state = refused.lock().unwrap();
        state.clear();
        state.insert(runs[1].address, ImportRefusal::NotSectionMemory);
    }
    let error = residency
        .bind_lost_sparse(&mut device, |range| vec![range])
        .unwrap_err();
    assert_eq!(error.kind, runtime::ErrorKind::InvalidInput);
    assert!(error.message.contains("map_import refusal 2"));
    assert!(residency.first_gap(runs[0]).is_none());
    assert!(residency.sparse_lost());
    assert_eq!(residency.take_binding_stats().created, 1);
    refused.lock().unwrap().clear();
    assert_eq!(
        residency.bind_lost_sparse(&mut device, |range| vec![range])?,
        runs[1..]
    );
    assert!(!residency.sparse_lost());
    assert_eq!(residency.take_binding_stats().created, 2);
    let probes: Vec<_> = runs.iter().map(|range| range.address).collect();
    assert_eq!(
        read_guest(&mut device, &residency, &probes)?,
        [0x1200_0000; 3]
    );
    residency.close(&mut device)?;
    println!("sparse retry: hard refusal propagated; successful prefix and both remaining ranges retained");
    Ok(())
}

/// A caller explicitly naming invalid ordinary memory must still fail. Only snapshot-driven
/// imports receive retry treatment; computed address collection already has that contract.
#[test]
#[ignore = "requires the mix GPU"]
fn explicit_non_sparse_import_refusal_still_fails() -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency =
        GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let memory = SectionMemory::with_sections(1, 4);
    memory
        .refused
        .lock()
        .unwrap()
        .insert(va::GUEST_WINDOW_BASE, ImportRefusal::NotGpuVisible);
    residency.set_memory(Some(Box::new(memory)))?;
    let range = GuestRange::new(va::GUEST_WINDOW_BASE, 4 * PAGE);
    let error = residency
        .prepare(
            &mut device,
            Reach {
                ranges: &[range],
                computed_addresses: false,
            },
        )
        .unwrap_err();
    assert_eq!(error.kind, runtime::ErrorKind::InvalidInput);
    assert!(error.message.contains("map_import refusal 1"));
    let error = residency
        .prepare(
            &mut device,
            Reach {
                ranges: &[],
                computed_addresses: true,
            },
        )
        .unwrap_err();
    assert_eq!(error.kind, runtime::ErrorKind::Busy);
    residency.close(&mut device)?;
    Ok(())
}

#[test]
#[ignore = "requires the mix GPU"]
fn lost_sparse_pages_do_not_resurrect_and_rebind_new_physical_storage(
) -> Result<(), Box<dyn std::error::Error>> {
    let _exclusive = GPU_TEST.lock().unwrap();
    let mut device = Device::open()?;
    let mut residency =
        GuestResidency::<WddmWindow>::open(&mut device, &ResidencyOptions::default())?;
    let memory = SectionMemory::with_sections(4, 4);
    let refused = memory.refused.clone();
    let redirected = memory.redirected.clone();
    unsafe {
        memory.sections[3]
            .view
            .Value
            .cast::<u32>()
            .write(0x2244_6688);
    }
    let start = va::GUEST_WINDOW_BASE;
    let runs: Vec<_> = (0..3)
        .map(|index| GuestRange::new(start + index * va::IMPORT_WINDOW_BYTES, 4 * PAGE))
        .collect();
    let middle = runs[1];
    residency.set_memory(Some(Box::new(memory)))?;
    residency.sparse_reserve(
        &mut device,
        GuestRange::new(start, 3 * va::IMPORT_WINDOW_BYTES),
        true,
    )?;
    for &range in &runs {
        residency.sparse_bind(&mut device, range)?;
    }
    let _ = residency.take_binding_stats();

    residency.sparse_unbind(&mut device, middle)?;
    refused
        .lock()
        .unwrap()
        .insert(middle.address, ImportRefusal::NotGpuVisible);
    residency.sparse_bind(&mut device, middle)?;
    assert!(residency.sparse_lost());
    redirected.lock().unwrap().insert(1, 3);
    refused.lock().unwrap().clear();
    assert_eq!(
        residency.bind_lost_sparse(&mut device, |range| vec![range])?,
        [middle]
    );
    assert_eq!(
        residency.take_binding_stats().created,
        1,
        "the old VA's backing must not be reused"
    );
    let probes: Vec<_> = runs.iter().map(|range| range.address).collect();
    assert_eq!(
        read_guest(&mut device, &residency, &probes)?,
        [0x1200_0000, 0x2244_6688, 0x1200_0000]
    );

    for unregister in [false, true] {
        residency.sparse_unbind(&mut device, middle)?;
        refused
            .lock()
            .unwrap()
            .insert(middle.address, ImportRefusal::NotGpuVisible);
        residency.sparse_bind(&mut device, middle)?;
        assert!(residency.sparse_lost());
        if unregister {
            residency.sparse_reserve(&mut device, middle, false)?;
        } else {
            residency.sparse_unbind(&mut device, middle)?;
        }
        refused.lock().unwrap().clear();
        assert!(residency
            .bind_lost_sparse(&mut device, |range| vec![range])?
            .is_empty());
        assert!(!residency.sparse_lost());
        assert_eq!(
            read_guest(&mut device, &residency, &probes)?,
            [0x1200_0000, 0, 0x1200_0000]
        );
    }
    residency.close(&mut device)?;
    println!("sparse retry: new physical section observed; Hole and Unregistered transitions never resurrect lost pages");
    Ok(())
}
