use super::*;

const PAGE: u64 = GUEST_PAGE_BYTES;
const BASE: u64 = crate::backend::va::GUEST_WINDOW_BASE;

#[test]
#[ignore = "CPU-only import-planner microbenchmark; run in isolation"]
fn import_planning_cache_benchmark() {
    use std::hint::black_box;
    use std::time::{Duration, Instant};

    fn measure(mut work: impl FnMut()) -> f64 {
        let mut samples = [0.0; 3];
        for sample in &mut samples {
            let start = Instant::now();
            let mut iterations = 0;
            while start.elapsed() < Duration::from_millis(100) {
                work();
                iterations += 1;
            }
            *sample = start.elapsed().as_nanos() as f64 / iterations as f64;
        }
        samples.sort_by(f64::total_cmp);
        samples[1]
    }

    println!("IMPORT_LAYOUT cache_bytes={} pair_bytes={} planner_header_bytes={}",
        std::mem::size_of::<ImportCache>(), std::mem::size_of::<(u64, ImportCache)>(), std::mem::size_of::<ImportPages>());
    for count in [512usize, 4096, 65536] {
        for mixed in [false, true] {
            let range = GuestRange::new(BASE, count as u64 * PAGE);
            let input: Vec<_> = (0..count as u64).map(|page| 1000 + page).collect();
            let policies = if mixed { vec![
                (GuestRange::new(BASE, range.bytes / 2), ImportCache::Cached),
                (GuestRange::new(BASE + range.bytes / 3, range.bytes / 3), ImportCache::Coherent),
                (GuestRange::new(BASE + range.bytes / 2, range.bytes / 2), ImportCache::Noncoherent),
                (GuestRange::new(BASE + 3, 5 * PAGE), ImportCache::Bypass),
            ] } else { Vec::new() };
            let physical: PhysicalPages = (0..count).step_by(4)
                .map(|page| ((input[page], ImportCache::Bypass), (page as u64 + 1, 0)))
                .collect();
            let pages = ImportPages::new(range, input.clone(), &policies).unwrap();
            let requirements = pages.requirements(&physical);
            let mut checksum = requirements.1 ^ requirements.0.iter().sum::<u64>();
            let mut first = 0;
            while first < count {
                let (stop, value) = match pages.run(first, &physical) {
                    BackingRun::New { stop, cache } => (stop, cache as u64),
                    BackingRun::Reuse { stop, id, offset } => (stop, id ^ offset),
                };
                assert!(stop > first && stop <= count);
                checksum = checksum.rotate_left(7) ^ value ^ stop as u64;
                first = stop;
            }
            assert_eq!(pages.ids(0, count), input);
            assert_eq!(pages.uses_gl2(), mixed);
            let new_ns = measure(|| { black_box(ImportPages::new(black_box(range), black_box(&input).clone(), black_box(&policies)).unwrap()); });
            let ids_ns = measure(|| { black_box(black_box(&pages).ids(0, black_box(count))); });
            let scan_ns = measure(|| { black_box(black_box(&pages).uses_gl2()); });
            let plan_ns = measure(|| {
                black_box(black_box(&pages).requirements(black_box(&physical)));
                let mut at = 0;
                while at < count {
                    at = match black_box(black_box(&pages).run(black_box(at), black_box(&physical))) {
                        BackingRun::New { stop, .. } | BackingRun::Reuse { stop, .. } => stop,
                    };
                }
            });
            println!("IMPORT_BENCH pages={count} mixed={mixed} new_ns={new_ns:.0} ids_ns={ids_ns:.0} scan_ns={scan_ns:.0} plan_ns={plan_ns:.0} checksum={checksum:016x}");
        }
    }
}

#[test]
fn physical_imports_split_at_policy_changes_and_reuse_matching_pages() {
    use ImportCache::{Bypass, Cached};
    let span = GuestRange::new(BASE, 6 * PAGE);
    let pages = ImportPages::new(span, vec![10, 11, 12, 11, 10, 13], &[
        (GuestRange::new(BASE + PAGE, 3 * PAGE), Cached),
    ]).unwrap();

    let physical = PhysicalPages::new();
    assert_eq!(pages.requirements(&physical), (BTreeSet::new(), 4 * PAGE));
    assert_eq!(pages.run(0, &physical), BackingRun::New { stop: 1, cache: Bypass });
    assert_eq!(pages.run(1, &physical), BackingRun::New { stop: 3, cache: Cached });
    assert_eq!(pages.run(3, &physical), BackingRun::New { stop: 4, cache: Cached });
    assert_eq!(pages.run(4, &physical), BackingRun::New { stop: 6, cache: Bypass });

    let physical = PhysicalPages::from([
        ((10, Cached), (1, 0)),
        ((11, Cached), (2, PAGE)),
        ((12, Cached), (2, 2 * PAGE)),
        ((13, Bypass), (3, 0)),
    ]);
    assert_eq!(pages.requirements(&physical), (BTreeSet::from([2, 3]), PAGE));
    assert_eq!(pages.run(0, &physical), BackingRun::New { stop: 1, cache: Bypass });
    assert_eq!(pages.run(1, &physical), BackingRun::Reuse { stop: 3, id: 2, offset: PAGE });
    assert_eq!(pages.run(3, &physical), BackingRun::Reuse { stop: 4, id: 2, offset: PAGE });
    assert_eq!(pages.run(4, &physical), BackingRun::New { stop: 5, cache: Bypass });
    assert_eq!(pages.run(5, &physical), BackingRun::Reuse { stop: 6, id: 3, offset: 0 });
}

#[test]
fn cached_window_bits_cover_the_span_until_its_last_claim_goes() {
    let window = IMPORT_WINDOW_BYTES;
    let mut cached = CacheWindowUsage::new(BASE, BASE + 66 * window);
    let bitmap = cached.windows.clone();
    let boundary = BASE + 64 * window;
    let left = GuestRange::new(boundary - 4, 4);
    let right = GuestRange::new(boundary, 4);
    let across = GuestRange::new(left.address, left.bytes + right.bytes);
    let outside = GuestRange::new(BASE - PAGE, PAGE);
    assert!(!bitmap.intersects(across));

    cached.retain(right.address);
    cached.retain(right.address + PAGE);
    assert!(!bitmap.intersects(outside));
    assert!(!bitmap.intersects(left));
    assert!(bitmap.intersects(right));
    assert!(bitmap.intersects(across));
    cached.release(right.address);
    assert!(bitmap.intersects(across));

    cached.retain(left.address);
    cached.release(right.address + PAGE);
    assert!(bitmap.intersects(left));
    assert!(!bitmap.intersects(right));
    assert!(bitmap.needs_rinse(left, || panic!("the bitmap hit needs no alias lookup")));
    assert!(bitmap.needs_rinse(right, || true), "APR can write a cached page through a bypassed alias");
    assert!(!bitmap.needs_rinse(right, || false));
    drop(cached);
    assert!(!bitmap.intersects(across));
    assert!(!bitmap.needs_rinse(across, || panic!("an empty bitmap needs no alias lookup")));
}

#[test]
fn partial_and_overlapping_policies_preserve_complete_pages_and_last_writer() {
    use ImportCache::{Bypass, Cached, Coherent, Noncoherent};
    let pages = ImportPages::new(GuestRange::new(BASE, 6 * PAGE), vec![10, 20, 30, 10, 40, 10], &[
        (GuestRange::new(BASE + 1, 4 * PAGE - 2), Cached),
        (GuestRange::new(BASE + 2 * PAGE, 3 * PAGE), Noncoherent),
        (GuestRange::new(BASE + 3 * PAGE + 1, 3 * PAGE - 1), Coherent),
        (GuestRange::new(BASE + 2 * PAGE, PAGE), Bypass),
    ]).unwrap();
    let physical = PhysicalPages::from([
        ((10, Bypass), (1, 0)), ((10, Noncoherent), (2, 0)),
        ((40, Coherent), (3, 0)), ((10, Coherent), (3, PAGE)),
        ((20, Cached), (4, 0)),
    ]);
    assert_eq!(pages.len(), 6);
    assert!(pages.uses_gl2());
    assert_eq!(pages.ids(1, 5), [20, 30, 10, 40]);
    assert_eq!(pages.requirements(&physical), (BTreeSet::from([1, 2, 3, 4]), PAGE));
    assert_eq!(pages.run(0, &physical), BackingRun::Reuse { stop: 1, id: 1, offset: 0 });
    assert_eq!(pages.run(1, &physical), BackingRun::Reuse { stop: 2, id: 4, offset: 0 });
    assert_eq!(pages.run(2, &physical), BackingRun::New { stop: 3, cache: Bypass });
    assert_eq!(pages.run(3, &physical), BackingRun::Reuse { stop: 4, id: 2, offset: 0 });
    assert_eq!(pages.run(4, &physical), BackingRun::Reuse { stop: 6, id: 3, offset: 0 });
}

#[test]
fn one_physical_identity_keeps_four_distinct_import_policies() {
    use ImportCache::{Bypass, Cached, Coherent, Noncoherent};
    let policies = [Bypass, Cached, Noncoherent, Coherent];
    let ranges: Vec<_> = policies.iter().enumerate()
        .map(|(index, &cache)| (GuestRange::new(BASE + index as u64 * PAGE, PAGE), cache))
        .collect();
    let pages = ImportPages::new(GuestRange::new(BASE, 4 * PAGE), vec![7; 4], &ranges).unwrap();
    let mut physical = PhysicalPages::new();
    assert_eq!(pages.requirements(&physical), (BTreeSet::new(), 4 * PAGE));
    for (index, &cache) in policies.iter().enumerate() {
        assert_eq!(pages.run(index, &physical), BackingRun::New { stop: index + 1, cache });
        physical.insert((7, cache), (index as u64 + 1, 0));
        assert_eq!(pages.run(index, &physical), BackingRun::Reuse { stop: index + 1, id: index as u64 + 1, offset: 0 });
    }
    assert_eq!(pages.requirements(&physical), (BTreeSet::from([1, 2, 3, 4]), 0));
}

#[test]
fn import_page_count_is_validated_before_a_plan_is_published() {
    assert!(ImportPages::new(GuestRange::new(BASE, 2 * PAGE), vec![1], &[]).is_err());
    let empty = ImportPages::new(GuestRange::new(BASE, 0), Vec::new(), &[]).unwrap();
    assert_eq!(empty.len(), 0);
    assert!(!empty.uses_gl2());
    assert!(empty.ids(0, 0).is_empty());
    assert_eq!(empty.requirements(&PhysicalPages::new()), (BTreeSet::new(), 0));
}
