use super::*;

const PAGE: u64 = GUEST_PAGE_BYTES;
const BASE: u64 = crate::backend::va::GUEST_WINDOW_BASE;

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
