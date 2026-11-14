use super::*;

const PAGE: u64 = va::MIRROR_PAGE_BYTES;
const BASE: u64 = va::GUEST_WINDOW_BASE;

#[test]
fn mirror_fence_readiness_never_waits_for_an_unsubmitted_producer() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let graphics = AtomicU64::new(0);
    let compute = AtomicU64::new(0);
    let uses = super::super::QueueUses::new();
    let fence = |word: &AtomicU64| super::super::fence::MonitoredFence { object: 0, value: word.as_ptr() };
    uses.mark(super::super::QueueKind::Graphics, fence(&graphics), 7);
    uses.mark(super::super::QueueKind::Compute, fence(&compute), 3);
    assert!(!uses.idle());
    graphics.store(7, Ordering::Release);
    assert!(!uses.idle(), "the other queue still holds the old mirror layout");
    compute.store(3, Ordering::Release);
    assert!(uses.idle());
}

fn bindings(list: &[(u64, u64, u64, u64)]) -> BTreeMap<u64, BackingBinding> {
    list.iter().map(|&(guest, bytes, backing, offset)| (guest, BackingBinding { bytes, backing, offset })).collect()
}

#[test]
fn the_mirror_aliases_bindings_around_driver_memory() {
    // Two bindings with a hole between them, and a run of driver memory across the first's end.
    let bound = bindings(&[(BASE, 8 * PAGE, 1, 4 * PAGE), (BASE + 12 * PAGE, 4 * PAGE, 2, 0)]);
    let private: BTreeMap<u64, u64> = [(BASE + 6 * PAGE, 4 * PAGE)].into();
    let pieces = MirrorPiece::cover(&bound, &private, |&bytes| bytes, BASE, 16 * PAGE);
    assert_eq!(
        pieces,
        [
            MirrorPiece::Alias { guest: BASE, bytes: 6 * PAGE, backing: 1, offset: 4 * PAGE },
            MirrorPiece::Unbound { guest: BASE + 10 * PAGE, bytes: 2 * PAGE },
            MirrorPiece::Alias { guest: BASE + 12 * PAGE, bytes: 4 * PAGE, backing: 2, offset: 0 },
        ]
    );
    // Part of a binding: its offset moves with the start.
    let inside = MirrorPiece::cover(&bound, &BTreeMap::<u64, u64>::new(), |&bytes| bytes, BASE + 2 * PAGE, 2 * PAGE);
    assert_eq!(inside, [MirrorPiece::Alias { guest: BASE + 2 * PAGE, bytes: 2 * PAGE, backing: 1, offset: 6 * PAGE }]);
    // Driver memory that covers all of the range leaves nothing to alias.
    let covered: BTreeMap<u64, u64> = [(BASE, 16 * PAGE)].into();
    assert!(MirrorPiece::cover(&bound, &covered, |&bytes| bytes, BASE + PAGE, 8 * PAGE).is_empty());
}
