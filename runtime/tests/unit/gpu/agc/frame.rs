use super::*;

const PAGE: u64 = va::MIRROR_PAGE_BYTES;

/// Spans of guest pages, given as (first page, pages) from the guest window's base.
fn spans(pages: &[(u64, u64)]) -> PageSpans {
    PageSpans::from_ranges(pages.iter().map(|&(first, count)| GuestRange::new(va::GUEST_WINDOW_BASE + first * PAGE, count * PAGE)))
}

fn pages(spans: &PageSpans) -> Vec<(u64, u64)> {
    spans.0.iter().map(|span| ((span.address - va::GUEST_WINDOW_BASE) / PAGE, span.bytes / PAGE)).collect()
}

#[test]
fn the_target_pages_a_sync_looks_at_are_those_the_last_sync_did_not_have() {
    let old = spans(&[(2, 3), (10, 2), (20, 5)]);
    let new = spans(&[(0, 6), (10, 2), (14, 1), (22, 6)]);
    assert_eq!(pages(&new.not_in(&old)), [(0, 2), (5, 1), (14, 1), (25, 3)]);
    assert!(new.not_in(&new).0.is_empty());
    assert_eq!(pages(&new.not_in(&PageSpans::default())), pages(&new));
    assert!(PageSpans::default().not_in(&old).0.is_empty());
}

#[test]
fn mapping_invalidation_coverage_does_not_round_partial_releases_outwards() {
    let range = GuestRange::new(va::GUEST_WINDOW_BASE, PAGE);
    let group = PageSpans::from_ranges([range]);
    let invalidated = PageSpans::exact([GuestRange::new(range.address + 1, PAGE - 1)]);
    assert_eq!(group.not_in(&invalidated).0, [GuestRange::new(range.address, 1)]);
    let joined = PageSpans::exact([
        GuestRange::new(range.address, 1),
        GuestRange::new(range.address + 1, PAGE - 1),
    ]);
    assert!(group.not_in(&joined).0.is_empty(), "adjacent exact ranges together cover the page");
}
