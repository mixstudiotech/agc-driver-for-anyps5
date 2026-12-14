use super::*;

fn sparse(address: usize, bytes: usize, resident: bool) -> GuestSparseRange {
    GuestSparseRange { address, bytes, resident: u32::from(resident), reserved: 0 }
}

/// D150: a synchronization touches only what changed between the ranges applied and the guest's.
#[test]
fn sparse_transitions_name_only_what_changed() {
    use SparseState::{Hole, Resident, Unregistered};
    let old = [sparse(0x1_0000, 0x4_0000, true), sparse(0x8_0000, 0x1_0000, false)];
    let new = [sparse(0x1_0000, 0x2_0000, true), sparse(0x3_0000, 0x2_0000, false), sparse(0xa_0000, 0x1_0000, true)];
    assert_eq!(SparseMappings::transitions(&old, &new), vec![
        (GuestRange::new(0x1_0000, 0x2_0000), Resident, Resident),
        (GuestRange::new(0x3_0000, 0x2_0000), Resident, Hole),
        (GuestRange::new(0x8_0000, 0x1_0000), Hole, Unregistered),
        (GuestRange::new(0xa_0000, 0x1_0000), Unregistered, Resident),
    ]);
    assert!(SparseMappings::transitions(&new, &new).iter().all(|&(_, before, after)| before == after));
    let mappings = SparseMappings { applied: new.to_vec(), ..Default::default() };
    assert_eq!(mappings.resident_parts(GuestRange::new(0x2_c000, 0x4000)), [GuestRange::new(0x2_c000, 0x4000)]);
    assert!(mappings.resident_parts(GuestRange::new(0x3_0000, 0x4000)).is_empty(), "a hole");
    assert!(mappings.resident_parts(GuestRange::new(0x9_0000, 0x4000)).is_empty(), "unregistered");
    // D153: a range across resident, hole and unregistered parts gives its resident parts, clipped.
    assert_eq!(
        mappings.resident_parts(GuestRange::new(0x2_0000, 0x9_0000)),
        [GuestRange::new(0x2_0000, 0x1_0000), GuestRange::new(0xa_0000, 0x1_0000)]
    );
}
