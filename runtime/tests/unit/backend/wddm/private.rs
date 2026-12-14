use super::*;

#[test]
fn rx9070_does_not_inherit_the_8060s_historical_driver_validation() {
    let historical = AmdPrivateAbi::driver(32, 32015, 7029);
    let current = AmdPrivateAbi::driver(32, 32029, 2010);
    assert!(AmdPrivateAbi::verified_driver_for(0x1586, historical));
    assert!(AmdPrivateAbi::verified_driver_for(0x1586, current));
    assert!(AmdPrivateAbi::verified_driver_for(0x7550, current));
    assert!(!AmdPrivateAbi::verified_driver_for(0x7550, historical));
    assert!(!AmdPrivateAbi::verified_driver_for(0x7550, current + 1));
    assert!(!AmdPrivateAbi::verified_driver_for(0xffff, current));
    assert!(!AmdPrivateAbi::supports_adapter(0x1002, 0x7550, 0xc1));
    assert!(!AmdPrivateAbi::supports_adapter(0x1234, 0x7550, 0xc3));
}

fn entries(count: usize) -> Vec<IbEntry> {
    (0..count)
        .map(|index| IbEntry {
            address: 0x200_8993_0000 + index as u64 * 256,
            bytes: (index + 1) * 32,
            flags: if index == 0 { IbEntry::PREAMBLE } else { IbEntry::MAIN_NO_PREEMPTION },
        })
        .collect()
}

fn word(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

#[test]
fn physical_submission_cannot_reach_the_kmd_ninth_slot() {
    assert!(AmdPrivateAbi.submission_entries(&entries(8)).is_ok());
    assert!(AmdPrivateAbi.submission_entries(&entries(9)).is_err());
    assert!(AmdPrivateAbi.submission_entries(&[]).is_err());
}

#[test]
fn eight_ib_records_keep_the_original_order_addresses_lengths_and_flags() {
    let original = entries(8);
    let data = AmdPrivateAbi.submission_entries(&original).unwrap();
    assert_eq!(word(&data, SubmitHeader::ENTRY_COUNT), 8);
    assert_eq!(data.len(), SubmitHeader::SIZE + 8 * GfxIbRecord::SIZE);
    for (index, entry) in original.iter().enumerate() {
        let at = SubmitHeader::SIZE + index * GfxIbRecord::SIZE;
        assert_eq!(word(&data, at + GfxIbRecord::LENGTH), entry.bytes as u32);
        assert_eq!(word(&data, at + GfxIbRecord::FLAGS), entry.flags);
        assert_eq!(word(&data, at + GfxIbRecord::ADDRESS_LOW), entry.address as u32);
        assert_eq!(word(&data, at + GfxIbRecord::ADDRESS_HIGH), (entry.address >> 32) as u32);
    }
}

#[test]
fn raw_count_is_checked_independently_of_command_allocation_or_encoding() {
    for count in [0, 9, 64, usize::MAX] {
        assert!(AmdPrivateAbi.validate_ib_count(count).is_err());
    }
    for count in 1..=8 {
        assert!(AmdPrivateAbi.validate_ib_count(count).is_ok());
    }
    let mut original = entries(8);
    original[7].bytes = u32::MAX as usize + 1;
    assert!(AmdPrivateAbi.submission_entries(&original).is_err());
}
