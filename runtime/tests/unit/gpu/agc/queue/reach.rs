use super::*;

/// WAIT_REG_MEM on memory: header, FUNCTION and MEM_SPACE, address, reference, mask, poll.
fn wait32(function: u32, address: u64, reference: u32, mask: u32) -> [u32; 7] {
    [0xc005_3c00, 0x10 | function, address as u32, (address >> 32) as u32, reference, mask, 10]
}

#[test]
fn a_failing_process_ends_each_kind_of_memory_wait() {
    let address = 0x0000_00b6_0000_1234;
    let wait = MemoryWait::decode(&wait32(5, address, 7, u32::MAX)).unwrap();
    assert_eq!((wait.address, wait.bits64, wait.function, wait.reference, wait.mask), (address & !3, false, 5, 7, 0xffff_ffff));
    let mut register = wait32(3, address, 1, u32::MAX);
    register[1] &= !0x10;
    assert_eq!(MemoryWait::decode(&register), None, "a register wait is no memory wait");
    // Each relation, with bits outside the mask kept.
    let cases: [(u32, u32, u32, u32); 8] = [(1, 4, 0xff, 0x1234_5609), (2, 4, 0xff, 9), (3, 0x30, 0xf0, 0xab), (4, 0, 0xff, 0), (4, 5, 0xff, 5), (5, 0x40, 0xff, 2), (6, 0x40, 0xff, 2), (6, 0xff, 0xff, 2)];
    for (function, reference, mask, value) in cases {
        let wait = MemoryWait::decode(&wait32(function, address, reference, mask)).unwrap();
        assert!(!wait.met(u64::from(value)), "function {function} is not met yet by 0x{value:x}");
        match wait.ending(u64::from(value)) {
            Some(ending) => {
                assert!(wait.met(ending), "function {function}: 0x{ending:x} ends it");
                assert_eq!(ending & !u64::from(mask), u64::from(value) & !u64::from(mask), "function {function} keeps the bits outside the mask");
            }
            None => assert_eq!((function, reference), (6, 0xff), "nothing under the mask is above it"),
        }
    }
    // A qword wait reads its reference and mask from two dwords each.
    let qword = [0xc007_9300, 0x15, 0x1000, 0xb6, 1, 2, u32::MAX, u32::MAX, 10];
    let wait = MemoryWait::decode(&qword).unwrap();
    assert_eq!((wait.address, wait.bits64, wait.reference), (0xb6_0000_1000, true, 0x2_0000_0001));
    assert_eq!(wait.ending(0x1_0000_0000), Some(0x2_0000_0001));
}
