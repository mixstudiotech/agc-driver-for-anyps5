use super::*;

struct TestDevice;
impl ResidencyDevice for TestDevice {
    fn completed(&mut self, _: Queue) -> u64 {
        0
    }
    fn wait_idle(&mut self) -> Result<()> {
        panic!("a pending mirror must never wait on the device thread")
    }
    fn is_lost(&self) -> bool {
        false
    }
    fn local_memory(&self) -> Result<LocalMemory> {
        Ok(LocalMemory {
            usage: 0,
            budget: u64::MAX,
        })
    }
}

struct TestWindow {
    idle: bool,
    attached: Vec<u64>,
}

#[test]
fn any_private_page_blocks_native_predication_even_with_partial_coverage() {
    let base = va::GUEST_WINDOW_BASE;
    let mut residency = GuestResidency::new(TestWindow { idle: true, attached: Vec::new() }, u64::MAX);
    residency.private.insert(base, PrivateRun { bytes: va::MIRROR_PAGE_BYTES, owners: vec![GuestRange::new(base, 256)] });
    let shared_page = GuestRange::new(base + 512, 256);
    assert!(residency.mirror_has_private(shared_page));
    let partial = GuestRange::new(base, va::MIRROR_PAGE_BYTES * 2);
    assert!(!residency.mirror_detached(partial));
    assert!(residency.mirror_has_private(partial));
    assert!(!residency.mirror_has_private(GuestRange::new(base + va::MIRROR_PAGE_BYTES, 256)));
    assert!(!residency.mirror_has_private(GuestRange::new(base, 0)));
}
impl ResidencyWindow for TestWindow {
    type Device = TestDevice;
    type Import = ();
    type Targets = ();
    fn share_targets(&self, _: &TestDevice, _: &[&()]) -> Result<()> {
        Ok(())
    }
    fn base(&self) -> u64 {
        va::GUEST_WINDOW_BASE
    }
    fn end(&self) -> u64 {
        va::GUEST_END
    }
    unsafe fn import_backing(
        &mut self,
        _: &mut TestDevice,
        _: u64,
        _: u64,
        _: u64,
        _: NonNull<c_void>,
        _: ImportCache,
    ) -> Result<()> {
        unreachable!()
    }
    fn bind_backing(&mut self, _: &mut TestDevice, _: u64, _: u64, _: u64, _: u64) -> Result<()> {
        unreachable!()
    }
    fn release_bindings(&mut self, _: &mut TestDevice, _: u64, _: u64) -> Result<()> {
        unreachable!()
    }
    fn release_backing(&mut self, _: &mut TestDevice, _: u64) -> Result<()> {
        unreachable!()
    }
    fn backing_at(&self, _: u64) -> Option<&()> {
        None
    }
    fn mirror_idle(&self, _: u64) -> bool {
        self.idle
    }
    fn mirror_attach(&mut self, _: &mut TestDevice, guest: u64) -> Result<()> {
        assert!(
            self.idle,
            "no backend restore while its old layout is in use"
        );
        self.attached.push(guest);
        Ok(())
    }
}

#[test]
fn busy_mirror_restore_keeps_owners_and_retries_after_the_producer_completes() {
    let base = va::GUEST_WINDOW_BASE;
    let owner = GuestRange::new(base, 256);
    let mut residency = GuestResidency::new(
        TestWindow {
            idle: false,
            attached: Vec::new(),
        },
        u64::MAX,
    );
    residency.private.insert(
        base,
        PrivateRun {
            bytes: va::MIRROR_PAGE_BYTES,
            owners: vec![owner],
        },
    );
    residency.private_bytes = va::MIRROR_PAGE_BYTES;
    assert!(!residency.mirror_idle(owner));
    let error = residency.attach_mirror(&mut TestDevice, owner).unwrap_err();
    assert_eq!(error.kind, ErrorKind::Busy);
    assert_eq!(residency.private[&base].owners, [owner]);
    assert!(residency.window.attached.is_empty());
    // The scheduler can submit its independent producer between these two nonblocking calls.
    residency.window.idle = true;
    assert_eq!(
        residency.attach_mirror(&mut TestDevice, owner).unwrap(),
        va::MIRROR_PAGE_BYTES
    );
    assert_eq!(residency.window.attached, [base]);
    assert!(residency.private.is_empty());
}

#[test]
fn shared_mirror_page_keeps_its_last_owner_on_a_busy_retry() {
    let base = va::GUEST_WINDOW_BASE;
    let first = GuestRange::new(base, 256);
    let second = GuestRange::new(base + 512, 256);
    let mut residency = GuestResidency::new(
        TestWindow {
            idle: false,
            attached: Vec::new(),
        },
        u64::MAX,
    );
    residency.private.insert(
        base,
        PrivateRun {
            bytes: va::MIRROR_PAGE_BYTES,
            owners: vec![first, second],
        },
    );
    residency.private_bytes = va::MIRROR_PAGE_BYTES;
    assert_eq!(residency.attach_mirror(&mut TestDevice, first).unwrap(), 0);
    assert_eq!(
        residency
            .attach_mirror(&mut TestDevice, second)
            .unwrap_err()
            .kind,
        ErrorKind::Busy
    );
    assert_eq!(residency.private[&base].owners, [second]);
    residency.window.idle = true;
    residency.attach_mirror(&mut TestDevice, second).unwrap();
    assert_eq!(residency.window.attached, [base]);
}

#[test]
fn release_range_does_not_orphan_a_busy_mirror_before_retry() {
    let base = va::GUEST_WINDOW_BASE;
    let owner = GuestRange::new(base, 256);
    let mut residency = GuestResidency::new(
        TestWindow {
            idle: false,
            attached: Vec::new(),
        },
        u64::MAX,
    );
    residency.private.insert(
        base,
        PrivateRun {
            bytes: va::MIRROR_PAGE_BYTES,
            owners: vec![owner],
        },
    );
    residency.private_bytes = va::MIRROR_PAGE_BYTES;
    assert_eq!(
        residency
            .release_range(&mut TestDevice, owner)
            .unwrap_err()
            .kind,
        ErrorKind::Busy
    );
    assert_eq!(residency.private[&base].owners, [owner]);
    residency.window.idle = true;
    assert_eq!(residency.release_range(&mut TestDevice, owner).unwrap(), 1);
    assert!(residency.private.is_empty());
}
