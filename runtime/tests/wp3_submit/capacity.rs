//! CPU checks of the public HostQueue path; these do not initialize a device or execute PM4.
use super::*;

#[test]
fn wddm_waiting_stubs_form_bounded_complete_batches_without_losing_entries() {
    assert_eq!(BatchPolicy::STANDARD.max_stubs, 6);
    let consts = constants();
    let packets = HostPackets::new(&consts);
    let now = Instant::now();
    for engine in [Queue::Graphics, Queue::Compute] {
        for count in [1, 6, 7, 12, 13, 64, 65] {
            let mut queue = HostQueue::new(engine, BatchPolicy::STANDARD);
            let original: Vec<_> = (0..count).map(|index| Stub {
                address: 0x8000_0000 + index as u64 * 256,
                dwords: 8,
            }).collect();
            for stub in &original {
                queue.submit(*stub, now);
            }
            let mut sent = 0;
            let mut serial = 0;
            while queue.waiting() != 0 {
                let first = queue.first();
                assert_eq!(first, serial == 0);
                let selected: Vec<_> = queue.next_stubs().collect();
                let images = queue.images(&packets).unwrap();
                assert_eq!(images.len(), selected.len());
                assert!((1..=6).contains(&selected.len()));
                // HostDevice::flush emits a preamble and at most one state/main-replay image.
                let state_images = usize::from(engine == Queue::Graphics || first);
                assert!(1 + state_images + images.len() <= 8);
                for (index, (stub, image)) in selected.iter().zip(&images).enumerate() {
                    assert_eq!(stub.address, original[sent + index].address);
                    assert_eq!(stub.dwords, original[sent + index].dwords);
                    assert_eq!(image.len(), Stub::DWORDS);
                    assert_eq!(image[Stub::DWORDS - 3], stub.address as u32);
                }
                serial += 1;
                queue.submitted(selected.len(), serial, now, now).unwrap();
                sent += selected.len();
                assert_eq!(queue.waiting(), count - sent);
            }
            assert_eq!(sent, original.len());
            assert_eq!(serial as usize, count.div_ceil(6));
            assert!(queue.running());
            assert_eq!(queue.on_gpu(0).count(), count.div_ceil(6));
            assert_eq!(queue.retire(serial), count.div_ceil(6));
            assert!(!queue.busy());
        }
    }
}

#[test]
fn a_full_six_stub_batch_is_due_before_the_timeout_while_another_runs() {
    let now = Instant::now();
    let mut queue = HostQueue::new(Queue::Graphics, BatchPolicy::STANDARD);
    let stub = Stub { address: 0x8000_0000, dwords: 8 };
    queue.submit(stub, now);
    queue.submitted(1, 1, now, now).unwrap();
    for _ in 0..5 {
        queue.submit(stub, now);
    }
    assert!(!queue.due(now));
    queue.submit(stub, now);
    assert!(queue.due(now));
}
