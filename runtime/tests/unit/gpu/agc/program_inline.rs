use super::*;
use crate::gpu::agc::arena::Range;
use std::sync::Mutex;

const GUEST: u64 = 0x584100;
const HOST: u64 = 0x200_0000_0000;

struct Memory(Mutex<Vec<u32>>);

impl GuestMemoryReader for Memory {
    fn read_words(&self, _address: u64, count: usize) -> Result<Vec<u32>> {
        let words = self.0.lock().unwrap();
        Ok(words[..words.len().min(count)].to_vec())
    }
}

fn arena(words: &mut [u32]) -> Bump {
    Bump::new(Range {
        cpu: words.as_mut_ptr().cast(),
        gpu: HOST,
        bytes: std::mem::size_of_val(words),
    })
}

#[test]
fn uploads_the_declared_blob_including_constants_after_the_program() {
    let source: Vec<_> = (0..188).map(|word| 0x7100_0000 | word).collect();
    let memory = Memory(Mutex::new(source.clone()));
    let mut storage = vec![0; 1024];
    let arena = arena(&mut storage);
    let mut copies = InlineCopies::default();
    let data = copies.capture(&arena, &memory, GUEST, 752).unwrap();
    assert_eq!(
        data,
        shader::InlineData {
            guest_address: GUEST,
            host_address: HOST,
            bytes: 752, read_only: false
        }
    );
    assert_eq!(&storage[..188], source);
    assert_eq!(&storage[108..144], &source[108..144]);
    assert_eq!(copies.capture(&arena, &memory, GUEST, 752).unwrap(), data);
    assert_eq!(arena.allocate(4, 256).unwrap().1, HOST + 768);
}

#[test]
fn changed_literal_bytes_get_a_new_immutable_copy() {
    let memory = Memory(Mutex::new(vec![0x1111_1111; 188]));
    let mut storage = vec![0; 1024];
    let arena = arena(&mut storage);
    let mut copies = InlineCopies::default();
    let first = copies.capture(&arena, &memory, GUEST, 752).unwrap();
    memory.0.lock().unwrap()[108] = 0x3f80_0000;
    let second = copies.capture(&arena, &memory, GUEST, 752).unwrap();
    assert_ne!(first.host_address, second.host_address);
    assert_eq!(storage[108], 0x1111_1111);
    assert_eq!(
        storage[(second.host_address - HOST) as usize / 4 + 108],
        0x3f80_0000
    );
    let relocated = copies
        .capture(&arena, &memory, GUEST + 0x10000, 752)
        .unwrap();
    assert_eq!(relocated.host_address, second.host_address);
    assert_eq!(relocated.guest_address, GUEST + 0x10000);
}

#[test]
fn invalid_or_partial_blobs_never_publish_a_copy() {
    let memory = Memory(Mutex::new(vec![1; 3]));
    let mut storage = vec![0; 1024];
    let arena = arena(&mut storage);
    let mut copies = InlineCopies::default();
    for (address, bytes) in [
        (0, 4),
        (GUEST + 1, 4),
        (GUEST, 0),
        (GUEST, 5),
        (u64::MAX - 3, 8),
        (GUEST, 16),
    ] {
        assert!(copies.capture(&arena, &memory, address, bytes).is_err());
    }
    assert_eq!(arena.allocate(4, 256).unwrap().1, HOST);
    assert!(storage.iter().all(|&word| word == 0));
}

#[test]
fn copies_only_low_pc_relative_reads_fully_inside_the_shader_blob() {
    let inline = [GUEST as u32 + 0x1b0, 0, 144, 0];
    assert!(InlineCopies::needed(GUEST, 752, &[inline]));
    assert!(InlineCopies::needed(GUEST - 256, 1024, &[inline]));
    assert!(!InlineCopies::needed(GUEST, 752, &[]));
    assert!(!InlineCopies::needed(GUEST, 0, &[inline]));
    assert!(!InlineCopies::needed(GUEST, 500, &[inline]));
    assert!(!InlineCopies::needed(
        GUEST,
        752,
        &[[GUEST as u32 - 4, 0, 144, 0]]
    ));
    assert!(!InlineCopies::needed(
        GUEST,
        752,
        &[[inline[0], 1 << 31, 144, 0]]
    ));
    let window = crate::backend::va::GUEST_WINDOW_BASE;
    let visible = [window as u32 + 0x1b0, (window >> 32) as u32, 144, 0];
    assert!(!InlineCopies::needed(window, 752, &[visible]));
}
