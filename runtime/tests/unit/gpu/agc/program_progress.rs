use super::*;
use super::super::arena::Range;

struct Unread;

impl GuestMemoryReader for Unread {
    fn read_words(&self, _address: u64, _count: usize) -> crate::Result<Vec<u32>> {
        Err(crate::Error::unsupported("runtime kernel must not read guest memory"))
    }
}

fn cache(storage: &mut [u32]) -> ProgramCache {
    let targets = TranslationTargets {
        isa: TargetIsa::Gfx115,
        descriptor_lut: 0,
        gds_buffer: 0,
        mip_stats_table: 0,
        image_reports: None,
        link_table: None,
    };
    let code = Bump::new(Range { cpu: storage.as_mut_ptr().cast(), gpu: 0x200_0000_0000, bytes: std::mem::size_of_val(storage) });
    ProgramCache::new(targets, code, Arc::new(Unread)).unwrap()
}

#[test]
fn progress_counts_placed_variants_without_waiting_for_the_translator() {
    let mut storage = vec![0; 16384];
    let cache = cache(&mut storage);
    assert_eq!(cache.compiled_shaders(), 0);
    let first = cache.resolve_kernel(&[0xbf81_0000], 0, 0, 64).unwrap();
    assert_eq!(cache.compiled_shaders(), 1);
    let again = cache.resolve_kernel(&[0xbf81_0000], 0, 0, 64).unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    assert_eq!(cache.compiled_shaders(), 1);
    cache.resolve_kernel(&[0xbf81_0000], 0, 0, 32).unwrap();
    let _translator = cache.translator.lock().unwrap();
    assert_eq!(cache.compiled_shaders(), 2);
}

#[test]
fn failed_placement_does_not_increase_progress() {
    let cache = cache(&mut []);
    assert!(cache.resolve_kernel(&[0xbf81_0000], 0, 0, 64).is_err());
    assert_eq!(cache.compiled_shaders(), 0);
}
