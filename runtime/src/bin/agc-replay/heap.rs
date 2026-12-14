//! A heap for each thread.
//!
//! `expansion` translates the dumped programs on every core, and the translator allocates
//! constantly. The process heap takes those calls one at a time: 32 threads together took 26
//! times as long as one for the same programs, so they were barely faster. Here a thread
//! allocates from a heap of its own, and a block goes back to the heap it came from, whichever
//! thread frees it.

use std::alloc::Layout;

/// Allocates from the calling thread's heap.
pub struct ThreadHeaps;

#[cfg(windows)]
mod windows {
    use std::alloc::Layout;
    use std::cell::Cell;
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn HeapCreate(options: u32, initial_size: usize, maximum_size: usize) -> *mut c_void;
        fn HeapAlloc(heap: *mut c_void, flags: u32, bytes: usize) -> *mut c_void;
        fn HeapFree(heap: *mut c_void, flags: u32, memory: *mut c_void) -> i32;
    }

    thread_local! {
        /// The thread's heap, made at its first allocation and kept for the process's life:
        /// blocks from it can outlive the thread.
        static HEAP: Cell<*mut c_void> = const { Cell::new(std::ptr::null_mut()) };
    }

    /// Before every block: what `HeapAlloc` returned for it and the heap that was asked.
    #[repr(C)]
    struct Header {
        raw: *mut c_void,
        heap: *mut c_void,
    }

    const HEADER: usize = std::mem::size_of::<Header>();

    /// # Safety
    /// As `GlobalAlloc::alloc`.
    pub unsafe fn alloc(layout: Layout) -> *mut u8 {
        let heap = HEAP.with(|heap| {
            if heap.get().is_null() {
                // SAFETY: a growable heap of its own; null on failure, checked below.
                heap.set(unsafe { HeapCreate(0, 0, 0) });
            }
            heap.get()
        });
        let align = layout.align().max(HEADER);
        let Some(bytes) = layout.size().checked_add(align + HEADER) else {
            return std::ptr::null_mut();
        };
        if heap.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: `heap` is a heap this module created.
        let raw = unsafe { HeapAlloc(heap, 0, bytes) };
        if raw.is_null() {
            return std::ptr::null_mut();
        }
        // The block starts at the first multiple of `align` that leaves room for the header.
        let block = (raw as usize + HEADER + align - 1) & !(align - 1);
        // SAFETY: `block - HEADER >= raw`, `block + size <= raw + bytes`, and `block` is a
        // multiple of the header's alignment.
        unsafe { ((block - HEADER) as *mut Header).write(Header { raw, heap }) };
        block as *mut u8
    }

    /// # Safety
    /// As `GlobalAlloc::dealloc`: `block` came from [`alloc`].
    pub unsafe fn dealloc(block: *mut u8) {
        // SAFETY: `alloc` wrote the header right before the block.
        let Header { raw, heap } = unsafe { ((block as usize - HEADER) as *const Header).read() };
        // SAFETY: `raw` is what `HeapAlloc` returned from `heap`; heaps are never destroyed.
        unsafe { HeapFree(heap, 0, raw) };
    }
}

impl ThreadHeaps {
    /// # Safety
    /// As `GlobalAlloc::alloc`.
    pub unsafe fn alloc(layout: Layout) -> *mut u8 {
        #[cfg(windows)]
        // SAFETY: the caller's contract, forwarded.
        return unsafe { windows::alloc(layout) };
        #[cfg(not(windows))]
        // SAFETY: the caller's contract, forwarded.
        return unsafe { std::alloc::GlobalAlloc::alloc(&std::alloc::System, layout) };
    }

    /// # Safety
    /// As `GlobalAlloc::dealloc`.
    pub unsafe fn dealloc(block: *mut u8, layout: Layout) {
        #[cfg(windows)]
        // SAFETY: the caller's contract, forwarded.
        unsafe {
            let _ = layout;
            windows::dealloc(block)
        };
        #[cfg(not(windows))]
        // SAFETY: the caller's contract, forwarded.
        unsafe {
            std::alloc::GlobalAlloc::dealloc(&std::alloc::System, block, layout)
        };
    }
}
