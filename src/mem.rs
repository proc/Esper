//! Large, 2 MB-aligned allocations backed by huge pages where the OS allows it.
//!
//! The network's threat weights (about 66 MB) and the transposition table are
//! read at random, so with 4 KB pages most accesses miss the TLB. On Linux an
//! anonymous mapping aligned to 2 MB and marked `MADV_HUGEPAGE` is served from
//! transparent huge pages, as Stockfish arranges for its network and table.
//! Elsewhere (macOS on Apple silicon has no user huge pages) the callers keep
//! their usual allocations.

/// Whether large-page allocations are worth using on this platform.
pub const ENABLED: bool = cfg!(any(target_os = "linux", target_os = "windows"));

#[cfg(unix)]
const HUGE: usize = 2 * 1024 * 1024;

/// A zero-filled, 2 MB-aligned anonymous mapping. Unmapped on drop.
pub struct LargeAlloc {
    ptr: *mut u8,
    #[allow(dead_code)]
    len: usize,
    map: *mut u8,
    map_len: usize,
}

unsafe impl Send for LargeAlloc {}
unsafe impl Sync for LargeAlloc {}

#[cfg(unix)]
mod sys {
    use core::ffi::{c_int, c_void};
    pub const PROT_READ: c_int = 1;
    pub const PROT_WRITE: c_int = 2;
    pub const MAP_PRIVATE: c_int = 2;
    #[cfg(target_os = "linux")]
    pub const MAP_ANONYMOUS: c_int = 0x20;
    #[cfg(not(target_os = "linux"))]
    pub const MAP_ANONYMOUS: c_int = 0x1000;
    #[cfg(target_os = "linux")]
    pub const MADV_HUGEPAGE: c_int = 14;
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        #[cfg(target_os = "linux")]
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
}

#[cfg(target_os = "windows")]
mod win {
    use core::ffi::c_void;
    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    extern "system" {
        pub fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
        pub fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
        pub fn GetLargePageMinimum() -> usize;
        pub fn GetCurrentProcess() -> *mut c_void;
        pub fn CloseHandle(handle: *mut c_void) -> i32;
    }

    pub const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    pub const TOKEN_QUERY: u32 = 0x0008;
    pub const SE_PRIVILEGE_ENABLED: u32 = 0x0002;

    /// `TOKEN_PRIVILEGES` with its one `LUID_AND_ATTRIBUTES`.
    #[repr(C)]
    pub struct TokenPrivileges {
        pub count: u32,
        pub luid: [u32; 2],
        pub attributes: u32,
    }

    #[link(name = "advapi32")]
    extern "system" {
        pub fn OpenProcessToken(process: *mut c_void, access: u32, token: *mut *mut c_void) -> i32;
        pub fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut [u32; 2]) -> i32;
        pub fn AdjustTokenPrivileges(
            token: *mut c_void,
            disable_all: i32,
            new: *const TokenPrivileges,
            len: u32,
            old: *mut c_void,
            old_len: *mut u32,
        ) -> i32;
    }

    /// Windows hands out large pages only to a process whose token has the
    /// "Lock pages in memory" privilege switched on. An account that has been
    /// given the right (Local Security Policy, User Rights Assignment) still
    /// starts every process with it switched off; this switches it on, once.
    /// Without the right it does nothing and large allocations fail as before.
    pub fn enable_lock_memory() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
            let mut token = core::ptr::null_mut();
            // SAFETY: every pointer is to a live local of the size the call
            // expects, and the token handle is closed once it has been used.
            unsafe {
                if OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut token) == 0 {
                    return;
                }
                let mut tp = TokenPrivileges { count: 1, luid: [0; 2], attributes: SE_PRIVILEGE_ENABLED };
                if LookupPrivilegeValueW(core::ptr::null(), name.as_ptr(), &mut tp.luid) != 0 {
                    AdjustTokenPrivileges(token, 0, &tp, 0, core::ptr::null_mut(), core::ptr::null_mut());
                }
                CloseHandle(token);
            }
        });
    }
}

impl LargeAlloc {
    /// `len` zeroed bytes aligned to 2 MB (or Windows's large-page minimum), or
    /// `None` if the mapping fails.
    #[cfg(unix)]
    pub fn new(len: usize) -> Option<LargeAlloc> {
        use core::ffi::c_void;
        let len = len.max(1).div_ceil(HUGE) * HUGE;
        // Over-allocate by one huge page so an aligned start always fits.
        let map_len = len + HUGE;
        // SAFETY: plain anonymous mapping; the result is checked below.
        let map = unsafe {
            sys::mmap(
                core::ptr::null_mut(),
                map_len,
                sys::PROT_READ | sys::PROT_WRITE,
                sys::MAP_PRIVATE | sys::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if map.is_null() || map as usize == usize::MAX {
            return None;
        }
        let map = map as *mut u8;
        let ptr = ((map as usize).div_ceil(HUGE) * HUGE) as *mut u8;
        #[cfg(target_os = "linux")]
        // SAFETY: the range lies inside the mapping made above.
        unsafe {
            sys::madvise(ptr as *mut c_void, len, sys::MADV_HUGEPAGE);
        }
        let _ = core::mem::size_of::<c_void>();
        Some(LargeAlloc { ptr, len, map, map_len })
    }

    #[cfg(target_os = "windows")]
    pub fn new(len: usize) -> Option<LargeAlloc> {
        win::enable_lock_memory();
        // SAFETY: `GetLargePageMinimum` has no preconditions; returns 0 if unsupported.
        let page = unsafe { win::GetLargePageMinimum() };
        if page == 0 {
            return None;
        }
        let len = len.max(1).div_ceil(page) * page;
        // SAFETY: allocates zeroed large-page memory; returns null if the process
        // lacks `SeLockMemoryPrivilege` or physical contiguous memory.
        let p = unsafe {
            win::VirtualAlloc(
                core::ptr::null_mut(),
                len,
                win::MEM_COMMIT | win::MEM_RESERVE | win::MEM_LARGE_PAGES,
                win::PAGE_READWRITE,
            )
        };
        if p.is_null() {
            return None;
        }
        let ptr = p as *mut u8;
        Some(LargeAlloc { ptr, len, map: ptr, map_len: len })
    }

    #[cfg(not(any(unix, target_os = "windows")))]
    pub fn new(_len: usize) -> Option<LargeAlloc> {
        None
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// A copy of `bytes` in large pages, borrowed for the life of the program
    /// (the allocation is returned so its owner can keep it alive).
    pub fn copy_of(bytes: &[u8]) -> Option<(LargeAlloc, &'static [u8])> {
        let a = LargeAlloc::new(bytes.len())?;
        // SAFETY: the allocation holds at least `bytes.len()` bytes and does not
        // overlap `bytes`; it lives as long as the returned owner.
        let data = unsafe {
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), a.ptr, bytes.len());
            core::slice::from_raw_parts(a.ptr as *const u8, bytes.len())
        };
        Some((a, data))
    }
}

impl Drop for LargeAlloc {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: unmaps exactly the mapping made in `new`.
        unsafe {
            sys::munmap(self.map as *mut core::ffi::c_void, self.map_len);
        }
        #[cfg(target_os = "windows")]
        // SAFETY: releases the mapping returned by `VirtualAlloc`.
        unsafe {
            win::VirtualFree(self.map as *mut core::ffi::c_void, 0, win::MEM_RELEASE);
        }
        let _ = (self.map, self.map_len);
    }
}

/// Parse a Linux sysfs CPU list such as `"0-7,16-23"` into sorted CPU IDs.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_cpulist(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<usize>(), b.parse::<usize>()) {
                if lo <= hi && hi - lo < 4096 {
                    out.extend(lo..=hi);
                }
            }
        } else if let Ok(c) = part.parse::<usize>() {
            out.push(c);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Discover NUMA nodes as lists of logical CPU IDs. Returns a single empty
/// group on non-Linux or single-node systems.
pub fn numa_nodes() -> Vec<Vec<usize>> {
    #[cfg(target_os = "linux")]
    {
        let mut nodes: Vec<(usize, Vec<usize>)> = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/node") {
            for e in entries.flatten() {
                let name = e.file_name();
                let Some(s) = name.to_str() else { continue };
                let Some(rest) = s.strip_prefix("node") else { continue };
                let Ok(id) = rest.parse::<usize>() else { continue };
                let path = e.path().join("cpulist");
                if let Ok(text) = std::fs::read_to_string(path) {
                    let cpus = parse_cpulist(&text);
                    if !cpus.is_empty() {
                        nodes.push((id, cpus));
                    }
                }
            }
        }
        nodes.sort_by_key(|(id, _)| *id);
        if nodes.len() > 1 {
            return nodes.into_iter().map(|(_, cpus)| cpus).collect();
        }
    }
    vec![Vec::new()]
}

/// Pin the calling thread to `cpus` on Linux (no-op if empty or on other OSes).
pub fn pin_to_cpus(cpus: &[usize]) {
    #[cfg(target_os = "linux")]
    {
        if cpus.is_empty() {
            return;
        }
        // Standard glibc cpu_set_t is 128 bytes (1024 CPUs).
        const WORDS: usize = 1024 / 64;
        let mut mask = [0u64; WORDS];
        let mut any = false;
        for &c in cpus {
            if c < 1024 {
                mask[c / 64] |= 1u64 << (c % 64);
                any = true;
            }
        }
        if !any {
            return;
        }
        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
        }
        // SAFETY: `mask` is `WORDS * 8 = 128` bytes, matching `cpusetsize`.
        unsafe {
            sched_setaffinity(0, core::mem::size_of_val(&mask), mask.as_ptr());
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cpus;
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn aligned_zeroed_and_copied() {
        let a = LargeAlloc::new(3 * 1024 * 1024 + 5).unwrap();
        assert_eq!(a.as_ptr() as usize % HUGE, 0);
        assert!(a.len() >= 3 * 1024 * 1024 + 5);
        let s = unsafe { core::slice::from_raw_parts(a.as_ptr(), a.len()) };
        assert!(s.iter().all(|&b| b == 0));
        let src: Vec<u8> = (0..100_000u32).map(|i| i as u8).collect();
        let (_owner, copy) = LargeAlloc::copy_of(&src).unwrap();
        assert_eq!(copy, &src[..]);
    }
}
