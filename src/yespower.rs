//! Yespower 1.0 (Openwall, BSD-2) through the C code in native/yespower.
//! - Korsh (KSH): N=256, r=8, no personalization. One `Hasher` per thread.
//! - MinotaurX (OBD) uses its own 64-byte Yespower call (N=2048, r=8, "et in arcadia ego")
//!   inside the MinotaurX hash in native/sph/minotaurx.c.

use std::ffi::c_void;

unsafe extern "C" {
    fn mh_yespower_korsh_new() -> *mut c_void;
    fn mh_yespower_korsh(local: *mut c_void, input: *const u8, len: usize, out: *mut u8) -> i32;
    fn mh_yespower_korsh_free(local: *mut c_void);
    fn mh_yespower_minotaurx(input: *const u8, out: *mut u8);
    fn minotaurx_hash(input: *const u8, output: *mut u8);
}

pub struct Hasher(*mut c_void);

// The working memory is only ever used by the thread that owns the Hasher.
unsafe impl Send for Hasher {}

impl Hasher {
    pub fn new() -> Option<Hasher> {
        let p = unsafe { mh_yespower_korsh_new() };
        if p.is_null() { None } else { Some(Hasher(p)) }
    }

    /// Korsh Yespower hash of `input` (the 80-byte block header), little-endian like the node's uint256.
    pub fn hash(&mut self, input: &[u8], out: &mut [u8; 32]) -> bool {
        unsafe { mh_yespower_korsh(self.0, input.as_ptr(), input.len(), out.as_mut_ptr()) == 0 }
    }
}

impl Drop for Hasher {
    fn drop(&mut self) {
        unsafe { mh_yespower_korsh_free(self.0) }
    }
}

/// Korsh Yespower hash (one-off, for tests).
pub fn hash_once(input: &[u8]) -> [u8; 32] {
    let mut h = Hasher::new().expect("yespower memory");
    let mut out = [0u8; 32];
    assert!(h.hash(input, &mut out));
    out
}

/// MinotaurX hash of an 80-byte block header. Uses the thread-local Yespower memory.
pub fn minotaurx(input: &[u8; 80], out: &mut [u8; 32]) {
    unsafe { minotaurx_hash(input.as_ptr(), out.as_mut_ptr()) }
}

/// Expose the MinotaurX Yespower leaf for tests.
#[allow(dead_code)]
pub fn minotaurx_yespower(input: &[u8; 64]) -> [u8; 32] {
    let mut out = [0u8; 32];
    unsafe { mh_yespower_minotaurx(input.as_ptr(), out.as_mut_ptr()) };
    out
}
