//! Havenite's Yespower (yespower 1.0, N=2048, r=32, personalization "Havenite/Yespower/v1"), from the
//! same C code the Havenite node uses (native/yespower). One `Hasher` per thread: it owns the ~8 MB of
//! working memory that each hash needs.

use std::ffi::c_void;

unsafe extern "C" {
    fn mh_yespower_havn_new() -> *mut c_void;
    fn mh_yespower_havn(local: *mut c_void, input: *const u8, len: usize, out: *mut u8) -> i32;
    fn mh_yespower_havn_free(local: *mut c_void);
}

pub struct Hasher(*mut c_void);

// The working memory is only ever used by the thread that owns the Hasher.
unsafe impl Send for Hasher {}

impl Hasher {
    pub fn new() -> Option<Hasher> {
        let p = unsafe { mh_yespower_havn_new() };
        if p.is_null() { None } else { Some(Hasher(p)) }
    }

    /// Yespower hash of `input` (the 80-byte block header), little-endian like the node's uint256.
    pub fn hash(&mut self, input: &[u8], out: &mut [u8; 32]) -> bool {
        unsafe { mh_yespower_havn(self.0, input.as_ptr(), input.len(), out.as_mut_ptr()) == 0 }
    }
}

impl Drop for Hasher {
    fn drop(&mut self) {
        unsafe { mh_yespower_havn_free(self.0) };
    }
}

/// One-off hash (self-test).
pub fn hash_once(input: &[u8]) -> [u8; 32] {
    let mut h = Hasher::new().expect("yespower memory");
    let mut out = [0u8; 32];
    assert!(h.hash(input, &mut out));
    out
}
