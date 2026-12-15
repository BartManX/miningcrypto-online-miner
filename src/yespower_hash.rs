//! Havenite Yespower proof of work, through the CPU reference in native/yespower.
//! yespower 1.0, N=2048, r=32, personalization "Havenite/Yespower/v1" — identical to the
//! daemon's CBlockHeader::GetYespowerHash and the pool's yespowerhavenite. The input is the
//! plain 80-byte Bitcoin-style header.

unsafe extern "C" {
    fn mhyp_hash(data: *const u8, len: u32, out: *mut u8) -> i32;
}

/// Havenite Yespower hash of `data` (the raw bytes, as the daemon hashes them).
pub fn hash(data: &[u8]) -> [u8; 32] {
    let mut out = [0xffu8; 32];
    if unsafe { mhyp_hash(data.as_ptr(), data.len() as u32, out.as_mut_ptr()) } != 0 {
        out = [0xff; 32]; // never a share
    }
    out
}

/// Known-answer vector shared with the daemon and the pool: bytes 0..79 hash to this. A mismatch
/// means this build computes wrong hashes and must not mine.
pub fn ready() -> bool {
    let mut h = [0u8; 80];
    for (i, b) in h.iter_mut().enumerate() {
        *b = i as u8;
    }
    hex::encode(hash(&h)) == "2bc4cb45ffcad8e80e665c56086b7293d67314845ebf6ab6f82e47eb232221c7"
}

/// Returns (name, passed) for the startup self-test.
pub fn selftest() -> Vec<(String, bool)> {
    vec![("Havenite Yespower KAT (0..79)".to_string(), ready())]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kat() {
        assert!(ready());
    }
}
