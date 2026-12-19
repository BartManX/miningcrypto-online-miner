//! Ethash (KPOW) reference implementation on the CPU: ethash's hashimoto over the
//! same DAG the ProgPoW coins use, with standard 30000-block epochs.
//!
//! The GPU kernel computes the same thing; this version checks every GPU result before it is sent
//! and is the reference the kernel is tested against.

use super::progpow::{fnv1, Light, ETHASH};
use sha3::{Digest, Keccak256, Keccak512};

/// The Ethash epoch for a pool's seed hash.
pub fn epoch_of_seed(seed: &[u8; 32]) -> Option<u64> {
    super::progpow::epoch_of_seed(&ETHASH, seed)
}

/// Light cache (and DAG sizes) for an Ethash epoch.
pub fn light(epoch: u64) -> Light {
    Light::with_seed(ETHASH, epoch, epoch)
}

/// 128-byte DAG page `p` (two 512-bit nodes) as 32 words.
fn page(light: &Light, p: u64) -> [u32; 32] {
    let mut out = [0u32; 32];
    out[..16].copy_from_slice(&light.dataset_item(2 * p));
    out[16..].copy_from_slice(&light.dataset_item(2 * p + 1));
    out
}

/// Ethash hashimoto with the light cache. Returns (final hash, mix digest), both as the 32 bytes
/// the pool compares (the final hash is a big-endian number to compare with the share target).
pub fn hash(light: &Light, header: &[u8; 32], nonce: u64) -> ([u8; 32], [u8; 32]) {
    let pages = light.full_items;
    let mut seed_in = [0u8; 40];
    seed_in[..32].copy_from_slice(header);
    seed_in[32..].copy_from_slice(&nonce.to_le_bytes());
    let s: [u8; 64] = Keccak512::digest(seed_in).into();
    let mut sw = [0u32; 16];
    for i in 0..16 {
        sw[i] = u32::from_le_bytes(s[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let mut mix = [0u32; 32];
    for i in 0..32 {
        mix[i] = sw[i % 16];
    }
    for i in 0..64u32 {
        let p = fnv1(i ^ sw[0], mix[(i % 32) as usize]) as u64 % pages;
        let d = page(light, p);
        for k in 0..32 {
            mix[k] = fnv1(mix[k], d[k]);
        }
    }
    let mut cmix = [0u8; 32];
    for j in 0..8 {
        let c = fnv1(fnv1(fnv1(mix[4 * j], mix[4 * j + 1]), mix[4 * j + 2]), mix[4 * j + 3]);
        cmix[j * 4..j * 4 + 4].copy_from_slice(&c.to_le_bytes());
    }
    let mut fin_in = [0u8; 96];
    fin_in[..64].copy_from_slice(&s);
    fin_in[64..].copy_from_slice(&cmix);
    let fin: [u8; 32] = Keccak256::digest(fin_in).into();
    (fin, cmix)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ethash_epochs() {
        let l = super::super::progpow::seed_hash_for(&ETHASH, 10);
        assert_eq!(epoch_of_seed(&l), Some(10));
    }

    #[test]
    fn epoch0_sizes() {
        // epoch 0: cache 262139 x 64 bytes, DAG 8388593 x 128 bytes
        let l = light(0);
        assert_eq!(l.cache.len(), 262139);
        assert_eq!(l.full_items, 8_388_593);
    }
}
