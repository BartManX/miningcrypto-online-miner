//! Etchash (Ethereum Classic) reference implementation on the CPU: ethash's hashimoto over the
//! same DAG the ProgPoW coins use, with ECIP-1099's 60000-block epochs.
//!
//! The GPU kernel computes the same thing; this version checks every GPU result before it is sent
//! and is the reference the kernel is tested against.

use super::progpow::{epoch_of_seed, fnv1, Light, ETCHASH};
use sha3::{Digest, Keccak256, Keccak512};

/// Block where ECIP-1099 doubled the epoch length on Ethereum Classic mainnet.
pub const ECIP1099_BLOCK: u64 = 11_700_000;

/// The Etchash epoch for a pool's seed hash. The seed advances every 30000 blocks, so after
/// ECIP-1099 a seed hash of ethash epoch 2E belongs to Etchash epoch E.
pub fn epoch_of_etc_seed(seed: &[u8; 32]) -> Option<u64> {
    let s = epoch_of_seed(seed)?;
    Some(if s * 30000 >= ECIP1099_BLOCK { s / 2 } else { s })
}

/// Light cache (and DAG sizes) for an Etchash epoch.
pub fn light(epoch: u64) -> Light {
    let seed_epoch = if epoch * 60000 >= ECIP1099_BLOCK { epoch * 2 } else { epoch };
    Light::with_seed(ETCHASH, epoch, seed_epoch)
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
    fn etc_epochs() {
        // block 25,932,420 (Dec 2026) is in Etchash epoch 432, whose seed is ethash epoch 864's
        let l = super::super::progpow::seed_hash(864);
        assert_eq!(epoch_of_etc_seed(&l), Some(432));
        // before ECIP-1099 the seed and epoch were the same
        assert_eq!(epoch_of_etc_seed(&super::super::progpow::seed_hash(10)), Some(10));
    }

    /// Same results as libetchash (what the pool's Miningcore checks shares with) at block 25,932,420.
    #[test]
    fn matches_libetchash() {
        let l = light(432);
        let mut h = [0u8; 32];
        for i in 0..32 {
            h[i] = (i * 7 + 1) as u8;
        }
        let want = [
            (0x123456789abcdef0u64, "de13ad5767ac255aa86e2220ef7550d29c312dc0cbd3fbfe0f148072b40b2253", "71e1d0a96ef1282f7355d3b2591c6ecf2f258d7be6b33cab942f43d630812330"),
            (0, "0a724799c9e67d7b4edee62174ff7e4f3fa9789e91e0e78ebf01c2befc7d5403", "c880e8178da2bc086833c1dfd65e45f3b1c46b8d4eb30e3a5f59f241e270beaf"),
            (u64::MAX, "bff761cf802b1250e32ecb2b604062f1a543aa9c81db50ffa7e1d4e71d832920", "c2558e0e9d47c6fbb0c2fb790f2aa03171c0244c149908b3d42d06afff9f85ca"),
        ];
        for (n, r, m) in want {
            let (fin, mix) = hash(&l, &h, n);
            assert_eq!(hex::encode(fin), r, "result for nonce {n:x}");
            assert_eq!(hex::encode(mix), m, "mix for nonce {n:x}");
        }
    }
}
