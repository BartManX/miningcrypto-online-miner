//! MercaHash V2: Mercatura (MCA) proof of work over the 80-byte block header. CPU reference,
//! ported from Mercatura Core's src/crypto/mercahash_v2.cpp (MIT). 16 MiB scratchpad of 262,144
//! 64-byte lines per hash: fill, bind, 16,384 mix steps, 256 final samples, SHA3-256.

use sha3::{Digest, Sha3_256, Sha3_512};

pub const LINES: usize = 262_144;
pub const LINE_MASK: u64 = LINES as u64 - 1;
pub const PAD_WORDS: usize = LINES * 8;
pub const BIND_BLOCKS: u64 = 4096;
pub const MIX_STEPS: u64 = 16_384;

pub const C: [u64; 8] = [
    0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93,
    0xA0761D6478BD642F, 0xE7037ED1A0B428DB, 0x8EBC6AF09C88C6E3, 0x589965CC75374CC3,
];
pub const R1: [u32; 8] = [13, 29, 43, 57, 17, 31, 47, 59];
pub const R2: [u32; 8] = [37, 53, 11, 23, 41, 7, 19, 61];
pub const CR: [u32; 8] = [7, 19, 31, 43, 11, 23, 37, 53];

#[inline(always)]
fn g(s: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(32);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(24);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(63);
}

#[inline(always)]
fn arx_columns(s: &mut [u64; 16]) {
    g(s, 0, 4, 8, 12);
    g(s, 1, 5, 9, 13);
    g(s, 2, 6, 10, 14);
    g(s, 3, 7, 11, 15);
}

#[inline(always)]
fn arx_diagonals(s: &mut [u64; 16]) {
    g(s, 0, 5, 10, 15);
    g(s, 1, 6, 11, 12);
    g(s, 2, 7, 8, 13);
    g(s, 3, 4, 9, 14);
}

#[inline(always)]
fn arx_round(s: &mut [u64; 16]) {
    arx_columns(s);
    arx_diagonals(s);
}

#[inline(always)]
fn line(pad: &[u64], i: u64) -> [u64; 8] {
    let o = i as usize * 8;
    pad[o..o + 8].try_into().unwrap()
}

/// The two SHA3-512 digests of the header that start a hash: the 16 state words.
pub fn initial_state(header: &[u8; 80]) -> [u64; 16] {
    let mut s = [0u64; 16];
    for (k, dom) in [b"MercaHash-v2/state/0", b"MercaHash-v2/state/1"].iter().enumerate() {
        let mut h = Sha3_512::new();
        h.update(&dom[..]);
        h.update(header);
        let d = h.finalize();
        for i in 0..8 {
            s[8 * k + i] = u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap());
        }
    }
    s
}

/// SHA3-256 over the domain, the header and the final state: the proof-of-work hash
/// (compared as a little-endian 256-bit number).
pub fn finalize(s: &[u64; 16], header: &[u8; 80]) -> [u8; 32] {
    let mut h = Sha3_256::new();
    h.update(b"MercaHash-v2/final");
    h.update(header);
    for w in s {
        h.update(w.to_le_bytes());
    }
    h.finalize().into()
}

fn fill(s: &mut [u64; 16], pad: &mut [u64]) {
    s[0] ^= C[0];
    s[5] ^= C[1];
    s[10] ^= C[2];
    s[15] ^= C[3];
    for i in 0..LINES as u64 {
        s[0] = s[0].wrapping_add(i);
        s[7] ^= i.rotate_left(17);
        s[8] = s[8].wrapping_add(i ^ C[0]);
        s[15] ^= i.rotate_left(41);
        if i & 1 == 0 { arx_columns(s) } else { arx_diagonals(s) }
        let mut l = [0u64; 8];
        for j in 0..8 {
            l[j] = s[j] ^ s[j + 8];
        }
        let o = i as usize * 8;
        pad[o..o + 8].copy_from_slice(&l);
        s[0] = s[0].wrapping_add(l[3]);
        s[1] ^= l[4].rotate_left(11);
        s[2] = s[2].wrapping_add(l[5]);
        s[3] ^= l[6].rotate_left(23);
        s[4] = s[4].wrapping_add(l[7]);
        s[5] ^= l[0].rotate_left(37);
        s[6] = s[6].wrapping_add(l[1]);
        s[7] ^= l[2].rotate_left(53);
        s[8] ^= l[5];
        s[9] = s[9].wrapping_add(l[6].rotate_left(7));
        s[10] ^= l[7];
        s[11] = s[11].wrapping_add(l[0].rotate_left(19));
        s[12] ^= l[1];
        s[13] = s[13].wrapping_add(l[2].rotate_left(31));
        s[14] ^= l[3];
        s[15] = s[15].wrapping_add(l[4].rotate_left(47));
    }
}

fn bind(s: &mut [u64; 16], pad: &mut [u64]) {
    s[0] ^= C[4];
    s[8] = s[8].wrapping_add(C[5]);
    arx_round(s);
    for block in 0..BIND_BLOCKS {
        let base = block * 64;
        let head = line(pad, base);
        let seed = s[0] ^ s[7].rotate_left(19) ^ s[13] ^ head[0] ^ head[7].rotate_left(31) ^ block.wrapping_mul(C[1]) ^ C[6];
        let prev_block = if block == 0 { BIND_BLOCKS - 1 } else { block - 1 };
        let ref_block = if block == 0 { BIND_BLOCKS - 1 } else { seed % block };
        let rot = (seed >> 17) & 63;
        let mut acc = [0u64; 8];
        for l in 0..64u64 {
            let cur_i = base + l;
            let cur = line(pad, cur_i);
            let prev = line(pad, prev_block * 64 + ((l + 63) & 63));
            let rf = line(pad, ref_block * 64 + ((l + rot) & 63));
            let tag = block ^ l.wrapping_mul(C[0]);
            let mut b = [0u64; 8];
            for j in 0..8 {
                let x = cur[j].wrapping_add(prev[(j + 1) & 7]);
                let y = rf[(j + 3) & 7].wrapping_add(s[(j + l as usize) & 15]);
                b[j] = x ^ y.rotate_left(R1[j]) ^ tag.rotate_left(R2[j]);
            }
            let o = cur_i as usize * 8;
            pad[o..o + 8].copy_from_slice(&b);
            for j in 0..8 {
                acc[j] ^= b[j].wrapping_add(b[(j + 1) & 7].rotate_left(R2[j]));
            }
        }
        for j in 0..8 {
            s[j] ^= acc[j].wrapping_add(seed);
            s[j + 8] = s[j + 8].wrapping_add(acc[(j + 3) & 7].rotate_left(R1[j]) ^ block);
        }
        if (block + 1) % 16 == 0 {
            arx_round(s);
        }
    }
    arx_round(s);
}

fn primary(s: &mut [u64; 16], pad: &mut [u64], step: u64) -> (u64, [u64; 8]) {
    let seed = s[0] ^ s[5].rotate_left(17) ^ s[10] ^ s[15].rotate_left(41) ^ step.wrapping_mul(C[0]);
    let idx = seed & LINE_MASK;
    let mem = line(pad, idx);
    for j in 0..8 {
        let x = mem[j] ^ s[j + 8].rotate_left(R1[j]) ^ step.wrapping_mul(C[j]);
        s[j] = s[j].wrapping_add(x);
    }
    for j in 0..8 {
        let y = s[j].wrapping_add(mem[(j + 3) & 7]).wrapping_add(s[(j + 5) & 7].rotate_left(R2[j]));
        s[j + 8] = (s[j + 8] ^ y).rotate_left(R1[(j + 3) & 7]);
    }
    let mut w = [0u64; 8];
    for j in 0..8 {
        w[j] = mem[j] ^ s[j] ^ s[j + 8].rotate_left(R2[j]) ^ step.wrapping_mul(C[(j + 1) & 7]);
    }
    let o = idx as usize * 8;
    pad[o..o + 8].copy_from_slice(&w);
    s[0] ^= w[5];
    s[1] = s[1].wrapping_add(w[6].rotate_left(9));
    s[2] ^= w[7];
    s[3] = s[3].wrapping_add(w[0].rotate_left(21));
    s[4] ^= w[1];
    s[5] = s[5].wrapping_add(w[2].rotate_left(33));
    s[6] ^= w[3];
    s[7] = s[7].wrapping_add(w[4].rotate_left(45));
    s[8] = s[8].wrapping_add(w[3]);
    s[9] ^= w[4].rotate_left(15);
    s[10] = s[10].wrapping_add(w[5]);
    s[11] ^= w[6].rotate_left(27);
    s[12] = s[12].wrapping_add(w[7]);
    s[13] ^= w[0].rotate_left(39);
    s[14] = s[14].wrapping_add(w[1]);
    s[15] ^= w[2].rotate_left(51);
    (idx, w)
}

fn secondary(s: &mut [u64; 16], pad: &mut [u64], step: u64, pri_w: &[u64; 8], pri_idx: u64) -> (u64, [u64; 8]) {
    let seed = s[2] ^ s[7].rotate_left(23) ^ s[9] ^ s[14].rotate_left(37) ^ pri_w[(step & 7) as usize] ^ step.wrapping_mul(C[3]);
    let mut idx = seed & LINE_MASK;
    if idx == pri_idx {
        idx ^= 1;
    }
    let mem = line(pad, idx);
    for j in 0..8 {
        let z = mem[j].wrapping_add(s[(j + 11) & 15]).wrapping_add(step ^ C[(j + 5) & 7]);
        s[j + 8] = s[j + 8].wrapping_add(z.rotate_left(R2[j]));
    }
    for j in 0..8 {
        s[j] = (s[j] ^ mem[(j + 5) & 7] ^ s[j + 8]).rotate_left(R1[j]);
    }
    let mut w = [0u64; 8];
    for j in 0..8 {
        w[j] = mem[j].wrapping_add(s[j]).wrapping_add(s[j + 8].rotate_left(R1[(j + 2) & 7])).wrapping_add(step.wrapping_mul(C[(j + 6) & 7]));
    }
    let o = idx as usize * 8;
    pad[o..o + 8].copy_from_slice(&w);
    s[0] = s[0].wrapping_add(w[7]);
    s[1] ^= w[0].rotate_left(13);
    s[2] = s[2].wrapping_add(w[1]);
    s[3] ^= w[2].rotate_left(25);
    s[4] = s[4].wrapping_add(w[3]);
    s[5] ^= w[4].rotate_left(35);
    s[6] = s[6].wrapping_add(w[5]);
    s[7] ^= w[6].rotate_left(49);
    s[8] ^= w[2];
    s[9] = s[9].wrapping_add(w[3].rotate_left(17));
    s[10] ^= w[4];
    s[11] = s[11].wrapping_add(w[5].rotate_left(29));
    s[12] ^= w[6];
    s[13] = s[13].wrapping_add(w[7].rotate_left(43));
    s[14] ^= w[0];
    s[15] = s[15].wrapping_add(w[1].rotate_left(55));
    (idx, w)
}

fn checkpoint(s: &mut [u64; 16], step: u64, pri_idx: u64, sec_idx: u64, pri_w: &[u64; 8], sec_w: &[u64; 8]) {
    let mut h = Sha3_512::new();
    h.update(b"MercaHash-v2/checkpoint");
    for v in [step, pri_idx, sec_idx] {
        h.update(v.to_le_bytes());
    }
    for v in s.iter().chain(pri_w).chain(sec_w) {
        h.update(v.to_le_bytes());
    }
    let d = h.finalize();
    let dv: [u64; 8] = core::array::from_fn(|i| u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()));
    for j in 0..8 {
        s[j] ^= dv[j];
        s[j + 8] = s[j + 8].wrapping_add(dv[(j + 3) & 7].rotate_left(CR[j]));
    }
    arx_round(s);
}

fn mix(s: &mut [u64; 16], pad: &mut [u64]) {
    for step in 1..=MIX_STEPS {
        let (pri_idx, pri_w) = primary(s, pad, step);
        if step % 16 == 0 {
            let (sec_idx, sec_w) = secondary(s, pad, step, &pri_w, pri_idx);
            if step % 64 == 0 {
                s[0] ^= step;
                s[8] = s[8].wrapping_add(step.wrapping_mul(C[2]));
                arx_round(s);
                arx_round(s);
            }
            if step % 1024 == 0 {
                checkpoint(s, step, pri_idx, sec_idx, &pri_w, &sec_w);
            }
        }
    }
}

fn final_sample(s: &mut [u64; 16], pad: &[u64]) {
    for sample in 0..256u64 {
        let seed = s[0] ^ s[5].rotate_left(17) ^ s[10] ^ s[15].rotate_left(41) ^ sample.wrapping_mul(C[0]);
        let idx = seed & LINE_MASK;
        let mem = line(pad, idx);
        for j in 0..8 {
            let x = mem[j] ^ s[j + 8].rotate_left(R1[j]) ^ sample.wrapping_add(C[j]);
            s[j] = s[j].wrapping_add(x);
        }
        for j in 0..8 {
            s[j + 8] = (s[j + 8] ^ s[j] ^ mem[(j + 3) & 7]).rotate_left(R2[j]);
        }
        s[0] ^= idx;
        s[8] = s[8].wrapping_add(idx.rotate_left(29));
        if (sample + 1) % 16 == 0 {
            arx_round(s);
        }
    }
}

/// A reusable 16 MiB scratchpad (one per mining thread).
pub struct Hasher {
    pad: Vec<u64>,
}

impl Default for Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher {
    pub fn new() -> Hasher {
        Hasher { pad: vec![0u64; PAD_WORDS] }
    }

    pub fn hash(&mut self, header: &[u8; 80]) -> [u8; 32] {
        let mut s = initial_state(header);
        fill(&mut s, &mut self.pad);
        bind(&mut s, &mut self.pad);
        mix(&mut s, &mut self.pad);
        final_sample(&mut s, &self.pad);
        finalize(&s, header)
    }
}

/// One hash with its own scratchpad (tests and one-off checks).
pub fn hash(header: &[u8; 80]) -> [u8; 32] {
    Hasher::new().hash(header)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pow_hex(header_hex: &str) -> String {
        let h: [u8; 80] = hex::decode(header_hex).unwrap().try_into().unwrap();
        let mut d = hash(&h);
        d.reverse();
        hex::encode(d)
    }

    /// Mercatura mainnet blocks 0, 1 and 16: the proof-of-work hashes of their real headers
    /// (all below the 0x1f00ffff target), as the reference C implementation computes them.
    #[test]
    fn mainnet_headers() {
        assert_eq!(pow_hex("010000000000000000000000000000000000000000000000000000000000000000000000a6caa8652f3c65c9fa808fd16d2dd2d93a562acb77e8f21433bc5f38da9ec9b050540e6bffff001ff8670000"),
            "00006ee96f02120302d8bd2adc28827f09a27fe15c873e9aae5ea3e3be64748c");
        assert_eq!(pow_hex("00000020e3f352b9cc1290fad60578ac8a6a01b68af8ef758aed3222d401795d152208e10bf051d9868f2dec5304df377d4a1d8944a8cb9754c231511f3cf538c3e98a8504570e6bffff001ff5ec0000"),
            "000041df0ba857e941fda361fd85e74eac4c9a618472e95225f43a5d8faa5442");
        assert_eq!(pow_hex("000000203a6868b5b306e3ce3bc2b0794650225a5cdbfd071f59b57b6c62b208c88b9e77412fce2f2210f58151070c6d52d7b46255639db0845488c21b69fb111e64ec188b570e6bffff001f2e620100"),
            "0000eb031082275677dead8c32c50c73b3133cff84778e505bedba05f67836ef");
        // one nonce bit changed: an ordinary hash, far above the target
        assert_eq!(pow_hex("000000203a6868b5b306e3ce3bc2b0794650225a5cdbfd071f59b57b6c62b208c88b9e77412fce2f2210f58151070c6d52d7b46255639db0845488c21b69fb111e64ec188b570e6bffff001f2e620101"),
            "aa65451a0ea888d69569cfc53db18cbff7c0b8b38ea193dab3a97f1ae7b090d5");
    }
}
