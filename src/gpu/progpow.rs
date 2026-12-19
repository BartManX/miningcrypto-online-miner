//! ProgPoW family reference implementation (CPU): ethash light cache / DAG items and the ProgPoW
//! hash for KawPoW (ABRS, FPOW, SLNT, BTQ, FREN, GAEL) and EmberPow (NEMB).
//!
//! The GPU kernels compute the same thing much faster; this version builds the light cache the GPU
//! uses to generate the DAG, checks every GPU result before it is sent to the pool, and is the
//! reference the GPU code is tested against.

use sha3::{Digest, Keccak256, Keccak512};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Kaw,
    /// Nember's EmberPow: KawPoW with its own padding ("NEMBER-EMBERPOW"), seed chain starting at
    /// keccak256("Nember") and fixed epoch-192 DAG / cache sizes
    Ember,
    /// plain Ethash (shares the light cache and DAG code, not the ProgPoW hash)
    Plain,
}

/// The parameters that differ between the ProgPoW coins.
#[derive(Clone, Copy, Debug)]
pub struct Variant {
    pub kind: Kind,
    pub epoch_length: u64,
    pub full_init: u64,
    pub full_growth: u64,
    pub parents: u32,
    pub period: u64,
    pub cnt_cache: usize,
    pub cnt_math: usize,
}

pub const KAWPOW: Variant = Variant {
    kind: Kind::Kaw, epoch_length: 7500, full_init: 1 << 30, full_growth: 1 << 23, parents: 512,
    period: 3, cnt_cache: 11, cnt_math: 18,
};
/// EmberPow (Nember): KawPoW with Nember's padding and seed. The DAG and light cache keep the
/// sizes of epoch 192 for every epoch (`full_growth` is 0 and the size epoch is fixed).
pub const EMBERPOW: Variant = Variant {
    kind: Kind::Ember, epoch_length: 7500, full_init: 1 << 30, full_growth: 0, parents: 512,
    period: 3, cnt_cache: 11, cnt_math: 18,
};
/// EmberPow's fixed DAG size is ethash epoch 192's size.
pub const EMBERPOW_SIZE_EPOCH: u64 = 192;

/// Plain Ethash (KPOW): standard epochs of 30000 blocks, 1 GiB growing by 8 MiB per epoch.
/// Only `full_init`, `full_growth`, `parents` and `epoch_length` are used; the ProgPoW fields are not.
pub const ETHASH: Variant = Variant {
    kind: Kind::Plain, epoch_length: 30000, full_init: 1 << 30, full_growth: 1 << 23, parents: 256,
    period: 1, cnt_cache: 0, cnt_math: 0,
};

const LIGHT_INIT: u64 = 1 << 24;
const LIGHT_GROWTH: u64 = 1 << 17;
pub const NUM_LANES: usize = 16;
pub const NUM_REGS: usize = 32;
pub const L1_WORDS: usize = 16 * 1024 / 4;
const FNV_PRIME: u32 = 0x01000193;
const FNV_OFFSET: u32 = 0x811c9dc5;

const RAVENCOIN_KAWPOW: [u32; 15] = [0x72, 0x41, 0x56, 0x45, 0x4E, 0x43, 0x4F, 0x49, 0x4E, 0x4B, 0x41, 0x57, 0x50, 0x4F, 0x57];
/// "NEMBER-EMBERPOW"
pub const NEMBER_EMBERPOW: [u32; 15] = [0x4E, 0x45, 0x4D, 0x42, 0x45, 0x52, 0x2D, 0x45, 0x4D, 0x42, 0x45, 0x52, 0x50, 0x4F, 0x57];

/// The 15-word keccak padding of the ProgPoW coins.
pub fn pad(kind: Kind) -> &'static [u32; 15] {
    if kind == Kind::Ember { &NEMBER_EMBERPOW } else { &RAVENCOIN_KAWPOW }
}

/// The first seed of the chain: keccak256("Nember") for EmberPow, zero for the others.
pub fn seed_start(kind: Kind) -> [u8; 32] {
    if kind == Kind::Ember { Keccak256::digest(b"Nember").into() } else { [0u8; 32] }
}

/// The size epoch for the cache and DAG: EmberPow always uses epoch 192's sizes.
fn size_epoch(v: &Variant, epoch: u64) -> u64 {
    if v.kind == Kind::Ember { EMBERPOW_SIZE_EPOCH } else { epoch }
}

#[inline]
pub fn fnv1(u: u32, v: u32) -> u32 {
    u.wrapping_mul(FNV_PRIME) ^ v
}
#[inline]
pub fn fnv1a(u: u32, v: u32) -> u32 {
    (u ^ v).wrapping_mul(FNV_PRIME)
}

// ---------------------------------------------------------------------------- keccak-f[800]

const RC800: [u32; 22] = [
    0x00000001, 0x00008082, 0x0000808A, 0x80008000, 0x0000808B, 0x80000001, 0x80008081, 0x00008009, 0x0000008A,
    0x00000088, 0x80008009, 0x8000000A, 0x8000808B, 0x0000008B, 0x00008089, 0x00008003, 0x00008002, 0x00000080,
    0x0000800A, 0x8000000A, 0x80008081, 0x00008080,
];
const RHO: [u32; 24] = [1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44];
const PI: [usize; 24] = [10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1];

pub fn keccak_f800(a: &mut [u32; 25]) {
    for rc in RC800 {
        let mut c = [0u32; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                a[x + 5 * y] ^= d;
            }
        }
        let mut last = a[1];
        for i in 0..24 {
            let j = PI[i];
            let t = a[j];
            a[j] = last.rotate_left(RHO[i] % 32);
            last = t;
        }
        for y in 0..5 {
            let row = [a[5 * y], a[5 * y + 1], a[5 * y + 2], a[5 * y + 3], a[5 * y + 4]];
            for x in 0..5 {
                a[5 * y + x] = row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        a[0] ^= rc;
    }
}

// ---------------------------------------------------------------------------- KISS99

#[derive(Clone, Copy)]
pub struct Kiss99 {
    pub z: u32,
    pub w: u32,
    pub jsr: u32,
    pub jcong: u32,
}

impl Kiss99 {
    #[inline]
    pub fn next(&mut self) -> u32 {
        self.z = 36969u32.wrapping_mul(self.z & 0xffff).wrapping_add(self.z >> 16);
        self.w = 18000u32.wrapping_mul(self.w & 0xffff).wrapping_add(self.w >> 16);
        self.jcong = 69069u32.wrapping_mul(self.jcong).wrapping_add(1234567);
        self.jsr ^= self.jsr << 17;
        self.jsr ^= self.jsr >> 13;
        self.jsr ^= self.jsr << 5;
        (((self.z << 16).wrapping_add(self.w)) ^ self.jcong).wrapping_add(self.jsr)
    }
}

// ---------------------------------------------------------------------------- epochs and the light cache

fn is_odd_prime(n: u64) -> bool {
    let mut d = 3u64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn largest_prime(upper: u64) -> u64 {
    let mut n = upper;
    if n < 2 {
        return 0;
    }
    if n == 2 {
        return 2;
    }
    if n % 2 == 0 {
        n -= 1;
    }
    while !is_odd_prime(n) {
        n -= 2;
    }
    n
}

pub fn light_items(v: &Variant, epoch: u64) -> u64 {
    let e = size_epoch(v, epoch);
    largest_prime(LIGHT_INIT / 64 + e * (LIGHT_GROWTH / 64))
}

/// Number of 1024-bit dataset items (the DAG is twice as many 512-bit nodes).
pub fn full_items(v: &Variant, epoch: u64) -> u64 {
    let e = size_epoch(v, epoch);
    if v.kind == Kind::Ember {
        // fixed size: ethash epoch 192 (20,971,507 x 128 bytes)
        let n = v.full_init / 128 + e * ((1u64 << 23) / 128);
        return largest_prime(n);
    }
    largest_prime(v.full_init / 128 + e * (v.full_growth / 128))
}

/// Seed hash of `epoch` for this variant's chain.
pub fn seed_hash_for(v: &Variant, epoch: u64) -> [u8; 32] {
    let mut s = seed_start(v.kind);
    for _ in 0..epoch {
        s = Keccak256::digest(s).into();
    }
    s
}

/// Epoch whose seed hash this is (pools send the seed, not the epoch).
pub fn epoch_of_seed(v: &Variant, seed: &[u8; 32]) -> Option<u64> {
    let mut s = seed_start(v.kind);
    for e in 0..60000 {
        if &s == seed {
            return Some(e);
        }
        s = Keccak256::digest(s).into();
    }
    None
}

fn keccak512(data: &[u8]) -> [u8; 64] {
    Keccak512::digest(data).into()
}

fn words16(b: &[u8; 64]) -> [u32; 16] {
    let mut w = [0u32; 16];
    for i in 0..16 {
        w[i] = u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    }
    w
}

fn bytes64(w: &[u32; 16]) -> [u8; 64] {
    let mut b = [0u8; 64];
    for i in 0..16 {
        b[i * 4..i * 4 + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    b
}

/// Everything the CPU (and the GPU DAG generator) needs for one epoch.
pub struct Light {
    pub variant: Variant,
    pub epoch: u64,
    pub cache: Vec<[u32; 16]>,
    pub full_items: u64,
    /// first 16 KB of the DAG (ProgPoW's L1 cache)
    pub l1: Vec<u32>,
}

impl Light {
    pub fn new(v: Variant, epoch: u64) -> Light {
        Light::with_seed(v, epoch, epoch)
    }

    /// Sizes from `epoch`, seed from `seed_epoch`. They differ for Etchash: since ECIP-1099 an epoch
    /// is 60000 blocks but the seed still advances every 30000, so epoch E uses seed 2E.
    pub fn with_seed(v: Variant, epoch: u64, seed_epoch: u64) -> Light {
        let n = light_items(&v, epoch) as usize;
        let seed = seed_hash_for(&v, seed_epoch);
        let mut cache: Vec<[u8; 64]> = Vec::with_capacity(n);
        let mut item = keccak512(&seed);
        cache.push(item);
        for _ in 1..n {
            item = keccak512(&item);
            cache.push(item);
        }
        for _ in 0..3 {
            for i in 0..n {
                let t = u32::from_le_bytes(cache[i][0..4].try_into().unwrap());
                let v_ = (t as usize) % n;
                let w = (n + i - 1) % n;
                let mut x = [0u8; 64];
                for k in 0..64 {
                    x[k] = cache[v_][k] ^ cache[w][k];
                }
                cache[i] = keccak512(&x);
            }
        }
        let mut light = Light {
            variant: v,
            epoch,
            cache: cache.iter().map(words16).collect(),
            full_items: full_items(&v, epoch),
            l1: Vec::new(),
        };
        let mut l1 = Vec::with_capacity(L1_WORDS);
        for i in 0..(L1_WORDS / 16) as u64 {
            l1.extend_from_slice(&light.dataset_item(i));
        }
        light.l1 = l1;
        light
    }

    /// One 512-bit DAG node.
    pub fn dataset_item(&self, index: u64) -> [u32; 16] {
        let n = self.cache.len() as u64;
        let mut mix = self.cache[(index % n) as usize];
        mix[0] ^= index as u32;
        mix = words16(&keccak512(&bytes64(&mix)));
        let seed = index as u32;
        for j in 0..self.variant.parents {
            let t = fnv1(seed ^ j, mix[(j % 16) as usize]);
            let parent = &self.cache[(t as u64 % n) as usize];
            for k in 0..16 {
                mix[k] = fnv1(mix[k], parent[k]);
            }
        }
        words16(&keccak512(&bytes64(&mix)))
    }

    /// 2048-bit item (4 consecutive nodes) as 64 words.
    fn item2048(&self, index: u32) -> [u32; 64] {
        let mut out = [0u32; 64];
        for k in 0..4 {
            out[k * 16..k * 16 + 16].copy_from_slice(&self.dataset_item(index as u64 * 4 + k as u64));
        }
        out
    }
}

// ---------------------------------------------------------------------------- the random program

/// The per-period random program: register order and the KISS99 stream that picks the operations.
#[derive(Clone)]
pub struct ProgState {
    pub rng: Kiss99,
    dst_seq: [u32; NUM_REGS],
    src_seq: [u32; NUM_REGS],
    dst_counter: usize,
    src_counter: usize,
}

impl ProgState {
    pub fn new(prog_seed: u64) -> ProgState {
        let lo = prog_seed as u32;
        let hi = (prog_seed >> 32) as u32;
        let z = fnv1a(FNV_OFFSET, lo);
        let w = fnv1a(z, hi);
        let jsr = fnv1a(w, lo);
        let jcong = fnv1a(jsr, hi);
        let mut rng = Kiss99 { z, w, jsr, jcong };
        let mut dst_seq = [0u32; NUM_REGS];
        let mut src_seq = [0u32; NUM_REGS];
        for i in 0..NUM_REGS {
            dst_seq[i] = i as u32;
            src_seq[i] = i as u32;
        }
        for i in (2..=NUM_REGS).rev() {
            let j = (rng.next() % i as u32) as usize;
            dst_seq.swap(i - 1, j);
            let j = (rng.next() % i as u32) as usize;
            src_seq.swap(i - 1, j);
        }
        ProgState { rng, dst_seq, src_seq, dst_counter: 0, src_counter: 0 }
    }
    pub fn next_dst(&mut self) -> usize {
        let d = self.dst_seq[self.dst_counter % NUM_REGS];
        self.dst_counter += 1;
        d as usize
    }
    pub fn next_src(&mut self) -> usize {
        let s = self.src_seq[self.src_counter % NUM_REGS];
        self.src_counter += 1;
        s as usize
    }
}

/// Map the selector to a math operation index in the KawPoW/FiroPoW order (0 = add ... 10 = popcount).
#[inline]
pub fn math_op(kind: Kind, sel: u32) -> u32 {
    let s = sel % 11;
    let _ = kind;
    s
}

#[inline]
pub fn do_math(op: u32, a: u32, b: u32) -> u32 {
    match op {
        0 => a.wrapping_add(b),
        1 => a.wrapping_mul(b),
        2 => ((a as u64 * b as u64) >> 32) as u32,
        3 => a.min(b),
        4 => a.rotate_left(b & 31),
        5 => a.rotate_right(b & 31),
        6 => a & b,
        7 => a | b,
        8 => a ^ b,
        9 => a.leading_zeros() + b.leading_zeros(),
        _ => a.count_ones() + b.count_ones(),
    }
}

#[inline]
pub fn merge(a: u32, b: u32, sel: u32) -> u32 {
    let x = (sel >> 16) % 31 + 1;
    match sel % 4 {
        0 => a.wrapping_mul(33).wrapping_add(b),
        1 => (a ^ b).wrapping_mul(33),
        2 => a.rotate_left(x) ^ b,
        _ => a.rotate_right(x) ^ b,
    }
}

type Mix = [[u32; NUM_REGS]; NUM_LANES];

fn init_mix(seed_lo: u32, seed_hi: u32) -> Mix {
    let z = fnv1a(FNV_OFFSET, seed_lo);
    let w = fnv1a(z, seed_hi);
    let mut mix = [[0u32; NUM_REGS]; NUM_LANES];
    for l in 0..NUM_LANES {
        let jsr = fnv1a(w, l as u32);
        let jcong = fnv1a(jsr, l as u32);
        let mut rng = Kiss99 { z, w, jsr, jcong };
        for r in 0..NUM_REGS {
            mix[l][r] = rng.next();
        }
    }
    mix
}

fn hash_mix(light: &Light, height: u64, seed_lo: u32, seed_hi: u32) -> [u32; 8] {
    let v = light.variant;
    let mut mix = init_mix(seed_lo, seed_hi);
    let prog = ProgState::new(height / v.period);
    let num_items = (light.full_items / 2) as u32;
    let max_ops = v.cnt_cache.max(v.cnt_math);
    for r in 0..64u32 {
        let mut st = prog.clone();
        let item_index = mix[r as usize % NUM_LANES][0] % num_items;
        let item = light.item2048(item_index);
        for i in 0..max_ops {
            if i < v.cnt_cache {
                let src = st.next_src();
                let dst = st.next_dst();
                let sel = st.rng.next();
                for l in 0..NUM_LANES {
                    let off = mix[l][src] as usize % L1_WORDS;
                    mix[l][dst] = merge(mix[l][dst], light.l1[off], sel);
                }
            }
            if i < v.cnt_math {
                let src_rnd = st.rng.next() % (NUM_REGS * (NUM_REGS - 1)) as u32;
                let src1 = (src_rnd % NUM_REGS as u32) as usize;
                let mut src2 = (src_rnd / NUM_REGS as u32) as usize;
                if src2 >= src1 {
                    src2 += 1;
                }
                let sel1 = st.rng.next();
                let dst = st.next_dst();
                let sel2 = st.rng.next();
                let op = math_op(v.kind, sel1);
                for l in 0..NUM_LANES {
                    let data = do_math(op, mix[l][src1], mix[l][src2]);
                    mix[l][dst] = merge(mix[l][dst], data, sel2);
                }
            }
        }
        let mut dsts = [0usize; 4];
        let mut sels = [0u32; 4];
        for i in 0..4 {
            dsts[i] = if i == 0 { 0 } else { st.next_dst() };
            sels[i] = st.rng.next();
        }
        for l in 0..NUM_LANES {
            let off = ((l ^ r as usize) % NUM_LANES) * 4;
            for i in 0..4 {
                mix[l][dsts[i]] = merge(mix[l][dsts[i]], item[off + i], sels[i]);
            }
        }
    }
    let mut lane_hash = [0u32; NUM_LANES];
    for l in 0..NUM_LANES {
        lane_hash[l] = FNV_OFFSET;
        for i in 0..NUM_REGS {
            lane_hash[l] = fnv1a(lane_hash[l], mix[l][i]);
        }
    }
    let mut out = [FNV_OFFSET; 8];
    for l in 0..NUM_LANES {
        out[l % 8] = fnv1a(out[l % 8], lane_hash[l]);
    }
    out
}

pub fn header_words(h: &[u8; 32]) -> [u32; 8] {
    let mut w = [0u32; 8];
    for i in 0..8 {
        w[i] = u32::from_le_bytes(h[i * 4..i * 4 + 4].try_into().unwrap());
    }
    w
}

pub fn words_to_bytes(w: &[u32; 8]) -> [u8; 32] {
    let mut b = [0u8; 32];
    for i in 0..8 {
        b[i * 4..i * 4 + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    b
}

/// The first keccak: the 64-bit seed for the mix (as lo, hi words) plus what the final keccak needs.
pub fn seed_state(kind: Kind, header: &[u32; 8], nonce: u64) -> ([u32; 8], u32, u32) {
    let mut st = [0u32; 25];
    st[..8].copy_from_slice(header);
    st[8] = nonce as u32;
    st[9] = (nonce >> 32) as u32;
    st[10..25].copy_from_slice(pad(kind));
    keccak_f800(&mut st);
    let mut s8 = [0u32; 8];
    s8.copy_from_slice(&st[..8]);
    (s8, st[0], st[1])
}

pub fn final_hash(kind: Kind, header: &[u32; 8], seed8: &[u32; 8], seed_lo: u32, seed_hi: u32, mix: &[u32; 8]) -> [u32; 8] {
    let mut st = [0u32; 25];
    let _ = (header, seed_lo, seed_hi);
    st[..8].copy_from_slice(seed8);
    st[8..16].copy_from_slice(mix);
    st[16..25].copy_from_slice(&pad(kind)[..9]);
    keccak_f800(&mut st);
    let mut out = [0u32; 8];
    out.copy_from_slice(&st[..8]);
    out
}

/// Full ProgPoW hash on the CPU: (final hash, mix hash), both as bytes.
pub fn hash(light: &Light, height: u64, header: &[u8; 32], nonce: u64) -> ([u8; 32], [u8; 32]) {
    let kind = light.variant.kind;
    let hw = header_words(header);
    let (seed8, lo, hi) = seed_state(kind, &hw, nonce);
    let mix = hash_mix(light, height, lo, hi);
    let fin = final_hash(kind, &hw, &seed8, lo, hi, &mix);
    (words_to_bytes(&fin), words_to_bytes(&mix))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Block-1 vector from the EmberPow specification (nember.org/docs/emberpow).
    #[test]
    fn emberpow_vector() {
        let mut header = [0u8; 32];
        for i in 0..16 {
            // header hash ffeeddcc...00 00112233...ff: first half in reverse byte order
            header[i] = (15 - i as u8) * 0x11;
            header[16 + i] = (i as u8) * 0x11;
        }
        // header hash ffeeddcc...eeff: the header hash is the 32 bytes as displayed
        let want_header = "ffeeddccbbaa9988776655443322110000112233445566778899aabbccddeeff";
        assert_eq!(hex::encode(header), want_header);
        let light = Light::new(EMBERPOW, 0);
        assert_eq!(light.cache.len() as u64, 655357);
        assert_eq!(light.full_items, 20_971_507);
        let nonce = 0x123456789abcdef0u64;
        let (fin, mix) = hash(&light, 1, &header, nonce);
        assert_eq!(hex::encode(mix), "15115d5d59d7656dfaca6504671747287f928532c6d4bdbe6c6216c064c189cd");
        assert_eq!(hex::encode(fin), "945060879949c1f87e6b6f81468aea72bb9bdbb39e57634cf69be594d2f72d74");
    }

    #[test]
    fn emberpow_seed_chain() {
        assert_eq!(hex::encode(seed_start(Kind::Ember)), "365192176ad66433db1f0fb78263a0546db6647a964ba5c7b15d702c35fa7695");
        let s1 = seed_hash_for(&EMBERPOW, 1);
        assert_eq!(s1, <[u8; 32]>::from(Keccak256::digest(seed_start(Kind::Ember))));
        assert_eq!(epoch_of_seed(&EMBERPOW, &s1), Some(1));
        assert_eq!(epoch_of_seed(&EMBERPOW, &[0u8; 32]), None);
    }
}
