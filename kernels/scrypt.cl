/* Scrypt (N=1024, r=1, p=1) search kernel, as Litecoin, Dogecoin and Blazecoin use it: the proof of
   work of an 80-byte block header is scrypt(header, header). Each work item hashes one header whose
   last word is its nonce. A hash passes when its top 64 bits (bytes 24..31, little-endian, as
   Miningcore compares them) are <= target.

   The 1024 x 128-byte scratchpad of every work item lives in global memory, each 128-byte block
   in one piece (the reads land on random blocks, so a whole block per read is what keeps memory
   traffic efficient). Only every LOOKUP_GAP-th block is stored; the ones in between are
   recomputed when read. */

#define MAX_RESULTS 31
#define SCRYPT_N 1024
#ifndef LOOKUP_GAP
#define LOOKUP_GAP 4
#endif

__constant uint K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROTR(x, n) rotate((uint)(x), (uint)(32 - (n)))

inline void sha256_init(uint *st) {
    st[0] = 0x6a09e667; st[1] = 0xbb67ae85; st[2] = 0x3c6ef372; st[3] = 0xa54ff53a;
    st[4] = 0x510e527f; st[5] = 0x9b05688c; st[6] = 0x1f83d9ab; st[7] = 0x5be0cd19;
}

/* one 64-byte block given as 16 big-endian words */
inline void sha256_block(uint *st, const uint *in) {
    uint w[64];
    for (int i = 0; i < 16; i++) w[i] = in[i];
    for (int i = 16; i < 64; i++) {
        uint s0 = ROTR(w[i - 15], 7) ^ ROTR(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint s1 = ROTR(w[i - 2], 17) ^ ROTR(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint t1 = h + (ROTR(e, 6) ^ ROTR(e, 11) ^ ROTR(e, 25)) + bitselect(g, f, e) + K256[i] + w[i];
        uint t2 = (ROTR(a, 2) ^ ROTR(a, 13) ^ ROTR(a, 22)) + bitselect(b, a, c ^ b);
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

/* Hash `len` more bytes (as big-endian words, len a multiple of 4, `pre` bytes already hashed in
   whole blocks) and finish: msg holds the words, padded here. */
inline void sha256_finish(uint *st, const uint *msg, uint nwords, uint total_bytes) {
    uint blk[16];
    uint i = 0;
    while (nwords - i >= 16) {
        for (int k = 0; k < 16; k++) blk[k] = msg[i + k];
        sha256_block(st, blk);
        i += 16;
    }
    uint rem = nwords - i;
    for (int k = 0; k < 16; k++) blk[k] = 0;
    for (uint k = 0; k < rem; k++) blk[k] = msg[i + k];
    blk[rem] = 0x80000000u;
    if (rem >= 14) {
        sha256_block(st, blk);
        for (int k = 0; k < 16; k++) blk[k] = 0;
    }
    blk[15] = total_bytes * 8;
    sha256_block(st, blk);
}

/* HMAC-SHA256 states after the key block: inner and outer. key = SHA256(header) (header > 64 bytes) */
inline void hmac_states(const uint *hdr_be, uint *istate, uint *ostate) {
    uint key[8];
    sha256_init(key);
    sha256_finish(key, hdr_be, 20, 80);
    uint pad[16];
    for (int k = 0; k < 16; k++) pad[k] = (k < 8 ? key[k] : 0) ^ 0x36363636u;
    sha256_init(istate);
    sha256_block(istate, pad);
    for (int k = 0; k < 16; k++) pad[k] = (k < 8 ? key[k] : 0) ^ 0x5c5c5c5cu;
    sha256_init(ostate);
    sha256_block(ostate, pad);
}

inline void hmac_out(const uint *ostate, const uint *inner, uint *out) {
    for (int k = 0; k < 8; k++) out[k] = ostate[k];
    sha256_finish(out, inner, 8, 64 + 32);
}

#define SWAP32(x) as_uint(as_uchar4(x).wzyx)

inline void salsa8(uint *B) {
    uint x0 = B[0], x1 = B[1], x2 = B[2], x3 = B[3], x4 = B[4], x5 = B[5], x6 = B[6], x7 = B[7];
    uint x8 = B[8], x9 = B[9], x10 = B[10], x11 = B[11], x12 = B[12], x13 = B[13], x14 = B[14], x15 = B[15];
    for (int i = 0; i < 4; i++) {
        x4 ^= rotate(x0 + x12, 7u);  x8 ^= rotate(x4 + x0, 9u);  x12 ^= rotate(x8 + x4, 13u);  x0 ^= rotate(x12 + x8, 18u);
        x9 ^= rotate(x5 + x1, 7u);  x13 ^= rotate(x9 + x5, 9u);  x1 ^= rotate(x13 + x9, 13u);  x5 ^= rotate(x1 + x13, 18u);
        x14 ^= rotate(x10 + x6, 7u); x2 ^= rotate(x14 + x10, 9u); x6 ^= rotate(x2 + x14, 13u); x10 ^= rotate(x6 + x2, 18u);
        x3 ^= rotate(x15 + x11, 7u); x7 ^= rotate(x3 + x15, 9u); x11 ^= rotate(x7 + x3, 13u); x15 ^= rotate(x11 + x7, 18u);
        x1 ^= rotate(x0 + x3, 7u);  x2 ^= rotate(x1 + x0, 9u);  x3 ^= rotate(x2 + x1, 13u);  x0 ^= rotate(x3 + x2, 18u);
        x6 ^= rotate(x5 + x4, 7u);  x7 ^= rotate(x6 + x5, 9u);  x4 ^= rotate(x7 + x6, 13u);  x5 ^= rotate(x4 + x7, 18u);
        x11 ^= rotate(x10 + x9, 7u); x8 ^= rotate(x11 + x10, 9u); x9 ^= rotate(x8 + x11, 13u); x10 ^= rotate(x9 + x8, 18u);
        x12 ^= rotate(x15 + x14, 7u); x13 ^= rotate(x12 + x15, 9u); x14 ^= rotate(x13 + x12, 13u); x15 ^= rotate(x14 + x13, 18u);
    }
    B[0] += x0; B[1] += x1; B[2] += x2; B[3] += x3; B[4] += x4; B[5] += x5; B[6] += x6; B[7] += x7;
    B[8] += x8; B[9] += x9; B[10] += x10; B[11] += x11; B[12] += x12; B[13] += x13; B[14] += x14; B[15] += x15;
}

/* BlockMix for r = 1 on X[0..32] (two 64-byte halves) */
inline void blockmix(uint *X) {
    for (int k = 0; k < 16; k++) X[k] ^= X[16 + k];
    salsa8(X);
    for (int k = 0; k < 16; k++) X[16 + k] ^= X[k];
    salsa8(X + 16);
}

#define SLOTS (SCRYPT_N / LOOKUP_GAP)

inline void store_v(__global uint4 *V, uint slot, uint T, uint gid, const uint *X) {
    __global uint4 *p = V + ((size_t)gid * SLOTS + slot) * 8;
    for (int k = 0; k < 8; k++) p[k] = (uint4)(X[4 * k], X[4 * k + 1], X[4 * k + 2], X[4 * k + 3]);
}

inline void load_v(__global const uint4 *V, uint slot, uint T, uint gid, uint *Y) {
    __global const uint4 *p = V + ((size_t)gid * SLOTS + slot) * 8;
    for (int k = 0; k < 8; k++) {
        uint4 v = p[k];
        Y[4 * k] = v.x; Y[4 * k + 1] = v.y; Y[4 * k + 2] = v.z; Y[4 * k + 3] = v.w;
    }
}

__kernel void scrypt_search(__constant uint *header, uint start, ulong target, __global uint *results, __global uint4 *V
#ifdef DEBUG_OUT
    , __global uint *debug
#endif
) {
    uint gid = get_global_id(0);
    uint T = get_global_size(0);
    uint nonce = start + gid;

    /* the header as big-endian words for SHA-256 (it arrives as little-endian words) */
    uint hdr[20];
    for (int i = 0; i < 19; i++) hdr[i] = SWAP32(header[i]);
    hdr[19] = SWAP32(nonce);

    uint istate[8], ostate[8];
    hmac_states(hdr, istate, ostate);

    /* PBKDF2(header, header, 1, 128): four HMAC blocks of header || INT(i) */
    uint X[32];
    {
        uint msg[21];
        for (int i = 0; i < 20; i++) msg[i] = hdr[i];
        for (uint blk = 1; blk <= 4; blk++) {
            msg[20] = blk;
            uint inner[8];
            for (int k = 0; k < 8; k++) inner[k] = istate[k];
            sha256_finish(inner, msg, 21, 64 + 84);
            uint out[8];
            hmac_out(ostate, inner, out);
            /* scrypt reads the PBKDF2 bytes as little-endian words */
            for (int k = 0; k < 8; k++) X[(blk - 1) * 8 + k] = SWAP32(out[k]);
        }
    }

    /* ROMix */
    for (uint i = 0; i < SCRYPT_N; i++) {
        if (i % LOOKUP_GAP == 0) store_v(V, i / LOOKUP_GAP, T, gid, X);
        blockmix(X);
    }
    for (uint i = 0; i < SCRYPT_N; i++) {
        uint j = X[16] & (SCRYPT_N - 1);
        uint Y[32];
        load_v(V, j / LOOKUP_GAP, T, gid, Y);
        for (uint r = 0; r < j % LOOKUP_GAP; r++) blockmix(Y);
        for (int k = 0; k < 32; k++) X[k] ^= Y[k];
        blockmix(X);
    }

    /* PBKDF2(header, X, 1, 32): one HMAC block of X || INT(1) */
    uint msg2[33];
    for (int k = 0; k < 32; k++) msg2[k] = SWAP32(X[k]);
    msg2[32] = 1;
    uint inner[8];
    for (int k = 0; k < 8; k++) inner[k] = istate[k];
    sha256_finish(inner, msg2, 33, 64 + 132);
    uint h[8];
    hmac_out(ostate, inner, h);

    /* the hash bytes in order; words 6 and 7 read little-endian are its top 64 bits */
    uint d[8];
    for (int k = 0; k < 8; k++) d[k] = SWAP32(h[k]);
#ifdef DEBUG_OUT
    for (int k = 0; k < 8; k++) debug[gid * 8 + k] = d[k];
#endif
    ulong v = ((ulong)d[7] << 32) | d[6];
    if (v <= target) {
        uint k = atomic_inc(&results[0]);
        if (k < MAX_RESULTS) results[1 + k] = nonce;
    }
}
