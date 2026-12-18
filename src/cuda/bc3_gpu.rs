//! BC3Hash (BitcoinIII) on NVIDIA cards through CUDA: the same kernel as kernels/bc3.cl, compiled
//! ahead of time (tools/bc3gpu/make_cuda.py) with its big-number arithmetic written for the card's
//! widening multiply and add-with-carry instructions. Same interface as `gpu::bc3_cl::Bc3Gpu`.

use super::{Arg, Buffer, Context, Function};
use crate::gpu::bc3_cl::{ec_table_cached, pow256_table_cached, words, MAX_RESULTS, POW128, POW64};

const PTX_W16: &str = include_str!("../../kernels/bc3_w16.ptx");
const PTX_W12: &str = include_str!("../../kernels/bc3_w12.ptx");
const PTX_W20S: &str = include_str!("../../kernels/bc3_w20s.ptx");

fn env_u32(name: &str, lo: u32, hi: u32) -> Option<u32> {
    std::env::var(name).ok().and_then(|v| v.parse::<u32>().ok()).filter(|v| (lo..=hi).contains(v))
}

/// Threads per block (MH_BC3_BLOCK overrides, for tuning).
fn block() -> u32 {
    static B: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *B.get_or_init(|| env_u32("MH_BC3_BLOCK", 32, 1024).unwrap_or(256))
}

/// The signed-digit curve table on the card, built two curves at a time on the processor (each about
/// 430 MB for 20 bits) and uploaded as each is done, so the host never holds all of it; the first word
/// is the window, as with the other tables.
fn signed_table(ctx: &Context, window: u32) -> Result<Buffer, String> {
    let per_curve = crate::gpu::bc3_tables::digits(window) * (1usize << (window - 1)) * 8;
    let buf = ctx.alloc(8 * (1 + 4 * per_curve))?;
    ctx.upload(&buf, &[window as u64])?;
    for pair in [[0usize, 1], [2, 3]] {
        let hs: Vec<_> = pair.iter().map(|&c| std::thread::spawn(move || crate::gpu::bc3_tables::ec_table_signed_curve(c, window))).collect();
        for (h, &curve) in hs.into_iter().zip(pair.iter()) {
            let t = h.join().map_err(|_| "building the curve table failed".to_string())?;
            // a view of the buffer at the curve's offset; forgotten so it does not free the memory
            let view = Buffer { ptr: buf.ptr + 8 * (1 + curve * per_curve) as u64, len: 8 * per_curve };
            let r = ctx.upload(&view, &t[..]);
            std::mem::forget(view);
            r?;
        }
    }
    Ok(buf)
}

pub struct Bc3Cuda {
    ctx: Context,
    search: Function,
    hash_test: Function,
    header: Buffer,
    target: Buffer,
    results: Buffer,
    /// pow64, pow128, pow256, curve points; the last two start one word in (see `with_window`)
    tables: [Buffer; 4],
    pub ec_window: u32,
    pub fp_window: u32,
}

impl Bc3Cuda {
    /// Open CUDA card `index` (the driver's numbering). `memory` is the card's memory in bytes.
    pub fn open(index: usize, memory: u64) -> Result<Bc3Cuda, String> {
        let ctx = Context::new(index)?;
        // Table sizes, in bits of the number looked up per row: 16 (300 MB of tables) on cards with
        // 3 GB or more, otherwise 12 (25 MB). Measured on an RTX 5060 Ti: 16 gives 598 kH/s, 12 gives
        // 533 kH/s. MH_BC3_WINDOW=12 or 16 overrides.
        let roomy = memory >= (3u64 << 30);
        // Cards with 6 GB or more: 20-bit curve tables of signed digits (1.7 GB), 13 points per curve
        // multiplication instead of 16. MH_BC3_WINDOW=12, 16 or 20 overrides.
        let big = memory >= (6u64 << 30);
        let mut ec_window = env_u32("MH_BC3_WINDOW", 12, 20).filter(|w| *w == 12 || *w == 16 || *w == 20)
            .unwrap_or(if big { 20 } else if roomy { 16 } else { 12 });
        let signed = ec_window == 20;
        let mut fp_window = ec_window.min(16);
        // MH_BC3_PTX: another build of the kernels (development). One built with -DWINDOW_FROM_TABLE
        // takes any sizes: MH_BC3_WINDOW (curve points) and MH_BC3_FPWINDOW (fixed-base powers), 8..=16.
        let alt = std::env::var("MH_BC3_PTX").ok().and_then(|p| std::fs::read_to_string(p).ok());
        if alt.is_some() {
            if !signed {
                ec_window = env_u32("MH_BC3_WINDOW", 8, 16).unwrap_or(ec_window);
                fp_window = env_u32("MH_BC3_FPWINDOW", 8, 16).unwrap_or(ec_window);
            }
        }
        let ptx = alt.as_deref().unwrap_or(match ec_window { 20 => PTX_W20S, 16 => PTX_W16, _ => PTX_W12 });
        // Registers per thread are capped so two blocks of 256 threads fit on each part of the card
        // at once: with more threads resident, one can compute while another waits for a table read.
        // Measured on an RTX 5060 Ti: 549 kH/s uncapped (152 registers), 615 kH/s capped at 112.
        // MH_BC3_MAXREG overrides; 0 leaves the choice to the driver.
        let module = match env_u32("MH_BC3_MAXREG", 0, 255).unwrap_or(112) {
            0 => ctx.module(ptx)?,
            r => ctx.module_max_registers(ptx, r.max(16))?,
        };
        let search = ctx.function(&module, "search")?;
        let hash_test = ctx.function(&module, "hash_test")?;
        // the module must outlive the functions; it lives as long as the context
        std::mem::forget(module);
        let mk = |w: &[u64]| -> Result<Buffer, String> {
            let b = ctx.alloc(8 * w.len())?;
            ctx.upload(&b, w)?;
            Ok(b)
        };
        // the kernel reads each table's window from the word before its first entry
        let with_window = |window: u32, t: &[u64]| -> Result<Buffer, String> {
            let mut v = Vec::with_capacity(t.len() + 1);
            v.push(window as u64);
            v.extend_from_slice(t);
            mk(&v)
        };
        let tables = [
            mk(&words(POW64))?,
            mk(&words(POW128))?,
            with_window(fp_window, &pow256_table_cached(fp_window))?,
            if signed { signed_table(&ctx, ec_window)? } else { with_window(ec_window, &ec_table_cached(ec_window))? },
        ];
        let (header, target, results) = (ctx.alloc(80)?, ctx.alloc(32)?, ctx.alloc(4 * (1 + MAX_RESULTS))?);
        Ok(Bc3Cuda { ctx, search, hash_test, header, target, results, tables, ec_window, fp_window })
    }

    /// Registers the driver gave each thread of the search kernel.
    pub fn registers(&self) -> u32 {
        self.ctx.registers(self.search)
    }

    fn table_args(&self) -> [Arg; 4] {
        let t = &self.tables;
        [Arg::Ptr(t[0].ptr), Arg::Ptr(t[1].ptr), Arg::Ptr(t[2].ptr + 8), Arg::Ptr(t[3].ptr + 8)]
    }

    /// The 80-byte header; its last four bytes (the nonce) are filled in on the card.
    pub fn set_header(&mut self, header: &[u8; 80]) -> Result<(), String> {
        self.ctx.upload(&self.header, &header[..76])
    }

    /// Hash nonces from `start` (`count` of them, rounded up to whole blocks of threads); returns
    /// the nonces whose hash is at or below `target`.
    pub fn search(&mut self, start: u32, target: &[u64; 4], count: usize) -> Result<Vec<u32>, String> {
        self.ctx.upload(&self.results, &[0u32])?;
        self.ctx.upload(&self.target, target)?;
        let blocks = (count.max(1) as u64).div_ceil(block() as u64).min(1 << 24) as u32;
        let [t0, t1, t2, t3] = self.table_args();
        self.ctx.launch(self.search, (blocks, 1), block(), &mut [
            Arg::Ptr(self.header.ptr), Arg::U32(start), Arg::Ptr(self.target.ptr), Arg::Ptr(self.results.ptr), Arg::U32(MAX_RESULTS as u32),
            t0, t1, t2, t3,
        ])?;
        let mut out = [0u32; 1 + MAX_RESULTS];
        self.ctx.download(&self.results, &mut out)?;
        let n = (out[0] as usize).min(MAX_RESULTS);
        Ok(out[1..1 + n].to_vec())
    }

    /// BC3Hash of each 80-byte header, computed on the card.
    pub fn hash_headers(&mut self, headers: &[[u8; 80]]) -> Result<Vec<[u8; 32]>, String> {
        let n = headers.len();
        // whole blocks of 32 threads: pad with zero headers
        let padded = n.div_ceil(32) * 32;
        let mut flat: Vec<u8> = headers.iter().flat_map(|h| h.iter().copied()).collect();
        flat.resize(80 * padded, 0);
        let (inb, outb) = (self.ctx.alloc(flat.len())?, self.ctx.alloc(32 * padded)?);
        self.ctx.upload(&inb, &flat)?;
        let [t0, t1, t2, t3] = self.table_args();
        self.ctx.launch(self.hash_test, ((padded / 32) as u32, 1), 32, &mut [Arg::Ptr(inb.ptr), Arg::Ptr(outb.ptr), t0, t1, t2, t3])?;
        let mut out = vec![0u8; 32 * padded];
        self.ctx.download(&outb, &mut out)?;
        Ok(out.chunks_exact(32).take(n).map(|c| c.try_into().unwrap()).collect())
    }
}
