//! Development aid: time small experimental kernels on the card without rebuilding the miner.
//! MH_PTX_BENCH=file.ptx MH_PTX_KERNELS=a,b,c: each kernel is `void k(uint *out, uint iters)`; every
//! thread runs `iters` rounds and threads 0..15 write eight words to `out`.

use super::{Arg, Context};
use std::time::Instant;

pub fn run(path: &str) -> Result<(), String> {
    let ptx = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let names = std::env::var("MH_PTX_KERNELS").unwrap_or_default();
    let iters: u32 = std::env::var("MH_PTX_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(16384);
    let blocks: u32 = std::env::var("MH_PTX_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    let ctx = Context::new(0)?;
    let module = match std::env::var("MH_PTX_MAXREG").ok().and_then(|v| v.parse::<u32>().ok()) {
        Some(r) => ctx.module_max_registers(&ptx, r)?,
        None => ctx.module(&ptx)?,
    };
    let block: u32 = std::env::var("MH_PTX_BLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
    let out = ctx.alloc(4 * 8 * 16)?;
    for name in names.split(',').filter(|n| !n.is_empty()) {
        let f = match ctx.function(&module, name) {
            Ok(f) => f,
            Err(e) => { println!(" {name}: {e}"); continue; }
        };
        ctx.zero(&out)?;
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t = Instant::now();
            ctx.launch(f, (blocks, 1), block, &mut [Arg::Ptr(out.ptr), Arg::U32(iters)])?;
            best = best.min(t.elapsed().as_secs_f64());
        }
        let mut w = [0u32; 16];
        ctx.download(&out, &mut w)?;
        let rate = blocks as f64 * block as f64 * iters as f64 / best;
        println!(" {name}: {:.2} G rounds/s ({:.1} ms, {} registers)  {:08x} {:08x} {:08x} {:08x}", rate / 1e9, best * 1e3, ctx.registers(f), w[0], w[1], w[8], w[9]);
    }
    Ok(())
}
