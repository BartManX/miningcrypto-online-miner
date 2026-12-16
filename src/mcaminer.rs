//! Mercatura (MCA) on graphics cards and the CPU: MercaHash V2 over Bitcoin-style stratum. The
//! hash input is the plain 80-byte header and the result is compared with the share target as a
//! little-endian number, like Bitcoin. Every hash needs its own 16 MiB scratchpad, so a card runs
//! as many hashes at once as its memory holds; every GPU result is final-hashed on the CPU.

use crate::dgbminer::{hash_difficulty, parse_notify, short_diff, Client, Msg, Work};
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::gpu::cl::GpuInfo;
use crate::gpu::mca_cl::McaGpu;
use crate::mca;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub(crate) struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    diff: AtomicU64,
    pub stop: Arc<AtomicBool>,
    /// one counter per CPU thread, then one per graphics card
    hashes: Vec<AtomicU64>,
    rates: Vec<Mutex<f64>>,
}

impl Shared {
    fn new(threads: usize, gpus: usize) -> Arc<Shared> {
        Arc::new(Shared {
            work: RwLock::new(None),
            work_gen: AtomicU64::new(0),
            diff: AtomicU64::new(1f64.to_bits()),
            stop: Arc::new(AtomicBool::new(false)),
            hashes: (0..threads + gpus).map(|_| AtomicU64::new(0)).collect(),
            rates: (0..gpus).map(|_| Mutex::new(0.0)).collect(),
        })
    }
    fn total(&self) -> u64 {
        self.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum()
    }
}

pub struct McaMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for McaMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.work.write().unwrap() = None;
    }
}

/// The reference hashes of real mainnet block headers: a build that gets these wrong would only
/// send rejected shares.
pub fn ready() -> bool {
    let h: [u8; 80] = hex::decode("00000020e3f352b9cc1290fad60578ac8a6a01b68af8ef758aed3222d401795d152208e10bf051d9868f2dec5304df377d4a1d8944a8cb9754c231511f3cf538c3e98a8504570e6bffff001ff5ec0000")
        .unwrap().try_into().unwrap();
    let mut d = mca::hash(&h);
    d.reverse();
    hex::encode(d) == "000041df0ba857e941fda361fd85e74eac4c9a618472e95225f43a5d8faa5442"
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let gpus: Vec<GpuInfo> = crate::gpu::list_gpus().into_iter().filter(|g| cfg.gpus.is_empty() || cfg.gpus.contains(&g.index)).collect();
    // with a graphics card the CPU threads are optional; without one the CPU does the mining
    let threads = if gpus.is_empty() { cfg.threads.max(1) } else { cfg.threads };
    let shared = Shared::new(threads, gpus.len());
    let client = Client::new();
    let mut handles = Vec::new();
    if !ready() {
        log("MercaHash self-test failed on this computer: not mining Mercatura. Please report this to Miners Haven.");
        stats.set_status("MercaHash self-test failed");
        return Box::new(McaMiner { shared, client, handles });
    }
    for g in &gpus {
        log(&format!("GPU{} {}", g.index, g.name));
    }
    if threads > 0 {
        log(&format!("CPU: {threads} thread{} (16 MB of memory each)", if threads == 1 { "" } else { "s" }));
    }
    let (tx, rx) = mpsc::channel::<Msg>();
    {
        let (c, r) = (client.clone(), route.clone());
        std::thread::spawn(move || c.run(r, tx));
    }
    for t in 0..threads {
        let (sh, c) = (shared.clone(), client.clone());
        handles.push(std::thread::spawn(move || worker(t, sh, Some(c))));
    }
    for (i, g) in gpus.iter().cloned().enumerate() {
        let (sh, c, lg) = (shared.clone(), client.clone(), log.clone());
        if let Ok(h) = std::thread::Builder::new().stack_size(64 << 20).spawn(move || gpu_worker(i, threads, g, sh, c, lg)) {
            handles.push(h);
        }
    }
    if !gpus.is_empty() {
        let (sh, st, lg, gs) = (shared.clone(), stats.clone(), log.clone(), gpus.clone());
        handles.push(std::thread::spawn(move || {
            let sensors = crate::gpu::sensors::Sensors::new();
            let mut hot = Instant::now() - Duration::from_secs(600);
            while !sh.stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_secs(2));
                let mut lines = Vec::new();
                let mut hottest = 0u32;
                for (i, g) in gs.iter().enumerate() {
                    let rd = sensors.read(g.nvidia, g.pci_bus, g.nvidia_index);
                    hottest = hottest.max(rd.temp_c.unwrap_or(0));
                    lines.push(format!("GPU{} {}   {:>11}   {}", g.index, g.name, crate::engine::hr(*sh.rates[i].lock().unwrap()), rd.text()));
                    if rd.temp_c.unwrap_or(0) >= 85 && hot.elapsed() > Duration::from_secs(300) {
                        hot = Instant::now();
                        lg(&format!("GPU{} is running hot ({}C) - check its fans and airflow", g.index, rd.temp_c.unwrap()));
                    }
                }
                st.gpu_temp.store(hottest as u64, Ordering::Relaxed);
                *st.devices.lock().unwrap() = lines;
            }
        }));
    }
    {
        let sh = shared.clone();
        handles.push(spawn_meter(stats.clone(), shared.stop.clone(), Arc::new(move || sh.total())));
    }
    {
        let (sh, st, lg) = (shared.clone(), stats.clone(), log.clone());
        handles.push(std::thread::spawn(move || {
            while !sh.stop.load(Ordering::SeqCst) {
                match rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(Msg::Diff(d)) => {
                        sh.diff.store(d.to_bits(), Ordering::SeqCst);
                        *st.diff_text.lock().unwrap() = short_diff(d);
                        st.difficulty.store(d.max(0.0) as u64, Ordering::Relaxed);
                    }
                    Ok(Msg::Job(mut w, clean)) => {
                        w.difficulty = f64::from_bits(sh.diff.load(Ordering::SeqCst));
                        if clean {
                            lg(&format!("new job  diff {}", short_diff(w.difficulty)));
                        }
                        st.set_status("mining");
                        *sh.work.write().unwrap() = Some(Arc::new(w));
                        sh.work_gen.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(Msg::Seed(..)) => {}
                    Ok(Msg::Ev(e)) => st.pool_event(e, &lg),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }));
    }
    Box::new(McaMiner { shared, client, handles })
}

/// Open a card and compare its hashes with the CPU.
fn open_gpu(info: &GpuInfo) -> Result<McaGpu, String> {
    let mut g = McaGpu::open(info, 0)?;
    g.self_check(g.lanes)?;
    Ok(g)
}

fn en2_for(work: &Work, top: u64, counter: u64) -> Vec<u8> {
    let n = work.en2_size.clamp(1, 8);
    let bits = 8 * n as u64 - 8;
    let mask = if bits == 0 { 0 } else { (1u64 << bits) - 1 };
    let val = ((top & 0xff) << bits).wrapping_add(counter & mask);
    val.to_be_bytes()[8 - n..].to_vec()
}

fn gpu_worker(gi: usize, threads: usize, info: GpuInfo, sh: Arc<Shared>, client: Client, log: Log) {
    let name = format!("GPU{}", info.index);
    let t = Instant::now();
    let mut gpu = match open_gpu(&info) {
        Ok(g) => g,
        Err(e) => { log(&format!("{name}: could not start: {e}")); return; }
    };
    log(&format!("{name}: MercaHash kernel ready, {} hashes at a time ({:.1} GB), checked against the CPU in {:.1}s",
        gpu.lanes, gpu.lanes as f64 * 16.0 / 1024.0, t.elapsed().as_secs_f64()));
    // extranonce2: cards count down from 0xff in the top byte (CPU threads count up from 0)
    let mut en2_counter: u64 = 0;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let en2 = en2_for(&work, 0xff - gi as u64, en2_counter);
        en2_counter += 1;
        let mut header = work.header(&en2);
        let mut nonce: u64 = 0;
        while nonce < (1u64 << 32) && sh.work_gen.load(Ordering::Relaxed) == seen && !sh.stop.load(Ordering::Relaxed) {
            let count = gpu.lanes.min(((1u64 << 32) - nonce) as usize);
            let t0 = Instant::now();
            let abort = || sh.work_gen.load(Ordering::Relaxed) != seen || sh.stop.load(Ordering::Relaxed);
            let hashes = match gpu.hash_batch(&header, nonce as u32, count, &abort) {
                Ok(Some(h)) => h,
                Ok(None) => break, // new job: this batch belongs to the old one
                Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(5)); break; }
            };
            let dt = t0.elapsed().as_secs_f64();
            sh.hashes[threads + gi].fetch_add(count as u64, Ordering::Relaxed);
            *sh.rates[gi].lock().unwrap() = count as f64 / dt.max(1e-6);
            let diff = f64::from_bits(sh.diff.load(Ordering::Relaxed));
            for (i, h) in hashes.iter().enumerate() {
                if hash_difficulty(h) >= diff {
                    let nc = (nonce as u32).wrapping_add(i as u32);
                    // the card's scratchpad work is taken on trust until here: redo the whole hash on the CPU
                    header[76..].copy_from_slice(&nc.to_le_bytes());
                    if mca::hash(&header) == *h {
                        client.submit(&work, &en2, nc);
                    } else {
                        log(&format!("{name}: a GPU result failed the CPU check (unstable overclock?)"));
                    }
                }
            }
            nonce += count as u64;
        }
    }
}

fn worker(tid: usize, sh: Arc<Shared>, client: Option<Client>) {
    let mut hasher = mca::Hasher::new();
    let mut en2_counter: u64 = 0;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        // extranonce2: thread number in the top byte, then a counter, so threads never repeat work
        let en2 = en2_for(&work, tid as u64, en2_counter);
        en2_counter += 1;
        let mut header = work.header(&en2);
        let mut nonce: u32 = 0;
        loop {
            // a hash takes around 10 ms, so the job is looked at after every one
            let diff = f64::from_bits(sh.diff.load(Ordering::Relaxed));
            header[76..].copy_from_slice(&nonce.to_le_bytes());
            let out = hasher.hash(&header);
            if hash_difficulty(&out) >= diff {
                if let Some(c) = &client {
                    c.submit(&work, &en2, nonce);
                }
            }
            sh.hashes[tid].fetch_add(1, Ordering::Relaxed);
            nonce = nonce.wrapping_add(1);
            if nonce == 0 || sh.work_gen.load(Ordering::Relaxed) != seen || sh.stop.load(Ordering::Relaxed) {
                break;
            }
        }
    }
}

/// Hash for `secs` seconds on a dummy job and return hashes per second.
pub fn bench(threads: usize, secs: u64, _log: Log) -> f64 {
    if !ready() {
        return 0.0;
    }
    let sh = Shared::new(threads, 0);
    let w = parse_notify(&serde_json::json!(["bench", "00".repeat(32), "01", "02", [], "20000000", "1d049b39", "00000000", true])).unwrap();
    *sh.work.write().unwrap() = Some(Arc::new(w));
    sh.diff.store(1e30f64.to_bits(), Ordering::SeqCst);
    let handles: Vec<_> = (0..threads).map(|t| {
        let s = sh.clone();
        std::thread::spawn(move || worker(t, s, None))
    }).collect();
    std::thread::sleep(Duration::from_secs(1));
    let a = sh.total();
    let t0 = Instant::now();
    std::thread::sleep(Duration::from_secs(secs));
    let rate = (sh.total() - a) as f64 / t0.elapsed().as_secs_f64();
    sh.stop.store(true, Ordering::SeqCst);
    for h in handles {
        let _ = h.join();
    }
    rate
}

/// GPU benchmark: total hashrate of the selected graphics cards over `secs` seconds.
pub fn bench_gpu(gpus: &[usize], secs: u64, log: Log) -> f64 {
    let infos: Vec<_> = crate::gpu::list_gpus().into_iter().filter(|g| gpus.is_empty() || gpus.contains(&g.index)).collect();
    let mut total = 0.0;
    for info in infos {
        let t = Instant::now();
        let mut g = match open_gpu(&info) {
            Ok(g) => g,
            Err(e) => { log(&format!("GPU{}: {e}", info.index)); continue; }
        };
        log(&format!("GPU{} {}: {} hashes at a time ({:.1} GB), checked against the CPU in {:.1}s", info.index, info.name, g.lanes, g.lanes as f64 * 16.0 / 1024.0, t.elapsed().as_secs_f64()));
        let hdr = [9u8; 80];
        let t0 = Instant::now();
        let mut done = 0u64;
        let mut n = 0u32;
        while t0.elapsed().as_secs() < secs.max(1) {
            match g.hash_batch(&hdr, n, g.lanes, &|| false) {
                Ok(_) => {}
                Err(e) => { log(&format!("GPU{}: {e}", info.index)); break; }
            }
            n = n.wrapping_add(g.lanes as u32);
            done += g.lanes as u64;
        }
        let r = done as f64 / t0.elapsed().as_secs_f64();
        log(&format!("GPU{} {}: {}", info.index, info.name, crate::engine::hr(r)));
        total += r;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_test_passes() {
        assert!(ready());
    }

    /// Mainnet block 1: the header's hash meets the block's own target (0x1f00ffff, difficulty 1/65536).
    #[test]
    fn real_block_meets_its_target() {
        let h: [u8; 80] = hex::decode("00000020e3f352b9cc1290fad60578ac8a6a01b68af8ef758aed3222d401795d152208e10bf051d9868f2dec5304df377d4a1d8944a8cb9754c231511f3cf538c3e98a8504570e6bffff001ff5ec0000")
            .unwrap().try_into().unwrap();
        let out = mca::hash(&h);
        assert!(crate::northminer::hash_meets_bits(&out, 0x1f00ffff));
        assert!(hash_difficulty(&out) >= 1.0 / 65536.0);
    }

    #[test]
    fn bench_counts_hashes() {
        let quiet: Log = Arc::new(|_: &str| {});
        assert!(bench(1, 1, quiet) > 5.0);
    }
}
