//! BitfucRandomX (BITFUC, FUC): Bitcoin-style stratum, RandomX over the 80-byte block header
//! with BITFUC's fixed key SHA256("BITFUC RandomX key v1"), in RandomX light mode (256 MB cache).
//! The node checks shares the same way (bitfuc docs/pow.md and BartManX/bitfuc-miner).

use crate::btcstratum::{hash_difficulty, parse_notify, short_diff, Client, Msg, Work};
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::rx;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// SHA256("BITFUC RandomX key v1").
pub const KEY: [u8; 32] = [
    0x6f, 0xbd, 0x63, 0xb9, 0xec, 0x83, 0x1b, 0x11, 0x39, 0xa2, 0x35, 0x9e, 0x83, 0x39, 0x10, 0x01,
    0x27, 0x13, 0xd0, 0x06, 0x83, 0x09, 0x86, 0xf8, 0xab, 0xdd, 0x0d, 0xfc, 0xd1, 0x04, 0xb2, 0x91,
];

const BATCH: u64 = 64;

pub(crate) struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    diff: AtomicU64,
    seed: Option<Arc<rx::Seed>>,
    hashes: Vec<AtomicU64>,
    pub stop: Arc<AtomicBool>,
}

impl Shared {
    fn total(&self) -> u64 {
        self.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum()
    }
}

pub struct FucMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for FucMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.work.write().unwrap() = None;
    }
}

fn make_seed(log: &Log) -> Option<Arc<rx::Seed>> {
    let flags = rx::cpu_flags();
    let t0 = Instant::now();
    log("preparing RandomX for BITFUC (256 MB cache)...");
    let cache = Arc::new(rx::Cache::new(flags, &KEY)?);
    log(&format!("RandomX cache ready in {:.1}s", t0.elapsed().as_secs_f64()));
    Some(Arc::new(rx::Seed { seed: KEY.to_vec(), cache, dataset: None }))
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let threads = cfg.threads.max(1);
    let client = Client::new(true);
    let mut handles = Vec::new();
    let seed = make_seed(&log);
    let failed = seed.is_none();
    if failed {
        log("could not allocate the RandomX cache (256 MB of RAM needed)");
        stats.set_status("RandomX cache failed");
    }
    let shared = Arc::new(Shared {
        work: RwLock::new(None),
        work_gen: AtomicU64::new(0),
        diff: AtomicU64::new(1f64.to_bits()),
        seed,
        hashes: (0..threads).map(|_| AtomicU64::new(0)).collect(),
        stop: Arc::new(AtomicBool::new(failed)),
    });
    if failed {
        return Box::new(FucMiner { shared, client, handles });
    }
    let (tx, rx) = mpsc::channel::<Msg>();
    {
        let (c, r) = (client.clone(), route.clone());
        std::thread::spawn(move || c.run(r, tx));
    }
    for t in 0..threads {
        let (sh, c, lg) = (shared.clone(), client.clone(), log.clone());
        handles.push(std::thread::spawn(move || worker(t, sh, Some(c), lg)));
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
                    Ok(Msg::Ev(e)) => st.pool_event(e, &lg),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }));
    }
    Box::new(FucMiner { shared, client, handles })
}

fn worker(tid: usize, sh: Arc<Shared>, client: Option<Client>, log: Log) {
    let flags = rx::cpu_flags();
    let Some(seed) = sh.seed.clone() else { return };
    let Some(mut vm) = rx::Vm::new(flags, seed) else {
        log("could not create a RandomX VM");
        return;
    };
    let mut out = [0u8; 32];
    let mut en2_counter: u64 = 0;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let n = work.en2_size.clamp(1, 8);
        let bits = 8 * n as u64 - 8;
        let mask = if bits == 0 { 0 } else { (1u64 << bits) - 1 };
        let val = ((tid as u64 & 0xff) << bits).wrapping_add(en2_counter & mask);
        en2_counter += 1;
        let en2: Vec<u8> = val.to_be_bytes()[8 - n..].to_vec();
        let mut header = work.header(&en2);
        let mut nonce: u32 = 0;
        'mine: loop {
            let diff = f64::from_bits(sh.diff.load(Ordering::Relaxed));
            for _ in 0..BATCH {
                header[76..].copy_from_slice(&nonce.to_le_bytes());
                vm.hash(&header, &mut out);
                if hash_difficulty(&out) >= diff {
                    if let Some(c) = &client {
                        c.submit(&work, &en2, nonce);
                    }
                }
                nonce = nonce.wrapping_add(1);
                if nonce == 0 {
                    break 'mine;
                }
            }
            sh.hashes[tid].fetch_add(BATCH, Ordering::Relaxed);
            if sh.work_gen.load(Ordering::Relaxed) != seen || sh.stop.load(Ordering::Relaxed) {
                break;
            }
        }
    }
}

/// Hash for `secs` seconds on a dummy job and return hashes per second.
pub fn bench(threads: usize, secs: u64, log: Log) -> f64 {
    let Some(seed) = make_seed(&log) else { return 0.0 };
    let sh = Arc::new(Shared {
        work: RwLock::new(None), work_gen: AtomicU64::new(0), diff: AtomicU64::new(1e30f64.to_bits()),
        seed: Some(seed), hashes: (0..threads).map(|_| AtomicU64::new(0)).collect(), stop: Arc::new(AtomicBool::new(false)),
    });
    let w = parse_notify(&serde_json::json!(["bench", "00".repeat(32), "01", "02", [], "20010000", "1e00ffff", "00000000", true])).unwrap();
    *sh.work.write().unwrap() = Some(Arc::new(w));
    let handles: Vec<_> = (0..threads).map(|t| {
        let (s, l) = (sh.clone(), log.clone());
        std::thread::spawn(move || worker(t, s, None, l))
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
