//! CPU miners over Bitcoin-style stratum: MinotaurX (ObiDoge) and Yespower Korsh (Korsh).
//! The hash input is the plain 80-byte header (nonce in the last 4 bytes, little-endian) and the
//! hash is compared as a little-endian number, like Bitcoin.

use crate::btcstratum::{hash_difficulty, parse_notify, short_diff, Client, Msg, Work};
use crate::engine::{spawn_meter, Algo, Backend, Config, Log, Stats};
use crate::yespower::{self, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Hashes between two looks at the job.
const BATCH: u64 = 8;

pub(crate) struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    diff: AtomicU64,
    pub stop: Arc<AtomicBool>,
    hashes: Vec<AtomicU64>,
}

impl Shared {
    fn new(threads: usize) -> Arc<Shared> {
        Arc::new(Shared {
            work: RwLock::new(None),
            work_gen: AtomicU64::new(0),
            diff: AtomicU64::new(1f64.to_bits()),
            stop: Arc::new(AtomicBool::new(false)),
            hashes: (0..threads).map(|_| AtomicU64::new(0)).collect(),
        })
    }
    fn total(&self) -> u64 {
        self.hashes.iter().map(|h| h.load(Ordering::Relaxed)).sum()
    }
}

struct HashState {
    algo: Algo,
    korsh: Option<Hasher>,
}

impl HashState {
    fn new(algo: Algo) -> Option<HashState> {
        let korsh = if algo == Algo::YespowerKorsh { Some(Hasher::new()?) } else { None };
        Some(HashState { algo, korsh })
    }
    fn hash(&mut self, header: &[u8; 80], out: &mut [u8; 32]) -> bool {
        match self.algo {
            Algo::YespowerKorsh => self.korsh.as_mut().map(|h| h.hash(header, out)).unwrap_or(false),
            _ => { yespower::minotaurx(header, out); true }
        }
    }
}

pub struct BtcMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for BtcMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.work.write().unwrap() = None;
    }
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let threads = cfg.threads.max(1);
    let shared = Shared::new(threads);
    let client = Client::new(true);
    let mut handles = Vec::new();
    let (tx, rx) = mpsc::channel::<Msg>();
    {
        let (c, r) = (client.clone(), route.clone());
        std::thread::spawn(move || c.run(r, tx));
    }
    for t in 0..threads {
        let (sh, c, lg, algo) = (shared.clone(), client.clone(), log.clone(), cfg.algo);
        handles.push(std::thread::spawn(move || worker(t, algo, sh, Some(c), lg)));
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
    Box::new(BtcMiner { shared, client, handles })
}

/// Blinkhash counts shares of these algorithms with a multiplier on the Bitcoin difficulty:
/// MinotaurX is 2^12 (scripts/main/algorithms.js in blinkhash-stratum).
fn share_multiplier(algo: Algo) -> f64 {
    match algo {
        Algo::MinotaurX => 4096.0,
        Algo::YespowerKorsh => std::env::var("MH_KORSH_MULT").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0),
        _ => 1.0,
    }
}

static DIAG: AtomicUsize = AtomicUsize::new(0);

fn worker(tid: usize, algo: Algo, sh: Arc<Shared>, client: Option<Client>, log: Log) {
    let Some(mut hasher) = HashState::new(algo) else {
        log("could not allocate the hash memory for a mining thread");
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
        // extranonce2: thread number in the top byte, then a counter, so threads never repeat work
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
                if hasher.hash(&header, &mut out) && hash_difficulty(&out) * share_multiplier(algo) >= diff {
                    let diag = std::env::var_os("MH_DIAG_SHARES").is_some();
                    let n = if diag { DIAG.fetch_add(1, Ordering::SeqCst) } else { 0 };
                    if !diag || n < 5 {
                        if diag {
                            eprintln!("DIAG algo={:?} local_diff={:.12e} pool_diff={:.12e} out={}", algo, hash_difficulty(&out), diff, hex::encode(out));
                        }
                        if let Some(c) = &client {
                            c.submit(&work, &en2, nonce);
                        }
                    }
                }
                nonce = nonce.wrapping_add(1);
                if nonce == 0 {
                    break 'mine; // 4 billion hashes on this extranonce2: take the next one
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
pub fn bench(algo: Algo, threads: usize, secs: u64, log: Log) -> f64 {
    let sh = Shared::new(threads);
    let w = parse_notify(&serde_json::json!(["bench", "00".repeat(32), "01", "02", [], "20010000", "1e00ffff", "00000000", true])).unwrap();
    *sh.work.write().unwrap() = Some(Arc::new(w));
    sh.diff.store(1e30f64.to_bits(), Ordering::SeqCst);
    let handles: Vec<_> = (0..threads).map(|t| {
        let (s, l) = (sh.clone(), log.clone());
        std::thread::spawn(move || worker(t, algo, s, None, l))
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

/// Known MinotaurX hash vector (AvianNetwork/minotaurx_hash test.py):
/// (name, 80-byte header hex, expected hash hex in output byte order)
pub const MINOTAURX_VECTORS: &[(&str, &str, &str)] = &[(
    "test vector",
    "700000005d385ba114d079970b29a9418fd0549e7d68a95c7f168621a314201000000000578586d149fd07b22f3a8a347c516de7052f034d2b76ff68e0d6ecff9b77a45489e3fd511732011df0731000",
    "43ea5f3eaaac756aaa2711a18c234e13038dd3b1462aae1aa710bb158f4acca9",
)];

pub fn selftest() -> Vec<(String, bool)> {
    MINOTAURX_VECTORS.iter().map(|(name, header, want)| {
        let h: [u8; 80] = hex::decode(header).unwrap().try_into().unwrap();
        let mut out = [0u8; 32];
        yespower::minotaurx(&h, &mut out);
        (format!("MinotaurX {name}"), hex::encode(out) == *want)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minotaurx_vector() {
        for (name, ok) in selftest() {
            assert!(ok, "{name}");
        }
    }

    #[test]
    fn korsh_hash_is_stable() {
        let header = [0x11u8; 80];
        let a = yespower::hash_once(&header);
        let b = yespower::hash_once(&header);
        assert_eq!(a, b);
        assert_ne!(a, [0u8; 32]);
    }
}
