//! Havenite (HAVN) on the CPU: Yespower over Bitcoin-style stratum. The hash input is the plain
//! 80-byte header with the version the pool sends (the Yespower algorithm is marked in its bits
//! 16-23), and the hash is compared as a little-endian number, like Bitcoin. The pool scales share
//! difficulty by `SHARE_MULTIPLIER` (its coins.json "shareMultiplier"), so a share is a hash whose
//! Bitcoin difficulty times that number reaches the pool difficulty.

use crate::dgbminer::{hash_difficulty, parse_notify, short_diff, Client, Msg, Work};
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::yespower::{self, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, OnceLock, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Must match "shareMultiplier" of "havenite-yespower" in the pool's coins.json.
pub const SHARE_MULTIPLIER: f64 = 65536.0;
/// Hashes between two looks at the job (a hash takes about a millisecond).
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

pub struct YespowerMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for YespowerMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.work.write().unwrap() = None;
    }
}

/// The self-test result, worked out once per run.
pub fn ready() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| selftest().iter().all(|(_, ok)| *ok))
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let threads = cfg.threads.max(1);
    let shared = Shared::new(threads);
    let client = Client::new();
    let mut handles = Vec::new();
    if !ready() {
        // a build that computes wrong hashes would only send rejected shares
        log("Yespower self-test failed on this computer: not mining Havenite. Please report this to Miners Haven.");
        stats.set_status("Yespower self-test failed");
        return Box::new(YespowerMiner { shared, client, handles });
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
                    Ok(Msg::Seed(..)) => {}
                    Ok(Msg::Ev(e)) => st.pool_event(e, &lg),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        }));
    }
    Box::new(YespowerMiner { shared, client, handles })
}

fn worker(tid: usize, sh: Arc<Shared>, client: Option<Client>, log: Log) {
    let Some(mut hasher) = Hasher::new() else {
        log("could not allocate Yespower memory for a mining thread");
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
                if hasher.hash(&header, &mut out) && hash_difficulty(&out) * SHARE_MULTIPLIER >= diff {
                    if let Some(c) = &client {
                        c.submit(&work, &en2, nonce);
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
pub fn bench(threads: usize, secs: u64, log: Log) -> f64 {
    if !ready() {
        return 0.0;
    }
    let sh = Shared::new(threads);
    let w = parse_notify(&serde_json::json!(["bench", "00".repeat(32), "01", "02", [], "20010000", "1e00ffff", "00000000", true])).unwrap();
    *sh.work.write().unwrap() = Some(Arc::new(w));
    sh.diff.store(1e30f64.to_bits(), Ordering::SeqCst);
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

/// Headers of Yespower blocks the Havenite node itself mined and accepted, with the hash the
/// pool's own Yespower code (Miningcore libmultihash yespowerHAVENITE) gives for them.
/// (name, 80-byte header hex, expected hash hex in little-endian byte order)
pub const SELFTEST_BLOCKS: &[(&str, &str, &str)] = &[
    ("regtest block 4",
     "000001204b0019a384d949987cda6f5650844bdc0c285a4d1a3ceb25098651703403c97bfd35fb8ece19b4bace6099f7d831e4fa136260556e8dac14588119cb70e8af7b7197226bffff7f2001000000",
     "8de8f43dded7f1a4ee86d555d606680f12562750c65b3b14c690ab3fe4ca4f7e"),
];

/// Each known block must hash to exactly the expected value and meet its own target.
pub fn selftest() -> Vec<(String, bool)> {
    SELFTEST_BLOCKS.iter().map(|(name, header, want)| {
        let h = hex::decode(header).unwrap();
        let out = yespower::hash_once(&h);
        let nbits = u32::from_le_bytes(h[72..76].try_into().unwrap());
        let ok = hex::encode(out) == *want && crate::northminer::hash_meets_bits(&out, nbits);
        (format!("Yespower {name}"), ok)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_blocks() {
        for (name, ok) in selftest() {
            assert!(ok, "{name}");
        }
    }

    #[test]
    fn share_scaling() {
        // a hash at exactly the Bitcoin difficulty-1 target is worth 65536 pool difficulty
        let mut h = [0u8; 32];
        h[26] = 0xff;
        h[27] = 0xff;
        assert!((hash_difficulty(&h) * SHARE_MULTIPLIER - 65536.0).abs() < 1.0);
    }
}
