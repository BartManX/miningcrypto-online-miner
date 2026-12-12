//! ExchangeCoin (EXCC) on NVIDIA graphics cards: Equihash (144,5) over the coin's own stratum.
//!
//! EXCC is a Decred fork: the pool sends most of the 180-byte block header ready-made, the miner
//! fills in 32 bytes of extra data and a nonce, and a solution's 100 bytes follow the header. A
//! share counts when the SHA-256 of those 280 bytes, read as a little-endian number, is at or below
//! the proof-of-work limit (2^254 - 1) divided by the pool difficulty (a whole number, at least 1).
//!
//! notify: [job, previous hash (32 bytes, header order), header bytes 36..144, header bytes
//!          176..180, [], version, bits, time, clean]
//! submit: [login, job, extra data bytes 0..12, time, nonce (4 header bytes), solution]

use crate::cuda::excc_gpu::{ExccCuda, Solution, HEADER_LEN};
use crate::dgbminer::short_diff;
use crate::engine::{spawn_meter, Backend, Config, Log, Stats};
use crate::gpu::cl::GpuInfo;
use crate::stratum::{open, parse_pool, Event, AGENT};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::ErrorKind;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// 2^254: the network's easiest target, as a float
const POW_LIMIT: f64 = 28948022309329048855892746252171976963317496166410141009864396001978282409984.0;

#[derive(Clone, Debug)]
pub struct Work {
    pub id: String,
    /// the header with the extra data and nonce still zero
    header: [u8; HEADER_LEN],
    /// the time field as the pool sent it (it goes back unchanged)
    ntime: String,
    extranonce1: Vec<u8>,
}

impl Work {
    /// Header for one card: the pool's extranonce, then `tag` (8 bytes that no other card or
    /// session uses), in the 12 extra-data bytes the pool gets back with a share.
    fn header(&self, tag: &[u8; 8]) -> [u8; HEADER_LEN] {
        let mut h = self.header;
        let n = self.extranonce1.len().min(4);
        h[144..144 + n].copy_from_slice(&self.extranonce1[..n]);
        h[148..156].copy_from_slice(tag);
        h
    }

    pub fn height(&self) -> u32 {
        u32::from_le_bytes(self.header[128..132].try_into().unwrap())
    }
}

/// mining.notify parameters into work.
pub(crate) fn parse_notify(p: &Value) -> Option<Work> {
    let id = p.get(0)?.as_str().map(String::from).unwrap_or_else(|| p[0].to_string());
    let prev = hex::decode(p.get(1)?.as_str()?).ok()?;
    let mid = hex::decode(p.get(2)?.as_str()?).ok()?;
    let tail = hex::decode(p.get(3)?.as_str()?).ok()?;
    let version = hex::decode(p.get(5)?.as_str()?).ok()?;
    let ntime = p.get(7)?.as_str()?.to_string();
    if prev.len() != 32 || mid.len() != 108 || tail.len() != 4 || version.len() != 4 {
        return None;
    }
    let mut header = [0u8; HEADER_LEN];
    header[..4].copy_from_slice(&version);
    header[4..36].copy_from_slice(&prev);
    header[36..144].copy_from_slice(&mid);
    header[176..180].copy_from_slice(&tail);
    // the nonce is ours
    header[140..144].fill(0);
    Some(Work { id, header, ntime, extranonce1: vec![] })
}

/// SHA-256 of header and solution as the number the network compares with its target.
fn pow_value(header: &[u8; HEADER_LEN], sol: &Solution) -> f64 {
    let mut h = Sha256::new();
    h.update(header);
    h.update(sol);
    let d: [u8; 32] = h.finalize().into();
    let mut v = 0f64;
    for b in d.iter().rev() {
        v = v * 256.0 + *b as f64;
    }
    v
}

/// The whole-number difficulty the pool checks shares against.
fn effective(diff: f64) -> f64 {
    diff.floor().max(1.0)
}

fn meets(header: &[u8; HEADER_LEN], sol: &Solution, diff: f64) -> bool {
    pow_value(header, sol) <= POW_LIMIT / effective(diff) * (1.0 - 1e-12)
}

enum Msg {
    Ev(Event),
    Job(Work, bool),
    Diff(f64),
}

#[derive(Clone)]
struct Client {
    out: Arc<Mutex<Option<Sender<String>>>>,
    stopped: Arc<AtomicBool>,
    next_id: Arc<AtomicU64>,
    worker: Arc<Mutex<String>>,
}

impl Client {
    fn new() -> Client {
        Client { out: Arc::new(Mutex::new(None)), stopped: Arc::new(AtomicBool::new(false)), next_id: Arc::new(AtomicU64::new(100)), worker: Arc::new(Mutex::new(String::new())) }
    }

    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        *self.out.lock().unwrap() = None;
    }

    fn submit(&self, work: &Work, header: &[u8; HEADER_LEN], sol: &Solution) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let w = self.worker.lock().unwrap().clone();
        let msg = json!({"id": id, "method": "mining.submit", "params": [w, work.id, hex::encode(&header[144..156]), work.ntime, hex::encode(&header[140..144]), hex::encode(sol)]});
        match self.out.lock().unwrap().as_ref() {
            Some(o) => o.send(msg.to_string()).is_ok(),
            None => false,
        }
    }

    fn run(&self, route: Arc<crate::fee::Route>, tx: Sender<Msg>) {
        let mut idx = 0;
        while !self.stopped.load(Ordering::SeqCst) {
            let (generation, dest) = route.current();
            *self.worker.lock().unwrap() = dest.login.clone();
            let pool = &dest.pools[idx % dest.pools.len()];
            if let Err(e) = self.session(pool, &dest.login, &dest.pass, &tx, &route, generation) {
                let _ = tx.send(Msg::Ev(Event::Disconnected(format!("{pool}: {e}"))));
            }
            *self.out.lock().unwrap() = None;
            if route.generation() != generation {
                idx = 0;
                continue;
            }
            idx += 1;
            for _ in 0..50 {
                if self.stopped.load(Ordering::SeqCst) || route.generation() != generation {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    fn session(&self, pool_s: &str, login: &str, pass: &str, tx: &Sender<Msg>, route: &crate::fee::Route, generation: u64) -> Result<(), String> {
        let pool = parse_pool(pool_s)?;
        let mut stream = open(&pool)?;
        let (out_tx, out_rx): (Sender<String>, Receiver<String>) = mpsc::channel();
        let write = |s: &mut Box<dyn crate::stratum::Duplex>, v: &str| -> Result<(), String> {
            s.write_all(v.as_bytes()).map_err(|e| e.to_string())?;
            s.write_all(b"\n").map_err(|e| e.to_string())?;
            s.flush().map_err(|e| e.to_string())
        };
        write(&mut stream, &json!({"id": 1, "method": "mining.subscribe", "params": [AGENT]}).to_string())?;
        write(&mut stream, &json!({"id": 2, "method": "mining.authorize", "params": [login, pass]}).to_string())?;
        *self.out.lock().unwrap() = Some(out_tx);

        let mut en1: Vec<u8> = Vec::new();
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        let mut last_rx = Instant::now();
        loop {
            if self.stopped.load(Ordering::SeqCst) || route.generation() != generation {
                return Ok(());
            }
            while let Ok(line) = out_rx.try_recv() {
                write(&mut stream, &line)?;
            }
            if last_rx.elapsed() > Duration::from_secs(300) {
                return Err("no data from the pool for 5 minutes".into());
            }
            match stream.read(&mut chunk) {
                Ok(0) => return Err("pool closed the connection".into()),
                Ok(n) => {
                    last_rx = Instant::now();
                    buf.extend_from_slice(&chunk[..n]);
                    if buf.len() > 1 << 20 {
                        return Err("pool sent an oversized message".into());
                    }
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => continue,
                Err(e) => return Err(e.to_string()),
            }
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let Ok(v) = serde_json::from_slice::<Value>(&line) else { continue };
                let id = v.get("id").and_then(|i| i.as_u64()).unwrap_or(0);
                let err = v.get("error").filter(|e| !e.is_null()).map(|e| {
                    e.get("message").and_then(|m| m.as_str()).map(String::from)
                        .or_else(|| e.as_array().and_then(|a| a.get(1)).and_then(|m| m.as_str()).map(String::from))
                        .unwrap_or_else(|| e.to_string())
                });
                match v.get("method").and_then(|m| m.as_str()).unwrap_or("") {
                    "mining.notify" => {
                        if let Some(mut w) = parse_notify(&v["params"]) {
                            w.extranonce1 = en1.clone();
                            let clean = v["params"].get(8).and_then(|c| c.as_bool()).unwrap_or(true);
                            let _ = tx.send(Msg::Job(w, clean));
                        }
                    }
                    "mining.set_difficulty" => {
                        if let Some(d) = v["params"].get(0).and_then(|d| d.as_f64()) {
                            let _ = tx.send(Msg::Diff(d));
                        }
                    }
                    "mining.set_extranonce" => {
                        if let Some(e) = v["params"].get(0).and_then(|x| x.as_str()) {
                            en1 = hex::decode(e).unwrap_or_default();
                        }
                    }
                    _ if id == 1 => {
                        if let Some(e) = err {
                            return Err(format!("subscribe refused: {e}"));
                        }
                        en1 = v["result"].get(1).and_then(|x| x.as_str()).and_then(|s| hex::decode(s).ok()).unwrap_or_default();
                    }
                    _ if id == 2 => {
                        if let Some(e) = err {
                            return Err(format!("login refused: {e}"));
                        }
                        if v.get("result") == Some(&Value::Bool(false)) {
                            return Err("login refused (check the wallet address)".into());
                        }
                        let tls = if pool.tls { " (TLS)" } else { "" };
                        let _ = tx.send(Msg::Ev(Event::Connected(format!("{pool_s}{tls}"))));
                    }
                    _ if id >= 100 => {
                        let ok = err.is_none() && v.get("result") != Some(&Value::Bool(false));
                        let _ = tx.send(Msg::Ev(if ok { Event::Accepted } else { Event::Rejected(err.unwrap_or_else(|| "rejected".into())) }));
                    }
                    _ => {}
                }
            }
        }
    }
}

struct Shared {
    work: RwLock<Option<Arc<Work>>>,
    work_gen: AtomicU64,
    diff: AtomicU64,
    stop: Arc<AtomicBool>,
    /// solutions found, one counter per card
    sols: Vec<AtomicU64>,
    rates: Vec<Mutex<f64>>,
}

pub struct ExccMiner {
    shared: Arc<Shared>,
    client: Client,
    handles: Vec<JoinHandle<()>>,
}

impl Backend for ExccMiner {
    fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.client.stop();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        *self.shared.work.write().unwrap() = None;
    }
}

/// NVIDIA cards EXCC can run on, of the ones selected.
fn cards(cfg_gpus: &[usize]) -> Vec<GpuInfo> {
    crate::gpu::list_gpus().into_iter().filter(|g| g.nvidia && (cfg_gpus.is_empty() || cfg_gpus.contains(&g.index))).collect()
}

/// The CUDA number of an OpenCL-listed NVIDIA card: matched by PCI bus, else by position.
fn cuda_index(info: &GpuInfo) -> Option<usize> {
    let cards = crate::cuda::devices();
    if let Some(bus) = info.pci_bus {
        if let Some(d) = cards.iter().find(|d| d.pci_bus == Some(bus)) {
            return Some(d.index);
        }
    }
    cards.get(info.nvidia_index).map(|d| d.index)
}

/// Load the kernels on a card and check a few solves against the CPU.
fn open_gpu(info: &GpuInfo) -> Result<ExccCuda, String> {
    let index = cuda_index(info).ok_or("the NVIDIA driver's CUDA interface is not available")?;
    let mut g = ExccCuda::open(index)?;
    let (found, bad) = g.check_against_cpu(4)?;
    if bad > 0 || found == 0 {
        return Err(format!("the card's solutions failed the CPU check ({bad} of {found} wrong)"));
    }
    Ok(g)
}

pub fn start(cfg: &Config, route: Arc<crate::fee::Route>, stats: Arc<Stats>, log: Log) -> Box<dyn Backend> {
    let gpus = cards(&cfg.gpus);
    let shared = Arc::new(Shared {
        work: RwLock::new(None),
        work_gen: AtomicU64::new(0),
        diff: AtomicU64::new(1f64.to_bits()),
        stop: Arc::new(AtomicBool::new(false)),
        sols: (0..gpus.len()).map(|_| AtomicU64::new(0)).collect(),
        rates: (0..gpus.len()).map(|_| Mutex::new(0.0)).collect(),
    });
    let client = Client::new();
    let mut handles = Vec::new();
    if gpus.is_empty() {
        log("ExchangeCoin needs an NVIDIA graphics card (RTX 20 / GTX 16 series or newer, 3 GB or more): none found.");
        stats.set_status("no NVIDIA graphics card");
        return Box::new(ExccMiner { shared, client, handles });
    }
    for g in &gpus {
        log(&format!("GPU{} {}", g.index, g.name));
    }
    let (tx, rx) = mpsc::channel::<Msg>();
    {
        let (c, r) = (client.clone(), route.clone());
        std::thread::spawn(move || c.run(r, tx));
    }
    for (i, g) in gpus.iter().cloned().enumerate() {
        let (sh, c, lg) = (shared.clone(), client.clone(), log.clone());
        handles.push(std::thread::spawn(move || gpu_worker(i, g, sh, c, lg)));
    }
    {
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
        handles.push(spawn_meter(stats.clone(), shared.stop.clone(), Arc::new(move || sh.sols.iter().map(|s| s.load(Ordering::Relaxed)).sum())));
    }
    {
        let (sh, st, lg) = (shared.clone(), stats.clone(), log.clone());
        handles.push(std::thread::spawn(move || {
            while !sh.stop.load(Ordering::SeqCst) {
                match rx.recv_timeout(Duration::from_millis(500)) {
                    Ok(Msg::Diff(d)) => {
                        let d = effective(d);
                        sh.diff.store(d.to_bits(), Ordering::SeqCst);
                        *st.diff_text.lock().unwrap() = short_diff(d);
                        st.difficulty.store(d as u64, Ordering::Relaxed);
                    }
                    Ok(Msg::Job(w, clean)) => {
                        if clean {
                            lg(&format!("new job  block {}  diff {}", w.height(), short_diff(f64::from_bits(sh.diff.load(Ordering::SeqCst)))));
                        }
                        st.height.store(w.height() as u64, Ordering::Relaxed);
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
    Box::new(ExccMiner { shared, client, handles })
}

/// Eight bytes no other card or session will use: time, process and card.
fn session_tag(gi: usize) -> [u8; 8] {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut h = Sha256::new();
    h.update(t.to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update((gi as u64).to_le_bytes());
    let d: [u8; 32] = h.finalize().into();
    d[..8].try_into().unwrap()
}

fn gpu_worker(gi: usize, info: GpuInfo, sh: Arc<Shared>, client: Client, log: Log) {
    let name = format!("GPU{}", info.index);
    log(&format!("{name}: preparing the Equihash 144,5 kernels (this can take a minute the first time)"));
    let mut gpu = match open_gpu(&info) {
        Ok(g) => g,
        Err(e) => { log(&format!("{name}: could not start: {e}")); return; }
    };
    log(&format!("{name}: Equihash 144,5 kernels ready (checked against the CPU)"));
    let tag = session_tag(gi);
    let mut nonce: u32 = 0;
    // solutions per second, smoothed over about ten solves
    let mut rate = 0.0f64;
    while !sh.stop.load(Ordering::Relaxed) {
        let seen = sh.work_gen.load(Ordering::SeqCst);
        let Some(work) = sh.work.read().unwrap().clone() else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        let mut header = work.header(&tag);
        while sh.work_gen.load(Ordering::Relaxed) == seen && !sh.stop.load(Ordering::Relaxed) {
            nonce = nonce.wrapping_add(1);
            header[140..144].copy_from_slice(&nonce.to_le_bytes());
            let t0 = Instant::now();
            let found = match gpu.solve(&header, nonce) {
                Ok(f) => f,
                Err(e) => { log(&format!("{name}: {e}")); std::thread::sleep(Duration::from_secs(5)); break; }
            };
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            sh.sols[gi].fetch_add(found.len() as u64, Ordering::Relaxed);
            let now = found.len() as f64 / dt;
            rate = if rate == 0.0 { now } else { rate * 0.9 + now * 0.1 };
            *sh.rates[gi].lock().unwrap() = rate;
            let diff = f64::from_bits(sh.diff.load(Ordering::Relaxed));
            for sol in &found {
                if !meets(&header, sol, diff) {
                    continue;
                }
                // a share is rare enough to check on the CPU before it is sent
                if crate::cuda::excc_gpu::verify(&header, sol) {
                    client.submit(&work, &header, sol);
                } else {
                    log(&format!("{name}: a GPU result failed the CPU check (unstable overclock?)"));
                }
            }
        }
    }
}

/// GPU benchmark: solutions per second of the selected cards over `secs` seconds, every solution
/// checked on the CPU.
pub fn bench_gpu(gpus: &[usize], secs: u64, log: Log) -> f64 {
    let infos = cards(gpus);
    if infos.is_empty() {
        log("ExchangeCoin needs an NVIDIA graphics card: none found");
    }
    let mut total = 0.0;
    for info in infos {
        let t = Instant::now();
        let mut g = match open_gpu(&info) {
            Ok(g) => g,
            Err(e) => { log(&format!("GPU{}: {e}", info.index)); continue; }
        };
        log(&format!("GPU{} {}: kernels ready and checked against the CPU in {:.1}s ({} layout)", info.index, info.name, t.elapsed().as_secs_f64(), if g.ampere { "RTX 30" } else { "standard" }));
        let mut header = [7u8; HEADER_LEN];
        let (mut sols, mut bad, mut solves) = (0u64, 0u64, 0u64);
        let t0 = Instant::now();
        let mut nonce = 0u32;
        while t0.elapsed().as_secs() < secs {
            nonce += 1;
            header[140..144].copy_from_slice(&nonce.to_le_bytes());
            match g.solve(&header, nonce) {
                Ok(found) => {
                    solves += 1;
                    for s in &found {
                        sols += 1;
                        if !crate::cuda::excc_gpu::verify(&header, s) {
                            bad += 1;
                        }
                    }
                }
                Err(e) => { log(&format!("GPU{}: {e}", info.index)); break; }
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let r = sols as f64 / dt;
        log(&format!("GPU{} {}: {r:.1} Sol/s  ({solves} solves, {:.1} ms each, {sols} solutions, {bad} failed the CPU check)", info.index, info.name, dt * 1000.0 / solves.max(1) as f64));
        if let Some(t) = g.timing {
            let sum: f64 = t.iter().sum();
            log(&format!("GPU{}: stage share of time: hashing {:.0}%, rounds {:.0}% {:.0}% {:.0}% {:.0}%, final {:.0}%", info.index,
                100.0 * t[0] / sum, 100.0 * t[1] / sum, 100.0 * t[2] / sum, 100.0 * t[3] / sum, 100.0 * t[4] / sum, 100.0 * t[5] / sum));
        }
        if bad == 0 {
            total += r;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A job as the Miners Haven pool sent it turns into the header layout the node hashes.
    #[test]
    fn notify_builds_the_header() {
        let prev = "11".repeat(32);
        let mid = "22".repeat(92) + "9a811a00" + &"33".repeat(12);
        let p = json!(["j1", prev, mid, "09000000", [], "0a000000", "1b01ffff", "675b1c00", true]);
        let mut w = parse_notify(&p).unwrap();
        w.extranonce1 = vec![0xaa, 0xbb, 0xcc, 0xdd];
        assert_eq!(w.height(), 0x001a819a);
        let h = w.header(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&h[..4], &[0x0a, 0, 0, 0]);
        assert_eq!(&h[4..36], &[0x11; 32]);
        assert_eq!(&h[36..128], &[0x22; 92]);
        // the nonce field is cleared whatever the pool sent there
        assert_eq!(&h[140..144], &[0; 4]);
        assert_eq!(&h[144..156], &[0xaa, 0xbb, 0xcc, 0xdd, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&h[156..176], &[0; 20]);
        assert_eq!(&h[176..180], &[9, 0, 0, 0]);
    }

    #[test]
    fn difficulty_is_floored_to_a_whole_number() {
        assert_eq!(effective(0.2), 1.0);
        assert_eq!(effective(32.9), 32.0);
        let (h, s) = ([0u8; HEADER_LEN], [0u8; 100]);
        // any hash meets difficulty 1 three times out of four; this fixed one does
        let v = pow_value(&h, &s);
        assert_eq!(meets(&h, &s, 1.0), v <= POW_LIMIT);
        assert!(!meets(&h, &s, 1e30));
    }

    /// A solution the ExchangeCoin node's own solver found (header bytes i*7+3, nonce 0) passes the
    /// CPU check, and stops passing when one bit changes.
    #[test]
    fn node_solution_verifies() {
        let mut header = [0u8; HEADER_LEN];
        for (i, b) in header.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
        }
        header[140..144].fill(0);
        let mut sol: Solution = hex::decode("0073e2d5634da27eafb4be99720977cdf74a1f81fb43ca892d0f72bd68c880186619dc1ef5c2d8ab4b20b5bd275d15b49b95050575ad1cf9dc8506d6ab90f29268a6979fad51abfb3e813e1eed4552f6a2d4c2ae8e368b852d701f348535e035176d2049").unwrap().try_into().unwrap();
        assert!(crate::cuda::excc_gpu::verify(&header, &sol));
        sol[10] ^= 1;
        assert!(!crate::cuda::excc_gpu::verify(&header, &sol));
        sol[10] ^= 1;
        header[150] ^= 1;
        assert!(!crate::cuda::excc_gpu::verify(&header, &sol));
    }

    /// Packed solutions unpack to the indices the verifier wants (25 bits each, big-endian).
    #[test]
    fn solution_packing_round_trips() {
        let mut sol = [0u8; 100];
        // index 0 = 1, index 1 = 0x1ffffff, index 31 = 5
        sol[3] = 0x80;
        sol[3] |= 0x7f;
        sol[4] = 0xff;
        sol[5] = 0xff;
        sol[6] = 0xc0;
        sol[99] = 5;
        let idx = crate::cuda::excc_gpu::unpack(&sol);
        assert_eq!(idx[0], 1);
        assert_eq!(idx[1], 0x1ffffff);
        assert_eq!(idx[31], 5);
    }
}
