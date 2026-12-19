//! Bitcoin-style stratum client (mining.subscribe / mining.authorize / mining.notify /
//! mining.set_difficulty / mining.submit) shared by the CPU miners (MinotaurX, Yespower Korsh,
//! BitfucRandomX).

use crate::stratum::{open, parse_pool, Event, AGENT};
use serde_json::{json, Value};
use std::io::{ErrorKind, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Bitcoin difficulty 1: 0x00000000ffff0000...; its top 64 bits.
const DIFF1_HI: f64 = 4294901760.0;

#[derive(Clone, Debug)]
pub struct Work {
    pub id: String,
    pub(crate) prevhash: [u8; 32],
    pub(crate) coinb1: Vec<u8>,
    pub(crate) coinb2: Vec<u8>,
    pub(crate) branches: Vec<[u8; 32]>,
    pub(crate) version: u32,
    pub(crate) nbits: u32,
    pub(crate) ntime: u32,
    pub(crate) extranonce1: Vec<u8>,
    pub(crate) en2_size: usize,
    /// pool share difficulty when the job arrived (the latest one is used while mining)
    pub difficulty: f64,
}

impl Work {
    /// A key for the block template. Miningcore gives a rebroadcast of the same work a new job id.
    pub fn fingerprint(&self) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, u32, u32, u32) {
        let mut br = Vec::new();
        for b in &self.branches {
            br.extend_from_slice(b);
        }
        (self.prevhash.to_vec(), self.coinb1.clone(), self.coinb2.clone(), br, self.version, self.nbits, self.ntime)
    }

    /// The 80-byte header for this extranonce2 (nonce 0).
    pub fn header(&self, en2: &[u8]) -> [u8; 80] {
        let mut cb = Vec::with_capacity(self.coinb1.len() + self.coinb2.len() + 16);
        cb.extend_from_slice(&self.coinb1);
        cb.extend_from_slice(&self.extranonce1);
        cb.extend_from_slice(en2);
        cb.extend_from_slice(&self.coinb2);
        let mut root = sha256d(&cb);
        for b in &self.branches {
            let mut m = [0u8; 64];
            m[..32].copy_from_slice(&root);
            m[32..].copy_from_slice(b);
            root = sha256d(&m);
        }
        let mut h = [0u8; 80];
        h[..4].copy_from_slice(&self.version.to_le_bytes());
        h[4..36].copy_from_slice(&self.prevhash);
        h[36..68].copy_from_slice(&root);
        h[68..72].copy_from_slice(&self.ntime.to_le_bytes());
        h[72..76].copy_from_slice(&self.nbits.to_le_bytes());
        h
    }
}

pub fn sha256d(data: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let a = Sha256::digest(data);
    Sha256::digest(a).into()
}

/// Pool difficulty for display: a few significant digits (vardiff sends values like 41.668927363595566).
pub fn short_diff(d: f64) -> String {
    if d >= 1e9 { format!("{:.2}G", d / 1e9) } else if d >= 1e6 { format!("{:.2}M", d / 1e6) } else if d >= 1e4 { format!("{:.1}k", d / 1e3) }
    else if d >= 100.0 { format!("{d:.0}") } else if d >= 1.0 { format!("{d:.2}") } else if d >= 0.01 { format!("{d:.4}") } else { format!("{d:.2e}") }
}

/// Top 64 bits of the share target for a pool difficulty.
pub fn target_hi(diff: f64) -> u64 {
    let t = DIFF1_HI / diff.max(1e-12);
    if t >= u64::MAX as f64 { u64::MAX } else { t as u64 }
}

/// Difficulty of a hash (little-endian 256-bit number), as the pool computes it.
pub fn hash_difficulty(h: &[u8; 32]) -> f64 {
    let mut v = 0f64;
    for b in h.iter().rev() {
        v = v * 256.0 + *b as f64;
    }
    DIFF1_HI * 2f64.powi(192) / v.max(1.0)
}

fn hex_u32(v: &Value) -> Option<u32> {
    u32::from_str_radix(v.as_str()?.trim_start_matches("0x"), 16).ok()
}

/// Parse mining.notify params into work (without the extranonce, filled in by the session).
pub(crate) fn parse_notify(p: &Value) -> Option<Work> {
    let id = p.get(0)?.as_str().map(String::from).unwrap_or_else(|| p[0].to_string());
    // stratum sends the previous hash as eight 4-byte words, each byte-reversed
    let ph = hex::decode(p.get(1)?.as_str()?).ok()?;
    if ph.len() != 32 {
        return None;
    }
    let mut prevhash = [0u8; 32];
    for i in 0..8 {
        for j in 0..4 {
            prevhash[4 * i + j] = ph[4 * i + 3 - j];
        }
    }
    let coinb1 = hex::decode(p.get(2)?.as_str()?).ok()?;
    let coinb2 = hex::decode(p.get(3)?.as_str()?).ok()?;
    let mut branches = Vec::new();
    for b in p.get(4)?.as_array()? {
        branches.push(hex::decode(b.as_str()?).ok()?.try_into().ok()?);
    }
    Some(Work { id, prevhash, coinb1, coinb2, branches, version: hex_u32(p.get(5)?)?, nbits: hex_u32(p.get(6)?)?, ntime: hex_u32(p.get(7)?)?,
        extranonce1: vec![], en2_size: 4, difficulty: 1.0 })
}

pub(crate) enum Msg {
    Ev(Event),
    Job(Work, bool),
    Diff(f64),
}

/// Bitcoin-style stratum client.
#[derive(Clone)]
pub(crate) struct Client {
    out: Arc<Mutex<Option<Sender<String>>>>,
    stopped: Arc<AtomicBool>,
    next_id: Arc<AtomicU64>,
    worker: Arc<Mutex<String>>,
    /// job id of the newest mining.notify (a rebroadcast keeps the same work but changes the id)
    job_id: Arc<Mutex<String>>,
    /// true when the pool gives a rebroadcast of the same work a new id: workers then keep their
    /// extranonce2 and nonce range instead of sending the same shares again
    keep_work: bool,
}

impl Client {
    pub(crate) fn new(keep_work: bool) -> Client {
        Client { out: Arc::new(Mutex::new(None)), stopped: Arc::new(AtomicBool::new(false)), next_id: Arc::new(AtomicU64::new(100)),
            worker: Arc::new(Mutex::new(String::new())), job_id: Arc::new(Mutex::new(String::new())), keep_work }
    }

    pub(crate) fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        *self.out.lock().unwrap() = None;
    }

    pub(crate) fn submit(&self, work: &Work, en2: &[u8], nonce: u32) -> bool {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let w = self.worker.lock().unwrap().clone();
        let job = self.job_id.lock().unwrap().clone();
        let job = if job.is_empty() { work.id.clone() } else { job };
        let msg = json!({"id": id, "method": "mining.submit", "params": [w, job, hex::encode(en2), format!("{:08x}", work.ntime), format!("{nonce:08x}")]});
        match self.out.lock().unwrap().as_ref() {
            Some(o) => o.send(msg.to_string()).is_ok(),
            None => false,
        }
    }

    pub(crate) fn run(&self, route: Arc<crate::fee::Route>, tx: Sender<Msg>) {
        let mut idx = 0;
        while !self.stopped.load(Ordering::SeqCst) {
            let (generation, dest) = route.current();
            *self.worker.lock().unwrap() = dest.login.clone();
            if dest.pools.is_empty() {
                return;
            }
            let pool = &dest.pools[idx % dest.pools.len()];
            if let Err(e) = self.session(pool, &dest.login, &dest.pass, &tx, &route, generation) {
                let _ = tx.send(Msg::Ev(Event::Disconnected(format!("{pool}: {e}"))));
            }
            *self.out.lock().unwrap() = None;
            *self.job_id.lock().unwrap() = String::new();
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
        let mut en2_size = 4usize;
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        let mut last_rx = Instant::now();
        let mut current_fp: Option<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, u32, u32, u32)> = None;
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
                            *self.job_id.lock().unwrap() = w.id.clone();
                            w.extranonce1 = en1.clone();
                            w.en2_size = en2_size;
                            let clean = v["params"].get(8).and_then(|c| c.as_bool()).unwrap_or(true);
                            let fp = w.fingerprint();
                            let same = current_fp.as_ref() == Some(&fp);
                            if self.keep_work && same && !clean {
                                // same block template under a new job id: keep mining where we are
                            } else {
                                current_fp = Some(fp);
                                let _ = tx.send(Msg::Job(w, clean));
                            }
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
                        if let Some(n) = v["params"].get(1).and_then(|x| x.as_u64()) {
                            en2_size = n as usize;
                        }
                    }
                    _ if id == 1 => {
                        if let Some(e) = err {
                            return Err(format!("subscribe refused: {e}"));
                        }
                        en1 = v["result"].get(1).and_then(|x| x.as_str()).and_then(|s| hex::decode(s).ok()).ok_or("subscribe reply without extranonce")?;
                        en2_size = v["result"].get(2).and_then(|x| x.as_u64()).unwrap_or(4) as usize;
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
