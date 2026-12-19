//! The mining engine shared by the command-line miner and the desktop app. It picks the backend for
//! the coin's algorithm (RandomX, BitfucRandomX, KawPoW, EmberPow, Ethash, MinotaurX, Yespower
//! Korsh) and keeps live stats.

use crate::stratum::Event;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Domain of the MiningCrypto Online pools (any subdomain counts as ours).
pub const DOMAIN: &str = "miningcrypto.online";

/// Where log lines go (stdout for the CLI, the log panel for the app).
pub type Log = Arc<dyn Fn(&str) + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    /// standard RandomX over Monero-style stratum (NXC, QWC, LKCT)
    RandomX,
    /// BITFUC (FUC): RandomX with the BITFUC key over Bitcoin-style stratum
    BitfucRandomX,
    /// KawPoW on the graphics card (ABRS, FPOW, SLNT, BTQ, FREN, GAEL)
    KawPow,
    /// Nember (NEMB): KawPoW with Nember's padding and seed, graphics card
    EmberPow,
    /// Ethereum-style Ethash on the graphics card (KPOW)
    Ethash,
    /// ObiDoge (OBD): MinotaurX (16 sph hashes + Yespower), CPU
    MinotaurX,
    /// Korsh (KSH): Yespower 1.0 (N=256, r=8), CPU
    YespowerKorsh,
}

impl Algo {
    pub fn name(self) -> &'static str {
        match self {
            Algo::RandomX => "RandomX",
            Algo::BitfucRandomX => "BitfucRandomX",
            Algo::KawPow => "KawPoW",
            Algo::EmberPow => "EmberPow",
            Algo::Ethash => "Ethash",
            Algo::MinotaurX => "MinotaurX",
            Algo::YespowerKorsh => "Yespower Korsh",
        }
    }
    /// GPU only (no CPU mining)
    pub fn gpu(self) -> bool {
        matches!(self, Algo::KawPow | Algo::EmberPow | Algo::Ethash)
    }
    /// can use graphics cards
    pub fn gpu_capable(self) -> bool {
        self.gpu()
    }
}

/// Which pool software runs a coin's MiningCrypto Online pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolNet {
    /// Blinkhash: US, EU and AU servers, PPLNS and SOLO ports, higher start difficulty on +1
    Blinkhash,
    /// Miningcore: one global server, one PPLNS port and one SOLO port
    MiningCore,
}

/// A coin the pools run.
#[derive(Clone, Copy, Debug)]
pub struct Coin {
    pub id: &'static str,
    pub symbol: &'static str,
    pub name: &'static str,
    pub algo: Algo,
    pub net: PoolNet,
    /// PPLNS port (lowest difficulty); the "large" port is +1 on Blinkhash
    pub port: u16,
    /// SOLO port (0 = no SOLO pool, PPLNS is used)
    pub solo_port: u16,
    /// also running on the US server (Blinkhash coins)
    pub us: bool,
}

pub const COINS: &[Coin] = &[
    // Blinkhash pools (us / de / au.miningcrypto.online)
    Coin { id: "abrs", symbol: "ABRS", name: "Aurora Borealis", algo: Algo::KawPow, net: PoolNet::Blinkhash, port: 17371, solo_port: 17381, us: true },
    Coin { id: "fpow", symbol: "FPOW", name: "FiloPOW", algo: Algo::KawPow, net: PoolNet::Blinkhash, port: 7771, solo_port: 7773, us: true },
    Coin { id: "slnt", symbol: "SLNT", name: "SealNet", algo: Algo::KawPow, net: PoolNet::Blinkhash, port: 18601, solo_port: 18611, us: true },
    Coin { id: "btq", symbol: "BTQ", name: "BitQube", algo: Algo::KawPow, net: PoolNet::Blinkhash, port: 17501, solo_port: 17511, us: true },
    Coin { id: "fren", symbol: "FREN", name: "Frencoin", algo: Algo::KawPow, net: PoolNet::Blinkhash, port: 4501, solo_port: 4601, us: true },
    Coin { id: "gael", symbol: "GAEL", name: "Gaelium", algo: Algo::KawPow, net: PoolNet::Blinkhash, port: 13637, solo_port: 13651, us: true },
    Coin { id: "nemb", symbol: "NEMB", name: "Nember", algo: Algo::EmberPow, net: PoolNet::Blinkhash, port: 17520, solo_port: 17525, us: true },
    Coin { id: "obd", symbol: "OBD", name: "ObiDoge", algo: Algo::MinotaurX, net: PoolNet::Blinkhash, port: 8881, solo_port: 8883, us: true },
    Coin { id: "ksh", symbol: "KSH", name: "Korsh", algo: Algo::YespowerKorsh, net: PoolNet::Blinkhash, port: 9781, solo_port: 9791, us: true },
    // Miningcore pools (pool.miningcrypto.online)
    Coin { id: "nxc", symbol: "NXC", name: "NoxCoin", algo: Algo::RandomX, net: PoolNet::MiningCore, port: 3075, solo_port: 3076, us: false },
    Coin { id: "qwc", symbol: "QWC", name: "QWC", algo: Algo::RandomX, net: PoolNet::MiningCore, port: 3078, solo_port: 0, us: false },
    Coin { id: "lkct", symbol: "LKCT", name: "Lajkto", algo: Algo::RandomX, net: PoolNet::MiningCore, port: 3093, solo_port: 3094, us: false },
    Coin { id: "fuc", symbol: "FUC", name: "BITFUC", algo: Algo::BitfucRandomX, net: PoolNet::MiningCore, port: 3073, solo_port: 3077, us: false },
    Coin { id: "kpow", symbol: "KPOW", name: "KpowBIT", algo: Algo::Ethash, net: PoolNet::MiningCore, port: 3091, solo_port: 0, us: false },
];

pub fn coin(id: &str) -> Option<&'static Coin> {
    let id = id.to_lowercase();
    COINS.iter().find(|c| c.id == id || c.symbol.eq_ignore_ascii_case(&id) || c.name.eq_ignore_ascii_case(&id))
}

/// Port on the coin's pool for PPLNS or SOLO, normal or "large / rental" difficulty.
pub fn pool_port(c: &Coin, solo: bool, large: bool) -> u16 {
    let base = if solo && c.solo_port != 0 { c.solo_port } else { c.port };
    if large && c.net == PoolNet::Blinkhash { base + 1 } else { base }
}

/// MiningCrypto Online pool for a coin: PPLNS or SOLO, normal or "large / rental" port.
pub fn default_pool(coin_id: &str, solo: bool, large: bool) -> Option<String> {
    let c = coin(coin_id)?;
    let host = if c.net == PoolNet::MiningCore { HOST_GLOBAL } else { HOST_EU };
    Some(format!("{host}:{}", pool_port(c, solo, large)))
}

/// Where to mine. All servers share one database, so balances and stats are the same either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    /// whichever answers fastest
    Auto,
    Eu,
    Us,
}

pub const HOST_EU: &str = "de.miningcrypto.online";
pub const HOST_US: &str = "us.miningcrypto.online";
pub const HOST_AU: &str = "au.miningcrypto.online";
pub const HOST_GLOBAL: &str = "pool.miningcrypto.online";

impl Region {
    pub fn parse(s: &str) -> Region {
        match s.to_lowercase().as_str() {
            "eu" | "europe" | "de" => Region::Eu,
            "us" | "usa" | "na" => Region::Us,
            _ => Region::Auto,
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            Region::Auto => "auto",
            Region::Eu => "eu",
            Region::Us => "us",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Region::Auto => "Auto (fastest)",
            Region::Eu => "EU",
            Region::Us => "US",
        }
    }
}

/// Round trip of a TCP connect to host:port, in milliseconds.
pub fn ping(host: &str, port: u16) -> Option<u32> {
    use std::net::{TcpStream, ToSocketAddrs};
    let addr = (host, port).to_socket_addrs().ok()?.next()?;
    let t = Instant::now();
    TcpStream::connect_timeout(&addr, Duration::from_secs(3)).ok()?;
    Some(t.elapsed().as_millis() as u32)
}

/// (EU ms, US ms) to this coin's pool port; None where it isn't reachable or doesn't run.
/// Miningcore coins have one global server: its time is returned as the first value.
pub fn ping_regions(coin_id: &str) -> (Option<u32>, Option<u32>) {
    let Some(c) = coin(coin_id) else { return (None, None) };
    let p = pool_port(c, false, false);
    if c.net == PoolNet::MiningCore {
        return (ping(HOST_GLOBAL, p), None);
    }
    let us = if c.us { std::thread::spawn(move || ping(HOST_US, p)) } else { std::thread::spawn(|| None) };
    let eu = ping(HOST_EU, p);
    (eu, us.join().unwrap_or(None))
}

/// MiningCrypto Online pools to use, best first: the chosen location, then the other one as a backup.
/// `pings` lets the caller pass measurements it already has (for Auto).
pub fn pool_list(coin_id: &str, solo: bool, large: bool, region: Region, pings: Option<(Option<u32>, Option<u32>)>) -> Vec<String> {
    let Some(c) = coin(coin_id) else { return vec![] };
    let port = pool_port(c, solo, large);
    if c.net == PoolNet::MiningCore {
        return vec![format!("{HOST_GLOBAL}:{port}")];
    }
    let eu = format!("{HOST_EU}:{port}");
    let us = format!("{HOST_US}:{port}");
    if !c.us {
        return vec![eu];
    }
    let us_first = match region {
        Region::Eu => false,
        Region::Us => true,
        Region::Auto => match pings.unwrap_or_else(|| ping_regions(coin_id)) {
            (Some(e), Some(u)) => u < e,
            (None, Some(_)) => true,
            _ => false,
        },
    };
    if us_first { vec![us, eu] } else { vec![eu, us] }
}

pub fn default_threads() -> usize {
    let cores = num_cpus::get();
    (if cores > 4 { cores - 1 } else { cores }).max(1)
}

#[derive(Clone, Debug)]
pub struct Config {
    pub algo: Algo,
    pub pools: Vec<String>,
    pub login: String,
    pub pass: String,
    pub threads: usize,
    pub light: bool,
    /// GPU indexes to use (empty = all)
    pub gpus: Vec<usize>,
}

/// Live numbers for display. Everything is safe to read from any thread.
pub struct Stats {
    pub accepted: AtomicU64,
    pub rejected: AtomicU64,
    pub height: AtomicU64,
    pub difficulty: AtomicU64,
    pub connected: AtomicBool,
    pub huge_pages: AtomicBool,
    pub pool: Mutex<String>,
    pub status: Mutex<String>,
    /// hashes per second over the last ~10 s
    pub hashrate: Mutex<f64>,
    /// one hashrate sample every 5 s, newest last (up to 30 minutes)
    pub history: Mutex<VecDeque<f64>>,
    /// per-device lines for the GPU backend, e.g. "GPU0 RTX 5060 Ti  31.2 MH/s  61C"
    pub devices: Mutex<Vec<String>>,
    /// share difficulty as the pool states it (set by backends whose difficulty isn't a whole number)
    pub diff_text: Mutex<String>,
    /// hottest GPU in °C (0 = unknown / not a GPU coin)
    pub gpu_temp: AtomicU64,
    /// processor temperature in °C (0 = not reported by this computer)
    pub cpu_temp: AtomicU64,
    /// A dev fee slice is running: shares and connections belong to the developer, not the user.
    pub fee: AtomicBool,
    /// When the connection last moved between the user's pool and the dev fee destination.
    pub switched: Mutex<Instant>,
    pub started: Instant,
}

impl Stats {
    pub fn new() -> Stats {
        Stats {
            accepted: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            height: AtomicU64::new(0),
            difficulty: AtomicU64::new(0),
            connected: AtomicBool::new(false),
            huge_pages: AtomicBool::new(false),
            pool: Mutex::new(String::new()),
            status: Mutex::new("connecting".into()),
            hashrate: Mutex::new(0.0),
            history: Mutex::new(VecDeque::new()),
            devices: Mutex::new(Vec::new()),
            diff_text: Mutex::new(String::new()),
            gpu_temp: AtomicU64::new(0),
            cpu_temp: AtomicU64::new(0),
            fee: AtomicBool::new(false),
            switched: Mutex::new(Instant::now() - Duration::from_secs(3600)),
            started: Instant::now(),
        }
    }

    pub fn set_status(&self, s: &str) {
        *self.status.lock().unwrap() = s.to_string();
    }

    /// Common handling of connection and share events.
    pub fn pool_event(&self, ev: Event, log: &Log) {
        match ev {
            Event::Connected(p) => {
                self.connected.store(true, Ordering::SeqCst);
                if self.fee.load(Ordering::SeqCst) {
                    log(&format!("dev fee: connected to {p}"));
                } else {
                    *self.pool.lock().unwrap() = p.clone();
                    log(&format!("connected to {p}"));
                }
            }
            // shares found during a dev fee slice are the developer's: keep them out of the user's totals
            // a share found just before a switch belongs to the previous connection; its rejection is not the user's
            Event::Rejected(_) if self.switched.lock().unwrap().elapsed() < Duration::from_secs(8) => {}
            Event::Accepted if self.fee.load(Ordering::SeqCst) => log("dev fee: share accepted"),
            Event::Rejected(e) if self.fee.load(Ordering::SeqCst) => log(&format!("dev fee: share rejected: {e}")),
            Event::Disconnected(e) => {
                self.connected.store(false, Ordering::SeqCst);
                self.set_status("reconnecting");
                log(&format!("connection lost ({e}), retrying in 5s"));
            }
            Event::Accepted => {
                let a = self.accepted.fetch_add(1, Ordering::Relaxed) + 1;
                let r = self.rejected.load(Ordering::Relaxed);
                log(&format!("share accepted  ({a}/{})", a + r));
            }
            Event::Rejected(e) => {
                self.rejected.fetch_add(1, Ordering::Relaxed);
                log(&format!("share rejected: {e}"));
            }
            Event::NewJob(_) => {}
        }
    }
}

/// A running algorithm backend.
pub trait Backend: Send {
    fn stop(&mut self);
}

/// Measure the hashrate from a hash counter every 0.5 s until `stop` is set.
pub fn spawn_meter(stats: Arc<Stats>, stop: Arc<AtomicBool>, total: Arc<dyn Fn() -> u64 + Send + Sync>) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let mut window: VecDeque<(Instant, u64)> = VecDeque::new();
        let mut last_sample = Instant::now();
        while !stop.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(500));
            let now = Instant::now();
            let t = total();
            window.push_back((now, t));
            while window.len() > 2 && now.duration_since(window[0].0) > Duration::from_secs(10) {
                window.pop_front();
            }
            let (t0, h0) = window[0];
            let dt = now.duration_since(t0).as_secs_f64();
            let rate = if dt > 0.5 { t.saturating_sub(h0) as f64 / dt } else { 0.0 };
            *stats.hashrate.lock().unwrap() = rate;
            if last_sample.elapsed() >= Duration::from_secs(5) {
                last_sample = now;
                let mut h = stats.history.lock().unwrap();
                h.push_back(rate);
                while h.len() > 360 {
                    h.pop_front();
                }
            }
        }
    })
}

/// A running miner. Call `stop()` (or drop it) to shut everything down and free memory.
pub struct Engine {
    backend: Option<Box<dyn Backend>>,
    pub stats: Arc<Stats>,
    report: Arc<AtomicBool>,
}

impl Engine {
    pub fn start(cfg: Config, log: Log) -> Engine {
        let stats = Arc::new(Stats::new());
        let route = crate::fee::Route::new(&cfg);
        log(&crate::fee::notice(&cfg));
        let backend = match cfg.algo {
            Algo::RandomX => crate::rxminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::BitfucRandomX => crate::fucminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::KawPow | Algo::EmberPow | Algo::Ethash => crate::gpu::start(&cfg, route.clone(), stats.clone(), log.clone()),
            Algo::MinotaurX | Algo::YespowerKorsh => crate::btcminer::start(&cfg, route.clone(), stats.clone(), log.clone()),
        };
        // a speed line in the log once a minute
        let report = Arc::new(AtomicBool::new(false));
        {
            let (st, stop, lg) = (stats.clone(), report.clone(), log.clone());
            std::thread::spawn(move || {
                let mut n = 0;
                let mut hot = false;
                while !stop.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_secs(1));
                    n += 1;
                    if n % 3 == 1 {
                        let c = crate::cputemp::read().map(|c| c.round() as u64).unwrap_or(0);
                        st.cpu_temp.store(c, Ordering::Relaxed);
                        if c >= 95 && !hot {
                            lg(&format!("the processor is running hot ({c}C) - check its cooler"));
                        }
                        hot = c >= 90;
                    }
                    if n % 60 == 0 {
                        let mut temps = String::new();
                        let (c, g) = (st.cpu_temp.load(Ordering::Relaxed), st.gpu_temp.load(Ordering::Relaxed));
                        if c > 0 {
                            temps += &format!("  CPU {c}C");
                        }
                        if g > 0 {
                            temps += &format!("  GPU {g}C");
                        }
                        lg(&format!("speed {}  accepted {}  rejected {}{temps}", hr(*st.hashrate.lock().unwrap()),
                            st.accepted.load(Ordering::Relaxed), st.rejected.load(Ordering::Relaxed)));
                        for d in st.devices.lock().unwrap().iter() {
                            lg(&format!("  {d}"));
                        }
                    }
                }
            });
        }
        crate::fee::spawn(route, stats.clone(), report.clone(), log.clone());
        Engine { backend: Some(backend), stats, report }
    }

    /// Stop mining, disconnect and release memory.
    pub fn stop(&mut self) {
        self.report.store(true, Ordering::SeqCst);
        if let Some(mut b) = self.backend.take() {
            b.stop();
        }
        self.stats.connected.store(false, Ordering::SeqCst);
        *self.stats.hashrate.lock().unwrap() = 0.0;
        self.stats.set_status("stopped");
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if self.backend.is_some() {
            self.stop();
        }
    }
}

pub fn hr(h: f64) -> String {
    if h >= 1e15 {
        format!("{:.2} PH/s", h / 1e15)
    } else if h >= 1e12 {
        format!("{:.2} TH/s", h / 1e12)
    } else if h >= 1e9 {
        format!("{:.2} GH/s", h / 1e9)
    } else if h >= 1e6 {
        format!("{:.2} MH/s", h / 1e6)
    } else if h >= 1000.0 {
        format!("{:.2} kH/s", h / 1000.0)
    } else {
        format!("{h:.1} H/s")
    }
}

pub fn timestamp() -> String {
    chrono::Local::now().format("%H:%M:%S").to_string()
}

#[cfg(test)]
mod port_tests {
    use super::*;

    /// The ports the MiningCrypto Online servers listen on (PPLNS, SOLO, high difficulty +1 on Blinkhash).
    #[test]
    fn ports_match_the_pools() {
        let want = [("abrs", 17371, 17381), ("fpow", 7771, 7773), ("slnt", 18601, 18611), ("btq", 17501, 17511),
            ("fren", 4501, 4601), ("gael", 13637, 13651), ("nemb", 17520, 17525), ("obd", 8881, 8883),
            ("ksh", 9781, 9791), ("nxc", 3075, 3076), ("qwc", 3078, 0), ("lkct", 3093, 3094),
            ("fuc", 3073, 3077), ("kpow", 3091, 0)];
        for (id, port, solo) in want {
            let c = coin(id).unwrap();
            assert_eq!((c.port, c.solo_port), (port, solo), "{id}");
        }
    }

    #[test]
    fn no_two_pools_share_a_port() {
        let mut seen = std::collections::HashMap::new();
        for c in COINS.iter() {
            let mut ports = vec![c.port];
            if c.solo_port != 0 { ports.push(c.solo_port); }
            if c.net == PoolNet::Blinkhash {
                ports.push(c.port + 1);
                if c.solo_port != 0 { ports.push(c.solo_port + 1); }
            }
            for p in ports {
                if let Some(other) = seen.insert(p, c.id) {
                    panic!("port {p} used by both {other} and {}", c.id);
                }
            }
        }
    }
}
