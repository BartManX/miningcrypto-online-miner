//! Temporary live probe: Nember handshake + real EmberPow share; KPOW handshake + submit.
use mhminer::engine::{Algo, Config};
use mhminer::fee::Route;
use mhminer::gpu::pool::{GpuJob, PoolClient, PoolMsg, Proto};
use mhminer::gpu::{ethash, progpow};
use mhminer::stratum::Event;
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn ev(e: Event) -> String {
    match e {
        Event::Connected(s) => format!("connected {s}"),
        Event::Disconnected(s) => format!("disconnected {s}"),
        Event::NewJob(_) => "new job".into(),
        Event::Accepted => "ACCEPTED".into(),
        Event::Rejected(s) => format!("REJECTED {s}"),
    }
}

fn start(name: &str, algo: Algo, proto: Proto, pool: &str, login: &str) -> (PoolClient, mpsc::Receiver<PoolMsg>) {
    let cfg = Config { algo, pools: vec![pool.into()], login: login.into(), pass: "x".into(), threads: 1, light: false, gpus: vec![] };
    let route = Route::new(&cfg);
    let c = PoolClient::new(proto);
    let (tx, rx) = mpsc::channel();
    let c2 = c.clone();
    std::thread::spawn(move || c2.run(route, tx));
    println!("[{name}] connecting to {pool} as {login}");
    (c, rx)
}

fn next_job(name: &str, rx: &mpsc::Receiver<PoolMsg>, secs: u64) -> Option<GpuJob> {
    let end = Instant::now() + Duration::from_secs(secs);
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            println!("[{name}] TIMEOUT waiting for job");
            return None;
        }
        match rx.recv_timeout(left) {
            Ok(PoolMsg::Ev(e)) => println!("[{name}] event: {}", ev(e)),
            Ok(PoolMsg::Job(j)) => return Some(j),
            Err(_) => {
                println!("[{name}] TIMEOUT waiting for job");
                return None;
            }
        }
    }
}

fn wait_reply(name: &str, rx: &mpsc::Receiver<PoolMsg>, secs: u64) -> bool {
    let end = Instant::now() + Duration::from_secs(secs);
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            println!("[{name}] no reply to submit in {secs}s");
            return false;
        }
        match rx.recv_timeout(left) {
            Ok(PoolMsg::Ev(e @ Event::Accepted)) | Ok(PoolMsg::Ev(e @ Event::Rejected(_))) => {
                println!("[{name}] submit reply: {}", ev(e));
                return true;
            }
            Ok(PoolMsg::Ev(e)) => println!("[{name}] event: {}", ev(e)),
            Ok(PoolMsg::Job(_)) => {}
            Err(_) => {
                println!("[{name}] no reply to submit in {secs}s");
                return false;
            }
        }
    }
}

fn prefix_nonce(prefix: &[u8], ctr: u64) -> u64 {
    let p = prefix.len().min(8);
    let mut b = [0u8; 8];
    b[..p].copy_from_slice(&prefix[..p]);
    let hi = u64::from_be_bytes(b);
    if p == 8 {
        return hi;
    }
    let mask = (1u64 << (64 - 8 * p)) - 1;
    hi | (ctr & mask)
}

fn main() {
    // Nember: EmberPow through the KawPoW-style stratum client.
    let (c, rx) = start("nemb", Algo::EmberPow, Proto::Stratum, "de.miningcrypto.online:17520", "NdENb4caVPq5nqhqssnLFrmhUGMKQToFz6.live1");
    if let Some(job) = next_job("nemb", &rx, 45) {
        println!("[nemb] job id={} height={} header={} seed={} target={} prefix={}", job.id, job.height, hex::encode(job.header), hex::encode(job.seed), hex::encode(job.target), hex::encode(&job.nonce_prefix));
        println!("[nemb] pool share diff from target: {}", job.difficulty(false));
        let epoch = progpow::epoch_of_seed(&progpow::EMBERPOW, &job.seed);
        println!("[nemb] epoch_of_seed={epoch:?} expected_seed_epoch0={} expected_seed_epoch1={}", hex::encode(progpow::seed_hash_for(&progpow::EMBERPOW, 0)), hex::encode(progpow::seed_hash_for(&progpow::EMBERPOW, 1)));
        if let Some(epoch) = epoch {
            let t = Instant::now();
            let light = progpow::Light::new(progpow::EMBERPOW, epoch);
            println!("[nemb] light cache epoch {epoch} built in {:?}", t.elapsed());
            let nonce = prefix_nonce(&job.nonce_prefix, 0x1234);
            let (fin, mix) = progpow::hash(&light, job.height, &job.header, nonce);
            println!("[nemb] nonce=0x{nonce:016x} final={} mix={}", hex::encode(fin), hex::encode(mix));
            c.submit(&job, nonce, &mix);
            wait_reply("nemb", &rx, 20);
        }
    }

    // KPOW: Ethash through the EthereumStratum/1.0.0 client (Miningcore).
    let (c, rx) = start("kpow", Algo::Ethash, Proto::EthStratum, "pool.miningcrypto.online:3091", "0x7721Ee93E24aAAb38CE476Bf41f040EbAb074b54.live1");
    if let Some(job) = next_job("kpow", &rx, 45) {
        println!("[kpow] job id={} height={} header={} seed={} target={} prefix={}", job.id, job.height, hex::encode(job.header), hex::encode(job.seed), hex::encode(job.target), hex::encode(&job.nonce_prefix));
        println!("[kpow] pool share diff from target: {}", job.difficulty(false));
        println!("[kpow] epoch_of_seed={:?} standard_epoch={}", ethash::epoch_of_seed(&job.seed), ethash::epoch_of_seed(&job.seed).unwrap_or(0));
        let nonce = prefix_nonce(&job.nonce_prefix, 0x77);
        let mix = [0u8; 32];
        println!("[kpow] submitting nonce=0x{nonce:016x} prefix={} (fake mix)", hex::encode(&job.nonce_prefix));
        c.submit(&job, nonce, &mix);
        wait_reply("kpow", &rx, 20);
    }
}
