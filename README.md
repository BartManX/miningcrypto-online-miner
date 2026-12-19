# MiningCrypto Online Miner

One miner for CPU and GPU coins, made for [miningcrypto.online](https://miningcrypto.online) and written in Rust.
Windows desktop app plus the `mcominer` command line for Windows and Linux.

**0% dev fee on MiningCrypto Online pools.**

[Download the latest release](https://github.com/BartManX/miningcrypto-online-miner/releases/latest) ·
[Website](https://miningcrypto.online) · [Discord](https://discord.gg/BvaXAuSDkm)

## Coins

Coins with a MiningCrypto Online pool:

| Coin | Algorithm | Hardware | Pool |
| --- | --- | --- | --- |
| Aurora Borealis (ABRS) | KawPoW | GPU | Blinkhash: US, EU, AU |
| FiloPOW (FPOW) | KawPoW | GPU | Blinkhash: US, EU, AU |
| SealNet (SLNT) | KawPoW | GPU | Blinkhash: US, EU, AU |
| BitQube (BTQ) | KawPoW | GPU | Blinkhash: US, EU, AU |
| Frencoin (FREN) | KawPoW | GPU | Blinkhash: US, EU, AU |
| Gaelium (GAEL) | KawPoW | GPU | Blinkhash: US, EU, AU |
| Nember (NEMB) | EmberPow | GPU | Blinkhash: US, EU, AU |
| KpowBIT (KPOW) | Ethash | GPU | Miningcore: global (pool.miningcrypto.online) |
| ObiDoge (OBD) | MinotaurX | CPU | Blinkhash: US, EU, AU |
| Korsh (KSH) | Yespower Korsh | CPU | Blinkhash: US, EU, AU |
| NoxCoin (NXC) | RandomX | CPU | Miningcore: global (pool.miningcrypto.online) |
| QWC | RandomX | CPU | Miningcore: global (pool.miningcrypto.online) |
| Lajkto (LKCT) | RandomX | CPU | Miningcore: global (pool.miningcrypto.online) |
| BITFUC (FUC) | BitfucRandomX | CPU | Miningcore: global (pool.miningcrypto.online) |

The miner computes only these algorithms. Old algorithms that MiningCrypto Online pools do not support were removed.
The pools also run Ghostrider (YERB), SHA-256d and the Korsh SHA-256d / X11 variants; this miner does not compute them yet.
Ghostrider is not in this version: its hash needs 15 core hashes and six CryptoNight variants, which is a separate backend.

GPU coins need the normal NVIDIA or AMD graphics driver (it includes OpenCL).

## Dev fee

- MiningCrypto Online pools: **none**.
- Any other pool: 1.5% of the time (90 seconds in every 100 minutes, the first after 15 minutes).
  The log shows when the dev fee starts and ends, and shares found in that time are not counted in your totals.

## Features

- Desktop app: pick a coin, paste your wallet, press Start. Settings are remembered.
- Picks the right MiningCrypto Online pool and port for you; SOLO or PPLNS.
- Region: auto (fastest), US (us.miningcrypto.online) or EU (de.miningcrypto.online), with the other server as backup.
- Per-GPU speed, temperature, fan and power, plus the processor temperature.
- Huge pages for RandomX (about 10-20% faster).
- Mines on other pools too: choose the algorithm and fill in pool, wallet and password.

## Command line

```
mhminer --coin abrs --wallet YOUR_ABRS_ADDRESS --worker rig1
mhminer --coin nxc --wallet YOUR_NXC_ADDRESS --worker rig1 --solo
mhminer --coin ksh --wallet YOUR_KSH_ADDRESS --worker rig1
mhminer --coin obd --wallet YOUR_OBD_ADDRESS --worker rig1
mhminer --coin fuc --wallet YOUR_FUC_ADDRESS --worker rig1
mhminer --coin abrs --bench 20        # KawPoW speed test
mhminer --coin nemb --bench 20        # EmberPow speed test
mhminer --coin nxc --bench 20         # RandomX CPU speed test
mhminer --coin ksh --bench 20         # Yespower Korsh CPU speed test
```

| Option | Meaning |
| --- | --- |
| `--coin X` | abrs, fpow, slnt, btq, fren, gael (KawPoW), nemb (EmberPow), kpow (Ethash), obd (MinotaurX), ksh (Yespower Korsh), nxc, qwc, lkct (RandomX), fuc (BitfucRandomX) |
| `--solo` | mine SOLO instead of PPLNS |
| `--region X` | auto, us or eu (default auto) |
| `--large` | high-difficulty port for big rigs and rentals |
| `--threads N` | CPU threads (CPU coins) |
| `--gpu N` | graphics card to use (repeat for more) |
| `--pool HOST:PORT` | another pool (`stratum+ssl://HOST:PORT` for SSL) |
| `--user` / `--pass` | login and password for other pools |

Windows Defender may warn about a crypto miner; that is expected for an unsigned miner.

## Build

Rust 1.85+, CMake and a C++ compiler:

```
cargo build --release
```

Windows .exe from Linux (mingw-w64):

```
mkdir -p win-static && cp $(x86_64-w64-mingw32-g++ -print-file-name=libstdc++.a) win-static/libstdc++.dll.a
cargo build --release --target x86_64-pc-windows-gnu
```

RandomX uses the official reference library by tevador (BSD-3-Clause) through the `randomx-rs` crate.
BitfucRandomX uses the same library with the fixed BITFUC key `SHA256("BITFUC RandomX key v1")` over Bitcoin-style stratum.
MinotaurX (ObiDoge) is built from the MIT code of AvianNetwork/minotaurx_hash (native/sph/minotaurx.c and sphlib by Thomas Pornin, Projet RNRT SAPHIR, MIT).
Yespower Korsh and the MinotaurX Yespower leaf use the Yespower 1.0 code from Korsh Core (Openwall, BSD-2) in native/yespower; Korsh uses N=256, r=8 (Korsh Core's yespower-opt.c has the lowered limit for N=256).
EmberPow (Nember) is KawPoW with the "NEMBER-EMBERPOW" padding, a seed chain starting at keccak256("Nember") and fixed epoch-192 DAG sizes; the CPU reference is in src/gpu/progpow.rs and is tested against the block-1 vector from the EmberPow specification.
Ethash (KPOW) uses the search kernel in src/gpu/kernel.rs and the CPU reference in src/gpu/ethash.rs.
The GPU kernels for KawPoW and EmberPow are in kernels/ (generated from src/gpu/kernel.rs).

## License

GNU General Public License v3 (see LICENSE). The miner includes the ExchangeCoin project's Equihash solver, which is GPLv3, so from version 2.19.0 the whole program is distributed under that license. The parts listed above keep their own notices (BSD-3-Clause, MIT, CC0).
