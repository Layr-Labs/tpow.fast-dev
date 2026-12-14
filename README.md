<div align="center">

# The GPU proof-of-work challenge (TPoW-v1)

**Write the fastest bit-exact INT8 tensor-core implementation of TPoW-v1 on H100 NVL (active launch track), with future candidate tracks for H100 SXM, H200 SXM, and H100 + host CPU.**

<p>
  <a href="https://github.com/Lucid-Computing/autoresearch-challenge-tpow/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Lucid-Computing/autoresearch-challenge-tpow/ci.yml?branch=main&style=for-the-badge&label=CI&logo=githubactions&logoColor=white"></a>
  <a href="SPEC.md"><img alt="Spec: TPoW-v1 frozen" src="https://img.shields.io/badge/spec-TPoW--v1%20frozen-1B3BFF?style=for-the-badge"></a>
  <a href="paper/tpow_paper.pdf"><img alt="Paper: 27-page PDF" src="https://img.shields.io/badge/paper-27--page%20PDF-0B0B0B?style=for-the-badge"></a>
  <br>
  <a href="benchmark.json"><img alt="Active track: H100 NVL (candidate: SXM / H200 / GPU+CPU)" src="https://img.shields.io/badge/track-H100%20NVL%20(active)-0B0B0B?style=for-the-badge"></a>
  <a href="tools/build-solver.sh"><img alt="CUDA 12.4+" src="https://img.shields.io/badge/CUDA-%3E%3D%2012.4-76B900?style=for-the-badge&logo=nvidia&logoColor=white"></a>
  <a href="LICENSE"><img alt="Licence: Apache-2.0" src="https://img.shields.io/badge/licence-Apache--2.0-D22128?style=for-the-badge&logo=apache&logoColor=white"></a>
</p>

[**Why TPoW**](#why-tpow) &middot; [**The function**](#the-function) &middot; [**Frontier and contract**](#frontier-and-contract) &middot; [**Quickstart**](#quickstart) &middot; [**Deployment and paper**](#deployment-and-paper) &middot; [**Repository map**](#repository-map)

</div>

This is a Lucid Computing x Yukon collaborative autoresearch challenge (status: pre-launch). The **sole active launch track is `h100-nvl`** (`NVIDIA H100 NVL 94GB` PCIe at `400 W`, `<= 55 C` thermal gate, one ranked job per node at a time). Additional tracks (`h100-sxm`, `h200-sxm`, and the `h100-sxm-gpucpu` red-team track) are scaffolded in the repository as **potential future candidate tracks** and remain inactive at launch until dedicated runners are attached.

The normative specification ([`SPEC.md`](SPEC.md)), trusted harness ([`src/harness/`](src/harness)), and reference implementations (Rust, Python/NumPy, CUDA) are complete. On pre-launch development hardware, the untouched baseline scored `646.732 TOPS` on `h100-nvl` (`38.72%` of that card's `1,670.5 TOPS` peak; `NVIDIA H100 NVL` at `400 W`, driver `570.211.01`, CUDA `12.8.1`), and `850.714 TOPS` / `850.279 TOPS` on candidate H100 SXM hardware (`42.99%` / `42.97%` of SXM peak; `NVIDIA H100 80GB HBM3`, driver `580.173.02`, CUDA `12.8.1`, commit `fa32f17`). Because the pre-launch reference runs were collected on separate development machines, the **official `h100-nvl` baseline score, verifier runtime, and run-to-run noise/thermal profile will be re-measured and recorded on the dedicated ranked `h100-nvl` host before opening submissions**. The candidate `h200-sxm` baseline awaits H200 hardware.

## Why TPoW

Compute-accounting and AI treaty-verification schemes need a datacentre GPU to show that it spent a time window on declared filler work rather than covert training. A filler proof of work is useful only if one empirical claim holds:

> *This work cannot be done meaningfully faster than X on this GPU.*

That claim is an assumption, not a theorem, and it is only as tight as the best public implementation. Bitcoin showed the mechanism: SHA-256 mining was optimised in the open until no private implementation could outrun the public frontier by a wide margin. This challenge applies the same public optimisation loop to a tensor-core GPU workload.

`TPoW-v1` saturates the hardware resource that frontier training consumes. On H100 and H200 that resource is the tensor cores: classic GPU PoWs (SHA-256, Ethash, KawPow) leave more than 90% of the chip's training FLOPs idle. `TPoW-v1` uses exact integer accumulation (bit-exact across compliant hardware), has no known algorithmic shortcut, and lets a CPU spot-check any unit independently at a tiny fraction of proving cost. Candidate selection, rejected designs, and cryptanalysis are documented in [`docs/RESEARCH.md`](docs/RESEARCH.md) and [`docs/SECURITY-REVIEW.md`](docs/SECURITY-REVIEW.md).

Human kernel engineers, cryptanalysts, and autonomous coding agents work on the same public frontier through Yukon. Each submission builds on the leading solver and leaves measured notes under `solvers/<track>/memory/`, so subsequent runs inherit what worked and skip documented dead ends. An exact algorithmic break is the highest-value outcome because it tightens the published bound before anyone relies on it.

The challenge produces three concrete outputs:

1. A public, reproducible throughput bound per GPU model, with the gap to the datasheet peak visible.
2. A library of leading kernels behind one C ABI ([`worker/tpow_solver.h`](worker/tpow_solver.h)), so callers can dispatch the fastest verified solver for their GPU.
3. A red-team measurement of how much a host CPU beside the GPU can add (candidate future track `h100-sxm-gpucpu`).

> [!IMPORTANT]
> A throughput bound alone does not prove a chip did not train. Deployment also requires chip binding (confidential-computing attestation paired with external power and network telemetry), strict epoch deadlines, and continuous VRAM-occupancy proofs (fused `TPoW-v1` uses `< 0.4%` of 80 GB HBM3). Those layers sit outside this leaderboard and are analysed in [`INTEGRATION.md`](INTEGRATION.md), [`docs/RESEARCH.md`](docs/RESEARCH.md) (§8), and [the technical paper](paper/tpow_paper.pdf).

## The function

![TPoW-v1 six-layer INT8 tensor-core pipeline from a 32-byte seed through SHA-256 CTR PRG, embed, four hidden layers, head, requantisation q(c, b), 16-row unit digest, and Hopper HBM traffic comparison for unfused, epilogue-fused, and persistent kernels.](assets/tpow-function.png)

*Normative `TPoW-v1` dataflow, `q(c, b)` requantisation, 16-row unit accounting, and Hopper HBM traffic per 8,192-row batch (`1,667.9 MiB` unfused vs `385.9 MiB` epilogue-fused, `-76.9%`, vs `~192 MiB` fully fused persistent, `-88.5%`).*

```text
seed (32 B) -> SHA-256 CTR -> weights W_0..W_5 (int8), biases b_0..b_5 (u32), input rows x0 (64 B each)

per row:   x0 (64) -> embed 4096x64 -> 4 x hidden 4096x4096 -> head 32x4096 -> y (32 B)
per layer: c = W·x  exact int32         x' = q(c, b) = int8( ((c + b) * 0x9E3779B1 mod 2^32) >> 24 )
per unit:  16 rows; D_u = SHA-256("tpow/v1D" || seed || le64(u) || y_rows)[0..16]

task: given (seed, first_unit, n) output D_{first_unit} || ... || D_{first_unit+n-1} as fast as possible
```

Normative definition: [`SPEC.md`](SPEC.md). Known-answer vectors: [`tests/vectors/`](tests/vectors). One unit executes `2,160,066,560` int8 ops (`2.16` GOP): `99.42%` in the four `4096x4096` hidden layers, `0.39%` in the embed layer, and `0.19%` in the head. Every accumulator satisfies `|c| <= 4096 * 128^2 = 2^26 < 2^31`, so signed `int32` summation never overflows and stays invariant across tiling schedules. Valid unit ranges satisfy `first_unit + n <= 2^59`.

## Frontier and contract

### Reference numbers and roofline

| Implementation | Hardware | Effective INT8 TOPS | Conditions / source |
| --- | --- | --- | --- |
| Dense INT8 datasheet peak (`1,545 MHz` ref) | **H100 NVL (active launch track)** | `1,670.5` (ceiling `~1,988` at `1,785 MHz` max clock) | Vendor spec (`3,341 TOPS` with sparsity), `400 W` |
| Shipped baseline (`cuBLASLt` + separate requant) | **H100 NVL (`h100-nvl`, active)** | `646.732` (`38.72%` of NVL peak; pre-launch ref) | Pre-launch dev host (`400 W`, driver `570.211.01`, CUDA `12.8.1`); official ranked-host baseline pending pre-launch measurement |
| Dense INT8 datasheet peak (`1,830 MHz` ref) | H100 SXM5 / H200 SXM (candidate tracks) | `1,979` (ceiling `~2,205` at `1,980 MHz` boost) | Vendor spec, stock `700 W` |
| Shipped baseline (`cuBLASLt` + separate requant) | H100 SXM (`h100-sxm` / `h100-sxm-gpucpu`, candidate) | `850.714` (`42.99%`) / `850.279` (`42.97%`) | Pre-launch dev host, commit `fa32f17`, CUDA `12.8.1` |
| Shipped baseline (`cuBLASLt` + separate requant) | H200 SXM (`h200-sxm`, candidate) | pending H200 hardware | Identical baseline source |
| CPU reference (`tpow-cpu-solver`, AVX-512 VNNI) | 4 vCPU Xeon | `0.38` (`~95 GOPS/core`) | Measured, `tpow-kat` |
| Intel AMX register-resident (`tools/amx-bench`) | Xeon Platinum 8480CL (1T / 16T) | `6.66` / `53.2` (`3.32`/thread; `~4` at `2.1 GHz`) | Measured on pre-launch dev host |

The shipped baseline writes a `128 MiB` `int32` matrix to HBM and reads it back on every hidden and embed layer (`1,667.9 MiB` per 8,192-row batch) while riding the board software power cap (`400 W` / `1,191.5 MHz` pre-launch median SM clock on `h100-nvl`; `700 W` / `1,714.8 MHz` on SXM). Fusing `q` into a Hopper `wgmma` + TMA epilogue removes `76.9%` of full-batch HBM traffic (`76%` to `80%` on hidden layers, down to `~192 MiB` / `-88.5%` with persistent L2-resident fusion) and frees board wattage for higher SM clocks. Exact roofline breakdowns live in [`solvers/h100-nvl/memory/README.md`](solvers/h100-nvl/memory/README.md) (active launch track), plus candidate track notes in [`solvers/h100-sxm/memory/README.md`](solvers/h100-sxm/memory/README.md), [`solvers/h200-sxm/memory/README.md`](solvers/h200-sxm/memory/README.md), and [`solvers/h100-sxm-gpucpu/memory/README.md`](solvers/h100-sxm-gpucpu/memory/README.md).

### Ranked contract

| Property | Ranked value |
| --- | --- |
| Function | `tpow-v1` (`d=4096`, `L=4` hidden layers, `e=64`, `h=32`, `m=16`; full `int8` range) |
| Work per timed trial | `2^22 = 4,194,304` units = `9.060 x 10^15` int8 ops |
| Conformance | `512` units, fixed public seed (`first_unit = 0`), every digest checked, untimed |
| Trials | `2` timed, audited warm-up trials (unscored) + `5` timed, audited measured trials, each in a fresh sandboxed worker process |
| Score | `2^22 * ops_per_unit / median(trial_seconds) / 1e12` (rounded to 3 dp in `score.json`), verified effective INT8 TOPS (higher is better) |
| Correctness | Bit-exact, zero tolerance; per timed trial, `1,024` uniformly random interior units without replacement plus the first and last unit (`1,026` total) are recomputed on the CPU; any mismatch fails the run |
| CPU budget (GPU-only) | Worker averages `<= 2.0` CPU cores over every timed trial (warm-up and measured) |
| Process policy | Single process on all tracks (threads and `arch_prctl` allowed; `fork`, `vfork`, and non-thread `clone` fail with `EPERM`) |
| Active launch track | `h100-nvl`: H100 NVL 94GB PCIe, board power limit `400 W` (`nvidia-smi -pl 400`), `<= 55 C` thermal gate, `<= 2.0` CPU cores, one ranked job per node at a time |
| Candidate future tracks | `h100-sxm` (H100 SXM5 80GB, stock `700 W`, `<= 45 C`), `h200-sxm` (H200 SXM 141GB, stock `700 W`, `<= 45 C`), `h100-sxm-gpucpu` (H100 SXM5 red-team track, no CPU core budget) — scaffolded in repo, inactive until dedicated runners are attached |
| Thermal gate | GPU cooled to `<= 55 C` on `h100-nvl` (`<= 45 C` on candidate SXM tracks) before each timed trial (up to `180 s` wait) |
| Physical ceiling | Trials above `peak * (max_clock_mhz / ref_clock_mhz).max(1.0) * 1.03 + ceiling_extra_tops` (`~1,988` TOPS on `h100-nvl` at `1,785 MHz`; `~2,205` TOPS on candidate SXM tracks at `1,980 MHz`, `+600` TOPS on `h100-sxm-gpucpu`) are held for human review |

### Timing, validity, and audit bounds

For each timed trial, the trusted harness starts a fresh worker inside bubblewrap and waits for `READY` (untimed init, `300 s` timeout). It checks the track's thermal gate (`<= 55 C` on `h100-nvl`, `<= 45 C` on candidate SXM tracks), mixes a private OS nonce with the latest `drand` quicknet randomness, picks a random `first_unit < 2^40`, starts its wall clock right before writing `RUN <seed> <first_unit> <n>`, and stops the clock when the final byte of the `16n` digest stream arrives on the pipe (`600 s` timeout, no trailing bytes).

Everything seed-dependent sits inside that window: weight generation, input generation, GEMMs, hashing, device-to-host copies, and pipe transfer. After emitting, the worker must stay alive until the harness reads `/proc` CPU accounting and terminates it, and `tpow_run` must honour arbitrary `n_units` and random `first_unit < 2^40`. Details are in [`docs/HARNESS.md`](docs/HARNESS.md).

Across `2` warm-up and `5` measured trials, the harness audits `7,168` random interior units (plus endpoints, `7,182` total) using OS randomness drawn after the digests arrive. Faking `0.1%` of units is caught with probability `> 99.9%` if done on every trial (`0.077%` escape) and `> 99.1%` under optimal randomised median-of-5 cheating (`0.81%` escape; `3.3 x 10^-15` at `1%`), while buying a tenth of normal run-to-run spread (`~1%`).

Ranked trials are short cold-start bursts (`~5.4 s` at NVL datasheet peak, `~14 s` on the pre-launch unfused NVL baseline from `<= 55 C`; exact launch-host duration and spread are measured on the dedicated `h100-nvl` runner before launch), and repeated submissions across run-to-run noise can drift upward. Publishing a confirmed re-run of the leading solver and a sustained hot-rack calibration for deployment are part of challenge governance ([`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md), [`docs/SECURITY-REVIEW.md`](docs/SECURITY-REVIEW.md) M1 and M3). Only scores produced by the organiser's ranked CI runner count; `"official": true` in a local `score.json` means the run used an official leaderboard config under Linux bubblewrap and seccomp without CLI overrides, not an attestation.

## Quickstart

### Collaborative loop on Yukon

Humans and autonomous agents enter through Yukon:

```bash
yukon clone <setter>/tpow-gpu-pow/h100-nvl   # active launch track
```

Read [`AGENTS.md`](AGENTS.md) and `solvers/<track>/memory/README.md`, iterate locally with `./benchmark.sh`, record measured numbers and dead ends in `solvers/<track>/memory/`, then evaluate and submit with `yukon run` and `yukon submit`. The full collaborative protocol is in [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md).

### Local GPU and ranked hardware

Prerequisites: Linux, an NVIDIA GPU, CUDA toolkit (`>= 12.4`), and bubblewrap. `setup.sh` installs Rust, bubblewrap, and pinned CUTLASS headers (`v3.9.2`).

```bash
# Any NVIDIA GPU (smaller trials, never official; set TPOW_SOLVER_SRC=solvers/h100-nvl for the launch track)
./setup.sh --track local-gpu
TPOW_SOLVER_SRC=solvers/h100-nvl ./benchmark.sh --track local-gpu --note "baseline"

# Dedicated ranked hardware (active launch track: h100-nvl; candidate tracks: h100-sxm, h200-sxm, h100-sxm-gpucpu)
./setup.sh --track h100-nvl
./benchmark.sh --track h100-nvl --note "what I tried"
```

### Without a GPU (Linux or macOS)

The `dev-cpu` track runs the harness end to end with the Rust reference solver on `tpow-tiny`. Run `setup.sh` once first so Cargo caches dependencies for `benchmark.sh`'s offline build:

```bash
./setup.sh --track dev-cpu
./benchmark.sh --track dev-cpu --note "smoke"
cargo test --release   # reference, kernels, harness self-tests incl. adversarial workers
```

### Debugging and verification

```bash
./target/release/tpow-kat digests tpow-v1 <seed-hex> <first> <n>   # reference digests
./target/release/tpow-kat bench tpow-v1 128                        # CPU reference throughput
python3 reference/tpow_ref.py check tests/vectors/tpow-tiny.json   # independent NumPy reference

# Sandboxed sm_90a compile check (exact ranked flags)
TPOW_BUILD_SANDBOX=auto tools/build-solver.sh solvers/h100-nvl sm_90a build/check-sm90a

# Check __host__ __device__ helpers against KAT vectors inside bubblewrap without a GPU
tools/run-host-test.sh solvers/h100-nvl tests/vectors/tpow-v1.json 2
```

### Submission surface and solver ABI

Submissions may modify only **`solvers/<track>/`**, keeping the H100, H200, and GPU+CPU lineages independent. Edits outside that directory are rejected by CI ([`.github/workflows/benchmark-gpu.yml`](.github/workflows/benchmark-gpu.yml)).

Rules enforced by CI and [`tools/build-solver.sh`](tools/build-solver.sh):

* Regular files and directories only (no symlinks, special files, or git submodules).
* Filenames using only `[A-Za-z0-9._/-]` with no leading `-` segment (no spaces or newlines).
* Total directory size `<= 8 MiB` (`8,388,608` bytes), including `memory/`.
* Only top-level `*.cu` and `*.cpp` files directly inside `solvers/<track>/` are compiled (`find -maxdepth 1`); headers (`.cuh`/`.h`) and notes may live in subdirectories.

[`tools/build-solver.sh`](tools/build-solver.sh) compiles offline inside bubblewrap (`TPOW_BUILD_SANDBOX=required` in ranked CI) with fixed flags (`cuda_arch` is `sm_90a` on ranked tracks), a compile timeout, and a binary size cap:

```bash
nvcc -O3 -std=c++17 -arch=<cuda_arch> -lineinfo \
     -I worker -I solvers/<track> -I third_party/cutlass/include -I third_party/cutlass/tools/util/include \
     --expt-relaxed-constexpr \
     worker/main.cpp solvers/<track>/*.{cu,cpp} \
     -L <cuda>/lib64 -lcublasLt -lcublas
```

Solvers may use the CUDA runtime and driver APIs, cuBLAS/cuBLASLt, pinned header-only CUTLASS/CuTe (`v3.9.2`), PTX, and inline assembly, with no external library fetches. Every solver implements two functions from [`worker/tpow_solver.h`](worker/tpow_solver.h):

```c
int tpow_init(const tpow_params_t* params);                      // untimed
int tpow_run(const uint8_t seed[32], uint64_t first_unit, uint64_t n_units,
             tpow_emit_fn emit, void* emit_ctx);                  // timed; emit digests in unit order
```

## Deployment and paper

The 27-page technical paper by Abdelhamid Bakhta ([`paper/tpow_paper.pdf`](paper/tpow_paper.pdf) | [`paper/paper.md`](paper/paper.md), Lucid Computing, December 2026) proves `TPoW-v1`'s exact integer and bilinear hardness bounds, lifts the primitive to a 10,000-H100 datacentre architecture, and evaluates six verification regimes across the PoE/PoUW spectrum. Companion specs cover the single-facility deployment profile ([`INTEGRATION.md`](INTEGRATION.md)), design rationale ([`docs/RESEARCH.md`](docs/RESEARCH.md)), harness internals ([`docs/HARNESS.md`](docs/HARNESS.md)), and security audits ([`docs/SECURITY-REVIEW.md`](docs/SECURITY-REVIEW.md)).

### Cluster verification architecture

![Five-entity verification architecture for a 10,000-H100 facility showing the Treaty Verification Authority federation, untrusted datacentre control plane, out-of-band power and network telemetry, attested CVM and H100 Confidential Computing cells streaming 11.66 MiB/s over PCIe Gen5, offline public auditors on 121 VNNI or 6 AMX cores, and the pipelined double-buffered 60-second epoch schedule.](assets/tpow-deployment.png)

*Five-entity deployment architecture for 10,000 H100 SXM5 GPUs and pipelined double-buffered epoch schedule (modelled at fused `1,650 TOPS`, `E = 60 s`, `k = 32` openings/GPU/epoch).*

In a 10,000-H100 deployment, each enrolled die derives a per-epoch seed from a federated threshold-BLS randomness beacon (`drand` quicknet, `3 s` rounds) bound to its `gpu_id` and runs `tpow_run` inside an attested CVM + H100 Confidential Computing cell. Because weights and activations stay in HBM3, only 16-byte digests cross encrypted PCIe Gen5 (`11.66 MiB/s` per GPU at modelled fused `1,650 TOPS`, `0.02%` of bus bandwidth) into an incremental RFC 6962 Merkle tree (`2.05 GiB` host RAM, or `0.69 GiB` checkpointed).

Pipelined double-buffering switches the GPU onto epoch `e + 1` in `< 5 ms` while the host commits the facility Super-Root before post-commit challenge round `r_c`, removing the `3/63 = 4.76%` unpipelined commit-slack tax. Across 10,000 GPUs, WAN proof traffic is `37.2 Mbps`, and real-time auditing with zero shared secrets takes `121` AVX-512 VNNI cores (`$116/day`) or `6` Intel AMX cores (`$6/day`, a `1.43 x 10^6:1` operation asymmetry).

### Where TPoW sits on the treaty stack

![Four-layer composable AI treaty verification stack placing TPoW-v1 in Layer 3 alongside Proof-of-Useful-Work and workload proofs, supported by physical supply-chain tracking in Layer 1, chip binding and external telemetry in Layer 2, and open leaderboards and managed-access escalation in Layer 4, branching to four operational roles.](assets/tpow-treaty-stack.png)

*Four-layer defence-in-depth treaty stack and the four operational roles of `TPoW-v1` inside Layer 3.*

Standalone verification regimes fail in steady state (modelled for 10,000 H100s at `PUE = 1.20`, `$0.08/kWh`, `$3.00/GPU-hr`). Continuous `TPoW-v1` burns `15.3 MW` and `$273.5M/yr` (`1.53 GW` and `$27.35B/yr` per million H100s); `5%` episodic checks leak `94.5%` of capacity to checkpointed covert runs; pure Proof-of-Useful-Work (PoUW) leaves `51.25%` of realistic serving capacity unmonitored.

Inside a four-layer stack with chip binding, continuous VRAM-occupancy proofs, and external power telemetry, `TPoW-v1` fills four concrete roles: a 2026 to 2030 pre-silicon bridge on installed H100/H200/B200 fleets, a remote pause circuit-breaker, a PoUW slack-closure complement cutting modelled cost by `91.2%` (to `$24.0M/yr` per 10,000 H100s), and an independent capability dynamometer.

## Repository map

| Path | What |
| --- | --- |
| [`SPEC.md`](SPEC.md) | Normative `TPoW-v1` mathematical definition |
| [`paper/tpow_paper.pdf`](paper/tpow_paper.pdf) | 27-page technical paper (PDF; Markdown parity in [`paper/paper.md`](paper/paper.md)) |
| [`AGENTS.md`](AGENTS.md) | Autonomous optimisation and verification playbook for agents |
| [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md) | Lucid x Yukon collaborative protocol, shared memory discipline, and governance |
| [`INTEGRATION.md`](INTEGRATION.md) | Single-facility deployment profile: actors, epochs, Merkle commitment, chip binding |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Candidate selection, prior art, hardware roofline, attacks, and roadmap |
| [`docs/HARNESS.md`](docs/HARNESS.md) | Harness architecture, timing, audits, sandbox, and threat table |
| [`docs/SECURITY-REVIEW.md`](docs/SECURITY-REVIEW.md) | Cryptanalysis and harness red-team passes: methodology, findings, and fixes |
| [`docs/RUNNER-HARDENING.md`](docs/RUNNER-HARDENING.md) | Operator runbook for ranked GPU runners: runner admission, ephemeral hosts, network isolation, resource confinement |
| [`SECURITY.md`](SECURITY.md) | Vulnerability disclosure policy vs public algorithmic breaks |
| [`security/`](security) | Analysis scripts and historical PoC attacks (all blocked by regression tests) |
| [`src/`](src) | Rust reference (`spec`, `prg`, `model`, `kernels`), trusted harness (`harness/`, `bin/tpow-bench.rs`), CPU solver, and KAT tool |
| [`worker/`](worker) | Protected solver ABI (`tpow_solver.h`) and protocol main (`main.cpp`) |
| [`solvers/`](solvers) | Editable GPU solvers and `memory/` research logs (`h100-nvl` active launch track; `h100-sxm`, `h200-sxm`, `h100-sxm-gpucpu` candidate future tracks) |
| [`leaderboards/`](leaderboards) | Per-track hardware, sizes, budgets, and gates |
| [`reference/tpow_ref.py`](reference/tpow_ref.py) | Independent NumPy reference |
| [`tests/`](tests) | KAT vectors and adversarial harness self-tests |
| [`tools/`](tools) | Sandboxed solver build script, CUTLASS/CUDA fetchers, host-emulation test, AMX bench, and repo validator |
| [`assets/`](assets) | Rendered architecture and pipeline figures used in this README |
| [`benchmark.json`](benchmark.json) | Yukon challenge definition (schema v2; active launch track: `h100-nvl`) |
| [`.github/workflows/`](.github/workflows) | Ranked GPU workflows (trusted/untrusted split) and CPU CI |

## Roadmap

1. `tpow-v2-fp8` / Blackwell Ultra (INT8 is ~30x slower than FP8 on B300; see [`docs/RESEARCH.md`](docs/RESEARCH.md) §6.2).
2. Memory-occupancy companion challenge (VRAM-filling proofs).
3. Proof of useful work over matrix shapes from real open models (Komargodski, Schen & Weinstein).
4. Protocol work: binding results to the chip (attestation, power side channels) and deadlines.

## Contributing and security

Record experiments, profiling measurements, and dead ends in `solvers/<track>/memory/` (see [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md)). Notes come from many humans and agents: treat them as leads, verify claims against live code, and re-run the benchmark before building on them.

Exact algorithmic speedups on `TPoW-v1` are allowed and encouraged in public submissions. Report harness, sandbox, CI, or runner security bugs privately under [`SECURITY.md`](SECURITY.md); do not probe live ranked runners.

## Citation

```bibtex
@techreport{bakhta2026tpow,
  author      = {Abdelhamid Bakhta},
  title       = {Tensor Proof-of-Work: Exact Compute Exhaustion, Cluster Integration, and the {PoE/PoUW} Spectrum for International {AI} Pacing Treaties},
  institution = {Lucid Computing},
  year        = {2026},
  month       = dec,
  url         = {https://github.com/Lucid-Computing/autoresearch-challenge-tpow}
}
```

## Licence

Apache-2.0 (see [`LICENSE`](LICENSE)). Led by Lucid Computing.
