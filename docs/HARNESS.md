# Harness design

How `tpow-bench` turns an untrusted CUDA program into a verifiable throughput number. The architecture draws on the Yukon challenges (`ecdsafail`, `flock`, `labinius`, `cudafast`) and on published GPU-benchmark reward-hacking incidents (§9).

## 1. Components and trust boundaries

```
 TRUSTED (default-branch checkout)                    UNTRUSTED (submission)
 ───────────────────────────────────                  ──────────────────────────
 benchmark.sh  ── nvcc, fixed flags ─────────────────> build/<track>/solver
   │                                                   = worker/main.cpp (protected)
   │                                                   + solvers/<track>/*.{cu,cpp} (editable)
   ▼
 tpow-bench (Rust; never links solver code)
   ├─ hardware checks, quiescence, thermal gate (nvidia-smi)
   ├─ spawns ONE FRESH WORKER PER TRIAL inside bubblewrap ─> solver (stdin/stdout pipes)
   ├─ external clock (before writing RUN ... last digest byte received)
   ├─ CPU / GPU context checks + 0.5 s stay-alive grace
   ├─ CPU audits via the reference implementation (src/model.rs)
   └─ score.json, run.json, results.tsv
```

The harness (`src/bin/tpow-bench.rs`, `src/harness/`) and the reference (`src/model.rs`) are built from the trusted checkout and never import or load contestant code. `worker/main.cpp` and `worker/tpow_solver.h` are protected files compiled into the untrusted solver binary for convenience; they are not a trust boundary.

In ranked CI (`benchmark-gpu.yml`), the workflow checks out the default branch as the trusted tree and stages only `solvers/<track>/` from the submission after rejecting symlinks, special files, invalid filenames (must match `[A-Za-z0-9._/-]` with no leading `-` path segment), and trees larger than 8 MiB. It also verifies that the submission commit modified nothing outside `solvers/<track>/`.

## 2. Worker protocol

```
harness -> worker  stdin   PARAMS d=4096 L=4 e=64 h=32 m=16\n
worker  -> harness stdout  READY tpow-v1\n                 (after tpow_init; untimed)
                                   ... harness gates, draws private seed ...
harness -> worker  stdin   RUN <seed hex> <first_unit> <n_units>\n   <- clock starts before write
worker  -> harness stdout  n_units * 16 raw digest bytes             <- clock stops at last byte
harness                    CPU/GPU checks + 0.5 s grace -> SIGKILL process group, reap, wipe scratch
```

The worker must emit exactly `n_units * 16` raw digest bytes and stay alive until the harness kills it. Exiting within 0.5 s of the last byte, or emitting any trailing byte after `n_units * 16`, fails the trial (watched outside the clock). Early exit is rejected so a worker cannot exit before `/proc` CPU accounting completes (§6).

Every worker runs as a single process on all tracks, including `h100-sxm-gpucpu`. A classic-BPF seccomp filter (`src/harness/seccomp.rs`) denies `fork`, `vfork`, non-thread `clone`, foreign-architecture syscalls, and x32 syscalls with `EPERM`, and returns `ENOSYS` for `clone3` so glibc falls back to `clone(CLONE_THREAD)` for `pthread_create`. Threads (`CLONE_THREAD`), `arch_prctl` (needed for Intel AMX on `h100-sxm-gpucpu`), and a single `execve` (required by `bwrap --seccomp`) remain allowed. Without this filter, a worker could hide CPU work in auto-reaped child processes whose CPU time never reaches `/proc` (`docs/SECURITY-REVIEW.md`, H1). Setting `TPOW_ALLOW_FORK=1` lifts the filter for debugging and forces `official: false`.

`first_unit` is `0` on the conformance run and drawn uniformly at random below `2^40` on every timed trial, so solvers cannot hardcode a zero start index (S2). Valid unit ranges satisfy `first_unit + n <= floor(2^64 / (m*e/32))` (`2^59` for `tpow-v1`, `SPEC.md` §5), and `tpow-bench`, `tpow-cpu-solver`, and `worker/main.cpp` all reject out-of-domain ranges. `worker/main.cpp` also validates `PARAMS` (`d` and `e` `< 131072` for exact signed `int32` accumulation, alignment, layer cap `L <= 0x00FFFFFD`), retries `EINTR` on I/O, rejects negative or malformed `RUN` tokens, and guards `emit()` against `uint64_t` and `size_t` overflow.

Contestants implement two C functions from `worker/tpow_solver.h`: `tpow_init` (untimed: contexts, allocation, autotuning, warm-up with any seed) and `tpow_run` (timed: everything seed-dependent). `emit()` streams digests in unit order so early batches leave over the pipe while later ones run on the GPU.

## 3. Timing semantics

Timing uses `Instant::now()` in the trusted `tpow-bench` process, starting immediately before writing the `RUN` line to the worker's stdin and stopping when the stdout reader thread receives the final digest byte. Weight generation, input generation, all GEMMs, hashing, device-to-host copies, and pipe transfer sit inside the timed window. Process startup, CUDA context creation, and `tpow_init` sit outside it.

Digests travel over a pipe rather than a file because a GPU cannot DMA into a pipe. A file could be `mmap`ed and `cudaHostRegister`ed, letting the GPU continue writing results after the solver claimed completion. Pipe bytes are final once read.

Each trial runs in a fresh worker process so no cached weights, warmed buffers, or background threads carry over. On teardown, `tpow-bench` sends `SIGKILL` to the worker's process group (idempotently, preventing PID-reuse signals), waits for exit, joins the stdout and stderr reader threads, and wipes the scratch directory. Bubblewrap's PID namespace and `--die-with-parent` reap any inner descendants.

A ranked run executes a 512-unit untimed conformance check, 2 warm-up trials (timed, audited, and CPU-budget checked, not scored), and 5 measured trials. The score is verified effective INT8 TOPS computed from the median measured trial duration:

```
score = n_units * ops_per_unit / median(trial_seconds) / 1e12
```

with `ops_per_unit = 2,160,066,560` (2 x MACs). `score.json` rounds `score` to three decimal places and reports `pct_of_peak_int8_dense`, `tops_min`, `tops_max`, `tops_p10`, `tops_p90`, and `spread_pct` alongside it.

Each ranked trial processes `2^22` units (`9.06e15` INT8 ops), taking about 4.58 s at 1,979 TOPS H100 dense peak. That window reaches power-limit steady state and amortises launch and pipe overhead while keeping a 7-trial run short. On `h100-sxm-8-0` (Slurm job `8105`, persistence mode on), the untouched baseline's full ranked run took `99 s` from `benchmark.sh` start to score: `6.4 s` solver build, `1.7 s` conformance and `12.9-13.4 s` per trial, of which `10.5-10.6 s` was timed and the rest was worker init (`0.3-0.4 s`), the CPU audit (`~1.25 s`), the `0.5 s` exit grace and teardown.

It is still a burst measurement, and the thermal gate does not reset the module to a common state. In job `8105` the `45 C` gate passed within `0.02-0.54 s` on every trial: the die reading falls below `45 C` about `2 s` after a `700 W` trial ends, but the heatsink holds its heat (`40 C` after `9.5 s`, `35 C` after `30 s`, back to the `30 C` idle floor only after several minutes). The temperature at `RUN` therefore climbed `31 → 37 → 40 → 43 → 45 → 45 → 45 C` across the 7 trials and throughput fell monotonically by `1.1%` (`860.9` to `851.7` TOPS). A stricter gate (e.g. `<= 38 C`) would cost roughly `15-30 s` per trial. Thermal steady state on a 700 W SXM module takes longer still, so deployment thresholds need a separate sustained measurement (`docs/SECURITY-REVIEW.md`, M1).

The air-cooled H100 NVL card behaves differently. With a CUDA context open it idles at `47-48 C`, so a `45 C` gate timed out at `180 s` before 6 of 7 trials (Slurm job `8355` on `h100-nvl-1-1-cc`, a `21 min` run). `h100-nvl` therefore gates at `55 C`: waits of `11-22 s` and a `4.4 min` run, for a score within `0.4%` of the fully cooled one (`solvers/h100-nvl/memory/README.md`).

## 4. Seeds and public drand anchoring

```
nonce_t = 32 bytes from /dev/urandom, drawn AFTER the worker printed READY
seed_t  = SHA-256("tpow/v1S" || drand_randomness || le64(drand_round) || nonce_t || le32(t))
```

The harness-private `nonce_t` keeps `seed_t` unpredictable to the worker even when drand is unreachable or stale. `benchmark.sh` fetches the latest drand quicknet round best-effort and passes it via `--beacon`. When the file contains a positive round and 32-byte hex randomness, `run.json` sets `beacon.valid: true` and records the raw drand payload; otherwise it falls back to zero bytes with `beacon.valid: false`.

Anyone can verify that the published seeds in `run.json` derive from the recorded drand round and nonces, and re-run the logged audit digests with `tpow-kat digests`. This does not prevent the organiser from grinding `nonce_t`, and the harness does not verify drand's BLS signature. Because TPoW's GEMM cost is data-oblivious (aside from small power-draw variation that averages out over 67.5 M weight bytes), grinding has negligible timing effect; a pre-round commit-reveal of `H(nonce_t)` plus BLS verification would close it (`docs/SECURITY-REVIEW.md`, M2).

## 5. Correctness: conformance and audits

Conformance runs first on the fixed public KAT seed (`00..1f`, `first_unit = 0`). All 512 units on ranked tracks are verified in full before any timed trial; a mismatch reports the first wrong unit and prints the exact `tpow-kat digests` command to reproduce the expected output.

After each timed trial finishes and its `n_units * 16` digest bytes have been received, `tpow-bench` draws `k = 1,024` distinct interior unit indices uniformly without replacement from `(0, n_units - 1)` using `/dev/urandom`, adds endpoints `0` and `n_units - 1` (`1,026` units per trial), and recomputes them on the CPU with the reference implementation (`src/model.rs`, runtime-detected AVX-512 VNNI kernel, about `1.2 ms` per unit on 16 Sapphire Rapids cores: `1,026` units take `~1.25 s`). Any single mismatch fails the entire run with no partial credit.

An adversary who avoids the always-checked endpoints and fakes a fraction `f` of interior units on every timed trial escapes all 7 timed trials (`7,168` interior audits) with probability at most `(1 - f)^7168`. Because the score is the median of 5 measured trials, a cheater who cheats independently on each trial with optimal probability raises escape probability to `3.3e-15` at `f = 1%` and `0.81%` at `f = 0.1%`, still below roughly 1% run-to-run variance (`docs/RESEARCH.md` §7).

Three independent reference implementations (Rust, Python/numpy, and CUDA device primitives emulated on the host) are verified against `tests/vectors/*.json` in CI.

## 6. Plausibility checks and telemetry

| Check | Rule | Rationale |
|---|---|---|
| GPU identity | product name must match `name_must_contain` and avoid `name_must_not_contain` (`h100-sxm`: H100, not PCIe/NVL; `h100-nvl`: H100 NVL) | one hardware spec per leaderboard |
| Power limit | both `power.limit` and `power.default_limit` must be finite and within 1 W (fails closed on `[N/A]`). `h100-nvl` sets `power_limit_w: 400` instead and checks `power.limit` against it, because that card's driver default is `310 W` and an operator can raise it to the `400 W` maximum | no capped or raised board power |
| Quiescence | zero compute PIDs and utilisation `< 5%` before starting; ignores non-numeric `No running processes found` lines and fails closed on `nvidia-smi` errors | blocks shared-box interference |
| Thermal gate | waits after `READY` and before seed draw until `<= 45 C` on the SXM tracks or `<= 55 C` on `h100-nvl` (`thermal_gate_c`, max 180 s); timeout is recorded in `run.json` (`reached: false`) and non-fatal | run-to-run comparability (bounds the starting die temperature only, not heatsink heat soak; §3) |
| Physical ceiling | rejects any trial with non-finite TOPS or `TOPS > peak_int8_dense_tops * max(1.0, max_clock_mhz / peak_reference_clock_mhz) * 1.03 + ceiling_extra_tops` (`+600` on `h100-sxm-gpucpu`, `0` on GPU-only tracks) | holds impossible scores for human review rather than ruling on correctness |
| CPU budget | GPU-only tracks enforce `<= 2.0` average CPU cores on every timed trial (warm-up and measured) from fail-closed `/proc` tree accounting (`utime+stime+cutime+cstime`, root PID must be visible); single-process seccomp closes auto-reaped child hiding (§2) | keeps GPU tracks GPU-only; lifted on `h100-sxm-gpucpu` |
| GPU isolation | only the selected GPU's `/dev/nvidia<minor>` is bound (full PCI bus ID matched first; non-zero high PCI domains are never truncated); aborts if minor is unknown or device node is missing (`TPOW_GPU_MINOR` overrides); immediately after the final digest byte (before the 0.5 s grace wait), checks `nvidia-smi --query-compute-apps` across all host GPUs so no worker PID holds a foreign context | `CUDA_VISIBLE_DEVICES` alone is advisory (H5) |
| Box lock | `flock /tmp/tpow-gpu-<idx>-uid<uid>.lock` (overridable via `TPOW_LOCK_FILE` / `TPOW_LOCK_DIR`) around GPU runs in `benchmark.sh` | serialises GPU jobs on a host without `fs.protected_regular=1` UID collisions |

Clocks are not locked because an adversary would run with stock boost behaviour at the default power limit. During each timed trial, `gpu::Sampler` runs `nvidia-smi --loop-ms=100` to record SM clocks, memory clocks, power draw, temperature, GPU utilisation, and the bitwise OR of `clocks_event_reasons.active` (falling back to `clocks_throttle_reasons.active` on older drivers). `Sampler` kills and reaps its `nvidia-smi` child in `Drop` even on early exit.

## 7. Sandbox (bubblewrap)

Read-only access to `/` is not confidential because `--unshare-user --uid 65534` still maps back to the harness user's real UID on the host (H3). `src/harness/sandbox.rs` instead mounts an empty tmpfs at `/`, binds only an explicit allow-list read-only, and remounts `/` read-only after creating mount points.

* Allowed read-only binds are `/usr`, `/bin`, `/sbin`, `/lib`, `/lib32`, `/lib64`, `/libx32`, `/sys` (recreating host symlinks on merged-`/usr` systems), the dynamic loader files under `/etc` (`ld.so.cache`, `ld.so.conf`, `ld.so.conf.d`, `alternatives`, `localtime`, `nsswitch.conf`), directories in `TPOW_WORKER_LD_LIBRARY_PATH`, and operator extras in `TPOW_SANDBOX_RO`. Relative paths and `/` in those variables are rejected with a warning. `TPOW_WORKER_LD_LIBRARY_PATH` and `TPOW_SANDBOX_RO` entries are mounted after the private `--tmpfs` layers (`/tmp`, `/dev/shm`, `/run`) and before `TPOW_SANDBOX_HIDE` and `--remount-ro /`, matching `tools/build-solver.sh` so libraries staged under `/tmp` are not shadowed.
* `TPOW_SANDBOX_HIDE` masks paths inside those binds: directories are covered with a 64 MiB empty `--tmpfs` and regular files with `--ro-bind /dev/null`.
* Fresh `--dev /dev` exposes only `/dev/nvidiactl`, `/dev/nvidia-uvm`, `/dev/nvidia-uvm-tools`, and the single verified `/dev/nvidia<minor>` (`--dev-bind`, because plain binds break NVML), paired with `CUDA_VISIBLE_DEVICES=<UUID>`.
* Fresh `--proc /proc` (still exposes `/proc/driver/nvidia`) and size-capped writable tmpfs mounts: `--size 1073741824 --tmpfs /tmp` (1 GiB), `--size 1073741824 --tmpfs /dev/shm` (1 GiB), and `--size 67108864 --tmpfs /run` (64 MiB), preventing a worker from exhausting half of host RAM.
* Seccomp policy (§2) is passed via an inheritable memfd (`--seccomp FD`), which `tpow-bench` closes immediately after `spawn`.
* A private `0o700` scratch directory holds a `0o555` staged copy of the solver binary and is set as cwd, `HOME`, `TMPDIR`, and `CUDA_CACHE_PATH`. An RAII guard deletes the scratch directory even if `spawn` fails mid-way.
* Namespace and capability flags are `--unshare-net`, `--unshare-ipc`, `--unshare-uts`, `--unshare-pid`, `--unshare-cgroup-try`, optional `--unshare-user --uid 65534 --gid 65534`, `--cap-drop ALL`, `--new-session`, `--die-with-parent`, and `--clearenv`. In `pre_exec`, the harness also sets `setpgid(0, 0)` and (on Linux) `PR_SET_PDEATHSIG(SIGKILL)`.

Worker stderr is drained in fixed 4 KiB chunks so a worker writing megabytes without newlines cannot OOM `tpow-bench`. Single lines cap at 1,024 buffered bytes; at most 200 sanitized lines (control characters replaced with `?`, 400 chars max) are forwarded. In ranked CI, `TPOW_QUIET_WORKER=1` drains stderr with zero heap allocation and prints only a line count so workers have no public output channel besides digests.

Compilation is sandboxed too: `tools/build-solver.sh` invokes `nvcc` inside bubblewrap with `--unshare-all`, `--remount-ro /`, no network, and only the toolchain, CUTLASS, `worker/`, and the solver directory mounted (`TPOW_BUILD_SANDBOX=required` in ranked CI). Otherwise `#include "/abs/path"` or `.incbin` would embed host files into the binary at build time (H2).

Some driver/kernel setups refuse `cuInit` inside unprivileged user namespaces; setting `"sandbox_user_namespace": false` in the leaderboard JSON disables `--unshare-user` while keeping every other layer.

Self-tests live in `src/` unit tests (classic-BPF bytecode simulator for `x86_64` and `aarch64`, bwrap argv verification, GPU and `/proc` parser tests, leaderboard validation, `q`/S3 bounds, NaN ceiling/power gates) and `tests/harness.rs` (escape checks, process blocking on Linux, quiet stderr, no-newline stderr flood, trailing bytes, early exit, endpoint audits with `--audit 0`, conformance-detecting cheater, warm-up CPU budget, CLI overrides, drand loading, unwritable output dir, and `worker/main.cpp` protocol/overflow checks).

Ranked hosts should be dedicated ephemeral runners with persistence mode on (`nvidia-smi -pm 1`), MIG off, no MPS, ECC on, a pinned driver, and `kernel.apparmor_restrict_unprivileged_userns=0` (Ubuntu 24.04) or setuid `bwrap`.

## 8. CLI, environment variables, and outputs

`tpow-bench` options:

| Flag | Default | Effect |
|---|---|---|
| `--leaderboard <json>` | required | leaderboard configuration (`leaderboards/*.json`) |
| `--solver <exe>` | required | solver binary staged into per-trial scratch |
| `--beacon <json>` | none | drand `public/latest` JSON mixed into per-trial seeds |
| `--note <text>` | empty | single-line note recorded in `run.json` and `results.tsv` |
| `--gpu-index <N>` | `TPOW_GPU_INDEX` or `0` | GPU index queried via `nvidia-smi` |
| `--out-dir <dir>` | `.` | output directory for `score.json`, `run.json`, `results.tsv` |
| `--units <N>` | leaderboard | dev override (`N >= 2`, within domain); forces `official: false` |
| `--warmup <N>` | leaderboard | dev override; forces `official: false` |
| `--trials <N>` | leaderboard | dev override (`N >= 1`); forces `official: false` |
| `--audit <N>` | leaderboard | dev override; forces `official: false` |

Environment variables read by `tpow-bench`:

| Variable | Effect |
|---|---|
| `TPOW_GPU_INDEX` | default `--gpu-index` |
| `TPOW_GPU_MINOR` | explicit `/dev/nvidia<minor>` override if `/proc/driver/nvidia` is unavailable |
| `TPOW_SCRATCH_BASE` | parent directory for per-trial `tpow-worker-*` scratch dirs (default: OS temp dir) |
| `TPOW_WORKER_LD_LIBRARY_PATH` | absolute colon-separated library dirs bound read-only and passed as `LD_LIBRARY_PATH` |
| `TPOW_SANDBOX_RO` | extra absolute read-only host paths for driver libraries in unusual locations |
| `TPOW_SANDBOX_HIDE` | absolute paths inside bound trees masked with tmpfs (dirs) or `/dev/null` (files) |
| `TPOW_QUIET_WORKER=1` | drop all worker stderr (set in ranked CI) |
| `TPOW_ALLOW_FORK=1` | disable seccomp process filter (debug only; forces `official: false`) |
| `TPOW_UNSAFE_NO_SANDBOX` | disable bubblewrap on `"auto"` tracks (rejected on `"bwrap"` tracks; forces `official: false`) |

Outputs written to `--out-dir` (typically `results/<track>/`):

* `score.json` (Yukon `scorePath`): `{"score": <median TOPS rounded to 3 dp>, "metrics": {unit, function, leaderboard, official, pct_of_peak_int8_dense, units_per_second, units_per_trial, ops_per_unit, median_seconds, trial_seconds[], warmup_trial_seconds[], tops_min, tops_max, tops_p10, tops_p90, spread_pct, cpu_cores_max, sm_clock_mhz_median, power_w_median, temp_c_max, throttle_reasons_or[], audited_units, audit_failures, conformance_units, sandbox, gpu}}`. Here `temp_c_max` is the true maximum temperature recorded across measured trials. Written atomically via a PID-scoped temp file; failure to write aborts nonzero without printing `tpow-bench OK`. No `score.json` is written on failure.
* `run.json`: full audit transcript including harness version, commit, solver SHA-256, `sandbox`, `seccomp`, `allow_fork`, `quiet_stderr`, `overrides`, `gpu`, `beacon` (`valid`, `round`, `randomness`, `raw`), per-trial `nonce`/`seed`/`first_unit`/timings/CPU/telemetry/thermal gate/first 16 audited digests, `status`, and `fail_reason`.
* `results.tsv`: tab-separated local run log recording the resolved `units` count.

`official` is `true` only when all five conditions hold:

```
official = (target_os == "linux") && leaderboard.official && !overrides && sandboxed && seccomp_active
```

`"official": true` means the harness configuration permitted an official run, not a cryptographic attestation; only artefacts from the organiser's ranked CI runner count.

## 9. Threats from GPU-benchmark literature and red-team passes

| Incident / exploit | Mitigation here |
|---|---|
| Sakana "AI CUDA Engineer": stale cached outputs reused for 100x claims | fresh seed per trial drawn after `READY`; fresh worker process; bit-exact CPU audits on every timed trial |
| KernelBench: no-op kernels reading reference GPU buffers | reference never runs on the GPU; verification is CPU-only after the worker finishes |
| CUDA-L1: work hidden on a side stream (32.8% of RL kernels) | external wall clock until the final digest byte arrives over stdout; no in-process timers |
| METR: reading scorer answers from call stack or patching timers | separate process, separate sandbox, external clock; harness computes reference digests only after receipt |
| Berkeley RDI: monkey-patching `allclose`, overwriting baselines, fake `atexit` scores | untrusted code never runs in the scorer; trusted process writes outputs atomically; read-only root |
| Wafer: garbage within FP tolerance scored 104x | zero tolerance: exact integer digests |
| GPU Mode gist: patching `Event.elapsed_time` | no CUDA-event timing |
| Ecdsafail: forged score from shared-library constructors | solver is a separate executable; nothing contestant-built links into `tpow-bench` |
| Returning before work completes or async DMA into mapped files | pipe transport; timing stops on receipt; trailing bytes rejected |
| Persistent kernels or daemons surviving between trials | idempotent `killpg` + PID namespace + `--die-with-parent` + fresh worker |
| Physically impossible scores | NaN-safe physical ceiling rejects for human review |
| CPU work hidden in auto-reaped child processes (H1) | seccomp blocks `fork`, `vfork`, non-thread `clone`, `clone3`, foreign arch/x32; fail-closed `/proc` tree check |
| Early exit right after last byte to evade `/proc` accounting | 0.5 s post-output stay-alive grace watch fails early exits |
| Host files read at build time or runtime and leaked via logs (H2, H3) | sandboxed build, allow-list runtime FS, `0o700` scratch, quiet stderr in ranked CI |
| Workflow script injection via branch names (H4) | `${{ }}` passed only through `env:` |
| Multi-GPU poaching by clearing `CUDA_VISIBLE_DEVICES` (H5) | single verified `/dev/nvidia<minor>` node, full PCI domain match, immediate post-RUN cross-GPU context check |
| Newline-in-filename `nvcc` flag injection (H8) | NUL-delimited file discovery and strict `[A-Za-z0-9._/-]` filename checks in `tools/build-solver.sh` and CI |
| Unit aliasing at `u >= 2^59` (S1) or hardcoded `first_unit = 0` (S2) | random `first_unit < 2^40` per timed trial; strict `first + n <= unit_limit()` everywhere |
| Unbounded worker stderr or `/dev/shm` RAM exhaustion DoS | fixed 4 KiB stderr drain with 1,024 B line cap; bounded `--size` caps on `/tmp`, `/dev/shm`, `/run` |

## 10. Known limitations

Official and sandboxed runs require Linux with bubblewrap, seccomp, and CUDA. macOS builds `tpow-bench`, `tpow-kat`, and `tpow-cpu-solver` and runs the CPU test suite (using Darwin `proc_pidinfo` for local CPU-budget tests), but always marks runs unofficial and refuses official or `"bwrap"` leaderboards.

Bubblewrap is not a VM. GPU-driver kernel exploits are out of scope; ranked runners should run on dedicated, ephemeral hosts (fresh VM per job with just-in-time runner registration) so no long-lived runner credential sits on a host running untrusted code.

GPU memory is not scrubbed between processes by the NVIDIA driver. TPoW leaks nothing useful through residue (fresh seeds on timed trials, public seed on conformance), but ranked hosts must not be shared with other tenants.

CPU budget enforcement is a post-hoc rejection rule rather than cgroup throttling, sound because workers cannot create child processes (§2). Adding a cgroup `cpuset` or `cpu.max` on runners that allow delegation would add hard enforcement.

Burst-vs-sustained thermal gaps (M1), unverified drand signatures and organiser nonce grinding (M2), best-of-N selection noise across resubmissions (M3), and small box-to-box hardware variance remain process and governance considerations documented in `docs/SECURITY-REVIEW.md`. Ranked tracks must stay pinned to one dedicated host per track.
