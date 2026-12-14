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

In ranked CI (`benchmark-gpu.yml`), the workflow gates execution at job level on `github.event_name == 'workflow_dispatch'` and an exact allow-listed `inputs.track`, maps `inputs.track` internally to its dedicated runner labels (no caller-supplied `runs_on`), enforces shared-host `concurrency:` inside the executor, verifies `job.workflow_repository`/`job.workflow_ref`/`job.workflow_sha`, checks out the default branch as the trusted tree, verifies the submission diff against `origin/$DEFAULT_BRANCH...HEAD` (and `HEAD^` ancestry) with `GIT_LFS_SKIP_SMUDGE=1`, stages only `solvers/<track>/` after rejecting symlinks, special files, invalid filenames (must match `[A-Za-z0-9._/-]` with no leading `-` path segment), and trees larger than 8 MiB, deletes `untrusted/` before any build, and stages uploaded artifacts into a fixed `_upload/` directory with no `${{ inputs.* }}` path interpolation.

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

Every worker runs as a single process on all tracks, including `h100-sxm-gpucpu`. A classic-BPF seccomp filter (`src/harness/seccomp.rs`) denies `fork`, `vfork`, non-thread `clone`, foreign-architecture syscalls, and x32 syscalls with `EPERM`, returns `ENOSYS` for `clone3` so glibc falls back to `clone(CLONE_THREAD)` for `pthread_create`, and also returns `EPERM` for kernel privilege-escalation and escape syscalls (`unshare`, `setns`, `mount`/`umount2`/`pivot_root`/`chroot`/`fsopen`/`fsconfig`/`fsmount`/`move_mount`/`open_tree`/`fspick`/`mount_setattr`, `io_uring_setup`/`enter`/`register`, `userfaultfd`, `bpf`, `perf_event_open`, `ptrace`, `process_vm_readv`/`writev`, `kcmp`, `open_by_handle_at`/`name_to_handle_at`, `keyctl`/`add_key`/`request_key`, `execveat`, `seccomp`, `inotify_init*`/`fanotify_*`, `kexec_*`, `init_module`/`finit_module`/`delete_module`, `modify_ldt`, `personality`, `syslog`, `quotactl*`), while restricting `socket`/`socketpair` domain (`arg0`) to `AF_UNIX` only (blocking `AF_VSOCK`, `AF_NETLINK`, `AF_INET`, `AF_INET6`, `AF_PACKET`, `AF_IB`, etc.). Threads (`CLONE_THREAD`), `arch_prctl` (needed for Intel AMX on `h100-sxm-gpucpu`), and a single `execve` (required by `bwrap --seccomp`) remain allowed. Without the process filter, a worker could hide CPU work in auto-reaped child processes whose CPU time never reaches `/proc` (`docs/SECURITY-REVIEW.md`, H1). Setting `TPOW_ALLOW_FORK=1` lifts the filter for local debugging, forces `official: false`, and fails fast on official leaderboards.

`first_unit` is `0` on the conformance run and drawn uniformly at random below `2^40` on every timed trial, so solvers cannot hardcode a zero start index (S2). Valid unit ranges satisfy `first_unit + n <= floor(2^64 / (m*e/32))` (`2^59` for `tpow-v1`, `SPEC.md` §5), and `tpow-bench`, `tpow-cpu-solver`, and `worker/main.cpp` all reject out-of-domain ranges. `worker/main.cpp` also validates `PARAMS` (`d` and `e` `< 131072` for exact signed `int32` accumulation, alignment, layer cap `L <= 0x00FFFFFD`), retries `EINTR` on I/O, rejects negative or malformed `RUN` tokens, and guards `emit()` against `uint64_t` and `size_t` overflow.

Contestants implement two C functions from `worker/tpow_solver.h`: `tpow_init` (untimed: contexts, allocation, autotuning, warm-up with any seed) and `tpow_run` (timed: everything seed-dependent). `emit()` streams digests in unit order so early batches leave over the pipe while later ones run on the GPU.

## 3. Timing semantics

Timing uses `Instant::now()` in the trusted `tpow-bench` process, starting immediately before writing the `RUN` line to the worker's stdin and stopping when the stdout reader thread receives the final digest byte. Weight generation, input generation, all GEMMs, hashing, device-to-host copies, and pipe transfer sit inside the timed window. Process startup, CUDA context creation, and `tpow_init` sit outside it.

Digests travel over a pipe rather than a file because a GPU cannot DMA into a pipe. A file could be `mmap`ed and `cudaHostRegister`ed, letting the GPU continue writing results after the solver claimed completion. Pipe bytes are final once read.

Each trial runs in a fresh worker process so no cached weights, warmed buffers, or background threads carry over. On teardown, `tpow-bench` kills the worker's cgroup (`cgroup.kill`) and process group (`SIGKILL`, idempotently, preventing PID-reuse signals), waits for exit and joins the stdout/stderr reader threads with bounded timeouts, wipes the scratch directory, and re-checks GPU quiescence after trial failures. Bubblewrap's PID namespace and `--die-with-parent` reap any inner descendants. `run_deadline_s` is re-clamped after each `thermal_gate` wait before starting `w.run()`.

A ranked run executes a 512-unit untimed conformance check, 2 warm-up trials (timed, audited, and CPU-budget checked, not scored), and 5 measured trials. The score is verified effective INT8 TOPS computed from the median measured trial duration:

```
score = n_units * ops_per_unit / median(trial_seconds) / 1e12
```

with `ops_per_unit = 2,160,066,560` (2 x MACs). `score.json` rounds `score` to three decimal places and reports `pct_of_peak_int8_dense`, `tops_min`, `tops_max`, `tops_p10`, `tops_p90`, and `spread_pct` alongside it.

Each ranked trial processes `2^22` units (`9.06e15` INT8 ops), taking about `5.42 s` at the `1,670.5 TOPS` dense peak of the active launch track (`h100-nvl`, 94 GB PCIe, `400 W`), or `4.58 s` at `1,979 TOPS` on the `700 W` `h100-sxm` candidate track. That window reaches power-limit steady state and amortises launch and pipe overhead while keeping a 7-trial run practical.

On the air-cooled PCIe H100 NVL card (`h100-nvl`, active launch track), a CUDA context idles around `47-48 C`, so a `45 C` gate timed out at `180 s` before 6 of 7 trials on an H100 NVL test host (a `21 min` run). `h100-nvl` therefore gates at `55 C`: on that test host the untouched baseline took `11-22 s` per cooling wait and `~4.4 min` total, for a score within `0.4%` of the fully cooled run (`solvers/h100-nvl/memory/README.md`). Official baseline score, verifier wall time, thermal drift, and spread must always be measured directly on the dedicated ranked `h100-nvl` host before opening submissions rather than extrapolated from SXM measurements.

For comparison, on a `700 W` H100 SXM5 host (potential future candidate track `h100-sxm`, persistence mode on), the untouched baseline's full ranked run took `99 s` from `benchmark.sh` start to score (`6.4 s` solver build, `1.7 s` conformance and `12.9-13.4 s` per trial, of which `10.5-10.6 s` was timed, `0.3-0.4 s` init, `~1.25 s` CPU audit, and `0.5 s` exit grace). Even with a thermal gate, ranked runs are burst measurements: on SXM the `45 C` gate passed within `0.02-0.54 s` as the die cooled in ~`2 s` while the heatsink held heat (`40 C` after `9.5 s`, `35 C` after `30 s`), so temperature at `RUN` climbed `31 → 37 → 40 → 43 → 45 → 45 → 45 C` across 7 trials and throughput drifted `1.1%` (`860.9` to `851.7` TOPS). Thermal steady state takes longer still, so deployment thresholds need a separate sustained measurement (`docs/SECURITY-REVIEW.md`, M1).

## 4. Seeds and public drand anchoring

```
nonce_t = 32 bytes from /dev/urandom, drawn AFTER the worker printed READY
seed_t  = SHA-256("tpow/v1S" || drand_randomness || le64(drand_round) || nonce_t || le32(t))
```

The harness-private `nonce_t` keeps `seed_t` unpredictable to the worker even when drand is unreachable or stale (drawn via `getrandom` on Linux). `benchmark.sh` fetches the latest drand quicknet round best-effort with a 64 KiB download cap (`--max-filesize 65536`) and passes it via `--beacon`. `tpow-bench` bounds the file read and, when valid (positive round and 32-byte hex randomness), sets `beacon.valid: true` and records only `{round, randomness, signature}` (not arbitrary raw JSON); otherwise it falls back to zero bytes with `beacon.valid: false`.

Anyone can verify that the published seeds in `run.json` derive from the recorded drand round and nonces, and re-run the logged audit digests with `tpow-kat digests`. This does not prevent the organiser from grinding `nonce_t`, and the harness does not verify drand's BLS signature. Because TPoW's GEMM cost is data-oblivious (aside from small power-draw variation that averages out over 67.5 M weight bytes), grinding has negligible timing effect; a pre-round commit-reveal of `H(nonce_t)` plus BLS verification would close it (`docs/SECURITY-REVIEW.md`, M2).

## 5. Correctness: conformance and audits

Conformance runs first on the fixed public KAT seed (`00..1f`, `first_unit = 0`). All 512 units on ranked tracks are verified in full before any timed trial; a mismatch reports the first wrong unit and prints the exact `tpow-kat digests` command to reproduce the expected output.

After each timed trial finishes and its `n_units * 16` digest bytes have been received, `tpow-bench` draws `k = 1,024` distinct interior unit indices uniformly without replacement from `(0, n_units - 1)` using `/dev/urandom`, adds endpoints `0` and `n_units - 1` (`1,026` units per trial), and recomputes them on the CPU with the reference implementation (`src/model.rs`, runtime-detected AVX-512 VNNI kernel, about `1.2 ms` per unit on 16 Sapphire Rapids cores: `1,026` units take `~1.25 s`). Any single mismatch fails the entire run with no partial credit.

An adversary who avoids the always-checked endpoints and fakes a fraction `f` of interior units on every timed trial escapes all 7 timed trials (`7,168` interior audits) with probability at most `(1 - f)^7168`. Because the score is the median of 5 measured trials, a cheater who cheats independently on each trial with optimal probability raises escape probability to `3.3e-15` at `f = 1%` and `0.81%` at `f = 0.1%`, still below roughly 1% run-to-run variance (`docs/RESEARCH.md` §7).

Three independent reference implementations (Rust, Python/numpy, and CUDA device primitives emulated on the host) are verified against `tests/vectors/*.json` in CI.

## 6. Plausibility checks and telemetry

| Check | Rule | Rationale |
|---|---|---|
| GPU identity | product name must match `name_must_contain` and avoid `name_must_not_contain` (active launch track `h100-nvl`: `H100 NVL`; future candidate SXM tracks `h100-sxm`/`h200-sxm`: `H100`/`H200`, not `PCIe`/`NVL`) | one hardware spec per leaderboard |
| Power limit | `h100-nvl` (active launch track) sets `power_limit_w: 400` (`require_default_power_limit: false`) and checks `power.limit` within 1 W (operator must run `nvidia-smi -pl 400`, since the card's driver default is `310 W`). Candidate SXM tracks check `power.limit` against `power.default_limit` within 1 W (fails closed on `[N/A]`) | no capped or raised board power |
| Quiescence | zero compute PIDs and utilisation `< 5%` before starting; ignores non-numeric `No running processes found` lines and fails closed on `nvidia-smi` errors | blocks shared-box interference |
| Thermal gate | waits after `READY` and before seed draw until `<= 55 C` on `h100-nvl` (active launch track) or `<= 45 C` on candidate SXM tracks (`thermal_gate_c`, max 180 s); timeout is recorded in `run.json` (`reached: false`) and non-fatal | run-to-run comparability (bounds the starting die temperature only, not heatsink heat soak; §3) |
| Physical ceiling | rejects any trial with non-finite TOPS or `TOPS > peak_int8_dense_tops * max(1.0, max_clock_mhz / peak_reference_clock_mhz) * 1.03 + ceiling_extra_tops` (`0` on `h100-nvl` and GPU-only tracks; `+600` on future candidate track `h100-sxm-gpucpu`) | holds impossible scores for human review rather than ruling on correctness |
| CPU budget | GPU-only tracks (including active launch track `h100-nvl`) enforce `<= 2.0` average CPU cores on every timed trial (warm-up and measured) from fail-closed `/proc` tree accounting (`utime+stime+cutime+cstime`, root PID must be visible); single-process seccomp closes auto-reaped child hiding (§2) | keeps GPU tracks GPU-only; lifted only on future candidate track `h100-sxm-gpucpu` |
| GPU isolation | only the selected GPU's `/dev/nvidia<minor>` is bound (full PCI bus ID matched first; non-zero high PCI domains are never truncated); aborts if minor is unknown or device node is missing (`TPOW_GPU_MINOR` overrides); checks `nvidia-smi --query-compute-apps` across all host GPUs periodically during sampling and immediately after the final digest byte (before the 0.5 s grace wait) so no worker PID holds a foreign context | `CUDA_VISIBLE_DEVICES` alone is advisory (H5) |
| Box lock | `flock /tmp/tpow-gpu-<idx>-uid<uid>.lock` (overridable via `TPOW_LOCK_FILE` / `TPOW_LOCK_DIR`) around GPU runs in `benchmark.sh`; FD 9 is closed (`9>&-`) when launching `tpow-bench` (and `worker.rs` closes all inherited FDs `>= 3` in `pre_exec`) | serialises GPU jobs without leaking a writable host FD into the sandbox (HIGH-1) |

Clocks are not locked because an adversary would run with stock boost behaviour at the default power limit. During each timed trial, `gpu::Sampler` runs `nvidia-smi --loop-ms=100` to record SM clocks, memory clocks, power draw, temperature, GPU utilisation, and the bitwise OR of `clocks_event_reasons.active` (falling back to `clocks_throttle_reasons.active` on older drivers), periodically checking for foreign compute contexts and warning loudly if zero samples were recorded. `Sampler` kills and reaps its `nvidia-smi` child in `Drop` even on early exit.

## 7. Sandbox (bubblewrap)

Read-only access to `/` is not confidential because `--unshare-user --uid 65534` still maps back to the harness user's real UID on the host (H3). `src/harness/sandbox.rs` instead mounts an empty tmpfs at `/`, binds only an explicit allow-list read-only, and remounts `/` read-only after creating mount points.

* Allowed read-only binds are `/usr`, `/bin`, `/sbin`, `/lib`, `/lib32`, `/lib64`, `/libx32`, `/sys` (recreating host symlinks on merged-`/usr` systems), the dynamic loader files under `/etc` (`ld.so.cache`, `ld.so.conf`, `ld.so.conf.d`, `alternatives`, `localtime`, `nsswitch.conf`), directories in `TPOW_WORKER_LD_LIBRARY_PATH`, and operator extras in `TPOW_SANDBOX_RO`. Relative paths and `/` in those variables are rejected with a warning. `TPOW_WORKER_LD_LIBRARY_PATH` and `TPOW_SANDBOX_RO` entries are mounted after the private `--tmpfs` layers (`/tmp`, `/dev/shm`, `/run`) and before `TPOW_SANDBOX_HIDE` and `--remount-ro /`, matching `tools/build-solver.sh` so libraries staged under `/tmp` are not shadowed. Sensitive `/sys` and `/proc` subtrees (`/sys/fs`, `/sys/kernel`, `/sys/firmware`, `/sys/class/net`, `/sys/class/infiniband`, and `/proc/modules`, `/proc/kallsyms`, `/proc/cmdline`, `/proc/keys`, `/proc/kcore`, `/proc/timer_list`, `/proc/sched_debug`) are masked with empty read-only tmpfs or `/dev/null` binds while preserving `/sys/bus/pci`, `/sys/devices/pci*`, and `/sys/devices/system/{cpu,node}` needed by CUDA.
* `TPOW_SANDBOX_HIDE` masks paths inside those binds after canonicalizing merged-`/usr` symlinks (e.g. `/lib/...` -> `/usr/lib/...`): directories are covered with a 64 MiB empty `--tmpfs`, regular files with `--ro-bind /dev/null`, and non-file/non-directory targets fail closed.
* Fresh `--dev /dev` exposes only `/dev/nvidiactl`, `/dev/nvidia-uvm`, `/dev/nvidia-uvm-tools`, and the single verified `/dev/nvidia<minor>` (`--dev-bind`, because plain binds break NVML), paired with `CUDA_VISIBLE_DEVICES=<UUID>`, and `/dev` is remounted read-only (`--remount-ro /dev`) after `--dev-bind` and `--tmpfs /dev/shm` so character-device ioctls keep working while arbitrary file creation in `/dev` is blocked.
* Fresh `--proc /proc` (with sensitive entries above masked; still exposes `/proc/driver/nvidia`) and size-capped writable tmpfs mounts: `--size 1073741824 --tmpfs /tmp` (1 GiB), `--size 1073741824 --tmpfs /dev/shm` (1 GiB), and `--size 67108864 --tmpfs /run` (64 MiB), preventing a worker from exhausting half of host RAM.
* Seccomp policy (§2) is passed via an `MFD_CLOEXEC` memfd (`--seccomp FD`, cleared of `FD_CLOEXEC` only for the target FD in `pre_exec` after `close_range(3, u32::MAX, CLOSE_RANGE_CLOEXEC)` closes all other inherited host FDs), which `tpow-bench` closes immediately after `spawn`.
* A private atomically-created `0o700` scratch directory holds a `0o555` staged copy of the solver binary bound read-only into a private 1 GiB tmpfs at the same path (set as cwd, `HOME`, `TMPDIR`, and `CUDA_CACHE_PATH`). An RAII guard deletes the scratch directory even if `spawn` fails mid-way.
* Namespace and capability flags are `--unshare-net`, `--unshare-ipc`, `--unshare-uts`, `--unshare-pid`, `--unshare-cgroup` (when `user_namespace` is enabled, else `--unshare-cgroup-try`), optional `--unshare-user --uid 65534 --gid 65534`, `--cap-drop ALL`, `--new-session`, `--die-with-parent`, and `--clearenv`. In `pre_exec`, the harness also sets `setpgid(0, 0)`, closes inherited FDs `>= 3`, applies rlimits (`RLIMIT_CORE=0`, `RLIMIT_NOFILE=4096`, `RLIMIT_FSIZE=2 GiB`, `RLIMIT_MSGQUEUE`, `RLIMIT_SIGPENDING`, `RLIMIT_NPROC`), joins the per-worker cgroup, and (on Linux) sets `PR_SET_PDEATHSIG(SIGKILL)`.

Worker stderr is drained in fixed 4 KiB chunks so a worker writing megabytes without newlines cannot OOM `tpow-bench`. Single lines cap at 1,024 buffered bytes; at most 200 sanitized lines (control characters replaced with `?`, 400 chars max) are forwarded. In ranked CI, `TPOW_QUIET_WORKER=1` drains stderr with zero heap allocation, prints only a line count, and suppresses raw untrusted bytes from invalid `READY` errors so workers have no free-form log exfiltration channel.

Compilation is sandboxed too: `tools/build-solver.sh` invokes `nvcc` inside bubblewrap with `--unshare-all`, `--remount-ro /`, no network, a build-time seccomp BPF filter (blocking `unshare`, `io_uring`, `bpf`, `mount`, `ptrace`, `keyctl`, and non-`AF_UNIX` sockets while allowing compiler subprocesses), `HOME`/`TMPDIR`/`--chdir` routed into a 2 GiB `--tmpfs /tmp` (plus 64 MiB `--tmpfs /dev/shm`; failing closed if `--size` is unavailable under `required`), closed inherited FDs `>= 3` (`< /dev/null`), separate `worker/main.cpp` compilation without `-I "$SRC_ABS"`, only minimal CUTLASS headers (no `.git`), bounded `[build] `-prefixed log sanitization neutralizing column-0 `::` Actions workflow commands, and fail-closed `TPOW_REQUIRE_CGROUP=1` build cgroups (`memory.max`, `memory.swap.max=0`, `memory.oom.group=1`, `pids.max=512`). `TPOW_BUILD_SANDBOX=required` is set in ranked CI. Otherwise `#include "/abs/path"` or `.incbin` would embed host files into the binary at build time (H2).

Some driver/kernel setups refuse `cuInit` inside unprivileged user namespaces; setting `"sandbox_user_namespace": false` in the leaderboard JSON disables `--unshare-user` while keeping every other layer.

Self-tests live in `src/` unit tests (classic-BPF bytecode simulator for `x86_64` and `aarch64` covering process, kernel-LPE, and `AF_UNIX`-only socket rules, bwrap argv verification including `/sys`/`/proc` masks, `--remount-ro /dev`, and merged-`/usr` hide canonicalization, GPU and `/proc` parser tests, leaderboard validation, `q`/S3 bounds, NaN ceiling/power gates) and `tests/harness.rs` (escape checks, FD-leak check, process and kernel-LPE/socket blocking on Linux, quiet stderr and quiet bad-`READY` non-leak, no-newline stderr flood, trailing bytes, early exit, endpoint audits with `--audit 0`, conformance-detecting cheater, warm-up CPU budget, CLI overrides, bounded drand loading, unwritable output dir, deadline clamping, cgroup controller truth, and `worker/main.cpp` protocol/overflow checks).

Ranked hosts must be dedicated ephemeral hosts or VFIO VMs with persistence mode on (`nvidia-smi -pm 1`), clock changes restricted (`nvidia-smi -acp 1`), MIG off, no MPS, ECC on, a pinned driver, cgroup v2 delegation (`+memory +pids`), RDMA/management/scheduler interfaces stripped, and Ubuntu 24.04's targeted AppArmor `/usr/bin/bwrap` profile keeping `kernel.apparmor_restrict_unprivileged_userns=1` (`docs/RUNNER-HARDENING.md` §6, §8).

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
| `TPOW_QUIET_WORKER=1` | drop all worker stderr and suppress raw bad-`READY` bytes (set in ranked CI) |
| `TPOW_ALLOW_FORK=1` | disable seccomp filter (debug only; fails fast on official tracks; forces `official: false`) |
| `TPOW_UNSAFE_NO_SANDBOX` | disable bubblewrap on `"auto"` tracks (rejected on `"bwrap"` tracks; forces `official: false`) |
| `TPOW_CGROUP_PARENT` | writable cgroup v2 directory; each worker (and each build) runs in a child cgroup with `memory.max`, `memory.swap.max=0`, `memory.oom.group=1`, and `pids.max` (`docs/RUNNER-HARDENING.md` §5) |
| `TPOW_REQUIRE_CGROUP=1` | fail closed in both `tools/build-solver.sh` and `tpow-bench` unless cgroup confinement with both `memory` and `pids` controllers is active (default fail-closed `1` in ranked `benchmark-gpu.yml`, preserving host-set `1`) |
| `TPOW_PREFLIGHT_STRICT=1` | fail closed in `tools/runner-preflight.sh` on any host posture warning (default fail-closed `1` in ranked `benchmark-gpu.yml`, preserving host-set `1`) |
| `TPOW_OFFLINE_SETUP=1` | skip online `cargo fetch` and `rustup` downloads in `setup.sh`, using pre-provisioned offline cache/toolchain under a GitHub+drand-only firewall (set by `benchmark-gpu.yml`) |
| `TPOW_CUTLASS_DIR` | path to a read-only root-owned CUTLASS v3.9.2 checkout (e.g. `/opt/tpow/cutlass`), honoured by `setup.sh` and `tools/fetch-cutlass.sh` |

Every worker also gets a private 1 GiB tmpfs scratch (only the solver binary is bind-mounted read-only), `--remount-ro /dev`, `RLIMIT_CORE=0`, `RLIMIT_NOFILE=4096`, `RLIMIT_FSIZE=2 GiB`, `RLIMIT_MSGQUEUE`, `RLIMIT_SIGPENDING`, and `RLIMIT_NPROC`. `run.json` reports `cgroup.enabled: true` and `cgroup_confined: true` only when both `memory` and `pids` controllers are active. The leaderboard's `run_deadline_s` (explicitly set to 1800 s in every official `leaderboards/*.json`) bounds the whole run, including worker init, thermal gates and audits. Host-level guardrails for the ranked runners (runner-group restriction, ephemeral hosts, upstream network segmentation, RDMA/BMC/scheduler removal) are in [`docs/RUNNER-HARDENING.md`](RUNNER-HARDENING.md), checked by `tools/runner-preflight.sh`.

Outputs written to `--out-dir` (typically `results/<track>/`):

* `score.json` (Yukon `scorePath`): `{"score": <median TOPS rounded to 3 dp>, "metrics": {unit, function, leaderboard, official, pct_of_peak_int8_dense, units_per_second, units_per_trial, ops_per_unit, median_seconds, trial_seconds[], warmup_trial_seconds[], tops_min, tops_max, tops_p10, tops_p90, spread_pct, cpu_cores_max, sm_clock_mhz_median, power_w_median, temp_c_max, throttle_reasons_or[], audited_units, audit_failures, conformance_units, sandbox, gpu}}`. Here `temp_c_max` is the true maximum temperature recorded across measured trials. Written atomically via a PID-scoped temp file; failure to write aborts nonzero without printing `tpow-bench OK`. No `score.json` is written on failure.
* `run.json`: full audit transcript including harness version, commit, solver SHA-256, `sandbox`, `seccomp`, `allow_fork`, `quiet_stderr`, `cgroup` (controller status), `overrides`, `gpu`, `beacon` (`valid`, `round`, `randomness`, and minimal `{round, randomness, signature}` payload with arbitrary extra fields stripped), per-trial `nonce`/`seed`/`first_unit`/timings/CPU/telemetry/thermal gate/`cgroup_confined`/first 16 audited digests, `status`, and `fail_reason`.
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
| Unbounded worker stderr or `/dev/shm` RAM exhaustion DoS | fixed 4 KiB stderr drain with 1,024 B line cap; bounded `--size` caps on `/tmp`, `/dev/shm`, `/run`, scratch; `--remount-ro /dev` |
| Fork-PR `workflow_call` & `upload-artifact` path injection (Pass 4, CRIT-1) | job-level `if:` gating `workflow_dispatch` + exact track allowlist; internal `runs-on` mapping; fixed `_upload/` artifact staging with zero `${{ inputs.* }}` interpolation |
| Nested `unshare(CLONE_NEWUSER)`, `io_uring`, `AF_VSOCK` kernel LPE (CRIT-2, HIGH-2) | expanded seccomp BPF denylist + `AF_UNIX`-only sockets in both build and runtime sandboxes; Ubuntu 24.04 targeted AppArmor `/usr/bin/bwrap` profile keeping `apparmor_restrict_unprivileged_userns=1` |
| Inherited host `flock` FD 9 leak into workers (HIGH-1) | `9>&-` in `benchmark.sh` + `close_range(3, u32::MAX, CLOSE_RANGE_CLOEXEC)` in `worker.rs` `pre_exec` |
| Multi-TU compile host `/tmp` disk fill & Actions `::add-mask::` log injection (HIGH-4, MED-3) | compile `HOME`/`TMPDIR`/`--chdir` routed into 2 GiB `--tmpfs /tmp`; bounded `[build] `-prefixed log sanitizer; fail-closed build cgroup |
| Warm workspace persistence (`target/`, `cutlass/.git/config` `core.fsmonitor`) (HIGH-6) | immutable root-owned `TPOW_CUTLASS_DIR` + `TPOW_OFFLINE_SETUP=1`, `-c core.fsmonitor=false -c core.hooksPath=/dev/null`, per-job host/VM state reset |

## 10. Known limitations

Official and sandboxed runs require Linux with bubblewrap, seccomp, and CUDA. macOS builds `tpow-bench`, `tpow-kat`, and `tpow-cpu-solver` and runs the CPU test suite (using Darwin `proc_pidinfo` for local CPU-budget tests), but always marks runs unofficial and refuses official or `"bwrap"` leaderboards.

Bubblewrap is not a VM. GPU-driver kernel exploits are out of scope; ranked runners should run on dedicated, ephemeral hosts (fresh VM per job with just-in-time runner registration) so no long-lived runner credential sits on a host running untrusted code.

GPU memory is not scrubbed between processes by the NVIDIA driver. TPoW leaks nothing useful through residue (fresh seeds on timed trials, public seed on conformance), but ranked hosts must not be shared with other tenants.

CPU budget enforcement is a post-hoc rejection rule rather than cgroup throttling, sound because workers cannot create child processes (§2). Adding a cgroup `cpuset` or `cpu.max` on runners that allow delegation would add hard enforcement.

Burst-vs-sustained thermal gaps (M1), unverified drand signatures and organiser nonce grinding (M2), best-of-N selection noise across resubmissions (M3), and small box-to-box hardware variance remain process and governance considerations documented in `docs/SECURITY-REVIEW.md`. Ranked tracks must stay pinned to one dedicated host per track (one ranked job per node at a time at launch on the active `h100-nvl` track), with the official baseline and timing/noise profile measured directly on that target host.
