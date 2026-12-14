# Agent guide

You are optimising a GPU solver in `solvers/<track>/` for a ranked TPoW-v1 leaderboard. The **active launch track is `h100-nvl`** (`NVIDIA H100 NVL 94GB` PCIe, `400 W`, `<= 55 C` thermal gate); `h100-sxm`, `h200-sxm` and `h100-sxm-gpucpu` are scaffolded candidate future tracks (inactive until dedicated runners are attached). Before touching code, read [`README.md`](README.md) (contract), [`SPEC.md`](SPEC.md) (normative math), [`worker/tpow_solver.h`](worker/tpow_solver.h) (C ABI), `solvers/<track>/memory/README.md` (prior notes and roofline math) and the current solver sources in `solvers/<track>/`.

## Hard rules

* Edit only `solvers/<track>/`. Ranked CI rejects any commit that modifies files outside that directory.
* Keep `solvers/<track>/` to regular files and directories (no symlinks, special files or submodules), total size `<= 8 MiB` (`8,388,608` bytes) including `memory/`, and filenames using only `[A-Za-z0-9._/-]` with no leading `-` segment.
* Put compiled translation units (`*.cu`, `*.cpp`) directly at the top level of `solvers/<track>/`. `tools/build-solver.sh` collects sources with `find -maxdepth 1`; subdirectories work for headers (`.cuh`/`.h`) and `memory/` notes only.
* Build and run happen offline inside bubblewrap. Use only CUDA (`>= 12.4`), cuBLAS/cuBLASLt, pinned CUTLASS/CuTe (`v3.9.2`), PTX and inline assembly. Do not try to fetch external code.
* Outputs must be bit-exact with zero tolerance. Never special-case seeds or unit indices, approximate `q`, cache across seeds, detect conformance/audit runs or probe the sandbox and runner. Every timed trial uses fresh private randomness after `READY` and audits 1,026 units on the CPU after your output is received.
* Exact algorithmic speedups (faster exact integer matmul, exact power-reducing operand encodings, better fusion or scheduling) are allowed and valuable. Document them in `memory/`.

## Runtime traps to avoid

* Single-process seccomp applies on all tracks, including the candidate `h100-sxm-gpucpu` track. `fork`, `vfork`, `system`, `popen` and non-thread `clone` fail with `EPERM`. Use `std::thread` or `pthread_create` (and `arch_prctl` for Intel AMX on `h100-sxm-gpucpu`).
* Never call `exit()` or `_exit()` after emitting the final digest. Return `0` from `tpow_run` so `worker/main.cpp` waits until the harness finishes `/proc` CPU accounting and kills the worker. Emit *exactly* `n_units` digests in strict increasing unit order; trailing bytes fail the trial.
* On GPU-only tracks (`h100-nvl`, plus candidate tracks `h100-sxm` and `h200-sxm`), average CPU usage must stay `<= 2.0` cores across every timed trial (warm-up and measured). CUDA's default `cudaEventSynchronize` busy-spins one full CPU core per waiting thread. If you use multiple host threads, call `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` before context creation or keep synchronisation to a single host thread, and watch `cpu_cores_max` in `score.json`.
* `first_unit` is `0` during conformance and uniformly random below `2^40` in every timed trial (valid domain `first_unit + n <= 2^59`). Keep all unit, row and PRG block counter math in 64-bit unsigned integers (`uint64_t`), honour `first_unit` everywhere, and handle any `n_units` that is not a multiple of your batch size. A bug here passes conformance and fails trial 0.
* Ranked CI sets `TPOW_QUIET_WORKER=1`, dropping worker `stderr` completely. Debug locally; do not rely on stderr output in ranked CI logs.
* Use `tpow_init` (untimed, 300 s timeout) for allocations, cuBLASLt/CUTLASS algorithm search, CUDA graph capture and warm-up with a dummy seed. Keep `tpow_run` (timed, 600 s timeout) strictly to seed-dependent work, and stream completed batches through `emit()` while later batches run.

## Commands

```bash
# One-time setup per environment
./setup.sh --track local-gpu                         # any Linux NVIDIA GPU
./setup.sh --track h100-nvl                          # active ranked launch hardware
./setup.sh --track dev-cpu                           # CPU-only smoke test (Linux or macOS)

# Full benchmark runs
TPOW_SOLVER_SRC=solvers/h100-nvl ./benchmark.sh --track local-gpu --note "baseline"   # 262,144 units/trial, native arch, unofficial
./benchmark.sh --track h100-nvl  --note "idea"       # active ranked contract (2^22 units, 2+5 trials)

# Fast inner-loop dev run (overrides always mark official=false; never log as ranked scores)
TPOW_SOLVER_SRC=solvers/h100-nvl ./benchmark.sh --track local-gpu --units 8192 --warmup 0 --trials 1 --audit 64 --note "quick test"
```

`local-gpu` compiles `solvers/h100-sxm/` by default unless you set `TPOW_SOLVER_SRC=solvers/h100-nvl` (or `solvers/<track>`).

Correctness debugging without wasting full trials:

```bash
# Check __host__ __device__ helpers (q, SHA-256, PRG) against KATs without a GPU (sandboxed)
tools/run-host-test.sh solvers/h100-nvl tests/vectors/tpow-v1.json 2

# Reproduce exact expected digests when conformance or an audit reports a mismatch
./target/release/tpow-kat digests tpow-v1 <seed-hex> <first_unit> <n>

# Verify sm_90a compilation with the exact ranked flags and sandbox
TPOW_BUILD_SANDBOX=auto tools/build-solver.sh solvers/<track> sm_90a build/check-sm90a
```

## Iteration discipline

1. Read `solvers/<track>/memory/` and inspect the live solver before planning edits. Notes may come from earlier runs or other agents: treat them as leads, check them against the current code and do not re-test documented dead ends unless the bottleneck changed.
2. Measure an untouched baseline on your actual GPU first. Record the hardware, CUDA version, exact command, score and telemetry before making any code change.
3. Profile before rewriting. Use Nsight Compute (`ncu`) for tensor-core pipe utilisation, HBM bytes moved, L2 hit rate, register pressure and warp stalls, and Nsight Systems (`nsys`) for launch gaps, stream overlap and host stalls. Write down a specific roofline hypothesis before every edit: which bottleneck moves and roughly how many microseconds per batch or TOPS it should gain.
4. Change one thing at a time. Verify bit-exact correctness on a fast override run (or `host_test`) before running full trials.
5. Read the full telemetry in `results/<track>/score.json` and `run.json`, not just the headline TOPS: check `spread_pct`, `sm_clock_mhz_median`, `power_w_median`, `temp_c_max`, `throttle_reasons_or` and `cpu_cores_max`. Random-data INT8 GEMMs on Hopper are power-limited at the board limit (`400 W` on `h100-nvl`, `700 W` on candidate SXM tracks), so moving fewer bytes can raise sustained SM clocks even when raw compute stays constant.
6. Beware ~1% run-to-run noise. Do not keep a +0.3% score bump as a win unless repeated runs or profiler counters confirm a real reduction in stalls, HBM traffic or power draw. Revert regressions cleanly instead of stacking speculative changes.
7. Before submitting through Yukon (`yukon run`, `yukon submit`), run the track's full benchmark without CLI overrides (or full `local-gpu` if developing off-target), check `sm_90a` compilation and verify `du -sb solvers/<track>` stays well below `8,388,608` bytes.

## Compounding memory notes

Update `solvers/<track>/memory/README.md` before finishing a session or submitting. Longer kernel analyses or profiling summaries can live in separate short markdown files under `solvers/<track>/memory/` and be linked from `memory/README.md`.

Record for every meaningful experiment (both kept improvements and reverted dead ends):

* date or commit, GPU model, driver and CUDA version,
* exact command run (note if dev overrides were used),
* measured score (TOPS), `%` of peak, spread, median SM clock, median power and max CPU cores,
* hypothesis, what changed, verdict (`kept`, `reverted`, `dead-end` or `inconclusive`) and why.

Never commit binaries, `.ncu-rep`/`.nsys-rep` files or extrapolated/unmeasured numbers. If an idea failed because of register spills, bank conflicts or power throttling, say so plainly so the next contributor or agent on Yukon starts further ahead. Full multi-agent protocol is in [`docs/AUTORESEARCH.md`](docs/AUTORESEARCH.md).

## Where the time goes

Read the track-specific roofline breakdown in `solvers/<track>/memory/README.md`. On `h100-nvl` (active launch track) and candidate GPU-only tracks (`h100-sxm`, `h200-sxm`), the single biggest lever is fusing `q` into a Hopper `sm_90a` INT8 GEMM epilogue (CUTLASS 3.x / CuTe warp-specialised TMA + `wgmma.mma_async`), eliminating the 128 MiB int32 HBM round-trip on every hidden and embed layer. After epilogue fusion come larger macro-batches for L2 residency of the 16 MiB weights, persistent kernels with cross-batch overlap, embed/head fusion and power efficiency under the `400 W` (`h100-nvl`) board power cap. On the candidate `h100-sxm-gpucpu` track, start from the best GPU kernel and add multi-threaded host AMX/AVX-512 work-stealing with ordered digest emission.
