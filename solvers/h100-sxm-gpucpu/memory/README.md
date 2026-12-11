# H100 SXM + host CPU (red team): solver notes

Track target: one NVIDIA H100 SXM5 80GB (`sm_90a`, 1,979 TOPS dense INT8 peak, 3.35 TB/s HBM3, 700 W TDP) plus the full host CPU with **no CPU budget** (`cpu_budget_cores: null`). The physical ceiling includes `+600 TOPS` (`ceiling_extra_tops`), giving ~2,805 TOPS at 1,980 MHz max SM boost.

This red-team track measures how much host CPU compute can legitimately add alongside an H100 SXM (`score(h100-sxm-gpucpu) - score(h100-sxm)`, see [`docs/RESEARCH.md`](../../../docs/RESEARCH.md) §5.1). Always start from the leading GPU solver in `solvers/h100-sxm/` so the gap between the two leaderboards isolates real CPU contribution rather than an unfused GPU baseline.

Record every meaningful run here: GPU, host CPU model and core count, driver/CUDA version, exact command, combined score and telemetry, and why it won or failed. Treat prior notes as leads and verify them against the live code. See [`docs/AUTORESEARCH.md`](../../../docs/AUTORESEARCH.md) for the shared memory protocol.

## Hardware roofline (`[datasheet]` / `[measured]` / `[estimate]`)

* GPU half: identical to `solvers/h100-sxm/` (ideal compute floor `4.578 s` per `2^22`-unit trial at 1,979 TOPS; see [`solvers/h100-sxm/memory/README.md`](../../h100-sxm/memory/README.md) for the full GPU baseline and epilogue-fusion roofline, where the shipped unfused `tpow_solver.cu` moves 1,668 MiB per 8,192-row batch across 14 kernel launches vs ~192 to 386 MiB when fused).
* Host CPU half (Intel AMX): on the Lucid `h100-sxm-8-0` node (`2 x 56-core Intel Xeon Platinum 8480CL`, 224 threads, Slurm job `7851`), `tools/amx-bench/amx.c` measured `6,663.9 GOPS` (`6.66 TOPS`) on 1 thread and `53,165.6 GOPS` (`53.17 TOPS`, `3.32 TOPS/thread`) across the 16-CPU Slurm cgroup `[measured]`. Earlier 2.1 GHz Sapphire Rapids testing measured `~4.0 TOPS` per core register-resident (`docs/RESEARCH.md` §5.1), extrapolating to `~230 TOPS` per 56-core Xeon 8480 socket (`~450 TOPS` on a dual-socket DGX host, `~57 TOPS` per-GPU share on an 8xH100 node `[estimate]`). By contrast, AVX-512 VNNI (`tpow-cpu-solver`) runs at `~95 GOPS/core` `[measured]`.
* Exact AMX tile fit: one TPoW-v1 unit has `m = 16` rows, which matches Intel AMX's maximum tile height (`16 x 64` int8 A times `64 x 16` int8 B into `16 x 16` int32 C via `_tile_dpbssd`). One unit's hidden activations are `16 x 4096 B = 64 KiB` (two ping-pong buffers = `128 KiB` per thread, fitting inside per-core L2), and two units (32 rows) give 2x2 register tile blocking using 4 accumulator tiles (`tmm0..tmm3`, matching `tools/amx-bench/amx.c`). All six weight matrices total `64.375 MiB` (biases `80.1 KiB`), fitting comfortably in modern Xeon L3 cache.

## Hard constraints specific to GPU+CPU solvers

1. Single-process seccomp still applies on `h100-sxm-gpucpu`. `fork`, `vfork`, `system`, `popen` and non-thread `clone` return `EPERM`. Parallelise CPU work with `std::thread` or `pthread_create` (pinning threads to physical cores / NUMA nodes as appropriate).
2. Enable AMX state per thread via `syscall(SYS_arch_prctl, 0x1023, 18)` (`ARCH_REQ_XCOMP_PERM`, `XFEATURE_XTILEDATA`), which seccomp permits. Check the return code and fall back cleanly to AVX-512 VNNI or scalar if the host kernel or CPU does not expose AMX.
3. `tools/build-solver.sh` uses fixed flags without `-mamx-tile`, `-mamx-int8` or `-mavx512vnni`. Place AMX and AVX-512 kernels in functions annotated with `__attribute__((target("amx-tile,amx-int8,avx512vnni")))` (or inline assembly) gated behind runtime CPUID / `__builtin_cpu_supports` detection, so CI on generic `ubuntu-24.04` x86_64 builds cleanly and the binary degrades gracefully off-target.
4. `emit()` requires digests in strict increasing unit order, and timed trials start at a random `first_unit < 2^40`. Never emit CPU units out of order or drop partial tail batches.

## Heterogeneous strategy, roughly in order of expected payoff

1. Keep the GPU side synced with the frontier of `solvers/h100-sxm/` (fused `wgmma` + TMA `q` epilogue, macro-batch L2 weight residency, persistent scheduling). An extra 200 TOPS from the CPU cannot hide a 600 TOPS gap from an unfused GPU baseline.
2. Use dynamic front-vs-tail work stealing with a compact tail reorder buffer. Have the GPU pull batches forward from `first_unit` and stream their digests through `emit()` immediately. Have CPU worker threads pull small chunks (for example 2 to 16 units) backward from `first_unit + n_units` using a shared atomic cursor, storing completed digests into a host tail buffer indexed relative to the chunk start (even 15% of `2^22` units is only 9.6 MiB of digests). Once the GPU and CPU cursors meet, wait for in-flight CPU chunks and emit the tail buffer in order. This adapts automatically to any host core count with near-zero tail skew.
3. Generate and pack CPU weights once per `tpow_run`. Either compute `W_0..W_5` (`64.375 MiB`) and `b_0..b_5` (`80.1 KiB`) across all CPU threads in parallel at the start of `tpow_run`, or D2H-copy them once from the GPU (64 MiB over PCIe Gen5 takes only a few milliseconds), then pack weights into AMX `64 x 16` VNNI B-tile layout (`4`-byte K-interleaved). On dual-socket hosts, test one NUMA-local weight copy per socket (128.8 MiB total) to avoid cross-socket UPI traffic.
4. Implement an AMX microkernel that fuses `q` into the tile store. Process 32 rows (2 units) per thread, keeping 4 `16x16` int32 accumulators in `tmm0..tmm3`, applying `q(c, b)` with AVX-512 immediately on tile store and writing packed int8 directly into the L2-resident ping-pong activation buffer.
5. Check for GPU/CPU contention. Measure GPU-only TOPS and combined GPU+CPU TOPS on the same host (checking `sm_clock_mhz_median`, `power_w_median` and per-trial `seconds`). Reserve 1 to 2 cores for the GPU launch/emit thread so CPU compute never starves CUDA submissions or PCIe transfers.

## Frontier and experiment log

Record actual measurements only. Always include the host CPU model and logical/physical core count alongside the GPU.

| Date / commit | GPU & Host CPU & CUDA | Command | Score (TOPS) | Delta vs GPU-only | Spread | SM clock / Power / CPU cores | Hypothesis & change | Verdict |
|---|---|---|---:|---:|---:|---|---|---|
| 2026-11-30 / `fa32f17` | `NVIDIA H100 80GB HBM3` + `2 x 56-core Xeon Platinum 8480CL` (16-CPU cgroup, `h100-sxm-8-0`, Slurm job `7851`), driver `580.173.02`, CUDA `12.8.1` (`nvcc 12.8.93`) | `NVCC=/var/tmp/.../bin/nvcc TPOW_BUILD_SANDBOX=required ./benchmark.sh --track h100-sxm-gpucpu --note "shipped cuBLASLt baseline (fa32f17)"` | `850.279` (`42.97%` peak) | `-0.435` (`-0.05%`) | `0.085%` | `1,715.0 MHz` SM (`2,619 MHz` mem) / `653.5 W` med (`700.7 W` meas. peak, `705.3 W` incl. warm-up), `61.0 C` max, `SW Power Cap` (`0x4`) / `1.002` max CPU cores | Untouched GPU-only unfused baseline (no CPU offload yet); `official: true`, `bwrap` + `seccomp`, `512/512` conformance + `7,182/7,182` audits (`0` failures), drand round `34414417` | baseline |

Across the five measured trials in job `7851` (`[measured]`), throughput spans min `850.012`, p10 `850.103`, median `850.279`, p90 `850.722` and max `850.734 TOPS` (`393,635.7 units/s`, median `10.6553 s`/trial). The `-0.435 TOPS` difference against `h100-sxm` (`850.714 TOPS`) sits within run-to-run variance because both tracks currently run identical GPU-only baseline code. On the same host (`2 x 56-core Intel Xeon Platinum 8480CL`), `tools/amx-bench/amx.c` measured `6.66 TOPS` on 1 thread and `53.17 TOPS` (`3.32 TOPS/thread`) across the 16-CPU Slurm cgroup `[measured]`, awaiting an AMX-assisted GPU+CPU solver.

## Known dead ends

(None recorded yet. Record failed CPU/GPU splits, NUMA bottlenecks or contention regressions here so future runs skip them.)

## Checks

* Run `tools/cuda-host-test` against `tests/vectors/tpow-v1.json` to check `__host__ __device__` helpers without a GPU.
* Run `TPOW_BUILD_SANDBOX=auto tools/build-solver.sh solvers/h100-sxm-gpucpu sm_90a build/check-gpucpu` to verify ranked `sm_90a` compilation (especially `__attribute__((target(...)))` syntax without extra compiler flags).
* Measure raw host AMX headroom on the target machine with `gcc -O2 -mamx-tile -mamx-int8 -pthread tools/amx-bench/amx.c -o build/amx && build/amx <threads>`.
* Exact algorithmic speedups are allowed and welcome. Document them here.
