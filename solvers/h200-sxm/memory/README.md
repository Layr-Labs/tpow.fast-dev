# H200 SXM: solver notes

Track target: one NVIDIA H200 SXM 141GB (`sm_90a`, 132 SMs, 1,979 TOPS dense INT8 at 1,830 MHz reference clock, 4.8 TB/s HBM3e, 50 MiB L2, 228 KiB SMEM per SM, stock 700 W TDP, `<= 2.0` average CPU cores across all timed trials, physical ceiling ~2,205 TOPS at 1,980 MHz max boost).

Record every meaningful run here: what changed, GPU, driver/CUDA version, exact command, score and telemetry, and why it won or failed. Treat notes from earlier contributors and agents as leads, verify them against the live code and re-run before relying on a claim. See [`docs/AUTORESEARCH.md`](../../../docs/AUTORESEARCH.md) for the shared memory protocol.

## What differs from H100 SXM

H200 has the same Hopper compute die, L2 cache (50 MiB), SMEM (228 KiB/SM) and 700 W board power limit as H100 SXM, so fused `sm_90a` kernels from `solvers/h100-sxm/` carry over directly. Always port winning kernels from `h100-sxm` (citing the source commit in the log below) and then re-tune for H200's memory and power differences:

* HBM3e bandwidth is `4.8 TB/s` (`1.43x` H100's `3.35 TB/s`), dropping the dense INT8 ridge point from `591` to `412 ops/byte`. Unfused or partially fused kernels benefit immediately on H200, while deeply fused kernels become compute- and power-bound and should converge toward H100.
* HBM3e capacity is `141 GB` (`1.76x` H100's `80 GB`). A full `2^22`-unit trial has `67,108,864` rows, so one hidden activation matrix is `256 GiB` and still cannot fit in VRAM all at once. Double-buffered macro-batches of 16,384 to 131,072 rows (64 to 512 MiB per buffer) or even larger layer-major staging fit comfortably without memory pressure.
* HBM3e and SM power split under the same 700 W TDP can differ from H100's HBM3. Measure `sm_clock_mhz_median` and `power_w_median` directly on H200 when tuning tile shapes, cluster multicast and macro-batch sizes.

## Shipped baseline anatomy (`tpow_solver.cu`)

The shipped baseline is identical to `solvers/h100-sxm/tpow_solver.cu`: deliberately unfused, 512 units (`8,192` rows) per batch, 14 kernel launches per batch (1 PRG fill, 2 launches per layer across 6 layers, 1 digest) serialised on one stream. With `beta = 0`, cuBLASLt writes int32 `C` without reading it, and `requant_kernel` reads `C` back to write int8 activations.

Exact HBM traffic and H200 roofline floor per 8,192-row batch (`[datasheet]` / `[estimate]`):

| Stage | Launches / batch | Ops (GOP) | Unfused HBM traffic | Unfused HBM time at 4.8 TB/s | Ideal compute time at 1,979 TOPS |
|---|---:|---:|---|---:|---:|
| `x0` PRG + embed (`4096x64`) | 3 | 4.29 (0.39%) | **289.3 MiB** (incl. 256 MiB `C` round-trip) | 63.2 us | 2.2 us |
| 1 hidden layer (`4096x4096`) | 2 | 274.88 | **336.0 MiB** (16 `W` + 32 `X` + 256 `C` + 32 `X'`) | 73.4 us | 138.9 us |
| All 4 hidden layers | 8 | 1,099.51 (99.42%) | **1,344.0 MiB** (1,280 MiB if `W` hits L2) | 293.6 us | 555.6 us |
| Head (`32x4096`) + digests | 3 | 2.15 (0.19%) | **34.6 MiB** | 7.6 us | 1.1 us |
| **Total per 8,192-row batch** | **14** | **1,105.95** | **1,667.9 MiB** (1.75 GB) | **364.4 us** | **558.8 us** |

Ideal compute floor for a full `2^22`-unit trial (`9.060 x 10^15` ops) is `4.578 s` at 1,979 TOPS.

| Configuration (8,192 rows) | Hidden layer HBM traffic | Hidden layer AI | Full-batch HBM traffic | Full-batch HBM time at 4.8 TB/s |
|---|---:|---:|---:|---:|
| Unfused baseline (cold `W`) | 336 MiB | 780 ops/B | 1,668 MiB | 364.4 us |
| Epilogue-fused `q`, 6 separate layers (cold `W`) | 80 MiB (-76.2%) | 3,277 ops/B | 386 MiB (-76.9%) | 84.3 us |
| Epilogue-fused `q`, L2-resident `W` + embed fused into L1 + head fused into L4 | 64 MiB (-80.0% vs L2-`W` unfused) | 4,096 ops/B | ~192 MiB (-88.5%) | 41.9 us |

All six weight matrices total `64.375 MiB` (`4 x 16 MiB` hidden > `50 MiB` L2), so 8,192-row batches evict weights from L2 every batch on H200 just as on H100.

## Headroom, roughly in order of expected payoff

1. Port the best fused `sm_90a` epilogue kernel (`wgmma.mma_async` + TMA + in-register `q`) from `solvers/h100-sxm/`. Even with 4.8 TB/s HBM3e, removing the 256 MiB int32 round-trip per hidden and embed layer cuts 280 us/batch of memory traffic and frees power for tensor-core clocks.
2. Sweep macro-batch sizes and layer-major scheduling for L2 residency of the 16 MiB `W_l` matrices. With 141 GB of HBM3e and 4.8 TB/s bandwidth, activation buffer size is unconstrained; focus on the smallest macro-batch that pins `W_l` in L2 and saturates 132 SMs without delaying final pipe emission (64 MiB total digests across a full trial).
3. Use persistent warp-specialised kernels, 2-CTA clusters with TMA multicast of `W`, and embed/head fusion (embed + `q` in layer 1's producer; head + digest in layer 4's epilogue) to reach the ~192 MiB/batch floor.
4. Re-tune under H200's 700 W power curve. Compare `sm_clock_mhz_median`, `power_w_median` and `throttle_reasons_or` against `h100-sxm` to see whether HBM3e's lower energy per byte shifts the optimal tile schedule.
5. Keep host CPU usage well under `2.0` cores across all timed trials (`cudaDeviceScheduleBlockingSync` if using multiple host threads) and honour random `first_unit < 2^40` in 64-bit math.

## Frontier and experiment log

Record actual measurements only. Leave unmeasured cells blank or `pending`; never copy H100 TOPS into this table without re-running on H200.

| Date / commit | Hardware & CUDA | Command | Score (TOPS) | % peak | Spread | SM clock / Power / CPU | Hypothesis & change | Verdict |
|---|---|---|---:|---:|---:|---|---|---|
| baseline (`tpow_solver.cu`) | H200 SXM 141GB | `./benchmark.sh --track h200-sxm --note "baseline"` | pending | pending | pending | pending | Unfused cuBLASLt + separate `requant_kernel`, 512-unit batches | baseline |

## Known dead ends

(None recorded yet. Record reverted changes with measured deltas and root causes so future contributors and agents skip them.)

## Checks

* Run `tools/cuda-host-test` against `tests/vectors/tpow-v1.json` to check `__host__ __device__` helpers without a GPU.
* Run `TPOW_BUILD_SANDBOX=auto tools/build-solver.sh solvers/h200-sxm sm_90a build/check-h200` to verify ranked `sm_90a` compilation.
* Exact algorithmic speedups are allowed and welcome. Document them here.
