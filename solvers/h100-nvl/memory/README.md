# H100 NVL: solver notes

**Active launch track** (one ranked job per node at a time). Track target: one NVIDIA H100 NVL 94GB (`sm_90a`, 132 SMs, 1,670.5 TOPS dense INT8 at 1,545 MHz reference clock, 3.9 TB/s HBM3, 60 MiB L2, `400 W` board power limit, `<= 55 C` thermal gate, `<= 2.0` average CPU cores across all timed trials, physical ceiling ~1,988 TOPS at 1,785 MHz max clock).

> **Pre-launch baseline notice:** The `646.732 TOPS` entry below was measured on a separate pre-launch confidential-computing test VM, not on the dedicated ranked launch host. The official `h100-nvl` baseline score, verifier runtime, and run-to-run noise/thermal profile will be re-measured and recorded on the dedicated ranked `h100-nvl` host before opening submissions.

Record every meaningful run here: what changed, GPU, driver/CUDA version, exact command, score and telemetry, and why it won or failed. Treat notes from earlier contributors and agents as leads, verify them against the live code and re-run before relying on a claim. See [`docs/AUTORESEARCH.md`](../../../docs/AUTORESEARCH.md) for the shared memory protocol.

## What differs from H100 SXM

H100 NVL is the Hopper die of H100 SXM on an air-cooled PCIe card, so `sm_90a` kernels from `solvers/h100-sxm/` build and run unchanged. Port winning kernels from `h100-sxm` (citing the source commit in the log below) and then re-tune, because the limits sit elsewhere. Scores on the two tracks are not comparable.

| | H100 NVL | H100 SXM | Source |
|---|---|---|---|
| Board power limit | `400 W` (driver default `310 W`, settable `200-400 W`) | `700 W` (default and maximum) | `[measured]` `nvidia-smi` |
| Max SM clock | `1,785 MHz` | `1,980 MHz` | `[measured]` `nvidia-smi` |
| SMs / L2 cache | `132` / `60 MiB` | `132` / `50 MiB` | `[measured]` CUDA device attributes |
| Dense INT8 peak | `1,670.5 TOPS` (`3,341` with sparsity) | `1,979 TOPS` (`3,958` with sparsity) | `[datasheet]` |
| HBM3 | `94 GB`, `3.9 TB/s` | `80 GB`, `3.35 TB/s` | `[datasheet]` |
| Untouched baseline (pre-launch dev ref) | `646.732 TOPS` at `385.2 W`, `1,191.5 MHz` median SM clock | `854.769 TOPS` at `652.9 W`, `1,721.9 MHz` median SM clock | `[measured]` pre-launch dev hosts (official ranked-host baseline pending) |

The NVL peak equals `528` tensor cores x `2,048` ops per cycle at `1,545 MHz` (`[estimate]`, same arithmetic as the `1,830 MHz` SXM reference), and the dense INT8 ridge point is `1,670.5 TOPS / 3.9 TB/s = 428 ops/byte` (SXM: `591`).

The untouched baseline is `24%` slower here than on SXM and sits on the `400 W` software power cap for the whole trial: its SMs run at `67%` of the maximum clock, against `87%` on SXM. Watts spent moving int32 `C` through HBM are watts the tensor cores do not get, so expect power to bind harder here than bandwidth.

What that means for this track:

* The harness checks `power.limit` against `400 W` (`power_limit_w` in `leaderboards/h100-nvl.json`), the highest limit the card accepts, instead of the driver default. A card left at its `310 W` default fails the hardware gate until the host operator runs `nvidia-smi -pl 400`.
* The thermal gate is `55 C` here, not `45 C`. With a CUDA context open the idle card holds about `100 W` and levels off at `47-48 C`, so a `45 C` gate never passes: it timed out at `180 s` before 6 of the 7 trials. On the pre-launch dev host (`[measured]`, same baseline): `45 C` gate `649.182 TOPS` in a `21 min` run, `50 C` gate `647.260 TOPS` with `46-67 s` waits, `55 C` gate `646.732 TOPS` with `11-22 s` waits and a `4.4 min` run. The three scores span `0.4%`. Exact wait times and run duration must be re-verified on the dedicated ranked `h100-nvl` host.
* The pre-launch dev VM these reference numbers came from had GPU confidential-computing (CC) mode on and DevTools mode off (`nvidia-smi conf-compute -f`, `-d`). Tools that need GPU performance counters are not expected to work under CC mode (`ncu` not tried); profile on a non-CC Hopper card.

## Shipped baseline anatomy (`tpow_solver.cu`)

The shipped baseline is identical to `solvers/h100-sxm/tpow_solver.cu`: deliberately unfused, 512 units (`8,192` rows) per batch, 14 kernel launches per batch serialised on one stream. The per-batch HBM traffic tables in [`solvers/h100-sxm/memory/README.md`](../../h100-sxm/memory/README.md) follow from `SPEC.md` shapes alone and apply here unchanged (`1,667.9 MiB` per batch unfused); only the conversion to time changes with bandwidth and clock.

All six weight matrices total `64.375 MiB`, still more than the `60 MiB` L2, so cycling through every layer per batch evicts weights here as on SXM.

## Frontier and experiment log

Record actual measurements only. Leave unmeasured cells blank or `pending`; never copy H100 SXM TOPS into this table without re-running on H100 NVL.

| Date / commit | Hardware & CUDA | Command | Score (TOPS) | % peak | Spread | SM clock / Power / CPU | Hypothesis & change | Verdict |
|---|---|---|---:|---:|---:|---|---|---|
| 2026-12-03 / `42a1a70` + track addition | `NVIDIA H100 NVL` (pre-launch dev VM, persistence mode on, GPU confidential computing on), driver `570.211.01`, CUDA `12.8.1` (`nvcc 12.8.93`), user-level `bubblewrap 0.9.0` | `TPOW_BUILD_SANDBOX=required TPOW_QUIET_WORKER=1 ./benchmark.sh --track h100-nvl` | `646.732` | `38.72%` | `0.027%` | `1,191.5 MHz` SM (`2,619 MHz` mem) / `385.2 W` med (`405.3 W` peak), `68.0 C` max, `SW Power Cap` (`0x4`) / `1.002` max CPU cores | Untouched baseline (`tpow_solver.cu`, identical to `h100-sxm`): unfused cuBLASLt + separate `requant_kernel`, 512-unit batches; `official: true`, `bwrap` + `seccomp`, `512/512` conformance + `7,182/7,182` audits (`0` failures), drand round `34500473`. Worker init took `4.1-6.4 s` per trial (untimed), vs `0.3 s` on the pre-launch SXM host. Official launch-host baseline pending re-measurement | pre-launch ref |
| 2026-12-15 / `325579d` | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`, `nvcc 13.4.92`, `bwrap 0.11.1`) | Official dev baseline (`benchmark.sh --track h100-nvl`) | `650.147` | `38.92%` | `0.591%` | `1,193.7 MHz` SM / `378.4 W` med, `67 C` max, `SW Power Cap` (`0x4`) / `1.002` max CPU cores | Official dev baseline (`2^22` units, 2+5 trials, `7,182` audits, `0` failures). Local dev override check (`262,144` units, 1+2 trials) scored `673.358 TOPS` (`0.841 s`, `202 W` transient before 400 W saturation) | baseline |
| 2026-12-15 / iter 1 | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`) | Official CI (`b6932d5b-fd05-42fb-b9de-4472b05cbe7f`) | `688.854` | `41.24%` | `0.680%` | `1,240.7 MHz` SM / `375.1 W` med / `0.070` CPU cores | Promoted (+5.95%): macro-batch 2048, L2 persisting weight window, cuBLASLt top-32 autotuning, `requant16_kernel`, `cudaEventBlockingSync`. Local 1M check was `703.766 TOPS` | kept (promoted #1) |
| 2026-12-15 / iter 2 | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`) | Official CI (`da8a48a8-52f9-4215-b4cc-ec6fe9a9846b`) | `738.924` | `44.23%` | `0.719%` | `1,212.8 MHz` SM / `376.3 W` med / `0.074` CPU cores | Promoted (+7.27% vs Sub #1, +13.65% vs base): PTX `m16n8k32` fused Embed (`4096x64`) + `q(c,b)`, word-aligned 9-block SHA-256 `unit_digest_512`, `aux_stream` weight PRG & D2H overlap. Local 1M check was `751.961 TOPS` | kept (promoted #2) |
| 2026-12-15 / iter 3 (exp) | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units 1048576 --warmup 1 --trials 2 --audit 128` (dev override) | `740.310` | `44.32%` | `0.064%` | `1,418.7 MHz` SM / `315.7 W` med / `0.069` CPU cores | Tested custom `m16n8k32` fused Head+q+SHA256 (1-unit/CTA `738.186` and 8-unit/CTA `740.310`): regressed `-1.5%` vs cuBLASLt Head because Head `int32 C` is only `4 MiB` (L2-resident) while strided `X_5` reads were uncoalesced; reverted head kernel | reverted |
| 2026-12-15 / iter 3 | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`) | Official CI (`ea4e3641-86c0-4803-9bfc-533016d71203`) | `785.496` | `47.02%` | `0.245%` | `1,352.1 MHz` SM / `368.4 W` med / `0.069` CPU cores | Promoted (+6.30% vs Sub #2, +20.82% vs base): first CUTLASS 3.9.2 `sm_90a` TMA+`wgmma` fused `q(c,b)` EVT (`128x128x128` Coop, `1x1x1`, `Sm90ColBroadcast`, `ElementC=void`). SM clock jumped `+139 MHz` (`1212.8 -> 1352.1 MHz`) at `368.4 W`. Local 1M check was `796.438 TOPS` | kept (promoted #3) |
| 2026-12-15 / iter 4 | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`) | Official CI (`2838cd10-6956-4c5f-9aa5-94a0bcfd9c05`) | `910.071` | `54.48%` | `0.434%` | `1,349.0 MHz` SM / `364.1 W` med / `0.075` CPU cores | Promoted (+15.86% vs Sub #3, +39.98% vs base): widened CUTLASS fused EVT CTA tile to `128x256x128` Cooperative (`MMA_64x256x32`) + cached per-layer `CachedOp` TMA descriptors once in `tpow_init`. Local 1M check was `918.164 TOPS` | kept (promoted #4) |
| 2026-12-15 / iter 5 | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`) | Official CI (`ccd9e27d-6ee3-4804-a6fb-9d07b18bbe2d`) | `969.177` | `58.02%` | `0.256%` | `1,323.9 MHz` SM / `365.1 W` med / `0.076` CPU cores | Promoted (+6.49% vs Sub #4, +49.07% vs base): defined `NDEBUG` before CUTLASS/CuTe includes to strip `CUTE_ASSERT`/`__assertfail` (`CALL.ABS.NOINC`, `BPT.TRAP`) from `PipelineTmaAsync`, eliminating `ptxas C7510` and `IGMMA.64x256x32` pipeline serialization. Local 1M check was `977.613 TOPS` | kept (promoted #5) |
| 2026-12-15 / iter 6 | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`) | Official CI (`50fb4c80-aa3e-445f-84aa-f16599d5dd25`) | `997.242` | `59.70%` | `0.104%` | `1,308.2 MHz` SM / `362.3 W` med / `0.081` CPU cores | Promoted (+2.90% vs Sub #5, +53.39% vs base): replaced custom Ampere `m16n8k32` `fused_embed_k64_kernel` on Layer 0 (`4096 x 64`) with CUTLASS 3.9.2 Hopper `sm_90a` TMA + `wgmma` Warp-Specialized Pingpong (`64x256x64` tile, `MMA_64x256x32`, `1x1x1`, `TmaWarpSpecialized` epilogue) + cached TMA descriptors. Local 1M check was `1,007.155 TOPS` | kept (promoted #6) |
| 2026-12-15 / iter 7 | `NVIDIA H100 NVL` (`p02-lucid-gpu01.maas`, driver `595.112.07`, CUDA `13.4`) | `./benchmark.sh --track h100-nvl --units 1048576 --warmup 1 --trials 2 --audit 128` (dev override) | `1,028.989` | `61.60%` | `0.385%` | `1,464.5 MHz` SM / `292.4 W` med, `55 C` max / `0.027` CPU cores | Scaled macro-batch `kBatchUnits` from `2048` (`32,768` rows) to `8192` (`131,072` rows; also tested `4096` units = `1,027.498 TOPS`) and removed per-batch `cudaStreamSetAttribute` L2 persisting-window churn (`set_l2_window`) + `32 MiB` persisting carveout so all `60 MiB` L2 operates as unified demand cache (`+2.17%` over iter 6 local 1M check, `-5.7 W`, CPU cores down from `0.085` to `0.027`). | kept (sub #7) |

## Known dead ends

* Custom PTX `mma.m16n8k32` fused Head (`32x4096`) + `q` + SHA-256 kernels (1-unit/CTA Split-K: `738.186 TOPS`; 8-unit/CTA warp-per-unit: `740.310 TOPS` on 1M-unit local check, `-1.5%` vs Iteration 2's `751.961 TOPS` cuBLASLt Head): Head `int32 C` is only `4 MiB` (L2-resident), whereas strided `uint32_t` `X_5` reads broke 128-byte HBM coalescing.
* Hopper threadblock cluster TMA multicast (`2x1x1`, `1x2x1`, `2x2x1`) on `128x256x128` Cooperative hidden GEMMs (`1,032.3`, `1,000.4`, `999.8 TOPS` steady-state vs `1,054.8 TOPS` for `1x1x1`): `W_l` (`16 MiB`) is already L2-resident across the macro-batch, so cluster synchronization barriers cost more than multicast saves.
* `KernelTmaWarpSpecializedPingpong` (`64x256x128`) on hidden `4096x4096` layers under `400 W` (`963.0 TOPS`, `2.488 T/W`, `1,018 MHz` vs `1,054.8 TOPS`, `2.703 T/W`, `1,234 MHz` for `128x256x128` Cooperative): halving M-tile height from `128` to `64` doubles `X_l` TMA/SMEM read energy per MAC, throttling SM clocks by `-216 MHz` under the `400 W` cap.

## Checks

* Run `tools/run-host-test.sh solvers/h100-nvl tests/vectors/tpow-v1.json 2` to check `__host__ __device__` helpers against KATs inside bubblewrap without a GPU.
* Run `TPOW_BUILD_SANDBOX=auto tools/build-solver.sh solvers/h100-nvl sm_90a build/check-h100-nvl` to verify ranked `sm_90a` compilation.
* Exact algorithmic speedups are allowed and welcome. Document them here.
