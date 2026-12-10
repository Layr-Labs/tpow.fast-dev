# Choosing the GPU proof of work: research notes

This document explains why TPoW-v1 (a pseudorandom INT8 MLP with exact integer accumulation, specified in `SPEC.md`) is the candidate for the first Lucid x Yukon autoresearch challenge, what was rejected and why, how it relates to verifiable-compute literature, which exact shortcuts were checked, and what the challenge does and does not establish.

Evidence labels used below: `[measured]` in this repository or on project hardware; `[datasheet]` vendor specifications; `[paper]` peer-reviewed or arXiv; `[estimate]` our arithmetic or cost model. All local calculations are reproducible under `security/analysis/`.

## 1. What the proof of work is for

Compute-accounting and treaty-verification proposals need a way for a datacentre GPU to demonstrate that, during a given window, it ran declared filler work rather than covert training (Shavit 2023; Sastry, Heim et al. 2024; Kubů 2026). The filler is a proof of work (PoW). Its security claim is empirical:

> This function cannot be computed meaningfully faster than X on this GPU.

That bound is only as strong as the best public implementation. Bitcoin is the precedent: SHA-256 mining was optimised in the open to the hardware ceiling, leaving little private speedup hidden. This challenge reproduces that process for a tensor-core workload: one fixed function, one fixed GPU model per leaderboard, a trusted external verifier, and public optimisation notes.

If an honest GPU sustains throughput `T_honest` on the filler while a covert adversary can finish the same filler at throughput `T_best` and spend the remaining time training, the covert capacity available to the adversary is:

```
slack = 1 - T_honest / T_best
```

The challenge narrows `slack` by pushing the best public implementation toward the physical ceiling of the chip.

## 2. Requirements

| # | Requirement | Why |
|---|---|---|
| R1 | Saturate the resource training needs. On H100 and H200 SXM that is the tensor cores (989 dense BF16 TFLOPS vs 67 FP32 TFLOPS on CUDA cores). | A PoW bound to CUDA cores or HBM alone (SHA-256, Ethash, KawPow) leaves more than 90% of training FLOPs idle, allowing covert training to run beside it. |
| R2 | Bit-exact output. | The verifier checks digests with zero tolerance. Floating-point GEMMs are not bit-reproducible across tile schedules and reduction orders, which forces systems such as TOPLOC and SVIP to accept numerical tolerances. |
| R3 | No exact algorithmic shortcut (structure, low rank, sparsity, Strassen, modular CRT, reduced-precision emulation, layer collapse). | Every shortcut becomes covert capacity. |
| R4 | Cheap, sound CPU verification. | A verifier must check arbitrary outputs on commodity CPUs at a tiny fraction of prover cost. |
| R5 | Unpredictable inputs. | Prevents precomputation or tuning to fixed weights or inputs. |
| R6 | Known hardware ceiling. | The gap between the leading submission and datasheet peak stays visible. |
| R7 | No prover-chosen free parameters. | A free knob can trade work for advantage (see the Pearl noise-rank soft fork in §4). |
| R8 | Compact spec with three independent implementations. | Rust, Python/numpy and CUDA host emulation all match `tests/vectors/*.json`. |
| R9 | Portable design rule across GPU generations. | The construction principle must extend to chips where INT8 is no longer the fastest exact format (§6.2). |

## 3. Verifiable-compute taxonomy and prior PoW designs

Three distinct problems are frequently conflated in AI governance discussions, and they call for different primitives.

| Problem | Representative systems | What it proves | Why it differs from filler PoW |
|---|---|---|---|
| Correctness of declared inference or training | zkML / GKR sumcheck, Freivalds (1979), TOPLOC (2025), SVIP (2024) | A specific model ran honestly on specific inputs. | zkML has orders-of-magnitude prover overhead; Freivalds checks linear products `C = A B` in `O(n^2)` only if `C` is transmitted and does not handle nonlinear multi-layer stacks without commitments; TOPLOC and SVIP rely on floating-point tolerances and do not bound spare chip capacity. |
| Proof of Learning (PoL) | Jia et al. (IEEE S&P 2021); attacked by Fang et al. (EuroS&P 2023) | A published checkpoint came from an honest SGD trajectory. | Fang et al. showed heuristic checkpoint-logging PoL can be spoofed at a fraction of honest training cost; proving non-convex SGD uniqueness remains open. |
| Idle-capacity saturation (filler PoW) | Kubů (2026), Monfared et al. (2026), TPoW-v1 | No spare tensor-core capacity existed during the window (given chip binding and deadlines). | Useless, seeded, exact work removes input-distribution gaming and gives a tight throughput bound. |

### 3.1 Existing cryptocurrency PoW families

| Family | Bottleneck | Tensor cores | Exact | ASIC history | Verdict |
|---|---|---|---|---|---|
| SHA-256d (Bitcoin), Blake3 | Integer ALU | No | Yes | ASIC-dominated | Fails R1 |
| Ethash, Etchash, FishHash, Octopus | HBM bandwidth (random DAG reads) | No | Yes | Ethash ASICs (2018) | Fails R1; memory-only |
| ProgPoW, KawPow | ALU, cache and DAG | No (spec omits tensor cores) | Yes | ~1.1-1.2x ASIC gain claimed | Best pre-tensor-core design, but fails R1 on Hopper |
| Equihash, Cuckoo, Cuckatoo | Memory latency and graph search | No | Yes | ASICs deployed | Fails R1 |
| Autolykos2 | Memory-hard | No | Yes | None prominent | Fails R1 |
| kHeavyHash, oPoW | Keccak + 4-bit matrix-vector product | No (matvec) | Yes | ASIC-dominated (Kaspa) | Matvec cannot feed tensor cores |
| Tensority (Bytom) | Small matmul + hash | Partially | n/a | Bitmain ASICs | Matrices too small; no primary spec found |
| HashCore | Inverted benchmarking (chip's own kernels) | n/a | Yes | n/a | Closest philosophical ancestor: build the PoW from the chip's peak unit |
| RandomX | CPU-oriented random programs | No | Yes | None (CPU-optimal) | Targets CPUs, opposite of R1 |

Every GPU PoW that left the chip's dominant compute resource underused was eventually outrun by special-purpose silicon or left room for side workloads `[paper/estimate]`. ProgPoW and HashCore get the design principle right (match the PoW to the hardware), though both predate modern tensor cores. On Hopper, the dominant resource is the tensor core, so the PoW must be dense GEMM.

## 4. Matmul-based PoW and proof of useful work

Komargodski, Schen and Weinstein ("Proofs of Useful Work from Arbitrary Matrix Multiplication", arXiv:2504.09971) perturb arbitrary matrices with random-oracle low-rank noise, hash the transcript of all `(n/r)^3` intermediate `r x r` block products and decode `C` afterwards at `1 + o(1)` overhead. Security rests on their hardness conjecture (Assumption 6.4) for correlated low-rank intermediates. One design lesson carries straight into TPoW: hashing only the final output fails when inputs can be degenerate (e.g. `A = B = 0` collapses work to the noise), so every intermediate layer must enter the output nonlinearly. TPoW enforces this by applying the full-precision nonlinear map `q` after every layer.

Pearl and cuPOW (NoisyGEMM, launched April 2026; empirical mainnet study in arXiv:2606.04819) deployed PoUW over INT7 GEMMs with BLAKE3 commitments. Two operational lessons stand out. First, a prover-controlled noise-rank parameter let high-rank miners capture disproportionate rewards and forced a soft fork; TPoW leaves no parameter to the prover (R7). Second, arXiv:2606.04819 measured a wide "usefulness gap": because miners could pick inputs, many stripped out real LLM serving and mined on synthetic matrices for higher hash rates. Pearl's move toward FP8 also had to restrict GPU families because hardware rounding differs across generations, reinforcing R2.

Earlier theoretical PoUWs such as Ball, Rosen, Sabin and Vasudevan (2017) and Ofelimos (CRYPTO 2022) target fine-grained complexity and combinatorial search rather than dense tensor-core matmul. Closer to AI governance, Monfared, Ganji, Holcomb and Tajik (arXiv:2602.09369) combine FP16 CUTLASS GEMM puzzles with Freivalds checks, VDFs and VRAM residency tests on H100, treating their speed bounds as heuristic; our challenge supplies the empirical competition needed to tighten a bound. Kubů (2026) outlines how PoW can verify compute pauses in AI treaties and identifies the two missing pieces: a credible peak throughput bound (this challenge) and physical chip binding (§8).

For declared-filler verification, useless work is a feature. Because the seed fixes all weights and inputs, no external workload distribution can be gamed. Proof of useful work over real open-model matrix shapes sits later on the roadmap (§9).

## 5. Hardware ceilings, roofline and CPU comparison

| Spec | H100 SXM5 | H200 SXM | B200 (`sm_100a`) | B300 (`sm_103a`) |
|---|---|---|---|---|
| Dense INT8 tensor | 1,979 TOPS `[datasheet]` | 1,979 TOPS `[datasheet]` | ~4,500 TOPS `[datasheet]` | ~150-190 TOPS (deprioritised fallback) `[datasheet]` |
| Dense FP8 tensor | 1,979 TFLOPS | 1,979 TFLOPS | ~4,500 TFLOPS | ~5,000 TFLOPS |
| Dense BF16 tensor | 989 TFLOPS | 989 TFLOPS | ~2,250 TFLOPS | ~2,500 TFLOPS |
| Dense NVFP4 tensor | n/a | n/a | ~9,000 TFLOPS | ~15,000 TFLOPS |
| HBM capacity and bandwidth | 80 GB, 3.35 TB/s | 141 GB, 4.8 TB/s | 180-192 GB, 8 TB/s | 288 GB, 8 TB/s |
| L2 cache / SMEM per SM | 50 MB / 228 KB | 50 MB / 228 KB | n/a | n/a |
| Stock board TDP | 700 W | 700 W | ~1,000 W | ~1,100-1,400 W |

On H100 and H200 SXM5, 132 SMs carry 4 tensor cores each (`528` tensor cores total) executing `1,024` INT8 MACs (`2,048` ops) per cycle per tensor core. At the `1,830 MHz` reference clock that equals `528 * 2048 * 1.83e9 = 1,978.9 TOPS` (`1,979 TOPS` datasheet). At the `1,980 MHz` maximum boost clock the ceiling reaches `2,141 TOPS` (the harness physical ceiling adds 3% headroom, ~`2,205 TOPS`).

H100 SXM5 and H200 SXM share identical compute and L2 geometry, differing in HBM bandwidth (`3.35` vs `4.8 TB/s`) and capacity (`80` vs `141 GB`). Their INT8 compute-to-bandwidth ridge points are `591 ops/B` (H100) and `412 ops/B` (H200). For one `4096 x 4096` hidden layer over `M` rows, a fused kernel reads `X` and `W` and writes `int8` `X'` (`AI = 2 * M * 4096^2 / (2 * M * 4096 + 4096^2)`): at `M = 8,192`, fused arithmetic intensity is `3,277 ops/B` (approaching `4,096 ops/B` for large `M`), far above both ridge points. By contrast, the shipped unfused baseline writes `int32` `C` to HBM and reads it back in a separate requant kernel (`10 * M * 4096 + 4096^2` bytes), pulling intensity down to `780 ops/B` at `M = 8,192` (`security/analysis/audit_and_bounds.out`). The four hidden weight matrices total `64 MiB`, exceeding the `50 MiB` L2, so large macro-batches keep `W_l` L2-resident across row tiles. H200 should therefore pull ahead on the unfused baseline while fully fused `wgmma` kernels should converge on both tracks.

Reaching Hopper's INT8 peak requires warpgroup-level `wgmma.mma_async` (`m64nNk32`, `.s8`/`.u8` into `.s32`). Hopper microbenchmarks on H800 (arXiv:2402.13499) reach `95.7%` of INT8 peak using `wgmma m64n256k32` under synthetic low-toggle inputs, versus ~`65%` with legacy `mma.sync`. Random uniform `int8` operands maximise CMOS bit-toggle rate and draw up to ~`100 W` more than zeroed inputs, holding sustained SM clocks below the `1,980 MHz` boost ceiling at the `700 W` board TDP. Live runs on a Lucid `NVIDIA H100 80GB HBM3` (driver `580.173.02`, CUDA `12.8.1`, commit `fa32f17`) confirm this even on the shipped unfused cuBLASLt baseline, which reaches `850.7 TOPS` (`43.0%` of peak, `10.65 s`/trial; `h100-sxm-gpucpu` `850.3 TOPS`) and already triggers `SW Power Cap` (`0x4`) on every trial, drawing `652.9 W` median (`705.3 W` peak) at a `1,715 MHz` median SM clock `[measured]`. The harness leaves clocks at stock boost behaviour and records SM clock, power, temperature and clock event reasons on every trial.

Hopper INT8 accumulation (`.s32`) is exact modulo `2^32` and never overflows under `|c| <= 2^26`. Hopper FP8 tensor cores accumulate internally at roughly 14 bits of mantissa precision (DeepSeek-V3 technical report, arXiv:2412.19437), causing up to ~2% relative drift on `K = 4096` unless partial sums are periodically promoted to FP32 on CUDA cores. Neither `s4`/`u4` nor `b1` is supported in Hopper `wgmma.mma_async`. On `sm_90`, cuBLASLt INT8 requires the TN layout (`A` transposed, `B` non-transposed), leading dimensions divisible by 4, and plain layouts (COL32 orders belong to Turing and Ampere).

### 5.1 GPU vs CPU and outsourcing hardware economics

Our AMX microbenchmark (`tools/amx-bench/amx.c`) reaches `4.0-4.5 INT8 TOPS` on one 2.1 GHz Sapphire Rapids core (~`2,048 ops/cycle`, matching Intel's datasheet), and on the Lucid H100 node (`2 x 56-core Intel Xeon Platinum 8480CL`) measures `6.66 TOPS` on 1 thread and `53.2 TOPS` across 16 threads (`3.32 TOPS/thread` inside a 16-CPU Slurm cgroup) `[measured]`. Extrapolating across host CPUs and alternative GPUs `[datasheet/estimate]`:

| Device | Dense INT8 peak | Stock TDP | Ratio vs one H100 SXM |
|---|---:|---:|---|
| 1 Sapphire Rapids core (AMX, 2.1 GHz ref) | ~4.0 TOPS `[measured]` | n/a | 1 / 500 |
| Xeon Platinum 8480CL (AMX, 1T / 16T cgroup) | 6.66 / 53.2 TOPS (3.32/thread) `[measured]` | n/a | 1 / 297 (1T), 2.7% (16T) |
| 56-core Xeon 8480 socket (DGX H100 host) | ~230 TOPS `[estimate]` | 350 W | ~1 / 9 |
| 2-socket DGX H100 host, per-GPU share (1/8) | ~57 TOPS `[estimate]` | ~88 W/GPU | ~2.9% |
| 128-core Xeon 6980P socket | ~520 TOPS `[estimate]` | 500 W | ~1 / 4 |
| This repo's AVX-512 VNNI verifier | ~95 GOPS/core `[measured]` | n/a | 1 / 20,000 per core |
| NVIDIA GeForce RTX 4090 (AD102) | ~661 TOPS `[datasheet]` | 450 W | ~1 / 3 (3 cards match 1 H100) |
| NVIDIA L40S (AD102, ECC) | 733 TOPS `[datasheet]` | 350 W | ~1 / 2.7 (3 cards exceed 1 H100) |
| NVIDIA H100 SXM5 | 1,979 TOPS `[datasheet]` | 700 W | 1.0x |
| NVIDIA B200 (`sm_100a`) | ~4,500 TOPS `[datasheet]` | ~1,000 W | ~2.3x |

No pure function is cheap only on an H100 and orders of magnitude harder on every other silicon device. Three consumer RTX 4090s or L40S cards match an H100's dense INT8 rate at a fraction of H100 capital cost, a B200 runs at more than twice H100 speed, and a dual-socket Xeon host carries roughly `450 TOPS` of register-resident AMX peak (~`22.6%` of one H100). Outsourcing filler work to cheaper GPUs, host CPUs or an INT8 systolic ASIC while the declared H100 trains must be blocked at the protocol layer via chip binding (§8), not assumed away by the function.

Within the benchmark itself, `h100-sxm-gpucpu` measures how much a real host CPU adds alongside one H100, while GPU-only tracks cap the worker at 2.0 average CPU cores (<= `8-13 AMX TOPS`, `0.4-0.7%` of H100 peak). That budget is enforced by a seccomp filter forbidding child processes on every track (`docs/SECURITY-REVIEW.md`, H1).

## 6. The TPoW-v1 construction

```
x0 (64 B, SHA-256 CTR) -> embed 4096x64 -> 4 x [4096x4096] -> head 32x4096 -> y (32 B)
each layer: c = W x (exact int32), x' = q(c, b) = int8(((u32(c) + b) * 0x9E3779B1 mod 2^32) >> 24)
unit = 16 rows; D_u = SHA-256("tpow/v1D" || seed || le64(u) || y_rows)[0..16)
```

| Element | Purpose |
|---|---|
| Four `4096 x 4096` dense INT8 GEMMs (`99.42%` of `ops_row`) | Satisfies R1 at a shape that saturates Hopper `wgmma` tensor cores (embed is `0.39%`, head `0.19%`). |
| Exact `int32` accumulation (`|c| <= 2^26 < 2^31`) | Satisfies R2: summation order and tiling never alter the output. |
| Full 256-value `int8` alphabet | Blocks Strassen and bilinear operand-sum algorithms over `Z` on Hopper; the modular variant is costed separately (§6.1). |
| `q(c, b)` multiplying by prime `K = 0x9E3779B1` and keeping the top byte | Every single bit of `c` or `b` changes `q` deterministically because `((K * 2^k) mod 2^32) >> 24` lies in `[0x10, 0xF3]` (excluding `0x00` and `0xFF`). Costs ~2 integer ops per output, hiding inside a GEMM epilogue. |
| Seeded `u32` per-column bias `b` | Removes the zero fixed point and keeps activations statistically uniform over `int8` (`security/analysis/q_and_activations.out`), leaving no sparsity. |
| Nonlinear `q` between every layer | Prevents collapsing `W_{l+1} W_l` and forces every intermediate layer to be evaluated (the Komargodski, Schen and Weinstein lesson). |
| Seed-derived weights (`64.375 MiB`) | Satisfies R5: nothing weight-dependent can be precomputed before the trial seed arrives (< 1 ms to generate on GPU). |
| Thin embed (`64 B`) and head (`32 B`) | `41.5` SHA-256 compressions per unit (`32` input PRG, `9` digest, `0.50` amortised weights/biases), roughly `0.2%` of H100 SHA-256 throughput at peak GEMM rate. |
| Independent 16-row units (`2.16 GOP`), 16-byte digests | Satisfies R4: spot-check any unit on CPU in ~10 ms on AVX-512 VNNI cores while amplifying element bugs across `328,192` activations per unit. |
| SHA-256 everywhere, no free parameters | Widely audited primitive with single-compression random access; satisfies R7 and R8. |

### 6.1 Exact shortcut analysis on Hopper (`sm_90a`)

All cost ratios below are reproduced by `security/analysis/shortcut_cost_model.py` (`1.00x` = dense INT8 tensor-core rate at `1,979 TOPS`).

| Attack class | Cost on `sm_90a` | Mechanism and verdict |
|---|---|---|
| Strassen / rank-`r` bilinear schemes over `Z` | >= `1.69x` (sparse optimistic), `2.50x` (dense) | Any `2 x 2` bilinear scheme saving work (`r < 8`) must sum operands on at least one side (keeping one side unsummed fixes rank at 8). Uniform `int8` sums/differences overflow any 256-value window with exact probability `1/4` (`2:4` violation rate `13/256 = 5.08%`). One Strassen level has 7 `lo * lo` GEMMs plus 13 correction GEMMs; even placing all 13 corrections on 2:4-sparse cores at `0.5x` ignoring violations costs `13.5 / 8 = 1.69x`. Deeper recursion widens operands further. |
| Residue (CRT) Strassen: Strassen modulo small coprime moduli | `3 * (7/8)^k`: `1.76x` at 256-wide leaves, `1.18x` at 32-wide, `< 1x` only from 8-wide | Compute `c` modulo `256`, `255` and `253` and recombine by CRT. Sums reduced modulo `m <= 256` wrap back into `int8`, so operands never widen and no sparse cores are needed; the three moduli cover `\|c\| <= 8.26M` (`23.6 sigma`). Counting leaf GEMMs only, break-even needs `k = 9` levels, i.e. `8 x 8` leaves: a quarter of the `K = 32` of one INT8 `wgmma` tile, with each operand byte expanded into `154` leaf-operand bytes per modulus. Two moduli would break even at 64-wide leaves but reach only `P = 65,280`, which the `c mod P` row below rules out. |
| Winograd 1968 inner-product trick | `inf` (no GEMM) | Forms `(x_{2k} + w_{2k+1})` which depends on both row and column, leaving tensor cores for scalar CUDA cores. |
| 2:4 structured sparsity (`2x` tensor rate) | `1.00x` | Splitting dense `W = W_1 + W_2` into two 2:4-sparse matrices runs 2 GEMMs at `2x` rate: zero net gain. |
| FP8 E4M3 balanced base-16 Karatsuba | `3.00x` (plus K-split) | Writing `x = lo + 16*hi` with `hi in [-8, 8]`, `lo in [-8, 7]` gives `hi + lo in [-15, 14]`, which is exact in E4M3 (verified over all 65,536 `int8` pairs). That cuts FP8 emulation from 4 GEMMs to 3, still `3.00x` slower on Hopper, and Hopper's ~14-bit FP8 internal accumulator forces K-chunks <= 32-64. |
| FP8 E4M3 CRT / RNS modular matmul | `6.00x-7.00x` | Centred residues modulo primes `p <= 31` fit in `[-15, 15]` (exact in E4M3). Covering typical `|c| <= 43.4M` needs 6 primes (`13*17*19*23*29*31 = 86.8M`); covering worst-case `|c| <= 2^26` needs 7 (`955M > 2^27`). |
| FP16 / BF16 exact emulation | `2.00x` | `int8` values are exact in FP16/BF16, and FP32 accumulation is exact up to `2^24`, at half Hopper's INT8 throughput. The 4 K-chunks of 1,024 cover the `2^26` worst case; in practice `c` stays below `2^24 = 48 sigma` and needs no chunking (§6.2). |
| Ozaki scheme (error-free slicing) | Worse | Ozaki splits high-precision floats into low-precision slices for tensor cores; TPoW operands are already at Hopper's minimum native exact width (8 bits). |
| INT4 / FP4 / binary | n/a | No Hopper `wgmma` path; INT4 also needs >= 3-4 GEMMs and binary needs 64. |
| Low rank, sparsity or structure in `W` or `x` | Closed | Weights come from SHA-256; activations pass uniformity, bit-balance, column-mean `chi2(4096)` and cross-correlation tests (`q_and_activations.out`). |
| Computing `c mod 2^k` or approximate `c` | Closed | Every bit of `c` flips `q` with probability 1; Gaussian accumulator error `err` gives `P[q(c+err)=q(c)] = P[err=0] + 1/256`. |
| Exploiting `q`'s continued-fraction lattice (`c mod P`) | Closed | `K = 0x9E3779B1` has convergents `P = 50,549` (`99.62%` match/elem, `100%` unit fail), `364,789` (`100%` unit fail), and `2,604,072` (`21.3` bits, `~1.0e-9`/elem, `0.03%` unit fail). The lattice discards nothing. `K` is odd, so a `c` that is off by any amount flips `q` for at least `2^-24` of the biases, and the audit tolerance of `1.5e-9` per activation (§7) then lets at most `2.52%` of activations wrap. Any modulus therefore needs `P >= 1.57M` (`2^20.6`), while `c` itself carries `20.5` bits (`sigma = 349.5k`). Two `int8` residue channels (`P <= 65,280`) get `93%` of activations wrong. |
| Fixed-`W` preprocessing (Four-Russians over `2^26` rows) | Bandwidth-bound (`>> 1x`) | Each `W_l` is reused across `2^26` rows per trial. At the peak rate a hidden layer takes `1.14 s`, in which HBM moves `13.9 B` per output activation (the `591 ops/B` ridge point, per output). Grouping `t = 2` input bytes needs `256^2 = 65,536` `int32` entries per column pair and output (`1 GiB` per pair, `2 TiB` per layer, against 80 GB of HBM) and `2,048` reads, `8,192 B`, per output: `591x` the budget. At `t = 1` the table is `16 GiB` and trades one MAC for one read. Other ways to amortise work across rows are open (§8, item 4). |
| Layer fusion or collapse | Closed | Nonlinear `q` blocks precomputing `W_{l+1} W_l`. |
| Precomputation or caching across trials | Closed | Fresh 256-bit seed revealed after `READY`; fresh sandboxed process per trial; random `first_unit < 2^40`. |

Exact algorithmic speedups are explicitly allowed in the challenge. Finding one is the best possible outcome: it exposes a weakness before deployment and moves the bound to the true hardware limit.

### 6.2 Per-architecture rule and Blackwell Ultra (`tpow-v2`)

Future architectures need a fresh "minimum over exact emulations" audit across every tensor format on the die. The general rule is:

> Pick the operand alphabet as the largest exact integer set native to the chip's fastest exact tensor-core format, such that operand sums leave that format and no faster narrower format can emulate it via multi-digit Karatsuba or CRT.

Running that matrix across Hopper and Blackwell (`security/analysis/shortcut_cost_model.out`):

| Architecture | Native INT8 | BF16 K-split | FP8 Karatsuba (3x) | NVFP4 mixed-radix (6x) | Fastest exact path for `tpow-v1` |
|---|---:|---:|---:|---:|---|
| H100 / H200 (`sm_90a`) | 1,979 TOPS | 989 TOPS | 660 TOPS | n/a | Native INT8 (`1,979 TOPS`) |
| B200 (`sm_100a`) | ~4,500 TOPS | ~2,250 TOPS | ~1,500 TOPS | ~1,500 TOPS | Native INT8 (~`4,500 TOPS`) |
| B300 (`sm_103a`) | ~170 TOPS | ~2,500 TOPS | ~1,667 TOPS | ~2,500 TOPS | BF16 / NVFP4 (~`2,500 TOPS`); do not rank v1 |

Two concrete findings from `shortcut_cost_model.py` shape `tpow-v2` on Blackwell Ultra (B300, ~`15 PFLOPS` dense NVFP4 vs ~`5 PFLOPS` dense FP8, a 3:1 ratio):

1. Full `int8` cannot be split into 2 NVFP4 (`E2M1`) digits because `E2M1 * 2 = {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}` has only 15 distinct values (`15^2 = 225 < 256`). Uniform-radix 3-digit NVFP4 Karatsuba also fails, though mixed-radix 3-digit Karatsuba (`x = d0 + 11*d1 + 39*d2`) covers all 256 `int8` values in 6 NVFP4 GEMMs (~`2,500 TOPS` on B300 before micro-block scaling overhead, tying BF16). On B200, native INT8 (`4,500 TOPS`) beats every emulation by at least `2x`. On B300, native INT8 collapses to ~`150-190 TOPS`, so `tpow-v1` must not be ranked on B300.
2. A naive `tpow-v2-fp8` using the contiguous E4M3 exact integer alphabet `[-16, 15]` is vulnerable to NVFP4 emulation on B300: exhaustive search verifies that every integer in `[-16, 15]` admits an exact 2-digit `E2M1 * 2` Karatsuba decomposition `(hi, lo, hi + lo in E2M1 * 2)` for bases `B in {4, 5, 6, 7, 8}` (`3 NVFP4 GEMMs @ 15 PFLOPS = 5.0 POPS`, matching native B300 FP8). A Blackwell Ultra `tpow-v2` must either target NVFP4 directly (over an exact `E2M1 * 2` alphabet where sums leave E2M1, with explicit K-chunk promotion into FP32/INT32 below the hardware accumulator width) or use a wider E4M3 integer alphabet spanning beyond 2-digit E2M1 reach.

One input to every such audit is fixed by the function, not by the chip: how wide `c` has to be. The worst case is `2^26` (27 bits), but a prover needs only about `22` bits (`security/analysis/shortcut_cost_model.out` §6). Any encoding of `c` needs at least `20.6` bits, because the audit forces every modulus to `P >= 1.57M` (§6.1), and a wrapping two's-complement accumulator needs `23` (`22` bits wrap `2.0e-9` of activations, and a `2^22` wrap always flips `q`). A format must therefore be costed without chunking wherever its exact accumulator holds that much. BF16 is the case in the table above: FP32 sums are exact below `2^24 = 48 sigma`, so the 4-way K-split guards only the worst case and is unnecessary in practice (`P[a prefix sum reaches 2^24] <= 1e-54`).

## 7. Verification soundness

Every timed trial audits `k = 1,024` distinct uniform interior units without replacement plus the two endpoints (`0` and `n - 1`), using OS randomness drawn after the digests arrive (`src/harness/rng.rs`). A rational cheater never fakes unit `0` or unit `n - 1`, leaving `1,024` effective draws per trial and `7 * 1,024 = 7,168` across a full ranked run (2 warm-up plus 5 measured trials).

Because the ranked score is the median of the 5 measured trials and fresh stateless workers cannot tell warm-up from measured trials, an adversary has two strategies: always fake fraction `f` of interior units on every trial, or independently decide to cheat on each trial with probability `q` (succeeding if at least 3 of the 5 measured trials cheat and all 7 audits pass). Exact hypergeometric probabilities from `security/analysis/audit_and_bounds.py`:

| Fake fraction `f` | Speed gained | Always-cheat escape (7 trials) | Optimal randomised median-of-5 escape (`q*`) | Expected runs to win |
|---:|---:|---:|---:|---:|
| `1.00%` | `1.00%` | `5.1e-32` | `3.3e-15` (`q* = 0.429`) | `3.1e14` |
| `0.50%` | `0.50%` | `2.5e-16` | `1.7e-8` (`q* = 0.430`) | `5.8e7` |
| `0.20%` | `0.20%` | `5.8e-7` | `2.3e-4` (`q* = 0.465`) | `4,360` |
| `0.10%` | `0.10%` | `7.7e-4` (`0.077%`) | `8.1e-3` (`0.81%`, `q* = 0.543`) | `124` |
| `0.05%` | `0.05%` | `2.8e-2` (`2.8%`) | `6.7e-2` (`6.7%`, `q* = 0.644`) | `15` |

Randomised per-trial cheating against the median raises escape probability by `10.5x` at `f = 0.10%` and `2.4x` at `f = 0.05%`, yet the conclusion stands: any fake fraction with non-negligible escape probability buys far less speed than ~`1%` run-to-run measurement noise.

Rare-error kernels face steep amplification because each unit evaluates `328,192` activations (`16 * (5 * 4096 + 32)`). An independent per-activation error rate of `1e-6` corrupts `28%` of units (caught with certainty); even `1e-8` corrupts `0.33%` of units (`3.7e-6` optimal-median escape). Staying below `f = 0.05%` requires a per-activation error rate below `1.5e-9`.

Conformance first checks all `512` units on the public KAT seed in full to give immediate, exact failure diagnostics. Truncating unit digests to 128 bits provides `2^128` single-unit forgery security and `2^106` multi-target security across a `2^22`-unit trial (`2^103.2` across 7 trials); birthday collisions (`2^64`) do not help because the verifier recomputes the exact expected `D_u` for every audited unit.

## 8. Limitations, deployment gaps and open problems

The leaderboard establishes an empirical throughput bound per GPU model. Turning that bound into evidence that a specific datacentre GPU did not run covert training requires additional protocol work and leaves several open questions:

1. Binding work to the chip. Without hardware binding, a prover can outsource TPoW to cheaper L40S/RTX 4090 cards, a B200, host AMX CPUs or an INT8 ASIC (§5.1). Candidate mechanisms include Hopper/Blackwell confidential-computing attestation keys signing unit batches and external analogue side-channel monitoring (Kimpson, arXiv:2611.29982, reports >= `99.9%` detection of covert training on H200 NVL via Rogowski-coil supply-current telemetry).
2. Deadlines and burst-vs-sustained calibration. Ranked trials run ~`4.6 s` from a cooled GPU (<= `45 C`), which reaches power-limit steady state in milliseconds though not thermal steady state (`docs/SECURITY-REVIEW.md`, M1). Real datacentre fleets also vary by silicon binning, liquid vs air cooling and ambient temperature, imposing a practical floor on how tight the verifier's acceptance threshold `(1 - eps) * bound` can be without rejecting honest hot racks. Publishing sustained hot-box scores (e.g. 10 x 60 s back-to-back) alongside burst scores is needed before calibrating deployment thresholds.
3. Unoccupied chip resources. Once `q` is fused into the GEMM epilogue, TPoW-v1 occupies ~`100 MiB` of VRAM and ~`10-20%` of HBM bandwidth, leaving HBM capacity (80-141 GB), NVLink, PCIe and most host memory free for parked model weights or optimiser state. Co-resident covert training still cannot run without tensor cores, though parked weights allow instant switching between filler windows. Closing memory occupancy requires a companion VRAM-filling challenge.
4. Fixed-`W` amortisation is open and needs specialist review. Each trial applies the same 4 hidden weight matrices `W_l` to `2^26 = 67.1M` rows, and nothing makes a prover finish one row before it reads the next: every input derives from the seed, so rows can be batched as far as memory allows (80 GB of HBM holds about `2^24` rows of 4,096-byte activations). The problem is therefore offline rectangular matrix multiplication (`2^26 x 4096` times `4096 x 4096` over `[-128, 127]`) with one factor fixed. It is not online matrix-vector multiplication, and hardness conjectures for the online problem (OMv) say nothing about it. Three points follow.
   * What R3 rests on. R3 rests on the cost analysis in §6.1, which covers the methods we know and is not a lower bound. The leaderboard adds no evidence on this point: contestants tune kernels, and the physical-ceiling check is a tripwire that only holds a score for human review once it exceeds the tensor-core ceiling. Neither tests whether new algebra exists.
   * What is settled. Methods that turn a fixed `W` into lookup tables (Four-Russians, Mailman, Williams-style preprocessing) die on memory traffic. At the peak rate a hidden layer takes `1.14 s`, in which HBM moves `13.9 B` per output activation `[estimate]`. A table indexed by `t` input bytes costs `4096 / t` reads per output: `8,192 B` at `t = 2` with `int32` entries (`591x` the budget), and it fits the budget only from `t = 1,182`. Read from cache instead, a table fits the `50 MiB` L2 only for `t <= 3`, so one read replaces fewer MACs than one `dp4a` on the same CUDA cores, which reach at most `12.5%` of the tensor rate (`security/analysis/shortcut_cost_model.out` §5 and §7).
   * What is open. Whether a bilinear or other algebraic method amortises work across rows that share `W` at `n = 4096`, beyond the Strassen-type schemes costed in §6.1, has not been ruled out. It should go to an algorithms specialist (fast and rectangular matrix multiplication) as a targeted external review.
5. Physical attacks. Overclocking, shunt-resistor mods, chilled cooling and raised board power limits sit outside software verification and must be handled by physical inspection or hardware attestation. The harness enforces stock board power limits and rejects scores above the physical ceiling for human review.

## 9. Roadmap and expected outcomes

The repository produces a reproducible verified-TOPS bound for H100 SXM and H200 SXM, a library of kernels sharing one C ABI (`worker/tpow_solver.h`), and a measured GPU+CPU uplift from `h100-sxm-gpucpu`. Planned follow-on work proceeds in four stages:

1. `tpow-v2` for Blackwell Ultra (B300, `sm_103a`), designed around the NVFP4/FP8 emulation bounds in §6.2.
2. A memory-occupancy companion challenge proving sustained VRAM residency alongside compute.
3. Proof of useful work over real open-model matrix shapes, building on Komargodski, Schen and Weinstein (2025) and the empirical cuPOW lessons (2026).
4. Protocol integration: confidential-computing chip binding, tight drand-anchored deadlines and sustained-mode threshold calibration.

## References

* Komargodski, Schen, Weinstein. Proofs of Useful Work from Arbitrary Matrix Multiplication (2025). https://arxiv.org/abs/2504.09971
* The Usefulness Gap in Proof-of-Useful-Work: An Empirical Study of Pearl's cuPOW Protocol (2026). https://arxiv.org/abs/2606.04819 ; rank soft fork: https://simeononsecurity.com/articles/pearl-prl-mining-guide-2026/
* oPoW / HeavyHash (2019). https://arxiv.org/abs/1911.05193
* HashCore (2019). https://arxiv.org/abs/1902.00112
* ProgPoW. https://github.com/ifdefelse/ProgPOW ; EIP-1057 https://eips.ethereum.org/EIPS/eip-1057
* Ball, Rosen, Sabin, Vasudevan. Proofs of Useful Work (2017). https://eprint.iacr.org/2017/203
* Jia et al. Proof-of-Learning: Definitions and Practice (IEEE S&P 2021). https://arxiv.org/abs/2103.05633
* Fang et al. Proof-of-Learning is Currently More Broken Than You Think (IEEE EuroS&P 2023). https://arxiv.org/abs/2208.03567
* Freivalds. Fast Probabilistic Algorithms (MFCS 1979).
* Ozaki, Ogita, Oishi, Rump. Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications (Numerical Algorithms, 2012).
* Monfared, Ganji, Holcomb, Tajik. Timing and Memory Telemetry on GPUs for AI Governance (2026). https://arxiv.org/abs/2602.09369
* Kubů. Proof of useful work for verifying AI treaties (2026). https://www.lesswrong.com/posts/xqjDi7oyadqxkmdLS/proof-of-useful-work-for-verifying-ai-treaties
* Kimpson. Verifying Declared AI Workloads from GPU Supply Current (2026). https://arxiv.org/abs/2611.29982
* TOPLOC (2025) https://arxiv.org/abs/2501.16007 ; SVIP (2024) https://arxiv.org/abs/2410.22307
* Shavit. What does it take to catch a Chinchilla? (2023). https://arxiv.org/abs/2303.11341
* Sastry, Heim et al. Computing Power and the Governance of AI (2024). https://arxiv.org/abs/2402.08797
* DeepSeek-V3 Technical Report (FP8 accumulation precision, 2024). https://arxiv.org/abs/2412.19437
* Luo et al. Benchmarking and Dissecting the Nvidia Hopper GPU Architecture (2024). https://arxiv.org/abs/2402.13499
* NVIDIA H100, H200, L40S, RTX 4090, B200 and B300 product specifications; Hopper whitepaper; B300 summary https://glennklockwood.com/garden/processors/B300
* Intel AMX (2,048 INT8 ops/cycle/core). https://edc.intel.com/content/www/us/en/products/performance/benchmarks/architecture-day-2021/
* NVIDIA cuBLAS IMMA documentation. https://docs.nvidia.com/cuda/cublas/index.html
