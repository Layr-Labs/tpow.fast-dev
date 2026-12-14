# TPoW-v1 security review (pre-launch red team, passes 1, 2, 3 and 4)

**Date:** 2026-11-30 (Passes 1–2); 2026-12-09 (Passes 3–4)
**Scope:** Pass 1 reviewed commit `31d5700` (`SPEC.md`, `src/`, `worker/`, `tools/`, `.github/workflows/`, `leaderboards/`). Pass 2 audited the post-remediation tree, refined the cryptanalytic cost models and audit math, and closed remaining harness, build-sandbox and CI findings (§11). Pass 3 hardened ranked runner host confinement (§12). Pass 4 audited commit `794ae81` end to end across CI/supply chain, build sandbox, runtime sandbox/seccomp/harness, and bare-metal multi-GPU host/network isolation ahead of public launch (§13).
**Status:** Pass 1 findings H1-H7, S1, S2, I3 and I4 are fixed and regression-tested (§10). Pass 2 findings H8-H14 and the S3 code fix are fixed and verified (§11). Live Linux and GPU verification passed on H100 SXM hardware (§2 and §11), uncovering and fixing a `sandbox.rs` mount-ordering bug. Pass 3 findings H15-H19 are fixed (§12). Pass 4 findings CRIT-1..3, HIGH-1..9, MED-1..10, and LOW-1..8 are fixed in the repository (§13). **`h100-nvl` (94 GB PCIe, 400 W via `nvidia-smi -pl 400`, 55 °C thermal gate, one ranked job per node at a time) is the sole active launch track**; `h100-sxm`, `h200-sxm`, and `h100-sxm-gpucpu` are scaffolded future candidate tracks (inactive at launch). Operator launch blockers OP-1..4, the 13-item pre-launch verification matrix (`RT-01`..`RT-13` in `docs/RUNNER-HARDENING.md` §10), and a 3-run official `h100-nvl` baseline/timing/thermal-drift measurement on the actual dedicated launch host must pass before external submissions open. Remaining non-security / governance items: future candidate-track hardware runs, and process decisions M1 (sustained-mode threshold), M2 (commit-reveal and drand BLS verification), and M3 (confirmed re-runs for leaders) (§9).

This review asks two independent questions before submissions open:

1. Is the function sound? Does an exact shortcut compute TPoW-v1 meaningfully faster than dense INT8 GEMM on Hopper?
2. Is the measurement sound? Can a submission inflate its verified score beyond honest GPU throughput, or compromise the ranking runner?

Evidence labels: `[confirmed]` reproduced locally with commands in §8; `[code review]` verified from source without a GPU; `[estimate]` arithmetic or hardware cost model.

## 0. Executive summary

The TPoW-v1 mathematical function holds up on Hopper (`sm_90a`). No exact shortcut analysed here beats dense INT8 tensor-core GEMM. The closest candidates are Strassen variants. With 9-bit overflow corrections placed optimistically on 2:4-sparse tensor cores, one level costs at least `1.69x` plain dense GEMM rather than the `< 1.00x` required. Run modulo three coprime `int8` moduli (residue Strassen, costed after external review on 2026-12-03), `k` levels cost `3 * (7/8)^k`: `1.76x` at 256-wide leaves, `1.18x` at 32-wide leaves, and below `1.00x` only from 8-wide leaves, which fill a quarter of one INT8 tensor-core tile. Balanced base-16 FP8 E4M3 Karatsuba is exact in 3 GEMMs (`3.00x`, correcting Pass 1's `4.00x` estimate) and still loses by 3x plus Hopper's ~14-bit FP8 accumulation limit. Single-bit sensitivity of `q` holds deterministically across all `2^64` `(c, b)` pairs because `((K * 2^k) mod 2^32) >> 24` lies in `[0x10, 0xF3]`, excluding both `0x00` and `0xFF`. A continued-fraction lattice exists in `q` (`P = 50,549`, `364,789`, `2,604,072`) and is documented; it saves a prover nothing, because any modulus that passes the audit must exceed `2^20.6`, which is as wide as `c` itself (§3.3). Fixed-`W` amortisation across the `2^26` rows of a trial is still open and needs review by an algorithms specialist (§9).

The harness and CI had three confirmed High vulnerabilities at Pass 1 (commit `31d5700`): a complete CPU-budget bypass via auto-reaped child processes worth up to ~20% on a DGX host (H1), unsandboxed compilation allowing `.incbin` file exfiltration (H2), and a host-readable bwrap sandbox paired with forwarded stderr logs (H3), plus CI script injection (H4) and fail-open GPU isolation (H5). All Pass 1 findings H1-H7, S1 and S2 were fixed and covered by regression tests (§10).

Pass 2 audited the hardened tree and uncovered one new High build-time vulnerability (H8: newline-in-filename `nvcc` flag injection in `tools/build-solver.sh`), a High supply-chain gap (H9: unpinned CUDA redistributable downloads without SHA-256 verification), and harness DoS / fail-open / defence-in-depth bugs (H10-H14, plus the S3 code fix). Those are addressed in §11. Before using any leaderboard score as a deployment compliance threshold, operators still need to decide the burst-vs-sustained measurement question (M1).

| ID | Pass | Severity | Area | Title | Evidence | Status |
|---|---|---|---|---|---|---|
| H1 | 1 | High | harness | CPU budget bypassed by auto-reaped child processes | `[confirmed]` E2E, unsandboxed and bwrap | Fixed (§10): seccomp blocks process creation |
| H2 | 1 | High | CI/build | Untrusted solver compiled unsandboxed; `.incbin` embeds any host file | `[confirmed]` g++ | Fixed (§10): bwrap build sandbox (ephemeral runners: operator action) |
| H3 | 1 | High | sandbox | Worker could read host FS outside `/home:/root:/var/tmp`; stderr leaked to CI log | `[confirmed]` bwrap + `tpow-bench` | Fixed (§10): allow-list FS, `TPOW_QUIET_WORKER=1` |
| H4 | 1 | Medium | CI | `${{ github.ref_name }}` interpolated into bash `run:` on self-hosted runner | `[confirmed]` rendering | Fixed (§10): passed via `env:` |
| H5 | 1 | Medium | sandbox | Unknown GPU minor bound all `/dev/nvidiaN` (fail-open); `CUDA_VISIBLE_DEVICES` advisory | `[code review]` + `[confirmed]` (single-GPU) | Fixed (§10) + Pass 2 tightening (H12); `/dev/nvidia4` single-device binding + `foreign_contexts` verified on H100, multi-GPU PoC pending (§9) |
| H6 | 1 | Low/Med | harness | Physical ceiling ignored host CPU (`h100-sxm-gpucpu`) and non-tensor paths | `[code review]` + `[estimate]` | Fixed (§10): `ceiling_extra_tops`, review wording |
| H7 | 1 | Low | harness | Harness exited `OK` when `score.json` could not be written | `[confirmed]` | Fixed (§10) |
| S1 | 1 | Low (challenge) / Med (protocol) | spec | PRG counter overflow aliased unit `u` and `u + 2^59`; Rust wrapped, Python raised | `[confirmed]` | Fixed (§10): domain `u < 2^59` enforced everywhere |
| S2 | 1 | Low | harness | `first_unit` always 0; non-zero ranges unexercised | `[code review]` | Fixed (§10): random `first_unit < 2^40` per trial |
| S3 | 1/2 | Low | spec/code | `Params::validate` allowed `d = 131,072` (`\|c\| = 2^31` overflows signed `int32`) and skipped `e` | `[code review]` | Fixed in Pass 2 (§11) |
| H8 | 2 | High | build/CI | Newline-in-filename injects arbitrary `nvcc` flags in `tools/build-solver.sh` | `[code review]` | Fixed in Pass 2 (§11) |
| H9 | 2 | High | CI/supply | `tools/fetch-cuda-redist.sh` lacks SHA-256 verification and can cache partial installs | `[code review]` | Fixed in Pass 2 (§11) |
| H10 | 2 | High | harness/build | Unbounded stderr line OOM in harness, unbounded bwrap tmpfs, no compile timeout/size cap | `[code review]` | Fixed in Pass 2 (§11) |
| H11 | 2 | High | harness | Fail-open `NaN` on power/ceiling/budget checks, fail-open `/proc` CPU accounting and quiescence | `[code review]` | Fixed in Pass 2 (§11) |
| H12 | 2 | Medium | harness | H5 `foreign_contexts` ran after 500 ms grace; PCI bus truncation broke domains `> 0xFFFF` | `[confirmed]` on H100 | Fixed in Pass 2 (§11); `foreign_contexts` + `clocks_event_reasons` (`0x4`) verified live on H100 SXM |
| H13 | 2 | Medium | worker | `worker/main.cpp` `EINTR`, `u64` emit wrap, unvalidated `PARAMS` div-by-zero, permissive `RUN` parse | `[code review]` | Fixed in Pass 2 (§11) |
| H14 | 2 | Medium | CI | `ci.yml` compiled and ran `host_test` unsandboxed; `benchmark-gpu.yml` staging/assertion gaps | `[code review]` | Fixed in Pass 2 (§11) |
| H15 | 3 | High | harness/host | Worker host RAM unbounded (pinned/pageable allocations, tmpfs) could OOM a shared node | `[code review]` | Fixed (§12): rlimits + optional cgroup v2 memory/pids confinement, fail-closed `TPOW_REQUIRE_CGROUP=1` |
| H16 | 3 | Medium | sandbox/host | Worker scratch was a writable bind of a host directory with no size cap (disk exhaustion); core dumps could land on host disk | `[confirmed]` | Fixed (§12): private 1 GiB tmpfs scratch, read-only solver bind, `RLIMIT_CORE=0` |
| H17 | 3 | Medium | harness/CI | Worst-case run (~141 min) exceeded the 120-min workflow cap; one submission could hold the dedicated host | `[code review]` | Fixed (§12): `run_deadline_s` (1800 s) bounds every timeout; workflow cap 45 min |
| H18 | 3 | High | CI/runner | GPU executor resolved from the dispatched submission ref (`uses: ./...`); any dispatch on a modified ref ran unsandboxed steps on the self-hosted runner | `[code review]` | Fixed in repo (§12): executor pinned `@main`, provenance + ancestry checks, linter; **runner-group workflow restriction is an operator MUST (O1)** |
| H19 | 3 | Medium | build/host | Compiler memory unbounded (template/constexpr bombs) could OOM the host | `[code review]` | Fixed (§12): 32 GiB address-space cap, optional cgroup, `ulimit -c 0` |
| O1-O7 | 3 | High (operator) | infrastructure | Runner admission, ephemerality, network segmentation, shared storage/credentials, privileges, kernel/driver posture, monitoring | n/a | Operator guardrails (§12, `docs/RUNNER-HARDENING.md`); checked by `tools/runner-preflight.sh` |
| CRIT-1 | 4 | Critical | CI | Fork PR calling `benchmark-gpu.yml@main` bypasses G1, runs on H100s, and exfiltrates arbitrary non-hidden host files via multiline `inputs.track` in `upload-artifact` `path:` | `[code review]` | Fixed (§13): job-level `if:` (`workflow_dispatch` + exact track), internal `runs-on`, fixed `_upload/` staging |
| CRIT-2 | 4 | Critical | sandbox/host | Global `apparmor_restrict_unprivileged_userns=0` + 4-syscall `seccomp.rs` allows nested `unshare(CLONE_NEWUSER)` & `io_uring`/kernel LPE inside sandbox | `[code review]` | Fixed (§13): expanded seccomp BPF denylist + Ubuntu 24.04 targeted `/usr/bin/bwrap` AppArmor profile keeping `=1` |
| CRIT-3 | 4 | Critical | infra/preflight | Bare-metal multi-GPU HPC pivot surfaces (RDMA/fabric devices, BMC/IPMI/USB-LAN, cluster scheduler sockets, non-assigned GPUs) unchecked in `runner-preflight.sh` | `[code review]` | Fixed in preflight + runbook (§13, `docs/RUNNER-HARDENING.md` §8); operator verification via `RT-11` |
| HIGH-1 | 4 | High | harness/shell | Writable host `/tmp` lock FD 9 (`flock`) leaked into every sandboxed GPU worker (2 GiB disk write, `LOCK_UN`, cross-trial `fstat` counter) | `[code review]` | Fixed (§13): `9>&-` in `benchmark.sh` + `close_range(3, u32::MAX, CLOSE_RANGE_CLOEXEC)` in `worker.rs` |
| HIGH-2 | 4 | High | sandbox/seccomp | Unfiltered `socket`/`socketpair` allows `AF_VSOCK` (bypasses `--unshare-net` on VM runners) and exotic/cross-netns socket families | `[code review]` | Fixed (§13): `seccomp.rs` restricts `socket`/`socketpair` domain to `AF_UNIX` only |
| HIGH-3 | 4 | High | CI/cgroup/build | Empty repo vars clobbered host `TPOW_REQUIRE_CGROUP=1`/`TPOW_PREFLIGHT_STRICT=1` to `""`; fail-open defaults; `build-solver.sh` & `cgroup.rs` controller bugs | `[code review]` | Fixed (§13): default fail-closed `1` without clobbering host vars; `cgroup_confined = has_memory && has_pids`; `build-solver.sh` fail-closed + `pids.max`/`oom.group` |
| HIGH-4 | 4 | High | build/host | Multi-TU compile `$WORK` host-disk bind bypassed 1 GiB `--tmpfs /tmp` & per-file `ulimit -f` (~120 GiB host `/tmp` fill) | `[code review]` | Fixed (§13): `HOME`/`TMPDIR`/`--chdir` routed into 2 GiB `--tmpfs /tmp`, fail-closed `--size`, `chmod -R u+rwX` cleanup |
| HIGH-5 | 4 | High | preflight | `runner-preflight.sh` direct `/dev/tcp` bypassed by HTTP proxy `CONNECT`, IPv6, UDP; fail-open `nvidia-smi`; scoped `sudo` & group/FS/cred gaps | `[code review]` | Fixed (§13): proxy-aware `curl`, IPv6/UDP, fail-closed all-GPU `nvidia-smi` + `-acp 1`, `sudo -n -l`, cgroup/RDMA/BMC/scheduler checks |
| HIGH-6 | 4 | High | CI/supply | Persistent warm `target/` & `third_party/cutlass` (`core.fsmonitor` in `git status`) enabled cross-job RCE & score forgery on reused hosts | `[code review]` | Fixed (§13): `-c core.fsmonitor=false -c core.hooksPath=/dev/null`, `--no-checkout` verify, immutable `TPOW_CUTLASS_DIR` + `TPOW_OFFLINE_SETUP=1` |
| HIGH-7 | 4 | High | CI/docs | G1 Enterprise requirement & unsafe single-repo-org fallback on public PR repos; missing `.github/CODEOWNERS` | `[code review]` | Fixed (§13): unsafe fallback removed from runbook; `.github/CODEOWNERS` added |
| HIGH-8 | 4 | High | CI | `Verify submission surface` only checked `HEAD^..HEAD` (bypassed by multi-commit branches) and skipped non-`submissions/*` refs | `[code review]` | Fixed (§13): diff against `origin/$DEFAULT_BRANCH...HEAD` + `HEAD^` ancestry; `job.workflow_ref` asserted |
| HIGH-9 | 4 | High | CI/lint | `tools/check-repo.py` `_self_hosted` missed custom labels; Ruby YAML `"true"` key bypassed `pull_request_target` ban; `os.walk` missed submodules | `[confirmed]` locally | Fixed (§13): Ruby `"true"` key fixed, strict GitHub-hosted allowlist, `git ls-tree` submodule check, `upload-artifact` path check |
| MED-1..10 | 4 | Medium | sandbox/build/CI | `/sys`+`/proc` leaks & writable `--dev /dev` & quiet bad-`READY` leak; `run-host-test.sh` caps; compiler `::add-mask::` injection; build seccomp; teardown/quiescence/deadline; merged-`/usr` hide; offline `setup.sh`; stale artifacts; `--note` & env scrub | `[confirmed]` (MED-3) + `[code review]` | Fixed (§13) |
| LOW-1..8 | 4 | Low | harness/build/CI | macOS/musl rlimit compile break; drand download cap; build binds/FDs/`-I` hygiene; `Sampler`/periodic foreign-ctx/`TPOW_ALLOW_FORK`; atomic scratch/`getrandom`; hostname leak; explicit leaderboard caps | `[confirmed]` (LOW-1) + `[code review]` | Fixed (§13) |
| OP-1..4 | 4 | High (operator) | infrastructure | Private staging `git fetch`, G1 Enterprise + upstream VLAN/fabric/BMC isolation + provisioning access hygiene, bare-metal ephemerality, live `RT-01`..`RT-13` sign-off | n/a | OP-1 fixed in workflow; OP-2..4 tracked in `docs/RUNNER-HARDENING.md` §8 & §10 (`RT-01`..`RT-13`) |
| M1 | 1 | Medium | method | Bound is a ~4.6 s cold-start burst; deployment runs hot and sustained | `[estimate]` | Open process decision; documented |
| M2 | 1 | Low | method | Organiser can grind private nonce; drand BLS signature unverified | `[code review]` | Doc corrected; commit-reveal open |
| M3 | 1 | Low | method | Best-of-N submissions inflate the published bound by run-to-run noise | `[estimate]` | Open process decision |
| I1-I6 | 1/2 | Info | various | Audit math (refined for median-of-5), conformance detection, `official` flag, ECC/power | `[confirmed]` | I3, I4 fixed; I1, I6 expanded |

## 1. Scope, assets and threat model

Four assets sit inside the review boundary:

1. The published verified-TOPS bound per GPU model (`docs/RESEARCH.md` §1, `slack`). Any dishonest inflation or missed exact shortcut corrupts it.
2. Ranking integrity: no submission may alter another submission's score or corrupt shared host state.
3. The ranked self-hosted GPU runner holding GitHub Actions runner credentials while compiling and executing untrusted code.
4. TPoW-v1 when deployed as a future protocol primitive, including properties the benchmark does not hit directly (large unit indices, sustained thermal thresholds, error amplification).

Adversary classes considered:

* A1 (contestant): controls `solvers/<track>/` (<= 8 MiB, `.cu`/`.cpp`/headers, inline PTX/asm) and potentially the submission branch name. Seeks an inflated score, runner persistence or credential theft.
* A2 (cryptanalyst): seeks an exact algorithmic shortcut. Exact shortcuts are explicitly welcome because they lower `slack` and expose design flaws before deployment.
* A3 (organiser): controls harness nonces. Relevant only to claims about publicly anchored, ungrindable seeds (M2).
* A4 (deployment prover): operates TPoW inside a compute-accounting treaty protocol (outsourcing, thermal variance, side channels).

Out of scope: NVIDIA kernel driver zero-days, physical tampering with the ranked runner, the Yukon platform's internal submission pipeline outside this repository, and baseline solver throughput.

## 2. Methodology

Pass 1 ran on a 4-vCPU Intel Xeon (Sapphire Rapids class; AVX-512 VNNI, AMX), Linux 6.18, pinned Rust toolchain, gcc 13, Python 3 + numpy 2.5, with real bubblewrap and no GPU or `nvcc`. All Pass 1 attacks (H1-H4, H7, S1) were executed end to end against `tpow-bench`, `g++` and the `tpow` crate, and all regression tests were confirmed to fail on the unfixed commit `31d5700` and pass after remediation.

Pass 2 ran on macOS (`aarch64-apple-darwin`, pinned Rust toolchain, Python 3 + numpy via `uv`), combining exhaustive Python verification scripts (`security/analysis/*.py`), line-by-line spec-vs-code auditing, and static security review of the Linux `#[cfg]` sandbox, seccomp, `/proc`, build-script and GitHub Actions code.

A live Linux and GPU verification pass then ran on `2026-11-30` against commit `fa32f17` on an 8-GPU H100 SXM test node (1-GPU / 16-CPU allocation, Linux `6.8.0-147-generic`, Ubuntu 24.04 x86_64, `NVIDIA H100 80GB HBM3`, driver `580.173.02`, CUDA `12.8.1` / `nvcc 12.8.93`, CUTLASS `v3.9.2`, Rust `1.97.0`, `bubblewrap 0.9.0` with unprivileged user namespaces and BPF `seccomp`, dual-socket `Intel Xeon Platinum 8480CL`). That pass executed the full Linux Rust test suite (`55/55`), `tools/test-build-sandbox.sh` (`11/11` including live `bwrap` H2 rejection), `tools/run-host-test.sh` and `tools/build-solver.sh` with real `nvcc` on all three tracks, untouched official `h100-sxm` and `h100-sxm-gpucpu` baseline benchmarks, and `tools/amx-bench/amx.c`. Remaining unverified items (active multi-GPU poaching PoC and H200 SXM hardware) stay listed in §9.

## 3. Function cryptanalysis

### 3.1 What a shortcut would have to do

Per row and layer, TPoW computes `c = W x` (exact integer) and `x' = q(c, b)`. Because `|c| <= 2^26 < 2^31`, knowing `c mod 2^32` and knowing the integer `c` are equivalent. Any exact shortcut must do at least one of four things: compute the exact integer GEMM cheaper than Hopper's dense INT8 tensor-core rate (§3.2), avoid needing exact `c` by exploiting `q` (§3.3), skip rows, outputs or layers via dependency structure (§3.4), or reuse work across rows, units or trials (§3.5).

### 3.2 Cheaper exact GEMM and cross-architecture emulation

Reproduced by `python3 -I security/analysis/shortcut_cost_model.py` (`security/analysis/shortcut_cost_model.out`). Cost `1.00x` is Hopper dense INT8 tensor-core throughput (`1,979 TOPS`).

| Approach | Cost vs Hopper dense INT8 | Reason |
|---|---|---|
| Strassen, 1 level, operands split into `int8` `lo + 256*hi` | `2.50x` | Sums of uniform `int8` need 9 bits. 4 one-sided products cost 2 GEMMs each and 3 two-sided products cost 4 each (`20 / 8`). |
| Same, `hi` parts on 2:4-sparse INT8 tensor cores (optimistic: ignores `13/256 = 5.08%` 2:4 group violations) | `1.69x` | 7 `lo * lo` GEMMs cost `7`; 13 correction GEMMs at `>= 0.5` each cost `>= 6.5` (`13.5 / 8`). |
| Any offset or `u8`/`s8` encoding to pack sums | No help | Best 256-value window covers exactly `3/4 = 0.750` of `a +- b`, leaving overflow density `>= 1/4 = 0.250` `[confirmed]`. |
| Precomputing `W`-side sums (`W` fixed across `2^26` rows) | No help | Bit width (9 bits), not addition count, causes the extra GEMMs. |
| Deeper Strassen recursion | Worse | Operand bit width grows at every recursion level. |
| Residue (CRT) Strassen: `c` modulo `256`, `255` and `253`, one Strassen recursion per modulus, recombined by CRT | `1.76x` at 256-wide leaves, `1.18x` at 32-wide; `< 1x` only from 8-wide | Sums reduced modulo `m <= 256` wrap back into `int8`, so operands never widen and no sparse cores are needed (exact on a 64 x 64 product through 3 levels `[confirmed]`). The three moduli cover `\|c\| <= 8.26M = 23.6 sigma`. Counting leaf GEMMs only (block additions, reductions and CRT free), `k` levels cost `3 * (7/8)^k` `[estimate]`. Break-even needs `k = 9`, i.e. `8 x 8` leaves: a quarter of the `K = 32` of one INT8 `wgmma` tile (`m64nNk32`), after each operand byte has grown into `(7/4)^9 = 154` leaf-operand bytes per modulus. Two moduli (`2 * (7/8)^k`) would break even at 64-wide leaves, but reach only `P = 65,280 < 2^16`, which §3.3 rules out. |
| FP8 E4M3 balanced base-16 Karatsuba (`lo in [-8,7], hi in [-8,8]`) | `3.00x` | Middle sum `hi + lo in [-15, 14]` is exact in E4M3 (exhaustively verified over all 65,536 `int8` pairs, correcting Pass 1's `4.00x`). Still 3x slower on Hopper, and Hopper's ~14-bit FP8 internal accumulator forces K-chunks `<= 32-64`. |
| FP8 E4M3 naive 2-digit split | `4.00x` | 4 FP8 GEMMs at `1x` INT8 rate, plus K-chunking. |
| FP8 E4M3 CRT / RNS (primes `<= 31` in `[-15, 15]`) | `6.00x-7.00x` | 6 primes (`13*17*19*23*29*31 = 86.8M > 2^26`) cover realistic `\|c\| <= 43.4M`; 7 primes (`955M > 2^27`) cover worst-case `[-2^26, 2^26]`. |
| FP16 / BF16 | `2.00x` | Exact on `int8`, at half INT8 rate on Hopper. Exact FP32 accumulation needs 4 K-chunks of `1,024` (`\|c_chunk\| <= 2^24`) only against the `2^26` worst case; in practice `\|c\|` stays below `2^24 = 48 sigma` and no chunking is needed (below). |
| INT4 / FP4 / binary | n/a | No Hopper `wgmma` path (and INT4 needs `>= 3-4` GEMMs; binary needs `64`). |
| 2:4 sparse INT8 on dense `W = W_1 + W_2` | `1.00x` | 2 sparse GEMMs at `2x` rate yield zero net gain. |
| Winograd 1968 inner product | Not a GEMM | Pair sums `(x + w)` depend on `(row, col)`, leaving tensor cores for CUDA cores. |
| Four-Russians / fixed-`W` tables (`t = 2` byte pairs) | `>> 1x` | `256^2 = 65,536` `int32` entries per column pair and output: `1 GiB` per pair, `2 TiB` per layer, against 80 GB of HBM. Each output needs `2,048` table reads (`8,192 B`), `591x` the `13.9 B` of HBM traffic per output that the peak rate allows (Hopper's `591 ops/B` ridge point, per output). At `t = 1` the table is `16 GiB` and trades one MAC for one read. Read from cache instead, a table fits the `50 MiB` L2 only for `t <= 3`, so one read replaces fewer MACs than one `dp4a` on the same CUDA cores (`shortcut_cost_model.out` §7). |

General bilinear lower bound: a rank-`r` bilinear scheme for `2 x 2` block products saves at most `1 - r/8`. Keeping either operand matrix unsummed forces rank `8` (zero saving), so any saving requires linear combinations of `int8` operands, pushing values into 9 bits with `>= 25%` overflow density. On Hopper, correcting those overflows costs at least `6.5` GEMM-equivalents against the `1` GEMM saved. Doing the ternary corrections on CUDA cores (`~0.25 MNK` scalar ops at `<= 1/16` tensor rate) costs `>= 4` GEMM-equivalents per correction product. That bound is over `Z`. Modulo a small `m` the sums wrap back into `int8` and nothing overflows, so residue Strassen is costed on its own row: it pays one full recursion per modulus, and §3.3 shows it needs three. Verdict on `sm_90a`: closed. Every variant costed here stays above `1x` while its leaves still fill a `wgmma` tile (`1.18x` at best), and the model charges nothing for the block additions.

Cross-architecture emulation (`shortcut_cost_model.out` §4): on B200 (`sm_100a`), native INT8 (`~4,500 TOPS`) still beats BF16 K-split (`~2,250`), FP8 Karatsuba (`~1,500`) and mixed-radix 3-digit NVFP4 Karatsuba (`d0 + 11*d1 + 39*d2`, 6 GEMMs, `~1,500`). On B300 (`sm_103a`), native INT8 drops to `~150-190 TOPS`, so BF16 K-split (`~2,500 TOPS`) and 6-GEMM NVFP4 (`~2,500 TOPS`) dominate native INT8 by more than `10x`; `tpow-v1` must not be ranked on B300. For a future `tpow-v2` on B300 (`~15 PFLOPS` NVFP4 vs `~5 PFLOPS` FP8), `shortcut_cost_model.py` also proves that the naive E4M3 alphabet `[-16, 15]` admits a 2-digit `E2M1 * 2` Karatsuba split (3 NVFP4 GEMMs = `5.0 POPS`, tying native FP8), so `tpow-v2` on B300 must target NVFP4 directly or a wider E4M3 alphabet.

Fixed input for every future hardware audit (`shortcut_cost_model.out` §6): `c` needs about `22` bits, not the `27` bits of the `2^26` worst case. The audit bound of §3.3 gives at least `20.6` bits for any encoding, and a wrapping two's-complement accumulator needs `23` (`22` bits wrap `2.0e-9` of activations, and a `2^22` wrap always flips `q`). A format must be costed without chunking wherever its exact accumulator holds that much. BF16 is the case in today's table: FP32 sums are exact below `2^24 = 48 sigma`, so the 4-way K-split guards only the worst case and is unnecessary in practice (`P[a prefix sum reaches 2^24] <= 1e-54`).

### 3.3 Exploiting `q`

Reproduced by `python3 -I security/analysis/q_and_activations.py 2048` (`security/analysis/q_and_activations.out`); the accumulator-width bound that closes the lattice is in `security/analysis/shortcut_cost_model.out` §6.

Deterministic single-bit sensitivity (A1) `[confirmed]`: flipping any bit `k` in `0..31` of `c` (or `b`, or `v = c + b`) shifts `v` by `+-2^k`, shifting `K * v mod 2^32` by `+-Delta_k` where `Delta_k = (K * 2^k) mod 2^32`. Because the lower 24 bits add a carry in `{0, 1}` into the top byte, `q` changes with deterministic probability 1 over all `2^64` `(c, b)` pairs if and only if `(Delta_k >> 24)` is neither `0x00` nor `0xFF`. For `K = 0x9E3779B1` (the prime `2,654,435,761 = floor(2^32 / phi) - 8`), the 32 top bytes span `[0x10, 0xF3]`, satisfying that condition with wide margin. Narrow power-of-two accumulators (`c mod 2^k`, `k < 32`) therefore fail. For any single-bit flip in a weight or input byte (`delta c = +-2^r * x`, `0 <= r <= 7`, `1 <= |x| <= 128`), the smallest `|K * delta c mod 2^32|` is `8,748,032` (`2^23.06` at `D = 15,360`), well away from small lattice residues.

Approximate accumulators (A3) `[confirmed]`: for Gaussian error `err ~ N(0, sigma^2)` at any `sigma`, `P[q(c + err) = q(c)]` equals `P[err = 0]` plus the `1/256` random floor. Approximate GEMMs (FP8 without K-splitting, low-rank, sketching) convey zero useful information about `q`.

Continued-fraction lattice structure (A2, A4) `[confirmed]`: `K / 2^32` matches `1 / phi` through the first 21 Fibonacci convergents (up to `10,946`) and then follows rational convergents `P = 50,549` (`K * P ≡ -11,547 mod 2^32`), `364,789` (`+1,637`) and `2,604,072` (`-88`). Evaluating `q(c mod P, b)` at hidden-layer magnitudes (`c ~ N(0, 349500^2)`) across `328,192` activations per unit gives:

| Modulus `P` | Width | `\|K*P mod 2^32\|` | Per-activation centred error (analytical) | Unit failure rate (`328,192` acts) |
|---:|---:|---:|---:|---:|
| `50,549` | `15.6` bits | `11,547` (`2^13.5`) | `3.79e-3` (`emp: 3.84e-3`) | `100.00%` |
| `364,789` | `18.5` bits | `1,637` (`2^10.7`) | `7.11e-5` (`emp: 7.20e-5`) | `100.00%` |
| `2,604,072` | `21.3` bits | `88` (`2^6.5`) | `1.02e-9` (`emp: 0 / 2^22`) | `0.03%` |

So `q` is not a random oracle of `c`: it has structured collisions on a 2-D lattice. The lattice still gives a prover nothing, and the reason is arithmetic, not hardware.

Accumulator-width bound (added 2026-12-03 after external review):

1. Any wrong `c` costs at least `2^-24`. `K` is odd, so if `c` is off by any `D != 0` then `K * D mod 2^32` is non-zero, and `q` differs for a fraction `min(1, |K * D mod 2^32| / 2^24)` of the `2^32` biases `b`: at least `2^-24 = 5.96e-8` `[confirmed]` (a shift of `+-1` moves the top byte for exactly 1 of the `2^24` low words). A lattice modulus lowers that fraction towards the floor and never to zero.
2. The audit turns the floor into a width. A kernel has to keep its per-activation error rate under `1.5e-9` (§3.7), so at most `1.5e-9 / 2^-24 = 2.52%` of activations may wrap. With `c ~ N(0, sigma^2)` and `sigma = 349.5k`, every modulus and every choice of representatives then needs `P >= 4.48 sigma = 1.57M` (`2^20.6`) `[estimate]`. The count does not depend on the encoding being modular: two values of `c` that share a code differ in `q` for at least `2^-24` of the biases, so any encoding of `c` needs `1.57M` distinct codes. The tolerance is the generous end: a kernel at `1.5e-9` still fails `97%` of ranked runs, and passing half of them takes `2.9e-10` and `P >= 2.0M` (`2^20.9`).
3. `c` is no wider than that. It carries `20.5` bits of entropy, so a modulus that survives the audit is as wide as `c` and the lattice discards nothing. The table agrees: of the three convergents only `2,604,072` (`21.3` bits) stays under the tolerance.

Two consequences follow. The earlier answer was a hardware one (accumulator width is free on Hopper's `.s32` path, and a non-power-of-two reduction is not). It no longer carries the claim on Hopper and matters only when auditing chips whose fastest exact format has a narrower accumulator (§3.2, last paragraph). The bound also removes residue Strassen on two channels (§3.2), which would otherwise break even at 64-wide leaves: two `int8` moduli reach at most `P = 256 * 255 = 65,280 < 2^16`, where `93%` of activations wrap and get a wrong `q`.

Any future version that changes `K` must re-verify `(Delta_k >> 24) not in {0x00, 0xFF}` for all `k`.

Activation statistics at full `tpow-v1` width `[confirmed]`: over `2,048` rows of a fresh seed (after validating the float64-BLAS pipeline bit-exactly against `tests/vectors/tpow-v1.json` units `0..3`), per-layer measurements are clean:

* Activation-histogram `chi2(255)` is `226.8-266.9` (`99.9%` critical value `330.5`).
* Zero fraction is `0.384-0.393%` (uniform expectation `1/256 = 0.391%`); layer means are `-0.493` to `-0.532` (head `-0.864` over 32 cols; uniform mean `-0.5`).
* Per-column mean test has `df = 4,096` (theoretical mean `-0.5` is known, not sample-estimated); observed `3,967.6-4,257.7` sits below the exact `99.9%` critical value `4,381.4` (correcting Pass 1's `df = 4095` / `4415` typo in `q_and_activations.py`).
* Maximum `|corr|` across `256^2` column pairs is `<= 0.1084` (noise floor `~0.10` at `N = 2,048`); lag-1 row correlation `<= 0.0089`; `|corr(x', c)| <= 0.0018`; all 8 bits of the last hidden layer lie within `0.0003` of `0.5`; max input-to-head `|corr| = 0.0929` (noise `~0.088`).
* Accumulator `std(c)` is `43,714` on embed and `~349.5k` on hidden layers; max observed `|c|` is `1,919,822` (`2^20.9`), far below the `2^26` worst-case bound.

No sparsity, skew or linear structure exists to exploit.

### 3.4 Skipping work

The head is dense in all 4,096 outputs of hidden layer 4, each hidden layer is dense in all 4,096 inputs, and `D_u` hashes all `m * h = 512` head bytes. Every MAC sits on the dependency path of `D_u`. Nonlinear truncation in `q` blocks layer collapse (`W_{l+1} W_l`): rewriting `2^24 c' = W' A - W' (A mod 2^24)` still demands the exact low 24 bits of every pre-truncation `A`.

### 3.5 Reuse across trials, rows and units

Across trials, the harness draws a fresh 256-bit seed after `READY` and runs a fresh sandboxed worker process. Across rows, input blocks are independent SHA-256 outputs sharing only `W`. Across units, Pass 1 identified counter aliasing at `u >= 2^59` (S1), now blocked by the normative `u < 2^59` domain enforced in every implementation.

### 3.6 Hash, PRG and 128-bit digest bounds

Domain separation is clean: the 8-byte ASCII tags `"tpow/v1P"` (52-byte PRG message, 1 SHA-256 compression), `"tpow/v1D"` (560-byte digest message, 9 SHA-256 compressions) and `"tpow/v1S"` (84-byte trial seed message) differ in both prefix and length. Stream IDs encode type in the high byte and layer index `l < 2^24` in the low 24 bits. Each unit digest binds `seed` and `le64(u)`, preventing unit reordering or cross-seed replay.

Truncating `D_u` to 128 bits is sound (`security/analysis/audit_and_bounds.out` §5). Because the verifier recomputes the exact expected `D_u` for each audited `u` rather than checking pairwise collisions between prover outputs, 64-bit birthday collision attacks do not apply. Forging a single unit digest without evaluating `y_u` requires `2^128` SHA-256 calls; multi-target forgery against any of `2^22` units in a trial requires `2^106` calls (`2^103.2` across all 7 timed trials in a run).

### 3.7 Allowed optimisations, rare-error amplification and physical side channels

Running CUDA-core `dp4a` alongside tensor cores adds `124-247 TOPS` (`6.2-12.5%`) in theory (`shortcut_cost_model.out` §5), though it shares issue slots, register file and the `700 W` TDP, making net gain near zero; it is exact and allowed (tracked by H6). Exact operand-encoding tricks that lower CMOS bit-toggle power and raise boost clocks under `700 W` are fair because a real covert prover would use them too.

Rare-error kernels are tightly bounded by unit-level error amplification (`audit_and_bounds.out` §4). Each unit computes `328,192` activations (`16 * (5 * 4096 + 32)`): an independent per-activation error rate of `1e-6` corrupts `28%` of units (zero chance of passing), `1e-8` corrupts `0.33%` of units (`3.7e-6` optimal-median escape), and staying below `f = 0.05%` unit error requires `p_act <= 1.5e-9`. On Hopper no faster "usually exact" path exists anyway; on future FP8 architectures (Blackwell `tpow-v2`), rare-error kernels are plausible and `k` must be sized accordingly (I6).

On ranked hardware, ECC should stay enabled (checked in `runner.txt`). Because `q` amplifies any single-bit accumulator error with probability 1 into a corrupted activation and digest, an uncorrected SRAM/HBM bit flip fails the trial noisily rather than silently inflating a score. Power, thermal and supply-current side channels do not help a contestant cheat the leaderboard (stock 700 W power limits are checked), while in deployment they serve the defender by binding TPoW execution to the physical chip (`docs/RESEARCH.md` §8).

## 4. Pass 1 harness and infrastructure findings

All findings below were discovered and confirmed against commit `31d5700`, then remediated in §10.

### H1 (High): CPU budget bypassed by auto-reaped children `[confirmed]`

`src/harness/procstat.rs` sums `utime + stime + cutime + cstime` over the live process tree in `/proc`. Linux adds a child's CPU time to its parent's `cutime`/`cstime` only inside `wait()`. When the parent sets `SIGCHLD = SIG_IGN` (or `SA_NOCLDWAIT`), children are auto-reaped and their CPU time vanishes. Exited threads stay in their process's counters; auto-reaped child processes do not.

Proof: `security/poc/reap_accounting.c` burned `3 x 1.0 CPU-s` in children; `/proc` saw `3.00 s` when waited for and `0.00 s` under `SIG_IGN`. Running `security/poc/cpu_budget_bypass_worker.c` against `tpow-bench` with `cpu_budget_cores = 0.25` (`security/poc/run_cpu_budget_bypass.sh`):

| Configuration | Measured CPU | Result |
|---|---|---|
| Control: honest solver, unsandboxed | `2.76-2.78` cores | `FAILED` (over budget) |
| Control: honest solver, under bwrap | `1.88-2.33` cores | `FAILED` (over budget) |
| Attack: same work in auto-reaped child, unsandboxed | `0.00` cores | `OK`, all audits pass |
| Attack: same, under bwrap | `0.00` cores | `OK`, `1,032` audited units, `0` failures |

Impact: voided the GPU-only track rule. A solver could fork short-lived AMX children (`4.5 TOPS` measured on 1 core, `15.7 TOPS` on 4 vCPUs via `tools/amx-bench/amx.c`; up to `~450 TOPS` peak on a 2 x 56-core DGX H100 host, roughly `20%` of H100 peak). Under a 700 W power-limited GPU at `1,500-1,800 TOPS`, that left `+20-45%` room below the `2,205 TOPS` ceiling. Fixed in §10 via a seccomp filter blocking process creation on every worker (validated cgroup alternative `cpu.stat:usage_usec` saw all `6.01 CPU-s` and remains a good operator-level enforcement layer).

### H2 (High): untrusted code compiled unsandboxed; `.incbin` reads any host file `[confirmed]`

`tools/build-solver.sh` invoked `nvcc` (and host `g++`/`as`) outside bwrap as the runner user. Both `asm(".incbin \"/any/path\"")` and `#include "/abs/path"` embed arbitrary runner-readable host files into the compiled binary at build time.

Proof: `security/poc/incbin_exfil.cpp` embedded a secret file that was then deleted before execution; the binary still printed `EXFIL (82 bytes): RUNNER-SECRET...`. Paired with stderr forwarding (H3), this could steal self-hosted runner credentials (`actions-runner/.credentials_rsaparams`) into public Actions logs and allow an attacker to impersonate the ranked runner and forge scores. Fixed in §10 by compiling inside bubblewrap (`TPOW_BUILD_SANDBOX=required` in ranked CI); ephemeral JIT-registered runners remain an operator requirement.

### H3 (High): runtime sandbox exposed host filesystem plus public stderr `[confirmed]`

`sandbox.rs` originally used `--ro-bind / /` and hid only `TPOW_SANDBOX_HIDE` (default `/home:/root:/var/tmp`). Under `--unshare-user --uid 65534`, the user namespace still maps to the runner's real uid outside, so mode-600 files owned by the runner user outside `/home` remained readable. Forwarded worker stderr (200 x 400 chars per worker across 8 workers) provided an exfiltration channel into CI logs.

Proof: a mode-600 canary at `/srv/actions-runner/.credentials_rsaparams` was read by `security/poc/runtime_exfil_worker.sh` under real `tpow-bench` with `sandbox: "bwrap"` and printed verbatim into the harness log while the run still exited `tpow-bench OK`. Fixed in §10 with an allow-list read-only root and `TPOW_QUIET_WORKER=1`.

### H4 (Medium): GitHub Actions script injection via branch name `[confirmed]`

`.github/workflows/benchmark-gpu.yml:106` originally interpolated `${{ github.ref_name }}` directly inside a bash `run:` line (`--note "${{ github.ref_name }}@${{ github.sha }}"`). `git check-ref-format` accepts `"`, `;`, `$( )`, backticks and `${IFS}` in branch names (`submissions/a";echo${IFS}INJECTED-COMMAND-RAN;"` executed outside every sandbox on the GPU runner). Fixed in §10 by passing `NOTE` through `env:`.

### H5 (Medium): GPU isolation failed open `[code review]`

`sandbox.rs::nvidia_nodes(None)` originally bound every `/dev/nvidia<N>` when `/proc/driver/nvidia/gpus/<bus>/information` could not be parsed, leaving only advisory `CUDA_VISIBLE_DEVICES` (which a static constructor can clear before `cuInit`). On an 8-GPU HGX box, borrowing partial capacity from a second GPU could add `+10-15%` while staying under the physical ceiling. Fixed in §10 (fail closed + post-trial `foreign_contexts` check) and tightened further in Pass 2 (H12).

### H6 (Low/Medium): physical ceiling missed host CPU and non-tensor paths `[code review]`

The ceiling `1979 * (clocks.max.sm / 1830) * 1.03` (`~2,205 TOPS`) applied identically to `h100-sxm-gpucpu`, which would reject an honest GPU+AMX submission (`~1,900 + 300-450 TOPS`). Fixed in §10 via `ceiling_extra_tops` (`600` on `h100-sxm-gpucpu`) and wording that ceiling hits are held for human review rather than ruled invalid.

### H7 (Low): `OK` exit without `score.json` `[confirmed]`

`write_json` originally printed a warning on failure and still exited `0` with `tpow-bench OK`. Fixed in §10.

### S2 (Low): `first_unit` never exercised `[code review]`

Conformance and all timed trials originally passed `first_unit = 0`, leaving non-zero unit-offset paths untested. Fixed in §10 by drawing uniform `first_unit < 2^40` per timed trial.

## 5. Spec and reference findings

### S1 (Low for challenge, Medium for deployment): PRG counter overflow aliased units `[confirmed]`

SPEC §5 originally allowed any `u64` `u` where `u * m` did not overflow (`u < 2^60`), whereas unit `u` starts at PRG block `u * m * (e / 32) = 32 u`, overflowing `u64` at `u >= 2^59`. In release builds Rust wrapped, CUDA wrapped and Python raised `struct.error`. Running `security/poc/alias_units/` against commit `31d5700` confirmed identical inputs and head outputs `y` for `(0, 2^59)`, `(7, 7 + 2^59)` and `(2^59 - 1, 2^60 - 1)`, which would give a deployment prover a 2x shortcut on aliased pairs. Fixed in §10 by restricting the normative domain to `u < floor(2^64 / (m * e / 32))` (`2^59` for `tpow-v1`) across `SPEC.md`, Rust, Python and `worker/main.cpp`.

### S3 (Low): `Params::validate` accumulator bound off by one `[code review]`

`src/spec.rs:149` checked `d > 131_072`, allowing `d = 131,072 = 2^17` where `|c| = 2^17 * 128^2 = 2^31` overflows signed `i32` (panicking `model.rs` naive checks and `reference/tpow_ref.py`'s `|c| < 2^31` check) and omitted checking `e` (layer-0 input width). Documented in Pass 1 and fixed in code in Pass 2 (§11).

## 6. Methodology, audit soundness and informational findings

### M1 (Medium, open): burst score vs sustained deployment threshold

Ranked trials take ~`4.6 s` at peak from a GPU cooled to `<= 45 C`. Power-limit steady state settles in milliseconds, while thermal steady state on a `700 W` SXM module takes tens of seconds to minutes. Live H100 SXM baseline measurements confirmed this directly: the die drops below the `45 C` gate about `2 s` after each trial, but the heatsink stays warm, so the temperature at `RUN` climbed from `31 C` to `45 C` over one ranked run and throughput drifted down `1.1%` (`docs/HARNESS.md` §3). Calibrating a deployment threshold `(1 - eps) * bound` from a cold-start burst score forces verifiers to widen `eps` for honest hot racks, directly expanding covert capacity. Keep burst scores for fast iteration and publish a sustained hot-box score (e.g. 10 x 60 s back-to-back, no thermal gate) for leaderboard leaders before calibrating deployment thresholds.

### M2 (Low, open): organiser nonce grinding and unverified drand signature

`seed_t = H("tpow/v1S" || drand || round || nonce_t || t)` mixes an uncommitted private nonce and does not verify drand's BLS signature. Cost is data-oblivious and per-seed power averages over `67.5 M` weight bytes, so practical impact is small, though stronger claims about organiser ungrindability require logging `H(nonce_t)` before drand round `R` is published and verifying round `R`'s BLS signature. `docs/HARNESS.md` §4 has been corrected to match what the mechanism actually provides.

### M3 (Low, open): best-of-N selection bias

Under ~`1%` run-to-run spread, taking the maximum over repeated submissions drifts upward by noise. Any published deployment bound should come from a confirmed re-run of the leading solver (for example, the median of 3 independent runs on the ranked host).

### Informational items

I1. Audit soundness math (refined in Pass 2, `security/analysis/audit_and_bounds.py`): because units `0` and `n - 1` are always checked, a rational cheater skips them and only fakes interior units in `{1, ..., n - 2}`. Each timed trial draws `1,024` distinct interior units without replacement (`7,168` across 7 timed trials, correcting Pass 1's `7,182` exponent). Under median-of-5 scoring with 2 indistinguishable warm-ups, cheating independently per trial with optimal probability `q*` (needing `>= 3` of 5 measured trials to shift the median) raises escape probability vs always-cheating: `3.3e-15` vs `5.1e-32` at `f = 1.0%`, `0.81%` vs `0.077%` at `f = 0.10%` (`10.5x`), and `6.65%` vs `2.77%` at `f = 0.05%` (`2.4x`). Gains with meaningful escape probability remain well below ~`1%` measurement noise.

I2. Conformance detection: workers can identify the conformance run (fixed public seed `00..1f`, `first_unit = 0`, no telemetry sampler). This is harmless because every timed trial uses private randomness and independent CPU audits; never rely on conformance for security.

I3. `score.json` `"official": true` is a configuration flag, not a cryptographic attestation. Only artefacts produced by the organiser's ranked CI runner count (documented in `README.md`).

I4. Workflow-command injection via worker stderr was mitigated by the `[worker:...]` prefix and eliminated in ranked CI by `TPOW_QUIET_WORKER=1` (H3).

I5. The thermal gate result is recorded in `run.json` rather than enforced as a hard fail; a solver keeping the GPU warm only hurts its own score.

I6. Verification is sampling-based, not succinct (`2.16 GOP` per checked unit; `1,026` units take ~6 s on 4 AVX-512 VNNI vCPUs). Per-activation error amplification (`328,192` activations/unit) forces rare-error kernels below `p_act = 1.5e-9` to stay under `0.05%` unit error; future FP8 tracks must size `k` against any approximate-but-nearly-exact kernel. GPU memory is not scrubbed between processes by the NVIDIA driver (do not share ranked hosts with other tenants).

### Documentation corrections applied across passes 1 and 2

| Doc | Previous claim | Correction |
|---|---|---|
| `HARNESS.md` §6, `README.md` | Worker `<= 2.0` CPU cores over process tree | Enforced via seccomp no-new-processes filter (H1) on all tracks |
| `HARNESS.md` §7 | Read-only root hides `/home`, `/root` | Replaced with allow-list root and `TPOW_QUIET_WORKER=1` (H3) |
| `HARNESS.md` §4 | Nobody, including organiser, can tune inputs | Clarified organiser can grind uncommitted nonce (M2) |
| `HARNESS.md` §3 | 4.6 s reaches thermal steady state | Reaches power steady state, not thermal steady state (M1) |
| `RESEARCH.md` §6.1, `SECURITY-REVIEW.md` §3.2 | Strassen `2-4x`; FP8 Karatsuba `4x` ("middle sums not e4m3-exact") | Strassen `>= 1.69x` (sparse optimistic) / `2.50x` (dense); balanced base-16 FP8 Karatsuba is exact at `3.00x` |
| `SPEC.md` §5, §6, §7 | Any `u * m` not overflowing; `D_0..D_{n-1}`; `99.3%` hidden ops; "no `K*2^k` has zero top byte" | `u < floor(2^64/(m*e/32))` (`2^59`, S1); `(seed, first_unit, n)` (S2); `99.42%` hidden ops; exact `top not in {0x00, 0xFF}` and continued-fraction lattice |
| `SECURITY-REVIEW.md` §3.3, `q_and_activations.py` | `chi2(4095) 99.9% = 4415` | Exact `df = 4,096` and `99.9%` critical value `4,381.4` |
| `RESEARCH.md` §7, `SECURITY-REVIEW.md` I1 | `(1-f)^7182` always-cheat only | Interior `7,168` hypergeometric + optimal randomised median-of-5 curve |
| `RESEARCH.md` §6.1, §6.2 and §8, `SECURITY-REVIEW.md` §3.2 and §3.3 (2026-12-03, after external review) | `c mod P` closed by a hardware argument; no residue Strassen row; Four-Russians tables `64 MiB` per pair for 128 output columns; fixed-`W` question stated without a model | Closed by the audit bound `P >= 1.57M` (`2^20.6`), as wide as `c`; residue Strassen costed at `3 * (7/8)^k`; `int32` tables are `1 GiB` per pair, `8,192 B` of reads per output against a `13.9 B` budget; fixed-`W` amortisation is offline rectangular matrix multiplication and goes to specialist review |

## 7. Historical Pass 1 remediation order

Pass 1 ordered fixes in nine stages: H4 (`env:` in workflow), H1 (seccomp / cgroup accounting), H3 (allow-list bwrap + quiet stderr), H2 (sandboxed build + ephemeral runners), H5 (fail-closed GPU minor + context check), S1 and S2 (`u < 2^59`, random `first_unit`), H6 and H7 (`ceiling_extra_tops`, nonzero exit), M1-M3 process decisions, and doc corrections. Completed items are tracked in §10 (Pass 1) and §11 (Pass 2).

## 8. Reproduction

CPU-only commands from the repository root (substitute `uv run --with numpy python3` for `python3 -I` on the two `numpy` scripts if system Python lacks `numpy`):

```bash
cargo test --release --locked                                       # full unit + harness self-test suite
python3 -I security/analysis/audit_and_bounds.py | diff -u security/analysis/audit_and_bounds.out -
python3 -I security/analysis/shortcut_cost_model.py | diff -u security/analysis/shortcut_cost_model.out -
python3 -I security/analysis/q_and_activations.py 2048              # validates vs KAT first, ~1-5 s
security/poc/run_cpu_budget_bypass.sh                               # Linux: post-H1 fix, attack fails before READY
mkdir -p build
gcc -O2 -mamx-tile -mamx-int8 -pthread tools/amx-bench/amx.c -o build/amx && build/amx 1   # SPR/GNR Xeon AMX peak
g++ -O2 -DEXFIL_PATH='"/etc/hostname"' security/poc/incbin_exfil.cpp -o build/incbin && build/incbin   # standalone H2 demo
```

H3 under real bwrap (Linux): copy `target/release/tpow-cpu-solver` outside `/home`, plant a canary at `/srv/actions-runner/.credentials_rsaparams`, and run `tpow-bench` with a copy of `leaderboards/dev-cpu.json` setting `"sandbox": "bwrap"` and `--solver security/poc/runtime_exfil_worker.sh`. Post-fix, the canary is invisible and `TPOW_QUIET_WORKER=1` drops worker stderr.

S1: `cd security/poc/alias_units && cp ../../../Cargo.lock . && cargo run --release --offline`. Pre-fix this printed identical inputs and head outputs for `u` and `u + 2^59`; post-fix it panics at `Model::input_rows` with `outside the domain u < 576460752303423488`.

## 9. Limitations and hardware validation pending

Live Linux and H100 SXM verification completed on `2026-11-30` (driver `580.173.02`, CUDA `12.8.1`, `bubblewrap 0.9.0`; §11). Official runs of the shipped baseline on `h100-sxm` and `h100-sxm-gpucpu` confirmed the BPF `seccomp` filter, the `bwrap` allow-list and NVIDIA user-space library paths, single-device `/dev/nvidia4` binding, `foreign_contexts` checks, `clocks_event_reasons` (`0x4`, `SW Power Cap`) telemetry, thermal gating (`<= 45 C`), and `0` audit failures across `7,182` audited units per run. That live pass also ran `tools/amx-bench/amx.c` on the `2 x 56-core Intel Xeon Platinum 8480CL` host (`6,663.9 GOPS` on 1 thread, `53,165.6 GOPS` or `3.32 TOPS/thread` in a 16-CPU cgroup, consistent with `h100-sxm-gpucpu`'s `600 TOPS` `ceiling_extra_tops`) and exposed a real `sandbox.rs` `--tmpfs /tmp` mount-ordering bug (fixed in §11).

Four hardware and governance items remain open before publishing deployment bounds:

1. Active multi-GPU H5 poaching PoC on an 8-GPU HGX host: clear `CUDA_VISIBLE_DEVICES` inside a static constructor on a host with multiple GPUs visible to the runner and confirm no second GPU is accessible inside `bwrap` (the prior pass confirmed benign single-device binding on an 8-GPU node where `/dev/nvidia0..7` existed on the host under a 1-GPU allocation).
2. H200 SXM hardware validation and untouched `h200-sxm` baseline run (no H200 nodes were available during the `2026-11-30` pass).
3. An AMX-assisted GPU+CPU solver on `h100-sxm-gpucpu`, plus a full-host unthrottled `tools/amx-bench/amx.c` run across all 112 physical cores outside a 16-CPU cgroup if tighter `ceiling_extra_tops` calibration is needed.
4. Burst-vs-sustained throughput measurements (M1) on H100 and H200 SXM under stock `700 W` power limits, alongside open process decisions M1, M2 and M3.

External to this repository, the Yukon submission service's branch-naming and editable-path enforcement were not audited (though `benchmark-gpu.yml` now independently re-verifies the submission tree). On the cryptanalytic side, fixed-`W` amortisation across the `2^26` rows of a trial (`docs/RESEARCH.md` §8, item 4) remains open. It is an offline rectangular matrix-multiplication question, the leaderboard is not evidence either way, and it needs a targeted review by an algorithms specialist.

## 10. Pass 1 remediation status

Pass 1 fixes landed with regression tests derived from the PoCs. Every new or extended test was verified to fail on the unfixed commit `31d5700` and pass on the fixed tree (`cargo test --release --locked`: 15 unit tests and 13 harness tests at the end of Pass 1).

| ID | Change | Verification |
|---|---|---|
| H1 | `src/harness/seccomp.rs`: classic-BPF filter returning `EPERM` for `fork`, `vfork`, non-thread `clone`, foreign-arch and x32 syscalls, and `ENOSYS` for `clone3` (glibc falls back to `clone`, keeping pthreads working). Passed via `bwrap --seccomp FD` or installed in `pre_exec` unsandboxed. `TPOW_ALLOW_FORK=1` disables it and forces `official = false`. | `child_processes_are_blocked` (with and without bwrap); `filter_blocks_processes_but_not_threads`. `run_cpu_budget_bypass.sh` now fails with `worker exited before READY`. |
| H2 | `tools/build-solver.sh`: compiles inside bwrap (`--unshare-all`, allow-listed system dirs + CUDA, CUTLASS, `worker/` and solver dir read-only; output copied out of private `$WORK`). `TPOW_BUILD_SANDBOX=required` in ranked CI and `ci.yml`. | Tested with g++ stand-in: benign solver builds; `.incbin "/etc/passwd"` and `.incbin "<repo>/.git/config"` fail with `file not found`; control with `TPOW_BUILD_SANDBOX=off` embeds `/etc/passwd`. |
| H3 | `src/harness/sandbox.rs`: empty read-only root with allow-listed system paths (`HARNESS.md` §7) replacing `--ro-bind / /`. Worker stderr sanitised; `TPOW_QUIET_WORKER=1` drops it in ranked CI. | `sandbox_blocks_escapes` verifies `/etc/passwd`, `/etc/hostname`, `/opt`, `/srv`, `/var`, `/mnt`, `/media` are invisible; planted `/srv/actions-runner/.credentials_rsaparams` reports `(not visible)`. Tests `quiet_mode_drops_worker_stderr` and `stderr_lines_are_sanitized`. |
| H4 | `benchmark-gpu.yml`: `NOTE: ${{ github.ref_name }}@${{ github.sha }}` passed via `env:`. Zero `${{ }}` left inside `run:` scripts. | Verified by repo lint across `.github/workflows/`. |
| H5 | `nvidia_nodes(None)` binds no GPU node; `tpow-bench` aborts under bwrap if minor is unknown (`TPOW_GPU_MINOR` override). `nvidia-smi --query-compute-apps` checks for worker PIDs on other GPUs. | Unit test `foreign_context_parsing`; real GPU check pending (§9). |
| H6 | `gpu.ceiling_extra_tops` (`600` on `h100-sxm-gpucpu`); ceiling failure message states "held for human review". | Config loads and validates. |
| H7 | `tpow-bench` creates `--out-dir` and fails nonzero if `score.json` cannot be written. | Test `unwritable_output_fails`. |
| S1 | Normative `u < floor(2^64/(m*e/32))` in `SPEC.md` §5, `Params::unit_limit()`, `Model::input_rows`, `reference/tpow_ref.py` and `worker/main.cpp`. KATs unchanged. | `last_valid_unit_works_and_first_invalid_is_rejected`; Rust/Python boundary agreement step in `ci.yml`; `worker/main.cpp` stub tested across `2^59` boundary. |
| S2 | Timed trials draw random `first_unit < 2^40`, recorded in `run.json`; audits check absolute units. | Test `solver_ignoring_first_unit_fails_audit`; baseline CUDA solvers verified 64-bit clean. |

## 11. Pass 2 follow-up audit and hardening

Pass 2 inspected the post-remediation tree, refined the cryptanalytic scripts in `security/analysis/`, and closed eight additional implementation, build, harness and CI issues:

| ID | Severity | Area | Finding and fix | Status |
|---|---|---|---|---|
| H8 | High | build/CI | `tools/build-solver.sh:33` collected solver sources with newline-delimited `find ... \| sort \| mapfile -t`. Git allows `\n` in filenames, so two 0-byte files under `solvers/<track>/` could inject arbitrary `nvcc`/`g++`/`ld` flags (`-Xcompiler`, `-ccbin`, `--run`), breaking fixed flags inside bwrap and yielding build-time RCE when unsandboxed. Fix: NUL-delimited `find -mindepth 1 -print0`, `LC_ALL=C` strict `[A-Za-z0-9._/-]` charset with no leading `-` segment, symlink/special-file and `/` rejection, `<= 512` entry cap, `--remount-ro /`, bounded `--size 1G --tmpfs /tmp`, strict `TPOW_BUILD_SANDBOX`/`ARCH` validation, `readlink -f` on `NVCC`, and regression script `tools/test-build-sandbox.sh`. | Fixed (Pass 2): `11/11` assertions verified live on Linux H100 SXM with `bubblewrap 0.9.0`, incl. real `bwrap` H2 `.incbin`/`#include` rejection |
| H9 | High | CI/supply | `tools/fetch-cuda-redist.sh` fetched four NVIDIA `.tar.xz` archives without SHA-256 verification and guarded re-runs solely on `-x .cuda/bin/nvcc`, allowing a half-extracted `.cuda/` directory to be cached. Fix: pinned all four official NVIDIA `redistrib_12.8.1.json` SHA-256 checksums (`cuda_nvcc 12.8.93`, `cuda_cudart 12.8.90`, `cuda_cccl 12.8.90`, `libcublas 12.8.4.1`), atomic staging with a completion stamp, TLS 1.2 + retries, safe tar flags; tightened `tools/fetch-cutlass.sh` with atomic staging, `core.hooksPath=/dev/null`, `GIT_TERMINAL_PROMPT=0`, and clean working-tree check. | Fixed (Pass 2): checksums verified live against NVIDIA manifest; checked by `tools/check-repo.py` |
| H10 | High | harness/build | Three host-DoS vectors on self-hosted runners: (a) `worker.rs:142` `BufReader::split(b'\n')` buffered arbitrarily large newline-free stderr lines into trusted harness RAM even in quiet mode; (b) `sandbox.rs:145` mounted `--tmpfs /tmp`, `/dev/shm` and `/run` without `--size` caps (default 50% of host RAM) and created `0o1777` scratch dirs; (c) `tools/build-solver.sh` lacked a compile timeout and output-size cap against template/constexpr/`.space` bombs. Fix: fixed 4 KiB chunked stderr drain (`MAX_STDERR_LINE_BYTES = 1024`, zero heap growth in quiet mode), decimal-byte `--size` caps on bwrap tmpfs (`/tmp` 1 GiB, `/dev/shm` 1 GiB, `/run` 64 MiB), `0o700` per-trial scratch dirs with RAII cleanup, `TPOW_SANDBOX_HIDE` file masking (`--ro-bind /dev/null`), plus compile timeout (`TPOW_BUILD_TIMEOUT_S=300`) and output cap (`TPOW_MAX_SOLVER_BYTES=256 MiB` + `ulimit -f`) in `tools/build-solver.sh`. | Fixed (Pass 2): `stderr-flood` E2E test, sandbox argv unit tests, and `tools/test-build-sandbox.sh` |
| H11 | High | harness | Multiple fail-open paths in `tpow-bench` and `src/harness/`: (a) `num()` returned `f64::NAN` on `nvidia-smi` `[N/A]`, making `power_limit`, physical ceiling and `cpu_budget_cores` comparisons evaluate `false` (bypass); (b) `procstat::tree_cpu_seconds` returned `0.0` if `/proc` was unreadable or `root` missing, passing CPU budgets at `0.00` cores; (c) `gpu::compute_pids` swallowed errors and misparsed `"No running processes found"`, while `utilization_pct` defaulted errors to `0.0`; (d) `cpu_budget_cores` was skipped on warm-up trials. Fix: fail-closed `Result` accounting in `procstat.rs` (plus panic-safe stat parsing), finite-number gates across power/ceiling/budget/stats, strict integer PID parsing with error propagation in `gpu.rs`, CPU-budget enforcement across all timed trials (warm-up and measured), and trailing-stdout-byte rejection during `EXIT_GRACE`. | Fixed (Pass 2): unit tests for NaN gates, procstat and `gpu.rs`, plus `extra-bytes` and `cpu_budget_is_enforced` E2E tests |
| H12 | Medium | harness | H5 defence-in-depth `foreign_contexts` ran after the 500 ms `EXIT_GRACE` sleep (leaving a window to destroy a poached GPU context before inspection), and `gpu.rs:55` truncated PCI bus IDs via `bus[len-12..]`, corrupting multi-segment domains `> 0xFFFF`. Also `gpu.rs:180` queried deprecated `clocks_throttle_reasons.active` instead of `clocks_event_reasons.active`, and `metrics.temp_c_max` computed median instead of max. Fix: run `foreign_contexts` immediately after `Ev::Done` (before `EXIT_GRACE`), match full PCI bus ID before stripping leading zeros, fail closed if `/dev/nvidia<minor>` is absent on disk, probe `clocks_event_reasons.active` with `clocks_throttle_reasons.active` fallback, reap `Sampler` on `Drop`, and compute true max temperature. | Fixed (Pass 2): unit tests plus live H100 SXM verification of `/dev/nvidia4`, `foreign_contexts` and `clocks_event_reasons` (`0x4`); multi-GPU PoC pending (§9) |
| H13 | Medium | worker | `worker/main.cpp` failed `write_all` on `EINTR`, had `uint64_t` wrap risk in `st->emitted + n_units`, did not validate `PARAMS` before dividing by `p.m * (p.e / 32)` (SIGFPE on `m = 0` or `e < 32`), and used permissive `sscanf("%llu")` on `RUN`. Fix: `EINTR` retry loops, overflow-safe `uint64_t`/`size_t` emit checks, `PARAMS` validation, `write_all` for `READY`, and strict unsigned `RUN` parsing. | Fixed (Pass 2): compiled `-Wall -Wextra -Werror` stub E2E test in `tests/harness.rs` |
| H14 | Medium | CI | `.github/workflows/ci.yml:84-86` compiled contestant `tpow_device.cuh` and executed `/tmp/host_test` unsandboxed on the CI runner. `benchmark-gpu.yml` did not allowlist `TRACK`, verify `git ls-tree` modes/filenames, scrub dangerous runner env vars (`TPOW_UNSAFE_NO_SANDBOX`, `TPOW_ALLOW_FORK`, `TPOW_SOLVER_SRC`), remove `untrusted/` before benchmarking, emit a provenance manifest, or assert `official == true && sandbox == "bwrap" && audit_failures == 0` before reporting a score. Fix: sandboxed `host_test` via `tools/run-host-test.sh` (`TPOW_BUILD_SANDBOX=required`, `timeout`, `ulimit -f`, bounded `--size` tmpfs, solver-tree checks), least-privilege `contents: read` permissions, `TRACK` allowlist + `LC_ALL=C` `git ls-tree` blob-mode/charset checks + immediate `rm -rf untrusted`, env scrubbing, fail-closed score assertions, `provenance.json` + `solver-manifest.sha256`, `Upload score` gated on `if: success()`, and `tools/check-repo.py` lint gate (covering `*.yml`/`*.yaml` and job-level permissions) in `ci.yml`. | Fixed (Pass 2): verified by `tools/check-repo.py` and `tools/run-host-test.sh` |
| S3 | Low | spec/code | `Params::validate` checked `d > 131_072` (allowing `\|c\| = 2^31` signed overflow) and did not check `e >= 131_072` or `hidden_layers + 2` overflow. Fix: enforce `d < 131_072`, `e < 131_072` and `hidden_layers <= 0x00FFFFFD` in `SPEC.md` §2, `src/spec.rs` and `worker/main.cpp`. | Fixed (Pass 2): `spec.rs` boundary unit tests and `worker/main.cpp` test |

Pass 2 also expanded the Rust test suite from 28 tests at the end of Pass 1 to 53 tests on macOS (31 library unit tests including a cross-platform classic-BPF bytecode evaluator covering both `x86_64` and `aarch64` policies, 3 `tpow-bench` unit tests, and 19 end-to-end adversarial harness tests) and 55 tests on Linux (adding the live kernel seccomp unit test and `child_processes_are_blocked` end-to-end test), alongside `tools/test-build-sandbox.sh`, `tools/run-host-test.sh`, `tools/check-repo.py`, and the three verified scripts in `security/analysis/`.

### Live Linux and H100 SXM verification (2026-11-30)

On `2026-11-30`, commit `fa32f17` ran end to end on an H100 SXM test node (`NVIDIA H100 80GB HBM3`, driver `580.173.02`, CUDA `12.8.1` / `nvcc 12.8.93`, CUTLASS `v3.9.2`, Rust `1.97.0`, `bubblewrap 0.9.0` with unprivileged userns and BPF `seccomp`):

* `cargo test --release --locked` passed `55/55` tests (`32` library, `3` `tpow-bench`, `20` `tests/harness.rs` including live Linux `bwrap` escape tests, `seccomp` fork blocking and warm-up + measured CPU-budget enforcement).
* `NVCC=.cuda/bin/nvcc tools/test-build-sandbox.sh` passed `11/11` assertions, including live `bwrap` H2 `.incbin "/etc/passwd"` and `#include "/etc/passwd"` rejection.
* `TPOW_BUILD_SANDBOX=required tools/run-host-test.sh` and `tools/build-solver.sh` passed with real `nvcc 12.8.93` under `bwrap` on all three tracks (`h100-sxm`, `h100-sxm-gpucpu`, `h200-sxm`; `8/8` `tpow-tiny.json` and `1/1` `tpow-v1.json` each).
* Full untouched official baselines (`official: true`, `2^22` units/trial, 2 warm-up + 5 measured trials) passed on `h100-sxm` (`850.714 TOPS`, `0.225%` spread, `1,714.8 MHz`, `652.9 W` median / `705.3 W` peak, `61.0 C` max, `1.002` max CPU cores, drand round `34414378`) and `h100-sxm-gpucpu` (`850.279 TOPS`, `0.085%` spread, `1,715.0 MHz`, `653.5 W` median / `700.7 W` measured peak, `61.0 C` max, `1.002` max CPU cores, drand round `34414417`), each with `512/512` conformance + `7,182/7,182` audited units and `0` failures, confirming single-device `/dev/nvidia4` binding, `foreign_contexts` checks, and `clocks_event_reasons` (`0x4`, `SW Power Cap`) telemetry.

That live pass also uncovered a mount-ordering bug in `src/harness/sandbox.rs`. When `.cuda` lived under `/tmp` (`TPOW_WORKER_LD_LIBRARY_PATH=/tmp/.../.cuda/lib`), worker init failed with `libcublasLt.so.12: cannot open shared object file` because `sandbox.rs` bound `TPOW_WORKER_LD_LIBRARY_PATH` and `TPOW_SANDBOX_RO` before `--tmpfs /tmp`, `--tmpfs /dev/shm` and `--tmpfs /run`, shadowing any read-only path inside those tmpfs mounts (`tools/build-solver.sh` and `tools/run-host-test.sh` already mounted `--tmpfs /tmp` first). The baseline runs staged `.cuda` under node-local `/var/tmp` to complete, and `sandbox.rs` was subsequently updated to mount `TPOW_WORKER_LD_LIBRARY_PATH` and `TPOW_SANDBOX_RO` after the `--tmpfs` mounts and before `TPOW_SANDBOX_HIDE`, keeping hide masks authoritative, with unit-test coverage of the generated `bwrap` argv order.

Open items remaining after Pass 2 and live H100 SXM verification:

* M1: publish a sustained-mode throughput figure (10 x 60 s back-to-back, no thermal gate) for leaderboard leaders and calibrate deployment thresholds from it.
* M3: require confirmed re-runs (median of 3 independent runs on the ranked host) for the published bound.
* M2: add commit-reveal of `H(nonce_t)` and drand BLS signature verification if organiser ungrindability is required.
* Operator and hardware actions: ephemeral JIT-registered GPU runners, Ubuntu 24.04 targeted AppArmor `/usr/bin/bwrap` profile keeping `kernel.apparmor_restrict_unprivileged_userns=1` (Pass 4, CRIT-2; supersedes Pass 2–3's global `=0` recommendation), ECC enabled, active multi-GPU H5 poaching PoC on an 8-GPU host (`RT-06`), CUDA + cgroup v2 `cudaMallocHost` OOM test (`RT-07`), H200 SXM hardware dry run and baseline, and full-host AMX calibration alongside an AMX-assisted `h100-sxm-gpucpu` solver (§9, `docs/RUNNER-HARDENING.md` §10).

## 12. Pass 3: runner host and network threat model (2026-12-09)

Passes 1 and 2 placed "the Yukon platform's internal submission pipeline" and the runner host outside the review boundary. Ranked runs execute on self-hosted GPU nodes operated by a hosting site, so Pass 3 brings that boundary into scope. The question changes from "can a submission inflate its score?" to **"what can a malicious submission do to the host and the hosting site's network, and how is that bounded?"**

### 12.1 Where untrusted code runs

| Step | Code | Runs as | Confinement |
|---|---|---|---|
| Checkout | git (trusted) | runner user | none needed (data only); untrusted tree deleted before any build |
| Surface verification and staging | executor workflow from `main` | runner user | trusted code; rejects any path outside `solvers/<track>/`, symlinks, special files, bad names, > 8 MiB |
| Build | `nvcc` on **untrusted sources** | runner user | bwrap (no network, RO allow-listed FS), timeout 300 s, output 256 MiB, **address space 32 GiB (H19)**, optional cgroup |
| Run | **untrusted solver binary** | uid 65534 in a user namespace | bwrap (no network, RO allow-listed root, single GPU device), seccomp (no new processes), **tmpfs scratch (H16)**, **rlimits and optional cgroup (H15)**, per-trial and **whole-run deadline (H17)** |
| Scoring | `tpow-bench` (trusted, never links solver code) | runner user | outputs written only by the trusted process |

The untrusted code has **no network access at any step**, and it never runs outside bubblewrap on ranked hosts.

### 12.2 Adversary goals against the infrastructure

* **T1 Pivot into the hosting network:** use the GPU host as a foothold to reach internal services, storage, schedulers or other tenants. Requires a sandbox escape first, then host network reach.
* **T2 Credential theft and persistence:** steal runner registration credentials, tokens or cluster keys; receive future jobs; tamper with other contestants' scores.
* **T3 Denial of service:** exhaust host RAM, disk, file descriptors or time; wedge the GPU.
* **T4 Workflow takeover:** run attacker-chosen steps on the runner outside the sandbox by changing workflow definitions.
* **T5 Data exposure:** read other files on the host or shared storage.

The only route to T1, T2 and T5 that does not depend on the workflow (T4) is a **kernel or NVIDIA driver vulnerability** exploited from inside the sandbox. Bubblewrap is not a VM and the repository cannot exclude this. The design goal is therefore that such an escape stays contained: the operator guardrails below make a compromised runner host worthless as a pivot.

### 12.3 Findings fixed in the repository

* **H18 (High): executor resolved from the submission ref.** Ranked callers used `uses: ./.github/workflows/benchmark-gpu.yml`, which GitHub resolves at the dispatched ref, i.e. the `submissions/*` branch. Every check in the executor, including the trusted-checkout and surface verification, was therefore only as strong as Yukon's guarantee that a submission commit never touches `.github/`. Anyone able to dispatch a workflow on an arbitrary ref (repository writers, the integration token) could run unsandboxed steps as the runner user. *Fix:* callers now use `<owner>/<repo>/.github/workflows/benchmark-gpu.yml@main`. The executor verifies `job.workflow_repository` / `job.workflow_sha`, checks out the harness at `job.workflow_sha` (failing rather than falling back if it is missing), and refuses to run unless that commit is an ancestor of the default branch. `tools/check-repo.py` rejects local executor paths, a foreign `owner/repo`, and self-hosted jobs in workflows triggered by anything but `workflow_call`. *Residual:* a forged caller can still invoke the `main` executor with arbitrary `runs_on`, and a workflow file written from scratch is not bound by any repository check. Only the **runner group's "selected workflows" restriction (O1)** stops arbitrary workflows from reaching GPU runners.
* **H15 (High): worker host memory unbounded.** tmpfs mounts were capped, but heap and pinned host memory were not. A solver allocating hundreds of GiB of pinned memory could trigger the kernel OOM killer on a shared node. *Fix:* `RLIMIT_CORE=0`, `RLIMIT_NOFILE=4096` and `RLIMIT_FSIZE=2 GiB` in `pre_exec`, plus optional cgroup v2 confinement (`src/harness/cgroup.rs`). With `TPOW_CGROUP_PARENT`, each worker joins a fresh child cgroup in `pre_exec`, before bwrap executes, with `memory.max`, `memory.swap.max=0`, `memory.oom.group=1` and `pids.max`. Teardown uses `cgroup.kill`, and the CPU budget takes the maximum of the `/proc` tree sum and `cpu.stat`. `TPOW_REQUIRE_CGROUP=1` (repository variable) fails closed if confinement or the memory/pids controllers are missing. Tests: `cgroup_confinement_runs_and_cleans_up`, `required_cgroup_fails_closed_without_parent`, `rlimits_apply_in_a_child`.
* **H16 (Medium): host-disk scratch.** The per-trial scratch (cwd, `HOME`, `TMPDIR`, CUDA JIT cache) was a writable bind of a host directory under `TPOW_SCRATCH_BASE` (default `$TMPDIR`, often disk-backed) with no size limit, so a solver could fill the runner's disk. *Fix:* scratch is now a 1 GiB private tmpfs at the same path, with only the staged solver bind-mounted read-only. Test: `worker_runs_with_host_resource_limits` (the adversarial worker checks `statfs(".")` is tmpfs, the solver is read-only and the rlimits are set; confirmed to fail on the previous host bind with `f_type 0xef53`).
* **H17 (Medium): unbounded host occupancy.** Init 300 s + trial 600 s + thermal 180 s across conformance and 7 trials allowed ~141 min, beyond the 120-min workflow cap. *Fix:* `run_deadline_s` (default 1800 s) clamps every init, trial and thermal wait to the time remaining; workflow `timeout-minutes: 45`. Test: `run_deadline_bounds_total_runtime`.
* **H19 (Medium): compiler memory.** `tools/build-solver.sh` capped time and output size but not memory. *Fix:* `ulimit -v` (`TPOW_BUILD_MAX_VMEM_KB`, default 32 GiB), `ulimit -c 0` and an optional build cgroup under `TPOW_CGROUP_PARENT` with `memory.max` and no swap. Tests: two new cases in `tools/test-build-sandbox.sh` (13/13 with real `nvcc` 12.8 and in mock mode).

### 12.4 Operator guardrails (cannot be enforced from the repository)

| ID | Guardrail | Why | Checked by |
|---|---|---|---|
| O1 | Runner group admits only `benchmark-gpu.yml@refs/heads/main` of this repository | closes T4 completely (H18 residual) | org settings |
| O2 | Ephemeral runners, reimaged host or VM per job | an escape cannot persist or steal reusable runner credentials (T2) | preflight (`TPOW_RUNNER_EPHEMERAL` or `.runner`) |
| O3 | Isolated network segment, default-deny egress, allow-list GitHub + drand, no route to site ranges, BMC, metadata, storage or schedulers | an escape cannot pivot (T1) | preflight `TPOW_EGRESS_DENY_TARGETS`, `TPOW_EGRESS_ALLOW_ONLY` |
| O4 | No shared filesystems, no cluster credentials (`munge.key`, keytabs, SSH keys) on runner hosts; not a shared Slurm node | an escape finds nothing to read or reuse (T2, T5) | preflight (network filesystems), audit |
| O5 | Dedicated unprivileged runner user (no root, sudo or privileged groups) | an escape starts unprivileged | preflight (root is a hard fail) |
| O6 | Patched and pinned kernel and NVIDIA driver; sysctls (`unprivileged_bpf_disabled`, `kptr_restrict`, `dmesg_restrict`, `ptrace_scope`); no MPS; MIG off | shrinks the realistic escape surface | preflight |
| O7 | Monitoring, kill switch and incident procedure | detection and response | drill |

`tools/runner-preflight.sh` runs in the ranked workflow before any untrusted code is built. Its hard checks (not root, bwrap namespaces work, no MPS, MIG off, idle GPU) always fail closed. Its posture checks (O2-O6) warn by default and fail closed once the repository variable `TPOW_PREFLIGHT_STRICT=1` is set. It never prints internal deny targets, because workflow logs are public. The strongest deployment is **one throwaway VM per job with GPU passthrough**, which turns a kernel or driver escape into a VM escape problem.

### 12.5 Verification

Run on a 4-vCPU Linux host (cgroup v2 unified hierarchy, bubblewrap 0.9.0, no GPU): `cargo test --release --locked` (40 library/unit + 24 end-to-end harness tests, including the four new Pass 3 tests), `cargo clippy --all-targets -- -D warnings`, `cargo fmt --check`, `tools/check-repo.py` (plus negative tests: a local `./` executor and a self-hosted job in `ci.yml` are both rejected, and a copy under another `GITHUB_REPOSITORY` fails until the caller owner/repo is rewritten), ShellCheck on all scripts, `tools/test-build-sandbox.sh` with real `nvcc 12.8.93` (13/13, including a full sandboxed `sm_90a` solver build under the new memory cap and build cgroup) and in mock mode. Not yet verified on GPU hardware: cgroup memory/pids enforcement together with CUDA (this host's cgroup v2 tree had no memory controller, so `memory.max` paths were exercised only for creation and cleanup), and the `job.workflow_*` contexts on a real self-hosted dispatch. Both are part of the Pass 4 pre-launch red-team matrix (`RT-01`..`RT-13` in `docs/RUNNER-HARDENING.md` §10).

## 13. Pass 4: pre-launch multi-surface audit & bare-metal host hardening (2026-12-09)

Pass 4 audited commit `794ae81` across four independent surfaces — CI/supply chain, build sandbox, runtime sandbox/seccomp/harness, and bare-metal multi-GPU host/network isolation — ahead of public launch. Every finding below was independently verified against source before remediation.

### 13.1 Cross-surface exploit chains identified and broken

1. **Zero-escape host file exfiltration & unauthorized GPU execution (`CRIT-1` + `HIGH-7`):** GitHub Runner Group G1 ("Selected workflows = `benchmark-gpu.yml@refs/heads/main`") matches the reusable workflow regardless of caller. Without a job-level `if:` on `github.event_name == 'workflow_dispatch'` and an exact track allowlist, a fork `pull_request` could call `benchmark-gpu.yml@main` directly, pass a multiline `inputs.track` (`h100-sxm\n/etc/passwd`), fail `Stage solver`, and still run `Upload run transcript` (`if: always()`), exfiltrating arbitrary non-hidden runner-readable host files via `${{ inputs.track }}` interpolation in `upload-artifact` `path:` without ever entering `bwrap` — or pass a valid track to run untrusted CUDA on self-hosted GPUs.
2. **Sandbox escape to hosting-network pivot (`HIGH-3` + `CRIT-2` + `HIGH-2` + `CRIT-3`/`HIGH-5`):** Empty repo variables clobbered host-set `TPOW_REQUIRE_CGROUP=1` and `TPOW_PREFLIGHT_STRICT=1` to `""`; global `apparmor_restrict_unprivileged_userns=0` paired with a 4-syscall `seccomp.rs` let a worker invoke `unshare(CLONE_NEWUSER|CLONE_NEWNET|CLONE_NEWNS)` (`CAP_SYS_ADMIN`+`CAP_NET_ADMIN`) plus `io_uring`/`AF_VSOCK`; and host `nftables` alone could be bypassed after LPE via unmonitored `/dev/infiniband/*` RDMA, BMC/IPMI, cluster scheduler auth sockets, or an unverified HTTP proxy `CONNECT`.
3. **Single escape to persistent cross-job RCE & score forgery (`HIGH-6` + `MED-9`):** Preserving writable `trusted/target/` and `third_party/cutlass/` across jobs on non-ephemeral hosts allowed a single escape to trojanize `tpow-bench` (skipped by Cargo when mtime is fresh) or inject `core.fsmonitor` into `third_party/cutlass/.git/config` (executed unsandboxed by `git status --porcelain`).
4. **No-escape host disk DoS & warmup-vs-measured gaming (`HIGH-1` + `MED-6` + `HIGH-4`):** `benchmark.sh`'s `flock` FD 9 leaked writable into every worker (2 GiB host `/tmp` write, `flock(9, LOCK_UN)`, and cross-trial `fstat(9)` counter revealing trial index `t` for selective untimed `tpow_init` cooling), while multi-TU builds could write ~120 GiB into host-disk `$WORK`.
5. **No-escape recon & Actions log tampering (`MED-1` + `MED-3`):** Full recursive `/sys` exposed host cgroups, RDMA fabric GUIDs, and NICs; bad `READY` echoed 256 raw bytes even under `TPOW_QUIET_WORKER=1`; and `[[deprecated]]`/`.print` emitted column-0 `::add-mask::` Actions commands.

### 13.2 Findings fixed in the repository

| ID | Severity | Area | Finding and Pass 4 fix |
|---|---|---|---|
| CRIT-1 | Critical | CI | Fork PR calling `benchmark-gpu.yml@main` reached self-hosted GPUs and exfiltrated host files via multiline `inputs.track` in `upload-artifact` `path:`. *Fix:* job-level `if:` gating `github.event_name == 'workflow_dispatch'` + exact allowed tracks + allowed refs; removed caller `runs_on` (derived internally from `inputs.track`); moved shared-host `concurrency:` inside `benchmark-gpu.yml`; staged artifacts into a fixed `_upload/` dir with zero `${{ inputs.* }}` interpolation. |
| CRIT-2 | Critical | sandbox/host | Global `apparmor_restrict_unprivileged_userns=0` + 4-syscall `seccomp.rs` allowed nested `unshare(CLONE_NEWUSER)` and kernel LPE syscalls (`io_uring`, `userfaultfd`, `bpf`, `mount`, `ptrace`, `keyctl`, `perf_event_open`, etc.). *Fix:* expanded `src/harness/seccomp.rs` denylist (with `BPF_JA` and `x86_64`/`aarch64` tests); replaced global `=0` guidance with Ubuntu 24.04 targeted `/etc/apparmor.d/bwrap` profile keeping `=1` + hardened sysctls (`io_uring_disabled=2`, `unprivileged_userfaultfd=0`, `perf_event_paranoid=2`, `protected_regular=2`). |
| CRIT-3 | Critical | infra/preflight | `tools/runner-preflight.sh` never checked bare-metal multi-GPU HPC pivot surfaces (`/dev/infiniband/*`, `/dev/ipmi*`/USB-BMC NICs, scheduler/auth sockets, compute apps on non-assigned GPUs). *Fix:* added all-GPU fail-closed checks plus RDMA/fabric, IPMI/USB-BMC, and scheduler-daemon checks to `runner-preflight.sh`; documented upstream VLAN/VRF + fabric/BMC isolation in `docs/RUNNER-HARDENING.md` §8. |
| HIGH-1 | High | harness/shell | `benchmark.sh:139` `exec 9>"$LOCK"` leaked writable host `/tmp` FD 9 into every sandboxed GPU worker. *Fix:* `9>&-` when launching `tpow-bench` in `benchmark.sh`, `close_range(3, u32::MAX, CLOSE_RANGE_CLOEXEC)` (with fallback loop) + `MFD_CLOEXEC` in `src/harness/worker.rs` `pre_exec`, and FD-leak regression tests in `tests/harness.rs` & `tools/test-build-sandbox.sh`. |
| HIGH-2 | High | sandbox/seccomp | Unfiltered `socket`/`socketpair` allowed `AF_VSOCK` (bypassing `--unshare-net` on VM runners) and `AF_NETLINK`/`AF_PACKET`/`AF_IB`/etc. *Fix:* `seccomp.rs` restricts `socket`/`socketpair` domain (`arg0`) to `AF_UNIX` (`1`) only, returning `EPERM` for all other families. |
| HIGH-3 | High | CI/cgroup/build | Empty repo vars clobbered host `TPOW_REQUIRE_CGROUP=1`/`TPOW_PREFLIGHT_STRICT=1` to `""`; both defaulted fail-open; `build-solver.sh` skipped cgroup when `TPOW_CGROUP_PARENT` was unset even with `TPOW_REQUIRE_CGROUP=1` and omitted `pids.max`/`memory.oom.group`; `cgroup.rs`/`worker.rs` reported `cgroup.enabled: true`/`cgroup_confined: true` without `memory`+`pids`; `apply_rlimits_in_child` omitted per-UID caps. *Fix:* default fail-closed `1` in `benchmark-gpu.yml` preserving host-set `1`; verify `cgroup.enabled` in `Report score`; promote G8/G9 to `[MUST]`; fix `build-solver.sh` fail-closed cgroup + `pids.max=512` + `memory.oom.group=1`; require `has_memory && has_pids` for `cgroup_confined`; add `RLIMIT_MSGQUEUE`/`RLIMIT_SIGPENDING`/`RLIMIT_NPROC`; check cgroup v2 in `runner-preflight.sh`. |
| HIGH-4 | High | build/host | Multi-TU builds wrote intermediates to host-disk `$WORK`, bypassing 1 GiB `--tmpfs /tmp` and per-file `ulimit -f` (~120 GiB host `/tmp` fill), and `chmod 0000` broke `cleanup`. *Fix:* route `HOME`/`TMPDIR`/`--chdir` into `--size 2G --tmpfs /tmp` + `--size 64M --tmpfs /dev/shm`, fail closed if `BWRAP_HAS_SIZE=0` under `required`, `ulimit -n 4096`, `chmod -R u+rwX` before `rm -rf`. |
| HIGH-5 | High | preflight | `runner-preflight.sh` `/dev/tcp` checks missed HTTP proxy `CONNECT` bypasses, IPv6/UDP, failed open on `nvidia-smi` errors (repeating H11), missed scoped `NOPASSWD:` rules, and omitted key risky groups/FS/creds/`-acp 1`. *Fix:* proxy-aware `curl` egress checks, IPv6 IMDS + UDP probes, fail-closed all-GPU `nvidia-smi` + `-acp 1`, `sudo -n -l`, expanded groups/FS/SSH/scheduler/kerberos checks. |
| HIGH-6 | High | CI/supply | Persistent warm `target/` & `third_party/cutlass` enabled `tpow-bench` tampering and `core.fsmonitor` RCE via `fetch-cutlass.sh` `git status`. *Fix:* pass `-c core.fsmonitor=false -c core.hooksPath=/dev/null` on all `git` calls, `--no-checkout` before `$COMMIT` verify, `--ignored` + SHA-256 tree & symlink checks, honor immutable root-owned `TPOW_CUTLASS_DIR` + `TPOW_OFFLINE_SETUP=1`. |
| HIGH-7 | High | CI/docs | G1 Enterprise requirement had an unsafe single-repo-org fallback for public PR-enabled repos; `.github/CODEOWNERS` was absent. *Fix:* removed unsafe fallback from `docs/RUNNER-HARDENING.md`, committed `.github/CODEOWNERS`, restricted `ci.yml` `push:` to `main`. |
| HIGH-8 | High | CI | `Verify submission surface` diffed only `HEAD^..HEAD` and skipped non-`submissions/*` refs. *Fix:* diff `origin/$DEFAULT_BRANCH...HEAD`, verify `HEAD^` ancestry, assert `job.workflow_ref`, set `GIT_LFS_SKIP_SMUDGE=1`. |
| HIGH-9 | High | CI/lint | `tools/check-repo.py` `_self_hosted` missed custom labels, Ruby YAML `"true"` key bypassed `pull_request_target` check, and `os.walk` missed submodules. *Fix:* fixed Ruby `"true"` key normalization, strict GitHub-hosted allowlist, `git ls-tree` submodule check, `upload-artifact` `${{ }}` path ban, explicit official leaderboard cap validation. |
| MED-1 | Medium | sandbox/worker | Full `/sys` leaked `/sys/fs/cgroup`, RDMA/NIC topology; `/proc/{modules,kallsyms,cmdline,keys,kcore}` unmasked; `--dev /dev` writable tmpfs uncapped; bad `READY` echoed 256 raw bytes in quiet mode. *Fix:* mask sensitive `/sys` & `/proc` paths, `--unshare-cgroup` when `user_namespace`, `--remount-ro /dev` after `--dev-bind` and `/dev/shm`, omit raw `got` bytes in `worker.rs` when `quiet_stderr` is set. |
| MED-2 | Medium | CI/build | `tools/run-host-test.sh` lacked Pass 3/4 memory/disk/PID/core/FD/seccomp/log caps. *Fix:* full Pass 3/4 parity + bounded `[host-test] ` output sanitizer + seccomp on Linux. |
| MED-3 | Medium | build/CI | Unbounded compiler output allowed column-0 `::add-mask::` Actions workflow command injection (`[[deprecated]]`, `.print`); `benchmark-gpu.yml:129` printed raw path before charset check. *Fix:* bounded `[build] ` line-prefixed log sanitizer neutralizing `::` commands; sanitize path logging. |
| MED-4 | Medium | build | `tools/build-solver.sh` lacked build-time seccomp against compiler parser exploits. *Fix:* classic-BPF build seccomp filter via `bwrap --seccomp` blocking kernel LPE/userns/io_uring/bpf/mount/ptrace/keyctl/non-`AF_UNIX` sockets while allowing compiler subprocesses. |
| MED-5 | Medium | harness | `ReadyWorker::kill()` wait/joins unbounded, `killpg` vs `--new-session`, no post-failure `wait_quiescent`. *Fix:* bounded teardown wait/joins, cgroup+pgid+tree kill, post-failure `wait_quiescent`. |
| MED-6 | Medium | harness | Stale `run_timeout` computed before `thermal_gate` could overrun `run_deadline_s`; untimed `tpow_init` cooling documented. *Fix:* refresh `ctx.remaining()` before `w.run()`. |
| MED-7 | Medium | sandbox | `TPOW_SANDBOX_HIDE` silently dropped merged-`/usr` symlink paths (`/lib/...`) and non-file/dir targets. *Fix:* canonicalize `TPOW_SANDBOX_HIDE` and `bound`; fail closed on non-file/non-dir. |
| MED-8 | Medium | setup/supply | `setup.sh` `cargo fetch --locked` broke under GitHub+drand firewall; unpinned `curl \| sh` rustup; `fetch-cuda-redist.sh` trusted static stamp. *Fix:* `TPOW_OFFLINE_SETUP=1` + `TPOW_CUTLASS_DIR` in `setup.sh`; verify extracted `nvcc`/`ptxas`/`cudafe++`/`cicc` SHA-256 on cache hit in `fetch-cuda-redist.sh`. |
| MED-9 | Medium | CI/harness | Stale `trusted/results` & orphaned `/tmp` solvers/cgroups across cancelled runs. *Fix:* clean `trusted/results` + `solvers`, stage `TMPDIR`/`TPOW_SCRATCH_BASE` under `trusted/build/`, clean on teardown. |
| MED-10 | Medium | harness/CI | `benchmark.sh` `--note` value-arg parsing bug; incomplete env scrubbing; `is-ancestor` rollback. *Fix:* pass `--note="$NOTE"`, safe value parsing in `benchmark.sh`, expand env scrubbing without clobbering host operator vars, assert `job.workflow_ref`. |
| LOW-1..8 | Low | various | Fixed macOS/musl `cgroup.rs` rlimit type (`LOW-1`); capped drand `curl --max-filesize 65536` & `load_beacon()` fields (`LOW-2`); safe `CUDA_ROOT`/minimal CUTLASS/closed FDs/macOS `ulimit -v` guard (`LOW-3`); separate `worker/main.cpp` compile without `-I "$SRC_ABS"` (`LOW-4`); periodic `Sampler` foreign-context check + 0-sample warning + fail-fast `TPOW_ALLOW_FORK=1` on official tracks (`LOW-5`); atomic `0o700` scratch & Linux `getrandom` (`LOW-6`); `runner.name` & scoped `nvidia-smi --id` in `runner.txt` (`LOW-7`); explicit `run_deadline_s`/`worker_memory_max_bytes`/`worker_pids_max` in official `leaderboards/*.json` (`LOW-8`). |

### 13.3 Operator launch blockers (`OP-1`..`OP-4`)

* **OP-1 (fixed in workflow):** `benchmark-gpu.yml` passes an ephemeral in-memory auth header to its trusted `git fetch` so `persist-credentials: false` works during private pre-launch staging.
* **OP-2:** Confirm GitHub Enterprise Cloud availability for G1 on the target organisation (never attach self-hosted GPU runners to a public PR-enabled repo without G1); enforce upstream VLAN/VRF firewall + SNI proxy + RDMA/BMC/scheduler purge *before* granting any temporary provisioning access, and remove provisioning SSH/`sudo` before launch (`docs/RUNNER-HARDENING.md` §8).
* **OP-3:** Select and test concrete per-job ephemerality on the launch multi-GPU H100 NVL host (VFIO throwaway VMs — simplified on PCIe H100 NVL compared to NVSwitch SXM baseboards — vs automated overlayfs/LVM snapshot root reset + `nvidia-smi -r` + `--jitconfig` + immutable root-owned `/opt/tpow`), running **one ranked job per node at a time**.
* **OP-4:** Rewrite `<owner>/<repo>` in workflow callers if deploying a copy, configure `nvidia-smi -pl 400` on the H100 NVL launch host (`h100-nvl` is the sole active launch track; `h100-sxm`, `h200-sxm`, and `h100-sxm-gpucpu` are inactive future candidate tracks), and execute the full pre-launch verification matrix **`RT-01`..`RT-13`** (`docs/RUNNER-HARDENING.md` §10) — including active multi-GPU H5 poaching (`RT-06`), live CUDA + cgroup v2 `cudaMallocHost` OOM (`RT-07`), live `job.workflow_*` dispatch (`RT-01`, `RT-02`), and **3 independent official `h100-nvl` baseline runs (`RT-13`)** directly on the target launch host to measure actual baseline TOPS, verifier wall time, thermal drift, and spread (never extrapolating 700 W SXM measurements onto 400 W PCIe H100 NVL) — before accepting external submissions.

Verified safe in Pass 4: link-time `.init_array`/constructor/libc-override attacks cannot bypass runtime confinement or scoring (seccomp, rlimits, cgroup join, namespaces, `--cap-drop ALL`, `PR_SET_NO_NEW_PRIVS`, and single `/dev/nvidia<minor>` are enforced strictly before `execve()`, and `tpow-bench` times and audits externally).
