# Using TPoW in a real system

**Status:** informative. This is a proposed deployment profile. It is not part of the frozen `SPEC.md`, and nothing in the ranked challenge depends on it. It describes how a facility operator could use TPoW-v1 to prove to an outside party that a GPU spent a time window on filler work, and which parts of that proof still rest on assumptions this repository does not cover.

## 1. The claim being proved

A relying party wants a statement of this form:

> Between beacon round `r_start` and log time `t_commit`, the GPU with attestation key `K` evaluated `n` TPoW units on a seed that did not exist before `r_start`.

From `n`, a public throughput bound `R_max` (units per second on that GPU model) and the window length `W = t_commit - time(r_start)`, the relying party derives the share of the chip's tensor-core capacity that the filler used:

```
rho = n / (R_max * W)          # occupied fraction, lower bound
covert <= 1 - rho              # tensor-core share left for anything else
```

`rho` is the only number the relying party cares about. Everything below exists to make `n`, `W` and `K` trustworthy without trusting the operator.

## 2. Why not Bitcoin-style difficulty

Bitcoin proves work by luck. A miner hashes nonces until one output falls below a target, and that single nonce shows that about `1 / p` hashes were tried *on average*. That suits a lottery among anonymous miners. It suits occupancy accounting poorly:

| | Bitcoin difficulty | TPoW integration (this profile) |
|---|---|---|
| What is proved | expected number of hashes (a lottery win) | an exact count `n` of evaluated units, checked by random sampling |
| Variance | geometric: one block has a coefficient of variation of `1` | none on `n`; soundness comes from the audit |
| Proof size | 80-byte header | Merkle root plus `k` openings (~`0.8 KiB` each) |
| Verification | one hash | `k` unit recomputations, ~`23` core-ms each on AVX-512 VNNI |
| Time | not measured per machine | beacon start, log deadline and `R_max` |
| Who did the work | irrelevant: anyone may mine | essential: outsourcing the work is the attack |

TPoW can run in difficulty mode: report every unit whose digest `D_u` falls below a target, like mining-pool shares. That variant is in §7. It is not the default because its variance turns directly into covert capacity. With `S` shares the estimate of `n` has a relative error of `1 / sqrt(S)`. A verifier who must not accuse honest operators has to accept results about 3 sigma below expectation, so even `10^4` shares per GPU per epoch leave ~`3%` of the chip unaccounted for. Counting units exactly leaves no such gap.

The unit structure makes exact counting possible. A unit (`SPEC.md` §5) is a deterministic `2.16 GOP` evaluation with a 16-byte digest. Any unit can be recomputed on its own on a CPU, and the dense INT8 work cannot be skipped (`docs/SECURITY-REVIEW.md` §3). The operator commits to every digest and the verifier spot-checks a few. This is the same audit the harness already runs (`docs/HARNESS.md` §5), with the local pipe replaced by a commitment.

## 3. Actors

| Actor | Role | Trusted for |
|---|---|---|
| **Facility operator** (prover) | Runs the GPUs and the filler runner, publishes claims and answers challenges | nothing |
| **Filler runner** | Software in an attested confidential VM that drives one GPU through `tpow_init`/`tpow_run` and builds the Merkle tree | integrity only if its measurement matches a published build (§6) |
| **GPU attestation root** | Vendor certificate chain for the GPU and CVM (H100/H200 confidential computing) | binding a claim to one physical chip |
| **Randomness beacon** | Public, unpredictable, BLS-verifiable randomness (drand quicknet, one round every 3 s) | that round `r` was unknown before its publish time |
| **Commitment log** | Append-only, timestamped log with independent witnesses (Certificate Transparency style, or a chain) | no backdating of entries |
| **Bound publisher** | Publishes `R_max` per GPU model and function version (this challenge, plus a sustained re-measurement) | the throughput bound, which stays an empirical assumption |
| **Relying party** (verifier) | Treaty body, regulator, auditor or customer that checks claims and computes `rho` | itself |

A relying party can serve as its own log (§5.3, interactive mode). Third parties can then no longer re-check the timing.

## 4. Parameters fixed in advance

Before deployment, the relying party and operator agree on a profile and publish it:

| Parameter | Example | Notes |
|---|---|---|
| Function | `tpow-v1` | fixed per GPU architecture (`docs/RESEARCH.md` §6.2) |
| Epoch length `E` | `60 s` (20 drand rounds) | bounds prover storage and the granularity of `rho` |
| Commit slack `delta` | `3 s` (1 round) | time allowed to finalise and log the root |
| Openings per epoch `k` | `32` | see §8 for the trade-off |
| Bound `R_max` | e.g. `1,020,802` units/s on H100 SXM | §8.1 |
| GPU registry | `gpu_id = SHA-256(attestation public key)` | one entry per enrolled chip |

## 5. End-to-end flow

```
 beacon        r_e ─────────────── 20 rounds ───────────── r_e+20 ── r_e+21 (= r_c)
                │                                              │         │
 operator       ├─ derive seed_e ─ GPU: units 0..n-1 ─ root ───┤         │
                │                    (streamed into Merkle)   │         │
 log            │                                   claim_e logged      │
                │                                   before r_c          │
 operator       │                                                       ├─ open k leaves
 verifier       │                                                       └─ recompute k units on CPU
```

### 5.1 Epoch start and seed

Epoch `e` starts when drand round `r_e` is published. Each GPU derives its own seed:

```
seed_e = SHA-256("tpow/i1E" || beacon_randomness(r_e) || le64(r_e) || gpu_id)
```

`"tpow/i1E"` is a profile tag, kept apart from the `tpow/v1*` tags in `SPEC.md` §3. Including `gpu_id` gives every chip different weights and inputs, so one GPU's output cannot back two claims. The beacon makes the seed unpredictable before `r_e`. The weights cannot be preprocessed (open problem 4 in `docs/RESEARCH.md` §8) and no unit can be computed ahead of time.

### 5.2 Compute and commit

The filler runner evaluates units `0, 1, 2, ...` under `seed_e` through the existing C ABI (`worker/tpow_solver.h`), calling `tpow_run(seed_e, first_unit, chunk, emit, ctx)` repeatedly until the epoch ends. The `emit` callback feeds each 16-byte `D_u` into an RFC 6962 Merkle tree:

```
leaf(u)    = SHA-256(0x00 || D_u)            # D_u already binds seed and u
node(L, R) = SHA-256(0x01 || L || R)
```

RFC 6962 handles any `n` that is not a power of two. Building the tree costs about 2 extra SHA-256 compressions per unit, against the `41.5` a unit already spends on hashing (`SPEC.md` §8), so it is negligible. When the epoch ends, the runner signs and logs:

```
claim_e = { profile, gpu_id, r_e, n, root, runner_measurement }
          signed by the CVM/GPU attestation key, attestation report nonce = SHA-256(claim_e)
```

The log entry must be included before beacon round `r_c = r_e + E/3 + delta/3` is published. Its timestamp `t_commit` closes the window.

Every call to `tpow_run` regenerates the 64 MiB of weights, which costs a little time per chunk. A deployment runner should generate the weights once per epoch. That is a runner change, not a change to the function.

### 5.3 Challenge

The challenge indices come from the first beacon round published after the commit deadline:

```
idx_i = le64(SHA-256("tpow/i1C" || beacon_randomness(r_c) || root || le32(i))[0..8)) mod n,   i = 0..k-1
```

(The modulo bias is negligible for `n << 2^64`. Duplicate indices are allowed. Skip them if you need `k` distinct units.)

The randomness must come from outside and arrive after the commitment. Plain Fiat-Shamir on the root is insecure here. A prover who fakes a fraction `f` of the leaves can change one fake leaf, recompute the root (one Merkle path) and draw a new challenge set. On average it needs `(1 - f)^-k` tries to find a set that misses every fake leaf. At `f = 1%` and `k = 1,024` that is about `29,500` cheap retries.

In interactive mode, the relying party sends the `k` indices as soon as it receives the claim. Its receipt time then serves as `t_commit`.

### 5.4 Response and verification

The operator publishes `D_{idx_i}` and its Merkle path for each `i`: about `25 x 32 B` of path at `n ~ 2^25`. The verifier then:

1. Checks the attestation chain, the runner measurement and the signature on `claim_e`.
2. Verifies the BLS signatures on beacon rounds `r_e` and `r_c` (not done by today's harness, `docs/SECURITY-REVIEW.md` M2).
3. Checks that the log entry was included before `r_c`.
4. Recomputes `seed_e` and `idx_i`, and for each index recomputes `D_u` on a CPU (the reference in `src/model.rs`, or `tpow-kat digests tpow-v1 <seed> <u> 1`) and checks it against the opened leaf and path.
5. If all checks pass, credits `n` units over `W = t_commit - time(r_e)`. Otherwise credits `0` for the epoch and flags the GPU.

Anyone holding the bundle (claim, attestation, two beacon rounds, log inclusion proof, `k` openings) can repeat steps 1-5 offline with no secrets. That is what makes the check trustless.

The operator keeps the leaves only until it has answered the challenge, a few seconds after the epoch ends. At `850.7 TOPS` an epoch holds ~`23.6 M` units, or `378 MB` of digests per GPU. The GPU moves on to epoch `e + 1` (seed from round `r_e + 20`) while the host answers for epoch `e`.

## 6. Binding the work to the chip

Every other step stays sound if the operator outsources the units. TPoW is a pure function: three RTX 4090s or L40S cards match one H100's dense INT8 rate, and a B200 runs it about `2.3x` faster (`docs/RESEARCH.md` §5.1). If the declared H100 trains while some other device computes its filler, every check in §5.4 still passes.

This profile therefore requires two binding mechanisms. Neither exists in this repository:

1. **Attested runner.** The claim is signed only by a measured filler runner inside a confidential VM, with the GPU in confidential-computing mode. The attestation report shows that this runner, on this chip, produced the root. The assumption: the attested runner sends work only to its bound GPU, and the TEE resists the operator.
2. **Independent physical telemetry.** Supply-current or power monitoring outside the operator's control checks that the chip drew filler-shaped power for the whole window (Kimpson, arXiv:2611.29982, reports `>= 99.9%` detection of covert training on H200 NVL). This guards against a TEE break and is a second signal for the relying party.

## 7. Variant: share mode (difficulty-style)

For low-bandwidth reporting, the operator can skip the Merkle tree and report shares instead. A share is any unit with `le64(D_u[0..8)) < T`, for a target `T = p * 2^64`.

```
report_e = { profile, gpu_id, r_e, [(u, D_u) for every share] }   # logged before r_c
n_hat    = |shares| / p                                           # estimate of units evaluated
```

The verifier samples shares at random and recomputes them. A fake share is a false claim about a specific unit, so the audit math in §8 applies unchanged. Share mode needs no challenge round and no storage of all digests. The cost is the variance described in §2: `|shares| = 10^4` gives about 1% standard error per epoch, and the acceptance threshold must widen by the same amount. Use it only where a few percent of slack is acceptable, or where `rho` is averaged over many epochs.

## 8. Choosing the numbers

### 8.1 The throughput bound and what honest operators get credited

`R_max` must be an upper bound on how fast anyone can evaluate units on the chip, so honest operators are credited `rho = R_honest / R_max < 1`. There are two choices:

* **Physical bound (assumes the least).** Use dense INT8 peak at maximum boost clock: `2,205 TOPS`, or `1,020,802` units/s on H100 SXM. The only assumption left is that no exact algorithm beats dense INT8 GEMM on the chip (`docs/SECURITY-REVIEW.md` §3).
* **Empirical bound.** Use the best confirmed *sustained* leaderboard score plus a margin. This is tighter, but it depends on the public frontier staying ahead of private kernels, and it needs the sustained hot-box measurement in `docs/SECURITY-REVIEW.md` M1 rather than the burst score.

Example with the pre-launch H100 SXM reference baseline (`850.714 TOPS`, `393,837` units/s) against the H100 SXM physical bound: a 60 s epoch yields ~`23.63 M` units, and `rho = 850.714 / 2,205 = 38.6%`. On H100 NVL (the active launch track at `400 W`, physical ceiling `~1,988 TOPS` at `1,785 MHz`), the pre-launch reference baseline (`646.732 TOPS`, `299,404` units/s; official ranked-host baseline measured before launch) gives `rho = 646.732 / 1,988 = 32.5%`. In either case the verifier can rule out covert use only up to `1 - rho` of the chip. That gap is why this challenge exists: every TOPS the public frontier gains goes straight into `rho` for honest operators.

### 8.2 Openings per epoch

An operator who fakes a fraction `f` of the units in each epoch survives one epoch with probability `(1 - f)^k`. Covert training needs capacity sustained for hours, so the escape probability compounds across epochs:

| `f` | `k` per epoch | Escape, 1 epoch | Escape, 1 hour (60 epochs) |
|---:|---:|---:|---:|
| `1%` | `1,024` | `3.4e-5` | negligible |
| `1%` | `32` | `0.72` | `4.2e-9` |
| `0.1%` | `32` | `0.97` | `0.15`; `9.5e-21` over a day |

Cheating that survives audits for long gains well under 1% of the chip, which is below the uncertainty in `R_max`. Short bursts of cheating are cheap to hide and buy little. A relying party that cares can raise `k` at random for some epochs without warning.

### 8.3 Verifier cost

Each opening costs ~`23` core-ms (`2.16 GOP` at ~`95 GOPS` per AVX-512 VNNI core, `docs/RESEARCH.md` §5.1). Cost depends on `k`, not on epoch length:

```
k = 32, E = 60 s  ->  0.73 core-s per GPU per minute  ->  ~121 cores for a 10,000-GPU fleet
```

## 9. How this maps to the challenge harness

The ranked harness runs this protocol on one box with a trusted local verifier. Deployment replaces each local shortcut with a public mechanism:

| Harness (`docs/HARNESS.md`) | Deployment |
|---|---|
| `seed_t` from OS nonce + drand (`"tpow/v1S"`) | `seed_e` from a BLS-verified drand round + `gpu_id` (`"tpow/i1E"`) |
| Wall clock in `tpow-bench` | beacon round (start) and log timestamp (end) |
| All `16n` digest bytes over a pipe | Merkle root logged, `k` leaves opened |
| Audit indices from `/dev/urandom` after the digests arrive | indices from a beacon round after the commit |
| 1,026 audits per trial | `k` audits per epoch, compounding across epochs |
| GPU identity via `nvidia-smi`, bubblewrap, seccomp | CVM + GPU attestation, physical telemetry |
| Score = TOPS | credit = `rho` against a published `R_max` |

## 10. Gaps this profile does not close

* **Chip binding** (§6) is an assumption about TEEs and telemetry, not something this repository delivers.
* **Memory occupancy.** A fused solver uses ~`100 MiB` of VRAM and little HBM bandwidth, so model weights can stay parked in the rest of HBM between filler epochs. A companion VRAM-filling proof is on the roadmap (`README.md`).
* **Burst vs sustained.** Ranked scores are ~`4.6 s` bursts from a cooled GPU. `R_max` and the honest acceptance thresholds need sustained hot measurements across real racks (`docs/SECURITY-REVIEW.md` M1).
* **Architecture changes.** `R_max` belongs to one GPU model and function version. On Blackwell Ultra, INT8 is much slower than FP8, so it needs `tpow-v2` (`docs/RESEARCH.md` §6.2).
* **Physical attacks.** Overclocking, raised power limits and chilled cooling raise real throughput above `R_max`. The physical bound in §8.1 uses maximum boost clock, but power-limit changes need inspection or attestation of board settings.
