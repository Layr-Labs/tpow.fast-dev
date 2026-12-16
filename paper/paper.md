# Tensor Proof-of-Work: exact compute exhaustion, cluster integration, and the PoE/PoUW spectrum for international AI pacing treaties

**Abdelhamid Bakhta** | Director of Research Partnerships, Lucid Computing | December 2026

## Abstract

International treaties that pause, cap, or license frontier AI training face an asymmetric verification problem: proving that a declared accelerator fleet did not run an unauthorized $10^{25}$-$10^{26}\text{ FLOP}$ training job. Chip registries bound hardware supply yet leave open how datacenters use installed accelerators, while custom governance silicon requires multi-year tape-outs. This paper specifies, analyzes, and situates `TPoW-v1`, a purely software-based, bit-exact Proof-of-Exhaustion (PoE) primitive built from seeded dense `int8` tensor-core matrix multiplications, single-bit-sensitive requantization, and CPU-auditable 16-row units ($2.160 \times 10^{9}$ ops/unit) that require zero specialized hardware or trusted enclaves to run or audit.

We prove overflow-free schedule invariance on compliant 32-bit integer hardware, probability-1 single-bit sensitivity of requantization, Hopper bilinear and three-modulus residue Strassen lower bounds alongside a hardware-independent accumulator-width bound ($P \ge 2^{20.6}$ codes), and hypergeometric and median-of-5 audit soundness ($3.26 \times 10^{-15}$ escape at $1\%$ faking across 7 trials). On live NVIDIA Hopper hardware, the unfused H100 SXM5 baseline reaches $850.7\text{ TOPS}$ under the $700\text{ W}$ software power cap, while epilogue-fused CUTLASS 3.9.2 kernels on the $400\text{ W}$ H100 NVL launch track cut HBM traffic by $76.9\%$ and reach $1{,}017.5\text{ TOPS}$ official ($1{,}050.8\text{ TOPS}$ dev). Scaled to 10,000 H100s with pipelined double-buffered epochs, RFC 6962 Merkle commitments, and post-commit threshold beacons, `TPoW-v1` uses $0.02\%$ of PCIe Gen5 bandwidth (even with optional Confidential Computing link encryption) and audits in real time at a $1.43 \times 10^{6}:1$ operation asymmetry.

Evaluating `TPoW-v1` across a six-regime PoE/PoUW spectrum engaging Ondřej Kubů's 2026 review [51], we find standalone regimes fail: continuous `TPoW-v1` costs $15.3\text{ MW}$ and $\$273.5\text{M/yr}$ per 10,000 H100s ($1.53\text{ GW}$ and $\$27.35\text{B/yr}$ per million), $5\%$ episodic checks leak $94.5\%$ of capacity, and pure Proof-of-Useful-Work (PoUW) leaves $\approx 51\%$ of realistic serving capacity open. Although Trusted Execution Environments (TEEs) can be layered optionally on top of `TPoW-v1` as an illustrative hardware root of trust, commercial TEEs are probably unviable in international treaties due to weak physical and microarchitectural security, vendor backdoor risks, and sovereign trust asymmetry. Inside a four-layer treaty stack pairing mutually inspected physical telemetry with cryptographic workload verification, purely software-based `TPoW-v1` fills four operational roles: a 2026-2030 pre-silicon bridge, a remote pause circuit-breaker, a PoUW slack-closure complement cutting cost by $91.2\%$ (to $\$24.0\text{M/yr}$), and a trustless capability dynamometer.

## 1. Introduction

Proposals to pause, cap, or license frontier AI training rest on a physical premise: frontier compute is concentrated, quantifiable, and gated by narrow semiconductor bottlenecks [40, 81, 83]. Legal thresholds already track training operations, from the $10^{25}\text{ FLOP}$ systemic-risk boundary in Article 51(2) of the EU AI Act [31] to the $10^{26}\text{ FLOP}$ threshold in U.S. Executive Order 14110 (issued in 2023 and revoked in January 2025, yet still a canonical benchmark) [32, 38]. Counting chips does not show what they computed last month. Inside a sovereign datacenter, 10,000 NVIDIA H100 SXM5 GPUs run $10^{25}\text{ BF16 FLOP}$ in $29.3$ days at $40\%$ Model FLOPs Utilization (MFU, the share of peak hardware math achieved in real training), or $14.6$ days in FP8. Verifying a pacing treaty requires proving a negative: that declared chips did not run an unauthorized frontier job [9, 15, 84, 96].

Hardware-Enabled Governance Mechanisms (HEMs) [2, 52] and Flexible Hardware-Enabled Guarantees (FlexHEGs) [1, 77, 78] enforce compliance in silicon through guarantee processors, interconnect locks, and offline licensing, but require multi-year tape-outs, international security audits, and fleet replacement. Purely software-based verification protocols can deploy on installed Hopper and Blackwell GPUs today without waiting for custom silicon or trusting proprietary Trusted Execution Environments (TEEs). In particular, Proof-of-Exhaustion (PoE) schemes built on top of `TPoW-v1` require no specialized hardware at all: they run and audit natively on commodity GPUs and CPUs. While commercial TEEs can optionally be layered on top as an illustrative hardware root of trust (for instance in commercial cloud auditing), they are probably not viable in international treaties because they fail under physical and microarchitectural attacks, carry opaque vendor backdoor risks, and introduce acute trust asymmetry between sovereign signatories.

Near-term software protocols split across a fundamental tension examined in Ondřej Kubů's October 2026 review of cryptographic compute accounting [51]. Matrix-multiplication Proof-of-Useful-Work (PoUW) [48, 73] adds low-rank pseudorandom noise to commercial inference or authorized training matrices so operators earn work tickets while serving customers. Synthetic PoE instead saturates declared chips with publicly seeded, useless tensor-core math so no spare cycles remain for covert training. Neither works alone in steady state. As Kubů [51] and Basu's empirical study of Pearl's `cuPOW` mainnet [13] show, current PoUW schemes face unproven hardness at practical sizes, heuristic filters, an NVIDIA-only reverse-engineered floating-point simulator [8], shape limits excluding narrow attention ($k < 1024$), Poisson lottery variance, and an open cryptographic link between work tickets and workload proofs [5]. Worse, commercial serving uses only $40\%$-$90\%$ of tensor cores during busy hours and drops sharply overnight, leaving a large utilization hole. Continuous synthetic PoE closes that hole, but destroys $100\%$ of economic utility and burns tens of megawatts per facility.

We evaluate `TPoW-v1`, an open-source, bit-exact integer tensor-core PoE primitive built and benchmarked for Hopper GPUs in the companion `gpu-pow-challenge` repository, around two questions. How tightly can purely software-based exhaustion resist cryptanalytic shortcuts and datacenter-scale operational evasion? And once cluster economics, physical telemetry, and covert-compute leakage are accounted for, where does `TPoW-v1` belong inside an international treaty?

#### Evidence provenance

We separate empirical facts from vendor ratings and models throughout. Tables mark six provenance classes with superscript tags: normative specification constants `[norm]`, live runs on our Lucid Computing H100 SXM5, H100 NVL, and Xeon Platinum 8480CL testbeds or executed repository verification scripts `[meas]`, vendor ratings `[ds]`, exact arithmetic or roofline calculations `[est]`, cluster-scale models `[mod]`, and unmeasured hardware targets `[pend]`. Running prose states provenance directly.

#### Contributions

After setting out the threat model and arms-control precedents (Section 2), this paper makes four contributions and closes with five open engineering problems (Section 8):

1. *Specification, soundness, and cryptanalysis of `TPoW-v1` (Section 3).* We formalize `TPoW-v1` as a 6-layer seeded `int8` network with exact `int32` accumulation, prove schedule invariance, probability-1 bit sensitivity, Hopper bilinear and three-modulus residue Strassen bounds, a hardware-independent accumulator-width bound, and median-of-5 audit soundness, explain why Blackwell Ultra (`B300`) needs `TPoW-v2`, and report live unfused H100 SXM5 and fused CUTLASS 3.9.2 H100 NVL measurements.
2. *Software-first cluster verification architecture (Section 4).* We scale `TPoW-v1` to 10,000 H100s using pipelined double-buffered epochs, threshold-signature beacons, RFC 6962 Super-Roots, power-correlated fault escrow, and out-of-band physical telemetry, clearly separating the purely software-based PoE core from optional (and treaty-unviable) TEE overlays.
3. *Covert-compute leakage bounds (Section 5).* We bound annual BF16/FP8 leakage across multi-epoch faults, host-CPU offload, and on-die slack, derive a short-epoch VRAM-wipe cutoff (including its limits under spatial SM-sharing), evaluate low-bandwidth training erosion, and prove episodic spot-checks fail via checkpointed temporal arbitrage.
4. *PoE/PoUW taxonomy and composable treaty stack (Sections 6 and 7).* Integrating modern TEE-free workload verification including Anthropic's FlashProve [80] into a six-regime cost-and-leakage frontier, we reject standalone PoE and PoUW and place `TPoW-v1` in four operational roles inside a four-layer treaty stack with an explicit power-off decision rule.

## 2. Treaty context, threat model, and arms-control analogs

### 2.1 The compute-accounting gap in AI pacing treaties

Compute governance rests on four physical traits of frontier hardware: megawatt-scale facility detectability, excludability of advanced lithography and High-Bandwidth Memory (HBM), quantifiable math rates, and narrow supply-chain concentration [81]. Those traits let monitors track wafer starts, Chip-on-Wafer-on-Substrate (CoWoS) packaging, and deliveries [84], yet installed clusters remain dual-use: a 10,000-H100 serving facility can pivot overnight to unauthorized frontier training.

Two legal benchmarks anchor our targets: $10^{25}\text{ FLOP}$ (EU AI Act [31]) and $10^{26}\text{ FLOP}$ (former U.S. EO 14110 [32]), beside projected $10^{27}\text{ FLOP}$ scales [47, 51]. NVIDIA rates the H100 SXM5 at $989\text{ TFLOP/s}$ dense BF16 and $1{,}979\text{ TFLOP/s}$ dense FP8 [68]. Real distributed training hits $\eta_{\text{train}} \in [0.35, 0.50]$; adopting Kubů's benchmark $\eta_{\text{train}} = 0.40$ [51] over a 365-day year ($3.1536 \times 10^{7}\text{ s}$) gives:

$$
\begin{aligned}
P_{\text{BF16}} \cdot \eta_{\text{train}} &= 989 \times 0.40 = 395.6\text{ TFLOP/s} \quad (1.248 \times 10^{22}\text{ FLOP/GPU-yr}), \tag{1} \\
P_{\text{FP8}} \cdot \eta_{\text{train}} &= 1{,}979 \times 0.40 = 791.6\text{ TFLOP/s} \quad (2.496 \times 10^{22}\text{ FLOP/GPU-yr}). \tag{2}
\end{aligned}
$$

A 100,000-H100 fleet delivers $1.25 \times 10^{27}\text{ BF16 FLOP/yr}$ ($2.50 \times 10^{27}\text{ FP8}$). Leaving $5\%$ unaccounted frees 5,000 H100-equivalents, or $6.24 \times 10^{25}\text{ BF16 FLOP/yr}$ ($1.25 \times 10^{26}\text{ FP8}$) [51]. Joshua Clymer derives a matching threshold from covert reinforcement-learning rollouts: generating RL rollouts on declared inference servers while updating weights on an undeclared $5\%$ cluster requires $>95\%$ accounting coverage (and $\ge 98\%$ for the largest provers) [20, 51]. Scope matters here: even $100\%$ PoUW+PoE stops *unaccounted training compute* on declared chips, whereas preventing rollout or teacher-logit harvesting from *authorized* serving requires workload auditing.

Treaty discussions often conflate two questions [5, 51, 76]. *Workload correctness* checks what model or recipe produced an output via zero-knowledge ML inference proofs [6, 80, 89], sampled ZK training proofs [74], or activation hashes [69, 90]. *Capacity accounting (exhaustion)* asks whether spare cycles could have run unverified work. As Attestable notes, "a proof of some computation is not a proof of all computation" [5]: proving every inference reply still leaves idle cycles, cached prefixes, and overnight troughs open without a capacity bound.

### 2.2 Formal adversary model and three hard impossibilities

A rational, state-resourced or frontier-lab adversary controls $N$ declared H100 SXM5 GPUs ($N = 10{,}000$ or $100{,}000$) and seeks $W_{\text{covert}} \ge 10^{25}\text{ FLOP}$ (or $10^{26}\text{ FLOP}$) over horizon $T$ with detection probability below $\alpha$ (e.g., $\alpha = 0.01$).

#### Adversary capabilities

The operator holds root control over host OSes, hypervisors, cluster schedulers (Slurm or Kubernetes), containers, and power and cooling management. It can write private Parallel Thread Execution (PTX) or Streaming Assembler (SASS) kernels, alter operand encodings, exploit binning margins, run concurrent host-CPU jobs on Intel Advanced Matrix Extensions (AMX, dedicated 2D matrix tiles in modern Xeon CPUs), fake hardware faults, outsource math challenges to proxy chips, or modify boards (raised Thermal Design Power [TDP] limits, shunt-resistor mods, sub-ambient cooling) unless deterred by external telemetry and inspection.

We assume the adversary cannot break SHA-256 [65] or BLS12-381 threshold signatures [54] and cannot spoof tamper-evident sensors outside its perimeter. Our primary treaty model assumes a *purely software-based PoE deployment with zero trusted enclaves*: all operator-side software is untrusted and physical compliance is anchored by out-of-band power, supply-current, and network telemetry plus managed-access inspection. Commercial TEEs (NVIDIA Hopper Confidential Computing [66], AMD SEV-SNP, and Intel TDX) can optionally be coupled on top as an illustrative hardware root of trust in non-treaty settings such as commercial clouds. However, as Section 4.1 details, commercial TEEs are unlikely to survive international treaty verification because memory-bus interposers [19, 23, 24], fault injection [63], and transient-execution attacks [95] break enclave guarantees under physical access, while closed firmware carries vendor backdoor risks and sovereign trust asymmetry.

#### Three hard impossibilities for pure cryptographic PoE or PoUW

1. *No intrinsic non-outsourceability.* A pure mathematical function cannot prove which physical die computed it. Unlike cryptocurrency non-outsourceable puzzles [60], a sovereign operator colludes with its own proxy chips: three RTX 4090 or L40S cards match one H100's dense INT8 rate, one B200 runs $2.3\times$ faster, and an SRAM-only INT8 systolic ASIC needs zero HBM3 (the stacked on-package memory feeding an H100 die) or NVLink (the high-speed inter-GPU fabric). Physical chip binding requires external electrical and network telemetry plus managed-access inspection (and, over the longer term, open-audited governance silicon), rather than relying on proprietary TEEs.
2. *No shadow-cluster detection.* Auditing declared chips cannot find smuggled or domestically fabricated clusters; that requires supply-chain tracking, overhead thermal and satellite National Technical Means (NTM), grid audits, and personnel reporting [9, 84, 96].
3. *No automatic VRAM scrubbing.* Fused `TPoW-v1` uses $100$-$300\text{ MiB}$ of HBM3 ($<0.4\%$ of $80\text{ GB}$), leaving $99.6\%$ free to park covert weights unless paired with a software memory-occupancy probe [17, 61, 76].

### 2.3 Calibrated lessons and disanalogies from arms-control verification

Five historical regimes show how treaties verify dual-use facilities without leaking trade secrets or trusting one brittle sensor:

- *IAEA Safeguards (`INFCIRC/153`) and Additional Protocol (`INFCIRC/540`).* Material balance accountancy [42] tracks declared fissile stocks so no significant quantity hides in measurement error (MUF, material unaccounted for), just as `TPoW-v1` bounds timing slack on declared GPUs. Iraq's pre-1991 clandestine program forced the 1997 Additional Protocol [43] to cover undeclared sites; supply-chain tracking and overhead NTM play that role for AI shadow clusters.
- *Chemical Weapons Convention (CWC) Managed Access.* CWC Verification Annex Part X and its Confidentiality Annex [70] inspect commercial plants via *managed access*, shrouding proprietary controls while proving compliance. Seeded `TPoW-v1` delivers cryptographic managed access with zero weight, dataset, or prompt exposure.
- *INF Treaty Continuous Portal Monitoring.* The 1987 INF Treaty [94] stationed perimeter monitors at missile plants (Votkinsk and Magna, Utah). Substation meters, clip-on Rogowski coils (passive induction loops reading rack power-cable waveforms without tapping the circuit) [46], and line-rate egress taps [17] enforce the same perimeter around datacenters.
- *New START UIDs and Non-Interference.* New START [93] paired delivery-vehicle Unique Identifiers (UIDs) and up to 18 short-notice inspections per year with bans on NTM interference. Enrolling each GPU under a persistent cryptographic device identity (Section 4.2) and protecting external sensors mirrors this model.
- *CTBT International Monitoring System and Triggered OSI.* The CTBT [92] separates continuous passive sensing ($>300$ stations) from On-Site Inspections (OSI) triggered by unresolved anomalies. Our three-tier dispute ladder (Section 4.2) escalates through automated surge audits before invoking physical inspection.

#### Where historical analogies break down

Three disanalogies bound these precedents. First, fissile material leaves isotopic traces, whereas compute cycles vanish into heat unless logged contemporaneously. Second, algorithmic gains continually raise the capability value of $10^{25}\text{ FLOP}$, unlike the fixed critical mass of $^{239}\text{Pu}$ [38, 81]. Third, commercial AI clusters carry latency-sensitive paying traffic, imposing far harsher deadweight-loss limits than mothballed missile silos.

## 3. The TPoW-v1 primitive: specification, soundness, and hardware economics

### 3.1 Normative mathematical specification

Conceptually, `TPoW-v1` is a deterministic, six-layer neural network whose weights, biases, and inputs are derived on the fly from a public 32-byte seed. A GPU evaluates batches of 16 rows ("units") through exact 8-bit integer matrix multiplications and compresses each unit's output into a 16-byte fingerprint. Because every unit depends only on its index and the seed, an auditor on an ordinary CPU can spot-check any unit out of millions without re-running the rest.

Formally, `TPoW-v1` is a zero-free-parameter normative function (`SPEC.md`) mapping a 32-byte `seed` and unit range $(u_0, n)$ to $n$ 16-byte unit digests, cross-checked across three independent implementations (Rust/AVX-512, Python/NumPy with exact `int64` overflow assertions, and CUDA host/device) against known-answer test vectors.

#### Parameters, encodings, and domain separation

An instance sets hidden width $d$, hidden layers $L$, input width $e$, head width $h$, and rows per unit $m$: ranked `tpow-v1` uses $(4096, 4, 64, 32, 16)$ ($L+2 = 6$ layers) and test profile `tpow-tiny` uses $(256, 2, 64, 32, 4)$. Admissible instances require $d,e,h,m > 0$, $64 \mid d$, $64 \mid e$ (aligning rows to 32-byte pseudorandom generator [PRG] blocks), $16 \mid h$, $\max(e, d) < 2^{17} = 131{,}072$ (preventing `int32` overflow), and $L + 2 \le 2^{24}$ (preventing layer IDs from colliding with the high ASCII byte of 32-bit stream IDs). Throughout, `TPoW-v1`/`TPoW-v2` name protocol versions, `int8`/`int32` name software types, INT8 names hardware tensor-core arithmetic, binary prefixes ($\text{KiB}, \text{MiB}, \text{GiB}, \text{TiB}$) mark exact buffer sizes, and decimal prefixes ($\text{KB}, \text{MB}, \text{GB}, \text{TB}, \text{Mbps}, \text{Gbps}$) mark vendor capacities and link rates.

Multi-byte integers are little-endian ($\operatorname{le32}, \operatorname{le64}$ encode; $\operatorname{le\_u32}, \operatorname{le\_u64}$ decode). $\operatorname{SHA-256}(M)$ follows FIPS 180-4 [65]; $\operatorname{int8}(v) \in [-128, 127]$ interprets byte $v$ in two's complement, $\operatorname{byte}(x) = x \bmod 256$, and $\operatorname{u32}(c) = c \bmod 2^{32}$. Six disjoint 8-byte ASCII tags separate all hash calls: `"tpow/v1P"` (PRG block), `"tpow/v1D"` (unit digest), `"tpow/v1S"` (harness trial seed), `"tpow/i1E"` (per-GPU epoch seed), `"tpow/i1C"` (challenge index), and `"tpow/i1R"` (ramp cohort, Section 4.3).

#### Counter-mode SHA-256 PRG and model generation

For 32-byte `seed`, 32-bit `stream`, and 64-bit unsigned counter $\text{ctr} \in [0, 2^{64})$, each 32-byte PRG block is:

$$
\operatorname{block}(\text{seed}, \text{stream}, \text{ctr})
  = \operatorname{SHA-256}\!\Big(\texttt{"tpow/v1P"} \parallel \text{seed} \parallel \operatorname{le32}(\text{stream}) \parallel \operatorname{le64}(\text{ctr})\Big). \tag{3}
$$

Its 52-byte preimage ($52 + 1 + 8 = 61 \le 64$ padded) runs *exactly one* SHA-256 compression per 32-byte block with $O(1)$ random access. Stream $S(\text{seed}, \text{stream})$ concatenates blocks $\text{ctr} = 0, 1, \dots$ under stream IDs $\texttt{0x57000000} \mid l$ ($W_l$), $\texttt{0x42000000} \mid l$ ($b_l$, $0 \le l \le L+1$), and $\texttt{0x58000000}$ ($x_0$). Layer $l$ has shape $(\text{out}_l, \text{in}_l)$ equal to $(d, e)$ ($l=0$), $(d, d)$ ($1 \le l \le L$), and $(h, d)$ ($l=L+1$):

$$
\begin{aligned}
W_l[j][k] &= \operatorname{int8}\!\big(S(\text{seed}, \texttt{0x57000000} \mid l)[j \cdot \text{in}_l + k]\big), \tag{4} \\
b_l[j] &= \operatorname{le\_u32}\!\big(S(\text{seed}, \texttt{0x42000000} \mid l)[4j \dots 4j+4)\big). \tag{5}
\end{aligned}
$$

Ranked weights take $67{,}502{,}080\text{ B} = 64.375\text{ MiB}$ ($2{,}109{,}440$ blocks) and biases take $82{,}048\text{ B} = 80.125\text{ KiB}$ ($2{,}564$ blocks), generating once per seed in $<1\text{ ms}$ on an H100 by roofline estimate.

#### Exact INT8 General Matrix Multiplication (GEMM) chain and requantization $q$

Row $g \ge 0$ reads $x_0[k] = \operatorname{int8}(S(\text{seed}, \texttt{0x58000000})[g e + k])$ ($e/32 = 2$ PRG blocks) and evaluates six layers to head output $y_g = x_6 \in [-128, 127]^{32}$:

$$
c_j = \sum_{k=0}^{\text{in}_l - 1} W_l[j][k] \cdot x_l[k] \in \mathbb{Z}, \qquad
  x_{l+1}[j] = q(c_j, b_l[j]), \qquad 0 \le j < \text{out}_l. \tag{6}
$$

With odd prime $K = \texttt{0x9E3779B1} = 2{,}654{,}435{,}761 = \lfloor 2^{32}/\varphi \rfloor - 8$, requantization $q: [-2^{31}, 2^{31}-1] \times \{0,\dots,2^{32}-1\} \to [-128, 127]$ computes:

$$
q(c, b) = \operatorname{int8}\!\Big(\big((\operatorname{u32}(c) + b) \cdot \texttt{0x9E3779B1} \bmod 2^{32}\big) \gg 24\Big), \tag{7}
$$

with spot checks $q(0,0) = 0$, $q(1,0) = q(0,1) = -98$ ($\texttt{0x9E}$), and $q(-1,0) = 97$ ($\texttt{0x61}$). Three integer ops (`add`, `mul`, byte shift) hide $q$ inside a GEMM epilogue.

#### Units, domain bound, and truncated digests

Unit $u$ groups $m = 16$ consecutive rows $g = u m + r$ ($B_u = m(e/32) = 32$ input PRG blocks) within the strict domain bound:

$$
0 \le u < U_{\max} = \lfloor 2^{64} / B_u \rfloor = 2^{59} = 576{,}460{,}752{,}303{,}423{,}488. \tag{8}
$$

Queries with $u_0 + n > U_{\max}$ under exact integer addition are rejected; otherwise $u \cdot B_u$ wraps modulo $2^{64}$, aliasing unit $u$ with $u - U_{\max}$ (a $2\times$ counter-wrap shortcut closed during security review; Section 3.4). With $\operatorname{enc}(y_g) = \operatorname{byte}(y_g[0]) \parallel \dots \parallel \operatorname{byte}(y_g[h-1])$ (32 bytes), the 16-byte unit digest hashes 560 bytes ($\lceil(560+9)/64\rceil = 9$ SHA-256 compressions):

$$
D_u = \operatorname{SHA-256}\!\Big(\texttt{"tpow/v1D"} \parallel \text{seed} \parallel \operatorname{le64}(u) \parallel \operatorname{enc}(y_{um}) \parallel \dots \parallel \operatorname{enc}(y_{um+m-1})\Big)[0..16). \tag{9}
$$

On reference seed $\texttt{00010203}\dots\texttt{1f}$, normative test vectors include $D_0 = \texttt{76940d52e4c2dee62232ba4f782491b6}$ and $D_{2^{40}} = \texttt{ed42cc1266050c5ae1f5157b816645d6}$, catching 32-bit counter truncation (Algorithm 1, Figure 1).

**Algorithm 1: Normative `TPoW-v1` unit evaluation (`SPEC.md`)**

```text
Input:  32-byte seed, unit index u with 0 <= u < U_max = 2^59,
        cached model (W_0..W_5, b_0..b_5) derived via Eq. (3)
Output: 16-byte unit digest D_u

 1: B <- "tpow/v1D" || seed || le64(u)                                 // 48-byte digest header
 2: for r = 0 to m - 1 do                                              // m = 16 independent rows
 3:   g <- u * m + r
 4:   x_0[0..63] <- int8(block(seed, 0x58000000, 2g) || block(seed, 0x58000000, 2g+1))
 5:   for l = 0 to 5 do                                                // l=0 embed; 1..4 hidden; 5 head
 6:     for j = 0 to out_l - 1 do
 7:       c_j <- sum_{k=0}^{in_l - 1} W_l[j][k] * x_l[k]               // exact int32; |c_j| <= 2^26 < 2^31
 8:       x_{l+1}[j] <- int8(((u32(c_j) + b_l[j]) * 0x9E3779B1 mod 2^32) >> 24)
 9:     end for
10:   end for
11:   B <- B || enc(x_6)                                               // append 32-byte head output y_g
12: end for
13: return SHA-256(B)[0..16)                                           // 560-byte message -> 9 SHA-256 comp.
```

```text
              Model weights W_0..W_5 (64.375 MiB, int8) & biases b_0..b_5 (80.125 KiB, u32)
              generated once per seed (< 1 ms on H100)
              +--------------------------+----------------------+
              |                          |                      |
              v                          v                      v
[32 B Seed] -> [SHA-256 CTR] --x_0--> [Embed l=0] -> [q] -> [4 Hidden l=1..4] -> [q] -> [Head l=5] --y_g--> [Unit Digest D_u]
  + stream       "tpow/v1P"   (64 B)   4096 x 64             4 x (4096x4096)             32 x 4096  (32 B)   16 B ("tpow/v1D")
  + 64b ctr      1 comp/32 B           0.39% ops             99.42% ops                  0.19% ops

  Exact int32 GEMM + Requantization q(c,b): |c_j| <= 4096 * 128^2 = 2^26 < 2^31 (overflow-free)
  q(c,b) = int8(((u32(c) + b) * 0x9E3779B1 mod 2^32) >> 24); every single bit of c, b flips q w.p. 1 (Proposition 3)
  1 Unit = m=16 independent rows | 2.160 GOP (int8) | 328,192 activations | 41.50 SHA-256 comp | u < 2^59

Hopper HBM traffic per 8,192-row (512-unit) batch (1,106.0 GOP; ideal compute 558.8 us at 1,979 TOPS):
  Unfused baseline (14 kernels)   : [########################################] 1,667.9 MiB (522 us H100)
  Epilogue-fused q (<= 8 kernels) : [#########                               ]   385.9 MiB (-76.9%; 121 us)
  Fully fused persistent (1 kern) : [#####                                   ]  ~192 MiB   (-88.5%; 60 us; up to 4,096 ops/B)
```
*Figure 1: Normative `TPoW-v1` dataflow (top) and Hopper HBM traffic per 8,192-row (512-unit) batch (bottom). Four $4096 \times 4096$ hidden layers provide $99.42\%$ of ops while hashing takes $0.2\%$ of GPU SHA-256 capacity. Epilogue fusion removes the $256\text{ MiB}$ `int32` HBM round-trip per layer ($-76.9\%$); persistent fusion cuts traffic by $88.5\%$.*

Floating-point sums drift depending on reduction order, forcing floating-point checkers to accept tolerances. Because `TPoW-v1` accumulates bounded 8-bit integers in 32-bit registers that never wrap, every compliant chip outputs identical bits regardless of tiling or vendor.

**Proposition 1 (Overflow-free schedule invariance).** For any admissible parameter set ($\max(e, d) < 2^{17}$), every inner product $c_j$ in Eq. (6) stays within signed 32-bit two's complement, and $D_u$ is bit-identical across all tile schedules, summation orders, and compliant exact 32-bit integer architectures.

*Proof.* Since $W_l[j][k], x_l[k] \in [-128, 127]$, each product has $|W_l[j][k] x_l[k]| \le 128^2 = 2^{14}$. Over $\text{in}_l \le 2^{17} - 1$ terms, $\sum_{k} |W_l[j][k] x_l[k]| \le (2^{17} - 1) 2^{14} = 2^{31} - 2^{14} < 2^{31}$. By the triangle inequality, every partial sum over any $S \subseteq \{0,\dots,\text{in}_l-1\}$ stays inside $(-2^{31}, 2^{31})$, preventing signed `int32` overflow regardless of reduction tree. For ranked `TPoW-v1` ($d = 4096 = 2^{12}$), $|c_j| \le 2^{26} = 67{,}108{,}864 \ll 2^{31}$; across 2,048 measured rows, hidden accumulators show $\text{std}(c) \approx 349{,}500$ and $\max|c| = 1{,}919{,}822 \approx 2^{20.9}$. Commutativity and associativity of exact addition over $\mathbb{Z}$ (agreeing with mod-$2^{32}$ wrap on $[-2^{31}, 2^{31}-1]$) make $c_j$, $q(c_j, b_l[j])$, and $D_u$ schedule-invariant. $\square$

### 3.2 Operation counts, roofline geometry, and live H100 measurements

At two integer ops per multiply-accumulate (MAC), work per row is $\text{ops\_row} = 2(de + L d^2 + h d) = 135{,}004{,}160$ ops and per 16-row unit is $\text{ops\_unit} = 2{,}160{,}066{,}560$ ops ($2.160067\text{ GOP}$; Table 1), split $99.4175\%$ hidden, $0.3883\%$ embed, and $0.1942\%$ head. One ranked trial runs $n = 2^{22} = 4{,}194{,}304$ units ($67{,}108{,}864$ rows, $9.060 \times 10^{15}$ ops, $4.578\text{ s}$ at $1{,}979\text{ TOPS}$ peak) and emits $64\text{ MiB}$ of raw digests ($13.98\text{ MiB/s}$ or $14.7\text{ MB/s}$ at peak). Hashing takes $32$ input, $9$ digest, and $2{,}112{,}004 / 2^{22} = 0.5035$ amortized model-gen compressions: $41.50$ SHA-256 compressions/unit ($3.80 \times 10^{7}$ comp./s at peak, $\approx 0.2\%$ of GPU SHA-256 capacity by estimate).

**Table 1: Normative `TPoW-v1` layer shapes, weights, and exact op budgets `[norm]` (top), paired with 6-layer batch ops and cold-weight hidden arithmetic intensity versus Hopper ridge points ($591\text{ ops/B}$ H100 SXM5; $412\text{ ops/B}$ H200 SXM) `[est]` (bottom).**

| Layer | Shape $(\text{out},\text{in})$ | Weights | Ops / Row | Op Share |
| --- | --- | --- | --- | --- |
| Embed ($l = 0$) | $(4096, 64)$ | $0.250\text{ MiB}$ | $524{,}288$ | $0.39\%$ |
| Hidden ($l = 1..4$, each) | $(4096, 4096)$ | $16.000\text{ MiB}$ | $33{,}554{,}432$ | $24.85\%$ |
| Head ($l = 5$) | $(32, 4096)$ | $0.125\text{ MiB}$ | $262{,}144$ | $0.19\%$ |
| **Total / row (unit $m{=}16$)** | 6 layers | $\mathbf{64.375\text{ MiB}}$ | $\mathbf{135.0\text{M}}$ ($\mathbf{2.160\text{G}}$) | $\mathbf{100.0\%}$ |

| Batch Size $M$ (Units) | 6-Layer Ops / Batch | Hidden Fused Ops/B (cold $W$) | Hidden Unfused Ops/B (cold $W$) |
| --- | --- | --- | --- |
| $M = 2{,}048$ rows ($128$ units) | $276.5\text{ GOP}$ | $2{,}048\text{ ops/B}$ | $683\text{ ops/B}$ |
| $M = 8{,}192$ rows ($512$ units) | $1{,}106.0\text{ GOP}$ | $3{,}277\text{ ops/B}$ | $780\text{ ops/B}$ |
| $M = 32{,}768$ rows ($2{,}048$ units) | $4{,}423.8\text{ GOP}$ | $3{,}855\text{ ops/B}$ | $809\text{ ops/B}$ |
| $M = 65{,}536$ rows ($4{,}096$ units) | $8{,}847.6\text{ GOP}$ | $3{,}972\text{ ops/B}$ | $814\text{ ops/B}$ |

#### Hopper `sm_90a` geometry and fusion headroom

H100 SXM5 ($80\text{ GB}$ HBM3, $3.35\text{ TB/s}$) and H200 SXM ($141\text{ GB}$ HBM3e, $4.8\text{ TB/s}$) share one compute die [58, 68]: $132$ Streaming Multiprocessors (SMs), $528$ tensor cores ($4$/SM; $1{,}024$ INT8 MACs = $2{,}048$ ops/cycle), $50\text{ MiB}$ L2, $228\text{ KiB}$ shared memory (SMEM)/SM, and a $700\text{ W}$ stock TDP. Peak dense INT8 is $1{,}978.86\text{ TOPS}$ at $1{,}830\text{ MHz}$ ($1{,}979\text{ TOPS}$ rated; $916{,}175$ units/s) and $2{,}141.06\text{ TOPS}$ at $1{,}980\text{ MHz}$ max boost ($991{,}202$ units/s). Adding the harness's $3\%$ headroom formula,

$$
\text{ceiling} = \text{peak} \times \max\!\left(1.0,\; \frac{\text{max\_sm\_clock}}{\text{ref\_clock}}\right) \times 1.03 + \text{ceiling\_extra\_tops}, \tag{10}
$$

sets the physical ceiling at $2{,}205.45\text{ TOPS}$ ($1{,}020{,}802$ units/s at the rounded $2{,}205\text{ TOPS}$ reference) on GPU-only tracks and $2{,}805.45\text{ TOPS}$ ($+600\text{ TOPS}$) on GPU+CPU.

With epilogue fusion (applying $q$ in registers before writing to HBM), a hidden layer over $M$ rows moves $2Md + d^2$ bytes. That yields arithmetic intensity $2Md^2/(2Md + d^2) \to 4{,}096\text{ ops/B}$ ($3{,}277\text{ ops/B}$ at $M = 8{,}192$), well above the ridge point where Hopper shifts from memory-bound to compute-bound ($591\text{ ops/B}$ on H100 SXM5, $428\text{ ops/B}$ on H100 NVL, and $412\text{ ops/B}$ on H200 SXM; Table 1).

By contrast, the shipped baseline (`tpow_solver.cu`) launches 14 serialized kernels per 8,192-row batch. Unfused `cublasLtMatmul` (`beta=0`) writes $128\text{ MiB}$ of `int32` $C$ and `requant_kernel` reads $128\text{ MiB}$ back ($256\text{ MiB}$ per layer), moving $1{,}667.875\text{ MiB}$ across six layers ($522.1\ \mu\text{s}$ HBM versus $558.8\ \mu\text{s}$ ideal compute) while $64.375\text{ MiB}$ of weights evict the $50\text{ MiB}$ L2 cache every batch. Fusing $q$ into Hopper's warpgroup matrix instructions (`wgmma.mma_async`, CUTLASS 3.x / CuTe) cuts traffic to $385.875\text{ MiB}$ ($-76.9\%$); persistent L2-resident fusion drops it to $\approx 192\text{ MiB}$ ($-88.5\%$, $60.1\ \mu\text{s}$; Figure 1). On low-toggle synthetic inputs, Luo et al. [58] reach $95.7\%$ of INT8 peak with `wgmma.mma_async` (`m64n256k32`) versus $\approx 65\%$ with legacy `mma.sync`.

#### Power-cap dynamics and live measured Hopper baselines

Maximal-entropy `int8` operands maximize CMOS bit-toggles and draw up to $\approx 100\text{ W}$ more than zeroed inputs. Live runs on our Lucid Computing Hopper testbeds confirm that power caps bind tightly across both $700\text{ W}$ SXM5 and $400\text{ W}$ PCIe NVL boards:

- *H100 SXM5 unfused baseline ($700\text{ W}$ TDP, driver `580.173.02`, CUDA `12.8.1`):* Official run on `NVIDIA H100 80GB HBM3` (`h100-sxm`) scored median $850.714\text{ TOPS}$ ($42.99\%$ of $1{,}979\text{ TOPS}$ peak; range $849.975$-$851.892$; $0.225\%$ spread; $393{,}836.8$ units/s; $10.650\text{ s}$/trial) at $652.9\text{ W}$ median ($705.3\text{ W}$ peak), depressing SM clock to $1{,}714.8\text{ MHz}$ under `SW Power Cap` (`0x4`) at $61.0^\circ\text{C}$ peak and $1.002$ max CPU cores, with all $7{,}182/7{,}182$ timed audits and $512/512$ conformance checks passing. The companion GPU-only `h100-sxm-gpucpu` run matched at $850.279\text{ TOPS}$ ($0.085\%$ spread, $1{,}715.0\text{ MHz}$, $653.5\text{ W}$), and a subsequent SXM re-measurement reached $854.769\text{ TOPS}$ ($1{,}721.9\text{ MHz}$) while revealing $1.1\%$ monotonic heatsink drift as die temperature at `RUN` climbed from $31^\circ\text{C}$ to $45^\circ\text{C}$.
- *H100 NVL unfused vs. live CUTLASS 3.9.2 epilogue fusion ($400\text{ W}$ PCIe TDP, driver `595.112.07`, CUDA `13.4`):* On the active launch track (`NVIDIA H100 NVL 94GB`, $1{,}670.5\text{ TOPS}$ rated peak at $1{,}545\text{ MHz}$, $60\text{ MiB}$ L2, $3.9\text{ TB/s}$ HBM3), the identical unfused baseline scored $650.147\text{ TOPS}$ ($38.92\%$ of peak, $378.4\text{ W}$ median, $1{,}193.7\text{ MHz}$, `SW Power Cap`; a separate pre-launch confidential-computing VM recorded $646.732\text{ TOPS}$). Replacing cuBLASLt with CUTLASS 3.9.2 `sm_90a` TMA+`wgmma` epilogue-fused kernels ($128\times 256\times 128$ Cooperative tiles, $8{,}192$-unit macro-batches, `AlongM` rasterization keeping the $20\text{ MiB}$ active working set inside the $60\text{ MiB}$ L2) raised official CI throughput by $+56.5\%$ to $1{,}017.483\text{ TOPS}$ ($60.91\%$ of peak, $362.9\text{ W}$ median, $1{,}264.4\text{ MHz}$, $0.027$ CPU cores; an unsigned-activation `IGMMA.S8.U8` follow-up reached $1{,}023.961\text{ TOPS}$ / $61.30\%$ officially). Exploiting modulo-$2^{32}$ ring distributivity, $(c + b)K = cK + bK$, to pre-multiply shifted biases once per seed collapsed the epilogue to a single `IMAD` instruction ($-4.0\text{ W}$), reaching $1{,}050.827\text{ TOPS}$ ($62.90\%$ of peak, $\approx 2.70\text{ TOPS/W}$) in a 1M-unit dev run.
- *Host AMX (dual 56-core Xeon Platinum 8480CL):* Measured $6.66\text{ TOPS}$ on 1 thread and $53.17\text{ TOPS}$ inside a 16-CPU Slurm cgroup ($3.32\text{ TOPS/thread}$), matching Sapphire Rapids' $2{,}048\text{ ops/cycle/core}$ AMX tiles ($4.0$-$4.5\text{ TOPS/core}$ at $2.1\text{ GHz}$). Both `h200-sxm` and AMX-assisted `h100-sxm-gpucpu` remain unmeasured `[pend]`.

These live measurements establish two physical constraints for fused Hopper kernels. First, hitting $\approx 2.70\text{ TOPS/W}$ under H100 NVL's $400\text{ W}$ cap empirically validates that removing HBM traffic frees wattage while doubling tensor-core switching power, so live fused H100 SXM5 throughput at $700\text{ W}$ may plateau near $1{,}250$-$1{,}450\text{ TOPS}$ rather than the $R_{\text{pub}} = 1{,}650\text{ TOPS}$ target used in our cluster baseline. Testing sensitivity at $R_{\text{pub}} = 1{,}250\text{ TOPS}$ cuts PCIe traffic ($8.83\text{ MiB/s}$) and per-epoch Merkle RAM ($1.55\text{ GiB/GPU}$) by $24.2\%$ while leaving verifier cores fixed at $121.3$ VNNI ($5.8$ AMX) because $k = 32$ is fixed, narrowing the operation asymmetry from $1.43 \times 10^{6}:1$ to $1.09 \times 10^{6}:1$. Stock-TDP relative slack stays unchanged, yet two margins widen: boost headroom against $1{,}980\text{ MHz}$ ($2{,}141.1\text{ TOPS}$, under the fleet-calibration factor in Table 5) grows from $25.4\%$ to $43.5\%$, and unblocked host AMX ($56\text{ TOPS/GPU}$) rises from $3.39\%$ ($339$ GPUs per $10{,}000$) to $4.48\%$ ($448$ GPUs per $10{,}000$).

Second, power-capped throughput equals $\text{TDP}$ divided by energy per op. Because all $67\text{M}$ rows are independent, an operator can attempt to sort rows inside a macro-batch by Hamming similarity to cut bit-toggles while emitting bit-identical digests; concentration of measure over uniform 4,096-byte vectors limits naive row-sorting to roughly $1\%$-$2\%$ Hamming reduction, whereas SASS-level instruction savings (such as the $-4.0\text{ W}$ single-`IMAD` epilogue measured above) deliver immediate wattage gains. That stock-TDP kernel advantage $\gamma_{\text{kern}}$ makes public optimization leaderboards essential before treaties freeze compliance floors (Section 7.3).

### 3.3 Asymmetric verification and formal soundness

A commodity x86-64 verifier checks sampled units using AVX-512 Vector Neural Network Instructions (VNNI, integer dot-product instructions on server CPUs; `vpdpbusd` shifts signed activations by $\oplus \texttt{0x80}$ and subtracts precomputed $128 \sum_k W_l[j][k]$). Our Rust verifier (`tpow-cpu-solver`) measured $\approx 95\text{ GOPS/core}$ ($0.38\text{ TOPS}$ on 4 vCPUs, or $22.74\text{ core-ms/unit}$). This defines three distinct verification ratios:

- *Single-core speed ratio:* $1{,}979 / 0.095 = 20{,}832: 1$ (H100 peak versus one VNNI core).
- *Harness operation ratio:* $4{,}088: 1$ ($1{,}026$ checked units, comprising $1{,}024$ random interior indices plus endpoints $0$ and $n-1$, out of $2^{22}$; takes $\approx 6\text{ s}$ on 4 vCPUs, or $0.02446\%$ of ops).
- *Deployment operation ratio:* $1.43 \times 10^{6}: 1$ ($k = 32$ units per $60\text{ s}$ epoch at $1{,}650\text{ TOPS}$, $n = 45{,}831{,}921$ units, taking $0.728\text{ core-s/GPU/min}$ so one VNNI core audits $82.4$ H100s; Table 4).

Spot-checking a tiny slice catches cheaters only when the prover commits to every digest before seeing the audit indices. Proposition 2 bounds escape even when an attacker gambles selectively to game median-of-5 scoring, and shows how rare per-activation errors amplify into high unit failure rates.

**Proposition 2 (Audit soundness under hypergeometric, median-of-5, and multi-epoch sampling).** Let $N_{\text{int}} = n - 2$ ($4{,}194{,}302$ for $n = 2^{22}$), and suppose a rational adversary fakes $F = \operatorname{round}(f n)$ interior units ($0 < f < 1$) while computing endpoints $0, n-1$ honestly.

1. Drawing $k = 1{,}024$ distinct interior indices uniformly without replacement after receiving all $16n$ digest bytes gives single-trial escape $a(F) = \binom{N_{\text{int}} - F}{k} / \binom{N_{\text{int}}}{k}$, and always-cheat escape across $T = 7$ trials ($2$ warm-up, $5$ measured) of $P_{\text{always}}(F) = a(F)^7$.
2. Against median-of-5 scoring with fresh stateless workers (assuming cheated trials strictly beat honest trials), cheating independently per trial with probability $\theta \in (0, 1]$ inflates the median and passes all 7 audits with probability:

$$
P_{\text{med}}(f, \theta) = \big((1 - \theta) + \theta\,a(F)\big)^2 \sum_{j=3}^{5} \binom{5}{j} \big(\theta\,a(F)\big)^j (1 - \theta)^{5 - j}. \tag{11}
$$

3. At independent per-activation post-$q$ (or single-bit accumulator) fault rate $p_{\text{act}}$, each unit evaluates $A_u = 16(5 \times 4096 + 32) = 328{,}192$ activations and every single-bit error flips $q$ with probability 1 (Proposition 3), giving unit failure rate $f_{\text{unit}} = 1 - (1 - p_{\text{act}})^{328{,}192}$ (modulo negligible downstream cancellation).
4. Across $M_{\text{ep}}$ deployment epochs with $k$ independent (with-replacement) post-commit beacon openings per epoch, faking fraction $f$ escapes with probability $(1 - f)^{k M_{\text{ep}}}$. Plain Fiat-Shamir on the Merkle root instead breaks in expected $(1 - f)^{-k}$ Merkle-path retries.

*Proof.* Part (1) follows from sampling without replacement over $N_{\text{int}}$ across $T$ independent post-`READY` seeds. For Part (2), stateless fresh workers make trial cheating decisions $C_t \sim \operatorname{Bernoulli}(\theta)$ independent: surviving both warm-up trials takes $((1-\theta)+\theta a(F))^2$, and raising the measured median (when cheated trials beat honest ones) without failing an audit requires $j \ge 3$ of 5 measured trials to cheat and survive, giving Eq. (11). Part (3) follows because matching $D_u$ requires all $A_u$ activations to agree, modulo downstream layer cancellation ($\approx 2^{-256}$ across 32 head bytes) and SHA-256 collision ($2^{-128}$) probabilities (multi-bit accumulator errors collide under $q$ with probability $\approx 1/256$, or higher at continued-fraction periods below). Part (4) follows by epoch independence; under plain Fiat-Shamir, tweaking one fake leaf updates $\lceil \log_2 n \rceil$ hashes to resample $k$ indices, succeeding in expected $(1 - f)^{-k}$ tries (for harness parameters $f = 1\%, k = 1{,}024, n = 2^{22}$, roughly $29{,}500$ retries or $\sim 6.5 \times 10^5$ SHA-256 calls in milliseconds on one CPU; at deployment $k = 32$, Fiat-Shamir collapses in $1.38$ tries at $f = 1\%$ and only $2^{32}$ hashes even at $f = 50\%$). $\square$

Randomized median-of-5 cheating boosts escape by $10.5\times$ at $f = 0.10\%$ versus always-cheating (Table 2), yet any fake fraction with meaningful escape yields $\le 0.1\%$ speedup, buried under $\approx 1\%$ run-to-run variance. Even a worst-case thermal side-channel oracle (using trial 0's cold boost slope to cheat on exactly 3 of 5 measured trials) raises escape only to $a(F)^3 = 3.89 \times 10^{-14}$ ($f = 1.0\%$) and $2.13 \times 10^{-3}$ ($f = 0.20\%$, $>99.7\%$ detection), while $f \le 0.10\%$ falls within measurement noise. Activation amplification forces buggy kernels below $p_{\text{act}} < 1.5 \times 10^{-9}$ to stay under $0.05\%$ unit failure. Because verifiers recompute exact $D_u$ rather than checking pairwise collisions, 128-bit truncation defeats 64-bit birthday attacks, leaving $2^{128}$ single-unit, $2^{106.0}$ single-trial ($2^{22}$ units), and $2^{103.2}$ full-run (7 trials) multi-target forgery security.

**Table 2: Exact `TPoW-v1` audit soundness on the ranked benchmark (7 trials, $k=1{,}024$ interior audits/trial; left: hypergeometric without replacement) and per-activation error amplification across $A_u = 328{,}192$ activations/unit (right: binomial per-trial escape $a = (1 - f_{\text{unit}})^{1024}$) `[est]`.**

| Fake $f$ | Always-cheat | Opt. $\theta^*$ | Opt. $P_{\text{med}}$ | $p_{\text{act}}$ | Unit fail $f_{\text{unit}}$ | Always-cheat | Opt. $P_{\text{med}}$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $1.00\%$ | $5.12 \times 10^{-32}$ | $0.429$ | $3.26 \times 10^{-15}$ | $10^{-6}$ | $27.98\%$ | $<10^{-300}$ | $<10^{-300}$ |
| $0.50\%$ | $2.48 \times 10^{-16}$ | $0.430$ | $1.74 \times 10^{-8}$ | $10^{-7}$ | $3.23\%$ | $6.81 \times 10^{-103}$ | $1.37 \times 10^{-45}$ |
| $0.20\%$ | $5.84 \times 10^{-7}$ | $0.465$ | $2.29 \times 10^{-4}$ | $10^{-8}$ | $0.33\%$ | $6.07 \times 10^{-11}$ | $3.75 \times 10^{-6}$ |
| $0.10\%$ | $7.68 \times 10^{-4}$ | $0.543$ | $8.09 \times 10^{-3}$ | $1.5 \times 10^{-9}$ | $0.049\%$ | $2.93 \times 10^{-2}$ | $6.90 \times 10^{-2}$ |
| $0.05\%$ | $2.77 \times 10^{-2}$ | $0.644$ | $6.65 \times 10^{-2}$ | $1.0 \times 10^{-9}$ | $0.033\%$ | $9.51 \times 10^{-2}$ | $1.52 \times 10^{-1}$ |
| $0.02\%$ | $2.38 \times 10^{-1}$ | $0.765$ | $2.98 \times 10^{-1}$ | $1.0 \times 10^{-10}$ | $0.0033\%$ | $7.90 \times 10^{-1}$ | $8.02 \times 10^{-1}$ |

### 3.4 Cryptanalysis, hardware emulation bounds, and harness security

Any exact shortcut converts directly into covert slack. We test `TPoW-v1` against accumulator approximation, bilinear and residue-arithmetic Strassen, precision emulation, cross-architecture shifts, and harness exploits.

A prover might try dropping low bits or approximating the 32-bit dot product to save power. Proposition 3 rules this out: flipping even one bit anywhere in $c$ or $b$ alters $q(c, b)$ with probability 1.

**Proposition 3 (Deterministic single-bit sensitivity of $q$).** For $K = \texttt{0x9E3779B1}$ and every bit $k \in \{0,\dots,31\}$, flipping bit $k$ of $\operatorname{u32}(c)$ or $b$ changes $q(c, b)$ with probability $1$ over all $2^{64}$ pairs $(c, b) \in [-2^{31}, 2^{31}-1] \times \{0,\dots,2^{32}-1\}$.

*Proof.* Flipping bit $k$ shifts $v = (\operatorname{u32}(c) + b) \bmod 2^{32}$ by $\pm 2^k \pmod{2^{32}}$, shifting $K v \bmod 2^{32}$ by $\pm \Delta_k$ where $\Delta_k = (K \cdot 2^k) \bmod 2^{32}$. Decomposing $K v \bmod 2^{32} = 2^{24} h_v + \ell_v$ and $\Delta_k = 2^{24} h_k + \ell_k$ ($\ell_v, \ell_k \in [0, 2^{24})$), adding or subtracting $\Delta_k$ changes $h_v \bmod 256$ by $h_k + \text{carry}$ (or $-(h_k + \text{borrow})$) with $\text{carry}, \text{borrow} \in \{0, 1\}$. The top byte changes unconditionally whenever $h_k \notin \{\texttt{0x00}, \texttt{0xFF}\}$ (necessary if $\ell_k > 0$). Direct checks over $k \in \{0,\dots,31\}$ verify $h_k \in [\texttt{0x10}, \texttt{0xF3}]$. $\square$

Empirical checks across 2,048 rows confirm this bound: narrow power-of-two accumulators ($c \bmod 2^k$, $k < 32$) fail deterministically, and Gaussian noise ($\sigma \in \{0.5, 1, 4, 64, 4096\}$) drops $q$ agreement to $P[\text{err}=0] + 1/256$. Output activations also pass statistical uniformity ($\chi^2(255) \in [226.8, 266.9]$ versus $99.9\%$ critical value $330.5$), bit balance ($\pm 0.0003$ of $0.5000$), zero fraction ($0.384\%$-$0.393\%$ versus $0.391\%$), and correlation ($|\text{corr}(x', c)| \le 0.0018$).

Still, $q$ is not a random oracle of $c$: continued-fraction convergents of $K/2^{32}$ yield additive periods $P$ with tiny $KP \bmod 2^{32}$, including $P = 50{,}549$ ($KP \equiv -11{,}547$; $100\%$ unit fail under $c \bmod P$), $P = 364{,}789$ ($100\%$ unit fail), and $P = 2{,}604{,}072$ ($21.3$ bits, $KP \equiv -88$, $p_{\text{err}} = 1.02 \times 10^{-9}$, $0.03\%$ unit fail). A hardware-independent arithmetic bound closes this lattice cleanly. Because $K$ is odd, any nonzero accumulator error $D \neq 0$ makes $K D \bmod 2^{32} \neq 0$ and flips $q$ on a fraction $\min(1, |K D \bmod 2^{32}| / 2^{24}) \ge 2^{-24} = 5.96 \times 10^{-8}$ of biases $b$. Staying below the audit tolerance $p_{\text{act}} \le 1.5 \times 10^{-9}$ therefore permits at most $1.5 \times 10^{-9} / 2^{-24} = 2.52\%$ of activations to wrap. For hidden accumulators $c \sim \mathcal{N}(0, \sigma^2)$ with $\sigma \approx 349{,}500$, *any* encoding of $c$ (modular or non-modular) requires at least $P \ge 4.48\sigma = 1.57\text{M} \approx 2^{20.6}$ distinct codes ($P \ge 2.0\text{M} \approx 2^{20.9}$ to pass half of ranked runs), matching $c$'s $20.5$-bit entropy; a wrapping two's-complement accumulator likewise needs $23$ bits (since $22$ bits wrap $2.0 \times 10^{-9}$ of activations and every $2^{22}$ wrap flips $q$). Thus the continued-fraction lattice discards zero information.

Fast matrix-multiplication schemes like Strassen's cut sub-multiplications from 8 to 7 by adding and subtracting blocks first. On native 8-bit tensor cores, however, adding two full-range `int8` numbers yields a 9-bit sum that overflows 8-bit hardware inputs a quarter of the time, forcing carry-correction passes that cost more GPU work than direct multiplication. Proposition 4 bounds both *shifted-base Karatsuba* (splitting 9-bit sums into two signed 8-bit digits with reduced base $B = 254$ or $252$ so cross-terms stay in `int8`) and *2:4 structured sparsity* (a Hopper mode doubling math rate when at least two of every four entries are zero).

**Proposition 4 (Bilinear overflow lower bounds for Strassen and Winograd-Strassen on Hopper `sm_90a`).** Under uniform independent full-alphabet `int8` operands evaluated via exact signed 8-bit part-splitting on native INT8 tensor cores, one level of Strassen's 1969 algorithm [87] needs $20$ dense sub-GEMMs under base-256 ($2.50\times$) and $17$ under shifted-base Karatsuba ($B = 254$, $2.125\times$), versus $8$ direct sub-GEMMs ($13.5/8 = 1.6875\times$ under an optimistic model charging $0.5\times$ per 2:4-sparse correction). Winograd's 1971 variant [97] needs $18$ dense sub-GEMMs under base-256 ($2.25\times$) and $15$ under shifted-base Karatsuba ($B = 252$, $1.875\times$; $12.5/8 = 1.5625\times$ optimistic sparse). Multi-level shifted-base Karatsuba Strassen stays $\ge 1.35\times$ through depth $k = 6$ before dropping below Hopper's memory ridge, and any $2 \times 2$ rank-7 scheme over $\mathbb{Z}$ under signed 8-bit part-splitting on INT8 tensor cores costs strictly $>1\times$ dense work.

*Proof.* Any $2 \times 2$ rank-7 scheme over $\mathbb{Z}$ sums blocks on at least one side (leaving either unsummed fixes rank at 8). For independent uniform $a, b \in [-128, 127]$, sums $a+b \in [-256, 254]$ and differences $a-b \in [-255, 255]$ span 9 bits; enumerating all $65{,}536$ pairs confirms any contiguous 256-value window covers exact fraction $3/4$, leaving overflow density $\Pr[\text{hi} \neq 0] = 1/4$ in $v = \text{lo} + 256\,\text{hi}$ ($\text{lo} \in [-128, 127]$, $\text{hi} \in \{-1, 0, 1\}$).

*Strassen 1969.* Four products ($M_2..M_5$) sum one side ($2$ GEMMs each) and three ($M_1, M_6, M_7$) sum both sides: base-256 takes $4(2) + 3(4) = 20$ ($2.50\times$). Shifted-base Karatsuba ($B = 254$, $a_0 \in [-127, 126]$, $a_1 \in \{-1, 0, 1\}$, range $[-381, 380] \supset [-256, 255]$, $a_0 + a_1 \in [-128, 127]$) evaluates each two-sided product $(A_0 + 254 A_1)(B_0 + 254 B_1)$ in $3$ dense GEMMs ($A_0 B_0$, $A_1 B_1$, $(A_0+A_1)(B_0+B_1)$ recombined in `int64`), totaling $4(2) + 3(3) = 17$ ($2.125\times$). Under optimistic 2:4 sparsity (ignoring the exact $13/256 = 5.08\%$ 2:4 violation rate at $1/4$ density), both charge $2.5$ per two-sided and $1.5$ per one-sided product: $(4 \times 1.5 + 3 \times 2.5)/8 = 13.5/8 = 1.6875\times$.

*Winograd-Strassen 1971.* Two products ($A_{11} B_{11}$ and $A_{12} B_{21}$) are unsummed ($1$ GEMM each), two ($S_4 B_{22}$ and $A_{22} T_4$) sum one side with $|S_4|, |T_4| \le 510$ ($2$ each), and three ($S_1 T_1, S_2 T_2, S_3 T_3$) sum both [97]. Base-256 takes $2(1) + 2(2) + 3(4) = 18$ ($2.25\times$). Shifted-base Karatsuba uses $B = 252$, $a_0 \in [-126, 125]$, and $a_1 \in \{-2,\dots,2\}$, covering $[-630, 629] \supset [-510, 510]$ with $a_0 + a_1 \in [-128, 127]$ for $2(1) + 2(2) + 3(3) = 15$ ($1.875\times$). Under the optimistic sparse bound, both charge $(2 + 2 \times 1.5 + 3 \times 2.5)/8 = 12.5/8 = 1.5625\times$.

*Multi-level recursion and general rank-7.* Extending 2-digit Karatsuba to $k$-level Strassen on $4096 \times 4096$ gives $139/64 \approx 2.17\times$ ($k{=}2$, $B{=}252$), $1{,}013/512 \approx 1.98\times$ ($k{=}3$, $B{=}248$), $7{,}171/4{,}096 \approx 1.75\times$ ($k{=}4$, $B{=}238$), $50{,}357/32{,}768 \approx 1.54\times$ ($k{=}5$, $B{=}218$), and $352{,}819/262{,}144 \approx 1.35\times$ ($k{=}6$, $B{=}138$). At $k = 6$, each $64\times 64$ leaf GEMM outputs 4-byte `int32` values before recombination (arithmetic intensity $2 \cdot 64^3 / (6 \cdot 64^2) = 21.3 \ll 591\text{ ops/B}$), underfills `wgmma m64n256k32`, and expands operands by $(7/4)^6 = 28.7\times$. At $k = 7$, worst-case entry $2^7 \cdot 128 = 16{,}384$ exceeds the 2-digit limit ($8{,}255$), forcing $\ge 3$ digits. For any $2\times 2$ rank-7 scheme over $\mathbb{Z}$, at least two products must sum an operand (six unsummed monomials cannot generate the remaining two distinct output entries via a single rank-1 product), forcing $\ge 7 + 2 = 9 > 8$ dense INT8 sub-GEMMs; offloading ternary corrections to scalar CUDA cores ($\approx 0.25 MNK$ ops at $\le 1/16$ tensor rate) costs $\ge 4$ GEMM-equivalents each. $\square$

#### Residue (CRT) Strassen and alternative format emulations

Over $\mathbb{Z}$, Strassen loses to carry widening; running Strassen modulo small pairwise-coprime `int8`-fitting moduli ($256, 255, 253$, product $16{,}515{,}840$, covering $|c| \le 8.26\text{M} = 23.6\sigma$) wraps sums back into `int8` with zero overflow before Chinese Remainder Theorem (CRT) recombination. Even charging zero for block additions, modular reductions, and CRT recombination, $k$ recursion levels across three moduli cost $3(7/8)^k$ dense GEMM-equivalents: $1.76\times$ at 256-wide leaves ($k = 4$) and $1.18\times$ at 32-wide leaves ($k = 7$, the smallest width filling a `wgmma m64nNk32` tile), dropping below $1\times$ only at $k = 9$ ($8\times 8$ leaves, a quarter of a tensor tile after $(7/4)^9 = 154\times$ operand expansion per modulus). Two moduli ($P \le 65{,}280 < 2^{16}$) would break even at $64$-wide leaves, yet violate the $P \ge 1.57\text{M}$ accumulator-width bound above and corrupt $93\%$ of activations.

Other exact format emulations on Hopper also lose by roofline analysis. FP8 E4M3 (8-bit float: 4 exponent, 3 mantissa bits) under balanced base-16 Karatsuba ($x = \text{lo} + 16\,\text{hi}$, $\text{hi} \in [-8, 8]$, $\text{lo} \in [-8, 7]$, exact over all $65{,}536$ pairs) needs $3$ GEMMs ($3.00\times$) plus K-chunks $\le 32$-$64$ due to Hopper's $\approx 14$-bit FP8 accumulator [25]. FP8 CRT over centered primes $p \le 31$ takes $6$-$7$ primes ($6.00\times$-$7.00\times$). BF16/FP16 runs at half INT8 rate ($2.00\times$; its 4-way K-split guards only the $2^{26}$ worst case, since FP32 sums stay exact below $2^{24} = 48\sigma$ with $\Pr[\text{prefix} \ge 2^{24}] \le 10^{-54}$). Splitting dense $W = W_1 + W_2$ onto 2:4 sparse cores nets $1.00\times$; Ozaki slicing [71] cannot shrink operands already at minimum native exact width; Winograd inner products break tensor tiling.

Fixed-$W$ Four-Russians tables over $t = 2$ bytes need $65{,}536$ entries per column pair ($2\text{ TiB}$ full table, or $64\text{ MiB}$ for 128 columns, exceeding the $50\text{ MiB}$ L2) and become random HBM gathers far below $591\text{ ops/B}$. Still, ruling out *any* sub-cubic exact algorithm exploiting `TPoW-v1`'s $2^{26} \times 4096$ by $4096 \times 4096$ rectangular aspect ratio with fixed $W$ remains open.

**Table 3: Cross-architecture dense INT8 throughput, exact `TPoW-v1` emulation paths, and proxy economics relative to one H100 SXM5. Abbreviations: ECC (Error-Correcting Code memory), NVFP4 (NVIDIA 4-bit `E2M1` floating point).**

| Device / Architecture | INT8 Peak | TDP | vs. H100 | Best Exact `TPoW-v1` Path & Treaty Impact |
| --- | --- | --- | --- | --- |
| H100 SXM5 (`sm_90a`) | $1{,}979\text{ T}$ `[ds]` | $700\text{ W}$ | $1.00\times$ | Native INT8 ($850.7\text{ TOPS}$ unfused `[meas]`). |
| H100 NVL (`sm_90a`) | $1{,}670.5\text{ T}$ `[ds]` | $400\text{ W}$ | $0.84\times$ | Native INT8 ($650.1\text{ T}$ base; $1{,}017.5\text{ T}$ fused CI / $1{,}050.8\text{ T}$ dev `[meas]`). |
| H200 SXM (`sm_90a`) | $1{,}979\text{ T}$ `[ds]` | $700\text{ W}$ | $1.00\times$ | Native INT8 ($4.8\text{ TB/s}$ HBM3e; baseline `[pend]`). |
| B200 (`sm_100a`) | $\approx 4{,}500\text{ T}$ `[ds]` | $1.0\text{ kW}$ | $2.27\times$ | Native INT8; $4{,}400$ B200s cover 10k H100s if unbound. |
| B300 (`sm_103a`) | $150$-$190\text{ T}$ `[ds]` | $1.1$-$1.4\text{ kW}$ | $0.09$/$1.26\times$ | **Do not rank v1** (nat./emul.): BF16 K-split & 6-GEMM NVFP4 hit $\approx 2{,}500\text{ T}$ ($>10\times$ native). |
| GeForce RTX 4090 | $\approx 661\text{ T}$ `[ds]` | $450\text{ W}$ | $0.33\times$ | $3$ cards match 1 H100 at $\approx 1/5$ capex (proxy hazard). |
| NVIDIA L40S (ECC) | $733\text{ T}$ `[ds]` | $350\text{ W}$ | $0.37\times$ | $3$ cards exceed 1 H100 in enterprise rack form factor. |
| Xeon 8480CL AMX | $6.66$/$53.2\text{ T}$ `[meas]` | n/a | $0.34$/$2.7\%$ | Measured 1T/16T cgroup on Lucid node ($3.32\text{ T/thread}$). |
| 2-Sock. DGX Host | $\approx 448\text{ T}$ `[est]` | $700\text{ W}$ | $2.8\%$/GPU | $56\text{ TOPS/GPU}$ share; frees $339$ GPUs/10k at $1{,}650\text{ T}$. |
| AVX-512 VNNI | $95\text{ G/core}$ `[meas]` | n/a | $1/20{,}832$ | Commodity CPU audit engine ($22.74\text{ ms/unit}$). |

#### Why Blackwell Ultra (B300) requires `TPoW-v2`

Table 3 yields a cross-generation design rule: *a PoE alphabet must be the largest exact integer set native to a chip's fastest exact tensor-core format whose sums leave that format and which no narrower format can emulate via Karatsuba or CRT.* On H100, H200, and B200, `TPoW-v1` fits natively. On Blackwell Ultra (`B300`, `sm_103a`), rated INT8 collapses to $\approx 150$-$190\text{ TOPS}$ while BF16 hits $\approx 2{,}500\text{ TFLOP/s}$, FP8 hits $\approx 5{,}000\text{ TFLOP/s}$, and NVFP4 (`E2M1`, NVIDIA's 4-bit float) reaches $\approx 15{,}000\text{ TFLOP/s}$.

Two scaled NVFP4 digits (`E2M1`$\times 2$, the 15 integers $\{-12,\dots,12\}$) cover only $15^2 = 225 < 256$ values. Yet exhaustive search over mixed radices finds a 3-digit Karatsuba split ($x = d_0 + 11 d_1 + 39 d_2$) spanning all 256 `int8` values in 6 NVFP4 GEMMs ($\approx 2{,}500\text{ TOPS}$), tying BF16 K-splitting and outrunning native INT8 by $>10\times$ while leaving $83\%$ of NVFP4 peak idle. A naive FP8 `TPoW-v2` over $[-16, 15]$ also breaks on B300: every integer in $[-16, 15]$ admits an exact 2-digit `E2M1`$\times 2$ Karatsuba split for $B \in \{4,5,6,7,8\}$, hitting $5.0\text{ POPS}$ in 3 NVFP4 GEMMs to tie native FP8. Treaties must maintain a versioned per-architecture specification registry.

#### Benchmark harness security boundaries

Public optimization leaderboards establish $R_{\text{pub}}$, making the evaluation harness an attack surface. Four pre-launch red-team passes on `gpu-pow-challenge` closed harness, build-sandbox, CI, bare-metal host-confinement, and three specification vulnerabilities, verified by Linux Rust regression tests and build-sandbox assertions. Six hardening controls carry straight into treaty runners:

- *Seccomp process and socket confinement:* Classic-BPF blocks `fork`, `vfork`, non-thread `clone`, nested user namespaces, `io_uring`, and non-`AF_UNIX` sockets, closing an auto-reaped child bypass (`SIGCHLD = SIG_IGN`) that hid host-AMX CPU ticks from `/proc/<pid>/stat` at $0.00$ reported cores.
- *Offline build sandbox:* Bubblewrap with `--unshare-all`, read-only mounts, NUL-delimited path checks, and bounded tmpfs scratch blocks `.incbin` host-file exfiltration, `nvcc` flag injection, and compiler resource bombs.
- *Runtime hygiene and cgroup confinement:* Allow-listed read-only roots, closed inherited file descriptors, `TPOW_QUIET_WORKER=1` (dropping `stderr`), and fail-closed cgroup v2 memory and PID limits contain worker side effects.
- *Fail-closed single-GPU binding:* Exposing a single `/dev/nvidia<minor>` device and auditing post-run foreign GPU contexts stops multi-GPU poaching.
- *External wall-clock timing:* Stopping the clock on the final received digest byte over the worker pipe defeats side-stream and async-DMA tricks.
- *Strict specification domain checks:* Enforcing $u_0 + n \le 2^{59}$, random non-zero `first_unit` offsets, and $\max(e, d) < 2^{17}$ eliminates counter-wrap aliasing and off-by-one overflow bugs.

Three methodology gaps remain outside the single-node harness: cold-start burst versus sustained hot-rack thermal drift, uncommitted organizer nonces and unverified `drand` BLS signatures, and best-of-$N$ score selection noise. Section 4 addresses all three at cluster scale.

## 4. Integrating TPoW into a datacenter verification system

Scaling `TPoW-v1` from one GPU to a 10,000- or 100,000-GPU datacenter requires separated trust domains, zero commit-window slack, fault accountability, and grid-safe power ramps. The PoE core runs entirely in software on commodity GPUs and CPUs; optional enclave overlays are cleanly decoupled from the treaty trust root.

### 4.1 Five-entity trust architecture and the case against treaty TEEs

Figure 2 separates five trust entities so no state can bias randomness, backdate logs, or inspect commercial IP:

1. *Treaty Verification Authority (TVA) federation.* A $t$-of-$s$ multi-signatory quorum maintains the Declared Fleet Registry $\mathcal{F}$, publishes sustained bounds $(R_{\text{phys}}, R_{\text{pub}}, R_{\min,i})$, co-operates a threshold Boneh-Lynn-Shacham (BLS) randomness beacon (a quorum protocol emitting unpredictable, publicly verifiable seeds no state can bias) [54] and an append-only multi-witness log [53], and conducts managed-access inspections.
2. *Datacenter operator (prover).* Controls buildings, cooling, hosts, GPUs, and commercial jobs. In our primary software-only treaty model, all operator-side software is untrusted and verified solely through mathematical commitments and external physical telemetry.
3. *Control plane and software filler runner.* An untrusted scheduler (Slurm/Kubernetes) handles multicast, preemption, and Super-Root aggregation (scheduler faults only lower credited occupancy $\rho$). Each GPU runs a purely software-based, open-source filler runner requiring no TEE or specialized hardware: it executes `tpow_run`, builds an `RFC 6962` Merkle tree (the append-only format behind web Certificate Transparency), and signs per-GPU epoch claims under an inspector-enrolled signing key. In non-treaty settings such as commercial clouds, this runner can optionally be wrapped inside a Confidential VM (AMD SEV-SNP or Intel TDX) paired with NVIDIA Confidential Computing (CC) mode [66] and Security Protocol and Data Model (SPDM) hardware quotes.
4. *Out-of-band physical telemetry (and optional hardware root of trust).* Primary physical binding in software-only treaty deployments relies on mutually inspected TVA perimeter sensors: substation and Power Distribution Unit (PDU) megawatt meters, rack Rogowski supply-current probes [46], egress network certifiers [17], and (where physically local perimeter verifiers are stationed) millisecond-scale interactive memory or compute probes [61, 76]. Over a 3-7+ year horizon, open-audited FlexHEG silicon [77, 78] can reinforce Layer 2 in hardware.
5. *Trustless offline auditors.* Any treaty party or public verifier downloads public bundles and checks BLS signatures, transparency-log inclusion, enrolled claim signatures (plus optional SPDM chains if enabled), Merkle openings, CPU recomputations of $k$ units, and telemetry cross-checks with zero shared secrets and zero enclave trust.

#### Why commercial TEEs are probably not viable in international treaties

PoE schemes built on `TPoW-v1` require no specialized hardware at all, yet it is instructive to show where commercial TEEs (CVM plus GPU-CC) fit as an optional overlay and why treaties should not rely on them. In an international agreement between rival states, commercial TEEs fail on three independent grounds:

- *Weak security under physical access.* A sovereign datacenter operator holds full physical access to its boards and DIMMs. Recent low-cost DDR5 memory-bus interposers (*TEE.Fail* [19], *Battering RAM* [24], and *BadRAM* [23]), software-driven voltage fault injection (*Plundervolt* [63]), and transient-execution key extraction (*Foreshadow* [95]) repeatedly break commercial enclave boundaries, including the exact CVM plus NVIDIA Hopper CC attestation chain.
- *Opaque vendor backdoor and supply-chain risks.* Commercial TEE roots live inside proprietary microcode, closed firmware, and factory-fused signing keys that outside treaty inspectors cannot independently audit against state-compelled backdoors or key escrow.
- *Sovereign trust asymmetry.* Hardware attestation roots terminate at domestic chip vendors (predominantly U.S. firms). No rival signatory will accept another party's domestic vendor certificate authority as the cryptographic arbiter of treaty compliance.

For international treaties, near-term chip binding therefore rests on mutually inspected out-of-band power, Rogowski current [46], egress [17], and managed-access inspection, treating commercial CC strictly as optional defense-in-depth until co-audited open governance silicon exists.

```text
+---------------------------------------------------------------------------------+
| ENTITY 1: TREATY VERIFICATION AUTHORITY (TVA) FEDERATION (t-of-s quorum)        |
|  [Federated BLS Beacon]   [Multi-Witness Transparency Log]   [Fleet Registry]   |
|  drand quicknet (3 s)     CT-style append-only (< r_c)       gpu_id, R_min,i    |
+------------+----------------------------^---------------------------------------+
             | r_e (start), r_c (chal)    | SuperRoot_{e,F} (logged < r_c)
+------------v----------------------------+---------------------------------------+
| ENTITY 2: UNTRUSTED DATACENTER (10,000 H100s)                                   |
|  [Entity 4: Out-of-Band Physical]      [Untrusted Control Plane (Slurm / K8s)]  |
|  Substation MW + Rogowski current      Multicast r_e (<50 ms), aggregate roots  |
|  Egress certifier (+ local ms-RTT)     Collect k=32 Merkle openings/GPU/epoch   |
|     | (current waveform check)                   ^ (dispatch r_e / claims)      |
|  +--|--------------------------------------------|---------------------------+  |
|  |  |  ENTITY 3: EXECUTION CELL (x10,000; Software; Opt. TEE)                |  |
|  |  |  [Host Runner (Software; Opt. CVM)] <== PCIe Gen5 ==> [NVIDIA H100]    |  |
|  |  |  Open runner; RFC 6962 tree         (opt. AES-GCM)    (Opt. CC Mode)   |  |
|  |  |  (2.05 GiB/ep.); Sign claim_{e,i}   11.66 MiB/s       W_0..W_5 (64.4M) |  |
|  |  |  (opt. SPDM/TEE quote)              (D_u only; 0.02%) 700 W, ECC, Opt. |  |
|  +---------------------------------------------------------------------------+  |
+-----------------------------------------+---------------------------------------+
                                          | Proof bundle + k openings (37.2 Mbps WAN)
+-----------------------------------------v---------------------------------------+
| ENTITY 5: TRUSTLESS OFFLINE AUDITORS & PUBLIC VERIFIERS (zero shared secrets)   |
|  1. Verify BLS(r_e, r_c), log < r_c, claim sig (opt. SPDM)                      |
|  2. Recompute k=32 units/GPU/epoch on CPU (121 VNNI or 6 AMX cores / 10k GPUs)  |
|  3. Cross-check capped occupancy rho_{e,i} vs. MW & Rogowski telemetry logs     |
+---------------------------------------------------------------------------------+

Pipelined double-buffered epoch schedule (eliminates 3/63 = 4.76% commit-slack tax; not to scale):
  GPU        : |====== Epoch e (E=60 s) ======||====== Epoch e+1 (<5 ms switch) ======|
  Host Buf A : |Stream D_u (e) -> RFC 6962    ||delta||Serve k opens (e)||free (e+2)  |
  Host Buf B : |serve e-1 opens, then free    ||Stream D_u (e+1) -> RFC 6962 (at 60 s)|
               0 s (r_e)                      60 s (r_{e+1}) 63 s (r_c)            120 s (r_{e+2})
```
*Figure 2: Five-entity cluster verification architecture for a 10,000-H100 facility (top) and pipelined double-buffered epoch schedule (bottom). The execution cell runs purely in software on commodity GPUs (with CVM/GPU-CC shown strictly as an optional non-treaty overlay). Keeping weights and activations in HBM3 limits PCIe Gen5 traffic to $11.66\text{ MiB/s}$ per GPU ($0.02\%$ of bus bandwidth, even with optional CC link encryption), while pipelining eliminates the $4.76\%$ commit-slack loss.*

### 4.2 Protocol lifecycle: calibration, pipelined epochs, and dispute escalation

#### Phase 0: Enrollment and hot-rack calibration

Each declared GPU $i \in \{1,\dots,N\}$ enrolls a persistent device identity $\text{gpu\_id}_i = \operatorname{SHA-256}(\text{pk}_i)$ bound to its rack slot, cooling class, and verified stock settings ($700\text{ W}$ TDP, ECC on, no shunt modifications), where $\text{pk}_i$ is an inspector-enrolled node/device signing key in software-only mode (or an optional hardware attestation key). Ranked benchmark trials last $4.6$-$10.7\text{ s}$ from cold start, whereas rack thermal loops take minutes (confirmed by the $1.1\%$ heatsink drift measured in Section 3.2). Calibration therefore runs the leading public solver across full racks for ten back-to-back 60-second epochs at operational coolant inlet temperatures, repeated three times by median to suppress run-to-run selection noise. This establishes four throughput parameters (in units/s):

- $R_{\text{phys}}$: physical ceiling ($2{,}141.1\text{ TOPS} = 991{,}202\text{ units/s}$ at $1{,}980\text{ MHz}$ boost; $2{,}205.45\text{ TOPS}$ harness ceiling).
- $R_{\text{pub}}$: sustained public frontier (modeled at $1{,}650\text{ TOPS}$ for fused Hopper `wgmma` and Tensor Memory Accelerator [TMA, bulk hardware data-mover] kernels).
- $R_{\min,i}$: honest compliance floor, set per cooling class or via *per-chip calibration* $R_{\min,i} = (1 - \epsilon_{\text{drift}}) R_{\text{cal},i}$ to remove $1.5\%$-$2\%$ binning and $2\%$-$4\%$ cooling variance. A hard SKU floor $R_{\text{cal},i} \ge R_{\text{floor,SKU}}$ quarantines slow dies and, together with inspector-verified inlet temperatures, blocks coolant-heating sandbagging.
- $R_{\text{adv,gpu}}$: worst-case on-die adversarial throughput.

#### Phase 1: Federated threshold-BLS epoch beacon

Epoch $e$ opens on threshold-BLS round $r_e$ (`drand` quicknet cadence $\tau_b = 3\text{ s}$, optionally wrapped with a Verifiable Delay Function [14] against last-revealer coalition bias), giving each GPU a unique, unpredictable seed:

$$
\text{seed}_{e,i} = \operatorname{SHA-256}\!\Big(\texttt{"tpow/i1E"} \parallel \text{beacon}(r_e) \parallel \operatorname{le64}(r_e) \parallel \text{gpu\_id}_i\Big). \tag{12}
$$

Binding $\text{gpu\_id}_i$ assigns each die disjoint $64.375\text{ MiB}$ weights so no chip can back two claims.

#### Phase 2: Pipelined double-buffered execution and PCIe I/O

Multicasting the 96-byte beacon round takes $<50\text{ ms}$ ($<0.08\%$ of $E = 60\text{ s}$). Each GPU derives epoch weights *once per epoch* ($<1\text{ ms}$) and evaluates units $0 \dots n_{e,i}-1$ ($n_{e,i} \ll 2^{59}$). Because weights and activations remain inside HBM3, only 16-byte digests cross PCIe Gen5 Device-to-Host (D2H): $11.66\text{ MiB/s}$ per GPU at $1{,}650\text{ TOPS}$ ($763{,}865\text{ units/s}$), or $15.12\text{ MiB/s}$ ($0.025\%$ of $64\text{ GB/s}$ decimal) at max boost. Software-only deployment incurs zero encryption overhead ($\epsilon_{\text{cc}} = 0$); even if optional CC AES-GCM link encryption is enabled, low PCIe volume keeps $\epsilon_{\text{cc}}$ to $0.2\%$-$0.5\%$. The host runner builds an incremental RFC 6962 Merkle tree [53] ($\operatorname{leaf}(u) = \operatorname{SHA-256}(\texttt{0x00} \parallel D_u)$, $\operatorname{node}(L, R) = \operatorname{SHA-256}(\texttt{0x01} \parallel L \parallel R)$, adding $\approx 2$ compressions/unit).

Halting the GPU for $\delta = 3\text{ s}$ while the host hashes and logs the root wastes $\delta / (E + \delta) = 3/63 = 4.76\%$ of every epoch, inflating covert slack directly. *Pipelined double-buffering* (Figure 2, bottom) cuts the GPU directly over to epoch $e+1$ ($r_{e+1} = r_e + E/\tau_b$) in $<5\text{ ms}$ ($\epsilon_{\text{pipe}} < 0.01\%$) while the host finishes top tree levels, signs the claim, and commits before challenge round $r_c = r_{e+1} + \delta/\tau_b$.

#### Phase 3: Facility Super-Root and capped accounting

Before $r_c$ publishes, each runner signs

$$
\text{claim}_{e,i} = \big\{\texttt{profile},\; \text{gpu\_id}_i,\; r_e,\; n_{e,i},\; \text{root}_{e,i}\; [\,,\;\text{meas}_{\text{runner}},\; \text{att\_cfg}_{e,i}]\big\}, \tag{13}
$$

under its enrolled signing key (bracketed measurement and configuration fields and SPDM nonce binding $\operatorname{SHA-256}(\text{claim}_{e,i})$ are included only when an optional TEE overlay is active). The aggregator hashes all $N$ claims into one 32-byte $\text{SuperRoot}_{e,F}$ logged before $t(r_c)$ and mirrors the $5.12\text{ MB}$ compact raw claims ($N = 10{,}000$). Compliance is strictly per-GPU, per-epoch, and capped with zero cross-GPU credit pooling: each die must meet $n_{e,i} \ge R_{\min,i} W_e$ and receives $\rho_{e,i} = \min\!\big(1,\; n_{e,i} / (R_{\min,i} W_e)\big)$ ($W_e = E$; raw $\rho^{\text{phys}}_{e,i} = n_{e,i} / (R_{\text{phys}} W_e)$ is logged separately). Pooling is fatal: a $+2\%$ surplus on active chips would hide $1{,}960$ GPUs ($1.96\%$ of $100{,}000$) in continuous 24/7 covert training.

#### Phase 4: Post-commitment audits, silent-corruption separation, and dispute escalation

Beacon round $r_c$ derives $k$ audit indices per GPU ($k = 32$ default; unpredictable surge epochs raise $k_{\text{surge}}$ to $256$ or $1{,}024$):

$$
\text{idx}_{e,i,j} = \operatorname{le\_u64}\!\Big(\operatorname{SHA-256}\!\big(\texttt{"tpow/i1C"} \parallel \text{beacon}(r_c) \parallel \text{root}_{e,i} \parallel \operatorname{le32}(j)\big)[0..8)\Big) \bmod n_{e,i}, \tag{14}
$$

for $j \in \{0,\dots,k-1\}$ (skipping rare duplicates if distinct indices are required). Within $\Delta_{\text{resp}} = 30\text{ s}$, the facility publishes ordered openings $(\text{idx}_j, D_{\text{idx}_j}, \pi_{\text{Merkle}})$ ($856\text{ B}$ each at depth $26$ for $n = 45.83\text{M}$).

At 10,000-GPU scale ($14.4\text{M}$ GPU-epochs/day), `TPoW-v1` separates benign Silent Data Corruption (SDC, rare unflagged bit-flips) from cheating cleanly. One isolated SDC corrupts 1 of $4.583 \times 10^7$ units, so $k = 32$ draws hit it with probability $p_{\text{hit}} = 6.98 \times 10^{-7}$. Even at 100 transient SDCs/day across 10,000 H100s (1 per 100 GPU-days), expected audited hits are $6.98 \times 10^{-5}/\text{day}$: *one false alarm every $39.2$ years* ($392$ years at 10/day; $3{,}924$ years at 1/day on a 365-day year). Systematic $0.1\%$ faking fails within 24 hours with probability $1 - 9.50 \times 10^{-21}$.

Disputes climb three CTBT-style tiers. *Tier 1* zeroes $\rho_{e,i} = 0$, quarantines an isolated failing `gpu_id`, logs ECC and NVIDIA hardware error (`Xid`) counters, and runs a $k = 1{,}024$ diagnostic to separate sticky faults from rare SDC or tampering. *Tier 2* triggers surge audits ($k \to 1{,}024$) and TVA review on unexcused shortfalls outside the capped Return Merchandise Authorization (RMA) ledger, multi-GPU failures, or power and Rogowski mismatches. *Tier 3* invokes managed-access on-site inspection of serial numbers, cabling, cooling inlets, and RMA boards (Section 7.3).

### 4.3 Datacenter operational engineering at 10,000-H100 scale

#### Preemption and the VRAM-residency tradeoff

Fused `TPoW-v1` needs only $100$-$300\text{ MiB}$ ($<0.4\%$ of $80\text{ GB}$ HBM3), so a paused job reserving $1\text{ GB}$ enters `TPoW-v1` within $1$-$5\text{ s}$ with zero storage writes. Without a companion VRAM probe, however, covert weights stay parked across $99.6\%$ of HBM3 [17, 61]. Under our memory-tier model, evicting $64\text{ GB/GPU}$ ($640\text{ TB}$ across 10,000 GPUs) takes $1.28\text{ s}$ each way to $2\text{ TiB}$ pinned node DDR5 at $50\text{ GB/s}$ native PCIe Gen5 ($2.56\text{ s}$ round-trip; or $2.00\text{ s}$ each way and $4.00\text{ s}$ round-trip under optional $32\text{ GB/s}$ CC AES-GCM). Spilling to local Gen5 NVMe at $1.5\text{ GB/s/GPU}$ takes $42.7\text{ s}$ each way ($85\text{ s}$ round-trip), and dumping raw $640\text{ TB}$ HBM to a $2\text{ TB/s}$ parallel filesystem takes $320\text{ s}$, whereas $\approx 10\text{ TB}$ deduplicated checkpoints for a 405B-1T dense model stream asynchronously in $5$-$30\text{ s}$ [37]. Wiping VRAM alone thus adds only $2.56$-$4.00\text{ s}$ unless host DRAM is challenged too [17]. Unannounced preemption also breaks $50$-$200\text{ ms}$ interactive LLM Service-Level Agreements (SLAs) unless traffic fails over to an isolated pool.

#### Hardware faults without fake-fault laundering

Meta's 54-day Llama 3 405B trace on 16,384 H100s recorded $419$ unexpected interruptions ($7.76/\text{day}$; $3.1\text{ h}$ MTBF, scaling to $5.1\text{ h}$ at $10{,}000$ GPUs), $78\%$ hardware-attributed ($30.1\%$ faulty GPUs, $17.2\%$ HBM3) [37]. Unlike synchronous training, `TPoW-v1` has zero inter-GPU communication, sustaining $99.5\%$-$99.8\%$ per-node availability. An unverified $3\%$ fault exemption would donate 300 free GPUs ($3.74 \times 10^{24}\text{ BF16 FLOP/yr}$). To stop fault laundering, missing commits always score $\rho_{e,i} = 0$, claimed failed nodes must draw idle or zero power on independent PDU and Rogowski probes (a $10\text{ kW}$ rack claiming a fault triggers Tier 2), and unscheduled dropouts are capped at $\phi_{\text{fault}} \le 0.3\%$ GPU-hours/month, with longer outages moved into a physically audited `QUARANTINED/RMA` ledger.

#### Power and thermal step-load mitigation

Under our cluster power model ($10.2\text{ kW}$ per 8-GPU HGX/DGX H100 node at full `TPoW-v1`, $2.0\text{ kW}$ idle, Power Usage Effectiveness [PUE, total facility power divided by IT power] $= 1.20$), 10,000 H100s ($1{,}250$ nodes) draw $15.30\text{ MW}$ ($7.00\text{ MW}$ GPU TDP, $12.75\text{ MW}$ IT; $17.85\text{ MW}$ at $\text{PUE}=1.40$) versus $3.00\text{ MW}$ idle. Starting all 10,000 chips together creates a $12.30\text{ MW}$ step transient ($123\text{ MW}$ on $100{,}000$ GPUs), tripping grid ramp limits. Pause transitions stagger chips across $G$ deterministic cohorts $g_i = \operatorname{le\_u64}\!\big(\operatorname{SHA-256}(\texttt{"tpow/i1R"} \parallel \text{gpu\_id}_i)[0..8)\big) \bmod G$; for instance, $G = 10$ cohorts spaced by $\Delta_{\text{ramp}} = 3\text{ s}$ ramp smoothly at $0.41\text{ MW/s}$ over $30\text{ s}$. Because each chip's shifted window $[t(r_e) + g_i \Delta_{\text{ramp}},\, t(r_e) + g_i \Delta_{\text{ramp}} + E]$ is audited under its own `gpu_id` seed, staggering leaks zero timing slack.

#### Resource budgets and multi-tenant isolation

A 10,000-H100 deployment takes $\le 1.6\%$ of host DDR5 under double-buffering, $0.037\%$ of a $100\text{ Gbps}$ WAN link, and one dual-socket AMX verifier host (Table 4). For single-epoch RFC 6962 storage at $n = 45.83\text{M}$ units, raw 16-byte digests take $699.3\text{ MiB/GPU}$, adding $(n-1)$ 32-byte internal nodes takes $2.05\text{ GiB/GPU}$ ($16.4\text{ GiB/node}$, $0.80\%$ of $2\text{ TiB}$ DDR5), storing raw digests plus all $(2n-1)$ tree nodes takes $3.41\text{ GiB/GPU}$ ($27.3\text{ GiB/node}$, $1.33\%$; $2.73\text{ GiB/GPU}$ for tree nodes alone), and 1,024-leaf subtree checkpointing trims per-epoch RAM to $0.69\text{ GiB/GPU}$ ($5.5\text{ GiB/node}$). Because pipelined double-buffering holds epoch $e$ up to $63 + 30 = 93\text{ s}$ (through $\Delta_{\text{resp}}$) while epoch $e+1$ streams, peak concurrent RAM is $1.5\times$-$2\times$ single-epoch ($3.1$-$4.1\text{ GiB/GPU}$, or $1.2\%$-$1.6\%$ of $2\text{ TiB}$ DDR5/node). The $512\text{ B}$ claim budget assumes cached enrollment certificates and compact signatures (optional full SPDM/SEV-SNP quotes add $2$-$5\text{ KiB}$ per claim). Multi-tenant commercial clouds enforce whole-GPU exclusive scheduling with Multi-Instance GPU (MIG, hardware partitioning) and Multi-Process Service (MPS, concurrent sharing) disabled (with CC mode optional), plus *fabric-island accounting* covering every GPU on a high-speed NVLink/NVSwitch or InfiniBand/RoCE fabric above a size threshold (e.g., 1,000 GPUs).

**Table 4: Per-GPU and 10,000-H100 fleet systems budget for `TPoW-v1` ($E = 60\text{ s}$, $k = 32$ openings/GPU/epoch, modeled fused $1{,}650\text{ TOPS}$, $n = 45.83\text{M}$ units/epoch, Merkle depth $26$, $\$0.04/\text{vCPU-hr}$) `[mod]`.**

| Resource Channel | Per-GPU Budget | 10,000-H100 Fleet | Operational Assessment |
| --- | --- | --- | --- |
| GPU HBM3 (fused) | $100$-$300\text{ MiB}$ | $1$-$3\text{ TB}$ / $800\text{ TB}$ | $<0.4\%$ HBM3; requires companion VRAM probe. |
| PCIe Gen5 D2H (native / opt. CC) | $11.66\text{ MiB/s}$ | $113.8\text{ GiB/s}$ local | $0.02\%$ of Gen5 $\times 16$; zero PCIe/CC bottleneck. |
| Host RAM (Merkle, dbl-buf) | $3.1$-$4.1\text{ GiB}$ ($2.05$/ep.) | $30$-$40\text{ TiB}$ ($25$-$33\text{ GiB}$/node) | $1.2\%$-$1.6\%$ of $2\text{ TiB}$ DDR5/node ($0.69\text{ GiB}$/ep. ckpt). |
| WAN: epoch claims | $512\text{ B} / 60\text{ s}$ | $0.68\text{ Mbps}$ ($5.12\text{ MB}$) | Compact sigs + cached certs; 32 B Super-Root/$60\text{ s}$. |
| WAN: openings ($k{=}32$) | $27.4\text{ KB} / 60\text{ s}$ | $36.52\text{ Mbps}$ ($274\text{ MB}$) | $37.2\text{ Mbps}$ total WAN ($<0.04\%$ of $100\text{ Gbps}$). |
| Verifier (AVX-512 VNNI) | $0.728\text{ core-s/min}$ | $121.3$ cores ($\$116/\text{day}$) | $1.43 \times 10^{6}:1$ op ratio ($22.74\text{ ms/unit}$ `[meas]`). |
| Verifier (Intel AMX) | $0.035\text{ core-s/min}$ | $5.8$ cores ($\$6/\text{day}$) | $2.0\text{ TOPS/core}$ `[mod]` ($50\%$ eff. vs. $4.0\text{ T}$ peak); 1 host/100k GPUs. |

## 5. Formal covert-compute leakage bounds and evasion analysis

A treaty survives only if total covert FLOPs harvested across five evasion vectors (structural slack harvesting, multi-epoch fault laundering, episodic temporal arbitrage, host-CPU or proxy hardware offload, and low-bandwidth distributed training) stay below $10^{25}$-$10^{26}\text{ FLOP}$.

### 5.1 Slack harvesting and the short-epoch VRAM-wipe cutoff

Any gap between the honest compliance floor and what an adversary extracts from a chip becomes free time ("slack") for secret training, and side hardware like host CPUs cuts straight into the GPU's quota. Yet if GPU memory is wiped every epoch and reloading covert weights over PCIe takes longer than that free window, a time-slicing attacker spends the entire gap moving data and harvests zero training compute.

Each declared GPU must commit $n_{\min} = R_{\min} E$ valid units per epoch $E$, where the honest floor absorbs benign losses below the sustained public frontier $R_{\text{pub}}$:

$$
R_{\min} = R_{\text{pub}} (1 - \epsilon_{\text{bin}})(1 - \epsilon_{\text{therm}})(1 - \epsilon_{\text{cc}})(1 - \epsilon_{\text{pipe}}), \tag{15}
$$

covering silicon binning ($\epsilon_{\text{bin}}$), thermal throttling ($\epsilon_{\text{therm}}$), optional CVM+CC overhead ($\epsilon_{\text{cc}}$, which equals $0$ in software-only mode), and unpipelined commit dead-time ($\epsilon_{\text{pipe}}$). On-die adversarial throughput is $R_{\text{adv,gpu}} = R_{\text{pub}}(1 + \gamma_{\text{kern}})(1 + \gamma_{\text{phys}})$ (private kernel/toggle advantage $\gamma_{\text{kern}}$; physical thermal/power advantage $\gamma_{\text{phys}}$). If side hardware (host AMX CPUs or proxy GPUs) independently computes $R_{\text{side}} E$ units over epoch $E$, the declared GPU needs only $\max\big(0,\, (1 - f) R_{\min} - R_{\text{side}}\big) E$ units (at faked fraction $f$), leaving *intra-epoch* fractional time-slack:

$$
s_{\text{intra}} = 1 - \max\!\left(0,\; \frac{(1 - f)\,R_{\min} - R_{\text{side}}}{R_{\text{adv,gpu}}}\right), \tag{16}
$$

and unmitigated total slack $s_{\text{eff}} = \min\!\big(1,\, \phi_{\text{fault}} + (1 - \phi_{\text{fault}}) s_{\text{intra}}\big)$ once unverified multi-epoch outages $\phi_{\text{fault}}$ are included. $R_{\text{side}}$ enters the numerator linearly because full proxy offload ($R_{\text{side}} = (1-f)R_{\min}$) frees $100\%$ of the GPU ($s_{\text{intra}} = 1$), not $50\%$.

**Proposition 5 (Covert compute leakage and short-epoch VRAM-wipe cutoff).** Assume compliance enforces a capped per-GPU per-epoch floor ($n_{e,i} \ge R_{\min,i} E$, zero cross-GPU pooling) and temporal mutual exclusion between `TPoW-v1` and covert training on each die. Let $\phi_{\text{fault}} \in [0, 1]$ be the fraction of horizon $T$ lost to unverified multi-epoch outages, and let $\tau_{\text{sw}}$ be the round-trip switch, VRAM offload/restore, and collective re-sync penalty for harvesting an intra-epoch slice $s_{\text{intra}} E$ on $N$ GPUs training at $P_{\text{train}} \cdot \eta_{\text{train}}$. Over horizon $T$:

$$
W_{\text{covert}}(N, T) \le N \cdot P_{\text{train}} \cdot \eta_{\text{train}} \cdot T \cdot \left[\phi_{\text{fault}} + (1 - \phi_{\text{fault}})\max\!\left(0,\; s_{\text{intra}} - \frac{\tau_{\text{sw}}}{E}\right)\right]. \tag{17}
$$

When power-correlated fault escrow eliminates unverified outages ($\phi_{\text{fault}} = 0$) and $s_{\text{intra}} E < \tau_{\text{sw}}$, intra-epoch time-sliced slack harvesting vanishes identically ($W_{\text{covert}} = 0$).

*Proof.* Zero cross-GPU pooling prevents active GPUs from covering idle GPUs. Unverified multi-epoch outages ($\phi_{\text{fault}} T$) pay $\tau_{\text{sw}}$ once per outage rather than per epoch. On the remaining $(1 - \phi_{\text{fault}}) T$ active epochs, temporal mutual exclusion forces at least $(1 - s_{\text{intra}}) E$ seconds of `TPoW-v1` per epoch, leaving $\le s_{\text{intra}} E$; paying $\tau_{\text{sw}}$ per active epoch leaves $\max(0, s_{\text{intra}} - \tau_{\text{sw}}/E)$, yielding Eq. (17). Spatial SM-sharing (for example, a root-controlled persistent megakernel partitioning SMs concurrently to run `TPoW-v1` and covert work side by side) falls outside Eq. (17)'s temporal scope: whenever $s_{\text{intra}} > 0$, an adversary can assign $(1 - s_{\text{intra}})$ of SMs and power to clear $R_{\min,i} E$ at $700\text{ W}$ and devote the remaining $\approx s_{\text{intra}}$ fraction to covert training with $\tau_{\text{sw}} = 0$, provided the covert shard fits inside unprobed VRAM. Containing spatial SM-sharing therefore requires tightening $s_{\text{intra}}$ through per-chip calibration alongside a continuous $>95\%$-$98\%$ VRAM residency probe that leaves too little free memory for viable training state. $\square$

**Table 5: Top: H100 SXM5 structural slack ($f = \phi_{\text{fault}} = 0$, modeled $R_{\text{pub}} = 1{,}650\text{ TOPS}$ except Row 1 unfused baseline vs. ceiling; $\gamma_{\text{kern}} = 1\%$ represents a post-leaderboard maturity target, whereas pre-maturity kernel gaps can reach $5\%$-$15\%$; rows 4-5 include conservative optional $\epsilon_{\text{cc}} = 0.2\%$, while software-only mode ($\epsilon_{\text{cc}} = 0$) tightens them to $4.89\%$ and $1.98\%$). Bottom: Modeled annual covert BF16/FP8 leakage ($40\%$ MFU, 365-day year) and days to $10^{25}$/$10^{26}$ BF16 FLOP `[mod]`.**

| Calibration Regime | $R_{\min}$ | $R_{\text{adv,gpu}}$ ($+R_{\text{side}}$) | Slack $s$ | Parameter Assumptions |
| --- | --- | --- | --- | --- |
| 1. Unfused vs. ceiling | $850.7$ `[meas]` | $2{,}205.0$ `[ds]` ($+0$) | $61.42\%$ | Measured `h100-sxm` vs. rounded ceiling. |
| 2. Fused vs. 1,980 MHz cap | $1{,}597.7$ | $2{,}141.1$ ($+0$) | $25.38\%$ | 700 W TDP gap if empirical bounds rejected. |
| 3. Uncal. + unpipel. + AMX | $1{,}471.0$ | $1{,}733.5$ ($+56$) | $18.37\%$ | $\epsilon_{\text{bin}}{=}2\%,\epsilon_{\text{therm}}{=}4\%,\epsilon_{\text{cc}}{=}0.5\%,\epsilon_{\text{pipe}}{=}4.76\%$; $\gamma_{\text{kern}}{=}3\%,\gamma_{\text{phys}}{=}2\%$. |
| 4. Fleet-cal. + pipel. (opt. CC) | $1{,}597.7$ | $1{,}683.2$ ($+0$) | $5.08\%$ | $\epsilon_{\text{bin}}{=}\epsilon_{\text{therm}}{=}1.5\%,\epsilon_{\text{cc}}{=}0.2\%,\epsilon_{\text{pipe}}{=}0$; $\gamma_{\text{kern}}{=}\gamma_{\text{phys}}{=}1\%$ ($4.89\%$ sw-only). |
| 5. Per-chip + pipel. (opt. CC) | $1{,}630.2$ | $1{,}666.5$ ($+0$) | $2.18\%$ | $\epsilon_{\text{drift}}{=}1.0\%,\epsilon_{\text{cc}}{=}0.2\%,\epsilon_{\text{pipe}}{=}0$; $\gamma_{\text{kern}}{=}1\%,\gamma_{\text{phys}}{=}0$ ($1.98\%$ sw-only). |

| Leakage Regime | 10k: BF16 (FP8)/yr | 10k: d ($10^{25}$/$10^{26}$) | 100k: BF16 (FP8)/yr | 100k: d ($10^{25}$/$10^{26}$) |
| --- | --- | --- | --- | --- |
| $1\%$ (near-ideal) | $1.25{\times}10^{24}$ ($2.50{\times}10^{24}$) | $2{,}926$ / $29{,}257$ | $1.25{\times}10^{25}$ ($2.50{\times}10^{25}$) | $292.6$ / $2{,}926$ |
| $2\%$ (per-chip cal.) | $2.50{\times}10^{24}$ ($4.99{\times}10^{24}$) | $1{,}463$ / $14{,}629$ | $2.50{\times}10^{25}$ ($4.99{\times}10^{25}$) | $146.3$ / $1{,}463$ |
| $5\%$ (fleet-cal.) | $6.24{\times}10^{24}$ ($1.25{\times}10^{25}$) | $585$ / $5{,}851$ | $6.24{\times}10^{25}$ ($1.25{\times}10^{26}$) | $58.5$ / $585$ |
| $10\%$ (loose cal.) | $1.25{\times}10^{25}$ ($2.50{\times}10^{25}$) | $293$ / $2{,}926$ | $1.25{\times}10^{26}$ ($2.50{\times}10^{26}$) | $29.3$ / $293$ |
| $18.4\%$ (uncal.+AMX) | $2.29{\times}10^{25}$ ($4.59{\times}10^{25}$) | $159$ / $1{,}593$ | $2.29{\times}10^{26}$ ($4.59{\times}10^{26}$) | $15.9$ / $159$ |
| $61.4\%$ (unfused) | $7.66{\times}10^{25}$ ($1.53{\times}10^{26}$) | $47.6$ / $476$ | $7.66{\times}10^{26}$ ($1.53{\times}10^{27}$) | $4.8$ / $47.6$ |
| $94.5\%$ (5% episodic) | $1.18{\times}10^{26}$ ($2.36{\times}10^{26}$) | $31.0$ / $310$ | $1.18{\times}10^{27}$ ($2.36{\times}10^{27}$) | $3.1$ / $31.0$ |
| $100\%$ (unmonitored) | $1.25{\times}10^{26}$ ($2.50{\times}10^{26}$) | $29.3$ / $293$ | $1.25{\times}10^{27}$ ($2.50{\times}10^{27}$) | $2.9$ / $29.3$ |

On 10,000 H100s, cutting slack from $61.4\%$ to per-chip $2\%$ stretches time-to-$10^{25}$ BF16 FLOP from $47.6$ days to $4.0$ years ($40$ years for $10^{26}$; Table 5). On 100,000 H100s, raw $2\%$-$5\%$ slack still leaks $2.50 \times 10^{25}$ to $6.24 \times 10^{25}\text{ BF16 FLOP/yr}$ (double in FP8). Closing that gap exploits the $60\times$-$90\times$ HBM3-vs-PCIe cliff: an honest prover runs a $75\text{ GB}$ HBM3 probe in $22$-$45\text{ ms}$ ($<0.1\%$ of $60\text{ s}$), while reloading $64\text{ GB}$ of evicted covert state costs $\tau_{\text{sw}} = 2.56\text{ s}$ over native PCIe Gen5 (or $4.00\text{ s}$ under optional CC; Section 4.3). At $E = 60\text{ s}$ and $\phi_{\text{fault}} = 0$, $2\%$ temporal slack ($1.2\text{ s} < 2.56\text{ s}$) collapses to zero; $5\%$ slack ($3.0\text{ s}$) needs $E \le 30\text{ s}$ ($1.5\text{ s} < 2.56\text{ s}$).

Two caveats bound this cutoff. First, because fused `TPoW-v1` uses $0.02\%$ of PCIe and $<20\%$ of HBM3 bandwidth, a boundary-only VRAM check lets Hopper's async DMA Copy Engines prefetch $64\text{ GB}$ during the final $2\text{ s}$ of `TPoW-v1`; stopping prefetch requires *continuous VRAM residency challenged at unpredictable intra-epoch timestamps*. Second, a $>90\%$ probe leaves $8\text{ GB}$ free, where a $4$-$8\text{ GB}$ RL policy or 80-way shard shrinks $\tau_{\text{sw}}$ to $0.16$-$0.50\text{ s}$ ($<1.2\text{ s}$) and enables spatial SM-sharing (Proposition 5), requiring $>95\%$-$98\%$ occupancy, shorter epochs, or host-DRAM probes (Section 8). Long epochs ($E = 3{,}600\text{ s}$) or VRAM-preserving `TPoW-v1` forfeit the barrier entirely.

Dispersed slack is also no longer safe under low-communication training. Douillard et al.'s Decoupled DiLoCo (distributed training that syncs weights infrequently over standard internet links) [26] trained a 12B model across four U.S. regions and, in 5B INT4 multi-datacenter runs, cut the bandwidth for $95\%$ utilization from $198\text{ Gbps}$ to $0.84\text{ Gbps}$ [51]. Any non-zero harvested slack must be treated as fungible unless egress certifiers cap paused pools well below $0.5\text{ Gbps}$.

### 5.2 Impossibility of standalone episodic exhaustion

Surprise spot-checks fail for a simple reason: a `TPoW-v1` challenge proves only what ran *during* the check, never what ran five minutes earlier. Because modern clusters checkpoint in seconds, an adversary trains between checks, pauses on beacon arrival, aces the audit, and resumes immediately.

**Proposition 6 (Checkpointed temporal arbitrage against episodic TPoW).** Suppose a treaty runs non-overlapping unannounced `TPoW-v1` challenges of duration $E_{\text{chal}}$ at duty cycle $\delta_{\text{duty}} \in (0, 1)$ (arrival rate $\lambda_c = \delta_{\text{duty}} / E_{\text{chal}}$) with no continuous accounting between checks. An adversary pausing covert training on beacon arrival with round-trip checkpoint/restore latency $\tau_{\text{save}} + \tau_{\text{restore}}$ and expected aborted-step loss $\tau_{\text{lost}}$ harvests expected covert compute:

$$
\mathbb{E}\big[W_{\text{covert,ep}}(N, T)\big] \ge N \cdot P_{\text{train}} \cdot \eta_{\text{train}} \cdot T \cdot \max\!\Big(0,\; 1 - \delta_{\text{duty}} - \lambda_c(\tau_{\text{save}} + \tau_{\text{restore}} + \tau_{\text{lost}})\Big). \tag{18}
$$

*Proof.* Challenges certify $[t(r_e), t_{\text{commit}}]$ alone. On beacon arrival, the adversary suspends in $\tau_{\text{save}}$, executes `TPoW-v1` at full speed for $E_{\text{chal}}$, and resumes in $\tau_{\text{restore}}$; even if zero-warning dispatch aborts a training step, asynchronous host-RAM checkpointing every $30$-$120\text{ s}$ [37] caps expected rollback $\tau_{\text{lost}}$ to $\le 1\text{ min}$ (or near zero under graceful pause). Expected lost fraction is at most $\delta_{\text{duty}} + \lambda_c(\tau_{\text{save}} + \tau_{\text{restore}} + \tau_{\text{lost}})$, yielding Eq. (18). $\square$

At $\delta_{\text{duty}} = 5\%$, $E_{\text{chal}} = 300\text{ s}$ ($\lambda_c = 1/6{,}000\text{ s}^{-1}$), and $\tau_{\text{save}} + \tau_{\text{restore}} + \tau_{\text{lost}} = 30\text{ s}$, switch loss is $0.5\%$, leaking *$94.5\%$ of capacity*: $1.18 \times 10^{26}\text{ BF16 FLOP/yr}$ ($2.36 \times 10^{26}\text{ FP8}$) on 10,000 H100s, crossing $10^{25}\text{ BF16 FLOP}$ in $31.0$ days. Defenders cannot close this hole by shrinking $E_{\text{chal}} \to 0$ to inflate $\lambda_c$: beacon cadence ($\tau_b = 3\text{ s}$), Merkle commit overhead, and commercial serving SLA and DRAM-eviction floors bound $E_{\text{chal}}$ well above $\tau_{\text{save}} + \tau_{\text{restore}}$. Partial-fleet checks ($10\%$ of racks) fail via elastic migration. Episodic `TPoW-v1` serves presence, liveness, and calibration only.

### 5.3 Hardware arbitrage, SRAM-only ASICs, and supply-current side channels

#### Host AMX and SRAM-only INT8 ASICs

Unblocked dual-socket Xeon 8480CL AMX ($\approx 448\text{ TOPS}$ per 8-GPU node, or $56\text{ TOPS/GPU}$; Table 3) covers $3.39\%$ of a $1{,}650\text{ TOPS}$ quota. Across $10{,}000$ GPUs that frees $339$ H100s ($4.23 \times 10^{24}\text{ BF16}$ / $8.47 \times 10^{24}\text{ FP8 FLOP/yr}$), and across $100{,}000$ GPUs it frees $3{,}394$ H100s ($4.23 \times 10^{25}\text{ BF16}$ / $8.47 \times 10^{25}\text{ FP8}$). Worse, because fused `TPoW-v1` needs only $64.375\text{ MiB}$ of weights at up to $4{,}096\text{ ops/B}$, an unbound adversary could build an INT8 systolic ASIC with $\approx 100\text{ MiB}$ SRAM, *zero* HBM3, and *zero* NVLink. Pairing `TPoW-v1` with a $60$-$75\text{ GB}$ incompressible HBM3 residency probe defeats SRAM-only proxy ASICs purely in software through memory capacity and bandwidth physics, with no TEE or GPU-CC required, forcing any proxy silicon to carry full HBM3 capacity and bandwidth.

#### Electrical conservation, off-site outsourcing, and Rogowski supply-current waveforms

Offloading `TPoW-v1` to proxy silicon while training covertly on declared H100s ($650$-$700\text{ W/GPU}$) splits by location. Inside the metered perimeter, energy conservation breaks the attack: covert training ($15.3\text{ MW}$) plus proxy `TPoW-v1` ($+5$-$15\text{ MW}$) creates a $+30\%$ to $+100\%$ power and infrared plume. In a software-only deployment without TEEs (or after a TEE break), however, off-site outsourcing moves only $320\text{ KB}$ outbound ($10{,}000$ seeds) and $37.2\text{ Mbps}$ inbound (below the $0.1\text{ Gbps}$ DiLoCo cap, or zero datacenter traffic if the off-site proxy submits directly). A 60-second epoch with $\delta = 3\text{ s}$ commit window spans a $>400{,}000\text{ km}$ light-cone and provides zero network round-trip-time (RTT) distance-bounding; RTT certifiers can bind physical proximity only when a local perimeter verifier issues millisecond-scale interactive probes. Coarse 1-minute MW meters likewise cannot separate $15.3\text{ MW}$ of training from $15.3\text{ MW}$ of `TPoW-v1`.

High-frequency supply-current telemetry closes that off-site gap without relying on TEEs. Kimpson [46] logged 23.4 hours of H200 NVL current with an external Rogowski coil, training a one-class model on idle and inference traffic that flagged $\ge 99.9\%$ of covert training across five evasion strategies and caught $188/188$ time-shared episodes ($3.0\text{ s}$ median delay; $1$ false alarm per $8.8\text{ h}$/device). Unaggregated across 10,000 GPUs, that rate ($2.73$ false alarms/day per GPU) fires $\approx 27{,}000$ false alarms/day fleet-wide ($\approx 3{,}400$/day fleet-wide at one probe per 8-GPU node, or $\approx 22$/day per node under per-GPU sensing), requiring multi-window, cross-node aggregation before Tier 2 escalation. Unlike commercial serving, where Rahman and Tajdari [79] saw 1 Hz NVIDIA Management Library (NVML) detection fall from $98.2\%$ to $87\%$ on diluted training and $43\%$ on adversarial diluted LoRA, uniform-toggle `TPoW-v1` leaves no variable background, exposing AllReduce/AllGather dips sharply (active waveform shaping remains an open red-team problem; Section 8).

#### Multi-epoch unit-faking soundness

Under continuous operation ($E = 60\text{ s}, k = 32$), Proposition 2(4) drives escape probability $(1-f)^{32 M_{\text{ep}}}$ rapidly to zero. At $f = 1.0\%$, escape drops from $0.725$ (1 epoch) to $4.17 \times 10^{-9}$ (1 hour) and $7.41 \times 10^{-202}$ (1 day); at $f = 0.1\%$, it drops from $0.969$ to $0.147$ (1 hour) and $9.50 \times 10^{-21}$ (1 day); even at $f = 0.01\%$, one week yields $9.79 \times 10^{-15}$. Unit faking therefore contributes $<0.01\%$ slack, two orders of magnitude below physical margins.

## 6. The PoE/PoUW spectrum: comparative analysis and economic tradeoffs

### 6.1 Matrix-multiplication PoUW, the usefulness gap, and verifiable ML

Proof-of-Work began with spam pricing [7, 29] and decentralized consensus [64]. Classic puzzles target integer ALUs (SHA-256d), memory bandwidth (Ethash), or small matrix-vector products (`oPoW`/HeavyHash [27]), leaving $>90\%$ of modern tensor cores idle. GPU-aligned puzzles such as ProgPoW [22] and HashCore [36] matched dominant datapaths, while remote execution audits date to Monrose, Wyckoff, and Rubin [62] alongside Proofs of Sequential Work [21, 59] and Verifiable Delay Functions [14].

Useful PoW requires prover-chosen usefulness, non-gameability, and $1 + o(1)$ overhead [39, 48]. Early designs missed one: Ball et al. [11] explored fine-grained reductions (OV, 3SUM, APSP) before pivoting to worst-case PoW [12], and in October 2026 Alman and Vassilevska Williams [4] refuted both 3SUM ($O(n^{1.9992})$) and APSP ($O(n^{2.9995})$) via an AI-discovered sparse rectangular matmul algorithm. Shoker's Proof of eXercise [85] used heuristic filters; training PoUW (Coin.AI [10], Lihu et al. [56]) had accuracy-to-FLOP trapdoors; Ofelimos [34] proved combinatorial-search PoUW without saturating tensor cores.

Ondřej Kubů's October 2026 review [51] dissects modern matrix-multiplication PoUW for AI treaties (contrasted with `TPoW-v1` in Table 6):

- *Komargodski-Weinstein (KW v4) [48].* Over $\mathbb{F}_q$, a prover commits to $n\times n$ matrices $A, B$, adds rank-$r$ noise $E = E_L E_R, F = F_L F_R$, runs $A' B'$ in $r\times r$ tiles, hashes partial sums $C_{ij}^{(\ell)}$ for Poisson tickets, and denoises in $O(n^2 r)$ time ($1+o(1)$ overhead). Transcript hashing blocks degenerate inputs ($A=B=0 \implies O(n^2 r)$ collapse). Kubů [51] notes KW Assumption 6.4 ($\Omega(n^{\omega_r+1}/r)$) lies a *factor $r$ below honest work* for $r \le n^{0.32}$ ($\omega_r = 2$: $n^{2.7+o(1)}$ versus $n^3$ at $r = n^{0.3}$). At $r = 32$, Strassen variants [28, 41, 67, 87] lose $1.6\%$ under fused multiply-add (FMA) counting and save $\le 7\%$ under separate mul/add counting, leaving concrete security unproven. Kubů also caught a bug in KW Appendix A's rotation $R = H_n D$ [3]: placing $D$ beside the summation index cancels random signs in partial sums, making transcripts seed-independent (double rotation $R = H_n D_1 H_n D_2$ fixes cancellation; hardness remains open).
- *Pearl Research FP8 [73] and Hawkeye [8].* Pearl drops transcript hashing via post-noise quantization $\tilde{C} = Q(A+N_A) Q(B+N_B)^\top$ in FP8 (`E4M3FN`, $r = 32$, $1024 \le k \le 2^{16}$), relying on informal Assumption 1 and a heuristic four-check "jackpot policy" (liveness, noise floor, tamed products, unpredictable summands). Bit-exact CPU checking uses *Hawkeye* [8], a reverse-engineered simulator covering NVIDIA Ampere, Ada Lovelace, and Hopper only (none for TPUs, Trainium, Maia, or Ascend). Requiring $k \ge 1024$ excludes narrow attention $Q K^\top$ ($d_{\text{head}} = 128$ in Llama 3 needs $8\times$ padding), softmax, and LayerNorm.
- *Empirical usefulness gap [13].* Auditing Pearl's `cuPOW` mainnet (integer variant; $24\text{ EH/s}$, $\approx 320{,}000$ GPUs, $112\text{ MW}$), Basu found zero useful AI work: across $8{,}012$ workers, dominant `alpha-miner` had no inference code, while budget GPU rental prices rose $+38\%$ raw ($+23\%$ Pearl-attributable via difference-in-differences) and utilization jumped $57\% \to 94\%$. Basu's miner won 44 accepted shares on synthetic random matrices across NVIDIA, AMD, CPU, and Apple Silicon. Vendor blogs claim $4\%$-$5\%$ overhead ($+5.08\%$ Llama 70B, $+3.9\%$ DeepSeek V3.2 [72]), and Kubů cites $10\%$-$16.5\%$ for BTX's useless finite-field matmul PoW [16], whereas Basu estimates a $10\%$-$30\%$ coupling tax on real serving. Unlinked PoUW proves only that *some* matrices were multiplied.

**Table 6: Direct architectural contrast between `TPoW-v1` (exact Merkle Proof-of-Exhaustion) and matrix-multiplication PoUW [8, 48, 73].**

| Design Dimension | `TPoW-v1` (Exact Merkle PoE) | KW v4 / Pearl FP8 (Lottery PoUW) |
| --- | --- | --- |
| Accounting primitive | Exact count $n$ of independent units in an RFC 6962 Merkle tree + post-commit beacon sampling (zero variance on $n$). | Hash-below-target Poisson lottery tickets ($1/\sqrt{S}$ relative error; $3\sigma$ margin leaves $\approx 3\%$ slack even at $S = 10^4$ shares/epoch). |
| Arithmetic & portability | Exact `int8`$\times$`int8`$\to$`int32` + deterministic $q(c,b)$: bit-exact across any compliant integer engine; roofline saturation needs native INT8 tensor cores (or `TPoW-v2` on NVFP4 dies). | KW: $\mathbb{F}_q$ finite field (mismatched to FP AI kernels). Pearl: FP8 E4M3 requiring reverse-engineered NVIDIA-only *Hawkeye* simulator. |
| Input & parameter gaming | Closed by construction: zero prover-chosen inputs, zero free parameters (avoids noise-rank soft forks and heuristic jackpot filters). | Prover picks $A, B$: needs low-rank noise + heuristic jackpot policy + open ZK-to-ticket cryptographic link to close Basu's usefulness gap. |
| Hardness basis | Hardware roofline + exact bilinear and 3-modulus CRT Strassen bounds + accumulator-width bound ($P \ge 2^{20.6}$) + SHA-256 + public leaderboards. | KW Assumption 6.4 (factor-$r$ asymptotic gap); Pearl informal Assumption 1 on quantized low-rank products. |
| Economic utility | $0\%$ useful compute output (pure capacity neutralization / filler). | $90\%$-$96\%$ useful matmul output on eligible shapes ($k \ge 1024$); excludes narrow attention and nonlinearities. |

#### Inference verification (zkML, FlashProve, and optimistic checkers)

Verifiable ML checks *what* model ran rather than how much capacity remained idle. Probabilistic matrix checks [35] and sampled Succinct Non-Interactive Arguments of Knowledge (SNARKs, *VeriML* [99]) led to zero-knowledge ML (zkML) inference systems (*vCNN* [55], *zkCNN* [57], Halo2/EZKL [45, 86], and *zkLLM* [89]). Recent hash-based zkML has crossed into production-scale LLMs without trusted hardware. Attestable's hash-based ZK prover [6] reached alpha throughput on one H100 for dense Gemma 4 31B ($53\text{ tok/s}$ at batch 1 / 16K context; $77\text{ tok/s}$ at batch 4 / 4K; $4.35$-$7.92\text{ MiB}$ proofs; $157$-$648\text{ ms}$ CPU verify). Anthropic's open-source *FlashProve* [80] pushes hash-based commit-and-prove zkSNARKs (BLAKE2 Interactive Oracle Proofs, sumcheck, compact lookup arguments, and Lean 4 formalizations of top-level soundness and zero-knowledge claims) to an exact 4-bit integer-quantized 400B Llama 4 Maverick MoE ($17\text{B}$ active parameters), achieving $\approx 110\text{ tok/s}$ batched on one H100 ($\approx 19\text{ MB}$ proof per 1,024-token request, $\approx 17$-$21\text{ s}$ CPU verification, $70$-$95\times$ native vLLM GPU time) with zero weight disclosure and zero TEE trust. Floating-point checkers (SVIP [90], TOPLOC [69]) run much faster by trading cryptographic soundness and weight privacy for heuristic tolerances and open weights.

FlashProve establishes two points for AI treaties. First, high-stakes inference integrity and weight hiding are increasingly achievable through pure cryptography, without relying on vulnerable commercial TEEs. Second, FlashProve verifies *inference* only (not training), its $70$-$95\times$ proving multiplier restricts it to high-stakes or sampled audits rather than $100\%$ traffic coverage, and proving which weights answered an API call still places zero bound on idle GPUs or diurnal troughs. Faster workload verification therefore sharpens, rather than replaces, the need for capacity exhaustion via `TPoW-v1`.

#### Training verification (PoL and sampled ZK training)

For training runs, Proof-of-Learning (PoL) [44] (proposed by Shavit [84]) was spoofed via synthetic batches [98] and broken across practical tolerances [33], while Thudi et al. [91] and Kong et al. [49, 50] showed gradient and dataset forging (partially answered by Proof-of-Training-Data [18]). Peigné, Nguyen, and Wang [74] instead combine pre-committed specifications, network taps, state Merkle roots, and a zero-knowledge virtual machine (zkVM) with BF16/FP32 precompiles checking sampled steps at estimated single-digit percent overhead. Even there, the authors flag the *weight-smuggling attack*: covertly trained weights can still be injected into a verified run unless fleet-wide capacity accounting bounds spare hardware.

### 6.2 Six-regime taxonomy across formal axes

Six concrete regimes span pure synthetic exhaustion to hardware-enforced governance (Table 7):

- **(A)** *Pure continuous PoE:* uninterrupted `TPoW-v1` (or BTX seeded matmul PoW [16]) burning $100\%$ of cluster time.
- **(B)** *Episodic on-demand PoE:* beacon-triggered `TPoW-v1` spot-checks ($\delta_{\text{duty}} \in [1\%, 20\%]$) or timing/VRAM probes [17, 61].
- **(C)** *Hybrid slack-filling (PoUW + TPoW):* PoUW+ZK for serving while `TPoW-v1` absorbs idle windows and serving gaps (formalizing Paul Wang's "overhead as a feature" [5, 51]).
- **(D)** *Pure useful PoUW:* standalone KW [48] or Pearl FP8 [73] without synthetic slack filling.
- **(E)** *Workload verification:* PoL [44], sampled ZK training [74], TEE-free hash-based zkML inference (FlashProve [80], Attestable [6]), and optimistic inference [69, 90].
- **(F)** *HEMs / FlexHEGs and physical:* guarantee processors, interconnect locks, offline licensing [1, 2, 52, 77, 78], Rogowski coils [46], network taps [17], and physical inspection [9, 82, 88].

**Table 7: Comparative evaluation of the six verification regimes on the PoE/PoUW spectrum across six technical, economic, and diplomatic axes.**

| **Regime** | **1. Soundness & Slack** | **2. Economic Cost** | **3. IP Exposure** | **4. Hardware / Algo. Risk** | **5. Timeline** | **6. Political Fit** |
| --- | --- | --- | --- | --- | --- | --- |
| **(A) Pure Continuous PoE** (`TPoW-v1`) | High with external telemetry (or opt. chip binding): $2\%$-$5\%$ slack ($0\%$ temporal intra-epoch with VRAM wipe); $<0.01\%$ faking. Blind to shadow clusters. | Prohibitive steady state: $100\%$ compute lost ($\$273.5\text{M/yr}$, $15.3\text{ MW}$ per 10k H100s; $\$27.35\text{B/yr}$, $1.53\text{ GW}$ per 1M). | Near-zero (best available): public seeds leak zero weights, datasets, code, or user prompts. | Bit-exact on INT8 chips; no crypto trapdoors. Arch shifts force updates (B300 needs `TPoW-v2`); fixed-$W$ theory open. | Immediate (2026): purely software on installed Hopper and B200 GPUs today (no TEE; CC opt.). | Strong in crisis pause; untenable in long-run commercial steady state. |
| **(B) Episodic PoE** (Spot-check `TPoW-v1`) | Broken as cap ($94.5\%$ leaks at $5\%$ duty via checkpointing). Valid only for presence, liveness, and calibration. | Moderate direct loss ($5.5\%$ opp. cost, $\$15.0\text{M/yr}$ per 10k H100s) plus severe interactive SLA disruption. | Near-zero in window; minor metadata leak if forced VRAM dumps expose job cadence. | Same as (A), plus sensitive to preemption latency, VRAM-eviction cost, and ramp-cohort sync. | Immediate (2026): purely software today. | Useful for presence and calibration; fails standalone assurance. |
| **(C) Hybrid Slack-Filling** (PoUW + `TPoW-v1`) | High ($\approx 5\%$ residual slack if idle + serving gaps closed, given PoUW+ZK soundness and Layer 2 telemetry). | Low-moderate: cuts cost $91.2\%$ vs. (A) ($\$24.0\text{M/yr}$ per 10k H100s; $\$2.68\text{M/yr}$ elec-only in Mode C0). | Low-moderate: `TPoW-v1` half leaks zero IP; active PoUW+ZK half relies on ZK hiding of weights and prompts. | Medium: inherits PoUW FP8/ZK/attention limits on serving while `TPoW-v1` closes idle and slack without input assumptions. | Staged: 2026 Mode C0 $\to$ 2027-2029 full hybrid. | High: best near-term steady-state balance preserving commercial serving. |
| **(D) Pure Useful PoUW** (KW / Pearl + zkML) | Weak-moderate alone: leaves $51.25\%$ capacity open on realistic serving; Poisson $3\sigma$ slack; unproven bounds; open ZK link. | Low: $4\%$-$10\%$ active overhead ($10\%$-$30\%$ coupling tax est. in [13]); zero intentional idle burn. | High without ZK; low with ZK (open recomputation leaks weights/prompts; frontier ZK stays costly). | High today: NVIDIA-only FP8 (*Hawkeye*), skips attention $k<1024$ and nonlinearities, heuristic jackpot policy. | Medium-term (1-3 yr R&D for ZK link and cross-vendor). | High commercial appeal, too leaky alone for high-stakes treaties. |
| **(E) Workload Proofs** (FlashProve / ZK Training) | High on declared runs via TEE-free ZK inference [6, 80] or sampled ZK training [74]; broken for PoL [33]. Open to weight smuggling and idle compute without fleet caps. | $70$-$95\times$ GPU time for 400B MoE ZK inference (FlashProve; suits sampled/high-stakes audits); est. single-digit % for sampled ZK training. | Low under ZK inference (zero weight exposure); moderate-high for training trajectories and data hashes unless blinded. | Medium-high: integer/greedy scope in FlashProve; distributed FP non-determinism and checkpoint overhead in training. | 2026 prototype (inference); 2-4 yr for frontier ZK training. | Strong for licensed runs and high-stakes API audits; cannot enforce pauses alone. |
| **(F) HEMs / FlexHEG & Physical** | Highest assurance: solves chip binding, NVLink locks, physical tampering, and shadow clusters (supply chain + NTM). | Very low steady-state tax ($<1\%$-$3\%$ silicon area/runtime once deployed); moderate tooling and inspection capex. | High privacy under managed access: local guarantee cores and external meters avoid exporting weights or prompts. | Low algo. risk; high physical-security stakes (state decapping/fault arms race; needs open-audited silicon). | Long-term (3-7+ yr tape-out and fleet turnover). | Low near-term (hard to trust rival silicon); gold standard once co-audited. |

### 6.3 Quantitative cost, power, and leakage frontier at datacenter and global scales

Extending our 10,000-H100 power model ($1{,}250$ HGX nodes, $\text{PUE}=1.20$, $15.30\text{ MW}$ full `TPoW-v1`, $3.00\text{ MW}$ idle; Section 4.3), we add commercial inference load $7.5\text{ kW/node}$ ($11.25\text{ MW}$), electricity $\$0.08/\text{kWh}$, compute opportunity cost $\$3.00/\text{GPU-hr}$ ($\$720{,}000/\text{day}$), and VNNI cloud cost $\$0.04/\text{vCPU-hr}$.

Instantiating Regimes A-D as Modes A, B, C0, and C, we model a realistic serving cluster spending $75\%$ of GPU-hours in active inference and $25\%$ in diurnal idle troughs, averaging $65\%$ active tensor-core utilization (midpoint of Kubů's $40\%$-$90\%$ range [51]). Active serving occupies $0.75 \times 0.65 = 48.75\%$ of annual capacity, leaving $51.25\%$ unaccounted ($25.0\%$ diurnal idle plus $26.25\%$ intra-inference slack) at $9.19\text{ MW}$ average unmonitored load. Under Mode C (Full Slack-Closing Hybrid), active PoUW+ZK serving carries a modeled $10\%$ tax ($\$54{,}000/\text{day} = \$19.71\text{M/yr}$), while `TPoW-v1` fills $25.0\%$ idle plus $21.25\%$ serving slack ($46.25\%$ TPoW duty, leaving $5.0\%$ slack for $95.0\%$ certified occupancy). Against the $15.30\text{ MW}$ ceiling, Mode C adds $+6.11\text{ MW}$ incremental power ($\$11{,}736/\text{day} = \$4.28\text{M/yr}$), totaling $\$65{,}736/\text{day} = \$24.0\text{M/yr}$ on an incremental-electricity basis (matching Mode A's $\$271.4\text{M/yr}$ incremental and $\$273.5\text{M/yr}$ total, a $91.2\%$ reduction on either basis; Table 8, Figure 3). Sensitivity to compute rental rates leaves this advantage intact: at $\$2.00/\text{GPU-hr}$, Mode A totals $\$185.9\text{M/yr}$ ($\$183.8\text{M/yr}$ incremental) and Mode C drops to $\$17.4\text{M/yr}$ ($-90.6\%$).

**Table 8: Operational power, electricity cost, opportunity loss, and verifier overhead for a 10,000-H100 facility ($1{,}250$ nodes, $\text{PUE}=1.20$, $\$0.08/\text{kWh}$, $\$3.00/\text{GPU-hr}$, $E=60\text{ s}$, $k=32$, fused $1{,}650\text{ TOPS}$) `[mod]`. Electricity lists full draw versus off and (in parentheses) incremental cost above idle or unmonitored serving.**

| Operational Mode (10k H100s) | Duty | Power | Elec./yr (inc.) | Opp./yr | Total/yr & Verifiers |
| --- | --- | --- | --- | --- | --- |
| **Mode A:** Continuous `TPoW-v1` | $100\%$ | $15.30\text{ MW}$ | $\$10.72\text{M}$ ($\$8.62\text{M}$) | $\$262.80\text{M}$ | **$\$273.5\text{M/yr}$** (inc. $\$271.4\text{M}$); $121$ VNNI ($\$116/\text{day}$), $37.2\text{ Mbps}$. |
| **Mode B:** 5% episodic (+0.5% sw.) | $5.0\%$ | $15.30\text{ MW}$ | $\$0.54\text{M}$ ($\$0.43\text{M}$) | $\$14.45\text{M}$ | **$\$15.0\text{M/yr}$**; $\approx 6$ VNNI avg; leaks $94.5\%$ capacity. |
| **Mode C0:** Diurnal idle-only (25%) | $25.0\%$ | $15.30\text{ MW}$ | $\$2.68\text{M}$ ($\$2.15\text{M}$) | $\$0$ | **$\$2.68\text{M/yr}$** (inc. $\$2.15\text{M}$); $\approx 30$ VNNI avg ($121$ peak / $37.2\text{ Mbps}$). |
| **Mode C:** Hybrid PoUW+`TPoW-v1` | $46.25\%$ | $+6.11\text{ MW}$ | inc. $\$4.28\text{M}$ | $\$19.71\text{M}$ | **$\$24.0\text{M/yr}$** ($-91.2\%$ vs. A); $56$ VNNI ($\$54/\text{day}$) + PoUW/ZK. |

```text
(a) Covert BF16 leakage (40% MFU, 365-day yr) vs. annual cost (10k H100s)   (b) H100 slack tightening
  Unmonitored ($0)        :   $0M/yr   | 1.25e26 FLOP/yr      | Unfused baseline         61.4%
  (B) 5% Episodic         :  $15.0M/yr | 1.18e26 FLOP/yr      | Fused vs. 1,980 MHz cap  25.4%
  === EO 14110 threshold ==============| 1.00e26 FLOP ======  | Uncal. + AMX + unpipel.  18.4%
  (A) Unfused (61.4%)     : $273.5M/yr | 7.66e25 FLOP/yr      | Fleet-cal. + pipelined    5.1%
  (D) Pure PoUW (51.3%)   :  $19.7M/yr | 6.39e25 FLOP/yr      | Per-chip cal. + pipel.    2.2%
  === EU AI Act threshold =============| 1.00e25 FLOP ======  | + VRAM wipe (E <= 60 s)   0.0%*
  (A) Fleet-cal. (5.1%)   : $273.5M/yr | 6.34e24 FLOP/yr      |
  (C) Hybrid PoUW+TPoW    :  $24.0M/yr | 6.24e24 FLOP/yr      | *Zero temporal intra-epoch
  (A) Per-chip (2.2%)     : $273.5M/yr | 2.72e24 FLOP/yr      |  slack at phi_fault=0 when
  (F) Future HEMs (3-7 yr):  ~$2-7M/yr | <2.0e24 FLOP/yr      |  s_intra * E < tau_sw and
                                                              |  >95%-98% VRAM blocks SM-share.
```
*Figure 3: (a) Modeled covert BF16 FLOP/yr leakage ($40\%$ MFU, 365-day year) versus annual cost for 10,000 H100s against EU AI Act ($10^{25}$) and former EO 14110 ($10^{26}$) limits. Unmonitored cost ($\$0$) is clamped to $\$0.95\text{M}$ on the log axis; Mode D plots at $\$19.7\text{M/yr}$ assuming zero incremental electricity for PoUW+ZK; fleet-calibrated ($5.08\%$, $6.34 \times 10^{24}$) and per-chip ($2.18\%$, $2.72 \times 10^{24}$) points plot exact 365-day leakage. Hybrid Mode C closes pure PoUW's $51.25\%$ hole while cutting cost by $91.2\%$ vs. Mode A. (b) H100 slack progression; $0.0\%^*$ marks zero *temporal* intra-epoch slack at $\phi_{\text{fault}} = 0$ with a continuous VRAM probe ($\tau_{\text{sw}} \ge 2.56\text{ s}$, $E \le 60\text{ s}$; Proposition 5), assuming $>95\%$-$98\%$ residency prevents spatial SM-sharing.*

Scaling pure continuous `TPoW-v1` (Mode A) to $1{,}000{,}000$ H100-equivalents burns $1.53\text{ GW}$ continuously ($\approx 1.5$ nuclear reactors, $\$1.07\text{B/yr}$ electricity) and destroys $\$26.28\text{B/yr}$ in productive compute ($\$27.35\text{B/yr}$ total), ruling it out in commercial steady state. Pure PoUW leaves $6.39 \times 10^{25}\text{ BF16 FLOP/yr}$ ($1.28 \times 10^{26}\text{ FP8}$) open on 10,000 H100s, crossing EU AI Act limits inside two months.

Hybrid Mode C cuts annual cost by $91.2\%$ versus Mode A ($\$24.0\text{M/yr}$ versus $\$273.5\text{M/yr}$ total, or $\$271.4\text{M/yr}$ incremental) while compressing leakage to $6.24 \times 10^{24}\text{ BF16 FLOP/yr}$ at $5.0\%$ slack. Its two halves differ sharply in readiness: diurnal idle-only exhaustion (Mode C0, $\$2.68\text{M/yr}$, $\$2.15\text{M}$ incremental) causes zero serving interference and deploys today via coarse time-division scheduling (provisioning $121$ VNNI cores for peak night-trough auditing).

Two hard constraints bound Mode C's active-serving half. First, sub-second interleaving into active inference gaps makes the $10\%$ serving tax a modeling assumption rather than a measurement. LLM decode is HBM3-bandwidth-bound BF16/FP8 (often running at $10\%$-$20\%$ MFU while saturating $\approx 95\%$ of HBM3 bandwidth), whereas fused `TPoW-v1` is compute-bound INT8 cycling $64.375\text{ MiB}$ through H100's $50\text{ MiB}$ L2 and saturating the $700\text{ W}$ cap. If PoUW credits FLOPs rather than memory-bound wall-clock time, `TPoW-v1` would have to fill $\approx 80\%$ of decode cycles rather than $35\%$, evicting key-value (KV) cache lines, depressing clocks, and pushing P99 time-per-output-token (TPOT) well past $10\%$ without strict phase isolation. Merging BF16/FP8 PoUW tickets and INT8 `TPoW-v1` units into $\alpha_{\text{pouw}} U_{\text{pouw}} + \alpha_{\text{tpow}} U_{\text{tpow}} \ge 1 - s$ therefore requires non-arbitrageable cross-format exchange weights and memory-bandwidth accounting (Open Problem 4). Second, Mode C retains the scope limit flagged in Section 2.1: because $75\%$ of GPU-hours serve commercial inference, a state adversary could disguise RL rollouts or teacher-logit distillation as ordinary API traffic and exfiltrate megabytes of tokens (far under the $0.1\text{ Gbps}$ DiLoCo cap) to a small undeclared weight-update cluster unless workload auditing inspects authorized serving too.

## 7. A composable treaty architecture: where TPoW belongs

### 7.1 The four-layer defense-in-depth stack

Mapping onto Baker et al.'s Six Layers [9] and the Strategic Stability Alliance's technical map [88], Figure 4 places purely software-based `TPoW-v1` inside Layer 3 of a four-layer stack:

- *Layer 1 (Physical perimeter and supply chain):* Tracks wafers, CoWoS packaging, HBM [84], declared sites, substation MW loads, and thermal imagery [96] to bound shadow clusters.
- *Layer 2 (Physical telemetry, interconnect control, and chip binding):* Anchors near-term software-only chip binding in mutually inspected external Rogowski supply-current probes [46], egress certifiers [17] capping paused pools below $0.1\text{ Gbps}$ (blocking Decoupled DiLoCo, Section 5.1), and local millisecond-scale physical probes where perimeter verifiers are stationed. Commercial CVM+GPU-CC attestation [66] is optional for commercial clouds but unlikely to be viable as a standalone treaty root of trust (Section 4.1); over 3-7+ years, Layer 2 transitions to open-audited FlexHEG/HEM silicon [52, 78].
- *Layer 3 (Workload accounting and compute exhaustion):* PoUW plus TEE-free ZK inference (FlashProve [80], Attestable [6]) or sampled ZK training [74] covers active jobs, while purely software-based `TPoW-v1` paired with a VRAM residency probe closes idle pools, crisis pauses, and serving slack.
- *Layer 4 (Governance and managed-access escalation):* Runs public optimization leaderboards ($\gamma_{\text{kern}} \to 0$), versioned per-SKU specs (`TPoW-v1` $\to$ `TPoW-v2`), multi-witness logs, and short-notice inspections.

```text
+-----------------------------------------------------------------------+    +-----------------------------+
| LAYER 4: Governance, Open Bounds & Managed-Access Escalation          |    | Role 1: Software Bridge     |
| Public optimization leaderboards (gamma_kern -> 0); versioned per-SKU |    | (2026-2030) Purely software |
| specs (TPoW-v1 Hopper/B200 -> TPoW-v2 B300); logs; CWC-style OSI      |    | on H100/H200/B200 (no TEE)  |
+-----------------------------------^-----------------------------------+    +--------------^--------------+
                                    |                                                       |
+-----------------------------------v-----------------------------------+    +--------------+--------------+
| LAYER 3: Workload Accounting & Compute Exhaustion       [TPoW Layer]  |--->| Role 2: Pause Circuit-Break |
| Active: PoUW + ZK inference (FlashProve/Attestable) / ZK training     |    | Mixed-use/crisis idle pools |
| Idle/paused: purely software TPoW-v1 + VRAM probe; interleaved slack  |--->+-----------------------------+
+-----------------------------------^-----------------------------------+    | Role 3: PoUW Slack Closure  |
                                    |                                        | Diurnal + serving gap (-91%)|
+-----------------------------------v-----------------------------------+    +--------------+--------------+
| LAYER 2: Physical Telemetry, Interconnect Control & Chip Binding      |                   |
| Near-term (2026-2030): Rogowski probes + egress certifiers (<0.1 Gbps |    +--------------v--------------+
| DiLoCo) + local probes; opt. CVM/GPU-CC (unviable in treaties);       |    | Role 4: Capability Dynamo.  |
| long-term (3-7+ yr): open FlexHEG / HEM silicon                       |    | Audits declared GPU class   |
+-----------------------------------^-----------------------------------+    +-----------------------------+
                                    |
+-----------------------------------v-----------------------------------+
| LAYER 1: Physical Perimeter, Supply Chain & Facility Accounting       |
| Wafer / CoWoS & HBM supply tracking; declared fleet registry;         |
| substation MW metering; overhead thermal imagery (bounds shadow sites)|
+-----------------------------------------------------------------------+
```
*Figure 4: Four-layer composable international AI treaty verification stack (left) and the four operational roles of purely software-based `TPoW-v1` inside Layer 3 (right).*

### 7.2 Four operational roles and the power-off decision rule

Inside Layer 3, `TPoW-v1` fills four operational roles:

1. *Software bridge prior to HEM/FlexHEG silicon (2026-2030).* Deploys today in pure software on installed H100, H200, and B200 fleets, requiring neither custom governance silicon nor commercial TEEs, while open-audited FlexHEG hardware matures.
2. *Declared-idle exhaustion and remote pause circuit-breaker.* Verifies crisis pauses, temporary moratoria, or post-quota cap months remotely with zero weight or dataset exposure.
3. *PoUW slack-closure complement (Modes C0 and C).* Closes diurnal troughs immediately with zero serving disruption (Mode C0) and extends via interleaved scheduling (Mode C) to hold serving slack near $5\%$ without leaking weights.
4. *Trustless capability dynamometer.* Periodic synchronized runs independently audit a cluster's real tensor-core throughput, catching over-declared dead stock or hidden higher-class dies.

#### When to saturate versus power off

Running continuous `TPoW-v1` on a paused 10,000-H100 building burns $15.3\text{ MW}$ instead of opening the substation breaker to $0\text{ MW}$. When an isolated facility pauses for weeks and tamper-evident substation meters plus infrared coverage are already live, *verified physical power-off wins outright*, saving $\$29{,}376/\text{day}$ in electricity and thermal wear. `TPoW-v1` wins in four settings where physical power-off fails:

- (i) *Mixed-use campuses:* A shared $100\text{ MW}$ substation and chiller loop (say $60\%$ commercial serving, $40\%$ paused) cannot be disaggregated by perimeter meters alone.
- (ii) *Diurnal or bursty idle troughs:* Nightly cold shutdown of liquid-cooled HGX boards induces thermal-cycling failures and destroys interactive failover readiness.
- (iii) *Day-one crisis onset:* Software exhaustion deploys in hours, weeks before international inspectors can wire physical meters on-site.
- (iv) *Physical inventory presence:* An unpowered shell proves nothing ran locally, yet cannot prove 10,000 H100s were not unbolted overnight and trucked away; `TPoW-v1` proves the enrolled dies remain present and energized.

### 7.3 Institutional governance and cryptographic managed access

Sound cryptography still fails diplomatically if signatories fear espionage or biased audits. *Cryptographic managed access* restricts routine remote verification to zero-IP artifacts: seeded `TPoW-v1` commitments, blinded ZK proofs, and coarse electrical or network envelopes. Physical Tier 3 inspections follow CWC Verification Annex Part X [70], letting operators shroud proprietary storage and consoles while inspectors check serial numbers, cabling, cooling temperatures, and RMA hardware.

Alongside managed access, *open collaborative optimization*, instantiated in the Lucid Computing $\times$ Yukon `gpu-pow-challenge` benchmark with reproducible sandboxed evaluation, turns private kernel and toggle-minimization advantage $\gamma_{\text{kern}}$ into a public good. Every treaty party and researcher shares an incentive to push $R_{\text{pub}}$ toward the true silicon power limit before compliance floors $R_{\min}$ take legal effect.

## 8. Open problems, limitations, and research agenda

Five technical gaps separate `TPoW-v1` from an operational treaty layer:

1. *Cross-generation and cross-vendor specs (`TPoW-v2`).* Because Blackwell Ultra (`B300`) breaks INT8 via 6-GEMM NVFP4 emulation (Section 3.4), `TPoW-v2` must target NVFP4 directly over `E2M1`$\times 2$ with explicit K-chunk promotion, or pick a wider E4M3 alphabet outside 2-digit NVFP4 Karatsuba reach. Parallel exact integer specs are needed for Google TPUs, AWS Trainium, Microsoft Maia, and Huawei Ascend.
2. *Continuous VRAM-occupancy and host-DRAM proofs.* Fused `TPoW-v1`'s $<0.4\%$ HBM3 footprint leaves SRAM-only ASICs, parked weights, and spatial SM-sharing open. An incompressible software HBM3 and host-DRAM probe [17, 30, 61, 75] enforcing $>95\%$-$98\%$ continuous residency at unpredictable intra-epoch timestamps defeats SRAM proxy ASICs without TEEs, blocks async DMA prefetch and $4$-$8\text{ GB}$ shards, and enforces Proposition 5's cutoff ($\tau_{\text{sw}} > s_{\text{intra}} E$ at $\phi_{\text{fault}} = 0$).
3. *Cluster Rogowski aggregation, waveform mimicry, and open FlexHEGs.* Because commercial TEEs are unlikely to anchor international treaties, physical chip binding depends on external Rogowski coils [46]. Operationalizing them at 10,000-GPU scale requires multi-window, cross-node statistical aggregation to tame the fleet-wide false-alarm rate (Section 5.3), plus red-teaming whether an operator without TEEs can shape covert training current via padding or scheduling to mimic `TPoW-v1`'s flat spectrum while open-audited FlexHEG silicon matures [77, 78].
4. *PoUW-ZK composition, cross-format accounting, and DiLoCo egress.* Hybrid Mode C requires solving Kubů's open composition problem [51] by binding PoUW tickets to TEE-free zkML witnesses [6, 80] to close Basu's usefulness gap [13]. It also demands non-arbitrageable cross-format accounting ($\alpha_{\text{pouw}} U_{\text{pouw}} + \alpha_{\text{tpow}} U_{\text{tpow}} \ge 1 - s$) that respects HBM-bound decode, low-jitter decode interleaving, $<0.1\text{ Gbps}$ egress caps against Decoupled DiLoCo [26], and serving-side workload audits against RL-rollout harvesting [20].
5. *Live hot-rack calibration and fixed-$W$ theory.* Closing the burst-versus-sustained calibration gap requires multi-hour hot-rack runs on air- and liquid-cooled H100 SXM5, H100 NVL, and H200 clusters (in native software-only mode as well as optional CC mode) to measure fused $R_{\text{pub}}, \epsilon_{\text{bin}}, \epsilon_{\text{therm}}$, and $\epsilon_{\text{cc}}$, plus completing pending `h200-sxm`, 112-core AMX, and multi-GPU poaching runs. Theoretically, ruling out sub-cubic exact algorithms for `TPoW-v1`'s $2^{26}\times 4096$ by $4096\times 4096$ fixed-$W$ problem remains open.

## 9. Conclusion

`TPoW-v1` establishes how far purely software-based compute exhaustion reaches, and where its boundaries lie. Built from exact seeded `int8` tensor-core math, `TPoW-v1` runs and audits natively on commodity Hopper and B200 GPUs with zero specialized hardware, zero enclave dependency, zero IP disclosure, and negligible PCIe and CPU audit overhead. While commercial TEEs can be layered optionally on top of `TPoW-v1` in non-treaty clouds, physical memory-bus attacks, vendor backdoor risks, and sovereign trust asymmetry make them unviable as international treaty anchors. Rapid progress in TEE-free workload verification, including Anthropic's FlashProve for 400B-class inference and sampled ZK training proofs, makes verifying *what* ran cheaper without closing spare capacity, sharpening the case for pairing workload proofs with software exhaustion and mutually inspected physical telemetry.

Because continuous exhaustion is too costly in steady state and episodic checks fall to fast checkpointing, `TPoW-v1` belongs inside Layer 3 of a four-layer treaty stack in four operational roles: a software-only 2026-2030 pre-silicon bridge, a remote pause circuit-breaker (governed by an explicit power-off decision rule), a PoUW slack-closure complement, and a capability dynamometer. Three concrete engineering milestones separate this architecture from treaty deployment: specifying `TPoW-v2` for Blackwell Ultra NVFP4 and non-NVIDIA accelerators, pairing it with a continuous $>95\%$-$98\%$ software HBM3 residency probe, and measuring live multi-hour fused hot-rack calibration floors on Hopper SXM and NVL clusters.

#### Acknowledgments and disclosure

The author is Director of Research Partnerships at Lucid Computing, which builds verifiable and confidential compute infrastructure, maintains the open-source `gpu-pow-challenge` (`TPoW-v1`) specification, and hosts the NVIDIA H100 SXM5, H100 NVL, and Xeon Platinum 8480CL testbed nodes used here. All measurements, benchmark code, red-team fixes, and negative results are published openly and verifiable against `SPEC.md` and `tests/vectors/tpow-v1.json`; the analytical bounds and treaty recommendations reflect independent technical analysis.

## References

[1] Onni Aarne and James Petrie. International security applications of flexible hardware-enabled guarantees, June 2025. URL <https://arxiv.org/abs/2506.15100>.

[2] Onni Aarne, Tim Fist, and Caleb Withers. Secure, governable chips: Using on-chip mechanisms to manage national security risks from AI & advanced computing. Technical report, Center for a New American Security (CNAS), January 2024. URL <https://www.cnas.org/publications/reports/secure-governable-chips>.

[3] Nir Ailon and Bernard Chazelle. The fast Johnson-Lindenstrauss transform and approximate nearest neighbors. *SIAM Journal on Computing*, 39(1):302-322, 2009. doi: 10.1137/060673096.

[4] Josh Alman and Virginia Vassilevska Williams. Truly subquadratic 3SUM and truly subcubic APSP via triangles in sparse lopsided graphs, October 2026. URL <https://arxiv.org/abs/2610.06783>.

[5] Attestable. Pacing AI requires proof. Attestable Blog, 2026. URL <https://attestable.com/blog/pacing-ai-requires-proof>.

[6] Attestable. Proving LLMs at scale. Attestable Blog, August 2026. URL <https://attestable.com/blog/proving-llms-scale>.

[7] Adam Back. Hashcash - a denial of service counter-measure. Technical report, August 2002. URL <http://www.hashcash.org/papers/hashcash.pdf>.

[8] Erez Badash, Dan Boneh, Ilan Komargodski, and Megha Srivastava. Hawkeye: Reproducing GPU-level non-determinism. In *Proceedings of Machine Learning and Systems (MLSys* 2026), 2026. URL <https://arxiv.org/abs/2603.20421>.

[9] Mauricio Baker, Gabriel Kulp, Oliver Marks, Miles Brundage, and Lennart Heim. Verifying international agreements on AI: Six layers of verification for rules on large-scale AI development and deployment, July 2025. URL <https://arxiv.org/abs/2507.15916>.

[10] Alejandro Baldominos and Yago Sáez. Coin.AI: A proof-of-useful-work scheme for blockchain-based distributed deep learning. *Entropy*, 21(8):723, 2019. doi: 10.3390/e21080723.

[11] Marshall Ball, Alon Rosen, Manuel Sabin, and Prashant Nalini Vasudevan. Proofs of useful work. Cryptology ePrint Archive, Paper 2017/203, 2017. URL <https://eprint.iacr.org/2017/203>.

[12] Marshall Ball, Alon Rosen, Manuel Sabin, and Prashant Nalini Vasudevan. Proofs of work from worst-case assumptions. In *Advances in Cryptology - CRYPTO* 2018, Lecture Notes in Computer Science, pages 789-819. Springer, 2018. doi: 10.1007/978-3-319-96884-1_26. URL <https://eprint.iacr.org/2018/559>.

[13] Abhinaba Basu. The usefulness gap in proof-of-useful-work: An empirical study of Pearl's cuPOW protocol, June 2026. URL <https://arxiv.org/abs/2606.04819>.

[14] Dan Boneh, Joseph Bonneau, Benedikt Bünz, and Ben Fisch. Verifiable delay functions. In *Advances in Cryptology - CRYPTO* 2018, Lecture Notes in Computer Science, pages 757-788. Springer, 2018. doi: 10.1007/978-3-319-96884-1_25.

[15] Miles Brundage, Shahar Avin, Jasmine Wang, Haydn Belfield, Gretchen Krueger, Gillian Hadfield, Heidy Khlaaf, Jingying Yang, Helen Toner, Ruth Fong, et al. Toward trustworthy AI development: Mechanisms for supporting verifiable claims, 2020. URL <https://arxiv.org/abs/2004.07213>.

[16] BTX. MatMul proof-of-work specification. BTX Protocol Documentation, 2026. URL <https://btx.dev/docs/specs/matmul-pow/>.

[17] Naci Cankaya. A system overview for near-term, low-trust AI compute verification. Working paper, Machine Intelligence Research Institute (MIRI), Technical Governance Team, June 2026. URL <https://techgov.intelligence.org/research/a-system-overview-for-near-term-low-trust-ai-compute-verification>. Published 23 June 2026.

[18] Dami Choi, Yonadav Shavit, and David Duvenaud. Tools for verifying neural models' training data. In *Advances in Neural Information Processing Systems (NeurIPS*), volume 36, pages 1154-1188, 2023. URL <https://arxiv.org/abs/2307.00682>.

[19] Jalen Chuang, Alex Seto, Nicolas Berrios, Stephan van Schaik, Christina Garman, and Daniel Genkin. TEE.Fail: Breaking trusted execution environments via DDR5 memory bus interposition. In *2026 IEEE* Symposium on Security and Privacy (SP), pages 4408-4426. IEEE, 2026. doi: 10.1109/SP63933.2026.00101. URL <https://tee.fail>.

[20] Joshua Clymer. Can governments quickly and cheaply slow AI training? AI Alignment Forum, March 2026. URL <https://www.alignmentforum.org/posts/Xzf3eMnhTko7AxnEy/can-governments-quickly-and-cheaply-slow-ai-training>.

[21] Bram Cohen and Krzysztof Pietrzak. Simple proofs of sequential work. In *Advances in Cryptology - EUROCRYPT* 2018, Lecture Notes in Computer Science, pages 451-467. Springer, 2018. doi: 10.1007/978-3-319-78375-8_15.

[22] Greg Colvin, Andrea Lanfranchi, Michael Carter, and IfDefElse. EIP-1057: ProgPoW, a programmatic proof-of-work. Ethereum Improvement Proposals, No. 1057, May 2018. URL <https://eips.ethereum.org/EIPS/eip-1057>.

[23] Jesse De Meulemeester, Luca Wilke, Thomas Eisenbarth, David Oswald, Ingrid Verbauwhede, and Jo Van Bulck. BadRAM: Practical memory aliasing attacks on trusted execution environments. In *2025 IEEE* Symposium on Security and Privacy (SP), pages 4117-4135. IEEE, 2025. doi: 10.1109/SP61157.2025.00104. URL <https://badram.eu>.

[24] Jesse De Meulemeester, David F. Oswald, Ingrid Verbauwhede, and Jo Van Bulck. Battering RAM: Low-cost interposer attacks on confidential computing via dynamic memory aliasing. In *2026 IEEE* Symposium on Security and Privacy (SP). IEEE, 2026. doi: 10.1109/SP63933.2026.00052. URL <https://batteringram.eu>.

[25] DeepSeek-AI. DeepSeek-V3 technical report, December 2024. URL <https://arxiv.org/abs/2412.19437>.

[26] Arthur Douillard, Keith Rush, Yani Donchev, Zachary Charles, Nova Fallen, Ayush Dubey, Ionel Gog, Josef Dean, Blake Woodworth, Zachary Garrett, Nate Keating, Jenny Bishop, Henry Prior, Edouard Yvinec, Arthur Szlam, Marc'Aurelio Ranzato, and Jeff Dean. Decoupled DiLoCo for resilient distributed pre-training, April 2026. URL <https://arxiv.org/abs/2604.21428>.

[27] Michael Dubrovsky, Marshall Ball, and Bogdan Penkovsky. Optical proof of work, 2019. URL <https://arxiv.org/abs/1911.05193>.

[28] Jean-Guillaume Dumas, Clément Pernet, and Alexandre Sedoglavic. A non-commutative algorithm for multiplying $4 \times 4$ matrices using 48 non-complex multiplications, 2025. URL <https://arxiv.org/abs/2506.13242>.

[29] Cynthia Dwork and Moni Naor. Pricing via processing or combatting junk mail. In *Advances in Cryptology - CRYPTO*' 92, volume 740 of *Lecture Notes in Computer Science*, pages 139-147. Springer, 1993. doi: 10.1007/3-540-48071-4_10.

[30] Stefan Dziembowski, Sebastian Faust, Vladimir Kolmogorov, and Krzysztof Pietrzak. Proofs of space. In *Advances in Cryptology - CRYPTO* 2015, Lecture Notes in Computer Science, pages 585-605. Springer, 2015. doi: 10.1007/978-3-662-48000-7_29. URL <https://eprint.iacr.org/2013/796>.

[31] European Parliament and Council of the European Union. Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). Official Journal of the European Union, OJ L, 2024/1689, 12 July 2024 (Article 51(2), $10^{25}$ FLOP threshold), 2024. URL <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>.

[32] Executive Office of the President. Executive Order 14110: Safe, secure, and trustworthy development and use of artificial intelligence. Federal Register, Vol. 88, No. 210, pp. 75191-75226 (issued 30 October 2023; revoked January 2025), 2023. URL <https://www.federalregister.gov/documents/2023/11/01/2023-24283/safe-secure-and-trustworthy-development-and-use-of-artificial-intelligence>.

[33] Congyu Fang, Hengrui Jia, Anvith Thudi, Mohammad Yaghini, Christopher A. Choquette-Choo, Natalie Dullerud, Varun Chandrasekaran, and Nicolas Papernot. Proof-of-learning is currently more broken than you think. In *2023 IEEE* 8th European Symposium on Security and Privacy (EuroS&P), pages 797-816. IEEE, 2023. doi: 10.1109/EuroSP57164.2023.00052.

[34] Matthias Fitzi, Aggelos Kiayias, Giorgos Panagiotakos, and Alexander Russell. Ofelimos: Combinatorial optimization via proof-of-useful-work. In *Advances in Cryptology - CRYPTO* 2022, Lecture Notes in Computer Science, pages 339-369. Springer, 2022. doi: 10.1007/978-3-031-15979-4_12. URL <https://eprint.iacr.org/2021/1379>.

[35] Rūsiņš Freivalds. Fast probabilistic algorithms. In *Mathematical Foundations of Computer Science 1979 (MFCS* '79), Lecture Notes in Computer Science, pages 57-69. Springer, 1979. doi: 10.1007/3-540-09526-8_5.

[36] Yanni Georghiades, Steven Flolid, and Sriram Vishwanath. HashCore: Proof-of-work functions for general purpose processors, 2019. URL <https://arxiv.org/abs/1902.00112>.

[37] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The Llama 3 herd of models, July 2024. URL <https://arxiv.org/abs/2407.21783>.

[38] Lennart Heim and Leonie Koessler. Training compute thresholds: Features and functions in AI regulation, May 2024. URL <https://arxiv.org/abs/2405.10799>.

[39] Felix Hoffmann. Challenges of proof-of-useful-work (PoUW). In *2022 IEEE* 1st Global Emerging Technology Blockchain Forum: Blockchain & Beyond (iGETblockchain), pages 1-5. IEEE, 2022. doi: 10.1109/iGETblockchain56591.2022.10087185.

[40] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. In *Advances in Neural Information Processing Systems (NeurIPS*), volume 35, pages 30016-30030, 2022. URL <https://arxiv.org/abs/2203.15556>.

[41] Jianyu Huang, Chenhan D. Yu, and Robert A. van de Geijn. Implementing Strassen's algorithm with CUTLASS on NVIDIA Volta GPUs, 2018. URL <https://arxiv.org/abs/1808.07984>.

[42] International Atomic Energy Agency. The Structure and Content of Agreements Between the Agency and States Required in Connection with the Treaty on the Non-Proliferation of Nuclear Weapons. IAEA Information Circular INFCIRC/153 (Corrected), June 1972. URL <https://www.iaea.org/Publications/Documents/Infcircs/Others/infcirc153.pdf>.

[43] International Atomic Energy Agency. Model Protocol Additional to the Agreement(s) Between State(s) and the International Atomic Energy Agency for the Application of Safeguards. IAEA Information Circular INFCIRC/540 (Corrected), September 1997. URL <https://www.iaea.org/Publications/Documents/Infcircs/1997/infcirc540c.pdf>.

[44] Hengrui Jia, Mohammad Yaghini, Christopher A. Choquette-Choo, Natalie Dullerud, Anvith Thudi, Varun Chandrasekaran, and Nicolas Papernot. Proof-of-learning: Definitions and practice. In *2021 IEEE* Symposium on Security and Privacy (SP), pages 1039-1056. IEEE, 2021. doi: 10.1109/SP40001.2021.00106.

[45] Daniel Kang, Tatsunori Hashimoto, Ion Stoica, and Yi Sun. Scaling up trustless DNN inference with zero-knowledge proofs, 2022. URL <https://arxiv.org/abs/2210.08674>.

[46] Tom Kimpson. Verifying declared AI workloads from GPU supply current, November 2026. URL <https://arxiv.org/abs/2611.29982>.

[47] Daniel Kokotajlo et al. AI 2040: Plan A. AI Futures Project, July 2026. URL <https://blog.aifutures.org/p/ai-2040-plan-a>.

[48] Ilan Komargodski and Omri Weinstein. Proofs of useful work from arbitrary matrix multiplication, 2025. URL <https://arxiv.org/abs/2504.09971>. Version 4 (updated November 2025); IACR Cryptology ePrint Archive, Paper 2025/685. Earlier versions (v1-v3) also list Itamar Schen.

[49] Zhifeng Kong, Amrita Roy Chowdhury, and Kamalika Chaudhuri. Forgeability and membership inference attacks. In *Proceedings of the 15th ACM* Workshop on Artificial Intelligence and Security (AISec '22), pages 25-31. ACM, 2022. doi: 10.1145/3560830.3563731.

[50] Zhifeng Kong, Amrita Roy Chowdhury, and Kamalika Chaudhuri. Can membership inferencing be refuted?, 2023. URL <https://arxiv.org/abs/2303.03648>.

[51] Ondřej Kubů. Proof of useful work for verifying AI treaties. Personal research essay, also cross-posted on Substack, LessWrong, and the EA Forum, October 2026. URL <https://ondrejkubu.github.io/writing/pouw-verification.html>. Published 9 October 2026.

[52] Gabriel Kulp, Daniel Gonzales, Everett Smith, Lennart Heim, Prateek Puri, Michael J. D. Vermeer, and Zev Winkelman. Hardware-enabled governance mechanisms: Developing technical solutions to exempt items otherwise classified under export control classification numbers 3A090 and 4A090. Working Paper WR-A3056-1, RAND Corporation, January 2024. URL <https://www.rand.org/pubs/working_papers/WRA3056-1.html>.

[53] Ben Laurie, Adam Langley, and Emilia Kasper. Certificate Transparency. RFC 6962, Internet Engineering Task Force (IETF), June 2013. URL <https://datatracker.ietf.org/doc/html/rfc6962>.

[54] League of Entropy. drand: Distributed randomness beacon cryptography specification. drand Documentation (quicknet unchained BLS12-381 beacon), 2024. URL <https://drand.love/docs/cryptography/>.

[55] Seunghwa Lee, Hankyung Ko, Jihye Kim, and Hyunok Oh. vCNN: Verifiable convolutional neural network based on zk-SNARKs. *IEEE Transactions on Dependable and Secure Computing*, 21(4):4254-4270, 2024. doi: 10.1109/TDSC.2023.3348760. URL <https://eprint.iacr.org/2020/584>.

[56] Andrei Lihu, Jincheng Du, Igor Barjaktarevic, Patrick Gerzanics, and Mark Harvilla. A proof of useful work for artificial intelligence on the blockchain, 2020. URL <https://arxiv.org/abs/2001.09244>.

[57] Tianyi Liu, Xiang Xie, and Yupeng Zhang. zkCNN: Zero knowledge proofs for convolutional neural network predictions and accuracy. In *Proceedings of the 2021 ACM* SIGSAC Conference on Computer and Communications Security (CCS '21), pages 2968-2985. ACM, 2021. doi: 10.1145/3460120.3485379. URL <https://eprint.iacr.org/2021/673>.

[58] Weile Luo, Ruibo Fan, Zeyu Li, Dayou Du, Qiang Wang, and Xiaowen Chu. Benchmarking and dissecting the NVIDIA Hopper GPU architecture, 2024. URL <https://arxiv.org/abs/2402.13499>.

[59] Mohammad Mahmoody, Tal Moran, and Salil Vadhan. Publicly verifiable proofs of sequential work. In *Proceedings of the 4th Conference on Innovations in Theoretical Computer Science (ITCS* '13), pages 373-388. ACM, 2013. doi: 10.1145/2422436.2422479.

[60] Andrew Miller, Ahmed Kosba, Jonathan Katz, and Elaine Shi. Nonoutsourceable scratch-off puzzles to discourage Bitcoin mining coalitions. In *Proceedings of the 22nd ACM* SIGSAC Conference on Computer and Communications Security (CCS '15), pages 680-691. ACM, 2015. doi: 10.1145/2810103.2813621.

[61] Saleh K. Monfared, Fatemeh Ganji, Dan Holcomb, and Shahin Tajik. Timing and memory telemetry on GPUs for AI governance, February 2026. URL <https://arxiv.org/abs/2602.09369>.

[62] Fabian Monrose, Peter Wyckoff, and Aviel D. Rubin. Distributed execution with remote audit. In *Proceedings of the Network and Distributed System Security Symposium (NDSS* 1999), 1999. URL <https://www.ndss-symposium.org/ndss1999/distributed-execution-remote-audit/>.

[63] Kit Murdock, David Oswald, Flavio D. Garcia, Jo Van Bulck, Daniel Gruss, and Frank Piessens. Plundervolt: Software-based fault injection attacks against Intel SGX. In *2020 IEEE* Symposium on Security and Privacy (SP), pages 1466-1482. IEEE, 2020. doi: 10.1109/SP40000.2020.00057.

[64] Satoshi Nakamoto. Bitcoin: A peer-to-peer electronic cash system. Whitepaper, October 2008. URL <https://bitcoin.org/bitcoin.pdf>.

[65] National Institute of Standards and Technology. Secure Hash Standard (SHS). Federal Information Processing Standards Publication (FIPS PUB) 180-4, U.S. Department of Commerce, August 2015. URL <https://csrc.nist.gov/pubs/fips/180-4/upd1/final>.

[66] Rob Nertney. Confidential compute on NVIDIA Hopper H100. Technical Whitepaper WP-11459-001, v1.0, NVIDIA Corporation, July 2023. URL <https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/HCC-Whitepaper-v1.0.pdf>.

[67] Alexander Novikov, Ngân Vũ, Marvin Eisenberger, Emilien Dupont, Po-Sen Huang, Adam Zsolt Wagner, Sergey Shirobokov, Borislav Kozlovskii, Francisco J. R. Ruiz, Abbas Mehrabian, M. Pawan Kumar, Abigail See, Swarat Chaudhuri, George Holland, Alex Davies, Sebastian Nowozin, Pushmeet Kohli, and Matej Balog. AlphaEvolve: A coding agent for scientific and algorithmic discovery, 2025. URL <https://arxiv.org/abs/2506.13131>.

[68] NVIDIA Corporation. NVIDIA H100 Tensor Core GPU architecture. Technical Whitepaper V1.04, NVIDIA Corporation, 2022. URL <https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c>.

[69] Jack Min Ong, Matthew Di Ferrante, Aaron Pazdera, Ryan Garner, Sami Jaghouar, Manveer Basra, Max Ryabinin, and Johannes Hagemann. TOPLOC: A locality sensitive hashing scheme for trustless verifiable inference, 2025. URL <https://arxiv.org/abs/2501.16007>.

[70] Organisation for the Prohibition of Chemical Weapons. Convention on the Prohibition of the Development, Production, Stockpiling and Use of Chemical Weapons and on Their Destruction (Chemical Weapons Convention). Opened for signature 13 January 1993, entered into force 29 April 1997; Annex on Implementation and Verification (Part X, Managed Access) and Confidentiality Annex, 1993. URL <https://www.opcw.org/chemical-weapons-convention>.

[71] Katsuhisa Ozaki, Takeshi Ogita, Shin'ichi Oishi, and Siegfried M. Rump. Error-free transformations of matrix multiplication by using fast routines of matrix multiplication and its applications. *Numerical Algorithms*, 59(1):95-118, 2012. doi: 10.1007/s11075-011-9478-1.

[72] Pearl Research Labs. Proof of useful work. Pearl Research Blog, 2026. URL <https://pearlresearch.ai/research/blog/proof-of-useful-work>.

[73] Pearl Research Team. Pearl floating point scheme specification. Whitepaper, Pearl Research Labs, September 2026. URL <https://pearlresearch.ai/Pearl_Whitepaper.pdf>.

[74] Pierre Peigné, Ky Nguyen, and Paul Wang. Proposals and challenges for zero-knowledge verification of frontier AI training, June 2026. URL <https://arxiv.org/abs/2606.05433>. Version 3 updated October 2026.

[75] Daniele Perito and Gene Tsudik. Secure code update for embedded devices via proofs of secure erasure. In *Computer Security - ESORICS* 2010, Lecture Notes in Computer Science, pages 643-662. Springer, 2010. doi: 10.1007/978-3-642-15497-3_39.

[76] James Petrie. Research priorities for AI compute verification. Forthcoming research agenda (draft of 31 August 2026), August 2026. URL <https://docs.google.com/document/d/1xnZpe_FwJyT50aQfA9bDDNddJmNUcT0fwyQ_PixXEQg/>.

[77] James Petrie and Onni Aarne. Technical options for flexible hardware-enabled guarantees, June 2025. URL <https://arxiv.org/abs/2506.03409>.

[78] James Petrie, Onni Aarne, Nora Ammann, and David Dalrymple. Flexible hardware-enabled guarantees for AI compute, June 2025. URL <https://arxiv.org/abs/2506.15093>.

[79] Robi Rahman and Sabiha Tajdari. Detecting hidden ML training with zero-overhead telemetry, June 2026. URL <https://arxiv.org/abs/2606.19262>. Technical AI Governance Research Workshop at ICML 2026.

[80] Roy Rinberg, Alex Allain, Alessandro Chiesa, Miranda Christ, Rahul Dalal, Giacomo Fenzi, Ben Mayer, and Guy Weissenberg. FlashProve: An open-source library for provable inference. Technical report, Anthropic, November 2026. URL <https://github.com/anthropics/FlashProve/blob/main/paper/paper.pdf>. Released 2 November 2026; code and Lean 4 formalization at <https://github.com/anthropics/FlashProve>; companion post at <https://www.anthropic.com/research/provable-inference>.

[81] Girish Sastry, Lennart Heim, Haydn Belfield, Markus Anderljung, Miles Brundage, Julian Hazell, Cullen O'Keefe, Gillian K. Hadfield, Richard Ngo, Konstantin Pilz, George Gor, Emma Bluemke, Sarah Shoker, Janet Egan, Robert F. Trager, Shahar Avin, Adrian Weller, Yoshua Bengio, and Diane Coyle. Computing power and the governance of artificial intelligence, February 2024. URL <https://arxiv.org/abs/2402.08797>.

[82] Aaron Scher and Lisa Thiergart. Mechanisms to verify international agreements about AI development, June 2025. URL <https://arxiv.org/abs/2506.15867>. Machine Intelligence Research Institute (MIRI).

[83] Jaime Sevilla, Lennart Heim, Anson Ho, Tamay Besiroglu, Marius Hobbhahn, and Pablo Villalobos. Compute trends across three eras of machine learning. In *2022 International Joint Conference on Neural Networks (IJCNN*), pages 1-8. IEEE, 2022. doi: 10.1109/IJCNN55064.2022.9891914.

[84] Yonadav Shavit. What does it take to catch a Chinchilla? verifying rules on large-scale neural network training via compute monitoring, March 2023. URL <https://arxiv.org/abs/2303.11341>.

[85] Ali Shoker. Sustainable blockchain through proof of exercise. In *2017 IEEE* 16th International Symposium on Network Computing and Applications (NCA), pages 1-9. IEEE, 2017. doi: 10.1109/NCA.2017.8171383.

[86] Tobin South, Alexander Camuto, Shrey Jain, Shayla Nguyen, Robert Mahari, Christian Paquin, Jason Morton, and Alex Pentland. Verifiable evaluations of machine learning models using zkSNARKs, 2024. URL <https://arxiv.org/abs/2402.02675>.

[87] Volker Strassen. Gaussian elimination is not optimal. *Numerische Mathematik*, 13(4):354-356, 1969. doi: 10.1007/BF02165411.

[88] Strategic Stability Alliance. Proofs of useful work for capacity accounting. AI Verification Tech Map, Mechanism R1, September 2026. URL <https://trustbutveri.fyi/mechanisms/proofs-of-useful-work/>.

[89] Haochen Sun, Jason Li, and Hongyang Zhang. zkLLM: Zero knowledge proofs for large language models. In *Proceedings of the 2024 ACM* SIGSAC Conference on Computer and Communications Security (CCS '24), pages 4405-4419. ACM, 2024. doi: 10.1145/3658644.3670334.

[90] Yifan Sun, Yuhang Li, Yue Zhang, Yuchen Jin, and Huan Zhang. SVIP: Towards verifiable inference of open-source large language models, 2024. URL <https://arxiv.org/abs/2410.22307>.

[91] Anvith Thudi, Hengrui Jia, Ilia Shumailov, and Nicolas Papernot. On the necessity of auditable algorithmic definitions for machine unlearning. In *31st USENIX* Security Symposium (USENIX Security 22), pages 4007-4022. USENIX Association, 2022. URL <https://www.usenix.org/conference/usenixsecurity22/presentation/thudi>.

[92] United Nations General Assembly. Comprehensive Nuclear-Test-Ban Treaty (CTBT). Adopted 10 September 1996, A/RES/50/245; Protocol Part I (International Monitoring System) and Part II (On-Site Inspections), 1996. URL <https://www.ctbto.org/our-work/verification-regime>.

[93] United States of America and Russian Federation. Treaty Between the United States of America and the Russian Federation on Measures for the Further Reduction and Limitation of Strategic Offensive Arms (New START). Signed 8 April 2010, entered into force 5 February 2011, 2010. URL <https://www.state.gov/strategic-arms-control-and-nonproliferation/>.

[94] United States of America and Union of Soviet Socialist Republics. Treaty Between the United States of America and the Union of Soviet Socialist Republics on the Elimination of Their Intermediate-Range and Shorter-Range Missiles (INF Treaty). Signed 8 December 1987, entered into force 1 June 1988, 1987. URL <https://disarmament.unoda.org/>.

[95] Jo Van Bulck, Marina Minkin, Ofir Weisse, Daniel Genkin, Baris Kasikci, Frank Piessens, Mark Silberstein, Thomas F. Wenisch, Yuval Yarom, and Raoul Strackx. Foreshadow: Extracting the keys to the Intel SGX kingdom with transient out-of-order execution. In *27th USENIX* Security Symposium (USENIX Security 18), pages 991-1008. USENIX Association, 2018. URL <https://www.usenix.org/conference/usenixsecurity18/presentation/bulck>.

[96] Akash R. Wasil, Tom Reed, Jack William Miller, and Peter Barnett. Verification methods for international AI agreements, August 2024. URL <https://arxiv.org/abs/2408.16074>.

[97] Shmuel Winograd. On multiplication of $2 \times 2$ matrices. *Linear Algebra and its Applications*, 4(4):381-388, 1971. doi: 10.1016/0024-3795(71)90009-7.

[98] Rui Zhang, Jian Liu, Yuan Ding, Zhibo Wang, Qingbiao Wu, and Kui Ren. "Adversarial Examples" for proof-of-learning. In *2022 IEEE* Symposium on Security and Privacy (SP), pages 1408-1422. IEEE, 2022. doi: 10.1109/SP46214.2022.9833596.

[99] Lingchen Zhao, Qian Wang, Cong Wang, Qi Li, Chao Shen, and Bo Feng. VeriML: Enabling integrity assurances and fair payments for machine learning as a service. *IEEE Transactions on Parallel and Distributed Systems*, 32(10):2524-2540, 2021. doi: 10.1109/TPDS.2021.3068195.
