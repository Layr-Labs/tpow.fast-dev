# TPoW-v1 specification

**Status:** v1, frozen for the H100 and H200 leaderboards. This document is normative. Where it disagrees with code, this document wins and the code is a bug.
Reference implementations: Rust (`src/spec.rs`, `src/prg.rs`, `src/model.rs`), Python (`reference/tpow_ref.py`), CUDA host/device primitives (`solvers/<track>/tpow_device.cuh`).
Known-answer vectors: `tests/vectors/tpow-v1.json`, `tests/vectors/tpow-tiny.json`.

## 1. Overview

TPoW is a pseudorandom INT8 multilayer perceptron applied independently to input rows. Every weight, bias and input byte is derived from a 32-byte seed. Each layer computes an exact integer matrix product followed by a cheap nonlinear requantisation back to `int8`. Dense `int8 x int8 -> int32` GEMMs account for almost all of the work, matching the tensor-core arithmetic used in AI training and inference.

A solver outputs one 16-byte digest per unit (`m` consecutive rows). A verifier can recompute any unit independently on a CPU.

## 2. Parameters

| Symbol | Name | tpow-v1 | tpow-tiny (tests only) |
|---|---|---:|---:|
| `d` | hidden width | 4096 | 256 |
| `L` | hidden layers (`d x d`) | 4 | 2 |
| `e` | input row bytes (embed in-width) | 64 | 64 |
| `h` | head width (output bytes per row) | 32 | 32 |
| `m` | rows per unit | 16 | 4 |
| `L + 2` | total layers | 6 | 4 |
| `ops_row` | canonical int8 ops per row | 135,004,160 | 311,296 |
| `ops_unit` | canonical int8 ops per unit | 2,160,066,560 | 1,245,184 |
| `U_max` | valid unit limit (`u < U_max`) | `2^59` | `2^61` |

Layers are indexed by `l` in `{0, 1, ..., L + 1}`. Layer `l` has shape `(out_l, in_l)`:

* `l = 0` (embed): `(d, e)`
* `1 <= l <= L` (hidden): `(d, d)`
* `l = L + 1` (head): `(h, d)`

Canonical work per row counts one multiply-accumulate as 2 operations:

```
ops_row  = 2 * (d*e + L*d*d + h*d)
ops_unit = m * ops_row
```

For any parameter set (including non-ranked test instances), valid parameters satisfy:

* `d, e, h, m > 0`, with `e` a multiple of 32 (so every row starts on a 32-byte PRG block boundary), `d` and `e` multiples of 64, and `h` a multiple of 16;
* `max(e, d) < 2^17` (`131,072`), guaranteeing `|c| <= max(e, d) * 128^2 < 2^31` so every accumulator fits strictly in signed 32-bit two's complement without overflow (for `tpow-v1`, `|c| <= 4096 * 16,384 = 2^26`);
* `L + 2 <= 2^24`, so every layer index `l` fits in the low 24 bits of a 32-bit stream identifier without altering its high tag byte.

## 3. Notation and primitives

Closed integer ranges are written `a <= i <= b` or `{a, ..., b}`. Half-open byte slices are written `B[a..b)`, denoting the `b - a` bytes at offsets `a, a + 1, ..., b - 1`. Concatenation of byte sequences is `||`, and `|` is bitwise OR.

Unless stated otherwise, multi-byte integers are little-endian:

* `le32(x)` and `le64(x)` encode unsigned 32-bit and 64-bit integers in 4 and 8 little-endian bytes.
* `le_u32(B)` decodes 4 little-endian bytes into an unsigned 32-bit integer.
* `int8(v)` reinterprets a byte `v` in `{0, ..., 255}` as two's complement: `v` if `v < 128`, else `v - 256`.
* `byte(x)` encodes `x` in `[-128, 127]` as `x mod 256` in `{0, ..., 255}`.
* `u32(c)` reinterprets signed `c` in `[-2^31, 2^31 - 1]` as `c mod 2^32` in `{0, ..., 2^32 - 1}`.
* `H(M)` is SHA-256 (FIPS 180-4), outputting 32 bytes in standard big-endian word order (most-significant byte first within each 32-bit state word).

All 8-byte ASCII domain tags under `"tpow/v1*"` are disjoint:

| Tag | ASCII | Role |
|---|---|---|
| PRG block | `"tpow/v1P"` | Normative stream generator (§3.1) |
| Unit digest | `"tpow/v1D"` | Normative unit commitment (§5) |
| Trial seed | `"tpow/v1S"` | Reserved for harness per-trial seed derivation (`docs/HARNESS.md` §4) |

### 3.1 PRG

For a 32-byte `seed`, 32-bit `stream` identifier and 64-bit counter `ctr` (`0 <= ctr < 2^64`):

```
block(seed, stream, ctr) = H("tpow/v1P" || seed || le32(stream) || le64(ctr))
```

The message is 52 bytes, so every 32-byte block costs one SHA-256 compression and allows direct random access. The stream `S(seed, stream)` is `block(seed, stream, 0) || block(seed, stream, 1) || ...`, so byte `i` (`0 <= i < 32 * 2^64`) is `block(seed, stream, floor(i / 32))[i mod 32]`.

Stream identifiers (32-bit, with `0 <= l < 2^24`):

| Stream | Identifier |
|---|---|
| Weights of layer `l` | `0x57000000 | l` (`'W' << 24`) |
| Biases of layer `l` | `0x42000000 | l` (`'B' << 24`) |
| Input rows | `0x58000000` (`'X' << 24`) |

### 3.2 Requantisation

Let `K = 0x9E3779B1` (`2,654,435,761`). For an exact `int32` accumulator `c` and `u32` bias `b`:

```
q(c, b) = int8( ( ((u32(c) + b) * 0x9E3779B1) mod 2^32 ) >> 24 )
```

Addition and multiplication are modulo `2^32`, and `>> 24` is a logical right shift returning the top byte in `{0, ..., 255}`. Spot values: `q(0, 0) = 0`, `q(1, 0) = q(0, 1) = -98` (`0x9E`), and `q(-1, 0) = 97` (`0x61`).

## 4. Model generation (per seed)

For each layer `l` with `0 <= l <= L + 1`:

* Row-major weights: `W_l[j][k] = int8( S(seed, 0x57000000 | l)[j * in_l + k] )` for `0 <= j < out_l` and `0 <= k < in_l`.
* Per-output biases: `b_l[j] = le_u32( S(seed, 0x42000000 | l)[4j .. 4j + 4) )` for `0 <= j < out_l`.

For `tpow-v1`, weights occupy `67,502,080` bytes (`64.375 MiB`, `2,109,440` PRG blocks across the 6 layers) and biases occupy `82,048` bytes (`2,564` PRG blocks).

## 5. Rows, units and digests

Global row `g` (`g >= 0`) has input vector `x_0` of length `e`:

```
x_0[k] = int8( S(seed, 0x58000000)[g*e + k] )    for 0 <= k < e
```

Because `e` is a multiple of 32, row `g` begins at PRG block `g * (e / 32)` and spans `e / 32` blocks (2 blocks for `tpow-v1`).

Row evaluation maps `x_0` to head output `y_g = x_{L+2}` (`h` signed bytes):

```
for l = 0, 1, ..., L + 1:
    for j = 0, 1, ..., out_l - 1:
        c_j        = sum_{k = 0}^{in_l - 1} W_l[j][k] * x_l[k]   (exact integer; |c_j| < 2^31)
        x_{l+1}[j] = q(c_j, b_l[j])
y_g = x_{L+2}
```

Unit `u` groups the `m` consecutive rows `g = u * m + r` for `0 <= r < m`. Let `B_u = m * (e / 32)` be the number of PRG blocks per unit (`32` for `tpow-v1`, `8` for `tpow-tiny`). Valid units satisfy:

```
0 <= u < U_max,    where U_max = floor(2^64 / B_u)
```

For `tpow-v1`, `U_max = 2^59` (`576,460,752,303,423,488`). Every PRG block index `u * B_u + t` (`0 <= t < B_u`) then fits inside the unsigned 64-bit counter. Units with `u >= U_max` are invalid and implementations must reject them; without this bound, `le64(ctr)` wraps modulo `2^64` and unit `u` aliases the inputs of `u - U_max`.

Let `enc(y_g)` be the `h`-byte sequence `byte(y_g[0]) || ... || byte(y_g[h - 1])`. The 16-byte digest of unit `u` is:

```
D_u = H("tpow/v1D" || seed || le64(u) || enc(y_{u*m}) || enc(y_{u*m+1}) || ... || enc(y_{u*m+m-1}))[0..16)
```

The hashed message has length `48 + m * h` bytes. For `tpow-v1`, that is `560` bytes (`9` SHA-256 compressions per unit).

## 6. Challenge task

Given `(seed, first_unit, n)` with `first_unit + n <= U_max` under exact integer addition (no 64-bit wrap), a solver outputs `D_{first_unit} || D_{first_unit + 1} || ... || D_{first_unit + n - 1}` (`16n` bytes) in increasing unit order. Implementations must reject any range that exceeds `U_max`.

In the ranked benchmark, conformance uses `first_unit = 0` and timed trials draw `first_unit` uniformly below `2^40` with `n = 2^22`. Timing, sampling, resource limits and scoring are specified in `docs/HARNESS.md`. The function itself has no prover-chosen parameters.

## 7. Known-answer checks (informative)

Full known-answer vectors for the reference seed `00010203...1f` live in `tests/vectors/tpow-v1.json` and `tests/vectors/tpow-tiny.json`, including per-layer PRG blocks, intermediate activations and high unit indices (`2^32 + 5`, `2^40`) that catch 32-bit truncation in unit, row or counter arithmetic. For `tpow-v1`:

* `D_0 = 76940d52e4c2dee62232ba4f782491b6`
* `D_{2^40} = ed42cc1266050c5ae1f5157b816645d6`

## 8. Design rationale (informative)

Integer accumulation is exact because `|c| <= 4096 * 128 * 128 = 2^26 < 2^31`. Tensor-core `.s32` accumulation never overflows and produces bit-identical results regardless of summation order or tile schedule, avoiding the tolerances required by floating-point verifiers.

Using the full 256-value `int8` alphabet blocks Strassen and Winograd style bilinear algorithms on Hopper. Sums and differences of uniform `int8` operands need 9 bits and overflow any 256-value window with exact probability `1/4`, so splitting operands into `int8` parts costs at least `2.50x` dense (or `1.69x` even with optimistic 2:4-sparse correction passes). On Hopper, FP8 runs at the same peak rate as INT8 and requires 3 GEMMs via balanced base-16 Karatsuba (with inadequate ~14-bit internal accumulation), BF16 runs at half rate, and neither INT4 nor binary `wgmma` exists. Native dense INT8 is therefore the fastest exact path on `sm_90a`. Other GPU generations require their own emulation check (`docs/RESEARCH.md` §6.2).

Every single bit of `c` and `b` affects `q(c, b)` deterministically. Flipping bit `k` of `c` shifts `v = (c + b) mod 2^32` by `+-2^k`, changing `K * v mod 2^32` by `+-Delta_k` where `Delta_k = (K * 2^k) mod 2^32`. Because the lower 24 bits contribute a carry in `{0, 1}` into the top byte, `q` is guaranteed to change for every `(c, b)` if and only if `(Delta_k >> 24)` is neither `0x00` nor `0xFF`. For `K = 0x9E3779B1` (the prime `2,654,435,761 = floor(2^32 / phi) - 8`), those 32 top bytes span `[0x10, 0xF3]`, so single-bit changes alter `q` with probability 1 across all `2^64` pairs `(c, b)`. Narrow power-of-two accumulators and approximate GEMMs therefore fail. At the same time, `q` is not a random oracle of `c`: `K / 2^32` has continued-fraction convergents (`10,946`, `50,549`, `364,789`, `2,604,072`) along which `q(c + P, b) = q(c, b)` with high probability (`99.93%` for `P = 50,549`). Exploiting those offsets still requires computing exact integer residues modulo non-power-of-two `P` from 8-bit operands (`docs/SECURITY-REVIEW.md` §3.3). The seeded per-column bias removes the zero fixed point and keeps activations statistically indistinguishable from uniform `int8`, preventing sparsity tricks.

Because `q` truncates modulo `2^32` nonlinearly after every layer, adjacent weight matrices cannot be collapsed into `W_{l+1} W_l`. Dense GEMM work is data-oblivious (input choice cannot reduce operation counts, though toggle activity affects power draw; see `docs/HARNESS.md`).

The 4 hidden `4096 x 4096` layers account for `99.42%` of `ops_row` (`67,108,864 / 67,502,080`; embed is `0.39%` and head is `0.19%`). With 64-byte inputs (2 PRG blocks per row) and 32-byte head outputs, hashing costs `41.5` SHA-256 compressions per unit (`32` for `x_0`, `9` for `D_u`, `0.50` amortised for weights and biases over `2^22` units), roughly `0.2%` of H100 SHA-256 capacity at peak GEMM rate.

Grouping 16 independent rows into a `2.16 GOP` unit lets a CPU verifier spot-check arbitrary units (~10 ms per unit on AVX-512 VNNI cores) while amplifying even tiny per-activation kernel bugs across `328,192` activations per unit (`docs/RESEARCH.md` §7).
