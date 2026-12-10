#!/usr/bin/env python3
"""Cost model for exact algorithmic shortcuts against TPoW-v1 on Hopper (sm_90a)
and cross-architecture exact emulation analysis (Hopper, Blackwell B200, B300).

    python3 -I security/analysis/shortcut_cost_model.py

Unit of cost in sections 1-3: one dense INT8 tensor-core GEMM of the given block
size at the Hopper datasheet rate (1,979 TOPS). The baseline for one 2x2 block
level is 8 such GEMMs. Hopper rates used: INT8 dense 1x, INT8 2:4-sparse 2x
(A operand only), FP8 dense 1x, BF16/FP16 0.5x, no INT4/FP4/binary wgmma path.
Section 6 costs Strassen modulo small coprime moduli and derives the bound on the
accumulator width from the audit; section 7 is the HBM budget per output activation.
"""
import math
from statistics import NormalDist

import numpy as np

rng = np.random.default_rng(7)
N = 1 << 22
a = rng.integers(-128, 128, N)
b = rng.integers(-128, 128, N)


def split9(v):
    """v in [-256, 254] -> lo in [-128,127], hi in {-1,0,1}, v = lo + 256*hi."""
    hi = np.floor_divide(v + 128, 256)
    lo = v - 256 * hi
    assert lo.min() >= -128 and lo.max() <= 127
    return lo, hi


def e4m3_values():
    """Exact set of finite OCP FP8 E4M3FN values."""
    vals = set()
    for s in (0, 1):
        for exp in range(16):
            for mant in range(8):
                if exp == 15 and mant == 7:
                    continue  # NaN
                v = (mant / 8.0) * (2.0 ** -6) if exp == 0 else (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
                vals.add(-v if s else v)
    return vals


def e2m1_scaled2_ints():
    """Exact set of NVFP4 (E2M1) values multiplied by 2 (integers in [-12, 12])."""
    vals = set()
    for s in (0, 1):
        for exp in range(4):
            for mant in range(2):
                v = (mant / 2.0) if exp == 0 else (1.0 + mant / 2.0) * (2.0 ** (exp - 1))
                vals.add(int(round(-2 * v if s else 2 * v)))
    return sorted(vals)


def verify_fp8_karatsuba():
    """Exhaustively verify balanced base-16 Karatsuba over all 65,536 int8 x int8 pairs."""
    e4m3 = e4m3_values()
    x = np.arange(-128, 128, dtype=np.int64)
    hi = np.floor_divide(x + 8, 16)
    lo = x - 16 * hi
    mid = hi + lo
    assert all(float(v) in e4m3 for v in hi)
    assert all(float(v) in e4m3 for v in lo)
    assert all(float(v) in e4m3 for v in mid)
    A, B = np.meshgrid(x, x)
    ha = np.floor_divide(A + 8, 16)
    la = A - 16 * ha
    hb = np.floor_divide(B + 8, 16)
    lb = B - 16 * hb
    p1 = ha * hb
    p2 = la * lb
    p3 = (ha + la) * (hb + lb)
    assert np.array_equal(256 * p1 + 16 * (p3 - p1 - p2) + p2, A * B)
    return int(hi.min()), int(hi.max()), int(lo.min()), int(lo.max()), int(mid.min()), int(mid.max()), int(np.abs(p3).max())


def check_nvfp4_decompositions():
    """Check exact E2M1*2 decompositions for [-16, 15] (2 digits) and [-128, 127] (3 digits)."""
    s = set(e2m1_scaled2_ints())
    target_v2 = list(range(-16, 16))
    bases_karatsuba = []
    bases_naive = []
    for base in range(2, 17):
        if all(any((x - hi * base) in s for hi in s) for x in target_v2):
            bases_naive.append(base)
        if all(any(((x - hi * base) in s and (hi + (x - hi * base)) in s) for hi in s) for x in target_v2):
            bases_karatsuba.append(base)
    # Verify mixed-radix 3-digit Karatsuba (d0 + 11*d1 + 39*d2) covers all 256 int8 values
    valid_triples = [
        (d0, d1, d2)
        for d0 in s for d1 in s for d2 in s
        if (d0 + d1) in s and (d0 + d2) in s and (d1 + d2) in s
    ]
    covered_11_39 = {d0 + 11 * d1 + 39 * d2 for d0, d1, d2 in valid_triples}
    assert all(x in covered_11_39 for x in range(-128, 128))
    return sorted(s), bases_naive, bases_karatsuba


K_MULT = 0x9E3779B1
MODULI = (256, 255, 253)  # pairwise coprime, and every centred residue fits int8
PROD = math.prod(MODULI)
P_ACT_TOL = 1.5e-9  # per-activation error rate at 0.05% unit error (audit_and_bounds.out, section 4)
ACTS_PER_UNIT = 16 * (5 * 4096 + 32)
AUDITED_UNITS = 7 * 1024  # random interior units audited over the 7 timed trials of a ranked run


def residue_strassen(A, B, m, depth):
    """A @ B mod m by `depth` Strassen levels. Every operand, sums included, is first
    reduced to its centred residue and must fit int8. Returns (residues, leaf GEMMs)."""
    def red(v):
        return (v + m // 2) % m - m // 2
    A, B = red(A), red(B)
    assert min(A.min(), B.min()) >= -128 and max(A.max(), B.max()) <= 127
    if depth == 0:
        return red(A @ B), 1
    h = A.shape[0] // 2
    a11, a12, a21, a22 = A[:h, :h], A[:h, h:], A[h:, :h], A[h:, h:]
    b11, b12, b21, b22 = B[:h, :h], B[:h, h:], B[h:, :h], B[h:, h:]
    sub = [residue_strassen(x, y, m, depth - 1) for x, y in (
        (a11 + a22, b11 + b22), (a21 + a22, b11), (a11, b12 - b22), (a22, b21 - b11),
        (a11 + a12, b22), (a21 - a11, b11 + b12), (a12 - a22, b21 + b22))]
    m1, m2, m3, m4, m5, m6, m7 = (r for r, _ in sub)
    C = np.block([[m1 + m4 - m5 + m7, m3 + m5], [m2 + m4, m1 - m2 + m3 + m6]])
    return red(C), sum(n for _, n in sub)


def crt_centred(residues):
    """The integer in [-PROD/2, PROD/2) with the given residues modulo MODULI."""
    x = sum(r * (PROD // m) * pow(PROD // m, -1, m) for r, m in zip(residues, MODULI)) % PROD
    return (x + PROD // 2) % PROD - PROD // 2


def flip_prob(delta_c):
    """Fraction of u32 biases b for which q(c + delta_c, b) != q(c, b): the top byte of
    K*v moves iff K*delta_c mod 2^32 carries into it."""
    d = (K_MULT * delta_c) % (1 << 32)
    return min(1.0, min(d, (1 << 32) - d) / (1 << 24))


def gauss_tail(z):
    """P[|N(0,1)| > z]."""
    return math.erfc(z / math.sqrt(2))


print("1. Operand sums leave int8 (Strassen / Winograd need A11+A22 etc.)")
for name, v in [("a+b", a + b), ("a-b", a - b)]:
    lo, hi = split9(v)
    dens = np.mean(hi != 0)
    g = (hi.reshape(-1, 4) != 0).sum(axis=1)
    viol = np.mean(g > 2)
    print(f"   {name}: range [{v.min()},{v.max()}], needs 9 bits; best int8 split v = lo + 256*hi")
    print(f"        hi in {{-1,0,1}}, density {dens:.3f} (exact 1/4 = 0.250); 2:4 violations: {viol:.3f} (exact 13/256 = 0.051)")
    h = np.bincount(v + 256, minlength=511)
    best = max(h[i:i + 256].sum() for i in range(0, 256)) / N
    print(f"        best any-offset 256-value window covers {best:.3f} -> overflow density >= {1 - best:.3f}")
dens = np.mean(split9(a + b)[1] != 0)

print("\n2. One level of Strassen (7 block products instead of 8), A = activations, B = W^T")
print("   Products with a sum on one side: M2,M3,M4,M5 (4). On both sides: M1,M6,M7 (3).")
print("   B-side sums are free to precompute (W is fixed for 2^26 rows), but are still 9-bit.")
one_dense, two_dense = 2, 4
one_sparse, two_sparse = 1 + 0.5, 1 + 3 * 0.5
for label, o, t in [("dense split", one_dense, two_dense),
                    ("hi parts on 2:4 sparse tensor cores (optimistic, violations free)", one_sparse, two_sparse)]:
    tot = 4 * o + 3 * t
    print(f"   {label:68s}: {tot:5.1f} GEMM-equiv vs 8  -> {tot / 8:.2f}x the work")
print("   Lower bound argument: any rank-r bilinear algorithm over Z for 2x2 blocks saves at")
print("   most 1 - r/8, and keeping either side unsummed forces rank 8 (no saving). The 7")
print("   lo*lo products alone cost 7; the 13 correction products each have density >= 0.25")
print("   and cost >= 0.5 on 2:4 sparse INT8 cores (>= 6.5 total). Deeper recursion widens")
print("   operands further. Scalar ternary corrections on CUDA cores (~0.25*MNK ops at")
print("   <= 1/16 tensor rate) cost >= 4 GEMM-equivalents each. Strassen is not profitable.")

hi_lo_bounds = verify_fp8_karatsuba()
crt_6 = 13 * 17 * 19 * 23 * 29 * 31
crt_7 = 11 * crt_6
print("\n3. Number-format decompositions and algorithmic methods on Hopper (sm_90a)")
print(f"   FP8 E4M3 balanced base-16 Karatsuba verified EXACT on all 65,536 int8xint8 pairs:")
print(f"     hi in [{hi_lo_bounds[0]},{hi_lo_bounds[1]}], lo in [{hi_lo_bounds[2]},{hi_lo_bounds[3]}], "
      f"hi+lo in [{hi_lo_bounds[4]},{hi_lo_bounds[5]}] (all exact in E4M3; max |mid prod| = {hi_lo_bounds[6]})")
rows = [
    ("FP8 E4M3 balanced base-16 Karatsuba: 3 GEMMs @1x (plus Hopper ~14-bit FP8 acc forces K-chunk <= 32-64)", 3.0),
    ("FP8 E4M3 naive 2-digit split (lo + 16*hi): 4 GEMMs @1x", 4.0),
    (f"FP8 E4M3 CRT/RNS (primes <= 31 in [-15,15]): 6 primes ({crt_6:,} > 2^26) or 7 ({crt_7:,} > 2^27) @1x", 6.0),
    ("FP16/BF16 (int8 exact; exact FP32 acc needs 4 K-chunks of 1024 so |c_chunk| <= 2^24): 1 GEMM @0.5x", 2.0),
    ("INT4 / FP4 / binary: no Hopper wgmma path (INT4 needs >=3-4 GEMMs; binary needs 64)", float("inf")),
    ("2:4 sparse INT8: dense W = W1 + W2, each 2:4 -> 2 GEMMs @2x", 1.0),
    ("Winograd-1968 inner product (x+w pairs): operand depends on (row,col) -> not a GEMM; CUDA cores", float("inf")),
    ("Four-Russians / fixed-W table (t=2 -> 65,536 entries/pair): HBM random gather << 591 ops/B ridge", float("inf")),
]
for desc, cost in rows:
    print(f"   {cost:5.2f}x  {desc}")

e2m1_s, v2_naive, v2_kara = check_nvfp4_decompositions()
print("\n4. Cross-architecture exact emulation (effective peak TOPS for tpow-v1, datasheet peaks)")
print("   Architecture         Native INT8   BF16 K-split   FP8 Karatsuba(3x)   NVFP4(>=6x)   Best exact path")
arch_rows = [
    ("H100/H200 (sm_90a)", 1979, 989, 1979 / 3, 0, "Native INT8 (1,979 TOPS)"),
    ("B200 (sm_100a)", 4500, 2250, 4500 / 3, 9000 / 6, "Native INT8 (~4,500 TOPS)"),
    ("B300 (sm_103a)", 170, 2500, 5000 / 3, 15000 / 6, "BF16/NVFP4 (~2,500 TOPS) -- DO NOT rank v1"),
]
for name, i8, bf16, fp8k, fp4, best in arch_rows:
    fp4_s = f"{fp4:10.0f}" if fp4 > 0 else "       n/a"
    print(f"   {name:20s} {i8:11.0f}   {bf16:12.0f}   {fp8k:17.0f}   {fp4_s}    {best}")

print("\n   NVFP4 (E2M1) check for future tpow-v2 design on Blackwell Ultra (B300, ~15 PFLOPS FP4 vs ~5 PFLOPS FP8):")
print(f"     E2M1 * 2 integers ({len(e2m1_s)} values): {e2m1_s}")
print(f"     Full int8 (256 values) with 2 E2M1 digits: max {len(e2m1_s)**2} < 256 -> IMPOSSIBLE (needs >= 3 digits)")
print("     Full int8 with 3 E2M1 digits: uniform-radix Karatsuba fails, but mixed-radix (d0 + 11*d1 + 39*d2)")
print("       covers all 256 int8 values in 6 NVFP4 GEMMs (verified above -> 1.5 POPS on B200, 2.5 POPS on B300)")
print(f"     Naive tpow-v2-fp8 alphabet [-16, 15]:")
print(f"       2-digit E2M1*2 naive (4 GEMMs) bases    : {v2_naive}")
print(f"       2-digit E2M1*2 Karatsuba (3 GEMMs) bases: {v2_kara}")
print("       -> 3 NVFP4 GEMMs @ 15 PFLOPS = 5.0 POPS, tying native B300 FP8! A B300 v2 must")
print("          target NVFP4 natively or pick an E4M3 integer alphabet that breaks 2-digit E2M1.")

print("\n5. Supplements beyond the tensor cores (not shortcuts: additional hardware)")
sms, clk = 132, 1.83e9
for lanes in (64, 128):
    t = sms * lanes * 4 * 2 * clk / 1e12
    print(f"   dp4a on CUDA cores, {lanes} lanes/SM/clk: {t:6.0f} TOPS theoretical = {100 * t / 1979:4.1f}% of tensor peak"
          " (shares issue slots, RF and the 700 W budget; realistic gain likely ~0)")
print("   Host CPU AMX (GPU-only tracks are budgeted at 2 cores; see finding H1 for the bypass):")
for cores, per in [(2, 4.0), (112, 4.0)]:
    print(f"     {cores:3d} cores x {per} TOPS/core (repo measurement, register-resident peak) = {cores * per:5.0f} TOPS"
          f" = {100 * cores * per / 1979:5.1f}% of H100 INT8 peak")

print("\n6. Residue (CRT) Strassen and the accumulator-width bound")
assert all(math.gcd(p, q) == 1 for i, p in enumerate(MODULI) for q in MODULI[i + 1:])
g = np.random.default_rng(11)
A64, B64 = g.integers(-128, 128, (64, 64)), g.integers(-128, 128, (64, 64))
res, leaves = zip(*(residue_strassen(A64, B64, m, 3) for m in MODULI))
assert leaves == (7 ** 3,) * 3 and np.array_equal(crt_centred(res), A64 @ B64)
ew2 = sum(v * v for v in range(-128, 128)) / 256  # E[w^2] for uniform int8; E[w] = -1/2
sigma = math.sqrt(4096 * (ew2 * ew2 - 1 / 16))  # std of c = sum of 4096 products w*x
assert PROD < 2 ** 27 < PROD * 251  # 3 moduli miss the 2^26 worst case; a 4th (251) covers it
print(f"   Moduli {' x '.join(map(str, MODULI))} = {PROD:,}: pairwise coprime, centred residues fit int8, so operand")
print("   sums wrap back into int8 at every level. Verified EXACT on a 64x64 int8 product: 3 Strassen")
print(f"   levels per modulus ({leaves[0]} leaf GEMMs each, 8-wide leaves), CRT of the three residues == A @ B.")
print(f"   Hidden-layer c: sigma = {sigma:,.0f} (uniform int8 model), entropy "
      f"{math.log2(sigma * math.sqrt(2 * math.pi * math.e)):.1f} bits. The moduli cover")
print(f"   |c| <= {PROD // 2:,} = {PROD / 2 / sigma:.1f} sigma (the 2^26 worst case needs a 4th modulus).")
print("   Cost in dense INT8 GEMM-equivalents, leaf GEMMs only (block additions, reductions, CRT free):")
print("     k   leaf width   3 moduli   2 moduli")
for k in range(10):
    print(f"     {k}   {4096 >> k:10d}   {3 * (7 / 8) ** k:7.2f}x   {2 * (7 / 8) ** k:7.2f}x")
even3 = min(k for k in range(13) if 3 * (7 / 8) ** k < 1)
even2 = min(k for k in range(13) if 2 * (7 / 8) ** k < 1)
assert (even3, 4096 >> even3, even2, 4096 >> even2) == (9, 8, 6, 64)
assert f"{3 * (7 / 8) ** 4:.2f}" == "1.76" and 4096 >> 4 == 256 and 4096 >> 7 == 32
print("   3 moduli: 1.76x at 256-wide leaves (k=4) and 1.18x at 32-wide leaves (k=7, the last size that")
print("   fills the K=32 of an INT8 wgmma m64nNk32 tile); first below 1x at k=9 (8-wide leaves, a quarter")
print(f"   of that K). Nine levels turn each operand byte into (7/4)^9 = {(7 / 4) ** 9:.0f} leaf-operand bytes per modulus.")
print("   2 moduli would break even at k=6 (64-wide leaves) but cannot pass the audit:")
low = np.arange(1 << 24, dtype=np.uint64) | (g.integers(0, 256, 1 << 24, dtype=np.uint64) << np.uint64(24))
for d in (1, (1 << 32) - 1):  # K*delta = +1 and -1: the smallest possible shift of K*v
    assert np.count_nonzero(((low + np.uint64(d)) & np.uint64(0xFFFFFFFF)) >> np.uint64(24) != low >> np.uint64(24)) == 1
assert K_MULT % 2 == 1 and flip_prob(1) >= 2 ** -24


def min_modulus(p_act):
    """Smallest P whose wraps keep the error rate at p_act even if each flips q with only 2^-24."""
    return 2 * sigma * NormalDist().inv_cdf(1 - p_act * 2 ** 24 / 2)


wrap_max = P_ACT_TOL * 2 ** 24
p_min = min_modulus(P_ACT_TOL)
pass_tol = math.exp(AUDITED_UNITS * ACTS_PER_UNIT * math.log1p(-P_ACT_TOL))  # P[all audited units exact]
p_half = -math.expm1(math.log(0.5) / (AUDITED_UNITS * ACTS_PER_UNIT))  # error rate that passes half of all runs
p2 = MODULI[0] * MODULI[1]
wrong2 = sum((gauss_tail((t - 0.5) * p2 / sigma) - gauss_tail((t + 0.5) * p2 / sigma)) * flip_prob(t * p2)
             for t in range(1, 400))
assert p2 < p_min <= PROD
print("     K is odd, so a c that is off by any D != 0 flips q for min(1, |K*D mod 2^32| / 2^24) of the")
print(f"     biases b, at least 2^-24 = {2 ** -24:.2e} (checked: a shift of +-1 moves the top byte for exactly")
print("     1 of the 2^24 low words). The audit tolerates a per-activation error rate of "
      f"{P_ACT_TOL:.1e}")
print(f"     (audit_and_bounds.out, section 4), so at most {100 * wrap_max:.2f}% of activations may wrap and any")
print(f"     modulus needs P >= {p_min / sigma:.2f} sigma = {p_min / 1e6:.2f}M (2^{math.log2(p_min):.1f}): as wide as c itself. A kernel at that rate still fails")
print(f"     {100 * (1 - pass_tol):.0f}% of ranked runs; passing half of them takes {p_half:.1e} and "
      f"P >= {min_modulus(p_half) / 1e6:.1f}M (2^{math.log2(min_modulus(p_half)):.1f}).")
print(f"     Two int8 moduli give P <= {p2:,} (2^{math.log2(p2):.1f}): {100 * gauss_tail(p2 / 2 / sigma):.0f}% of activations wrap "
      f"and {100 * wrong2:.0f}% get a wrong q.")
assert ((K_MULT << 22) & 0xFFFFFFFF) >> 24 not in (0x00, 0xFF) and gauss_tail(2 ** 22 / sigma) < 1e-30
drift = 0.5 * 128 * 4096  # |E[partial sum | x]| <= this; centred terms are bounded by 127.5 * 128
azuma = 2 * math.exp(-(2 ** 24 - drift) ** 2 / (2 * 4096 * (127.5 * 128) ** 2))
print(f"   Two's-complement width: 22 bits wrap {gauss_tail(2 ** 21 / sigma):.1e} of activations (a 2^22 wrap always flips q,")
print(f"   so that alone exceeds the tolerance); 23 bits wrap < 1e-30. FP32 sums are exact below 2^24 =")
print(f"   {2 ** 24 / sigma:.0f} sigma and P[a prefix sum reaches 2^24] <= {azuma:.0e} (Azuma-Hoeffding), so the 4-way K-split")
print("   of the BF16 row guards only the 2^26 worst case.")

print("\n7. HBM budget per output activation (lookup tables built from a fixed W)")
layer_ops = (1 << 26) * 2 * 4096 ** 2
budget = 3.35e12 * (layer_ops / 1979e12) / ((1 << 26) * 4096)
print(f"   One hidden layer over 2^26 rows = {layer_ops:.3e} ops = {layer_ops / 1979e12:.2f} s at 1,979 TOPS. HBM moves 3.35 TB/s,")
print(f"   so at most {budget:.1f} B per output activation (H200 at 4.8 TB/s: {budget * 4.8 / 3.35:.1f} B). This is the ridge")
print(f"   point per output: {2 * 4096:,} ops / {1979 / 3.35:.0f} ops/B.")
print("   A table indexed by t input bytes returns one int32 partial sum per output and group of t inputs:")
assert 256 ** 2 * 4096 * 4 == 1 << 30  # one input pair, all 4,096 outputs
for t, shift, unit, note in ((1, 30, "GiB", "one read per MAC: no work saved"),
                             (2, 40, "TiB", "1 GiB per input pair; HBM holds 80 GB")):
    table = (4096 // t) * 256 ** t * 4096 * 4  # bytes: input groups x index values x outputs x int32
    per_out = (4096 // t) * 4
    print(f"     t={t}: {table >> shift:2d} {unit} per layer, {4096 // t:,} reads = {per_out:6,} B per output = "
          f"{per_out / budget:5,.0f}x the budget ({note})")
print(f"   Inside the budget only for t >= {math.ceil(4 * 4096 / budget):,} input bytes per lookup.")
assert 256 ** 3 <= 50 * 2 ** 20 < 256 ** 4  # even one-byte entries: a 256^t table fits the 50 MiB L2 only for t <= 3
print("   Read from cache instead, a table must fit the 50 MiB L2: at most 256^3 entries, so t <= 3 and one read")
print("   replaces at most 3 MACs: fewer than one dp4a (4 MACs) on the same CUDA cores (section 5: <= 12.5% of peak).")
