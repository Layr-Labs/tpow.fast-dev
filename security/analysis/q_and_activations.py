#!/usr/bin/env python3
"""Statistical and algebraic analysis of the requantisation map q and TPoW-v1 activations.

    python3 -I security/analysis/q_and_activations.py [rows] [seed-hex]

Part A: exact single-bit sensitivity, continued-fraction lattice structure of K,
        approximate-accumulator tests, and unit-level survival under modular reduction.
Part B: a full-width tpow-v1 forward pass on `rows` rows (default 2048 = 128 units),
        validated bit-exactly against tests/vectors/tpow-v1.json first, then
        per-layer statistics of accumulators and activations.

The GEMMs use float64 BLAS. This is exact: |c| <= 4096 * 2^14 = 2^26 << 2^53.
"""
import hashlib
import json
import math
import os
import struct
import sys
import time
import numpy as np

K = 0x9E3779B1
M32 = 1 << 32
D, L, E, H, M = 4096, 4, 64, 32, 16
ACTS_PER_UNIT = M * (D + L * D + H)  # 328,192 activations per unit
rng = np.random.default_rng(1)


def q(v_u32):
    return (((v_u32.astype(np.uint64) * K) & 0xFFFFFFFF) >> 24).astype(np.uint8).view(np.int8)


def bdist(a, b):
    """Circular distance between bytes."""
    d = (a.astype(np.int16) - b.astype(np.int16)) & 0xFF
    return np.minimum(d, 256 - d)


def is_prime(n):
    if n < 2:
        return False
    for p in range(2, int(n ** 0.5) + 1):
        if n % p == 0:
            return False
    return True


def convergents(num, den):
    """Continued-fraction convergents of num / den."""
    a, b = num, den
    p0, p1 = 0, 1
    q0, q1 = 1, 0
    out = []
    while b:
        c = a // b
        a, b = b, a % b
        p0, p1 = p1, c * p1 + p0
        q0, q1 = q1, c * q1 + q0
        out.append((p1, q1))
    return out


def part_a():
    print("=" * 78)
    print("PART A: the map q in isolation (v = c + b mod 2^32, 2^22 random v)")
    phi_int = int(M32 / ((1 + math.sqrt(5)) / 2))
    print(f"K = 0x{K:08X} = {K:,} (prime={is_prime(K)}; floor(2^32/phi) = 0x{phi_int:08X}, diff = {phi_int - K})")

    v = rng.integers(0, M32, size=1 << 22, dtype=np.uint64)
    base = q(v)
    print("\nA1. Single-bit sensitivity: P[q(v) != q(v xor 2^k)]  (ideal random byte: 0.996)")
    row = []
    for k in range(32):
        p = np.mean(base != q(v ^ (1 << k)))
        row.append(f"{k:2d}:{p:.3f}")
    for i in range(0, 32, 8):
        print("   " + "  ".join(row[i:i + 8]))
    tops = [((K << k) & 0xFFFFFFFF) >> 24 for k in range(32)]
    print("   top byte of K*2^k mod 2^32 per bit:", " ".join(f"{t:02x}" for t in tops))
    # Flipping bit k of c (or b, or v) shifts v by +-2^k, shifting K*v by +-Delta_k.
    # Because the lower-24-bit addition produces a carry in {0, 1}, the top byte is
    # guaranteed to change for EVERY (c, b) iff (Delta_k >> 24) not in {0x00, 0xFF}.
    assert 0x00 not in tops and 0xFF not in tops
    print(f"   exact proof: all 32 top bytes lie in [0x{min(tops):02x}, 0x{max(tops):02x}] (excludes 0x00 and 0xFF),")
    print("   so P[q(c ^ 2^k, b) != q(c, b)] = 1 deterministically over all 2^64 (c, b) pairs.")

    # Check single-bit flip of any weight W[j][k] (delta c = +-2^r * x, r in 0..7, |x| in 1..128)
    best_w = (M32, 0, 0, 0)
    for r in range(8):
        for x in range(1, 129):
            d = (1 << r) * x
            rem = (K * d) % M32
            srem = min(rem, M32 - rem)
            if srem < best_w[0]:
                best_w = (srem, r, x, d)
    print(f"   single weight/input bit flip (delta c = +-2^r * x, |x|<=128): smallest |K*D mod 2^32|")
    print(f"   is {best_w[0]:,} (2^{math.log2(best_w[0]):.2f} at r={best_w[1]}, x={best_w[2]}, D={best_w[3]}), "
          f"far above small lattice residues.")

    print("\nA2. Additive lattice structure of K / 2^32:")
    print("    Continued-fraction convergents with |K*P mod 2^32| < 2^20 (up to |c| <= 2^26):")
    for _, P in convergents(K, M32):
        if 1000 < P < (1 << 26):
            rem = (K * P) % M32
            srem = rem if rem < (1 << 31) else rem - M32
            if abs(srem) < (1 << 20):
                print(f"    P={P:10d}  K*P mod 2^32 = {srem:+9d} (|.| = 2^{math.log2(abs(srem)):5.2f})  "
                      f"P[q(v+P)==q(v)] ~ {1 - abs(srem) / (1 << 24):.6f}")
    print("\n    Smallest |K*D mod 2^32| for offsets D < 2^16 (mean circular byte dist; random ~64.0):")
    best = []
    for d in range(1, 1 << 16):
        t = (K * d) & 0xFFFFFFFF
        t = min(t, M32 - t)
        best.append((t, d))
    best.sort()
    for t, d in best[:6]:
        vs = v[:1 << 20]
        dist = bdist(q(vs), q((vs + d) & 0xFFFFFFFF))
        print(f"    D={d:6d}  |K*D mod 2^32| = 2^{np.log2(t):5.2f}  mean dist {dist.mean():6.2f}  "
              f"P[equal] {np.mean(dist == 0):.3f}  P[dist<=1] {np.mean(dist <= 1):.3f}")
    print("    -> K matches 2^32/phi through the first 21 Fibonacci convergents (up to 10946),")
    print("       then diverges into rational convergents 50549, 364789, 2604072. q is nearly")
    print("       invariant along that 2-D lattice, but only for EXACT integer offsets on it.")

    print("\nA3. Approximate accumulators are useless: P[q(c+err)=q(c)] for err ~ N(0, s^2)")
    for s in [0.5, 1, 4, 64, 4096]:
        err = np.rint(rng.normal(0, s, size=v.size)).astype(np.int64)
        v2 = ((v.astype(np.int64) + err) & 0xFFFFFFFF).astype(np.uint64)
        p_eq = np.mean(base == q(v2))
        p_err0 = np.mean(err == 0)
        print(f"    sigma={s:6g}: P[same byte] = {p_eq:.4f}   (P[err==0] = {p_err0:.4f}, 1/256 = 0.0039)")


def part_a4():
    print("\nA4. Does the lattice give a shortcut? Evaluating q(c mod P, b) at hidden-layer")
    print(f"    magnitudes (c ~ N(0, 349500^2), 2^22 samples; {ACTS_PER_UNIT:,} activations/unit):")
    c = np.rint(rng.normal(0, 349500, size=1 << 22)).astype(np.int64)
    b = rng.integers(0, M32, size=c.size, dtype=np.uint64)
    full = q(((c & 0xFFFFFFFF).astype(np.uint64) + b) & 0xFFFFFFFF)
    for P, rem in ((50549, 11547), (364789, 1637), (2604072, 88)):
        r_u = c % P
        red_u = q((r_u.astype(np.uint64) + b) & 0xFFFFFFFF)
        r_c = ((c + P // 2) % P) - P // 2
        red_c = q((((r_c & 0xFFFFFFFF).astype(np.uint64)) + b) & 0xFFFFFFFF)
        pe_u = float(np.mean(full != red_u))
        pe_c = float(np.mean(full != red_c))
        # Analytical centered error rate under c ~ N(0, 349500^2) out to 10 sigma
        t_max = max(10, int(10 * 349500.0 / P) + 2)
        pe_anal = sum(
            (math.erfc((t - 0.5) * P / (349500.0 * math.sqrt(2)))
             - math.erfc((t + 0.5) * P / (349500.0 * math.sqrt(2)))) * min(1.0, t * rem / (1 << 24))
            for t in range(1, t_max)
        )
        f_unit = -math.expm1(ACTS_PER_UNIT * math.log1p(-pe_anal))
        print(f"    P={P:7d} ({math.log2(P):4.1f} bits): emp P[eq uns]={1-pe_u:.6f}  "
              f"emp P[eq ctr]={1-pe_c:.6f}  anal p_err={pe_anal:.2e}  unit fail={100*f_unit:6.2f}%")
    print("    Only the 22-bit P = 2,604,072 stays under the 1.5e-9 audit tolerance (centered mod wraps")
    print("    beyond 3.7 sigma), and no narrower modulus can: every wrap flips q with probability")
    print("    >= 2^-24, which forces P >= 1.57M = 2^20.6 against the 20.5 bits of entropy in c")
    print("    (shortcut_cost_model.py, section 6). The lattice discards nothing about c.")
    print("    Conclusion: real algebraic property of q to document, not an attack.")


# ---------------------------------------------------------------- part B
def stream(seed, sid, first_block, nbytes):
    pre = b"tpow/v1P" + seed + struct.pack("<I", sid)
    nb = (nbytes + 31) // 32
    return b"".join(hashlib.sha256(pre + struct.pack("<Q", first_block + i)).digest() for i in range(nb))[:nbytes]


def shapes():
    return [(D, E)] + [(D, D)] * L + [(H, D)]


def generate(seed):
    layers = []
    for l, (o, i) in enumerate(shapes()):
        w = np.frombuffer(stream(seed, 0x57000000 | l, 0, o * i), dtype=np.int8).reshape(o, i)
        b = np.frombuffer(stream(seed, 0x42000000 | l, 0, o * 4), dtype="<u4").astype(np.uint64)
        layers.append((w.astype(np.float64), b))
    return layers


def forward(layers, x0, record=None):
    x = x0
    for w, b in layers:
        c = (x.astype(np.float64) @ w.T).astype(np.int64)  # exact: |c| <= 2^26 << 2^53
        v = ((c & 0xFFFFFFFF).astype(np.uint64) + b[None, :]) & 0xFFFFFFFF
        xn = q(v)
        if record is not None:
            record.append((c, xn))
        x = xn
    return x


def digest(seed, u, y):
    return hashlib.sha256(b"tpow/v1D" + seed + struct.pack("<Q", u) + y.tobytes()).digest()[:16]


def chi2_uniform(x):
    h = np.bincount(x.astype(np.uint8).ravel(), minlength=256)
    e = x.size / 256
    return ((h - e) ** 2 / e).sum()


def part_b(rows, seed):
    print("\n" + "=" * 78)
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "../../tests/vectors/tpow-v1.json")) as f:
        vec = json.load(f)
    kseed = bytes.fromhex(vec["seed"])
    t = time.time()
    kl = generate(kseed)
    units = [d["unit"] for d in vec["digests"]][:4]
    x0 = np.concatenate(
        [np.frombuffer(stream(kseed, 0x58000000, u * M * E // 32, M * E), np.int8).reshape(M, E) for u in units]
    )
    y = forward(kl, x0)
    ok = all(digest(kseed, u, y[i * M:(i + 1) * M]).hex() == vec["digests"][i]["digest"] for i, u in enumerate(units))
    print(f"PART B: validation of this float64-BLAS pipeline against tests/vectors/tpow-v1.json "
          f"units {units}: {'BIT-EXACT' if ok else 'MISMATCH'} ({time.time() - t:.1f}s)")
    assert ok
    del kl

    print(f"\nForward pass on {rows} rows ({rows // M} units) of tpow-v1, seed {seed.hex()[:16]}...")
    layers = generate(seed)
    x0 = np.frombuffer(stream(seed, 0x58000000, 0, rows * E), np.int8).reshape(rows, E)
    rec = []
    forward(layers, x0, rec)
    n = rows
    # df = 4096 because theoretical uniform int8 mean (-0.5) is fixed, not estimated from sample.
    # Wilson-Hilferty 99.9% critical values: chi2(255) = 330.5, chi2(4096) = 4381.4.
    print("\n  crit. values: chi2(255) 99.9% = 330.5 ; chi2(4096) 99.9% = 4381.4 ; |corr| noise ~ 1/sqrt(N)")
    print("  layer   |c| std     max|c| (bits)  act chi2(255)  zero%   mean    col-mean chi2  "
          "max|corr| cols  lag1 row corr  corr(x',c)")
    for l, (c, xn) in enumerate(rec):
        xs = xn.astype(np.float64)
        var = (256 ** 2 - 1) / 12
        colm = xs.mean(axis=0)
        col_chi2 = (((colm + 0.5) ** 2) / (var / n)).sum()
        k = min(256, xs.shape[1])
        cc = np.corrcoef(xs[:, :k].T)
        np.fill_diagonal(cc, 0)
        lag = np.mean([np.corrcoef(xs[r], xs[r + 1])[0, 1] for r in range(min(n - 1, 512))])
        cxc = np.corrcoef(xs.ravel()[:1 << 20], c.ravel()[:1 << 20].astype(np.float64))[0, 1]
        print(f"  {l}  {c.std():12.0f} {np.abs(c).max():10d} ({np.log2(np.abs(c).max()):4.1f})"
              f"  {chi2_uniform(xn):12.1f}  {100 * np.mean(xn == 0):5.3f}  {xs.mean():6.3f}"
              f"  {col_chi2:10.1f}/{xs.shape[1]:<5d}  {np.abs(cc).max():.4f} (N={n})  {lag:+.4f}"
              f"      {cxc:+.4f}")
    x5 = rec[-2][1].astype(np.uint8)
    bits = np.unpackbits(x5.reshape(-1, 1), axis=1).mean(axis=0)
    print("\n  bit balance of last hidden activations (MSB..LSB):", " ".join(f"{b:.4f}" for b in bits))
    y = rec[-1][1].astype(np.float64)
    xin = x0.astype(np.float64)
    cross = np.abs(np.corrcoef(np.hstack([xin, y]).T)[:E, E:]).max()
    print(f"  max |corr| between any input byte and any head output byte: {cross:.4f} "
          f"(noise for {E * H} pairs at N={n}: ~{4 / np.sqrt(n):.3f})")


if __name__ == "__main__":
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    seed = bytes.fromhex(sys.argv[2]) if len(sys.argv) > 2 else hashlib.sha256(b"security-review").digest()
    part_a()
    part_a4()
    part_b(rows, seed)
