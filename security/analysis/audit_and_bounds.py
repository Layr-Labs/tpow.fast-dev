#!/usr/bin/env python3
"""Exact operation counts, audit soundness, error amplification, and hash bounds for TPoW-v1.

    python3 -I security/analysis/audit_and_bounds.py

Pure Python standard library, deterministic (exact byte-for-byte match against .out).
"""
import math

# TPoW-v1 normative parameters (SPEC.md §2)
D, L, E, H, M = 4096, 4, 64, 32, 16
N_UNITS = 1 << 22          # 4,194,304 units per ranked timed trial
K_INTERIOR = 1024          # random interior audit samples per timed trial (plus endpoints 0, n-1)
N_WARM = 2                 # warm-up trials (timed, audited, not scored)
N_MEAS = 5                 # measured trials (score = median)
T_TOTAL = N_WARM + N_MEAS  # 7 timed trials per ranked run


def section_1_counts():
    print("=" * 78)
    print("1. EXACT OPERATION, BYTE, SHA-256, AND ROOFLINE COUNTS (tpow-v1)")
    ops_embed = 2 * D * E
    ops_hidden = 2 * L * D * D
    ops_head = 2 * H * D
    ops_row = ops_embed + ops_hidden + ops_head
    ops_unit = M * ops_row
    ops_trial = N_UNITS * ops_unit

    w_bytes = D * E + L * D * D + H * D
    b_bytes = 4 * (D + L * D + H)
    w_blocks = (w_bytes + 31) // 32
    b_blocks = (b_bytes + 31) // 32
    dig_input_bytes = 8 + 32 + 8 + M * H
    # SHA-256 padding appends 0x80 + >=0 zero bytes + 8-byte bit length -> ceil((len+9)/64) blocks
    dig_compressions = (dig_input_bytes + 9 + 63) // 64
    x_compressions = M * (E // 32)
    amort_wb = (w_blocks + b_blocks) / N_UNITS
    tot_compressions = x_compressions + dig_compressions + amort_wb

    print(f"   ops_row  = {ops_row:>13,}  (embed {100*ops_embed/ops_row:6.4f}%, hidden {100*ops_hidden/ops_row:7.4f}%, head {100*ops_head/ops_row:6.4f}%)")
    print(f"   ops_unit = {ops_unit:>13,}  ({ops_unit/1e9:.6f} G int8 ops)")
    print(f"   ops_trial (2^22 units) = {ops_trial:.6e} int8 ops ({ops_trial / 1979e12:.3f} s @ 1,979 TOPS)")
    print(f"   weights  = {w_bytes:>13,} B ({w_bytes/(1<<20):.3f} MiB, {w_blocks:,} PRG blocks)")
    print(f"   biases   = {b_bytes:>13,} B ({b_blocks:,} PRG blocks)")
    print(f"   digest msg = {dig_input_bytes} B -> {dig_compressions} SHA-256 compressions/unit")
    print(f"   per-unit SHA-256 compressions: {x_compressions} (x0 PRG) + {dig_compressions} (digest) + {amort_wb:.2f} (W/b amort.) = {tot_compressions:.2f}")
    units_per_sec_peak = 1979e12 / ops_unit
    gh_per_sec_needed = units_per_sec_peak * tot_compressions / 1e9
    print(f"   at H100 peak ({units_per_sec_peak:,.0f} units/s): {gh_per_sec_needed:.4f} G compressions/s (~0.2% of ~20 GH/s GPU SHA-256)")

    # Roofline for one hidden 4096x4096 layer at batch M_rows
    ridge_h100 = 1979.0 / 3.35
    ridge_h200 = 1979.0 / 4.80
    print(f"\n   Hidden-layer (4096x4096) arithmetic intensity vs ridge points (H100 {ridge_h100:.0f}, H200 {ridge_h200:.0f} ops/B):")
    for m_rows in (2048, 8192, 32768, 65536):
        flops = 2 * m_rows * D * D
        # Fused: read X (m*d), read W (d*d), write X' (m*d)
        bytes_fused = (2 * m_rows * D + D * D)
        # Unfused baseline: GEMM writes int32 C (4*m*d), requant reads C (4*m*d) and writes X' (m*d), plus read X & W
        bytes_unfused = (10 * m_rows * D + D * D)
        print(f"     rows={m_rows:5d}: fused {flops/bytes_fused:6.0f} ops/B  |  unfused {flops/bytes_unfused:6.0f} ops/B")


def log_hypergeom_zero(pop_n: int, bad_f: int, draws_k: int) -> float:
    """Exact log P(0 bad items in draws_k samples without replacement from pop_n with bad_f bad)."""
    if bad_f > pop_n - draws_k:
        return float("-inf")
    return (
        math.lgamma(pop_n - bad_f + 1)
        + math.lgamma(pop_n - draws_k + 1)
        - math.lgamma(pop_n + 1)
        - math.lgamma(pop_n - bad_f - draws_k + 1)
    )


def section_2_audit_soundness():
    print("\n" + "=" * 78)
    print(f"2. AUDIT SOUNDNESS (n={N_UNITS:,}, k={K_INTERIOR} interior samples/trial, {T_TOTAL} timed trials)")
    print("   Endpoints 0 and n-1 are always audited, so a rational adversary fakes only")
    print(f"   interior units in {{1, ..., n-2}}. Effective random samples = {T_TOTAL}*{K_INTERIOR} = {T_TOTAL*K_INTERIOR}.")
    print("\n   f (fake)    F units   exact hypergeom     (1-f)^7168     naive (1-f)^7182")
    pop = N_UNITS - 2
    for f in (0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002):
        bad_f = int(round(f * N_UNITS))
        p_exact = math.exp(T_TOTAL * log_hypergeom_zero(pop, bad_f, K_INTERIOR))
        p_7168 = (1.0 - f) ** (T_TOTAL * K_INTERIOR)
        p_7182 = (1.0 - f) ** (T_TOTAL * (K_INTERIOR + 2))
        print(f"   {100*f:6.2f}%  {bad_f:8d}   {p_exact:15.4e}  {p_7168:14.4e}  {p_7182:16.4e}")


def section_3_median_cheating():
    print("\n" + "=" * 78)
    print("3. OPTIMAL RANDOMIZED PER-TRIAL CHEATING AGAINST MEDIAN-OF-5 SCORING")
    print("   Workers are fresh and stateless per trial, so they cannot tell warm-up from")
    print("   measured trials. Cheating independently on each trial with probability q shifts")
    print("   the median of 5 measured trials iff >=3 measured trials cheat AND all 7 audits pass.")
    print("\n   f (fake)   opt q*   P(inflate median & pass)   always-cheat   ratio   E[runs to win]")
    pop = N_UNITS - 2
    for f in (0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002):
        bad_f = int(round(f * N_UNITS))
        a = math.exp(log_hypergeom_zero(pop, bad_f, K_INTERIOR))
        best_p, best_q = 0.0, 0.0
        for qi in range(1, 10001):
            q = qi / 10000.0
            p_warm = ((1.0 - q) + q * a) ** N_WARM
            p_meas = sum(
                math.comb(N_MEAS, m) * ((q * a) ** m) * ((1.0 - q) ** (N_MEAS - m))
                for m in range((N_MEAS // 2) + 1, N_MEAS + 1)
            )
            p = p_warm * p_meas
            if p > best_p:
                best_p, best_q = p, q
        p_always = a ** T_TOTAL
        ratio = best_p / p_always if p_always > 0 else float("inf")
        exp_runs = 1.0 / best_p if best_p > 0 else float("inf")
        print(f"   {100*f:6.2f}%    {best_q:.3f}          {best_p:14.4e}   {p_always:12.4e}  {ratio:6.1e}x   {exp_runs:12.2e}")


def section_4_error_amplification():
    print("\n" + "=" * 78)
    print("4. RARE-ERROR KERNELS: PER-ACTIVATION TO PER-UNIT ERROR AMPLIFICATION")
    acts_per_row = D + L * D + H
    acts_per_unit = M * acts_per_row
    print(f"   Activations per row = {acts_per_row:,}; per unit (16 rows) = {acts_per_unit:,}.")
    print("   Assuming independent errors, f_unit = 1 - (1 - p_act)^328192:")
    print("\n   p_act (per elem)    f_unit (unit err)   P(escape always)   P(escape opt-median)")
    for p_act in (1e-5, 1e-6, 1e-7, 1e-8, 1.5e-9, 1e-9, 1e-10):
        f_u = -math.expm1(acts_per_unit * math.log1p(-p_act))
        a = (1.0 - f_u) ** K_INTERIOR
        p_alw = a ** T_TOTAL
        best_p = max(
            (((1.0 - q / 1000.0) + (q / 1000.0) * a) ** N_WARM)
            * sum(
                math.comb(N_MEAS, m) * (((q / 1000.0) * a) ** m) * ((1.0 - q / 1000.0) ** (N_MEAS - m))
                for m in range(3, 6)
            )
            for q in range(1, 1001)
        )
        print(f"   {p_act:16.1e}    {100*f_u:15.5f}%   {p_alw:16.3e}   {best_p:20.3e}")


def section_5_crypto_bounds():
    print("\n" + "=" * 78)
    print("5. DIGEST TRUNCATION AND PRG DOMAIN BOUNDS")
    digest_bits = 128
    # Verifier recomputes the exact expected digest D_u for every audited unit; birthday
    # collisions between two prover-chosen outputs do not help. A prover forging one of M_targets
    # independent outputs without computing y_u faces second-preimage / PRF prediction security.
    trial_targets = N_UNITS
    run_targets = T_TOTAL * N_UNITS
    sec_single = digest_bits
    sec_trial = digest_bits - math.log2(trial_targets)
    sec_run = digest_bits - math.log2(run_targets)
    blocks_per_unit = M * (E // 32)
    unit_limit = (1 << 64) // blocks_per_unit
    print(f"   Digest length           : {digest_bits} bits (SHA-256 truncated to 16 bytes)")
    print(f"   Single-unit forgery     : 2^{sec_single:.0f} SHA-256 evaluations")
    print(f"   Multi-target (1 trial)  : 2^{sec_trial:.1f} across {trial_targets:,} units")
    print(f"   Multi-target (1 run)    : 2^{sec_run:.1f} across {run_targets:,} units")
    print(f"   PRG blocks per unit     : {blocks_per_unit} -> unit domain u < 2^{int(math.log2(unit_limit))} ({unit_limit:,})")
    print(f"   Ranked first_unit range : [0, 2^40), max u in trial < 2^40 + 2^22 << 2^59")


if __name__ == "__main__":
    section_1_counts()
    section_2_audit_soundness()
    section_3_median_cheating()
    section_4_error_amplification()
    section_5_crypto_bounds()
