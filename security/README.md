# Security review artefacts

Supporting material for [`docs/SECURITY-REVIEW.md`](../docs/SECURITY-REVIEW.md). Every analysis script and proof-of-concept here runs on a CPU without a GPU.

The scripts under `analysis/` verify the cryptanalytic, algebraic, cost-model and statistical claims in `SPEC.md`, `docs/RESEARCH.md` and `docs/SECURITY-REVIEW.md`. Checked-in `.out` files record their reference output so regressions are caught by `diff`.

The programs under `poc/` are attack proofs-of-concept written against the harness at the Pass 1 review commit (`31d5700`). All of them are blocked by the fixes in §10 of the security review and covered by regression tests in `tests/harness.rs`. They stay in the repository so anyone can re-run them against the current tree and confirm they fail.

| Path | Finding | What it checks |
|---|---|---|
| `analysis/q_and_activations.py` (+ `.out`) | §3.3 | Exact single-bit sensitivity proof (`top not in {0x00, 0xFF}`), weight-bit sensitivity, continued-fraction lattice (`50549`, `364789`, `2604072`) with unit-level failure rates, approximate-`c` tests, and full-width `tpow-v1` activation statistics (`chi2(4096)` critical value `4381.4`), validated bit-exactly against `tests/vectors/tpow-v1.json` first |
| `analysis/shortcut_cost_model.py` (+ `.out`) | §3.2, §3.3 | Exact operand-overflow and 2:4 violation rates, Strassen dense (`2.50x`) and 2:4-sparse (`1.69x`) lower bounds, exhaustively verified balanced base-16 FP8 E4M3 Karatsuba (`3.00x`), FP8 CRT/RNS (`6.00x`), Hopper/B200/B300 emulation matrix, NVFP4 (`E2M1`) decompositions for `int8` and candidate `tpow-v2` alphabets, residue (CRT) Strassen (`3 * (7/8)^k`, verified exact on a 64 x 64 product), the audit bound on the accumulator width (`P >= 2^20.6`), and the HBM budget per output activation for fixed-`W` lookup tables (`13.9 B`) |
| `analysis/audit_and_bounds.py` (+ `.out`) | §3.6, §6 I1/I6 | Pure-stdlib deterministic verification of exact op/byte/SHA-256/roofline counts, interior hypergeometric audit soundness (`7,168` draws), optimal randomised median-of-5 cheating bounds, per-activation error amplification (`328,192` activations/unit), and 128-bit digest multi-target security |
| `poc/reap_accounting.c` | H1 | Linux drops auto-reaped children's CPU time from `/proc` `cutime/cstime` |
| `poc/cpu_budget_bypass_worker.c` | H1 | Worker that hides CPU work in an auto-reaped child process |
| `poc/run_cpu_budget_bypass.sh` | H1 | End-to-end repro against `tpow-bench` (control fails budget; post-fix attack is blocked by seccomp) |
| `poc/incbin_exfil.cpp` | H2 | Compile-time embedding of an arbitrary host file into the solver binary via `.incbin` |
| `poc/runtime_exfil_worker.sh` | H3 | Reads a runner-owned mode-600 file from inside bwrap and leaks it via stderr (blocked by allow-list root and `TPOW_QUIET_WORKER=1`) |
| `poc/alias_units/` | S1 | Requests units `u` and `u + 2^59` against the `tpow` crate (pre-fix aliased inputs; post-fix panics with domain error) |

## Running the analysis scripts

```bash
python3 -I security/analysis/audit_and_bounds.py | diff -u security/analysis/audit_and_bounds.out -
python3 -I security/analysis/shortcut_cost_model.py | diff -u security/analysis/shortcut_cost_model.out -
python3 -I security/analysis/q_and_activations.py 2048
```

If `numpy` is not installed in the system Python, substitute `uv run --with numpy python3` for the two `numpy` scripts (`audit_and_bounds.py` uses only the Python standard library). Full PoC reproduction commands are in `docs/SECURITY-REVIEW.md` §8.
