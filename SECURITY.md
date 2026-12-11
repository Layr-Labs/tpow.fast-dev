# Security policy

This repository runs untrusted CUDA code inside a benchmark harness on dedicated self-hosted GPU runners. Findings fall into two categories with different reporting paths.

## Exact algorithmic shortcuts on TPoW-v1 (public)

If you find an exact way to compute TPoW-v1 faster than dense INT8 tensor-core GEMM on Hopper (for example a faster exact integer matrix multiplication, an exact algebraic exploit of `q` or an exact hardware emulation that beats native INT8), that is a core scientific goal of the challenge.

Submit it publicly as a solver on Yukon or open a public issue with a reproducible proof and cost analysis. If a valid bit-exact solver triggers the physical ceiling check, maintainers will review it and publish the updated bound with credit.

## Harness, sandbox, CI and runner vulnerabilities (private)

Report any flaw in the measurement or execution infrastructure privately, including:

* bypassing the CPU budget, GPU isolation, timing clock, audit sampling or physical ceiling,
* reading host files, environment secrets or runner credentials at build time or run time,
* escaping bubblewrap or the seccomp single-process policy,
* workflow script injection, supply-chain tampering or score forgery,
* denial-of-service against the trusted harness or self-hosted GPU runners.

## How to report privately

Use GitHub Private Vulnerability Reporting on this repository: open the **Security** tab, go to **Advisories** and select **Report a vulnerability**.

Do not open a public issue, do not post exploit code on public branches and do not test exploits against the organiser's live self-hosted GPU runners. Ranked runners run on third-party infrastructure; probing them, or the networks they sit in, is out of bounds and may be unlawful. The operator-side guardrails are documented in [`docs/RUNNER-HARDENING.md`](docs/RUNNER-HARDENING.md).

## Local reproduction rules

Test harness and sandbox findings strictly on your own machine using `./benchmark.sh --track dev-cpu`, a local bubblewrap installation or `cargo test --release` (see [`security/README.md`](security/README.md) for how prior PoCs were constructed and verified).

Include the affected path and commit SHA, the security impact, a minimal local reproduction command and any proposed fix. Prior cryptanalysis and harness red-team passes are documented in [`docs/SECURITY-REVIEW.md`](docs/SECURITY-REVIEW.md).
