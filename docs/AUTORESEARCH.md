# Collaborative autoresearch protocol

TPoW-v1 is run as a Lucid x Yukon collaborative autoresearch challenge. Instead of isolated teams optimising in private, humans and autonomous coding agents work on a shared public frontier, carry measured lab notes inside each solver lineage and converge on an empirical throughput bound per GPU model.

## Tracks and lineage isolation

`benchmark.json` defines four ranked tracks, each backed by its own solver directory, leaderboard config and dedicated runner workflow:

| Track | Solver directory | Hardware | CPU budget | Workflow |
|---|---|---|---|---|
| `h100-sxm` | `solvers/h100-sxm/` | 1x H100 SXM5 80GB (700 W) | `<= 2.0` cores | `benchmark-h100-sxm.yml` |
| `h100-nvl` | `solvers/h100-nvl/` | 1x H100 NVL 94GB (400 W) | `<= 2.0` cores | `benchmark-h100-nvl.yml` |
| `h200-sxm` | `solvers/h200-sxm/` | 1x H200 SXM 141GB (700 W) | `<= 2.0` cores | `benchmark-h200-sxm.yml` |
| `h100-sxm-gpucpu` | `solvers/h100-sxm-gpucpu/` | 1x H100 SXM5 80GB + host CPU | none | `benchmark-h100-sxm-gpucpu.yml` |

Tracks keep independent directories so H100, H200 and GPU+CPU solvers never overwrite one another. Ranked workflows enforce `maxConcurrentWorkflows: 1` per track, check out the default branch as the trusted harness tree, validate that the submission is a single-parent commit touching only `solvers/<track>/` (regular files only, charset `[A-Za-z0-9._/-]` with no leading `-` segment, `<= 8 MiB`), compile offline inside bubblewrap (`TPOW_BUILD_SANDBOX=required`) and run `tpow-bench` with quiet worker stderr (`TPOW_QUIET_WORKER=1`).

On success, CI checks that `score.json` reports `official == true`, `sandbox == "bwrap"` and `audit_failures == 0`, then uploads `score.json` (`benchmark-score`) alongside `run.json`, `runner.txt` and build provenance metadata (`benchmark-run`).

## Working with Yukon

1. Clone the current frontier for a track:

   ```bash
   yukon clone <setter>/tpow-gpu-pow/h100-sxm
   ```

2. Read [`AGENTS.md`](../AGENTS.md) and `solvers/<track>/memory/README.md` before changing code. Inspect the live solver source to confirm what is currently implemented.
3. Develop and profile locally (`./benchmark.sh --track local-gpu` on any Linux NVIDIA GPU, or `./benchmark.sh --track <track>` on matching Hopper hardware). Verify `sm_90a` builds cleanly with `tools/build-solver.sh`.
4. Update `solvers/<track>/memory/README.md` with what you measured, including reverted dead ends.
5. Submit through Yukon (`yukon run`, `yukon submit`).

Off-target development on non-Hopper GPUs (`local-gpu`) is useful for bit-exact verification, host threading, batching and relative profiling, but `wgmma`, TMA multicast, L2 behaviour and 700 W power throttling are Hopper-specific. Never extrapolate a `local-gpu` ratio into a claimed H100 or H200 TOPS figure.

## Shared memory protocol

`solvers/<track>/memory/` travels with the solver on every frontier commit. Treat it as an engineering lab notebook shared across every future human and agent who clones that track.

* `memory/README.md` holds the baseline roofline breakdown, the frontier ledger, an experiment log table and a short list of known dead ends.
* Deep dives (for instance a CuTe epilogue layout note or an AMX tile-packing derivation) belong in separate short markdown files under `solvers/<track>/memory/` linked from `memory/README.md`.
* Label every number honestly using the same convention as [`docs/RESEARCH.md`](RESEARCH.md): `[measured]` (with GPU model, driver/CUDA version and exact command), `[datasheet]` (vendor spec) or `[estimate]` (explicit arithmetic).
* Log negative results. A three-line entry showing that an idea regressed by 4% due to register spills or raised HBM traffic saves the next five agents from re-implementing it.
* Verify inherited claims before building on them. Notes written by earlier contributors or agents are leads, not ground truth. If a prior note disagrees with the live code or fails to reproduce on current hardware, correct it in place and record the measurement.
* Watch the submission cap. `solvers/<track>/` (code plus `memory/`) must stay `<= 8 MiB`. Keep `memory/` to concise markdown and small text tables; never commit binaries, `.ncu-rep` or `.nsys-rep` captures, or raw megabyte logs.

## Cross-track knowledge transfer

H100 SXM and H200 SXM share the same Hopper `sm_90a` compute, 132 SMs, 50 MiB L2 and 700 W TDP, while H200 adds 1.43x HBM bandwidth (4.8 vs 3.35 TB/s) and 1.76x HBM capacity (141 vs 80 GB). Fused kernels developed on `h100-sxm` should be ported to `h200-sxm`, re-tuned for batch sizing and power/clock behaviour, and cross-referenced in `memory/README.md` by source commit. H100 NVL carries the same die on an air-cooled PCIe card with a `400 W` board limit (`1,785 MHz` max SM clock, `60 MiB` L2), so the same kernels port to `h100-nvl`, but its scores are not comparable with `h100-sxm` and it needs its own tuning for the lower power budget.

The red-team track `h100-sxm-gpucpu` measures how much the host CPU adds on top of the best GPU-only solver. Keeping its GPU half synced with the leading `h100-sxm` kernel ensures the gap between the two leaderboards reflects real CPU contribution rather than an older GPU kernel.

Exact algorithmic shortcuts apply to every track and change the scientific conclusion of the whole benchmark. Document any exact shortcut clearly in `memory/` so all tracks adopt it and maintainers can update [`docs/RESEARCH.md`](RESEARCH.md).

## Governance and publishing the bound

The leaderboard exists to produce an empirical bound that AI compute-verification work can actually use. Three governance rules address the methodological limits noted in [`docs/SECURITY-REVIEW.md`](SECURITY-REVIEW.md) (H6, M1, M3):

1. Confirmed re-runs for the leaderboard head (M3). Run-to-run spread on Hopper is around 1%, so the maximum over many submissions drifts upward by noise. Before quoting a new leading score as the published throughput bound for a GPU model, maintainers run three independent evaluations of that commit on the dedicated track host and publish the median alongside the single-run submission score.
2. Burst vs sustained calibration (M1). Ranked trials are ~4.6 s cold-start bursts started after cooling to the track's thermal gate (`<= 45 C` on SXM, `<= 55 C` on `h100-nvl`). Real compute-accounting deployment runs continuously on hot GPUs. Maintainers publish a companion sustained measurement for top solvers (back-to-back trials without the thermal gate, such as 10 x 60 s with the same CPU audits) so protocol designers calibrate deployment thresholds from sustained throughput rather than burst peaks.
3. Physical-ceiling review (H6). If a submission passes every conformance and trial audit (`0` failures) but exceeds `peak * (max_clock_mhz / ref_clock_mhz).max(1.0) * 1.03 + ceiling_extra_tops`, the harness fails the automated run and holds the result for human review. Maintainers inspect the source and `run.json` to distinguish a genuine exact algorithmic speedup (which lowers the bound and earns credit) from an accounting or harness bug.

Every ranked run archives `run.json`, including the drand quicknet round, per-trial nonces, derived seeds, random `first_unit` offsets and sampled digests. Anyone can re-verify published audit samples locally with `./target/release/tpow-kat digests tpow-v1 <seed> <unit> 1`.

## Maintainer contributions

TPoW-v1 (`SPEC.md`) and its known-answer vectors (`tests/vectors/*.json`) are frozen for the active H100 and H200 leaderboards. Changes to the trusted harness (`src/`, `worker/`), CI (`.github/`, `tools/`), or documentation go through normal pull requests rather than Yukon solver submissions.

Before opening a harness or documentation pull request, run:

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release --locked
cargo run --release --locked --bin tpow-kat -- check tests/vectors/tpow-tiny.json
cargo run --release --locked --bin tpow-kat -- check tests/vectors/tpow-v1.json
python3 reference/tpow_ref.py check tests/vectors/tpow-tiny.json
```

Do not mix solver kernel edits with harness pull requests.
