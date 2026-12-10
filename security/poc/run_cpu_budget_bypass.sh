#!/usr/bin/env bash
# Reproduce finding H1 (CPU-budget bypass) against the real tpow-bench, CPU only.
#   security/poc/run_cpu_budget_bypass.sh            (unsandboxed: works anywhere)
#   SANDBOX=1 security/poc/run_cpu_budget_bypass.sh  (under bwrap; needs bubblewrap and
#                                                     a copy of the honest solver outside /home)
set -euo pipefail
cd "$(dirname "$0")/../.."
cargo build --release --locked -q --bin tpow-bench --bin tpow-cpu-solver
W="$(mktemp -d)"; trap 'rm -rf -- "$W"' EXIT
gcc -O2 -o "$W/reap_accounting" security/poc/reap_accounting.c
echo "== kernel semantics =="; "$W/reap_accounting"

HONEST="$PWD/target/release/tpow-cpu-solver"
SB=(env TPOW_UNSAFE_NO_SANDBOX=1); SANDBOX_MODE=auto
if [[ "${SANDBOX:-0}" == 1 ]]; then
  HONEST="${HONEST_OUTSIDE_HOME:?set HONEST_OUTSIDE_HOME to a copy of tpow-cpu-solver outside /home,/root,/var/tmp}"
  SB=(env); SANDBOX_MODE=bwrap
fi
gcc -O2 -DHONEST_SOLVER="\"$HONEST\"" -o "$W/bypass_worker" security/poc/cpu_budget_bypass_worker.c
jq ".units_per_trial=20000 | .cpu_budget_cores=0.25 | .warmup_trials=1 | .measured_trials=3 | .sandbox=\"$SANDBOX_MODE\"" \
  leaderboards/dev-cpu.json > "$W/lb.json"
mkdir -p "$W/o1" "$W/o2"
echo "== control: honest solver under a 0.25-core budget (expected: FAIL) =="
"${SB[@]}" ./target/release/tpow-bench --leaderboard "$W/lb.json" --solver "$HONEST" --out-dir "$W/o1" 2>&1 \
  | grep -E 'sandbox  |trial|FAILED|tpow-bench OK' || true
echo "== attack: identical computation in an auto-reaped child (expected: OK, cpu 0.00) =="
"${SB[@]}" ./target/release/tpow-bench --leaderboard "$W/lb.json" --solver "$W/bypass_worker" --out-dir "$W/o2" 2>&1 \
  | grep -E 'sandbox  |trial|FAILED|tpow-bench OK' || true
