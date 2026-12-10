#!/usr/bin/env python3
"""Repository consistency, schema, and CI supply-chain security validator.

Stdlib-only Python 3 (uses PyYAML when available, else Ruby's built-in YAML
safe_load for strict YAML AST checks). Designed to run in CI and locally on
both Linux and macOS.
"""
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ERRORS: list[str] = []

TRACK_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
SHA_PIN_RE = re.compile(r"^[^/\s]+/[^@\s]+@[0-9a-f]{40}$")
EXPR_RE = re.compile(r"\$\{\{.*?\}\}", re.DOTALL)

LEADERBOARD_KEYS = {
    "name",
    "description",
    "function",
    "gpu",
    "units_per_trial",
    "conformance_units",
    "warmup_trials",
    "measured_trials",
    "audit_samples_per_trial",
    "cpu_budget_cores",
    "init_timeout_s",
    "trial_timeout_s",
    "thermal_gate_c",
    "thermal_gate_max_wait_s",
    "sandbox",
    "sandbox_user_namespace",
    "official",
    "cuda_arch",
}

GPU_REQ_KEYS = {
    "name_must_contain",
    "name_must_not_contain",
    "peak_int8_dense_tops",
    "peak_reference_clock_mhz",
    "require_default_power_limit",
    "power_limit_w",
    "ceiling_extra_tops",
}

REQUIRED_EXECUTABLES = [
    "setup.sh",
    "benchmark.sh",
    "tools/build-solver.sh",
    "tools/fetch-cutlass.sh",
    "tools/fetch-cuda-redist.sh",
    "tools/test-build-sandbox.sh",
    "tools/run-host-test.sh",
]


def err(msg: str) -> None:
    ERRORS.append(msg)


def load_yaml(path: Path):
    try:
        import yaml  # type: ignore

        with path.open(encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        pass

    ruby = shutil.which("ruby")
    if ruby:
        proc = subprocess.run(
            [ruby, "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.safe_load(File.read(ARGV[0]), aliases: false))", str(path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err(f"{path.relative_to(ROOT)}: YAML parse failed: {proc.stderr.strip()}")
            return None
        return json.loads(proc.stdout)

    err(f"{path.relative_to(ROOT)}: neither PyYAML nor ruby is available to parse YAML")
    return None


def check_solver_tree(solver_dir: Path, max_bytes: int | None = None) -> None:
    rel_dir = solver_dir.relative_to(ROOT)
    if solver_dir.is_symlink() or not solver_dir.is_dir():
        err(f"{rel_dir}: missing or is a symlink")
        return
    total_bytes = 0
    file_count = 0
    top_sources = []
    for dirpath, dirnames, filenames in os.walk(solver_dir, followlinks=False):
        dp = Path(dirpath)
        for name in list(dirnames) + list(filenames):
            p = dp / name
            st = os.lstat(p)
            file_count += 1
            if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                err(f"{p.relative_to(ROOT)}: solver tree may only contain regular files and directories")
            rel = p.relative_to(solver_dir).as_posix()
            if not SAFE_PATH_RE.match(rel):
                err(f"{p.relative_to(ROOT)}: disallowed character in path")
            for seg in rel.split("/"):
                if seg in ("", ".", "..") or seg.startswith("-"):
                    err(f"{p.relative_to(ROOT)}: disallowed path segment {seg!r}")
            if stat.S_ISREG(st.st_mode):
                total_bytes += st.st_size
                if dp == solver_dir and (name.endswith(".cu") or name.endswith(".cpp")):
                    top_sources.append(name)
    if file_count > 512:
        err(f"{rel_dir}: too many entries ({file_count} > 512)")
    if not top_sources:
        err(f"{rel_dir}: no top-level .cu/.cpp source files")
    if max_bytes is not None and total_bytes > max_bytes:
        err(f"{rel_dir}: total size {total_bytes} exceeds maxSubmissionBytes {max_bytes}")


def _check_permissions(perms, ctx: str) -> None:
    if not isinstance(perms, dict):
        err(f"{ctx}: permissions must be a mapping (got {perms!r})")
        return
    for k, v in perms.items():
        if v != "read":
            err(f"{ctx}: permission {k}: {v!r} exceeds least-privilege read")
    if set(perms.keys()) - {"contents"}:
        err(f"{ctx}: unexpected permissions {sorted(perms.keys())} (expected only 'contents')")


def check_workflows() -> dict[str, dict]:
    wf_dir = ROOT / ".github" / "workflows"
    parsed: dict[str, dict] = {}
    if not wf_dir.is_dir():
        err(".github/workflows directory missing")
        return parsed

    wf_files = sorted(set(wf_dir.glob("*.yml")) | set(wf_dir.glob("*.yaml")))
    for wf in wf_files:
        rel = wf.relative_to(ROOT)
        data = load_yaml(wf)
        if not isinstance(data, dict):
            err(f"{rel}: top-level YAML must be a mapping")
            continue
        parsed[wf.name] = data

        # Note: YAML 1.1 parsers (PyYAML) parse unquoted `on:` as boolean True.
        on_block = data.get("on", data.get(True))
        if isinstance(on_block, dict) and "pull_request_target" in on_block:
            err(f"{rel}: pull_request_target is forbidden")
        elif isinstance(on_block, list) and "pull_request_target" in on_block:
            err(f"{rel}: pull_request_target is forbidden")
        elif on_block == "pull_request_target":
            err(f"{rel}: pull_request_target is forbidden")

        perms = data.get("permissions")
        if perms is None:
            err(f"{rel}: must declare explicit top-level permissions")
        else:
            _check_permissions(perms, f"{rel} (top-level)")
            if isinstance(perms, dict) and set(perms.keys()) != {"contents"}:
                err(f"{rel}: top-level permissions must be exactly {{contents: read}}, got {sorted(perms.keys())}")

        jobs = data.get("jobs")
        if not isinstance(jobs, dict) or not jobs:
            err(f"{rel}: missing jobs mapping")
            continue

        for job_name, job in jobs.items():
            if not isinstance(job, dict):
                continue
            if "permissions" in job:
                _check_permissions(job["permissions"], f"{rel} (job {job_name})")
            job_uses = job.get("uses")
            if isinstance(job_uses, str) and not job_uses.startswith("./.github/workflows/"):
                if not SHA_PIN_RE.match(job_uses):
                    err(f"{rel} (job {job_name}): reusable workflow {job_uses!r} is not SHA-pinned")
            for idx, step in enumerate(job.get("steps") or []):
                if not isinstance(step, dict):
                    continue
                step_uses = step.get("uses")
                if isinstance(step_uses, str) and not step_uses.startswith("./"):
                    if not SHA_PIN_RE.match(step_uses):
                        err(f"{rel} (job {job_name} step {idx}): action {step_uses!r} must be pinned to a 40-hex commit SHA")
                run_block = step.get("run")
                if isinstance(run_block, str):
                    if EXPR_RE.search(run_block):
                        err(f"{rel} (job {job_name} step {idx} {step.get('name', '')!r}): ${{{{ }}}} expression inside run: block (H4)")
                    shell = step.get("shell", "bash")
                    if shell in ("bash", "sh"):
                        proc = subprocess.run([shell, "-n"], input=run_block, capture_output=True, text=True)
                        if proc.returncode != 0:
                            err(f"{rel} (job {job_name} step {idx} {step.get('name', '')!r}): {shell} -n failed: {proc.stderr.strip()}")
    return parsed


def check_leaderboards() -> dict[str, dict]:
    lb_dir = ROOT / "leaderboards"
    lbs: dict[str, dict] = {}
    for p in sorted(lb_dir.glob("*.json")):
        rel = p.relative_to(ROOT)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            err(f"{rel}: invalid JSON: {e}")
            continue
        if not isinstance(data, dict):
            err(f"{rel}: must be a JSON object")
            continue
        unknown = set(data.keys()) - LEADERBOARD_KEYS
        if unknown:
            err(f"{rel}: unknown leaderboard keys {sorted(unknown)} (config.rs uses deny_unknown_fields)")
        if data.get("name") != p.stem:
            err(f"{rel}: name {data.get('name')!r} != filename stem {p.stem!r}")
        if data.get("function") not in ("tpow-v1", "tpow-tiny"):
            err(f"{rel}: unknown function {data.get('function')!r}")
        if data.get("sandbox") not in ("bwrap", "auto"):
            err(f"{rel}: invalid sandbox {data.get('sandbox')!r}")
        if data.get("official") is True and data.get("sandbox") != "bwrap":
            err(f"{rel}: official leaderboard must require sandbox='bwrap'")
        if not isinstance(data.get("units_per_trial"), int) or data["units_per_trial"] < 2:
            err(f"{rel}: units_per_trial must be >= 2")
        if not isinstance(data.get("conformance_units"), int) or data["conformance_units"] < 1:
            err(f"{rel}: conformance_units must be >= 1")
        if not isinstance(data.get("measured_trials"), int) or data["measured_trials"] < 1:
            err(f"{rel}: measured_trials must be >= 1")
        if not isinstance(data.get("audit_samples_per_trial"), int) or data["audit_samples_per_trial"] < 1:
            err(f"{rel}: audit_samples_per_trial must be >= 1")
        if data.get("gpu") is not None:
            gpu = data["gpu"]
            if not isinstance(gpu, dict):
                err(f"{rel}: gpu must be an object or null")
            else:
                unknown_g = set(gpu.keys()) - GPU_REQ_KEYS
                if unknown_g:
                    err(f"{rel}: unknown gpu keys {sorted(unknown_g)}")
                if gpu.get("peak_int8_dense_tops", 0) > 0 and gpu.get("peak_reference_clock_mhz", 0) <= 0:
                    err(f"{rel}: peak_reference_clock_mhz must be > 0 when peak_int8_dense_tops > 0")
            if not data.get("cuda_arch"):
                err(f"{rel}: GPU leaderboard must specify cuda_arch")
        lbs[p.stem] = data
    return lbs


def check_benchmark_json(lbs: dict[str, dict], workflows: dict[str, dict]) -> None:
    path = ROOT / "benchmark.json"
    try:
        bj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        err(f"benchmark.json: invalid JSON: {e}")
        return
    if bj.get("schemaVersion") != 2:
        err(f"benchmark.json: expected schemaVersion 2, got {bj.get('schemaVersion')!r}")
    tracks = bj.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        err("benchmark.json: tracks must be a non-empty list")
        return

    seen_names: set[str] = set()
    for t in tracks:
        name = t.get("name")
        if not isinstance(name, str) or not TRACK_RE.match(name):
            err(f"benchmark.json: invalid track name {name!r}")
            continue
        if name in seen_names:
            err(f"benchmark.json: duplicate track {name!r}")
        seen_names.add(name)

        if t.get("editablePaths") != [f"solvers/{name}"]:
            err(f"benchmark.json ({name}): editablePaths must be ['solvers/{name}']")
        if t.get("scorePath") != f"results/{name}/score.json":
            err(f"benchmark.json ({name}): scorePath must be 'results/{name}/score.json'")
        if t.get("direction") != "+":
            err(f"benchmark.json ({name}): direction must be '+'")
        max_bytes = t.get("maxSubmissionBytes")
        if not isinstance(max_bytes, int) or max_bytes <= 0:
            err(f"benchmark.json ({name}): maxSubmissionBytes must be a positive integer")
            max_bytes = None

        setup_cmd = " ".join(t.get("setupCommand") or [])
        bench_cmd = " ".join(t.get("benchmarkCommand") or [])
        if f"--track {name}" not in setup_cmd:
            err(f"benchmark.json ({name}): setupCommand missing '--track {name}'")
        if f"--track {name}" not in bench_cmd:
            err(f"benchmark.json ({name}): benchmarkCommand missing '--track {name}'")

        if name not in lbs:
            err(f"benchmark.json ({name}): missing leaderboards/{name}.json")
        else:
            lb = lbs[name]
            if lb.get("official") is not True:
                err(f"benchmark.json ({name}): leaderboards/{name}.json must have official=true")
            if lb.get("sandbox") != "bwrap":
                err(f"benchmark.json ({name}): leaderboards/{name}.json must have sandbox='bwrap'")

        runner = t.get("runner") or {}
        if runner.get("provider") != "github-actions":
            err(f"benchmark.json ({name}): runner.provider must be 'github-actions'")
        if runner.get("scoreArtifactName") != "benchmark-score":
            err(f"benchmark.json ({name}): runner.scoreArtifactName must be 'benchmark-score'")
        wf_name = runner.get("workflow")
        if wf_name not in workflows:
            err(f"benchmark.json ({name}): missing workflow .github/workflows/{wf_name}")
        else:
            wf = workflows[wf_name]
            bench_job = (wf.get("jobs") or {}).get("benchmark") or {}
            if bench_job.get("uses") != "./.github/workflows/benchmark-gpu.yml":
                err(f".github/workflows/{wf_name}: must call ./.github/workflows/benchmark-gpu.yml")
            if (bench_job.get("with") or {}).get("track") != name:
                err(f".github/workflows/{wf_name}: with.track must equal {name!r}")

        check_solver_tree(ROOT / "solvers" / name, max_bytes=max_bytes)


def check_vectors() -> None:
    vec_dir = ROOT / "tests" / "vectors"
    for p in sorted(vec_dir.glob("*.json")):
        rel = p.relative_to(ROOT)
        try:
            v = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            err(f"{rel}: invalid JSON: {e}")
            continue
        for key in ("function", "params", "seed", "x_prg_block0", "layers", "digests"):
            if key not in v:
                err(f"{rel}: missing required key {key!r}")


def check_supply_chain_pins() -> None:
    cutlass = (ROOT / "tools" / "fetch-cutlass.sh").read_text(encoding="utf-8")
    if not re.search(r'^COMMIT="[0-9a-f]{40}"$', cutlass, re.MULTILINE):
        err("tools/fetch-cutlass.sh: missing 40-hex COMMIT pin")

    cuda_redist = (ROOT / "tools" / "fetch-cuda-redist.sh").read_text(encoding="utf-8")
    pkg_matches = re.findall(r'"([^"]+\.tar\.xz):([0-9a-f]{64})"', cuda_redist)
    if len(pkg_matches) < 4:
        err(f"tools/fetch-cuda-redist.sh: expected >= 4 SHA-256-pinned archives, found {len(pkg_matches)}")


def check_executables() -> None:
    for rel in REQUIRED_EXECUTABLES:
        p = ROOT / rel
        if not p.is_file():
            err(f"{rel}: missing file")
            continue
        if not (p.stat().st_mode & stat.S_IXUSR):
            err(f"{rel}: missing executable bit")


def main() -> int:
    workflows = check_workflows()
    lbs = check_leaderboards()
    check_benchmark_json(lbs, workflows)
    for d in sorted((ROOT / "solvers").iterdir()):
        if d.is_dir():
            check_solver_tree(d)
    check_vectors()
    check_supply_chain_pins()
    check_executables()

    if ERRORS:
        print(f"REPO CHECK FAILED ({len(ERRORS)} issues):", file=sys.stderr)
        for e in ERRORS:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"REPO CHECK OK ({len(workflows)} workflows, {len(lbs)} leaderboards)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
