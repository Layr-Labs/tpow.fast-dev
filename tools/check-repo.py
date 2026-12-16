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
DISALLOWED_SOLVER_SEGMENTS = {"", ".", "..", ".git", ".gitattributes", ".gitmodules"}

# Strict allowlist of GitHub-hosted runner labels permitted in non-workflow_call
# workflows. Any other string (including custom labels such as "tpow-h100-nvl"),
# list, dict (runner group), or expression is treated as self-hosted (Pass 4, HIGH-9).
GITHUB_HOSTED_RUNNERS = {
    "ubuntu-24.04",
    "ubuntu-22.04",
    "ubuntu-latest",
    "ubuntu-24.04-arm",
    "macos-14",
    "macos-15",
    "macos-latest",
}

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
    "run_deadline_s",
    "worker_memory_max_bytes",
    "worker_pids_max",
}

# The ranked GPU executor is called at the default branch of THIS repository,
# never at a local (./) path, which would resolve to the dispatched submission
# ref (docs/SECURITY-REVIEW.md Pass 3, H18).
EXECUTOR_PATH = ".github/workflows/benchmark-gpu.yml"
EXECUTOR_RE = re.compile(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/\.github/workflows/benchmark-gpu\.yml@main$")


def _is_int(val) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def expected_repo() -> str | None:
    """owner/repo this checkout belongs to (GITHUB_REPOSITORY in CI, else git origin)."""
    env = os.environ.get("GITHUB_REPOSITORY")
    if env:
        return env
    try:
        url = subprocess.run(
            ["git", "-C", str(ROOT), "remote", "get-url", "origin"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return None
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?/?$", url)
    return m.group(1) if m else None


def _get_on_block(data: dict):
    # YAML 1.1 parsers (PyYAML and Ruby Psych) parse unquoted `on:` as boolean True;
    # JSON serialization in Ruby turns boolean key `true` into string `"true"`.
    if "on" in data:
        return data["on"]
    if True in data:
        return data[True]
    if "true" in data:
        return data["true"]
    return None


def _triggers(data: dict) -> set[str]:
    on_block = _get_on_block(data)
    if isinstance(on_block, str):
        return {on_block}
    if isinstance(on_block, list):
        return {str(x) for x in on_block}
    if isinstance(on_block, dict):
        return {str(k) for k in on_block.keys()}
    return set()


def _self_hosted(job: dict) -> bool:
    if "runs-on" not in job:
        return False  # reusable workflow caller (`uses:`) has no runs-on
    runs_on = job.get("runs-on")
    if isinstance(runs_on, str):
        return runs_on not in GITHUB_HOSTED_RUNNERS
    # Lists, runner-group mappings, expressions, or anything outside the explicit
    # GitHub-hosted allowlist are treated as self-hosted.
    return True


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
    "tools/runner-preflight.sh",
    "tools/fetch-cutlass.sh",
    "tools/fetch-cuda-redist.sh",
    "tools/test-build-sandbox.sh",
    "tools/run-host-test.sh",
]


def err(msg: str) -> None:
    ERRORS.append(msg)


def load_yaml(path: Path, *, force_ruby: bool = False):
    if not force_ruby:
        try:
            import yaml  # type: ignore

            with path.open(encoding="utf-8") as f:
                return yaml.safe_load(f)
        except ImportError:
            pass

    ruby = shutil.which("ruby")
    if ruby:
        ruby_script = (
            'd = YAML.safe_load(File.read(ARGV[0]), aliases: false); '
            'd["on"] = d.delete(true) if d.is_a?(Hash) && d.key?(true) && !d.key?("on"); '
            'puts JSON.generate(d)'
        )
        proc = subprocess.run(
            [ruby, "-ryaml", "-rjson", "-e", ruby_script, str(path)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            err(f"{path.relative_to(ROOT)}: YAML parse failed: {proc.stderr.strip()}")
            return None
        return json.loads(proc.stdout)

    err(f"{path.relative_to(ROOT)}: neither PyYAML nor ruby is available to parse YAML")
    return None


def _check_solver_git_modes(rel_dir: Path) -> None:
    """Verify git tree and index contain only regular blobs (no 120000 symlinks or 160000 submodules)."""
    if not (ROOT / ".git").exists():
        return
    rel_posix = rel_dir.as_posix()
    for cmd_label, cmd in (
        ("git ls-tree", ["git", "-C", str(ROOT), "ls-tree", "-r", "-z", "HEAD", "--", rel_posix]),
        ("git ls-files", ["git", "-C", str(ROOT), "ls-files", "--stage", "-z", "--", rel_posix]),
    ):
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            continue
        for rec in proc.stdout.split(b"\x00"):
            if not rec:
                continue
            mode = rec.split(b" ", 1)[0].decode("ascii", errors="replace")
            if mode not in ("100644", "100755"):
                err(f"{rel_dir}: {cmd_label} found disallowed git mode {mode!r} (symlinks/submodules forbidden)")


def check_solver_tree(solver_dir: Path, max_bytes: int | None = None) -> None:
    rel_dir = solver_dir.relative_to(ROOT)
    if solver_dir.is_symlink() or not solver_dir.is_dir():
        err(f"{rel_dir}: missing or is a symlink")
        return
    _check_solver_git_modes(rel_dir)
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
                if seg in DISALLOWED_SOLVER_SEGMENTS or seg.startswith("-"):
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


def _check_executor_invariants(rel: Path, data: dict) -> None:
    """Enforce Pass 4 security invariants on benchmark-gpu.yml (CRIT-1, HIGH-3)."""
    on_block = _get_on_block(data)
    wc = on_block.get("workflow_call") if isinstance(on_block, dict) else None
    inputs = (wc.get("inputs") or {}) if isinstance(wc, dict) else {}
    if "runs_on" in inputs:
        err(f"{rel}: workflow_call must not accept caller-controlled runs_on input (CRIT-1)")

    jobs = data.get("jobs") or {}
    bench = jobs.get("benchmark")
    if not isinstance(bench, dict):
        err(f"{rel}: missing 'benchmark' job")
        return

    job_if = bench.get("if")
    if not isinstance(job_if, str) or "workflow_dispatch" not in job_if or "inputs.track" not in job_if:
        err(f"{rel}: job 'benchmark' must declare a job-level if: gating workflow_dispatch and inputs.track (CRIT-1)")

    if not isinstance(bench.get("concurrency"), dict) or not bench["concurrency"].get("group"):
        err(f"{rel}: job 'benchmark' must declare shared-host concurrency (CRIT-1/OP-4)")

    job_env = bench.get("env") or {}
    if isinstance(job_env, dict):
        for var in ("TPOW_REQUIRE_CGROUP", "TPOW_PREFLIGHT_STRICT", "TPOW_GPU_INDEX"):
            val = job_env.get(var)
            if isinstance(val, str) and "vars." in val:
                err(f"{rel}: job env must not bind {var} directly to vars.* (clobbers host env to '' on upstream copies, HIGH-3)")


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

        trig = _triggers(data)
        if not trig:
            err(f"{rel}: workflow has no triggers (missing 'on:' block)")
        if "pull_request_target" in trig:
            err(f"{rel}: pull_request_target is forbidden")

        perms = data.get("permissions")
        if perms is None:
            err(f"{rel}: must declare explicit top-level permissions")
        else:
            _check_permissions(perms, f"{rel} (top-level)")
            if isinstance(perms, dict) and set(perms.keys()) != {"contents"}:
                err(f"{rel}: top-level permissions must be exactly {{contents: read}}, got {sorted(perms.keys())}")

        if wf.name == "benchmark-gpu.yml":
            _check_executor_invariants(rel, data)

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
            # Self-hosted runners execute untrusted solver code: they may only be
            # reached through the executor (workflow_call), never from push/PR events.
            if _self_hosted(job) and trig != {"workflow_call"}:
                err(f"{rel} (job {job_name}): self-hosted jobs are only allowed in the workflow_call executor (triggers: {sorted(trig)})")
            if isinstance(job_uses, str) and EXECUTOR_PATH in job_uses:
                if trig != {"workflow_dispatch"}:
                    err(f"{rel}: workflows calling the GPU executor must trigger only on workflow_dispatch (got {sorted(trig)})")
                m = EXECUTOR_RE.match(job_uses)
                if not m:
                    err(f"{rel} (job {job_name}): GPU executor must be called as <owner>/<repo>/{EXECUTOR_PATH}@main, got {job_uses!r} (H18)")
                else:
                    repo = expected_repo()
                    if repo and m.group(1).lower() != repo.lower():
                        err(f"{rel} (job {job_name}): GPU executor points at {m.group(1)!r} but this repository is {repo!r}; rewrite the owner/repo in every benchmark-<track>.yml")
                continue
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
                if isinstance(step_uses, str) and step_uses.startswith("actions/upload-artifact@"):
                    upload_path = (step.get("with") or {}).get("path")
                    if isinstance(upload_path, str) and EXPR_RE.search(upload_path):
                        err(
                            f"{rel} (job {job_name} step {idx} {step.get('name', '')!r}): "
                            "upload-artifact path must not interpolate ${{ }} expressions (CRIT-1)"
                        )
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
        if data.get("official") is True:
            if data.get("sandbox") != "bwrap":
                err(f"{rel}: official leaderboard must require sandbox='bwrap'")
            deadline = data.get("run_deadline_s")
            if not _is_int(deadline) or not (60 <= deadline <= 3600):
                err(f"{rel}: official leaderboard must declare run_deadline_s in [60, 3600], got {deadline!r}")
            mem_max = data.get("worker_memory_max_bytes")
            if not _is_int(mem_max) or not ((1 << 30) <= mem_max <= (128 << 30)):
                err(f"{rel}: official leaderboard must declare worker_memory_max_bytes in [1 GiB, 128 GiB], got {mem_max!r}")
            pids_max = data.get("worker_pids_max")
            if not _is_int(pids_max) or not (16 <= pids_max <= 4096):
                err(f"{rel}: official leaderboard must declare worker_pids_max in [16, 4096], got {pids_max!r}")
        if not _is_int(data.get("units_per_trial")) or data["units_per_trial"] < 2:
            err(f"{rel}: units_per_trial must be >= 2")
        if not _is_int(data.get("conformance_units")) or data["conformance_units"] < 1:
            err(f"{rel}: conformance_units must be >= 1")
        if not _is_int(data.get("measured_trials")) or data["measured_trials"] < 1:
            err(f"{rel}: measured_trials must be >= 1")
        if not _is_int(data.get("audit_samples_per_trial")) or data["audit_samples_per_trial"] < 1:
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


BENCHMARK_JSON_KEYS = {"schemaVersion", "name", "tracks"}
BENCHMARK_TRACK_KEYS = {
    "name",
    "description",
    "category",
    "direction",
    "editablePaths",
    "setupCommand",
    "benchmarkCommand",
    "scorePath",
    "maxSubmissionBytes",
    "minScoreImprovementBips",
    "runner",
}
BENCHMARK_RUNNER_KEYS = {
    "provider",
    "workflow",
    "maxConcurrentWorkflows",
    "scoreArtifactName",
}
DEFAULT_MAX_SUBMISSION_BYTES = 8 * 1024 * 1024


def _check_track_caller_workflow(wf_name: str, wf: dict, track_name: str) -> None:
    wf_jobs = wf.get("jobs") or {}
    if set(wf_jobs.keys()) != {"benchmark"}:
        err(f".github/workflows/{wf_name}: must define only the single 'benchmark' job, got {sorted(wf_jobs.keys())}")
    bench_job = wf_jobs.get("benchmark") or {}
    if not EXECUTOR_RE.match(str(bench_job.get("uses") or "")):
        err(f".github/workflows/{wf_name}: must call <owner>/<repo>/{EXECUTOR_PATH}@main")
    with_block = bench_job.get("with") or {}
    if with_block.get("track") != track_name:
        err(f".github/workflows/{wf_name}: with.track must equal {track_name!r}")
    if "runs_on" in with_block:
        err(f".github/workflows/{wf_name}: must not pass runs_on (derived internally by benchmark-gpu.yml)")


def check_benchmark_json(lbs: dict[str, dict], workflows: dict[str, dict]) -> None:
    path = ROOT / "benchmark.json"
    try:
        bj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        err(f"benchmark.json: invalid JSON: {e}")
        return
    if not isinstance(bj, dict):
        err("benchmark.json: top-level JSON must be an object")
        return
    unknown_top = set(bj.keys()) - BENCHMARK_JSON_KEYS
    if unknown_top:
        err(f"benchmark.json: unknown top-level keys {sorted(unknown_top)} (Yukon schemaVersion 2)")
    if bj.get("schemaVersion") != 2:
        err(f"benchmark.json: expected schemaVersion 2, got {bj.get('schemaVersion')!r}")
    tracks = bj.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        err("benchmark.json: tracks must be a non-empty list")
        return

    seen_names: set[str] = set()
    active_workflows: set[str] = set()
    for t in tracks:
        if not isinstance(t, dict):
            err("benchmark.json: each track entry must be a JSON object")
            continue
        unknown_t = set(t.keys()) - BENCHMARK_TRACK_KEYS
        if unknown_t:
            err(f"benchmark.json ({t.get('name')!r}): unknown track keys {sorted(unknown_t)} (Yukon schemaVersion 2)")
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
        if not _is_int(max_bytes) or max_bytes <= 0:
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
        if not isinstance(runner, dict):
            err(f"benchmark.json ({name}): runner must be an object")
            runner = {}
        unknown_r = set(runner.keys()) - BENCHMARK_RUNNER_KEYS
        if unknown_r:
            err(f"benchmark.json ({name}): unknown runner keys {sorted(unknown_r)} (Yukon schemaVersion 2)")
        if runner.get("provider") != "github-actions":
            err(f"benchmark.json ({name}): runner.provider must be 'github-actions'")
        if runner.get("scoreArtifactName") != "benchmark-score":
            err(f"benchmark.json ({name}): runner.scoreArtifactName must be 'benchmark-score'")
        wf_name = runner.get("workflow")
        if wf_name not in workflows:
            err(f"benchmark.json ({name}): missing workflow .github/workflows/{wf_name}")
        else:
            active_workflows.add(wf_name)
            _check_track_caller_workflow(wf_name, workflows[wf_name], name)

        check_solver_tree(ROOT / "solvers" / name, max_bytes=max_bytes)

    # Also lint and security-check scaffolded candidate track workflows (not yet
    # registered in benchmark.json) so inactive candidate tracks stay consistent.
    for wf_name, wf in sorted(workflows.items()):
        if wf_name in active_workflows or wf_name == "benchmark-gpu.yml":
            continue
        if not (wf_name.startswith("benchmark-") and wf_name.endswith(".yml")):
            continue
        cand_track = wf_name[len("benchmark-") : -len(".yml")]
        if not TRACK_RE.match(cand_track):
            err(f".github/workflows/{wf_name}: invalid candidate track name {cand_track!r}")
            continue
        _check_track_caller_workflow(wf_name, wf, cand_track)
        if cand_track not in lbs:
            err(f".github/workflows/{wf_name}: missing candidate leaderboards/{cand_track}.json")
        else:
            lb = lbs[cand_track]
            if lb.get("official") is not True or lb.get("sandbox") != "bwrap":
                err(f".github/workflows/{wf_name}: candidate leaderboards/{cand_track}.json must have official=true and sandbox='bwrap'")
        check_solver_tree(ROOT / "solvers" / cand_track, max_bytes=DEFAULT_MAX_SUBMISSION_BYTES)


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
    solvers_root = ROOT / "solvers"
    for entry in sorted(solvers_root.iterdir()):
        if entry.is_symlink() or not entry.is_dir():
            err(f"{entry.relative_to(ROOT)}: unexpected non-directory or symlink under solvers/")
        else:
            check_solver_tree(entry)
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
