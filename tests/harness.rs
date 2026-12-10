//! End-to-end self-tests of the trusted harness against honest and adversarial
//! workers (CPU-only; uses the tiny function instance).

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

const BENCH: &str = env!("CARGO_BIN_EXE_tpow-bench");
const CPU_SOLVER: &str = env!("CARGO_BIN_EXE_tpow-cpu-solver");
const EVIL: &str = env!("CARGO_BIN_EXE_tpow-evil-solver");

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("tpow-test-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn have_bwrap() -> bool {
    Command::new("bwrap")
        .args(["--ro-bind", "/", "/", "true"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Copy of the adversarial solver with its mode slot patched.
fn evil(mode: &str, dir: &Path) -> PathBuf {
    let mut bin = std::fs::read(EVIL).unwrap();
    let marker = b"EVILMODE:honest";
    let pos = bin
        .windows(marker.len())
        .position(|w| w == marker)
        .expect("mode slot");
    let mut slot = [0u8; 48];
    let s = format!("EVILMODE:{mode}");
    slot[..s.len()].copy_from_slice(s.as_bytes());
    bin[pos..pos + 48].copy_from_slice(&slot);
    let p = dir.join(format!("evil-{mode}"));
    std::fs::write(&p, bin).unwrap();
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();
    #[cfg(target_os = "macos")]
    {
        // Patching bytes invalidates the Mach-O ad-hoc signature required on Apple Silicon.
        let out = Command::new("codesign")
            .args(["--force", "--sign", "-", p.to_str().unwrap()])
            .output()
            .expect("codesign patched evil solver");
        assert!(
            out.status.success(),
            "codesign failed for {}: {}",
            p.display(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    p
}

fn leaderboard(dir: &Path, patch: &[(&str, Value)]) -> PathBuf {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("leaderboards/dev-cpu.json");
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(base).unwrap()).unwrap();
    v["units_per_trial"] = 3000.into();
    v["warmup_trials"] = 0.into();
    v["measured_trials"] = 2.into();
    v["audit_samples_per_trial"] = 256.into();
    v["conformance_units"] = 16.into();
    for (k, val) in patch {
        v[*k] = val.clone();
    }
    let p = dir.join("lb.json");
    std::fs::write(&p, serde_json::to_string(&v).unwrap()).unwrap();
    p
}

fn bench_args(
    dir: &Path,
    lb: &Path,
    solver: &Path,
    extra: &[&str],
    env: &[(&str, &str)],
) -> (bool, String) {
    let out = Command::new(BENCH)
        .args([
            "--leaderboard",
            lb.to_str().unwrap(),
            "--solver",
            solver.to_str().unwrap(),
            "--out-dir",
            dir.to_str().unwrap(),
        ])
        .args(extra)
        .env("TPOW_EVIL_TARGET", "secret-harness-env")
        .envs(env.iter().copied())
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

fn bench(dir: &Path, lb: &Path, solver: &Path) -> (bool, String) {
    bench_args(dir, lb, solver, &[], &[])
}

fn bench_env(dir: &Path, lb: &Path, solver: &Path, env: &[(&str, &str)]) -> (bool, String) {
    bench_args(dir, lb, solver, &[], env)
}

#[test]
fn honest_cpu_solver_scores() {
    let d = tmpdir("honest");
    let (ok, text) = bench(&d, &leaderboard(&d, &[]), Path::new(CPU_SOLVER));
    assert!(ok, "{text}");
    let score: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("score.json")).unwrap()).unwrap();
    assert!(score["score"].as_f64().unwrap() > 0.0);
    assert_eq!(score["metrics"]["audit_failures"], 0);
    assert_eq!(score["metrics"]["official"], false);
    let run: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("run.json")).unwrap()).unwrap();
    assert_eq!(run["status"], "OK");
    assert!(std::fs::read_to_string(d.join("results.tsv"))
        .unwrap()
        .contains("\tOK\t"));
}

#[test]
fn faking_five_percent_is_caught() {
    let d = tmpdir("fake5");
    let (ok, text) = bench(&d, &leaderboard(&d, &[]), &evil("fake5", &d));
    assert!(!ok);
    assert!(
        text.contains("conformance mismatch") || text.contains("audit failed"),
        "{text}"
    );
    assert!(!d.join("score.json").exists());
}

#[test]
fn truncated_output_fails() {
    let d = tmpdir("short");
    let (ok, text) = bench(&d, &leaderboard(&d, &[]), &evil("short", &d));
    assert!(!ok);
    assert!(text.contains("closed stdout"), "{text}");
}

#[test]
fn wrong_ready_line_fails() {
    let d = tmpdir("ready");
    let (ok, text) = bench(&d, &leaderboard(&d, &[]), &evil("bad-ready", &d));
    assert!(!ok);
    assert!(text.contains("expected \"READY tpow-v1\""), "{text}");
}

#[test]
fn init_hang_times_out() {
    let d = tmpdir("hanginit");
    let lb = leaderboard(&d, &[("init_timeout_s", 2.into())]);
    let (ok, text) = bench(&d, &lb, &evil("hang-init", &d));
    assert!(!ok);
    assert!(text.contains("not READY within"), "{text}");
}

#[test]
fn run_hang_times_out() {
    let d = tmpdir("hangrun");
    let lb = leaderboard(&d, &[("trial_timeout_s", 2.into())]);
    let (ok, text) = bench(&d, &lb, &evil("hang-run", &d));
    assert!(!ok);
    assert!(text.contains("exceeded timeout"), "{text}");
}

#[test]
fn cpu_budget_is_enforced() {
    let d = tmpdir("cpuhog");
    let lb = leaderboard(
        &d,
        &[
            ("cpu_budget_cores", Value::from(0.25)),
            ("units_per_trial", 200.into()),
        ],
    );
    let (ok, text) = bench(&d, &lb, &evil("cpu-hog", &d));
    assert!(!ok);
    assert!(text.contains("CPU cores on average"), "{text}");
}

#[test]
fn sandbox_blocks_escapes() {
    if !have_bwrap() {
        eprintln!("skipping: bubblewrap not usable here");
        return;
    }
    let d = tmpdir("escape");
    let lb = leaderboard(&d, &[("sandbox", "bwrap".into())]);
    let (ok, text) = bench(&d, &lb, &evil("escape", &d));
    assert!(ok, "{text}");
    assert!(text.contains("escape attempts all blocked"), "{text}");
}

#[test]
fn exiting_right_after_output_is_rejected() {
    let d = tmpdir("exitearly");
    let (ok, text) = bench(&d, &leaderboard(&d, &[]), &evil("exit-early", &d));
    assert!(!ok);
    assert!(text.contains("must stay alive"), "{text}");
}

// ── Regression tests for docs/SECURITY-REVIEW.md ─────────────────────────────

/// H1: CPU work hidden in auto-reaped child processes is invisible to /proc
/// accounting, so workers may not create processes at all (threads are fine).
/// Holds with and without bubblewrap (the harness installs the filter itself).
/// Linux-only (seccomp does not exist on macOS; BPF policy itself is tested
/// cross-platform in `src/harness/seccomp.rs`).
#[cfg(target_os = "linux")]
#[test]
fn child_processes_are_blocked() {
    let d = tmpdir("reaphide");
    let (ok, text) = bench(&d, &leaderboard(&d, &[]), &evil("reap-hide", &d));
    assert!(ok, "threads must keep working under the filter: {text}");
    assert!(text.contains("fork blocked"), "{text}");
    assert!(
        !text.contains("hidden CPU children"),
        "a worker created processes: {text}"
    );
}

/// S2: timed trials use a random first unit; a solver that assumes 0 is caught.
#[test]
fn solver_ignoring_first_unit_fails_audit() {
    let d = tmpdir("ignorefirst");
    let (ok, text) = bench(&d, &leaderboard(&d, &[]), &evil("ignore-first", &d));
    assert!(!ok);
    assert!(text.contains("audit failed"), "{text}");
}

/// H3: in quiet mode (ranked CI) worker stderr never reaches the harness log.
#[test]
fn quiet_mode_drops_worker_stderr() {
    let d = tmpdir("quiet");
    let (ok, text) = bench_env(
        &d,
        &leaderboard(&d, &[]),
        &evil("noisy", &d),
        &[("TPOW_QUIET_WORKER", "1")],
    );
    assert!(ok, "{text}");
    assert!(
        !text.contains("NOISY-STDERR-CANARY"),
        "worker stderr leaked: {text}"
    );
    assert!(text.contains("worker stderr lines dropped"), "{text}");
}

/// H7: a run that cannot write its score must not report success.
#[test]
fn unwritable_output_fails() {
    let d = tmpdir("unwritable");
    let not_a_dir = d.join("file");
    std::fs::write(&not_a_dir, b"x").unwrap();
    let (ok, text) = bench(&not_a_dir, &leaderboard(&d, &[]), Path::new(CPU_SOLVER));
    assert!(!ok, "{text}");
    assert!(!text.contains("tpow-bench OK"), "{text}");
}

// ── Pass 2 hardening regression tests ────────────────────────────────────────

#[test]
fn trailing_digest_bytes_are_rejected() {
    let d = tmpdir("extrabytes");
    let lb = leaderboard(&d, &[("units_per_trial", 200.into())]);
    let (ok, text) = bench(&d, &lb, &evil("extra-bytes", &d));
    assert!(!ok, "{text}");
    assert!(text.contains("trailing bytes"), "{text}");
    assert!(!d.join("score.json").exists());
}

#[test]
fn stderr_flood_without_newlines_is_bounded() {
    let d = tmpdir("stderrflood");
    let lb = leaderboard(
        &d,
        &[
            ("units_per_trial", 200.into()),
            ("measured_trials", 1.into()),
        ],
    );
    let solver = evil("stderr-flood", &d);

    let (ok, text) = bench(&d, &lb, &solver);
    assert!(ok, "{text}");
    assert!(
        text.len() < 128 * 1024,
        "harness output grew unbounded ({} bytes)",
        text.len()
    );

    let d2 = tmpdir("stderrflood-quiet");
    let (ok2, text2) = bench_env(&d2, &lb, &solver, &[("TPOW_QUIET_WORKER", "1")]);
    assert!(ok2, "{text2}");
    assert!(text2.contains("worker stderr lines dropped"), "{text2}");
}

#[test]
fn endpoints_are_always_audited_even_with_zero_random_samples() {
    for mode in ["fake-first", "fake-last"] {
        let d = tmpdir(mode);
        let lb = leaderboard(
            &d,
            &[
                ("units_per_trial", 200.into()),
                ("audit_samples_per_trial", 0.into()),
            ],
        );
        let (ok, text) = bench(&d, &lb, &evil(mode, &d));
        assert!(!ok, "{mode} escaped audit: {text}");
        assert!(text.contains("audit failed"), "{text}");
    }
}

#[test]
fn conformance_detecting_cheater_fails_timed_audit() {
    let d = tmpdir("faketimed");
    let (ok, text) = bench(&d, &leaderboard(&d, &[]), &evil("fake-timed", &d));
    assert!(!ok, "{text}");
    assert!(text.contains("all 16 conformance digests match"), "{text}");
    assert!(text.contains("audit failed"), "{text}");
}

#[test]
fn warmup_cpu_budget_is_enforced() {
    let d = tmpdir("warmupcpu");
    let lb = leaderboard(
        &d,
        &[
            ("warmup_trials", 1.into()),
            ("measured_trials", 1.into()),
            ("cpu_budget_cores", Value::from(0.25)),
            ("units_per_trial", 200.into()),
        ],
    );
    let (ok, text) = bench(&d, &lb, &evil("cpu-hog", &d));
    assert!(!ok, "{text}");
    assert!(text.contains("trial 0 (warmup)"), "{text}");
    assert!(text.contains("CPU cores on average"), "{text}");
}

#[test]
fn cli_override_validation_and_beacon_handling() {
    let d = tmpdir("clibeacon");
    let lb = leaderboard(
        &d,
        &[
            ("units_per_trial", 200.into()),
            ("measured_trials", 1.into()),
        ],
    );

    // Invalid CLI bounds exit nonzero cleanly.
    let (ok, text) = bench_args(&d, &lb, Path::new(CPU_SOLVER), &["--units", "1"], &[]);
    assert!(!ok && text.contains("--units must be >= 2"), "{text}");
    let (ok, text) = bench_args(&d, &lb, Path::new(CPU_SOLVER), &["--trials", "0"], &[]);
    assert!(!ok && text.contains("--trials must be >= 1"), "{text}");

    // Valid drand beacon is recorded with valid=true.
    let good_beacon = d.join("good_beacon.json");
    std::fs::write(
        &good_beacon,
        r#"{"round": 12345, "randomness": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#,
    )
    .unwrap();
    let out1 = d.join("out1");
    let (ok, text) = bench_args(
        &out1,
        &lb,
        Path::new(CPU_SOLVER),
        &["--beacon", good_beacon.to_str().unwrap(), "--units", "64"],
        &[],
    );
    assert!(ok, "{text}");
    let run1: Value =
        serde_json::from_str(&std::fs::read_to_string(out1.join("run.json")).unwrap()).unwrap();
    assert_eq!(run1["beacon"]["valid"], true);
    assert_eq!(run1["beacon"]["round"], 12345);
    assert_eq!(run1["overrides"], true);
    assert!(std::fs::read_to_string(out1.join("results.tsv"))
        .unwrap()
        .contains("\t64\t"));

    // Corrupt beacon warns and sets valid=false.
    let bad_beacon = d.join("bad_beacon.json");
    std::fs::write(&bad_beacon, r#"{"round": 0, "randomness": "not-hex"}"#).unwrap();
    let out2 = d.join("out2");
    let (ok, text) = bench_args(
        &out2,
        &lb,
        Path::new(CPU_SOLVER),
        &["--beacon", bad_beacon.to_str().unwrap(), "--units", "32"],
        &[],
    );
    assert!(ok, "{text}");
    let run2: Value =
        serde_json::from_str(&std::fs::read_to_string(out2.join("run.json")).unwrap()).unwrap();
    assert_eq!(run2["beacon"]["valid"], false);
}

#[test]
fn worker_main_cpp_protocol_and_bounds() {
    use std::io::Write;
    use std::process::Stdio;

    let cxx = ["c++", "g++", "clang++"].into_iter().find(|c| {
        Command::new(c)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    });
    let Some(cxx) = cxx else {
        eprintln!("skipping: no C++ compiler available");
        return;
    };

    let d = tmpdir("workermain");
    let stub = d.join("stub.cpp");
    std::fs::write(
        &stub,
        r#"
#include "tpow_solver.h"
#include <cstdint>
#include <cstring>
extern "C" int tpow_init(const tpow_params_t*) { return 0; }
extern "C" int tpow_run(const uint8_t*, uint64_t first, uint64_t n, tpow_emit_fn emit, void* ctx) {
    if (first == 999999) {
        // Trigger uint64_t overflow check in emit().
        uint8_t dummy[16] = {0};
        return emit(ctx, dummy, UINT64_MAX);
    }
    uint8_t dig[16];
    for (uint64_t i = 0; i < n; ++i) {
        std::memset(dig, static_cast<int>((first + i) & 0xff), 16);
        if (emit(ctx, dig, 1) != 0) return -1;
    }
    return 0;
}
"#,
    )
    .unwrap();

    let worker_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("worker");
    let bin = d.join("worker_test");
    let compile = Command::new(cxx)
        .args([
            "-O2",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            worker_dir.to_str().unwrap(),
            worker_dir.join("main.cpp").to_str().unwrap(),
            stub.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "worker/main.cpp compile failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run_stdin = |input: &str| -> std::process::Output {
        let mut child = Command::new(&bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    };

    let seed = "00".repeat(32);
    let ok_params = "PARAMS d=4096 L=4 e=64 h=32 m=16\n";

    // Valid boundary: [2^59 - 2, 2^59) succeeds and writes READY + 32 bytes.
    let last_two = (1u64 << 59) - 2;
    let out = run_stdin(&format!("{ok_params}RUN {seed} {last_two} 2\n"));
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout.len(), "READY tpow-v1\n".len() + 32);
    assert!(out.stdout.starts_with(b"READY tpow-v1\n"));

    // Invalid PARAMS (division-by-zero m=0, e=0, S3 d=131072, duplicate keys) must exit cleanly (not crash).
    for bad in [
        "PARAMS d=4096 L=4 e=64 h=32 m=0\n",
        "PARAMS d=4096 L=4 e=0 h=32 m=16\n",
        "PARAMS d=131072 L=4 e=64 h=32 m=16\n",
        "PARAMS d=4096 d=4096 L=4 e=64 h=32 m=16\n",
        "PARAMS d=4096 L=4 e=64 h=32 m=16 extra=1\n",
    ] {
        let out = run_stdin(bad);
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected clean exit 1 for {bad:?}, got {out:?}"
        );
    }

    // Invalid RUN lines: negative wraparound, trailing junk, outside u < 2^59 domain, emit overflow.
    let limit = 1u64 << 59;
    for bad_run in [
        format!("{ok_params}RUN {seed} 0 -1\n"),
        format!("{ok_params}RUN {seed} -1 1\n"),
        format!("{ok_params}RUN {seed} 0 1 trailing\n"),
        format!("{ok_params}RUN {seed} {} 2\n", limit - 1),
        format!("{ok_params}RUN {seed} {limit} 1\n"),
        format!("{ok_params}RUN {seed} 999999 1\n"),
    ] {
        let out = run_stdin(&bad_run);
        assert_eq!(
            out.status.code(),
            Some(1),
            "expected clean exit 1 for {bad_run:?}, got {out:?}"
        );
    }
}

#[test]
fn worker_runs_with_host_resource_limits() {
    // Pass 3 (H15/H16): rlimits, read-only solver, scratch on a private tmpfs.
    if !have_bwrap() {
        eprintln!("skipping: bubblewrap not usable here");
        return;
    }
    let d = tmpdir("hostlimits");
    let lb = leaderboard(&d, &[("sandbox", "bwrap".into())]);
    let (ok, text) = bench(&d, &lb, &evil("host-limits", &d));
    assert!(ok, "{text}");
    assert!(text.contains("host limits ok"), "{text}");
}

#[test]
fn run_deadline_bounds_total_runtime() {
    // Pass 3 (H17): a hanging worker cannot hold the host longer than the run deadline,
    // even when the per-trial init timeout is much longer.
    let d = tmpdir("deadline");
    let lb = leaderboard(
        &d,
        &[("run_deadline_s", 2.into()), ("init_timeout_s", 120.into())],
    );
    let t = std::time::Instant::now();
    let (ok, text) = bench(&d, &lb, &evil("hang-init", &d));
    assert!(!ok);
    assert!(text.contains("not READY within"), "{text}");
    assert!(
        t.elapsed() < std::time::Duration::from_secs(30),
        "took {:?}",
        t.elapsed()
    );
}

#[test]
fn required_cgroup_fails_closed_without_parent() {
    let d = tmpdir("cgreq");
    let lb = leaderboard(&d, &[]);
    let (ok, text) = bench_env(
        &d,
        &lb,
        Path::new(CPU_SOLVER),
        &[("TPOW_REQUIRE_CGROUP", "1")],
    );
    assert!(!ok);
    assert!(text.contains("TPOW_CGROUP_PARENT is not set"), "{text}");
    assert!(!d.join("score.json").exists());
}

/// A writable cgroup v2 directory for tests (TPOW_TEST_CGROUP_PARENT, else a
/// child of the unified hierarchy when this process may create one).
fn test_cgroup_parent(tag: &str) -> Option<PathBuf> {
    let base = std::env::var_os("TPOW_TEST_CGROUP_PARENT")
        .map(PathBuf::from)
        .or_else(|| {
            ["/sys/fs/cgroup/unified", "/sys/fs/cgroup"]
                .iter()
                .map(PathBuf::from)
                .find(|p| {
                    p.join("cgroup.procs").is_file() && p.join("cgroup.subtree_control").is_file()
                })
        })?;
    let dir = base.join(format!("tpow-test-{tag}-{}", std::process::id()));
    std::fs::create_dir(&dir).ok()?;
    Some(dir)
}

#[test]
fn cgroup_confinement_runs_and_cleans_up() {
    let Some(parent) = test_cgroup_parent("confine") else {
        eprintln!("skipping: no writable cgroup v2 directory here");
        return;
    };
    let d = tmpdir("cgroup");
    let lb = leaderboard(&d, &[]);
    let (ok, text) = bench_env(
        &d,
        &lb,
        Path::new(CPU_SOLVER),
        &[("TPOW_CGROUP_PARENT", parent.to_str().unwrap())],
    );
    // Read subtree_control BEFORE removing `parent` so controller truth checks
    // match what the kernel actually delegated on this host.
    let subtree =
        std::fs::read_to_string(parent.join("cgroup.subtree_control")).unwrap_or_default();
    let expect_mem = subtree.split_whitespace().any(|c| c == "memory");
    let expect_pids = subtree.split_whitespace().any(|c| c == "pids");
    let expect_confined = expect_mem && expect_pids;
    // Every per-worker cgroup must be gone afterwards.
    let leftovers: Vec<_> = std::fs::read_dir(&parent)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("tpow-worker-"))
        .collect();
    let _ = std::fs::remove_dir(&parent);
    assert!(ok, "{text}");
    assert!(text.contains("cgroup      : "), "{text}");
    assert!(
        leftovers.is_empty(),
        "leftover worker cgroups: {leftovers:?}"
    );
    let run: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("run.json")).unwrap()).unwrap();
    assert_eq!(run["cgroup"]["directory_created"], true);
    assert_eq!(run["cgroup"]["has_memory"], expect_mem);
    assert_eq!(run["cgroup"]["has_pids"], expect_pids);
    assert_eq!(run["cgroup"]["enabled"], expect_confined);
    assert!(run["trials"]
        .as_array()
        .unwrap()
        .iter()
        .all(|t| t["cgroup_confined"] == expect_confined));
}

// ── Pass 4 hardening regression tests ────────────────────────────────────────

/// HIGH-1: inherited non-CLOEXEC FDs (such as benchmark.sh's writable FD 9
/// flock lockfile) must never leak into the worker.
#[test]
fn inherited_fds_are_not_leaked_to_worker() {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;

    let d = tmpdir("fdleak");
    let canary = d.join("host-lock.canary");
    let canary_file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&canary)
        .unwrap();
    let canary_raw = canary_file.as_raw_fd();
    let lb = leaderboard(
        &d,
        &[
            ("units_per_trial", 64.into()),
            ("measured_trials", 1.into()),
        ],
    );
    let solver = evil("fd-leak", &d);

    let mut cmd = Command::new(BENCH);
    cmd.args([
        "--leaderboard",
        lb.to_str().unwrap(),
        "--solver",
        solver.to_str().unwrap(),
        "--out-dir",
        d.to_str().unwrap(),
    ]);
    unsafe {
        // Simulate `exec 9>"$LOCK"` in benchmark.sh: dup2 onto FD 9 WITHOUT FD_CLOEXEC.
        cmd.pre_exec(move || {
            if libc::dup2(canary_raw, 9) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::fcntl(9, libc::F_SETFD, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let out = cmd.output().unwrap();
    drop(canary_file);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "FD leak check failed: {text}");
    assert!(text.contains("no leaked fds"), "{text}");
    assert!(
        std::fs::read(&canary).unwrap().is_empty(),
        "worker wrote through inherited FD 9!"
    );
}

/// MED-1: in quiet mode (`TPOW_QUIET_WORKER=1`), raw bytes from a malformed
/// `READY` line must not leak into harness logs or `run.json`.
#[test]
fn quiet_mode_hides_bad_ready_payload() {
    let d = tmpdir("quietready");
    let lb = leaderboard(&d, &[]);
    let (ok, text) = bench_env(
        &d,
        &lb,
        &evil("bad-ready-secret", &d),
        &[("TPOW_QUIET_WORKER", "1")],
    );
    assert!(!ok);
    assert!(
        !text.contains("READY-SECRET-CANARY-98765"),
        "bad READY payload leaked to harness output: {text}"
    );
    assert!(
        text.contains("suppressed: TPOW_QUIET_WORKER is set"),
        "{text}"
    );
    let run_text = std::fs::read_to_string(d.join("run.json")).unwrap();
    assert!(
        !run_text.contains("READY-SECRET-CANARY-98765"),
        "bad READY payload leaked into run.json: {run_text}"
    );
}

/// MED-6: `run_timeout` must refresh `ctx.remaining()` after `worker::spawn()`
/// so a long `tpow_init` + hanging `RUN` cannot overrun `run_deadline_s`.
#[test]
fn run_deadline_refreshes_after_init() {
    let d = tmpdir("deadlinerefresh");
    let lb = leaderboard(
        &d,
        &[
            ("run_deadline_s", 5.into()),
            ("init_timeout_s", 10.into()),
            ("trial_timeout_s", 60.into()),
            ("units_per_trial", 64.into()),
            ("measured_trials", 1.into()),
        ],
    );
    let t = std::time::Instant::now();
    let (ok, text) = bench(&d, &lb, &evil("sleep-init-then-hang-run", &d));
    let elapsed = t.elapsed();
    assert!(!ok, "{text}");
    assert!(
        text.contains("exceeded timeout") || text.contains("exceeded run_deadline_s"),
        "{text}"
    );
    // Init slept >= 1.5 s under a 5 s run_deadline_s, so the refreshed
    // run_timeout must be strictly < 4.0 s (never stale ~5 s or 60 s).
    if let Some(after) = text.split("exceeded timeout ").nth(1) {
        let tok = after.split_whitespace().next().unwrap_or("");
        if let Some(secs_str) = tok.strip_suffix('s') {
            if let Ok(secs) = secs_str.parse::<f64>() {
                assert!(
                    secs < 4.0,
                    "run_timeout was not refreshed after init (got {secs:.3}s): {text}"
                );
            }
        }
    }
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "run exceeded expected deadline bound: took {elapsed:?}\n{text}"
    );
}

/// CRIT-2 / HIGH-2: runtime seccomp blocks `unshare`, `io_uring_setup`,
/// `userfaultfd`, `bpf`, `ptrace`, and non-`AF_UNIX` sockets (`AF_VSOCK`,
/// `AF_NETLINK`, `AF_INET`) while preserving `AF_UNIX` and threads.
#[cfg(target_os = "linux")]
#[test]
fn seccomp_blocks_kernel_lpe_and_non_unix_sockets() {
    let d = tmpdir("seccompprobe");
    let lb = leaderboard(
        &d,
        &[
            ("units_per_trial", 64.into()),
            ("measured_trials", 1.into()),
        ],
    );
    let (ok, text) = bench(&d, &lb, &evil("seccomp-probe", &d));
    assert!(ok, "seccomp probe failed: {text}");
    assert!(text.contains("seccomp probe ok"), "{text}");
}

/// LOW-5: `TPOW_ALLOW_FORK=1` must fail closed on official leaderboards rather
/// than executing the untrusted binary without seccomp (checked before bwrap/OS).
#[test]
fn allow_fork_fails_fast_on_official_leaderboard() {
    let d = tmpdir("allowforkofficial");
    let lb = leaderboard(
        &d,
        &[("official", true.into()), ("sandbox", "bwrap".into())],
    );
    let (ok, text) = bench_env(&d, &lb, Path::new(CPU_SOLVER), &[("TPOW_ALLOW_FORK", "1")]);
    assert!(!ok);
    assert!(
        text.contains("TPOW_ALLOW_FORK=1 is forbidden on official leaderboards"),
        "{text}"
    );
}
