//! TRUSTED benchmark harness for TPoW.
//!
//!   tpow-bench --leaderboard leaderboards/h100-sxm.json --solver build/solver \
//!              [--beacon build/beacon.json] [--note "..."] [--gpu-index 0] \
//!              [--units N] [--warmup N] [--trials N] [--audit N]   (dev overrides: never official)
//!
//! Sequence (docs/HARNESS.md): hardware checks -> conformance run (fixed public
//! seed, every unit checked) -> warm-up trials -> measured trials. Every trial
//! runs in a FRESH sandboxed worker; the private seed is drawn only after the
//! worker is READY; the external clock runs from writing RUN to receiving the
//! last digest byte; outputs are audited on the CPU against the reference.
//! Score = median verified effective INT8 TOPS over measured trials.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tpow::harness::config::{Leaderboard, MAX_FIRST_UNIT};
use tpow::harness::gpu::{self, GpuInfo, Sampler, TelemetrySummary};
use tpow::harness::stats::{median, quantile};
use tpow::harness::worker::{self, WorkerSetup};
use tpow::harness::{rng, sandbox, seccomp};
use tpow::hexutil::{from_hex, to_hex};
use tpow::spec::{DIGEST_BYTES, SEED_PREFIX};
use tpow::{Model, Params};

struct Args {
    leaderboard: String,
    solver: PathBuf,
    beacon: Option<String>,
    note: String,
    gpu_index: u32,
    units: Option<u64>,
    warmup: Option<u32>,
    trials: Option<u32>,
    audit: Option<u64>,
    out_dir: PathBuf,
}

fn usage() -> ! {
    eprintln!("usage: tpow-bench --leaderboard <json> --solver <exe> [--beacon <json>] [--note <text>] [--gpu-index N] [--units N] [--warmup N] [--trials N] [--audit N] [--out-dir DIR]");
    std::process::exit(2)
}

fn parse_args() -> Args {
    let mut a = Args {
        leaderboard: String::new(),
        solver: PathBuf::new(),
        beacon: None,
        note: String::new(),
        gpu_index: std::env::var("TPOW_GPU_INDEX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0),
        units: None,
        warmup: None,
        trials: None,
        audit: None,
        out_dir: PathBuf::from("."),
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        let (k, val) = match v[i].split_once('=') {
            Some((k, x)) => (k.to_string(), Some(x.to_string())),
            None => (v[i].clone(), None),
        };
        let mut take = || -> String {
            if let Some(x) = val.clone() {
                x
            } else {
                i += 1;
                v.get(i).cloned().unwrap_or_else(|| usage())
            }
        };
        match k.as_str() {
            "--leaderboard" => a.leaderboard = take(),
            "--solver" => a.solver = PathBuf::from(take()),
            "--beacon" => a.beacon = Some(take()),
            "--note" => a.note = take(),
            "--gpu-index" => a.gpu_index = take().parse().unwrap_or_else(|_| usage()),
            "--units" => a.units = Some(take().parse().unwrap_or_else(|_| usage())),
            "--warmup" => a.warmup = Some(take().parse().unwrap_or_else(|_| usage())),
            "--trials" => a.trials = Some(take().parse().unwrap_or_else(|_| usage())),
            "--audit" => a.audit = Some(take().parse().unwrap_or_else(|_| usage())),
            "--out-dir" => a.out_dir = PathBuf::from(take()),
            "-h" | "--help" => usage(),
            _ => {
                eprintln!("unknown argument {k}");
                usage()
            }
        }
        i += 1;
    }
    if a.leaderboard.is_empty() || a.solver.as_os_str().is_empty() {
        usage()
    }
    a.note = a.note.replace(['\t', '\n'], " ");
    a
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn git_commit() -> String {
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "nogit".into())
}

fn sha256_file(p: &Path) -> String {
    std::fs::read(p)
        .map(|b| to_hex(&Sha256::digest(&b)))
        .unwrap_or_else(|_| "unreadable".into())
}

/// Maximum accepted size of a drand beacon JSON file (matches `benchmark.sh`'s
/// `curl --max-filesize 65536`).
const MAX_BEACON_BYTES: u64 = 65_536;

/// Beacon round + 32-byte randomness from a drand `public/latest` JSON.
/// Returns `(round, randomness, sanitized_json, valid)`.
///
/// Caps file size at `MAX_BEACON_BYTES` and retains only validated fields
/// (`round`, `randomness`, optional hex `signature`) so an untrusted or
/// oversized response cannot bloat harness memory or `run.json`.
fn load_beacon(path: &Option<String>) -> (u64, [u8; 32], Value, bool) {
    let Some(p) = path else {
        return (0, [0u8; 32], Value::Null, false);
    };
    use std::io::Read;
    let file = match std::fs::File::open(p) {
        Ok(f) => f,
        Err(_) => {
            eprintln!("warning: could not read beacon file {p}; using none");
            return (0, [0u8; 32], Value::Null, false);
        }
    };
    if let Ok(meta) = file.metadata() {
        if meta.len() > MAX_BEACON_BYTES {
            eprintln!(
                "warning: beacon file {p} exceeds {MAX_BEACON_BYTES} bytes ({}); using none",
                meta.len()
            );
            return (0, [0u8; 32], Value::Null, false);
        }
    }
    let mut raw = Vec::new();
    if file
        .take(MAX_BEACON_BYTES + 1)
        .read_to_end(&mut raw)
        .is_err()
        || raw.len() as u64 > MAX_BEACON_BYTES
    {
        eprintln!(
            "warning: beacon file {p} unreadable or exceeds {MAX_BEACON_BYTES} bytes; using none"
        );
        return (0, [0u8; 32], Value::Null, false);
    }
    let parsed = std::str::from_utf8(&raw)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(t).ok());
    match parsed {
        Some(v) => {
            let round = v["round"].as_u64().unwrap_or(0);
            let rnd = v["randomness"]
                .as_str()
                .and_then(|s| from_hex(s).ok())
                .filter(|b| b.len() == 32);
            match rnd {
                Some(b) if round > 0 => {
                    let arr: [u8; 32] = b.try_into().unwrap();
                    let sig = v["signature"]
                        .as_str()
                        .filter(|s| s.len() <= 512 && from_hex(s).is_ok())
                        .map(str::to_ascii_lowercase);
                    let sanitized = match sig {
                        Some(s) => json!({
                            "round": round,
                            "randomness": to_hex(&arr),
                            "signature": s,
                        }),
                        None => json!({
                            "round": round,
                            "randomness": to_hex(&arr),
                        }),
                    };
                    (round, arr, sanitized, true)
                }
                _ => {
                    eprintln!(
                        "warning: beacon file {p} missing positive round or 32-byte randomness; using none"
                    );
                    (0, [0u8; 32], Value::Null, false)
                }
            }
        }
        None => {
            eprintln!("warning: could not parse beacon file {p}; using none");
            (0, [0u8; 32], Value::Null, false)
        }
    }
}

/// seed_t = SHA-256("tpow/v1S" || beacon_randomness || le64(round) || nonce_t || le32(t))
fn derive_seed(beacon: &[u8; 32], round: u64, nonce: &[u8; 32], trial: u32) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(SEED_PREFIX);
    h.update(beacon);
    h.update(round.to_le_bytes());
    h.update(nonce);
    h.update(trial.to_le_bytes());
    h.finalize().into()
}

/// Parse an optional `TPOW_GPU_MINOR` override: unset or empty means auto-detect;
/// any non-empty invalid value fails closed.
fn parse_gpu_minor_override(
    raw: Result<String, std::env::VarError>,
) -> Result<Option<u32>, String> {
    match raw {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err("invalid non-UTF-8 TPOW_GPU_MINOR".into()),
        Ok(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                trimmed.parse::<u32>().map(Some).map_err(|_| {
                    format!("invalid TPOW_GPU_MINOR {s:?}: expected non-negative integer")
                })
            }
        }
    }
}

/// Power-limit gate: both values must be finite and within 1 W.
fn power_limit_matches(limit_w: f64, want_w: f64) -> bool {
    limit_w.is_finite() && want_w.is_finite() && (limit_w - want_w).abs() <= 1.0
}

/// Physical ceiling for one trial (TOPS):
/// `peak * max(1.0, max_sm_clock / ref_clock) * 1.03 + ceiling_extra_tops`.
fn physical_ceiling_tops(
    peak_tops: f64,
    ref_clock_mhz: f64,
    max_sm_clock_mhz: Option<f64>,
    extra_tops: f64,
) -> f64 {
    let max_clock = max_sm_clock_mhz
        .filter(|c| c.is_finite())
        .unwrap_or(ref_clock_mhz);
    peak_tops * (max_clock / ref_clock_mhz).max(1.0) * 1.03 + extra_tops
}

struct Ctx {
    args: Args,
    lb: Leaderboard,
    params: Params,
    n_units: u64,
    gpu: Option<GpuInfo>,
    use_bwrap: bool,
    seccomp_active: bool,
    quiet_stderr: bool,
    results_tsv: PathBuf,
    cgroup: tpow::harness::cgroup::CgroupConfig,
    /// Start of the run; everything must finish within `lb.run_deadline_s` (H17).
    started: std::time::Instant,
}

impl Ctx {
    /// Time left before `run_deadline_s`; fails the run once it is exhausted.
    fn remaining(&self) -> Option<Duration> {
        Duration::from_secs(self.lb.run_deadline_s).checked_sub(self.started.elapsed())
    }
}

fn fail(ctx: &Ctx, reason: &str, report: &mut Value) -> ! {
    eprintln!("\n!! tpow-bench FAILED: {reason}");
    report["status"] = json!("FAIL");
    report["fail_reason"] = json!(reason);
    write_json(&ctx.args.out_dir.join("run.json"), report);
    append_tsv(
        ctx,
        "FAIL",
        None,
        None,
        &format!("{} | {}", ctx.args.note, reason),
    );
    std::process::exit(1)
}

fn write_json(p: &Path, v: &Value) -> bool {
    let fname = p
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output.json");
    let tmp = p.with_file_name(format!(".{fname}.tmp.{}", std::process::id()));
    let body = serde_json::to_string_pretty(v).unwrap() + "\n";
    let ok = std::fs::write(&tmp, body).is_ok() && std::fs::rename(&tmp, p).is_ok();
    if !ok {
        let _ = std::fs::remove_file(&tmp);
        eprintln!("warning: could not write {}", p.display());
    }
    ok
}

fn append_tsv(ctx: &Ctx, status: &str, score: Option<f64>, median_s: Option<f64>, note: &str) {
    let new = !ctx.results_tsv.exists();
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&ctx.results_tsv)
    {
        if new {
            let _ = writeln!(
                f,
                "timestamp\tcommit\tleaderboard\tstatus\tscore_tops\tmedian_s\tunits\tgpu\tnote"
            );
        }
        let _ = writeln!(
            f,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            now_unix(),
            git_commit(),
            ctx.lb.name,
            status,
            score.map(|s| format!("{s:.3}")).unwrap_or_default(),
            median_s.map(|s| format!("{s:.4}")).unwrap_or_default(),
            ctx.n_units,
            ctx.gpu
                .as_ref()
                .map(|g| g.name.clone())
                .unwrap_or_else(|| "none".into()),
            note.replace(['\t', '\n'], " ")
        );
    }
}

/// `TPOW_ALLOW_FORK=1` disables the no-new-processes filter (debugging only;
/// such runs are never official because the CPU budget is then unenforceable).
fn allow_fork() -> bool {
    std::env::var_os("TPOW_ALLOW_FORK").is_some_and(|v| v == "1")
}

fn setup_for<'a>(ctx: &'a Ctx, label: &str) -> WorkerSetup<'a> {
    // Never let a single worker outlive the whole-run deadline (H17).
    let left = ctx.remaining().unwrap_or(Duration::from_millis(1));
    WorkerSetup {
        solver: &ctx.args.solver,
        params: ctx.params,
        gpu_uuid: ctx.gpu.as_ref().map(|g| g.uuid.as_str()),
        gpu_minor: ctx.gpu.as_ref().and_then(|g| g.device_minor),
        use_bwrap: ctx.use_bwrap,
        user_namespace: ctx.lb.sandbox_user_namespace,
        init_timeout: Duration::from_secs(ctx.lb.init_timeout_s).min(left),
        stderr_prefix: format!("[worker:{label}]"),
        forbid_processes: ctx.seccomp_active,
        quiet_stderr: ctx.quiet_stderr,
        cgroup: Some(&ctx.cgroup),
    }
}

/// Freshly clamp `trial_timeout_s` against the remaining `run_deadline_s`
/// right before `RUN`, after `worker::spawn()` and `thermal_gate()` finish.
fn refreshed_run_timeout(ctx: &Ctx) -> Option<Duration> {
    ctx.remaining()
        .map(|left| Duration::from_secs(ctx.lb.trial_timeout_s).min(left))
}

/// Compare solver digests against the reference on `indices`; returns mismatches.
fn audit(
    model: &Model,
    digests: &[u8],
    first_unit: u64,
    indices: &[u64],
) -> Vec<(u64, String, String)> {
    let units: Vec<u64> = indices.iter().map(|&i| first_unit + i).collect();
    let want = model.unit_digests(&units);
    let mut bad = Vec::new();
    for ((&i, &u), w) in indices.iter().zip(&units).zip(&want) {
        let got = &digests[i as usize * DIGEST_BYTES..(i as usize + 1) * DIGEST_BYTES];
        if got != w {
            bad.push((u, to_hex(got), to_hex(w)));
        }
    }
    bad
}

fn main() {
    let args = parse_args();
    let lb = Leaderboard::load(&args.leaderboard).unwrap_or_else(|e| {
        eprintln!("tpow-bench: {e}");
        std::process::exit(2)
    });
    let params = Params::by_name(&lb.function).unwrap();
    let out_dir = args.out_dir.clone();
    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        eprintln!(
            "tpow-bench: cannot create output directory {}: {e}",
            out_dir.display()
        );
        std::process::exit(2)
    }
    let _ = std::fs::remove_file(out_dir.join("score.json"));
    let overrides = args.units.is_some()
        || args.warmup.is_some()
        || args.trials.is_some()
        || args.audit.is_some();
    let n_units = args.units.unwrap_or(lb.units_per_trial);
    let n_warm = args.warmup.unwrap_or(lb.warmup_trials);
    let n_meas = args.trials.unwrap_or(lb.measured_trials);
    let k_audit = args.audit.unwrap_or(lb.audit_samples_per_trial);
    if n_units < 2 {
        eprintln!("tpow-bench: --units must be >= 2 (got {n_units})");
        std::process::exit(2)
    }
    if n_meas == 0 {
        eprintln!("tpow-bench: --trials must be >= 1 (got 0)");
        std::process::exit(2)
    }
    if n_warm.checked_add(n_meas).is_none() {
        eprintln!("tpow-bench: --warmup ({n_warm}) + --trials ({n_meas}) overflows u32");
        std::process::exit(2)
    }
    if MAX_FIRST_UNIT as u128 + n_units as u128 > params.unit_limit() as u128 {
        eprintln!(
            "tpow-bench: units ({n_units}) with random first_unit < 2^40 exceeds unit limit ({})",
            params.unit_limit()
        );
        std::process::exit(2)
    }
    if n_units
        .checked_mul(DIGEST_BYTES as u64)
        .and_then(|b| usize::try_from(b).ok())
        .is_none()
    {
        eprintln!("tpow-bench: units ({n_units}) * {DIGEST_BYTES} overflows usize");
        std::process::exit(2)
    }

    let quiet_stderr = std::env::var_os("TPOW_QUIET_WORKER").is_some_and(|v| v == "1");
    let (lb_memory_max, lb_pids_max) = (lb.worker_memory_max_bytes, lb.worker_pids_max);
    let mut ctx = Ctx {
        results_tsv: out_dir.join("results.tsv"),
        args,
        lb,
        params,
        n_units,
        gpu: None,
        use_bwrap: false,
        seccomp_active: false,
        quiet_stderr,
        cgroup: tpow::harness::cgroup::CgroupConfig::from_env(lb_memory_max, lb_pids_max),
        started: std::time::Instant::now(),
    };
    let mut report = json!({
        "harness": "tpow-bench",
        "harness_version": env!("CARGO_PKG_VERSION"),
        "commit": git_commit(),
        "started_unix": now_unix(),
        "leaderboard": ctx.lb,
        "function": ctx.params.name(),
        "params": ctx.params,
        "ops_per_unit": ctx.params.ops_per_unit(),
        "units_per_trial": n_units,
        "overrides": overrides,
        "quiet_stderr": ctx.quiet_stderr,
        "solver_sha256": sha256_file(&ctx.args.solver),
        "note": ctx.args.note,
    });

    let audited_per_trial = k_audit.saturating_add(2).min(n_units);
    println!(
        "=== tpow-bench: {} ({}) ===",
        ctx.lb.name,
        ctx.params.name()
    );
    println!(
        "  units/trial : {n_units}  ({:.3e} int8 ops)",
        n_units as f64 * ctx.params.ops_per_unit() as f64
    );
    println!(
        "  trials      : {n_warm} warm-up + {n_meas} measured, {audited_per_trial} audited units each ({k_audit} random + endpoints)"
    );

    // ── Hardware ────────────────────────────────────────────────────────────
    if let Some(req) = ctx.lb.gpu.clone() {
        let g = match gpu::query(ctx.args.gpu_index) {
            Ok(g) => g,
            Err(e) => fail(&ctx, &format!("GPU query failed: {e}"), &mut report),
        };
        println!(
            "  gpu         : {} [{}] driver {} cc {} power {}/{} W max SM {} MHz",
            g.name,
            g.uuid,
            g.driver_version,
            g.compute_cap,
            g.power_limit_w,
            g.power_default_limit_w,
            g.clocks_max_sm_mhz
        );
        report["gpu"] = json!(g);
        ctx.gpu = Some(g.clone());
        for s in &req.name_must_contain {
            if !g.name.contains(s.as_str()) {
                fail(
                    &ctx,
                    &format!(
                        "GPU {:?} does not match leaderboard (needs {:?})",
                        g.name, s
                    ),
                    &mut report,
                );
            }
        }
        for s in &req.name_must_not_contain {
            if g.name.contains(s.as_str()) {
                fail(
                    &ctx,
                    &format!(
                        "GPU {:?} does not match leaderboard (must not contain {:?})",
                        g.name, s
                    ),
                    &mut report,
                );
            }
        }
        if req.require_default_power_limit
            && !power_limit_matches(g.power_limit_w, g.power_default_limit_w)
        {
            fail(
                &ctx,
                &format!(
                    "power limit {} W differs from default {} W (or could not be read)",
                    g.power_limit_w, g.power_default_limit_w
                ),
                &mut report,
            );
        }
        if let Some(want_w) = req
            .power_limit_w
            .filter(|w| !power_limit_matches(g.power_limit_w, *w))
        {
            fail(
                &ctx,
                &format!(
                    "power limit {} W differs from the {want_w} W this leaderboard requires (or could not be read)",
                    g.power_limit_w
                ),
                &mut report,
            );
        }
        if let Err(e) = gpu::wait_quiescent(g.index, Duration::from_secs(60)) {
            fail(&ctx, &e, &mut report);
        }
    } else {
        println!("  gpu         : none required (development leaderboard)");
    }

    // ── Sandbox & Seccomp ───────────────────────────────────────────────────
    if allow_fork() && ctx.lb.official {
        fail(
            &ctx,
            "TPOW_ALLOW_FORK=1 is forbidden on official leaderboards (seccomp process filter required)",
            &mut report,
        );
    }
    if cfg!(not(target_os = "linux")) && (ctx.lb.official || ctx.lb.sandbox == "bwrap") {
        fail(
            &ctx,
            "official or sandboxed leaderboards require Linux (bubblewrap + seccomp)",
            &mut report,
        );
    }
    let have_bwrap = cfg!(target_os = "linux") && sandbox::bwrap_path().is_some();
    ctx.use_bwrap = have_bwrap && std::env::var("TPOW_UNSAFE_NO_SANDBOX").is_err();
    if !ctx.use_bwrap {
        if ctx.lb.sandbox == "bwrap" {
            fail(
                &ctx,
                "bubblewrap is required by this leaderboard but not available (run ./setup.sh)",
                &mut report,
            );
        }
        eprintln!(
            "!! no sandbox: running the worker UNCONFINED (development only, never official)"
        );
    }
    println!(
        "  sandbox     : {}",
        if ctx.use_bwrap { "bubblewrap" } else { "NONE" }
    );
    report["sandbox"] = json!(if ctx.use_bwrap { "bwrap" } else { "none" });
    if allow_fork() {
        eprintln!("!! TPOW_ALLOW_FORK=1: workers may create processes, the CPU budget is not enforceable (never official)");
        ctx.seccomp_active = false;
    } else if seccomp::is_supported() {
        ctx.seccomp_active = true;
    } else if cfg!(target_os = "linux") {
        fail(
            &ctx,
            "no seccomp policy for this architecture (set TPOW_ALLOW_FORK=1 for unofficial runs)",
            &mut report,
        );
    } else {
        eprintln!("!! seccomp process filtering is unavailable on this OS (development only, never official)");
        ctx.seccomp_active = false;
    }
    // Optional cgroup v2 confinement (H15): probe once, fail closed if required.
    // `enabled` is true strictly when BOTH `memory` and `pids` controllers are active.
    match ctx.cgroup.preflight() {
        Ok(Some(info)) => {
            println!("  cgroup      : {}", info.summary);
            if !info.is_confined() {
                eprintln!(
                    "!! cgroup {} lacks memory and/or pids controllers (has: {:?}); worker RAM/PIDs are NOT capped",
                    ctx.cgroup.parent.as_ref().unwrap().display(),
                    info.controllers
                );
            }
            report["cgroup"] = json!({
                "enabled": info.is_confined(),
                "directory_created": true,
                "has_memory": info.has_memory,
                "has_pids": info.has_pids,
                "controllers": info.controllers,
                "config": ctx.cgroup,
                "summary": info.summary,
            });
        }
        Ok(None) => {
            println!("  cgroup      : none (set TPOW_CGROUP_PARENT to cap worker host memory)");
            report["cgroup"] = json!({
                "enabled": false,
                "directory_created": false,
                "has_memory": false,
                "has_pids": false,
                "controllers": [],
                "config": ctx.cgroup,
            });
        }
        Err(e) => fail(&ctx, &e, &mut report),
    }
    println!(
        "  deadline    : {} s for the whole run",
        ctx.lb.run_deadline_s
    );
    report["allow_fork"] = json!(allow_fork());
    report["seccomp"] = json!(ctx.seccomp_active);
    // Fail closed if the selected GPU's device node is unknown or absent: the
    // sandbox would otherwise expose no GPU (or, before H5, every GPU).
    if let Some(g) = ctx.gpu.as_mut() {
        match parse_gpu_minor_override(std::env::var("TPOW_GPU_MINOR")) {
            Ok(Some(m)) => g.device_minor = Some(m),
            Ok(None) => {}
            Err(e) => fail(&ctx, &e, &mut report),
        }
        if ctx.use_bwrap {
            match g.device_minor {
                None => {
                    let reason = format!(
                        "cannot determine /dev/nvidia<minor> of GPU {} (bus {}); refusing to guess. Set TPOW_GPU_MINOR if /proc/driver/nvidia is unavailable",
                        g.index, g.pci_bus_id
                    );
                    fail(&ctx, &reason, &mut report);
                }
                Some(m) => {
                    if let Err(e) = sandbox::validate_gpu_node(m) {
                        fail(&ctx, &e, &mut report);
                    }
                }
            }
        }
    }

    let (round, beacon_rand, beacon_json, beacon_valid) = load_beacon(&ctx.args.beacon);
    report["beacon"] = json!({
        "valid": beacon_valid,
        "round": round,
        "randomness": to_hex(&beacon_rand),
        "raw": beacon_json,
    });
    println!(
        "  beacon      : {}",
        if beacon_valid {
            format!("drand round {round}")
        } else {
            "none (harness randomness only)".into()
        }
    );

    // ── Conformance: fixed public seed, every unit checked ─────────────────
    let conf_seed: [u8; 32] = core::array::from_fn(|i| i as u8);
    let n_conf = ctx.lb.conformance_units;
    println!("\n-- conformance ({n_conf} units, public KAT seed, untimed) --");
    let w = worker::spawn(&setup_for(&ctx, "conformance"))
        .unwrap_or_else(|e| fail(&ctx, &e, &mut report));
    let Some(conf_timeout) = refreshed_run_timeout(&ctx) else {
        drop(w);
        fail(
            &ctx,
            &format!(
                "run exceeded run_deadline_s = {} s before conformance RUN",
                ctx.lb.run_deadline_s
            ),
            &mut report,
        );
    };
    let out = match w.run(&conf_seed, 0, n_conf, conf_timeout) {
        Ok(out) => out,
        Err(e) => {
            let mut msg = format!("conformance: {e}");
            if let Some(g) = &ctx.gpu {
                if let Err(q) = gpu::wait_quiescent(g.index, Duration::from_secs(15)) {
                    msg.push_str(&format!("; post-failure GPU check: {q}"));
                }
            }
            fail(&ctx, &msg, &mut report);
        }
    };
    if let Some(g) = &ctx.gpu {
        let q_wait = Duration::from_secs(15).min(ctx.remaining().unwrap_or(Duration::from_secs(1)));
        if let Err(e) = gpu::wait_quiescent(g.index, q_wait) {
            fail(&ctx, &format!("after conformance: {e}"), &mut report);
        }
    }
    let conf_model = Model::generate(ctx.params, conf_seed);
    let all: Vec<u64> = (0..n_conf).collect();
    let bad = audit(&conf_model, &out.digests, 0, &all);
    if let Some((u, got, want)) = bad.first() {
        fail(&ctx, &format!(
            "conformance mismatch on {} of {n_conf} units; first: unit {u} got {got} expected {want} (debug with: tpow-kat digests {} {} 0 {n_conf})",
            bad.len(), ctx.params.name(), to_hex(&conf_seed)), &mut report);
    }
    println!("  all {n_conf} conformance digests match the reference");
    drop(conf_model);

    // ── Timed trials ────────────────────────────────────────────────────────
    let mut trials_json = Vec::new();
    let (mut meas_secs, mut meas_tops, mut warm_secs) = (Vec::new(), Vec::new(), Vec::new());
    let mut meas_cpu = Vec::new();
    let mut meas_tel: Vec<TelemetrySummary> = Vec::new();
    let mut audited_total = 0u64;
    let ops_trial = n_units as f64 * ctx.params.ops_per_unit() as f64;
    for t in 0..(n_warm + n_meas) {
        let phase = if t < n_warm { "warmup" } else { "measured" };
        if ctx.remaining().is_none() {
            fail(
                &ctx,
                &format!(
                    "run exceeded run_deadline_s = {} s before trial {t}",
                    ctx.lb.run_deadline_s
                ),
                &mut report,
            );
        }
        let w = worker::spawn(&setup_for(&ctx, &format!("{phase}{t}")))
            .unwrap_or_else(|e| fail(&ctx, &e, &mut report));
        let mut gate = json!(null);
        if let (Some(g), Some(c)) = (&ctx.gpu, ctx.lb.thermal_gate_c) {
            let (waited, temp, ok) = gpu::thermal_gate(
                g.index,
                c,
                Duration::from_secs(ctx.lb.thermal_gate_max_wait_s)
                    .min(ctx.remaining().unwrap_or_default()),
            );
            gate = json!({"gate_c": c, "waited_s": waited, "temp_c": temp, "reached": ok});
        }
        let Some(run_timeout) = refreshed_run_timeout(&ctx) else {
            drop(w);
            fail(
                &ctx,
                &format!(
                    "run exceeded run_deadline_s = {} s before RUN in trial {t} ({phase})",
                    ctx.lb.run_deadline_s
                ),
                &mut report,
            );
        };
        // Private randomness is drawn only now, after the worker declared READY.
        let nonce = rng::os_random::<32>();
        let seed = derive_seed(&beacon_rand, round, &nonce, t);
        // Random unit range, so the ABI's `first_unit` path is exercised and a
        // solver cannot assume units start at 0 (S2). Well inside the u < 2^59 domain.
        let first_unit = rng::below(MAX_FIRST_UNIT);
        let sampler = ctx
            .gpu
            .as_ref()
            .and_then(|g| Sampler::start_monitored(g.index, 100, w.pid(), &g.uuid));
        let res = w.run(&seed, first_unit, n_units, run_timeout);
        let (tel, sampled_foreign) = sampler
            .map(|s| s.stop_with_foreign())
            .unwrap_or_else(|| (TelemetrySummary::default(), Vec::new()));
        if ctx.gpu.is_some() && tel.samples == 0 {
            eprintln!(
                "!! warning: trial {t} ({phase}): GPU telemetry sampler recorded 0 samples (nvidia-smi failed or trial ended before first tick)"
            );
        }
        let out = match res {
            Ok(out) => out,
            Err(e) => {
                let mut msg = format!("trial {t} ({phase}): {e}");
                if let Some(g) = &ctx.gpu {
                    if let Err(q) = gpu::wait_quiescent(g.index, Duration::from_secs(15)) {
                        msg.push_str(&format!("; post-failure GPU check: {q}"));
                    }
                }
                fail(&ctx, &msg, &mut report);
            }
        };
        if !sampled_foreign.is_empty() {
            fail(
                &ctx,
                &format!(
                    "trial {t} ({phase}): worker used a GPU other than the selected one during RUN: {}",
                    sampled_foreign.join(", ")
                ),
                &mut report,
            );
        }
        if let Some(g) = &ctx.gpu {
            let q_wait =
                Duration::from_secs(15).min(ctx.remaining().unwrap_or(Duration::from_secs(1)));
            if let Err(e) = gpu::wait_quiescent(g.index, q_wait) {
                fail(
                    &ctx,
                    &format!("after trial {t} ({phase}): {e}"),
                    &mut report,
                );
            }
        }
        let tops = ops_trial / out.seconds / 1e12;
        let cores = out.cpu_seconds / out.seconds;

        let model = Model::generate(ctx.params, seed);
        let idx = rng::audit_indices(n_units, k_audit);
        let bad = audit(&model, &out.digests, first_unit, &idx);
        audited_total += idx.len() as u64;
        let gpu_col = if tel.samples > 0 {
            format!(
                "sm {:>5.0} MHz {:>4.0} W {:>3.0} C",
                tel.sm_clock_mhz_mean, tel.power_w_mean, tel.temp_c_max
            )
        } else {
            "no gpu telemetry".to_string()
        };
        println!(
            "  trial {t:>2} {phase:<8} {:>9.4} s {:>9.2} TOPS  cpu {:>5.2} cores  {gpu_col}  audit {}/{} ok  (init {:.1} s)",
            out.seconds, tops, cores, idx.len() - bad.len(), idx.len(), out.init_seconds
        );
        trials_json.push(json!({
            "trial": t, "phase": phase, "seconds": out.seconds, "tops": tops,
            "cpu_seconds": out.cpu_seconds, "cpu_cores": cores, "init_seconds": out.init_seconds, "cgroup_confined": out.cgroup_confined,
            "nonce": to_hex(&nonce), "seed": to_hex(&seed), "first_unit": first_unit, "telemetry": tel, "thermal_gate": gate,
            "audit": {
                "units": idx.len(),
                "failures": bad.len(),
                "sample": idx.iter().take(16).map(|&i| json!({"unit": first_unit + i, "digest": to_hex(&out.digests[i as usize*16..i as usize*16+16])})).collect::<Vec<_>>(),
            },
        }));
        report["trials"] = json!(trials_json);
        if let Some((u, got, want)) = bad.first() {
            fail(&ctx, &format!("audit failed in trial {t}: {} of {} sampled units wrong; first: unit {u} got {got} expected {want}", bad.len(), idx.len()), &mut report);
        }
        if let Some(req) = ctx.lb.gpu.as_ref().filter(|r| r.peak_int8_dense_tops > 0.0) {
            let ceiling = physical_ceiling_tops(
                req.peak_int8_dense_tops,
                req.peak_reference_clock_mhz,
                ctx.gpu.as_ref().map(|g| g.clocks_max_sm_mhz),
                req.ceiling_extra_tops,
            );
            if !tops.is_finite() || !ceiling.is_finite() || tops > ceiling {
                fail(&ctx, &format!("trial {t}: {tops:.1} TOPS exceeds the physical ceiling {ceiling:.1} TOPS of this host; result held for human review (not a verdict on correctness: all audits passed)"), &mut report);
            }
        }
        if let Some(budget) = ctx.lb.cpu_budget_cores {
            if !cores.is_finite() || cores > budget {
                fail(&ctx, &format!("trial {t} ({phase}): worker used {cores:.2} CPU cores on average, budget is {budget} (GPU-only leaderboard)"), &mut report);
            }
        }
        if t < n_warm {
            warm_secs.push(out.seconds);
        } else {
            meas_secs.push(out.seconds);
            meas_tops.push(tops);
            meas_cpu.push(cores);
            meas_tel.push(tel);
        }
    }

    // ── Score ───────────────────────────────────────────────────────────────
    let med_s = median(&meas_secs);
    let score = ops_trial / med_s / 1e12;
    let tmin = meas_tops.iter().cloned().fold(f64::INFINITY, f64::min);
    let tmax = meas_tops.iter().cloned().fold(0.0, f64::max);
    let official = cfg!(target_os = "linux")
        && ctx.lb.official
        && !overrides
        && ctx.use_bwrap
        && ctx.seccomp_active;
    let tel_med = |f: &dyn Fn(&TelemetrySummary) -> f64| {
        let v: Vec<f64> = meas_tel.iter().map(f).filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            Value::Null
        } else {
            json!(median(&v))
        }
    };
    let tel_max = |f: &dyn Fn(&TelemetrySummary) -> f64| {
        let v: Vec<f64> = meas_tel.iter().map(f).filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            Value::Null
        } else {
            json!(v.into_iter().fold(f64::NEG_INFINITY, f64::max))
        }
    };
    let pct_peak = ctx
        .lb
        .gpu
        .as_ref()
        .filter(|g| g.peak_int8_dense_tops > 0.0)
        .map(|g| 100.0 * score / g.peak_int8_dense_tops);
    let metrics = json!({
        "unit": "verified effective INT8 TOPS (median of measured trials)",
        "function": ctx.params.name(),
        "leaderboard": ctx.lb.name,
        "official": official,
        "pct_of_peak_int8_dense": pct_peak,
        "units_per_second": n_units as f64 / med_s,
        "units_per_trial": n_units,
        "ops_per_unit": ctx.params.ops_per_unit(),
        "median_seconds": med_s,
        "trial_seconds": meas_secs,
        "warmup_trial_seconds": warm_secs,
        "tops_min": tmin,
        "tops_max": tmax,
        "tops_p10": quantile(&meas_tops, 0.1),
        "tops_p90": quantile(&meas_tops, 0.9),
        "spread_pct": 100.0 * (tmax - tmin) / score,
        "cpu_cores_max": meas_cpu.iter().cloned().fold(0.0, f64::max),
        "sm_clock_mhz_median": tel_med(&|t| t.sm_clock_mhz_mean),
        "power_w_median": tel_med(&|t| t.power_w_mean),
        "temp_c_max": tel_max(&|t| t.temp_c_max),
        "throttle_reasons_or": meas_tel.iter().map(|t| t.throttle_reasons_or.clone()).collect::<Vec<_>>(),
        "audited_units": audited_total,
        "audit_failures": 0,
        "conformance_units": n_conf,
        "sandbox": report["sandbox"],
        "gpu": ctx.gpu.as_ref().map(|g| g.name.clone()),
    });
    let score_json = json!({"score": (score * 1000.0).round() / 1000.0, "metrics": metrics});
    if !write_json(&out_dir.join("score.json"), &score_json) {
        fail(&ctx, "could not write score.json", &mut report);
    }
    report["status"] = json!("OK");
    report["score"] = score_json.clone();
    report["finished_unix"] = json!(now_unix());
    write_json(&out_dir.join("run.json"), &report);
    append_tsv(&ctx, "OK", Some(score), Some(med_s), &ctx.args.note);

    println!("\n=== result ===");
    println!("  score       : {score:.3} TOPS (median of {n_meas}; min {tmin:.3}, max {tmax:.3})");
    if let Some(p) = pct_peak {
        println!("  of peak     : {p:.1}% of dense INT8 datasheet peak");
    }
    println!("  units/s     : {:.1}", n_units as f64 / med_s);
    println!("  audited     : {audited_total} units + {n_conf} conformance units, 0 mismatches");
    println!("  official    : {official}");
    println!("=== tpow-bench OK ===");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_limit_gate_fails_closed_on_nan() {
        assert!(power_limit_matches(700.0, 700.0));
        assert!(power_limit_matches(699.5, 700.0));
        assert!(!power_limit_matches(650.0, 700.0));
        assert!(!power_limit_matches(f64::NAN, 700.0));
        assert!(!power_limit_matches(700.0, f64::NAN));
        assert!(!power_limit_matches(f64::INFINITY, 700.0));

        // TPOW_GPU_MINOR override: unset/empty -> None, valid integer -> Some, invalid -> Err.
        assert_eq!(
            parse_gpu_minor_override(Err(std::env::VarError::NotPresent)),
            Ok(None)
        );
        assert_eq!(parse_gpu_minor_override(Ok("".into())), Ok(None));
        assert_eq!(parse_gpu_minor_override(Ok("  ".into())), Ok(None));
        assert_eq!(parse_gpu_minor_override(Ok("3".into())), Ok(Some(3)));
        assert!(parse_gpu_minor_override(Ok("abc".into())).is_err());
        assert!(parse_gpu_minor_override(Ok("-1".into())).is_err());
    }

    #[test]
    fn physical_ceiling_matches_formula_and_extra_tops() {
        let gpu_only = physical_ceiling_tops(1979.0, 1830.0, Some(1980.0), 0.0);
        assert!((gpu_only - (1979.0 * (1980.0 / 1830.0) * 1.03)).abs() < 1e-6);
        let gpucpu = physical_ceiling_tops(1979.0, 1830.0, Some(1980.0), 600.0);
        assert!((gpucpu - (gpu_only + 600.0)).abs() < 1e-6);
        // Reported max clock below reference clamps ratio to 1.0.
        let low_clk = physical_ceiling_tops(1979.0, 1830.0, Some(1500.0), 0.0);
        assert!((low_clk - 1979.0 * 1.03).abs() < 1e-6);
        // Non-finite max clock falls back to reference clock.
        let nan_clk = physical_ceiling_tops(1979.0, 1830.0, Some(f64::NAN), 0.0);
        assert!((nan_clk - 1979.0 * 1.03).abs() < 1e-6);
    }

    #[test]
    fn seed_derivation_depends_on_every_input() {
        let b = [0x11u8; 32];
        let n = [0x22u8; 32];
        let s0 = derive_seed(&b, 100, &n, 0);
        assert_ne!(s0, derive_seed(&b, 101, &n, 0));
        assert_ne!(s0, derive_seed(&b, 100, &n, 1));
        assert_ne!(s0, derive_seed(&[0x12u8; 32], 100, &n, 0));
        assert_ne!(s0, derive_seed(&b, 100, &[0x23u8; 32], 0));
    }

    #[test]
    fn load_beacon_caps_size_and_strips_extra_fields() {
        let d = std::env::temp_dir().join(format!("tpow-beacon-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();

        // Extra arbitrary fields must be stripped; valid signature preserved.
        let good = d.join("good.json");
        std::fs::write(
            &good,
            format!(
                r#"{{"round": 42, "randomness": "{}", "signature": "aabbcc", "evil": "should-be-dropped"}}"#,
                "01".repeat(32)
            ),
        )
        .unwrap();
        let (round, rnd, sanitized, valid) = load_beacon(&Some(good.display().to_string()));
        assert!(valid);
        assert_eq!(round, 42);
        assert_eq!(rnd, [0x01u8; 32]);
        assert_eq!(sanitized["round"], 42);
        assert_eq!(sanitized["signature"], "aabbcc");
        assert!(sanitized.get("evil").is_none());

        // Oversized beacon (> 64 KiB) must be rejected cleanly.
        let huge = d.join("huge.json");
        let pad = "a".repeat((MAX_BEACON_BYTES as usize) + 1024);
        std::fs::write(
            &huge,
            format!(
                r#"{{"round": 99, "randomness": "{}", "pad": "{pad}"}}"#,
                "02".repeat(32)
            ),
        )
        .unwrap();
        let (round, rnd, sanitized, valid) = load_beacon(&Some(huge.display().to_string()));
        assert!(!valid);
        assert_eq!(round, 0);
        assert_eq!(rnd, [0u8; 32]);
        assert!(sanitized.is_null());

        let _ = std::fs::remove_dir_all(&d);
    }
}
