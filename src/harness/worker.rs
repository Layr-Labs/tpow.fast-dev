//! One worker lifetime = one trial: spawn (sandboxed) -> PARAMS -> READY ->
//! [gates] -> RUN (clock starts) -> n*16 digest bytes (clock stops) ->
//! CPU/GPU checks + stay-alive grace -> kill.

use super::procstat::{tree_cpu_seconds, tree_pids};
use super::sandbox::{bwrap_command, bwrap_path, plain_command, SandboxSpec};
use crate::protocol::{params_line, run_line, READY_LINE};
use crate::spec::{Params, DIGEST_BYTES};
use std::io::{ErrorKind, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// After the last digest byte, how long the worker is watched for an exit of
/// its own or unexpected trailing stdout bytes. Outside the clock.
const EXIT_GRACE: Duration = Duration::from_millis(500);

/// Hard cap on buffered bytes for a single stderr line so an adversarial worker
/// writing gigabytes without a newline cannot OOM the trusted harness.
const MAX_STDERR_LINE_BYTES: usize = 1024;
const MAX_STDERR_LINES: usize = 200;

pub struct WorkerSetup<'a> {
    pub solver: &'a Path,
    pub params: Params,
    pub gpu_uuid: Option<&'a str>,
    pub gpu_minor: Option<u32>,
    pub use_bwrap: bool,
    pub user_namespace: bool,
    pub init_timeout: Duration,
    pub run_timeout: Duration,
    pub stderr_prefix: String,
    /// Install the no-new-processes seccomp filter (seccomp.rs). Always on for
    /// scored runs; `TPOW_ALLOW_FORK=1` turns it off for debugging (never official).
    pub forbid_processes: bool,
    /// Drop worker stderr instead of forwarding it (ranked CI: worker output
    /// must not reach public logs, docs/SECURITY-REVIEW.md H3).
    pub quiet_stderr: bool,
}

/// Printable form of one worker stderr line: control characters (ANSI escapes,
/// carriage returns that could forge log lines) become '?', length is capped.
pub fn sanitize_line(line: &str) -> String {
    line.chars()
        .take(400)
        .map(|c| if c.is_control() && c != '\t' { '?' } else { c })
        .collect()
}

/// Drain `reader` in fixed-size chunks with bounded memory.
///
/// In `quiet` mode, performs zero heap allocations while counting lines.
/// In non-quiet mode, caps each buffered line at `MAX_STDERR_LINE_BYTES` and
/// emits at most `MAX_STDERR_LINES` sanitized lines through `emit`.
fn drain_stderr_stream<R: Read, F: FnMut(&str)>(mut reader: R, quiet: bool, mut emit: F) -> usize {
    let mut chunk = [0u8; 4096];
    let mut line_buf = if quiet {
        Vec::new()
    } else {
        Vec::with_capacity(MAX_STDERR_LINE_BYTES)
    };
    let mut lines = 0usize;
    let mut in_line = false;
    let mut truncated_line = false;

    let mut flush_line = |buf: &mut Vec<u8>, lines: &mut usize, truncated: &mut bool| {
        *lines += 1;
        if !quiet {
            if *lines <= MAX_STDERR_LINES {
                let mut text = sanitize_line(&String::from_utf8_lossy(buf));
                if *truncated {
                    text.push_str("...");
                }
                emit(&text);
            } else if *lines == MAX_STDERR_LINES + 1 {
                emit("(further worker stderr suppressed)");
            }
        }
        buf.clear();
        *truncated = false;
    };

    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(k) => {
                for &b in &chunk[..k] {
                    if b == b'\n' {
                        flush_line(&mut line_buf, &mut lines, &mut truncated_line);
                        in_line = false;
                    } else {
                        in_line = true;
                        if !quiet {
                            if line_buf.len() < MAX_STDERR_LINE_BYTES {
                                line_buf.push(b);
                            } else {
                                truncated_line = true;
                            }
                        }
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    if in_line {
        flush_line(&mut line_buf, &mut lines, &mut truncated_line);
    }
    lines
}

pub struct TrialOutput {
    pub digests: Vec<u8>,
    pub seconds: f64,
    pub cpu_seconds: f64,
    pub init_seconds: f64,
}

enum Ev {
    Ready(Instant),
    Done(Vec<u8>, Instant),
    ExtraBytes,
    Fail(String),
}

/// RAII cleanup for the per-trial scratch directory if `spawn()` fails early.
struct ScratchGuard(Option<PathBuf>);

impl ScratchGuard {
    fn path(&self) -> &Path {
        self.0.as_deref().unwrap()
    }
    fn disarm(mut self) -> PathBuf {
        self.0.take().unwrap()
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        if let Some(dir) = self.0.take() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// A live, READY worker waiting for its RUN command.
pub struct ReadyWorker {
    gpu_uuid: Option<String>,
    child: Child,
    pgid: i32,
    scratch: PathBuf,
    stdin: Option<ChildStdin>,
    events: mpsc::Receiver<Ev>,
    expected_tx: mpsc::Sender<usize>,
    stdout_thread: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<()>>,
    init_seconds: f64,
    run_timeout: Duration,
    killed: bool,
}

fn make_scratch() -> Result<ScratchGuard, String> {
    let base = std::env::var("TPOW_SCRATCH_BASE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir());
    let name = format!(
        "tpow-worker-{}",
        crate::hexutil::to_hex(&super::rng::os_random::<8>())
    );
    let dir = base.join(name);
    std::fs::create_dir(&dir).map_err(|e| format!("create scratch {}: {e}", dir.display()))?;
    let guard = ScratchGuard(Some(dir));
    use std::os::unix::fs::PermissionsExt;
    // Mode 0700: owned by the harness user, which maps to uid 65534 inside
    // bwrap's single-uid user namespace and stays private from other local users.
    std::fs::set_permissions(guard.path(), std::fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("chmod scratch {}: {e}", guard.path().display()))?;
    Ok(guard)
}

pub fn spawn(setup: &WorkerSetup) -> Result<ReadyWorker, String> {
    let scratch = make_scratch()?;
    // Stage a private read-only copy of the solver inside the scratch dir so the
    // worker never needs to see the repository / runner workspace.
    let staged = scratch.path().join("solver");
    std::fs::copy(setup.solver, &staged)
        .map_err(|e| format!("stage solver {}: {e}", setup.solver.display()))?;
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&staged, std::fs::Permissions::from_mode(0o555))
            .map_err(|e| format!("chmod staged solver: {e}"))?;
    }

    #[cfg(target_os = "linux")]
    let filter = if setup.forbid_processes {
        Some(super::seccomp::no_new_processes_filter().ok_or(
            "no seccomp policy for this architecture (set TPOW_ALLOW_FORK=1 for unofficial runs)",
        )?)
    } else {
        None
    };

    #[cfg(not(target_os = "linux"))]
    if setup.forbid_processes {
        return Err("seccomp process filtering requires Linux".into());
    }

    // bwrap applies the filter to the worker itself (after its own forks) from
    // an inherited fd; it is closed here once the child has been spawned.
    #[cfg(target_os = "linux")]
    let filter_fd = match (&filter, setup.use_bwrap) {
        (Some(f), true) => {
            Some(super::seccomp::filter_memfd(f).map_err(|e| format!("seccomp memfd: {e}"))?)
        }
        _ => None,
    };

    #[cfg(target_os = "linux")]
    let seccomp_fd = filter_fd.as_ref().map(std::os::fd::AsRawFd::as_raw_fd);
    #[cfg(not(target_os = "linux"))]
    let seccomp_fd = None;

    let spec = SandboxSpec {
        solver: &staged,
        scratch: scratch.path(),
        gpu_uuid: setup.gpu_uuid,
        gpu_minor: setup.gpu_minor,
        user_namespace: setup.user_namespace,
        seccomp_fd,
    };
    let mut cmd = if setup.use_bwrap {
        bwrap_command(&bwrap_path().ok_or("bwrap not found")?, &spec)
    } else {
        plain_command(&spec)
    };

    // Unsandboxed Linux development path: install the filter ourselves right before exec.
    #[cfg(target_os = "linux")]
    let direct_filter = if setup.use_bwrap { None } else { filter };

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(move || {
            // Own process group so the whole tree can be killed at once, and die with us.
            libc::setpgid(0, 0);
            #[cfg(target_os = "linux")]
            {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                if let Some(f) = &direct_filter {
                    super::seccomp::install(f)?;
                }
            }
            Ok(())
        });
    }
    let t_spawn = Instant::now();
    let spawned = cmd.spawn().map_err(|e| format!("spawn worker: {e}"));
    #[cfg(target_os = "linux")]
    drop(filter_fd);
    let mut child = spawned?;
    let pgid = child.id() as i32;
    let stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();

    // Forward worker stderr (bounded, sanitized) for debuggability, or drain
    // and drop it in quiet mode without allocating unbounded memory.
    let prefix = setup.stderr_prefix.clone();
    let quiet = setup.quiet_stderr;
    let stderr_thread = std::thread::spawn(move || {
        let n = drain_stderr_stream(stderr, quiet, |line| {
            eprintln!("{prefix} {line}");
        });
        if quiet && n > 0 {
            eprintln!("{prefix} ({n} worker stderr lines dropped: TPOW_QUIET_WORKER is set)");
        }
    });

    let (tx, rx) = mpsc::channel::<Ev>();
    let (exp_tx, exp_rx) = mpsc::channel::<usize>();
    let stdout_thread = std::thread::spawn(move || {
        // 1. READY line (bounded).
        let mut line = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            match stdout.read(&mut byte) {
                Ok(1) if byte[0] == b'\n' => break,
                Ok(1) => {
                    line.push(byte[0]);
                    if line.len() > 256 {
                        let _ = tx.send(Ev::Fail("worker sent an over-long first line".into()));
                        return;
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                _ => {
                    let _ = tx.send(Ev::Fail("worker exited before READY".into()));
                    return;
                }
            }
        }
        let stripped = line.strip_suffix(b"\r").unwrap_or(&line);
        if stripped != READY_LINE.as_bytes() {
            let got = String::from_utf8_lossy(stripped);
            let _ = tx.send(Ev::Fail(format!("expected {READY_LINE:?}, got {got:?}")));
            return;
        }
        let _ = tx.send(Ev::Ready(Instant::now()));
        // 2. Exactly n*16 digest bytes; the clock stops when the last byte lands.
        let n_bytes = match exp_rx.recv() {
            Ok(n) => n,
            Err(_) => return,
        };
        let mut buf = vec![0u8; n_bytes];
        let mut filled = 0;
        while filled < n_bytes {
            match stdout.read(&mut buf[filled..]) {
                Ok(0) => {
                    let _ = tx.send(Ev::Fail(format!(
                        "worker closed stdout after {filled}/{n_bytes} digest bytes"
                    )));
                    return;
                }
                Ok(k) => filled += k,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    let _ = tx.send(Ev::Fail(format!("read error: {e}")));
                    return;
                }
            }
        }
        let t_done = Instant::now();
        let _ = tx.send(Ev::Done(buf, t_done));
        // 3. Watch for unexpected trailing bytes while the worker sits in EXIT_GRACE.
        let mut extra = [0u8; 1];
        loop {
            match stdout.read(&mut extra) {
                Ok(0) => break,
                Ok(_) => {
                    let _ = tx.send(Ev::ExtraBytes);
                    break;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    });

    // Construct ReadyWorker before writing PARAMS so any write error cleanly
    // kills, reaps, joins threads, and wipes the scratch dir.
    let mut w = ReadyWorker {
        gpu_uuid: setup.gpu_uuid.map(String::from),
        child,
        pgid,
        scratch: scratch.disarm(),
        stdin: Some(stdin),
        events: rx,
        expected_tx: exp_tx,
        stdout_thread: Some(stdout_thread),
        stderr_thread: Some(stderr_thread),
        init_seconds: 0.0,
        run_timeout: setup.run_timeout,
        killed: false,
    };

    let write_res = w
        .stdin
        .as_mut()
        .unwrap()
        .write_all(params_line(&setup.params).as_bytes())
        .and_then(|_| w.stdin.as_mut().unwrap().flush());
    if let Err(e) = write_res {
        w.kill();
        return Err(format!("write PARAMS: {e}"));
    }

    match w.events.recv_timeout(setup.init_timeout) {
        Ok(Ev::Ready(t)) => {
            w.init_seconds = (t - t_spawn).as_secs_f64();
            Ok(w)
        }
        Ok(Ev::Fail(e)) => {
            w.kill();
            Err(format!("worker init failed: {e}"))
        }
        Ok(Ev::Done(..) | Ev::ExtraBytes) => {
            w.kill();
            Err("worker init failed: protocol error".into())
        }
        Err(_) => {
            w.kill();
            Err(format!("worker not READY within {:?}", setup.init_timeout))
        }
    }
}

impl ReadyWorker {
    pub fn pid(&self) -> i32 {
        self.child.id() as i32
    }

    /// Send RUN and time until the last digest byte has been received.
    pub fn run(
        mut self,
        seed: &[u8; 32],
        first_unit: u64,
        n_units: u64,
    ) -> Result<TrialOutput, String> {
        let n_bytes = n_units
            .checked_mul(DIGEST_BYTES as u64)
            .and_then(|b| usize::try_from(b).ok())
            .ok_or_else(|| "n_units * DIGEST_BYTES overflows usize".to_string())?;
        self.expected_tx
            .send(n_bytes)
            .map_err(|_| "reader thread gone".to_string())?;
        let line = run_line(seed, first_unit, n_units);
        let cpu0 = tree_cpu_seconds(self.pid());
        let t0 = Instant::now();
        let wr = self
            .stdin
            .as_mut()
            .unwrap()
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.as_mut().unwrap().flush());
        if let Err(e) = wr {
            self.kill();
            return Err(format!("write RUN: {e}"));
        }
        let res = self.events.recv_timeout(self.run_timeout);
        // Sample CPU time and GPU contexts IMMEDIATELY after the final byte lands,
        // before sleeping EXIT_GRACE, so a worker has no window to destroy a foreign
        // CUDA context or hide CPU time.
        let cpu1 = tree_cpu_seconds(self.pid());
        let foreign = match (&res, &self.gpu_uuid) {
            (Ok(Ev::Done(..)), Some(uuid)) => match tree_pids(self.pid()) {
                Ok(pids) => super::gpu::foreign_contexts(&pids, uuid),
                Err(e) => Err(format!("could not enumerate worker PIDs: {e}")),
            },
            _ => Ok(Vec::new()),
        };
        // The protocol requires the worker to stay alive until the harness kills
        // it and emit no trailing bytes beyond n_units * 16.
        let (exited_early, extra_bytes) = if matches!(res, Ok(Ev::Done(..))) {
            self.watch_grace(EXIT_GRACE)
        } else {
            (false, false)
        };
        let init_seconds = self.init_seconds;
        let out = match res {
            Ok(Ev::Done(..)) if exited_early => Err(
                "worker exited on its own after RUN; it must stay alive until the harness stops it"
                    .into(),
            ),
            Ok(Ev::Done(..)) if extra_bytes => {
                Err("worker emitted unexpected trailing bytes after n_units * 16 digests".into())
            }
            Ok(Ev::Done(..)) if foreign.as_ref().map(|v| !v.is_empty()).unwrap_or(true) => {
                Err(match foreign {
                    Ok(v) => format!(
                        "worker used a GPU other than the selected one: {}",
                        v.join(", ")
                    ),
                    Err(e) => format!("could not verify the worker's GPU contexts: {e}"),
                })
            }
            Ok(Ev::Done(buf, t1)) => {
                let seconds = (t1 - t0).as_secs_f64();
                if !seconds.is_finite() || seconds <= 0.0 {
                    Err(format!("invalid trial duration: {seconds}"))
                } else {
                    match (cpu0, cpu1) {
                        (Ok(c0), Ok(c1)) => Ok(TrialOutput {
                            digests: buf,
                            seconds,
                            cpu_seconds: (c1 - c0).max(0.0),
                            init_seconds,
                        }),
                        (Err(e), _) | (_, Err(e)) => {
                            Err(format!("could not account worker CPU time: {e}"))
                        }
                    }
                }
            }
            Ok(Ev::Fail(e)) => Err(format!("worker failed during RUN: {e}")),
            Ok(Ev::Ready(_) | Ev::ExtraBytes) => Err("protocol error".into()),
            Err(_) => Err(format!("trial exceeded timeout {:?}", self.run_timeout)),
        };
        self.kill();
        out
    }

    fn watch_grace(&mut self, grace: Duration) -> (bool, bool) {
        let t = Instant::now();
        let mut extra = false;
        loop {
            while let Ok(ev) = self.events.try_recv() {
                if matches!(ev, Ev::ExtraBytes) {
                    extra = true;
                }
            }
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return (true, extra);
            }
            if extra || t.elapsed() >= grace {
                return (false, extra);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Kill the whole process group, reap, join helper threads, and wipe the
    /// scratch directory. Strictly idempotent so a reused PGID is never signalled.
    pub fn kill(&mut self) {
        if self.killed {
            return;
        }
        self.killed = true;
        drop(self.stdin.take());
        unsafe {
            libc::killpg(self.pgid, libc::SIGKILL);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(h) = self.stdout_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.stderr_thread.take() {
            let _ = h.join();
        }
        let _ = std::fs::remove_dir_all(&self.scratch);
    }
}

impl Drop for ReadyWorker {
    fn drop(&mut self) {
        self.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::{drain_stderr_stream, sanitize_line, MAX_STDERR_LINES, MAX_STDERR_LINE_BYTES};

    #[test]
    fn stderr_lines_are_sanitized() {
        assert_eq!(sanitize_line("ok\ttab"), "ok\ttab");
        assert_eq!(
            sanitize_line("fake\r=== tpow-bench OK ===\x1b[2K"),
            "fake?=== tpow-bench OK ===?[2K"
        );
        assert_eq!(sanitize_line(&"x".repeat(1000)).len(), 400);
    }

    #[test]
    fn stderr_drain_bounds_no_newline_flood() {
        // 2 MiB with zero newlines must be drained in O(1) memory as 1 truncated line.
        let payload = vec![b'A'; 2 * 1024 * 1024];
        let mut emitted = Vec::new();
        let count = drain_stderr_stream(&payload[..], false, |s| emitted.push(s.to_string()));
        assert_eq!(count, 1);
        assert_eq!(emitted.len(), 1);
        assert!(emitted[0].ends_with("..."));
        assert!(emitted[0].len() <= 403);

        // Quiet mode counts lines with zero emitted strings.
        let mut quiet_emitted = Vec::new();
        let qcount = drain_stderr_stream(&payload[..], true, |s| quiet_emitted.push(s.to_string()));
        assert_eq!(qcount, 1);
        assert!(quiet_emitted.is_empty());

        // Line cap triggers suppression notice exactly once.
        let many = "hi\n".repeat(MAX_STDERR_LINES + 50);
        let mut out = Vec::new();
        let n = drain_stderr_stream(many.as_bytes(), false, |s| out.push(s.to_string()));
        assert_eq!(n, MAX_STDERR_LINES + 50);
        assert_eq!(out.len(), MAX_STDERR_LINES + 1);
        assert!(out.last().unwrap().contains("suppressed"));
        const { assert!(MAX_STDERR_LINE_BYTES >= 400) };
    }
}
