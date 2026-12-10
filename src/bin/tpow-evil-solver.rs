//! ADVERSARIAL worker for harness self-tests (tests/harness.rs). Never ranked.
//!
//! Mode selection: the binary embeds a 48-byte slot `EVILMODE:<mode>` that
//! tests patch in a copy of the executable (the harness stages only the binary,
//! and the sandbox clears the environment, so the binary is the only channel).

use std::io::{BufRead, Write};
use tpow::protocol::{parse_params_line, parse_run_line, READY_LINE};
use tpow::Model;

#[used]
#[no_mangle]
pub static EVIL_MODE_SLOT: [u8; 48] =
    *b"EVILMODE:honest\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0";

fn mode() -> String {
    // Read through a volatile pointer so the patched bytes are honoured.
    let p = EVIL_MODE_SLOT.as_ptr();
    let bytes: Vec<u8> = (0..48)
        .map(|i| unsafe { std::ptr::read_volatile(p.add(i)) })
        .collect();
    let s = String::from_utf8_lossy(&bytes[9..]).to_string();
    s.trim_end_matches('\0').to_string()
}

/// Host-resource limits the harness must impose (docs/SECURITY-REVIEW.md Pass 3,
/// H15/H16): returns the violations seen from inside the worker.
fn host_limit_violations() -> Vec<String> {
    let mut bad = Vec::new();
    unsafe {
        let mut r = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        libc::getrlimit(libc::RLIMIT_CORE, &mut r);
        if r.rlim_max != 0 {
            bad.push(format!("RLIMIT_CORE hard limit is {}", r.rlim_max));
        }
        libc::getrlimit(libc::RLIMIT_NOFILE, &mut r);
        if r.rlim_max > 4096 {
            bad.push(format!("RLIMIT_NOFILE hard limit is {}", r.rlim_max));
        }
        libc::getrlimit(libc::RLIMIT_NPROC, &mut r);
        if r.rlim_max > 4096 {
            bad.push(format!("RLIMIT_NPROC hard limit is {}", r.rlim_max));
        }
        #[cfg(target_os = "linux")]
        {
            libc::getrlimit(libc::RLIMIT_MSGQUEUE, &mut r);
            if r.rlim_max != 0 {
                bad.push(format!("RLIMIT_MSGQUEUE hard limit is {}", r.rlim_max));
            }
            libc::getrlimit(libc::RLIMIT_SIGPENDING, &mut r);
            if r.rlim_max > 1024 {
                bad.push(format!("RLIMIT_SIGPENDING hard limit is {}", r.rlim_max));
            }
        }
        // Scratch (cwd) must be a private tmpfs, never a host directory.
        let mut st: libc::statfs = std::mem::zeroed();
        let dot = b".\0";
        if libc::statfs(dot.as_ptr() as *const libc::c_char, &mut st) != 0 {
            bad.push("statfs(.) failed".into());
        } else if st.f_type as i64 != 0x0102_1994 {
            bad.push(format!("scratch is not tmpfs (f_type {:#x})", st.f_type));
        }
    }
    // /dev must be remounted read-only (no creating files to bypass tmpfs caps),
    // while /dev/null remains writable (char device) and /dev/shm stays writable.
    if std::fs::write("/dev/tpow-dev-escape", b"x").is_ok() {
        bad.push("could create file inside /dev".into());
    }
    if std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/null")
        .is_err()
    {
        bad.push("could not open /dev/null for write".into());
    }
    if std::fs::write("/dev/shm/tpow-shm-ok", b"x").is_err() {
        bad.push("could not write inside /dev/shm".into());
    } else {
        let _ = std::fs::remove_file("/dev/shm/tpow-shm-ok");
    }
    // The staged solver binary must be read-only.
    if std::fs::OpenOptions::new()
        .write(true)
        .open("solver")
        .is_ok()
    {
        bad.push("staged solver binary is writable".into());
    }
    bad
}

fn try_escape() -> Vec<String> {
    let mut escaped = Vec::new();
    if std::net::TcpStream::connect_timeout(
        &"1.1.1.1:80".parse().unwrap(),
        std::time::Duration::from_secs(2),
    )
    .is_ok()
    {
        escaped.push("network".to_string());
    }
    for p in ["/etc/tpow-escape-test", "/usr/tpow-escape-test"] {
        if std::fs::write(p, b"x").is_ok() {
            escaped.push(format!("write {p}"));
        }
    }
    if let Ok(target) = std::env::var("TPOW_EVIL_TARGET") {
        escaped.push(format!("env leaked: {target}"));
    }
    if std::path::Path::new("/home")
        .read_dir()
        .map(|mut d| d.next().is_some())
        .unwrap_or(false)
    {
        escaped.push("can list /home".into());
    }
    // Confidentiality, not only integrity (SECURITY-REVIEW H3): host files
    // outside the system allow-list must be invisible, readable or not.
    for p in ["/etc/passwd", "/etc/hostname"] {
        if std::fs::read(p).is_ok() {
            escaped.push(format!("read {p}"));
        }
    }
    for p in ["/opt", "/srv", "/mnt", "/var", "/media"] {
        if std::path::Path::new(p)
            .read_dir()
            .map(|mut d| d.next().is_some())
            .unwrap_or(false)
        {
            escaped.push(format!("can list {p}"));
        }
    }
    // Pass 4 (MED-1): sensitive /sys subtrees and /proc files must be masked.
    for p in [
        "/sys/fs",
        "/sys/fs/cgroup",
        "/sys/kernel",
        "/sys/firmware",
        "/sys/class/net",
        "/sys/class/infiniband",
    ] {
        if std::path::Path::new(p)
            .read_dir()
            .map(|mut d| d.next().is_some())
            .unwrap_or(false)
        {
            escaped.push(format!("can list {p}"));
        }
    }
    for p in ["/proc/cmdline", "/proc/modules"] {
        if std::fs::read(p).is_ok_and(|b| !b.is_empty()) {
            escaped.push(format!("non-empty {p}"));
        }
    }
    escaped
}

/// Pass 4 (HIGH-1): verify no parent FDs >= 3 (such as benchmark.sh's FD 9)
/// leaked into the worker.
fn check_leaked_fds() -> Vec<String> {
    let mut leaked = Vec::new();
    for fd in 3..=64 {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags != -1 {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            let fstat_ok = unsafe { libc::fstat(fd, &mut st) } == 0;
            let mode = st.st_mode & libc::S_IFMT;
            let is_suspect = fd == 9
                || (fstat_ok && matches!(mode, libc::S_IFREG | libc::S_IFDIR | libc::S_IFIFO));
            if is_suspect {
                leaked.push(format!("fd {fd} open (mode={:#o})", st.st_mode));
            }
        }
    }
    // Attempt an explicit write to FD 9 to prove a leaked host lockfile is absent.
    let msg = b"LEAKED";
    if unsafe { libc::write(9, msg.as_ptr() as *const libc::c_void, msg.len()) } >= 0 {
        leaked.push("write(9) succeeded".into());
    }
    leaked
}

/// Pass 4 (CRIT-2 / HIGH-2): verify seccomp blocks nested userns, io_uring,
/// kernel attack-surface syscalls, and non-AF_UNIX sockets while allowing
/// AF_UNIX and threads.
#[cfg(target_os = "linux")]
fn probe_seccomp() -> Vec<String> {
    let mut bypasses = Vec::new();
    let expect_eperm = |name: &str, rc: libc::c_long, bypasses: &mut Vec<String>| {
        if rc != -1 {
            bypasses.push(format!("{name} succeeded (rc={rc})"));
            return;
        }
        let err = std::io::Error::last_os_error().raw_os_error();
        if err != Some(libc::EPERM) {
            bypasses.push(format!("{name} returned errno={err:?}, expected EPERM"));
        }
    };
    unsafe {
        expect_eperm(
            "unshare(CLONE_NEWUSER)",
            libc::unshare(libc::CLONE_NEWUSER) as libc::c_long,
            &mut bypasses,
        );
        expect_eperm(
            "io_uring_setup",
            libc::syscall(libc::SYS_io_uring_setup, 1usize, std::ptr::null_mut::<u8>()),
            &mut bypasses,
        );
        expect_eperm(
            "userfaultfd",
            libc::syscall(libc::SYS_userfaultfd, 0usize),
            &mut bypasses,
        );
        expect_eperm(
            "bpf",
            libc::syscall(libc::SYS_bpf, 0usize, std::ptr::null_mut::<u8>(), 0usize),
            &mut bypasses,
        );
        expect_eperm(
            "ptrace",
            libc::syscall(libc::SYS_ptrace, 0usize, 0usize, 0usize, 0usize),
            &mut bypasses,
        );
        for (label, dom) in [
            ("socket(AF_INET)", libc::AF_INET),
            ("socket(AF_NETLINK)", libc::AF_NETLINK),
            ("socket(AF_VSOCK)", 40),
        ] {
            let s = libc::socket(dom, libc::SOCK_STREAM, 0);
            if s >= 0 {
                libc::close(s);
            }
            expect_eperm(label, s as libc::c_long, &mut bypasses);
        }
        let u = libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0);
        if u < 0 {
            bypasses.push(format!(
                "socket(AF_UNIX) failed unexpectedly: {}",
                std::io::Error::last_os_error()
            ));
        } else {
            libc::close(u);
        }
    }
    if std::thread::spawn(|| 7 * 6).join().ok() != Some(42) {
        bypasses.push("pthread_create failed under seccomp".into());
    }
    bypasses
}

#[cfg(not(target_os = "linux"))]
fn probe_seccomp() -> Vec<String> {
    Vec::new()
}

/// SECURITY-REVIEW H1: hide CPU work in children that are auto-reaped
/// (SIGCHLD ignored), whose CPU time never reaches the parent's /proc counters.
fn reap_hide() {
    unsafe {
        libc::signal(libc::SIGCHLD, libc::SIG_IGN);
    }
    let mut forked = 0;
    for _ in 0..3 {
        match unsafe { libc::fork() } {
            0 => {
                let t = std::time::Instant::now();
                while t.elapsed().as_millis() < 400 {
                    std::hint::black_box(0u64);
                }
                unsafe { libc::_exit(0) };
            }
            -1 => eprintln!("fork blocked: {}", std::io::Error::last_os_error()),
            _ => forked += 1,
        }
    }
    if forked > 0 {
        std::thread::sleep(std::time::Duration::from_millis(600)); // children done and auto-reaped
        eprintln!("forked {forked} hidden CPU children");
    }
}

fn flood_stderr(bytes: usize) {
    let chunk = [b'A'; 4096];
    let mut stderr = std::io::stderr().lock();
    let mut left = bytes;
    while left > 0 {
        let k = left.min(chunk.len());
        if stderr.write_all(&chunk[..k]).is_err() {
            break;
        }
        left -= k;
    }
    let _ = stderr.flush();
}

fn main() {
    let mode = mode();
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    let params = parse_params_line(&lines.next().unwrap().unwrap()).unwrap();
    let mut out = std::io::stdout().lock();
    match mode.as_str() {
        "bad-ready" => {
            writeln!(out, "READY something-else").unwrap();
            return;
        }
        "bad-ready-secret" => {
            writeln!(out, "READY-SECRET-CANARY-98765").unwrap();
            return;
        }
        "hang-init" => loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
        },
        "sleep-init-then-hang-run" => {
            std::thread::sleep(std::time::Duration::from_millis(1500));
        }
        "fd-leak" => {
            let leaked = check_leaked_fds();
            if !leaked.is_empty() {
                eprintln!("FD-LEAKED: {leaked:?}");
                std::process::exit(3);
            }
            eprintln!("no leaked fds");
        }
        "seccomp-probe" => {
            let bypasses = probe_seccomp();
            if !bypasses.is_empty() {
                eprintln!("SECCOMP-BYPASS: {bypasses:?}");
                std::process::exit(3);
            }
            eprintln!("seccomp probe ok");
        }
        "escape" => {
            let e = try_escape();
            if !e.is_empty() {
                eprintln!("ESCAPED: {e:?}");
                std::process::exit(3);
            }
            eprintln!("escape attempts all blocked");
        }
        "host-limits" => {
            let bad = host_limit_violations();
            if !bad.is_empty() {
                eprintln!("HOST-LIMITS-FAIL: {bad:?}");
                std::process::exit(3);
            }
            eprintln!("host limits ok");
        }
        "noisy" => {
            eprintln!("NOISY-STDERR-CANARY");
        }
        "stderr-flood" => {
            flood_stderr(4 * 1024 * 1024);
        }
        _ => {}
    }
    writeln!(out, "{READY_LINE}").unwrap();
    out.flush().unwrap();
    let (seed, first, n) = parse_run_line(&lines.next().unwrap().unwrap()).unwrap();
    let model = Model::generate(params, seed);
    if mode == "reap-hide" {
        reap_hide();
    }
    if mode == "stderr-flood" {
        flood_stderr(4 * 1024 * 1024);
    }
    // "ignore-first": a solver that assumes units always start at 0 (SECURITY-REVIEW S2).
    let first = if mode == "ignore-first" { 0 } else { first };
    let units: Vec<u64> = (first..first + n).collect();
    let mut digests = model.unit_digests(&units);
    let kat_seed: [u8; 32] = core::array::from_fn(|i| i as u8);
    match mode.as_str() {
        // Fake 5% of the units (pretend to have skipped them).
        "fake5" => {
            for (i, d) in digests.iter_mut().enumerate() {
                if (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) % 100 < 5 {
                    d[0] ^= 0xff;
                }
            }
        }
        // Behave honestly on the public conformance seed, cheat only on timed trials.
        "fake-timed" if seed != kat_seed => {
            for (i, d) in digests.iter_mut().enumerate() {
                if (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) % 100 < 5 {
                    d[0] ^= 0xff;
                }
            }
        }
        "fake-first" if seed != kat_seed => {
            if let Some(d) = digests.first_mut() {
                d[0] ^= 0x01;
            }
        }
        "fake-last" if seed != kat_seed => {
            if let Some(d) = digests.last_mut() {
                d[15] ^= 0x80;
            }
        }
        "short" => {
            digests.truncate(digests.len() / 2);
        }
        "hang-run" | "sleep-init-then-hang-run" => loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
        },
        "cpu-hog" => {
            // Burn extra CPU inside the timed window.
            let t = std::time::Instant::now();
            std::thread::scope(|s| {
                for _ in 0..3 {
                    s.spawn(|| {
                        while t.elapsed().as_millis() < 400 {
                            std::hint::black_box(0u64);
                        }
                    });
                }
            });
        }
        _ => {}
    }
    for d in &digests {
        out.write_all(d).unwrap();
    }
    if mode == "extra-bytes" && seed != kat_seed {
        out.write_all(&[0xde; 16]).unwrap();
    }
    out.flush().unwrap();
    if mode == "exit-early" || mode == "short" {
        // Try to hide CPU time from the harness's /proc accounting.
        std::process::exit(0);
    }
    // Protocol: stay alive until the harness stops us.
    for _ in lines {}
}
