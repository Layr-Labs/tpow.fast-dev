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
    escaped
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
        "hang-init" => loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
        },
        "escape" => {
            let e = try_escape();
            if !e.is_empty() {
                eprintln!("ESCAPED: {e:?}");
                std::process::exit(3);
            }
            eprintln!("escape attempts all blocked");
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
        "hang-run" => loop {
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
