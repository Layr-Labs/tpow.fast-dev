//! CPU-time accounting of a sandboxed process tree.
//!
//! Linux (ranked): sums `utime+stime+cutime+cstime` over the root and all live
//! descendants from `/proc/<pid>/stat`, failing closed if `/proc` cannot be
//! read or the root PID is absent. A child's own time is counted while it is
//! alive; once reaped it moves into its parent's `cutime`/`cstime`. Auto-reaped
//! children (SIGCHLD ignored) are blocked by the seccomp filter (`seccomp.rs`);
//! threads, including exited ones, stay in their process's counters.
//!
//! macOS (dev only, never official): uses libproc (`proc_listallpids` +
//! `proc_pidinfo`) so local CPU-budget tests work without `/proc`.

use std::collections::{HashMap, HashSet};

pub fn clk_tck() -> f64 {
    let v = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if v > 0 {
        v as f64
    } else {
        100.0
    }
}

/// Parse `(ppid, utime+stime+cutime+cstime)` from the contents of `/proc/<pid>/stat`.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
pub(crate) fn parse_proc_stat(s: &str) -> Option<(i32, u64)> {
    let close = s.rfind(')')?;
    let rest = s.get(close + 2..)?;
    let f: Vec<&str> = rest.split_whitespace().collect();
    // rest[0]=state(3) rest[1]=ppid(4) ... utime(14)=rest[11] stime=rest[12] cutime=rest[13] cstime=rest[14]
    let ppid: i32 = f.get(1)?.parse().ok()?;
    let mut total = 0u64;
    for i in 11..=14 {
        let v: u64 = f.get(i)?.parse().ok()?;
        total = total.saturating_add(v);
    }
    Some((ppid, total))
}

fn descends_from(parent: &HashMap<i32, i32>, pid: i32, root: i32) -> bool {
    let mut cur = pid;
    for _ in 0..64 {
        if cur == root {
            return true;
        }
        match parent.get(&cur) {
            Some(&p) if p > 0 && p != cur => cur = p,
            _ => return false,
        }
    }
    false
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
type ProcSnapshot<T> = (HashMap<i32, i32>, HashMap<i32, T>);

#[cfg(target_os = "linux")]
fn read_stat(pid: i32) -> Option<(i32, u64)> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_proc_stat(&s)
}

#[cfg(target_os = "linux")]
fn snapshot() -> Result<ProcSnapshot<u64>, String> {
    let rd = std::fs::read_dir("/proc").map_err(|e| format!("read /proc: {e}"))?;
    let mut parent: HashMap<i32, i32> = HashMap::new();
    let mut ticks: HashMap<i32, u64> = HashMap::new();
    for ent in rd.flatten() {
        let Some(pid) = ent.file_name().to_str().and_then(|s| s.parse::<i32>().ok()) else {
            continue;
        };
        if let Some((pp, t)) = read_stat(pid) {
            parent.insert(pid, pp);
            ticks.insert(pid, t);
        }
    }
    Ok((parent, ticks))
}

#[cfg(target_os = "macos")]
fn mach_tick_seconds() -> f64 {
    #[repr(C)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }
    extern "C" {
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> libc::c_int;
    }
    let mut info = MachTimebaseInfo { numer: 0, denom: 0 };
    let rc = unsafe { mach_timebase_info(&mut info) };
    if rc == 0 && info.denom > 0 {
        (info.numer as f64 / info.denom as f64) * 1e-9
    } else {
        1e-9
    }
}

#[cfg(target_os = "macos")]
fn snapshot_macos() -> Result<ProcSnapshot<f64>, String> {
    // proc_listallpids(NULL, 0) returns the number of PIDs (not bytes); the
    // second call takes buffersize in bytes and also returns the PID count.
    let npids = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) };
    if npids <= 0 {
        return Err("proc_listallpids failed".into());
    }
    // Leave slack for processes spawned between count query and fetch.
    let cap = (npids as usize).saturating_add(64);
    let mut pids = vec![0 as libc::pid_t; cap];
    let buf_bytes = pids
        .len()
        .checked_mul(std::mem::size_of::<libc::pid_t>())
        .and_then(|n| libc::c_int::try_from(n).ok())
        .ok_or_else(|| "proc_listallpids buffer size overflow".to_string())?;
    let got = unsafe { libc::proc_listallpids(pids.as_mut_ptr() as *mut libc::c_void, buf_bytes) };
    if got <= 0 {
        return Err("proc_listallpids read failed".into());
    }
    let count = (got as usize).min(pids.len());
    let tick_s = mach_tick_seconds();
    let mut parent = HashMap::new();
    let mut secs = HashMap::new();
    for &pid in &pids[..count] {
        if pid <= 0 {
            continue;
        }
        let mut bsd: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let bsz = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
        let rc = unsafe {
            libc::proc_pidinfo(
                pid,
                libc::PROC_PIDTBSDINFO,
                0,
                &mut bsd as *mut _ as *mut libc::c_void,
                bsz,
            )
        };
        if rc != bsz {
            continue;
        }
        let mut task: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
        let tsz = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
        let rc = unsafe {
            libc::proc_pidinfo(
                pid,
                libc::PROC_PIDTASKINFO,
                0,
                &mut task as *mut _ as *mut libc::c_void,
                tsz,
            )
        };
        if rc != tsz {
            continue;
        }
        parent.insert(pid, bsd.pbi_ppid as i32);
        let ticks = task.pti_total_user.saturating_add(task.pti_total_system);
        secs.insert(pid, ticks as f64 * tick_s);
    }
    Ok((parent, secs))
}

/// Total CPU seconds consumed so far by `root` and its live descendants.
///
/// Fails closed (`Err`) if process accounting cannot observe `root`.
pub fn tree_cpu_seconds(root: i32) -> Result<f64, String> {
    #[cfg(target_os = "linux")]
    {
        let (parent, ticks) = snapshot()?;
        if !ticks.contains_key(&root) {
            return Err(format!("root pid {root} not visible in /proc"));
        }
        let total: u64 = ticks
            .iter()
            .filter(|(&pid, _)| descends_from(&parent, pid, root))
            .map(|(_, &t)| t)
            .sum();
        Ok(total as f64 / clk_tck())
    }
    #[cfg(target_os = "macos")]
    {
        let (parent, secs) = snapshot_macos()?;
        if !secs.contains_key(&root) {
            return Err(format!("root pid {root} not visible via proc_pidinfo"));
        }
        let total: f64 = secs
            .iter()
            .filter(|(&pid, _)| descends_from(&parent, pid, root))
            .map(|(_, &t)| t)
            .sum();
        Ok(total)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = root;
        Err("process-tree CPU accounting is unsupported on this OS".into())
    }
}

/// PIDs (host namespace) of `root` and its live descendants.
///
/// Fails closed (`Err`) if `root` cannot be observed.
pub fn tree_pids(root: i32) -> Result<HashSet<i32>, String> {
    #[cfg(target_os = "linux")]
    {
        let (parent, _) = snapshot()?;
        if !parent.contains_key(&root) {
            return Err(format!("root pid {root} not visible in /proc"));
        }
        Ok(parent
            .keys()
            .copied()
            .filter(|&pid| descends_from(&parent, pid, root))
            .collect())
    }
    #[cfg(target_os = "macos")]
    {
        let (parent, _) = snapshot_macos()?;
        if !parent.contains_key(&root) {
            return Err(format!("root pid {root} not visible via proc_pidinfo"));
        }
        Ok(parent
            .keys()
            .copied()
            .filter(|&pid| descends_from(&parent, pid, root))
            .collect())
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = root;
        Err("process-tree enumeration is unsupported on this OS".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_proc_stat_handles_comm_parens_and_truncation() {
        // Real /proc/<pid>/stat format: pid (comm) state ppid pgrp session tty_nr tpgid flags minflt cminflt majflt cmajflt utime stime cutime cstime ...
        let line = "42 (weird (name) 2) S 10 42 42 0 -1 4194304 1 2 3 4 100 20 30 5 20 0 1 0 999";
        assert_eq!(parse_proc_stat(line), Some((10, 155)));
        // Truncated or corrupt lines must return None, never panic.
        assert_eq!(parse_proc_stat(""), None);
        assert_eq!(parse_proc_stat("42 (abc)"), None);
        assert_eq!(parse_proc_stat("42 (abc) "), None);
        assert_eq!(parse_proc_stat("42 (abc) S 10 1 2"), None);
    }

    #[test]
    fn descends_from_walks_tree_and_guards_cycles() {
        let parent: HashMap<i32, i32> = [(10, 1), (20, 10), (30, 20), (40, 41), (41, 40)]
            .into_iter()
            .collect();
        assert!(descends_from(&parent, 10, 10));
        assert!(descends_from(&parent, 30, 10));
        assert!(!descends_from(&parent, 1, 10));
        assert!(!descends_from(&parent, 40, 10));
    }

    #[test]
    fn tree_cpu_seconds_measures_current_process() {
        let pid = std::process::id() as i32;
        assert!(tree_pids(pid).unwrap().contains(&pid));
        let t0 = tree_cpu_seconds(pid).unwrap();
        let start = std::time::Instant::now();
        let mut acc = 0u64;
        while start.elapsed() < std::time::Duration::from_millis(80) {
            for i in 0..10_000u64 {
                acc = acc.wrapping_add(std::hint::black_box(i));
            }
        }
        std::hint::black_box(acc);
        let dt = tree_cpu_seconds(pid).unwrap() - t0;
        assert!((0.02..2.0).contains(&dt), "unexpected CPU delta {dt:.4} s");
    }
}
