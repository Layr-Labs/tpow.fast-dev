//! Construction of the sandboxed worker command line.
//!
//! Linux: bubblewrap. An ALLOW-LIST of read-only system paths (not the host
//! root: read-only is not confidential, see docs/SECURITY-REVIEW.md H3),
//! masked sensitive `/sys` and `/proc` subtrees, fresh `/dev` remounted
//! read-only with only the NVIDIA device nodes of the selected GPU, private
//! size-capped `/tmp`, `/dev/shm`, `/run` and scratch tmpfs mounts, no
//! network, no IPC/UTS/cgroup/pid sharing, all capabilities dropped, cleared
//! environment, a hardened seccomp filter (`seccomp.rs`), die-with-parent.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct SandboxSpec<'a> {
    pub solver: &'a Path,
    pub scratch: &'a Path,
    /// UUID of the GPU to expose (CUDA_VISIBLE_DEVICES), None for CPU-only runs.
    pub gpu_uuid: Option<&'a str>,
    /// /dev/nvidia<minor> of the selected GPU; None binds no GPU node (fail closed).
    pub gpu_minor: Option<u32>,
    pub user_namespace: bool,
    /// fd of a compiled seccomp filter for `bwrap --seccomp` (None: no filter).
    pub seccomp_fd: Option<i32>,
}

/// System paths visible (read-only) inside the sandbox: the loader, libraries,
/// toolchain runtime and the NVIDIA user-space driver live under these. Paths
/// that are symlinks on the host (merged-/usr distros) are recreated as
/// symlinks. Nothing else of the host filesystem is visible.
const SYSTEM_RO: &[&str] = &[
    "/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/sys",
];

/// Sensitive `/sys` subtrees masked with an empty read-only tmpfs immediately
/// after `--ro-bind /sys /sys` (which is recursive, `MS_BIND | MS_REC`).
///
/// Deliberately preserves `/sys/bus/pci`, `/sys/devices/pci*`,
/// `/sys/devices/system/cpu`, `/sys/devices/system/node`, and `/sys/module`
/// (read-only) so CUDA, NVML, and NUMA/CPU topology queries keep working, while
/// hiding the host cgroup v2 tree (`/sys/fs/cgroup`), debugfs/tracefs/bpffs
/// (`/sys/kernel`), firmware tables (`/sys/firmware`), host NICs/MACs
/// (`/sys/class/net`), and InfiniBand fabric metadata (`/sys/class/infiniband`).
const SYS_MASK_DIRS: &[&str] = &[
    "/sys/fs",
    "/sys/kernel",
    "/sys/firmware",
    "/sys/class/net",
    "/sys/class/infiniband",
];

/// Global `/proc` files masked with `--ro-bind /dev/null` when present on the
/// host (standard container hardening against kernel/boot info leaks).
const PROC_MASK_FILES: &[&str] = &[
    "/proc/modules",
    "/proc/kallsyms",
    "/proc/cmdline",
    "/proc/keys",
    "/proc/kcore",
    "/proc/timer_list",
    "/proc/sched_debug",
];

/// Individual /etc entries the dynamic loader and libc need.
const ETC_RO: &[&str] = &[
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/alternatives",
    "/etc/localtime",
    "/etc/nsswitch.conf",
];

pub fn bwrap_path() -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|p| {
        std::env::split_paths(&p)
            .map(|d| d.join("bwrap"))
            .find(|c| c.is_file())
    })
}

/// Size caps (in decimal bytes, as required by `bwrap --size BYTES`) for
/// private tmpfs mounts. Large enough for CUDA/cuBLASLt runtime metadata, small
/// enough to stop a worker filling 50% of host RAM via `/dev/shm` or `/tmp`.
const TMP_TMPFS_BYTES: &str = "1073741824"; // 1 GiB
const SHM_TMPFS_BYTES: &str = "1073741824"; // 1 GiB
const RUN_TMPFS_BYTES: &str = "67108864"; // 64 MiB
/// Empty read-only tmpfs masks (`/sys/*`, `TPOW_SANDBOX_HIDE` dirs).
const MASK_TMPFS_BYTES: &str = "4096"; // 4 KiB (immediately remounted RO)
/// The worker's writable scratch (cwd, HOME, TMPDIR, CUDA JIT cache) is a
/// private tmpfs, never a host directory, so a solver cannot fill the runner's
/// disk (docs/SECURITY-REVIEW.md, Pass 3, H16). Only the staged solver binary
/// is bind-mounted into it, read-only.
const SCRATCH_TMPFS_BYTES: &str = "1073741824"; // 1 GiB

/// Verify that `/dev/nvidia<minor>` exists on the host before launching a
/// sandboxed GPU worker (fail closed on misconfigured `TPOW_GPU_MINOR`).
pub fn validate_gpu_node(minor: u32) -> Result<(), String> {
    let p = PathBuf::from(format!("/dev/nvidia{minor}"));
    if p.exists() {
        Ok(())
    } else {
        Err(format!(
            "selected GPU device node {} does not exist",
            p.display()
        ))
    }
}

fn nvidia_nodes(minor: Option<u32>) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"]
        .iter()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .collect();
    // Fail closed: without a known minor no GPU node is exposed (binding
    // every /dev/nvidia<N> would hand the worker all GPUs of the host,
    // since CUDA_VISIBLE_DEVICES is only advisory). tpow-bench refuses to
    // start in that case; see docs/SECURITY-REVIEW.md H5.
    if let Some(m) = minor {
        let p = PathBuf::from(format!("/dev/nvidia{m}"));
        if p.exists() {
            v.push(p);
        }
    }
    v
}

fn parse_env_paths(var: &str, val: &str) -> Vec<String> {
    let mut out = Vec::new();
    for s in val.split(':').filter(|s| !s.is_empty()) {
        if s.starts_with('/') {
            out.push(s.to_string());
        } else {
            eprintln!(
                "warning: ignoring relative path {s:?} in {var} (sandbox requires absolute paths)"
            );
        }
    }
    out
}

fn env_paths(var: &str) -> Vec<String> {
    match std::env::var(var) {
        Ok(val) => parse_env_paths(var, &val),
        Err(_) => Vec::new(),
    }
}

/// Extra read-only binds supplied via environment: the worker's
/// `LD_LIBRARY_PATH` dirs (e.g. a CUDA install under `/opt` or `/tmp`) and
/// operator extras (`TPOW_SANDBOX_RO`, colon separated, for driver libraries in
/// unusual places). Mounted after the private `--tmpfs` layers (`/tmp`,
/// `/dev/shm`, `/run`) so paths staged under them are not shadowed, and before
/// `TPOW_SANDBOX_HIDE` so hide masks still apply.
fn extra_ro_paths() -> Vec<String> {
    let mut v = env_paths("TPOW_WORKER_LD_LIBRARY_PATH");
    v.extend(env_paths("TPOW_SANDBOX_RO"));
    v
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HideTarget {
    sandbox_path: String,
    is_dir: bool,
}

/// Resolve `TPOW_SANDBOX_HIDE` paths inside bound trees, canonicalizing through
/// merged-`/usr` symlinks (e.g. `/lib/secret` -> `/usr/lib/secret`) and failing
/// closed on non-file/non-dir objects (sockets, FIFOs, symlinks -> `/dev/null`).
fn hidden_targets(bound: &[String], extra_hide: &[String]) -> Vec<HideTarget> {
    let bound_canon: Vec<(&str, PathBuf)> = bound
        .iter()
        .map(|b| {
            let p = PathBuf::from(b);
            let c = std::fs::canonicalize(&p).unwrap_or(p);
            (b.as_str(), c)
        })
        .collect();

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    let mut push = |sandbox_path: PathBuf, is_dir: bool| {
        let s = sandbox_path.display().to_string();
        if seen.insert(s.clone()) {
            out.push(HideTarget {
                sandbox_path: s,
                is_dir,
            });
        }
    };

    for h in extra_hide {
        let hp = Path::new(h);
        let Ok(sym_meta) = std::fs::symlink_metadata(hp) else {
            continue;
        };
        // 1. Canonicalize to follow merged-/usr or parent symlinks, then map
        //    back onto the corresponding bound sandbox path.
        if let Ok(canon) = std::fs::canonicalize(hp) {
            for (b, b_canon) in &bound_canon {
                if let Ok(rel) = canon.strip_prefix(b_canon) {
                    let mapped = if rel.as_os_str().is_empty() {
                        PathBuf::from(b)
                    } else {
                        Path::new(b).join(rel)
                    };
                    let is_dir = std::fs::metadata(&canon).is_ok_and(|m| m.is_dir());
                    push(mapped, is_dir);
                    break;
                }
            }
        }
        // 2. Also mask the literal path if it sits directly under a bound tree
        //    (covers dangling symlinks and non-file/non-dir targets like FIFOs).
        for (b, _) in &bound_canon {
            if hp.starts_with(b) {
                let is_dir = !sym_meta.file_type().is_symlink() && sym_meta.is_dir();
                push(hp.to_path_buf(), is_dir);
                break;
            }
        }
    }
    out
}

fn base_env(scratch: &Path, gpu_uuid: Option<&str>) -> Vec<(String, String)> {
    let s = scratch.display().to_string();
    let mut env = vec![
        ("PATH".into(), "/usr/local/bin:/usr/bin:/bin".into()),
        ("HOME".into(), s.clone()),
        ("TMPDIR".into(), s.clone()),
        ("CUDA_CACHE_PATH".into(), format!("{s}/.nv-cache")),
        ("LANG".into(), "C".into()),
    ];
    if let Ok(ld) = std::env::var("TPOW_WORKER_LD_LIBRARY_PATH") {
        env.push(("LD_LIBRARY_PATH".into(), ld));
    }
    match gpu_uuid {
        Some(u) => env.push(("CUDA_VISIBLE_DEVICES".into(), u.to_string())),
        None => env.push(("CUDA_VISIBLE_DEVICES".into(), "".into())),
    }
    env
}

/// Sandboxed command (bwrap).
pub fn bwrap_command(bwrap: &Path, spec: &SandboxSpec) -> Command {
    bwrap_command_with_paths(
        bwrap,
        spec,
        &extra_ro_paths(),
        &env_paths("TPOW_SANDBOX_HIDE"),
    )
}

fn bwrap_command_with_paths(
    bwrap: &Path,
    spec: &SandboxSpec,
    extra_ro: &[String],
    hide_list: &[String],
) -> Command {
    let sys_masks: Vec<&str> = SYS_MASK_DIRS
        .iter()
        .copied()
        .filter(|p| Path::new(p).is_dir())
        .collect();
    let proc_masks: Vec<&str> = PROC_MASK_FILES
        .iter()
        .copied()
        .filter(|p| std::fs::symlink_metadata(p).is_ok())
        .collect();
    bwrap_command_inner(bwrap, spec, extra_ro, hide_list, &sys_masks, &proc_masks)
}

fn bwrap_command_inner(
    bwrap: &Path,
    spec: &SandboxSpec,
    extra_ro: &[String],
    hide_list: &[String],
    sys_masks: &[&str],
    proc_masks: &[&str],
) -> Command {
    let mut c = Command::new(bwrap);
    let scratch = spec.scratch.display().to_string();
    // The new root is an empty tmpfs; only allow-listed host paths appear.
    let mut bound = Vec::new();
    let mut sys_bound = false;
    for &p in SYSTEM_RO {
        let path = Path::new(p);
        match std::fs::symlink_metadata(path) {
            Ok(m) if m.file_type().is_symlink() => {
                if let Ok(t) = std::fs::read_link(path) {
                    c.args(["--symlink", &t.display().to_string(), p]);
                }
            }
            Ok(_) => {
                c.args(["--ro-bind", p, p]);
                bound.push(p.to_string());
                if p == "/sys" {
                    sys_bound = true;
                }
            }
            Err(_) => {}
        }
    }
    // Mask sensitive subtrees under the recursive /sys bind (host cgroup v2,
    // debugfs/tracefs/bpffs, firmware, NICs, InfiniBand fabric).
    if sys_bound {
        for &mask in sys_masks {
            c.args([
                "--size",
                MASK_TMPFS_BYTES,
                "--tmpfs",
                mask,
                "--remount-ro",
                mask,
            ]);
        }
    }
    for &p in ETC_RO {
        if std::fs::metadata(p).is_ok() {
            c.args(["--ro-bind", p, p]);
            bound.push(p.to_string());
        }
    }
    c.args(["--dev", "/dev", "--proc", "/proc"]);
    for &mask in proc_masks {
        c.args(["--ro-bind", "/dev/null", mask]);
    }
    if spec.gpu_uuid.is_some() {
        for n in nvidia_nodes(spec.gpu_minor) {
            let s = n.display().to_string();
            c.args(["--dev-bind", &s, &s]);
        }
    }
    c.args([
        "--size",
        TMP_TMPFS_BYTES,
        "--tmpfs",
        "/tmp",
        "--size",
        SHM_TMPFS_BYTES,
        "--tmpfs",
        "/dev/shm",
        "--size",
        RUN_TMPFS_BYTES,
        "--tmpfs",
        "/run",
    ]);
    // Mount TPOW_WORKER_LD_LIBRARY_PATH and TPOW_SANDBOX_RO after the private
    // tmpfs layers (matching tools/build-solver.sh) so libraries staged under
    // /tmp, /dev/shm or /run are not shadowed, and before TPOW_SANDBOX_HIDE so
    // hide masks still override them.
    for p in extra_ro {
        let path = Path::new(p);
        if path == Path::new("/") || std::fs::canonicalize(path).is_ok_and(|r| r == Path::new("/"))
        {
            eprintln!("warning: ignoring {p:?} in sandbox RO paths (refusing to bind host root)");
            continue;
        }
        if SYSTEM_RO.iter().any(|s| Path::new(s) == path)
            || bound.iter().any(|b| Path::new(b) == path)
        {
            continue;
        }
        if std::fs::metadata(path).is_ok() {
            c.args(["--ro-bind", p, p]);
            bound.push(p.clone());
        }
    }
    for hidden in hidden_targets(&bound, hide_list) {
        if hidden.is_dir {
            c.args([
                "--size",
                MASK_TMPFS_BYTES,
                "--tmpfs",
                &hidden.sandbox_path,
                "--remount-ro",
                &hidden.sandbox_path,
            ]);
        } else {
            c.args(["--ro-bind", "/dev/null", &hidden.sandbox_path]);
        }
    }
    // Scratch is a size-capped private tmpfs at the same path (H16); the staged
    // solver binary (copied there by the harness before launch) is bound in read-only.
    let solver = spec.solver.display().to_string();
    c.args(["--size", SCRATCH_TMPFS_BYTES, "--tmpfs", &scratch]);
    c.args(["--ro-bind", &solver, &solver]);
    // Remount /dev read-only AFTER --dev-bind and --tmpfs /dev/shm: character
    // devices (/dev/nvidia*, /dev/null, /dev/urandom) remain usable for O_RDWR
    // and ioctl, and /dev/shm stays writable (separate 1 GiB mount), while
    // creating files directly inside the uncapped /dev tmpfs is blocked.
    // Then remount / read-only once every mount point exists.
    c.args([
        "--remount-ro",
        "/dev",
        "--remount-ro",
        "/",
        "--chdir",
        &scratch,
    ]);
    c.args([
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-pid",
    ]);
    if spec.user_namespace {
        // Fail closed on cgroup namespace isolation whenever userns is active.
        c.args([
            "--unshare-cgroup",
            "--unshare-user",
            "--uid",
            "65534",
            "--gid",
            "65534",
        ]);
    } else {
        c.args(["--unshare-cgroup-try"]);
    }
    c.args([
        "--cap-drop",
        "ALL",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
    ]);
    if let Some(fd) = spec.seccomp_fd {
        c.args(["--seccomp", &fd.to_string()]);
    }
    for (k, v) in base_env(spec.scratch, spec.gpu_uuid) {
        c.args(["--setenv", &k, &v]);
    }
    c.arg("--").arg(spec.solver);
    c
}

/// Unconfined command (development fallback only; never official).
pub fn plain_command(spec: &SandboxSpec) -> Command {
    let mut c = Command::new(spec.solver);
    c.current_dir(spec.scratch).env_clear();
    for (k, v) in base_env(spec.scratch, spec.gpu_uuid) {
        c.env(k, v);
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bwrap_argv_enforces_allowlist_tmpfs_caps_and_isolation() {
        let scratch = Path::new("/tmp/tpow-worker-test");
        let solver = Path::new("/tmp/tpow-worker-test/solver");
        let spec = SandboxSpec {
            solver,
            scratch,
            gpu_uuid: Some("GPU-test-uuid"),
            gpu_minor: None,
            user_namespace: true,
            seccomp_fd: Some(7),
        };
        let cmd = bwrap_command_inner(
            Path::new("/usr/bin/bwrap"),
            &spec,
            &[],
            &[],
            SYS_MASK_DIRS,
            PROC_MASK_FILES,
        );
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();

        // Must never bind the host root.
        for w in args.windows(3) {
            assert_ne!(w, ["--ro-bind", "/", "/"]);
        }
        // Bounded tmpfs mounts for /tmp, /dev/shm, /run.
        assert!(args
            .windows(4)
            .any(|w| w == ["--size", TMP_TMPFS_BYTES, "--tmpfs", "/tmp"]));
        assert!(args
            .windows(4)
            .any(|w| w == ["--size", SHM_TMPFS_BYTES, "--tmpfs", "/dev/shm"]));
        assert!(args
            .windows(4)
            .any(|w| w == ["--size", RUN_TMPFS_BYTES, "--tmpfs", "/run"]));
        // /dev is remounted RO AFTER /dev/shm so file creation in /dev is blocked
        // while /dev/shm and char devices stay usable.
        let shm_pos = args
            .windows(2)
            .position(|w| w == ["--tmpfs", "/dev/shm"])
            .unwrap();
        let dev_ro_pos = args
            .windows(2)
            .position(|w| w == ["--remount-ro", "/dev"])
            .unwrap();
        assert!(shm_pos < dev_ro_pos);
        // Sensitive /proc masks are always applied when passed.
        for p in PROC_MASK_FILES {
            assert!(
                args.windows(3).any(|w| w == ["--ro-bind", "/dev/null", *p]),
                "missing /proc mask for {p} in {args:?}"
            );
        }
        // Fail closed: no /dev/nvidia<N> bound when minor is None.
        assert!(!args.iter().any(|a| a.starts_with("/dev/nvidia0")));
        // Required isolation flags + fail-closed --unshare-cgroup + seccomp fd + remount-ro.
        for flag in [
            "--remount-ro",
            "--unshare-net",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-pid",
            "--unshare-cgroup",
            "--unshare-user",
            "--cap-drop",
            "--new-session",
            "--die-with-parent",
            "--clearenv",
        ] {
            assert!(args.iter().any(|a| a == flag), "missing {flag} in {args:?}");
        }
        assert!(!args.iter().any(|a| a == "--unshare-cgroup-try"));
        assert!(args.windows(2).any(|w| w == ["--seccomp", "7"]));
        assert!(args
            .windows(3)
            .any(|w| w == ["--setenv", "CUDA_VISIBLE_DEVICES", "GPU-test-uuid"]));
        assert_eq!(args.last().unwrap(), "/tmp/tpow-worker-test/solver");
    }

    #[test]
    fn sys_masks_are_applied_when_sys_is_present() {
        // Verify SYS_MASK_DIRS covers host cgroup v2, kernel, firmware, NICs, InfiniBand.
        for required in [
            "/sys/fs",
            "/sys/kernel",
            "/sys/firmware",
            "/sys/class/net",
            "/sys/class/infiniband",
        ] {
            assert!(SYS_MASK_DIRS.contains(&required));
        }
        // On Linux hosts where /sys exists, confirm all mask args appear in bwrap argv.
        if Path::new("/sys").is_dir() {
            let scratch = Path::new("/tmp/tpow-worker-sys");
            let solver = Path::new("/tmp/tpow-worker-sys/solver");
            let spec = SandboxSpec {
                solver,
                scratch,
                gpu_uuid: None,
                gpu_minor: None,
                user_namespace: true,
                seccomp_fd: None,
            };
            let cmd = bwrap_command_inner(
                Path::new("/usr/bin/bwrap"),
                &spec,
                &[],
                &[],
                SYS_MASK_DIRS,
                PROC_MASK_FILES,
            );
            let args: Vec<String> = cmd
                .get_args()
                .map(|a| a.to_string_lossy().into_owned())
                .collect();
            for mask in SYS_MASK_DIRS {
                assert!(
                    args.windows(6).any(|w| w
                        == [
                            "--size",
                            MASK_TMPFS_BYTES,
                            "--tmpfs",
                            *mask,
                            "--remount-ro",
                            *mask
                        ]),
                    "missing /sys RO tmpfs mask for {mask} in {args:?}"
                );
            }
        }
    }

    #[test]
    fn hide_masks_both_directories_and_files() {
        let scratch = Path::new("/tmp/tpow-worker-hide");
        let solver = Path::new("/tmp/tpow-worker-hide/solver");
        let spec = SandboxSpec {
            solver,
            scratch,
            gpu_uuid: None,
            gpu_minor: None,
            user_namespace: false,
            seccomp_fd: None,
        };
        // /usr/bin exists as a dir and /usr/bin/env exists as a file on both Linux and macOS.
        let hide = vec!["/usr/bin".to_string(), "/usr/bin/env".to_string()];
        let cmd = bwrap_command_with_paths(Path::new("/usr/bin/bwrap"), &spec, &[], &hide);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.windows(6).any(|w| {
            w == [
                "--size",
                MASK_TMPFS_BYTES,
                "--tmpfs",
                "/usr/bin",
                "--remount-ro",
                "/usr/bin",
            ]
        }));
        assert!(args
            .windows(3)
            .any(|w| w == ["--ro-bind", "/dev/null", "/usr/bin/env"]));
        // user_namespace=false falls back to --unshare-cgroup-try.
        assert!(args.iter().any(|a| a == "--unshare-cgroup-try"));
    }

    #[test]
    fn hide_canonicalizes_merged_usr_symlinks_and_masks_special_files() {
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let base = PathBuf::from(format!("/tmp/tpow-hide-merged-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let _cleanup = Cleanup(base.clone());
        let usr = base.join("usr");
        let usr_lib = usr.join("lib");
        let secret_dir = usr_lib.join("secret-dir");
        let secret_file = usr_lib.join("secret.key");
        let lib_link = base.join("lib");
        std::fs::create_dir_all(&secret_dir).unwrap();
        std::fs::write(&secret_file, b"classified").unwrap();
        // Simulate merged-/usr: `<base>/lib -> usr/lib`.
        std::os::unix::fs::symlink("usr/lib", &lib_link).unwrap();
        // Also test a non-file/non-dir target (FIFO) inside the bound dir.
        let fifo = usr_lib.join("control.fifo");
        let fifo_c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) }, 0);

        let scratch = base.join("scratch");
        let solver = scratch.join("solver");
        let spec = SandboxSpec {
            solver: &solver,
            scratch: &scratch,
            gpu_uuid: None,
            gpu_minor: None,
            user_namespace: true,
            seccomp_fd: None,
        };
        let extra_ro = vec![usr.display().to_string()];
        // Operator specifies hide paths through the `/lib` symlink + the FIFO.
        let hide = vec![
            lib_link.join("secret.key").display().to_string(),
            lib_link.join("secret-dir").display().to_string(),
            fifo.display().to_string(),
        ];
        let cmd = bwrap_command_with_paths(Path::new("/usr/bin/bwrap"), &spec, &extra_ro, &hide);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();

        let sf = secret_file.display().to_string();
        let sd = secret_dir.display().to_string();
        let ff = fifo.display().to_string();
        assert!(
            args.windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", sf.as_str()]),
            "merged-/usr file hide missed {sf}: {args:?}"
        );
        assert!(
            args.windows(6).any(|w| {
                w == [
                    "--size",
                    MASK_TMPFS_BYTES,
                    "--tmpfs",
                    sd.as_str(),
                    "--remount-ro",
                    sd.as_str(),
                ]
            }),
            "merged-/usr dir hide missed {sd}: {args:?}"
        );
        assert!(
            args.windows(3)
                .any(|w| w == ["--ro-bind", "/dev/null", ff.as_str()]),
            "special file (FIFO) hide missed {ff}: {args:?}"
        );
    }

    #[test]
    fn extra_ro_under_tmp_mounts_after_tmpfs_and_before_hide_and_remount_ro() {
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        let base = PathBuf::from(format!("/tmp/tpow-sandbox-order-{}", std::process::id()));
        let cuda_lib = base.join(".cuda/lib");
        let secret_dir = cuda_lib.join("private");
        let secret_file = cuda_lib.join("secret.key");
        let _cleanup = Cleanup(base.clone());
        std::fs::create_dir_all(&secret_dir).unwrap();
        std::fs::write(&secret_file, b"hidden").unwrap();

        let scratch = base.join("worker-scratch");
        let solver = scratch.join("solver");
        let spec = SandboxSpec {
            solver: &solver,
            scratch: &scratch,
            gpu_uuid: None,
            gpu_minor: None,
            user_namespace: false,
            seccomp_fd: None,
        };

        let cuda_lib_s = cuda_lib.display().to_string();
        let secret_dir_s = secret_dir.display().to_string();
        let secret_file_s = secret_file.display().to_string();
        let scratch_s = scratch.display().to_string();

        let extra_ro = vec![
            "/".to_string(),
            "/usr/..".to_string(),
            cuda_lib_s.clone(),
            format!("{cuda_lib_s}/"),
        ];
        let hide = vec![secret_file_s.clone(), secret_dir_s.clone()];
        let cmd = bwrap_command_with_paths(Path::new("/usr/bin/bwrap"), &spec, &extra_ro, &hide);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();

        let pos = |needle: &[&str]| {
            args.windows(needle.len())
                .position(|w| w.iter().map(String::as_str).eq(needle.iter().copied()))
                .unwrap_or_else(|| panic!("missing {needle:?} in {args:?}"))
        };

        let usr_pos = pos(&["--ro-bind", "/usr", "/usr"]);
        let tmp_pos = pos(&["--size", TMP_TMPFS_BYTES, "--tmpfs", "/tmp"]);
        let shm_pos = pos(&["--size", SHM_TMPFS_BYTES, "--tmpfs", "/dev/shm"]);
        let run_pos = pos(&["--size", RUN_TMPFS_BYTES, "--tmpfs", "/run"]);
        let extra_pos = pos(&["--ro-bind", &cuda_lib_s, &cuda_lib_s]);
        let hide_file_pos = pos(&["--ro-bind", "/dev/null", &secret_file_s]);
        let hide_dir_pos = pos(&[
            "--size",
            MASK_TMPFS_BYTES,
            "--tmpfs",
            &secret_dir_s,
            "--remount-ro",
            &secret_dir_s,
        ]);
        let scratch_pos = pos(&["--size", SCRATCH_TMPFS_BYTES, "--tmpfs", &scratch_s]);

        let dev_remount_pos = pos(&["--remount-ro", "/dev"]);
        let remount_pos = pos(&["--remount-ro", "/"]);
        let solver_s = solver.display().to_string();
        let solver_pos = pos(&["--ro-bind", &solver_s, &solver_s]);
        assert!(
            scratch_pos < solver_pos,
            "solver must be bound after the scratch tmpfs"
        );
        assert!(solver_pos < dev_remount_pos);
        assert!(dev_remount_pos < remount_pos);
        // The host scratch directory itself is never bind-mounted writable.
        assert!(!args
            .windows(3)
            .any(|w| w == ["--bind", &scratch_s, &scratch_s]));

        assert!(usr_pos < tmp_pos);
        assert!(tmp_pos < shm_pos);
        assert!(shm_pos < run_pos);
        assert!(run_pos < extra_pos);
        assert!(extra_pos < hide_file_pos);
        assert!(extra_pos < hide_dir_pos);
        assert!(hide_file_pos < scratch_pos);
        assert!(hide_dir_pos < scratch_pos);
        assert!(scratch_pos < remount_pos);

        // Deduplicated and refuses host root bindings.
        let extra_count = args
            .windows(3)
            .filter(|w| {
                w[0] == "--ro-bind"
                    && Path::new(&w[1]) == cuda_lib.as_path()
                    && Path::new(&w[2]) == cuda_lib.as_path()
            })
            .count();
        assert_eq!(extra_count, 1);
        for w in args.windows(3) {
            assert_ne!(w, ["--ro-bind", "/", "/"]);
            assert_ne!(w, ["--ro-bind", "/usr/..", "/usr/.."]);
        }
    }

    #[test]
    fn parse_env_paths_keeps_absolute_and_drops_relative() {
        assert_eq!(
            parse_env_paths(
                "TPOW_WORKER_LD_LIBRARY_PATH",
                ":/tmp/cuda/lib:relative/dir:/opt/cuda/lib64::"
            ),
            vec!["/tmp/cuda/lib".to_string(), "/opt/cuda/lib64".to_string()]
        );
    }
}
