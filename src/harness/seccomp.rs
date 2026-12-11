//! Seccomp policy for workers: single-process, reduced kernel attack surface,
//! and no non-`AF_UNIX` sockets (Pass 1 H1 + Pass 4 CRIT-2/HIGH-2).
//!
//! Why:
//! 1. The CPU budget of the GPU-only tracks is measured from `/proc`
//!    (`procstat.rs`). Auto-reaped child processes (`SIGCHLD = SIG_IGN`) take
//!    their CPU time with them, so process creation is forbidden (`fork`,
//!    `vfork`, non-thread `clone`, `clone3 -> ENOSYS`). Threads (`CLONE_THREAD`)
//!    stay in their process's counters and remain allowed.
//! 2. Without blocking `unshare` and `setns`, a sandboxed worker inside
//!    `bwrap --cap-drop ALL` could call `unshare(CLONE_NEWUSER|CLONE_NEWNET|...)`
//!    to re-acquire `CAP_SYS_ADMIN` and `CAP_NET_ADMIN` in a nested namespace,
//!    exposing `nf_tables`, `tc`, `overlayfs`, and unbounded tmpfs mounts.
//! 3. `bwrap --unshare-net` does not isolate `AF_VSOCK` (reachable to
//!    `VMADDR_CID_HOST` on VM runners) or `NETLINK_KOBJECT_UEVENT`. Restricting
//!    `socket`/`socketpair` domain (`args[0]`) to `AF_UNIX` only closes
//!    `AF_VSOCK`, `AF_NETLINK`, `AF_PACKET`, `AF_INET*`, `AF_IB`, `AF_ALG`, etc.
//! 4. High-risk kernel LPE and per-UID quota exhaustion syscalls (`io_uring_*`,
//!    `userfaultfd`, `bpf`, `perf_event_open`, `ptrace`, `process_vm_*`,
//!    `mount*`, `fsopen`..`mount_setattr`, `keyctl`, `inotify_*`, `fanotify_*`,
//!    `open_by_handle_at`, `execveat`, `seccomp`, `kexec_*`, `*module`, etc.)
//!    are denied with `EPERM` so libc/CUDA probes degrade cleanly.
//!
//! Allowed syscalls required by CUDA/pthreads/AMX/bwrap: `clone(CLONE_THREAD)`,
//! `execve` (for `bwrap --seccomp` exec of the solver), `ioctl` (NVIDIA device
//! nodes), `prctl`, `arch_prctl` (TLS + Intel AMX), `tgkill`, `socket(AF_UNIX)`.

const BPF_LD_W_ABS: u16 = 0x20;
const BPF_JMP_JA: u16 = 0x05;
const BPF_JEQ_K: u16 = 0x15;
const BPF_JGE_K: u16 = 0x35;
const BPF_JSET_K: u16 = 0x45;
const BPF_RET_K: u16 = 0x06;

const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
const EPERM: u32 = 1;
const ENOSYS: u32 = 38;
const CLONE_THREAD: u32 = 0x0001_0000;
const AF_UNIX: u32 = 1;

// struct seccomp_data { int nr; __u32 arch; __u64 instruction_pointer; __u64 args[6]; }
const OFF_NR: u32 = 0;
const OFF_ARCH: u32 = 4;
const OFF_ARG0_LO: u32 = 16; // little-endian low word of args[0]
const OFF_ARG0_HI: u32 = 20; // little-endian high word of args[0]

struct Arch {
    audit: u32,
    x32_bit: bool,
    clone: u32,
    clone3: u32,
    socket: u32,
    socketpair: u32,
    deny: &'static [u32],
}

/// Denied x86_64 syscalls (from Linux `arch/x86/entry/syscalls/syscall_64.tbl`).
#[cfg_attr(not(test), allow(dead_code))]
const DENY_X86_64: &[u32] = &[
    57,  // fork
    58,  // vfork
    272, // unshare
    308, // setns
    165, // mount
    166, // umount2
    155, // pivot_root
    161, // chroot
    428, // open_tree
    429, // move_mount
    430, // fsopen
    431, // fsconfig
    432, // fsmount
    433, // fspick
    442, // mount_setattr
    425, // io_uring_setup
    426, // io_uring_enter
    427, // io_uring_register
    323, // userfaultfd
    321, // bpf
    298, // perf_event_open
    101, // ptrace
    310, // process_vm_readv
    311, // process_vm_writev
    312, // kcmp
    317, // seccomp
    303, // name_to_handle_at
    304, // open_by_handle_at
    248, // add_key
    249, // request_key
    250, // keyctl
    322, // execveat
    253, // inotify_init
    294, // inotify_init1
    300, // fanotify_init
    301, // fanotify_mark
    246, // kexec_load
    320, // kexec_file_load
    175, // init_module
    313, // finit_module
    176, // delete_module
    154, // modify_ldt
    135, // personality
    103, // syslog
    179, // quotactl
    443, // quotactl_fd
    169, // reboot
    167, // swapon
    168, // swapoff
    163, // acct
    173, // ioperm
    172, // iopl
    134, // uselib
    212, // lookup_dcookie
    444, // landlock_create_ruleset
    445, // landlock_add_rule
    446, // landlock_restrict_self
];

/// Denied aarch64 syscalls (from Linux `include/uapi/asm-generic/unistd.h`).
#[cfg_attr(not(test), allow(dead_code))]
const DENY_AARCH64: &[u32] = &[
    97,  // unshare
    268, // setns
    40,  // mount
    39,  // umount2
    41,  // pivot_root
    51,  // chroot
    428, // open_tree
    429, // move_mount
    430, // fsopen
    431, // fsconfig
    432, // fsmount
    433, // fspick
    442, // mount_setattr
    425, // io_uring_setup
    426, // io_uring_enter
    427, // io_uring_register
    282, // userfaultfd
    280, // bpf
    241, // perf_event_open
    117, // ptrace
    270, // process_vm_readv
    271, // process_vm_writev
    272, // kcmp
    277, // seccomp
    264, // name_to_handle_at
    265, // open_by_handle_at
    217, // add_key
    218, // request_key
    219, // keyctl
    281, // execveat
    26,  // inotify_init1
    262, // fanotify_init
    263, // fanotify_mark
    104, // kexec_load
    294, // kexec_file_load
    105, // init_module
    273, // finit_module
    106, // delete_module
    92,  // personality
    116, // syslog
    60,  // quotactl
    443, // quotactl_fd
    142, // reboot
    224, // swapon
    225, // swapoff
    89,  // acct
    18,  // lookup_dcookie
    444, // landlock_create_ruleset
    445, // landlock_add_rule
    446, // landlock_restrict_self
];

#[cfg_attr(not(test), allow(dead_code))]
const ARCH_X86_64: Arch = Arch {
    audit: 0xC000_003E,
    x32_bit: true,
    clone: 56,
    clone3: 435,
    socket: 41,
    socketpair: 53,
    deny: DENY_X86_64,
};

#[cfg_attr(not(test), allow(dead_code))]
const ARCH_AARCH64: Arch = Arch {
    audit: 0xC000_00B7,
    x32_bit: false,
    clone: 220,
    clone3: 435,
    socket: 198,
    socketpair: 199,
    deny: DENY_AARCH64,
};

#[cfg(target_arch = "x86_64")]
const ARCH: Option<Arch> = Some(ARCH_X86_64);
#[cfg(target_arch = "aarch64")]
const ARCH: Option<Arch> = Some(ARCH_AARCH64);
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const ARCH: Option<Arch> = None;

/// Whether the host OS and architecture support installing the seccomp filter.
pub fn is_supported() -> bool {
    cfg!(target_os = "linux") && ARCH.is_some()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Jump {
    Next,
    Allow,
    Deny,
    NoSys,
    CheckClone,
    CheckSocket,
}

enum Ins {
    Ld(u32),
    J(u16, u32, Jump, Jump),
    #[allow(dead_code)]
    Ja(Jump),
    Ret(u32),
    Label(Jump),
}

/// The compiled filter as `struct sock_filter[]` (8 bytes per instruction),
/// or `None` on architectures without a policy.
pub fn no_new_processes_filter() -> Option<Vec<u8>> {
    Some(filter_for_arch(ARCH?))
}

fn filter_for_arch(a: Arch) -> Vec<u8> {
    let mut p = vec![
        Ins::Ld(OFF_ARCH),
        Ins::J(BPF_JEQ_K, a.audit, Jump::Next, Jump::Deny),
        Ins::Ld(OFF_NR),
    ];
    if a.x32_bit {
        p.push(Ins::J(BPF_JGE_K, 0x4000_0000, Jump::Deny, Jump::Next));
    }
    for &nr in a.deny {
        p.push(Ins::J(BPF_JEQ_K, nr, Jump::Deny, Jump::Next));
    }
    p.push(Ins::J(BPF_JEQ_K, a.clone3, Jump::NoSys, Jump::Next));
    p.push(Ins::J(BPF_JEQ_K, a.clone, Jump::CheckClone, Jump::Next));
    p.push(Ins::J(BPF_JEQ_K, a.socket, Jump::CheckSocket, Jump::Next));
    p.push(Ins::J(
        BPF_JEQ_K,
        a.socketpair,
        Jump::CheckSocket,
        Jump::Allow,
    ));

    // clone(flags, ...): allow threads (CLONE_THREAD), forbid new processes.
    p.push(Ins::Label(Jump::CheckClone));
    p.push(Ins::Ld(OFF_ARG0_LO));
    p.push(Ins::J(BPF_JSET_K, CLONE_THREAD, Jump::Allow, Jump::Deny));

    // socket(domain, ...) / socketpair(domain, ...): allow AF_UNIX (1) only;
    // block AF_VSOCK, AF_NETLINK, AF_INET*, AF_PACKET, AF_IB, AF_ALG, etc.
    p.push(Ins::Label(Jump::CheckSocket));
    p.push(Ins::Ld(OFF_ARG0_HI));
    p.push(Ins::J(BPF_JEQ_K, 0, Jump::Next, Jump::Deny));
    p.push(Ins::Ld(OFF_ARG0_LO));
    p.push(Ins::J(BPF_JEQ_K, AF_UNIX, Jump::Allow, Jump::Deny));

    p.push(Ins::Label(Jump::Allow));
    p.push(Ins::Ret(SECCOMP_RET_ALLOW));
    p.push(Ins::Label(Jump::Deny));
    p.push(Ins::Ret(SECCOMP_RET_ERRNO | EPERM));
    p.push(Ins::Label(Jump::NoSys));
    p.push(Ins::Ret(SECCOMP_RET_ERRNO | ENOSYS));
    assemble(&p)
}

/// Assemble `Ins` into classic-BPF `struct sock_filter[]`, automatically
/// lowering any conditional jump whose forward offset exceeds `u8::MAX` (255)
/// via a `BPF_JA` trampoline (zero overhead when all offsets fit in `u8`).
fn assemble(p: &[Ins]) -> Vec<u8> {
    enum Raw {
        Ld(u32),
        Ret(u32),
        Ja(Jump),
        Label(Jump),
        /// Conditional jump whose true/false targets are either labels or explicit relative skip.
        Cond(u16, u32, JumpOrSkip, JumpOrSkip),
    }
    #[derive(Clone, Copy)]
    enum JumpOrSkip {
        Label(Jump),
        Skip(u8),
    }

    let mut cur: Vec<Raw> = p
        .iter()
        .map(|ins| match ins {
            Ins::Ld(o) => Raw::Ld(*o),
            Ins::Ret(v) => Raw::Ret(*v),
            Ins::Ja(j) => Raw::Ja(*j),
            Ins::Label(l) => Raw::Label(*l),
            Ins::J(c, k, t, f) => Raw::Cond(*c, *k, JumpOrSkip::Label(*t), JumpOrSkip::Label(*f)),
        })
        .collect();

    loop {
        let mut idx = 0usize;
        let mut labels = std::collections::HashMap::new();
        for r in &cur {
            if let Raw::Label(l) = r {
                labels.insert(*l as u8, idx);
            } else {
                idx += 1;
            }
        }
        let mut expanded = Vec::with_capacity(cur.len());
        let mut changed = false;
        let mut pc = 0usize;
        for r in &cur {
            match r {
                Raw::Label(l) => expanded.push(Raw::Label(*l)),
                Raw::Ld(o) => {
                    expanded.push(Raw::Ld(*o));
                    pc += 1;
                }
                Raw::Ret(v) => {
                    expanded.push(Raw::Ret(*v));
                    pc += 1;
                }
                Raw::Ja(j) => {
                    expanded.push(Raw::Ja(*j));
                    pc += 1;
                }
                Raw::Cond(c, k, t, f) => {
                    let far = |j: JumpOrSkip| -> bool {
                        match j {
                            JumpOrSkip::Skip(_) | JumpOrSkip::Label(Jump::Next) => false,
                            JumpOrSkip::Label(l) => {
                                let target = labels[&(l as u8)];
                                assert!(target > pc, "BPF jumps must go forward");
                                target - pc - 1 > usize::from(u8::MAX)
                            }
                        }
                    };
                    let ft = far(*t);
                    let ff = far(*f);
                    if !ft && !ff {
                        expanded.push(Raw::Cond(*c, *k, *t, *f));
                    } else if ft && !ff {
                        // True branch is far:
                        //   if cond -> jt=0 (Ja(t)), else -> jf=1 (skip Ja(t)) if f==Next
                        match f {
                            JumpOrSkip::Label(Jump::Next) => {
                                expanded.push(Raw::Cond(
                                    *c,
                                    *k,
                                    JumpOrSkip::Skip(0),
                                    JumpOrSkip::Skip(1),
                                ));
                                let JumpOrSkip::Label(tl) = *t else {
                                    unreachable!()
                                };
                                expanded.push(Raw::Ja(tl));
                            }
                            _ => {
                                expanded.push(Raw::Cond(*c, *k, JumpOrSkip::Skip(0), *f));
                                let JumpOrSkip::Label(tl) = *t else {
                                    unreachable!()
                                };
                                expanded.push(Raw::Ja(tl));
                            }
                        }
                        changed = true;
                    } else if !ft && ff {
                        // False branch is far:
                        //   if cond -> jt=1 (skip Ja(f)) if t==Next, else -> jf=0 (Ja(f))
                        match t {
                            JumpOrSkip::Label(Jump::Next) => {
                                expanded.push(Raw::Cond(
                                    *c,
                                    *k,
                                    JumpOrSkip::Skip(1),
                                    JumpOrSkip::Skip(0),
                                ));
                                let JumpOrSkip::Label(fl) = *f else {
                                    unreachable!()
                                };
                                expanded.push(Raw::Ja(fl));
                            }
                            _ => {
                                expanded.push(Raw::Cond(*c, *k, *t, JumpOrSkip::Skip(0)));
                                let JumpOrSkip::Label(fl) = *f else {
                                    unreachable!()
                                };
                                expanded.push(Raw::Ja(fl));
                            }
                        }
                        changed = true;
                    } else {
                        // Both branches far:
                        //   if cond -> jt=0 (Ja(t)), else -> jf=1 (Ja(f))
                        let (JumpOrSkip::Label(tl), JumpOrSkip::Label(fl)) = (*t, *f) else {
                            unreachable!()
                        };
                        expanded.push(Raw::Cond(*c, *k, JumpOrSkip::Skip(0), JumpOrSkip::Skip(1)));
                        expanded.push(Raw::Ja(tl));
                        expanded.push(Raw::Ja(fl));
                        changed = true;
                    }
                    pc += 1;
                }
            }
        }
        cur = expanded;
        if !changed {
            break;
        }
    }

    let mut idx = 0usize;
    let mut labels = std::collections::HashMap::new();
    for r in &cur {
        if let Raw::Label(l) = r {
            labels.insert(*l as u8, idx);
        } else {
            idx += 1;
        }
    }
    let mut out = Vec::new();
    let mut pc = 0usize;
    for r in &cur {
        let (code, jt, jf, k) = match r {
            Raw::Label(_) => continue,
            Raw::Ld(o) => (BPF_LD_W_ABS, 0, 0, *o),
            Raw::Ret(v) => (BPF_RET_K, 0, 0, *v),
            Raw::Ja(j) => {
                let d = match j {
                    Jump::Next => 0,
                    l => {
                        let t = labels[&(*l as u8)];
                        assert!(t > pc, "BPF jumps must go forward");
                        u32::try_from(t - pc - 1).expect("BPF JA jump too far")
                    }
                };
                (BPF_JMP_JA, 0, 0, d)
            }
            Raw::Cond(c, k, t, f) => {
                let rel = |j: JumpOrSkip| -> u8 {
                    match j {
                        JumpOrSkip::Skip(s) => s,
                        JumpOrSkip::Label(Jump::Next) => 0,
                        JumpOrSkip::Label(l) => {
                            let target = labels[&(l as u8)];
                            assert!(target > pc, "BPF jumps must go forward");
                            u8::try_from(target - pc - 1).expect("BPF jump too far")
                        }
                    }
                };
                (*c, rel(*t), rel(*f), *k)
            }
        };
        emit_sock_filter(&mut out, code, jt, jf, k);
        pc += 1;
    }
    out
}

fn emit_sock_filter(out: &mut Vec<u8>, code: u16, jt: u8, jf: u8, k: u32) {
    out.extend_from_slice(&code.to_ne_bytes());
    out.push(jt);
    out.push(jf);
    out.extend_from_slice(&k.to_ne_bytes());
}

/// Install the filter on the calling thread (for `pre_exec` in the
/// unsandboxed development path). Async-signal-safe: no allocation.
///
/// # Safety
/// Call only in a freshly forked child before `exec`; `prog` must outlive the call.
#[cfg(target_os = "linux")]
pub unsafe fn install(prog: &[u8]) -> std::io::Result<()> {
    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const u8,
    }
    let fprog = SockFprog {
        len: (prog.len() / 8) as u16,
        filter: prog.as_ptr(),
    };
    if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
        return Err(std::io::Error::last_os_error());
    }
    const SECCOMP_SET_MODE_FILTER: libc::c_long = 1;
    if libc::syscall(
        libc::SYS_seccomp,
        SECCOMP_SET_MODE_FILTER,
        0 as libc::c_long,
        &fprog as *const SockFprog,
    ) != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// The filter in a `MFD_CLOEXEC` memfd, positioned at offset 0, for
/// `bwrap --seccomp FD`. `worker.rs` clears `FD_CLOEXEC` strictly on this fd
/// in `pre_exec` after closing/marking all other inherited FDs `>= 3`.
#[cfg(target_os = "linux")]
pub fn filter_memfd(prog: &[u8]) -> std::io::Result<std::os::fd::OwnedFd> {
    use std::io::{Seek, Write};
    use std::os::fd::{FromRawFd, OwnedFd};
    let fd = unsafe { libc::memfd_create(c"tpow-seccomp".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let mut f = std::fs::File::from(owned);
    f.write_all(prog)?;
    f.seek(std::io::SeekFrom::Start(0))?;
    Ok(f.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal classic-BPF evaluator matching the kernel's `seccomp_data` layout.
    fn eval_bpf(prog: &[u8], arch: u32, nr: u32, arg0: u64) -> u32 {
        assert!(prog.len().is_multiple_of(8));
        let insns: Vec<(u16, u8, u8, u32)> = prog
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                (
                    u16::from_ne_bytes([c[0], c[1]]),
                    c[2],
                    c[3],
                    u32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
                )
            })
            .collect();
        let mut pc = 0usize;
        let mut acc = 0u32;
        loop {
            let (code, jt, jf, k) = insns[pc];
            match code {
                BPF_LD_W_ABS => {
                    acc = match k {
                        OFF_NR => nr,
                        OFF_ARCH => arch,
                        OFF_ARG0_LO => arg0 as u32,
                        OFF_ARG0_HI => (arg0 >> 32) as u32,
                        other => panic!("unexpected load offset {other}"),
                    };
                    pc += 1;
                }
                BPF_JMP_JA => pc += 1 + k as usize,
                BPF_JEQ_K => pc += 1 + if acc == k { jt as usize } else { jf as usize },
                BPF_JGE_K => pc += 1 + if acc >= k { jt as usize } else { jf as usize },
                BPF_JSET_K => {
                    pc += 1 + if (acc & k) != 0 {
                        jt as usize
                    } else {
                        jf as usize
                    }
                }
                BPF_RET_K => return k,
                other => panic!("unexpected opcode {other:#x}"),
            }
        }
    }

    #[test]
    fn bpf_policy_x86_64() {
        let prog = filter_for_arch(ARCH_X86_64);
        let deny = SECCOMP_RET_ERRNO | EPERM;
        let nosys = SECCOMP_RET_ERRNO | ENOSYS;
        // Foreign architectures (i386, aarch64) denied.
        assert_eq!(eval_bpf(&prog, 0x4000_0003, 1, 0), deny);
        assert_eq!(eval_bpf(&prog, ARCH_AARCH64.audit, 63, 0), deny);
        // x32 ABI bit denied.
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 0x4000_0000 | 1, 0), deny);
        // fork, vfork denied; clone3 -> ENOSYS.
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 57, 0), deny);
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 58, 0), deny);
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 435, 0), nosys);
        // Every high-risk kernel-attack / namespace / io_uring / tracing syscall denied.
        for &nr in DENY_X86_64 {
            assert_eq!(
                eval_bpf(&prog, ARCH_X86_64.audit, nr, 0),
                deny,
                "x86_64 syscall {nr} was not denied"
            );
        }
        // Spot-check key x86_64 syscalls by number: unshare, setns, io_uring_setup,
        // userfaultfd, bpf, perf_event_open, ptrace, mount, keyctl, execveat, inotify_init1.
        for nr in [
            272, 308, 425, 426, 427, 323, 321, 298, 101, 165, 250, 322, 294,
        ] {
            assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, nr, 0), deny);
        }
        // clone without CLONE_THREAD denied; with CLONE_THREAD allowed.
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 56, 0), deny);
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 56, 17), deny); // SIGCHLD
        assert_eq!(
            eval_bpf(
                &prog,
                ARCH_X86_64.audit,
                56,
                u64::from(CLONE_THREAD | 0x0000_0100)
            ),
            SECCOMP_RET_ALLOW
        );
        // socket(41) and socketpair(53): AF_UNIX (1) only; block AF_VSOCK (40),
        // AF_NETLINK (16), AF_INET (2), AF_INET6 (10), AF_PACKET (17), AF_IB (27),
        // AF_ALG (38), and spoofed high-word AF_UNIX.
        for nr in [41u32, 53u32] {
            assert_eq!(
                eval_bpf(&prog, ARCH_X86_64.audit, nr, u64::from(AF_UNIX)),
                SECCOMP_RET_ALLOW
            );
            for dom in [0u64, 2, 10, 16, 17, 27, 38, 40, (1u64 << 32) | 1] {
                assert_eq!(
                    eval_bpf(&prog, ARCH_X86_64.audit, nr, dom),
                    deny,
                    "x86_64 syscall {nr} domain {dom:#x} was not denied"
                );
            }
        }
        // Normal syscalls (read=0, ioctl=16, execve=59, prctl=157, arch_prctl=158,
        // futex=202, tgkill=234) remain allowed.
        for nr in [0, 16, 59, 157, 158, 202, 234] {
            assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, nr, 0), SECCOMP_RET_ALLOW);
        }
    }

    #[test]
    fn bpf_policy_aarch64() {
        let prog = filter_for_arch(ARCH_AARCH64);
        let deny = SECCOMP_RET_ERRNO | EPERM;
        let nosys = SECCOMP_RET_ERRNO | ENOSYS;
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 0, 0), deny);
        assert_eq!(eval_bpf(&prog, ARCH_AARCH64.audit, 435, 0), nosys);
        for &nr in DENY_AARCH64 {
            assert_eq!(
                eval_bpf(&prog, ARCH_AARCH64.audit, nr, 0),
                deny,
                "aarch64 syscall {nr} was not denied"
            );
        }
        // Spot-check key aarch64 syscalls: unshare, setns, io_uring_setup, userfaultfd,
        // bpf, perf_event_open, ptrace, mount, keyctl, execveat, inotify_init1.
        for nr in [97, 268, 425, 426, 427, 282, 280, 241, 117, 40, 219, 281, 26] {
            assert_eq!(eval_bpf(&prog, ARCH_AARCH64.audit, nr, 0), deny);
        }
        assert_eq!(eval_bpf(&prog, ARCH_AARCH64.audit, 220, 0), deny);
        assert_eq!(
            eval_bpf(&prog, ARCH_AARCH64.audit, 220, u64::from(CLONE_THREAD)),
            SECCOMP_RET_ALLOW
        );
        for nr in [198u32, 199u32] {
            assert_eq!(
                eval_bpf(&prog, ARCH_AARCH64.audit, nr, u64::from(AF_UNIX)),
                SECCOMP_RET_ALLOW
            );
            for dom in [0u64, 2, 10, 16, 17, 27, 38, 40, (1u64 << 32) | 1] {
                assert_eq!(
                    eval_bpf(&prog, ARCH_AARCH64.audit, nr, dom),
                    deny,
                    "aarch64 syscall {nr} domain {dom:#x} was not denied"
                );
            }
        }
        // Normal aarch64 syscalls (ioctl=29, read=63, prctl=167, execve=221).
        for nr in [29, 63, 167, 221] {
            assert_eq!(
                eval_bpf(&prog, ARCH_AARCH64.audit, nr, 0),
                SECCOMP_RET_ALLOW
            );
        }
    }

    #[test]
    fn bpf_trampoline_handles_programs_over_255_instructions() {
        // Synthesize a filter with 300 denied syscalls to exercise BPF_JA lowering.
        let mut p = vec![
            Ins::Ld(OFF_ARCH),
            Ins::J(BPF_JEQ_K, ARCH_X86_64.audit, Jump::Next, Jump::Deny),
            Ins::Ld(OFF_NR),
        ];
        for nr in 1000u32..1300u32 {
            p.push(Ins::J(BPF_JEQ_K, nr, Jump::Deny, Jump::Next));
        }
        p.push(Ins::Label(Jump::Allow));
        p.push(Ins::Ret(SECCOMP_RET_ALLOW));
        p.push(Ins::Label(Jump::Deny));
        p.push(Ins::Ret(SECCOMP_RET_ERRNO | EPERM));

        let prog = assemble(&p);
        let deny = SECCOMP_RET_ERRNO | EPERM;
        assert!(prog.len() / 8 > 255);
        assert_eq!(eval_bpf(&prog, 0x4000_0003, 0, 0), deny);
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 1000, 0), deny);
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 1299, 0), deny);
        assert_eq!(eval_bpf(&prog, ARCH_X86_64.audit, 0, 0), SECCOMP_RET_ALLOW);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn filter_blocks_processes_and_kernel_attack_surface_but_not_threads() {
        use std::os::unix::process::CommandExt;
        use std::process::Command;

        if ARCH.is_none() {
            return;
        }
        let run_filtered = |script: &str| -> std::process::Output {
            let prog = no_new_processes_filter().expect("supported arch");
            let mut c = Command::new("/bin/sh");
            c.args(["-c", script]);
            unsafe {
                c.pre_exec(move || install(&prog));
            }
            c.output().unwrap()
        };
        // A single exec is fine (no new process).
        let o = run_filtered("exec /bin/echo single-exec-ok");
        assert!(
            String::from_utf8_lossy(&o.stdout).contains("single-exec-ok"),
            "{o:?}"
        );
        // The shell must fork to run a command and then continue: blocked.
        let o = run_filtered("/bin/echo child; echo parent-continued");
        let out = String::from_utf8_lossy(&o.stdout);
        assert!(!out.contains("child"), "fork was not blocked: {o:?}");

        // Threads and AF_UNIX work under the filter; unshare, io_uring, and
        // non-AF_UNIX sockets return EPERM.
        let prog = no_new_processes_filter().unwrap();
        let h = std::thread::spawn(move || {
            unsafe { install(&prog).unwrap() };
            let unshare_rc = unsafe { libc::unshare(libc::CLONE_NEWUSER) };
            assert_eq!(unshare_rc, -1);
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EPERM)
            );
            let uring_rc = unsafe {
                libc::syscall(libc::SYS_io_uring_setup, 1usize, std::ptr::null_mut::<u8>())
            };
            assert_eq!(uring_rc, -1);
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EPERM)
            );
            for dom in [libc::AF_INET, libc::AF_NETLINK, 40 /* AF_VSOCK */] {
                let s = unsafe { libc::socket(dom, libc::SOCK_STREAM, 0) };
                assert_eq!(s, -1);
                assert_eq!(
                    std::io::Error::last_os_error().raw_os_error(),
                    Some(libc::EPERM)
                );
            }
            let unix_fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0) };
            assert!(unix_fd >= 0);
            unsafe { libc::close(unix_fd) };
            std::thread::spawn(|| 41 + 1).join().unwrap()
        });
        assert_eq!(h.join().unwrap(), 42);
    }
}
