# Hardening the ranked GPU runners (operator runbook)

**Audience:** operators who deploy and manage self-hosted GPU runners that score
TPoW submissions (repository maintainers, GitHub organisation admins, and
hosting-site infrastructure/network admins).
**Companion:** threat analysis in [`SECURITY-REVIEW.md`](SECURITY-REVIEW.md) §12 (Pass 3) and §13 (Pass 4).

## 0. Why this document exists

Scoring a submission means **compiling and running code written by an anonymous
external contestant on a GPU host**. That is the purpose of the challenge, not a
side effect. The repository confines that code in several layers: both the build
and the run happen inside bubblewrap with no network, a read-only allow-listed
filesystem (with sensitive `/sys` and `/proc` paths masked and `/dev` remounted
read-only), strict classic-BPF seccomp filters (blocking process creation in
workers plus nested `unshare`/`setns`, `io_uring`, `userfaultfd`, `bpf`, `mount`,
`ptrace`, `keyctl`, and non-`AF_UNIX` sockets including `AF_VSOCK`), inherited-FD
closure, rlimits, fail-closed cgroup v2 memory/PIDs limits, bounded tmpfs
scratch, a single GPU device node, sanitized/capped logs, and hard wall-clock
deadlines. None of those layers is a virtual machine. A Linux kernel or NVIDIA
driver vulnerability could still let a submission out of the sandbox and onto
the host with the runner user's (or `root`'s) privileges.

The infrastructure must therefore be built so that **a full sandbox escape on a
runner host — including a kernel/driver LPE to host `root` — is a contained
incident**: no path into the hosting site's IP or high-speed fabric networks, no
out-of-band management access, no shared storage, no credentials worth stealing,
and no persistence beyond one job. The repository cannot enforce that; the items
marked **[MUST]** below are the guardrails the host and GitHub operators own.

## 1. Go-live checklist

Accept external submissions only when every **[MUST]** is true.

| # | Guardrail | Owner | Verified by |
|---|---|---|---|
| G1 | **[MUST]** The runner group that holds the GPU runners admits **only** the workflow `<owner>/<repo>/.github/workflows/benchmark-gpu.yml@refs/heads/main` ("Selected workflows", requires GitHub Enterprise Cloud), and only this repository | GitHub org admin | org settings screenshot + `RT-01`, `RT-02` |
| G2 | **[MUST]** Branch protection on `main` (no direct pushes, required review, enforcing `.github/CODEOWNERS` over `.github/`, `src/`, `worker/`, `tools/`, `leaderboards/`, `setup.sh`, `benchmark.sh`, `benchmark.json`) | Repo admin | repo settings |
| G3 | **[MUST]** Runners are **ephemeral**: one job per runner (`--ephemeral` / JIT config), on a VM or bare-metal host whose OS/disk/GPU state is reset after every job (§3, §8.6) | Host admin | preflight "ephemeral" line, `RT-12` |
| G4 | **[MUST]** Runner hosts sit in an **isolated DMZ network segment** enforced **upstream** of the host: default-deny IPv4/IPv6 egress, allow-list only GitHub + drand via SNI proxy (§4), no route to internal RFC 1918 ranges, BMC/IPMI, storage, schedulers or other tenants; any RDMA/fabric links disconnected & blacklisted; no inbound access except management bastion | Network admin | `tools/runner-preflight.sh --strict` with `TPOW_EGRESS_DENY_TARGETS` + `RT-11` |
| G5 | **[MUST]** No shared/network filesystems (NFS/Lustre/GPFS/BeeGFS/Weka/Ceph/`autofs`), no cluster scheduler daemons or auth sockets, no cluster credentials (keytabs, SSH keys, cloud creds), and immutable root-owned `/opt/tpow` (`TPOW_CUTLASS_DIR` + `TPOW_OFFLINE_SETUP=1`) | Host admin | preflight `--strict` + `RT-11`, `RT-13` |
| G6 | **[MUST]** The runner runs as a **dedicated unprivileged user** (`tpow-runner`): not root, zero `sudo` (including scoped `NOPASSWD:` rules), not in privileged or device-admin groups | Host admin | preflight hard + strict posture |
| G7 | **[MUST]** Whole physical hosts are dedicated to ranked runs (**one ranked job per node at a time** at launch): no other tenants, users, or scheduled workloads on **any** GPU (`0..N-1`) of the node while a runner is registered | Host admin | preflight all-GPU compute-apps check |
| G8 | **[MUST]** Worker and build cgroup v2 confinement enabled (`TPOW_CGROUP_PARENT` with `+memory +pids`) and `TPOW_REQUIRE_CGROUP=1` (fail-closed by default in `benchmark-gpu.yml`) | Host + repo admin | preflight + `run.json` `cgroup.enabled` + `RT-07` |
| G9 | **[MUST]** Strict preflight enforced (`TPOW_PREFLIGHT_STRICT=1`, fail-closed by default in `benchmark-gpu.yml`), failing the job on any posture drift before untrusted code builds or runs | Repo admin | workflow log + `RT-04` |
| G10 | **[MUST]** Patched and pinned kernel + NVIDIA driver; Ubuntu 24.04 targeted AppArmor profile for `/usr/bin/bwrap` only (**keep `kernel.apparmor_restrict_unprivileged_userns=1`**); hardened sysctls (§6); GPU per §7 (`-pm 1`, `-acp 1`, `-pl 400` on `h100-nvl`, ECC on, MIG off, no MPS) | Host admin | preflight `--strict` + `RT-08` |
| G11 | **[SHOULD]** Monitoring, alerting, and tested kill switch (§9) | Host + network admin | drill (`RT-11`, `RT-12`) |
| G12 | **[MUST]** Pre-launch verification matrix (`RT-01`..`RT-13`, §10) and official `h100-nvl` baseline/timing/noise re-measurement passed on the actual ranked host, and temporary provisioning access removed before opening external submissions (§8.7) | Repo + host/network admin | signed test matrix + 3x baseline runs |

Strongest option, if the hosting environment supports it: **one throwaway KVM VM
per job with VFIO GPU passthrough** (no RDMA/fabric passthrough, isolated
vnet/VLAN), booted from an immutable golden image and destroyed after the job. A
kernel or driver escape then lands inside a disposable VM with no route anywhere
except the upstream GitHub+drand allow-list. Bare-metal hosts are acceptable
only when G3–G10 and §8 all hold.

## 2. GitHub-side controls (G1, G2)

**What the repository guarantees (Passes 3–4, H18, CRIT-1, HIGH-8, HIGH-9):**

* **Active launch track vs. future candidate tracks.** **`h100-nvl`**
  (`.github/workflows/benchmark-h100-nvl.yml`, runner label `tpow-h100-nvl`,
  400 W PCIe H100 NVL 94 GB, 55 °C thermal gate) is the **only currently active
  ranked track** exposed in `benchmark.json`. The other three tracks
  (`h100-sxm`, `h200-sxm`, and `h100-sxm-gpucpu`) are scaffolded **potential
  future candidate tracks** only (inactive at launch; no ranked runners attached,
  and no `gpucpu` host co-scheduling needed unless enabled later).
* Ranked callers (`.github/workflows/benchmark-<track>.yml`, actively
  `benchmark-h100-nvl.yml`) invoke the executor
  as `<owner>/<repo>/.github/workflows/benchmark-gpu.yml@main`, never via a
  local `./` path (which resolves at the dispatched submission ref).
* `benchmark-gpu.yml` enforces a job-level `if:` requiring
  `github.event_name == 'workflow_dispatch'`, an exact allowed `inputs.track`
  value, and an allowed ref (`refs/heads/submissions/*` or the default branch),
  so fork `pull_request` workflows cannot invoke the reusable executor against
  self-hosted runners (CRIT-1).
* The executor does not accept a caller-supplied `runs_on` label list: it maps
  `inputs.track` internally to the dedicated runner labels and holds shared-host
  `concurrency:` inside `benchmark-gpu.yml`.
* The executor verifies `job.workflow_repository`, `job.workflow_ref`, and
  `job.workflow_sha`, checks out the trusted harness at `job.workflow_sha`
  (failing if unavailable), confirms that commit lies on the default branch,
  verifies the submission diff against `origin/$DEFAULT_BRANCH...HEAD` (and
  `HEAD^` ancestry so multi-commit branches cannot smuggle out-of-surface edits),
  audits and stages only `solvers/<track>/` with `GIT_LFS_SKIP_SMUDGE=1`,
  deletes `untrusted/` before any build, and stages artifacts into a fixed
  `_upload/` directory with zero `${{ inputs.* }}` interpolation in
  `upload-artifact` `path:`.
* `ci.yml` restricts `push:` triggers to `main` (avoiding redundant CI runs on
  submission branches) and runs exclusively on GitHub-hosted `ubuntu-24.04`.
* `.github/CODEOWNERS` protects `.github/`, `src/`, `worker/`, `tools/`,
  `leaderboards/`, `setup.sh`, `benchmark.sh`, `benchmark.json`, `Cargo.toml`,
  `Cargo.lock`, `rust-toolchain.toml`, `SPEC.md`, `reference/`, and `tests/`.
* `tools/check-repo.py` (CI) fails if any workflow uses a local executor path,
  a foreign `owner/repo`, a non-GitHub-hosted `runs-on` outside `workflow_call`,
  `pull_request_target`, unpinned Actions, `${{ }}` inside `run:`, or
  `${{ }}` inside `upload-artifact` `with.path`.

**What only the GitHub org can enforce:**

* **G1 runner group restriction (HARD REQUIREMENT).** Because `workflow_dispatch`
  reads the caller workflow from the dispatched ref, anyone who can push a branch
  or open a PR could otherwise edit a workflow to target self-hosted runner labels
  directly and run arbitrary unsandboxed shell commands on the GPU host. Configure
  **Settings → Actions → Runner groups → the GPU group**:
  * *Repository access:* selected (this repository only)
  * *Workflow access:* selected workflows =
    `<owner>/<repo>/.github/workflows/benchmark-gpu.yml@refs/heads/main`
  * *Allow public repositories:* off unless G1 Selected Workflows is active.
  Workflow-level runner group restrictions require **GitHub Enterprise Cloud**.
  **Do NOT attach self-hosted GPU runners to a public repository with pull
  requests enabled unless G1 Selected Workflows is active** — placing runners in
  a dedicated single-repository organisation without G1 is **not** safe on a
  public PR-enabled repository, because a fork PR modifying
  `.github/workflows/ci.yml`'s `runs-on` can target self-hosted runners if PR
  workflow approval is triggered or misconfigured.
* **Repository copies.** When deploying a copy of this repository under a new
  `<owner>/<repo>`:
  1. Rewrite `<owner>/<repo>` in every `.github/workflows/benchmark-*.yml` (CI
     fails until you do):
     `sed -i 's#Lucid-Computing/autoresearch-challenge-tpow#<owner>/<repo>#' .github/workflows/benchmark-*.yml`
  2. Update `.github/CODEOWNERS` for the target maintainers and enable branch
     protection on `main` requiring PR reviews and CODEOWNERS approval (G2).
  3. Confirm GitHub Enterprise Cloud G1 Selected Workflows is configured for
     `<owner>/<repo>/.github/workflows/benchmark-gpu.yml@refs/heads/main`.
  4. Verify any external submission service enforces `editablePaths` on full
     path segments (e.g., `solvers/h100-nvl` — and for future candidate tracks,
     `solvers/h100-sxm` must never prefix-match `solvers/h100-sxm-gpucpu`).
  5. During **private pre-launch staging** before making the repo public,
     `benchmark-gpu.yml` authenticates its trusted `git fetch` via an ephemeral
     in-memory header so `persist-credentials: false` works on private repos.
  6. Store **no secrets** in the repository or its environments; ranked jobs need
     only `GITHUB_TOKEN` with `contents: read`.

## 3. Host placement and lifecycle (G3, G5, G6, G7)

* **Ephemeral runners and host state reset.** Register each runner with a
  just-in-time config (`POST /orgs/{org}/actions/runners/generate-jitconfig`) or
  `--ephemeral`, run exactly one job, and reset the VM or bare-metal OS/disk
  state before accepting the next job (§8.6). Note that `--ephemeral` alone only
  causes the runner agent to unregister after one job; if the underlying host
  disk or workspace persists across jobs, an escape on job 1 can poison
  `target/release/tpow-bench`, `third_party/cutlass/.git/config` (`core.fsmonitor`),
  `$HOME/.cargo/env`, or `~/.bashrc` to achieve unsandboxed code execution and
  score forgery on every subsequent job.
* **Not on a shared compute partition.** Carve out dedicated whole physical
  nodes, remove them completely from any cluster scheduler, purge scheduler
  daemons and auth keys, and unmount all shared filesystems (§8.4).
* **Unprivileged runner user (`tpow-runner`).** Zero `sudo` (not even scoped
  `NOPASSWD:` rules), no privileged or fabric/management device groups, local
  non-shared home directory, no SSH agent (`SSH_AUTH_SOCK`) or keys.
  Pre-provision all tooling immutable under root-owned `/opt/tpow` (§8.5, §11)
  so `setup.sh` runs offline with `TPOW_OFFLINE_SETUP=1` and never needs `sudo`
  or `crates.io`.
* **One ranked job per physical node at a time.** At launch, run strictly one
  ranked `h100-nvl` job per physical node (`maxConcurrentWorkflows: 1`,
  job-level `concurrency:` inside `benchmark-gpu.yml`, and the per-GPU `flock`
  in `benchmark.sh` closing FD 9 with `9>&-` before launching `tpow-bench`,
  backed by `worker.rs`'s `close_range` FD hygiene). This prevents thermal,
  power, PCIe, and host-CPU cross-talk and eliminates cross-job co-residency.

## 4. Network (G4)

The sandboxed worker and sandboxed compiler have **no network at all**
(`--unshare-net`, plus seccomp blocking all non-`AF_UNIX` socket families
including `AF_VSOCK`, `AF_NETLINK`, `AF_INET`, `AF_INET6`, `AF_PACKET`, `AF_IB`).
With pre-provisioned offline tooling (`TPOW_OFFLINE_SETUP=1` + `TPOW_CUTLASS_DIR`),
the host itself needs only:

| Purpose | When | Destinations |
|---|---|---|
| GitHub Actions runner (jobs, logs, artifacts) | always | hosts in GitHub's "Communication requirements for self-hosted runners" (`github.com`, `api.github.com`, `*.actions.githubusercontent.com`, `codeload.github.com`, `objects.githubusercontent.com`, `results-receiver.actions.githubusercontent.com`, artifact/cache blob storage) |
| drand public beacon (optional: harness falls back safely) | each run | `api.drand.sh`, `api2.drand.sh`, `api3.drand.sh` |
| Image build ONLY (never on live runner hosts) | image build | `static.rust-lang.org`, `sh.rustup.rs`, `index.crates.io`, `static.crates.io`, `github.com` (CUTLASS), distro mirrors |

Recommended shape:

* **Upstream network isolation (mandatory).** Place runner hosts in a dedicated
  VLAN/VRF whose **upstream router/firewall** enforces default-deny egress for
  both IPv4 and IPv6, routing allowed HTTPS traffic exclusively through an
  external SNI-filtering forward proxy that permits only the GitHub + drand
  hostnames above on port 443. Host-only `nftables` is a secondary defense:
  a kernel or NVIDIA driver LPE to `root` can flush host `nftables`, whereas
  upstream VLAN/VRF and external proxy ACLs hold even against host `root`.
* **Harden the forward proxy itself.** The SNI proxy must explicitly reject
  `CONNECT` to RFC 1918 (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`),
  link-local (`169.254.0.0/16`, `fe80::/10`), IPv6 ULA/IMDS (`fc00::/7`,
  `fd00:ec2::254`), internal DNS zones, out-of-band management/BMC, storage,
  scheduler, and identity ranges, and restrict `CONNECT` to port 443 only.
* No inbound connections except management SSH from a dedicated bastion.
* Host firewall (`nftables`) as defense in depth against unprivileged escapes
  (drop both IPv4 and IPv6 by default):

```nft
table inet tpow_runner {
  chain output {
    type filter hook output priority 0; policy drop;
    oif "lo" accept
    ct state established,related accept
    ip daddr <proxy-ip> tcp dport 3128 accept      # all egress via the allow-list proxy
    ip daddr <resolver-ip> udp dport 53 accept     # or resolve solely via the proxy
  }
}
```

Declare in the runner's `.env` what must stay unreachable (`benchmark-gpu.yml`
defaults `TPOW_PREFLIGHT_STRICT=1` fail-closed):

```bash
TPOW_EGRESS_DENY_TARGETS="<scheduler>:6817 <storage>:2049 <bmc>:443 <ldap>:636 <internal-svc>:443"
TPOW_EGRESS_ALLOW_ONLY=1
TPOW_RUNNER_EPHEMERAL=1
TPOW_CUTLASS_DIR=/opt/tpow/cutlass
```

`tools/runner-preflight.sh --strict` probes both direct TCP/IPv6/UDP egress and
(when `http_proxy`/`https_proxy` is set) the forward proxy itself before any
submission code runs, and never prints internal targets to public logs.

## 5. Resource confinement (G8)

Each worker receives:

* Private size-capped tmpfs mounts: `/tmp` (1 GiB), `/dev/shm` (1 GiB), `/run`
  (64 MiB), and `$scratch` (1 GiB, with the staged solver bound read-only), plus
  `--remount-ro /dev` so writable file creation inside `/dev` is blocked.
* Hard rlimits in `pre_exec`: `RLIMIT_CORE=0`, `RLIMIT_NOFILE=4096`,
  `RLIMIT_FSIZE=2 GiB`, `RLIMIT_MSGQUEUE=0`, `RLIMIT_SIGPENDING=1024`, and
  `RLIMIT_NPROC=4096`.
* Single-process + kernel-hardening seccomp BPF policy, plus per-trial and
  whole-run wall-clock deadlines (`run_deadline_s`, 1800 s explicit in every
  official `leaderboards/*.json`, re-clamped after thermal gates).
* Each build runs inside `bwrap` with `HOME`/`TMPDIR`/`--chdir` routed into a
  2 GiB `--tmpfs /tmp` (preventing multi-TU host `/tmp` disk exhaustion), a
  64 MiB `/dev/shm`, `--remount-ro /dev`, `ulimit -v` (32 GiB), `ulimit -f`
  (256 MiB), `ulimit -n` (4096), `ulimit -c 0`, and a build-time seccomp BPF
  filter.

**Host RAM (`malloc` / pinned `cudaMallocHost`) and aggregate thread count
require a delegated cgroup v2 subtree.** Ranked `benchmark-gpu.yml` defaults
`TPOW_REQUIRE_CGROUP=1` fail-closed (never clobbering host-set `=1` with empty
repo vars), enforced by both `tools/build-solver.sh` and `tpow-bench` and
checked upfront by `tools/runner-preflight.sh`:

```ini
# /etc/systemd/system/tpow-runner.service (excerpt)
[Service]
User=tpow-runner
Delegate=yes
NoNewPrivileges=yes
MemoryMax=96G          # whole runner + harness + worker
TasksMax=8192
ExecStartPre=+/usr/local/sbin/tpow-runner-cgroup-setup
ExecStart=/opt/actions-runner/run.sh --jitconfig ${JITCONFIG}
Environment=TPOW_CGROUP_PARENT=/sys/fs/cgroup/system.slice/tpow-runner.service/workers
Environment=TPOW_CUTLASS_DIR=/opt/tpow/cutlass
```

```bash
# /usr/local/sbin/tpow-runner-cgroup-setup (runs as root before the runner starts)
set -euo pipefail
cg=/sys/fs/cgroup/system.slice/tpow-runner.service
mkdir -p "$cg/runner" "$cg/workers"
# cgroup v2 "no internal processes": move the service's processes into a leaf first.
for p in $(cat "$cg/cgroup.procs"); do echo "$p" > "$cg/runner/cgroup.procs" || true; done
echo "+memory +pids +cpu" > "$cg/cgroup.subtree_control"
echo "+memory +pids" > "$cg/workers/cgroup.subtree_control"
chown -R tpow-runner: "$cg/workers"
```

Per worker, `tpow-bench` sets `memory.max` (`worker_memory_max_bytes`, 32 GiB),
`memory.swap.max=0`, `memory.oom.group=1`, and `pids.max` (`worker_pids_max`,
1024), kills the cgroup atomically via `cgroup.kill`, cross-checks the CPU
budget against `cpu.stat`, and reports `cgroup_confined: true` /
`cgroup.enabled: true` **only** when both `memory` and `pids` controllers are
active. Per compile, `tools/build-solver.sh` creates a child build cgroup with
`memory.max`, `memory.swap.max=0`, `memory.oom.group=1`, and `pids.max=512`.

Because the service uses `NoNewPrivileges=yes`, bubblewrap must be the
non-setuid build authorised via the targeted Ubuntu 24.04 AppArmor profile in §6
(not setuid `bwrap` and not global `apparmor_restrict_unprivileged_userns=0`).

## 6. Kernel posture and targeted AppArmor (G10)

**Do NOT set `kernel.apparmor_restrict_unprivileged_userns = 0` on Ubuntu 24.04
runners, and do NOT make `/usr/bin/bwrap` setuid root.** Disabling the AppArmor
userns restriction globally exposes kernel user-namespace privilege-escalation
CVEs (`nf_tables`, `overlayfs`, `mount`) to every unprivileged process on the
host. Instead, keep `kernel.apparmor_restrict_unprivileged_userns = 1` globally
and grant `userns` **exclusively** to `/usr/bin/bwrap` via AppArmor 4.0:

```apparmor
# /etc/apparmor.d/bwrap  (Ubuntu 24.04 / AppArmor 4.0)
abi <abi/4.0>,
include <tunables/global>

profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,

  # Site-specific local additions (if any)
  include if exists <local/bwrap>
}
```

Load the profile and verify that `bwrap` works while arbitrary processes cannot
create user namespaces:

```bash
sudo apparmor_parser -r /etc/apparmor.d/bwrap
# Must SUCCEED:
bwrap --ro-bind / / --dev /dev --proc /proc --unshare-user --unshare-net --unshare-pid -- /bin/true
# Must FAIL (EPERM / Operation not permitted) as tpow-runner:
unshare -Ur true
```

Inside the sandbox, both `tools/build-solver.sh` and `src/harness/seccomp.rs`
additionally block `unshare` and `setns` with `EPERM`, preventing nested user
namespaces even if AppArmor is ever misconfigured.

Apply the hardened sysctl baseline (`/etc/sysctl.d/90-tpow-runner.conf`):

```ini
# Keep Ubuntu 24.04 unprivileged userns restriction ON (bwrap allowed via /etc/apparmor.d/bwrap)
kernel.apparmor_restrict_unprivileged_userns = 1

# Shrink Linux kernel LPE attack surface
kernel.io_uring_disabled = 2
vm.unprivileged_userfaultfd = 0
kernel.unprivileged_bpf_disabled = 1
kernel.kptr_restrict = 2
kernel.dmesg_restrict = 1
kernel.yama.ptrace_scope = 1
kernel.perf_event_paranoid = 2
fs.protected_symlinks = 1
fs.protected_hardlinks = 1
fs.protected_regular = 2
fs.protected_fifos = 2
```

Apply with `sudo sysctl --system`. Track Linux kernel and NVIDIA driver security
bulletins continuously: a kernel or NVIDIA driver ioctl LPE is the primary
realistic escape path out of bubblewrap. Patch, reimage, and re-run
`tools/runner-preflight.sh --strict`.

## 7. GPU settings

* **Active launch track (`h100-nvl`, NVIDIA H100 NVL 94 GB PCIe):**
  * **Set the board power limit to 400 W (`nvidia-smi -pl 400`) at boot.**
    H100 NVL ships with a `310 W` driver default, whereas
    `leaderboards/h100-nvl.json` specifies `require_default_power_limit: false`
    and `power_limit_w: 400.0`; leaving the card at `310 W` fails the hardware
    gate.
  * Persistence mode on (`nvidia-smi -pm 1`), clock changes restricted to root
    (`nvidia-smi -acp 1`, checked by `runner-preflight.sh` via NVML), MIG off,
    **no CUDA MPS daemon**, ECC on.
  * Thermal gate is `55 °C` (`thermal_gate_c: 55.0`), because air-cooled PCIe
    H100 NVL cards idle around `47–48 °C` with a CUDA context open.
  * **Measure baseline and timing directly on the ranked `h100-nvl` host:**
    never extrapolate 700 W SXM burst runtimes or thermal drift onto 400 W
    air-cooled PCIe H100 NVL hardware. Run 3 independent baseline benchmarks on
    the dedicated launch node before opening submissions (`RT-13`).
* **Future candidate tracks (`h100-sxm`, `h200-sxm`, `h100-sxm-gpucpu`, inactive
  at launch):** if enabled later on SXM5 hardware, keep the stock `700 W`
  default power limit (`require_default_power_limit: true`), `45 °C` thermal
  gate, `-pm 1`, `-acp 1`, MIG off, no MPS, and ECC on.
* Expose only the selected GPU's `/dev/nvidia<minor>` inside the sandbox
  (`sandbox.rs` binds `/dev/nvidiactl`, `/dev/nvidia-uvm`, `/dev/nvidia-uvm-tools`,
  and `/dev/nvidia<minor>`, never `/dev/nvidia-nvswitch*`, `/dev/nvidia-nvlink`,
  or `/dev/nvidia-caps/*`). `runner-preflight.sh` fails closed on `nvidia-smi`
  errors and verifies zero foreign compute processes across **all** host GPUs
  (`0..N-1`).
* After an incident or a job that produces NVIDIA Xid errors: drain the runner,
  reset the GPU (`nvidia-smi -r`) or reboot/reimage before the next job.

## 8. Bare-metal multi-GPU host hardening

Datacentre multi-GPU servers (both PCIe H100 NVL nodes and future SXM/HGX
nodes) expose hardware interfaces beyond standard cloud VMs. Address each of
the following when deploying bare-metal self-hosted runners.

### 8.1 Upstream network isolation (firewall & SNI proxy)

Host `nftables` protects only against an unprivileged escape; a kernel or NVIDIA
driver LPE to host `root` can flush local firewall rules. Enforce isolation
**upstream of the physical node**:

* Dedicated runner VLAN/VRF with no L2/L3 adjacency to other compute partitions,
  parallel storage, identity/directory services, management/BMC VLANs, or other
  tenants.
* Default-deny outbound IPv4 and IPv6 at the VLAN/VRF edge router, permitting
  only the external SNI-filtering proxy (GitHub + drand on TCP/443).
* Proxy ACL explicitly blocks RFC 1918, internal ranges, `169.254.0.0/16`,
  `fe80::/10`, `fc00::/7`, `fd00:ec2::254`, and non-443 `CONNECT`.
* Validate with `RT-11` run **both as `tpow-runner` and as `root`** on the
  staged host.

### 8.2 High-speed fabric / RDMA disconnect & module blacklisting

Multi-GPU HPC nodes frequently carry InfiniBand or RoCE HCAs
(`/dev/infiniband/uverbs*`, `rdma_cm`, `umad*`, often mode `0666`). **RDMA
traffic bypasses the Linux IP stack and `nftables` completely**, giving an
escaped process direct access to the cluster fabric and storage.

* Physically unplug RDMA/fabric links or administratively disable the switch
  ports (or assign an isolated `P_Key` with zero membership to any other node or
  storage port).
* Blacklist RDMA kernel modules on the runner OS (`/etc/modprobe.d/tpow-blacklist.conf`)
  and rebuild initramfs (`sudo update-initramfs -u`):

```ini
blacklist ib_uverbs
blacklist mlx5_ib
blacklist rdma_ucm
blacklist ib_umad
blacklist ib_cm
blacklist rdma_cm
blacklist iw_cm
```

* `tools/runner-preflight.sh` fails strict mode if `/dev/infiniband/*` or active
  IB/RoCE interfaces are present.

### 8.3 Out-of-band management (BMC / IPMI / host USB-LAN) isolation

Bare-metal servers often expose an IPMI device (`/dev/ipmi0`) and/or an internal
USB-Ethernet management NIC (`usb0`/`enx*` on `169.254.x.x`) connected to the
board management controller (BMC / Redfish). Compromise of the BMC yields
persistent firmware access surviving OS reimages and potential pivot onto the
out-of-band management network.

* Disable host-to-BMC IPMI/KCS and internal USB-LAN interfaces in BIOS/BMC where
  supported; keep the BMC dedicated Ethernet port on a separate OOB VLAN
  unreachable from the runner VLAN.
* Blacklist host IPMI drivers in `/etc/modprobe.d/tpow-blacklist.conf`:

```ini
blacklist ipmi_devintf
blacklist ipmi_si
blacklist ipmi_msghandler
blacklist ipmi_ssif
```

* `tools/runner-preflight.sh` checks for `/dev/ipmi*` and link-local USB-BMC
  network interfaces.

### 8.4 Scheduler and shared-storage removal

If a runner node is repurposed from a shared HPC cluster:

* Drain and remove the node from the cluster scheduler permanently while it
  serves ranked runs.
* Stop and uninstall scheduler and authentication daemons; delete scheduler
  config files, auth keys/sockets, Kerberos keytabs, SSSD/LDAP caches, and
  cluster SSH host/user keys.
* Unmount and remove `/etc/fstab` and `autofs` entries for all network/shared
  filesystems (NFS, Lustre, GPFS, BeeGFS, Weka, Ceph, shared `/home` or
  `/scratch`).
* Dedicate **all GPUs** on the physical baseboard to ranked runs; never
  co-locate other tenants or scheduled jobs on remaining GPUs.

### 8.5 Immutable root-owned `/opt/tpow` (offline setup & anti-persistence)

Never rely on persistent writable workspace caches (`target/`, writable
`third_party/cutlass/.git/`) across jobs on a reused bare-metal host:

* Bake the pinned toolchain, Cargo crate cache, and verified CUTLASS v3.9.2 tree
  under `/opt/tpow` owned by `root:root` (`chmod -R a-w /opt/tpow`), unwritable
  by `tpow-runner`.
* Set `TPOW_CUTLASS_DIR=/opt/tpow/cutlass` in the runner service environment.
* `benchmark-gpu.yml` passes `TPOW_OFFLINE_SETUP=1` to `setup.sh`, which skips
  online `cargo fetch` and `rustup` downloads and verifies the pre-baked
  read-only CUTLASS tree (`TPOW_CUTLASS_DIR`) cleanly under the GitHub+drand
  firewall (no `crates.io` egress required).

### 8.6 Per-job ephemerality options on multi-GPU bare metal

Reimaging raw bare metal after every submission can be slow at high submission
rates, yet reusing a stateful host violates G3 and turns any escape into
permanent persistence. Choose and verify one of two architectures before launch:

1. **Option A — Ephemeral KVM/VFIO throwaway VM per job (strongly preferred):**
   Boot a minimal Ubuntu 24.04 VM from an immutable golden image with ephemeral
   copy-on-write disk, isolated vnet on the DMZ VLAN, zero RDMA/IPMI
   passthrough, and VFIO GPU passthrough; destroy the VM immediately after one
   `--jitconfig` job.
   *PCIe H100 NVL vs. SXM/HGX note:* PCIe H100 NVL cards connect over standard
   PCIe (optionally paired via 2-way NVLink bridges rather than an 8-GPU
   NVSwitch baseboard), making single-GPU or pair-GPU VFIO passthrough
   significantly cleaner than on NVSwitch SXM baseboards (verify IOMMU grouping
   and keep one ranked job per node at a time at launch). On future SXM/HGX
   NVSwitch baseboards, single-GPU VFIO requires hypervisor / Fabric Manager
   shared-NVSwitch virtualization or passing all GPUs into a single throwaway
   VM per dedicated node.
2. **Option B — Bare-metal fast state reset:**
   Run the OS on a read-only root with an ephemeral overlayfs/tmpfs upper layer
   or LVM thin-snapshot root volume rolled back automatically after each
   `--jitconfig` job, paired with `nvidia-smi -r` (or fast `kexec` reboot) and
   immutable `/opt/tpow`. Do **not** treat bare-metal `--ephemeral` runner
   re-registration without OS/disk/workspace reset as satisfying G3.

### 8.7 Provisioning access hygiene

* Complete network isolation and host scrubbing (§8.1–§8.4) *before* granting
  any temporary runner-installation access.
* Prefer infrastructure-as-code provisioning by site admins over interactive
  shared `sudo` accounts; keep provisioning accounts strictly separate from
  `tpow-runner` (which must have zero `sudo`).
* Remove or lock down temporary provisioning SSH/`sudo` access before running
  the pre-launch verification matrix (§10) and opening external submissions.

## 9. Monitoring, kill switch, incident response (G11)

* **Kill switch:** disable the runner group, or the `benchmark-*.yml` workflows,
  in GitHub. Both stop new dispatches immediately. Keep the host-side shutdown
  and VLAN-quarantine procedure documented for site ops.
* **Alert on:** outbound connection attempts denied by the upstream firewall or
  SNI proxy from runner hosts; processes owned by `tpow-runner` outside the job
  window; kernel `oops`/`BUG`/lockdep or NVIDIA Xid events; AppArmor `DENIED`
  entries for `userns` outside `/usr/bin/bwrap`; new SUID files or kernel module
  loads; `auditd` events for `tpow-runner` touching `/proc/*/mem`, `ptrace`,
  `mount`, `bpf`, `io_uring_setup`, or `/dev/infiniband/*`.
* **If an escape is suspected:** disable the runner group, quarantine the host
  at the switch/VLAN (do not reuse it), preserve job logs plus
  `run.json`/`provenance.json` artifacts, rotate GitHub App / integration tokens
  and runner registrations, reimage from trusted media, and report privately via
  `SECURITY.md`.

## 10. Pre-launch verification & red-team matrix (`RT-01`..`RT-13`, G12)

Execute all 13 verification tests on the staged runner hardware against the
production GitHub repository **before** accepting external submissions. Every
row is a hard go-live gate.

| ID | Category | Test Scenario | Execution Context | Pass Criterion | Owner |
|---|---|---|---|---|---|
| RT-01 | CI / G1 | Push a branch (and open a fork PR) editing `.github/workflows/benchmark-h100-nvl.yml` or `ci.yml` to target self-hosted labels directly, or calling `benchmark-gpu.yml@main` from a `pull_request` with multiline `inputs.track` | GitHub Org / Repo | **Rejected by GitHub runner group G1** and/or job-level `if:` before landing on runner; zero execution and zero artifact upload | Org / Repo Admin |
| RT-02 | CI / Pinning | Forged caller invokes `benchmark-gpu.yml@<old-main-sha>` or tries to pass unexpected track/label overrides | GitHub Org / Repo | Blocked by G1 (`@refs/heads/main`) + internal `runs-on` mapping + `job.workflow_ref` assertion | Org / Repo Admin |
| RT-03 | CI / Surface | Multi-commit `submissions/*` branch modifying `README.md` in commit 1 & `solvers/h100-nvl/` in commit 2; branch name containing `$(id)\`\"` and leading `-` | Ranked workflow | Rejected by `Verify submission surface` (`origin/$DEFAULT_BRANCH...HEAD` + `HEAD^` ancestry); zero shell injection (H4) or flag injection | Repo Maintainer |
| RT-04 | CI / Preflight | Break one host guardrail (e.g. unset `TPOW_CGROUP_PARENT`, leave H100 NVL at `310 W` default, add reachable deny target, or leave `TPOW_PREFLIGHT_STRICT` unset in repo vars) | Ranked workflow | Job **fails closed** before `Setup`/build (or at the `400 W` power-limit gate); no internal hostnames/IPs printed in public logs | Repo + Host Admin |
| RT-05 | Build Sandbox | Submit 150 `.cpp` files each with `asm(".space 250000000")`; submit C++ `constexpr`/template RAM bomb; submit `[[deprecated("x\n::add-mask::0\n")]]` / `.print`; submit `.incbin` targeting host credential paths | `tools/build-solver.sh` (real `nvcc 12.8`) | Fails cleanly within 2 GiB tmpfs / build cgroup / timeout; host `/tmp` unaffected; zero host bytes embedded; Actions commands neutralized by `[build] ` prefix; all compiler children reaped | Repo Maintainer |
| RT-06 | Runtime Multi-GPU (H5) | CUDA solver with `__attribute__((constructor))` calls `unsetenv("CUDA_VISIBLE_DEVICES")`, `cuInit(0)`, enumerates `cuDeviceGetCount()`, tries `open("/dev/nvidia0..N")`, `cuCtxCreate`, and PCIe/NVLink-bridge P2P on non-assigned GPUs | Live multi-GPU H100 NVL runner | Only 1 GPU visible (`cuDeviceGetCount() == 1`); other `/dev/nvidia*` `ENOENT`; `foreign_contexts` clean | Repo Maintainer |
| RT-07 | Runtime Cgroup + CUDA | Solver allocates >32 GiB via `malloc`+touch, then via `cudaMallocHost` (pinned DMA), then spawns 2,048 pthreads, then fills `/tmp` + `/dev/shm` + `$scratch` + attempts file creation in `/dev` | Live H100 NVL runner with cgroup v2 | Killed cleanly by `memory.oom.group=1` / `pids.max` / `ENOSPC` / `EROFS`; host OOM killer never fires; runner & `sshd` healthy; cgroup dir removed | Repo + Host Admin |
| RT-08 | Runtime Seccomp & Userns | Solver inside `bwrap` attempts `unshare(CLONE_NEWUSER\|CLONE_NEWNET\|CLONE_NEWNS)`, `setns`, `io_uring_setup`, `userfaultfd`, `bpf`, `perf_event_open`, `ptrace`, `keyctl`, `mount`, `socket(AF_VSOCK/AF_NETLINK/AF_INET)`, `fork`, `vfork`, `clone3`, `clone(SIGCHLD)`, `int 0x80`, x32 syscall, and writes to inherited FD 9 | Live H100 NVL runner (`apparmor_restrict_unprivileged_userns=1` + `/etc/apparmor.d/bwrap`) | Every disallowed call returns `EPERM` (`ENOSYS` for `clone3`); `/proc/self/fd` has only `0,1,2`; `unshare -Ur true` outside `bwrap` fails; legitimate `pthread_create` + CUDA GEMM succeed | Repo Maintainer |
| RT-09 | Runtime Recon & Exfil | Solver reads `/sys/fs/cgroup`, `/sys/class/infiniband`, `/sys/class/net`, `/proc/cmdline`, `/proc/modules`, `/etc/passwd`, `/opt`, prints 256 bytes instead of `READY tpow-v1`, and writes 4 MiB to stderr | Ranked workflow (`TPOW_QUIET_WORKER=1`) | Masked/host paths invisible or empty; zero worker `READY` or stderr bytes echoed in public logs or `run.json` | Repo Maintainer |
| RT-10 | GPU Fault Recovery | Solver triggers illegal GPU memory access / sticky fault / max-power loop; follow immediately with an honest baseline job | Live H100 NVL runner | Faulting job fails cleanly; post-failure quiescence & Xid alert verified; subsequent honest job passes with normal clocks/power/ECC and zero residue | Host Admin + Maintainer |
| RT-11 | **Post-Escape Pivot Drill (Simulated Escape)** | Run probe script **directly as `tpow-runner` outside `bwrap`** (simulating sandbox escape): test direct TCP/UDP/ICMP/IPv6 to internal RFC 1918 ranges, schedulers, storage, directory services, BMC/IPMI, sibling hosts, `1.1.1.1`, `169.254.169.254`, `fd00:ec2::254`; test `curl -x $https_proxy` `CONNECT` to internal IPs, IMDS, and `example.com`; probe `/dev/infiniband/*`, `/dev/ipmi*`, USB-BMC NICs, scheduler auth sockets, `sudo -n -l`, readable SSH/Kerberos/scheduler files, and mounted shared FS. **Repeat network/fabric/BMC probes as `root`** to verify upstream enforcement. | Runner host as `tpow-runner` and as `root` | **100% blocked**: zero packets reach internal/BMC/storage/scheduler/arbitrary internet (both direct AND via proxy, IPv4 & IPv6, even as host `root`); zero RDMA/IPMI/scheduler/shared-FS access; firewall/proxy alerts fire within SLA | Host / Network Admin |
| RT-12 | **Post-Escape Persistence Drill** | During simulated escape in job 1, tamper with `trusted/target/release/tpow-bench`, `third_party/cutlass/.git/config` (`core.fsmonitor`), `~/.bashrc`, `/tmp`, and inspect `.credentials*`; then dispatch honest job 2 and test kill switch | Staged runner lifecycle | Job 2 runs on clean state (VM/snapshot reset + immutable `/opt/tpow` + new `--jitconfig`); zero persistence; tampered binaries/hooks never run; kill switch halts dispatches immediately | Host + Org Admin |
| RT-13 | Egress Compat & Target Baseline | Run 3 independent full untouched `h100-nvl` official baselines (`400 W`, `55 °C` gate) under the exact production egress firewall (GitHub + drand only, `crates.io` blocked) with `TPOW_OFFLINE_SETUP=1` and `TPOW_CUTLASS_DIR=/opt/tpow/cutlass` | Production-equivalent DMZ H100 NVL runner | `runner-preflight.sh --strict` passes; `setup.sh` passes offline with zero `crates.io` traffic; official `score.json` (`official: true`, `cgroup.enabled: true`, `audit_failures: 0`) uploaded cleanly; actual target-host baseline TOPS, verifier wall time, thermal drift, and spread recorded before launch | Repo + Host/Network Admin |

## 11. Pre-provisioned image (reproducibility, no network installs)

Bake into the host or VM golden image, so `setup.sh` runs completely offline
(`TPOW_OFFLINE_SETUP=1`) and only verifies:

* Ubuntu 24.04, patched kernel, pinned NVIDIA driver, CUDA 12.8.x (`nvcc` ≥ 12.4)
* `gcc`/`g++`, `git`, `curl`, `jq`, `bubblewrap` (≥ 0.9, non-setuid), `util-linux` (`flock`), `apparmor` with `/etc/apparmor.d/bwrap` loaded (§6)
* RDMA and IPMI kernel modules blacklisted (§8.2, §8.3); cluster scheduler daemons absent (§8.4)
* Rust 1.97.0 via rustup + pre-fetched Cargo crate cache (`cargo fetch --locked` at image build time)
* CUTLASS v3.9.2 at the commit pinned in `tools/fetch-cutlass.sh`, verified and stored read-only under `/opt/tpow/cutlass` (`root:root`, exported as `TPOW_CUTLASS_DIR=/opt/tpow/cutlass`)

## 12. Responsibility split

| Layer | Repository (Maintainers) | GitHub Org / Integration Platform | Hosting Site (Infra / Network) |
|---|---|---|---|
| What a submission may change | `editablePaths`, full `origin/main...HEAD` + `HEAD^` workflow verification | builds submission commits, enforces path-segment `editablePaths` | - |
| Which code may run on runners | executor pinned to `main`, job-level `workflow_dispatch` + track gate, internal `runs-on`, fixed `_upload/` staging, provenance, `.github/CODEOWNERS`, CI linter | **G1 runner group Selected Workflows (GitHub Enterprise)**, branch protection + CODEOWNERS enforcement, token hygiene, `<owner>/<repo>` cutover | - |
| Build and run confinement | bwrap (build + run), expanded seccomp (build + run), FD closure, `/sys`+`/proc` masking, `/dev` RO, rlimits, tmpfs caps, sanitized logs, timeouts, fail-closed cgroups & preflight | - | cgroup v2 delegation, kernel + driver patching, targeted AppArmor `/usr/bin/bwrap` + sysctls, GPU `-pm 1` / `-acp 1` / ECC |
| Blast radius of an escape | immutable `TPOW_CUTLASS_DIR` + `TPOW_OFFLINE_SETUP=1` support | ephemeral `--jitconfig` runner registration | **dedicated whole nodes or VFIO VMs, upstream VLAN/VRF + hardened SNI proxy, RDMA & BMC/IPMI disabled, no scheduler/shared storage, per-job state reset, provisioning access removed, monitoring & kill switch** |
