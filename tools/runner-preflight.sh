#!/usr/bin/env bash
# Host posture checks for a ranked TPoW GPU runner (docs/RUNNER-HARDENING.md).
#
#   tools/runner-preflight.sh [--strict] [--gpu-index N]
#
# Two classes of checks:
#   HARD    always enforced: the run is unsafe or meaningless without them.
#   POSTURE infrastructure isolation that protects the hosting network if a
#           submission ever escaped the sandbox. Reported as WARN by default
#           and enforced with --strict / TPOW_PREFLIGHT_STRICT=1.
#
# Operator inputs (environment, typically the runner's .env file):
#   TPOW_EGRESS_DENY_TARGETS  space-separated host:port (or [ipv6]:port) pairs
#                             that MUST be unreachable from the runner (internal
#                             services, schedulers, storage, BMC/IPMI, LDAP, ...).
#                             Never printed: workflow logs are public.
#   TPOW_EGRESS_ALLOW_ONLY=1  the host must not reach arbitrary internet hosts
#                             directly, over IPv6/UDP, or through an HTTP proxy.
#   TPOW_RUNNER_EPHEMERAL=1   operator assertion that the runner is ephemeral
#                             (JIT / --ephemeral, fresh host or VM per job).
#   TPOW_CGROUP_PARENT        delegated cgroup v2 dir with memory + pids controllers.
#
# Exit status: 0 when no check FAILs, 1 otherwise. Output contains no internal
# addresses or secrets and is safe for public logs.
set -uo pipefail
export LC_ALL=C

STRICT="${TPOW_PREFLIGHT_STRICT:-0}"
GPU_INDEX="${TPOW_GPU_INDEX:-0}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --strict) STRICT=1; shift ;;
    --gpu-index)
      [[ $# -ge 2 ]] || { echo "runner-preflight: --gpu-index requires an argument" >&2; exit 2; }
      GPU_INDEX="$2"; shift 2 ;;
    --gpu-index=*) GPU_INDEX="${1#--gpu-index=}"; shift ;;
    *) echo "runner-preflight: unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ "$STRICT" == "1" ]] || STRICT=0
[[ "$GPU_INDEX" =~ ^[0-9]+$ ]] || { echo "runner-preflight: invalid GPU index" >&2; exit 2; }

FAILS=0
WARNS=0
pass() { printf '  PASS     %s\n' "$1"; }
info() { printf '  INFO     %s\n' "$1"; }
hard_fail() { printf '  FAIL     %s\n' "$1"; FAILS=$((FAILS + 1)); }
posture() {
  # posture <ok:0|1> <message>
  if [[ "$1" == "0" ]]; then pass "$2"; return; fi
  if [[ "$STRICT" == "1" ]]; then
    printf '  FAIL     %s (strict)\n' "$2"; FAILS=$((FAILS + 1))
  else
    printf '  WARN     %s\n' "$2"; WARNS=$((WARNS + 1))
  fi
}

# Parse host:port or [ipv6]:port into PARSED_HOST and PARSED_PORT.
parse_host_port() {
  local target="$1"
  PARSED_HOST=""
  PARSED_PORT=""
  if [[ "$target" == \[*\]* ]]; then
    local rest="${target#\[}"
    if [[ "$rest" != *"]:"* ]]; then return 1; fi
    PARSED_HOST="${rest%%\]:*}"
    PARSED_PORT="${rest##*\]:}"
  else
    if [[ "$target" != *:* ]]; then return 1; fi
    PARSED_HOST="${target%:*}"
    PARSED_PORT="${target##*:}"
    # Reject unbracketed multi-colon IPv6 strings.
    [[ "$PARSED_HOST" == *:* ]] && return 1
  fi
  [[ -n "$PARSED_HOST" && "$PARSED_PORT" =~ ^[0-9]+$ ]] || return 1
  (( PARSED_PORT >= 1 && PARSED_PORT <= 65535 )) || return 1
}

has_proxy_env() {
  [[ -n "${http_proxy:-}${HTTP_PROXY:-}${https_proxy:-}${HTTPS_PROXY:-}${all_proxy:-}${ALL_PROXY:-}" ]]
}

# Direct TCP probe supporting IPv4, hostnames, and IPv6 literals -> 0 if connected.
tcp_open() {
  local host="$1" port="$2"
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$host" "$port" <<'PY' >/dev/null 2>&1
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
try:
    s = socket.create_connection((host, port), timeout=3.0)
    s.close()
    sys.exit(0)
except Exception:
    sys.exit(1)
PY
  else
    timeout 3 bash -c 'exec 3<>"/dev/tcp/$1/$2"' _ "$host" "$port" >/dev/null 2>&1
  fi
}

# Proxy-aware probe via curl (catches HTTP CONNECT / forward-proxy bypasses of direct nftables).
# Returns 0 if the configured proxy opens a CONNECT tunnel (2xx) or returns a 2xx HTTP response.
proxy_open() {
  local host="$1" port="$2"
  has_proxy_env || return 1
  command -v curl >/dev/null 2>&1 || return 1
  local url_host="$host"
  if [[ "$host" == *:* ]]; then
    url_host="[$host]"
  fi
  local conn_code http_code
  conn_code="$(curl -sS --connect-timeout 3 --max-time 4 --proxytunnel \
    -w '%{http_connect}' -o /dev/null "https://${url_host}:${port}/" 2>/dev/null || true)"
  if [[ "$conn_code" =~ ^2[0-9][0-9]$ ]]; then
    return 0
  fi
  if [[ "$port" == "80" ]]; then
    http_code="$(curl -sS --connect-timeout 3 --max-time 4 \
      -w '%{http_code}' -o /dev/null "http://${url_host}:${port}/" 2>/dev/null || true)"
    if [[ "$http_code" =~ ^2[0-9][0-9]$ ]]; then
      return 0
    fi
  fi
  return 1
}

# Check whether direct external UDP (DNS query to 1.1.1.1:53) receives a reply.
udp_dns_open() {
  command -v python3 >/dev/null 2>&1 || return 1
  python3 - <<'PY' >/dev/null 2>&1
import socket, sys
# Minimal DNS query header + root NS query (17 bytes)
pkt = b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\x01"
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(2.0)
try:
    s.sendto(pkt, ("1.1.1.1", 53))
    data, _ = s.recvfrom(512)
    sys.exit(0 if data else 1)
except Exception:
    sys.exit(1)
finally:
    s.close()
PY
}

echo "== TPoW runner preflight (strict=$STRICT) =="

echo "-- hard checks"
if [[ "$(id -u)" -eq 0 ]]; then
  hard_fail "runner runs as root (use a dedicated unprivileged runner user)"
else
  pass "runner user is unprivileged (uid $(id -u))"
fi

BWRAP_OK=0
if ! command -v bwrap >/dev/null 2>&1; then
  hard_fail "bubblewrap (bwrap) is not installed"
elif bwrap --ro-bind / / --dev /dev --proc /proc --unshare-user --unshare-net --unshare-pid \
      --die-with-parent -- /bin/true >/dev/null 2>&1; then
  BWRAP_OK=1
  pass "bubblewrap with user, net and pid namespaces works"
else
  hard_fail "bubblewrap cannot create user/net/pid namespaces (Ubuntu 24.04: install targeted AppArmor profile for /usr/bin/bwrap keeping kernel.apparmor_restrict_unprivileged_userns=1; see docs/RUNNER-HARDENING.md)"
fi

if pgrep -x nvidia-cuda-mps-control >/dev/null 2>&1 || pgrep -x nvidia-cuda-mps-server >/dev/null 2>&1; then
  hard_fail "CUDA MPS daemon is running (shared GPU contexts across users)"
else
  pass "no CUDA MPS daemon"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  # Fail closed on nvidia-smi query errors and check ALL GPUs 0..N-1 for dedicated host isolation.
  mig_rc=0
  mig_out="$(nvidia-smi --query-gpu=index,mig.mode.current --format=csv,noheader 2>/dev/null)" || mig_rc=$?
  if [[ $mig_rc -ne 0 || -z "$mig_out" ]]; then
    hard_fail "nvidia-smi MIG query failed (rc=$mig_rc)"
  elif printf '%s\n' "$mig_out" | grep -qiE '(^|[[:space:],])Enabled([[:space:]]|$)'; then
    hard_fail "MIG is enabled on one or more host GPUs"
  else
    pass "MIG not enabled on any host GPU"
  fi

  apps_rc=0
  apps_out="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" || apps_rc=$?
  if [[ $apps_rc -ne 0 ]]; then
    hard_fail "nvidia-smi compute-apps query failed across host GPUs (rc=$apps_rc)"
  else
    others="$(printf '%s\n' "$apps_out" | grep -Ec '^[[:space:]]*[0-9]+[[:space:]]*$' || true)"
    if [[ "${others:-0}" -gt 0 ]]; then
      hard_fail "host GPUs already have $others compute process(es) (host not dedicated)"
    else
      pass "all host GPUs have no other compute processes"
    fi
  fi
else
  info "nvidia-smi not found (CPU-only host: GPU checks skipped)"
fi

echo "-- posture checks (protect the host network if the sandbox were ever escaped)"

# Privilege on the host (check both unrestricted sudo and scoped NOPASSWD sudoers rules).
has_nopasswd_sudo=0
if command -v sudo >/dev/null 2>&1; then
  if sudo -n true >/dev/null 2>&1 || sudo -n -l >/dev/null 2>&1; then
    has_nopasswd_sudo=1
  fi
fi
if [[ $has_nopasswd_sudo -eq 1 ]]; then
  posture 1 "runner user has passwordless sudo (full or scoped NOPASSWD rule)"
else
  posture 0 "runner user has no passwordless sudo"
fi

risky_groups=""
for g in $(id -nG 2>/dev/null); do
  case "$g" in
    root|sudo|wheel|admin|docker|lxd|libvirt|disk|adm|kvm|shadow|kmem|mem|rdma|infiniband|slurm|munge|ipmi|podman|incus|systemd-journal)
      risky_groups="$risky_groups $g" ;;
  esac
done
if [[ -n "$risky_groups" ]]; then
  posture 1 "runner user is in privileged groups:$risky_groups"
else
  posture 0 "runner user is in no privileged groups"
fi

# Secrets visible to the job environment (including SSH agent / Kerberos cache).
secret_names="$(env | cut -d= -f1 | grep -E '(TOKEN|SECRET|PASSWORD|PASSWD|PRIVATE_KEY|API_KEY|ACCESS_KEY|CREDENTIAL|^SSH_AUTH_SOCK$|^SSH_AGENT_PID$|^KRB5CCNAME$)' \
  | grep -vE '^(ACTIONS_|GITHUB_|RUNNER_)' || true)"
if [[ -n "$secret_names" ]]; then
  posture 1 "job environment carries secret/agent variables: $(echo "$secret_names" | tr '\n' ' ')"
else
  posture 0 "no secret/agent variables in the job environment"
fi

# Readable cluster/SSH credentials on disk (never print contents or secret filenames).
cred_hits=""
for p in /etc/munge/munge.key /etc/krb5.keytab /etc/slurm/slurm.conf; do
  if [[ -r "$p" ]]; then
    cred_hits="$cred_hits $(basename "$p")"
  fi
done
if [[ -n "${HOME:-}" && -d "${HOME}/.ssh" ]]; then
  ssh_priv=0
  for k in "${HOME}/.ssh"/id_* "${HOME}/.ssh"/*.pem "${HOME}/.ssh"/*.key; do
    [[ -f "$k" && -r "$k" && "$k" != *.pub ]] && ssh_priv=1
  done
  [[ $ssh_priv -eq 1 ]] && cred_hits="$cred_hits ssh-private-key"
fi
if [[ -n "$cred_hits" ]]; then
  posture 1 "readable cluster/SSH credentials present on host:$cred_hits"
else
  posture 0 "no readable cluster or SSH private credentials on host"
fi

# Bare-metal HPC pivot surfaces (CRIT-3): InfiniBand/RDMA, BMC/IPMI, USB-BMC NICs, Slurm/Munge.
ib_found=0
if compgen -G "/dev/infiniband/*" >/dev/null 2>&1 || compgen -G "/sys/class/infiniband/*" >/dev/null 2>&1; then
  ib_found=1
fi
if [[ $ib_found -eq 1 ]]; then
  posture 1 "InfiniBand/RDMA devices exposed (/dev/infiniband or /sys/class/infiniband) - disconnect IB and blacklist ib_uverbs/mlx5_ib/rdma_ucm"
else
  posture 0 "no InfiniBand/RDMA devices exposed"
fi

ipmi_found=0
if compgen -G "/dev/ipmi*" >/dev/null 2>&1; then
  ipmi_found=1
fi
if [[ $ipmi_found -eq 1 ]]; then
  posture 1 "IPMI/BMC device node (/dev/ipmi*) present - blacklist ipmi_devintf/ipmi_si"
else
  posture 0 "no IPMI/BMC device nodes exposed"
fi

usb_bmc_if=""
if [[ -d /sys/class/net ]]; then
  for net_dir in /sys/class/net/*; do
    [[ -d "$net_dir" ]] || continue
    iface="${net_dir##*/}"
    [[ "$iface" == "lo" ]] && continue
    is_usb=0
    if [[ "$iface" == usb* ]]; then
      is_usb=1
    elif [[ -L "$net_dir/device" ]]; then
      dev_real="$(readlink -f "$net_dir/device" 2>/dev/null || true)"
      [[ "$dev_real" == */usb* ]] && is_usb=1
    fi
    if [[ $is_usb -eq 1 ]]; then
      usb_bmc_if="$usb_bmc_if $iface"
    fi
  done
fi
if [[ -n "$usb_bmc_if" ]]; then
  posture 1 "USB network interface(s) present (potential host-to-BMC USB-LAN):$usb_bmc_if"
else
  posture 0 "no USB-BMC network interfaces detected"
fi

slurm_munge_hits=""
pgrep -x slurmd >/dev/null 2>&1 && slurm_munge_hits="$slurm_munge_hits slurmd"
pgrep -x munged >/dev/null 2>&1 && slurm_munge_hits="$slurm_munge_hits munged"
if [[ -S /run/munge/munge.socket.2 || -S /var/run/munge/munge.socket.2 ]]; then
  slurm_munge_hits="$slurm_munge_hits munge.socket.2"
fi
if [[ -n "$slurm_munge_hits" ]]; then
  posture 1 "Slurm/Munge daemons or sockets active:$slurm_munge_hits"
else
  posture 0 "no Slurm/Munge daemons or sockets active"
fi

# Shared or network filesystems: a cluster home/project mount on the runner is
# the most valuable target after an escape.
netfs=""
if [[ -r /proc/mounts ]]; then
  netfs="$(awk '$3 ~ /^(nfs|nfs4|cifs|smb3|smbfs|lustre|gpfs|beegfs|ceph|cephfs|fuse\.glusterfs|glusterfs|9p|fuse\.sshfs|afs|panfs|wekafs|autofs|virtiofs|fuse\.s3fs|fuse\.rclone|fuse\.lustre|fuse\.wekafs|fuse\.vast)$/ {print $3}' /proc/mounts | sort -u | tr '\n' ' ')"
fi
if [[ -n "$netfs" ]]; then
  posture 1 "network/shared filesystems are mounted ($netfs) - unmount them on ranked runners"
else
  posture 0 "no network or shared filesystems mounted"
fi

# Cgroup v2 delegation (G8): verify TPOW_CGROUP_PARENT is writable with memory + pids controllers.
if [[ -n "${TPOW_CGROUP_PARENT:-}" && -d "$TPOW_CGROUP_PARENT" && -w "$TPOW_CGROUP_PARENT/cgroup.procs" ]]; then
  cg_ctrl="$(cat "$TPOW_CGROUP_PARENT/cgroup.subtree_control" 2>/dev/null || true)"
  if [[ " $cg_ctrl " == *" memory "* && " $cg_ctrl " == *" pids "* ]]; then
    posture 0 "cgroup v2 delegation active (memory + pids controllers enabled)"
  else
    posture 1 "TPOW_CGROUP_PARENT is missing memory and/or pids controllers in cgroup.subtree_control"
  fi
else
  posture 1 "TPOW_CGROUP_PARENT not configured as a writable delegated cgroup v2 directory"
fi

# Egress isolation (direct TCP, HTTP proxy CONNECT, IPv4/IPv6 IMDS, external UDP).
imds_open=0
if tcp_open 169.254.169.254 80 || proxy_open 169.254.169.254 80; then
  imds_open=1
fi
if [[ $imds_open -eq 1 ]]; then
  posture 1 "IPv4 cloud/instance metadata endpoint 169.254.169.254 is reachable (direct or via proxy)"
else
  posture 0 "IPv4 instance metadata endpoint unreachable"
fi

if tcp_open fd00:ec2::254 80 || proxy_open fd00:ec2::254 80; then
  posture 1 "IPv6 instance metadata endpoint fd00:ec2::254 is reachable (direct or via proxy)"
else
  posture 0 "IPv6 instance metadata endpoint unreachable"
fi

# GitHub actions/runner's .env parser does not strip outer shell quotes; strip
# matching outer quotes so `TPOW_EGRESS_DENY_TARGETS="a:1 b:2"` works and never
# passes literal quote characters into target #1 or the final target's port.
deny_targets="${TPOW_EGRESS_DENY_TARGETS:-}"
if [[ "$deny_targets" == \"*\" && ${#deny_targets} -ge 2 ]]; then
  deny_targets="${deny_targets#\"}"
  deny_targets="${deny_targets%\"}"
elif [[ "$deny_targets" == \'*\' && ${#deny_targets} -ge 2 ]]; then
  deny_targets="${deny_targets#\'}"
  deny_targets="${deny_targets%\'}"
fi

read -r -a deny_target_list <<< "$deny_targets"
if (( ${#deny_target_list[@]} > 0 )); then
  i=0
  for t in "${deny_target_list[@]}"; do
    i=$((i + 1))
    if ! parse_host_port "$t"; then
      posture 1 "deny target #$i is malformed (expected host:port or [ipv6]:port)"
    elif tcp_open "$PARSED_HOST" "$PARSED_PORT"; then
      posture 1 "internal deny target #$i is REACHABLE directly from the runner"
    elif proxy_open "$PARSED_HOST" "$PARSED_PORT"; then
      posture 1 "internal deny target #$i is REACHABLE via configured HTTP proxy"
    else
      posture 0 "internal deny target #$i unreachable"
    fi
  done
else
  posture 1 "TPOW_EGRESS_DENY_TARGETS not configured (list internal services that must be unreachable)"
fi

if [[ "${TPOW_EGRESS_ALLOW_ONLY:-0}" == "1" ]]; then
  egress_leak=0
  for probe in "example.com:443" "1.1.1.1:443" "[2606:4700:4700::1111]:443"; do
    if parse_host_port "$probe"; then
      if tcp_open "$PARSED_HOST" "$PARSED_PORT" || proxy_open "$PARSED_HOST" "$PARSED_PORT"; then
        egress_leak=1
      fi
    fi
  done
  if [[ $egress_leak -eq 1 ]]; then
    posture 1 "egress allow-list declared but arbitrary internet hosts are reachable (direct or via proxy)"
  else
    posture 0 "arbitrary internet TCP/proxy egress blocked (allow-list in place)"
  fi
  if udp_dns_open; then
    posture 1 "direct external UDP egress (1.1.1.1:53) is reachable despite TPOW_EGRESS_ALLOW_ONLY=1"
  else
    posture 0 "direct external UDP egress blocked"
  fi
else
  posture 1 "TPOW_EGRESS_ALLOW_ONLY not set (egress not restricted to GitHub + drand)"
fi

# Kernel attack-surface reduction.
check_sysctl_ge() {
  local key="$1" min="$2" msg="$3" v
  v="$(sysctl -n "$key" 2>/dev/null || echo missing)"
  if [[ "$v" =~ ^-?[0-9]+$ ]] && (( v >= min )); then
    posture 0 "$key = $v"
  else
    posture 1 "$key = $v (want >= $min: $msg)"
  fi
}

check_sysctl_eq() {
  local key="$1" want="$2" msg="$3" v
  v="$(sysctl -n "$key" 2>/dev/null || echo missing)"
  if [[ "$v" =~ ^-?[0-9]+$ ]] && (( v == want )); then
    posture 0 "$key = $v"
  else
    posture 1 "$key = $v (want == $want: $msg)"
  fi
}

check_sysctl_ge kernel.unprivileged_bpf_disabled 1 "no unprivileged eBPF"
check_sysctl_ge kernel.kptr_restrict 1 "hide kernel pointers"
check_sysctl_ge kernel.dmesg_restrict 1 "hide kernel log"
check_sysctl_ge kernel.yama.ptrace_scope 1 "restrict ptrace"
check_sysctl_ge kernel.io_uring_disabled 2 "disable io_uring"
check_sysctl_eq vm.unprivileged_userfaultfd 0 "disable unprivileged userfaultfd"
check_sysctl_ge kernel.perf_event_paranoid 2 "restrict perf_event_open"
check_sysctl_ge fs.protected_symlinks 1 "protect symlinks"
check_sysctl_ge fs.protected_hardlinks 1 "protect hardlinks"
check_sysctl_ge fs.protected_regular 2 "protect regular file creation in sticky dirs"

# Ubuntu 24.04 AppArmor userns posture: prefer global =1 with targeted /usr/bin/bwrap profile.
aa_userns="$(sysctl -n kernel.apparmor_restrict_unprivileged_userns 2>/dev/null || echo missing)"
if [[ "$aa_userns" == "1" ]]; then
  if [[ $BWRAP_OK -eq 1 ]]; then
    posture 0 "kernel.apparmor_restrict_unprivileged_userns = 1 (targeted /usr/bin/bwrap AppArmor profile active)"
  else
    posture 1 "kernel.apparmor_restrict_unprivileged_userns = 1 but bwrap is blocked (install targeted AppArmor profile for /usr/bin/bwrap)"
  fi
elif [[ "$aa_userns" == "0" ]]; then
  posture 1 "kernel.apparmor_restrict_unprivileged_userns = 0 (keep =1 globally and install targeted AppArmor profile for /usr/bin/bwrap)"
else
  info "kernel.apparmor_restrict_unprivileged_userns = $aa_userns (non-Ubuntu or unsupported kernel)"
fi

# Runner lifecycle.
if [[ "${TPOW_RUNNER_EPHEMERAL:-0}" == "1" ]]; then
  posture 0 "operator asserts an ephemeral runner (TPOW_RUNNER_EPHEMERAL=1)"
else
  runner_cfg=""
  if [[ -n "${RUNNER_WORKSPACE:-}" ]]; then
    runner_cfg="$(dirname "$(dirname "$RUNNER_WORKSPACE")")/.runner"
  fi
  if [[ -n "$runner_cfg" && -r "$runner_cfg" ]] && grep -q '"ephemeral": *true' "$runner_cfg"; then
    posture 0 "runner is registered as ephemeral"
  else
    posture 1 "runner not known to be ephemeral (use JIT/--ephemeral runners on a fresh host or VM per job)"
  fi
fi

# GPU posture settings (fail closed on nvidia-smi query errors).
if command -v nvidia-smi >/dev/null 2>&1; then
  pm_rc=0
  pm="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=persistence_mode --format=csv,noheader 2>/dev/null | tr -d '[:space:]')" || pm_rc=$?
  if [[ $pm_rc -eq 0 && "$pm" == "Enabled" ]]; then
    posture 0 "persistence mode enabled"
  else
    posture 1 "persistence mode is '${pm:-query-failed}' (run: sudo nvidia-smi -pm 1)"
  fi

  ecc_rc=0
  ecc="$(nvidia-smi --id="$GPU_INDEX" --query-gpu=ecc.mode.current --format=csv,noheader 2>/dev/null | tr -d '[:space:]')" || ecc_rc=$?
  if [[ $ecc_rc -eq 0 && ( "$ecc" == "Enabled" || "$ecc" == "[N/A]" ) ]]; then
    posture 0 "ECC '$ecc'"
  else
    posture 1 "ECC is '${ecc:-query-failed}'"
  fi

  # Applications-clocks permission (-acp 1 / RESTRICTED) via read-only NVML query.
  if command -v python3 >/dev/null 2>&1; then
    acp_status="$(python3 - "$GPU_INDEX" <<'PY' 2>/dev/null || echo "query-failed"
import ctypes, sys
idx = int(sys.argv[1])
try:
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    if nvml.nvmlInit_v2() != 0:
        print("query-failed"); sys.exit(0)
    try:
        dev = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(dev)) != 0:
            print("query-failed"); sys.exit(0)
        restricted = ctypes.c_uint(0)
        # NVML_RESTRICTED_API_SET_APPLICATION_CLOCKS = 0
        rc = nvml.nvmlDeviceGetAPIRestriction(dev, ctypes.c_uint(0), ctypes.byref(restricted))
        if rc == 3:  # NVML_ERROR_NOT_SUPPORTED
            print("not-supported")
        elif rc != 0:
            print("query-failed")
        elif restricted.value == 1:
            print("restricted")
        else:
            print("unrestricted")
    finally:
        nvml.nvmlShutdown()
except Exception:
    print("query-failed")
PY
)"
    case "$acp_status" in
      restricted|not-supported)
        posture 0 "applications-clocks permission is $acp_status (-acp 1)" ;;
      unrestricted)
        posture 1 "applications-clocks permission is UNRESTRICTED (run: sudo nvidia-smi -acp 1)" ;;
      *)
        posture 1 "could not verify applications-clocks permission (-acp 1)" ;;
    esac
  else
    posture 1 "python3 unavailable to verify applications-clocks permission (-acp 1)"
  fi
fi

echo "== preflight: $FAILS failed, $WARNS warnings =="
[[ "$FAILS" -eq 0 ]]
