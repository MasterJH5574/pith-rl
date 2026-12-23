#!/usr/bin/env bash
# Run on each Slurm node that hosts a rollout controller, outside containers.
#
# Keeps an SSH tunnel to the kcoral judge open while the command runs. The route file
# ($TIRX_KCORAL_ROUTE_FILE) holds one line:
#   "login HOST PORT"  the judge listens on HOST's loopback PORT (a cluster login node that holds its own
#                      link to Catalyst); the tunnel is ssh to HOST as the current cluster user, with
#                      that user's own key and known_hosts, forwarding to 127.0.0.1:PORT there.
#                      This is the route in use.
#   "host port"        an SSH relay to Catalyst's sshd, with the dedicated forwarding key.
# Without the file, straight to catalyst-fleet1.cs.cmu.edu:22 with the dedicated key.
# A supervisor reconnects whenever ssh exits or the route file names another route, with a backoff that starts
# at TIRX_KCORAL_RECONNECT_MIN_SECONDS (2) and doubles up to TIRX_KCORAL_RECONNECT_MAX_SECONDS (10).
# The judge client resubmits a request whose connection dropped, so an outage costs waiting, not the run.
set -euo pipefail
RL_REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
: "${TIRX_KCORAL_KEY:?Set the dedicated forwarding-only SSH key path}"
: "${TIRX_KCORAL_KNOWN_HOSTS:?Set the verified Catalyst known_hosts path}"
if (( $# == 0 )); then
  echo "usage: $0 command [args...]" >&2
  exit 2
fi
TIRX_KCORAL_PORT=${TIRX_KCORAL_PORT:-18901}
export TIRX_KCORAL_URL="http://127.0.0.1:$TIRX_KCORAL_PORT"
route_file=${TIRX_KCORAL_ROUTE_FILE:-/mnt/weka/shrd/ci/haok/pith-rl/judge-route}
min_delay=${TIRX_KCORAL_RECONNECT_MIN_SECONDS:-2}
max_delay=${TIRX_KCORAL_RECONNECT_MAX_SECONDS:-10}
direct_host=catalyst-fleet1.cs.cmu.edu

log() {
  printf '%s with_kcoral_tunnel[%s]: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(hostname -s)" "$*" >&2
}

# Sets route_mode (login or catalyst), ssh_host, ssh_port and judge_port from the route file, or the
# direct route when there is none. Fails on a malformed file (e.g. one being rewritten); the caller
# retries.
read_route() {
  local first='' second='' third='' _
  route_mode=catalyst judge_port=8901
  if [[ ! -e $route_file ]]; then
    ssh_host=$direct_host ssh_port=22
    return 0
  fi
  read -r first second third _ < "$route_file" || [[ -n $first ]] || return 1
  if [[ $first == login ]]; then
    [[ $second =~ ^[A-Za-z0-9.:-]+$ && $third =~ ^[0-9]+$ ]] && (( third > 0 && third < 65536 )) || return 1
    route_mode=login ssh_host=$second ssh_port=22 judge_port=$third
    return 0
  fi
  [[ $first =~ ^[A-Za-z0-9.:-]+$ && $second =~ ^[0-9]+$ ]] && (( second > 0 && second < 65536 )) || return 1
  ssh_host=$first ssh_port=$second
}

# Whether something still accepts connections on the local forward port, such as an earlier tunnel
# that has not let go of it: ssh would fail its forward (ExitOnForwardFailure) and exit at once.
port_bound() {
  (exec 3<>"/dev/tcp/127.0.0.1/$TIRX_KCORAL_PORT") 2>/dev/null
}

# The reconnect loop, run in a background subshell. TERM stops it with its ssh. It also stops once
# the wrapper is gone (killed without its EXIT trap), so it never outlives it.
supervise() {
  local parent=$1 delay=$min_delay ssh_pid status started route last_route='' target used
  local -a identity
  trap 'trap - TERM; kill $(jobs -p) 2>/dev/null || true; wait 2>/dev/null || true; exit 0' TERM
  while kill -0 "$parent" 2>/dev/null; do
    if ! read_route; then
      log "route file $route_file is malformed; retrying in ${delay}s"
    elif port_bound; then
      log "local port $TIRX_KCORAL_PORT is still bound; retrying in ${delay}s"
    else
      route="$ssh_host:$ssh_port"
      [[ $route_mode == catalyst ]] || route="login node $ssh_host (judge port $judge_port)"
      [[ $route == "$last_route" ]] || log "connecting to the judge through $route"
      last_route=$route
      started=$SECONDS used="$ssh_host $ssh_port $judge_port"
      if [[ $route_mode == login ]]; then
        identity=() target=$ssh_host
      else
        identity=(-i "$TIRX_KCORAL_KEY" -o "HostKeyAlias=$direct_host" -o IdentitiesOnly=yes
                  -o "UserKnownHostsFile=$TIRX_KCORAL_KNOWN_HOSTS")
        target=ruihangl@$ssh_host
      fi
      ssh -NT "${identity[@]}" -p "$ssh_port" -o BatchMode=yes -o StrictHostKeyChecking=yes \
        -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=10 \
        -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
        -L "127.0.0.1:$TIRX_KCORAL_PORT:127.0.0.1:$judge_port" \
        "$target" &
      ssh_pid=$!
      # Poll rather than block in wait, to notice a wrapper that died without its trap, and a new route:
      # the ssh to a login node stays up when only the judge's port there has moved.
      while kill -0 "$ssh_pid" 2>/dev/null && kill -0 "$parent" 2>/dev/null; do
        sleep 1 & wait $! || true
        if (( (SECONDS - started) % 10 == 0 )) && read_route && [[ "$ssh_host $ssh_port $judge_port" != "$used" ]]; then
          log "the route file names another route; reconnecting"
          kill "$ssh_pid" 2>/dev/null || true
        fi
      done
      kill -0 "$parent" 2>/dev/null || kill "$ssh_pid" 2>/dev/null || true
      status=0
      wait "$ssh_pid" || status=$?
      kill -0 "$parent" 2>/dev/null || break
      # A tunnel that stayed up for a while starts the backoff over.
      (( SECONDS - started < max_delay )) || delay=$min_delay
      log "tunnel through $route exited with status $status after $((SECONDS - started))s; reconnecting in ${delay}s"
    fi
    sleep "$delay" & wait $! || true
    delay=$(( delay * 2 > max_delay ? max_delay : delay * 2 ))
  done
}

supervise "$$" &
tunnel_pid=$!
trap 'kill "$tunnel_pid" 2>/dev/null || true; wait "$tunnel_pid" 2>/dev/null || true' EXIT
uv run --no-project --no-managed-python --no-python-downloads --python /usr/bin/python3 \
  python - "$tunnel_pid" "$RL_REPO/setup/tirx-b200/rl/release.json" <<'PY'
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

pid = int(sys.argv[1])
runtime = json.loads(Path(sys.argv[2]).read_text())
url = os.environ['TIRX_KCORAL_URL'] + '/health'
for attempt in range(20):
    os.kill(pid, 0)
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            health = json.load(response)
        break
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        if attempt == 19:
            raise
        time.sleep(1)
else:
    raise RuntimeError('kcoral tunnel did not become ready')
if (health.get('status') != 'ok'
        or health.get('target', {}).get('arch') != 'sm_100a'
        or health.get('versions', {}).get('tvm_tirx') != runtime['compiler']
        or health.get('versions', {}).get('tvm_ffi') != '0.1.16'):
    raise RuntimeError(f'Unexpected kcoral identity: {health}')
print(json.dumps({'node': os.uname().nodename, 'url': url, 'health': health}), flush=True)
PY
kill -0 "$tunnel_pid"
"$@"
