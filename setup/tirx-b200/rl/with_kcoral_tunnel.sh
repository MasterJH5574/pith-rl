#!/usr/bin/env bash
# Run on each Slurm node that hosts a rollout controller, outside containers.
#
# Keeps an SSH tunnel to the kcoral judge on Catalyst open while the command runs. CMU requires its
# VPN for SSH: when the route file ($TIRX_KCORAL_ROUTE_FILE, one line "host port") exists, the tunnel
# goes through the user-space VPN relay it names (see /mnt/weka/shrd/ci/haok/pith-rl/vpn/README.md);
# without it, straight to catalyst-fleet1.cs.cmu.edu:22. A supervisor reconnects whenever ssh exits
# (relay restart or move, VPN drop), rereading the route each time, with a backoff that starts at
# TIRX_KCORAL_RECONNECT_MIN_SECONDS (2) and doubles up to TIRX_KCORAL_RECONNECT_MAX_SECONDS (10).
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
route_file=${TIRX_KCORAL_ROUTE_FILE:-/mnt/weka/shrd/ci/haok/pith-rl/vpn/judge-route}
min_delay=${TIRX_KCORAL_RECONNECT_MIN_SECONDS:-2}
max_delay=${TIRX_KCORAL_RECONNECT_MAX_SECONDS:-10}
direct_host=catalyst-fleet1.cs.cmu.edu
# One forward per judge server (machine.json evaluation_gpus, one GPU each): the reward GPU's server at
# $TIRX_KCORAL_PORT, server i at $TIRX_KCORAL_PORT + i, to its judge_url (the reward server's port + i,
# performance_reward.judge_devices). One GPU: the one forward to 127.0.0.1:8901, as before.
forwards=()
while read -r forward; do
  forwards+=(-L "$forward")
done < <(/usr/bin/python3 -c '
import json, sys
from urllib.parse import urlsplit
machine = json.load(open(sys.argv[1]))
servers = sorted(machine["evaluation_gpus"], key=lambda e: e["uuid"] != machine["reward_gpu_uuid"])
for i, server in enumerate(servers):
    url = urlsplit(server["judge_url"])
    print(f"127.0.0.1:{int(sys.argv[2]) + i}:{url.hostname}:{url.port}")
' "$RL_REPO/setup/tirx-b200/machine.json" "$TIRX_KCORAL_PORT")
(( ${#forwards[@]} > 0 )) || { echo "no judge servers in machine.json" >&2; exit 2; }

log() {
  printf '%s with_kcoral_tunnel[%s]: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(hostname -s)" "$*" >&2
}

# Sets ssh_host and ssh_port from the route file, or the direct route when there is none. Fails on
# a malformed file (e.g. one being rewritten); the caller retries.
read_route() {
  local host='' port='' _
  if [[ ! -e $route_file ]]; then
    ssh_host=$direct_host ssh_port=22
    return 0
  fi
  read -r host port _ < "$route_file" || [[ -n $host ]] || return 1
  [[ $host =~ ^[A-Za-z0-9.:-]+$ && $port =~ ^[0-9]+$ ]] && (( port > 0 && port < 65536 )) || return 1
  ssh_host=$host ssh_port=$port
}

# Whether something still accepts connections on the local forward port, such as an earlier tunnel
# that has not let go of it: ssh would fail its forward (ExitOnForwardFailure) and exit at once.
port_bound() {
  (exec 3<>"/dev/tcp/127.0.0.1/$TIRX_KCORAL_PORT") 2>/dev/null
}

# The reconnect loop, run in a background subshell. TERM stops it with its ssh. It also stops once
# the wrapper is gone (killed without its EXIT trap), so it never outlives it.
supervise() {
  local parent=$1 delay=$min_delay ssh_pid status started route last_route=''
  trap 'trap - TERM; kill $(jobs -p) 2>/dev/null || true; wait 2>/dev/null || true; exit 0' TERM
  while kill -0 "$parent" 2>/dev/null; do
    if ! read_route; then
      log "route file $route_file is malformed; retrying in ${delay}s"
    elif port_bound; then
      log "local port $TIRX_KCORAL_PORT is still bound; retrying in ${delay}s"
    else
      route="$ssh_host:$ssh_port"
      [[ $route == "$last_route" ]] || log "connecting to the judge through $route"
      last_route=$route
      started=$SECONDS
      ssh -NT -i "$TIRX_KCORAL_KEY" -p "$ssh_port" -o "HostKeyAlias=$direct_host" \
        -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes \
        -o "UserKnownHostsFile=$TIRX_KCORAL_KNOWN_HOSTS" \
        -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=10 \
        -o ExitOnForwardFailure=yes -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
        "${forwards[@]}" \
        "ruihangl@$ssh_host" &
      ssh_pid=$!
      # Poll rather than block in wait, to notice a wrapper that died without its trap.
      while kill -0 "$ssh_pid" 2>/dev/null && kill -0 "$parent" 2>/dev/null; do
        sleep 1 & wait $! || true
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
  python - "$tunnel_pid" "$RL_REPO/setup/tirx-b200/rl/release.json" "$RL_REPO/setup/tirx-b200/machine.json" <<'PY'
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

pid = int(sys.argv[1])
runtime = json.loads(Path(sys.argv[2]).read_text())
machine = json.loads(Path(sys.argv[3]).read_text())
base = os.environ['TIRX_KCORAL_URL']
port = int(base.rsplit(':', 1)[1])
servers = len(machine['evaluation_gpus'])
if machine['reward_gpu_uuid'] not in [e['uuid'] for e in machine['evaluation_gpus']]:
    raise RuntimeError('machine.json: reward_gpu_uuid is not one of evaluation_gpus')
for server in range(servers):
    url = (base if server == 0 else base.rsplit(':', 1)[0] + f':{port + server}') + '/health'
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
    # As kcoral_evaluator.check_gpu_count: every judge server serves exactly one GPU (machine.json
    # evaluation_gpus); a server on several is a relaunch this checkout does not know. None is unknown.
    count = health.get('gpu_count')
    if count is not None and (isinstance(count, bool) or count != 1):
        raise RuntimeError(f'The judge server serves {count!r} GPUs; each must serve one: {health}')
    print(json.dumps({'node': os.uname().nodename, 'url': url, 'health': health}), flush=True)
PY
kill -0 "$tunnel_pid"
"$@"
