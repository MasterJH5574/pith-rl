#!/usr/bin/env bash
# Run on each Slurm node that hosts a rollout controller, outside containers.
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
ssh -NT -i "$TIRX_KCORAL_KEY" \
  -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o "UserKnownHostsFile=$TIRX_KCORAL_KNOWN_HOSTS" \
  -o ControlMaster=no -o ControlPath=none -o ConnectTimeout=10 \
  -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L "127.0.0.1:$TIRX_KCORAL_PORT:127.0.0.1:8901" \
  ruihangl@catalyst-fleet1.cs.cmu.edu &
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
    except (urllib.error.URLError, TimeoutError):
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
