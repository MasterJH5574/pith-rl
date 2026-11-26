#!/usr/bin/env bash
# step.sh <task> <output dir> <judge tunnel port> [bridge args...]: inside the CPU step.
# The environment an RL episode's controller has (cluster_one_step_pithtrain.sh): the Enroot
# backend, the executor with its own task runtime, the RL config, the shared kcoral request slots,
# and a kcoral tunnel of its own. The executor is copied with this node and a node-local state
# directory, and its task rootfs is localized to this node's verified extraction (localize_rootfs.py),
# as a run derives its own executor.json. Only JSON-RPC reaches stdout.
# ALIGN_EXECUTOR names the executor (default: the live validated one); its directory supplies
# task-runtime.json and, unless ALIGN_RL_CONFIG is set, config.json.
set -euo pipefail
task=$1 out=$2 port=$3
shift 3
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"
mkdir -p "$out"
exec 2>>"$out/bridge.stderr"
export PATH="$HOME/.local/bin:$PATH"
W=$(readlink -f workspace)
PY=$W/runtime/controller-venv/bin/python
executor=$(readlink -f "${ALIGN_EXECUTOR:-$W/runtime/tirx-enroot/validated/executor.json}")
executor_dir=$(dirname -- "$executor")
export TIRX_SANDBOX_BACKEND=enroot TIRX_RL_RUNTIME=$W/runtime
export TIRX_TASK_RUNTIME=$executor_dir/task-runtime.json
export TIRX_RL_CONFIG=${ALIGN_RL_CONFIG:-$executor_dir/config.json}
export TIRX_HF_CHECKPOINT=$W/models/Qwen3.8-27B
export TIRX_KCORAL_KEY=$W/ssh/kcoral TIRX_KCORAL_KNOWN_HOSTS=$W/ssh/known_hosts TIRX_KCORAL_PORT=$port
export PITH_TIRX_JUDGE_WAIT_SECONDS=3600 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
export TIRX_ENROOT_CONFIG=$out/executor.json
state=/tmp/pith-rl-alignment/$SLURM_JOB_ID.$SLURM_STEP_ID
cp "$TIRX_TASK_RUNTIME" "$TIRX_RL_CONFIG" "$out/"
"$PY" - "$executor" "$TIRX_ENROOT_CONFIG" "$state" <<'PY'
import hashlib, json, socket, sys
from pathlib import Path
source, target, state = sys.argv[1:]
runtime = json.loads(Path(source).read_text())
for name, expected in runtime['execution_sha256'].items():
    if hashlib.sha256((Path('examples/tirx_agent') / name).read_bytes()).hexdigest() != expected:
        raise SystemExit('Validated executor changed: ' + name)
for task in runtime['tasks'].values():
    root = Path(task['rootfs'])
    if root.with_name(root.name + '.image-sha256').read_text().strip() != task['source_image'].removeprefix('sha256:'):
        raise SystemExit('Task rootfs identity mismatch')
    task['node'] = socket.gethostname()
runtime['state_directory'] = state
Path(state).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, 'setup/tirx-b200/rl')
from localize_rootfs import localize
print('Node-local task rootfs:', localize(runtime), file=sys.stderr, flush=True)
Path(target).write_text(json.dumps(runtime, indent=2))
PY
status=0
exec 3>&1 1>&2
bash setup/tirx-b200/rl/with_kcoral_tunnel.sh bash -c 'exec 1>&3 3>&-; exec "$@"' bridge \
  "$PY" -X faulthandler setup/tirx-b200/alignment/bridge.py --output "$out" --task "$task" "$@" || status=$?
echo "bridge exit $status $(date -u +%FT%TZ)" >&2
rm -rf -- "$state"
exit "$status"
