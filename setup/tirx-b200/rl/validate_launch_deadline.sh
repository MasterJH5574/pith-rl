#!/usr/bin/env bash
# The launch deadline on the real B200 judge (validate_launch_deadline.py): a CPU-only Slurm job from this
# checkout that builds every test kernel in our Enroot sandboxes (as a rollout does) and sends about 50
# judge requests through our kcoral slots, sharing their cap with any running RL job. Most requests hold
# the lease a few seconds; the hang cases about 15-20 s each, silu_delay_8s about 90 s, and (e) three
# requests of about 15-20 s.
#
#   sbatch -p cpuonly -A ci --exclude=fs-mbz-cpu-012 -N1 -n1 -c 16 --mem=64G -t 04:00:00 \
#     -J pith-rl/launch-deadline -o <log> setup/tirx-b200/rl/validate_launch_deadline.sh [--only a,b,c,d,e]
#
# --build-only compiles every kernel in our sandbox and sends no judge request (run it first).
# TIRX_SOURCE_EXECUTOR selects the executor (default workspace/runtime/tirx-enroot/validated/executor.json);
# its task_files pins must match this checkout, as for a rollout. The run's own executor is prepared as
# cluster_rollout_bench.sh prepares it: this node, a node-local rootfs (prepare_local_rootfs.sh, under
# /tmp/pith-rl-tirx-rootfs-$UID-<job>), its sandbox widths. Run it in the batch step (not under srun):
# the Enroot worker starts each sandbox as a step of the job.
# Evidence: workspace/launch-deadline/<job>.<step>/ (results.json; every evaluation and GPU run).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
# The batch step has no SLURM_STEP_ID; prepare_local_rootfs.sh names its runtime directory by it.
export SLURM_STEP_ID=${SLURM_STEP_ID:-batch}
output="$PWD/workspace/launch-deadline/${SLURM_JOB_ID:-local}.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/run.log") 2>&1
python="$PWD/workspace/runtime/controller-venv/bin/python"
export TIRX_SANDBOX_BACKEND=enroot TIRX_CONTAINER_ENGINE=enroot
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
export TIRX_SOURCE_EXECUTOR=${TIRX_SOURCE_EXECUTOR:-$TIRX_RL_RUNTIME/tirx-enroot/validated/executor.json}
export TIRX_ENROOT_CONFIG="$output/executor.json"
export TIRX_SANDBOX_SLOTS=${TIRX_SANDBOX_SLOTS:-8}
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_LAUNCH_DEADLINE_OUTPUT="$output"
echo "executor=$TIRX_SOURCE_EXECUTOR args=$*"
"$python" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

runtime = json.loads(Path(os.environ['TIRX_SOURCE_EXECUTOR']).read_text())
for name, expected in runtime['execution_sha256'].items():
    if hashlib.sha256((Path('examples/tirx_agent') / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError('Validated executor changed: ' + name)
for task in runtime['tasks'].values():
    root = Path(task['rootfs'])
    if root.with_name(root.name + '.image-sha256').read_text().strip() != task['source_image'].removeprefix('sha256:'):
        raise RuntimeError('Task rootfs identity mismatch')
    task['node'] = socket.gethostname()
runtime['state_directory'] = str(Path(os.environ['TIRX_LAUNCH_DEADLINE_OUTPUT']) / 'workers')
sys.path.insert(0, 'setup/tirx-b200/rl')
from localize_rootfs import localize
import sandbox_widths
print('Node-local task rootfs:', localize(runtime), flush=True)
print('Sandbox CPUs:', sandbox_widths.apply(runtime, os.environ), flush=True)
runtime['placement'] = {'nodes': [{'node': socket.gethostname(), 'slots': int(os.environ['TIRX_SANDBOX_SLOTS']),
                                   'state_directory': runtime['state_directory']}]}
Path(os.environ['TIRX_ENROOT_CONFIG']).write_text(json.dumps(runtime, indent=2))
PY
if [[ " $* " == *" --build-only "* ]]; then
  PYTHONPATH=$PWD "$python" setup/tirx-b200/rl/validate_launch_deadline.py "$output" "$@"
else
  bash setup/tirx-b200/rl/with_kcoral_tunnel.sh \
    env PYTHONPATH="$PWD" "$python" setup/tirx-b200/rl/validate_launch_deadline.py "$output" "$@"
fi
