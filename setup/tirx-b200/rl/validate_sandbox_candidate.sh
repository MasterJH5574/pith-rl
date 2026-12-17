#!/usr/bin/env bash
# CPU-only validation of a staged sandbox image candidate (build_sandbox_image.sh) in isolation:
# never reads or writes the live validated executor. In one Slurm step on the node that holds (or
# will hold) the candidate's node-local extraction:
#   1. the nine isolated CPU controls on the candidate rootfs, then promote_enroot_runtime.py into
#      <candidate>/executor/ (a candidate executor, task runtime and config; nothing is activated);
#   2. the additions smoke through the real isolated worker (smoke_sandbox_additions.py);
#   3. validate_local_rootfs.sh and validate_worker_scheduling.sh with TIRX_VALIDATED_EXECUTOR set to
#      the candidate executor (the latter stops before the judge round trip and activation).
# usage: validate_sandbox_candidate.sh <candidate dir>   (TIRX_CANDIDATE_PHASES=1,2,3 by default)
set -euo pipefail
: "${SLURM_JOB_ID:?Run in the authorized allocation}" "${SLURM_STEP_ID:?Run in a Slurm step}"
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
candidate=$(readlink -f "${1:?candidate directory}")
phases=${TIRX_CANDIDATE_PHASES:-1,2,3}
python="$PWD/workspace/runtime/controller-venv/bin/python"
live=workspace/runtime/tirx-enroot/validated/executor.json
executor="$candidate/executor/executor.json"
log="$candidate/validation-$SLURM_JOB_ID.$SLURM_STEP_ID.log"
exec > >(tee -a "$log") 2>&1
read -r image digest < <("$python" -c "
import json; d=json.load(open('$candidate/image.json'))
print(d['image_path'], d['tasks']['gemm']['source_image'].removeprefix('sha256:'))")
rootfs=$(bash setup/tirx-b200/rl/prepare_local_rootfs.sh "$candidate/image.json" | tail -n 1)
echo "candidate sha256:$digest rootfs $rootfs on $(hostname)"

if [[ ,$phases, == *,1,* ]]; then
  cpus=$("$python" -c "import json; print(json.load(open('$live')).get('sandbox_cpus', 4))")
  export TIRX_VALIDATION_SANDBOX_CPUS=$cpus
  # The gate's own CPUs: TIRX_VALIDATION_GATE_CPUS if set, else the live executor's gate_cpus (none: sandbox_cpus).
  gate_cpus=${TIRX_VALIDATION_GATE_CPUS:-$("$python" -c "import json; print(json.load(open('$live')).get('gate_cpus') or '')")}
  if [[ -n $gate_cpus ]]; then export TIRX_VALIDATION_GATE_CPUS=$gate_cpus; else unset TIRX_VALIDATION_GATE_CPUS; fi
  "$python" setup/tirx-b200/rl/validate_tirx_runtime.py --rootfs "$rootfs" --output "$candidate/controls"
  "$python" setup/tirx-b200/rl/promote_enroot_runtime.py --rootfs "$rootfs" \
    --results "$candidate/controls/results.json" --image "$image" --output "$candidate/executor"
  # Same node pinning and sandbox widths as the live executor; the rootfs is this node's extraction.
  "$python" - "$executor" "$cpus" "$gate_cpus" <<'PY'
import json, socket, sys
from pathlib import Path
path = Path(sys.argv[1]); executor = json.loads(path.read_text())
for task in executor['tasks'].values():
    task['node'] = socket.gethostname()
executor['sandbox_cpus'] = int(sys.argv[2])
if sys.argv[3]:
    executor['gate_cpus'] = int(sys.argv[3])
else:
    executor.pop('gate_cpus', None)
temporary = path.with_suffix('.tmp'); temporary.write_text(json.dumps(executor, indent=2) + '\n'); temporary.replace(path)
PY
fi
if [[ ,$phases, == *,2,* ]]; then
  "$python" setup/tirx-b200/rl/smoke_sandbox_additions.py "$executor" "$candidate/smoke"
fi
if [[ ,$phases, == *,3,* ]]; then
  TIRX_VALIDATED_EXECUTOR="$executor" bash setup/tirx-b200/rl/validate_local_rootfs.sh
  TIRX_VALIDATED_EXECUTOR="$executor" bash setup/tirx-b200/rl/validate_worker_scheduling.sh
fi
echo "candidate phases $phases passed"
