#!/usr/bin/env bash
# CPU-only re-validation of the sandbox on this node's local extraction of the validated image
# (localize_rootfs.py): the same isolation, cold-checker concurrency and nine CPU controls that
# validate_worker_scheduling.sh runs on the shared extraction, at the validated sandbox_cpus. The
# validated executor is not changed: run launchers localize per run. TIRX_VALIDATED_EXECUTOR selects a
# candidate executor instead of the live one. Evidence goes to
# workspace/worker-scheduling/local-rootfs-<job>.<step>.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
final="$PWD/workspace/worker-scheduling/local-rootfs-$SLURM_JOB_ID.$SLURM_STEP_ID"
output="/tmp/pith-rl-local-rootfs-validation-$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
publish() { mkdir -p "$final" && cp -r "$output/." "$final/"; }
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"; publish || true' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
validated=${TIRX_VALIDATED_EXECUTOR:-workspace/runtime/tirx-enroot/validated/executor.json}
export TIRX_VALIDATED_EXECUTOR=$validated
cpus=$("$python" -c "import json; print(json.load(open('$validated')).get('sandbox_cpus', 2))")
export TIRX_VALIDATION_SANDBOX_CPUS=$cpus
gate_cpus=$("$python" -c "import json; print(json.load(open('$validated')).get('gate_cpus') or '')")
if [[ -n $gate_cpus ]]; then export TIRX_VALIDATION_GATE_CPUS=$gate_cpus; else unset TIRX_VALIDATION_GATE_CPUS; fi
rootfs=$("$python" - "$validated" <<'PY'
import json, socket, sys
sys.path.insert(0, 'setup/tirx-b200/rl')
from localize_rootfs import localize
runtime = json.load(open(sys.argv[1]))
for task in runtime['tasks'].values():
    task['node'] = socket.gethostname()
print(localize(runtime))
PY
)
echo "local rootfs: $rootfs (sandbox_cpus $cpus)"
env -u SLURM_OVERLAP srun --jobid="$SLURM_JOB_ID" --partition=lowprio --exact --nodes=1 --ntasks=1 --nodelist="$(hostname)" --cpus-per-task="$cpus" --cpu-bind=cores --gres=none --mem=2G --time=10 --job-name=pith-rl/worker-isolation "$python" setup/tirx-b200/rl/validate_enroot_worker.py --rootfs "$rootfs" --output "$output/isolation.json" --adapter --cpus "$cpus"
TIRX_VALIDATION_ROOTFS="$rootfs" "$python" setup/tirx-b200/rl/validate_factory_concurrency.py "$output/concurrent"
"$python" setup/tirx-b200/rl/validate_tirx_runtime.py --rootfs "$rootfs" --output "$output/controls"
"$python" -c "import json,sys; r=json.load(open('$output/controls/results.json')); assert r['passed'] and r['rootfs']=='$rootfs', r.get('passed'); print('controls passed:', sorted(r['controls']))"
printf '{"status":"passed","rootfs":"%s","sandbox_cpus":%s}\n' "$rootfs" "$cpus" > "$output/result.json"
