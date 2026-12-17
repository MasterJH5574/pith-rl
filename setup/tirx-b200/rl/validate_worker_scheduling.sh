#!/usr/bin/env bash
# CPU-only regression; promote scheduling only after isolation and all checks pass.
# TIRX_VALIDATION_SANDBOX_CPUS (default 4) is the sandbox CPU count under test; the promoted
# executor.json records it as sandbox_cpus. TIRX_VALIDATION_GATE_CPUS, when set, is recorded as
# gate_cpus, the CPU gate's own sandbox CPU count (checked_evaluator.gate_cpus); unset, the gate
# has sandbox_cpus.
# The checks run in node-local /tmp (sandbox steps share this node), so a full shared quota cannot
# abort them; evidence, promotion and activation then go to the workspace with retries, and the
# activation is an atomic rename verified afterwards.
# TIRX_VALIDATED_EXECUTOR (default: the live validated executor) selects the runtime under test. A
# non-default executor is a candidate: its promoted copy is written under the evidence directory
# and the script stops there, without the judge round trip and without activating anything.
# TIRX_ACTIVATE_CANDIDATE=1 activates such a candidate (a new sandbox image) after the judge round
# trip: its task-runtime.json and config.json replace the validated ones (new runtime ID and image),
# then executor.json, each with a verified rename.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
final="$PWD/workspace/worker-scheduling/$SLURM_JOB_ID.$SLURM_STEP_ID"
output="/tmp/pith-rl-worker-scheduling-$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
retry() {
  local attempts=${RETRY_ATTEMPTS:-30}
  for attempt in $(seq 1 "$attempts"); do
    "$@" && return 0
    echo "retry $attempt: $*" >&2; sleep 60
  done
  return 1
}
publish() { mkdir -p "$final" && cp -r "$output/." "$final/"; }
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"; retry publish || true' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
export TIRX_VALIDATION_SANDBOX_CPUS=${TIRX_VALIDATION_SANDBOX_CPUS:-4}
cpus=$TIRX_VALIDATION_SANDBOX_CPUS
live=workspace/runtime/tirx-enroot/validated/executor.json
export TIRX_VALIDATED_EXECUTOR=${TIRX_VALIDATED_EXECUTOR:-$live}
rootfs=$("$python" -c 'import json, os; print(json.load(open(os.environ["TIRX_VALIDATED_EXECUTOR"]))["tasks"]["gemm"]["rootfs"])')
"$python" -m unittest examples.tirx_agent.test_environment examples.tirx_agent.test_core examples.tirx_agent.test_b200 examples.tirx_agent.test_performance_reward -q
env -u SLURM_OVERLAP srun --jobid="$SLURM_JOB_ID" --partition=lowprio --exact --nodes=1 --ntasks=1 --nodelist="$(hostname)" --cpus-per-task="$cpus" --cpu-bind=cores --gres=none --mem=2G --time=10 --job-name=pith-rl/worker-isolation "$python" setup/tirx-b200/rl/validate_enroot_worker.py --rootfs "$rootfs" --output "$output/isolation.json" --adapter --cpus "$cpus"
"$python" setup/tirx-b200/rl/validate_factory_concurrency.py "$output/concurrent"
"$python" setup/tirx-b200/rl/validate_tirx_runtime.py --rootfs "$rootfs" --output "$output/controls"
# Persistent evidence before promotion: the promoted executor names its CPU validation results.
retry publish
# The image is unchanged. Revalidate hashes/provenance in a separate candidate.
image=$("$python" -c 'import json, os; print(json.load(open(os.environ["TIRX_VALIDATED_EXECUTOR"]))["image_path"])')
retry "$python" setup/tirx-b200/rl/promote_enroot_runtime.py --rootfs "$rootfs" --results "$final/controls/results.json" --image "$image" --output "$final/candidate"
export TIRX_ENROOT_CONFIG="$final/candidate/executor.json"
retry "$python" - <<'PYCODE'
import json, os, socket
from pathlib import Path
p=Path(os.environ['TIRX_ENROOT_CONFIG']); d=json.loads(p.read_text())
for task in d['tasks'].values(): task['node']=socket.gethostname()
d['sandbox_cpus']=int(os.environ['TIRX_VALIDATION_SANDBOX_CPUS'])
if os.environ.get('TIRX_VALIDATION_GATE_CPUS'): d['gate_cpus']=int(os.environ['TIRX_VALIDATION_GATE_CPUS'])
else: d.pop('gate_cpus', None)
t=p.with_suffix('.tmp'); t.write_text(json.dumps(d, indent=2)+'\n'); t.replace(p)
PYCODE
activate_candidate=${TIRX_ACTIVATE_CANDIDATE:-0}
if [[ $TIRX_VALIDATED_EXECUTOR != "$live" && $activate_candidate != 1 ]]; then
  printf '{"status":"passed","candidate":"%s","activated":false}\n' "$final/candidate/executor.json" > "$output/result.json"
  echo "candidate validated, not activated: $final/candidate/executor.json"
  exit 0
fi
# At most three judge attempts (an ENOSPC flap, not a judge verdict, is the expected failure).
RETRY_ATTEMPTS=3 retry bash setup/tirx-b200/rl/run_remote_validation.sh
# Preserve the previous config and only activate the validated executor update (atomic rename).
validated=workspace/runtime/tirx-enroot/validated/executor.json
retry cp "$validated" "$final/previous-executor.json"
if [[ $TIRX_VALIDATED_EXECUTOR != "$live" ]]; then
  # A new image changes the runtime ID: install the matching task runtime and RL config first, so a
  # launch in between fails closed (generate.py and EnrootEnvironment check them against each other).
  for name in task-runtime.json config.json; do
    retry cp "$(dirname "$validated")/$name" "$final/previous-$name"
    diff "$final/previous-$name" "$final/candidate/$name" || true
    retry cp "$final/candidate/$name" "$(dirname "$validated")/$name.scheduling-tmp"
    cmp "$final/candidate/$name" "$(dirname "$validated")/$name.scheduling-tmp"
    mv "$(dirname "$validated")/$name.scheduling-tmp" "$(dirname "$validated")/$name"
    cmp "$final/candidate/$name" "$(dirname "$validated")/$name"
  done
fi
retry cp "$final/candidate/executor.json" "$validated.scheduling-tmp"
cmp "$final/candidate/executor.json" "$validated.scheduling-tmp"
mv "$validated.scheduling-tmp" "$validated"
cmp "$final/candidate/executor.json" "$validated"
"$python" - "$validated" <<'PYCODE'
import hashlib, json, sys
from pathlib import Path
d = json.loads(Path(sys.argv[1]).read_text())
for name, digest in d['execution_sha256'].items():
    assert hashlib.sha256((Path('examples/tirx_agent') / name).read_bytes()).hexdigest() == digest, name
print('activated', d['runtime_id'], 'sandbox_cpus', d.get('sandbox_cpus'), 'gate_cpus', d.get('gate_cpus'),
      d['execution_sha256'])
PYCODE
printf '{"status":"passed"}\n' > "$output/result.json"
