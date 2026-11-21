#!/usr/bin/env bash
# Validate the local build (our sandboxed prepare step, then one judge request that only measures)
# before activation. CPU-only Slurm step; numerical work goes to the shared B200 judge, within our
# request slots. TIRX_ENROOT_CONFIG must name a staged executor that passed validate_enroot_worker.py,
# validate_tirx_runtime.py and promote_enroot_runtime.py, with its tasks' node set to this host.
#   1. Controller/evaluator unit tests.
#   2. Byte identity of our build against the judge's own build of the controls (compare_judge_build.py).
#   3. Old against new on identical kernels (compare_judge_split.py): positives over $ROUNDS rounds,
#      compile/contract/correctness negatives once; verdicts, timing, lease wait and hold.
#   4. run_remote_validation.sh: CPU gate, build, GEMM and attention correctness, three-timing
#      reward, wrong-attention rejection.
#   5. calibrate_harness_timing.sh for both tasks (nine requests each), then the prespecified
#      triples through the reward with the new task identities against the frozen references.
# Nothing is activated here.
# usage: TIRX_ENROOT_CONFIG=<staged executor.json> validate_judge_split.sh PREVIOUS_JUDGE_TREE [ROUNDS]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
base=$(readlink -f "${1:?previous judge tree}")
rounds=${2:-2}
output="$PWD/workspace/judge-split/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
export TIRX_KCORAL_KEY="$PWD/workspace/ssh/kcoral"
export TIRX_KCORAL_KNOWN_HOSTS="$PWD/workspace/ssh/known_hosts"
export TIRX_RL_RUNTIME=$(readlink -f workspace/runtime)  # holds the kcoral request slots
# Another tunnel on this node may hold the default local port.
export TIRX_KCORAL_PORT=${TIRX_KCORAL_PORT:-18933}
export TIRX_SANDBOX_BACKEND=enroot
export TIRX_ENROOT_CONFIG=$(readlink -f "${TIRX_ENROOT_CONFIG:?staged executor.json}")
cp "$TIRX_ENROOT_CONFIG" "$output/executor.json"
"$python" - <<'PYCODE'
import hashlib, json, os, socket
from pathlib import Path
d = json.loads(Path(os.environ['TIRX_ENROOT_CONFIG']).read_text())
assert d['validated'] and all(t['node'] == socket.gethostname() for t in d['tasks'].values()), d
for name, digest in d['execution_sha256'].items():
    assert hashlib.sha256((Path('examples/tirx_agent') / name).read_bytes()).hexdigest() == digest, name
PYCODE

env -u TIRX_SANDBOX_BACKEND -u TIRX_ENROOT_CONFIG "$python" -m unittest examples.tirx_agent.test_environment examples.tirx_agent.test_core examples.tirx_agent.test_b200 examples.tirx_agent.test_performance_reward -q

judge() {
  bash setup/tirx-b200/rl/with_kcoral_tunnel.sh "$python" "$@"
}
judge setup/tirx-b200/rl/compare_judge_build.py "$output/build-identity" gemm gemm-native attention
judge setup/tirx-b200/rl/compare_judge_split.py "$output/compare-positive" "$base" "$rounds" gemm gemm-native attention
judge setup/tirx-b200/rl/compare_judge_split.py "$output/compare-negative" "$base" 1 gemm-compile-error gemm-source-contract attention-wrong attention-compile-error

bash setup/tirx-b200/rl/run_remote_validation.sh
bash setup/tirx-b200/rl/calibrate_harness_timing.sh gemm
bash setup/tirx-b200/rl/calibrate_harness_timing.sh attention

"$python" - "$SLURM_JOB_ID.$SLURM_STEP_ID" "$output" <<'PYCODE'
import json, sys
from pathlib import Path
from statistics import median
from examples.tirx_agent.performance_reward import HARNESS_CALIBRATION, VERSION, score_rechecks
step, output = sys.argv[1], Path(sys.argv[2])
summary = {'build_identity': json.loads((output / 'build-identity' / 'summary.json').read_text()),
           'compare': {}, 'calibration': {}}
assert summary['build_identity']['passed']
for name in ('compare-positive', 'compare-negative'):
    data = json.loads((output / name / 'summary.json').read_text())
    assert data['passed'], name
    summary['compare'][name] = data['cases']
for task in ('gemm', 'attention'):
    data = json.loads(Path(f'workspace/harness-timing/{step}-{task}/result.json').read_text())
    assert data['status'] == 'completed'
    task_id = data['reports'][0]['task_id']
    calibration = HARNESS_CALIBRATION['tasks'][task_id]
    scores = [score_rechecks(task_id, data['source_sha256'], data['reports'][start:start + 3]) for start in (0, 3, 6)]
    assert all(s['reward'] is not None and s['version'] == VERSION for s in scores)
    baselines = [r['baseline_ms'] for r in data['reports']]
    backends = [r['timing_backends'] for r in data['reports']]
    assert all(b == calibration['timing_backends'] for b in backends), backends
    summary['calibration'][task] = {
        'task_id': task_id, 'frozen_reference_ms': calibration['reference_ms'], 'median_baseline_ms': median(baselines),
        'baseline_relative_to_frozen': median(baselines) / calibration['reference_ms'] - 1,
        'latencies_ms': [r['latency_ms'] for r in data['reports']], 'rewards': [s['reward'] for s in scores],
        'lease_ms': [r.get('service_lease_ms') for r in data['reports']]}
    print(task, 'three triples admitted;', summary['calibration'][task])
(output / 'result.json').write_text(json.dumps({'status': 'passed', **summary}, indent=2) + '\n')
PYCODE
