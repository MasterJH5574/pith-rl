#!/usr/bin/env bash
# Validate the split judge (cpu_only prepare run, then a GPU measure run) before activation.
# CPU-only Slurm step; numerical work goes to the shared B200 judge, within our request slots.
#   1. Controller/evaluator unit tests.
#   2. Old against new on identical kernels (compare_judge_split.py): positives over
#      $ROUNDS rounds, compile/contract/correctness negatives once.
#   3. run_remote_validation.sh: CPU gate, GEMM and attention correctness, three-timing reward,
#      wrong-attention rejection.
#   4. calibrate_harness_timing.sh for both tasks (nine requests each), then the prespecified
#      triples through the reward with the new task identities.
# Nothing is activated here.
# usage: validate_judge_split.sh PREVIOUS_JUDGE_TREE [ROUNDS]
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
export PATH="$HOME/.local/bin:$PATH"
base=$(readlink -f "${1:?previous judge tree}")
rounds=${2:-3}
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

"$python" -m unittest examples.tirx_agent.test_environment examples.tirx_agent.test_core examples.tirx_agent.test_b200 examples.tirx_agent.test_performance_reward -q

compare() {
  bash setup/tirx-b200/rl/with_kcoral_tunnel.sh "$python" setup/tirx-b200/rl/compare_judge_split.py "$@"
}
compare "$output/compare-positive" "$base" "$rounds" gemm gemm-native attention
compare "$output/compare-negative" "$base" 1 gemm-compile-error gemm-source-contract attention-wrong attention-compile-error

# The CPU gate's sandboxes run on this node; the validated runtime itself is unchanged.
"$python" - "$output/executor.json" <<'PYCODE'
import json, socket, sys
d = json.load(open('workspace/runtime/tirx-enroot/validated/executor.json'))
for task in d['tasks'].values(): task['node'] = socket.gethostname()
open(sys.argv[1], 'w').write(json.dumps(d, indent=2) + '\n')
PYCODE
TIRX_ENROOT_CONFIG="$output/executor.json" bash setup/tirx-b200/rl/run_remote_validation.sh
bash setup/tirx-b200/rl/calibrate_harness_timing.sh gemm
bash setup/tirx-b200/rl/calibrate_harness_timing.sh attention

"$python" - "$SLURM_JOB_ID.$SLURM_STEP_ID" "$output" <<'PYCODE'
import json, sys
from pathlib import Path
from statistics import median
from examples.tirx_agent.performance_reward import CALIBRATION, HARNESS_CALIBRATION, VERSION, score_rechecks
step, output = sys.argv[1], Path(sys.argv[2])
summary = {'compare': {}, 'calibration': {}}
for name in ('compare-positive', 'compare-negative'):
    data = json.loads((output / name / 'summary.json').read_text())
    assert data['passed'], name
    summary['compare'][name] = data['cases']
for task in ('gemm', 'attention'):
    data = json.loads(Path(f'workspace/harness-timing/{step}-{task}/result.json').read_text())
    assert data['status'] == 'completed'
    task_id = data['reports'][0]['task_id']
    reference = HARNESS_CALIBRATION['tasks'][task_id]['reference_ms']
    scores = [score_rechecks(task_id, data['source_sha256'], data['reports'][start:start + 3]) for start in (0, 3, 6)]
    assert all(s['reward'] is not None and s['version'] == VERSION for s in scores)
    baselines = [r['baseline_ms'] for r in data['reports']]
    summary['calibration'][task] = {
        'task_id': task_id, 'frozen_reference_ms': reference, 'median_baseline_ms': median(baselines),
        'baseline_relative_to_frozen': median(baselines) / reference - 1,
        'latencies_ms': [r['latency_ms'] for r in data['reports']], 'rewards': [s['reward'] for s in scores],
        'timing_backends': sorted({b for r in data['reports'] for b in r['timing_backends']})}
    print(task, 'three triples admitted;', summary['calibration'][task])
(output / 'result.json').write_text(json.dumps({'status': 'passed', **summary}, indent=2) + '\n')
PYCODE
