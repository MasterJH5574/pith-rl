#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
output="$PWD/workspace/harness-validation/$SLURM_JOB_ID.$SLURM_STEP_ID"
mkdir -p "$output"
exec > >(tee "$output/console.log") 2>&1
trap 'code=$?; printf "exit_code=%s\n" "$code" > "$output/exit-status.txt"' EXIT
python="$PWD/workspace/runtime/controller-venv/bin/python"
"$python" -m unittest examples.tirx_agent.test_environment examples.tirx_agent.test_core examples.tirx_agent.test_b200 examples.tirx_agent.test_performance_reward -q
"$python" - <<'PY'
import hashlib,json
from pathlib import Path
from examples.tirx_agent.performance_reward import score_rechecks,VERSION
root=Path('.')
runtime=json.loads(Path('workspace/runtime/tirx-enroot/validated/executor.json').read_text())
for name,digest in runtime['execution_sha256'].items():
    assert hashlib.sha256((root/'examples/tirx_agent'/name).read_bytes()).hexdigest()==digest,name
for task in ('gemm','attention'):
    data=json.loads(Path(f'workspace/harness-timing/2555920.67-{task}/result.json').read_text())
    assert data['status']=='completed'
    for start in (0,3,6):
        reports=data['reports'][start:start+3]
        score=score_rechecks(reports[0]['task_id'],data['source_sha256'],reports)
        assert score['reward'] is not None and score['version']==VERSION
    print(task,'three prespecified triples admitted with verified upstream timer')
print('Promoted CPU executor identity unchanged')
PY
printf '{"status":"passed"}\n' > "$output/result.json"
