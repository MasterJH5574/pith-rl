"""Bounded read-only GPU watcher; launches only the checkpoint smoke once idle.

This is local coordination, not a cluster reservation. Never evict a process.
The pre-RL GPU and the known unhealthy GPU are excluded even when idle.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'artifacts/tirx-b200/rl-integration-20261112'
EXCLUDE = {'GPU-25d36d99-2b4e-4094-9962-872bc92151de',
           'GPU-e56ad157-72b3-2e86-4cd9-5769dc1f229c'}

def status(state, **fields):
    record = dict(state=state, updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
    temp = OUT / 'gpu-smoke-status.tmp'
    temp.write_text(json.dumps(record, indent=2)); temp.replace(OUT / 'gpu-smoke-status.json')
    text = '# RL integration progress\n\n'
    text += 'Megatron checkpoint test: **' + state + '**.\n\n'
    text += fields.get('detail', '') + '\n\n'
    text += 'No RL optimizer step has run. The pre-RL study runs independently.\n\n'
    text += 'Updated: ' + record['updated_utc'] + '\n'
    (OUT / 'STATUS.md').write_text(text)

stable = {}
started = time.monotonic()
while time.monotonic() - started < 24 * 3600:
    try:
        rows = subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu',
                     '--format=csv,noheader,nounits'], text=True, timeout=20)
        processes = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid',
                          '--format=csv,noheader'], text=True, timeout=20).splitlines()
        idle = []
        for row in rows.splitlines():
            uuid, memory, utilization = [item.strip() for item in row.split(',')]
            if uuid not in EXCLUDE and uuid not in processes and int(memory)<32 and int(utilization)==0:
                idle.append(uuid)
        stable = {uuid:stable.get(uuid,0)+1 for uuid in idle}
        ready = [uuid for uuid,count in stable.items() if count>=3]
        if ready:
            uuid = ready[0]
            status('running', device=uuid, detail='A device was idle for three consecutive checks. Loading the exact checkpoint, then testing forward/backward without an optimizer.')
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES':uuid}
            with (OUT / 'megatron-smoke.log').open('w') as log:
                result = subprocess.run(['bash', str(ROOT / 'setup/tirx-b200/rl/run_megatron_smoke.sh')],
                                        env=env, stdout=log, stderr=subprocess.STDOUT, timeout=7200)
            passed = result.returncode == 0
            status('passed' if passed else 'failed', returncode=result.returncode, device=uuid,
                   detail='Checkpoint forward/backward completed. Actual trainer probability replay and weight sync remain before RL.' if passed else 'Checkpoint smoke failed; inspect megatron-smoke.log and megatron-smoke/result.json. No automatic retry or RL update.')
            break
        status('waiting_for_idle_gpu', idle_checks=stable,
               detail='All eligible GPUs remain occupied or have not stayed idle for three checks. The watcher does not stop other jobs; checks every 30 seconds.')
    except Exception as error:
        status('failed', detail=repr(error))
        break
    time.sleep(30)
else:
    status('expired', detail='No idle device within the 24-hour watch window. No GPU test or RL update was launched.')
