"""Check that the tool sandbox's oracle copies (sandbox-oracles/) behave as the trusted files do.

For every registry task, in two fresh interpreters (one importing setup/tirx-b200, one the stripped
copies): BUFFERS, harness_check.task_shapes, the NumSim case (its name and every array, bit for bit),
reference(), task_worker.initial_state() and assess() on the untouched state and on a state with
perturbed outputs. Prints one line per task and exits nonzero on any difference. Needs NumPy and
ml_dtypes (run with the controller venv); no GPU.

usage: verify_sandbox_oracles.py
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parents[1]

PROBE = r'''
import hashlib, importlib, json, sys
import numpy as np
directory, module, parameters = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, directory)
oracle = importlib.import_module(module)
from task_worker import initial_state

def digest(value):
    if isinstance(value, dict):
        return {k: digest(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [digest(v) for v in value]
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return [str(array.dtype), list(array.shape), hashlib.sha256(array.view(np.uint8).tobytes()).hexdigest()]
    if isinstance(value, (np.generic,)):
        return digest(np.asarray(value))
    return value

name, values = oracle.numsim_case()
expected = oracle.reference(values)
before = initial_state(oracle, values, expected)
shapes = {p: list(b[1]) for p, b in zip(parameters, oracle.BUFFERS)}
untouched = oracle.assess(before, dict(before), expected)
rng = np.random.default_rng(1)
after = dict(before)
for buffer, _, dtype, role in oracle.BUFFERS:
    if role != 'input':
        array = np.array(before[buffer])
        raw = array.reshape(-1).view(np.uint8)
        raw[rng.integers(0, raw.size, size=64)] ^= np.uint8(1)
        after[buffer] = array
perturbed = oracle.assess(before, after, expected)
print(json.dumps({'buffers': repr(oracle.BUFFERS), 'shapes': shapes, 'case': name, 'values': digest(values),
                  'expected': digest(expected), 'before': digest(before), 'untouched': digest(untouched),
                  'perturbed': digest(perturbed)}, sort_keys=True, default=str))
'''


def main():
    sys.path.insert(0, str(BASE.parents[1]))
    from examples.tirx_agent.task_registry import LEGACY_TASKS, get_task, tasks
    failed = []
    for name in tasks():
        if name in LEGACY_TASKS:
            continue
        task = get_task(name)
        module = task.oracle['module'].removesuffix('.py')
        results = []
        for directory in (BASE, BASE / 'sandbox-oracles'):
            proc = subprocess.run([sys.executable, '-I', '-c', PROBE, str(directory), module,
                                   json.dumps(list(task.parameters))], capture_output=True, text=True, timeout=1800)
            if proc.returncode:
                results.append({'error': proc.stderr[-2000:]})
            else:
                results.append(json.loads(proc.stdout.strip().splitlines()[-1]))
        same = results[0] == results[1] and 'error' not in results[0]
        verdicts = [r.get('untouched', {}).get('ok') if isinstance(r.get('untouched'), dict) else None for r in results]
        print(f"{name}: {'same' if same else 'DIFFERENT'} case={results[0].get('case')} "
              f"untouched_ok={verdicts} digest={hashlib.sha256(json.dumps(results[0], sort_keys=True).encode()).hexdigest()[:12]}",
              flush=True)
        if not same:
            failed.append(name)
            for label, result in zip(('trusted', 'sandbox'), results):
                print(f'  {label}: ' + json.dumps(result)[:3000])
    print('all same' if not failed else f'DIFFERENT: {failed}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
