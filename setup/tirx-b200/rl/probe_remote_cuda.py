"""Operator-only CUDA liveness check in the service and its isolated worker.

The judge sends each request to one of its GPUs, which the request cannot choose. With one GPU listed
in machine.json (evaluation_gpus) this is one request. With several, it repeats the probe (at most
PROBES_PER_GPU per listed GPU) until the reward GPU (reward_gpu_uuid) has passed it; every probe must
pass on a listed GPU.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.kcoral_evaluator import DEVICE, DEVICES, KCORAL_HEADERS, check_judge, kcoral_slot
from kcoral.client import Client, Program

PROBE = '''
def probe_cuda():
    import glob, os, stat, torch
    from importlib.metadata import version, PackageNotFoundError
    result = {'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'torch': torch.__version__, 'cuda': torch.version.cuda,
              'devices': {p: {'mode': oct(stat.S_IMODE(os.stat(p).st_mode)),
                              'uid': os.stat(p).st_uid, 'gid': os.stat(p).st_gid}
                          for p in glob.glob('/dev/nvidia*')}}
    result['packages'] = {}
    for name in ('apache-tvm-tirx', 'apache-tvm-ffi', 'kcoral', 'tirx-kernels', 'tirx-harness'):
        try:
            result['packages'][name] = version(name)
        except PackageNotFoundError:
            result['packages'][name] = None
    try:
        result.update(available=torch.cuda.is_available(), count=torch.cuda.device_count())
        result['value'] = torch.ones(1, device='cuda').sum().item()
        result['uuid'] = str(torch.cuda.get_device_properties(0).uuid)
        result['passed'] = result['value'] == 1
    except Exception as error:
        result.update(passed=False, error=repr(error))
    return result
'''

output = Path(sys.argv[1])
output.mkdir(parents=True, exist_ok=True)
wrapper = (Path(__file__).resolve().parents[1] / 'remote_executor.py').read_text()
worker = PROBE + '\nimport json\nprint(json.dumps(probe_cuda()))\n'
p = Program()
m = p.upload(kind='module', source=wrapper + '\n' + PROBE)
outer = p.run(fn=p.get_function(module=m, name='probe_cuda'), args=[])
p.return_(key='outer', value=outer)
inner = p.run(fn=p.get_function(module=m, name='execute_isolated'),
              args=[{'probe_worker.py': worker}, 'probe_worker.py', True, False])
p.return_(key='inner', value=inner)
(output / 'request.json').write_text(json.dumps(p.instructions, indent=2))
PROBES_PER_GPU = 4


def probed_device(result):
    """The GPU a completed probe ran on, or None."""
    try:
        return result.results['outer']['uuid'] if result.status == 'COMPLETED' else None
    except (KeyError, TypeError):
        return None


record = {}
results = []
try:
    with kcoral_slot(), Client(os.environ['TIRX_KCORAL_URL'], headers=KCORAL_HEADERS) as client:
        record['health'] = check_judge(client)
        for _ in range(1 if len(DEVICES) == 1 else PROBES_PER_GPU * len(DEVICES)):
            result = client.execute(p, timeout_seconds=140, output_limit_bytes=2000000)
            results.append(result)
            record['result'] = asdict(result)  # the last probe
            if len(DEVICES) > 1:
                record.setdefault('probes', []).append(asdict(result))
            if result.status != 'COMPLETED' or probed_device(result) == DEVICE:
                break
except BaseException as error:
    record['error'] = repr(error)
    raise
finally:
    (output / 'result.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
for result in results:
    if result.status != 'COMPLETED':
        raise RuntimeError('CUDA liveness control did not complete')
    inner_result = json.loads(result.results['inner']['stdout'])
    if not result.results['outer']['passed'] or not inner_result['passed']:
        raise RuntimeError('B200 CUDA unavailable; see outer/isolated-worker evidence')
    for probe in (result.results['outer'], inner_result):
        if probe['uuid'] not in DEVICES:
            raise RuntimeError('Unexpected physical GPU')
    if inner_result['uuid'] != result.results['outer']['uuid']:
        raise RuntimeError('The isolated worker ran on another GPU than its kcoral worker')
if DEVICE not in {probed_device(result) for result in results}:
    raise RuntimeError(f'The reward GPU {DEVICE} did not answer {len(results)} probes')
