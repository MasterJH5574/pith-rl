"""Operator-only CUDA liveness check in the service and its isolated worker.

One request to each judge server (machine.json evaluation_gpus: one server per GPU, the reward GPU's
at TIRX_KCORAL_URL), each of which must run on its own GPU in the service and in our sandbox. The
output also records how many GPUs NVML lists to each (nvml_device_count).
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.kcoral_evaluator import (DEVICE, DEVICES, KCORAL_HEADERS, check_judge, judge_servers,
                                                  kcoral_slot)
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
    try:  # the GPUs NVML lists to this process (the sandbox binds one by its index)
        import ctypes
        nvml, count = ctypes.CDLL('libnvidia-ml.so.1'), ctypes.c_uint(0)
        ok = nvml.nvmlInit_v2() == 0 and nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) == 0
        result['nvml_device_count'] = count.value if ok else None
    except (AttributeError, OSError):
        result['nvml_device_count'] = None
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
record = {}
results = []  # (GPU UUID of the server, its result)
try:
    # Every judge server, one GPU each (machine.json evaluation_gpus), the reward GPU's first at
    # TIRX_KCORAL_URL: one request each, on that server's own slot pool.
    for gpu, url in judge_servers(os.environ['TIRX_KCORAL_URL']):
        pool = {} if gpu == DEVICE else {'pool': gpu}
        # One GPU: the record is as it always was ({health, result}); several: one entry per server.
        entry = record if len(DEVICES) == 1 else {'gpu': gpu, 'url': url}
        if entry is not record:
            record.setdefault('servers', []).append(entry)
        with kcoral_slot(**pool), Client(url, headers=KCORAL_HEADERS) as client:
            entry['health'] = check_judge(client)
            result = client.execute(p, timeout_seconds=140, output_limit_bytes=2000000)
            entry['result'] = asdict(result)
        results.append((gpu, result))
except BaseException as error:
    record['error'] = repr(error)
    raise
finally:
    (output / 'result.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
for gpu, result in results:
    if result.status != 'COMPLETED':
        raise RuntimeError('CUDA liveness control did not complete')
    inner_result = json.loads(result.results['inner']['stdout'])
    if not result.results['outer']['passed'] or not inner_result['passed']:
        raise RuntimeError('B200 CUDA unavailable; see outer/isolated-worker evidence')
    for probe in (result.results['outer'], inner_result):
        if probe['uuid'] != gpu:
            raise RuntimeError('Unexpected physical GPU')
