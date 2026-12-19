"""Run the layout probes on the judge's B200 (one kcoral request), as probe_remote_cuda.py does.

usage (pith-rl checkout as cwd, inside with_kcoral_tunnel.sh, TIRX_RL_RUNTIME set for the shared
request slots): python submit_gpu.py OUT_DIR [CASE-SUBSTRING ...]
The request uploads remote_executor.py as a module and runs one isolated GPU worker
(probe_worker.py) that writes ../ptx_layouts.py, cases.py, kernels.py and run_probes.py to a
private directory and runs `run_probes.py gpu`. Writes request.json, result.json and gpu.json.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.getcwd())
from examples.tirx_agent.kcoral_evaluator import KCORAL_HEADERS, check_judge, kcoral_slot  # noqa: E402
from kcoral.client import Client, Program  # noqa: E402

HERE = Path(__file__).resolve().parent
SOURCES = {path.name: path.read_text() for path in
           (HERE.parent / 'ptx_layouts.py', HERE / 'cases.py', HERE / 'kernels.py', HERE / 'run_probes.py')}

WORKER = '''
import json, os, sys, tempfile
SOURCES = json.loads(%r)
SELECTORS = json.loads(%r)
directory = tempfile.mkdtemp(prefix='layouts-')
for name, text in SOURCES.items():
    with open(os.path.join(directory, name), 'w') as handle:
        handle.write(text)
sys.path.insert(0, directory)
import run_probes
out = os.path.join(directory, 'gpu.json')
run_probes.main('gpu', out, SELECTORS)
print('LAYOUT-RESULT ' + open(out).read().replace(chr(10), ' '))
'''


def main(output, selectors):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    wrapper = (Path(os.getcwd()) / 'setup/tirx-b200/remote_executor.py').read_text()
    worker = WORKER % (json.dumps(SOURCES), json.dumps(selectors))
    p = Program()
    m = p.upload(kind='module', source=wrapper)
    result = p.run(fn=p.get_function(module=m, name='execute_isolated'),
                   args=[{'probe_worker.py': worker}, 'probe_worker.py', True, True])
    p.return_(key='layouts', value=result)
    (output / 'request.json').write_text(json.dumps(p.instructions, indent=1)[:200000])
    record = {}
    try:
        with kcoral_slot(kind='other'), Client(os.environ['TIRX_KCORAL_URL'], headers=KCORAL_HEADERS) as client:
            record['health'] = check_judge(client)
            reply = client.execute(p, timeout_seconds=900, output_limit_bytes=4000000)
            record['result'] = asdict(reply)
    except BaseException as error:
        record['error'] = repr(error)
        raise
    finally:
        (output / 'result.json').write_text(json.dumps(record, indent=1, default=str))
    text = json.dumps(record['result'], default=str)
    stdout = record['result']
    found = None
    for value in _strings(stdout):
        if 'LAYOUT-RESULT ' in value:
            found = value.split('LAYOUT-RESULT ', 1)[1].strip()
    if found is None:
        print(text[-4000:])
        raise SystemExit('no LAYOUT-RESULT line in the worker output')
    summary = json.loads(found)
    (output / 'gpu.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary['counts']), summary.get('device'))
    for r in summary['results']:
        if r['status'] != 'passed':
            print(r['case'], r['status'], (r.get('problems') or [r.get('error')])[:3])


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
