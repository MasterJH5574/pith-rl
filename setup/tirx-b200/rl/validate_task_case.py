"""Validate run_kernel's --task-case, --save-only and bfloat16 .npz inputs on the real B200 judge
(operator diagnostic, not grading): 9 GPU tool requests, sent one at a time as an episode's tool sends
them. results.json has each case's output, lease and verdict; exit status 1 when any is not as expected.

  - the silu_and_mul, gemm, gemv_decode (the largest inputs, 128 MB) and gdn_verify (the largest outputs,
    66 MB) controls on their task case: MATCH, and with --bench also timed;
  - the silu_and_mul control changed to store one word twice: MISMATCH, on exactly columns 6 and 7 of
    every 8, with a saved slice of the output;
  - a kernel without the task's parameters: refused before the GPU is taken;
  - a |V2 bfloat16 array from a .npz: the elements the kernel leaves alone keep its values;
  - an ordinary run: no case files in its request, as before.
The lease each request held is in results.json; a --task-case run should hold it about as long as an
ordinary run of the same kernel plus the copies of its buffers, since the case is made and compared off it.

usage: TIRX_KCORAL_URL=... validate_task_case.py <output_dir>
"""
import argparse
import asyncio
import io
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent import gpu_run  # noqa: E402
from examples.tirx_agent.task_registry import controls  # noqa: E402

SAMPLES = REPO / 'examples/tirx_agent/testdata/run_kernel'
MISMATCH = ': MISMATCH'


async def request(output, results, name, task, source, argv, expect, inputs=None):
    """One request of a fresh runner; ``expect(text, envelope, saved)`` decides, its docstring says what."""
    import numpy as np
    directory = output / name
    runner = gpu_run.GpuRunner(os.environ['TIRX_KCORAL_URL'], directory, task=task)
    path, npz = '/workspace/k.py', '/workspace/x.npz'
    files = {path: source.encode(), **({npz: inputs} if inputs else {})}
    result, writes = await runner._run([path, *argv, *(['--inputs', npz] if inputs else [])], files, path,
                                  npz if inputs else None, gpu_run.RUN_KERNEL.DEFAULT_SAVE)
    record = next(directory.glob('gpu-run-*.json'), None)  # none: refused before a request
    record = json.loads(record.read_text()) if record else {}
    envelope, service = record.get('envelope') or {}, record.get('service') or {}
    saved = {}
    for write in writes:
        with np.load(io.BytesIO(write['data'])) as archive:
            saved = {key: archive[key] for key in archive.files}
    try:
        ok, raised = bool(expect(result['output'], envelope, saved)), None
    except Exception as error:  # e.g. an array or a field the reply lacks: this case fails, the rest still run
        ok, raised = False, f'{type(error).__name__}: {error}'
    marks = envelope.get('case_marks')
    results.append({'case': name, 'ok': ok, 'expected': expect.__doc__, 'raised': raised,
                    'exit_code': result['exit_code'],
                    'output': result['output'], 'saved': {k: list(v.shape) for k, v in saved.items()},
                    'ready_seconds': (envelope.get('ready') or {}).get('seconds'),
                    'phases': (envelope.get('marks') or {}).get('phases'),
                    'compare_seconds': round(marks[1] - marks[0], 2) if marks else None,
                    'lease_held_ms': service.get('lease_held_ms')})
    print('PASS' if ok else 'FAIL', name, 'lease', service.get('lease_held_ms'), 'ms\n' + result['output'], flush=True)


async def main():
    import ml_dtypes
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    output = Path(parser.parse_args().output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    kernels = {task: Path(controls()[task]).read_text() for task in ('silu_and_mul', 'gemm', 'gemv_decode', 'gdn_verify')}
    silu = kernels['silu_and_mul']

    def match(text, envelope, saved):
        """the task case says MATCH; the comparison ran after the lease"""
        return ': MATCH' in text and MISMATCH not in text and envelope['case']['exit_code'] == 0

    def benched(text, envelope, saved):
        """MATCH, and a bench line"""
        return match(text, envelope, saved) and 'bench: ' in text

    def mismatch(text, envelope, saved):
        """MISMATCH on every row and columns 6-7 of every 8, a sample of 8, and the saved slice alone"""
        return (MISMATCH in text and 'axis 0: at 768 of 768 indices: 0-767' in text
                and 'at 2048 of 8192 indices: 6-7, 14-15, ' in text and text.count(': actual ') == 8
                and list(saved) == ['head'] and saved['head'].shape == (2, 16))

    def refused(text, envelope, saved):
        """refused with the task's parameters listed; nothing launched"""
        return "does not have the task's parameters" in text and 'ran ' not in text

    def kept(text, envelope, saved):
        """rows 4 to 7 of Y, which the kernel leaves alone, keep the .npz's bfloat16 values"""
        return (saved['Y'][4:] == np.float32(1.5)).all() and (saved['Y'][:4] == 3).all()

    def ordinary(text, envelope, saved):
        """ran once, no comparison, no case files"""
        return 'ran silu_and_mul once' in text and 'task case' not in text and 'case' not in envelope

    for task, source in kernels.items():
        await request(output, results, f'control-{task}', task, source, ['--task-case'], match)
    await request(output, results, 'control-bench', 'silu_and_mul', silu, ['--task-case', '--bench'], benched)
    wrong = silu.replace('out[2], out[3])', 'out[2], out[2])')
    assert wrong != silu
    await request(output, results, 'wrong', 'silu_and_mul', wrong, ['--task-case', '--save-only', 'head=Y[:2, :16]'], mismatch)
    await request(output, results, 'other-parameters', 'silu_and_mul', (SAMPLES / 'affine.py').read_text(),
                  ['--task-case'], refused)
    half = (SAMPLES / 'to_bf16.py').read_text().replace('(4, 16)', '(8, 16)')
    buffer = io.BytesIO()
    np.savez(buffer, X=np.full((8, 16), 3, 'float32'), Y=np.full((8, 16), 1.5, ml_dtypes.bfloat16))
    await request(output, results, 'bf16-npz', None, half, [], kept, buffer.getvalue())
    await request(output, results, 'ordinary', 'silu_and_mul', silu, [], ordinary)
    failed = [case['case'] for case in results if not case['ok']]
    (output / 'results.json').write_text(json.dumps({'passed': not failed, 'failed': failed, 'cases': results}, indent=2) + '\n')
    print(json.dumps({'passed': not failed, 'failed': failed}))
    sys.exit(bool(failed))


if __name__ == '__main__':
    asyncio.run(main())
