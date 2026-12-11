"""Build, run and check the layout probes.

usage: python run_probes.py MODE OUTPUT.json [CASE-SUBSTRING ...]
  MODE compile: trace and compile every kernel for sm_100a (no execution);
  MODE gpu:     compile and run each case on cuda:0 and check its outputs;
  MODE numsim:  run each case in the TIRx-harness NumSim CPU simulator and check its outputs.
The directory holding this file must also hold ptx_layouts.py, cases.py and kernels.py (or have
them importable). Every case's problems list is empty when the hardware (or NumSim) agrees with
ptx_layouts.py; outputs of small cases are kept in the result for inspection.
"""
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases as C  # noqa: E402

KEEP_WORDS = 1024


def build(case, cache):
    import kernels
    key = (case.builder, case.args)
    if key not in cache:
        cache[key] = getattr(kernels, case.builder)(*case.args)
    return cache[key]


def main(mode, output, selectors):
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    dev = tvm.cuda(0) if mode == 'gpu' else None
    results, kernels, compiled = [], {}, {}
    started = time.time()
    for case in C.all_cases():
        if selectors and not any(s in case.name for s in selectors):
            continue
        record = {'case': case.name, 'covers': list(case.covers)}
        t0 = time.time()
        try:
            kernel = build(case, kernels)
            func = kernel.func
            names = [str(p.name) for p in func.params]
            key = (case.builder, case.args)
            if mode in ('compile', 'gpu') and key not in compiled:
                compiled[key] = tvm.compile(tvm.IRModule({'main': func}), target=target)
            if mode == 'compile':
                record['status'] = 'compiled'
            else:
                if mode == 'gpu':
                    arrays = []
                    for name in names:
                        words = case.inputs.get(name)
                        array = tvm.runtime.empty((len(words) if words is not None else case.outputs[name],),
                                                  'uint32', dev)
                        array.copyfrom(np.ascontiguousarray(words if words is not None
                                                            else np.zeros(case.outputs[name], np.uint32)))
                        arrays.append(array)
                    compiled[key](*arrays)
                    dev.sync()
                    outputs = {name: arrays[i].numpy() for i, name in enumerate(names) if name in case.outputs}
                else:
                    from tirx_harness.numsim import Engine, transpile
                    inputs = {name: np.ascontiguousarray(case.inputs[name] if name in case.inputs
                                                         else np.zeros(case.outputs[name], np.uint32))
                              for name in names}
                    run = Engine().run(transpile(func), inputs, outputs=list(case.outputs))
                    outputs = {name: np.asarray(run.outputs[name]).astype(np.uint32).ravel() for name in case.outputs}
                problems = case.check(outputs)
                record['status'] = 'passed' if not problems else 'failed'
                record['problems'] = problems
                record['output_sha256'] = {n: hashlib.sha256(np.ascontiguousarray(o).tobytes()).hexdigest()
                                           for n, o in outputs.items()}
                if problems:
                    record['outputs'] = {n: [int(x) for x in o[:KEEP_WORDS]] for n, o in outputs.items()}
        except Exception as exc:  # recorded per case; the run goes on
            record['status'] = 'error'
            record['error'] = f'{type(exc).__name__}: {exc}'[-3000:]
            record['traceback'] = traceback.format_exc()[-3000:]
        record['seconds'] = round(time.time() - t0, 2)
        results.append(record)
        print(json.dumps({k: record[k] for k in ('case', 'status', 'seconds')}), flush=True)
    summary = {'mode': mode, 'tvm_tirx': tvm.__version__, 'seconds': round(time.time() - started, 1),
               'counts': {s: sum(r['status'] == s for r in results) for s in ('passed', 'failed', 'error', 'compiled')},
               'results': results}
    if dev is not None:
        import torch
        summary['device'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    Path(output).write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary['counts']), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
