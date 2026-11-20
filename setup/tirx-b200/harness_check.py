"""Model-accessible CPU checks. Run inside the disposable episode container."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import traceback

from factory_contract import load_kernel, validate
from checker_compat import CheckerUnsupportedError, normalize_for_checks, checked_loop_form



def diagnostic(result):
    """Small, stable status ahead of full findings so truncation keeps the cause."""
    report = result.get('report', {})
    verdict = report.get('verdict')
    if 'error' in result:
        kind = result.get('failure_kind', 'checker_execution')
    elif verdict == 'incomplete':
        kind = 'checker_unsupported'
    elif verdict in ('error', 'review'):
        findings = report.get('findings', [])
        def defect(f):
            if f.get('kind') == 'data_race':
                return True
            # The native engine reports instruction-level faults under the
            # same umbrella as infrastructure errors. Require both a specific
            # execution witness and its matching emitted PTX memory operation.
            op = f.get('details', {}).get('operation', {}).get('source', {}).get('op_name', '')
            m = re.fullmatch(r'warp \d+ failed: kernel:\d+/warp:\d+/seq:\d+/source:op:\d+/loops:\[[^\]]*\] kind:(load|store) active_mask:0x[0-9a-fA-F]+: \1 requires [1-9]\d*-byte alignment on lane \d+', f.get('message', ''))
            return bool(f.get('kind') == 'engine_error' and m and
                        op.startswith('tirx.ptx.' + ('ld' if m[1] == 'load' else 'st')))
        kind = ('checker_execution' if any(f.get('kind') == 'engine_error' for f in findings)
                and not any(defect(f) for f in findings) else 'checker_findings')
    elif verdict not in (None, 'clean'):
        kind = 'checker_execution'
    elif report.get('ok') is False:
        kind = 'compile_error' if result['tool'] == 'dump' else 'numerical_mismatch'
    else:
        kind = None
    hints = {
        'source_contract': 'Check the export/import interface in /opt/factory_contract.py; this has not reached GPU evaluation.',
        'trace_error': 'Fix the reported Python/DSL API or launch-shape error, then rerun probe.',
        'compile_error': 'Inspect the compiler error and original source; successful tracing alone is insufficient.',
        'checker_unsupported': 'CPU analysis is incomplete, not proof of a bad numerical result. Inspect the unsupported operation; use a supported equivalent or report the coverage gap. Do not bypass checking.',
        'checker_findings': 'Inspect the finding and source sites; repair the reported synchronization or memory hazard and rerun this checker.',
        'checker_execution': 'Analysis did not establish a clean result. Inspect the engine error and failing operation; do not treat this as numerical correctness.',
        'numerical_mismatch': 'Compare the reported indices and values with the intended layout. Reduce the failing mapping to a small probe before rewriting the whole kernel.',
    }
    return {'status': 'passed' if kind is None else ('unsupported' if kind == 'checker_unsupported' else 'failed'),
            'stage': result.get('stage', result['tool']), 'failure_kind': kind,
            'next_step': hints.get(kind, 'This CPU result is not full GPU correctness; use evaluate on the actual task candidate.')}


def check(path, mode):
    if mode == 'probe':
        steps = {}
        for name in ('dump', 'synccheck', 'racecheck', 'numsim'):
            result = check(path, name)
            steps[name] = result
            if result['status'] != 'passed':
                break
        return {**{k: result[k] for k in ('status', 'stage', 'failure_kind', 'next_step')},
                'source_sha256': result['source_sha256'], 'tool': mode,
                'report': {'ok': all(x['status'] == 'passed' for x in steps.values()),
                           'steps': steps, 'scope': 'CPU compile/checker/numerical probe; no GPU evaluation'}}
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode}
    stage = 'source_contract'
    try:
        attention = os.environ.get('TIRX_TASK') == 'attention'
        validate(source, entry='attention', parameters=('Q','K','V','O')) if attention else validate(source)
        stage = 'trace_error'
        func = load_kernel(path, entry='attention', parameters=('Q','K','V','O')) if attention else load_kernel(path)
        import numpy as np
        import tirx_harness
        inputs = {str(param.name): np.zeros(tuple(int(x) for x in param.shape), dtype='uint16')
                  for param in func.params}
        if mode in ('synccheck', 'racecheck', 'numsim'):
            stage = 'checker_execution'
            analysis_func, refolded = checked_loop_form(path, source, func,
                entry='attention' if attention else 'gemm',
                parameters=('Q','K','V','O') if attention else ('A','B','C'))
            normalized, normalization = normalize_for_checks(analysis_func)
            normalization['verified_refolded_loops'] = refolded
        if mode in ('synccheck', 'racecheck'):
            stage = 'checker_execution'
            report = getattr(tirx_harness, mode)(normalized, inputs).to_dict()
            report['analysis_normalization'] = normalization
        elif mode == 'numsim':
            # One exact, asymmetric permutation case is an API/numerical probe,
            # not a substitute for the independent GPU case suite.
            import ml_dtypes
            stage = 'checker_execution'
            from tirx_harness.numsim import Engine, transpile
            names = [str(p.name) for p in func.params]
            if attention:
                from attention_reference import SIZE, DIM, reference, assess
                a = np.zeros((SIZE,DIM), dtype='float32')
                v = np.broadcast_to(np.arange(SIZE,dtype='float32')[:,None], (SIZE,DIM)).copy()
                values = (a,a,v,np.full((SIZE,DIM),np.nan))
                for name,value in zip(names,values,strict=True):
                    inputs[name] = np.ascontiguousarray(value.astype(ml_dtypes.bfloat16)).view('uint16').reshape(inputs[name].shape)
                result = Engine().run(transpile(normalized),inputs,outputs=[names[-1]])
                actual = np.asarray(result.outputs[names[-1]]).view(ml_dtypes.bfloat16).astype('float32').reshape(SIZE,DIM)
                report = {**assess(actual,reference(a,a,v)), 'case':'uniform_window_boundary',
                          'analysis_normalization':normalization}
            else:
                size = int(np.sqrt(inputs[names[0]].size))
                a = ((np.arange(size*size).reshape(size,size) % 31)-15).astype('float32') / 8
                b = np.eye(size, dtype='float32')[:, np.roll(np.arange(size), 7)]
                for name, value in zip(names, (a, b, np.full((size,size), np.nan)), strict=True):
                    inputs[name] = np.ascontiguousarray(value.astype(ml_dtypes.bfloat16)).view('uint16').reshape(inputs[name].shape)
                result = Engine().run(transpile(normalized), inputs, outputs=[names[2]])
                output = np.asarray(result.outputs[names[2]])
                actual = output.view(ml_dtypes.bfloat16).astype('float32').reshape(size,size)
                expected = a @ b.T
                mismatch = ~np.isfinite(actual) | (actual != expected)
                report = {'ok': bool(np.array_equal(actual, expected)),
                          'case': 'asymmetric_permutation', 'shape': [size]*3,
                          'finite_complete': bool(np.isfinite(actual).all()),
                          'analysis_normalization': normalization,
                          'failed_elements': int(mismatch.sum()),
                          'mismatch_examples': [{'index': [int(i), int(j)],
                              'actual': float(actual[i,j]) if np.isfinite(actual[i,j]) else str(actual[i,j]),
                              'expected': float(expected[i,j])} for i,j in np.argwhere(mismatch)[:5]],
                          'max_abs_error': float(np.nanmax(np.abs(actual - expected)))}
        else:
            stage = 'compile_error'
            import tvm_tirx as tvm
            import tvm_tirx.tirx
            from tirx_harness.dump_kernel import dump_module
            target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
            executable = tvm.compile(tvm.IRModule({'main': func}), target=target)
            dump = dump_module(executable, ptx=True, sass=False, arch='sm_100a')
            for name in ('cuda', 'ptx'):
                Path('/workspace/kernel.' + name).write_text(str(getattr(dump, name)))
            report = {'ok': dump.ok, 'errors': dump.errors,
                      'cuda': '/workspace/kernel.cuda', 'ptx': '/workspace/kernel.ptx',
                      'has_tcgen05_mma': 'tcgen05.mma' in str(dump.ptx)}
        result = {**identity, 'report': report}
        return {**diagnostic(result), **result}
    except Exception as exc:
        result = {**identity, 'stage': stage, 'failure_kind': 'checker_unsupported' if isinstance(exc, CheckerUnsupportedError) else stage,
                  'error': str(exc)[-4000:], 'traceback': traceback.format_exc()[-5000:]}
        # Native NumSim exposes unsupported semantics as a typed exception.
        from tirx_harness.numsim import UnsupportedTIRxError
        if isinstance(exc, UnsupportedTIRxError):
            result['failure_kind'] = 'checker_unsupported'
        return {**result, **diagnostic(result)}


# A kernel whose threads all write every output can make racecheck emit hundreds of thousands of
# findings; serializing them can exhaust the sandbox's memory. Reports keep the first ones.
FINDINGS_KEPT = 50


def cap_findings(report):
    """Keep the first FINDINGS_KEPT findings in checker order; record the total. Nothing else changes."""
    if isinstance(report, dict) and isinstance(report.get('findings'), list):
        total = len(report['findings'])
        report['findings'] = report['findings'][:FINDINGS_KEPT]
        report['findings_total'] = total
        report['findings_truncated'] = total > FINDINGS_KEPT
    return report


def main(argv=None, workspace=Path('/workspace'), stdout=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['probe', 'synccheck', 'racecheck', 'dump', 'numsim'])
    parser.add_argument('path', nargs='?', default='/workspace/kernel.py')
    options = parser.parse_args(argv)
    result = check(options.path, options.mode)
    # Both the saved reports and the printed result carry the capped findings, compactly.
    cap_findings(result.get('report'))
    for step in (result.get('report') or {}).get('steps', {}).values():
        cap_findings(step.get('report'))
    artifact = str(workspace / (options.mode + '-report.json'))
    serialized = json.dumps(result, separators=(',', ':'))
    Path(artifact).write_text(serialized)
    history = workspace / 'harness-reports'
    history.mkdir(exist_ok=True)
    archived = history / (options.mode + '-' + result['source_sha256'] + '.json')
    archived.write_text(serialized)
    if 'report' in result and options.mode in ('synccheck', 'racecheck'):
        result['report'] = {k: result['report'][k] for k in ('verdict', 'findings', 'findings_total', 'findings_truncated',
                                                              'summary', 'analysis_normalization') if k in result['report']}
    result['full_report'] = artifact
    result['archived_report'] = str(archived)
    print(json.dumps(result, separators=(',', ':')), file=stdout)
    report = result.get('report', {})
    failed = 'error' in result or (report.get('verdict', 'clean') != 'clean') or report.get('ok') is False
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
