"""Operator-only, one time: the MXFP8/NVFP4 CPU oracles against FlashInfer's quantize kernels on the judge.

Sends one kcoral program to the B200 judge: quant_crosscheck.py as a module, run with the oracle
sources (crosscheck(files)); FlashInfer quantizes every oracle case on the GPU and the oracle's own
assess() must accept every result (details in quant_crosscheck.py). Grades nothing and changes
nothing; it holds the GPU lease for one request (FlashInfer may JIT-compile its kernels first).

usage (through with_kcoral_tunnel.sh; see crosscheck_quant_oracles.sh): crosscheck_quant_oracles.py OUTPUT_DIR
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'setup/tirx-b200'
sys.path.insert(0, str(ROOT))
from examples.tirx_agent.kcoral_evaluator import KCORAL_HEADERS, check_judge, execute_or_busy, kcoral_slot  # noqa: E402
from examples.tirx_agent.task_registry import get_task  # noqa: E402
from kcoral.client import Client, Program  # noqa: E402


def oracle_files():
    """The oracle sources both tasks' judge workers use, by file name (trusted_files minus nothing)."""
    names = {}
    for task in ('mxfp8_quantize', 'nvfp4_quantize'):
        for name in get_task(task).trusted_files:
            names[name] = (BASE / name).read_text()
    return names


def program(files):
    p = Program()
    m = p.upload(kind='module', source=(BASE / 'quant_crosscheck.py').read_text())
    p.return_(key='crosscheck', value=p.run(fn=p.get_function(module=m, name='crosscheck'), args=[files]))
    return p


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    p = program(oracle_files())
    (output / 'request.json').write_text(json.dumps(p.instructions, indent=2))
    record = {}
    try:
        with kcoral_slot(kind='other'), Client(os.environ['TIRX_KCORAL_URL'], headers=KCORAL_HEADERS) as client:
            record['health'] = check_judge(client)
            result = execute_or_busy(client, p, timeout_seconds=1800)
            record['result'] = asdict(result)
    finally:
        (output / 'result.json').write_text(json.dumps(record, indent=2, default=str))
    if result.status != 'COMPLETED':
        raise SystemExit(f'Cross-check did not complete: {result.error}')
    report = result.results['crosscheck']
    (output / 'crosscheck.json').write_text(json.dumps(report, indent=2))
    for task, entry in report['tasks'].items():
        failed = [f"{r['case']}@{r['seed']}" for r in entry['cases'] if not r['ok']]
        print(f"{task}: {entry['total_cases'] - len(failed)}/{entry['total_cases']} accepted by the oracle, "
              f"{entry['exact_cases']} byte-exact; failed: {failed or 'none'}", flush=True)
    print('flashinfer', report['flashinfer_version'], 'on', report['device'])
    if not report['passed']:
        raise SystemExit('FlashInfer disagrees with an oracle; see crosscheck.json before using these tasks')


if __name__ == '__main__':
    main()
