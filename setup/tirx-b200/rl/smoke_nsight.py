"""The profilers end to end, as an episode uses them: an Enroot tool sandbox seeded with the GPU tools,
gpu_run's RunnerEnvironment and the judge. Each case is a run_command a model would type, sent one
at a time; the GPU side is the remote_runner.py of this checkout (uploaded with every request).

KERNELS is a directory of kernel files copied into /workspace/k (for example a TMA/tcgen05 GEMM as
mlp.py with entry gemm_mlp, and kernel.py, the same file under the name the bench script imports).
CASES (optional) names the cases to run. The judge requests use their own client name and the
kcoral slots under TIRX_RL_RUNTIME. Writes results.json (each case's command, exit code, seconds,
output) and exits non-zero when a case does not behave as expected.
usage (in a CPU step of an sbatch allocation, with TIRX_KCORAL_URL): smoke_nsight.py EXECUTOR_JSON KERNELS OUTPUT [CASES]
"""
import asyncio
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent import gpu_run, run_tool  # noqa: E402
from examples.tirx_agent.enroot_environment import EnrootEnvironment  # noqa: E402

T = '/workspace/.tirx/'
RK = f'python {T}run_kernel.py'
BENCH = '''import sys; sys.path.insert(0, "/work")
import torch
import kernel as K
ex = K.gemm_mlp.compile()
A = torch.randn(256, 4096, dtype=torch.bfloat16, device="cuda")
B = torch.randn(8192, 4096, dtype=torch.bfloat16, device="cuda")
C = torch.empty(256, 8192, dtype=torch.bfloat16, device="cuda")
for _ in range(3):
    ex.mod(A, B, C)
torch.cuda.synchronize()
print("ok", C.float().abs().sum().item())'''
# (name, command, expected exit code or None, substrings the output must contain, substrings it must not)
CASES = [
    ('run-kernel-profile', f'{RK} /workspace/k/mlp.py --fill 1 --profile', 0,
     ['profile: duration', 'profile: SM throughput %'], ['unavailable']),
    ('ncu-run-kernel', f'python {T}kcoral_ncu.py -o /workspace/prof/mlp.ncu-rep -f -- {RK} /workspace/k/mlp.py --fill 1',
     0, ['summary of the report', 'gemm_mlp_kernel grid', 'duration', 'achieved occupancy',
         'report saved to /workspace/prof/mlp.ncu-rep', 'text form saved to /workspace/prof/mlp.ncu-rep.txt'],
     ['nan', 'LaunchFailed']),
    ('ncu-run-kernel-cd-tail', f'cd /workspace/k && python {T}kcoral_ncu.py -o /workspace/prof/fp8.ncu-rep -f '
     f'--section SpeedOfLight --section Occupancy --section LaunchStats -- {RK} fp8.py --fill 1 2>&1 | tail -n 12', 0,
     ['fp8_blockwise_gemm_kernel grid', 'duration', 'report saved to /workspace/prof/fp8.ncu-rep'],
     ['nan', 'LaunchFailed']),
    ('ncu-script-heredoc', f"cat > /workspace/k/bench.py <<'EOF'\n{BENCH}\nEOF\n"
     f'python {T}kcoral_ncu.py --send /workspace/k/kernel.py --send /workspace/k/bench.py '
     '-o /workspace/prof/bench.ncu-rep -f -k gemm_mlp -c 1 -- python bench.py', 0,
     ['-k gemm_mlp matches kernels whose name starts with gemm_mlp', 'gemm_mlp_kernel grid', 'ok '],
     ['nan', 'LaunchFailed', 'No kernels were profiled']),
    ('ncu-nested-options', f'python {T}kcoral_ncu.py --send /workspace/k/kernel.py --send /workspace/k/bench.py '
     '-o /workspace/prof/nested.ncu-rep -f -- ncu --section SpeedOfLight -k regex:gemm --launch-count 1 python bench.py',
     0, ["options after '--' were applied", 'gemm_mlp_kernel grid', 'duration'], ['nan', 'LaunchFailed']),
    ('ncu-set-full', f'python {T}kcoral_ncu.py -o /workspace/prof/full.ncu-rep -f --set full -- '
     f'{RK} /workspace/k/mlp.py --fill 1', 0, ['gemm_mlp_kernel grid', 'report saved'], ['nan', 'LaunchFailed']),
    ('ncu-local-import', 'ncu --import /workspace/prof/mlp.ncu-rep --page details | head -n 20', 0,
     ['gemm_mlp_kernel', 'Duration'], []),
    ('nsys-run-kernel', f'python {T}kcoral_nsys.py -o /workspace/prof/mlp.nsys-rep -f -- {RK} /workspace/k/mlp.py --fill 1',
     0, ['summary of the report', 'gemm_mlp_kernel', 'report saved to /workspace/prof/mlp.nsys-rep'], []),
    ('nsys-bare-script', f'python {T}kcoral_nsys.py --send /workspace/k/kernel.py --send /workspace/k/bench.py '
     '-o /workspace/prof/bench.nsys-rep -f -- bench.py', 0, ['gemm_mlp_kernel', 'ok ', 'report saved'],
     ['Not executable']),
    ('python-cd-chain', f"cd /workspace/k && python {T}kcoral_python.py -- -c 'import torch; "
     "print(torch.cuda.get_device_name(0))' 2>&1 | head -n 3", 0, ['B200'], []),
    # GPU tools inside arbitrary commands (the request channel): the shapes the traces refused.
    ('channel-pipe-grep', f"python {T}kcoral_python.py -- -c 'print(41 + 1)' | grep -x 42", 0, ['42'],
     ['Run it as', 'GPU runs used']),
    ('channel-trace-nsys', f'cd /workspace && python {T}kcoral_nsys.py --send /workspace/k/kernel.py '
     '--send /workspace/k/bench.py -o /workspace/prof/t.nsys-rep -f -- bench.py | tail -15 && ls /workspace/prof',
     0, ['gemm_mlp_kernel', 'report saved to /workspace/prof/t.nsys-rep', 't.nsys-rep.txt'], ['Run it as']),
    ('channel-loop', 'for f in mlp fp8; do python /workspace/.tirx/run_kernel.py /workspace/k/$f.py --fill 1 '
     '2>&1 | head -n 2; done', 0, ['ran gemm_mlp once on NVIDIA B200', 'ran fp8_blockwise_gemm once on NVIDIA B200'],
     ['Run it as']),
    ('channel-script', "printf '%s\\n' 'cd /workspace/k' 'python ../.tirx/kcoral_ncu.py -o /workspace/prof/s.ncu-rep -f "
     "--section SpeedOfLight -- python /workspace/.tirx/run_kernel.py mlp.py --fill 1 > /workspace/prof/s.out 2>&1' "
     "> /workspace/s.sh && bash /workspace/s.sh; grep -c 'gemm_mlp_kernel grid' /workspace/prof/s.out", 0, ['1'],
     ['Run it as']),
]

# Replay variants of one capture, run only when named: what each returns, with no expectation.
NCU_MLP = f'python {T}kcoral_ncu.py -o /workspace/prof/diag.ncu-rep -f'
DIAGNOSTICS = [
    ('diag-kernel-replay', f'{NCU_MLP} -- {RK} /workspace/k/mlp.py --fill 1', None, [], []),
    ('diag-application-replay', f'{NCU_MLP} --replay-mode application -- {RK} /workspace/k/mlp.py --fill 1', None, [], []),
    ('diag-no-cache-clock-control', f'{NCU_MLP} --cache-control none --clock-control none -- '
     f'{RK} /workspace/k/mlp.py --fill 1', None, [], []),
    ('diag-fp8-kernel-replay', f'{NCU_MLP} -- {RK} /workspace/k/fp8.py --fill 1', None, [], []),
    # The launch shim's effect and cost (measure_launch_shim.py in KERNELS): per kernel, captures with
    # and without it, plain runs under it or not, and its build time; then whole kcoral_ncu requests.
    *[(f'diag-measure-{name}', f'python {T}kcoral_python.py --send /workspace/k/measure_launch_shim.py '
       f'--send /workspace/k/{name}.py -- measure_launch_shim.py {name}.py 3', None, [], [])
      for name in ('affine', 'reverse', 'fragment', 'mlp', 'fp8')],
    # The large kernels' duration with ncu's cache flush and clock lock off, to set beside the
    # runner's own timer (run_kernel --bench) on the same launch.
    *[(f'diag-free-clock-{name}', f'python {T}kcoral_ncu.py -o /workspace/prof/free-{name}.ncu-rep -f '
       '--cache-control none --clock-control none --section SpeedOfLight -- '
       f'{RK} /workspace/k/{name}.py --fill 1', None, [], []) for name in ('mlp', 'fp8')],
    *[(f'diag-overhead-{index}', f'python {T}kcoral_ncu.py -o /workspace/prof/o{index}.ncu-rep -f --section SpeedOfLight '
       f'--section Occupancy --section LaunchStats -- {RK} /workspace/k/affine.py --fill 1', None, [], [])
      for index in range(3)],
]
MAX_WAITING = 2    # judge requests already waiting before this one is sent
GAP_SECONDS = 30   # between judge requests
IDLE_WAIT = 120    # seconds to wait for a judge with no request in progress before sending


def judge_load():
    """The judge's /health load (requests_in_progress, requests_waiting), or None."""
    import urllib.request
    try:
        with urllib.request.urlopen(os.environ['TIRX_KCORAL_URL'] + '/health', timeout=10) as response:
            return json.load(response).get('load')
    except Exception as error:  # informational; the request itself reports a dead judge
        return {'error': str(error)}


async def main():
    executor, kernels, output = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3]).resolve()
    wanted = set(sys.argv[4].split(',')) if len(sys.argv) > 4 else None
    output.mkdir(parents=True, exist_ok=True)
    executor['state_directory'] = str(output / 'workers')
    executor['numsim_prebuilt'] = False  # no NumSim here; the layer is node-local to the rollout nodes
    executor.pop('numsim_layer', None)
    executor['gate_files'] = {}  # the image's own gate files: no CPU gate runs here
    if os.environ.get('SMOKE_ROOTFS'):
        for task in executor['tasks'].values():
            task['rootfs'] = os.environ['SMOKE_ROOTFS']
            task.pop('node', None)
    gpu_run.KCORAL_HEADERS = {'X-KCoral-Client': os.environ.get('SMOKE_CLIENT', 'tirx-nsight-check')}
    image = executor['tasks']['gemm']['source_image']
    results, failed = [], []
    async with EnrootEnvironment(image, task='gemm', runtime=executor, log_dir=output / 'commands',
                                 memory='16g', workspace_size='4g', command_timeout=600) as env:
        await run_tool.seed(env)
        for path in sorted(kernels.iterdir()):
            if path.is_file():
                error = await gpu_run.write_back(env, '/workspace/k/' + path.name, path.read_bytes(), True)
                assert error is None, error
        gpu = gpu_run.RunnerEnvironment(env, gpu_run.GpuRunner(os.environ['TIRX_KCORAL_URL'], output / 'gpu-runs'))
        for name, command, code, present, absent in CASES + DIAGNOSTICS:
            if (wanted and name not in wanted) or (not wanted and name.startswith('diag-')):
                continue
            judged = '.tirx/' in command
            load = await asyncio.to_thread(judge_load) if judged else None
            idle_wait = time.monotonic() + IDLE_WAIT
            while judged and load and (load.get('requests_waiting', 0) > MAX_WAITING
                                       or (load.get('requests_in_progress', 0) > 0 and time.monotonic() < idle_wait)):
                print(f'judge busy {load}; pausing', flush=True)  # leave a gap for other validation clients
                await asyncio.sleep(10)
                load = await asyncio.to_thread(judge_load)
            runs = set((output / 'gpu-runs').glob('*.json')) if (output / 'gpu-runs').is_dir() else set()
            started = time.monotonic()
            result = await gpu.run(command)
            seconds = round(time.monotonic() - started, 1)
            text = result['output']
            ok = ((code is None or result['exit_code'] == code) and not result['timed_out']
                  and all(s in text for s in present) and not any(s in text for s in absent))
            records = []
            for path in sorted(set((output / 'gpu-runs').glob('*.json')) - runs) if (output / 'gpu-runs').is_dir() else []:
                record = json.loads(path.read_text())
                service = record.get('service') or {}
                records.append({'file': path.name, 'request_id': service.get('request_id'),
                                'status': service.get('status'), 'elapsed_ms': service.get('elapsed_ms'),
                                'lease_held_ms': service.get('lease_held_ms'), 'error': record.get('infrastructure_error'),
                                'launch_shim': (record.get('outcome') or {}).get('launch_shim'),
                                'launch_shim_seconds': (record.get('outcome') or {}).get('launch_shim_seconds')})
            results.append({'name': name, 'command': command, 'exit_code': result['exit_code'], 'seconds': seconds,
                            'ok': ok, 'judge_load_before': load, 'requests': records, 'output': text})
            print(f'    requests {records} load before {load}', flush=True)
            if any(r['status'] not in ('COMPLETED', None) or r['error'] for r in records):
                print(f'judge error in {name}; stopping', flush=True)
                failed.append(name)
                break
            if records:
                await asyncio.sleep(GAP_SECONDS)  # the arms' evaluations get their turn
            print(f"{'ok  ' if ok else 'FAIL'} {name} exit={result['exit_code']} {seconds}s", flush=True)
            print('    ' + text[-3000:].replace('\n', '\n    '), flush=True)
            if not ok:
                failed.append(name)
            (output / 'results.json').write_text(json.dumps(results, indent=1))
        await env.snapshot(output / 'workspace.tar')  # the returned reports and their text forms
    print('failed:', failed or 'none')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
