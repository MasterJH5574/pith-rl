"""Validate the per-launch deadline on the real B200 judge (operator diagnostic, not grading).

The staged measure gives each test launch of bytes not yet measured correct a deadline
(kcoral_evaluator.LAUNCH_DEADLINE_SECONDS, 10 s; staged_measure.launch), and run_kernel's GPU run gives its
checked launch one (remote_runner.RUN_LAUNCH_DEADLINE_SECONDS, 10 s). A breach ends the measure at once;
the judge then runs a GPU check (remote_executor._gpu_canary), and the client grades two attempts that
each breached on a GPU that passed it as kernel_timeout. Each case below states what it must show; results.json
has every case's evidence and verdict, and the exit status is 1 when any case is not as expected.

  (a) correct kernels pass with no breach: every active task's control, and the slowest correct kernel
      of each task recorded in the 128K runs (judge-timeout study), each in a fresh evaluator (so a cold
      build, module load and first launch); then the first control again in the same evaluator (proven
      bytes: no deadline in the request, as before this change).
  (b) kernels that never finish are stopped at the deadline: the four recorded kernel_timeout kernels and
      silu_hang (rl/launch_deadline), each kernel_timeout with limit_kind kernel_deadline in two judge
      requests, each a breach after 10-11 s with the GPU check passed and the lease held well under the
      old ~92 s; then silu_hang --hang-repeats more times (default 5), to measure how often the
      deadline's verdict agrees.
  (c) slow but correct kernels near the limit (silu_delay_{2,5,8}s: a busy wait of %globaltimer
      nanoseconds in every test launch)
      pass, with launch spans showing the wait; silu_delay_15s is stopped at the deadline.
  (d) run_kernel: the silu control as a plain run and with --bench; silu_delay_5s with --fill nan
      (a 5 s launch) finishes; silu_hang and silu_delay_15s with --fill nan stop at the deadline with
      the run's usual time-limit line.
  (e) a breach whose GPU check fails is never graded: silu_hang with the uploaded executor's canary made
      to report a wrong result (this client only); kernel_deadline, ungraded, after three requests.
      The same copy renames the executor's unhealthy marker to a validation-only file, so the shared
      marker other clients' GPU runs read is never written.

--build-only runs our sandboxed build of every evaluated kernel (compile, no judge request) and checks
that each one compiles; run it first on a CPU node. --only a,c limits the cases.

usage: validate_launch_deadline.py <output_dir> [--build-only] [--only a,b,c,d,e] [--hang-repeats 5]
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent import gpu_run  # noqa: E402
from examples.tirx_agent.environment import sandbox_runtime  # noqa: E402
from examples.tirx_agent.kcoral_evaluator import (EvaluationInfrastructureError, KcoralEvaluator,  # noqa: E402
                                                  LAUNCH_DEADLINE_SECONDS)
from examples.tirx_agent.performance_reward import failure_credit  # noqa: E402
from examples.tirx_agent.task_registry import controls, get_task  # noqa: E402

KERNELS = REPO / 'setup/tirx-b200/rl/launch_deadline'
RUNS = '/mnt/weka/shrd/ci/haok/pith-rl'
# The four kernels the 128K runs graded kernel_timeout (judge-timeout/REPORT.md section 2.2): each
# reached the 90 s CPU limit in candidate_run case 1 in both of its attempts.
RECORDED_HANGS = [
    ('gemm_mlp', 'image-v12p-checkout/workspace/rollout-bench/5412709.2028-v12p-p-lc128-gemm_mlp/'
                 'train/group-0-episode-4/evaluations/gpu/evaluation-011.py'),
    ('gemm_mlp', 'image-v12p-checkout/workspace/rollout-bench/5420118.1-v12p-pc-lc128-gemm_mlp/'
                 'train/group-0-episode-13/evaluations/gpu/evaluation-001.py'),
    ('gemm_swiglu', 'image-v12p-checkout/workspace/rollout-bench/5427696.271-v12p-pc-lc128-gemm_swiglu/'
                    'train/group-0-episode-11/evaluations/gpu/evaluation-005.py'),
    ('gemm_swiglu', 'image-v12q-checkout/workspace/rollout-bench/5434502.276-v12q-qc-lc128-gemm_swiglu/'
                    'train/group-0-episode-9/evaluations/gpu/evaluation-001.py'),
]
# Per task, the correct kernel with the slowest timed launch in the same runs (replay.py; ms per launch).
RECORDED_SLOWEST = [
    ('fp8_blockwise_gemm', 'image-v12o-checkout/workspace/rollout-bench/5412709.494-v12o-o-lc128-fp8_blockwise_gemm/'
                           'train/group-0-episode-16/evaluations/gpu/evaluation-005.py', 2.917),
    ('gemm_mlp', 'image-v12q-checkout/workspace/rollout-bench/5444514.1124-v12q-ql-lc128-gemm_mlp/'
                 'train/group-0-episode-3/evaluations/gpu/evaluation-002.py', 35.868),
    ('gemm_swiglu', 'image-v12o-checkout/workspace/rollout-bench/5412709.713-v12o-o-lc128-gemm_swiglu/'
                    'train/group-0-episode-5/evaluations/gpu/evaluation-002.py', 1.896),
    ('gqa_causal_prefill', 'image-v12p-checkout/workspace/rollout-bench/5412709.1169-v12p-pc-lc128-gqa_causal_prefill/'
                           'train/group-0-episode-13/evaluations/gpu/evaluation-003.py', 3.869),
    ('gqa_prefill_d256', 'image-v12q-checkout/workspace/rollout-bench/5434502.1055-v12q-qc-lc128-gqa_prefill_d256/'
                         'train/group-0-episode-16/evaluations/gpu/evaluation-002.py', 2.294),
    ('gqa_window_attention', 'image-v12q-checkout/workspace/rollout-bench/5442944.0-v12q-q-lc128-gqa_window_attention/'
                             'train/group-0-episode-7/evaluations/gpu/evaluation-003.py', 1.435),
    ('grouped_fp8_gemm', 'image-v12q-checkout/workspace/rollout-bench/5444594.356-v12q-ql-lc128-grouped_fp8_gemm/'
                         'train/group-0-episode-11/evaluations/gpu/evaluation-004.py', 31.895),
]
ACTIVE = sorted(name for name in controls() if get_task(name).status == 'active')
# Only this client's copy of the executor: CANARY then prints a wrong result (case e).
CANARY_OK = "'ok' if total == n * (n - 1) else"
CANARY_FORCED = "'forced-failure' if total == n * (n - 1) else"
# ... and its unhealthy marker renamed, so the forced failure never marks the shared judge GPU unhealthy
# for other clients' GPU runs (remote_executor._mark_unhealthy writes this name in the judge's tmp).
UNHEALTHY = "UNHEALTHY = 'tirx-run-gpu-unhealthy.json'"
UNHEALTHY_PRIVATE = "UNHEALTHY = 'tirx-launch-deadline-validation-unhealthy.json'"
TIMEOUT_TEXT = 'run_kernel: the GPU launch was stopped at its time limit; the kernel may not terminate.'


def read(path):
    return Path(path).read_text()


class Results:
    def __init__(self, output):
        self.output, self.cases = output, []

    def add(self, name, ok, expected, observed):
        self.cases.append({'case': name, 'ok': bool(ok), 'expected': expected, 'observed': observed})
        print(('PASS ' if ok else 'FAIL ') + name + ': ' + json.dumps(observed, default=str)[:600], flush=True)
        self.write()

    def write(self):
        summary = {'passed': all(c['ok'] for c in self.cases), 'cases': len(self.cases),
                   'failed': [c['case'] for c in self.cases if not c['ok']], 'results': self.cases}
        (self.output / 'results.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
        return summary


def judge_requests(directory):
    """The judge requests an evaluator directory made (one .service.json each)."""
    return sorted(p.name for p in Path(directory).rglob('*.service.json'))


def lease_held(directory):
    """Seconds of GPU lease each judge request of an evaluator directory held."""
    held = []
    for path in sorted(Path(directory).rglob('*.service.json')):
        result = json.loads(path.read_text()).get('result') or {}
        if isinstance(result.get('lease_held_ms'), (int, float)):
            held.append(round(result['lease_held_ms'] / 1000, 2))
    return held


async def evaluate(directory, task, source, url, runtime, *, evaluator=None, canary_fails=False):
    """(report, evaluator, wall seconds) of one evaluation, resubmitted while the judge is busy."""
    if evaluator is None:
        evaluator = KcoralEvaluator(directory, url=url, task=task, execution_runtime=runtime)
        if canary_fails:
            if evaluator.wrapper.count(CANARY_OK) != 1:
                raise RuntimeError('The executor canary to break was not found')
            if evaluator.wrapper.count(UNHEALTHY) != 1:
                raise RuntimeError('The executor unhealthy marker to rename was not found')
            evaluator.wrapper = evaluator.wrapper.replace(CANARY_OK, CANARY_FORCED).replace(UNHEALTHY, UNHEALTHY_PRIVATE)
    started, deadline = time.monotonic(), time.monotonic() + 1800
    while True:
        try:
            report = await evaluator(source, {'task_id': evaluator.task_id})
            return report, evaluator, round(time.monotonic() - started, 1)
        except EvaluationInfrastructureError as error:
            if 'busy' not in str(error) or time.monotonic() >= deadline:
                raise
            await asyncio.sleep(30)


def evidence(report, directory):
    """The fields a case's verdict reads, and the judge requests and lease holds behind it."""
    spans = report.get('launch_span_ms') or []
    return {'failure_kind': report.get('failure_kind'), 'correct': report.get('correct'),
            'limit_kind': report.get('limit_kind'), 'phase': report.get('phase'),
            'graded': failure_credit(report), 'error': str(report.get('error') or '')[:300],
            'launch_deadline_seconds': report.get('launch_deadline_seconds'),
            'launch_span_ms_max': max(spans) if spans else None, 'launch_span_ms_min': min(spans) if spans else None,
            'launch_spans': len(spans), 'deadline': report.get('deadline'),
            'canary': {k: (report.get('canary') or {}).get(k) for k in ('ok', 'wall_seconds', 'exit_code')}
                      if report.get('canary') else None,
            'kernel_deadline_retries': len(report.get('kernel_deadline_retries') or []),
            'attempts': [{'phase': a.get('phase'), 'failure_kind': a.get('failure_kind'),
                          'deadline': a.get('deadline'), 'canary_ok': (a.get('canary') or {}).get('ok')}
                         for a in report.get('kernel_timeout_attempts') or []],
            'unconfirmed_limits': len(report.get('kernel_phase_limits') or []),
            'latency_ms': report.get('latency_ms'), 'judge_requests': len(judge_requests(directory)),
            'lease_held_seconds': lease_held(directory)}


def passed_without_breach(seen, slowest_ms=1000):
    return (seen['correct'] is True and seen['launch_deadline_seconds'] == LAUNCH_DEADLINE_SECONDS
            and seen['launch_spans'] > 0 and seen['launch_span_ms_max'] < slowest_ms)


def stopped_at_deadline(seen, requests=2):
    def breached(attempt):
        waited = (attempt.get('deadline') or {}).get('waited_seconds') or 0
        return (attempt.get('failure_kind') == 'kernel_deadline' and attempt['deadline'].get('outcome') == 'exceeded'
                and LAUNCH_DEADLINE_SECONDS <= waited < LAUNCH_DEADLINE_SECONDS + 1 and attempt.get('canary_ok') is True)
    return (seen['failure_kind'] == 'kernel_timeout' and seen['limit_kind'] == 'kernel_deadline'
            and seen['graded'] == -1.0 and seen['judge_requests'] == requests
            and len(seen['attempts']) == 2 and all(breached(a) for a in seen['attempts'])
            and all(held < 60 for held in seen['lease_held_seconds']))


async def build_only(output, runtime, url, sources):
    """Our sandboxed build of every evaluated kernel: (name, compiled) without a judge request."""
    results = Results(output)
    for name, task, source in sources:
        directory = output / 'build' / name
        evaluator = KcoralEvaluator(directory, url=url, task=task, execution_runtime=runtime)
        try:
            build = await evaluator._build({**evaluator.files, 'kernel.py': source}, directory / 'build', False)
        except Exception as error:
            results.add(f'build {name}', False, 'compiles', {'raised': f'{type(error).__name__}: {error}'[:800]})
            continue
        report = {} if build['ready'] else json.loads(build.get('stdout') or '{}')
        results.add(f'build {name}', build['ready'], 'compiles',
                    {'exit_code': build['exit_code'], 'failure_kind': report.get('failure_kind'),
                     'error': str(report.get('error') or build.get('stderr') or '')[-800:]})
    return results.write()


async def run_kernel_case(runner, results, name, source, argv, expect):
    """One run_kernel request as the model's GPU tool sends it; ``expect(output, envelope)`` decides."""
    path = '/workspace/k.py'
    before = set(runner.directory.glob('gpu-run-*.json'))
    result, _ = await runner._run([path, *argv], {path: source.encode()}, path, None, gpu_run.DEFAULT_SAVE)
    record = next(iter(sorted(set(runner.directory.glob('gpu-run-*.json')) - before)), None)
    envelope = json.loads(record.read_text()).get('envelope') or {} if record else {}
    service = json.loads(record.read_text()).get('service') or {} if record else {}
    observed = {'exit_code': result['exit_code'], 'output_tail': result['output'][-400:],
                'launch_deadline': envelope.get('launch_deadline'), 'run_exit_code': envelope.get('exit_code'),
                'wall_seconds': envelope.get('wall_seconds'),
                'canary': {k: (envelope.get('canary') or {}).get(k) for k in ('ok', 'wall_seconds')}
                          if envelope.get('canary') else None,
                'lease_held_seconds': round(service['lease_held_ms'] / 1000, 2)
                                      if isinstance(service.get('lease_held_ms'), (int, float)) else None}
    results.add(f'(d) run_kernel {name}', expect(result['output'], envelope), expect.__doc__, observed)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--only', default='a,b,c,d,e')
    parser.add_argument('--hang-repeats', type=int, default=5)
    options = parser.parse_args()
    output = Path(options.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime, url = sandbox_runtime(), os.environ.get('TIRX_KCORAL_URL', 'http://127.0.0.1:18901')
    only = set(options.only.split(','))
    silu = {name: read(KERNELS / f'{name}.py') for name in
            ('silu_hang', 'silu_delay_2s', 'silu_delay_5s', 'silu_delay_8s', 'silu_delay_15s')}
    hangs = [(f'recorded hang {i + 1} {task}', task, read(f'{RUNS}/{path}')) for i, (task, path) in enumerate(RECORDED_HANGS)]
    slowest = [(f'slowest correct {task} {ms} ms', task, read(f'{RUNS}/{path}')) for task, path, ms in RECORDED_SLOWEST]
    correct = [(f'control {task}', task, read(controls()[task])) for task in ACTIVE]
    if options.build_only:
        sources = [*correct, *slowest, *hangs, *[(name, 'silu_and_mul', source) for name, source in silu.items()]]
        summary = await build_only(output, runtime, url, sources)
        sys.exit(0 if summary['passed'] else 1)
    results = Results(output)
    print(f'launch deadline {LAUNCH_DEADLINE_SECONDS} s; judge {url}; output {output}', flush=True)

    async def case(label, name, task, source, check, **kwargs):
        directory = output / label / name.replace(' ', '_')
        try:
            report, _, wall = await evaluate(directory, task, source, url, runtime, **kwargs)
        except Exception as error:
            results.add(f'({label}) {name}', False, check.__doc__, {'raised': f'{type(error).__name__}: {error}'[:800]})
            return
        seen = {**evidence(report, directory), 'evaluation_wall_seconds': wall}
        results.add(f'({label}) {name}', check(seen), check.__doc__, seen)

    def correct_check(seen):
        """correct, the deadline in the request, every test launch's span under 1 s"""
        return passed_without_breach(seen)

    def hang_check(seen):
        """kernel_timeout (limit_kind kernel_deadline), -1, two judge requests, each a breach after 10-11 s
        with the GPU check passed, each request's lease under 60 s"""
        return stopped_at_deadline(seen)

    def unstaged_check(seen):
        """correct, with no deadline (GEMM and attention have no staged measure, so no deadline)"""
        return seen['correct'] is True and seen['launch_deadline_seconds'] is None

    if 'a' in only:
        for name, task, source in [*correct, *slowest]:
            staged = 'task_worker.py' in get_task(task).trusted_files
            await case('a', name, task, source, correct_check if staged else unstaged_check)
        # Proven bytes: the same control again in one evaluator; the second request has no deadline.
        task = 'silu_and_mul'
        directory = output / 'a' / f'proven_{task}'
        source = read(controls()[task])
        first, evaluator, _ = await evaluate(directory, task, source, url, runtime)
        second, _, _ = await evaluate(directory, task, source, url, runtime, evaluator=evaluator)
        requests = [json.loads(p.read_text()) for p in sorted(directory.rglob('*.request.json'))]
        manifests = [next(i['args'][2] for i in r if i.get('op') == 'run' and len(i.get('args') or []) == 3)
                     for r in requests]
        seen = {'first': evidence(first, directory), 'second_correct': second.get('correct'),
                'second_has_deadline_fields': 'launch_deadline_seconds' in second,
                'manifest_deadlines': [m.get('launch_deadline_seconds') for m in manifests]}
        results.add(f'(a) proven bytes {task}', first.get('correct') is True and second.get('correct') is True
                    and not seen['second_has_deadline_fields']
                    and seen['manifest_deadlines'][:2] == [LAUNCH_DEADLINE_SECONDS, None],
                    'both correct; the deadline only in the first request', seen)
    if 'b' in only:
        for name, task, source in [*hangs, ('silu_hang', 'silu_and_mul', silu['silu_hang'])]:
            await case('b', name, task, source, hang_check)
        # The same hang again, each in a fresh evaluator: how often the deadline's verdict agrees.
        before = len(results.cases)
        for repeat in range(options.hang_repeats):
            await case('b', f'silu_hang repeat {repeat + 1}', 'silu_and_mul', silu['silu_hang'], hang_check)
        repeats = results.cases[before:]
        agreed = sum(c['ok'] for c in repeats)
        waits = [a['deadline']['waited_seconds'] for c in repeats for a in c['observed'].get('attempts', [])
                 if a.get('deadline')]
        results.add('(b) silu_hang verdict agreement', agreed == len(repeats),
                    'every repeat kernel_timeout by the deadline in both attempts',
                    {'repeats': len(repeats), 'agreed': agreed, 'attempt_waits_seconds': waits})
    if 'c' in only:
        for seconds in (2, 5, 8):
            def slow_check(seen, seconds=seconds):
                """correct; every test launch's span at least the busy wait (0.9 x) and under the deadline"""
                return (seen['correct'] is True and seen['launch_spans'] > 0
                        and seen['launch_span_ms_min'] >= 900 * seconds
                        and seen['launch_span_ms_max'] < 1000 * LAUNCH_DEADLINE_SECONDS)
            await case('c', f'silu_delay_{seconds}s', 'silu_and_mul', silu[f'silu_delay_{seconds}s'], slow_check)
        await case('c', 'silu_delay_15s', 'silu_and_mul', silu['silu_delay_15s'], hang_check)
    if 'd' in only:
        runner = gpu_run.GpuRunner(url, output / 'd')
        control = read(controls()['silu_and_mul'])

        def normal(text, envelope):
            """exit 0 output: ran once, no deadline"""
            return 'ran silu_and_mul once' in text and envelope.get('exit_code') == 0 and not envelope.get('launch_deadline')

        def benched(text, envelope):
            """ran once and timed (bench line), no deadline"""
            return normal(text, envelope) and 'bench: ' in text

        def stopped(text, envelope):
            """the run's time-limit line; launch_deadline exceeded after 10-11 s; GPU check passed"""
            deadline = envelope.get('launch_deadline') or {}
            return (text.rstrip().endswith(TIMEOUT_TEXT) and deadline.get('outcome') == 'exceeded'
                    and LAUNCH_DEADLINE_SECONDS <= deadline.get('waited_seconds', 0) < LAUNCH_DEADLINE_SECONDS + 1
                    and (envelope.get('canary') or {}).get('ok') is True)
        await run_kernel_case(runner, results, 'control', control, [], normal)
        await run_kernel_case(runner, results, 'control --bench', control, ['--bench'], benched)
        await run_kernel_case(runner, results, 'silu_delay_5s --fill nan', silu['silu_delay_5s'], ['--fill', 'nan'], normal)
        await run_kernel_case(runner, results, 'silu_hang --fill nan', silu['silu_hang'], ['--fill', 'nan'], stopped)
        await run_kernel_case(runner, results, 'silu_delay_15s --fill nan', silu['silu_delay_15s'], ['--fill', 'nan'], stopped)
        await run_kernel_case(runner, results, 'silu_hang (fill 0: no wait)', silu['silu_hang'], [], normal)
    if 'e' in only:
        def unconfirmed(seen):
            """kernel_deadline, ungraded, three judge requests (two retries), every GPU check failed"""
            return (seen['failure_kind'] == 'kernel_deadline' and seen['graded'] is None
                    and seen['judge_requests'] == 3 and seen['kernel_deadline_retries'] == 2
                    and (seen['canary'] or {}).get('ok') is False)
        await case('e', 'silu_hang canary fails', 'silu_and_mul', silu['silu_hang'], unconfirmed, canary_fails=True)
    summary = results.write()
    print(json.dumps({k: summary[k] for k in ('passed', 'cases', 'failed')}), flush=True)
    sys.exit(0 if summary['passed'] else 1)


if __name__ == '__main__':
    asyncio.run(main())
