"""Operator-only: what the RL config's "gpu_before_cpu_retry" would do to recorded kernels (checked_evaluator).

Episodes differ far more than the switch can save, so this compares both orders on the same kernels. Each part of an
evaluation (the first CPU gate run, its longer second run, the GPU tests) runs once per kernel, through the production
evaluator, and is kept. CheckedEvaluator itself then goes through the kept parts twice, with the switch off and on, so
the order, the parts used and the verdict of each are its own decisions; an order's finish time is the sum of its parts.

Phases, in this order; each goes on where it was stopped:
  first   the first CPU gate run of every kernel. No judge request.
  both    the second CPU run and the GPU tests of the kernels whose first run reached its time limit. SENDS JUDGE REQUESTS.
  live    one kernel per outcome through the real evaluator with the switch on, compared with its replay. SENDS JUDGE REQUESTS.
  report  the results so far: a table, the totals and report.json. Runs nothing.

usage: replay_gpu_before_retry.py PHASE KERNELS.json OUTPUT [--cpus N]
KERNELS.json: [{"id", "task", "shape" (or null), "file" (relative to it), "sha256", ...}]. Run the first three in a
2-CPU step of the allocation on the node of TIRX_ENROOT_CONFIG's executor; the sandboxes are steps beside it, of 4 to
8 CPUs and 64 GB each. --cpus (default 44) bounds all of them together. The GPU tests go one kernel at a time.
"""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent.checked_evaluator import ESCALATION_CPUS, CheckedEvaluator, gate_cpus  # noqa: E402
from examples.tirx_agent.environment import sandbox_runtime  # noqa: E402
from examples.tirx_agent.kcoral_evaluator import (JUDGE_DISCONNECTED, EvaluationInfrastructureError, JudgeWindow,  # noqa: E402
                                                  default_image, judge_retry, judge_wait_seconds, retry_pause)
from examples.tirx_agent.performance_reward import failure_credit  # noqa: E402

NO_JUDGE = 'http://127.0.0.1:1'
FIRST = 'cpu'
# A replayed evaluation's outcome under the switch; the live phase takes one kernel of each.
OUTCOMES = ('failed, no retry', 'passed, then clean', 'passed, then refused', 'passed, checks unfinished', 'no usable GPU verdict')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix('.tmp')
    scratch.write_text(json.dumps(value, indent=1))
    os.replace(scratch, path)


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


class Cpus:
    """At most `total` CPUs of sandboxes at a time, first come first served, so that a wide one is not starved."""

    def __init__(self, total):
        self.free, self.waiting = total, []

    async def take(self, count):
        turn = asyncio.get_running_loop().create_future()
        self.waiting.append((count, turn))
        self._serve()
        await turn

    def give(self, count):
        self.free += count
        self._serve()

    def _serve(self):
        while self.waiting and self.waiting[0][0] <= self.free:
            count, turn = self.waiting.pop(0)
            self.free -= count
            turn.set_result(None)


def judge_times(directory, name):
    """{requests, held, queue, wait} in seconds of one GPU evaluation from its service records (retries included): the
    lease held, the judge's queue (for a worker, then for the lease), and all waiting: the queue and our client slot."""
    total = {'requests': 0, 'held': 0., 'queue': 0., 'wait': 0.}
    for path in sorted(directory.glob(f'{name}*.service.json')):
        record = json.loads(path.read_text())
        result, timing = record.get('result') or {}, record.get('client_timing') or {}
        total['requests'] += 1
        total['held'] += (result.get('lease_held_ms') or 0) / 1e3
        queued = ((result.get('queue_ms') or 0) + (result.get('lease_wait_ms') or 0)) / 1e3
        total['queue'] += queued
        total['wait'] += queued
        if 'slot_acquired' in timing and 'slot_wait_start' in timing:
            total['wait'] += max(0., timing['slot_acquired'] - timing['slot_wait_start'])
    return {key: round(value, 1) for key, value in total.items()}


class Kernel:
    """One recorded kernel: its kept parts, and the evaluators that go through them."""

    def __init__(self, entry, base, output, runtime, url, cpus, gpu_lock):
        self.entry, self.url, self.runtime, self.cpus, self.gpu_lock = entry, url, runtime, cpus, gpu_lock
        self.source = (base / entry['file']).read_text()
        if hashlib.sha256(self.source.encode()).hexdigest() != entry['sha256']:
            raise RuntimeError(f"{entry['id']}: not the recorded bytes")
        self.directory = output / entry['id']
        self._real = None

    def evaluator(self, directory, **options):
        return CheckedEvaluator(directory, default_image(self.runtime, self.entry['task']), self.url, size=self.entry.get('shape'),
                                task=self.entry['task'], execution_runtime=self.runtime, **options)

    @property
    def real(self):
        """The evaluator that runs the parts, in a directory of this process."""
        if self._real is None:
            self._real = self.evaluator(self.directory / f'runs-{time.time_ns()}')
        return self._real

    def part(self, key):
        return read(self.directory / 'parts' / f'{key}.json')

    async def cpu(self, key, escalated):
        """A CPU gate run, kept or made now, as _run_cpu_gate returns it. Its seconds leave out the Slurm wait."""
        kept = self.part(key)
        if kept is None:
            width = max(gate_cpus(self.runtime) or 0, ESCALATION_CPUS) if escalated else gate_cpus(self.runtime) or 4
            await self.cpus.take(width)
            try:
                started = time.monotonic()
                stem = self.real.directory / key
                result = await self.real._run_cpu_gate(self.source, stem, escalated=escalated)
                seconds = time.monotonic() - started
            finally:
                self.cpus.give(width)
            timing = json.loads(stem.with_suffix('.timing.json').read_text())
            seconds -= timing['durations'].get('slurm_step_wait') or 0
            kept = {'seconds': round(seconds, 1), 'result': {k: v for k, v in vars(result).items() if k != 'args'}}
            write(self.directory / 'parts' / f'{key}.json', kept)
            print(f"{self.entry['id']}: {key} exit {result.returncode} after {seconds:.0f} s", flush=True)
        fields = dict(kept['result'])
        result = subprocess.CompletedProcess([], fields.pop('returncode'), fields.pop('stdout'), fields.pop('stderr'))
        vars(result).update(fields)
        return result, kept

    async def gpu(self, key, large_compile):
        """The report of a GPU evaluation, kept or made now. A refused or dropped request is sent again as a rollout
        does (generate.evaluate); that time is judge waiting."""
        kept = self.part(key)
        if kept is None:
            async with self.gpu_lock:
                await self.cpus.take(4)  # the judge build's sandbox
                try:
                    window, disconnects, resent = JudgeWindow(judge_wait_seconds()), 0, 0.
                    while True:
                        started = time.monotonic()
                        try:
                            report = await self.real.gpu(self.source, {'task_id': self.real.gpu.task_id},
                                                         large_compile=large_compile, record_proof=False)
                            break
                        except EvaluationInfrastructureError as error:
                            window.spend(error)
                            if not judge_retry(error, window.open()):
                                raise
                            disconnects = disconnects + 1 if str(error) == JUDGE_DISCONNECTED else 0
                            await asyncio.sleep(retry_pause(error, disconnects))
                            resent += time.monotonic() - started
                    seconds = time.monotonic() - started + resent
                finally:
                    self.cpus.give(4)
            judge = judge_times(self.real.gpu.directory, f'evaluation-{self.real.gpu.count:03d}')
            judge['wait'] = round(judge['wait'] + resent, 1)
            kept = {'seconds': round(seconds, 1), **judge, 'report': report}
            write(self.directory / 'parts' / f'{key}.json', kept)
            print(f"{self.entry['id']}: {key} {'passed' if report.get('correct') else report.get('failure_kind')} after "
                  f"{seconds:.0f} s, GPU held {judge['held']} s", flush=True)
        return json.loads(json.dumps(kept['report'])), kept

    async def order(self, gpu_first):
        """The evaluation in one order, over the kept parts: its verdict and the parts it used."""
        used, asked = [], {}
        with tempfile.TemporaryDirectory() as scratch:
            evaluator = self.evaluator(Path(scratch) / 'evaluations', gpu_before_retry=gpu_first)

            async def run_cpu_gate(source, stem, escalated=False, one_run=None):
                key = FIRST + stem.name.removeprefix('preflight-001')
                result, kept = await self.cpu(key, escalated)
                used.append({'part': key, 'seconds': kept['seconds']})
                return result

            async def measure(source, metadata, *, large_compile=False, record_proof=True):
                asked[large_compile] = asked.get(large_compile, 0) + 1
                key = f"gpu{'-large' if large_compile else ''}-{asked[large_compile]}"
                report, kept = await self.gpu(key, large_compile)
                used.append({'part': key, **{k: kept[k] for k in ('seconds', 'requests', 'held', 'queue', 'wait')}})
                return report
            measure.prove = lambda *_: None
            evaluator._run_cpu_gate, evaluator.gpu = run_cpu_gate, measure
            report = await evaluator(self.source, {})
        return {'verdict': verdict(report), 'parts': used, 'steps': report['cpu_check_cut_off']['parts'],
                'retry_avoided': report['cpu_check_cut_off']['retry_avoided']}

    async def first(self):
        result, _ = await self.cpu(FIRST, False)
        return result.returncode == 124

    async def both(self):
        path = self.directory / 'orders.json'
        if not path.exists():
            write(path, {'usual': await self.order(False), 'gpu_first': await self.order(True)})

    async def live(self):
        """The real evaluator with the switch on."""
        path = self.directory / 'live.json'
        if path.exists():
            return
        await self.cpus.take(ESCALATION_CPUS)
        try:
            evaluator = self.evaluator(self.directory / f'live-{time.time_ns()}', gpu_before_retry=True)
            started = time.monotonic()
            report = await evaluator(self.source, {'task_id': evaluator.gpu.task_id})
        finally:
            self.cpus.give(ESCALATION_CPUS)
        write(path, {'verdict': verdict(report), 'seconds': round(time.monotonic() - started, 1),
                     **(report.get('cpu_check_cut_off') or {'parts': [], 'retry_avoided': None})})


def verdict(report):
    credit = failure_credit(report)
    return {'correct': bool(report.get('correct')), 'failure_kind': report.get('failure_kind'),
            'graded': 'correct' if report.get('correct') else 'not graded' if credit is None else 'failed'}


def outcome(order):
    """Which of OUTCOMES an evaluation with the switch on had."""
    if order['retry_avoided']:
        return OUTCOMES[0]
    if [s.get('result') for s in order['steps'] if s['part'] == 'gpu'][:1] != ['passed']:
        return OUTCOMES[4]
    return {'correct': OUTCOMES[1], 'failed': OUTCOMES[2], 'not graded': OUTCOMES[3]}[order['verdict']['graded']]


def totals(order):
    """Seconds of one order: to its verdict, of that waiting for the judge, in CPU retries (with their repeats after a
    crash), and GPU lease held."""
    parts = order['parts']
    return {'finish': round(sum(p['seconds'] for p in parts), 1), 'judge_wait': round(sum(p.get('wait', 0) for p in parts), 1),
            'retry': round(sum(p['seconds'] for p in parts if p['part'].startswith(FIRST + '-')), 1),
            'judge_queue': round(sum(p.get('queue', 0) for p in parts), 1), 'gpu': round(sum(p.get('held', 0) for p in parts), 1), 'requests': sum(p.get('requests', 0) for p in parts)}


def choose(rows):
    """The kernel with the shortest evaluation of each outcome."""
    found = {}
    for row in sorted(rows, key=lambda r: r['gpu_first']['finish']):
        found.setdefault(row['outcome'], row['id'])
    return found


def summarize(entries, output):
    firsts, rows, live = {}, [], []
    for entry in entries:
        directory = output / entry['id']
        first, orders, real = (read(directory / name) for name in (f'parts/{FIRST}.json', 'orders.json', 'live.json'))
        if first:
            firsts[entry['id']] = {'seconds': first['seconds'], 'cut_off': first['result']['returncode'] == 124}
        if orders:
            row = {'id': entry['id'], 'outcome': outcome(orders['gpu_first'])}
            for name, order in orders.items():
                row[name] = {**totals(order), **order['verdict'], 'parts': [p['part'] for p in order['parts']]}
            usual, new = row['usual'], row['gpu_first']
            row['saved'] = round(usual['finish'] - new['finish'], 1)
            row['saved_without_judge_wait'] = round(row['saved'] - usual['judge_wait'] + new['judge_wait'], 1)
            row['same_grade'] = usual['graded'] == new['graded']
            rows.append(row)
        if orders and real:
            steps = lambda order: [(s['part'], s.get('result', s.get('exit_code'))) for s in order]  # noqa: E731
            live.append({'id': entry['id'], 'outcome': rows[-1]['outcome'], 'seconds': real['seconds'],
                         'verdict': real['verdict'], 'as_replayed': real['verdict'] == orders['gpu_first']['verdict']
                         and steps(real['parts']) == steps(orders['gpu_first']['steps'])})
    keys = ('finish', 'judge_wait', 'judge_queue', 'retry', 'gpu', 'requests')
    return {'kernels': len(entries), 'first_runs': firsts, 'cut_off': sum(f['cut_off'] for f in firsts.values()), 'rows': rows,
            'totals': {name: {k: round(sum(r[name][k] for r in rows), 1) for k in keys} for name in ('usual', 'gpu_first')},
            'saved': round(sum(r['saved'] for r in rows), 1),
            'saved_without_judge_wait': round(sum(r['saved_without_judge_wait'] for r in rows), 1),
            'worst': min(rows, key=lambda r: r['saved'], default=None), 'live': live,
            'grade_changes': [r['id'] for r in rows if not r['same_grade']]}


def show(result):
    done = result['first_runs']
    print(f"first CPU run: {len(done)} of {result['kernels']} kernels, {result['cut_off']} reached the time limit")
    for name, run in sorted(done.items(), key=lambda item: item[1]['seconds']):
        print(f"  {name:32s} {run['seconds']:7.0f} s{'  time limit' if run['cut_off'] else ''}")
    if not result['rows']:
        return
    print('\nminutes: usual order -> GPU first; GPU held, judge queue and all judge waiting in seconds')
    for r in result['rows']:
        a, b = r['usual'], r['gpu_first']
        print(f"  {r['id']:32s} finish {a['finish'] / 60:5.1f} -> {b['finish'] / 60:5.1f}  retry {a['retry'] / 60:5.1f} -> "
              f"{b['retry'] / 60:5.1f}  GPU {a['gpu']:5.1f} -> {b['gpu']:5.1f}  queue {a['judge_queue']:4.0f} -> {b['judge_queue']:4.0f}  "
              f"waiting {a['judge_wait']:5.0f} -> {b['judge_wait']:5.0f}  "
              f"{a['graded']} ({a['failure_kind']}) -> {b['graded']} ({b['failure_kind']})  [{r['outcome']}]"
              f"{'' if r['same_grade'] else '  GRADE CHANGED'}")
    a, b, worst = result['totals']['usual'], result['totals']['gpu_first'], result['worst']
    print(f"  total of {len(result['rows'])}: finish {a['finish'] / 60:.0f} -> {b['finish'] / 60:.0f} min, retry {a['retry'] / 60:.0f} -> "
          f"{b['retry'] / 60:.0f} min, GPU {a['gpu']:.0f} -> {b['gpu']:.0f} s, requests {a['requests']} -> {b['requests']}, "
          f"judge queue {a['judge_queue']:.0f} -> {b['judge_queue']:.0f} s, all waiting {a['judge_wait']:.0f} -> {b['judge_wait']:.0f} s")
    print(f"  saved {result['saved'] / 60:.0f} min ({result['saved_without_judge_wait'] / 60:.0f} without judge waiting); "
          f"least for one kernel: {worst['saved'] / 60:.1f} min ({worst['id']}, {worst['outcome']}); "
          f"grades changed: {', '.join(result['grade_changes']) or 'none'}")
    for r in result['live']:
        print(f"  live {r['id']} [{r['outcome']}]: {r['seconds'] / 60:.1f} min, {'as replayed' if r['as_replayed'] else 'NOT as replayed'}")


async def run(phase, entries, base, output, total):
    runtime = sandbox_runtime()
    url = NO_JUDGE if phase == 'first' else os.environ['TIRX_KCORAL_URL']
    cpus, gpu_lock = Cpus(total), asyncio.Lock()
    kernels = {e['id']: Kernel(e, base, output, runtime, url, cpus, gpu_lock) for e in entries}
    if phase != 'first':
        runs = {name: k.part(FIRST) for name, k in kernels.items()}
        if missing := [name for name, kept in runs.items() if kept is None]:
            raise SystemExit(f'Run phase first to its end before: {len(missing)} kernels have no first CPU run')
        kernels = {name: k for name, k in kernels.items() if runs[name]['result']['returncode'] == 124}
    if phase == 'live':
        rows = summarize(entries, output)['rows']
        if len(rows) < len(kernels):
            raise SystemExit(f'Run phase both to its end before: {len(rows)} of {len(kernels)} kernels are done')
        kernels = {name: kernels[name] for name in choose(rows).values()}

    async def one(name, kernel):
        try:
            await getattr(kernel, phase)()
            return True
        except Exception as error:  # noqa: BLE001 (the other kernels go on; a repeat of the phase takes this one again)
            print(f'{name}: NOT done: {type(error).__name__}: {str(error)[:500]}', flush=True)
            return False
    return all(await asyncio.gather(*(one(name, kernel) for name, kernel in kernels.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('phase', choices=('first', 'both', 'live', 'report'))
    parser.add_argument('kernels', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cpus', type=int, default=44)
    args = parser.parse_args()
    if args.cpus < ESCALATION_CPUS:
        parser.error(f'--cpus must be at least {ESCALATION_CPUS}')
    entries, output = json.loads(args.kernels.read_text()), args.output.resolve()
    done = args.phase == 'report' or asyncio.run(run(args.phase, entries, args.kernels.resolve().parent, output, args.cpus))
    result = summarize(entries, output)
    write(output / 'report.json', result)
    show(result)
    if not done:
        raise SystemExit('Not every kernel is done: run the same command again')


if __name__ == '__main__':
    main()
