"""CPU-only checks of the start kernels' shared grades: python3 -m unittest examples.tirx_agent.test_start_grade."""
import asyncio
import copy
import dataclasses
import errno
import fcntl
import importlib.util
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from . import core, performance_reward, start_grade, start_kernel, task_registry
from .core import REUSED_RESULT, run_episode
from .credit import plan, resolve
from .milestones import summarize
from .performance_reward import CALIBRATION, COMPILER, DEVICE, HARNESS_CALIBRATION
from .test_core import Sample, Tokenizer

ROOT = Path(__file__).resolve().parents[2]
# Its recorded latency is what timed() reports.
VARIANT = dataclasses.replace(start_kernel.get_variant('gemm_swiglu__start_slow_3f3f04f6'), latency_ms=.1)
VERSIONS = {'torch': '2.15', 'cuda': '13.4', 'tvm_tirx': COMPILER, 'tvm_ffi': '0.1.16'}
TASK_ID = task_registry.get_task(VARIANT.task).shape().task_id
IMAGE = 'sha256:' + '1' * 64
RUNTIME = {'backend': 'enroot', 'gate_files': task_registry.gate_file_pins(), 'state_directory': '/secret/path'}
EVALUATE = '{"name":"evaluate","arguments":{}}'
LOOK = '{"name":"run_command","arguments":{"command":"look"}}'
REWRITE = '{"name":"run_command","arguments":{"command":"rewritten"}}'
OTHER = '{"name":"run_command","arguments":{"command":"rewritten again"}}'
RESTORE = '{"name":"run_command","arguments":{"command":"restore"}}'


def report(source, number, latency):
    """A passing CheckedEvaluator report of source, with what a real one carries beside the verdict."""
    _, worker, worker_sha, oracle = CALIBRATION[TASK_ID]
    digest = start_grade.hashlib.sha256(source.encode()).hexdigest()
    check = {'failure_kind': None, 'status': 'passed', 'tool': 'synccheck', 'source_sha256': digest,
             'report': {'verdict': 'clean', 'findings': [], 'findings_total': 0, 'summary': '/secret/path'}}
    return {'task_id': TASK_ID, 'sha256': digest, 'correct': True, 'eligible': True, 'numerically_correct': True,
            'failure_kind': None, 'evaluated_by': 'gpu', 'device_uuid': DEVICE, 'reference_sha256': oracle,
            'compiler_version': COMPILER, 'timer_id': HARNESS_CALIBRATION['timer_id'],
            'trusted_source_hashes': {**HARNESS_CALIBRATION['timing_sha256'], worker: worker_sha, 'kernel.py': digest},
            'timing_backends': HARNESS_CALIBRATION['tasks'][TASK_ID]['timing_backends'],
            'baseline': 'Torch reference; correctness independently checked on CPU', 'baseline_ms': .5,
            'latency_ms': latency, 'service_instance_id': 'instance', 'service_request_id': f'request-{number}',
            'cpu_checks': {'synccheck': check}, 'cpu_gate_time': {'seconds': 127.6, 'limit_seconds': 600},
            'worker_steps': {'prepare': {'host': 'secret-host'}}, 'service_lease_ms': {'wait': 1., 'held': 2.},
            'worker_cpu_seconds': {'user': 1., 'system': 1.}, 'client_timing': {'node': 'secret-host'}}


def timed(latency=.1):
    """What a timing-only request of the start kernel reports (KcoralEvaluator.time_only)."""
    full = report(VARIANT.source, 7, latency)
    dropped = ('cpu_checks', 'cpu_gate_time', 'evaluated_by')
    return {**{k: v for k, v in full.items() if k not in dropped}, 'timing_only': True, 'correct': False,
            'eligible': False, 'numerically_correct': None}


class Evaluator:
    """A passing evaluator that counts its requests: latencies in order, then the last one again."""

    def __init__(self, *latencies):
        self.latencies, self.sources = list(latencies), []

    async def __call__(self, source, metadata):
        self.sources.append(source)
        latency = self.latencies.pop(0) if len(self.latencies) > 1 else self.latencies[0]
        return latency if isinstance(latency, dict) else report(source, len(self.sources), latency)


def correctness(**fields):
    """The start kernel's correctness record, checked by this setup's evaluator."""
    passed = {**report(VARIANT.source, 1, .3), **fields}
    return start_grade.correctness_record(VARIANT, passed, start_grade.evaluator_identity(VARIANT, IMAGE, RUNTIME), False)


def make_grade(latency=.1):
    """A StartGrade whose timing is there. Needs a running event loop."""
    timing = asyncio.get_running_loop().create_future()
    stored = {'timed_at': '2026-12-22T00:00:00Z', 'report': timed(latency)}
    timing.set_result(({**stored, 'report': {k: v for k, v in stored['report'].items() if k in start_grade.TIMING}}, None))
    return start_grade.StartGrade(VARIANT, json.loads(json.dumps(correctness())), timing, {'used': False})


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'setup/tirx-b200/rl/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CorrectnessTests(unittest.IsolatedAsyncioTestCase):
    """The stored correctness, and what "start_kernel_pregraded" does with it."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.directory = self.root / 'correctness'
        environment = mock.patch.dict('os.environ', {'TIRX_RL_RUNTIME': str(self.root / 'runtime')})
        environment.start()
        self.addCleanup(environment.stop)
        self.requests = []

        async def time_kernel(*args):
            self.requests.append(args)
            return timed()
        self.versions = dict(VERSIONS)
        for name, stub in (('time_kernel', time_kernel), ('judge_versions', mock.AsyncMock(side_effect=lambda url: self.versions))):
            patched = mock.patch.object(start_grade, name, stub)
            patched.start()
            self.addCleanup(patched.stop)
        self.addCleanup(start_grade.failed_kernels.cache_clear)

    def store(self, record):
        start_grade.failed_kernels.cache_clear()
        start_grade.write_json(self.directory / f'{VARIANT.sha256}.json', record)

    def configure(self, variant=VARIANT, image=IMAGE, runtime=RUNTIME, on=True):
        config = {'judge_url': 'u', **({'start_kernel_pregraded': on} if on is not None else {})}
        return start_grade.configure(config, variant, image, runtime, self.root / 'output', self.directory)

    def test_a_record_keeps_no_path_host_cost_or_timing_of_the_check(self):
        text = json.dumps(correctness())
        for word in ('secret', 'worker_steps', 'service_lease', 'client_timing', 'worker_cpu', 'latency', 'request-'):
            self.assertNotIn(word, text)

    async def test_a_start_without_a_record_is_refused_with_and_without_the_option(self):
        for on in (None, False, True):
            with self.assertRaisesRegex(ValueError, f'{VARIANT.id}.*no correctness record.*{VARIANT.sha256}'):
                self.configure(on=on)
        self.store({**correctness(), 'task_id': 'other'})
        with self.assertRaisesRegex(ValueError, f'{VARIANT.id}.*another schema, kernel or task'):
            self.configure()
        self.assertEqual(self.requests, [])

    async def test_off_by_default(self):
        self.store(correctness())
        self.assertEqual(self.configure(on=None), (None, None))
        self.assertEqual(self.configure(variant=None), (None, None))
        self.assertEqual(self.requests, [])
        with self.assertRaisesRegex(ValueError, 'true or false'):
            self.configure(on='yes')

    async def test_a_stored_failure_stops_every_run_with_the_option(self):
        self.store(correctness(correct=False, eligible=False, failure_kind='checker_findings'))
        for variant in (VARIANT, None):  # the first episode, whatever it starts from
            with self.assertRaisesRegex(ValueError, f'failed their correctness check.*{VARIANT.sha256}'):
                self.configure(variant)
        self.assertEqual(self.configure(on=False), (None, None))
        self.assertEqual(self.requests, [])

    async def test_a_changed_checker_keeps_the_record_and_is_said(self):
        self.store(correctness())
        gate = copy.deepcopy(RUNTIME)
        gate['gate_files']['/opt/cpu_gate.py']['sha256'] = '0' * 64
        grade, record = self.configure()
        self.assertEqual(record['correctness_changed'], [])
        first = await grade.report()
        grade, record = self.configure(runtime=gate)
        self.assertEqual(record['correctness_changed'], ['gate_files'])
        self.assertEqual(await grade.report(), first)
        self.assertEqual(len(self.requests), 1)  # no timing depends on the CPU gate
        self.assertTrue(record['used'])

    async def test_what_affects_a_timing_asks_for_a_new_one(self):
        self.store(correctness())
        await self.configure()[0].report()
        read = Path.read_text
        files = task_registry.trusted_files(VARIANT.task)
        changes = {'image': (mock.patch.dict({}), {'image': 'sha256:other'}),
                   'trusted file': (mock.patch.object(start_grade, 'trusted_files', return_value=(
                       *files[:3], {**files[3], 'oracle_common.py': 'changed'})), {}),
                   'compiler': (mock.patch.object(start_grade, 'COMPILER', 'other'), {}),
                   'GPU': (mock.patch.object(start_grade, 'DEVICE', 'other'), {})}
        for name in start_grade.JUDGE_FILES:
            changes[name] = mock.patch.object(Path, 'read_text', lambda path, *a, name=name, **k: read(path, *a, **k)
                                              + '#' * (path.name == name)), {}
        for count, (name, (patched, setup)) in enumerate(changes.items(), 2):
            with self.subTest(name), patched:
                grade, record = self.configure(**setup)
                await grade.report()
                self.assertEqual(len(self.requests), count)

    async def test_the_judges_library_versions_are_part_of_the_key(self):
        self.store(correctness())
        for count, name in enumerate((None, *start_grade.JUDGE_VERSIONS), 1):
            if name:
                self.versions = {**VERSIONS, name: 'other'}
            for _ in range(2):  # another run: this process keeps what it read
                with mock.patch.object(start_grade, '_timings', start_grade.weakref.WeakKeyDictionary()):
                    self.assertIsNotNone(await self.configure()[0].report())
                self.assertEqual(len(self.requests), count)

    async def test_the_report_joins_both_parts(self):
        self.store(correctness(cpu_gate_time={'seconds': 127.6, 'limit_seconds': 885}))
        grade, record = self.configure()
        self.assertEqual((record['used'], record['reason']), (False, None))
        shown = await grade.report()
        self.assertTrue(shown['correct'] and shown['eligible'] and shown['numerically_correct'])
        self.assertEqual((shown['latency_ms'], shown['service_request_id']), (.1, 'request-7'))  # not the check's
        self.assertEqual(shown['cpu_checks']['synccheck']['report'], {'verdict': 'clean', 'findings_total': 0})
        self.assertEqual(shown['cpu_gate_time'], {'seconds': 127.6, 'limit_seconds': 600})  # today's limit
        self.assertEqual(shown[start_grade.MARKER]['service_request_id'], 'request-7')
        self.assertEqual((record['used'], record['latency_ms']), (True, .1))
        self.assertIsNotNone(performance_reward.score_evaluation(TASK_ID, VARIANT.sha256, shown)['reward'])

    def test_committed_records_are_of_registered_start_kernels_that_passed(self):
        known = {v.sha256 for v in start_kernel.variants().values()}
        paths = list(start_grade.CORRECTNESS.glob('*'))
        self.assertLessEqual({p.stem for p in paths}, known)  # one without a record starts no episode (configure)
        self.assertEqual(start_grade.failed_kernels(), [])
        for variant in start_kernel.variants().values():
            with self.subTest(variant.id):
                record, reason = start_grade.load_correctness(variant)
                if reason == 'no correctness record':
                    continue
                self.assertIsNone(reason)
                self.assertEqual({c['report']['verdict'] for c in record['report']['cpu_checks'].values()}, {'clean'})
                self.assertIsInstance(record['large_compile'], bool)
        for path in paths:
            self.assertIsNone(re.search(r'"/|/mnt|/home|/tmp', path.read_text()))


# One process of the store's concurrency test: every "measurement" adds a line to the log.
WORKER = """
import asyncio, os, sys, time
from pathlib import Path
from unittest import mock
from examples.tirx_agent import start_grade
from examples.tirx_agent.test_start_grade import VARIANT, timed
root, mode = Path(sys.argv[1]), sys.argv[2]
start_grade.POLL_SECONDS = .05
async def measure():
    with open(root / 'measured', 'a') as log:
        log.write(f'{os.getpid()}\\n')
    await asyncio.sleep(.5)
    if mode == 'die':
        os._exit(9)
    return timed()
timing = asyncio.run(start_grade.shared_timing(root / 'store' / 't.json', VARIANT, {'a': 'b'}, measure))
print(timing['report']['latency_ms'])
"""


class SharedTimingTests(unittest.IsolatedAsyncioTestCase):
    """The timing store: one measurement at a time, whole files, and no episode held up by it."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.path = self.root / 'store' / 't.json'
        poll = mock.patch.object(start_grade, 'POLL_SECONDS', .02)
        poll.start()
        self.addCleanup(poll.stop)
        self.calls = 0

    async def measure(self):
        self.calls += 1
        await asyncio.sleep(.1)
        return timed()

    async def shared(self, measure=None, identity=None):
        return await start_grade.shared_timing(self.path, VARIANT, identity or {'a': 'b'}, measure or self.measure)

    def process(self, mode):
        return subprocess.Popen([sys.executable, '-c', WORKER, str(self.root), mode], cwd=ROOT,
                                stdout=subprocess.PIPE, text=True)

    def measured(self):
        return (self.root / 'measured').read_text().split()

    def test_concurrent_processes_measure_once(self):
        workers = [self.process('ok') for _ in range(6)]
        self.assertEqual([(w.communicate()[0].strip(), w.returncode) for w in workers], [('.1'.replace('.', '0.'), 0)] * 6)
        self.assertEqual(len(self.measured()), 1)
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ['t.json', 't.lock'])

    def test_a_holder_that_died_leaves_no_lock(self):
        dead = self.process('die')
        dead.communicate()
        self.assertEqual(dead.returncode, 9)
        self.assertTrue(self.path.with_suffix('.lock').exists())
        alive = self.process('ok')
        self.assertEqual((alive.communicate()[0].strip(), alive.returncode), ('0.1', 0))
        self.assertEqual(len(self.measured()), 2)

    async def test_a_waiter_reads_what_the_holder_stored_and_takes_over_when_it_fails(self):
        async def fail():
            await asyncio.sleep(.1)
            raise RuntimeError('no timing')
        first, second = await asyncio.gather(self.shared(fail), self.shared(), return_exceptions=True)
        self.assertIsInstance(first, RuntimeError)
        self.assertEqual((second['report']['latency_ms'], self.calls), (.1, 1))
        self.assertEqual(await self.shared(fail), second)

    async def test_a_damaged_or_foreign_file_is_replaced(self):
        good = await self.shared()
        bad = [b'', b'{"schema": 1', b'[]', json.dumps({**good, 'identity': {}}).encode(),
               json.dumps({**good, 'schema': 0}).encode(), json.dumps({**good, 'timed_at': None}).encode(),
               json.dumps({**good, 'report': {**good['report'], 'latency_ms': None}}).encode(),
               json.dumps({**good, 'report': {**good['report'], 'device_uuid': 'other'}}).encode()]
        for count, data in enumerate(bad, 2):
            with self.subTest(data=data[:40]):
                self.path.write_bytes(data)
                self.assertEqual((await self.shared())['report'], good['report'])
                self.assertEqual(self.calls, count)

    async def test_a_store_that_cannot_be_written_costs_the_shared_copy_only(self):
        full = OSError(errno.ENOSPC, 'No space left on device')
        with mock.patch.object(Path, 'write_text', side_effect=full), redirect_stdout(io.StringIO()) as out:
            timing = await self.shared()
        self.assertEqual((timing['report']['latency_ms'], self.calls), (timed()['latency_ms'], 1))
        self.assertIn('timing not stored', out.getvalue())
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ['t.lock'])
        self.path = self.root / 'measured-elsewhere' / 't.json'
        with mock.patch.object(Path, 'mkdir', side_effect=full), redirect_stdout(io.StringIO()) as out:
            timing = await self.shared()
        self.assertEqual((timing['report']['latency_ms'], self.calls), (timed()['latency_ms'], 2))
        self.assertIn('for this process only', out.getvalue())
        self.assertFalse(self.path.parent.exists())

    async def test_an_invalid_measurement_is_not_stored(self):
        async def measure():
            return {**timed(), 'latency_ms': 0}
        with self.assertRaises(ValueError):
            await self.shared(measure)
        self.assertFalse(self.path.exists())

    async def test_a_timing_off_the_recorded_latency_is_neither_stored_nor_read(self):
        for latency, kept in ((.1014, True), (.0986, True), (.1016, False), (.0984, False)):
            async def measure():
                return timed(latency)
            self.path.unlink(missing_ok=True)
            with self.subTest(latency=latency):
                if kept:
                    self.assertEqual((await self.shared(measure))['report']['latency_ms'], latency)
                    continue
                refused = await self.shared(measure)
                self.assertEqual(refused['report']['latency_ms'], latency)
                self.assertRegex(refused['off'], f'timed at {latency} ms, more than 1.5% off .* 0.1 ms')
                self.assertFalse(self.path.exists())
        # Stored before the recorded latency was corrected: measured again.
        await self.shared()
        corrected = dataclasses.replace(VARIANT, latency_ms=.2)
        self.assertIsNone(start_grade.read_timing(self.path, corrected, {'a': 'b'}))
        # The group's evaluates of the kernel get that timing, its rewards compare with it, and the log says so.
        with redirect_stdout(io.StringIO()) as log:
            grade = start_grade.StartGrade(VARIANT, correctness(), self.begin(self.timings(.2, .21), 'other'), {})
            self.assertEqual((await grade.report())['latency_ms'], .2)
        self.assertIn('more than 1.5% off the recorded', log.getvalue())
        self.assertEqual(list((self.root / 'other').glob('*.json')), [])

    def timings(self, *latencies):
        async def measure():
            self.calls += 1
            latency = latencies[self.calls - 1]
            if latency is None:
                raise RuntimeError('judge down')
            return timed(latency)
        self.calls = 0
        return measure

    async def test_a_timing_off_the_recorded_latency_is_repeated_once(self):
        for number, (latencies, source, used, calls) in enumerate((
                ((.1, .2), 'recorded', .1, 1), ((.12, .1), 'recorded', .1, 2),  # passes; a glitch
                ((.097, .0965), 'fresh', .0965, 2), ((.103, .104), 'fresh', .103, 2),  # drifted: the faster
                ((.12, None), 'recorded', .1, 2), ((None, .1), 'recorded', .1, 1))):  # a repeat or a timing that failed
            with self.subTest(latencies=latencies), redirect_stdout(io.StringIO()):
                grade = start_grade.StartGrade(VARIANT, correctness(),
                                               self.begin(self.timings(*latencies), f's{number}'), {})
                reference = await start_grade.reward_reference(VARIANT, grade)
                self.assertEqual((reference['source'], reference['latency_ms'], reference['recorded_ms'], self.calls),
                                 (source, used, .1, calls))
                untimed = None in latencies
                self.assertEqual(reference['timed_ms'], None if untimed else used)
                self.assertEqual(reference['reason'] is None, source == 'recorded' and not untimed)
                self.assertEqual(len(list((self.root / f's{number}').glob('*.json'))),
                                 int(source == 'recorded' and not untimed))
        self.assertEqual((await start_grade.reward_reference(VARIANT, None))['source'], 'recorded')

    async def test_a_drift_after_a_good_timing_is_noticed_by_the_next_group(self):
        def reward(reference, latency):
            terms = performance_reward.reward_terms(performance_reward.resolve_reward(), {
                'task_id': TASK_ID, 'start_kernel': VARIANT.id, 'tirx_start_kernel': VARIANT.record(),
                'tirx_start_reference': reference})
            return performance_reward.gate_log(terms, latency)

        async def reference(begun):
            return await start_grade.reward_reference(VARIANT, start_grade.StartGrade(VARIANT, correctness(), begun, {}))
        fast = .1 / 1.03
        for restarted in (False, True):  # the task of this process, and the file another one reads
            store, measure = f'drift{restarted}', self.timings(.1, fast, fast)
            with self.subTest(restarted=restarted), redirect_stdout(io.StringIO()):
                first = self.begin(measure, store, group=0)
                good = await reference(first)
                self.assertEqual((good['source'], reward(good, .1)), ('recorded', 0.))
                if restarted:
                    start_grade._timings.clear()
                self.assertEqual((await reference(self.begin(measure, store, group=1))), good)
                self.assertEqual(self.calls, 1)  # within the hour
                self.expire(store)
                if restarted:
                    start_grade._timings.clear()
                later = [self.begin(measure, store, group=number) for number in (2, 3)]
                self.assertIs(later[0], later[1])  # one new timing for both groups
                drifted = await reference(later[0])
                self.assertEqual((drifted['source'], drifted['latency_ms'], self.calls), ('fresh', fast, 3))
                self.assertEqual(reward(drifted, fast), 0.)
                self.assertGreater(reward(good, fast), 0)  # what the old timing would pay the unchanged kernel
                if not restarted:
                    self.assertIs(self.begin(measure, store, group=0), first)  # a running group keeps its own

    async def test_a_stored_timing_serves_for_an_hour(self):
        await self.shared()
        for seconds, calls in ((3500, 1), (3700, 2)):
            self.expire('store', seconds)
            self.assertEqual((await self.shared())['report']['latency_ms'], .1)
            self.assertEqual(self.calls, calls)

    def expire(self, store, seconds=3700):
        """The store's timings were measured this long ago, and no task of this process serves new groups."""
        for path in (self.root / store).glob('*.json'):
            at = start_grade.datetime.fromtimestamp(time.time() - seconds, start_grade.timezone.utc)
            path.write_text(json.dumps({**json.loads(path.read_text()), 'timed_at': at.strftime('%Y-%m-%dT%H:%M:%SZ')}))
        for _, until, _ in start_grade._timings.values():
            until.update(dict.fromkeys(until, 0))

    async def test_a_group_keeps_its_first_outcome(self):
        with redirect_stdout(io.StringIO()), mock.patch.object(start_grade, 'FAILED_SECONDS', 0):
            for first in ((None,), (.103, .103)):  # untimed, and drifted
                store = f'g{len(first)}'
                begun = self.begin(self.timings(*first), store, group=0)
                outcome = await begun
                later = self.begin(self.timings(.1), store, group=1)
                self.assertEqual((await later)[0]['report']['latency_ms'], .1)  # timed again for a new group
                self.assertIs(self.begin(self.timings(.1), store, group=0), begun)
                self.assertEqual(await begun, outcome)

    async def versions(self):
        return VERSIONS

    def begin(self, measure=None, store=None, group=None):
        return start_grade.begin_timing(self.root / store if store else self.path.parent, VARIANT, {'a': 'b'},
                                        self.versions, measure or self.measure, group)

    def stored(self):
        [path] = self.path.parent.glob('*.json')
        return path

    async def test_the_episodes_of_a_process_share_one_task_that_outlives_its_starter(self):
        tasks = []

        async def episode():
            tasks.append(self.begin())
            await asyncio.sleep(60)
        starter = asyncio.create_task(episode())
        await asyncio.sleep(.02)
        starter.cancel()
        self.assertIs(self.begin(), tasks[0])
        timing, reason = await tasks[0]
        self.assertEqual((timing['report']['latency_ms'], reason, self.calls), (.1, None, 1))
        self.assertIs(self.begin(), tasks[0])

    async def test_a_failure_is_remembered_for_a_while_and_a_hang_gives_up(self):
        async def fail():
            self.calls += 1
            raise RuntimeError('judge down')
        with redirect_stdout(io.StringIO()):
            self.assertEqual(await self.begin(fail), (None, 'not timed: RuntimeError'))
            self.assertEqual(await self.begin(fail), (None, 'not timed: RuntimeError'))
            self.assertEqual(self.calls, 1)
            self.expire('store')
            self.assertIsNone((await self.begin())[1])
            path = self.stored()
            path.unlink()
            # Another process holds the lock and never finishes: the wait ends, and the lock stays its own.
            with open(path.with_suffix('.lock'), 'a') as held, \
                    mock.patch.object(start_grade, 'PENDING_SECONDS', .1), \
                    mock.patch.object(start_grade, '_timings', start_grade.weakref.WeakKeyDictionary()):
                fcntl.flock(held, fcntl.LOCK_EX)
                started = time.monotonic()
                self.assertEqual(await self.begin(), (None, 'not timed: TimeoutError'))
                self.assertLess(time.monotonic() - started, 5)

    async def test_an_evaluate_waits_outside_the_models_time_and_stops_at_the_cap(self):
        from .episode_clock import CLOCK, EpisodeClock, WaitCapExceeded
        grade = start_grade.StartGrade(VARIANT, correctness(), self.begin(), {})
        clock = EpisodeClock(100, 200)
        token = CLOCK.set(clock)
        try:
            self.assertEqual((await grade.report())['latency_ms'], .1)
            waited = clock.record()['excluded_counts'], clock.excluded_seconds()
            self.assertEqual(waited[0], {'start_timing': 1})
            self.assertGreater(waited[1], .05)
            CLOCK.set(EpisodeClock(.01, .01))
            grade.timing = asyncio.get_running_loop().create_future()
            with self.assertRaises(WaitCapExceeded):
                await asyncio.wait_for(grade.report(), 5)  # a report that ignores the cap would wait for ever
            self.assertFalse(grade.timing.cancelled())
        finally:
            CLOCK.reset(token)

    async def test_a_timing_is_on_no_episodes_clock(self):
        from . import episode_clock
        seen = []

        async def measure():
            seen.append(episode_clock.CLOCK.get())
            episode_clock.exclude('judge_slot', 50)
            episode_clock.check_cap()
            return await self.measure()
        clock = episode_clock.EpisodeClock(1, 1, now=iter([0.] + [1e6] * 50).__next__)  # an episode past its cap
        token = episode_clock.CLOCK.set(clock)
        try:
            timing, reason = await self.begin(measure)
        finally:
            episode_clock.CLOCK.reset(token)
        self.assertEqual((seen, reason, dict(clock.waits), clock.disarmed), ([None], None, {}, False))


class TimeKernelTests(unittest.IsolatedAsyncioTestCase):
    """The one timing-only request (time_kernel) and the versions it is stored under."""

    async def time(self, *outcomes, seconds=900):
        """(time_kernel's result or error, the requests sent) with these outcomes of time_only, in order."""
        from . import kcoral_evaluator
        evaluator = mock.Mock(time_only=mock.AsyncMock(side_effect=outcomes))
        with mock.patch.object(kcoral_evaluator, 'KcoralEvaluator', return_value=evaluator) as made, \
                mock.patch.object(kcoral_evaluator, 'judge_wait_seconds', return_value=seconds), \
                mock.patch.object(start_grade, 'POLL_SECONDS', 0):
            try:
                result = await start_grade.time_kernel(VARIANT, True, IMAGE, RUNTIME, 'url', Path('/unused'))
            except Exception as error:  # noqa: BLE001
                result = error
        made.assert_called_once()
        for call in evaluator.time_only.await_args_list:
            self.assertEqual(call.args, (VARIANT.source, True))
        return result, evaluator.time_only.await_count

    async def test_only_a_refused_or_dropped_request_is_sent_again(self):
        from .kcoral_evaluator import JUDGE_BUSY, JUDGE_DISCONNECTED, EvaluationInfrastructureError as Error
        self.assertEqual(await self.time(Error(JUDGE_BUSY), Error(JUDGE_DISCONNECTED), timed()), (timed(), 3))
        other = Error('Unexpected service target')
        self.assertEqual(await self.time(other, timed()), (other, 1))
        fault = RuntimeError('a bug')
        self.assertEqual(await self.time(fault, timed()), (fault, 1))
        busy = [Error(JUDGE_BUSY) for _ in range(2)]
        for error in busy:
            error.submitted_at = time.monotonic() - 10
        self.assertEqual(await self.time(*busy, timed(), seconds=15), (busy[1], 2))  # past the judge's window

    async def test_a_report_with_a_failure_is_no_timing(self):
        result, sent = await self.time({**timed(), 'failure_kind': 'gpu_timeout'}, timed())
        self.assertEqual((str(result), sent), ('no timing: gpu_timeout', 1))

    async def test_the_versions_come_from_health_once_it_answers(self):
        import httpx
        health = {'status': 'ok', 'versions': {**VERSIONS, 'triton': '3.9'}}
        answers = [httpx.ConnectError('refused'), httpx.Response(503), httpx.Response(200, json=health)]

        def answer(request):
            self.assertEqual(request.url.path, '/health')
            response = answers.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        client = httpx.AsyncClient
        with mock.patch.object(httpx, 'AsyncClient', lambda **options: client(
                **options, transport=httpx.MockTransport(answer))), mock.patch.object(start_grade, 'POLL_SECONDS', 0):
            self.assertEqual(await start_grade.judge_versions('http://judge/'), VERSIONS)
        self.assertEqual(answers, [])


class EpisodeCase(unittest.IsolatedAsyncioTestCase):
    """run_episode over a workspace that starts with the start kernel."""

    async def asyncSetUp(self):
        self.grade = make_grade()
        self.options = dict(evaluate_final_candidate=True, max_context=65536, include_progress=True,
                            start_kernel=VARIANT.source, evaluate_cpu_time=True, evaluate_next_step='v2')

    async def phase(self, actions, evaluator, *, state=None, **kwargs):
        """One run_episode; its sample, the workspace and every request's text."""
        sample, workspace = state or (Sample(), None)
        sample.metadata.setdefault('task_id', TASK_ID)
        if state is None:
            sample.metadata['task_id'] = TASK_ID
        requests, actions, tokenizer = [], list(actions), Tokenizer()

        class Workspace:
            source, commands = VARIANT.source, []

            async def run(self, command):
                if 'harness-reports' in command:  # core.numsim_passed, which only reads: no check has passed here
                    return {'exit_code': 1, 'output': ''}
                self.commands.append(command)
                if command != 'look':
                    self.source = command if command != 'restore' else VARIANT.source
                return {'exit_code': 0, 'output': 'ok'}

            async def artifact(self):
                return self.source
        workspace = workspace or Workspace()

        async def infer(ids, remaining):
            requests.append(tokenizer.decode(ids))
            tokens = tokenizer.encode(actions.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-.3, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}
        await run_episode(None, sample, tokenizer, infer, workspace, evaluator, **{**self.options, **kwargs})
        return sample, workspace, requests


class EpisodeTests(EpisodeCase):
    async def test_the_unchanged_start_sends_no_request_and_the_model_sees_the_same_result(self):
        # The same numbers from a real evaluator and from the file: every token the model reads is equal, but for
        # the time of the CPU checks, which only the evaluator ran.
        real, stored = Evaluator(.1), Evaluator(9.)
        shown = {}
        for name, evaluator, grade in (('real', real, None), ('stored', stored, self.grade)):
            sample, workspace, requests = await self.phase([LOOK, EVALUATE, LOOK], evaluator, max_turns=3,
                                                           start_grade=grade)
            self.assertEqual('cpu_check_time' in requests[-1], name == 'real')
            sample, workspace, requests = await self.phase([LOOK, EVALUATE, LOOK], evaluator, max_turns=3,
                                                           start_grade=grade, evaluate_cpu_time=False)
            shown[name] = requests, workspace.commands, sample
        self.assertEqual((len(real.sources), len(stored.sources)), (2, 0))
        self.assertEqual(shown['stored'][0], shown['real'][0])
        self.assertEqual(shown['stored'][1], ['look', 'look'])
        self.assertIn('latency_ms', shown['stored'][0][-1])
        for word in ('start_graded', 'timed_at', '2026-12-22', 'request-', 'pregraded'):
            self.assertNotIn(word, shown['stored'][0][-1])
        real, stored = shown['real'][2], shown['stored'][2]
        self.assertEqual(stored.reward, real.reward)
        self.assertEqual(stored.tokens, real.tokens)
        [candidate] = stored.metadata['tirx_candidates']
        self.assertEqual(candidate['report'][start_grade.MARKER]['service_request_id'], 'request-7')
        self.assertTrue(self.grade.record['used'])
        self.assertEqual(stored.metadata['tirx_performance_score']['median_latency_ms'], .1)
        self.assertEqual(start_grade.requests_saved(stored.metadata), 1)
        self.assertEqual(start_grade.requests_saved(real.metadata), 0)

    async def test_a_pass_states_its_speedup_over_the_start(self):
        for start_latency in (None, lambda: .1):
            sample, _, requests = await self.phase([EVALUATE, LOOK], Evaluator(.05), max_turns=2,
                                                   start_latency=start_latency)
            result = sample.metadata['tirx_events'][0]['observation']['tool_result']
            if start_latency is None:
                self.assertNotIn('start_kernel', json.dumps(result))
                self.assertIn('torch_ms', result)
                self.assertIn('speedup', result['best'])
                continue
            self.assertEqual(list(result)[:4], ['candidate', 'status', 'latency_ms', 'speedup_over_start_kernel'])
            self.assertEqual((result['speedup_over_start_kernel'], result['best']['speedup_over_start_kernel']), (2., 2.))
            self.assertIn('"speedup_over_start_kernel": 2.0', requests[-1])
            self.assertFalse({'torch_ms', 'speedup'} & {*result, *result['best']})

    async def test_the_shown_reference_never_waits(self):
        recorded = VARIANT.latency_ms
        self.assertEqual(start_grade.shown_reference(VARIANT, None), recorded)
        grade = make_grade(.2)
        self.assertEqual(start_grade.shown_reference(VARIANT, grade), recorded)  # a timing near the recorded one
        timing = grade.timing.result()[0]
        grade.timing = asyncio.get_running_loop().create_future()
        self.assertEqual(start_grade.shown_reference(VARIANT, grade), recorded)
        grade.timing.set_result(({**timing, 'off': 'timed off'}, None))
        self.assertEqual(start_grade.shown_reference(VARIANT, grade), .2)
        self.assertEqual((await start_grade.reward_reference(VARIANT, grade))['latency_ms'], .2)
        failed = asyncio.get_running_loop().create_future()
        failed.set_result((None, 'not timed: E'))
        grade.timing = failed
        self.assertEqual(start_grade.shown_reference(VARIANT, grade), recorded)

    async def test_the_start_is_no_incumbent_until_it_is_evaluated(self):
        stored = Evaluator(9.)
        sample, _, requests = await self.phase([LOOK, LOOK], stored, max_turns=2, start_grade=self.grade,
                                               evaluate_final_candidate=False)
        self.assertEqual(sample.metadata['tirx_candidates'], [])
        self.assertNotIn('tirx_best', sample.metadata)
        self.assertEqual(sample.reward, -1.)
        self.assertNotIn('"best"', requests[-1])
        # Never evaluated by the model, the finalizer evaluates it, from the file.
        sample, _, _ = await self.phase([LOOK], stored, max_turns=1, start_grade=self.grade)
        self.assertIn('tirx_terminal_evaluation', sample.metadata)
        self.assertEqual((sample.metadata['tirx_performance_score']['median_latency_ms'], stored.sources), (.1, []))

    async def test_changed_bytes_are_measured(self):
        evaluator = Evaluator(.05)
        sample, _, _ = await self.phase([EVALUATE, REWRITE, EVALUATE], evaluator, max_turns=3, start_grade=self.grade)
        self.assertEqual(evaluator.sources, ['rewritten'])
        first, second = sample.metadata['tirx_candidates']
        self.assertIn(start_grade.MARKER, first['report'])
        self.assertNotIn(start_grade.MARKER, second['report'])
        self.assertEqual(sample.metadata['tirx_performance_score']['median_latency_ms'], .05)
        self.assertEqual(start_grade.requests_saved(sample.metadata), 1)

    async def test_an_episode_waits_only_when_it_evaluates_the_unchanged_start(self):
        self.grade.timing = pending = asyncio.get_running_loop().create_future()
        evaluator = Evaluator(.05)
        sample, _, _ = await self.phase([LOOK, REWRITE, EVALUATE], evaluator, max_turns=3, start_grade=self.grade)
        self.assertEqual((evaluator.sources, sample.metadata['tirx_performance_score']['median_latency_ms']),
                         (['rewritten'], .05))
        # Two episodes evaluate it before it is timed: both wait for the one request, neither sends its own.
        evaluator = Evaluator(9.)
        episodes = [asyncio.create_task(self.phase([EVALUATE], evaluator, max_turns=1, start_grade=self.grade))
                    for _ in range(2)]
        done, _ = await asyncio.wait(episodes, timeout=.2)
        self.assertEqual(done, set())
        pending.set_result(make_grade().timing.result())
        for sample, _, _ in await asyncio.gather(*episodes):
            self.assertEqual(sample.metadata['tirx_performance_score']['median_latency_ms'], .1)
        self.assertEqual(evaluator.sources, [])

    async def test_a_failed_timing_falls_back_to_the_evaluator(self):
        self.grade.timing = asyncio.get_running_loop().create_future()
        self.grade.timing.set_result((None, 'not timed: TimeoutError'))
        evaluator = Evaluator(.1)
        sample, _, _ = await self.phase([EVALUATE], evaluator, max_turns=1, start_grade=self.grade)
        self.assertEqual(evaluator.sources, [VARIANT.source])
        self.assertNotIn(start_grade.MARKER, sample.metadata['tirx_candidates'][0]['report'])
        self.assertEqual(self.grade.record, {'used': False, 'reason': 'not timed: TimeoutError'})
        self.assertGreater(sample.reward, 0)

    async def test_a_drifted_judge_is_graded_against_the_timing_the_model_is_told(self):
        rewards = {}
        for name, start, off, actions, new in (
                ('3% faster judge, unchanged', .1 / 1.03, True, [EVALUATE], 9.),
                ('3% slower judge, 4% faster kernel', .103, True, [EVALUATE, REWRITE, EVALUATE], .103 / 1.04),
                ('3% faster judge, 1% faster kernel', .1 / 1.03, True, [REWRITE, EVALUATE], .1 / 1.03 / 1.01),
                ('check passed', .101, False, [EVALUATE, REWRITE, EVALUATE], .1 / 1.04)):
            grade = make_grade(start)
            if off:
                timing, _ = grade.timing.result()
                timing['off'] = 'off the recorded latency'
            sample, _, requests = await self.phase(actions + [LOOK], Evaluator(new), max_turns=len(actions) + 1,
                                                   start_grade=grade)
            meta = sample.metadata
            meta.update(start_kernel=VARIANT.id, tirx_start_kernel=VARIANT.record(),
                        tirx_start_reference=await start_grade.reward_reference(VARIANT, grade))
            terms = performance_reward.reward_terms(performance_reward.resolve_reward(), meta)
            self.assertEqual(terms['reference_ms'], start if off else .1)
            self.assertEqual(terms.get('reference_source'), 'fresh' if off else None)
            rewards[name] = performance_reward.apply_reward_formula(meta['tirx_performance_score'], terms)['reward']
            if actions[0] == EVALUATE:
                self.assertEqual(meta['tirx_candidates'][0]['report']['latency_ms'], start)
                self.assertIn(str(start), requests[1])  # what the model reads as the start's latency
        self.assertEqual([rewards[k] for k in ('3% faster judge, unchanged', '3% faster judge, 1% faster kernel')], [0., 0.])
        for name in ('3% slower judge, 4% faster kernel', 'check passed'):
            self.assertAlmostEqual(rewards[name], performance_reward.math.log(1.04))

    async def two_phases(self, actions, evaluator):
        sample, workspace, _ = await self.phase([EVALUATE], evaluator, max_turns=1, stop_on_correct=True,
                                                start_grade=self.grade)
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        sample, _, _ = await self.phase(actions, evaluator, state=(sample, workspace), max_turns=len(actions),
                                        start_grade=self.grade, continuation_observation={'tool_result': {}})
        return sample

    async def test_a_whole_episode_scores_the_stored_result(self):
        evaluator = Evaluator(.2)
        sample = await self.two_phases([REWRITE, EVALUATE], evaluator)  # slower, so the start stays the winner
        self.assertEqual(len(evaluator.sources), 1)
        self.assertEqual(sample.metadata['tirx_performance_score']['median_latency_ms'], .1)

    async def test_credit_uses_the_stored_latency_for_the_first_kernel(self):
        evaluator = Evaluator(.05)
        sample = await self.two_phases([REWRITE, EVALUATE], evaluator)
        mode, options = resolve('two_phase', None)
        summary = plan(sample.metadata, mode, options)['summary']
        self.assertAlmostEqual(summary['first_speedup'], CALIBRATION[TASK_ID][0] / .1)

    async def test_repeated_evaluates_with_and_without_evaluate_reuse(self):
        for reuse in (False, True):
            with self.subTest(evaluate_reuse=reuse):
                evaluator = Evaluator(9.)
                sample, _, requests = await self.phase([EVALUATE, EVALUATE, LOOK], evaluator, max_turns=3,
                                                       start_grade=self.grade, evaluate_reuse=reuse)
                self.assertEqual(evaluator.sources, [])
                self.assertEqual(json.dumps(REUSED_RESULT.format(candidate=1))[1:-1] in requests[-1], reuse)
                self.assertEqual(start_grade.requests_saved(sample.metadata), 1 if reuse else 2)

    async def test_reports_do_not_count_the_stored_result_as_this_episodes(self):
        stored, _, _ = await self.phase([EVALUATE], Evaluator(9.), max_turns=1, start_grade=self.grade)
        real, _, _ = await self.phase([EVALUATE], Evaluator(.1), max_turns=1)
        stages = {name: summarize(sample)['stages'] for name, sample in (('stored', stored), ('real', real))}
        self.assertIn('gpu_worker_reached', stages['real'])
        self.assertNotIn('gpu_worker_reached', stages['stored'])
        self.assertIn('before the episode', stages['stored']['correct']['evidence'])
        script, timeline = load_script('start_kernel_report'), load_script('rollout_timeline')
        with tempfile.TemporaryDirectory() as directory:
            rows = {}
            for name, sample in (('stored', stored), ('real', real)):
                sample.metadata.update(task=VARIANT.task, start_kernel=VARIANT.id, tirx_start_kernel=VARIANT.record())
                path = Path(directory) / name / 'train' / 'group-0-episode-0'
                path.mkdir(parents=True)
                (path / 'episode.json').write_text(json.dumps({'group_index': 0, 'metadata': sample.metadata}))
                row = script.episode_row(path / 'episode.json')
                rows[name] = row['start_measured_ms'], row['pregraded_candidates'], row['final_pregraded'], timeline.reused_requests(path)
        self.assertEqual(rows, {'stored': (None, 1, True, (0, 1)), 'real': (.1, 0, False, (0, 0))})


class StartCorrectTests(EpisodeCase):
    """"start_kernel_correct": an episode that verifies no kernel is graded as the unchanged start kernel."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.timings = 0

    async def graded(self, actions, evaluator, *, correct=True, grade='stored', reward_options=None, **options):
        """(metadata, terminal reward) of an episode as generate.py grades it."""
        grade = self.grade if grade == 'stored' else grade

        async def reference():
            self.timings += 1
            return await start_grade.reward_reference(VARIANT, grade)
        sample, _, requests = await self.phase(actions, evaluator, max_turns=len(actions), start_grade=grade,
                                               start_correct=reference if correct else None, **options)
        meta = sample.metadata
        meta.update(start_kernel=VARIANT.id, tirx_start_kernel=VARIANT.record(),
                    tirx_start_correct={'enabled': correct, **meta.get('tirx_start_correct', {})},
                    tirx_start_reference=await start_grade.reward_reference(VARIANT, grade))
        terms = performance_reward.reward_terms(performance_reward.resolve_reward(options=reward_options), meta)
        meta['tirx_performance_score'] = performance_reward.apply_reward_formula(performance_reward.withhold_unjudged(
            meta['tirx_performance_score'], terms, meta, VARIANT.sha256), terms)
        self.requests = requests
        return meta, meta['tirx_performance_score']['reward']

    @staticmethod
    def failed(kind='correctness'):
        return {'correct': False, 'eligible': True, 'numerically_correct': False, 'failure_kind': kind, 'error': 'x'}

    async def test_only_broken_kernels_earn_what_the_unchanged_start_earns(self):
        shown = {}
        for correct in (False, True):
            meta, reward = await self.graded([REWRITE, EVALUATE, LOOK], Evaluator(self.failed()), correct=correct)
            self.assertEqual(reward, 0. if correct else -1.)
            shown[correct] = self.requests
        self.assertEqual(shown[True], shown[False])  # the model reads the same
        score = meta['tirx_performance_score']
        self.assertEqual((score['sha256'], score['median_latency_ms'], score['start_kernel_unevaluated']),
                         (VARIANT.sha256, .1, {'latency_from': 'recorded'}))
        self.assertEqual(score['failure_kind'], 'no_verified_kernel')  # so no report counts a verified kernel
        self.assertEqual(meta['tirx_start_correct'], {'enabled': True, 'used': True})
        self.assertFalse({'tirx_best', 'tirx_report'} & set(meta))
        self.assertFalse(self.grade.record['used'])  # no evaluate was answered from the stored grade
        self.assertEqual(start_grade.requests_saved(meta), 0)
        evaluated, reward = await self.graded([EVALUATE, REWRITE, EVALUATE], Evaluator(self.failed()))
        self.assertEqual(reward, 0.)
        self.assertNotIn('start_kernel_unevaluated', evaluated['tirx_performance_score'])
        self.assertEqual(evaluated['tirx_performance_score']['median_latency_ms'], score['median_latency_ms'])

    async def test_an_episode_that_never_calls_evaluate(self):
        # Changed bytes: the finalizer evaluates them, and they fail.
        evaluator = Evaluator(self.failed())
        meta, reward = await self.graded([REWRITE, LOOK], evaluator)
        self.assertEqual((reward, evaluator.sources), (0., ['rewritten']))
        self.assertTrue(meta['tirx_start_correct']['used'])
        # Unchanged bytes: the finalizer's evaluate of them grades the episode, as before.
        meta, reward = await self.graded([LOOK], evaluator)
        self.assertEqual((reward, len(evaluator.sources)), (0., 1))
        self.assertEqual(meta['tirx_start_correct'], {'enabled': True})

    async def test_a_deleted_or_unusable_kernel_stays_a_failure(self):
        for problem in ('missing', 'too_large', 'read_failed'):
            with self.subTest(problem=problem), mock.patch.object(core, 'READ_RETRY_SECONDS', 0), \
                    mock.patch.object(core, 'read_kernel', mock.AsyncMock(return_value=(None, problem))):
                meta, reward = await self.graded([LOOK], Evaluator(9.))
                self.assertEqual(reward, -1.)
                self.assertNotIn('start_kernel_unevaluated', meta['tirx_performance_score'])
        self.assertEqual(self.timings, 0)

    async def test_an_ungraded_episode_stays_ungraded(self):
        for actions, reports in (([REWRITE, EVALUATE], [self.failed('cpu_check_timeout')]),
                                 ([REWRITE, EVALUATE, OTHER, EVALUATE],
                                  [self.failed(), self.failed('gpu_worker_memory')])):
            meta, reward = await self.graded(actions, Evaluator(*reports))
            self.assertIsNone(reward)
            self.assertEqual(meta['tirx_performance_score']['failure_kind'], 'ungraded')
            self.assertNotIn('used', meta['tirx_start_correct'])
        self.assertEqual(self.timings, 0)

    async def test_a_kernel_without_a_verdict_leaves_the_episode_ungraded_unless_another_beat_the_start(self):
        failed, lost = self.failed(), self.failed('cpu_check_timeout')
        gain = performance_reward.math.log(2.)
        rewrite, other, start = ([action, EVALUATE] for action in (REWRITE, OTHER, RESTORE))
        for name, actions, reports, expected in (
                ('ungraded, then broken', rewrite + other, [lost, failed], None),
                ('broken, then ungraded', rewrite + other, [failed, lost], None),
                ('ungraded, then the start evaluated', rewrite + start, [lost], None),
                ('ungraded, then slower than the start', rewrite + other, [lost, .2], None),
                ('ungraded, then within the bar', rewrite + other, [lost, .099], None),
                ('within the bar, then ungraded', rewrite + other, [.099, lost], None),
                ('ungraded, then faster', rewrite + other, [lost, .05], gain),
                ('faster, then ungraded', rewrite + other, [.05, lost], gain),
                ('ungraded, then the same bytes fail', rewrite + [EVALUATE], [lost, failed], 0.),
                ('ungraded, the same bytes fail, the start', rewrite + [EVALUATE] + start, [lost, failed], 0.),
                ('ungraded, then the same bytes are slower', rewrite + [EVALUATE], [lost, .2], 0.)):
            with self.subTest(name):
                meta, reward = await self.graded(actions, Evaluator(*reports))
                self.assertEqual(reward, expected)
                score = meta['tirx_performance_score']
                if expected is None:
                    [identity] = score['unjudged_candidates']
                    [candidate] = [c for c in meta['tirx_candidates'] if c['id'] == identity]
                    self.assertEqual(candidate['report']['failure_kind'], 'cpu_check_timeout')
                    self.assertNotIn('used', meta['tirx_start_correct'])
                    from .training import exclusion_causes
                    causes = exclusion_causes(mock.Mock(metadata=meta))
                    self.assertEqual([(c['candidate_id'], c['failure_kind']) for c in causes],
                                     [(identity, 'cpu_check_timeout')])
                    self.assertEqual(load_script('replay_grading_rule').replay(meta)[:3], ('ungraded',) * 3)
        # With the setting off it is graded as an episode from scratch.
        for reports, expected in (([lost, failed], None), ([failed, self.failed('compile_error')], -1.)):
            _, reward = await self.graded(rewrite + other, Evaluator(*reports), correct=False)
            self.assertEqual(reward, expected)
        _, reward = await self.graded(rewrite + other, Evaluator(lost, .2), correct=False)
        self.assertEqual(reward, 0.)

    async def test_a_deleted_kernel_fails_whatever_got_no_verdict(self):
        with mock.patch.object(core, 'read_kernel', mock.AsyncMock(
                side_effect=[('rewritten', None)] * 2 + [(None, 'missing')] * 3)):
            meta, reward = await self.graded([REWRITE, EVALUATE], Evaluator(self.failed('cpu_check_timeout')))
        self.assertEqual((reward, len(meta['tirx_candidates'])), (-1., 1))

    async def test_the_unchanged_start_is_graded_when_its_own_evaluation_was_lost(self):
        lost = self.failed('gpu_worker_memory')
        for actions in ([LOOK], [EVALUATE], [EVALUATE, REWRITE, EVALUATE, RESTORE]):
            evaluator = Evaluator(lost, self.failed()) if REWRITE in actions else Evaluator(lost)
            meta, reward = await self.graded(actions, evaluator, grade=None)
            self.assertEqual((reward, meta['tirx_performance_score']['failure_kind']), (0., 'no_verified_kernel'))
            self.assertTrue(meta['tirx_start_correct']['used'])
        meta, reward = await self.graded([REWRITE, EVALUATE, RESTORE], Evaluator(lost), grade=None)
        self.assertEqual((reward, meta['tirx_performance_score']['unjudged_candidates']), (None, [1]))
        _, reward = await self.graded([LOOK], Evaluator(lost), grade=None, correct=False)
        self.assertIsNone(reward)

    async def test_the_start_kernels_own_bytes_are_not_measured_again(self):
        lost = {**self.failed('gpu_worker_killed'), 'numerically_correct': None}
        deferred = {'delays_seconds': [0], 'horizon_seconds': 10, 'max_candidates': 2}
        for actions, reports, correct, sources, expected in (
                ([LOOK], [lost], True, [VARIANT.source], 0.),
                ([LOOK], [lost, .1], False, [VARIANT.source] * 2, 0.),
                # Other bytes still are, and one place of max_candidates is not taken by the start kernel.
                ([REWRITE, EVALUATE, RESTORE], [lost, lost, .05], True,
                 ['rewritten', VARIANT.source, 'rewritten'], performance_reward.math.log(2.))):
            evaluator = Evaluator(*reports)
            meta, reward = await self.graded(actions, evaluator, grade=None, correct=correct, deferred_remeasure=deferred)
            self.assertEqual((reward, evaluator.sources), (expected, sources))

    async def test_a_final_evaluation_without_a_sandbox(self):
        from .environment import SandboxInfrastructureError

        class Gone(Evaluator):
            async def __call__(self, source, metadata):
                if not self.latencies:
                    raise SandboxInfrastructureError('no sandbox')
                latency = self.latencies.pop(0)
                return latency if isinstance(latency, dict) else report(source, 1, latency)
        # The start kernel's bytes: known. New bytes: unknown, so only a kernel that beat the start is a grade.
        meta, reward = await self.graded([LOOK], Gone(), grade=None)
        self.assertEqual((reward, meta['tirx_terminal_sandbox_failure']), (0., 'no sandbox'))
        for evaluator in (Gone(), Gone(self.failed())):
            with self.assertRaises(SandboxInfrastructureError):
                await self.graded([REWRITE, EVALUATE, OTHER] if evaluator.latencies else [REWRITE], evaluator, grade=None)
        with self.assertRaises(SandboxInfrastructureError):
            await self.graded([REWRITE, EVALUATE, RESTORE], Gone(self.failed('cpu_check_timeout')), grade=None)
        _, reward = await self.graded([REWRITE, EVALUATE, OTHER], Gone(.05), grade=None)
        self.assertEqual(reward, performance_reward.math.log(2.))
        _, reward = await self.graded([REWRITE, EVALUATE, RESTORE], Gone(.2), grade=None)
        self.assertEqual(reward, 0.)
        meta, reward = await self.graded([REWRITE, EVALUATE, OTHER], Gone(.2), grade=None)
        self.assertEqual((reward, meta['tirx_performance_score']['unjudged_candidates']), (None, [None]))
        from .training import exclusion_causes
        [cause] = exclusion_causes(mock.Mock(metadata=meta))
        self.assertEqual((cause['failure_kind'], cause['stage']), ('sandbox_infrastructure', 'final_evaluation'))

    async def test_a_better_kernel_is_graded_as_before(self):
        rewards = []
        for correct in (False, True):
            meta, reward = await self.graded([REWRITE, EVALUATE], Evaluator(.05), correct=correct)
            self.assertNotIn('start_kernel_unevaluated', meta['tirx_performance_score'])
            rewards.append(reward)
        self.assertEqual(rewards, [performance_reward.math.log(2.)] * 2)

    async def test_without_a_timing_the_recorded_latency_is_the_grade_and_no_request_is_sent(self):
        failed = make_grade()
        failed.timing = asyncio.get_running_loop().create_future()
        failed.timing.set_result((None, 'not timed: TimeoutError'))
        for grade in (None, failed):
            evaluator = Evaluator(self.failed())
            meta, reward = await self.graded([REWRITE, EVALUATE], evaluator, grade=grade)
            self.assertEqual((reward, evaluator.sources), (0., ['rewritten']))
            self.assertEqual(meta['tirx_performance_score']['start_kernel_unevaluated'], {'latency_from': 'recorded'})
            self.assertEqual(meta['tirx_performance_score']['median_latency_ms'], VARIANT.latency_ms)

    async def test_a_drifted_judge_grades_it_as_unchanged(self):
        for latency in (.1 / 1.05, .105):
            grade = make_grade(latency)
            grade.timing.result()[0]['off'] = 'off the recorded latency'
            meta, reward = await self.graded([REWRITE, EVALUATE], Evaluator(self.failed()), grade=grade)
            score = meta['tirx_performance_score']
            self.assertEqual((reward, score['median_latency_ms'], score['start_kernel_unevaluated']),
                             (0., latency, {'latency_from': 'timing'}))

    async def test_doing_nothing_earns_exactly_nothing_without_a_speedup_bar(self):
        # A timing a little faster than the recorded latency, not off it: the reward compares with the recorded
        # one, and so does the latency of the start kernel nobody evaluated.
        for bar in (0., .02):
            meta, reward = await self.graded([REWRITE, EVALUATE], Evaluator(self.failed()), grade=make_grade(.0995),
                                             reward_options={'start_min_speedup': bar})
            score = meta['tirx_performance_score']
            self.assertEqual((reward, score['median_latency_ms']), (0., score['reward_formula']['reference_ms']))

    async def test_a_group_of_twenty_with_mixed_outcomes(self):
        failed, lost = self.failed(), self.failed('cpu_check_timeout')

        async def group(correct):
            episodes = ([await self.graded([REWRITE, EVALUATE], Evaluator(.05), correct=correct)] * 2   # twice as fast
                        + [await self.graded([EVALUATE], Evaluator(9.), correct=correct)] * 4            # evaluated the start
                        + [await self.graded([REWRITE, EVALUATE], Evaluator(failed), correct=correct)] * 9
                        + [await self.graded([REWRITE, EVALUATE], Evaluator(lost), correct=correct)] * 2)  # ungraded
            with mock.patch.object(core, 'read_kernel', mock.AsyncMock(return_value=(None, 'missing'))):
                episodes += [await self.graded([LOOK], Evaluator(9.), correct=correct)] * 3                # deleted
            scores = [meta['tirx_performance_score'] for meta, _ in episodes if meta['tirx_performance_score']['reward'] is not None]
            return scores, performance_reward.group_advantages(scores, excluded=20 - len(scores))
        scores, values = await group(True)
        self.assertEqual([s['reward'] for s in scores], [performance_reward.math.log(2.)] * 2 + [0.] * 13 + [-1.] * 3)
        self.assertEqual(len(set(values[2:15])), 1)  # the start kernel's value, evaluated or not
        self.assertGreater(values[0], values[2])
        self.assertGreater(values[2], values[15])
        before, _ = await group(False)
        self.assertEqual([s['reward'] for s in before], [performance_reward.math.log(2.)] * 2 + [0.] * 4 + [-1.] * 12)
        with self.assertRaisesRegex(ValueError, 'Mixed reward formula'):  # training.py withholds such a group
            performance_reward.group_advantages(before[:9] + scores[9:], excluded=2)

    async def test_only_a_graded_failure_takes_the_score(self):
        timing = await start_grade.reward_reference(VARIANT, None)
        for reward in (None, 1.):
            with self.assertRaises(ValueError):
                performance_reward.start_kernel_score({'reward': reward, 'task_id': TASK_ID}, VARIANT.sha256, timing)

    async def test_reports_tell_it_from_an_evaluated_start(self):
        from .rollout_progress import episode_outcome
        script = load_script('start_kernel_report')
        rows = []
        with tempfile.TemporaryDirectory() as directory:
            for number, actions in enumerate(([REWRITE, EVALUATE], [EVALUATE])):
                meta, _ = await self.graded(actions, Evaluator(self.failed()))
                meta['task'] = VARIANT.task
                path = Path(directory) / 'run/train' / f'group-0-episode-{number}'
                path.mkdir(parents=True)
                (path / 'episode.json').write_text(json.dumps({'group_index': 0, 'metadata': meta}))
                rows.append(script.episode_row(path / 'episode.json'))
                sample = mock.Mock(metadata=meta)
                self.assertEqual(episode_outcome(sample, [mock.Mock(status='COMPLETED', metadata={})], None)[:2],
                                 ('graded', number == 1))
        self.assertEqual([(r['bin'], r['start_evaluated'], r['final_ms']) for r in rows],
                         [('start', False, None), ('same', True, .1)])
        [group] = script.group_rows(rows)
        self.assertEqual((group['start'], group['fail'], group['bins_vary']), (1, 0, False))


class StartCorrectSettingTests(unittest.TestCase):
    def test_the_default_follows_the_reward_and_the_record_must_have_passed(self):
        counts = start_grade.counts_as_correct
        self.assertTrue(counts({}, VARIANT, True))
        self.assertFalse(counts({}, VARIANT, False))
        self.assertFalse(counts({'start_kernel_correct': False}, VARIANT, True))
        self.assertFalse(counts({}, None, True))
        for config, gate_log in (({'start_kernel_correct': 'yes'}, True), ({'start_kernel_correct': True}, False)):
            with self.assertRaises(ValueError):
                counts(config, None, gate_log)
        with tempfile.TemporaryDirectory() as scratch:
            with self.assertRaisesRegex(ValueError, 'no correctness record'):
                counts({}, VARIANT, True, Path(scratch))
            start_grade.write_json(Path(scratch) / f'{VARIANT.sha256}.json', correctness(correct=False))
            with self.assertRaisesRegex(ValueError, 'its correctness check failed'):
                counts({}, VARIANT, True, Path(scratch))
            self.assertFalse(counts({'start_kernel_correct': False}, VARIANT, True, Path(scratch)))


@unittest.skipUnless(importlib.util.find_spec('kcoral'), 'needs the judge client')
class CheckScriptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.script = load_script('check_start_kernels')
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.output, self.slept = Path(scratch.name), []

    async def check(self, evaluator):
        async def sleep(seconds):
            self.slept.append(seconds)
        self.printed = io.StringIO()
        with redirect_stdout(self.printed):
            return await self.script.check(VARIANT, evaluator, start_grade.evaluator_identity(VARIANT, IMAGE, RUNTIME),
                                           self.output, sleep)

    def stored(self):
        return start_grade.load_correctness(VARIANT, self.output / 'correctness')

    async def test_one_request_writes_a_record_an_episode_uses(self):
        evaluator = Evaluator(VARIANT.latency_ms)
        self.assertTrue(await self.check(evaluator))
        self.assertEqual(evaluator.sources, [VARIANT.source])
        record, reason = self.stored()
        self.assertEqual((record['report']['correct'], record['large_compile'], reason), (True, False, None))
        self.assertNotIn('update latency_ms', self.printed.getvalue())
        self.assertIn('worker_steps', (self.output / f'{VARIANT.id}.json').read_text())  # the full report, kept aside
        await self.check(Evaluator(VARIANT.latency_ms / 1.2))
        self.assertIn('update latency_ms', self.printed.getvalue())

    async def test_a_failure_is_stored_and_no_verdict_is_not(self):
        failed = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness'}
        self.assertFalse(await self.check(Evaluator(failed)))
        self.assertIs(self.stored()[0]['report']['correct'], False)
        self.assertEqual(start_grade.failed_kernels(self.output / 'correctness'), [VARIANT.sha256])
        (self.output / 'correctness' / f'{VARIANT.sha256}.json').unlink()
        with self.assertRaisesRegex(RuntimeError, 'no verdict: cpu_check_timeout'):
            await self.check(Evaluator({**failed, 'numerically_correct': None, 'failure_kind': 'cpu_check_timeout'}))
        self.assertEqual(self.stored(), (None, 'no correctness record'))

    async def test_an_unanswered_evaluate_is_sent_again(self):
        from .kcoral_evaluator import RETRYABLE_JUDGE_ERRORS, EvaluationInfrastructureError
        passing, calls = Evaluator(VARIANT.latency_ms), []

        async def busy_once(source, metadata):
            calls.append(source)
            if len(calls) == 1:
                raise EvaluationInfrastructureError(next(iter(RETRYABLE_JUDGE_ERRORS)))
            return await passing(source, metadata)
        await self.check(busy_once)
        self.assertEqual((len(calls), self.slept), (2, [30]))


@unittest.skipUnless(importlib.util.find_spec('kcoral') and importlib.util.find_spec('torch'),
                     'needs the controller environment')
class GenerateTests(unittest.IsolatedAsyncioTestCase):
    """generate() itself, its model, sandbox and evaluator faked: the config key reaches run_episode."""
    ready = None  # what the sandbox's worker said when it was ready

    async def test_only_check_reuse_looks_for_the_step_record_and_hands_it_to_the_sandbox(self):
        from . import start_steps
        record, said = {'path': '/p', 'sha256': 'd'}, {'available': True}
        gone = {'available': False, 'reason': 'the sandbox did not get the record: gone'}
        with tempfile.TemporaryDirectory() as scratch:
            for name, setting, ready, found, given, told in (
                    ('off', {}, None, 0, {}, None), ('on', {'check_reuse': True}, {'ready': True}, 1,
                                                     {'check_reuse': True, 'start_steps': record}, said),
                    ('lost', {'check_reuse': True}, {'start_steps_unused': 'gone'}, 1,
                     {'check_reuse': True, 'start_steps': record}, gone)):
                with self.subTest(name), mock.patch.object(start_steps, 'find', return_value=(record, said)) as find, \
                        mock.patch.object(self, 'ready', ready):
                    sample, _, _ = await self.run_generate(Path(scratch) / name, **setting)
                    self.assertEqual(find.call_count, found)
                    self.assertEqual([{k: one[k] for k in ('check_reuse', 'start_steps') if k in one} for one in self.sandboxes], [given])
                    self.assertEqual(sample.metadata.get('tirx_start_steps'), told)

    async def test_the_evaluator_can_ask_for_the_seconds_of_kept_steps(self):
        class Asking:
            kept_seconds = None

            def __init__(self, evaluator):
                self.evaluator = evaluator

            async def __call__(self, source, metadata):
                asked.append(self.kept_seconds and await self.kept_seconds('a' * 64))
                return await self.evaluator(source, metadata)
        long = {'long_check_from_probe': True, 'sandbox_command_seconds': 900}
        with tempfile.TemporaryDirectory() as scratch:
            for number, (setting, seconds) in enumerate((({'check_reuse': True}, None), (long, None), ({'check_reuse': True, **long}, 700.))):
                asked = []
                await self.run_generate(Path(scratch) / str(number), wrap=Asking, **setting)
                self.assertEqual(asked, [seconds])

    async def run_generate(self, directory, latency=None, source=VARIANT.source, wrap=lambda evaluator: evaluator,
                           **setting):
        import sys
        import types
        from . import explore_b200, generate
        from .test_core import QwenTokenizer, qwen_observation, tool_call
        from slime.utils.types import Sample as SlimeSample

        directory.mkdir()
        self.sandboxes = sandboxes = []  # the arguments of each
        config = {'runtime_id': 'r', 'judge_url': 'u', 'context_tokens': 131072, 'episode_turns': 180,
                  'episode_generated_tokens': 163840, 'episode_seconds': 5400, 'compaction': False,
                  'low_context_tokens': 4096, 'turn_generation_tokens': 6144, 'observation_lines': 120, **setting}
        (directory / 'config.json').write_text(json.dumps(config))
        (directory / 'runtime.json').write_text(json.dumps(
            {'runtime_id': 'r', 'images': {task_registry.get_task(VARIANT.task).sandbox['image']: IMAGE}}))
        row = start_kernel.row(VARIANT.id, 180, 131072)
        sample = SlimeSample(index=0, group_index=0, rollout_id=0, prompt=row['prompt'], metadata=row['metadata'])
        actions, evaluator = [tool_call('evaluate'), tool_call('submit')], Evaluator(
            *(latency if isinstance(latency, list) else [latency or start_kernel.get_variant(VARIANT.id).latency_ms]))
        tokenizer = QwenTokenizer()
        reads = list(source) if isinstance(source, list) else [source]  # kernel.py at each read, then the last again

        class Sandbox:
            ready = self.ready

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_):
                return None

            async def run(self, command):
                return {'exit_code': 0, 'output': '700.0' if 'kept = {}' in command else '', 'timed_out': False}

            async def artifact(self):
                return reads.pop(0) if len(reads) > 1 else reads[0]

            async def snapshot(self, path):
                return None

        async def post(url, request, **_):
            tokens = tokenizer.encode(actions.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-.3, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}, 'weight_version': '1'}}
        rollout = types.ModuleType('slime.rollout.sglang_rollout')
        rollout.GenerateState = lambda args: types.SimpleNamespace(tokenizer=tokenizer)
        args = types.SimpleNamespace(rollout_max_context_len=131072, sglang_router_ip='h', sglang_router_port=1)
        environment = {'TIRX_RL_CONFIG': str(directory / 'config.json'), 'TIRX_RL_OUTPUT': str(directory),
                       'TIRX_TASK_RUNTIME': str(directory / 'runtime.json'), 'TIRX_SANDBOX_BACKEND': 'docker',
                       'TIRX_RL_RUNTIME': str(directory.parent / 'runtime')}
        with mock.patch.dict('os.environ', environment), \
                mock.patch.dict(sys.modules, {'slime.rollout.sglang_rollout': rollout}), \
                mock.patch('slime.utils.http_utils.post', post), \
                mock.patch.object(explore_b200, 'observation_formatter', lambda *_: qwen_observation), \
                mock.patch.object(explore_b200, 'assistant_turn_end', lambda *_: '<|im_end|>'), \
                mock.patch.object(generate, 'make_environment', lambda *_, **given: sandboxes.append(given) or Sandbox()), \
                mock.patch('examples.tirx_agent.checked_evaluator.CheckedEvaluator',
                           side_effect=lambda *_, **__: wrap(evaluator)) as self.made:
            segments = await generate.generate(args, sample, {'temperature': 1})
        return sample, segments, evaluator

    async def test_the_config_key_puts_the_gpu_before_the_cpu_retry(self):
        with tempfile.TemporaryDirectory() as scratch:
            for name, setting, expected in (('absent', {}, False), ('on', {'gpu_before_cpu_retry': True, 'evaluate_reuse': True}, True)):
                await self.run_generate(Path(scratch) / name, **setting)
                self.assertIs(self.made.call_args.kwargs['gpu_before_retry'], expected)
            with self.assertRaisesRegex(ValueError, 'gpu_before_cpu_retry must be true or false'):
                await self.run_generate(Path(scratch) / 'wrong', gpu_before_cpu_retry='yes')
            for name, setting in (('no-reuse', {}), ('reuse-off', {'evaluate_reuse': False})):
                with self.assertRaisesRegex(ValueError, 'gpu_before_cpu_retry requires evaluate_reuse'):
                    await self.run_generate(Path(scratch) / name, gpu_before_cpu_retry=True, **setting)

    async def test_a_broken_kernel_is_graded_as_the_start_and_trained(self):
        with tempfile.TemporaryDirectory() as scratch:
            for name, setting, reward in (('default', {}, 0.), ('off', {'start_kernel_correct': False}, -1.)):
                sample, segments, _ = await self.run_generate(
                    Path(scratch) / name, latency=StartCorrectTests.failed(), source='broken', **setting)
                self.assertEqual((sample.reward, {s.reward for s in segments}), (reward, {reward}))
                self.assertEqual(sample.metadata['tirx_start_correct'], {'enabled': reward == 0., 'used': reward == 0.})
                self.assertEqual('start_correct' in sample.metadata['tirx_performance_score']['reward_formula'], reward == 0.)
                self.assertEqual(sample.metadata['tirx_start_reference']['source'], 'recorded')

    async def test_a_lost_kernel_beside_one_that_did_not_beat_the_start_is_excluded(self):
        lost = StartCorrectTests.failed('cpu_check_timeout')
        slower = start_kernel.get_variant(VARIANT.id).latency_ms * 2
        with tempfile.TemporaryDirectory() as scratch:
            for name, last, setting, reward in (('slower', slower, {}, None), ('off', slower, {'start_kernel_correct': False}, 0.),
                                                ('faster', slower / 4, {}, performance_reward.math.log(2.))):
                sample, segments, _ = await self.run_generate(
                    Path(scratch) / name, latency=[lost, last], source=['lost', 'last'], **setting)
                self.assertEqual([c['report'].get('correct') for c in sample.metadata['tirx_candidates']], [False, True])
                if reward is None:
                    [placeholder] = segments
                    self.assertTrue(placeholder.remove_sample)
                    self.assertEqual(placeholder.metadata['tirx_excluded']['failure_kinds'], ['cpu_check_timeout'])
                    self.assertIsNone(sample.metadata['tirx_performance_score']['reward'])
                else:
                    self.assertAlmostEqual(sample.reward, reward)

    async def test_an_unreadable_report_leaves_an_earlier_correct_kernel_graded(self):
        latency = start_kernel.get_variant(VARIANT.id).latency_ms
        lost = StartCorrectTests.failed('gpu_worker_unreadable')
        with tempfile.TemporaryDirectory() as scratch:
            sample, _, _ = await self.run_generate(Path(scratch) / 'earlier', latency=[latency / 4, lost], source=['first', 'last'])
            self.assertEqual([c['report'].get('failure_kind') for c in sample.metadata['tirx_candidates']],
                             [None, 'gpu_worker_unreadable'])
            self.assertAlmostEqual(sample.reward, performance_reward.math.log(4.))
            sample, [placeholder], _ = await self.run_generate(Path(scratch) / 'alone', latency=[lost], source='only')
            self.assertTrue(placeholder.remove_sample)  # excluded, never -1
            self.assertEqual(placeholder.metadata['tirx_excluded']['failure_kinds'], ['gpu_worker_unreadable'])

    async def test_a_judge_that_stays_away_ends_the_episode(self):
        # Refused at once each time: such attempts use up no JudgeWindow.
        from . import kcoral_evaluator
        slower = start_kernel.get_variant(VARIANT.id).latency_ms * 2

        def away(evaluator, after):
            async def evaluate(source, metadata):
                if len(evaluator.sources) >= after:
                    raise kcoral_evaluator.EvaluationInfrastructureError(kcoral_evaluator.JUDGE_DISCONNECTED)
                return await Evaluator.__call__(evaluator, source, metadata)
            return evaluate
        with tempfile.TemporaryDirectory() as scratch, mock.patch.object(kcoral_evaluator, 'retry_pause', return_value=.02), \
                mock.patch.object(kcoral_evaluator, 'judge_wait_seconds', return_value=.3):
            for name, latency, after, kinds in (('never', 1., 0, ['wait_cap_no_candidate']), ('faster', slower / 4, 1, None),
                                                ('slower', slower, 1, ['judge_unavailable'])):
                with self.subTest(name):
                    began = time.monotonic()
                    sample, segments, evaluator = await asyncio.wait_for(self.run_generate(
                        Path(scratch) / name, latency=latency, source=['first', 'last'], wrap=lambda e: away(e, after),
                        episode_clock='model', episode_seconds=1, episode_wait_cap=1), 30)
                    self.assertGreaterEqual(time.monotonic() - began, 1)
                    if kinds is None:  # graded on the kernel that was judged
                        self.assertAlmostEqual(sample.reward, performance_reward.math.log(2.))
                        self.assertIn('last evaluation', sample.metadata['tirx_terminal_judge_failure'])
                    else:
                        [placeholder] = segments
                        self.assertTrue(placeholder.remove_sample)
                        self.assertEqual(placeholder.metadata['tirx_excluded']['failure_kinds'], kinds)

    async def test_a_long_slot_queue_does_not_count_as_a_judge_that_stays_away(self):
        # The last evaluation is refused as busy five times, each time after a wait for a slot longer than the judge wait.
        from . import kcoral_evaluator
        faster, refused = start_kernel.get_variant(VARIANT.id).latency_ms / 4, []

        def queued(evaluator):
            async def evaluate(source, metadata):
                if evaluator.sources and len(refused) < 5:
                    await asyncio.sleep(.4)
                    error = kcoral_evaluator.EvaluationInfrastructureError(kcoral_evaluator.JUDGE_BUSY)
                    error.submitted_at = time.monotonic()
                    refused.append(time.monotonic())
                    raise error
                return await Evaluator.__call__(evaluator, source, metadata)
            return evaluate
        with tempfile.TemporaryDirectory() as scratch, mock.patch.object(kcoral_evaluator, 'retry_pause', return_value=.02), \
                mock.patch.object(kcoral_evaluator, 'judge_wait_seconds', return_value=.3):
            sample, _, evaluator = await self.run_generate(
                Path(scratch) / 'queued', latency=[StartCorrectTests.failed(), faster], source=['first', 'last'], wrap=queued,
                episode_clock='model', episode_seconds=1, episode_wait_cap=1)
        self.assertGreater(refused[-1] - refused[0], 1)
        self.assertEqual((len(refused), evaluator.sources), (5, ['first', 'last']))
        self.assertNotIn('tirx_terminal_judge_failure', sample.metadata)
        self.assertAlmostEqual(sample.reward, performance_reward.math.log(4.))

    async def test_the_config_key_selects_the_shared_grade(self):
        requests = []

        async def time_kernel(variant, large_compile, image, runtime, judge_url, directory):
            requests.append((variant.id, large_compile, judge_url, directory.parent.name))
            if fail:
                raise RuntimeError('judge down')
            return timed(variant.latency_ms * drift)
        with tempfile.TemporaryDirectory() as scratch, mock.patch.object(start_grade, 'time_kernel', time_kernel), \
                mock.patch.object(start_grade, 'judge_versions', mock.AsyncMock(return_value={})):
            scratch, fail, drift = Path(scratch), True, 1
            off, off_segments, asked = await self.run_generate(scratch / 'off')
            self.assertEqual((len(asked.sources), requests), (1, []))
            self.assertNotIn('tirx_start_grade', off.metadata)
            failed, _, asked = await self.run_generate(scratch / 'failed', start_kernel_pregraded=True)
            self.assertEqual((len(asked.sources), len(requests)), (1, 1))
            fail = False
            start_grade._timings.clear()
            on, on_segments, asked = await self.run_generate(scratch / 'on', start_kernel_pregraded=True)
            self.assertEqual((len(asked.sources), len(requests)), (0, 2))
            start_grade._timings.clear()  # another run: it reads the file
            again, _, asked = await self.run_generate(scratch / 'again', start_kernel_pregraded=True)
            self.assertEqual((len(asked.sources), len(requests)), (0, 2))
            drift = 1 / 1.03
            start_grade._timings.clear()
            for path in (scratch / 'runtime/start-timings').glob('*.json'):
                path.unlink()
            with redirect_stdout(io.StringIO()):
                drifted, _, asked = await self.run_generate(scratch / 'drifted', start_kernel_pregraded=True)
            self.assertEqual((len(asked.sources), len(requests)), (0, 4))
        recorded = start_kernel.get_variant(VARIANT.id).latency_ms
        for sample, source, timed_ms in ((off, 'recorded', None), (failed, 'recorded', None), (on, 'recorded', recorded),
                                         (again, 'recorded', recorded), (drifted, 'fresh', recorded / 1.03)):
            reference = sample.metadata['tirx_start_reference']
            self.assertEqual((reference['source'], reference['recorded_ms'], reference['timed_ms']), (source, recorded, timed_ms))
            self.assertEqual(sample.metadata['tirx_performance_score']['reward_formula']['reference_ms'], reference['latency_ms'])
            self.assertEqual(sample.reward, 0.)  # unchanged, on any judge
            self.assertEqual(sample.metadata['tirx_start_correct'], {'enabled': True, 'used': False})
            self.assertTrue(sample.metadata['tirx_performance_score']['reward_formula']['start_correct'])
        self.assertEqual(requests[1], (VARIANT.id, False, 'u', 'start-timings'))
        self.assertEqual({k: failed.metadata['tirx_start_grade'][k] for k in ('used', 'reason')},
                         {'used': False, 'reason': 'not timed: RuntimeError'})
        for sample in (on, again):
            self.assertTrue(sample.metadata['tirx_start_grade']['used'])
        self.assertEqual((on.metadata['tirx_termination'], on.reward), (off.metadata['tirx_termination'], off.reward))
        self.assertEqual(on.metadata['tirx_termination'], 'submitted')
        self.assertEqual([s.tokens for s in on_segments], [s.tokens for s in off_segments])


if __name__ == '__main__':
    unittest.main()
