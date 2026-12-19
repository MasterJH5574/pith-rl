"""A judge serving several GPUs (machine.json evaluation_gpus, reward_gpu_uuid).

Which measures a recheck keeps, which GPU a sandbox binds, the per-GPU canary marker, the liveness
checks and the measure telemetry; and, for each, that with today's single GPU nothing changes.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass, make_dataclass
from hashlib import sha256
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

from . import performance_reward
from .performance_reward import (DEVICE, DEVICES, OFF_REWARD_DEVICE_RETRIES, final_evaluation, judge_devices,
                                 recheck_record, reusable_recheck, score_rechecks)
from .test_performance_reward import SHA, SOURCE, TASK, reports

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
OTHER = '0a0b0c0d-0000-1111-2222-333344445555'  # a second judge GPU, not calibrated


def setUpModule():
    # kcoral_slot() takes its request slots under the required TIRX_RL_RUNTIME (as test_b200).
    global SLOTS, ENVIRONMENT
    SLOTS = tempfile.TemporaryDirectory()
    ENVIRONMENT = mock.patch.dict('os.environ', {'TIRX_RL_RUNTIME': SLOTS.name})
    ENVIRONMENT.start()


def tearDownModule():
    ENVIRONMENT.stop()
    SLOTS.cleanup()


def two_gpus():
    """The judge lists a second GPU; the reward GPU stays the calibrated one."""
    return mock.patch.object(performance_reward, 'DEVICES', (DEVICE, OTHER))


class MachineDevicesTests(unittest.TestCase):
    def test_todays_machine_json_is_one_gpu_that_is_the_reward_gpu(self):
        machine = json.loads((BASE / 'machine.json').read_text())
        self.assertEqual(DEVICES, (DEVICE,))
        self.assertEqual(DEVICE, machine['evaluation_gpu_uuid'])  # the UUID every earlier check pinned

    def test_a_device_list_must_name_the_reward_gpu_once_in_torch_form(self):
        good = {'evaluation_gpus': [DEVICE, OTHER], 'reward_gpu_uuid': DEVICE, 'evaluation_gpu_uuid': DEVICE}
        self.assertEqual(judge_devices(good), ((DEVICE, OTHER), DEVICE))
        for change in ({'evaluation_gpus': []}, {'evaluation_gpus': [DEVICE, DEVICE]},
                       {'evaluation_gpus': [DEVICE, 'GPU-' + OTHER]}, {'evaluation_gpus': [DEVICE, OTHER.upper()]},
                       {'evaluation_gpus': DEVICE}, {'reward_gpu_uuid': 'missing'},
                       {'evaluation_gpu_uuid': OTHER}, {'reward_gpu_uuid': OTHER}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                judge_devices({**good, **change})


class RecheckDeviceTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_gpu_a_recheck_on_an_unknown_device_is_refused_without_a_repeat(self):
        # Parity: with one judge GPU no slot is ever repeated for its device; an unlisted device is
        # refused by score_rechecks as before (the judge client refuses it first in production).
        rows = reports([1, 1.01, 1.02])
        rows[1]['device_uuid'] = OTHER
        evaluate = AsyncMock(side_effect=rows)
        r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
        self.assertEqual(evaluate.await_count, 3)
        self.assertEqual(r['performance_score']['failure_kind'], 'unverified_recheck')
        self.assertEqual(r['performance_score']['infrastructure_retries'], [])

    async def test_one_gpu_the_score_records_the_reward_gpu_for_each_check(self):
        r = await final_evaluation(AsyncMock(side_effect=reports([1, 1.01, 1.02])), SOURCE, {'task_id': TASK})
        self.assertEqual(r['performance_score']['device_uuids'], [DEVICE] * 3)
        self.assertEqual(r['performance_score']['infrastructure_retries'], [])

    async def test_a_check_on_another_listed_gpu_is_measured_again(self):
        rows = reports([1, 1.01, 1.02, 1.03])
        rows[1]['device_uuid'] = OTHER
        retries, remaining = [], iter(rows)

        async def recorded(*args):
            retries.append(performance_reward.RECHECK_RETRY.get())
            return next(remaining)
        evaluate = AsyncMock(side_effect=recorded)
        with two_gpus():
            r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
        score = r['performance_score']
        self.assertEqual(evaluate.await_count, 4)
        self.assertEqual(retries, [False, False, True, False])  # the repeat goes to the front of our queue
        self.assertEqual(score['device_uuids'], [DEVICE] * 3)
        self.assertEqual(score['latencies_ms'], [1, 1.02, 1.03])
        self.assertEqual(score['infrastructure_retries'],
                         [{'slot': 1, 'failure_kind': 'off_reward_device', 'device_uuid': OTHER,
                           'verdict_failure_kind': None}])
        self.assertIsNotNone(score['reward'])

    async def test_a_verdict_on_another_listed_gpu_is_not_scored(self):
        # A failed check off the reward GPU is set aside like a passing one: rechecks are the reward GPU's.
        failed = {**reports([1])[0], 'correct': False, 'eligible': False, 'failure_kind': 'correctness',
                  'device_uuid': OTHER}
        evaluate = AsyncMock(side_effect=[failed, *reports([1, 1.01, 1.02])])
        with two_gpus():
            r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
        self.assertEqual(evaluate.await_count, 4)
        self.assertEqual(r['performance_score']['device_uuids'], [DEVICE] * 3)
        self.assertEqual(r['performance_score']['infrastructure_retries'][0]['verdict_failure_kind'], 'correctness')

    async def test_a_slot_that_never_reaches_the_reward_gpu_leaves_the_episode_ungraded(self):
        off = {**reports([1])[0], 'device_uuid': OTHER}
        evaluate = AsyncMock(return_value=off)
        with two_gpus():
            r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
        score = r['performance_score']
        self.assertEqual(evaluate.await_count, OFF_REWARD_DEVICE_RETRIES + 1)
        self.assertEqual((score['reward'], score['failure_kind'], r['failure_kind']),
                         (None, 'unverified_recheck', 'unverified_recheck'))
        self.assertIn('never ran on the reward GPU', score['error'])

    async def test_reports_without_a_device_stand_as_they_are(self):
        # A build verdict or a timeout reached no GPU measure: no repeat for its device.
        built = {'correct': False, 'eligible': False, 'failure_kind': 'compile_error'}
        evaluate = AsyncMock(return_value=built)
        with two_gpus():
            r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
        self.assertEqual(evaluate.await_count, 1)
        self.assertEqual(r['performance_score']['reward'], -1.)

    def test_score_rechecks_still_requires_the_reward_gpu(self):
        rows = reports([1, 1, 1])
        rows[2]['device_uuid'] = OTHER
        with two_gpus(), self.assertRaises(performance_reward.UnverifiedRecheck):
            score_rechecks(TASK, SHA, rows)


class RecheckReuseDeviceTests(unittest.IsolatedAsyncioTestCase):
    async def record(self):
        report = await final_evaluation(AsyncMock(side_effect=reports([1, 1.01, 1.02])), SOURCE, {'task_id': TASK})
        return recheck_record(TASK, SHA, report, {'candidate_id': 1})

    async def test_a_triple_is_reused_only_from_the_reward_gpu(self):
        record = await self.record()
        self.assertTrue(reusable_recheck(record, TASK, SHA))
        score = record['report']['performance_score']
        for devices in ([DEVICE, DEVICE, OTHER], [DEVICE, DEVICE], 'x'):
            with self.subTest(devices=devices):
                changed = {**record, 'report': {**record['report'], 'performance_score': {**score, 'device_uuids': devices}}}
                self.assertFalse(reusable_recheck(changed, TASK, SHA))

    async def test_an_earlier_record_without_device_uuids_is_judged_by_its_report(self):
        # Records from before device_uuids existed: their scorer required all three on its DEVICE.
        record = await self.record()
        score = dict(record['report']['performance_score'])
        del score['device_uuids']
        legacy = {**record, 'report': {**record['report'], 'performance_score': score}}
        self.assertTrue(reusable_recheck(legacy, TASK, SHA))
        moved = {**legacy, 'report': {**legacy['report'], 'device_uuid': OTHER}}
        self.assertFalse(reusable_recheck(moved, TASK, SHA))


class JudgeClientDeviceTests(unittest.TestCase):
    def evaluate_on(self, device, **kwargs):
        from . import kcoral_evaluator as module
        from .test_b200 import DIGESTS, evaluate, judge_hashes, make_evaluator
        root = tempfile.mkdtemp()
        evaluator = make_evaluator(root, **kwargs)
        src = 'candidate'
        report = {'sha256': sha256(src.encode()).hexdigest(), 'task_id': evaluator.task_id, 'correct': False,
                  'reference_sha256': evaluator.hashes[evaluator.reference_name]}
        telemetry = {'before': {'sm_clock_mhz': 1965}, 'after': {'sm_clock_mhz': 1950}}
        envelope = {'exit_code': 0, 'stdout': json.dumps(report), 'stderr': '', 'source_hashes': judge_hashes(evaluator, src),
                    'device_uuid': device, 'isolation': 'test', 'artifact_sha256': DIGESTS, 'gpu_telemetry': telemetry}
        client = MagicMock()
        client.__enter__.return_value = client
        client.health.return_value = {'versions': {'tvm_tirx': module.COMPILER}, 'target': {'arch': 'sm_100a'},
                                      'instance_id': 'test', 'gpu_count': len(DEVICES)}  # check_judge: machine.json's
        Result = make_dataclass('Result', ['status', 'results', 'request_id'])
        client.execute.return_value = Result('COMPLETED', {'evaluation': envelope}, 'r')
        with mock.patch.object(module, 'Client', return_value=client):
            return evaluator, evaluate(evaluator, src, Path(root) / 'evaluation')

    def test_one_gpu_the_evaluator_accepts_exactly_the_reward_gpu(self):
        from .kcoral_evaluator import EvaluationInfrastructureError
        evaluator, report = self.evaluate_on(DEVICE)
        self.assertEqual((evaluator.devices, evaluator.expected_device_uuid), ((DEVICE,), DEVICE))
        self.assertEqual(report['device_uuid'], DEVICE)
        self.assertEqual(report['gpu_telemetry'], {'before': {'sm_clock_mhz': 1965}, 'after': {'sm_clock_mhz': 1950}})
        with self.assertRaisesRegex(EvaluationInfrastructureError, 'unexpected physical GPU'):
            self.evaluate_on(OTHER)

    def test_a_listed_second_gpu_is_accepted_and_recorded(self):
        _, report = self.evaluate_on(OTHER, devices=(DEVICE, OTHER))
        self.assertEqual(report['device_uuid'], OTHER)

    def test_a_reward_only_evaluator_refuses_another_listed_gpu(self):
        from .kcoral_evaluator import EvaluationInfrastructureError
        with self.assertRaisesRegex(EvaluationInfrastructureError, 'unexpected physical GPU'):
            self.evaluate_on(OTHER, devices=(DEVICE,))
        from .test_b200 import make_evaluator
        with self.assertRaises(ValueError):
            make_evaluator(tempfile.mkdtemp(), devices=(OTHER,))

    def test_check_judge_refuses_another_gpu_count(self):
        from .kcoral_evaluator import EvaluationInfrastructureError, check_gpu_count, check_judge
        from .performance_reward import COMPILER
        health = {'versions': {'tvm_tirx': COMPILER}, 'target': {'arch': 'sm_100a'}}
        client = MagicMock()
        for count, ok in ((1, True), (None, True), (2, False), (0, False), (True, False)):
            with self.subTest(gpu_count=count):
                client.health.return_value = {**health, 'gpu_count': count}
                if ok:
                    self.assertEqual(check_judge(client)['gpu_count'], count)
                else:
                    with self.assertRaisesRegex(EvaluationInfrastructureError, 'machine.json lists 1'):
                        check_judge(client)
        client.health.return_value = health  # an older fake or server without the field
        check_judge(client)
        check_gpu_count({'gpu_count': 2}, devices=(DEVICE, OTHER))

    def test_the_profiler_accepts_any_listed_gpu(self):
        from .profiling import GPUProfiler
        self.assertEqual(GPUProfiler(tempfile.mkdtemp()).devices, (DEVICE,))


class FakeNVML:
    """The libnvidia-ml calls remote_executor and remote_runner make, for ``uuids`` by NVML index."""

    def __init__(self, uuids, count_status=0):
        self.uuids, self.count_status = uuids, count_status

    def nvmlInit_v2(self):
        return 0

    def nvmlDeviceGetCount_v2(self, count):
        count._obj.value = len(self.uuids)
        return self.count_status

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle):
        if index.value >= len(self.uuids):
            return 2
        handle._obj.value = 100 + index.value
        return 0

    def nvmlDeviceGetUUID(self, handle, buffer, size):
        buffer.value = self.uuids[handle.value - 100].encode()
        return 0

    def nvmlDeviceGetClockInfo(self, handle, clock, value):
        value._obj.value = {1: 1965, 2: 3996}[clock.value]
        return 0

    def nvmlDeviceGetTemperature(self, handle, sensor, value):
        value._obj.value = 41
        return 0

    def nvmlDeviceGetPowerUsage(self, handle, value):
        return 999  # NVML_ERROR_UNKNOWN: a reading that is unavailable stays None

    def nvmlDeviceGetCurrentClocksEventReasons(self, handle, value):
        value._obj.value = 0x4
        return 0


def executor():
    module = types.ModuleType('remote_executor_under_test')
    exec((BASE / 'remote_executor.py').read_text(), module.__dict__)
    return module


def runner():
    module = types.ModuleType('remote_runner_under_test')
    exec((BASE / 'remote_runner.py').read_text(), module.__dict__)
    return module


class SandboxDeviceTests(unittest.TestCase):
    """The sandbox binds the GPU of the kcoral worker it runs in (CUDA_VISIBLE_DEVICES, a UUID)."""

    def setUp(self):
        try:
            from kcoral.support import cuda
        except ImportError as error:  # the controller environment (kcoral) is not installed here
            self.skipTest(str(error))
        self.cuda = cuda

    def nvml(self, uuids, visible, count_status=0):
        """NVML listing ``uuids`` (NVML spells them GPU-<uuid>) to a worker with CUDA_VISIBLE_DEVICES ``visible``."""
        fake = FakeNVML(['GPU-' + u for u in uuids], count_status)
        env = {} if visible is None else {'CUDA_VISIBLE_DEVICES': visible}
        stack = [mock.patch.object(self.cuda, 'device_uuid', lambda i: fake.uuids[i] if i < len(fake.uuids) else None),
                 mock.patch.dict(os.environ, env)]
        return fake, stack

    def resolve(self, module, function, uuids, visible, count_status=0, library=True):
        fake, stack = self.nvml(uuids, visible, count_status)
        with stack[0], stack[1], mock.patch.object(module, '_nvml_library', return_value=fake if library else None):
            if visible is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            return function()

    def test_one_gpu_or_no_nvml_binds_index_zero_as_before(self):
        for module, function in ((executor(), '_own_gpu_index'), (runner(), '_gpu_identity')):
            own = lambda: getattr(module, function)()  # noqa: E731
            index = (lambda r: r if isinstance(r, int) else r[0])
            with self.subTest(module=module.__name__):
                self.assertEqual(index(self.resolve(module, own, ['a'], 'GPU-a')), 0)
                # Whatever CUDA_VISIBLE_DEVICES says, one GPU is index 0, as box.command(0) was.
                self.assertEqual(index(self.resolve(module, own, ['a'], None)), 0)
                self.assertEqual(index(self.resolve(module, own, ['a'], '0')), 0)
                self.assertEqual(index(self.resolve(module, own, ['a', 'b'], 'GPU-b', library=False)), 0)
                self.assertEqual(index(self.resolve(module, own, ['a', 'b'], 'GPU-b', count_status=1)), 0)

    def test_several_gpus_bind_the_workers_own(self):
        module = executor()
        own = module._own_gpu_index
        self.assertEqual(self.resolve(module, own, ['a', 'b', 'c'], 'GPU-b'), 1)
        self.assertEqual(self.resolve(module, own, ['a', 'b', 'c'], 'GPU-C'), 2)  # compared as kcoral's uuid_key
        for visible in (None, '', '1', 'GPU-a,GPU-b', 'GPU-z', 'MIG-a'):
            with self.subTest(visible=visible), self.assertRaisesRegex(RuntimeError, 'not one of the 3 GPUs'):
                self.resolve(module, own, ['a', 'b', 'c'], visible)
        module = runner()
        self.assertEqual(self.resolve(module, module._gpu_identity, ['a', 'b'], 'GPU-b'), (1, 2, 'b'))
        self.assertEqual(self.resolve(module, module._gpu_identity, ['a'], 'GPU-a'), (0, 1, None))

    def test_profiler_binds_its_own_gpu(self):
        import inspect
        from . import profiling
        namespace = {}
        exec(inspect.getsource(profiling.execute_profile), namespace)  # as kcoral runs the uploaded module
        seen = []

        class Sandbox:
            def __init__(self, readonly):
                self.root = Path(tempfile.mkdtemp())

            def command(self, gpu, program):
                seen.append(gpu)
                return ['bwrap', '--remount-ro', '/', '--', *program]

            def close(self):
                pass
        torch = types.ModuleType('torch')
        torch.cuda = types.SimpleNamespace(get_device_properties=lambda index: types.SimpleNamespace(uuid='gpu'))
        tvm = types.ModuleType('tvm_tirx')
        tvm.__file__ = '/tmp/tvm_tirx/__init__.py'
        tvm.base = types.ModuleType('tvm_tirx.base')
        tvm.base._LOADED_LIBS = {'tvm_tirx_compiler': types.SimpleNamespace(_name='/tmp/libtvm.so')}
        files = {name: '' for name in ('profile_worker.py', 'kernel.py', 'factory_contract.py',
                                       'exploration_contract.py', 'zoo_reference.py')}
        import subprocess
        for uuids, visible, expected in ((['a'], 'GPU-a', 0), (['a', 'b'], 'GPU-b', 1)):
            fake, stack = self.nvml(uuids, visible)
            with stack[0], stack[1], mock.patch('ctypes.CDLL', return_value=fake), \
                    mock.patch.dict(sys.modules, {'torch': torch, 'tvm_tirx': tvm, 'tvm_tirx.base': tvm.base}), \
                    mock.patch('kcoral.support.sandbox.Sandbox', Sandbox), \
                    mock.patch('shutil.which', return_value='/usr/bin/ncu'), \
                    mock.patch.object(subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout='', stderr='')):
                namespace['execute_profile'](files, ['gpu__time_duration.sum'])
            self.assertEqual(seen[-1], expected)

    def test_the_executor_and_runner_sandboxes_bind_that_index(self):
        seen = []

        class Sandbox:
            def __init__(self, readonly):
                self.root = Path(tempfile.mkdtemp())
                self.workspace = self.root / 'work'
                self.workspace.mkdir()

            def command(self, gpu, program):
                seen.append(gpu)
                return ['bwrap', '--remount-ro', '/', '--', *program]

            def close(self):
                pass
        tvm = types.ModuleType('tvm_tirx')
        tvm.__file__ = '/tmp/tvm_tirx/__init__.py'
        tvm.base = types.ModuleType('tvm_tirx.base')
        tvm.base._LOADED_LIBS = {'tvm_tirx_compiler': types.SimpleNamespace(_name='/tmp/libtvm.so')}
        module = executor()
        module._runtime_paths = lambda: (Path('/tmp'), Path('/tmp'))
        with mock.patch('kcoral.support.sandbox.Sandbox', Sandbox), \
                mock.patch.object(module, '_own_gpu_index', return_value=3):
            for gpu in (True, False):
                box, _, _, _ = module._sandbox_launch({'probe_worker.py': ''}, ('/opt/trusted/probe_worker.py',),
                                                      gpu=gpu, large_compile=False)
                box.close()
        module = runner()
        with mock.patch('kcoral.support.sandbox.Sandbox', Sandbox), \
                mock.patch.dict(sys.modules, {'tvm_tirx': tvm, 'tvm_tirx.base': tvm.base}), \
                mock.patch.object(module, '_gpu_identity', return_value=(2, 3, 'c')):
            for gpu in (True, False):
                box, _, _ = module._command({name: '' for name in module.TRUSTED}, {}, ['--stage', 'run'], gpu=gpu)
                box.close()
        self.assertEqual(seen, [3, None, 2, None])


class TelemetryTests(unittest.TestCase):
    def test_readings_of_the_workers_gpu(self):
        module = executor()
        with mock.patch.object(module, '_nvml_library', return_value=FakeNVML(['GPU-a'])), \
                mock.patch.object(module, '_own_gpu_index', return_value=0):
            reading = module._gpu_telemetry()
        at = reading.pop('at')
        self.assertIsInstance(at, float)
        self.assertEqual(reading, {'nvml_uuid': 'GPU-a', 'sm_clock_mhz': 1965, 'memory_clock_mhz': 3996,
                                   'temperature_c': 41, 'power_mw': None, 'clocks_event_reasons': 4})

    def test_telemetry_never_fails_a_measure(self):
        module = executor()
        with mock.patch.object(module, '_nvml_library', return_value=None):
            self.assertIsNone(module._gpu_telemetry())
        with mock.patch.object(module, '_nvml_library', return_value=FakeNVML(['GPU-a'])), \
                mock.patch.object(module, '_own_gpu_index', side_effect=RuntimeError('ambiguous')):
            self.assertIsNone(module._gpu_telemetry())
        broken = FakeNVML(['GPU-a'])
        broken.nvmlDeviceGetClockInfo = None  # not callable: a library without the symbol
        with mock.patch.object(module, '_nvml_library', return_value=broken), \
                mock.patch.object(module, '_own_gpu_index', return_value=0):
            self.assertIsNone(module._gpu_telemetry())

    def test_the_envelope_carries_it_only_when_read(self):
        module = executor()
        result = {'trusted_paths': [], 'exit_code': 0, 'stdout': '', 'stderr': '', 'worker_cpu_seconds': {},
                  'wall_seconds': 1.0}
        self.assertNotIn('gpu_telemetry', module._measure_envelope({}, {}, result, DEVICE, {}))
        envelope = module._measure_envelope({}, {}, result, DEVICE, {}, {'before': None, 'after': None})
        self.assertEqual((envelope['device_uuid'], envelope['gpu_telemetry']), (DEVICE, {'before': None, 'after': None}))


class UnhealthyMarkerTests(unittest.TestCase):
    """remote_runner's canary marker: one per GPU, the old name with one GPU."""

    def setUp(self):
        self.module = runner()
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        patcher = mock.patch('tempfile.gettempdir', return_value=self.directory.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.directory.cleanup)
        self.canaries = []

    def on(self, identity, canary_ok=True):
        """Patches: this request runs on the GPU ``identity`` (_gpu_identity) whose canary passes or fails."""
        def canary(trusted):
            self.canaries.append(identity[2])
            return {'ok': canary_ok}
        return mock.patch.multiple(self.module, _gpu_identity=mock.Mock(return_value=identity), _canary=canary)

    def fail_on(self, identity):
        with self.on(identity, canary_ok=False):
            self.module._after({}, {'exit_code': None, 'timed_out': True})

    def test_one_gpu_keeps_the_old_marker_name_and_behaviour(self):
        one = (0, 1, None)
        with self.on(one):
            self.assertEqual(self.module._unhealthy_paths(), (self.root / 'tirx-run-gpu-unhealthy.json', ()))
        self.fail_on(one)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ['tirx-run-gpu-unhealthy.json'])
        with self.on(one, canary_ok=False):
            self.assertEqual(self.module._check_gpu({})['step'], 'unavailable')
        with self.on(one):
            self.assertIsNone(self.module._check_gpu({}))
        self.assertEqual(list(self.root.iterdir()), [])
        with self.on(one):
            self.assertIsNone(self.module._check_gpu({}))  # no marker: no canary
        self.assertEqual(self.canaries, [None, None, None])

    def test_one_gpus_passing_canary_does_not_clear_anothers_marker(self):
        a, b = (0, 2, 'a'), (1, 2, 'b')
        self.fail_on(b)
        self.assertEqual([p.name for p in self.root.iterdir()], ['tirx-run-gpu-unhealthy-b.json'])
        with self.on(a):
            self.assertIsNone(self.module._check_gpu({}))  # a has no marker: no canary on a
        self.assertEqual(self.canaries, ['b'])
        self.assertTrue((self.root / 'tirx-run-gpu-unhealthy-b.json').exists())
        with self.on(b, canary_ok=False):
            self.assertEqual(self.module._check_gpu({})['step'], 'unavailable')
        with self.on(b):
            self.assertIsNone(self.module._check_gpu({}))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_an_old_runners_marker_holds_for_every_gpu_of_several(self):
        (self.root / 'tirx-run-gpu-unhealthy.json').write_text('{}')
        for gpu in ((0, 2, 'a'), (1, 2, 'b')):
            with self.on(gpu):
                self.assertIsNone(self.module._check_gpu({}))
        self.assertEqual(self.canaries, ['a', 'b'])
        self.assertTrue((self.root / 'tirx-run-gpu-unhealthy.json').exists())


@dataclass
class ProbeResult:
    status: str
    results: dict


def probe_result(outer, inner=None, passed=True):
    def side(uuid):
        return {'uuid': uuid, 'passed': passed}
    return ProbeResult('COMPLETED', {'outer': side(outer),
                                     'inner': {'stdout': json.dumps(side(outer if inner is None else inner))}})


class LivenessProbeTests(unittest.TestCase):
    """rl/probe_remote_cuda.py: every probe on a listed GPU, until the reward GPU answered."""

    def run_probe(self, results, devices=(DEVICE,)):
        from . import kcoral_evaluator
        try:
            import kcoral.client
        except ImportError as error:
            self.skipTest(str(error))
        client = MagicMock()
        client.__enter__.return_value = client
        client.execute.side_effect = results
        output = tempfile.mkdtemp()
        with mock.patch.object(kcoral.client, 'Client', return_value=client), \
                mock.patch.object(kcoral_evaluator, 'check_judge', return_value={'gpu_count': len(devices)}), \
                mock.patch.object(kcoral_evaluator, 'DEVICES', devices), \
                mock.patch.object(sys, 'argv', ['probe', output]), \
                mock.patch.dict(os.environ, {'TIRX_KCORAL_URL': 'http://judge'}), \
                mock.patch('builtins.print'):
            try:
                runpy.run_path(str(BASE / 'rl/probe_remote_cuda.py'), run_name='__main__')
                error = None
            except RuntimeError as raised:
                error = str(raised)
        return client.execute.call_count, json.loads((Path(output) / 'result.json').read_text()), error

    def test_one_gpu_is_one_request_as_before(self):
        calls, record, error = self.run_probe([probe_result(DEVICE)])
        self.assertEqual((calls, sorted(record), error), (1, ['health', 'result'], None))
        calls, _, error = self.run_probe([probe_result(OTHER)])
        self.assertEqual((calls, error), (1, 'Unexpected physical GPU'))
        calls, _, error = self.run_probe([probe_result(DEVICE, passed=False)])
        self.assertEqual((calls, error), (1, 'B200 CUDA unavailable; see outer/isolated-worker evidence'))

    def test_several_gpus_probe_until_the_reward_gpu_answers(self):
        calls, record, error = self.run_probe([probe_result(OTHER), probe_result(DEVICE)], (DEVICE, OTHER))
        self.assertEqual((calls, len(record['probes']), error), (2, 2, None))
        never = [probe_result(OTHER)] * 8
        calls, _, error = self.run_probe(never, (DEVICE, OTHER))
        self.assertEqual(calls, 8)
        self.assertIn('did not answer 8 probes', error)
        calls, _, error = self.run_probe([probe_result(DEVICE, inner=OTHER)], (DEVICE, OTHER))
        self.assertIn('another GPU than its kcoral worker', error)
        calls, _, error = self.run_probe([probe_result('f' * 8), probe_result(DEVICE)], (DEVICE, OTHER))
        self.assertEqual(error, 'Unexpected physical GPU')


if __name__ == '__main__':
    unittest.main()
