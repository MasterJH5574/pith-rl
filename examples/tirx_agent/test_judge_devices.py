"""A judge with one kcoral server per GPU (machine.json evaluation_gpus, reward_gpu_uuid).

Which server a request goes to and which measures a recheck keeps, the calibration's reward GPU, which
GPU a sandbox binds, the per-GPU canary marker, the liveness checks and the measure telemetry; and,
for each, that with today's single GPU nothing changes.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import time
import types
import unittest
from dataclasses import dataclass, make_dataclass
from hashlib import sha256
from unittest import mock
from unittest.mock import AsyncMock, MagicMock

from . import episode_clock, kcoral_evaluator, performance_reward
from .deferred_remeasure import Deferral
from .performance_reward import (DEVICE, DEVICES, calibrated_on, final_evaluation, judge_devices, recheck_record,
                                 reusable_recheck, score_rechecks)
from .test_performance_reward import SHA, SOURCE, TASK, reports

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
OTHER = '0a0b0c0d-0000-1111-2222-333344445555'  # a second judge GPU, not calibrated
URL = 'http://127.0.0.1:18901'  # the reward GPU's server, as with_kcoral_tunnel.sh forwards it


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
    """The judge has a second GPU on its own server; the reward GPU stays the calibrated one."""
    patches = [mock.patch.object(module, 'DEVICES', (DEVICE, OTHER)) for module in (performance_reward, kcoral_evaluator)]

    class Both:
        def __enter__(self):
            for patch in patches:
                patch.start()

        def __exit__(self, *args):
            for patch in reversed(patches):
                patch.stop()
    return Both()


def machine(*entries, reward=DEVICE, kcoral_url='http://127.0.0.1:8901'):
    return {'evaluation_gpus': [{'uuid': u, 'judge_url': url} for u, url in entries], 'reward_gpu_uuid': reward,
            'evaluation_gpu_uuid': reward, 'kcoral_url': kcoral_url}


class MachineDevicesTests(unittest.TestCase):
    def test_todays_machine_json_is_one_server_on_the_reward_gpu(self):
        data = json.loads((BASE / 'machine.json').read_text())
        self.assertEqual(DEVICES, (DEVICE,))
        self.assertEqual(DEVICE, data['evaluation_gpu_uuid'])  # the UUID every earlier check pinned
        self.assertEqual(data['evaluation_gpus'], [{'uuid': DEVICE, 'judge_url': 'http://127.0.0.1:8901'}])
        self.assertEqual(kcoral_evaluator.judge_servers(URL), [(DEVICE, URL)])

    def test_one_server_per_gpu_on_consecutive_ports_reward_first(self):
        good = machine((OTHER, 'http://127.0.0.1:8902'), (DEVICE, 'http://127.0.0.1:8901'))
        self.assertEqual(judge_devices(good), ((DEVICE, OTHER), DEVICE))
        bad = [machine(), {**good, 'evaluation_gpus': [DEVICE, OTHER]},
               machine((DEVICE, 'http://127.0.0.1:8901'), (DEVICE, 'http://127.0.0.1:8902')),
               machine((DEVICE, 'http://127.0.0.1:8901'), ('GPU-' + OTHER, 'http://127.0.0.1:8902')),
               machine((DEVICE, 'http://127.0.0.1:8901'), (OTHER.upper(), 'http://127.0.0.1:8902')),
               # option M: several GPUs on one server, where a request cannot choose its GPU
               machine((DEVICE, 'http://127.0.0.1:8901'), (OTHER, 'http://127.0.0.1:8901')),
               machine((DEVICE, 'http://127.0.0.1:8901'), (OTHER, 'http://127.0.0.1:8903')),
               machine((DEVICE, 'http://127.0.0.1:8901'), (OTHER, 'http://10.0.0.1:8902')),
               machine((DEVICE, 'http://127.0.0.1:8902'), (OTHER, 'http://127.0.0.1:8903')),
               machine((DEVICE, 'http://127.0.0.1:8901'), reward=OTHER), {**good, 'evaluation_gpu_uuid': OTHER}]
        for case in bad:
            with self.subTest(case=case), self.assertRaises(ValueError):
                judge_devices(case)
        with two_gpus():
            self.assertEqual(kcoral_evaluator.judge_servers(URL), [(DEVICE, URL), (OTHER, 'http://127.0.0.1:18902')])

    def test_calibrations_are_the_reward_gpus(self):
        # Editing machine.json's reward GPU without recalibrating is refused, not silently rescaled.
        self.assertEqual(json.loads((BASE / 'harness-calibration.json').read_text())['reward_gpu_uuid'], DEVICE)
        self.assertEqual(json.loads((BASE / 'start-kernels/variants.json').read_text())['reward_gpu_uuid'], DEVICE)
        self.assertEqual(calibrated_on({'reward_gpu_uuid': DEVICE}, 'x'), DEVICE)
        for record in ({}, {'reward_gpu_uuid': OTHER}):
            with self.subTest(record=record), self.assertRaisesRegex(ValueError, 'recalibrate'):
                calibrated_on(record, 'x')
        from . import start_kernel
        start_kernel.variants.cache_clear()
        try:
            with mock.patch.object(performance_reward, 'DEVICE', OTHER), self.assertRaisesRegex(ValueError, 'variants'):
                start_kernel.variants()
        finally:
            start_kernel.variants.cache_clear()


class RecheckDeviceTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_gpu_a_recheck_on_an_unknown_device_is_refused_as_before(self):
        # Parity: an unlisted device is refused by score_rechecks as before (the judge client refuses
        # it first in production), with no repeat and nothing set aside.
        rows = reports([1, 1.01, 1.02])
        rows[1]['device_uuid'] = OTHER
        evaluate = AsyncMock(side_effect=rows)
        r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
        self.assertEqual(evaluate.await_count, 3)
        self.assertEqual(r['performance_score']['failure_kind'], 'unverified_recheck')
        self.assertEqual(r['performance_score']['infrastructure_retries'], [])

    async def test_rechecks_are_sent_to_the_reward_gpu_and_record_it(self):
        seen = []

        async def evaluate(source, metadata):
            seen.append(performance_reward.REWARD_MEASURE.get())
            return rows.pop(0)
        rows = reports([1, 1.01, 1.02])
        r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
        self.assertEqual(seen, [True] * 3)
        self.assertFalse(performance_reward.REWARD_MEASURE.get())
        self.assertEqual(r['performance_score']['device_uuids'], [DEVICE] * 3)

    async def test_a_check_on_another_listed_gpu_is_set_aside_and_the_episode_not_graded(self):
        # The client sends rechecks to the reward GPU's server alone; a report from another GPU is
        # ours (a safety net), never a verdict or a time, whatever it says: no repeat, not graded.
        for verdict in ({}, {'correct': False, 'eligible': False, 'failure_kind': 'correctness'}):
            with self.subTest(verdict=verdict):
                rows = reports([1, 1.01, 1.02])
                rows[1] = {**rows[1], **verdict, 'device_uuid': OTHER}
                evaluate = AsyncMock(side_effect=rows)
                with two_gpus():
                    r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK})
                score = r['performance_score']
                self.assertEqual(evaluate.await_count, 2)
                self.assertEqual((score['reward'], score['failure_kind'], r['failure_kind']),
                                 (None, 'unverified_recheck', 'unverified_recheck'))
                self.assertIn('not the reward GPU', score['error'])

    async def test_a_set_aside_measure_is_not_the_models_time(self):
        clock = episode_clock.EpisodeClock(1000)
        token = episode_clock.CLOCK.set(clock)

        async def slow_off_gpu(source, metadata):
            time.sleep(.2)
            return {**reports([1])[0], 'device_uuid': OTHER}
        try:
            with two_gpus():
                await final_evaluation(slow_off_gpu, SOURCE, {'task_id': TASK})
        finally:
            episode_clock.CLOCK.reset(token)
        self.assertGreaterEqual(clock.waits['judge_set_aside'], .2)
        self.assertLess(clock.model_seconds(), .1)
        # One GPU: a check measured on it is the model's time as before.
        clock = episode_clock.EpisodeClock(1000)
        token = episode_clock.CLOCK.set(clock)
        try:
            await final_evaluation(AsyncMock(side_effect=reports([1, 1.01, 1.02])), SOURCE, {'task_id': TASK})
        finally:
            episode_clock.CLOCK.reset(token)
        self.assertEqual(clock.waits, {})

    async def test_a_set_aside_deferred_measure_uses_none_of_the_horizon(self):
        clock = {'now': 0.}

        async def sleep(seconds):
            clock['now'] += seconds
        deferral = Deferral([10], 100, 1, now=lambda: clock['now'], sleep=sleep)
        timeout = {**reports([1])[0], 'correct': False, 'eligible': False, 'numerically_correct': None,
                   'failure_kind': 'gpu_worker_killed'}
        results = [reports([1])[0], timeout, timeout, timeout]

        async def evaluate(source, metadata):
            clock['now'] += 7  # each measure takes 7 s
            if results:
                return results.pop(0)
            return {**reports([1])[0], 'device_uuid': OTHER}  # the deferred try: off the reward GPU
        with two_gpus():
            r = await final_evaluation(evaluate, SOURCE, {'task_id': TASK}, deferral=deferral)
        self.assertEqual(r['performance_score']['failure_kind'], 'unverified_recheck')
        self.assertEqual(deferral.log[0]['delay_seconds'], 10)
        # Started after 4 measures (28 s): its 10 s sleep is used, the set-aside measure's 7 s given back.
        self.assertEqual((deferral.deadline, deferral.used), (28 + 100 + 7, 10))

    async def test_reports_without_a_device_stand_as_they_are(self):
        # A build verdict or a timeout reached no GPU measure: nothing set aside for its device.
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
    def evaluate_on(self, device_of, reward=False, **kwargs):
        """One evaluation; the server at each URL reports the GPU device_of[url]. Returns the evaluator,
        its report and the URLs it sent requests to."""
        from .test_b200 import DIGESTS, evaluate, judge_hashes, make_evaluator
        root = tempfile.mkdtemp()
        evaluator = make_evaluator(root, url=URL, **kwargs)
        src = 'candidate'
        report = {'sha256': sha256(src.encode()).hexdigest(), 'task_id': evaluator.task_id, 'correct': False,
                  'reference_sha256': evaluator.hashes[evaluator.reference_name]}
        telemetry = {'before': {'sm_clock_mhz': 1965}, 'after': {'sm_clock_mhz': 1950}}
        Result = make_dataclass('Result', ['status', 'results', 'request_id'])
        sent = []

        def client_for(url, headers=None):
            client = MagicMock()
            client.__enter__.return_value = client
            client.health.return_value = {'versions': {'tvm_tirx': kcoral_evaluator.COMPILER},
                                          'target': {'arch': 'sm_100a'}, 'instance_id': url, 'gpu_count': 1}
            envelope = {'exit_code': 0, 'stdout': json.dumps(report), 'stderr': '', 'artifact_sha256': DIGESTS,
                        'source_hashes': judge_hashes(evaluator, src), 'device_uuid': device_of[url],
                        'isolation': 'test', 'gpu_telemetry': telemetry}
            client.execute.side_effect = lambda *a, **k: sent.append(url) or Result('COMPLETED', {'evaluation': envelope}, 'r')
            return client
        token = performance_reward.REWARD_MEASURE.set(reward)
        try:
            with mock.patch.object(kcoral_evaluator, 'Client', side_effect=client_for):
                return evaluator, evaluate(evaluator, src, Path(root) / 'evaluation'), sent
        finally:
            performance_reward.REWARD_MEASURE.reset(token)

    def test_one_gpu_every_request_goes_to_the_one_server_on_the_reward_gpu(self):
        for reward in (False, True):
            evaluator, report, sent = self.evaluate_on({URL: DEVICE}, reward)
            self.assertEqual((evaluator.devices, evaluator.expected_device_uuid), ((DEVICE,), DEVICE))
            self.assertEqual((report['device_uuid'], sent, report['service_instance_id']), (DEVICE, [URL], URL))
            self.assertEqual(report['gpu_telemetry'], {'before': {'sm_clock_mhz': 1965}, 'after': {'sm_clock_mhz': 1950}})
            timing = json.loads(next(Path(evaluator.directory).parent.glob('evaluation*.service.json')).read_text())
            self.assertNotIn('judge_gpu', timing['client_timing'])  # client records as before
        with self.assertRaisesRegex(kcoral_evaluator.EvaluationInfrastructureError, 'unexpected physical GPU'):
            self.evaluate_on({URL: OTHER})

    def test_rechecks_go_to_the_reward_server_and_others_to_the_least_busy(self):
        second = 'http://127.0.0.1:18902'
        servers = {URL: DEVICE, second: OTHER}
        with two_gpus():
            _, report, sent = self.evaluate_on(servers, reward=True)
            self.assertEqual((sent, report['device_uuid']), ([URL], DEVICE))
            _, report, sent = self.evaluate_on(servers)  # equal load: the reward GPU's last
            self.assertEqual((sent, report['device_uuid']), ([second], OTHER))
            with kcoral_evaluator.kcoral_slot(.01, pool=OTHER), kcoral_evaluator.kcoral_slot(.01, pool=OTHER):
                _, report, sent = self.evaluate_on(servers)  # two of ours on the second GPU's server
            self.assertEqual(sent, [URL])
            # The server must run on its own GPU: one relaunched on another is refused.
            with self.assertRaisesRegex(kcoral_evaluator.EvaluationInfrastructureError, 'unexpected physical GPU'):
                self.evaluate_on({URL: DEVICE, second: DEVICE})
            # An evaluator on the reward GPU alone (the calibrations) never uses the other server.
            _, _, sent = self.evaluate_on(servers, devices=(DEVICE,))
            self.assertEqual(sent, [URL])
        from .test_b200 import make_evaluator
        for devices in ((OTHER,), (DEVICE, OTHER)):  # not the reward GPU, or not a judge GPU
            with self.subTest(devices=devices), self.assertRaises(ValueError):
                make_evaluator(tempfile.mkdtemp(), devices=devices)

    def test_each_server_has_its_own_slot_pool(self):
        directory = os.environ['TIRX_RL_RUNTIME']
        with kcoral_evaluator.kcoral_slot(.01) as reward, kcoral_evaluator.kcoral_slot(.01, pool=OTHER) as other:
            self.assertEqual((reward, other), (0, 0))
            self.assertEqual(kcoral_evaluator._pool_load(directory, None), 1)
            self.assertEqual(kcoral_evaluator._pool_load(directory, OTHER), 1)
        names = sorted(n for n in os.listdir(directory) if n.endswith('.lock'))
        self.assertIn('kcoral-slot-0.lock', names)  # the reward GPU's keeps the names every checkout used
        self.assertIn(f'kcoral-slot-{OTHER[:8]}-0.lock', names)

    def test_check_judge_refuses_a_server_on_several_gpus(self):
        from .kcoral_evaluator import EvaluationInfrastructureError, check_judge
        health = {'versions': {'tvm_tirx': kcoral_evaluator.COMPILER}, 'target': {'arch': 'sm_100a'}}
        client = MagicMock()
        for count, ok in ((1, True), (None, True), (2, False), (0, False), (True, False)):
            with self.subTest(gpu_count=count):
                client.health.return_value = {**health, 'gpu_count': count}
                if ok:
                    self.assertEqual(check_judge(client)['gpu_count'], count)
                else:
                    with self.assertRaisesRegex(EvaluationInfrastructureError, 'each must serve one'):
                        check_judge(client)
        client.health.return_value = health  # an older fake or server without the field
        check_judge(client)

    def test_the_profiler_uses_any_judge_gpu(self):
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

    def test_a_stalled_nvml_read_does_not_hold_the_measure(self):
        module = executor()
        module.TELEMETRY_SECONDS = .1
        with mock.patch.object(module, '_read_telemetry', side_effect=lambda: time.sleep(2) or {'late': True}):
            started = time.monotonic()
            self.assertIsNone(module._gpu_telemetry())
            self.assertLess(time.monotonic() - started, 1)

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
        return {'uuid': uuid, 'passed': passed, 'nvml_device_count': 1}
    return ProbeResult('COMPLETED', {'outer': side(outer),
                                     'inner': {'stdout': json.dumps(side(outer if inner is None else inner))}})


class LivenessProbeTests(unittest.TestCase):
    """rl/probe_remote_cuda.py: one request to each judge server, each on its own GPU."""

    def run_probe(self, results):
        """results: {server URL: its probe result}."""
        try:
            import kcoral.client
        except ImportError as error:
            self.skipTest(str(error))
        sent = []

        def client_for(url, headers=None):
            client = MagicMock()
            client.__enter__.return_value = client
            client.execute.side_effect = lambda *a, **k: sent.append(url) or results[url]
            return client
        output = tempfile.mkdtemp()
        with mock.patch.object(kcoral.client, 'Client', side_effect=client_for), \
                mock.patch.object(kcoral_evaluator, 'check_judge', return_value={'gpu_count': 1}), \
                mock.patch.object(sys, 'argv', ['probe', output]), \
                mock.patch.dict(os.environ, {'TIRX_KCORAL_URL': URL}), \
                mock.patch('builtins.print'):
            try:
                runpy.run_path(str(BASE / 'rl/probe_remote_cuda.py'), run_name='__main__')
                error = None
            except RuntimeError as raised:
                error = str(raised)
        return sent, json.loads((Path(output) / 'result.json').read_text()), error

    def test_one_gpu_is_one_request_as_before(self):
        sent, record, error = self.run_probe({URL: probe_result(DEVICE)})
        self.assertEqual((sent, sorted(record), error), ([URL], ['health', 'result'], None))
        self.assertEqual(record['result']['results']['outer']['nvml_device_count'], 1)
        _, _, error = self.run_probe({URL: probe_result(OTHER)})
        self.assertEqual(error, 'Unexpected physical GPU')
        _, _, error = self.run_probe({URL: probe_result(DEVICE, passed=False)})
        self.assertEqual(error, 'B200 CUDA unavailable; see outer/isolated-worker evidence')
        self.assertIn("result['nvml_device_count']", (BASE / 'rl/probe_remote_cuda.py').read_text())

    def test_several_gpus_probe_each_server_on_its_own_gpu(self):
        second = 'http://127.0.0.1:18902'
        with two_gpus():
            sent, record, error = self.run_probe({URL: probe_result(DEVICE), second: probe_result(OTHER)})
            self.assertEqual((sent, [s['gpu'] for s in record['servers']], error), ([URL, second], [DEVICE, OTHER], None))
            _, _, error = self.run_probe({URL: probe_result(DEVICE), second: probe_result(DEVICE)})
            self.assertEqual(error, 'Unexpected physical GPU')
            _, _, error = self.run_probe({URL: probe_result(DEVICE), second: probe_result(OTHER, inner=DEVICE)})
            self.assertEqual(error, 'Unexpected physical GPU')


if __name__ == '__main__':
    unittest.main()
