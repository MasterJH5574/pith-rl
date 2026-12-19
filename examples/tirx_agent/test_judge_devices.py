"""A judge serving several GPUs (machine.json evaluation_gpus, reward_gpu_uuid).

Which measures the judge client accepts and a recheck keeps, and the liveness checks; and, for each,
that with today's single GPU nothing changes.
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
