"""rl/time_kernels.py: what it times, that stale times are refused, and that its results can be recorded."""
import asyncio
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from . import start_kernel, task_registry
from .performance_reward import COMPILER, DEVICE, HARNESS_CALIBRATION

RL = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/rl'


class TimeKernelsTests(unittest.TestCase):
    def setUp(self):
        try:
            from kcoral.client import Program
            Program.upload
        except (ImportError, AttributeError) as error:
            self.skipTest(str(error))
        path = mock.patch.object(sys, 'path', [str(RL), *sys.path])
        path.start()
        self.addCleanup(path.stop)
        self.script = importlib.import_module('time_kernels')
        self.record = importlib.import_module('record_calibration')
        with contextlib.redirect_stdout(io.StringIO()) as self.printed:
            self.references = self.script.references()

    def test_every_shape_and_start_is_timed(self):
        shapes = {(name, label) for name, task in task_registry.tasks().items() for label in task.shapes}
        self.assertEqual({(job.task, job.shape) for job in self.references}, shapes, self.printed.getvalue())
        self.assertEqual({job.name for job in self.script.starts()}, set(start_kernel.variants()))
        for job in [*self.references, *self.script.starts()]:
            self.assertGreaterEqual(job.requests, 3)
            self.assertEqual([self.script.times_only(job, n) for n in range(2)], [False, True])

    def report(self, job, latency, **changed):
        task_id, worker, reference, files, _ = self.script.judge_files(job)
        digest = self.record.digest
        return {'correct': True, 'latency_ms': latency, 'baseline_ms': .2, 'task_id': task_id, 'sha256': digest(job.source),
                'timer_id': HARNESS_CALIBRATION['timer_id'], 'compiler_version': COMPILER, 'reference_sha256': digest(files[reference]),
                'trusted_source_hashes': {**{name: digest(text) for name, text in files.items()}, **HARNESS_CALIBRATION['timing_sha256']},
                'timing_backends': ['cupti'] * 6, 'device_uuid': DEVICE, 'service_instance_id': 'i', 'service_request_id': latency,
                **changed}

    def test_a_report_of_another_timer_or_kernel_is_refused(self):
        job = self.references[0]
        good = self.report(job, .04)
        self.assertIsNone(self.script.identity_problem(job, good))
        for change in ({'timer_id': 'tirx-harness-0.1.3-time-fn-v1'}, {'sha256': 'x'}, {'trusted_source_hashes': {}},
                       {'timing_backends': ['cuda_event'] * 6}):
            self.assertIsNotNone(self.script.identity_problem(job, {**good, **change}), change)

    def test_the_references_can_be_recorded(self):
        job = self.references[3]
        with tempfile.TemporaryDirectory() as directory:
            only = {'correct': False, 'timing_only': True, 'failure_kind': None}
            found = {job.name: [self.report(job, .04), self.report(job, .06, **only), self.report(job, .05, **only)]}
            self.assertEqual(self.script.failed([job], found), [])
            self.script.write_references([job], found, Path(directory))
            [evidence] = Path(directory, 'references').iterdir()
            task_id, entry, reports = self.record.checked(evidence)
        self.assertEqual((task_id, entry['reference_ms'], len(reports)), (self.script.judge_files(job)[0], .05, 3))

    def test_times_of_another_timer_are_refused_when_collected_and_recorded(self):
        job = self.references[3]
        good = self.report(job, .04)
        hashes = {**good['trusted_source_hashes'], 'gpu_timing.py': 'old'}
        for stale in ({**good, 'timer_id': 'tirx-harness-0.1.3-time-fn-v1'}, {**good, 'trusted_source_hashes': hashes}):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                (output / 'requests').mkdir()
                [name] = [f'{job.name.replace(":", "-")}-0.json']
                (output / 'requests' / name).write_text(json.dumps(stale))
                with self.assertRaisesRegex(SystemExit, 'use a new OUTPUT'):
                    self.script.collected([job], output)
                with self.assertRaisesRegex(SystemExit, 'use a new OUTPUT'):  # before anything is sent
                    asyncio.run(self.script.send_all([job], output, False))
                self.script.write_references([job], {job.name: [good, stale, good]}, output)
                [evidence] = Path(output, 'references').iterdir()
                with self.assertRaisesRegex(SystemExit, 'another timer'):
                    self.record.checked(evidence)

    def test_pytorch_as_the_reference_takes_nine_requests(self):
        script, job = self.script, self.references[3]
        near = [self.report(job, .5, baseline_ms=ms) for ms in (.3, .9, .4)]
        self.assertEqual([j.requests for j in script.close_to_pytorch([job], {job.name: near})], [9])
        self.assertEqual(script.close_to_pytorch([job], {job.name: [self.report(job, .04)] * 3}), [job])
        for reports, enough in ((near, False), (near * 3, True)):
            with tempfile.TemporaryDirectory() as directory:
                script.write_references([job], {job.name: reports}, Path(directory))
                [evidence] = Path(directory, 'references').iterdir()
                if enough:
                    entry = self.record.checked(evidence)[1]
                    self.assertEqual([entry[k] for k in ('reference_ms', 'reference_from', 'control_ms', 'pytorch_range_ms')],
                                     [.4, 'pytorch', .5, [.3, .9]])
                else:
                    with self.assertRaisesRegex(SystemExit, 'takes 9 requests'):
                        self.record.checked(evidence)

    def test_a_recorded_task_is_usable_before_the_others(self):
        job = self.references[3]
        task_id = self.script.judge_files(job)[0]
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output, paths = Path(directory), {}
            for name, path in (('calibration', task_registry.HARNESS_CALIBRATION), ('baselines', self.record.BASELINES), ('golden', self.record.GOLDEN)):
                paths[name] = output / f'{name}.json'
                paths[name].write_text(path.read_text())
            data = json.loads(paths['calibration'].read_text())
            data['pending'].update({key: {'worker': 'w', 'reference_ms': None, 'todo': 'time it'} for key in data['tasks']})
            data['tasks'] = {}
            paths['calibration'].write_text(json.dumps(data))
            self.script.write_references([job], {job.name: [self.report(job, .04)] * 3}, output)
            with mock.patch.object(task_registry, 'HARNESS_CALIBRATION', paths['calibration']), \
                    mock.patch.multiple(self.record, BASELINES=paths['baselines'], GOLDEN=paths['golden']):
                with self.assertRaises(task_registry.UncalibratedTask):
                    task_registry.require_runnable(job.task, job.shape)
                self.record.main(list((output / 'references').iterdir()))
                self.assertEqual(task_registry.require_runnable(job.task, job.shape).task_id, task_id)
                with self.assertRaises(task_registry.UncalibratedTask):
                    task_registry.require_runnable('gdn_decode')

    def test_start_times_are_recorded(self):
        jobs, script = self.script.starts(), self.script
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output, variants = Path(directory), Path(directory, 'variants.json')
            variants.write_text(start_kernel.VARIANTS.read_text())
            (output / 'requests').mkdir()
            with mock.patch.object(start_kernel, 'VARIANTS', variants), \
                    mock.patch.object(task_registry, 'calibration', return_value={'reference_ms': .2, 'control_ms': .5}):
                with self.assertRaises(SystemExit):
                    script.record_starts(output)
                for job in jobs:
                    for n, latency in enumerate((.3, .1, .2)):
                        (output / 'requests' / f'{job.name}-{n}.json').write_text(json.dumps(self.report(job, latency)))
                before = json.loads(variants.read_text())['variants']
                script.record_starts(output, [jobs[0].name])
                one = json.loads(variants.read_text())['variants']
                self.assertEqual([name for name in one if one[name] != before[name]], [jobs[0].name])
                self.assertEqual(one[jobs[0].name]['latency_timer'], HARNESS_CALIBRATION['timer_id'])
                script.record_starts(output)
            after = json.loads(variants.read_text())['variants']
        self.assertEqual({entry['latency_timer'] for entry in after.values()}, {HARNESS_CALIBRATION['timer_id']})
        self.assertEqual({entry['latency_ms'] for entry in after.values() if entry['rung'] != 'control'}, {.2})
        self.assertEqual({entry['latency_ms'] for entry in after.values() if entry['rung'] == 'control'}, {.5})


if __name__ == '__main__':
    unittest.main()
