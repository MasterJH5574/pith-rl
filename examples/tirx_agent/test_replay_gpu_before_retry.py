"""rl/replay_gpu_before_retry.py over faked parts: CPU-only, no sandbox and no judge.

python3 -m unittest examples.tirx_agent.test_replay_gpu_before_retry -v
"""
import asyncio
import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .kcoral_evaluator import JUDGE_BUSY, EvaluationInfrastructureError
from .test_cpu_gate import killed_gate
from .test_gpu_before_retry import OURS, PASS, SLOW_BUILD, WRONG, refused_gate
from .test_start_grade import load_script

SLOW = killed_gate
CLEAN = lambda: killed_gate(clean=True)  # noqa: E731
# id: (the CPU gate runs, the GPU evaluations) as each ends, in the order they are first needed: the usual order's, then
# what the switch adds.
KERNELS = {
    'quick': ([CLEAN], []),
    'wrong': ([SLOW, CLEAN], [WRONG]),
    'good': ([SLOW, CLEAN], [PASS]),
    'refused': ([SLOW, refused_gate], [PASS]),
    'unfinished': ([SLOW, lambda: killed_gate(checks_seconds=1799.)], [PASS]),
    'ours': ([SLOW, CLEAN], [OURS, PASS]),
    'limit': ([SLOW, CLEAN], [SLOW_BUILD, SLOW_BUILD]),
}


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.script = load_script('replay_gpu_before_retry')
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.entries = []
        for name in KERNELS:
            (self.base / f'{name}.py').write_text(name)
            self.entries.append({'id': name, 'task': 'gemm', 'shape': None, 'file': f'{name}.py',
                                 'sha256': hashlib.sha256(name.encode()).hexdigest()})
        self.gates = {name: list(gates) for name, (gates, _) in KERNELS.items()}
        self.gpu = {name: list(gpu) for name, (_, gpu) in KERNELS.items()}
        self.busy, self.requests, self.broken = {'good'}, [], None

    def run_phase(self, phase, cpus=16):
        """A phase as the command runs it, the parts faked by the kernel's name."""
        test, script = self, self.script

        class Kernel(script.Kernel):
            @property
            def real(self):
                if self._real is None:
                    real, name = super().real, self.entry['id']

                    async def measure(source, metadata, *, large_compile, record_proof):
                        test.requests.append(name)
                        if name in test.busy:
                            test.busy.remove(name)
                            raise EvaluationInfrastructureError(JUDGE_BUSY)
                        measure.count += 1
                        (measure.directory / f'evaluation-{measure.count:03d}.service.json').write_text(json.dumps({
                            'result': {'lease_held_ms': 12000, 'queue_ms': 1000, 'lease_wait_ms': 2000},
                            'client_timing': {'slot_wait_start': 5., 'slot_acquired': 9.}}))
                        return json.loads(json.dumps(test.gpu[name].pop(0)))
                    measure.count, measure.directory, measure.task_id = 0, real.gpu.directory, 'task'
                    real.gpu = measure
                return self._real

        def environment(image, *, log_dir, **_):
            [name] = [part for part in Path(log_dir).parts if part in KERNELS]
            if name == self.broken:
                raise RuntimeError('no sandbox')
            return self.gates[name].pop(0)()

        async def no_sleep(_):
            return None
        printed = io.StringIO()
        with patch.object(script, 'Kernel', Kernel), patch.object(script.asyncio, 'sleep', no_sleep), \
                patch.object(script, 'sandbox_runtime', lambda: {'backend': 'enroot', 'gate_cpus': 4}), \
                patch.object(script, 'default_image', lambda *_: 'img'), \
                patch('examples.tirx_agent.checked_evaluator.make_environment', environment), \
                patch.dict('os.environ', {'TIRX_KCORAL_URL': 'http://unused'}), contextlib.redirect_stdout(printed), \
                contextlib.redirect_stderr(printed):
            done = asyncio.run(script.run(phase, self.entries, self.base, self.base / 'out', cpus))
        self.printed = printed.getvalue()
        return done, script.summarize(self.entries, self.base / 'out')

    def test_the_first_phase_asks_the_judge_nothing_and_goes_on_where_it_stopped(self):
        self.broken = 'wrong'
        done, result = self.run_phase('first')
        self.assertEqual((done, len(result['first_runs']), self.requests), (False, len(KERNELS) - 1, []))
        with self.assertRaisesRegex(SystemExit, '1 kernels have no first CPU run'):
            self.run_phase('both')
        self.broken = None
        done, result = self.run_phase('first')  # each gate list would run out if a kept part ran again
        self.assertEqual((done, result['cut_off'], result['first_runs']['quick']['cut_off']), (True, len(KERNELS) - 1, False))
        self.assertEqual(self.requests, [])

    def test_both_orders_of_every_outcome(self):
        self.run_phase('first')
        done, result = self.run_phase('both')
        self.assertTrue(done, self.printed)
        rows = {row['id']: row for row in result['rows']}
        self.assertNotIn('quick', rows)
        parts = {name: (row['usual']['parts'], row['gpu_first']['parts'], row['outcome']) for name, row in rows.items()}
        cpu, retry, first, second = 'cpu', 'cpu-escalated', 'gpu-1', 'gpu-2'
        outcomes = self.script.OUTCOMES
        self.assertEqual(parts, {
            'wrong': ([cpu, retry, first], [cpu, first], outcomes[0]),
            'good': ([cpu, retry, first], [cpu, first, retry], outcomes[1]),
            'refused': ([cpu, retry], [cpu, first, retry], outcomes[2]),
            'unfinished': ([cpu, retry, first], [cpu, first, retry], outcomes[3]),
            'ours': ([cpu, retry, first], [cpu, first, retry, second], outcomes[4]),
            'limit': ([cpu, retry, first], [cpu, first, retry, second], outcomes[4])})
        self.assertEqual({name: (row['usual']['graded'], row['gpu_first']['graded']) for name, row in rows.items()},
                         {'wrong': ('failed', 'failed'), 'good': ('correct', 'correct'), 'refused': ('failed', 'failed'),
                          'unfinished': ('not graded', 'not graded'), 'ours': ('not graded', 'correct'),
                          'limit': ('failed', 'failed')})
        self.assertEqual(result['grade_changes'], ['ours'])
        self.assertEqual(self.requests.count('good'), 2)  # refused as busy once, sent again
        self.assertEqual((rows['refused']['usual']['gpu'], rows['refused']['gpu_first']['gpu'],
                          rows['refused']['gpu_first']['judge_queue'], rows['refused']['gpu_first']['judge_wait'],
                          rows['ours']['gpu_first']['requests']), (0, 12., 3., 7., 2))
        # Again: nothing is left to run.
        asked = len(self.requests)
        self.assertTrue(self.run_phase('both')[0])
        self.assertEqual(len(self.requests), asked)
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            self.script.show(result)
        self.assertIn('grades changed: ours', shown.getvalue())

    def test_the_times_are_sums_of_the_parts_used(self):
        self.run_phase('first')
        self.run_phase('both')
        for name, key, seconds in (('wrong', 'cpu', 600), ('wrong', 'cpu-escalated', 900), ('wrong', 'gpu-1', 60),
                                   ('refused', 'cpu', 600), ('refused', 'cpu-escalated', 500), ('refused', 'gpu-1', 100)):
            for path in (self.base / 'out' / name / 'parts' / f'{key}.json', self.base / 'out' / name / 'orders.json'):
                value = json.loads(path.read_text())
                for part in [value] if path.stem == key else [p for o in value.values() for p in o['parts'] if p['part'] == key]:
                    part['seconds'] = seconds
                path.write_text(json.dumps(value))
        rows = {row['id']: row for row in self.script.summarize(self.entries, self.base / 'out')['rows']}
        self.assertEqual([rows['wrong'][o][k] for o in ('usual', 'gpu_first') for k in ('finish', 'retry')], [1560, 900, 660, 0])
        self.assertEqual((rows['wrong']['saved'], rows['refused']['saved'], rows['refused']['saved_without_judge_wait']), (900, -100, -93))

    def test_the_live_phase_takes_one_kernel_of_each_outcome(self):
        self.run_phase('first')
        with self.assertRaisesRegex(SystemExit, '0 of 6 kernels are done'):
            self.run_phase('live')
        _, result = self.run_phase('both')
        chosen = self.script.choose(result['rows'])
        self.assertEqual(set(chosen), set(self.script.OUTCOMES))
        self.assertEqual({chosen[o] for o in self.script.OUTCOMES[:4]}, {'wrong', 'good', 'refused', 'unfinished'})

    def test_sandboxes_together_stay_within_the_cpus(self):
        async def main():
            cpus, now, most, order = self.script.Cpus(16), 0, 0, []

            async def sandbox(name, width):
                nonlocal now, most
                await cpus.take(width)
                now += width
                most = max(most, now)
                order.append(name)
                await asyncio.sleep(0)
                now -= width
                cpus.give(width)
            await asyncio.gather(*(sandbox(i, 8 if i % 3 == 2 else 4) for i in range(12)))
            return most, order, cpus.free
        self.assertEqual(asyncio.run(main()), (16, list(range(12)), 16))


if __name__ == '__main__':
    unittest.main()
