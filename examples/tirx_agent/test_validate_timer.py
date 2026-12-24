"""rl/validate_timer.py: its kernels, its rule, and the verdicts it expects."""
import importlib
from pathlib import Path
import sys
import unittest
from unittest import mock

from .test_measure_timer_resets import GDN, SILU

SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
TIMER = ('timer', 'hash')


class ValidateTimerTests(unittest.TestCase):
    def setUp(self):
        path = mock.patch.object(sys, 'path', [str(SETUP / 'rl'), str(SETUP), *sys.path])
        path.start()
        self.addCleanup(path.stop)
        self.script = importlib.import_module('validate_timer')

    def test_the_large_kernels(self):
        gemv, rope = ((SETUP / f'rl/controls/{name}.py').read_text() for name in ('gemv_decode', 'rope_kv_append'))
        made = self.script.sources(gemv, rope)
        self.assertEqual((made['gemv'], made['rope']), (gemv, rope))
        self.assertEqual([made[name].count('L2__cache_hint') for name in ('gemv_fifth', 'rope_loads')], [1, 4])
        known = {*made, 'none', 'loads', 'quarter', 'prefetch', 'ystay', 'gdn', 'gdn_l2'}
        self.assertEqual({name for names in self.script.GROUPS.values() for name in names}, known)
        self.assertEqual({*self.script.TWINS, *self.script.TWINS.values()}, known)

    def found(self, **changed):
        """Requests in which hinted kernels gain 2 us with one copy only; changed: {variant: {mode: us}}."""
        script, requests = self.script, {}
        for name, names in script.first_study.rotated(script.GROUPS, script.ROUNDS).items():
            requests[name] = {'lines': [{'variant': v, 'us': {'one': 6. if v in script.TWINS else 8., 'judge': 8.1, 'fresh': 8.2, **changed.get(v, {})},
                                         'copies': {}, 'judge_mode_peak_bytes': 1, 'free_bytes': 5, 'total_bytes': 9, 'backends': ['cupti'],
                                         'timer_id': 'timer', 'timer_sha256': 'hash'} for v in names]}
        return requests

    def test_the_rule_compares_with_fresh_buffers(self):
        judge = lambda **changed: self.script.summarize(self.found(**changed), TIMER)
        good = judge()
        self.assertEqual((good['verdict'], good['gpu_free_bytes']), ('holds', [5, 5]))
        # Slower than its twin on fresh buffers: as fast as the twin on the judge's is a gain it kept.
        self.assertEqual(judge(prefetch={'judge': 8.8, 'fresh': 8.9})['verdict'], 'holds')
        self.assertEqual(judge(prefetch={'judge': 8.1, 'fresh': 8.9})['verdict'], 'fails')
        for name in self.script.TWINS:
            self.assertEqual(judge(**{name: {'judge': 8.0}})['verdict'], 'fails', name)
            self.assertEqual(judge(**{name: {'judge': 8.05}})['verdict'], 'holds', name)
        self.assertEqual(judge(loads={'one': 8.})['verdict'], 'invalid')

    def test_a_missing_time_or_another_timer_is_invalid(self):
        self.assertEqual(self.script.summarize(self.found(), ('timer', 'other'))['verdict'], 'invalid')
        found = self.found()
        found['large-1']['lines'].pop()
        self.assertEqual(self.script.summarize(found, TIMER)['verdict'], 'invalid')

    def test_the_verdicts(self):
        try:
            importlib.import_module('time_kernels')
        except ImportError as error:
            self.skipTest(str(error))
        jobs, wrong = self.script.verdict_jobs(SILU + 'NEG_LOG2E = -1.4426950408889634\n', GDN)
        found = {job.name: [{'correct': job.name not in wrong, 'failure_kind': 'correctness' if job.name in wrong else None}] for job in jobs}
        problem = lambda **changed: self.script.verdicts_problem(jobs, {**found, **changed}, wrong)
        self.assertEqual((len(jobs), problem()), (5, []))
        self.assertEqual(problem(largest=[{'correct': False, 'failure_kind': 'execution'}]), ['largest'])
        self.assertEqual(problem(wrong=[{'correct': True}]), ['wrong'])
        self.assertEqual(problem(wrong=[{'correct': False, 'failure_kind': 'execution'}]), ['wrong'])


if __name__ == '__main__':
    unittest.main()
