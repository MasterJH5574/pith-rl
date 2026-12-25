"""The parallel check (the RL config's "parallel_check"; staged_measure.ParallelCheck) gives run_cases' verdict: CPU-only, on
the stub GPU of test_staged_measure. Needs Torch."""
import importlib.util
import json
import os
import re
import signal
import sys
import unittest
from unittest import mock

from . import test_launch_deadline, test_staged_measure as staged

HAS_TORCH = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('ml_dtypes') is not None
KERNELS = {
    **{name: staged.KERNELS[name] for name in ('correct', 'wrong_first_case', 'crash_second_case', 'crash_in_timing')},
    'error_last_case': {'8': 'error'},
    'wrong_last_case': {'8': 'wrong'},
    # Only the first failure counts, whatever the launches after it do.
    'wrong_then_crash': {'2': 'wrong', '3': 'crash'},
    'wrong_then_error': {'2': 'wrong', '3': 'error'},
    'wrong_then_hang': {'2': 'wrong', '3': 'hang'},
    'wrong_twice': {'2': 'wrong', '3': 'wrong'},
}
# Appended to the oracle: a check that takes a while, or fails by itself, or a Torch reference that disagrees.
SLOW = '\n_assess = assess\ndef assess(*args):\n    import time\n    time.sleep(.3)\n    return _assess(*args)\n'
SLOW_FIRST = ('\n_assess = assess\ndef assess(before, after, expected):\n    import time\n    found = _assess(before, after, expected)\n'
              '    time.sleep(0 if not found["ok"] and found["failed_elements"] < after["Y"].size else .5)\n    return found\n')
RAISES = '\ndef assess(*args):\n    raise ZeroDivisionError("ours")\n'
KILLED = '\ndef assess(*args):\n    import os\n    os.kill(os.getpid(), 9)\n'
RAISES_WRONG = ('\n_assess = assess\ndef assess(*args):\n    found = _assess(*args)\n'
                '    if not found["ok"]:\n        raise ZeroDivisionError("ours")\n    return found\n')
# The check of case 3 is killed, at once; those of the others take a while. Only the parallel check has a process per case.
KILLED_LATER = ('\n_assess = assess\ndef assess(*args):\n    import os, sys, time\n'
                '    caller = sys._getframe(1)\n'
                '    if caller.f_code.co_name == "_check" and caller.f_locals["number"] == 2:\n        os.kill(os.getpid(), 9)\n'
                '    time.sleep(.3)\n    return _assess(*args)\n')
DISAGREES = ('\n_reference = torch_reference\ndef torch_reference(*tensors):\n    import os\n'
             '    return {k: v * 0 + 5 if "measure_launcher" in " ".join(__import__("sys").argv) and '
             '"stub_candidate" not in __import__("sys")._getframe(1).f_globals["__name__"] else v for k, v in _reference(*tensors).items()}\n')


def measured(behaviour, parallel, oracle='', **options):
    """The verdict of one measure, with text added to its oracle."""
    files = staged.judge_files

    def judge_files(task, size=None):
        worker, name, found = files(task, size)
        return worker, name, {**found, name + '.py': found[name + '.py'] + oracle}
    with mock.patch.object(staged, 'judge_files', judge_files):
        envelope = staged.measure('silu_and_mul', behaviour, True, parallel_check=parallel, **options)
    found = staged.verdict(envelope)
    return found, envelope


@unittest.skipUnless(HAS_TORCH, 'Torch is not installed')
class ParallelCheckTests(unittest.TestCase):
    maxDiff = None

    def both(self, behaviour, **options):
        (old, _), (new, envelope) = (measured(behaviour, parallel, **options) for parallel in (False, True))
        self.assertEqual(old, new)
        return new, envelope

    def test_the_verdict_and_the_report_are_the_same(self):
        for name, behaviour in KERNELS.items():
            with self.subTest(kernel=name):  # with slow checks the later launches come before the verdict
                found, _ = self.both(behaviour, oracle=SLOW)
                self.assertEqual((found.get('report') or {}).get('failure_kind') == 'correctness', name.startswith('wrong'))

    def test_the_launch_deadline(self):
        for behaviour, breach in (({'2': 'gpu_hang'}, 2), ({'1': 'gpu_never_starts'}, 1), ({'2': 'wrong', '3': 'gpu_hang'}, None),
                                  ({'2': 'wrong'}, None), ({}, None)):
            with self.subTest(behaviour):
                (old, checks), (new, now) = (test_launch_deadline.staged(behaviour, 1, parallel_check=on) for on in (False, True))
                for one in (old, new):
                    one.get('deadline', {}).pop('waited_seconds', None)
                    if breach:
                        one['phase'] = re.sub(r'waited=\S+', '', one['phase'])
                self.assertEqual((staged.verdict(old), old.get('deadline'), checks), (staged.verdict(new), new.get('deadline'), now))
                self.assertEqual((new.get('deadline') or {}).get('case'), breach)

    def test_the_first_case_counts_also_when_a_later_one_is_checked_sooner(self):
        found, _ = self.both({'2': 'wrong', '3': 'wrong', '4': 'crash'}, oracle=SLOW_FIRST)
        self.assertEqual(len(found['report']['correctness_cases']), 2)

    def test_a_correct_kernel_is_timed_after_all_checks(self):
        found, envelope = self.both({}, oracle=SLOW)
        self.assertTrue(found['report']['correct'])
        phases = [name for name, _ in envelope['marks']['phases']]
        self.assertEqual(phases[-5:], ['assessed', 'timing', 'copies_ready', 'candidate_timed', 'printed'])
        self.assertTrue(envelope['marks']['parallel_check'])
        plain = measured({}, False, oracle=SLOW)[1]
        self.assertGreater(staged.run_seconds(plain), staged.run_seconds(envelope) + 1)

    def test_a_wrong_kernel_is_not_timed(self):
        for behaviour in ({'8': 'wrong'}, {'2': 'wrong'}):
            _, envelope = measured(behaviour, True, oracle=SLOW)
            self.assertNotIn('timing', [name for name, _ in envelope['marks']['phases']])

    def test_faults_of_ours_stay_ours(self):
        for oracle in (RAISES, DISAGREES):
            for parallel in (False, True):
                with self.subTest(oracle=oracle[:20], parallel=parallel):
                    found, envelope = measured({'2': 'wrong'}, parallel, oracle=oracle)
                    self.assertEqual((found['exit_code'], found['failure_kind'], found['report']), (1, None, None))
                    self.assertIn('ZeroDivisionError' if oracle is RAISES else 'oracle disagreement', envelope['stderr'])
        found, _ = measured({}, True, oracle=KILLED)
        self.assertEqual((found['exit_code'], found['failure_kind']), (-signal.SIGKILL, None))
        self.assertTrue(found['phase'].startswith('trusted_'), found['phase'])

    def test_a_check_that_fails_before_a_launch_that_fails(self):
        for later in ('crash', 'error', 'hang'):
            with self.subTest(later):
                for parallel in (False, True):
                    found, envelope = measured({'2': 'wrong', '3': later}, parallel, oracle=RAISES_WRONG)
                    self.assertEqual((found['exit_code'], found['report'], found['phase']), (1, None, 'trusted_check case 2'))
                    self.assertIn('ZeroDivisionError', envelope['stderr'])

    def test_a_check_that_is_killed_after_a_case_that_failed(self):
        found, _ = self.both({'2': 'wrong'}, oracle=KILLED_LATER)
        self.assertEqual(len(found['report']['correctness_cases']), 2)
        found, _ = measured({}, True, oracle=KILLED_LATER)
        self.assertEqual((found['exit_code'], found['phase']), (-signal.SIGKILL, 'trusted_check case 3'))

    def test_with_the_quick_end(self):
        for behaviour in ({}, {'2': 'wrong'}, {'2': 'error'}, {'2': 'wrong', '3': 'crash'}):
            self.both(behaviour, quick_exit=True)

    def test_no_process_is_left(self):
        for behaviour in ({}, {'2': 'crash'}, {'2': 'wrong', '3': 'hang'}):
            measured(behaviour, True)
            left = [pid for pid in os.listdir('/proc') if pid.isdigit() and self.launcher_of_ours(pid)]
            self.assertEqual(left, [])

    @staticmethod
    def launcher_of_ours(pid):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as file, open(f'/proc/{pid}/status') as status:
                return b'measure_launcher.py' in file.read() and 'State:\tZ' not in status.read() \
                    and os.stat(f'/proc/{pid}').st_uid == os.getuid() \
                    and open(f'/proc/{pid}/environ').read().count('TIRX_PARALLEL_CHECK=1') == 1
        except OSError:
            return False

    def test_what_it_does_not_apply_to(self):
        for options in ({'timing_only': True}, {'time_baseline': True}):
            old, new = (measured({}, parallel, **options)[1] for parallel in (False, True))
            self.assertEqual([name for name, _ in old['marks']['phases']], [name for name, _ in new['marks']['phases']])


class SwitchTests(unittest.TestCase):
    def test_the_manifest(self):
        module = staged.executor()
        self.assertEqual((module._switch({}, 'parallel_check'), module._switch({'staged': True, 'parallel_check': True},
                                                                                'parallel_check')), (False, True))
        for manifest in ({'parallel_check': True}, {'staged': True, 'parallel_check': 1.5}):
            with self.assertRaises(ValueError):
                module._switch(manifest, 'parallel_check')
        self.assertIn(f"PARALLEL_CHECK_ENV = '{module.PARALLEL_CHECK_ENV}'", (staged.BASE / 'staged_measure.py').read_text())


if __name__ == '__main__':
    unittest.main()
