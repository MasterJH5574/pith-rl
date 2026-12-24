"""validate_judge_lease.py against a stub of the GPU process and of the judge: the pairs it makes and what it accepts."""
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/rl/validate_judge_lease.py'
RUN_KERNEL = '''import os, sys, time
import numpy as np
def mark(name):
    with open(os.environ['TIRX_MARKS'], 'a') as file:
        file.write(f'{name} {time.monotonic():.4f}\\n')
def gpu_stage(shift, wait):
    mark('launched')
    if wait:
        os._exit(86)
    if shift > 1000:
        raise RuntimeError('CUDA')
    return None, [], {'Y': np.full((2, 2), 2.0)}, ['Y']
def bench(printer, executable, args, reps): pass
def main(argv=None):
    argv = argv or sys.argv[1:]
    if 'compile' in argv:
        return 0
    print('tirx-preparing\\ntirx-ready {}', flush=True)
    if sys.stdin.readline() != 'go\\n':
        return 75
    values = dict(arg.split('=') for arg in argv if '=' in arg)
    try:
        gpu_stage(int(values['shift']), int(values['wait']))
    except RuntimeError:
        return 1
    if '--bench' in argv:
        bench(None, None, [], 3)
    print('ran', flush=True)
    mark('printed')
    time.sleep(0 if os.environ.get('TIRX_QUICK_EXIT') else .05)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
'''
STUBS = {'run_kernel.py': RUN_KERNEL, 'gpu_timing.py': 'def samples_ms(function, args, *, number): return [.01, .011, .012]\n',
         'torch.py': 'class cuda:\n    mem_get_info = staticmethod(lambda: (190000 << 20, 192000 << 20))\n'}


def script():
    spec = importlib.util.spec_from_file_location('validate_judge_lease_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PairTests(unittest.TestCase):
    def test_pairs_of_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, text in STUBS.items():
                Path(directory, name).write_text(text)
            source = SCRIPT.read_text()
            self.assertEqual(source.count("'/work/ends.py'"), 5)
            copied = Path(directory, 'validate.py')
            copied.write_text(source.replace("'/work/ends.py'", repr(directory + '/ends.py')).replace('SECONDS = 60 ', 'SECONDS = 6 '))
            done = subprocess.run([sys.executable, str(copied), '--inside', '1'], capture_output=True, text=True, timeout=60,
                                  env={**os.environ, 'TIRX_TRUSTED': directory, 'TIRX_MARKS': directory + '/marks'})
        self.assertEqual(done.returncode, 0, done.stderr)
        tries = [json.loads(line) for line in done.stdout.splitlines()]
        module = script()
        self.assertGreaterEqual(len(tries), 8)
        self.assertEqual({(one['state'], one['how']) for one in tries[:8]}, {(s, h) for s in module.STATES for h in module.HOWS})
        for one in tries:
            self.assertEqual(one['code'], module.STATES[one['state']][2])
            self.assertEqual(one['exit_seconds'] is None, one['state'] in ('crash', 'hang'))
            following = one['next']
            self.assertEqual((following['code'], following['free_mib'], following['correct'], following['samples_ms']),
                             (0, 190000, True, [.01, .011, .012]))
            self.assertLess(following['launched_seconds'], following['seconds'])


class JudgedTests(unittest.TestCase):
    def test_what_is_accepted(self):
        module = script()
        good = [{'state': state, 'how': how, 'code': code, 'seconds': 1, 'exit_seconds': None if code else .9,
                 'next': {'code': 0, 'launched_seconds': .5, 'seconds': 2, 'free_mib': 190000, 'correct': True,
                          'samples_ms': [.01, .01, .01]}}
                for state, (_, _, code) in module.STATES.items() for how in module.HOWS for _ in range(module.TRIES)]
        self.assertEqual(module.judged(good)[1], [])
        self.assertEqual(module.judged(good[1:])[1], ['sound: too few tries'])

        def problems(change, key=None, **values):
            tries = copy.deepcopy(good)
            for one in tries:
                if one['how'] == 'quick' and one['state'] == 'sound':
                    (one[key] if key else one).update(values)
                    if change == 'one':
                        break
            return ' '.join(module.judged(tries)[1])
        for text, found in (('not made', problems('one', code=1)), ('next runs failed', problems('one', 'next', code=1)),
                            ('next runs failed', problems('one', 'next', correct=False)),
                            ('less memory', problems('one', 'next', free_mib=180000)),
                            ('starts later', problems('all', 'next', launched_seconds=.7)),
                            ('timed +5.00%', problems('all', 'next', samples_ms=[.0105] * 3)),
                            ('next runs failed', problems('all', 'next', samples_ms=[]))):
            self.assertIn('sound: ', found)
            self.assertIn(text, found)
        self.assertTrue(module.judged([])[1])


class SendTests(unittest.TestCase):
    def test_the_requests_and_the_summary(self):
        try:
            from examples.tirx_agent import gpu_run
        except ImportError as error:
            self.skipTest(str(error))
        import asyncio
        import contextlib
        from unittest import mock
        module, sent = script(), []
        lines = [{'state': state, 'how': how, 'code': code, 'seconds': 1, 'exit_seconds': .5,
                  'next': {'code': 0, 'launched_seconds': .5, 'free_mib': 9, 'correct': True, 'samples_ms': [1.0]}}
                 for state, (_, _, code) in module.STATES.items() for how in module.HOWS for _ in range(3)]

        def execute(runner, p, *rest):
            name = Path(runner.directory).name
            sent.append((name, runner.quick_exit, runner.helpers_later, runner.launch_deadline))
            text, code, extra = 'ran ends once\nbench: 9 us', 0, {}
            if name.startswith('ends'):
                text = '\n'.join(map(json.dumps, lines))
            elif name == 'script-many':
                text = 'all ended True'
            elif name == 'script-hung':
                text, code, extra = 'before', 86, {'launch_deadline': {'outcome': 'exceeded', 'limit_seconds': 10.0}}
            elif name.startswith('script-timed'):
                text = json.dumps({'us_per_launch': 9.0, 'samples_ms': .01 if slower is None or 'off' in name else slower})
            return {'returncode': code, 'exit_code': code, 'step': 'run', 'timed_out': False, 'stdout': text + '\n', 'stderr': '',
                    **extra}, {'status': 'COMPLETED', 'lease_held_ms': 5}
        slower = None
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(gpu_run.GpuRunner, 'execute', execute), \
                mock.patch.dict(os.environ, {'TIRX_KCORAL_URL': 'http://127.0.0.1:1'}), contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(asyncio.run(module.send(Path(directory), 1, False)), 3, said.getvalue())  # three tries of each only
            self.assertEqual(asyncio.run(module.send(Path(directory), 4, False)), 0, said.getvalue())
            summary = json.loads(Path(directory, 'summary.json').read_text())
            slower = .011
            self.assertEqual(asyncio.run(module.send(Path(directory), 4, False)), 1)
            self.assertIn('+10.00%', json.loads(Path(directory, 'summary.json').read_text())['problems'][0])
        self.assertEqual([one[0] for one in sent if one[0].startswith('ends')], ['ends-0', 'ends-1', 'ends-2', 'ends-3'])
        for start, place in (('run-quick_exit-', 1), ('run-helpers_later-', 2), ('script-timed-', 3)):
            self.assertEqual({(start + 'on' in one[0], one[place]) for one in sent if one[0].startswith(start)},
                             {(True, True), (False, False)})
        self.assertEqual(summary['quick_exit'], {'off': [5] * 5, 'on': [5] * 5})
        self.assertEqual(summary['launch_limit']['hung'], {'exit_code': 124, 'lease_ms': 5})



class EvaluationTests(unittest.TestCase):
    def evaluations(self, wrong=lambda name, side: False):
        """evaluations() with a judge that gives the expected reports; wrong(name, side): but for these."""
        try:
            from examples.tirx_agent import kcoral_evaluator
        except ImportError as error:
            self.skipTest(str(error))
        import asyncio
        from unittest import mock
        module, asked = script(), []
        kernels = module.evaluated()

        class Evaluator:
            def __init__(self, directory, *, url, task, quick_exit=False, parallel_check=False):
                self.side = 'quick_exit' if quick_exit else 'parallel_check' if parallel_check else 'off'
                self.task = self.task_id = task

            async def __call__(self, source, metadata):
                [(name, fails)] = [(name, fails) for name, (task, kernel, fails) in kernels.items() if kernel == source]
                asked.append((name, self.side, self.task))
                if wrong(name, self.side):
                    fails = 'another case'
                if fails is None:
                    return {'correct': True, 'failure_kind': None, 'latency_ms': 1.0}
                return {'correct': False, 'failure_kind': 'correctness', 'case': fails}
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(kcoral_evaluator, 'KcoralEvaluator', Evaluator):
            return asked, *asyncio.run(module.evaluations('u', Path(directory)))

    def test_every_kernel_is_evaluated_each_way(self):
        asked, found, problems = self.evaluations()
        self.assertEqual((len(asked), len(set(asked)), problems), (90, 18, []))
        self.assertEqual({task for *_, task in asked}, {'silu_and_mul', 'rope_kv_append', 'paged_gqa_decode'})
        self.assertEqual(found['rope_kv_append, correct']['parallel_check']['latency_ms'], [1.0] * 5)

    def test_another_verdict_is_a_problem(self):
        for name in script().evaluated():
            for sides in (('parallel_check',), ('off', 'quick_exit', 'parallel_check')):
                problems = self.evaluations(lambda one, side: (one, side in sides) == (name, True))[2]
                self.assertEqual([problem.startswith(f'evaluations, {name}: the reports differ') for problem in problems], [True])

    def test_the_kernels_hang_after_the_case_they_fail(self):
        sys.path.insert(0, str(SCRIPT.parents[1]))
        self.addCleanup(sys.path.remove, str(SCRIPT.parents[1]))
        kernels = script().evaluated()
        for task, wrong, hung in (('rope_kv_append', lambda c: c['OFFSETS'][-1] == 32, lambda c: c['OFFSETS'][-1] == 1),
                                  ('paged_gqa_decode', lambda c: c['KV_LEN'][0] == 256,
                                   lambda c: c['KV_LEN'][0] == 256 and not c['Q'][0, 0, :2].any())):
            names, wrongs, hangs = [], [], []
            for name, inputs in importlib.import_module(task + '_reference').cases(1):
                names.append(name)
                wrongs += [name] if wrong(inputs) else []
                hangs += [name] if hung(inputs) else []
            self.assertEqual(kernels[task + ', wrong then hung'][2], wrongs[0])
            self.assertGreater(names.index(hangs[0]), names.index(wrongs[0]))


if __name__ == '__main__':
    unittest.main()
