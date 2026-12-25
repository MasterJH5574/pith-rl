"""harness_check.py with "check_reuse": the finished steps on the same bytes answer later commands (Steps)."""
import contextlib
import functools
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import unittest
from unittest import mock

from . import checked_evaluator, core, enroot_worker, start_kernel
from .environment import make_environment
from .test_harness_messages import HarnessTool
from .task_registry import BASE

VARIANT = start_kernel.get_variant('grouped_fp8_gemm__start_slow_68d5007b')
SOURCE = 'import math\nimport tirx_kernels.tirx_lite as txl\nROWS = math.prod((4, 4))\n'
PROBE = ('dump', 'racecheck', 'synccheck', 'numsim')
WRONG = ('numerical_mismatch', {'failed_elements': 3})
TIME = re.compile(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d')


def race(path, line=3, size=10):
    span = {'source_name': str(path), 'line': line}
    return ('checker_findings', {'verdict': 'error', 'findings': [
        {'status': 'error', 'kind': 'data_race', 'message': 'm' * size, 'details': {'span': span}}]})


class Reuse(HarnessTool):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.work, self.ran = self.root / 'work', []
        self.work.mkdir()

    @contextlib.contextmanager
    def harness(self, on=True, **steps):
        """harness_check whose steps do not run: steps gives a step's failure kind and report."""
        with self.tool(VARIANT.task) as tool:
            def step(path, mode, task):
                self.ran.append(mode)
                sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                tool.WARNINGS[:] = [f'kernel.py:1: of {sha256}']
                tool.MBARRIERS.clear()
                tool.MBARRIERS[8] = [f'line 1 of {sha256}']
                if mode == 'dump':
                    tool.write_dump({name: f'{name} of {sha256}, run {len(self.ran)}' for name in tool.dump_files()}, self.work)
                kind, report = steps.get(mode, (None, {}))
                status = 'unsupported' if kind == 'checker_unsupported' else 'failed' if kind else 'passed'
                return {'status': status, 'stage': mode, 'tool': mode, 'source_sha256': sha256,
                        'failure_kind': kind, 'report': {'ok': kind is None, 'findings': [], **report}}
            tool.check_registry_task, tool.registry_task = step, lambda: {'entry': 'e', 'parameters': []}
            tool.CHECK_REUSE, tool.START_STEPS = self.root / 'check_reuse', self.root / 'start_steps'
            if on:
                tool.CHECK_REUSE.write_text('on\n')
            yield tool

    def check(self, tool, *argv, source=SOURCE, file='kernel.py'):
        """(exit code, printed result, report file's result) of one command."""
        argv, out = argv or ('probe',), io.StringIO()
        if not (self.work / file).exists() or (self.work / file).read_text() != source:
            (self.work / file).write_text(source)
        code = tool.main([*argv, str(self.work / file)], workspace=self.work, stdout=out)
        self.assertEqual(len(out.getvalue().splitlines()), 1)
        return code, json.loads(out.getvalue()), json.loads((self.work / f'{argv[0]}-report.json').read_text())

    def runs(self, tool, *argv, **options):
        """The steps that a command ran, and its `repeated`."""
        before = len(self.ran)
        _, printed, report = self.check(tool, *argv, **options)
        self.assertEqual(printed.get('repeated'), report.get('repeated'))
        return self.ran[before:], printed.get('repeated')

    def store(self):
        return self.work / '.cache/tirx-checks'


class StepTests(Reuse):
    def test_every_order_of_commands_runs_each_step_once(self):
        with self.harness() as tool:
            for number, order in enumerate(itertools.permutations(('probe', *PROBE))):
                source, known = SOURCE + f'# {number}\n', set()
                for mode in order:
                    steps = PROBE if mode == 'probe' else (mode,)
                    ran, note = self.runs(tool, mode, source=source)
                    self.assertEqual(ran, [step for step in steps if step not in known], order)
                    self.assertEqual([step for step in steps if step in str(note)], [step for step in steps if step in known]
                                     if mode == 'probe' else [])
                    self.assertEqual(note is None, not known & set(steps))
                    known |= set(steps)

    def test_a_kept_step_gives_the_result_of_the_run_and_says_so(self):
        for name, steps, expected in (('passed', {}, 0), ('wrong numbers', {'numsim': WRONG}, 1),
                                      ('a race', {'racecheck': race('x')}, 1)):
            with self.subTest(name), self.harness(**steps) as tool:
                source = SOURCE + f'# {name}\n'
                code, printed, report = self.check(tool, source=source)
                files = {n: (self.work / n).read_text() for n in tool.dump_files()}
                self.check(tool, 'dump', source=source + '# other\n')  # replaces kernel.cuda and kernel.ptx
                ran = len(self.ran)
                again, second, saved = self.check(tool, source=source)
                self.assertEqual((code, again, len(self.ran)), (expected, expected, ran))
                for new, old in ((second, printed), (saved, report)):
                    self.assertEqual(list(new)[:3], ['status', 'reason', 'repeated'])
                    self.assertRegex(new.pop('repeated'), r'^Steps that did not run again: dump \(made in this sandbox at .*\)')
                    self.assertEqual(new | {'checked': 0}, old | {'checked': 0})
                self.assertEqual({n: (self.work / n).read_text() for n in files}, files)
                self.assertIn('repeated', json.loads(Path(second['archived_report']).read_text()))
                self.assertIn('outdated', json.loads((self.work / 'dump-report.json').read_text()))
                step = 'racecheck' if name == 'a race' else 'numsim'
                code, printed, _ = self.check(tool, step, source=source)  # a single check after the probe
                self.assertEqual((code, len(self.ran)), (expected, ran))
                self.assertRegex(printed['repeated'], r'^This is the result of the same check of the same bytes, made in this '
                                 r'sandbox at [-\d]+ [:\d]+; the check did not run again\.$')

    def test_a_kept_step_leaves_main_what_the_run_left(self):
        with self.harness() as tool:
            self.check(tool, 'racecheck')
            left, tool.CHECKED_AT = dict(tool.MBARRIERS), 'later'
            find = tool.Steps.find

            def after_another_step(steps, step):
                tool.MBARRIERS.clear()
                tool.MBARRIERS[24] = ['of the step before']
                return find(steps, step)
            tool.Steps.find = after_another_step
            _, printed, report = self.check(tool, 'racecheck')
            self.assertEqual((tool.MBARRIERS, len(self.ran)), (left, 1))
            self.assertIn(report['checked']['at'], printed['repeated'])  # when it ran, not when it was asked for again
            self.assertNotEqual(report['checked']['at'], 'later')

    def test_the_progress_lines(self):
        with self.harness(numsim=WRONG) as tool:
            def lines(*modes):
                with tempfile.TemporaryFile('w+') as stream, contextlib.redirect_stdout(io.StringIO()):
                    tool.progress_stream = stream.fileno
                    for mode in modes:
                        tool.main([mode, str(self.work / 'kernel.py')], workspace=self.work)
                    stream.seek(0)
                    return TIME.sub('T', stream.read().replace(str(self.work), 'W')).splitlines()
            (self.work / 'kernel.py').write_text(SOURCE)
            reason = '. Reason: the NumSim outputs differ from the expected ones; see report.'
            self.assertEqual(lines('racecheck'), ['racecheck: loading the kernel',
                                                  'racecheck finished: passed; result in W/racecheck-report.json'])
            self.assertEqual(lines('dump')[-1], 'dump finished: passed; result in W/dump-report.json')
            self.assertEqual(lines('probe'), [
                'probe: racecheck passed; running synccheck (3 of 4); finished steps are saved in W/probe-report.json',
                'probe: synccheck passed; running numsim (4 of 4)',
                f'probe finished: failed at numsim; not run again: dump, racecheck; result in W/probe-report.json. Reason: numsim: {reason[10:]}'])
            self.assertEqual(lines('numsim'), ['numsim: failed, from the same check of the same bytes at T; result in '
                                               f'W/numsim-report.json{reason}'])
            self.assertEqual(len(lines('probe')), 1)

    def test_a_probe_stopped_in_a_later_step_is_reported(self):
        line = 'probe: dump passed; running racecheck (2 of 4); finished steps are saved in /workspace/probe-report.json'
        command = 'python /opt/harness_check.py probe kernel.py'
        self.assertEqual(core.unfinished_check(command, line), core.CHECK_UNFINISHED.format(tool='probe', stage='racecheck was running'))
        self.assertEqual(core.unfinished_check(command, line + '\nprobe finished: passed; result in x'), '')

    def test_a_step_without_a_verdict_or_stopped_early_runs_again_and_the_others_do_not(self):
        for mode, kind in (('racecheck', 'checker_execution'), ('synccheck', 'checker_unsupported'), ('dump', 'compile_error'),
                           ('dump', 'trace_error'), ('numsim', 'some_new_kind')):
            with self.subTest(mode=mode, kind=kind), self.harness(**{mode: (kind, {})}) as tool:
                source = SOURCE + f'# {mode} {kind}\n'
                self.check(tool, source=source)
                for command in ('probe', mode):
                    self.assertEqual(self.runs(tool, command, source=source)[0], [mode])

    def test_a_step_that_changes_the_environment_of_the_process_is_kept(self):
        with self.harness() as tool, mock.patch.dict(os.environ):
            step = tool.check_registry_task

            def imports(path, mode, task):
                os.environ['SET_BY_A_LIBRARY'] = mode
                return step(path, mode, task)
            tool.check_registry_task = imports
            self.check(tool)
            del os.environ['SET_BY_A_LIBRARY']  # as in the next command's process
            self.assertEqual(self.runs(tool, 'synccheck')[0], [])
            self.assertEqual(self.runs(tool)[0], [])

    def test_a_probe_goes_on_after_a_step_that_stopped_as_before(self):
        with self.harness(racecheck=('checker_execution', {})) as tool:
            tool.stopped_unproven = lambda result: result['stage'] == 'racecheck'
            self.check(tool)
            self.assertEqual(self.ran, list(PROBE))
            self.assertEqual(self.runs(tool)[0], ['racecheck'])

    def test_a_step_that_a_time_limit_cut_is_not_kept(self):
        with self.harness() as tool:
            step = tool.check_registry_task

            def cut(path, mode, task):
                if mode == 'synccheck':
                    self.assertEqual(tool.in_time(dict, 0), (None, 'no time'))
                return step(path, mode, task)
            tool.check_registry_task = cut
            self.check(tool)
            self.assertEqual(self.runs(tool)[0], ['synccheck'])

    def test_a_step_whose_walk_for_warnings_or_sizes_ran_out_of_time_is_not_kept(self):
        import types
        modules = {name: types.ModuleType(name) for name in ('tirx_harness', 'tirx_harness.numsim', 'tirx_harness.numsim.transpiler',
                                                             'tirx_harness.numsim.transpiler.native_frontend')}
        for walk in ('note_warnings', 'check_expression_size'):
            for name, nodes, runs in (('whole', lambda body: iter(()), []), ('late', lambda body: iter([None]), ['racecheck']),
                                      ('trouble', mock.Mock(side_effect=RuntimeError), ['racecheck'])):
                if (walk, name) == ('check_expression_size', 'trouble'):
                    continue
                with self.subTest(walk, name=name), self.harness() as tool, mock.patch.dict('sys.modules', modules):
                    modules['tirx_harness.numsim.transpiler.native_frontend'].post_order_nodes = nodes
                    if name == 'late':
                        tool.EXPRESSION_SECONDS = -1
                        tool.shuffle_warnings = functools.partial(tool.shuffle_warnings, seconds=-1)
                    step = tool.check_registry_task

                    def walked(path, mode, task):
                        result = step(path, mode, task)
                        getattr(tool, walk)(*[types.SimpleNamespace(body=None), path][:2 if walk == 'note_warnings' else 1])
                        return result
                    tool.check_registry_task = walked
                    source = SOURCE + f'# {walk} {name}\n'
                    self.check(tool, 'racecheck', source=source)
                    self.assertEqual(self.runs(tool, 'racecheck', source=source)[0], runs)

    def test_a_killed_step_leaves_nothing_and_the_finished_ones_stay(self):
        with self.harness() as tool:
            step = tool.check_registry_task

            def killed(path, mode, task):
                if mode == 'synccheck':
                    raise KeyboardInterrupt
                return step(path, mode, task)
            tool.check_registry_task = killed
            for _ in range(2):  # the second one's dump and racecheck are kept ones
                with self.assertRaises(KeyboardInterrupt):
                    self.check(tool)
            self.assertEqual(self.ran, ['dump', 'racecheck'])
            unfinished = json.loads((self.work / 'probe-report.json').read_text())
            self.assertEqual((unfinished['status'], list(unfinished['report']['steps'])), ('unfinished', ['dump', 'racecheck']))
            self.assertIn('racecheck (made in this sandbox', unfinished['repeated'])
            (self.work / 'probe-report.json').write_text(json.dumps({**unfinished, 'command_pid': os.getpid()}))
            out = io.StringIO()
            tool.ended({'signal': 9, 'stopped': False, 'begun': 0, 'seconds': 1, 'cpu_seconds': 0, 'memory_bytes': 0},
                       ['probe', str(self.work / 'kernel.py')], self.work, out)
            self.assertEqual(json.loads(out.getvalue())['repeated'], unfinished['repeated'])
            tool.check_registry_task = step
            self.assertEqual(self.runs(tool)[0], ['synccheck', 'numsim'])

    def test_a_result_whose_reader_has_gone_is_kept(self):
        class Gone(io.StringIO):
            def write(self, text):
                raise BrokenPipeError(32, 'Broken pipe')
        with self.harness() as tool:
            (self.work / 'kernel.py').write_text(SOURCE)
            with self.assertRaises(BrokenPipeError):
                tool.main(['probe', str(self.work / 'kernel.py')], workspace=self.work, stdout=Gone())
            self.assertEqual(self.runs(tool)[0], [])

    def test_anything_else_runs(self):
        with self.harness() as tool:
            self.check(tool, 'racecheck')
            for name, options in {'other bytes': {'source': SOURCE + '#\n'}, 'another file': {'file': 'copy.py'}}.items():
                with self.subTest(name):
                    self.assertEqual(self.runs(tool, 'racecheck', **options)[0], ['racecheck'])
            (self.work / 'sub').mkdir()
            self.assertEqual(self.runs(tool, 'racecheck', file='sub/kernel.py')[0], ['racecheck'])
            (self.work / 'link.py').symlink_to('kernel.py')  # its dump writes other files
            for argv, options in ((('synccheck',), {}), (('racecheck', '--entry', 'small'), {}), (('racecheck',), {'file': 'link.py'})):
                with self.subTest(argv=argv):
                    self.assertEqual(self.runs(tool, *argv, **options)[0], [argv[0]])
            self.assertEqual(self.runs(tool, 'probe', '--entry', 'small')[0], ['dump', 'synccheck'])
            self.assertEqual(self.runs(tool, 'racecheck', '--entry', 'small')[0], [])
            for variable, runs in (('TIRX_TASK', 1), ('PYTHONPATH', 1), ('NUMSIM_CACHE_DIR', 1), ('MSA_X', 1), ('TIRX_COMMAND_LIMIT', 0), ('PWD', 0)):
                with self.subTest(variable), mock.patch.dict(os.environ, {variable: 'gemm'}):
                    self.assertEqual(len(self.runs(tool, 'racecheck')[0]), runs)
            with self.subTest('another task file'):
                (self.root / 'tasks').mkdir()
                for text in ('{}', '{ }'):
                    (self.root / 'tasks/gemm.json').write_text(text)
                    tool.TASKS = self.root / 'tasks'
                    self.assertEqual(self.runs(tool, 'racecheck')[0], ['racecheck'])
                    self.assertEqual(self.runs(tool, 'racecheck')[0], [])
            with self.subTest('a module that a command can write'):
                folder = self.work / 'python'
                (folder / '__pycache__').mkdir(parents=True)
                with mock.patch.object(tool.sys, 'path', [*tool.sys.path, str(folder)]):
                    self.assertEqual(self.runs(tool, 'racecheck')[0], [])
                    (folder / '__pycache__/numpy.pyc').write_text('1')
                    self.assertEqual(self.runs(tool, 'racecheck')[0], [])
                    (folder / 'numpy.py').write_text('1')
                    self.assertEqual(self.runs(tool, 'racecheck')[0], ['racecheck'])
                    for i in range(tool.IMPORT_FILES):
                        (folder / f'{i}.txt').write_text('')
                    for _ in range(2):
                        self.assertEqual(self.runs(tool, 'racecheck')[0], ['racecheck'])

    def test_the_checkers_own_files_are_a_part_of_the_name(self):
        with self.harness() as tool:
            (self.root / 'opt').mkdir()
            tool.__file__ = str(self.root / 'opt/harness_check.py')
            for text in ('1', '2'):
                (self.root / 'opt/checker_compat.py').write_text(text)
                self.assertEqual(self.runs(tool, 'racecheck')[0], ['racecheck'])
                self.assertEqual(self.runs(tool, 'racecheck')[0], [])

    def test_a_step_whose_imports_cannot_all_be_read_runs(self):
        def loop(folder):
            folder.symlink_to(folder.name)

        def huge(folder):
            folder.mkdir()
            with (folder / 'big.bin').open('w') as file:
                os.truncate(file.name, 1 << 27)  # sparse

        def linked(folder):
            (folder / 'real').mkdir(parents=True)
            (folder / 'package').symlink_to('real')

        def archive(folder):
            folder.write_text('a zip file')
        for number, make in enumerate((loop, huge, linked, archive)):
            folder = self.work / make.__name__
            make(folder)
            with self.subTest(make.__name__), self.harness() as tool, mock.patch.object(tool.sys, 'path', [*tool.sys.path, str(folder)]):
                for _ in range(2):
                    self.assertEqual(self.runs(tool, 'racecheck', source=SOURCE + f'# {number}\n'), (['racecheck'], None))

    def test_any_trouble_with_the_name_or_the_file_only_means_a_run(self):
        for name in ('digests', 'self_contained'):
            for error in (MemoryError, RuntimeError, AttributeError):
                with self.subTest(name, error=error), self.harness() as tool:
                    self.check(tool, 'racecheck', source=SOURCE)
                    with mock.patch.object(tool, name, side_effect=error):
                        self.assertEqual(self.runs(tool, 'racecheck')[0], ['racecheck'])

    def test_a_result_that_names_the_file_is_for_the_same_spelling(self):
        for found, runs in (((None, {}), []), (race('kernel.py'), ['racecheck'])):
            with self.harness(racecheck=found) as tool, contextlib.chdir(self.work):
                tool_step = tool.check_registry_task

                def step(path, mode, task):
                    result = tool_step(path, mode, task)
                    tool.WARNINGS[:] = []
                    return result
                tool.check_registry_task = step
                Path('kernel.py').write_text(SOURCE + f'# {runs}\n')
                for path, expected in (('kernel.py', ['racecheck']), ('kernel.py', []), (str(self.work / 'kernel.py'), runs)):
                    before = len(self.ran)
                    tool.main(['racecheck', path], workspace=self.work, stdout=io.StringIO())
                    self.assertEqual(self.ran[before:], expected, path)

    def test_a_step_that_other_bytes_came_into_is_not_kept(self):
        def another_dump(tool, path):
            (self.work / tool.dump_files()[0]).write_text('of another entry')

        def changed(tool, path):
            Path(path).write_text('B')

        def changed_back(tool, path):
            text = Path(path).read_text()
            Path(path).write_text('B')
            Path(path).write_text(text)

        def replaced(tool, path):
            other = Path(path).with_name('other')
            other.write_text(Path(path).read_text())
            os.replace(other, path)
        for disturb, mode in ((another_dump, 'dump'), (changed, 'racecheck'), (changed_back, 'racecheck'), (replaced, 'numsim')):
            with self.subTest(disturb.__name__), self.harness() as tool:
                step, source = tool.check_registry_task, SOURCE + f'# {disturb.__name__}\n'

                def disturbed(path, at, task):
                    result = step(path, at, task)
                    if at == mode:
                        disturb(tool, path)
                    return result
                tool.check_registry_task = disturbed
                self.check(tool, mode, source=source)
                tool.check_registry_task = step
                self.assertEqual(self.runs(tool, mode, source=source)[0], [mode])
                self.assertEqual(self.runs(tool, mode, source=source)[0], [])

    def test_two_commands_at_once_both_run_and_leave_one_whole_result(self):
        with self.harness() as tool:
            (self.work / 'kernel.py').write_text(SOURCE)
            tool.WARNINGS = []
            both, step = threading.Barrier(2), tool.check_registry_task

            def together(path, mode, task):
                both.wait(20)
                return step(path, mode, task)

            def command():
                steps = tool.Steps(self.work / 'kernel.py', None, self.work)
                self.assertIsNone(steps.find('racecheck'))
                steps.run('racecheck', lambda: together(self.work / 'kernel.py', 'racecheck', None))
            threads = [threading.Thread(target=command) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
            self.assertEqual((self.ran, len(list(self.store().iterdir()))), (['racecheck'] * 2, 1))
            self.assertEqual(self.runs(tool, 'racecheck')[0], [])

    def test_a_file_that_may_read_something_else_always_runs(self):
        with self.harness() as tool:
            for line in ('import helper', 'from . import helper', 'import os', 'import numpy as np', 'import random',
                         "X = open('t').read()", "X = eval('1')", 'X = math.__loader__', 'X = ('):
                with self.subTest(line):
                    self.assertFalse(tool.self_contained(SOURCE + line + '\n'))
            for name in start_kernel.variants():
                self.assertTrue(tool.self_contained(start_kernel.get_variant(name).source), name)
            self.assertTrue(tool.self_contained(SOURCE + 'def kernel(A):\n    pass\nkernel.__annotations__ = {"A": int}\n'))
            self.assertFalse(tool.self_contained(SOURCE + 'def kernel(A):\n    pass\nX = kernel.__globals__\n'))
            for _ in range(2):
                self.assertEqual(self.runs(tool, 'racecheck', source=SOURCE + 'import helper\n')[0], ['racecheck'])

    def test_off_nothing_is_kept_or_used(self):
        with self.harness() as tool:
            self.check(tool)
            self.assertEqual(self.runs(tool)[0], [])
            tool.START_STEPS = self.store()
            tool.CHECK_REUSE = self.root / 'off'
            self.assertEqual(self.runs(tool), (list(PROBE), None))
        with self.harness() as tool:  # nor by check() itself, which the CPU gate calls
            tool.WARNINGS = []
            self.assertEqual((tool.check(self.work / 'kernel.py', 'racecheck')['status'], self.ran[-1]), ('passed', 'racecheck'))
            self.assertIsNone(tool.STEPS)

    def test_a_damaged_or_foreign_file_is_not_used(self):
        with self.harness() as tool:
            self.check(tool, 'racecheck')
            file, = self.store().iterdir()
            whole = file.read_text()
            kept = json.loads(whole.split('\n', 1)[1])

            def signed(**changes):
                text = json.dumps({**kept, **changes})
                return f'{hashlib.sha256(text.encode()).hexdigest()}\n{text}'
            self.assertEqual(signed(), whole)
            result = kept['result']
            for name, text in {'cut': whole[:-9], 'one word': whole.replace('"ok": true', '"ok": null'), 'empty': '', 'no JSON': '{',
                               'deep': hashlib.sha256(b'[' * 200_000).hexdigest() + '\n' + '[' * 200_000,
                               'other bytes': signed(sha256='0' * 64), 'another step': signed(step='numsim'),
                               'another result': signed(result={**result, 'source_sha256': '0' * 64}),
                               'no verdict': signed(result={**result, 'failure_kind': 'checker_execution', 'status': 'failed'}),
                               'no result': signed(result=None), 'files': signed(files={'kernel.py': 'x'}),
                               'warnings': signed(warnings=[1]), 'mbarriers': signed(mbarriers=[1]), 'time': signed(at=None)}.items():
                with self.subTest(name):
                    file.write_text(text)
                    self.assertEqual(self.runs(tool, 'racecheck')[0], ['racecheck'])
                    self.assertEqual(self.runs(tool, 'racecheck')[0], [])
            for name, text in {'a report that is none': signed(result={**result, 'report': 'x'}),
                               'findings that are none': signed(result={**result, 'report': {'verdict': 'clean', 'findings': 3}}),
                               'odd mbarriers': signed(mbarriers=[[8, 3]]),
                               'a report that main cannot word': signed(result={**result, 'report': {'steps': {'a': 1}}})}.items():
                for command in ('racecheck', 'probe'):
                    with self.subTest(name, command=command):
                        file.write_text(text)
                        ran, note = self.runs(tool, command)
                        self.assertIn('racecheck', ran)
                        self.assertNotIn('racecheck', str(note))
                        self.assertEqual(self.runs(tool, 'racecheck')[0], [])
            for name, plant in {'a folder': Path.mkdir, 'a pipe': os.mkfifo}.items():
                with self.subTest(name):
                    file.unlink()
                    plant(file)
                    self.assertEqual(self.runs(tool, 'racecheck')[0], ['racecheck'])
                    file.rmdir() if file.is_dir() else None
                    self.runs(tool, 'racecheck')
            self.assertEqual((self.work / 'kernel.py').read_text(), SOURCE)

    def test_a_bounded_store_and_a_full_disk_only_mean_a_run(self):
        with self.harness() as tool:
            tool.STEPS_KEPT = 5
            for i in range(8):
                self.check(tool, 'racecheck', source=SOURCE + f'# {i}\n')
            self.assertEqual(len(list(self.store().iterdir())), 5)
            tool.STORE_BYTES = 2 * max(file.stat().st_size for file in self.store().iterdir())
            self.check(tool, 'racecheck', source=SOURCE + '# 9\n')
            self.assertEqual(len(list(self.store().iterdir())), 2)
            for i in range(3):  # what commands killed as they wrote left
                left = self.store() / f'.{i}.json.99'
                left.write_text('x')
                os.utime(left, (i, i))
            tool.STEPS_KEPT, tool.STORE_BYTES = 3, 1024**2
            self.check(tool, 'racecheck', source=SOURCE + '# 10\n')
            self.assertEqual([p.name[0] == '.' for p in self.store().iterdir()], [False] * 3)
            full = mock.patch.object(tool.os, 'replace', side_effect=OSError(28, 'No space left on device'))
            with full:
                steps = tool.Steps(self.work / 'kernel.py', None, self.work)
                tool.WARNINGS = []
                for _ in range(2):
                    self.assertIsNone(steps.find('synccheck'))
                    steps.run('synccheck', lambda: tool.check_registry_task(self.work / 'kernel.py', 'synccheck', None))
            self.assertEqual([p for p in self.store().iterdir() if p.name.startswith('.')], [])
            tool.STEP_BYTES = 1100
            for _ in range(2):
                self.assertEqual(self.runs(tool, 'numsim', source=SOURCE + '# large\n')[0], ['numsim'])

    def test_a_kept_dump_whose_files_cannot_be_written_runs(self):
        with self.harness() as tool:
            self.check(tool, 'dump')
            write = tool.write_dump

            def full(texts, workspace):
                tool.write_dump = write
                raise OSError(28, 'No space left on device')
            tool.write_dump = full
            self.assertEqual(self.runs(tool, 'dump'), (['dump'], None))

    def test_the_note_displaces_nothing_unless_the_result_would_not_fit(self):
        with self.harness(racecheck=race('x')) as tool:
            step, shorter = tool.check_registry_task, 0
            for i, size in enumerate(range(1000, 4000, 60)):
                def sized(path, mode, task, size=size):
                    result = step(path, mode, task)
                    finding = race('x', size=size)[1]['findings'][0]
                    result['report']['findings'] = [dict(finding) for _ in range(6)]
                    return result
                tool.check_registry_task = sized
                source = SOURCE + f'# {i}\n'
                _, first, _ = self.check(tool, 'racecheck', source=source)
                _, second, _ = self.check(tool, 'racecheck', source=source)
                note = second.pop('repeated')
                length = lambda one: len(json.dumps(one, separators=(',', ':')))  # noqa: E731
                if second != first:
                    shorter += 1
                    self.assertGreater(length({**first, 'repeated': note}), tool.PRINTED_BUDGET)
                self.assertLessEqual(length({**second, 'repeated': note}), max(tool.PRINTED_BUDGET, length(first)))
            self.assertLess(shorter, 10)


class RandomTests(Reuse):
    """The same commands in two workspaces, with and without the store: only the note and the times may differ."""

    KINDS = ('good', 'race', 'large race', 'wrong', 'no verdict', 'unproven', 'broken', 'late', 'import helper')

    def fake(self, tool, work):
        def step(path, mode, task):
            self.ran.append(mode)
            source = Path(path).read_text()
            kind, entry = re.search('# kind: (.*)', source)[1], task['entry']
            sha256 = hashlib.sha256(source.encode()).hexdigest()
            identity = {'source_sha256': sha256, 'tool': mode}
            if kind == 'broken':
                return {**identity, 'status': 'failed', 'stage': 'trace_error', 'failure_kind': 'trace_error', 'error': f'{path}: {entry}'}
            tool.WARNINGS[:] = [f'kernel.py:2: {sha256} {entry}'] if 'race' in kind else []
            tool.MBARRIERS.clear()
            tool.MBARRIERS.update({8: [f'line 2: `{kind}`']})
            report = {'verdict': 'clean', 'findings': []} if mode in ('racecheck', 'synccheck') else {'ok': True}
            if mode == 'dump':
                tool.write_dump({name: f'{name} {sha256} {entry}' for name in tool.dump_files()}, work)
            if mode == 'racecheck' and 'race' in kind:
                report = race(path, line=2, size=3000 if 'large' in kind else 30)[1]
                report['findings'] *= 60 if 'large' in kind else 2
                report['findings'] = [json.loads(json.dumps(f)) for f in report['findings']]
            if mode == 'racecheck' and kind == 'unproven':
                report = {'verdict': 'error', 'findings': [{'status': 'review', 'kind': 'uninitialized_read', 'message': 'u'}]}
            if mode == 'synccheck' and kind == 'no verdict':
                report = {'verdict': 'incomplete', 'findings': [{'status': 'incomplete', 'kind': 'poll_limit', 'message': 'p'}]}
            if mode == 'synccheck' and kind == 'late':
                tool.in_time(dict, 0)
            if mode == 'numsim' and kind == 'wrong':
                report = {'ok': False, 'mismatches': [{'failed': 3, 'checked': 9, 'output': 'C'}]}
            result = {**identity, 'report': report}
            return {**tool.diagnostic(result), **result}
        return step

    def play(self, commands, on):
        """What each command returned, printed and left in the workspace, without the notes and times."""
        work, seen = self.root / ('with' if on else 'none'), []
        work.mkdir(exist_ok=True)
        for file in sorted(work.rglob('*')):
            if file.is_file() and '.cache' not in file.parts:
                file.unlink()

        def plain(text):
            text = re.sub(r'"repeated":"[^"]*",', '', text.replace(str(work), 'W'))
            text = re.sub(r'(finished): ([^;]*); not run again: [^;]*;', r'\1: \2;', text)
            text = re.sub(r'^(\w+): ([^;]*), from the same check of the same bytes at [-\d: ]+;', r'\1 finished: \2;', text, flags=re.M)
            return TIME.sub('T', text)
        with self.harness(on=on) as tool, contextlib.chdir(work), tempfile.TemporaryFile('w+') as stream:
            if not on:
                tool.CHECK_REUSE = self.root / 'off'
            tool.check_registry_task, tool.progress_stream = self.fake(tool, work), stream.fileno
            for source, argv in commands:
                Path(argv[-1]).write_text(source)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = tool.main(list(argv), workspace=work)
                stream.seek(0)
                closing = plain(stream.read().splitlines()[-1])
                stream.seek(0)
                stream.truncate()
                files = {str(file.relative_to(work)): plain(file.read_text()) for file in sorted(work.rglob('*'))
                         if file.is_file() and '.cache' not in file.parts}
                seen.append((code, plain(out.getvalue()), closing, files))
        return seen

    def test_random_commands_give_the_same_results(self):
        saved = total = 0
        for seed in range(40):
            rng = random.Random(seed)
            sources = [SOURCE + f'# kind: {rng.choice(self.KINDS)}\n# {i}\n' for i in range(3)]
            sources = [s + ('import helper\n' if 'helper' in s else '') for s in sources]
            commands = []
            for _ in range(14):
                mode, entry = rng.choice(('probe', *PROBE)), rng.random() < .2
                commands.append((rng.choice(sources), (mode, *(['--entry', 'small'] if entry and mode != 'numsim' else []),
                                                       rng.choice(('kernel.py', 'kernel.py', './kernel.py', 'other.py')))))
            begun = len(self.ran)
            without = self.play(commands, on=False)
            middle = len(self.ran)
            with_store = self.play(commands, on=True)
            total, saved = total + middle - begun, saved + (middle - begun) - (len(self.ran) - middle)
            for number, (a, b) in enumerate(zip(without, with_store, strict=True)):
                self.assertEqual(a, b, (seed, number, commands[number][1]))
        self.assertGreater(saved, total // 5)


class SwitchTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_a_sandbox_that_asks_for_it_gets_the_file(self):
        for given, passed in (({}, False), ({'check_reuse': False}, False), ({'check_reuse': True}, True)):
            with self.subTest(given), tempfile.TemporaryDirectory() as directory:
                runtime = {'validated': True, 'runtime_id': 'test', 'python': 'python', 'state_directory': directory,
                           'backend': 'enroot', 'task_files': {'gemm': {'/opt/a': {}}},
                           'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/rootfs'}}}
                env = make_environment('img', task='gemm', runtime=runtime, **given)
                with mock.patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), mock.patch(
                        'asyncio.create_subprocess_exec', new=mock.AsyncMock(side_effect=RuntimeError('stop'))) as spawn:
                    with self.assertRaises(RuntimeError):
                        await env.__aenter__()
                self.assertEqual('--check-reuse' in spawn.call_args.args, passed)

    def test_evaluates_checks_never_ask_for_it(self):
        for text in (Path(checked_evaluator.__file__).read_text(), (BASE / 'cpu_gate.py').read_text()):
            for word in ('check_reuse', 'start_steps', 'tirx-checks'):
                self.assertNotIn(word, text)

    def test_the_worker_and_the_tool_name_the_same_file(self):
        text = (BASE / 'harness_check.py').read_text()
        self.assertIn(f"CHECK_REUSE = Path('{enroot_worker.CHECK_REUSE}')", text)


if __name__ == '__main__':
    unittest.main()
