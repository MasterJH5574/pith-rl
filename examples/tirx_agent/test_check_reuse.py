"""harness_check.py with "check_reuse": a finished check of the same bytes answers the same command again."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from . import checked_evaluator, enroot_worker, start_kernel
from .environment import make_environment
from .test_harness_messages import HarnessTool

VARIANT = start_kernel.get_variant('grouped_fp8_gemm__start_slow_68d5007b')
SOURCE = 'import math\nimport tirx_kernels.tirx_lite as txl\nROWS = math.prod((4, 4))\n'


class CheckReuseTests(HarnessTool):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work, self.ran = Path(directory.name).resolve(), []

    @contextlib.contextmanager
    def harness(self, on=True, **steps):
        """harness_check whose steps do not run: steps gives a step's failure kind and report."""
        with self.tool(VARIANT.task) as tool:
            def step(path, mode, task):
                self.ran.append(mode)
                sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                if mode == 'dump':
                    for name in tool.dump_files():
                        (self.work / name).write_text(f'{name} of {sha256}, run {len(self.ran)}')
                kind, report = steps.get(mode, (None, {}))
                return {'status': 'failed' if kind else 'passed', 'stage': mode, 'tool': mode, 'source_sha256': sha256,
                        'failure_kind': kind, 'report': {'ok': kind is None, 'findings': [], **report}}
            tool.check_registry_task, tool.registry_task = step, lambda: {'entry': 'e', 'parameters': []}
            tool.CHECK_REUSE = self.work / 'check_reuse'
            if on:
                tool.CHECK_REUSE.write_text('on\n')
            yield tool

    def check(self, tool, *argv, source=SOURCE, file='kernel.py'):
        """(exit code, printed result, report file's result) of one command."""
        argv, out = argv or ('probe',), io.StringIO()
        (self.work / file).write_text(source)
        code = tool.main([*argv, str(self.work / file)], workspace=self.work, stdout=out)
        self.assertEqual(len(out.getvalue().splitlines()), 1)
        return code, json.loads(out.getvalue()), json.loads((self.work / f'{argv[0]}-report.json').read_text())

    def test_the_second_command_gives_back_the_first_ones_result_and_says_so(self):
        wrong = ('numerical_mismatch', {'failed_elements': 3})
        race = ('checker_findings', {'verdict': 'error', 'findings': [{'status': 'error', 'kind': 'data_race', 'message': 'm'}]})
        for name, steps, expected in (('passed', {}, 0), ('wrong numbers', {'numsim': wrong}, 1), ('a race', {'racecheck': race}, 1)):
            with self.subTest(name), self.harness(**steps) as tool:
                source = SOURCE + f'# {name}\n'
                code, printed, report = self.check(tool, source=source)
                files, ran = {n: (self.work / n).read_text() for n in tool.dump_files()}, len(self.ran)
                self.check(tool, 'dump', source=source + '# other\n')  # replaces kernel.cuda and kernel.ptx
                between = len(self.ran)
                again, second, saved = self.check(tool, source=source)
                self.assertEqual((code, again, between - ran, len(self.ran) - between), (expected, expected, 1, 0))
                note = tool.REPEATED.format(at=report['checked']['at'])
                for new, old in ((second, printed), (saved, report)):
                    self.assertEqual(list(new)[:3], ['status', 'reason', 'repeated'])
                    self.assertEqual(new.pop('repeated'), note)
                    self.assertEqual(new, old)
                self.assertEqual({n: (self.work / n).read_text() for n in files}, files)
                self.assertIn('repeated', json.loads(Path(second['archived_report']).read_text()))
                self.assertIn('outdated', json.loads((self.work / 'dump-report.json').read_text()))

    def test_the_last_line_of_a_repeat_ends_with_the_same_reason(self):
        for steps, reason in (({}, False), ({'numsim': ('numerical_mismatch', {'failed_elements': 3})}, True)):
            with self.subTest(reason=reason), self.harness(**steps) as tool, tempfile.TemporaryFile('w+') as stream:
                tool.progress_stream = stream.fileno
                (self.work / 'kernel.py').write_text(SOURCE + f'# {reason}\n')
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    for _ in range(2):
                        tool.main(['probe', str(self.work / 'kernel.py')], workspace=self.work)
                stream.seek(0)
                lines = [line for line in stream.read().splitlines() if '; result in ' in line]
                first, second = (json.loads(line) for line in printed.getvalue().splitlines())
                self.assertEqual((len(lines), first['reason'], bool(first['reason'])), (2, second['reason'], reason))
                self.assertIn('from the same check of the same bytes at ', lines[1])
                self.assertEqual(lines[0].split('; result in ')[1], lines[1].split('; result in ')[1])
                self.assertTrue(lines[1].endswith(f". Reason: {second['reason']}" if reason else '/probe-report.json'), lines[1])

    def test_a_check_without_a_verdict_or_stopped_early_runs_again(self):
        for mode, kind in (('racecheck', 'checker_execution'), ('synccheck', 'checker_unsupported'), ('dump', 'compile_error'),
                           ('dump', 'trace_error'), ('numsim', 'some_new_kind')):
            with self.subTest(mode=mode, kind=kind), self.harness(**{mode: (kind, {})}) as tool:
                for command in (mode, 'probe'):
                    self.check(tool, command)
                    ran = len(self.ran)
                    _, printed, _ = self.check(tool, command)
                    self.assertGreater(len(self.ran), ran)
                    self.assertNotIn('repeated', printed)

    def test_a_probe_with_a_check_that_stopped_runs_again(self):
        with self.harness(racecheck=('checker_execution', {})) as tool:
            tool.stopped_unproven = lambda result: result['stage'] == 'racecheck'
            self.check(tool)
            self.assertEqual(self.ran, ['dump', 'racecheck', 'synccheck', 'numsim'])
            self.check(tool)
            self.assertEqual(len(self.ran), 8)

    def test_a_killed_check_leaves_nothing_to_give_back(self):
        with self.harness() as tool:
            whole = tool.check_registry_task

            def killed(path, mode, task):
                raise KeyboardInterrupt
            tool.check_registry_task = killed
            with self.assertRaises(KeyboardInterrupt):
                self.check(tool, 'racecheck')
            tool.check_registry_task = whole
            _, printed, _ = self.check(tool, 'racecheck')
            self.assertEqual((self.ran, 'repeated' in printed), (['racecheck'], False))

    def test_a_result_whose_reader_has_gone_is_kept(self):
        class Gone(io.StringIO):
            def write(self, text):
                raise BrokenPipeError(32, 'Broken pipe')
        with self.harness() as tool:
            (self.work / 'kernel.py').write_text(SOURCE)
            with self.assertRaises(BrokenPipeError):
                tool.main(['probe', str(self.work / 'kernel.py')], workspace=self.work, stdout=Gone())
            ran = len(self.ran)
            code, printed, _ = self.check(tool)
            self.assertEqual((code, len(self.ran), 'repeated' in printed), (0, ran, True))

    def test_anything_else_runs(self):
        with self.harness() as tool:
            self.check(tool, 'racecheck')
            for name, options in {'other bytes': {'source': SOURCE + '#\n'}, 'another file': {'file': 'copy.py'}}.items():
                with self.subTest(name):
                    ran = len(self.ran)
                    self.check(tool, 'racecheck', **options)
                    self.assertEqual(len(self.ran), ran + 1)
            for argv in (('synccheck',), ('racecheck', '--entry', 'small'), ('probe',)):
                with self.subTest(argv=argv):
                    ran = len(self.ran)
                    self.check(tool, *argv)
                    self.assertGreater(len(self.ran), ran)
            for variable, runs in (('TIRX_TASK', 1), ('PYTHONPATH', 1), ('NUMSIM_CACHE_DIR', 1), ('MSA_X', 1), ('TIRX_COMMAND_LIMIT', 0), ('PWD', 0)):
                with self.subTest(variable), mock.patch.dict(os.environ, {variable: 'gemm'}):
                    ran = len(self.ran)
                    self.check(tool, 'racecheck')
                    self.assertEqual(len(self.ran), ran + runs)
            with self.subTest('another checker'):
                (self.work / 'tasks').mkdir()
                (self.work / 'tasks/gemm.json').write_text('{}')
                tool.TASKS, ran = self.work / 'tasks', len(self.ran)
                self.check(tool, 'racecheck')
                self.assertEqual(len(self.ran), ran + 1)

    def test_a_probe_that_other_bytes_came_into_is_not_kept(self):
        for name in ('another dump beside it', 'the file changed and changed back'):
            with self.subTest(name), self.harness() as tool:
                step, source, ran = tool.check_registry_task, SOURCE + f'# {name}\n', len(self.ran)

                def disturbed(path, mode, task):
                    if mode != 'synccheck':
                        return step(path, mode, task)
                    if name == 'another dump beside it':
                        (self.work / tool.dump_files()[0]).write_text('of another entry')
                        return step(path, mode, task)
                    Path(path).write_text(source + '# B')
                    try:
                        return step(path, mode, task)
                    finally:
                        Path(path).write_text(source)
                tool.check_registry_task = disturbed
                self.check(tool, source=source)
                tool.check_registry_task = step
                _, printed, _ = self.check(tool, source=source)
                self.assertNotIn('repeated', printed)
                self.assertEqual(len(self.ran), ran + 8)  # both probes ran their four steps
                self.assertIn('repeated', self.check(tool, source=source)[1])

    def test_a_file_that_may_read_something_else_always_runs(self):
        with self.harness() as tool:
            for line in ('import helper', 'from . import helper', 'import os', 'import numpy as np', 'import random',
                         "X = open('t').read()", "X = eval('1')", 'X = math.__loader__', 'X = ('):
                with self.subTest(line):
                    self.assertFalse(tool.self_contained(SOURCE + line + '\n'))
            self.assertTrue(tool.self_contained(VARIANT.source))
            for _ in range(2):
                self.check(tool, 'racecheck', source=SOURCE + 'import helper\n')
            self.assertEqual(self.ran, ['racecheck'] * 2)

    def test_off_nothing_is_kept(self):
        with self.harness(on=False) as tool:
            for _ in range(2):
                self.check(tool)
            self.assertEqual(len(self.ran), 8)
            self.assertFalse((self.work / '.cache').exists())

    def test_a_damaged_or_foreign_record_is_not_used(self):
        with self.harness() as tool:
            self.check(tool, 'racecheck')
            record, = (self.work / '.cache/tirx-checks').glob('*.json')
            kept = json.loads(record.read_text())
            for text in ('{', json.dumps({**kept, 'sha256': '0' * 64}), json.dumps({**kept, 'mode': 'numsim'}),
                         json.dumps({**kept, 'files': {'kernel.py': 'x'}}), json.dumps({**kept, 'printed': '{"status": "%s"}' % ('x' * 12_000)})):
                with self.subTest(text[:20]):
                    record.write_text(text)
                    ran = len(self.ran)
                    self.check(tool, 'racecheck')
                    self.assertEqual(len(self.ran), ran + 1)
            self.assertEqual((self.work / 'kernel.py').read_text(), SOURCE)

    def test_a_bounded_number_is_kept_and_a_full_disk_only_means_a_run(self):
        with self.harness() as tool:
            for i in range(tool.REPEATS_KEPT + 3):
                self.check(tool, 'racecheck', source=SOURCE + f'# {i}\n')
            self.assertEqual(len(list((self.work / '.cache/tirx-checks').iterdir())), tool.REPEATS_KEPT)
            ran = len(self.ran)
            with mock.patch.object(tool.os, 'replace', side_effect=OSError(28, 'No space left on device')):
                for _ in range(2):
                    self.assertEqual(self.check(tool, 'synccheck')[0], 0)
            self.assertEqual(len(self.ran), ran + 2)
            self.assertEqual([p for p in (self.work / '.cache/tirx-checks').iterdir() if p.name.startswith('.')], [])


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
        self.assertNotIn('check_reuse', Path(checked_evaluator.__file__).read_text())

    def test_the_worker_and_the_tool_name_the_same_file(self):
        text = (Path(__file__).resolve().parents[2] / 'setup/tirx-b200/harness_check.py').read_text()
        self.assertIn(f"CHECK_REUSE = Path('{enroot_worker.CHECK_REUSE}')", text)


if __name__ == '__main__':
    unittest.main()
