"""harness_check.py's causes of a load failure, the late shared-memory allocation, and the progress of a running check."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from . import finding_feedback as ff
from .test_harness_messages import BASE, HarnessTool, load


class Tensor:
    """A stand-in for a TIRx value: it has items, but no length and no iterator."""
    def __getitem__(self, index):
        return index


HEAD = '''class txl:
    def reinterpret(value, *args, **kwargs):
        return value


r = Tensor()
'''


class LoadCauseTests(HarnessTool):
    def explain(self, body, raised=None, head=HEAD, stop=False):
        """explain() of the failure of head + body run as kernel.py; stop: under bounded_load's memory limit."""
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            kernel, source = Path(directory) / 'kernel.py', head + body
            kernel.write_text(source)

            def run(path=None, entry=None, parameters=None):
                exec(compile(source, str(kernel), 'exec'), {'fail': raised, 'Tensor': Tensor})
            tool.load_kernel = run
            try:
                tool.bounded_load(kernel, entry='k', parameters=(), memory=2**24, seconds=5) if stop else run()
            except BaseException as error:
                return source, tool.explain(source, 'k', (), 'trace_error', error, path=kernel)
        raise AssertionError('no exception')

    @staticmethod
    def line(source, text):
        return next(i for i, line in enumerate(source.splitlines(), 1) if text in line)

    def test_the_annotations_future_is_named_when_a_string_annotation_is_read_as_a_dtype(self):
        body = '''from __future__ import annotations


def fail_on(function):
    fail(function.__annotations__['A'])


@fail_on
def k(A: txl.Tensor((64, 64), "uint32")):
    pass
'''

        def fail(annotation):
            raise ValueError(f'unknown dtype `{annotation}`')
        source, text = self.explain(body, fail, head='')
        self.assertIn('line 1: `from __future__ import annotations`: remove this import.', text)
        self.assertIn(f"`txl.Tensor((64, 64), 'uint32')` (line {self.line(source, 'def k')})", text)
        # Another unknown dtype in such a file, and the same error without the import, keep their own text.
        for other in (body.replace("function.__annotations__['A']", "'float33'"),
                      body.replace('from __future__ import annotations\n', 'class txl:\n    Tensor = lambda *a: "x"\n')):
            self.assertNotIn('remove this import', self.explain(other, fail, head='')[1])

    def test_an_endless_iteration_names_the_value_and_the_line(self):
        for statement in ('print(*r)', 'for x in r:\n    x = 1', 'a = [x for x in r]', 'a = list(r)', 'a, b = r'):
            with self.subTest(statement):
                source, text = self.explain(statement + '\n', stop=True)
                at = self.line(source, statement.splitlines()[0])
                self.assertTrue(text.startswith(f'line {at}: `{statement.splitlines()[0]}`: `r` is a TIRx value'), text)
                self.assertIn('r[0], r[1], ...', text)
        for statement in ('while True:\n    x = [0] * 9', 'q = [1]\nfor x in q:\n    q.append(x)'):
            text = self.explain(statement + '\n', stop=True)[1]
            self.assertIn('did not finish', text)
            self.assertNotIn('TIRx value', text)

    def test_a_positional_reinterpret_type_is_named(self):
        def fail(value):
            raise ValueError("mov: operand 'a' must have dtype float32 (from .f32), got Call")
        source, text = self.explain('fail(txl.reinterpret(r[0], "float32"))\n', fail)
        self.assertTrue(text.startswith(f'line {self.line(source, "fail(")}: '), text)
        self.assertIn("txl.reinterpret(value, ty='float32')", text)
        source, text = self.explain('x = txl.reinterpret(r[0], "float32")\n\nfail(x)\n', fail)
        self.assertIn(f'line {self.line(source, "fail(")}: `fail(x)`: mov: operand', text)
        self.assertIn(f'line {self.line(source, "x = ")}: `x = txl.reinterpret', text)
        self.assertNotIn('keyword', self.explain('fail(txl.reinterpret(r[0], ty="float32"))\n', fail)[1])

    def test_run_kernel_gives_the_same_cause(self):
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool, \
                mock.patch.dict(sys.modules, {'harness_check': tool}):
            kernel, source = Path(directory) / 'kernel.py', HEAD + 'a, b = r\n'
            kernel.write_text(source)
            run_kernel = load(BASE / 'run_kernel.py', 'run_kernel_under_test')
            try:
                exec(compile(source, str(kernel), 'exec'), {'Tensor': Tensor})
            except ValueError as error:
                self.assertIn('`r` is a TIRx value', run_kernel.explained(error, kernel))
            other = ValueError('not from the kernel')
            self.assertIs(run_kernel.explained(other, kernel), other)


LATE = '''def k(A):
    smem = txl.smem_pool()
    pool = smem.pool
    a = smem.alloc((4,), "uint32")
    smem.commit()
    b = pool.alloc([3], "uint64", align=8)
'''
OVERRUN = {'status': 'error', 'kind': 'oob', 'proven': True,
           'message': 'warp 19 failed: out-of-bounds access: pointer byte range [16, 24) exceeds 16 bytes on lane 0',
           'details': {'operation': {'kernel_index': 0, 'source': {
               'source_op_id': 894, 'source_text': 'T.ptx.mbarrier(v[0], T.uint32(1), "init", "", "shared", "b64", "")',
               'source_span': {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': 6}}}}}


class LateAllocationTests(HarnessTool):
    def test_the_line_after_commit_is_named_in_both_places(self):
        with self.tool() as tool:
            for source, line in ((LATE, 6), (LATE.replace('pool.alloc([3], "uint64", align=8)', 'txl.MBarrier(pool, 1)'), 6),
                                 (LATE.replace('    smem.commit()\n', '') + '    smem.commit()\n', None),
                                 (LATE.replace('commit()', 'commit(4096)'), None),
                                 (LATE.replace('    smem.commit()\n', ''), None), ('def (', None)):
                text = tool.after_commit(source)
                self.assertEqual(text, ff.after_commit(source))
                self.assertEqual(text and text.split(' ')[0], line and f'kernel.py:{line}', source)
            shown = tool.with_where({'report': {'findings': [dict(OVERRUN)]}}, LATE)['report']['findings'][0]
            self.assertIn('after `smem.commit()` (line 5)', shown['cause'])
            self.assertIn('after `smem.commit()` (line 5)', ff.finding_next_step('racecheck', OVERRUN, LATE))
            outside = {'message': OVERRUN['message'].replace('[16, 24)', '[8, 24)')}
            large = {'message': OVERRUN['message'].replace('16', '4194304')}
            for change in (outside, large, {'details': {}}, {'kind': 'race'}):
                finding = {**OVERRUN, **change}
                self.assertNotIn('cause', tool.with_where({'report': {'findings': [finding]}}, LATE)['report']['findings'][0])
                self.assertNotIn('commit', ff.finding_next_step('racecheck', finding, LATE))


DRIVER = '''
import json, sys, time, types
from pathlib import Path
sys.path.insert(0, {base!r})
sys.modules['checker_compat'] = types.SimpleNamespace(CheckerUnsupportedError=ValueError, normalize_for_checks=None,
                                                      checked_loop_form=None, representative_check=None)
import harness_check as h
h.load_kernel = lambda path, entry, parameters: None
def step(path, mode, spec):
    h.bounded_load(path, entry='k', parameters=())
    time.sleep(60 if mode == {hang!r} else 0)
    sha = h.hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return dict(status='passed', failure_kind=None, stage=mode, source_sha256=sha, tool=mode, report=dict(ok=True))
h.check_registry_task, h.registry_task = step, lambda: {{}}
raise SystemExit(h.main(sys.argv[1:], Path({work!r})))
'''


class ProgressTests(unittest.TestCase):
    def run_tool(self, mode, hang=None, redirect=''):
        """(stdout, stderr, the report file) of a shell command running the tool, killed once it is in step hang."""
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / 'kernel.py').write_text('x = 1\n')
            (work / 'driver.py').write_text(DRIVER.format(base=str(BASE), hang=hang, work=directory))
            report = work / f'{mode}-report.json'
            with (work / 'out').open('wb') as out, (work / 'err').open('wb') as err:
                process = subprocess.Popen(
                    ['bash', '-c', f'{sys.executable} {work}/driver.py {mode} {work}/kernel.py {redirect}; exit $?'],
                    stdout=out, stderr=err, start_new_session=True)
                deadline = time.time() + 60
                while hang and time.time() < deadline and not (
                        report.exists() and json.loads(report.read_text()).get('running') == hang
                        and 'loaded' in (work / 'err').read_text()):
                    time.sleep(.05)
                if hang:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(60)
            return (work / 'out').read_text(), (work / 'err').read_text(), json.loads(report.read_text())

    def test_a_killed_probe_leaves_its_finished_steps(self):
        for redirect in ('', '2>&1 | tail -n 5', '2>&1 | cat > /dev/null', '2>/dev/null'):
            with self.subTest(redirect):
                out, err, report = self.run_tool('probe', 'racecheck', redirect)
                self.assertEqual(out, '')
                self.assertIn('probe: synccheck passed; running racecheck (3 of 4)\n', err)
                self.assertNotIn('{', err)
                self.assertEqual((report['status'], report['running'], list(report['report']['steps'])),
                                 ('unfinished', 'racecheck', ['dump', 'synccheck']))
                self.assertEqual(report['report']['steps']['dump']['status'], 'passed')

    def test_a_killed_check_says_where_it_was(self):
        out, err, report = self.run_tool('racecheck', 'racecheck')
        self.assertEqual((out, report['status'], report['running']), ('', 'unfinished', 'racecheck'))
        self.assertIn('racecheck: the kernel is loaded; running racecheck\n', err)

    def test_a_finished_command_prints_one_json_object_and_saves_the_final_report(self):
        for redirect in ('', '2>&1', '2>&1 | cat'):
            out, err, report = self.run_tool('probe', redirect=redirect)
            printed = json.loads(out)
            self.assertEqual(printed['status'], 'passed')
            self.assertEqual((report['status'], list(report['report']['steps'])),
                             ('passed', ['dump', 'synccheck', 'racecheck', 'numsim']))
            self.assertNotIn('running', report)
            self.assertEqual(len(re.findall('^probe: ', err, re.M)), 5)


class ProgressStreamTests(HarnessTool):
    def test_the_shell_may_be_process_1(self):
        """In the sandbox it is; its stderr is taken when the tool's own is stdout (2>&1)."""
        with self.tool() as tool:
            same, other = os.stat('/'), os.stat(__file__)
            with (mock.patch.object(tool.os, 'fstat', lambda fd: same if fd in (1, 2) else other),
                  mock.patch.object(tool.os, 'getppid', lambda: 1),
                  mock.patch.object(tool.os, 'open', return_value=77) as opened):
                self.assertEqual(tool.progress_stream(), 77)
        self.assertEqual(opened.call_args[0][0], '/proc/1/fd/2')


if __name__ == '__main__':
    unittest.main()
