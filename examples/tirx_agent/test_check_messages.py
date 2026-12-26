"""harness_check.py's causes of a load failure, the late shared-memory allocation, and the progress of a running check."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

from . import finding_feedback as ff
from .checked_evaluator import GATE_PLACE_LINE
from .test_harness_messages import BASE, HarnessTool, load


class Tensor:
    """A stand-in for a TIRx value: it has items, but no length and no iterator."""
    ty = types.SimpleNamespace(shape=[4])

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
        # The value is on a later line of the call that runs (gemm_swiglu episode 4 read only of its memory).
        source, text = self.explain('print(\n    1,\n    *r)\n', stop=True)
        self.assertTrue(text.startswith(f'line {self.line(source, "*r)")}: `*r)`: `r` is a TIRx value'), text)
        for statement in ('while True:\n    x = [0] * 9', 'q = [1]\nfor x in q:\n    q.append(x)'):
            text = self.explain(statement + '\n', stop=True)[1]
            self.assertIn('did not finish', text)
            self.assertNotIn('TIRx value', text)

    def test_the_part_of_the_line_that_python_marks_is_quoted(self):
        def library(*values):
            raise TypeError('no such operand')
        for body, code, part in (
                # The mxfp8_gemm episode 2 changed d[...] four times; vals[c] was the error.
                ('fail(d[c * 128], vals[c])\n', 'fail(d[c * 128], vals[c])', 'vals[c]'),
                ('x = "é", vals[c]\n', 'x = "é", vals[c]', 'vals[c]'),
                ('fail(d,\n     vals[\n         c])\n', 'vals[', 'vals[ c]')):
            source, text = self.explain('vals, d, c = [1, 2], r, 1.5\n' + body, library)
            self.assertEqual(text, f'line {self.line(source, code)}: `{code}`: in `{part}`: '
                                   'list indices must be integers or slices, not float')
        # The mark is the whole statement, or the error comes from a library: as before.
        self.assertRegex(self.explain('[1][1.5]\n')[1], r'^line \d+: `\[1\]\[1\.5\]`: list indices')
        self.assertRegex(self.explain('x = fail(r)\n', library)[1], r'^line \d+: `x = fail\(r\)`: no such operand$')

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
                late = ff.check_record.late_allocation(ff.Kernel(source))
                self.assertEqual(late and late['allocation']['line'], line, source)
            shown = tool.with_where({'report': {'findings': [dict(OVERRUN)]}}, LATE)['report']['findings'][0]
            self.assertIn('after `smem.commit()` (line 5)', shown['cause'])
            self.assertIn('after `smem.commit()` (line 5)', ff.finding_next_step('racecheck', ff.records({'report': {'findings': [OVERRUN]}}, [OVERRUN], LATE)))
            outside = {'message': OVERRUN['message'].replace('[16, 24)', '[8, 24)')}
            large = {'message': OVERRUN['message'].replace('16', '4194304')}
            for change in (outside, large, {'details': {}}, {'kind': 'race'}):
                finding = {**OVERRUN, **change}
                self.assertNotIn('cause', tool.with_where({'report': {'findings': [finding]}}, LATE)['report']['findings'][0])
                self.assertNotIn('commit', ff.finding_next_step('racecheck', ff.records({}, [finding], LATE)))


DRIVER = '''
import json, sys, time, types
from pathlib import Path
sys.path.insert(0, {base!r})
sys.modules['checker_compat'] = types.SimpleNamespace(CheckerUnsupportedError=ValueError, normalize_for_checks=None,
                                                      checked_loop_form=None, data_independent=None, representative_check=None)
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
                out, err, report = self.run_tool('probe', 'synccheck', redirect)
                self.assertEqual(out, '')
                self.assertIn('probe: racecheck passed; running synccheck (3 of 4)\n', err)
                self.assertNotIn('{', err)
                self.assertEqual((report['status'], report['running'], list(report['report']['steps'])),
                                 ('unfinished', 'synccheck', ['dump', 'racecheck']))
                self.assertEqual(report['report']['steps']['dump']['status'], 'passed')

    def test_a_killed_check_says_where_it_was(self):
        out, err, report = self.run_tool('racecheck', 'racecheck')
        self.assertEqual((out, report['status'], report['running']), ('', 'unfinished', 'racecheck'))
        self.assertEqual((report['stage'], report['failure_kind']), ('racecheck', 'checker_execution'))
        self.assertLessEqual({'reason', 'next_step', 'report'}, set(report))
        self.assertIn('racecheck: the kernel is loaded; running racecheck\n', err)

    def test_a_finished_command_prints_one_json_object_and_saves_the_final_report(self):
        for redirect in ('', '2>&1', '2>&1 | cat'):
            out, err, report = self.run_tool('probe', redirect=redirect)
            printed = json.loads(out)
            self.assertEqual(printed['status'], 'passed')
            self.assertEqual((report['status'], list(report['report']['steps'])),
                             ('passed', ['dump', 'racecheck', 'synccheck', 'numsim']))
            self.assertNotIn('running', report)
            self.assertEqual(len(re.findall('^probe: ', err, re.M)), 5)
            self.assertRegex(err, r'\nprobe finished: passed; result in /\S+/probe-report\.json\n$')


class ProgressStreamTests(HarnessTool):
    def test_the_closing_line_says_how_the_check_ended(self):
        with self.tool() as h:
            for tool, status, kind, steps, text in (
                    ('probe', 'failed', 'data_race', {'dump': {}, 'synccheck': {}, 'racecheck': {'failure_kind': 'data_race', 'status': 'failed'}}, 'failed at racecheck'),
                    ('probe', 'unsupported', 'checker_unsupported', {'dump': {}, 'synccheck': {'failure_kind': 'checker_unsupported', 'status': 'unsupported'}}, 'no verdict from synccheck'),
                    ('probe', 'failed', 'numerical_mismatch', {
                        'dump': {}, 'racecheck': {'failure_kind': 'checker_unsupported', 'status': 'unsupported'},
                        'synccheck': {'failure_kind': 'checker_execution', 'status': 'failed'},
                        'numsim': {'failure_kind': 'numerical_mismatch', 'status': 'failed'}},
                     'failed at numsim, no verdict from synccheck, no verdict from racecheck'),
                    ('probe', 'failed', 'checker_execution', {}, 'no verdict'), ('dump', 'failed', 'compile_error', None, 'failed'),
                    ('racecheck', 'passed', None, None, 'passed')):
                self.assertEqual(h.closing_outcome({'tool': tool, 'status': status, 'failure_kind': kind, 'report': {'steps': steps}}),
                                 text)

    def test_the_shell_may_be_process_1(self):
        """In the sandbox it is; its stderr is taken when the tool's own is stdout (2>&1)."""
        with self.tool() as tool:
            same, other = os.stat('/'), os.stat(__file__)
            with (mock.patch.object(tool.os, 'fstat', lambda fd: same if fd in (1, 2) else other),
                  mock.patch.object(tool.os, 'getppid', lambda: 1),
                  mock.patch.object(tool.os, 'open', return_value=77) as opened):
                self.assertEqual(tool.progress_stream(), 77)
        self.assertEqual(opened.call_args[0][0], '/proc/1/fd/2')


class PlaceTests(HarnessTool):
    def test_the_places_of_several_workers(self):
        with self.tool() as tool:
            tool.keep_place()
            self.addCleanup(os.close, tool.PLACE)
            self.addCleanup(os.environ.pop, tool.PLACE_FILE, None)
            lines = [(10, 0), (12, 0), (20, 0), (30, 40), (50, 0)]
            os.pwrite(tool.PLACE, struct.pack('11I', 5, *(n for line in lines for n in line)), tool.LINES_OFFSET)
            for on, iterations, said in (
                    ([[2, [[0, 1], [1, 5]]], [2, [[0, 1], [1, 9]]], [3, []]], True,
                     ['line 20 (loops at lines 10 and 12, iterations 1 and 5 to 9 counting from 0)', 'line 30 (called at line 40)']),
                    ([[3, [[0, 2], [0, 2], [1, 3], [1, 4]]]], False,
                     ['line 30 (called at line 40; innermost loops at lines 10, 10, 12 and 12)']),
                    ([[1, [[7, 3]]], [0, []], [2, []], [4, []], [4, []]], True, ['line 50', 'line 10', 'line 12', 'line 20'])):
                with self.subTest(on):
                    self.assertEqual(tool.simulated_places(on, iterations), said)
                    for form in (tool.POSITIONS, tool.POSITIONS_SOME):
                        text = tool.STEPS_SAID['simulating'] + form.format(places=tool._listed(said[:3]))
                        self.assertTrue(GATE_PLACE_LINE.fullmatch(f'tirx-gate-place racecheck {text}'), text)
            tool.at('preparing', check='racecheck', iterations=True)  # the kernel's own Python can write the file
            for written in (b'{"on": [[3, [[0, Infinity]]]]}', b'{"on": 5}', b'{"on": [[1e999, []]]}', b'\xff', b'[' * 4000):
                os.pwrite(tool.PLACE, written + b'\n', 0)
                tool.place()  # raises nothing
            for step in tool.STEPS_SAID.values():
                self.assertTrue(GATE_PLACE_LINE.fullmatch(f'tirx-gate-place dump {step}'), step)


# The real command, supervise() included, with stand-in checks: `end` is what the step `at` does.
STAND_IN = '''
def step(path, mode, spec):
    bounded_load(path, entry='k', parameters=())
    if mode == {at!r}:
        {end}
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    report = dict(verdict='clean', findings=[]) if mode in ('synccheck', 'racecheck') else dict(ok=True)
    return dict(status='passed', failure_kind=None, stage=mode, source_sha256=sha, tool=mode, report=report)
load_kernel = lambda path, entry, parameters: None
check_registry_task, registry_task = step, lambda: {{}}
'''


class StoppedCheckTests(unittest.TestCase):
    """A check that is killed or stopped still prints one JSON object of the usual shape: what ended it, in which
    step, and what the finished steps found; the command's exit status is the signal's, as it was."""

    def command(self, mode, at, end, shell='{tool}; exit $?', kernel='x = 1\n'):
        """(exit status, stdout, report file) of the shell command around the tool."""
        with tempfile.TemporaryDirectory() as directory:
            work, main = Path(directory), "if __name__ == '__main__':\n    if ENDED"
            source = (BASE / 'harness_check.py').read_text().replace("Path('/workspace')", f'Path({directory!r})')
            self.assertEqual(source.count(main), 1)
            (work / 'tool.py').write_text(source.replace(main, STAND_IN.format(at=at, end=end) + main))
            (work / 'checker_compat.py').write_text('CheckerUnsupportedError = ValueError\nnormalize_for_checks = '
                                                    'checked_loop_form = data_independent = representative_check = None\n')
            if kernel is not None:
                (work / 'kernel.py').write_text(kernel)
            tool = f'{sys.executable} {work}/tool.py {mode} {work}/kernel.py'
            done = subprocess.run(['bash', '-c', shell.format(tool=tool, work=work)], capture_output=True, timeout=60,
                                  env={**os.environ, 'PYTHONPATH': str(BASE)})
            path, self.err = work / f'{mode}-report.json', done.stderr.decode()
            self.assertEqual(subprocess.run(['pgrep', '-f', str(work)], capture_output=True).stdout, b'')
            return done.returncode, done.stdout.decode(), json.loads(path.read_text()) if path.exists() else None

    def assert_stopped(self, out, saved, how, steps, running='racecheck'):
        printed = json.loads(out)
        for result in (printed, saved):
            self.assertEqual((result['status'], result['stage'], result['running'], result['failure_kind']),
                             ('unfinished', running, running, 'checker_execution'))
            self.assertRegex(result['reason'], f'^{result["tool"]} {how}.* while {running} was running, \\d+ s after it '
                                               'started\\.')
            self.assertIn('says nothing about the kernel either way', result['next_step'])
            if result['tool'] == 'probe':
                self.assertEqual({k: v['status'] for k, v in result['report']['steps'].items()},
                                 dict.fromkeys(steps, 'passed'))
                self.assertIs(result['report']['ok'], False)
        return printed

    def test_the_report_file_of_another_running_check_is_not_taken_as_its_own(self):
        end = ("s = json.loads(PROGRESS.artifact.read_text()); s.update(command_pid=1, source_sha256='other'); "
               "PROGRESS.artifact.write_text(json.dumps(s)); os.kill(os.getpid(), 9)")
        status, out, saved = self.command('probe', 'racecheck', end)
        self.assertEqual(status, 137)
        printed = self.assert_stopped(out, saved, 'was killed', [], running='probe')
        self.assertEqual(printed['source_sha256'], hashlib.sha256(b'x = 1\n').hexdigest())

    def test_a_stop_signal(self):
        for shell, code in (('timeout 2 {tool}', 124), ('timeout 2 {tool} > {work}/o; r=$?; cat {work}/o; exit $r', 124),
                            ('{tool} & sleep 2; kill $!; wait $!', 143), ('timeout -s INT 2 {tool} 2>&1 | cat', 0)):
            with self.subTest(shell):
                status, out, saved = self.command('probe', 'synccheck', 'time.sleep(50)', shell)
                self.assertEqual(status, code)
                printed = self.assert_stopped(out, saved, 'was stopped by SIG(TERM|INT)', ['dump', 'racecheck'], running='synccheck')
                self.assertIn('The steps before it finished (dump, racecheck)', printed['reason'])
                self.assertRegex(self.err, r'\nprobe did not finish: it was stopped by SIG(TERM|INT).* while synccheck was '
                                           r'running; result in /\S+/probe-report\.json\n')
        status, out, saved = self.command('racecheck', 'racecheck', 'time.sleep(50)', 'timeout 2 {tool}')
        printed = self.assert_stopped(out, saved, 'was stopped by SIGTERM', None)
        self.assertEqual(printed['report'], {'verdict': None, 'findings': [],
                                             'summary': 'racecheck produced no report (see reason).'})

    def test_a_stopped_probe_names_the_steps_without_a_verdict(self):
        end = ("s = json.loads(PROGRESS.artifact.read_text()); "
               "s['report']['steps']['racecheck'].update(status='failed', failure_kind='checker_execution'); "
               "PROGRESS.artifact.write_text(json.dumps(s)); os.kill(os.getpid(), 9)")
        _, out, saved = self.command('probe', 'synccheck', end)
        for result in (json.loads(out), saved):
            self.assertIn('The steps before it finished (dump, racecheck without a verdict); their', result['reason'])
        self.assertRegex(self.err, r'\nprobe did not finish: it was killed .* while synccheck was running, no verdict from racecheck; result in ')

    def test_a_large_expression_is_named_as_the_check_runs_and_in_a_stopped_result(self):
        place = 'type("L", (), dict(source_name=type("N", (), dict(name=str(path))), start_line=7))'
        text = 'he largest expression of the kernel (kernel.py:7) has 229,374 operations once written out.'
        for end in ('os.kill(os.getpid(), 9)', 'time.sleep(50)'):
            status, out, saved = self.command('dump', 'dump', f'PROGRESS.large_expression(229374, {place}); {end}',
                                              'timeout 3 {tool}')
            printed = self.assert_stopped(out, saved, 'was', None, running='dump')
            self.assertIn(' started. T' + text, printed['reason'])
            self.assertNotIn('common cause', printed['reason'] + self.err)  # only the facts below EXPRESSION_CAUSE
            self.assertEqual(self.err.count('\ndump: t' + text), 1)
        end = f'globals().update(EXPRESSION_CAUSE=229374); PROGRESS.large_expression(229374, {place}); time.sleep(50)'
        status, out, saved = self.command('dump', 'dump', end, 'timeout 3 {tool}')
        self.assertIn(text + ' A common cause is a Python value rebuilt from itself', json.loads(out)['reason'])
        # Killed together with its supervisor, as at the time limit of a command: the line and the file still say it
        status, out, saved = self.command('dump', 'dump', f'PROGRESS.large_expression(229374, {place}); time.sleep(50)',
                                          'timeout -s KILL 2 {tool}; sleep .3')
        self.assertEqual(out, '')
        self.assertIn('\ndump: t' + text, self.err)
        self.assertIn(text, saved['large_expression'])
        status, out, saved = self.command('dump', 'dump', f'PROGRESS.large_expression(229374, {place})')
        self.assertNotIn('large', out + json.dumps(saved))

    def test_a_killed_process(self):
        for end, code, how in (('os.kill(os.getpid(), signal.SIGKILL)', 137, r'was killed \(SIGKILL\), as the sandbox '
                                'does when its memory runs out; the process had used up to 0\\.\\d GiB of memory'),
                               ('os.abort()', 134, 'ended with SIGABRT')):
            with self.subTest(end):
                status, out, saved = self.command('probe', 'synccheck', end)
                self.assertEqual(status, code)
                self.assert_stopped(out, saved, how, ['dump', 'racecheck'], running='synccheck')
        status, out, saved = self.command('probe', 'dump', '[0 for _ in iter(int, 1)]', 'ulimit -t 2; {tool}; exit $?')
        self.assertEqual(status, 137)
        self.assert_stopped(out, saved, "was stopped at the sandbox's per-process CPU-time limit of 2 s", [], 'dump')

    def test_a_timeout_past_the_sandboxs_limit_is_said_at_the_start(self):
        # Shorter than any `timeout` around the tests themselves.
        def said(shell, left=10, limit='900'):
            with mock.patch.dict(os.environ, {'TIRX_COMMAND_LIMIT': f'{limit} {time.time() + left:.0f}' if limit else ''}):
                status, out, _ = self.command('racecheck', None, 'pass', shell)
            self.assertEqual((status, json.loads(out)['status']), (0, 'passed'))  # the line is no part of the result
            return self.err.splitlines()[0]
        self.assertRegex(said('timeout 60 {tool}; exit $?'),
                         r"^racecheck: the `timeout 60` around this command ends after the sandbox's time limit of 900 s per "
                         r'command, of which (8|9|10) s are left \(plus any time that GPU tools wait or run\)$')
        self.assertIn('`timeout 1.2m` around', said('timeout -k 5 --signal=INT 1.2m {tool}; exit $?'))
        for fits in ('timeout 9 {tool}; exit $?', 'timeout 60 bash -c "timeout 9 {tool}"; exit $?'):  # the inner one ends first
            self.assertNotIn('around this command', said(fits), fits)
        self.assertNotIn('around this command', said('timeout 60 {tool}; exit $?', limit=None))  # an older worker

    # What a running simulation leaves in the state file: the engine's line, and the lines of the operations 0, 1 and 2.
    SIMULATES = ("at('preparing', fresh=True, check=mode, iterations={kept}); os.pwrite(PLACE, {engine!r}, 0); "
                 "os.pwrite(PLACE, __import__('struct').pack('7I', 3, 212, 0, 180, 0, 0, 0), LINES_OFFSET); ")

    def simulates(self, engine, kept=True):
        return self.SIMULATES.format(kept=kept, engine=json.dumps(engine).encode() + b'\n') + 'time.sleep(50)'

    def test_a_stopped_check_says_its_step_and_the_last_recorded_position(self):
        at = {'on': [[0, [[1, 37]]]]}
        place = 'racecheck was simulating the kernel; the last recorded position is line 212 (loop at line 180'
        status, out, saved = self.command('probe', 'racecheck', self.simulates(at), 'timeout 2 {tool}')
        printed = self.assert_stopped(out, saved, 'was stopped by SIGTERM', ['dump'])
        self.assertIn(f' started. {place}, iteration 37 counting from 0). The steps before it', printed['reason'])
        _, out, _ = self.command('racecheck', 'racecheck', self.simulates(at, kept=False), 'timeout 2 {tool}')
        self.assertTrue(json.loads(out)['reason'].endswith(place + ').'))
        for engine, said in (({'building': True}, 'was generating and compiling the program that simulates the kernel.'),
                             ({'ended': True}, 'had simulated the kernel and was working on the result.'),
                             ({}, 'had loaded the kernel and was preparing the check.'),
                             # An operation without a line of the file, and what only the kernel's own Python would write
                             ({'on': [[2, []], [9, []]]}, 'was simulating the kernel.')):
            with self.subTest(engine):
                _, out, _ = self.command('racecheck', 'racecheck', self.simulates(engine), 'timeout 2 {tool}')
                self.assertTrue(json.loads(out)['reason'].endswith('after it started. racecheck ' + said), out)
        many = {'on': [[0, [[1, n]]] for n in (4, 9)] + [[1, []], [0, []], [0, [[0, 1]]]]}
        _, out, _ = self.command('racecheck', 'racecheck', self.simulates(many), 'timeout 2 {tool}')
        self.assertTrue(json.loads(out)['reason'].endswith(
            '; among the last recorded positions are line 212 (loop at line 180, iterations 4 to 9 counting from 0), line 180 '
            'and line 212.'), out)
        for engine in ({'on': 'text'}, {'on': [['text', []]]}, {'on': [[0, [[1, 'text']]]]}):
            _, out, _ = self.command('racecheck', 'racecheck', self.simulates(engine), 'timeout 2 {tool}')
            self.assertNotIn('text', json.loads(out)['reason'])

    def test_a_stopped_load_says_its_line(self):
        end = "at('loading', fresh=True, check=mode); at('loading', line=7); time.sleep(50)"
        _, out, _ = self.command('dump', 'dump', end, 'timeout 2 {tool}')
        self.assertTrue(json.loads(out)['reason'].endswith(
            ' dump was loading the kernel, which traces it; the last recorded position is line 7.'), out)

    def test_a_check_says_its_place_shortly_before_the_sandboxs_limit(self):
        from .core import unfinished_check
        with mock.patch.dict(os.environ, {'TIRX_COMMAND_LIMIT': f'900 {time.time() + 10:.0f}'}):
            _, out, _ = self.command('racecheck', 'racecheck', self.simulates({'on': [[0, []]]}),
                                     'timeout -s KILL 8 {tool}; sleep .3')
        self.assertEqual(out, '')
        self.assertRegex(self.err, r'\nracecheck: [1-6] s after it started, racecheck was simulating the kernel; the last '
                                   r'recorded position is line 212\n')
        self.assertEqual(unfinished_check('python /opt/harness_check.py racecheck kernel.py', self.err),
                         ' racecheck did not finish: racecheck was running when the command was stopped.')

    def test_a_check_never_outlives_its_command(self):
        # command() finds no process of the tool left behind.
        status, out, saved = self.command('probe', 'racecheck', 'time.sleep(50)', 'timeout -s KILL 2 {tool}; sleep .3')
        self.assertEqual((out, saved['status'], saved['running']), ('', 'unfinished', 'racecheck'))
        self.assertEqual(saved['reason'], 'racecheck had not finished when this was written.')

    def test_a_finished_check_is_as_without_a_supervisor(self):
        status, out, saved = self.command('probe', None, 'pass')
        self.assertEqual((status, json.loads(out)['status'], json.loads(out)['reason']), (0, 'passed', None))
        # Killed after it printed: nothing more is printed.
        status, out, saved = self.command('probe', None, 'pass', 'sed -i "s/os.write(PRINTED, b.1.)/&; '
                                          'os.kill(os.getpid(), 9)/" {work}/tool.py; {tool}; exit $?')
        self.assertEqual((status, len(out.splitlines()), json.loads(out)['status']), (137, 1, 'passed'))
        status, out, saved = self.command('probe', None, 'pass', kernel=None)
        self.assertRegex(json.loads(out)['reason'], r'^The file \S*kernel\.py does not exist \(working directory: \S+\), so no check ran\.$')
        self.assertEqual((status, json.loads(out)['status'], json.loads(out)['next_step'], 'verdict on this kernel' in out + str(saved)),
                         (1, 'failed', 'No kernel was checked.', False))
        self.assertEqual(self.command('nothing', None, 'pass')[:2], (2, ''))


class OneShapeTests(HarnessTool):
    def test_the_timeout_around_a_command(self):
        with self.tool() as tool:
            with mock.patch.object(tool, 'timeouts', list), mock.patch.dict(os.environ, {'TIRX_COMMAND_LIMIT': '900 0'}):
                self.assertIsNone(tool.time_left('dump'))  # no `timeout` at all
            for text, seconds in (('90', 90), ('1.5m', 90), ('2h', 7200), ('.5', .5), ('x', None), ('1e3', None)):
                self.assertEqual(tool.duration(text), seconds)

    def printed(self, tool, mode, result, source='x = 1\n'):
        import io
        with tempfile.TemporaryDirectory() as directory:
            work, out = Path(directory), io.StringIO()
            (work / 'kernel.py').write_text(source)
            with mock.patch.object(tool, 'check', lambda *args: json.loads(json.dumps(result))):
                code = tool.main([mode, str(work / 'kernel.py')], workspace=work, stdout=out)
            return code, json.loads(out.getvalue()), json.loads((work / f'{mode}-report.json').read_text())

    def test_every_result_has_a_reason_and_a_report(self):
        sha = '0' * 64
        error = {'status': 'failed', 'stage': 'trace_error', 'failure_kind': 'trace_error', 'source_sha256': sha,
                 'error': 'line 3: first\n' + 'more ' * 200}
        race = {'status': 'failed', 'stage': 'racecheck', 'failure_kind': 'checker_findings', 'source_sha256': sha,
                'tool': 'racecheck', 'report': {'verdict': 'error', 'findings': [
                    {'status': 'error', 'kind': 'data_race', 'message': 'm' * 5000}] * 30}}
        clean = {'status': 'passed', 'stage': 'dump', 'failure_kind': None, 'source_sha256': sha, 'tool': 'dump',
                 'report': {'ok': True}}
        probe = {**{k: race[k] for k in ('status', 'stage', 'failure_kind', 'source_sha256')}, 'tool': 'probe',
                 'report': {'ok': False, 'steps': {'dump': clean, 'racecheck': race}}}
        with self.tool() as tool:
            for mode, result, reason in (
                    ('racecheck', {**error, 'tool': 'racecheck'}, 'line 3: first more more'),
                    ('dump', {**error, 'tool': 'dump'}, 'line 3: first more more'),
                    ('racecheck', race, '30 findings; the first: data_race: mmm'), ('dump', clean, None),
                    ('probe', probe, 'racecheck: 30 findings; the first: data_race: mmm'),
                    ('probe', {**error, 'tool': 'probe', 'report': {'ok': False, 'steps': {
                        'dump': {**error, 'tool': 'dump'}}}}, 'dump: line 3: first')):
                code, printed, saved = self.printed(tool, mode, result)
                self.assertEqual(code, 0 if reason is None else 1)
                for shown in (printed, saved):
                    self.assertEqual(list(shown)[:2], ['status', 'reason'])
                    if reason is None:
                        self.assertIsNone(shown['reason'])
                    else:
                        self.assertTrue(shown['reason'].startswith(reason), shown['reason'])
                        self.assertLessEqual(len(shown['reason']), 300)
                    self.assertIn('verdict' if mode == 'racecheck' else 'ok', shown['report'])
                    for step in (shown['report'].get('steps') or {}).values():
                        self.assertLessEqual({'status', 'reason', 'report'}, set(step))
                self.assertEqual(printed['reason'], saved['reason'])
                # Without the added fields, the result is what it was.
                with mock.patch.object(tool, 'one_shape', lambda result, whole=None: dict(result)):
                    before = self.printed(tool, mode, result)[1]
                self.assertEqual({k: v for k, v in before.items() if k not in ('report', 'full_report', 'archived_report')},
                                 {k: printed[k] for k in before if k not in ('report', 'full_report', 'archived_report')})
                self.assertLess(len(json.dumps(printed)), 14_000)


if __name__ == '__main__':
    unittest.main()
