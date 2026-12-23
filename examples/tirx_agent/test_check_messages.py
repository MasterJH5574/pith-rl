"""harness_check.py's causes of a load failure and the late shared-memory allocation."""
from pathlib import Path
import sys
import tempfile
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


if __name__ == '__main__':
    unittest.main()
