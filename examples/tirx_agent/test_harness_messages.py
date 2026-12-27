"""harness_check.py's failure messages: the line, the rule and the task's entry, same verdicts.

The real authoring contract (factory_contract.py, exploration_contract.py: pure ast) decides each
verdict; the compiler and checkers are stand-ins. Every case is also run with the message layer
switched off (explain returning the contract's own text) and must get the same status, stage and
failure kind.
"""
import ast
import asyncio
import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from . import task_registry
from .finding_feedback import check_record

# Loaded once, before tool()'s patch of sys.modules: a module first imported inside it is dropped and imported
# again by the next test, which NumPy refuses and which crashes the process at times with torch's CUDA bindings.
for _name in ('numpy', 'ml_dtypes', 'torch'):
    with contextlib.suppress(ImportError):
        importlib.import_module(_name)

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GOOD = '''"""Docstring."""
import tirx_kernels.tirx_lite as txl
ROWS = 2048


def helper(x):
    return x


@txl.kernel()
def mxfp8_quantize(X: txl.Tensor((2048, 4096), "bfloat16"), Q: txl.Tensor((8650752,), "uint8")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=2048, block=128))
    v = helper(X[0, 0])
    Q[0] = v
'''
BODY = '    Q[0] = v\n'
ENTRY = '@txl.kernel()\ndef mxfp8_quantize('

# (name, edit of GOOD, the text of the line the message must name, substrings it must contain)
CASES = [
    ('port helper import', lambda s: s.replace('ROWS = 2048\n', 'ROWS = 2048\nfrom tirx_kernels.ported.flashinfer.'
                                               'utils.fp_quant_tirx_lite import absmax_8\n'),
     'from tirx_kernels.ported', ['this import is not allowed', 'import tirx_kernels.tirx_lite as txl']),
    ('exit exception', lambda s: s.replace(BODY, '    raise SystemExit(0)\n' + BODY),
     'raise SystemExit(0)', ['SystemExit is not accepted in kernel source', 'without a result']),
    ('monkeypatch', lambda s: s.replace(BODY, '    txl.cuda.cta_sync = helper\n' + BODY),
     'txl.cuda.cta_sync = helper', ['assigns into an imported library']),
    ('class pattern', lambda s: s.replace(BODY, '    match v:\n        case int(real=w):\n            pass\n' + BODY),
     'case int(real=w):', ['class patterns are not accepted', 'isinstance']),
    ('private attribute', lambda s: s.replace(BODY, '    w = txl._secret\n' + BODY),
     'w = txl._secret', ['attribute ._secret is refused', 'except self._x in a method']),
    ('private name', lambda s: s.replace(BODY, '    __w = v\n' + BODY),
     '__w = v', ['names starting with __ (here __w)']),
    ('nested import', lambda s: s.replace(BODY, '    import os\n' + BODY),
     'import os', ['imports must be at module level']),
    ('write an input', lambda s: s.replace(BODY, '    X[0, 0] = v\n' + BODY),
     'X[0, 0] = v', ['X is an input of the kernel and read-only here']),
    ('wrong parameters', lambda s: s.replace('Q: txl.Tensor((8650752,), "uint8"))',
                                             'Q: txl.Tensor((8650752,), "uint8"), Y: txl.Tensor((1,), "uint8"))'),
     'def mxfp8_quantize(', ['the entry must have 2 parameters and has 3.']),
    ('swapped parameters', lambda s: s.replace('(X: txl', '(Q: txl').replace('Q: txl.Tensor((8650752,)', 'X: txl.Tensor((8650752,)'),
     'def mxfp8_quantize(', ['Q is parameter 1 here and parameter 2 of the task; X is parameter 2 here and '
                              'parameter 1 of the task', 'other names are accepted']),
    ('wrong decorator', lambda s: s.replace(ENTRY, '@T.prim_func\ndef mxfp8_quantize('),
     'def mxfp8_quantize(', ['must be decorated with @txl.kernel() and nothing else']),
    ('denied builtin annotation', lambda s: s.replace(BODY, '    x: exit = 0\n' + BODY),
     'x: exit = 0', ['exit is not accepted in kernel source', 'reaches dynamic code, files, reflection']),
    ('host route', lambda s: s.replace(BODY, '    w = txl.entry.sys\n' + BODY),
     'w = txl.entry.sys', ['attribute .sys is refused wherever it is read']),
    ('device printf', lambda s: s.replace(BODY, '    txl.cuda.printf("x")\n' + BODY),
     'txl.cuda.printf("x")', ['printf is not accepted in kernel source', 'host channel']),
    ('launch stream', lambda s: s.replace('LaunchConfig(grid=2048, block=128)', 'LaunchConfig(grid=2048, block=128, stream=0)'),
     'txl.device_entry(', ['stream=0 is not accepted', 'times the kernel on the current stream']),
]


class FakeParam:
    def __init__(self, name, shape, dtype):
        self.name, self.shape, self.dtype = name, shape, dtype


class FakeFunc:
    """A PrimFunc stand-in: its params, and the attributes harness_check.with_target_arch reads and sets."""
    def __init__(self, params, attrs=None):
        self.params, self.attrs = params, attrs

    def with_attr(self, key, value):
        return FakeFunc(self.params, {**(self.attrs or {}), key: value})


class Var:
    """A symbolic dimension: int() refuses it as TVM's Var does."""
    def __index__(self):
        raise TypeError("int() argument must be a string, a bytes-like object or a real number, not 'Var'")

    __int__ = __index__

    def __str__(self):
        return 'n'


class HarnessTool(unittest.TestCase):
    """harness_check under test, with the real contract and stand-in compiler and checkers."""

    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.shapes = None

    @contextlib.contextmanager
    def tool(self, task='mxfp8_quantize'):
        """harness_check with the real contract, stand-in compiler/checkers, and TIRX_TASK=task."""
        contract = load(BASE / 'factory_contract.py', 'factory_contract')
        shapes = lambda: self.shapes or [[2048, 4096], [8650752]]  # noqa: E731
        contract.load_kernel = lambda path, entry='gemm', parameters=('A', 'B', 'C'): FakeFunc(
            [FakeParam(name, shape, dtype) for name, shape, dtype in zip(parameters, shapes(), ('bfloat16', 'uint8'))])
        compat = types.ModuleType('checker_compat')
        compat.CheckerUnsupportedError = type('CheckerUnsupportedError', (ValueError,), {})
        compat.checked_loop_form = lambda path, source, func, entry, parameters: (func, 0)
        compat.normalize_for_checks = lambda func: (func, {})
        compat.representative_check = lambda mode, func, inputs, normalization: None  # check the full launch
        compat.data_independent = lambda func, given: (True, None)
        harness = types.ModuleType('tirx_harness')
        clean = types.SimpleNamespace(to_dict=lambda: {'verdict': 'clean', 'findings': []})
        harness.synccheck = harness.racecheck = lambda func, inputs: clean
        numsim = types.ModuleType('tirx_harness.numsim')
        numsim.UnsupportedTIRxError = type('UnsupportedTIRxError', (Exception,), {})
        harness.numsim = numsim
        stubs = {'factory_contract': contract, 'checker_compat': compat, 'tirx_harness': harness,
                 'tirx_harness.numsim': numsim}
        with mock.patch.dict(sys.modules, stubs), mock.patch.dict(os.environ, {'TIRX_TASK': task}):
            module = load(BASE / 'harness_check.py', 'harness_check_under_test')
            module.TASKS = task_registry.REGISTRY
            yield module

    def run_check(self, source, task='mxfp8_quantize'):
        """(result, the same check with explain() switched off)."""
        with tempfile.TemporaryDirectory() as directory:
            kernel = Path(directory) / 'kernel.py'
            kernel.write_text(source)
            with self.tool(task) as tool:
                result = tool.check(kernel, 'synccheck')
                tool.explain = lambda source, entry, parameters, stage, exc, path=None: str(exc)
                plain = tool.check(kernel, 'synccheck')
        return result, plain

    def assert_same_verdict(self, result, plain):
        for key in ('status', 'stage', 'failure_kind', 'source_sha256'):
            self.assertEqual(result.get(key), plain.get(key), key)

    def trace_failure(self, body, raised='TypeError', message=None):
        """explain() of an exception raised by kernel.py's own code (a stand-in for tracing)."""
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            kernel = Path(directory) / 'kernel.py'
            source = 'class Var:\n    pass\n\n\nt = Var()\n' + body
            kernel.write_text(source)
            try:
                exec(compile(source, str(kernel), 'exec'), {})
            except Exception as exc:
                return source, tool.explain(source, 'mxfp8_quantize', ('X', 'Q'), 'trace_error', exc, path=kernel)
        raise AssertionError('no exception')



class MessageTests(HarnessTool):
    def test_kernel_probe_returns_the_whole_keyword_attribute_message(self):
        """kernel_probe (core.KERNEL_PROBE_SCRIPT, run here against this harness_check) reports the
        keyword-attribute parse error with its rule uncut, also for a long line."""
        import contextlib as context
        import io
        import json
        from .core import KERNEL_PROBE_FAILED, KERNEL_PROBE_SCRIPT, kernel_probe_result
        body = ('    txl.ptx.ld.global.v4.b32(' + ', '.join(f'value_{n}' for n in range(30)) + ')\n')
        source = GOOD.replace(BODY, body + BODY)
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            kernel = Path(directory) / 'kernel.py'
            kernel.write_text(source)
            script = KERNEL_PROBE_SCRIPT.replace("'/workspace/kernel.py'", repr(str(kernel)))
            self.assertNotEqual(script, KERNEL_PROBE_SCRIPT)
            out = io.StringIO()
            with mock.patch.dict(sys.modules, {'harness_check': tool}), context.redirect_stdout(out):
                exec(compile(script, 'kernel_probe', 'exec'), {'__name__': '__main__'})
        line, parsed = kernel_probe_result({'exit_code': 0, 'timed_out': False, 'output': out.getvalue()})
        self.assertEqual(parsed['stage'], 'source_contract')
        error = parsed['error']
        self.assertIn('`global` is a Python keyword, so `.global` cannot be an attribute name', error)
        self.assertTrue(error.endswith('keywords as written.'), error)
        self.assertGreater(len(error), 400)
        self.assertEqual(line, KERNEL_PROBE_FAILED.format(stage='source_contract', error=error))

    def test_a_syntax_error_elsewhere_is_not_blamed_on_a_dotted_keyword(self):
        # A prefill episode read "line 8: `async` is a Python keyword" about its docstring; the error was in line 109.
        source = '"""ldmatrix + cp.async, .global"""\n' + GOOD.replace(BODY, '    with a:\n    b = 1\n' + BODY)
        error = self.run_check(source)[0]['error']
        self.assertRegex(error, r"^expected an indented block after 'with' statement on line \d+ \(<unknown>, line \d+\)\n    b = 1")
        self.assertNotIn('Python keyword', error)
        for body, code, word in (
                ('    x = f(a,\n        txl.ptx.and.b32(a))\n', 'txl.ptx.and.b32(a))', 'and'),
                # The call continues on the next line.
                ('    txl.ptx.ld.global.b32(a,\n        b)\n', 'txl.ptx.ld.global.b32(a,', 'global'),
                ('    txl.ptx.cp.async.cg.shared.global(\n        a,\n        b)\n', 'txl.ptx.cp.async.cg.shared.global(', 'async'),
                ('    x = f(a\n        txl.ptx.st.global.b32(a, b))\n', 'txl.ptx.st.global.b32(a, b))', 'global')):
            with self.subTest(code=code):
                broken = GOOD.replace(BODY, body + BODY)
                line = [text.strip() for text in broken.splitlines()].index(code) + 1
                self.assertTrue(self.run_check(broken)[0]['error'].startswith(f'line {line}: `{code}`: `{word}` is a Python'))
        # A dotted keyword in a later statement is not the error that Python names.
        broken = GOOD.replace(BODY, '    x = = 1\n    txl.ptx.and.b32(a)\n' + BODY)
        self.assertNotIn('Python keyword', self.run_check(broken)[0]['error'])

    def test_a_syntax_error_shows_its_line_and_the_caret(self):
        result, _ = self.run_check(GOOD.replace(BODY, '    x = [1, 2\n' + BODY))
        self.assertEqual(result['failure_kind'], 'source_contract')
        self.assertRegex(result['error'], r"^'\[' was never closed \(<unknown>, line \d+\)\n    x = \[1, 2\n        \^$")

    def test_good_source_passes(self):
        result, plain = self.run_check(GOOD)
        self.assertEqual(result['status'], 'passed', result)
        self.assert_same_verdict(result, plain)

    def test_dsl_calls_and_listed_methods_of_their_results_pass(self):
        """Calls named through T/txl attribute or subscript chains pass, and so does a listed method
        (.alloc) of a txl call's result; only unlisted methods of call results are refused."""
        body = ('    s = txl.smem_pool().alloc((32,), "float32")\n'
                '    txl.ptx["and.b32"](v, v, v)\n'
                '    txl.ptx.ld.global_.f32(v, X.ptr_to([0, 0]))\n'
                '    txl.cuda.cta_sync()\n')
        result, plain = self.run_check(GOOD.replace(BODY, body + BODY))
        self.assertEqual(result['status'], 'passed', result)
        self.assert_same_verdict(result, plain)

    def test_contract_failures_name_the_line_rule_and_entry_with_the_same_verdict(self):
        for name, edit, code, expected in CASES:
            with self.subTest(case=name):
                source = edit(GOOD)
                self.assertNotEqual(source, GOOD)
                result, plain = self.run_check(source)
                self.assert_same_verdict(result, plain)
                self.assertEqual((result['status'], result['failure_kind']), ('failed', 'source_contract'), result)
                line = next(i for i, text in enumerate(source.splitlines(), 1) if text.strip().startswith(code))
                self.assertTrue(result['error'].startswith(f'line {line}: `'), result['error'])
                for text in expected:
                    self.assertIn(text, result['error'])
                self.assertNotIn('gemm', result['error'])
                self.assertNotEqual(result['error'], plain['error'])

    def test_missing_entry_explains_the_factory_path(self):
        source = GOOD.replace('def mxfp8_quantize(', 'def quantize(')
        result, plain = self.run_check(source)
        self.assert_same_verdict(result, plain)
        self.assertEqual(result['failure_kind'], 'source_contract')
        self.assertEqual(result['error'], 'The file has no export: no module-level `def mxfp8_quantize(...)` (the '
                         'inline form) and no module-level `mxfp8_quantize = make(...)` assignment (the factory form); '
                         'functions defined: helper, quantize. The file ends at line 14, inside `def quantize(...)`.')
        self.assertEqual(plain['error'], 'Export mxfp8_quantize = native_factory(...)')

    def test_a_limit_of_the_checker_is_named_and_leaves_the_grade(self):
        finding = {'status': 'incomplete', 'kind': 'analysis_incomplete', 'message': 'analysis incomplete', 'details': {
            'kind': 'analysis_incomplete', 'reason': 'resource_limit', 'resource': 'backtrack_nodes',
            'limit': {'kind': 'count', 'value': 100000}, 'usage': {'kind': 'count', 'value': 317312}}}
        text = ('The checker reached its own limit (backtrack_nodes: 100000) before it finished the analysis. This is '
                "not evidence for or against the kernel's correctness.")
        with self.tool() as tool:
            result = {'tool': 'synccheck', 'report': {'verdict': 'incomplete', 'findings': [finding], 'findings_total': 1,
                                                       'summary': 's'}}
            result.update(tool.diagnostic(result))
            graded = {k: result[k] for k in ('failure_kind', 'status', 'stage')}
            self.assertEqual(graded['failure_kind'], 'checker_unsupported')
            shown = tool.one_shape(tool.with_where(tool.with_next_steps(tool.with_facts(result, '')), ''))
            self.assertEqual({k: shown[k] for k in graded}, {**graded, 'status': 'no verdict'})
            self.assertEqual({k: result[k] for k in graded}, graded)
            self.assertEqual(shown['reason'], 'no verdict: ' + text)
            self.assertEqual(shown['next_step'], text)
            self.assertEqual(shown['report']['findings'][0]['cause'], text)
            step = {**result, **graded}
            probe = {'tool': 'probe', **graded, 'report': {'ok': False, 'steps': {'synccheck': step}}}
            self.assertEqual(tool.with_next_steps(probe)['next_step'], text)
            slow = {**finding, 'details': {**finding['details'], 'resource': 'wall_time',
                                           'limit': {'kind': 'milliseconds', 'value': 5000}}}
            cause = lambda one: tool.say(check_record.finding_record(one, check_record.Kernel()), 'cause')  # noqa: E731
            self.assertIn('(wall_time: 5000 ms)', cause(slow))
            for other in ({**finding, 'details': {'reason': 'native_frontend_unsupported'}}, {'kind': 'data_race'}):
                self.assertIsNone(cause(other))

    def test_only_a_check_without_a_verdict_has_that_status(self):
        with self.tool() as tool:
            for before, kind, after in (('failed', 'checker_execution', 'no verdict'), ('unsupported', 'checker_unsupported', 'no verdict'),
                                        ('failed', 'checker_findings', 'failed'), ('failed', 'trace_error', 'failed'),
                                        ('failed', 'numerical_mismatch', 'failed'), ('passed', None, 'passed'),
                                        ('unfinished', 'checker_execution', 'unfinished')):
                result = {'tool': 'racecheck', 'status': before, 'failure_kind': kind, 'report': {'verdict': 'x', 'summary': 's'}}
                shown = tool.one_shape(result)
                self.assertEqual((shown['status'], result['status'], tool.one_shape(shown)), (after, before, shown), kind)

    def test_the_reason_keeps_a_rule_and_a_cause_whole(self):
        with self.tool() as tool:
            rule = next(text for key, text in tool.TRACE_RULES if 'item assignment' in key)
            error = ("line 124: `sfa_a[c] = sfa_b[c]`: 'Var' object does not support item assignment\nRule: " + rule)
            step = {'tool': 'dump', 'status': 'failed', 'failure_kind': 'trace_error', 'error': error}
            self.assertEqual(tool.reason_of(step), error.replace('\n', ' '))
            probe = {'tool': 'probe', 'failure_kind': 'trace_error', 'report': {'ok': False, 'steps': {'dump': step}}}
            self.assertEqual(tool.reason_of(probe), 'dump: ' + error.replace('\n', ' '))
            cause = tool.OUT_OF_SCOPE.format(declared=5, declaration='x' * 120, used=9, use='y' * 120, block='block')
            step = {**step, 'failure_kind': 'compile_error', 'error': cause + '\n' + 'log ' * 500}
            self.assertEqual(tool.reason_of(step), cause)
            # Other texts are cut as before, and so is an endless one.
            self.assertEqual(len(tool.reason_of({**step, 'error': 'short\n' + 'log ' * 500})), tool.REASON_CHARS)
            self.assertEqual(len(tool.reason_of({**step, 'error': 'z' * 5000})), tool.EXPLAINED_CHARS)
            self.assertEqual(len(tool.reason_of({**step, 'failure_kind': 'checker_execution', 'error': 'z' * 5000})),
                             tool.REASON_CHARS)

    def test_a_quoted_line_loses_its_comment_and_no_string(self):
        with self.tool() as tool:
            for line, code in (('x = 1  # one', 'x = 1'), ("p = f('a#b', 1)  # c", "p = f('a#b', 1)"),
                               ('p = "it\\"s #1"  # \'c\'', 'p = "it\\"s #1"'), ("it's # c", "it's"),
                               ('# only', ''), ('', '')):
                self.assertEqual(tool.uncommented(line), code)

    def test_unrecognized_or_unlocatable_messages_are_unchanged(self):
        for source in ('x' * 100001,):
            with self.subTest(size=len(source)):
                result, plain = self.run_check(source)
                self.assert_same_verdict(result, plain)
                self.assertEqual(result['error'], plain['error'])

    def test_other_parameter_names_pass_and_shapes_go_by_position(self):
        renamed = GOOD.replace('(X: ', '(q: ').replace(' Q: ', ' x: ').replace('X[', 'q[').replace('Q[', 'x[')
        result, plain = self.run_check(renamed)
        self.assertEqual(result['status'], 'passed', result)
        self.assert_same_verdict(result, plain)
        self.shapes = [[2048, 4096], [Var()]]
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            kernel = Path(directory) / 'kernel.py'
            kernel.write_text(renamed)
            tool.load_kernel = lambda path, entry, parameters: FakeFunc(
                [FakeParam(name, shape, dtype) for name, shape, dtype in zip(('q', 'x'), self.shapes, ('bfloat16', 'uint8'))])
            result = tool.check(kernel, 'racecheck')
        self.assertIn('Parameter x has a symbolic size in dimension 0 (declared shape (?,), ? = symbolic); '
                      'the task spec gives it the static shape (8650752,)', result['error'])

    def main(self, source, *argv, task='mxfp8_quantize'):
        """(exit code, printed result, saved report) of the model's command."""
        with tempfile.TemporaryDirectory() as directory, self.tool(task) as tool:
            workspace, out = Path(directory), io.StringIO()
            tool.dump_report = lambda func, path: {'ok': True}
            tool.load_kernel = lambda path, entry, parameters: FakeFunc([FakeParam('x', [8], 'float32')])
            (workspace / 'kernel.py').write_text(source)
            code = tool.main([argv[0], str(workspace / 'kernel.py'), *argv[1:]], workspace, out)
            return code, json.loads(out.getvalue()), json.loads((workspace / f'{argv[0]}-report.json').read_text())

    TEST_KERNEL = GOOD.replace('def mxfp8_quantize(', 'def probe(').replace('X: txl.Tensor((2048, 4096), "bfloat16"), ', '')

    def test_entry_checks_a_test_kernel_and_says_it_is_not_the_submission(self):
        for task in ('mxfp8_quantize', 'gemm'):
            for mode in ('dump', 'synccheck', 'racecheck', 'probe'):
                with self.subTest(task=task, mode=mode):
                    code, printed, saved = self.main(self.TEST_KERNEL, mode, '--entry', 'probe', task=task)
                    self.assertEqual((code, printed['status']), (0, 'passed'), printed)
                    for result in (printed, saved):
                        self.assertEqual(next(iter(result)), 'not_the_submission')
                        self.assertIn('not a check of the submission', result['not_the_submission'])
                    if mode == 'probe':
                        self.assertEqual(list(printed['report']['steps']), ['dump', 'racecheck', 'synccheck'])
                        self.assertIn('no numerical check', printed['report']['scope'])
        self.assertNotIn('not_the_submission', self.main(GOOD, 'dump')[1])

    def test_a_report_says_what_it_checked_and_a_later_check_marks_it_outdated(self):
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            workspace, out = Path(directory), io.StringIO()
            tool.dump_report = lambda func, path: {'ok': True}
            tool.load_kernel = lambda path, entry, parameters: FakeFunc([FakeParam('X', [8], 'float32')])
            kernel, other = workspace / 'kernel.py', workspace / 'mini.py'

            def run(mode, path=kernel):
                tool.main([mode, str(path)], workspace, out)

            def saved(mode):
                return json.loads((workspace / f'{mode}-report.json').read_text())
            kernel.write_text(GOOD)
            other.write_text(GOOD + '# mini')
            run('dump')
            first = saved('dump')
            sha256 = hashlib.sha256(GOOD.encode()).hexdigest()
            self.assertEqual((list(first)[:3], first['checked']['file'], first['checked']['sha256'], first['source_sha256']),
                             (['status', 'reason', 'checked'], str(kernel.resolve()), sha256, sha256))
            run('racecheck')             # the same bytes
            run('synccheck', other)      # another file
            self.assertEqual(saved('dump'), first)
            kernel.write_text(GOOD + '# changed')
            (workspace / 'notes-report.json').write_text('[1]')
            run('racecheck')
            marked, now = saved('dump'), hashlib.sha256(kernel.read_bytes()).hexdigest()
            self.assertEqual(next(iter(marked)), 'outdated')
            self.assertTrue(marked['outdated'].startswith(
                'When racecheck started at '), marked['outdated'])
            self.assertTrue(marked['outdated'].endswith(f", kernel.py was sha256 {now[:12]}; this report's dump checked sha256 "
                                                        f"{sha256[:12]} at {first['checked']['at']}."), marked['outdated'])
            self.assertEqual({k: v for k, v in marked.items() if k != 'outdated'}, first)
            self.assertNotIn('outdated', saved('racecheck'))
            self.assertNotIn('outdated', saved('synccheck'))
            self.assertEqual((workspace / 'notes-report.json').read_text(), '[1]')
            self.assertFalse(any('checked' in json.loads(line) or 'outdated' in json.loads(line)
                                 for line in out.getvalue().splitlines()))  # the printed result is this check's
            kernel.write_text(GOOD)      # the earlier bytes again
            run('racecheck')
            self.assertEqual(saved('dump'), first)
            kernel.write_text(GOOD + '# changed')
            # A report that another check writes while this one marks it is kept.
            replaced, read = json.dumps({**first, 'reason': 'new'}), Path.read_text
            reads = []

            def read_text(path, *args):
                text = read(path, *args)
                if path.name == 'dump-report.json' and not reads:
                    reads.append(path.write_text(replaced))
                return text
            with mock.patch.object(Path, 'read_text', read_text):
                tool.mark_outdated(kernel, 'racecheck', workspace)
            self.assertEqual((workspace / 'dump-report.json').read_text(), replaced)
            self.assertEqual(list(workspace.glob('*.tmp')), [])
            run('dump')                  # a new report takes its place
            self.assertEqual((saved('dump')['checked']['sha256'], 'outdated' in saved('dump')), (now, False))

    def test_the_check_refuses_the_buffers_that_evaluate_refuses(self):
        # rope_kv_append 5498018.801 episode 5: uint32 OFFSETS passed the probe, and evaluate then said "OFFSETS must be int32
        # of shape [33] or [33]", where the shape was right.
        oracle = load(BASE / 'rope_kv_append_reference.py', 'rope_kv_append_reference')
        declared = [[name, list(shape), dtype] for name, shape, dtype, _ in oracle.BUFFERS]

        def refused(at, shape, dtype, mode='probe'):
            params = [FakeParam(*one) for one in declared]
            params[at] = FakeParam(params[at].name, shape, dtype)
            with tempfile.TemporaryDirectory() as directory, self.tool('rope_kv_append') as tool:
                kernel = Path(directory) / 'kernel.py'
                kernel.write_text('k = 1')
                tool.validate = lambda source, entry, parameters: None
                tool.bounded_load = lambda path, entry, parameters: FakeFunc(params)
                result = tool.check(kernel, mode)
            result = result['report']['steps']['dump'] if mode == 'probe' else result
            import task_worker
            with self.assertRaises(ValueError) as worker:
                task_worker.check_parameters(oracle, params)
            self.assertEqual((result['stage'], result['error']), ('trace_error', str(worker.exception)))
            return result['error']
        offsets = [name for name, *_ in declared].index('OFFSETS')
        self.assertEqual(refused(offsets, [33], 'uint32'),
                         'OFFSETS must be int32 of shape [33]; this kernel declares uint32 of shape [33]')
        self.assertEqual(refused(0, [8192, 1024], 'bfloat16', 'racecheck'),
                         'K_NEW must be bfloat16 of shape [8192, 8, 128] or [8388608]; this kernel declares bfloat16 of shape '
                         '[8192, 1024]')

    def test_a_compilers_output_is_shown_by_its_errors_and_saved_whole(self):
        warnings = ''.join(f'k.cu({i}): warning #177-D: function "h{i}" was declared but never referenced\n  int h{i};\n  ^\n\n'
                           for i in range(300))
        error, count = 'k.cu(9): error: identifier "v" is undefined\n  f(v);\n    ^\n\n', '1 error detected in the compilation of "k.cu".'
        said, output = error + count, f'{warnings}{error}{warnings}{count}\n'
        nvcc = '#include <cuda/barrier>\n' * 300 + '\nCompilation error:\n' + output

        def refuse(func, path):
            raise tool.TVMCompileError(nvcc)
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            workspace, whole = Path(directory), nvcc[:4000]
            (workspace / 'kernel.py').write_text(GOOD)
            self.assertNotIn('error: ', whole)
            for mode in ('dump', 'probe'):
                for dump, error in ((refuse, 'Compilation error:\n' + said), (
                        lambda func, path: {'ok': False, 'errors': [said], 'compiler_output': [output]}, None)):
                    tool.dump_report, out = dump, io.StringIO()
                    self.assertEqual(tool.main([mode, str(workspace / 'kernel.py')], workspace, out), 1)
                    printed, saved = json.loads(out.getvalue()), json.loads((workspace / f'{mode}-report.json').read_text())
                    self.assertNotIn('compiler_output', out.getvalue())
                    self.assertNotIn('never referenced', out.getvalue())
                    if mode == 'probe':
                        printed, saved = (one['report']['steps']['dump'] for one in (printed, saved))
                    if error:
                        self.assertEqual((printed['error'], saved['error'], saved['failure_kind']), (error, error, 'compile_error'))
                        self.assertIn('k.cu(9): error: identifier "v" is undefined f(v);', printed['reason'])
                        self.assertEqual(saved['compiler_output'], whole)
                        self.assertIn('never referenced', saved['traceback'])
                    else:
                        self.assertEqual(printed['report']['errors'], [said])
                        self.assertIn('never referenced', saved['report']['compiler_output'][0])
            # The cause that explain found stays before the errors, and in compiler_output NVRTC's errors come first.
            nvrtc = 'NVRTC compilation failed:\n' + output
            result = tool.failure({'tool': 'dump'}, 'compile_error', tool.TVMCompileError(nvrtc), 'line 2: why\n' + nvrtc)
            self.assertEqual(result['error'], 'line 2: why\nNVRTC compilation failed:\n' + said)
            self.assertEqual(result['compiler_output'], ('line 2: why\n' + tool.nvrtc_errors_first(nvrtc))[:4000])

    def test_the_dumps_own_compile_is_shown_by_its_errors(self):
        said = 'nvcc -ptx failed (arch=sm_100a):\nk.cu(9): error: x\n  f(v);'
        text = said + '\nk.cu(1): warning #1-D: w\n'
        module = types.ModuleType('tirx_harness.dump_kernel')
        with self.tool() as tool, mock.patch.dict(sys.modules, {module.__name__: module}), mock.patch.object(Path, 'write_text'):
            tool.compile_kernel = lambda func: None
            for errors, shown in (([text, 'other'], [said, 'other']), (['other'], ['other']), ([], [])):
                module.dump_module = lambda *args, **kwargs: types.SimpleNamespace(ok=False, errors=errors, cuda='c', ptx=None)
                report = tool.dump_report(None, None)
                self.assertEqual((report['errors'], report.get('compiler_output')), (shown, errors if errors != shown else None))

    def test_a_failed_dump_leaves_no_files_of_an_earlier_source(self):
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            workspace, files = Path(directory), ('kernel.cuda', 'kernel.ptx')
            (workspace / 'kernel.py').write_text(GOOD)

            def dump(func, path):
                for name in files:
                    (workspace / name).write_text('code')
                return {'ok': True}

            def refuse(func, path):
                raise tool.TVMCompileError('no code')

            def run(mode):
                out = io.StringIO()
                tool.main([mode, str(workspace / 'kernel.py')], workspace, out)
                result = json.loads(out.getvalue())
                return result['report']['steps']['dump'] if mode == 'probe' else result
            text = ('kernel.cuda and kernel.ptx of an earlier dump: removed when this one started. This dump wrote none.')
            for mode in ('dump', 'probe'):
                tool.dump_report = dump
                self.assertNotIn('dump_files', run(mode))
                self.assertNotIn('dump_files', run('dump'))  # written again
                run('racecheck')
                self.assertTrue(all((workspace / name).exists() for name in files))
                tool.dump_report = refuse
                self.assertEqual(run(mode)['dump_files'], text)
                self.assertFalse(any((workspace / name).exists() for name in files))
                self.assertNotIn('dump_files', run(mode))  # nothing there to remove
                # A dump that wrote its files, which a dump beside it then removed, does not say that it wrote none.
                tool.dump_report = dump
                run('dump')
                tool.dump_report = lambda func, path: (dump(func, path), tool.remove_dump(workspace))[0]
                self.assertNotIn('dump_files', run(mode))

    def test_a_dump_is_named_after_the_file_it_checked(self):
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            workspace = Path(directory)

            def dump(func, path):
                for name in tool.dump_files():
                    (workspace / name).write_text(tool.KERNEL_FILE)
                return {'ok': True}
            tool.dump_report = dump
            for name in ('kernel.py', 'test_sync.py'):
                (workspace / name).write_text(GOOD)
                tool.main(['dump', str(workspace / name)], workspace, io.StringIO())
            texts = {path.name: path.read_text() for path in workspace.iterdir() if path.suffix in ('.cuda', '.ptx')}
            self.assertEqual(texts, {'kernel.cuda': 'kernel.py', 'kernel.ptx': 'kernel.py',
                                     'test_sync.cuda': 'test_sync.py', 'test_sync.ptx': 'test_sync.py'})

    def test_entry_keeps_every_other_rule(self):
        code, printed, _ = self.main(self.TEST_KERNEL.replace(BODY, '    w = getattr\n' + BODY), 'racecheck', '--entry', 'probe')
        self.assertEqual((code, printed['failure_kind']), (1, 'source_contract'))
        self.assertIn('getattr is not accepted in kernel source', printed['error'])

    def test_entry_goes_before_or_after_the_file(self):
        # Python 3.12.3 of the image refused `dump --entry NAME FILE`: five moe_routing episodes lost a turn to it.
        with self.tool() as tool:
            read = lambda *argv: tuple(vars(tool.arguments(argv)).values())  # noqa: E731
            for argv in (('dump', 'a.py', '--entry', 'k'), ('dump', '--entry', 'k', 'a.py'), ('--entry', 'k', 'dump', 'a.py'),
                         ('dump', '--entry=k', 'a.py')):
                self.assertEqual(read(*argv), ('dump', 'a.py', 'k'))
            self.assertEqual(read('probe', '--entry', 'k'), ('probe', '/workspace/kernel.py', 'k'))
            self.assertEqual(read('numsim'), ('numsim', '/workspace/kernel.py', None))
            for argv in ((), ('other',), ('dump', 'a.py', 'b.py'), ('dump', '--other', 'a.py')):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    read(*argv)
                self.assertEqual(caught.exception.code, 2)

    def test_numsim_refuses_entry(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            self.main(self.TEST_KERNEL, 'numsim', '--entry', 'probe')
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("numsim runs the task's own numerical case on the task's buffers", err.getvalue())

    def test_a_refused_entry_names_the_option_in_the_models_command_only(self):
        wrong = GOOD.replace('X: txl.Tensor((2048, 4096), "bfloat16"), ', '')
        for source in (self.TEST_KERNEL, wrong, self.TEST_KERNEL + '\nmxfp8_quantize = 1\n'):
            code, printed, _ = self.main(source, 'racecheck')
            self.assertEqual((code, printed['failure_kind']), (1, 'source_contract'))
            self.assertIn('--entry NAME', printed['next_step'])
            self.assertNotIn('--entry', json.dumps(self.run_check(source)[0]))  # what the CPU gate reports
        for source, argv in ((GOOD.replace(BODY, '    w = getattr\n' + BODY), ()), (GOOD, ('--entry', 'missing'))):
            self.assertNotIn('--entry NAME', self.main(source, 'racecheck', *argv)[1]['next_step'])

    def test_gemm_messages_name_gemm(self):
        source = ('import tirx_kernels.tirx_lite as txl\n\n\n'
                  '@txl.kernel()\ndef gemm(A, B):\n    B[0] = A[0]\n')
        result, plain = self.run_check(source, task='gemm')
        self.assert_same_verdict(result, plain)
        self.assertIn('def gemm(A, B):`: the entry must have 3 parameters and has 2.', result['error'])

    def test_keyword_attribute_parse_error_names_the_keyword_and_its_spelling(self):
        for word, body in (('and', '    txl.ptx.and.b32(v, v, v)\n'),
                           ('global', '    txl.ptx.ld.global.v4.b32(v, X.ptr_to([0, 0]))\n')):
            with self.subTest(word=word):
                source = GOOD.replace(BODY, body + BODY)
                result, plain = self.run_check(source)
                self.assert_same_verdict(result, plain)
                self.assertEqual((result['status'], result['failure_kind']), ('failed', 'source_contract'))
                self.assertIn('invalid syntax', plain['error'])
                line = source.splitlines().index(body.rstrip('\n')) + 1
                self.assertTrue(result['error'].startswith(f'line {line}: `{body.strip()}`: `{word}` is a Python '
                                                           f'keyword'), result['error'])
                self.assertIn(f'trailing underscore (`.{word}_`)', result['error'])
                self.assertIn('txl.ptx["<family>.<modifiers>"]', result['error'])
                self.assertNotIn('traceback', result)

    def test_a_reworded_contract_failure_drops_the_contract_traceback(self):
        source = GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nNW = eval\n')
        result, plain = self.run_check(source)
        self.assert_same_verdict(result, plain)
        self.assertNotIn('traceback', result)
        self.assertIn('Denied builtin: eval', plain['traceback'])
        self.assertNotIn('next_step', result)

    def test_trace_errors_name_the_kernel_line_and_the_dsl_rule(self):
        source, message = self.trace_failure('t[0] = 1\n')
        self.assertTrue(message.startswith("line 6: `t[0] = 1`: 'Var' object does not support item assignment\n"
                                           'Rule: the indexed object is a TIRx Var'), message)
        source, message = self.trace_failure(
            'raise RuntimeError("stmt within If frame should be either in ThenFrame or ElseFrame")\n')
        self.assertTrue(message.startswith('line 6: `raise RuntimeError('), message)
        self.assertIn('Rule: inside `with txl.if_(cond):`', message)
        source, message = self.trace_failure('raise KeyError("no ptx instruction matches these operands")\n')
        self.assertTrue(message.startswith('line 6: '), message)
        self.assertNotIn('Rule:', message)

    def test_a_statement_outside_the_branches_of_an_if_is_named_itself(self):
        # The library's frame, compiled as another file: it raises where the if_ block ends and holds the statements
        # that are in neither branch, one of them emitted by a library helper that the kernel calls.
        library = """
import sys
from types import SimpleNamespace as space
def at(line, name=None):
    return space(source_name=space(name=name or sys._getframe(1).f_code.co_filename), start_line=line)
class If:
    def __init__(self, stmts): self.stmts = [space(loc=loc) for loc in stmts]
    def __enter__(self): pass
    def __exit__(self, *_): raise RuntimeError("stmt within If frame should be either in ThenFrame or ElseFrame")
"""
        head = f'exec(compile({library!r}, "library.py", "exec"))\n'
        kernel = 'with If([{}]):\n    pass\n' + '# a wait\n' * 9
        def explained(stmts):
            source, message = self.trace_failure(head + kernel.format(stmts))
            line = next(i for i, text in enumerate(source.splitlines(), 1) if text.startswith('with If('))
            self.assertTrue(message.startswith(f'line {line}: `with If('), message)
            self.assertIn('Rule: inside `with txl.if_(cond):`', message)
            return message.split('`with txl.else_():` frame.')[1], line
        helper = 'space(callee=at(194, "pipeline.py"), caller=at({0}))'
        said, line = explained(helper.format(10) + ', ' + helper.format(10))
        self.assertEqual(said, ' In the body of this if_ but in neither frame: line 10: `# a wait`.')
        said, line = explained(', '.join(f'at({n})' for n in (9, 10, 11, 12, 13)))
        self.assertEqual(said, ' In the body of this if_ but in neither frame: ' + ', '.join(
            f'line {n}: `# a wait`' for n in (9, 10, 11)) + ' and 2 more.')
        self.assertEqual(explained('at(3, "pipeline.py")')[0], '')  # no line of the kernel: the rule alone

    def test_trace_errors_that_already_name_a_line_or_no_kernel_frame_are_unchanged(self):
        with self.tool() as tool:
            exc = ValueError('Parameter X has a symbolic size in dimension 0')
            self.assertEqual(tool.explain(GOOD, 'mxfp8_quantize', ('X', 'Q'), 'trace_error', exc, path='/k.py'),
                             str(exc))
        source, message = self.trace_failure('raise ValueError("bad operand at line 3")\n')
        self.assertEqual(message, 'bad operand at line 3')

    def test_low_level_ir_contract_failure_states_the_rule(self):
        error = type('LowLevelIRContractError', (ValueError,), {})(
            'low-level IR contract failed with 1 violation(s) across 1 function(s); recorded 0 func_call(s) and '
            '0 address-only load(s)\n- root: buffer_load (TensorLoad, scope=shared.dyn)')
        with self.tool() as tool:
            message = tool.explain(GOOD, 'mxfp8_quantize', ('X', 'Q'), 'trace_error', error, path='/k.py')
        self.assertTrue(message.startswith(str(error)), message)
        self.assertIn('Rule: a txl kernel may not read or write a tensor in global or shared memory', message)

    def test_results_carry_no_next_step_advice(self):
        with self.tool() as tool:
            for result in ({'tool': 'numsim', 'report': {'ok': False}}, {'tool': 'dump', 'report': {'ok': False}},
                           {'tool': 'synccheck', 'report': {'verdict': 'incomplete'}},
                           {'tool': 'synccheck', 'error': 'x', 'failure_kind': 'source_contract'}):
                self.assertEqual(set(tool.diagnostic(result)), {'status', 'stage', 'failure_kind'})
        result, _ = self.run_check(GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nNW = eval\n'))
        self.assertEqual(result['failure_kind'], 'source_contract')
        self.assertNotIn('next_step', result)

    def test_the_printed_result_says_what_to_do_next_and_the_gate_result_does_not(self):
        # fdfd59c5 dropped next_step; the model's own check prints it again (generic, by failure_kind).
        # check() and diagnostic(), which the CPU gate uses, carry none, so its verdicts are unchanged.
        with self.tool() as tool:
            for kind, expected in (('source_contract', tool.NEXT_STEPS['source_contract']),
                                   ('numerical_mismatch', tool.NEXT_STEPS['numerical_mismatch']),
                                   (None, tool.PASSED_STEP)):
                result = tool.with_next_steps({'tool': 'numsim', 'failure_kind': kind, 'status': 's'})
                self.assertEqual(result['next_step'], expected)
            probe = tool.with_next_steps({'tool': 'probe', 'failure_kind': 'checker_findings', 'report': {'steps': {
                'dump': {'tool': 'dump', 'failure_kind': None},
                'synccheck': {'tool': 'synccheck', 'failure_kind': 'checker_findings'}}}})
            self.assertEqual(probe['next_step'], tool.NEXT_STEPS['checker_findings'])
            self.assertEqual(probe['report']['steps']['dump']['next_step'], tool.PASSED_STEP)
            # Kept when the printed result falls back to its small form.
            big = {'tool': 'synccheck', 'status': 'failed', 'stage': 'synccheck', 'failure_kind': 'checker_findings',
                   'source_sha256': 'x', 'next_step': tool.NEXT_STEPS['checker_findings'],
                   'report': {'verdict': 'error', 'findings': [{'message': 'm' * 5000}] * 200}}
            self.assertEqual(tool.bound_result(big, 2000)['next_step'], tool.NEXT_STEPS['checker_findings'])
            for text in (*tool.NEXT_STEPS.values(), tool.PASSED_STEP):
                self.assertNotRegex(text.lower(), r'rmsnorm|silu|gemm|attention|quant|gdn|kda')

    def test_an_access_past_a_buffer_names_the_parameters_of_its_size(self):
        import numpy as np
        error = ('NumSim artifact execution failed: NumSim kernel phase 0 failed: warp 762 failed: out-of-bounds access: buffer '
                 'physical_pointer: pointer byte range [{0}, {1}) exceeds {0} bytes on lane 1')
        inputs = {'Q': np.zeros((4, 8), 'uint16'), 'N': np.zeros(4, 'int32'), 'S': np.zeros(16, 'float32')}
        with self.tool() as tool:
            self.assertEqual(tool.past_parameters(error.format(64, 66), inputs), 'The error records no kernel.py line and no '
                             'buffer name. If the buffer is a parameter, it is one with exactly 64 bytes: Q, S.')
            self.assertIsNone(tool.past_parameters(error.format(65, 66), inputs))
            self.assertIsNone(tool.past_parameters('another error', inputs))

    def test_an_access_outside_a_buffer_fails_the_models_own_numsim(self):
        import numpy as np
        start = 'NumSim artifact execution failed: NumSim kernel phase 0 failed: warp 762 failed: '
        past = start + ('out-of-bounds access: buffer physical_pointer: pointer byte range [1048576, 1048578) exceeds 1048576 bytes '
                        'on lane 1')

        def check(tool, error, own=True, mode='numsim', error_type='outside_memory', op=None, lane=0):
            params = [types.SimpleNamespace(name='Q', dtype='uint8', shape=(1 << 20,))]
            exc = RuntimeError(error)
            exc.finding = {'status': 'error', 'kind': 'oob', 'message': error, 'details': {
                'reason': error.removeprefix(start), 'lane': lane, **({'error_type': error_type} if error_type else {}),
                **({'operation': {'source': {'op_name': op}}} if op else {})}}
            stop = mock.Mock(side_effect=exc)
            quiet = {name: mock.DEFAULT for name in ('validate', 'check_declared', 'check_expression_size', 'note_warnings',
                                                     'note_mbarriers', 'refuse_uncompilable', 'with_target_arch')}
            with tempfile.TemporaryDirectory() as directory, mock.patch.multiple(tool, **quiet), \
                    mock.patch.object(tool, 'bounded_load', return_value=types.SimpleNamespace(params=params)), \
                    mock.patch.object(tool, 'static_shape', lambda param, *_: param.shape), \
                    mock.patch.object(tool, 'storage_dtype', np.dtype), mock.patch.object(tool, 'checked_loop_form', stop), \
                    mock.patch.object(tool, 'WARNINGS', [] if own else None), \
                    mock.patch.dict(sys.modules, {'tirx_harness': mock.MagicMock(), 'tirx_harness.numsim': types.SimpleNamespace(
                        UnsupportedTIRxError=type('Unsupported', (Exception,), {}))}):
                path = Path(directory) / 'kernel.py'
                path.write_text('x = 1\n')
                return tool.check_registry_task(path, mode, {'entry': 'k', 'parameters': ['Q']})
        with self.tool() as tool:
            result = check(tool, past)
            self.assertEqual((result['status'], result['failure_kind'], result['stage']), ('failed', 'out_of_bounds', 'numsim'))
            shown = tool.one_shape(tool.with_where(tool.with_next_steps(tool.with_facts(result, '')), ''))
            self.assertEqual((shown['status'], shown['next_step']), ('failed', tool.NEXT_STEPS['out_of_bounds']))
            self.assertIn('If the buffer is a parameter, it is one with exactly 1048576 bytes: Q.', shown['error'])
            self.assertNotIn('did not reach a verdict', json.dumps(shown))
            probe = {'tool': 'probe', 'status': 'failed', 'stage': 'numsim', 'failure_kind': 'out_of_bounds',
                     'report': {'ok': False, 'steps': {'numsim': result}}}
            probe = tool.one_shape(tool.with_where(tool.with_next_steps(tool.with_facts(probe, '')), ''))
            self.assertEqual(probe['status'], 'failed')
            self.assertNotIn('verdict', json.dumps(probe))
            outside = 'out-of-bounds access: '
            for error in ('buffer K: pointer byte range [96, 100) exceeds 64 bytes on lane 0',
                          'buffer physical_pointer: negative physical pointer byte offset -130304 on lane 0',
                          'shared physical byte range [64, 68) exceeds allocation 64 bytes on lane 0',
                          'remote shared physical byte range [64, 68) exceeds allocation 64 bytes on lane 0',
                          'shared physical byte range [64, 68) exceeds allocation 64 bytes on target CTA 1 lane 0'):
                self.assertEqual(check(tool, start + outside + error)['failure_kind'], 'out_of_bounds')
            # Measured from the array that the access names: proven for a parameter; in shared memory a neighbour can be there.
            elements = 'buffer element 16 (4 bytes) is outside 64 bytes on lane 3', 'negative buffer index -1 on lane 7'
            for error in (*elements,
                          'runtime physical byte range [64, 68) is outside 64 bytes on lane 0',
                          'copy_async source index -4 is negative on lane 0', 'copy_async destination index -4 is negative on lane 0'):
                self.assertEqual(check(tool, start + outside + 'buffer Q: ' + error, error_type='outside_array')['failure_kind'], 'out_of_bounds')
                for buffer in ('', 'buffer physical_pointer: ', 'buffer keys: '):
                    other = check(tool, start + outside + buffer + error, error_type='outside_array')
                    self.assertEqual(other['failure_kind'], 'checker_execution')
                    self.assertTrue(other['error'].endswith('\n' + tool.PERHAPS_SHARED))
                    # A kernel that indexes no shared memory by element, as every txl kernel: a thread's own array.
                    with mock.patch.object(tool, 'indexes_shared', lambda func: False):
                        self.assertEqual(check(tool, start + outside + buffer + error, error_type='outside_array')['failure_kind'],
                                         'out_of_bounds' if error in elements else 'checker_execution')
            for found, expected in (([], False), ([('buffer_load', 'global'), ('func_call', None)], False),
                                    ([('buffer_load', 'global'), ('buffer_store', 'shared.dyn')], True), ([('tile_op', None)], True)):
                report = types.SimpleNamespace(violations=[types.SimpleNamespace(kind=kind, scope=scope) for kind, scope in found])
                ir = types.SimpleNamespace(inspect_low_level_ir=lambda func, report=report: report)
                with mock.patch.dict(sys.modules, {'tirx_kernels': mock.MagicMock(), 'tirx_kernels.tirx_lite': mock.MagicMock(),
                                                   'tirx_kernels.tirx_lite.low_level_ir': ir}):
                    self.assertEqual(tool.indexes_shared(None), expected)
            # Which access this is, the engine does not settle; and what evaluate's checks give stays as it was.
            view = 'out-of-bounds access: pointer byte range [64, 68) is outside tvm_access_ptr range [0, 64) on lane 0'
            shared = ("out-of-bounds access: raw shared address 70000 (lane 0) exceeds allocation or does not name a declared shared-memory "
                      "view: the CTA's shared memory is bytes [0, 64) and the address is 69936 bytes past its end")
            for other in (check(tool, start + view, error_type='outside_declared_range'), check(tool, past, error_type=None),
                          check(tool, past, own=False), check(tool, past, mode='racecheck')):
                self.assertEqual(other['failure_kind'], 'checker_execution')
            # Past the shared memory: the rule of the checkers' findings (past_shared_end), on the facts that numsim's error carries.
            for op, lane, expected in (('tirx.ptx.st', 0, 'out_of_bounds'), ('tirx.ptx.ld', 31, 'out_of_bounds'),
                                       ('tirx.ptx.ldmatrix', 7, 'out_of_bounds'), ('tirx.ptx.ldmatrix', 8, 'checker_execution'),
                                       (None, 0, 'checker_execution')):
                self.assertEqual(check(tool, start + shared, error_type='outside_shared_memory', op=op, lane=lane)['failure_kind'], expected)
            self.assertEqual(check(tool, start + shared, error_type='outside_declared_views', op='tirx.ptx.st')['failure_kind'],
                             'checker_execution')

    def test_the_gate_keeps_what_the_engine_recorded_of_an_error_without_a_report(self):
        exc = RuntimeError('native synccheck artifact execution failed: some error')
        exc.finding = {'status': 'error', 'kind': 'engine_error', 'message': 'some error', 'details': {'reason': 'some error'}}
        numsim = types.SimpleNamespace(UnsupportedTIRxError=type('Unsupported', (Exception,), {}))
        with self.tool() as tool, mock.patch.dict(sys.modules, {'tirx_harness': mock.MagicMock(), 'tirx_harness.numsim': numsim}):
            gate = tool.failure({'tool': 'synccheck'}, 'checker_execution', exc)
            self.assertEqual((gate['failure_kind'], gate['error_finding']), ('checker_execution', exc.finding))
            self.assertEqual(tool.bound_result(gate, 12_000)['error_finding'], exc.finding)
            self.assertEqual(check_record.say(check_record.check_record(gate, check_record.Kernel()), 'engine'),
                             'synccheck stopped with an error: some error')
            with mock.patch.object(tool, 'WARNINGS', []):  # the model's own check says it in `error`
                self.assertNotIn('error_finding', tool.failure({'tool': 'synccheck'}, 'checker_execution', exc))
            del exc.finding
            self.assertNotIn('error_finding', tool.failure({'tool': 'synccheck'}, 'checker_execution', exc))

    def test_the_lines_of_a_tensor_memory_access_are_named(self):
        error = ('NumSim artifact execution failed: NumSim kernel phase 0 failed: warp 16 failed: synchronization error: collective '
                 'tcgen05.access[op=0]@cta[2]#path=[] publication failed: TMEM access columns [24944, 24948) are outside [0, 512)')
        source = 'a = 1  # tcgen05.ld\n_MMA = "tcgen05.mma.x"\ntxl.ptx["tcgen05.cp.y"](\n    b)\ntxl.ptx["tcgen05.alloc.z"](c)\n'
        with self.tool() as tool:
            def shown(error, source):
                return tool.with_facts({'tool': 'numsim', 'failure_kind': 'checker_execution', 'error': error}, source)['error']
            self.assertEqual(shown(error, source), f'{error}\nThe error records no kernel.py line. The kernel names tcgen05 operations '
                             'that access tensor memory at line 2: `_MMA = "tcgen05.mma.x"`; line 3: `txl.ptx["tcgen05.cp.y"](`\n'
                             + tool.INCOMPLETE)
            self.assertIn('` and 2 more\n', shown(error, 'x["tcgen05.ld"]\n' * 8))
            recorded = 'tcgen05.access, position warp 16: TMEM access columns [24944, 24948) are outside [0, 512)'
            self.assertIn('at line 2: `_MMA', shown(recorded, source))  # the form of an error with recorded facts
            for other in ((error, ''), (error.replace('TMEM access columns', 'other'), source),
                          (recorded.replace('access,', 'access at line 9,'), source)):
                self.assertNotIn('records no kernel.py line', shown(*other))

    def test_a_python_operator_on_a_runtime_value_is_named(self):
        message = ('Cannot convert `bz == 0` to a Python bool: its value is only known at runtime, but a Python `if` runs once while '
                   'the program is traced. Use `T.if_(...)` (or a select / predicate) to branch at runtime.')
        said = ("Python's {} in this statement converts `bz == 0` to a Python bool while the program is traced, but its value is "
                'only known at runtime.')
        with self.tool() as tool, tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.py'
            for statement, operators in (
                    ('with if_(a() and True):\n    pass', '`and`'), ('x = f(not a())', '`not`'),
                    ('with if_(a()\n         or not True):\n    pass', '`or` and `not`'),
                    ('if a() and True:\n    pass', None), ('with if_(a()):\n    b = c and d', None),
                    ('for x in f(not a()):\n    b = c and d', '`not`'), ('for x in f(a()):\n    b = c and d', None),
                    ('x = 1 if a() and True else 2', None), ('y = a()', None)):
                source = f'def a():\n    raise ValueError(MESSAGE)\n{statement}\n'
                path.write_text(source)
                try:
                    exec(compile(source, str(path), 'exec'), {'MESSAGE': message, 'if_': None, 'f': None})
                except ValueError as error:
                    # Raised in the kernel file here; TIRx raises it in its own file, called from the statement.
                    with mock.patch.object(tool, 'kernel_frames', lambda exc, path: [(3, '<module>')]):
                        shown = tool.explain_trace(source, error, path)
                with self.subTest(statement):
                    self.assertTrue(shown.endswith(said.format(operators) if operators else message), shown)

    def test_a_misaligned_tensor_is_not_called_no_evidence_of_a_wrong_result(self):
        old = ('NumSim does not yet support all reachable TIRx nodes: buffer:v:byte offset 128132 is not a multiple of the '
               '8-byte element')
        new = ("misaligned tensor: 'v', declared at /workspace/kernel.py:41:1, starts at byte offset 128132 of its storage, "
               'which is not a multiple of the 8-byte element; a GPU access to its elements faults')
        with self.tool() as tool:
            for text in (old, new):
                for result in ({'tool': 'numsim', 'failure_kind': 'checker_unsupported', 'error': text},
                               {'tool': 'racecheck', 'failure_kind': 'checker_unsupported', 'report': {
                                   'verdict': 'incomplete', 'findings': [{'kind': 'analysis_incomplete', 'status': 'incomplete',
                                                                          'message': text}]}}):
                    with self.subTest(text=text[:20], tool=result['tool']):
                        shown = tool.with_next_steps(json.loads(json.dumps(result)))
                        self.assertEqual(shown['next_step'], tool.MISALIGNED_TENSOR_STEP)
                        self.assertEqual(shown['failure_kind'], 'checker_unsupported')
                        probe = tool.with_next_steps({'tool': 'probe', 'failure_kind': 'checker_unsupported', 'report': {
                            'steps': {'dump': {'tool': 'dump', 'status': 'passed', 'failure_kind': None},
                                      result['tool']: {**json.loads(json.dumps(result)), 'status': 'unsupported'}}}})
                        self.assertEqual(probe['next_step'], tool.MISALIGNED_TENSOR_STEP)
                        self.assertEqual(probe['report']['steps'][result['tool']]['next_step'], tool.MISALIGNED_TENSOR_STEP)
            # Any other unsupported form, and the same words in a check that ended in another way, keep their sentence.
            for kind, text in (('checker_unsupported', 'NumSim does not yet support all reachable TIRx nodes: op#5:Call'),
                               ('checker_execution', new)):
                shown = tool.with_next_steps({'tool': 'numsim', 'failure_kind': kind, 'error': text})
                self.assertEqual(shown['next_step'], tool.NEXT_STEPS[kind])

    def test_what_the_simulator_does_not_take_is_the_kernels_error_only_if_the_compiler_refuses_it(self):
        text = 'NumSim does not yet support all reachable TIRx nodes: op#346:tcgen05 dense descriptor D=float32, A=E4M3'
        incomplete = {'verdict': 'incomplete', 'summary': 'synccheck INCOMPLETE (1 findings)', 'findings': [
            {'status': 'incomplete', 'kind': 'analysis_incomplete', 'message': text, 'details': {'reason': 'native_frontend_unsupported'}}]}
        with self.tool() as tool, tempfile.TemporaryDirectory() as directory:  # a probe has compiled the kernel already
            kernel, out = Path(directory) / 'kernel.py', io.StringIO()
            kernel.write_text(GOOD)
            tool.dump_report, tool.compile_kernel = (lambda func, path: {'ok': True}), None
            tool.settle = lambda *args: json.loads(json.dumps(incomplete))
            tool.run_numsim = lambda *args: {'ok': True}
            tool.main(['probe', str(kernel)], workspace=Path(directory), stdout=out)
            shown = json.loads(out.getvalue())
            self.assertEqual((shown['next_step'], shown['report']['steps']['racecheck']['next_step']), (tool.COMPILES_STEP,) * 2)
        for mode in ('synccheck', 'numsim'):
            for refused in (False, True):
                with self.subTest(mode=mode, refused=refused), self.tool() as tool, tempfile.TemporaryDirectory() as directory:
                    kernel, out, compiled = Path(directory) / 'kernel.py', io.StringIO(), []
                    kernel.write_text(GOOD)

                    def compile_kernel(func):
                        compiled.append(func)
                        if refused:
                            raise tool.TVMCompileError('Unrecognized PTX data type E4M3')

                    def stopped(*args, **kwargs):
                        raise sys.modules['tirx_harness.numsim'].UnsupportedTIRxError(text)
                    tool.compile_apart = lambda func, path: compile_kernel(func)
                    tool.settle = lambda *args: json.loads(json.dumps(incomplete))
                    tool.run_numsim = stopped
                    self.assertEqual(tool.main([mode, str(kernel)], workspace=Path(directory), stdout=out), 1)
                    shown = json.loads(out.getvalue())
                    # The grade's fields are those of an unsupported check in both cases.
                    self.assertEqual((shown['status'], shown['failure_kind']), ('no verdict', 'checker_unsupported'))
                    self.assertEqual((len(compiled), 'compiles' in shown), (1, False))
                    self.assertIn(text, out.getvalue())
                    if refused:
                        self.assertTrue(shown['reason'].startswith('The kernel does not compile, whatever the simulator supports: '))
                        self.assertIn('E4M3', shown['reason'])
                        self.assertEqual(shown['next_step'], tool.REFUSED_STEP.format(tool=mode))
                    else:
                        self.assertIn('NumSim does not yet support', shown['reason'])
                        self.assertEqual(shown['next_step'], tool.COMPILES_STEP)

    def test_a_compiler_that_ends_its_process_is_a_compile_error_with_what_it_printed(self):
        sys.modules.setdefault('tirx_harness.dump_kernel', types.SimpleNamespace(dump_module=None))
        self.addCleanup(sys.modules.pop, 'tirx_harness.dump_kernel', None)
        cause = 'A select in the kernel has a condition of type int32.'
        for known, said in ((None, 'The compiler ended with SIGABRT instead of a message. It printed: terminate called'),
                            (cause, 'The compiler ended with SIGABRT instead of a message.\n' + cause)):
            with self.subTest(known=known), self.tool() as tool, tempfile.TemporaryDirectory() as directory, \
                    mock.patch.object(tool.endless_iteration, 'select_cause', lambda func, path: known):
                def compile_kernel(func):
                    os.write(2, b'terminate called\n')
                    os.abort()
                kernel, out = Path(directory) / 'kernel.py', io.StringIO()
                kernel.write_text(GOOD)
                tool.compile_kernel = compile_kernel
                self.assertEqual(tool.main(['dump', str(kernel)], workspace=Path(directory), stdout=out), 1)
                shown = json.loads(out.getvalue())
                self.assertEqual((shown['status'], shown['failure_kind']), ('failed', 'compile_error'), shown)
                self.assertEqual(' '.join(shown['reason'].split()), ' '.join(said.split()))
                # A check that met something the simulator does not take keeps its result, with this answer.
                tool.WARNINGS, tool.COMPILED = [], set()
                result = {'tool': 'racecheck', 'failure_kind': 'checker_unsupported', 'error': 'not supported'}
                spec = {'entry': 'k', 'parameters': ()}
                self.assertEqual(tool.with_compiler_answer(result, 'func', GOOD, spec, kernel), {**result, 'compiles': said})

    def test_a_compile_that_fails_for_want_of_a_file_is_no_answer_about_the_kernel(self):
        result = {'tool': 'racecheck', 'failure_kind': 'checker_unsupported', 'error': 'not supported'}
        with self.tool() as tool:
            for text in ('Cannot find CUDA headers in /usr/local/cuda. Searched in: [].', 'InternalError: std::bad_alloc'):
                def compile_kernel(func):
                    raise tool.TVMCompileError(text)
                tool.WARNINGS, tool.compile_kernel = [], compile_kernel
                self.assertEqual(tool.with_compiler_answer(result, None, GOOD, {'entry': 'k', 'parameters': ()}, 'kernel.py'), result)

    def test_the_compiles_own_process_gives_back_values_and_errors(self):
        with self.tool() as tool:
            tool.WARNINGS, tool.compile_kernel = [], lambda func: func
            self.assertEqual(tool.compile_apart('text', None, len), 4)
            for error, kind in ((tool.TVMCompileError('no'), tool.TVMCompileError), (tool.ModuleRefused('no'), tool.ModuleRefused),
                                (FileNotFoundError('no'), FileNotFoundError), (MemoryError('no'), MemoryError),
                                (tool.CheckerUnsupportedError('no'), RuntimeError)):
                with self.subTest(kind=kind), self.assertRaises(kind) as raised:
                    tool.compile_kernel = mock.Mock(side_effect=error)
                    tool.compile_apart('f', None)
                self.assertEqual((type(raised.exception), str(raised.exception), raised.exception.func), (kind, 'no', 'f'))

    def test_a_limit_or_want_of_memory_ends_the_command_as_before(self):
        import signal
        code = ('import os, resource, sys; resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); sys.path.insert(0, sys.argv[1]); '
                'import endless_iteration as e; e.in_own_process(lambda: ({}))')
        for call, number in (('os.kill(os.getpid(), 9)', signal.SIGKILL), ('os.kill(os.getpid(), 24)', signal.SIGXCPU),
                             ('(os.write(2, b"std::bad_alloc\\n"), os.abort())', signal.SIGABRT)):
            done = subprocess.run([sys.executable, '-c', code.format(call), str(BASE)], capture_output=True, text=True, timeout=60)
            self.assertEqual((done.returncode, 'bad_alloc' in done.stderr), (-number, number == signal.SIGABRT), done.stderr)

    def test_the_gate_does_not_ask_the_compiler_about_an_unsupported_kernel(self):
        with self.tool() as tool:
            tool.compile_apart = None  # a call would fail
            result = {'tool': 'numsim', 'failure_kind': 'checker_unsupported', 'error': 'not supported'}
            self.assertEqual(tool.with_compiler_answer(result, None, GOOD, {}, 'kernel.py'), result)
            tool.WARNINGS = []
            limit = {'tool': 'racecheck', 'failure_kind': 'checker_unsupported', 'report': {'findings': [
                {'kind': 'analysis_incomplete', 'details': {'reason': 'resource_limit'}}]}}
            self.assertEqual(tool.with_compiler_answer(limit, None, GOOD, {}, 'kernel.py'), limit)

    def test_printed_unsupported_results_state_that_they_are_not_a_kernel_defect(self):
        with self.tool() as tool:
            summary = {'tool': 'synccheck', 'status': 'unsupported', 'failure_kind': 'checker_unsupported',
                       'report': {'verdict': 'incomplete', 'summary': 'synccheck INCOMPLETE (1 findings)'}}
            self.assertEqual(tool.with_facts(summary)['report']['summary'],
                             'synccheck INCOMPLETE (1 findings). ' + tool.INCOMPLETE)
            error = {'tool': 'racecheck', 'failure_kind': 'checker_execution', 'error': 'engine failed'}
            self.assertEqual(tool.with_facts(error)['error'], 'engine failed\n' + tool.INCOMPLETE)
            probe = {'tool': 'probe', 'failure_kind': 'checker_unsupported',
                     'report': {'steps': {'synccheck': {'tool': 'synccheck', 'failure_kind': 'checker_unsupported',
                                                        'error': 'Vectorized aliases are unsupported.'}}}}
            shown = tool.with_facts(probe)
            self.assertNotIn('error', shown)
            self.assertTrue(shown['report']['steps']['synccheck']['error'].endswith(tool.INCOMPLETE))
            graded = {'tool': 'racecheck', 'failure_kind': 'checker_findings', 'report': {'summary': 's'}}
            self.assertEqual(tool.with_facts(dict(graded)), graded)
        # One neutral sentence, true for every check that did not finish (an unsupported operation, an
        # engine failure, an unclassified finding, an oob the GPU tests settle).
        self.assertEqual(tool.INCOMPLETE, 'The CPU check did not reach a verdict on this kernel.')
        stopped = {'tool': 'numsim', 'failure_kind': 'checker_execution', 'error': f'st at line 7: null\n{tool.INCOMPLETE}'}
        self.assertEqual(tool.reason_of(stopped), f'st at line 7: null. {tool.INCOMPLETE}')

    def test_dynamic_parameter_shape_is_named_with_the_task_shape(self):
        self.shapes = [[Var()], [8650752]]
        result, plain = self.run_check(GOOD)
        self.assert_same_verdict(result, plain)
        self.assertEqual((result['status'], result['failure_kind']), ('failed', 'trace_error'))
        self.assertIn('Parameter X has a symbolic size in dimension 0 (declared shape (?,), ? = symbolic); '
                      'the task spec gives it the static shape (2048, 4096)', result['error'])
        self.assertNotIn("not 'Var'", result['error'])


# The operation prefix the engine puts before an error an instruction raised.
OPERATION = 'kernel:0/warp:4/seq:211/source:op:1048/loops:[op:5641@1] kind:Call active_mask:0x00000001: '


def engine_error(message, status='error', kind='engine_error', error_type=None):
    return {'status': status, 'id': f'racecheck:{kind}:0e6ee2a097e8428e', 'kind': kind, 'message': message,
            'details': {'kind': kind, 'message': message, **({'error_type': error_type} if error_type else {})}}


class EngineErrorSideTests(HarnessTool):
    """A NumSim engine error whose type proves a defect of the kernel is graded (checker_findings); any other type, and an error
    without one, leaves the kernel ungraded (checker_execution)."""

    def failure_kind(self, *findings, verdict='error'):
        with self.tool() as tool:
            return tool.diagnostic({'tool': 'racecheck', 'report': {'verdict': verdict, 'findings': list(findings)}})['failure_kind']

    def test_invalid_instruction_encodings_are_kernel_defects(self):
        for message in [
                # v12q grouped_fp8_gemm: idesc 0x08400000 has bit 23 (scale type) 0, not UE8M0.
                'warp 6 failed: raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits',
                'warp 30 failed: ' + OPERATION + 'raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits',
                'warp 1 failed: warp 1 failed: raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits',
                'warp 0 failed: raw mxf8f6f4 A format 2 is reserved',
                'warp 0 failed: raw mxf8f6f4 B format 6 is reserved',
                'warp 0 failed: raw mxf8f6f4 B format 7 is reserved',
                'warp 3 failed: ' + OPERATION + 'raw TF32 scale-input-d is outside 0..=15']:
            with self.subTest(message=message):
                self.assertEqual(self.failure_kind(engine_error(message, error_type='invalid_descriptor')), 'checker_findings')

    def test_checker_side_engine_errors_stay_ungraded(self):
        for message in [
                # Valid PTX the engine does not model (base offset, LBO mode, lut::b).
                'warp 0 failed: tcgen05 shared-memory matrix descriptor uses unsupported reserved/base/LBO-mode bits',
                # Each thread's commit is its own (PTX 9.7.18.12.1); the engine models one issuing lane.
                'warp 0 failed: tcgen05.commit requires one issuing lane, got 2',
                'warp 0 failed: tcgen05.mma collector requires exactly one issuing lane',
                # The engine's own N granularity for a transposed B, stricter than Table 48.
                'warp 0 failed: raw mxf8f6f4 cta_group=1 requires M=128 (also M=128 for dense CTA2 K=32) and N in '
                '16..=256 by 16, got M=128, N=8',
                # mapa only computes an address; the rank is checked where it is used.
                'warp 0 failed: mapa CTA rank 2 is outside cluster size 2 on lane 0',
                # Not decided here: the engine checks offsets in its own allocations.
                'warp 0 failed: cp.async source requires 16-byte alignment on lane 1',
                'warp 0 failed: mbarrier transaction count must be in 0..=1048575, got 1048576',
                'warp 0 failed: ' + OPERATION + 'invalid footprint for kernel:0/warp:4/seq:211/source:op:1048/loops:[]/'
                'lane:0: physical footprint contains overlapping spans allocation#1:[0, 16) and allocation#1:[8, 24)',
                'warp 0 failed: raw mxf8f6f4 transpose A requires an 8-bit operand',
                'warp 0 failed: raw mxf8f6f4 K=64 requires SFA/SFB IDs 0 or 2, got 1/0']:
            with self.subTest(message=message):
                self.assertEqual(self.failure_kind(engine_error(message)), 'checker_execution')

    def test_the_text_of_an_error_proves_nothing(self):
        for message, kind in (('raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits', 'engine_error'),
                              ('load requires 4-byte alignment on lane 1', 'engine_error'),
                              ('out-of-bounds access: pointer byte range [525312, 525316) exceeds 524288 bytes on lane 0', 'oob')):
            with self.subTest(message=message):
                self.assertEqual(self.failure_kind(engine_error('warp 0 failed: ' + message, kind=kind)), 'checker_execution')

    def test_every_error_type_has_its_class(self):
        # The types of the engine that the image pins (rl/numsim_finding_kinds.py). A type that the engine adds fails this test
        # after the file is made again, until harness_check.ERROR_TYPES says what it proves.
        types_ = json.loads((Path(__file__).parent / 'testdata/numsim_error_types.json').read_text())
        with self.tool() as tool:
            # scale_copies_differ: of an earlier engine, which no engine gives now; it goes with the next change of the gate's files.
            self.assertEqual(sorted(set(tool.ERROR_TYPES) - {'scale_copies_differ'}), types_)
            self.assertLessEqual(set(tool.ERROR_TYPES.values()), {'proven', 'unproven', 'unfinished'})
            for kind in ('oob', 'engine_error'):
                for error_type, found in tool.ERROR_TYPES.items():
                    finding = engine_error('x', kind=kind, error_type=error_type)
                    finding['details']['operation'] = {'source': {'op_name': 'tirx.ptx.st'}}
                    self.assertEqual(tool.finding_class(finding), found)
                self.assertEqual(tool.finding_class(engine_error('x', kind=kind, error_type='a_new_type')), 'unclassified')
                self.assertEqual(tool.finding_class(engine_error('x', kind=kind)), 'unfinished')
                self.assertNotEqual(tool.finding_class(engine_error('x', kind=kind, status='review', error_type='outside_memory')), 'proven')
        # The access is outside the CTA's whole shared memory: the GPU reports an illegal address (MXFP8 episode 14). Of an
        # operation that only resolves the address, past_shared_end takes it back.
        self.assertEqual(tool.ERROR_TYPES['outside_shared_memory'], 'proven')
        self.assertEqual(tool.ERROR_TYPES['outside_declared_views'], 'unproven')

    def test_only_an_error_level_engine_error_counts(self):
        message = 'warp 6 failed: raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits'
        # The same text under another kind, or not at error level, is not this engine error.
        self.assertEqual(self.failure_kind(engine_error(message, status='review', error_type='invalid_descriptor'),
                                           engine_error('warp 0 failed: engine fault')), 'checker_execution')
        self.assertEqual(self.failure_kind(engine_error(message, kind='native_execution_error')), 'checker_execution')
        self.assertEqual(self.failure_kind(engine_error(message, kind='data_race')), 'checker_findings')

    def test_checker_internal_kinds_stay_ungraded(self):
        # Kinds the checker reports about itself (harness_check.CHECKER_SIDE_KINDS), whatever the message.
        for kind, message in [
                ('native_execution_error', 'native racecheck reported an error without a typed finding'),
                ('execution_error', 'execution error'),
                ('warp_panicked', 'warp 3 panicked while being polled: index out of bounds'),
                ('worker_failed', 'executor worker 2 failed: channel closed'),
                ('native_loop_iteration_limit', 'generated loop exceeded configured native loop iteration budget 1000000'),
                ('duplicate_warp_id', 'duplicate warp task ID 4'),
                ('warp_outside_topology', 'warp task ID 300 is outside launch topology with 256 warps'),
                ('poll_limit', 'executor poll limit 100 exceeded; pending warps: [0]'),
                ('choice_prefix_replay_divergence', 'replay diverged'),
                ('memory_error', 'global-memory error: allocation id space exhausted'),
                ('address_space_error', 'physical address-space error: size overflow')]:
            with self.subTest(kind=kind):
                self.assertEqual(self.failure_kind(engine_error(message, kind=kind)), 'checker_execution')
                # A proven defect beside it still decides.
                race = engine_error('unordered write/read', kind='data_race')
                self.assertEqual(self.failure_kind(engine_error(message, kind=kind), race), 'checker_findings')

    def test_an_incomplete_note_beside_a_typed_fault_does_not_void_it(self):
        # v12j gemm_mlp: synccheck reported an out-of-bounds load and, at incomplete level, analysis_incomplete.
        oob = engine_error('warp 95 failed: out-of-bounds access: pointer byte range [2097152, 2097168) exceeds '
                           '2097152 bytes on lane 28', kind='oob', error_type='outside_memory')
        for kind in ('analysis_incomplete', 'poll_limit', 'native_loop_iteration_limit', 'warp_panicked'):
            with self.subTest(kind=kind):
                note = engine_error('analysis incomplete', status='incomplete', kind=kind)
                self.assertEqual(self.failure_kind(oob, note), 'checker_findings')

    def test_unproven_findings_alone_pass(self):
        # Correct kernels read bytes nothing wrote and discard them (M=128 MMA fed 64 valid rows).
        uninit = engine_error('read of 64 uninitialized bytes', status='review', kind='uninitialized_read')
        alias = engine_error('stale read through a renamed view', status='review', kind='alias_stale_read')
        tmem = engine_error('TMEM lifetime needs review', status='review', kind='tmem_lifetime_review')
        self.assertEqual(self.failure_kind(uninit, alias, tmem, verdict='review'), None)
        # Under an error verdict the check stopped: they prove nothing, and it did not pass.
        self.assertEqual(self.failure_kind(uninit, alias, tmem), 'checker_execution')
        for kind in ('uninitialized_read', 'alias_stale_read', 'tmem_lifetime_review'):
            self.assertEqual(self.failure_kind(engine_error('x', kind=kind)), 'checker_execution')
        self.assertEqual(self.failure_kind(engine_error('x', status='review', kind='data_race'), verdict='review'),
                         None)
        self.assertEqual(self.failure_kind(engine_error('x', status='review', kind='native_advisory_untyped'),
                                           verdict='review'), None)
        self.assertEqual(self.failure_kind(verdict='review'), None)
        # Beside a proven defect they change nothing.
        race = engine_error('unordered write/read', kind='data_race')
        self.assertEqual(self.failure_kind(uninit, race), 'checker_findings')
        # Beside a failure of the checker itself, the check is that failure: not graded.
        self.assertEqual(self.failure_kind(uninit, engine_error('warp 0 failed: engine fault')), 'checker_execution')
        self.assertEqual(self.failure_kind(uninit, engine_error('panic', kind='warp_panicked')), 'checker_execution')
        # An error verdict with no finding at all is the checker's own failure.
        self.assertEqual(self.failure_kind(verdict='error'), 'checker_execution')

    def test_bookkeeping_oob_alone_is_no_verdict(self):
        for message in [
                # Recorded (v12o-v12q engines) and tirx-harness 0f9c751 forms.
                'warp 10 failed: out-of-bounds access: raw shared address 18720 exceeds allocation or does not '
                'name a declared shared-memory view',
                'warp 10 failed: ' + OPERATION + 'out-of-bounds access: raw shared address 18720 (lane 3) exceeds '
                'allocation or does not name a declared shared-memory view: the address is inside the CTA\'s '
                'shared memory (bytes [0, 196608)) but in no declared view; the nearest declared view is bytes '
                '[16384, 18432), 2048 bytes long, and the address is 288 bytes past its end',
                'warp 2 failed: out-of-bounds access: buffer A_smem: raw shared address 0 exceeds allocation or '
                'does not name a declared shared-memory view',
                'warp 10 failed: out-of-bounds access: raw shared address 18720 (lane 3) exceeds allocation or does '
                'not name a declared shared-memory view: the address is inside the CTA\'s shared memory (bytes [0, '
                '196608)) but in no declared view']:
            with self.subTest(message=message):
                self.assertEqual(self.failure_kind(engine_error(message, kind='oob', error_type='outside_declared_views')), 'checker_execution')
                with self.tool() as tool:  # it proves no defect, so the kernel goes on to the GPU tests
                    self.assertEqual(tool.finding_class(engine_error(message, kind='oob', error_type='outside_declared_views')), 'unproven')

    def test_an_address_past_the_shared_memory_is_proven_where_the_operation_uses_it(self):
        # ldmatrix and stmatrix .x1 and .x2 take no address from lanes 8-31 and 16-31.
        # isspacep, a descriptor's encoding and a declaration, whose finding names no operation, access no memory.
        for lane, op, proven in ((0, 'tirx.ptx.st', True), (0, None, False), (0, 'tirx.ptx.isspacep_shared', False),
                                 (0, 'tirx.cuda.tcgen05_encode_matrix_descriptor', False),
                                 (9, 'tirx.ptx_legacy.ldmatrix', False), (7, 'tirx.ptx_legacy.stmatrix', True),
                                 (7, 'tirx.ptx.ldmatrix', True), (31, 'tirx.ptx.ld', True), (8, 'tirx.ptx.cp_async', True),
                                 (8, None, False), (31, 'tirx.ptx.ldmatrix', False), (8, 'tirx.ptx.stmatrix', False),
                                 (None, 'tirx.ptx.ldmatrix', False), (None, 'tirx.ptx.st', True)):
            finding = engine_error('x', kind='oob', error_type='outside_shared_memory')
            finding['details'].update({**({} if lane is None else {'lane': lane}), **({'operation': {'source': {'op_name': op}}} if op else {})})
            with self.subTest(lane=lane, op=op), self.tool() as tool:
                self.assertEqual(tool.finding_class(finding), 'proven' if proven else 'unfinished')
                self.assertEqual(self.failure_kind(finding), 'checker_findings' if proven else 'checker_execution')
        # Facts in no known form prove nothing.
        with self.tool() as tool:
            for operation in (None, {}, {'source': None}, {'source': {'kind': 'TensorLoad'}}):
                finding['details']['operation'] = operation
                self.assertEqual(tool.finding_class(finding), 'unfinished')

    def test_unsettled_oob_did_not_finish(self):
        # A tvm_access_ptr range, whose error cannot tell whether the access also leaves the buffer; and one without a type.
        message = ('warp 5 failed: ' + OPERATION + 'out-of-bounds access: pointer byte range [64, 80) is outside '
                   'tvm_access_ptr range [0, 64) on lane 7')
        for error_type in ('outside_declared_range', None):
            with self.subTest(error_type=error_type):
                oob = engine_error(message, kind='oob', error_type=error_type)
                self.assertEqual(self.failure_kind(oob), 'checker_execution')
                uninit = engine_error('x', status='review', kind='uninitialized_read')
                self.assertEqual(self.failure_kind(uninit, oob), 'checker_execution')
                race = engine_error('unordered write/read', kind='data_race')
                self.assertEqual(self.failure_kind(oob, race), 'checker_findings')

    def test_an_unfinished_finding_beside_unproven_ones_did_not_finish(self):
        uninit = engine_error('read of uninitialized bytes', status='review', kind='uninitialized_read')
        for other in (engine_error('analysis incomplete', status='incomplete', kind='analysis_incomplete'),
                      # racecheck's notice that it dropped findings past its limit
                      engine_error('findings_truncated', status='incomplete', kind='analysis_incomplete'),
                      engine_error('budget', status='review', kind='native_loop_iteration_limit'),
                      engine_error('x', status='incomplete', kind='some_new_incomplete_kind')):
            for verdict in ('error', 'review'):
                with self.subTest(other=other['kind'], status=other['status'], verdict=verdict):
                    self.assertEqual(self.failure_kind(uninit, other, verdict=verdict), 'checker_execution')
        # An error verdict's findings cut short: a dropped one may have been the error. Under a review
        # verdict all of them are review level.
        with self.tool() as tool:
            for report in ({'findings_truncated': True}, {'findings_total': 2}):
                for verdict, kind in (('error', 'checker_execution'), ('review', None)):
                    result = tool.diagnostic({'tool': 'racecheck', 'report': {'verdict': verdict, 'findings': [uninit],
                                                                              **report}})
                    self.assertEqual(result['failure_kind'], kind, (report, verdict))

    def test_an_unclassified_kind_did_not_finish_and_is_recorded(self):
        with self.tool() as tool:
            result = tool.diagnostic({'tool': 'racecheck', 'report': {'verdict': 'error', 'findings': [
                engine_error('x', kind='engine_internal_invariant'),
                engine_error('y', status='review', kind='uninitialized_read')]}})
            self.assertEqual((result['failure_kind'], result['unclassified_finding_kinds']),
                             ('checker_execution', ['engine_internal_invariant']))
            # A proven defect still decides; the unclassified kind is still recorded.
            result = tool.diagnostic({'tool': 'racecheck', 'report': {'verdict': 'error', 'findings': [
                engine_error('x', kind='engine_internal_invariant'), engine_error('race', kind='data_race')]}})
            self.assertEqual((result['failure_kind'], result['unclassified_finding_kinds']),
                             ('checker_findings', ['engine_internal_invariant']))
            # Review level: unproven, not unclassified.
            self.assertNotIn('unclassified_finding_kinds', tool.diagnostic({'tool': 'racecheck', 'report': {
                'verdict': 'review', 'findings': [engine_error('x', status='review', kind='engine_internal_invariant')]}}))

    def test_proven_findings_come_first_and_are_marked(self):
        uninit = engine_error('u', status='review', kind='uninitialized_read')
        race = engine_error('race', kind='data_race')
        report = {'verdict': 'error', 'findings': [uninit, dict(uninit), race]}
        with self.tool() as tool:
            self.assertEqual(tool.diagnostic({'tool': 'racecheck', 'report': report})['failure_kind'], 'checker_findings')
        self.assertEqual([(f['kind'], f.get('proven')) for f in report['findings']],
                         [('data_race', True), ('uninitialized_read', None), ('uninitialized_read', None)])

    def test_hardware_oob_still_rejects(self):
        for message, error_type in [
                ('pointer byte range [525312, 525316) exceeds 524288 bytes on lane 0', 'outside_memory'),
                ('buffer element 32 (4 bytes) is outside 128 bytes on lane 0', 'outside_array'),
                ('negative physical pointer byte offset -130304 on lane 0', 'outside_memory'),
                ("raw shared address 135244 exceeds allocation or does not name a declared shared-memory view: the CTA's shared "
                 'memory is bytes [0, 135244) and the address is the first byte past its end on lane 4', 'outside_shared_memory')]:
            with self.subTest(message=message):
                found = engine_error(f'warp 46 failed: {OPERATION}out-of-bounds access: {message}', kind='oob', error_type=error_type)
                found['details'].update(operation={'source': {'op_name': 'tirx.ptx.ld'}}, lane=4)
                self.assertEqual(self.failure_kind(found), 'checker_findings')

    def test_umbrella_kinds_alone_are_no_verdict(self):
        for kind in ('completion_source_operation_failed', 'completion_source_not_quiescent',
                     'synchronization_collective_publication'):
            with self.subTest(kind=kind):
                self.assertEqual(self.failure_kind(engine_error('completion source failed: ...', kind=kind)),
                                 'checker_execution')
        # Not an umbrella kind, and in no list: unclassified, so the check did not finish.
        self.assertEqual(self.failure_kind(engine_error('x', kind='completion_sourcery')), 'checker_execution')

    def test_every_engine_kind_has_exactly_one_class(self):
        # The kinds of the NumSim engine the image pins (rl/numsim_finding_kinds.py over tirx-harness
        # 0f9c751). A kind the engine adds after a harness bump is in no list: regenerate the file, and
        # this test fails until the kind is placed.
        import json
        import re
        kinds = set(json.loads((Path(__file__).parent / 'testdata/numsim_kinds.json').read_text()))
        # The kinds of a finding's parts (effects, resource limits, analysis scopes), never of a finding.
        parts = {'applied', 'count', 'cluster_barrier', 'mbarrier_arrive', 'mbarrier_arrive_batch',
                 'mbarrier_completion', 'mbarrier_completion_issue', 'mbarrier_wait', 'named_barrier_arrive',
                 'ready', 'registered', 'milliseconds', 'subset', 'full_launch', 'missing_input_bindings',
                 'span', 'sequential', 'bool', 'integer', 'cuda'}
        with self.tool() as tool:
            lists = {'proven': tool.PROVEN_KINDS, 'engine_internal': tool.ENGINE_INTERNAL_KINDS,
                     'review': tool.REVIEW_KINDS,
                     'umbrella': {k for k in kinds if tool.UMBRELLA_KIND.fullmatch(k)},
                     'checker_side': tool.CHECKER_SIDE_KINDS, 'engine_limit': tool.ENGINE_LIMIT_KINDS,
                     'generic': tool.GENERIC_KINDS, 'parts': parts}
            for kind in sorted(kinds):
                with self.subTest(kind=kind):
                    self.assertEqual(len([name for name, members in lists.items() if kind in members]), 1)
            # Every listed kind is one the engine names (checker_side holds Python-side kinds too).
            for name in ('proven', 'engine_internal', 'review', 'engine_limit', 'generic'):
                self.assertLessEqual(set(lists[name]), kinds, name)
            # Kept out of PROVEN_KINDS: the engine's own state and the kinds that are not the kernel's.
            for kind in tool.PROVEN_KINDS:
                self.assertFalse(re.search(r'_unmodeled$|_state_missing$', kind), kind)
            # Every kind of PROVEN_KINDS and ENGINE_INTERNAL_KINDS has its emit site and reason in the table.
            rows = [line.split('\t') for line in
                    (Path(__file__).parent / 'testdata/numsim_kind_classes.tsv').read_text().splitlines()[1:]]
            self.assertTrue(all(len(row) == 4 and row[2] and row[3] for row in rows))
            self.assertEqual({row[0] for row in rows if row[1] == 'proven'}, set(tool.PROVEN_KINDS))
            self.assertEqual({row[0] for row in rows if row[1] == 'engine_internal'}, set(tool.ENGINE_INTERNAL_KINDS))
            # Each class at error level.
            for kind, expected in (('cluster_barrier_early_arrival', 'checker_findings'),
                                   ('setmaxnreg_invalid_count', 'checker_findings'),
                                   ('mbarrier_reinit_without_inval', 'checker_findings'),
                                   ('mbarrier_arrive_before_consumption', 'checker_execution'),
                                   ('mbarrier_arrival_overflow', 'checker_execution'),
                                   ('mbarrier_prior_generation_not_consumed', 'checker_execution'),
                                   ('synchronization_not_a_participant', 'checker_execution'),
                                   ('synchronization_duplicate_arrival', 'checker_execution'),
                                   ('tmem_access_outside_live_allocation', 'checker_findings'),
                                   ('named_barrier_arrival_overflow', 'checker_execution'),
                                   ('tmem_access_range_overflow', 'checker_execution'),
                                   ('synchronization_phase_out_of_order', 'checker_execution'),
                                   ('synchronization_undefined_occurrence', 'checker_execution'),
                                   ('fixed_sync_nonconfluent', 'checker_execution'),
                                   ('tcgen_allocation_unavailable', 'checker_execution'),
                                   ('mbarrier_stale_completion', 'checker_execution'),
                                   ('mbarrier_causal_completion_token_stale', 'checker_execution'),
                                   ('mbarrier_completion_after_generation_complete', 'checker_execution'),
                                   ('mbarrier_invalid_phase', 'checker_execution'),
                                   ('deadlock', 'checker_execution'),
                                   ('setmaxnreg_divergence', 'checker_execution'),
                                   ('value_analysis_incomplete', 'checker_execution'),
                                   ('schedule_dependent_atomic_value', 'checker_execution'),
                                   ('tcgen_lifecycle_state_missing', 'checker_execution'),
                                   ('sync_causality_clock_overflow', 'checker_execution'),
                                   ('physical_race', 'checker_execution'),
                                   ('completion_source_operation_failed', 'checker_execution')):
                with self.subTest(kind=kind):
                    result = tool.diagnostic({'tool': 'racecheck', 'report': {
                        'verdict': 'error', 'findings': [engine_error('x', kind=kind)]}})
                    self.assertEqual(result['failure_kind'], expected)
                    self.assertNotIn('unclassified_finding_kinds', result)

    def test_the_proven_count_survives_every_bound(self):
        race = engine_error('unordered write/read ' + 'x' * 3000, kind='data_race')
        uninit = engine_error('read of uninitialized bytes ' + 'y' * 3000, status='review', kind='uninitialized_read')
        with self.tool() as tool:
            report = {'verdict': 'error', 'findings': [uninit] * 300 + [race] * 200}
            result = {'tool': 'racecheck', 'source_sha256': 'x', 'report': report,
                      'unclassified_finding_kinds': ['engine_internal_invariant']}
            result = {**tool.diagnostic(result), **result}
            self.assertEqual(result['proven_findings_total'], 200)
            for budget in (12_000, 4_000, 1_500):
                with self.subTest(budget=budget):
                    small = tool.bound_result(result, budget)
                    self.assertEqual(small['proven_findings_total'], 200)
                    self.assertEqual(small['failure_kind'], 'checker_findings')

    @unittest.skipUnless(os.environ.get('TIRX_HARNESS_NUMSIM'), 'set TIRX_HARNESS_NUMSIM to a tirx_harness/numsim')
    def test_the_kind_list_is_the_pinned_harness(self):
        import json
        sys.path.insert(0, str(BASE / 'rl'))
        self.addCleanup(sys.path.remove, str(BASE / 'rl'))
        import numsim_finding_kinds
        self.assertEqual(numsim_finding_kinds.finding_kinds(os.environ['TIRX_HARNESS_NUMSIM']),
                         json.loads((Path(__file__).parent / 'testdata/numsim_kinds.json').read_text()))
        self.assertEqual(numsim_finding_kinds.error_types(os.environ['TIRX_HARNESS_NUMSIM']),
                         json.loads((Path(__file__).parent / 'testdata/numsim_error_types.json').read_text()))

    def test_the_harness_counts_the_same_error_types_as_proof(self):
        # tirx_harness.numsim.errors has the list a second time, for its own reports.
        try:
            if root := os.environ.get('TIRX_HARNESS_NUMSIM'):
                errors = load(Path(root) / 'errors.py', 'harness_numsim_errors')
            else:
                errors = importlib.import_module('tirx_harness.numsim.errors')
        except ImportError as error:
            self.skipTest(f'tirx_harness is not importable here ({error}); set TIRX_HARNESS_NUMSIM to a tirx_harness/numsim')
        if not hasattr(errors, '_KERNEL_ERROR_TYPES'):
            self.skipTest('this tirx_harness is older than the types of errors')
        with self.tool() as tool:
            proven = {name for name, found in tool.ERROR_TYPES.items() if found == 'proven'}
        self.assertEqual(proven, set(errors._KERNEL_ERROR_TYPES))
        for name in proven:
            self.assertTrue(errors.is_kernel_error('oob', name) and errors.is_kernel_error('engine_error', name))

    def test_a_finding_without_a_status_is_error_level(self):
        # As the in-image gate tests build them (test_checker_diagnostics): no status field.
        message = ('warp 0 failed: kernel:0/warp:0/seq:4/source:op:98/loops:[] kind:store active_mask:0xffffffff: '
                   'vector store requires 16-byte alignment on lane 1')
        misaligned = {'kind': 'engine_error', 'message': message,
                      'details': {'error_type': 'misaligned_store', 'operation': {'source': {'op_name': 'tirx.ptx.st_vec'}}}}
        with self.tool() as tool:
            for finding in (misaligned, {'kind': 'data_race', 'message': 'race'}):
                result = tool.diagnostic({'tool': 'racecheck', 'report': {'verdict': 'error', 'findings': [finding]}})
                self.assertEqual(result['failure_kind'], 'checker_findings', finding['kind'])
            result = tool.diagnostic({'tool': 'racecheck', 'report': {'verdict': 'error', 'findings': [
                {'kind': 'uninitialized_read', 'message': 'read'}]}})
            self.assertEqual(result['failure_kind'], 'checker_execution')

    def test_typed_kernel_findings_are_still_graded(self):
        for kind in ('ptx_contract_violation', 'warp_collective_divergence', 'invalid_launch',
                     'mbarrier_transaction_over_delivery', 'tma_shared_address_misaligned', 'data_race',
                     'tmem_access_outside_live_allocation', 'mbarrier_use_before_init', 'tcgen_live_allocations_at_exit'):
            with self.subTest(kind=kind):
                self.assertEqual(self.failure_kind(engine_error('defect', kind=kind)), 'checker_findings')

    def test_a_proven_defect_decides_beside_a_checker_side_error(self):
        kernel = engine_error('warp 6 failed: raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits',
                              error_type='invalid_descriptor')
        checker = engine_error('warp 7 failed: tcgen05.commit requires one issuing lane, got 2')
        self.assertEqual(self.failure_kind(checker, kernel), 'checker_findings')
        self.assertEqual(self.failure_kind(checker, checker), 'checker_execution')

    def test_unsupported_and_other_verdicts_are_unchanged(self):
        message = 'warp 6 failed: raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits'
        self.assertEqual(self.failure_kind(engine_error(message, status='incomplete', error_type='invalid_descriptor'), verdict='incomplete'),
                         'checker_unsupported')
        with self.tool() as tool:
            self.assertEqual(tool.diagnostic({'tool': 'racecheck', 'error': message})['failure_kind'], 'checker_execution')



KERNEL_SOURCE = '@kernel\ndef k(A, B):\n    a = 1\n    b = 2\n    c = a + b\n'


def located(op_id, line, kind='Call', kernel=0):
    return {'kernel_index': kernel, 'source_op_id': op_id, 'loop_frames': [],
            'source': {'source_op_id': op_id, 'kind': kind, 'op_name': 'tirx.ptx.st', 'source_text': 'T.ptx.st(...)',
                       'source_span': {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': line}}}


def anchored(message, kind='engine_error', status='error', line=1):
    return {'status': status, 'kind': kind, 'message': message,
            'details': {'kind': kind, 'message': message, 'source_anchor': {
                'scope': 'kernel', 'kernel_index': 0, 'source_text': 'kernel k',
                'source_span': {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': line}}}}


class WhereAndStopTests(HarnessTool):
    """The model's own check: where each finding is (with_where), where a check that did not finish
    stopped (engine_stop), and what a passed check's findings are. The gate's verdicts are unchanged."""

    def where(self, finding, *others):
        kernel = check_record.Kernel(KERNEL_SOURCE)
        operations = check_record.operation_lines([finding, *others], kernel)
        return check_record.say(check_record.finding_record(finding, kernel, operations), 'where')

    def test_a_finding_with_its_operations_spans_names_their_lines(self):
        race = {'status': 'error', 'kind': 'data_race', 'message': 'race',
                'details': {'prior': {'access_kind': 'write', 'operation': located(585, 3)},
                            'current': {'access_kind': 'read', 'operation': located(670, 5)}}}
        self.assertEqual(self.where(race), 'write at kernel.py:3 `a = 1` / read at kernel.py:5 `c = a + b`')

    def test_an_operation_named_only_by_id_takes_the_line_another_finding_records(self):
        race = {'status': 'error', 'kind': 'data_race', 'message': 'race',
                'details': {'current': {'access_kind': 'read', 'operation': located(10638, 4)}}}
        overflow = {'status': 'error', 'kind': 'mbarrier_arrival_overflow',
                    'message': 'mbarrier generation 0 received 2 arrivals, expected 1 at '
                               'kernel:0/warp:16/seq:35/source:op:10638/loops:[]',
                    'details': {'operation': {'kernel_index': 0, 'source_op_id': 10638, 'loop_frames': []}}}
        self.assertEqual(self.where(overflow, race), 'kernel.py:4 `b = 2`')
        engine = anchored('warp 3 failed: kernel:0/warp:3/seq:9/source:op:10638/loops:[] kind:store '
                          'active_mask:0xffffffff: mapa CTA rank is outside the active cluster')
        self.assertEqual(self.where(engine, race), 'write at kernel.py:4 `b = 2`')
        # Without another finding recording it, the operation has no line.
        self.assertEqual(self.where(overflow), 'no kernel.py line recorded for the operation')

    def test_without_a_line_it_says_what_is_known(self):
        uninitialized = anchored('shared memory read [32224, 32224+4) from allocation#6 includes uninitialized byte '
                                 '32224, which nothing has written; the simulator used 0x41 for each such byte', 'uninitialized_read', 'review')
        self.assertEqual(self.where(uninitialized),
                         'no kernel.py line recorded for the operation; the finding is attributed to the whole kernel '
                         '(kernel.py:1 `@kernel`), not to one statement')
        element = {'status': 'error', 'kind': 'oob', 'message': 'out-of-bounds access',
                   'details': {'operation': {'source_op_id': 7, 'source': {
                       'source_op_id': 7, 'kind': 'TensorLoad', 'source_text': 'v[129]', 'source_span': None}}}}
        self.assertEqual(self.where(element), 'no kernel.py line recorded for the operation; its TIR form: `v[129]` (an element read)')

    def test_an_anchor_of_an_operation_is_its_line(self):
        # Blockwise FP8 (best start), episode 16: evaluate named line 85, the model's own check no line.
        message = 'NumSim does not yet support all reachable TIRx nodes: op#268:buffer:v:has no declared physical view'
        anchor = {'scope': 'operation', 'kernel_index': 0, 'source_text': message, 'source_span': located(1, 4)['source']['source_span']}
        finding = {'status': 'incomplete', 'kind': 'analysis_incomplete', 'message': message, 'details': {
            'kind': 'analysis_incomplete', 'reason': 'native_frontend_unsupported', 'source_anchor': anchor}}
        self.assertEqual(self.where(finding), 'kernel.py:4 `b = 2`')
        # The line of an operation that the finding records itself comes first, and an anchor without a line adds none.
        finding['details']['operation'] = located(585, 3)
        self.assertEqual(self.where(finding), 'kernel.py:3 `a = 1`')
        del finding['details']['operation']
        anchor['source_span'] = None
        self.assertEqual(self.where(finding), 'no kernel.py line recorded for the operation')

    def test_ids_are_per_kernel(self):
        # The same source_op_id in another kernel of the module is another operation: never its line.
        other = {'status': 'error', 'kind': 'data_race', 'message': 'race',
                 'details': {'current': {'access_kind': 'read', 'operation': located(10638, 4, kernel=1)}}}
        overflow = {'status': 'error', 'kind': 'mbarrier_arrival_overflow',
                    'message': 'mbarrier generation 0 received 2 arrivals, expected 1 at '
                               'kernel:0/warp:16/seq:35/source:op:10638/loops:[]',
                    'details': {'operation': {'kernel_index': 0, 'source_op_id': 10638}}}
        self.assertEqual(self.where(overflow, other), 'no kernel.py line recorded for the operation')
        self.assertEqual(check_record.operation_lines([other], check_record.Kernel()), {(1, 10638): (4,)})
        # Its message names kernel 1: then the line of kernel 1's operation.
        overflow['message'] = overflow['message'].replace('kernel:0/', 'kernel:1/')
        overflow['details'] = {}
        self.assertEqual(self.where(overflow, other), 'kernel.py:4 `b = 2`')
        # An id whose kernel is not known is not looked up.
        overflow['details'] = {'operation': {'source_op_id': 10638}}
        overflow['message'] = 'source:op:10638'
        self.assertEqual(self.where(overflow, other), 'no kernel.py line recorded for the operation')

    def test_an_engine_stop_says_where_and_what_the_checker_reported(self):
        rule = 'warp 1 failed: ' + OPERATION + 'mapa CTA rank is outside the active cluster'
        race = {'status': 'error', 'kind': 'data_race', 'message': 'r',
                'details': {'current': {'access_kind': 'read', 'operation': located(1048, 5)}}}
        with self.tool() as tool:
            def engine(*findings):
                result = {'tool': 'racecheck', 'failure_kind': 'checker_execution', 'report': {'findings': list(findings)}}
                return tool.say(tool.stop_record(result, KERNEL_SOURCE), 'engine')
            stop = engine(anchored(rule), race)
            self.assertEqual(stop, 'racecheck stopped with an error: line 5: mapa CTA rank is outside the active cluster')
            # Legal PTX the engine does not model is stated as the checker's report, never as a rule. No part is known.
            self.assertEqual(engine(anchored('warp 0 failed: tcgen05.commit requires one issuing lane, got 2')),
                             'racecheck stopped with an error: tcgen05.commit requires one issuing lane, got 2')
            # A proven engine error (checker_findings) or a check without one: nothing.
            proven = anchored('warp 6 failed: raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits')
            proven['details']['error_type'] = 'invalid_descriptor'
            self.assertIsNone(engine(proven))
            result = {'tool': 'racecheck', 'failure_kind': 'checker_execution',
                      'report': {'verdict': 'error', 'summary': 'racecheck ERROR', 'findings': [anchored(rule), race]}}
            self.assertEqual(tool.with_facts(result, KERNEL_SOURCE)['report']['summary'],
                             'racecheck ERROR. ' + stop + '\n' + tool.INCOMPLETE)
            for text in (stop, check_record.ENGINE_STOP):
                for word in ('breaks', 'rule', 'defect', 'not a', 'limit'):
                    self.assertNotIn(word, text)
            # The class of every such kind is unchanged: the check did not finish.
            for message in (rule, 'warp 0 failed: tcgen05.commit requires one issuing lane, got 2'):
                self.assertEqual(tool.diagnostic({'tool': 'racecheck', 'report': {
                    'verdict': 'error', 'findings': [anchored(message)]}})['failure_kind'], 'checker_execution')

    def test_a_passed_check_with_findings_says_what_they_are(self):
        with self.tool() as tool:
            review = {'tool': 'synccheck', 'failure_kind': None, 'status': 'passed',
                      'report': {'verdict': 'review', 'findings': [anchored('m', 'uninitialized_read', 'review')]}}
            self.assertEqual(tool.with_next_steps(review)['next_step'], tool.PASSED_WITH_FINDINGS_STEP)
            clean = {'tool': 'synccheck', 'failure_kind': None, 'status': 'passed', 'report': {'verdict': 'clean'}}
            self.assertEqual(tool.with_next_steps(clean)['next_step'], tool.PASSED_STEP)
            text = tool.PASSED_WITH_FINDINGS_STEP.lower()
            for word in ('reward', 'grade', 'score', 'cost'):
                self.assertNotIn(word, text)

    def test_the_printed_findings_carry_where(self):
        race = {'status': 'error', 'kind': 'data_race', 'message': 'race',
                'details': {'prior': {'access_kind': 'write', 'operation': located(585, 3)}}}

        checked = {'sha': hashlib.sha256(KERNEL_SOURCE.encode()).hexdigest()}

        def check(path, mode):
            return {'source_sha256': checked['sha'], 'tool': mode, 'status': 'failed', 'stage': mode,
                    'failure_kind': 'checker_findings', 'report': {'verdict': 'error', 'findings': [race]}}
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            tool.check = check
            workspace = Path(directory)
            (workspace / 'kernel.py').write_text(KERNEL_SOURCE)
            out = io.StringIO()
            tool.main(['racecheck', str(workspace / 'kernel.py')], workspace, out)
            saved = json.loads((workspace / 'racecheck-report.json').read_text())
        printed = json.loads(out.getvalue())
        for shown in (printed, saved):
            finding = shown['report']['findings'][0]
            self.assertEqual(list(finding)[:3], ['status', 'kind', 'where'])
            self.assertEqual(finding['where'], 'write at kernel.py:3 `a = 1`')
            self.assertEqual(finding['details'], race['details'])
        # kernel.py changed after the check: its lines are named without their (new) text.
        checked['sha'] = 'other bytes'
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            tool.check = check
            workspace = Path(directory)
            (workspace / 'kernel.py').write_text(KERNEL_SOURCE)
            out = io.StringIO()
            tool.main(['racecheck', str(workspace / 'kernel.py')], workspace, out)
        self.assertEqual(json.loads(out.getvalue())['report']['findings'][0]['where'], 'write at kernel.py:3')

    def test_a_check_of_another_file_names_that_file(self):
        # SwiGLU episode 9 checked kernel2.py: its wait had no line, and it changed another barrier.
        def at(op_id, line):
            op = located(op_id, line)
            op['source']['source_span']['source_name'] = 'kernel2.py'
            return op
        exit_wait = {'status': 'error', 'kind': 'mbarrier_invalid_phase', 'message':
                     'mbarrier wait phase for PhysicalBarrierId { allocation_id: 0, byte_offset: 32, '
                     'target_global_cta_id: 0 } must be 0 or 1, got 2', 'details': {'operation': at(717, 4)}}
        race = {'status': 'error', 'kind': 'data_race', 'message': 'race: open("kernel.py") /workspace/kernel.py:9',
                'details': {'prior': {'access_kind': 'write', 'operation': at(585, 3)}}}
        nowhere = {'status': 'error', 'kind': 'data_race', 'message': 'race', 'details': {}}

        def run(finding, name, kind):
            def check(path, mode):
                tool.WARNINGS.append('kernel.py:4: a warning')
                return {'source_sha256': hashlib.sha256(KERNEL_SOURCE.encode()).hexdigest(), 'tool': mode, 'status': 'failed',
                        'stage': mode, 'failure_kind': kind, 'report': {'verdict': 'error', 'findings': [finding]}}
            with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
                tool.check, workspace, out = check, Path(directory), io.StringIO()
                (workspace / name).write_text(KERNEL_SOURCE)
                tool.main(['synccheck', str(workspace / name)], workspace, out)
                return json.loads(out.getvalue())
        # The library has a pipeline.py too: only the span with the path of the checked file is the kernel's.
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            tool.KERNEL_FILE, tool.KERNEL_PATH = 'pipeline.py', os.path.realpath(directory) + '/pipeline.py'
            spans = [{'kind': 'span', 'source_name': name, 'line': line} for name, line in (
                (tool.KERNEL_PATH, 133), ('/opt/venv/lib/python3.12/site-packages/tvm_tirx/backend/cuda/lang/pipeline.py', 194))]
            self.assertEqual(tool.checked_kernel('').chain({'kind': 'sequential', 'spans': spans}), (133,))
        shown = run(race, 'kernel2.py', 'checker_findings')
        self.assertEqual(shown['report']['findings'][0]['where'], 'write at kernel2.py:3 `a = 1`')
        self.assertEqual(shown['report']['findings'][0]['message'], race['message'])
        self.assertIn('kernel2.py:3', shown['reason'])
        self.assertEqual(shown['warnings'], ['kernel2.py:4: a warning'])
        shown = run(exit_wait, 'kernel2.py', 'checker_execution')
        self.assertIn('kernel2.py:4 `b = 2`', shown['next_step'])
        self.assertNotIn('kernel.py', shown['next_step'])
        self.assertEqual(run(nowhere, 'kernel2.py', 'checker_findings')['report']['findings'][0]['where'],
                         'no kernel2.py line recorded for the operation')
        # A line of another file than the checked one is still not a line of the kernel.
        self.assertEqual(run(race, 'kernel.py', 'checker_findings')['report']['findings'][0]['where'],
                         'no kernel.py line recorded for the operation; its TIR form: `T.ptx.st(...)` (a call of ptx.st)')

    def test_a_helper_statement_names_its_caller(self):
        op = located(585, 4)
        op['source']['source_span'] = {'kind': 'sequential', 'spans': [
            {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': 5},
            {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': 3}]}
        race = {'status': 'error', 'kind': 'data_race', 'message': 'race',
                'details': {'prior': {'access_kind': 'write', 'operation': op}}}
        self.assertEqual(self.where(race), 'write at kernel.py:3 `a = 1` (called from kernel.py:5)')
        # Looked up by id, with the role of the record that names it.
        named = {'status': 'error', 'kind': 'oob', 'message': 'kernel:0/warp:1/seq:2/source:op:585/loops:[] kind:load',
                 'details': {'current': {'access_kind': 'write', 'operation': {'kernel_index': 0, 'source_op_id': 585}}}}
        self.assertEqual(self.where(named, race), 'write at kernel.py:3 `a = 1` (called from kernel.py:5)')


class ContractTests(unittest.TestCase):
    """The source contract itself (pure ast): what it accepts, and every violation of a file at once."""

    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.inline = load(BASE / 'exploration_contract.py', 'exploration_contract')
        patcher = mock.patch.dict(sys.modules, {'exploration_contract': self.inline})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.factory = load(BASE / 'factory_contract.py', 'factory_contract')

    def validate(self, source):
        return self.factory.validate(source, entry='mxfp8_quantize', parameters=('X', 'Q'))

    def refused(self, source):
        with self.assertRaises(ValueError) as caught:
            self.validate(source)
        return caught.exception

    def test_module_level_code_is_accepted(self):
        for constants in ('MB = 128\nGRID_M = 16384 // MB\n', 'SW = txl.SwizzleMode.SWIZZLE_128B_ATOM\n',
                          'X = float(1)\n', 'X = [i for i in range(2)]\n', 'if ROWS > 1:\n    ROWS = 1\n',
                          'M, N = 1, 2\n'):
            with self.subTest(constants=constants):
                self.validate(GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\n' + constants))
        self.assertEqual(str(self.refused(GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nX = txl.SwizzleMode._x\n'))),
                         'Unsupported attribute: _x')

    def test_any_method_in_both_forms(self):
        body = ('    pool = txl.smem_pool()\n    o = pool.offset_of(v)\n    w = Q.astype("int32")\n'
                '    xs = []\n    xs.append(v)\n    roles = txl.specialize()\n    g = roles.warpgroup("w", warps=[0])\n')
        self.validate(GOOD.replace(BODY, body + BODY))
        factory = ('import tirx_kernels.tirx_lite as txl\n\n\ndef make():\n    @txl.kernel()\n'
                   '    def kernel(X, Q):\n' + body.replace('    ', '        ') + '        Q[0] = v\n'
                   '    return kernel\n\n\nmxfp8_quantize = make()\n')
        self.validate(factory)

    def test_every_violation_is_reported_with_its_line(self):
        source = GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nX2 = eval\n').replace(
            BODY, '    w = getattr\n    X[0, 0] = v\n' + BODY)
        caught = self.refused(source)
        self.assertEqual(sorted((v.line, str(v)) for v in caught.violations), [
            (4, 'Denied builtin: eval'), (15, 'Denied builtin: getattr'), (16, 'Cannot write an input: X')])
        # A single violation is raised as before: its message alone.
        self.assertEqual(str(self.refused(GOOD.replace(BODY, '    w = getattr\n' + BODY))), 'Denied builtin: getattr')

    def test_lines_are_those_of_the_original_file_with_all(self):
        source = '__all__ = ["mxfp8_quantize"]\n' + GOOD.replace(BODY, '    X[0, 0] = v\n' + BODY)
        self.assertEqual([(v.line, str(v)) for v in self.refused(source).violations], [(15, 'Cannot write an input: X')])


class ExplainedContractTests(HarnessTool):
    """explain() of several violations, a missing export, an undefined name, and the trace-time
    rewording of txl.ptx rejections and missing DSL names."""

    def explain(self, source):
        with self.tool() as tool:
            try:
                tool.validate(source, entry='mxfp8_quantize', parameters=('X', 'Q'))
            except Exception as exc:
                return tool.explain(source, 'mxfp8_quantize', ('X', 'Q'), 'source_contract', exc)
        raise AssertionError('accepted')

    # A kernel for each rule of the contract; no_entry is only exploration_contract.validate's own, as
    # factory_contract.validate takes a file without a def of the entry for a factory.
    FACTORY = ('import tirx_kernels.tirx_lite as txl\n\n\ndef make():\n    def kernel(X, Q):\n        Q[0] = X[0]\n'
               '    return txl.kernel()(kernel)\n\n\nmxfp8_quantize = make()\n')
    PARAMETERS = 'X: txl.Tensor((2048, 4096), "bfloat16"), Q: txl.Tensor((8650752,), "uint8")'
    LINES = {  # a line in the kernel that breaks the rule
        'import': 'import os',
        'private_name': '__w = v',
        'private_attribute': 'w = v._data',
        'import_assignment': 'txl.max = v',
        'input_write': 'X[0, 0] = v',
        'denied_name': 'w = T.Call',
        'denied_tensor_map': 'txl.call_packed("runtime.cuTensorMapEncodeTiled", v)',
        'denied_host_route': 'w = txl.ring.os',
        'denied_builtin': 'w = eval',
        'denied_ptx_getattr': 'w = getattr(txl.ptx, "add")',
        'denied_introspection': 'w = v.gi_frame',
        'denied_parser_name': 'w = T.macro(lambda: 0)\n    @T.macro\n    def m():\n        return tvm',
        'denied_exception': 'raise SystemExit',
        'denied_class_pattern': 'match v:\n        case int():\n            pass',
        'denied_launch_stream': 'f(stream=0)',
        'denied_launch_options': 'txl.LaunchConfig(**v)'}
    BROKEN = {
        'source_size': GOOD + '#' * 100000,
        'all_names': '__all__ = 3\n' + GOOD,
        'no_entry': 'x = 1\n',
        'entry_twice': GOOD + '\n\ndef mxfp8_quantize():\n    pass\n',
        'no_export': FACTORY.replace('mxfp8_quantize =', 'other ='),
        'export_value': FACTORY.replace('= make()', '= 3'),
        'export_twice': FACTORY + 'mxfp8_quantize = make()\n',
        'no_function': 'mxfp8_quantize = make()\n',
        'import_name': FACTORY.replace('make', 'math'),
        'parameter_kinds': GOOD.replace(PARAMETERS, 'X, *Q'),
        'parameter_count': GOOD.replace(PARAMETERS, 'X'),
        'parameter_order': GOOD.replace(PARAMETERS, 'Q, X'),
        'decorator': GOOD.replace(ENTRY, 'def mxfp8_quantize('),
        'factory_import': 'import os\n' + FACTORY,
        'factory_private_attribute': FACTORY.replace('X[0]', 'X._data'),
        'tensor_map_call': FACTORY.replace('X[0]', 'txl.call_packed'),
        'tensor_map_only': FACTORY.replace('X[0]', 'txl.call_packed("other", X)'),
        **{rule: GOOD.replace(BODY, f'    {line}\n' + BODY) for rule, line in LINES.items()}}

    def test_every_rule_has_a_row_and_every_row_a_rule(self):
        """The rules that the sources record, the rows of the table and the kernels above are the same, and each row's
        texts are complete: explain falls back to the bare message when a field is missing."""
        recorded = set()
        for name in ('exploration_contract.py', 'factory_contract.py', 'run_kernel.py'):
            for call in ast.walk(ast.parse((BASE / name).read_text())):
                if isinstance(call, ast.Call) and getattr(call.func, 'id', None) == 'Violation':
                    rule = call.args[0]
                    for branch in (rule.body, rule.orelse) if isinstance(rule, ast.IfExp) else (rule,):
                        self.assertIsInstance(branch, ast.Constant, ast.unparse(call))
                        recorded.add(branch.value)
        with self.tool() as tool:
            import exploration_contract
            self.assertEqual(recorded, set(exploration_contract.RULES))
            self.assertEqual(set(self.BROKEN), set(exploration_contract.RULES))
            self.assertLessEqual(tool.ENTRY_RULES, set(exploration_contract.RULES))
            for rule, source in self.BROKEN.items():
                validate = exploration_contract.validate if rule == 'no_entry' else tool.validate
                with self.subTest(rule=rule):
                    with self.assertRaises(exploration_contract.ContractViolations) as caught:
                        validate(source, entry='mxfp8_quantize', parameters=('X', 'Q'))
                    violation, = [v for v in caught.exception.violations if v.rule == rule]
                    text = tool.explain_violations(source, 'mxfp8_quantize', ('X', 'Q'), [violation])
                    self.assertEqual(text.startswith(f'line {violation.line}: `'), violation.node is not None)
                    self.assertNotRegex(text, r'\{(?!op\})')

    def test_the_factory_form_refuses_each_line_too(self):
        """Each line above, in the kernel of a factory file, breaks the same rule or the factory form's own."""
        own = {'import': 'factory_import', 'private_attribute': 'factory_private_attribute'}
        with self.tool() as tool:
            import exploration_contract
            for rule, line in self.LINES.items():
                source = self.FACTORY.replace('        Q[0]', '        ' + line.replace('\n', '\n    ') + '\n        Q[0]')
                with self.subTest(rule=rule):
                    # The one call that only this form accepts, and a write that here the task's own check of the
                    # inputs finds.
                    if rule in ('denied_tensor_map', 'input_write'):
                        tool.validate(source, entry='mxfp8_quantize', parameters=('X', 'Q'))
                        continue
                    with self.assertRaises(exploration_contract.ContractViolations) as caught:
                        tool.validate(source, entry='mxfp8_quantize', parameters=('X', 'Q'))
                    self.assertIn(own.get(rule, rule), [v.rule for v in caught.exception.violations])
            with self.assertRaises(exploration_contract.ContractViolations) as caught:
                tool.validate(self.FACTORY + '#' * 100000, entry='mxfp8_quantize', parameters=('X', 'Q'))
            self.assertEqual([v.rule for v in caught.exception.violations], ['source_size'])

    def test_library_paths_pass_and_a_host_route_is_named(self):
        with self.tool() as tool:
            tool.validate(GOOD.replace(BODY, '    st = txl.ring.RingState\n    ad = T.op.address_of\n' + BODY),
                          entry='mxfp8_quantize', parameters=('X', 'Q'))
        text = self.explain(GOOD.replace(BODY, '    w = txl.ring.os\n' + BODY))
        self.assertIn('attribute .os is refused wherever it is read; rename this attribute.', text)

    def test_several_violations_are_listed_once_each_in_line_order(self):
        # Nine refusals of one rule, then one of another: the first eight, the other rule, and the count left.
        source = GOOD.replace(BODY, '    w = getattr\n' * 9 + '    X[0, 0] = v\n' + BODY)
        lines = self.explain(source).split('\n')
        self.assertEqual(len(lines), 10)
        self.assertTrue(lines[0].startswith('line 14: `w = getattr`: getattr is not accepted in kernel source'), lines[0])
        self.assertTrue(lines[0].endswith(' (10 source-rule violations in the file; each is listed on its own line)'))
        self.assertEqual(lines[1], 'line 15: `w = getattr`: getattr is not accepted in kernel source: it reaches '
                                   'dynamic code, files, reflection or the host process.')
        self.assertTrue(lines[8].startswith('line 23: `X[0, 0] = v`: X is an input'), lines[8])
        self.assertEqual(lines[9], '... and 1 more.')

    def test_an_undefined_name_is_named(self):
        # A name the file does not define is the trace's to report; a denied builtin is the contract's.
        with self.tool() as tool:
            tool.validate(GOOD.replace(BODY, '    helper2(v)\n' + BODY), entry='mxfp8_quantize', parameters=('X', 'Q'))
        self.assertIn('getattr is not accepted in kernel source',
                      self.explain(GOOD.replace(BODY, '    getattr(v, "x")\n' + BODY)))

    def test_a_factory_only_construct_names_its_form(self):
        with self.tool() as tool:
            tool.validate(GOOD.replace(BODY, '    w = list(v)\n' + BODY), entry='mxfp8_quantize', parameters=('X', 'Q'))
        text = self.explain(GOOD.replace(BODY, '    T.call_packed("runtime.cuTensorMapEncodeTiled", v)\n' + BODY))
        self.assertIn('call_packed is not accepted in kernel source: it builds a host call', text)
        self.assertIn('is accepted only in the factory form, called through T or txl itself. In the inline form use txl.cu_tensor_map_encode_tiled(', text)
        self.assertNotIn('cu_tensor_map_encode_tiled', self.explain(GOOD.replace(
            BODY, '    T.call_packed("other", v)\n' + BODY)))

    def test_a_refused_spelling_names_the_accepted_one(self):
        spelling = 'txl.ptx[f"redux_sync.{op}.s32"](...)'
        for call in ('getattr(txl.ptx.redux_sync, op)', 'getattr(txl.ptx, op)', 'getattr(ptx, op)'):
            body = f'    op = "max"\n    ptx = txl.ptx\n    {call}(v)\n'
            self.assertIn(spelling, self.explain(GOOD.replace(BODY, body + BODY)), call)
        self.assertNotIn('txl.ptx[', self.explain(GOOD.replace(BODY, '    getattr(v, "x")\n' + BODY)))

    def test_a_refused_tirx_import_names_only_spellings_that_exist(self):
        names = {'T.max', 'txl.max', 'T.cast'}  # div is in neither, as in the installed libraries

        def explain(source, existing=lambda: names):
            with self.tool() as tool:
                tool.live_dsl_names = existing
                try:
                    tool.validate(source, entry='mxfp8_quantize', parameters=('X', 'Q'))
                except ValueError as exc:
                    return tool.explain(source, 'mxfp8_quantize', ('X', 'Q'), 'source_contract', exc)
        factory = 'import tirx_kernels.tirx_lite as txl\n\n\ndef make():\n    return 0\n\n\nmxfp8_quantize = make()\n'
        for line, use in (('from tvm_tirx import tirx', 'tirx.{}'), ('from tvm_tirx import tirx as ir', 'ir.{}'),
                          ('import tvm_tirx.tirx', 'tvm_tirx.tirx.{}'), ('import tvm_tirx.tirx as ir', 'ir.{}'),
                          ('from tvm_tirx.tirx import {}', '{}')):
            def sources(*used):
                uses = ''.join(f'V{i} = {use.format(name)}\n' for i, name in enumerate(used))
                head = '\n'.join(dict.fromkeys(line.format(name) for name in used)) + '\n'
                return GOOD.replace('ROWS = 2048\n', head + 'ROWS = 2048\n' + uses), head + factory + uses
            for good, missing in zip(sources('max'), sources('div')):
                with self.subTest(line=line):
                    self.assertIn('Accepted spellings of names used from tvm_tirx.tirx: T.max and txl.max.', explain(good))
                    self.assertNotIn('Accepted spellings', explain(missing))
                    self.assertIn('this import is not allowed', explain(good, existing=mock.Mock(side_effect=ImportError)))
        text = explain(GOOD.replace('ROWS = 2048\n', 'from tvm_tirx.tirx import div, cast, max\nROWS = 2048\n'))
        self.assertIn('tvm_tirx.tirx: T.cast; T.max and txl.max.', text)
        self.assertNotIn('Accepted spellings', explain(GOOD.replace('ROWS = 2048\n', 'import os\nROWS = os.max\n')))


    REJECTIONS = ('no ptx instruction matches these operands; candidates rejected it as:\n'
                  '  tcgen05_mma_lut_b_ss: tcgen05_mma_lut_b_ss: missing required modifier(s): decompress\n'
                  '  tcgen05_mma_sp_collector_ab_ss: tcgen05_mma_sp_collector_ab_ss: missing required modifier(s): sp, '
                  'collector_a, collector_b\n'
                  '  tcgen05_mma_ws_ss: tcgen05_mma_ws_ss: missing required modifier(s): ws\n'
                  '  tcgen05_mma_ss: tcgen05_mma_ss expects 9 operand(s) (d_tmem, a_desc, b_desc, idesc, '
                  'disable_output_lane[4], enable_input_d), got 7\n'
                  '  tcgen05_mma_ts: tcgen05_mma_ts: operand \'a_tmem\' is a tmem address and must be a uint32')

    def test_ptx_rejections_are_closest_first(self):
        with self.tool() as tool:
            self.assertEqual(tool.closest_rejections(self.REJECTIONS).split('\n')[1:], [
                "  tcgen05_mma_ts: tcgen05_mma_ts: operand 'a_tmem' is a tmem address and must be a uint32",
                '  tcgen05_mma_ss: tcgen05_mma_ss expects 9 operand(s) (d_tmem, a_desc, b_desc, idesc, '
                'disable_output_lane[4], enable_input_d), got 7',
                '  tcgen05_mma_lut_b_ss: tcgen05_mma_lut_b_ss: missing required modifier(s): decompress',
                '  ... 2 more candidate forms not shown, each missing required modifiers'])
            self.assertEqual(tool.closest_rejections('no ptx instruction matches'), 'no ptx instruction matches')
            # Window attention episode 5 passed the five operands that "expects 4 operand(s)" listed, twice.
            listed = ('  cp_async_ca: cp_async_ca expects 3 operand(s) (dst_mem, src_mem, cp_size, cache_policy), got 5')
            slot = lambda name, lanes=1: types.SimpleNamespace(name=name, lanes=lanes)
            table = types.ModuleType('tvm_tirx.backend.cuda.ptx.table')
            table.TABLE = {'cp_async_ca': types.SimpleNamespace(slots=(types.SimpleNamespace(name='api'),), operands=(
                slot('dst_mem'), slot('src_mem'), slot('cp_size'), slot('cache_policy', len)))}
            packages = {name: types.ModuleType(name) for name in ('tvm_tirx', 'tvm_tirx.backend', 'tvm_tirx.backend.cuda',
                                                                  'tvm_tirx.backend.cuda.ptx')}
            with mock.patch.dict(sys.modules, {**packages, table.__name__: table}):
                self.assertEqual(tool.closest_rejections(tool.REJECTED + listed), tool.REJECTED + (
                    '  cp_async_ca: cp_async_ca expects 3 operand(s) (dst_mem, src_mem, cp_size), got 5; not counted, because other '
                    "modifiers than this call's add it: cache_policy"))
                table.TABLE = {}
                self.assertEqual(tool.closest_rejections(tool.REJECTED + listed), tool.REJECTED + listed)
        source, message = self.trace_failure(f'raise ValueError({self.REJECTIONS!r})\n')
        self.assertTrue(message.startswith('line 6: '), message)
        self.assertIn("candidates rejected it as:\n  tcgen05_mma_ts: tcgen05_mma_ts: operand", message)

    def test_a_missing_dsl_name_gets_the_closest_documented_names(self):
        index = ('- `txl.thread_id()` (function): x\n- `txl.entry.thread_id()` (function): x\n'
                 '- `txl.warp_id()` (function): x\n- `T.cuda.thread_idx(*args)` (function): x\n'
                 '- `T.cuda.cta_sync(*args)` (function): x\n- `txl.ptx.bar.{sync}(a)`\n- `txl.ptx.bar.{arrive}(a)`\n')
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            tool.API_INDEX = Path(directory) / 'TIRX_API_INDEX.md'
            tool.API_INDEX.write_text(index)
            names = tool.closest_names
            self.assertEqual(names("module 'tirx_kernels.tirx_lite' has no attribute 'threadIdx'"),
                             'Closest documented names: `txl.thread_id`, `T.cuda.thread_idx`.')
            self.assertEqual(names("module 'tvm_tirx.tirx.script.ir_builder' has no attribute 'cta_sync'"),
                             'Closest documented names: `T.cuda.cta_sync`.')
            self.assertEqual(names("module 'tirx_kernels.tirx_lite' has no attribute 'bar'"),
                             'Closest documented names: `txl.ptx.bar`.')
            self.assertIsNone(names("module 'tirx_kernels.tirx_lite' has no attribute 'zzzzqq'"))
            self.assertIsNone(names("module 'numpy' has no attribute 'thread_id'"))
            self.assertIsNone(names("'KTile' object has no attribute 'ptr_to'"))

class CompileCauseTests(HarnessTool):
    """The kernel's mistake behind a compiler text that names no kernel line (blockwise FP8 and causal prefill)."""

    UNRESOLVED = 'Unresolved call ir.Op(loc=UnknownLoc(), ty=T.Missing(), index=56, name="{}", doc="", args_info=())'

    def test_a_host_call_after_device_entry(self):
        source = ('import tirx_kernels.tirx_lite as txl\n\n@txl.kernel()\ndef k(A):\n{}'
                  '    txl.device_entry(launch=None)\n    t = txl.thread_id()\n{}')
        maps = '    a_map = txl.stack_alloca("tensormap", 1)\n    txl.cu_tensor_map_encode_tiled(a_map, "uint8", 2)\n'
        late = source.format('', maps)
        after = ': the statements after txl.device_entry are compiled for the GPU.\n'
        with self.tool() as tool:
            def explain(text, op):
                message = self.UNRESOLVED.format(op)
                shown = tool.explain(text, 'k', (), 'compile_error', RuntimeError(message), path='/w/kernel.py')
                self.assertTrue(shown.endswith(message))
                return shown[:-len(message)]
            self.assertEqual(explain(late, 'tirx.stack_alloca'),
                             'line 7: `a_map = txl.stack_alloca("tensormap", 1)`: txl.stack_alloca is a host call and must '
                             'come before txl.device_entry (line 5)' + after)
            self.assertTrue(explain(late, 'tirx.cuda.tensormap_encode_tiled').startswith(
                'line 8: `txl.cu_tensor_map_encode_tiled(a_map, "uint8", 2)`: txl.cu_tensor_map_encode_tiled is a host call'))
            # The call is not after device_entry in the text (a helper): the rule without lines.
            self.assertEqual(explain(source.format(maps, ''), 'tirx.stack_alloca'),
                             'txl.stack_alloca is a host call and must come before txl.device_entry' + after)
            self.assertEqual(explain(late, 'tirx.other'), '')

    def test_a_variable_used_outside_its_branch(self):
        space, path = types.SimpleNamespace, '/w/kernel.py'
        def at(line, **fields):
            return space(loc=space(source_name=space(name=path), start_line=line), **fields)
        source = '\n'.join(['with txl.if_(t == 0), txl.then_():', '    idesc = txl.alloc_local((1,), "uint32")',
                            'with txl.if_(t == 0), txl.then_():', '    txl.ptx[MMA](t0, a, b, idesc[0])'])
        func = space(body=space(seq=[at(1, then_case=space(seq=[at(2, var=space())])),
                                     at(3, then_case=space(seq=[at(4, value=space(args=[space()]))]))]))
        ill = ('TIR is ill-formed: tensor v is used at <root>.body.seq[1].then_case.seq[0].value.args[0] but its declaration '
               'is no longer in-scope. It was declared at <root>.body.seq[0].then_case.seq[0].var.')
        text = 'NVRTC compilation failed:\ntvm_kernels.cu(588): error: identifier "v_ptr_5" is undefined'
        def explain(tool, found, message=text):
            def check(obj, assert_mode):
                if found:
                    raise RuntimeError(found)
            analysis = types.ModuleType('analysis')
            analysis.check_well_formed = check
            tirx = types.ModuleType('tvm_tirx.tirx')
            tirx.analysis = analysis
            error = tool.TVMCompileError(message)
            error.func = func
            with mock.patch.dict(sys.modules, {'tvm_tirx': types.ModuleType('tvm_tirx'), 'tvm_tirx.tirx': tirx}):
                return tool.explain(source, 'k', (), 'compile_error', error, path=path)
        with self.tool() as tool:
            self.assertEqual(explain(tool, ill), (
                'line 2: `idesc = txl.alloc_local((1,), "uint32")`: the variable declared here is used at line 4 '
                '(`txl.ptx[MMA](t0, a, b, idesc[0])`), outside the txl.if_ branch that declares it. A variable exists only '
                'inside the block that declares it.\n' + text))
            error = tool.TVMCompileError(text)
            for message, shown in (('line 2: why\n' + text, 'line 2: why\n' + text), (None, text)):
                result = tool.failure({'source_sha256': 's', 'tool': 'dump'}, 'compile_error', error, message)
                self.assertEqual((result['error'], result['compiler'], result['failure_kind']), (shown, 'tvm', 'compile_error'))
            for found, message in ((None, text), ('TIR is ill-formed: something else', text), (ill, 'another error')):
                self.assertEqual(explain(tool, found, message), message)


def node(op, *args, line=None, **fields):
    space = types.SimpleNamespace
    loc = space(source_name=space(name='/w/kernel.py'), start_line=line) if line else None
    return space(op=space(name=op), args=[space(value=arg) if isinstance(arg, (int, str)) else arg for arg in args], loc=loc,
                 **fields)


@contextlib.contextmanager
def ir_modules(**table):
    """The two library modules the walks of the traced kernel use; a kernel's body is its list of nodes."""
    names = ['tirx_harness.numsim.transpiler', 'tirx_harness.numsim.transpiler.native_frontend', 'tvm_tirx',
             'tvm_tirx.backend', 'tvm_tirx.backend.cuda', 'tvm_tirx.backend.cuda.ptx', 'tvm_tirx.backend.cuda.ptx.table']
    modules = {name: types.ModuleType(name) for name in names}
    modules[names[1]].post_order_nodes = lambda body: body
    modules[names[-1]].TABLE = {name: types.SimpleNamespace(slots=range(slots)) for name, slots in table.items()}
    with mock.patch.dict(sys.modules, modules):
        yield


class UncompilableCallTests(HarnessTool):
    """Calls that tracing accepts and code generation cannot compile: grouped GEMM's txl.ptx.cp_async_cg(...) and the KDA
    kernels' txl.fma are refused with their line in the model's own check only."""

    SOURCE = 'import txl\n\ntxl.ptx.cp_async_cg(dst, src, 16)  # out of memory\nz = txl.fma(a, b, c)\n'
    POINTER = types.SimpleNamespace(name='v')
    UNRESOLVED = 'Unresolved call ir.Op(loc=UnknownLoc(), ty=T.Missing(), index=42, name="prim.fma", doc="")'

    def refuse(self, nodes, compiled=None, own=True):
        with self.tool() as tool, ir_modules(cp_async_cg=6, mov=2):
            func = types.SimpleNamespace(body=nodes)
            calls = []

            def compile_kernel(given):
                calls.append(given)
                if compiled:
                    error = tool.TVMCompileError(compiled)
                    error.func = given
                    raise error
            tool.compile_apart = lambda func, path: compile_kernel(func)
            tool.WARNINGS = [] if own else None
            try:
                tool.refuse_uncompilable(func, '/w/kernel.py', self.SOURCE)
                return None, len(calls)
            except tool.NotCompilable as error:
                result = tool.failure({'source_sha256': 's', 'tool': 'synccheck'}, 'trace_error', error,
                                      tool.explain(self.SOURCE, 'k', (), 'trace_error', error, path='/w/kernel.py'))
                self.assertEqual((result['failure_kind'], result['error']), ('trace_error', str(error)))
                return str(error), len(calls)

    def test_a_table_entry_called_without_its_modifiers(self):
        raw = node('tirx.ptx.cp_async_cg', self.POINTER, self.POINTER, 16, line=3)
        text, compiles = self.refuse([node('tirx.add'), raw])
        self.assertEqual(text.split(' Tracing')[0], (
            'line 3: `txl.ptx.cp_async_cg(dst, src, 16)`: cp_async_cg is the name of an entry of the PTX instruction table, '
            'not an instruction with its modifiers.'))
        self.assertEqual(compiles, 0)
        self.assertEqual(self.refuse([raw], own=False), (None, 0))
        for fine in (node('tirx.ptx.cp_async_cg', self.POINTER, 16, 16, *['async', 'cg', 'shared', 'global', '', ''], '', line=3),
                     node('tirx.ptx.mov', self.POINTER, 1, 'b32', '', 'pred', line=3),
                     node('tirx.ptx.addr', self.POINTER, 16, line=3),  # not of the table
                     node('tirx.ptx.cp_async_cg', self.POINTER, 16)):  # no line of the kernel
            self.assertEqual(self.refuse([fine]), (None, 0))

    def test_an_operation_without_cuda_code(self):
        nodes = [node('prim.exp', line=3), node('prim.fma')]
        reason = ('line 4: `z = txl.fma(a, b, c)`: the installed TIRx compiler could not generate CUDA code for '
                  'the operation prim.fma{} in this kernel.')
        several, reason = reason.format(' (also called at line 6-7)'), reason.format('')
        self.assertEqual(self.refuse(nodes, self.UNRESOLVED), (reason, 1))
        self.assertEqual(self.refuse(nodes), (None, 1))                       # a compiler that has it
        self.assertEqual(self.refuse(nodes, 'NVRTC compilation failed'), (None, 1))  # another failure: the checks go on
        self.assertEqual(self.refuse(nodes, self.UNRESOLVED, own=False), (None, 0))
        self.assertEqual(self.refuse(nodes[:1], self.UNRESOLVED), (None, 0))
        with self.tool() as tool, ir_modules():
            error = tool.TVMCompileError(self.UNRESOLVED)
            for source, said in ((self.SOURCE, reason + '\n'), (self.SOURCE + '\n' + 'w = txl.ptx.fma.rn.f32(txl.fma(a, b, c))\n'
                                                         + 'v = T.fma(a, b, c)\n', several + '\n'),
                                 ('helper()\n', '')):  # made in a library
                self.assertEqual(tool.explain(source, 'k', (), 'compile_error', error, path='/w/kernel.py'),
                                 said + self.UNRESOLVED)


class TensorMapNoteTests(HarnessTool):
    MESSAGE = 'host TensorMap fill_mode enum value 2 is not supported by NumSim'

    SOURCE = 'txl.cu_tensor_map_encode_tiled(a_map, "uint8", 3)\ntxl.cu_tensor_map_encode_tiled(\n    b_map, "uint8", 3)\n'

    def encode(self, *modes, line):
        modes = dict(zip(('interleave', 'swizzle', 'l2_promotion', 'oob_fill', 'force_cu_dtype'), modes))
        shape = (1024, 512, 4, 1024, 524288, 128, 128, 1, 1, 1, 1)
        return [node('tirx.cuda.tensormap_encode_tiled', types.SimpleNamespace(name='v'), types.SimpleNamespace(name='B'), *shape,
                     attrs=types.SimpleNamespace(rank=3, **modes)), node('', line=line)]  # the call, then its statement

    def note(self, message, *nodes, own=True):
        with self.tool() as tool, ir_modules():
            tool.WARNINGS = [] if own else None
            report = {'findings': [{'kind': 'analysis_incomplete', 'message': message}]}
            body = [node for group in nodes for node in group]
            tool.note_tensor_maps(report, types.SimpleNamespace(body=body), '/w/kernel.py', self.SOURCE)
            return report['findings'][0]['message']

    def test_the_map_and_its_operands_are_said_as_parsed(self):
        # Grouped GEMM ep9: 16 operands for rank 3, one element stride more than the three.
        shifted, good = self.encode(1, 0, 3, 2, 0, line=2), self.encode(0, 3, 2, 0, -1, line=1)
        text = self.note(self.MESSAGE, good, shifted)
        self.assertEqual(text, self.MESSAGE + (
            '\nkernel.py:2: tensor map b_map was encoded with dimensions [1024, 512, 4], byte strides [1024, 524288], box '
            '[128, 128, 1], element strides [1, 1, 1], interleave=1, swizzle=0, l2_promotion=3, oob_fill=2, force_cu_dtype=0. '
            'cu_tensor_map_encode_tiled reads its operands after the data pointer in this order: 3 dimensions, 2 byte strides, 3 '
            'box sizes, 3 element strides, interleave, swizzle, l2_promotion, oob_fill and, optionally, force_cu_dtype.'))
        both = self.note('host TensorMap rank must be in 1..5, got 0', good, shifted)
        self.assertEqual((both.count('was encoded with'), 'force_cu_dtype=-1' in both), (2, False))
        self.assertEqual(self.note('another', shifted), 'another')
        self.assertEqual(self.note(self.MESSAGE, shifted, own=False), self.MESSAGE)
        self.assertEqual(self.note(self.MESSAGE, [node('tirx.cuda.tensormap_encode_tiled')]), self.MESSAGE)  # not as expected


class ModuleRulesTests(HarnessTool):
    """dump and probe refuse a compiled kernel for what the GPU evaluation's prepare step refuses, in its words."""

    REFUSED = 'Unsupported CUDA backend_config: ptxas=["-v", "--register-usage-level=5"]'

    def run_with(self, found, call):
        compiled = []
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            kernel = Path(directory) / 'kernel.py'
            kernel.write_text(GOOD)
            tvm, tirx = types.ModuleType('tvm_tirx'), types.ModuleType('tvm_tirx.tirx')
            tvm.target = types.SimpleNamespace(Target=dict)
            tvm.IRModule, tvm.compile = dict, lambda module, target: 'executable'
            tvm.tirx = tirx
            contract = sys.modules['factory_contract']
            contract.module_violations = lambda executable: found
            tool.compile_device_source = compiled.append
            tool.dump_report = lambda func, path: {'ok': bool(tool.compile_kernel(func))}
            with mock.patch.dict(sys.modules, {'tvm_tirx': tvm, 'tvm_tirx.tirx': tirx}):
                return call(tool, kernel, Path(directory)), compiled

    def test_the_models_dump_and_probe_refuse_it(self):
        for mode in ('dump', 'probe'):
            def call(tool, kernel, workspace):
                out = io.StringIO()
                return tool.main([mode, str(kernel)], workspace, out), json.loads(out.getvalue())
            (code, printed), compiled = self.run_with([self.REFUSED], call)
            self.assertEqual((code, printed['stage'], printed['failure_kind'], compiled),
                             (1, 'source_contract', 'source_contract', []), printed)
            step = printed['report']['steps']['dump'] if mode == 'probe' else printed
            self.assertEqual((step['error'], 'compiler' in step), (self.REFUSED, False))
        (code, printed), compiled = self.run_with([], call)
        self.assertEqual((printed['report']['steps']['dump']['status'], compiled), ('passed', ['executable']))

    def test_the_gates_compile_is_unchanged(self):
        result, compiled = self.run_with([self.REFUSED], lambda tool, kernel, _: tool.check(kernel, 'dump'))
        self.assertEqual((result['status'], compiled), ('passed', ['executable']))


class NumsimPassedTests(HarnessTool):
    """The next step after a numerical failure on the GPU, with the reports harness_check really archives."""

    def next_step(self, name=None, result=None, checked=GOOD):
        """What evaluate shows after harness_check `name` ended with `result` for the bytes `checked`."""
        from . import core, test_core
        with tempfile.TemporaryDirectory() as directory:
            if name:
                digest = hashlib.sha256(checked.encode()).hexdigest()
                with self.tool() as tool, contextlib.redirect_stdout(io.StringIO()):
                    tool.emit({**result, 'source_sha256': digest}, name, Path(directory), {})

            class Sandbox(test_core.Environment):
                async def run(self, command):
                    if 'harness-reports' not in command:
                        return await super().run(command)
                    done = subprocess.run(['sh', '-c', command.replace('/workspace', directory)], capture_output=True)
                    return {'exit_code': done.returncode, 'timed_out': False, 'output': done.stdout.decode()}

                async def artifact(self):
                    return GOOD

            async def infer(ids, remaining):
                tokens = test_core.Tokenizer().encode('{"name":"evaluate","arguments":{}}')
                return {'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                      'finish_reason': {'type': 'stop'}}}

            async def evaluate(source, metadata):
                return {'correct': False, 'failure_kind': 'correctness', 'evaluated_by': 'gpu',
                        'correctness_cases': [{'case': 'random', 'ok': False}]}
            result = asyncio.run(core.run_episode(None, test_core.Sample(), test_core.Tokenizer(), infer, Sandbox(),
                                                  evaluate, max_turns=1, evaluate_next_step=True))
        return result.metadata['tirx_events'][-1]['observation']['next_step']

    def test_numsim_is_named_as_a_test_only_until_it_passed(self):
        from .core import NEXT_STEP_NUMSIM_PASSED, NEXT_STEPS
        hint = NEXT_STEPS['numerics']
        self.assertEqual(self.next_step(), hint)
        numsim = {status: {'status': status, 'tool': 'numsim', 'report': {'ok': status == 'passed'}}
                  for status in ('passed', 'failed')}
        probe = {status: {'status': status, 'tool': 'probe', 'report': {'ok': step['report']['ok'], 'steps': {'numsim': step}}}
                 for status, step in numsim.items()}
        for name, results in (('numsim', numsim), ('probe', probe)):
            with self.subTest(name):
                self.assertEqual(self.next_step(name, results['passed']), NEXT_STEP_NUMSIM_PASSED)
                self.assertEqual(self.next_step(name, results['failed']), hint)
                self.assertEqual(self.next_step(name, results['passed'], checked=GOOD + '# edited'), hint)


class ShuffleWarningTests(HarnessTool):
    """A constant shfl_sync operand c that leaves lanes their own value is named, and nothing else changes."""

    def node(self, b, c, mode='bfly', line=57, mask=0xFFFFFFFF, path='/w/kernel.py', caller=None):
        space = types.SimpleNamespace
        loc = space(source_name=space(name=path), start_line=line)
        if caller:
            loc = space(callee=loc, caller=space(source_name=space(name=path), start_line=caller))
        args = [space(value=value) for value in (None, None, b, c, mask, mode, 'b32', '')]
        return space(op=space(name='tirx.ptx.shfl_sync'), args=args, loc=loc)

    def test_the_lanes_follow_the_ptx_isa(self):
        def own(mode, lane, b, c):  # the pseudo-code of ptx_isa.rst, shfl.sync
            bval, cval, segmask = b & 31, c & 31, c >> 8 & 31
            top, bottom = lane & segmask | cval & ~segmask, lane & segmask
            j = lane ^ bval if mode == 'bfly' else bottom | bval & ~segmask
            return j > top and j != lane  # a lane that reads itself loses nothing
        with self.tool() as tool:
            for mode in ('bfly', 'idx'):
                for c in (0, 3, 4, 7, 8, 31, 32, 0x1807, 0x1F1F):
                    for b in (0, 1, 2, 4, 8, 16, 31):
                        for mask in (0xFFFFFFFF, 0xFF):
                            wanted = [lane for lane in range(32) if mask >> lane & 1 and own(mode, lane, b, c)]
                            self.assertEqual(tool.own_value_lanes(mode, b, c, mask), wanted, (mode, b, c, mask))
            self.assertEqual(tool.ranges([0, 1, 2, 9]), '0-2, 9')

    def test_a_shift_that_moves_nothing(self):
        def moves(mode, b, c, mask):  # the pseudo-code of ptx_isa.rst, shfl.sync
            for lane in (lane for lane in range(32) if mask >> lane & 1):
                top = lane & (c >> 8 & 31) | c & 31 & ~(c >> 8 & 31)
                j = lane - (b & 31) if mode == 'up' else lane + (b & 31)
                if (j >= top if mode == 'up' else j <= top) and j != lane:
                    return True
            return False
        with self.tool() as tool:
            for mode in ('up', 'down'):
                for c in (0, 1, 7, 15, 30, 31, 32, 0x1807, 0x1F1F):
                    for b in range(33):
                        for mask in (0xFFFFFFFF, 0xFF):
                            self.assertEqual(tool.shifts_nothing(mode, b, c, mask),
                                             bool(b & 31) and not moves(mode, b, c, mask), (mode, b, c, mask))
            self.assertTrue(all(tool.shifts_nothing('up', b, 31, 0xFFFFFFFF) for b in range(1, 32)))
            warn = lambda *nodes: tool.shuffle_warnings(nodes, '/w/kernel.py')  # noqa: E731
            up = ("kernel.py:57: shfl_sync.up with operand c = 31 and b = 1: no lane receives another lane's value, each "
                  'gets its own back. For .up, bits 0-4 of c are the lowest lane index that may be read; 0 allows the whole warp.')
            self.assertEqual(warn(self.node(1, 31, 'up')), [up])
            # Paged decode episode 15 summed a warp with c = 32, a width: every lane added its own value, five times.
            self.assertEqual(warn(*(self.node(b, 32, 'down') for b in (16, 8, 4, 2, 1))), [
                'kernel.py:57: shfl_sync.down with operand c = 32 and b = 16 (and others with b = 8, 4, 2, 1): no lane receives '
                "another lane's value, each gets its own back. For .down, bits 0-4 of c are the highest lane index that may be "
                'read; 31 allows the whole warp.'])
            both = warn(self.node(1, 31, 'up'), self.node(2, 4, line=60))
            self.assertEqual(both[0], up)
            self.assertIn('Bits 0-4 of c are the last lane index', both[1])
            self.assertEqual(warn(self.node(0, 31, 'up'), self.node(1, 16, 'up'), self.node(None, 31, 'up')), [])

    def test_operands_of_real_episodes(self):
        rule = (' Bits 0-4 of c are the last lane index that may be read, not a width or a lane count; 31 allows the whole '
                'warp. See shfl_sync in /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/README.md.')
        with self.tool() as tool:
            warn = lambda *nodes: tool.shuffle_warnings(nodes, '/w/kernel.py')  # noqa: E731
            # GDN verify episode 2: c = 4 for groups of 4 lanes; episode 17: c = 32, through a helper.
            self.assertEqual(warn(self.node(2, 4)), [
                'kernel.py:57: shfl_sync.bfly with operand c = 4: a lane whose partner lane is above 4 receives its own '
                'value back. In a 32-lane warp those are lanes 4-5, 7-31 with b = 2.' + rule])
            steps = [self.node(b, 32, line=35, caller=caller) for caller in (117, 118) for b in (16, 8, 4, 2, 1)]
            self.assertEqual(warn(*steps), [
                'kernel.py:35 (called from kernel.py:117, kernel.py:118): shfl_sync.bfly with operand c = 32: a lane '
                'whose partner lane is above 0 receives its own value back. In a 32-lane warp those are lanes 0-15, '
                '17-31 with b = 16 (and others with b = 8, 4, 2, 1).' + rule])
            # Right for the whole warp, for 8-lane segments, and for a mask of the lanes in range; .up and .down;
            # operands that are not constants.
            self.assertEqual(warn(*(self.node(b, 31) for b in (16, 8, 4, 2, 1)), self.node(4, 0x1807),
                                  self.node(4, 7, mask=0xFF), self.node(1, 0, 'up'), self.node(1, 31, 'down'),
                                  self.node(1, 4, 'down'), self.node(None, 4), self.node(1, None),
                                  self.node(16, 31, 'idx')), [])
            many = warn(*(self.node(1, 4, line=line) for line in range(1, 8)))
            self.assertEqual((len(many), many[-1]), (5, '3 more shfl_sync statements of this kind.'))

    def test_the_check_shows_it_and_its_verdict_stays(self):
        node = self.node(1, 4)
        with tempfile.TemporaryDirectory() as directory, self.tool() as tool:
            kernel = Path(directory) / 'kernel.py'
            kernel.write_text(GOOD)
            native = types.ModuleType('native_frontend')
            def results():
                out = io.StringIO()
                code = tool.main(['synccheck', str(kernel)], workspace=Path(directory), stdout=out)
                saved = json.loads((Path(directory) / 'synccheck-report.json').read_text())
                return code, json.loads(out.getvalue()), saved
            load_kernel = tool.load_kernel
            def traced(*args, **kwargs):
                func = load_kernel(*args, **kwargs)
                func.body = node
                return func
            tool.load_kernel = traced
            native.post_order_nodes = lambda body: [body]
            names = {'tirx_harness.numsim.transpiler': types.ModuleType('transpiler'),
                     'tirx_harness.numsim.transpiler.native_frontend': native}
            # Two runs in different seconds differ in the time their report states.
            with mock.patch.dict(sys.modules, names), mock.patch.object(tool.time, 'strftime', lambda *_: '2026-12-23 15:00:18'):
                code, printed, saved = results()
                self.assertIsNone(tool.WARNINGS)
                gate = tool.check(kernel, 'synccheck')  # as the CPU gate calls it
                node.args[3].value = 31
                clean = results()
            self.assertEqual(code, 0)
            self.assertIn('operand c = 4', printed.pop('warnings')[0])
            self.assertIn('operand c = 4', saved.pop('warnings')[0])
            self.assertEqual((code, printed, saved), clean)
            self.assertNotIn('warnings', gate)


class SameValueNoteTests(HarnessTool):
    """racecheck's note that its verdict leaves its same-value writes open, once settle() has run the second check."""
    NOTE = 'This verdict does not cover unordered writes to one address that stored equal values on these inputs.'

    def settled(self, *reports, data=True):
        """settle's report of a kernel whose racecheck runs report these, in order."""
        side = {'operation': {'kernel_index': 0, 'source_op_id': 1, 'global_warp_id': 0}, 'space': 'global'}
        write = {'message': 'the two writes store the same value', 'prior': side, 'current': side}
        runs = iter([{'findings': [], 'note': self.NOTE, 'native': {'same_value_writes': [write]}, **r} for r in reports])
        zeros = {'X': bytearray(4)}
        values = ({'X': bytearray(b'data')}, 'random values') if data else ({}, None)
        with self.tool() as harness, mock.patch.multiple(
                harness, control_input_runs=lambda *_: [(zeros, None)], data_inputs=lambda *_: values,
                data_independent=lambda *_: (False, None)), \
                mock.patch.dict(sys.modules, tirx_harness=types.SimpleNamespace(
                    racecheck=lambda *_: types.SimpleNamespace(to_dict=lambda: next(runs)))):
            report = harness.settle('racecheck', None, None, None, zeros, None)
        self.assertEqual(list(runs), [])
        return report

    def test_the_note_goes_once_the_writes_are_settled(self):
        review = {'verdict': 'review', 'findings': [{'status': 'review', 'kind': 'uninitialized_read', 'message': 'm'}]}
        for first in ({'verdict': 'clean'}, review):
            report = self.settled(first, {'verdict': 'clean'})
            self.assertEqual((report['verdict'], 'note' in report), (first['verdict'], False))
            self.assertTrue(report['native']['same_value_writes'])  # still listed

    def test_the_note_goes_when_they_are_races(self):
        race = {'status': 'error', 'kind': 'data_race', 'message': 'the two writes store different values'}
        report = self.settled({'verdict': 'clean'}, {'verdict': 'error', 'findings': [race]})
        self.assertEqual((report['verdict'], report['findings'][0]['kind'], 'note' in report), ('error', 'data_race', False))

    def test_the_note_stays_while_they_are_open(self):
        stopped = {'verdict': 'incomplete', 'findings': []}
        for name, reports in (('the first run stopped', [stopped]), ('the second run stopped', [{'verdict': 'clean'}, stopped])):
            with self.subTest(name):
                self.assertEqual(self.settled(*reports)['note'], self.NOTE)
        for name, reports, options in (
                ('the second run does not make them', [{'verdict': 'clean'}, {'verdict': 'clean', 'native': {}}], {}),
                ('no data tells', [{'verdict': 'clean'}], {'data': False})):
            with self.subTest(name):
                report = self.settled(*reports, **options)
                self.assertEqual((report['verdict'], report['findings'][0]['kind'], report['note']), ('incomplete', 'data_race', self.NOTE))


class PlainObservationTests(HarnessTool):
    """What a simulated run saw and does not decide by: an output that no thread wrote, a register that nothing had set."""
    OUTPUT = 'The check ran to its end, and no thread wrote to output Q.'

    def checked(self, mode, *runs, second=False, parameters=True):
        """The printed result of a check whose simulated runs report these buffers as never written, in order (None: a run that
        stopped). second: random data can steer the kernel, so it is checked twice."""
        def report(names):
            return {'verdict': 'incomplete' if names is None else 'clean', 'findings': [],
                    'native': {'never_written_buffers': names} if names else {}}
        left = iter(runs)
        with self.tool() as tool, tempfile.TemporaryDirectory() as directory:
            kernel, out = Path(directory) / 'kernel.py', io.StringIO()
            kernel.write_text(GOOD)
            run = lambda *_: types.SimpleNamespace(to_dict=lambda: report(next(left)))  # noqa: E731
            sys.modules['tirx_harness'].racecheck = sys.modules['tirx_harness'].synccheck = run
            zeros = lambda func, spec, inputs: [(inputs, None)]  # noqa: E731
            with mock.patch.multiple(tool, control_input_runs=zeros, data_independent=lambda *_: (not second, None),
                                     data_inputs=lambda func, spec, inputs, given: (dict(inputs), 'random values')):
                tool.main([mode, str(kernel)], workspace=Path(directory), stdout=out)
        self.assertEqual(list(left), [])
        return json.loads(out.getvalue())

    def test_an_output_that_no_thread_wrote(self):
        for mode in ('racecheck', 'synccheck'):
            with self.subTest(mode):
                said, plain = self.checked(mode, ['X', 'Q']), self.checked(mode, ['X'])  # an input is never written
                self.assertEqual(said['report'].pop('output_never_written'), self.OUTPUT)
                self.assertEqual({**said, 'full_report': 0, 'archived_report': 0}, {**plain, 'full_report': 0, 'archived_report': 0})
                self.assertEqual(said['status'], 'passed')

    def test_it_is_said_only_if_every_run_ended_without_a_write(self):
        self.assertIn('output_never_written', self.checked('racecheck', ['Q'], ['Q'], second=True)['report'])
        for runs in ((['Q'], []), ([], ['Q']), (['Q'], None)):
            with self.subTest(runs):
                self.assertNotIn('output_never_written', self.checked('racecheck', *runs, second=True)['report'])
        self.assertNotIn('output_never_written', self.checked('racecheck', None)['report'])

    def test_a_result_cut_to_its_budget_keeps_them(self):
        with self.tool() as tool:
            report = {'verdict': 'review', 'output_never_written': self.OUTPUT, 'findings': [
                {'status': 'review', 'kind': 'uninitialized_read', 'message': 'm' * 3000}] * 40}
            for compact in (False, True):
                self.assertEqual(tool.bound_result({'status': 'passed', 'report': report}, 4000, compact)['report']['output_never_written'], self.OUTPUT)

    def test_a_register_beside_a_numsim_result(self):
        read = {'kind': 'uninitialized_read', 'status': 'review', 'message': 'm', 'details': {'space': 'register', 'source': {
            'source_span': {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': 1}}}}
        for ok in (True, False):
            with self.subTest(ok), self.tool() as tool, tempfile.TemporaryDirectory() as directory:
                kernel, printed = Path(directory) / 'kernel.py', []
                kernel.write_text(GOOD)
                for reads in ({'register_reads': [read]}, {}):
                    tool.run_numsim, out = (lambda *args: {'ok': ok, **reads}), io.StringIO()
                    code = tool.main(['numsim', str(kernel)], workspace=Path(directory), stdout=out)
                    printed.append((code, json.loads(out.getvalue())))
                (code, said), plain = printed
                self.assertRegex(said['report'].pop('register_never_set'),
                                 r'^The CPU simulation read a register that nothing had set, at kernel\.py:1 `.*`\.$')
                self.assertEqual((code, said), plain)


if __name__ == '__main__':
    unittest.main()
