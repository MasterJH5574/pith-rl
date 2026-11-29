"""harness_check.py's failure messages: the line, the rule and the task's entry, same verdicts.

The real authoring contract (factory_contract.py, exploration_contract.py: pure ast) decides each
verdict; the compiler and checkers are stand-ins. Every case is also run with the message layer
switched off (explain returning the contract's own text) and must get the same status, stage and
failure kind.
"""
import contextlib
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from . import task_registry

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
    ('expression constant', lambda s: s.replace('ROWS = 2048\n', 'ROWS = 2048\nINV448 = 1.0 / 448.0\n'),
     'INV448 = 1.0 / 448.0', ['must be a literal', 'not an expression']),
    ('port helper import', lambda s: s.replace('ROWS = 2048\n', 'ROWS = 2048\nfrom tirx_kernels.ported.flashinfer.'
                                               'utils.fp_quant_tirx_lite import absmax_8\n'),
     'from tirx_kernels.ported', ['this import is not allowed', 'import tirx_kernels.tirx_lite as txl']),
    ('host code', lambda s: s.replace('ROWS = 2048\n', 'ROWS = 2048\nif ROWS > 1:\n    ROWS = 1\n'),
     'if ROWS > 1:', ['not allowed at module level', 'mxfp8_quantize']),
    ('decorated helper', lambda s: s.replace('def helper(x):', '@txl.kernel()\ndef helper(x):'),
     '@txl.kernel()', ['helper helper is decorated', 'only mxfp8_quantize may be decorated']),
    ('list append', lambda s: s.replace(BODY, '    xs = [v]\n    xs.append(v)\n' + BODY),
     'xs.append(v)', ['call xs.append(...) is not allowed', 'Allowed: T.* and txl.* calls']),
    ('astype', lambda s: s.replace(BODY, '    w = X[0, 1].astype("float32")\n' + BODY),
     'w = X[0, 1].astype("float32")', ['call X[0, 1].astype(...) is not allowed']),
    ('private attribute', lambda s: s.replace(BODY, '    w = txl._secret\n' + BODY),
     'w = txl._secret', ['attribute ._secret is not allowed']),
    ('private name', lambda s: s.replace(BODY, '    __w = v\n' + BODY),
     '__w = v', ['names starting with __ (here __w)']),
    ('while loop', lambda s: s.replace(BODY, '    while v:\n        v = v\n' + BODY),
     'while v:', ['While is not supported in kernel source']),
    ('nested import', lambda s: s.replace(BODY, '    import os\n' + BODY),
     'import os', ['imports must be at module level']),
    ('write an input', lambda s: s.replace(BODY, '    X[0, 0] = v\n' + BODY),
     'X[0, 0] = v', ['X is an input and read-only', 'only Q and local buffers']),
    ('rebind a parameter in a loop', lambda s: s.replace(BODY, '    for Q in range(2):\n        v = v\n' + BODY),
     'for Q in range(2):', ['a loop variable reuses a reserved name']),
    ('reserved helper name', lambda s: s.replace('def helper(x):\n    return x', 'def X(x):\n    return x'),
     'def X(x):', ['helper name X is reserved']),
    ('wrong parameters', lambda s: s.replace('Q: txl.Tensor((8650752,), "uint8"))',
                                             'Y: txl.Tensor((8650752,), "uint8"))'),
     'def mxfp8_quantize(', ['must be def mxfp8_quantize(X, Q)']),
    ('wrong decorator', lambda s: s.replace(ENTRY, '@T.prim_func\ndef mxfp8_quantize('),
     'def mxfp8_quantize(', ['exactly one of @txl.kernel() or @T.function']),
    ('lambda', lambda s: s.replace(BODY, '    f = lambda y: y\n' + BODY),
     'f = lambda y: y', ['Lambda is not supported']),
]


class FakeParam:
    def __init__(self, name, shape, dtype):
        self.name, self.shape, self.dtype = name, shape, dtype


class Var:
    """A symbolic dimension: int() refuses it as TVM's Var does."""
    def __index__(self):
        raise TypeError("int() argument must be a string, a bytes-like object or a real number, not 'Var'")

    __int__ = __index__

    def __str__(self):
        return 'n'


class MessageTests(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.shapes = None

    @contextlib.contextmanager
    def tool(self, task='mxfp8_quantize'):
        """harness_check with the real contract, stand-in compiler/checkers, and TIRX_TASK=task."""
        contract = load(BASE / 'factory_contract.py', 'factory_contract')
        shapes = lambda: self.shapes or [[2048, 4096], [8650752]]  # noqa: E731
        contract.load_kernel = lambda path, entry='gemm', parameters=('A', 'B', 'C'): types.SimpleNamespace(
            params=[FakeParam(name, shape, 'uint8') for name, shape in zip(parameters, shapes())])
        compat = types.ModuleType('checker_compat')
        compat.CheckerUnsupportedError = type('CheckerUnsupportedError', (ValueError,), {})
        compat.checked_loop_form = lambda path, source, func, entry, parameters: (func, 0)
        compat.normalize_for_checks = lambda func: (func, {})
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

    def test_good_source_passes(self):
        result, plain = self.run_check(GOOD)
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
        self.assertIn('No module-level `def mxfp8_quantize(...)` was found (functions: helper, quantize)',
                      result['error'])
        self.assertIn(plain['error'], result['error'])

    def test_unrecognized_or_unlocatable_messages_are_unchanged(self):
        for source in (GOOD + '\ndef broken(:\n', 'x' * 100001):
            with self.subTest(size=len(source)):
                result, plain = self.run_check(source)
                self.assert_same_verdict(result, plain)
                self.assertEqual(result['error'], plain['error'])

    def test_gemm_messages_name_gemm(self):
        source = ('import tirx_kernels.tirx_lite as txl\n\n\n@T.function\ndef helper(x):\n    return x\n\n\n'
                  '@txl.kernel()\ndef gemm(A, B, C):\n    C[0] = helper(A[0])\n')
        result, plain = self.run_check(source, task='gemm')
        self.assert_same_verdict(result, plain)
        self.assertTrue(result['error'].startswith('line 4: `@T.function`: helper helper is decorated; '
                                                   'only gemm may be decorated'), result['error'])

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
        source = GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nNW = ROWS // 32\n')
        result, plain = self.run_check(source)
        self.assert_same_verdict(result, plain)
        self.assertNotIn('traceback', result)
        self.assertIn('malformed node or string', plain['traceback'])
        self.assertNotIn('next_step', result)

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

    def test_every_contract_violation_is_listed_with_its_line(self):
        source = (GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nimport torch\n')
                  .replace('def helper(x):', '@txl.kernel()\ndef helper(x):')
                  .replace(BODY, '    xs = [v]\n    xs.append(v)\n' + BODY))
        result, plain = self.run_check(source)
        self.assert_same_verdict(result, plain)
        lines = result['error'].splitlines()
        at = [next(i for i, text in enumerate(source.splitlines(), 1) if text.strip() == code)
              for code in ('import torch', '@txl.kernel()', 'xs.append(v)')]
        self.assertEqual([line.split(':')[0] for line in lines], [f'line {i}' for i in at], result['error'])
        self.assertIn('this import is not allowed', lines[0])
        self.assertIn('helper helper is decorated', lines[1])
        self.assertIn('call xs.append(...) is not allowed', lines[2])

    def test_unknown_names_suggest_existing_names_of_the_dsl_namespaces(self):
        prelude = ('import types\ntxl = types.ModuleType("tirx_kernels.tirx_lite")\n'
                   'txl.thread_id = txl.lane_id = txl.cta_id = len\n'
                   'txl.cuda = types.SimpleNamespace(block_idx=len, thread_idx=len)\n'
                   # the PTX namespace lives outside the kernel file, as in the DSL
                   'dsl = {}\nexec(compile("class Ptx:\\n    def __getattr__(self, name):\\n        raise '
                   'AttributeError(repr(name) + \' is not a ptx instruction; known families: abs, add, mul, mul24, '
                   'sub\')", "dsl.py", "exec"), dsl)\n'
                   'txl.ptx = dsl["Ptx"]()\n')
        for body, hint in (('txl.block_idx("x")\n', 'Did you mean: `txl.cuda.block_idx`?'),
                           ('txl.cuda.thread_id()\n', 'Did you mean: `txl.cuda.thread_idx`, `txl.thread_id`?'),
                           ('txl.ptx.mull.f32(1)\n', 'Did you mean: `txl.ptx.mul`, `txl.ptx.mul24`?')):
            with self.subTest(body=body):
                source, message = self.trace_failure(prelude + body)
                first, second = message.splitlines()[:2]
                self.assertTrue(first.startswith(f'line {source.count(chr(10))}: `{body.strip()}`: '), message)
                self.assertEqual(second, hint)

    def test_common_dsl_misuses_state_their_rule(self):
        for raised, rule in (("TypeError(\"'ForFrame' object is not iterable\")", 'Rule: txl.serial(...)'),
                             ('TypeError("kernel() takes 0 positional arguments but 1 was given")',
                              'Rule: txl.kernel takes only keyword options'),
                             ('TypeError("kernel parameter \'X\' needs an annotation")',
                              'Rule: every parameter of a @txl.kernel entry is annotated')):
            with self.subTest(raised=raised):
                source, message = self.trace_failure(f'raise {raised}\n')
                self.assertTrue(message.startswith('line 6: '), message)
                self.assertIn('\n' + rule, message)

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

    def test_numsim_mismatches_are_located_in_the_output_shape(self):
        import numpy as np
        from attention_reference import assess
        with self.tool() as tool:
            expected = np.linspace(-1, 1, 128 * 64, dtype='float32').reshape(128, 64)
            actual = expected.copy()
            actual[3, 5:8] += 0.5
            actual[9, 0] = np.nan
            actual[10, 1] += 1e-4  # within the tolerance: not a mismatch
            examples = tool.locate_attention_mismatches(actual, expected, assess)
        self.assertEqual([e['index'] for e in examples], [[3, 5], [3, 6], [3, 7], [9, 0]])
        self.assertEqual(examples[3]['actual'], 'nan')
        self.assertAlmostEqual(examples[0]['actual'] - examples[0]['expected'], 0.5, places=5)

    def test_results_carry_no_next_step_advice(self):
        with self.tool() as tool:
            for result in ({'tool': 'numsim', 'report': {'ok': False}}, {'tool': 'dump', 'report': {'ok': False}},
                           {'tool': 'synccheck', 'report': {'verdict': 'incomplete'}},
                           {'tool': 'synccheck', 'error': 'x', 'failure_kind': 'source_contract'}):
                self.assertEqual(set(tool.diagnostic(result)), {'status', 'stage', 'failure_kind'})
        result, _ = self.run_check(GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nNW = ROWS // 32\n'))
        self.assertNotIn('next_step', result)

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
        self.assertIn('not evidence of a defect in the kernel', tool.INCOMPLETE)
        self.assertNotRegex(tool.INCOMPLETE, r'(?i)\b(use|inspect|fix|rerun|check the)\b')

    def test_dynamic_parameter_shape_is_named_with_the_task_shape(self):
        self.shapes = [[Var()], [8650752]]
        result, plain = self.run_check(GOOD)
        self.assert_same_verdict(result, plain)
        self.assertEqual((result['status'], result['failure_kind']), ('failed', 'trace_error'))
        self.assertIn('Parameter X has a symbolic size in dimension 0 (declared shape (?,), ? = symbolic); '
                      'the task spec gives it the static shape (2048, 4096)', result['error'])
        self.assertNotIn("not 'Var'", result['error'])


if __name__ == '__main__':
    unittest.main()
