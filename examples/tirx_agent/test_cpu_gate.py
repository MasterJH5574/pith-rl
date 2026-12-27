"""The trusted CPU gate and the model's checker tool bound their output; verdicts are unchanged."""
import ast
import asyncio
import contextlib
import hashlib
import os
import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import AsyncMock, patch

from .finding_feedback import check_record

GATE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/cpu_gate.py'
TOOL = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/harness_check.py'


KEPT = 50


def load_gate(check):
    with patch.dict(sys.modules, {'harness_check': load_tool(check)}):
        spec = importlib.util.spec_from_file_location('cpu_gate_under_test', GATE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def flood(path, mode, count=10_000):
    source = Path(path).read_text()
    findings = [{'kind': 'data_race', 'message': f'write-write race {i} on C[{i % 64}]',
                 'details': {'index': i, 'threads': [i % 256, (i + 1) % 256]}} for i in range(count)]
    return {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode, 'status': 'failed',
            'stage': mode, 'failure_kind': 'checker_findings', 'next_step': 'repair',
            'report': {'verdict': 'error', 'findings': findings if mode == 'racecheck' else findings[:3],
                       'summary': {'races': count}, 'analysis_normalization': {}}}


class CpuGateFindingsCapTests(unittest.TestCase):
    def run_gate(self, check):
        gate = load_gate(check)
        with tempfile.TemporaryDirectory() as directory:
            out = io.StringIO()
            gate.main(Path(directory) / 'kernel.py', io.StringIO('kernel source'), out)
        return gate, out.getvalue()

    def test_many_findings_are_capped_in_order_with_counts(self):
        gate, output = self.run_gate(flood)
        self.assertEqual(output.count('\n'), 1)
        self.assertLess(len(output), 50_000)
        checks = json.loads(output)
        # racecheck's error-level findings decide the verdict: synccheck is not run (GateOrderTests).
        self.assertEqual(list(checks), ['racecheck'])
        race = checks['racecheck']['report']
        self.assertEqual(len(race['findings']), KEPT)
        self.assertEqual([f['details']['index'] for f in race['findings']], list(range(KEPT)))
        self.assertEqual((race['findings_total'], race['findings_truncated']), (10_000, True))
        # Nothing but the findings list changes.
        reference = flood(Path(__file__), 'racecheck')
        for key in ('tool', 'status', 'stage', 'failure_kind', 'next_step'):
            self.assertEqual(checks['racecheck'][key], reference[key])
        self.assertEqual(race['verdict'], 'error')
        self.assertEqual(race['summary'], {'races': 10_000})

    def test_reports_without_findings_are_untouched(self):
        def clean(path, mode):
            return {'source_sha256': 'x', 'tool': mode, 'status': 'passed', 'report': {'verdict': 'clean'}}
        _, output = self.run_gate(clean)
        self.assertEqual(json.loads(output), {m: clean(None, m) for m in ('synccheck', 'racecheck')})


class GateOrderTests(unittest.TestCase):
    """racecheck runs first; a definite fault there is the verdict and synccheck is not run."""

    def gate(self, race, sync=None):
        calls = []

        def check(path, mode):
            calls.append(mode)
            result = {'source_sha256': 'x', 'tool': mode, 'status': 'passed', 'stage': mode, 'failure_kind': None,
                      'report': {'verdict': 'clean'}}
            return {**result, **((race if mode == 'racecheck' else sync) or {})}
        gate = load_gate(check)
        return gate.checks_and_diagnosis('kernel.py'), calls

    def test_the_probe_of_the_model_runs_the_checks_in_the_same_order(self):
        source = (Path(__file__).parents[2] / 'setup/tirx-b200/harness_check.py').read_text()
        steps = ast.literal_eval(re.search(r'^PROBE_STEPS = (.+)$', source, re.M).group(1))
        self.assertEqual([step for step in steps if step in ('racecheck', 'synccheck')], self.gate({})[1])

    def test_a_definite_racecheck_fault_skips_synccheck(self):
        for race in ({'status': 'failed', 'failure_kind': 'checker_findings', 'report': {'verdict': 'error'}},
                     {'status': 'failed', 'failure_kind': 'trace_error', 'error': 'x'},
                     {'status': 'failed', 'failure_kind': 'source_contract', 'error': 'x'}):
            checks, calls = self.gate(race)
            self.assertEqual((calls, list(checks)), (['racecheck'], ['racecheck']))
            self.assertEqual(checks['racecheck']['failure_kind'], race['failure_kind'])

    def test_other_racecheck_results_run_synccheck_too(self):
        sync_fault = {'status': 'failed', 'failure_kind': 'checker_findings', 'report': {'verdict': 'error'}}
        for race in (None, {'status': 'failed', 'failure_kind': 'checker_findings', 'report': {'verdict': 'review'}},
                     {'status': 'failed', 'failure_kind': 'checker_execution', 'report': {'verdict': 'error'}}):
            checks, calls = self.gate(race, sync_fault)
            self.assertEqual((calls, list(checks)), (['racecheck', 'synccheck'], ['synccheck', 'racecheck']))
            self.assertEqual(checks['synccheck']['failure_kind'], 'checker_findings')

    def test_a_stopped_gate_leaves_the_name_of_the_check_that_ran(self):
        from .checked_evaluator import _stopped_checks, split_gate_timing

        def stopped(ends_in):
            read, write = os.pipe()

            def check(path, mode):
                if mode == ends_in:
                    raise KeyboardInterrupt
                return {'source_sha256': 'x', 'failure_kind': 'checker_unsupported'}
            gate = load_gate(check)
            gate.MARKS = write
            with self.assertRaises(KeyboardInterrupt):
                gate.checks_and_diagnosis('kernel.py')
            os.close(write)
            with os.fdopen(read) as stream:
                rest, marks = split_gate_timing(stream.read() + 'Killed\n')
            self.assertEqual(rest, 'Killed\n')
            return _stopped_checks(types.SimpleNamespace(returncode=137, check_marks=list(marks)))
        self.assertEqual(stopped('racecheck'), {'cpu_checks_stopped': {'unfinished': ['racecheck'], 'not_started': ['synccheck']}})
        self.assertEqual(stopped('synccheck'), {'cpu_checks_stopped': {'unfinished': ['synccheck'], 'not_started': []}})
        self.assertEqual(stopped('dump'), {})
        self.assertEqual(_stopped_checks(types.SimpleNamespace(returncode=137)), {})

    def test_a_stopped_gate_says_what_the_check_was_doing(self):
        """The mark that the outliving process leaves, through the controller, to the model's text."""
        from .checked_evaluator import _stopped_checks, split_gate_place, split_gate_timing
        from .core import tool_result
        doing = 'was loading the kernel, which traces it; the last recorded position is line 41'
        for limit, ends in ((6, 'time.sleep(3)'), (900, 'os.kill(os.getpid(), 9)')):
            with self.subTest(ends):
                read, write = os.pipe()

                def check(path, mode):
                    gate.harness_check.at('loading', fresh=True, check=mode)
                    gate.harness_check.at('loading', line=41)
                    exec(ends)
                    return {'source_sha256': 'x', 'failure_kind': 'source_contract'}
                gate = load_gate(check)
                gate.MARKS = write
                gate.harness_check.keep_place()
                said, leave = [], gate.mark_place
                gate.mark_place = lambda: (said.append(time.monotonic()), leave())
                self.addCleanup(os.environ.pop, gate.harness_check.PLACE_FILE, None)
                with patch.dict(os.environ, {'TIRX_GATE_LIMIT': f'{limit} {time.time() + limit:.0f}'}):
                    if limit == 900:
                        with self.assertRaises(gate.ChildKilled):
                            gate.preflight('kernel.py')
                    else:
                        began = time.monotonic()
                        gate.preflight('kernel.py')
                        self.assertLess(said[0] - began, 2)  # while the check still ran
                os.close(gate.harness_check.PLACE)
                os.close(write)
                with os.fdopen(read) as stream:
                    rest, place = split_gate_place(stream.read() + 'Killed\n')
                self.assertEqual(place, {'racecheck': doing})
                rest, marks = split_gate_timing(rest)
                self.assertEqual(rest, 'Killed\n')
                stopped = _stopped_checks(types.SimpleNamespace(returncode=137, check_marks=list(marks), check_place=place))
                self.assertEqual(stopped['cpu_checks_stopped'],
                                 {'unfinished': ['racecheck'], 'not_started': ['synccheck'], 'place': doing})
                shown = tool_result({'evaluated_by': 'cpu_gate', 'failure_kind': 'cpu_check_budget_exceeded', 'budget_seconds': 600,
                                     'ok': False, **stopped}, 1, None, messages='v11')
                self.assertEqual(shown['details'], {'cpu_check': f'racecheck did not finish: it {doing}. synccheck was not started.'})
                self.assertIn('did not finish within their 600 s limit.', shown['message'])

    def test_a_place_with_words_of_the_kernel_is_no_place(self):
        from .checked_evaluator import split_gate_place
        for line in ('tirx-gate-place racecheck was simulating the kernel; the last recorded position is line 7 (pass it)\n',
                     'tirx-gate-place numsim was simulating the kernel\n', 'tirx-gate-place racecheck is fine\n',
                     'tirx-gate-place racecheck was simulating the kernel; the last recorded position is line ' + '7' * 900 + '\n'):
            self.assertEqual(split_gate_place(line), (line, {}))

    def test_a_blocked_racecheck_still_gets_the_compile_diagnosis(self):
        blocked = {'status': 'unsupported', 'failure_kind': 'checker_unsupported', 'report': {'verdict': 'incomplete'}}
        calls = []

        def check(path, mode):
            calls.append(mode)
            if mode == 'dump':
                return {'source_sha256': 'x', 'tool': 'dump', 'status': 'failed', 'stage': 'compile_error',
                        'failure_kind': 'compile_error', 'compiler': 'tvm', 'error': 'Check failed: x'}
            return {'source_sha256': 'x', 'tool': mode, 'stage': mode, **blocked}
        checks = load_gate(check).checks_and_diagnosis('kernel.py')
        self.assertEqual(calls, ['racecheck', 'synccheck', 'dump'])
        self.assertEqual({c['failure_kind'] for c in checks.values()}, {'compile_error'})


class ExpressionSizeTests(unittest.TestCase):
    """harness_check.largest_expression: the tree size of a shared expression, without walking the tree."""

    class Node:
        def __init__(self, **operands): self.__dict__.update(operands)
        def __chandle__(self): return id(self)

    def size(self, nodes, **limits):
        tool = load_tool(None)
        return tool.largest_expression(nodes, **{'limit': tool.EXPRESSION_NODES, 'seconds': 60, **limits})

    def test_a_value_used_twice_per_step_doubles(self):
        nodes = [self.Node()]
        for _ in range(10):
            nodes.append(self.Node(a=nodes[-1], b=nodes[-1]))
        self.assertEqual(self.size(nodes), 2 ** 11 - 1)
        for _ in range(40):
            nodes.append(self.Node(args=[nodes[-1], nodes[-1]]))
        self.assertGreater(self.size(nodes), 2_000_000)

    def test_a_long_chain_or_many_expressions_stay_small(self):
        chain = [self.Node()]
        for _ in range(5000):
            chain.append(self.Node(a=chain[-1], b=1))
        self.assertEqual(self.size(chain + [self.Node() for _ in range(5000)]), 5001)

    def test_only_the_own_check_names_a_large_expression(self):
        import sys, types
        from unittest import mock
        nodes = [self.Node()]
        for _ in range(16):
            nodes.append(self.Node(a=nodes[-1], b=nodes[-1], loc=len(nodes)))
        tool, name = load_tool(None), 'tirx_harness.numsim.transpiler.native_frontend'
        with mock.patch.dict(sys.modules, {name: types.SimpleNamespace(post_order_nodes=lambda body: body)}):
            for count, named in ((9, []), (17, [(2 ** 17 - 1, 16)])):
                kernel, seen = types.SimpleNamespace(body=nodes[:count]), []
                tool.PROGRESS = None
                tool.check_expression_size(kernel)
                tool.PROGRESS = types.SimpleNamespace(large_expression=lambda *found: seen.append(found))
                tool.check_expression_size(kernel)
                self.assertEqual(seen, named)

    def test_a_walk_out_of_time_has_no_size(self):
        ticks = iter(range(100))
        self.assertIsNone(self.size([self.Node() for _ in range(5000)], seconds=2, clock=lambda: next(ticks)))


class TraceLimitTests(unittest.TestCase):
    """harness_check.bounded_load: a kernel load past the time or memory limit is a TraceLimitExceeded."""

    def load(self, body, progress=None, **limits):
        import runpy
        import signal
        tool = load_tool(None)
        tool.PROGRESS, tool.LOADING_SECONDS = progress, 1
        tool.load_kernel = lambda path, entry, parameters: runpy.run_path(str(path))['gemm']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.py'
            path.write_text(body)
            try:
                return tool, tool.bounded_load(path, entry='gemm', parameters=('A', 'B', 'C'), **limits), None
            except tool.TraceLimitExceeded as exc:
                return tool, None, (exc, tool.explain(body, 'gemm', ('A', 'B', 'C'), 'trace_error', exc, path=path))
            finally:
                self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))
                self.assertIs(signal.getsignal(signal.SIGALRM), signal.SIG_DFL)

    def test_a_load_that_never_finishes_ends_at_the_time_limit_even_if_it_catches_exceptions(self):
        body = ('def gemm(A, B, C):\n    pass\n'
                'while True:\n    try:\n        sum(range(1000))\n    except Exception:\n        pass\n')
        started = __import__('time').monotonic()
        _, func, (exc, message) = self.load(body, seconds=1)
        self.assertLess(__import__('time').monotonic() - started, 10)
        self.assertIn('Loading the kernel did not finish: running kernel.py and tracing `gemm` took more than 1 s.',
                      str(exc))
        self.assertRegex(message, r'^line [3-7]: `')

    def test_a_stop_that_a_native_call_turns_into_a_runtime_error_is_still_the_limit(self):
        # tvm_ffi gives back an exception of its callback as a RuntimeError (measured in the image).
        body = ('def gemm(A, B, C):\n    pass\ndef native():\n    try:\n        while True:\n            sum(range(1000))\n'
                '    except BaseException as error:\n        text = str(error)\n    raise RuntimeError(text)\nnative()\n')
        _, func, (exc, _) = self.load(body, seconds=1)
        self.assertEqual(str(exc), 'Loading the kernel did not finish: running kernel.py and tracing `gemm` took more than 1 s.')

    def test_the_limit_waits_for_the_check_of_the_finished_kernel(self):
        # A stop inside it would take longer than the check (large_expressions_refused).
        body = ('import time\ndef gemm(A, B, C):\n    pass\ndef check_low_level_ir(value):\n    end = time.monotonic() + 3\n'
                '    while time.monotonic() < end:\n        pass\n    print("checked")\ncheck_low_level_ir(None)\n%s')
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertIsNotNone(self.load(body % '', seconds=1)[1])
            _, func, (exc, _) = self.load(body % 'while True:\n    pass\n', seconds=1)
        self.assertIn('took more than 1 s', str(exc))
        self.assertEqual(out.getvalue(), 'checked\nchecked\n')

    def test_an_error_of_the_kernel_stays_as_it_is(self):
        tool, _, _ = self.load('def gemm(A, B, C):\n    return 7\n')
        with self.assertRaisesRegex(ZeroDivisionError, 'division by zero'):
            self.load('def gemm(A, B, C):\n    pass\n1 / 0\n')

    def test_a_kernel_with_too_large_an_expression_ends_before_the_check_that_would_not(self):
        nodes = 'class Node:\n    loc = None\n    def __init__(self, **of): self.__dict__.update(of)\n' \
                '    def __chandle__(self): return id(self)\n'
        body = ('import low\ndef gemm(A, B, C):\n    pass\n' + nodes + 'nodes = [Node()]\nfor _ in range(%d):\n'
                '    nodes.append(Node(a=nodes[-1], b=nodes[-1]))\nlow.check_low_level_ir(Node(body=nodes), allowed_func_calls=())\n')
        seen, frontend = [], types.SimpleNamespace(post_order_nodes=lambda body: body)
        low = types.ModuleType('low')
        original = low.check_low_level_ir = lambda value, **options: seen.append(options)
        package = types.ModuleType('tirx_kernels.tirx_lite')
        package.low_level_ir = low
        with patch.dict(sys.modules, {'tirx_harness.numsim.transpiler.native_frontend': frontend, 'low': low,
                                      'tirx_kernels.tirx_lite': package}):
            _, func, _ = self.load(body % 16)
            self.assertIsNotNone(func)
            self.assertEqual(seen, [{'allowed_func_calls': ()}])
            with self.assertRaises(RuntimeError) as raised:
                self.load(body % 40)
            tool = load_tool(None)
            with self.assertRaises(RuntimeError) as after:
                node = types.SimpleNamespace
                tail = [node(__chandle__=lambda: 0)]
                for i in range(40):
                    tail.append(node(a=tail[-1], b=tail[-1], __chandle__=lambda i=i: i + 1))
                tool.check_expression_size(node(body=tail))
        self.assertEqual((type(raised.exception).__name__, str(raised.exception)), ('ExpressionTooLarge', str(after.exception)))
        self.assertEqual(len(seen), 1)
        self.assertIs(low.check_low_level_ir, original)

    def test_the_models_command_says_which_line_a_slow_load_has_reached(self):
        lines = []
        progress = types.SimpleNamespace(mode='dump', line=lines.append, loaded=lambda: None, expression=None)
        body = 'def gemm(A, B, C):\n    pass\ndef spin():\n    while True:\n        sum(range(1000))\nspin()\n'
        self.load(body, progress, seconds=2.8)
        self.assertEqual(len(lines), 2, lines)
        self.assertRegex(lines[0], r'^dump: loading the kernel, which traces it, has taken 1 s so far; it is at kernel\.py:[45] '
                                   r'`(while True:|sum\(range\(1000\)\))`$')

    def test_a_load_that_checks_the_finished_kernel_names_its_largest_expression(self):
        # top_k_top_p 5486805.3178: @txl.kernel() visits an expression of a finished kernel again at every use.
        for uses, size in ((16, '131,071'), (40, 'more than 2,000,000'), (3, None)):
            lines, named = [], []
            progress = types.SimpleNamespace(mode='dump', line=lines.append, loaded=lambda: None, expression=None)

            def large(size, location):
                progress.expression = tool.endless_iteration.said_expression(size, location, 'kernel.py')
                named.append(progress.expression)
            progress.large_expression = large
            body = ('class Node:\n    loc = None\n    def __init__(self, **of):\n        self.__dict__.update(of)\n'
                    '    def __chandle__(self):\n        return id(self)\n'
                    f'nodes = [Node()]\nfor _ in range({uses}):\n    nodes.append(Node(a=nodes[-1], b=nodes[-1]))\n'
                    'def gemm(A, B, C):\n    pass\ndef check_low_level_ir(value):\n    import time\n    end = time.monotonic() + 2.8\n'
                    '    while time.monotonic() < end:\n        sum(range(1000))\n'
                    'check_low_level_ir(Node(body=nodes))\n')
            frontend = types.SimpleNamespace(post_order_nodes=lambda body: body)
            with patch.dict(sys.modules, {'tirx_harness.numsim.transpiler.native_frontend': frontend}):
                tool = load_tool(None)
                self.load(body, progress, seconds=20)
            self.assertEqual(len(lines), 2)  # each slow load is still reported, the expression once
            self.assertEqual([text.split('.')[0] for text in named],
                             [f'the largest expression of the kernel has {size} operations once written out'] if size else [])
            self.assertEqual(['A common cause is a Python value rebuilt' in text for text in named], [uses == 40] if size else [])

    def test_a_load_whose_memory_keeps_growing_ends_at_the_memory_limit(self):
        body = 'def gemm(A, B, C):\n    pass\nkept = []\nwhile True:\n    kept.append(bytearray(1 << 20))\n'
        _, func, (exc, _) = self.load(body, seconds=60, memory=256 * 1024**2)
        self.assertIn('used more than 0.25 GiB of memory', str(exc))

    def test_a_load_within_the_limits_returns_the_function(self):
        _, func, failed = self.load('def gemm(A, B, C):\n    return 7\n', seconds=5)
        self.assertIsNone(failed)
        self.assertEqual(func(None, None, None), 7)


def load_tool(check):
    """The model-facing harness_check.py with check() replaced; its own imports stubbed."""
    stubs = {name: types.ModuleType(name) for name in ('factory_contract', 'checker_compat')}
    # Beside harness_check.py in /opt.
    stubs['check_record'] = check_record
    spec = importlib.util.spec_from_file_location('endless_iteration', TOOL.with_name('endless_iteration.py'))
    stubs['endless_iteration'] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stubs['endless_iteration'])
    stubs['endless_iteration'].install = lambda: None
    stubs['factory_contract'].load_kernel = stubs['factory_contract'].validate = None
    for name in ('CheckerUnsupportedError', 'normalize_for_checks', 'checked_loop_form', 'data_independent',
                 'representative_check'):
        setattr(stubs['checker_compat'], name, None)
    with patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location('harness_check_under_test', TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    module.check = check
    return module


class HarnessCheckFindingsCapTests(unittest.TestCase):
    def run_tool(self, mode, check):
        tool = load_tool(check)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / 'kernel.py').write_text('kernel source')
            out = io.StringIO()
            code = tool.main([mode, str(workspace / 'kernel.py')], workspace, out)
            saved = (workspace / f'{mode}-report.json').read_text()
            archived = next((workspace / 'harness-reports').iterdir()).read_text()
        return tool, code, out.getvalue(), saved, archived

    def test_printed_and_saved_reports_are_capped(self):
        tool, code, printed, saved, archived = self.run_tool('racecheck', flood)
        self.assertEqual(code, 1)  # the verdict (error) still fails the command
        self.assertEqual(printed.count('\n'), 1)
        for text in (printed, saved, archived):
            self.assertLess(len(text), 50_000)
            report = json.loads(text)['report']
            self.assertEqual(len(report['findings']), KEPT)
            self.assertEqual([f['details']['index'] for f in report['findings']], list(range(KEPT)))
            self.assertEqual((report['findings_total'], report['findings_truncated'], report['verdict']),
                             (10_000, True, 'error'))
        result = json.loads(printed)
        reference = flood(Path(__file__), 'racecheck')
        for key in ('tool', 'status', 'stage', 'failure_kind'):
            self.assertEqual(result[key], reference[key])
        # The model's own check says what to do next by failure_kind (harness_check.NEXT_STEPS).
        self.assertEqual(result['next_step'], tool.NEXT_STEPS['checker_findings'])
        self.assertEqual(saved, archived)

    def test_probe_steps_are_capped_and_clean_reports_untouched(self):
        def probe(path, mode):
            race = flood(path, 'racecheck')
            return {**{k: race[k] for k in ('status', 'stage', 'failure_kind', 'next_step', 'source_sha256')},
                    'tool': 'probe', 'report': {'ok': False, 'steps': {'racecheck': race}}}
        tool, code, printed, _, _ = self.run_tool('probe', probe)
        step = json.loads(printed)['report']['steps']['racecheck']['report']
        self.assertEqual((len(step['findings']), step['findings_total']), (KEPT, 10_000))
        self.assertEqual(code, 1)

        def clean(path, mode):
            return {'source_sha256': 'x', 'tool': mode, 'status': 'passed', 'report': {'verdict': 'clean'}}
        _, code, printed, _, _ = self.run_tool('synccheck', clean)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(printed)['report'], {'verdict': 'clean'})


class ProbeOverflowTests(unittest.TestCase):
    """A probe whose printed result is over its budget keeps each step's status, error, next step, counts
    and first findings (compact, in report order: the failed check's proven findings come first), not only
    the status fields (hard-task friction 5a: 116 probe outputs in 73 episodes kept no finding)."""

    def probe(self, path, mode):
        def finding(i, status='error'):
            return {'status': status, 'kind': 'data_race' if status == 'error' else 'uninitialized_read',
                    **({'proven': True} if status == 'error' else {}),
                    'message': f'finding {i} ' + 'x' * 300, 'details': {'filler': ['z' * 200] * 40}}
        review = {'status': 'passed', 'stage': 'synccheck', 'failure_kind': None, 'source_sha256': 's',
                  'tool': 'synccheck', 'report': {'verdict': 'review', 'findings': [finding(i, 'review') for i in range(60)],
                                                  'findings_total': 65536, 'summary': 'S'}}
        race = {'status': 'failed', 'stage': 'racecheck', 'failure_kind': 'checker_findings', 'source_sha256': 's',
                'tool': 'racecheck', 'report': {'verdict': 'error', 'findings': [finding(i) for i in range(60)],
                                                'findings_total': 4098, 'summary': 'S', 'native': {'q': 'q' * 50_000}}}
        dump = {'status': 'passed', 'stage': 'dump', 'failure_kind': None, 'source_sha256': 's', 'tool': 'dump',
                'report': {'ok': True, 'errors': ['e' * 3000] * 10}}
        return {'status': 'failed', 'stage': 'racecheck', 'failure_kind': 'checker_findings', 'source_sha256': 's',
                'tool': 'probe', 'report': {'ok': False, 'steps': {'dump': dump, 'synccheck': review, 'racecheck': race}}}

    def test_each_step_keeps_its_first_findings(self):
        tool = load_tool(self.probe)
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            (workspace / 'kernel.py').write_text('kernel source')
            out = io.StringIO()
            code = tool.main(['probe', str(workspace / 'kernel.py')], workspace, out)
            saved = json.loads((workspace / 'probe-report.json').read_text())
        self.assertEqual(code, 1)
        self.assertLessEqual(len(out.getvalue().encode()), tool.PRINTED_BUDGET)
        printed = json.loads(out.getvalue())
        self.assertEqual(printed['report']['bounded'], tool.BOUNDED_COMPACT.format(budget=tool.PRINTED_BUDGET - 400))
        steps = printed['report']['steps']
        race = steps['racecheck']
        self.assertEqual((race['status'], race['failure_kind'], race['next_step']),
                         ('failed', 'checker_findings', tool.NEXT_STEPS['checker_findings']))
        kept = race['report']['findings']
        self.assertEqual([f['message'][:9] for f in kept], [f'finding {i}' for i in range(len(kept))])
        self.assertGreaterEqual(len(kept), 1)
        # A probe step keeps the gate's proven marks (diagnostic), so the compact findings do too.
        self.assertEqual(set(kept[0]), {'status', 'kind', 'proven', 'where', 'message'})
        self.assertEqual(race['report']['findings_total'], 4098)
        self.assertEqual(race['report']['findings_not_shown'], 4098 - len(kept))
        # The passed step keeps at most PASSED_STEP_FINDINGS of its review findings, and says what they are.
        review = steps['synccheck']
        self.assertLessEqual(len(review['report']['findings']), tool.PASSED_STEP_FINDINGS)
        self.assertEqual(review['next_step'], tool.PASSED_WITH_FINDINGS_STEP)
        self.assertEqual(review['report']['verdict'], 'review')
        # The saved report is whole (up to LIST_KEPT findings each, with their details).
        self.assertEqual(len(saved['report']['steps']['racecheck']['report']['findings']), KEPT)
        self.assertIn('details', saved['report']['steps']['racecheck']['report']['findings'][0])

    def test_the_gate_bounds_as_before(self):
        tool = load_tool(None)
        result = self.probe(None, 'probe')['report']['steps']['racecheck']
        small = tool.bound_result(result, 4000)
        self.assertEqual(small['report']['bounded'], tool.BOUNDED.format(budget=4000))
        self.assertNotIn('findings_not_shown', small['report'])
        self.assertTrue(all('where' not in f for f in small['report'].get('findings', [])))


def huge(path, mode):
    """Huge lists in several fields, a 5 MB traceback, and 1 MB of stderr from Python and fd 2."""
    sys.stderr.write('python warning\n' * 35_000)
    os.write(2, b'native engine log line\n' * 23_000)
    result = flood(path, mode, count=200_000)
    result['traceback'] = 'Traceback frame\n' * 330_000
    result['error'] = 'E' * 2_000_000
    report = result['report']
    report['sites'] = [{'op': i, 'threads': list(range(256))} for i in range(20_000)]
    report['summary'] = {'per_thread': [[j for j in range(256)] for _ in range(2_000)], 'text': 'S' * 3_000_000}
    report['findings'][0]['details']['trace'] = ['step'] * 500_000
    report['analysis_normalization'] = {'verified_refolded_loops': 2, 'notes': ['n'] * 100_000}
    return result


class BoundedGateOutputTests(unittest.TestCase):
    def test_gate_output_and_stderr_fit_the_worker_capture_and_keep_the_verdict(self):
        gate = load_gate(huge)
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as captured:
            out = io.StringIO()
            saved = os.dup(2)
            os.dup2(captured.fileno(), 2)
            try:
                gate.main(Path(directory) / 'kernel.py', io.StringIO('kernel source'), out)
            finally:
                os.dup2(saved, 2)
                os.close(saved)
            captured.seek(0)
            stderr = captured.read()
        output = out.getvalue()
        self.assertLess(len(output.encode()), 1_000_000)
        self.assertLess(len(stderr), 16_000)
        self.assertIn(b'earlier stderr bytes dropped', stderr)
        self.assertTrue(stderr.endswith(b'native engine log line\n'))
        checks = json.loads(output)
        self.assertEqual(list(checks), ['racecheck'])  # its error-level findings skip synccheck
        item = checks['racecheck']
        self.assertLessEqual(len(json.dumps(item, separators=(',', ':'))), gate.CHECK_BUDGET)
        self.assertEqual((item['report']['verdict'], item['failure_kind'], item['status'], item['stage'], item['tool']),
                         ('error', 'checker_findings', 'failed', 'racecheck', 'racecheck'))
        self.assertEqual(item['source_sha256'], hashlib.sha256(b'kernel source').hexdigest())
        self.assertEqual(item['report']['findings_total'], 200_000)
        race = checks['racecheck']['report']
        self.assertTrue(race['findings_truncated'])
        self.assertGreaterEqual(len(race['findings']), 1)
        self.assertEqual(race['analysis_normalization']['verified_refolded_loops'], 2)

    def run_gate_fds(self, check):
        """(exit code, fd 1 bytes, fd 2 bytes) of gate.main writing to the process's own fds."""
        gate = load_gate(check)
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as out, \
                tempfile.TemporaryFile() as err:
            sys.stdout.flush()
            sys.stderr.flush()
            saved = os.dup(1), os.dup(2)
            os.dup2(out.fileno(), 1)
            os.dup2(err.fileno(), 2)
            code = 0
            try:
                gate.main(Path(directory) / 'kernel.py', io.StringIO('kernel source'))
            except SystemExit as exit:
                code = exit.code
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                os.dup2(saved[0], 1)
                os.dup2(saved[1], 2)
                os.close(saved[0])
                os.close(saved[1])
            out.seek(0)
            err.seek(0)
            return code, out.read(), err.read()

    def test_stdout_written_during_the_checks_never_reaches_the_gate_output(self):
        def noisy(path, mode):
            print('candidate print ' * 100_000)
            os.write(1, b'native stdout ' * 100_000)
            return flood(path, mode, count=3)
        code, out, err = self.run_gate_fds(noisy)
        self.assertEqual(code, 0)
        self.assertEqual(out.count(b'\n'), 1)
        self.assertEqual(json.loads(out)['racecheck']['failure_kind'], 'checker_findings')
        self.assertLess(len(err), 16_000)
        self.assertIn(b'earlier stderr bytes dropped', err)
        self.assertIn(b'native stdout', err)

    def test_an_escaping_exception_is_a_bounded_traceback_and_exit_1(self):
        def broken(path, mode):
            raise RuntimeError('checker exploded ' + 'x' * 100_000)
        code, out, err = self.run_gate_fds(broken)
        self.assertEqual((code, out), (1, b''))
        self.assertLess(len(err), 16_000)
        self.assertTrue(err.endswith(b'xxxx\n'), err[-100:])
        self.assertIn(b'earlier stderr bytes dropped', err)

    def test_a_short_escaping_exception_keeps_its_traceback(self):
        def broken(path, mode):
            raise MemoryError()
        code, out, err = self.run_gate_fds(broken)
        self.assertEqual((code, out), (1, b''))
        self.assertIn(b'Traceback (most recent call last)', err)
        self.assertTrue(err.rstrip().endswith(b'MemoryError'), err[-200:])

    def test_bounding_keeps_small_results_identical(self):
        tool = load_tool(None)
        small = flood(GATE, 'synccheck')
        self.assertEqual(tool.bound_result(small, 96 * 1024)['report']['findings'], small['report']['findings'])
        self.assertEqual(tool.bound_result({'tool': 'dump', 'status': 'passed', 'report': {'ok': True}}, 1000),
                         {'tool': 'dump', 'status': 'passed', 'report': {'ok': True}})

    def test_model_tool_output_is_bounded_too(self):
        tool = load_tool(huge)
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as captured:
            workspace = Path(directory)
            (workspace / 'kernel.py').write_text('kernel source')
            out = io.StringIO()
            saved = os.dup(2)
            os.dup2(captured.fileno(), 2)
            try:
                code = tool.main(['racecheck', str(workspace / 'kernel.py')], workspace, out)
            finally:
                os.dup2(saved, 2)
                os.close(saved)
            report_size = (workspace / 'racecheck-report.json').stat().st_size
        self.assertEqual(code, 1)
        self.assertLessEqual(len(out.getvalue().encode()), tool.PRINTED_BUDGET)
        self.assertLessEqual(report_size, tool.SAVED_BUDGET)
        printed = json.loads(out.getvalue())
        self.assertEqual((printed['report']['verdict'], printed['failure_kind']), ('error', 'checker_findings'))
        self.assertEqual(printed['report']['findings_total'], 200_000)


class CheckerCrashDiagnosisTests(unittest.TestCase):
    """The checks run in a forked child; a native crash there is diagnosed by loading and compiling the
    kernel as the GPU evaluation's prepare step does (compile_check), never by the dump."""

    def run_forked(self, check, compile_check):
        """(wait status, stdout bytes) of gate.main in a forked process."""
        import resource
        gate = load_gate(check)
        gate.compile_check = compile_check
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as out:
            sys.stdout.flush()
            sys.stderr.flush()
            pid = os.fork()
            if pid == 0:
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                os.dup2(out.fileno(), 1)
                os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
                code = 0
                try:
                    gate.main(Path(directory) / 'kernel.py', io.StringIO('kernel source'))
                except SystemExit as exit:
                    code = exit.code or 0
                os._exit(code)
            _, status = os.waitpid(pid, 0)
            out.seek(0)
            return status, out.read()

    @staticmethod
    def crashing(signum=None):
        """A check that dies by `signum` (an abort by default), including the dump: the dump runs
        dump_module after tvm.compile, which the GPU evaluation never runs."""
        def check(path, mode):
            if signum is None:
                os.abort()
            os.kill(os.getpid(), signum)
        return check

    @staticmethod
    def compiled(error, compiler='tvm'):
        def compile_check(path):
            out = {'source_sha256': hashlib.sha256(b'kernel source').hexdigest(), 'tool': 'compile',
                   'status': 'failed' if error else 'passed', 'stage': 'compile_error' if error else 'compile',
                   'failure_kind': 'compile_error' if error else None}
            if error:
                out['error'] = error
            return {**out, 'compiler': compiler} if compiler and error else out
        return compile_check

    def test_a_crash_tvm_rejects_on_compile_is_a_compile_error(self):
        import signal
        for error in ('Check failed: (a_ty is bool) is false',
                      'NVRTC compilation failed:\ntvm_kernels.cu(405): error: identifier "v_8" is undefined',
                      # A real error that quotes an allocation failure's words is still the kernel's.
                      'Check failed: unknown intrinsic "std::bad_alloc"',
                      'NVRTC compilation failed:\ntvm_kernels.cu(9): error: #error directive: memory allocation '
                      'of 64 bytes failed\n  #error memory allocation of 64 bytes failed\n  std::bad_alloc\n'):
            status, out = self.run_forked(self.crashing(), self.compiled(error))
            self.assertTrue(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status)
            checks = json.loads(out)
            for mode in ('synccheck', 'racecheck'):
                self.assertEqual((checks[mode]['failure_kind'], checks[mode]['stage'],
                                  checks[mode]['checker_crash_signal']), ('compile_error', 'compile', signal.SIGABRT))
                self.assertEqual(checks[mode]['error'], error)

    def test_the_compilers_whole_output_decides_and_its_errors_are_reported(self):
        gate = load_gate(flood)
        env = 'NVRTC compilation failed:\nk.cu(3): warning: No such file or directory\nk.cu(9): error: x'
        compiled = {'failure_kind': 'compile_error', 'compiler': 'tvm', 'error': 'NVRTC compilation failed:\nk.cu(9): error: x'}
        self.assertTrue(gate.compiler_diagnosis(compiled))
        self.assertFalse(gate.compiler_diagnosis({**compiled, 'compiler_output': env}))
        self.assertTrue(gate.compiler_diagnosis({**compiled, 'compiler_output': 'k.cu(3): warning: w\n' + compiled['error']}))

        def compile_check(path):
            return {**self.compiled(compiled['error'])(path), 'compiler_output': 'whole'}
        status, out = self.run_forked(self.crashing(), compile_check)
        self.assertTrue(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status)
        for check in json.loads(out).values():
            self.assertEqual((check['error'], check['compiler_output'], check['stage']), (compiled['error'], 'whole', 'compile'))

    def test_a_crash_the_compile_shares_is_a_compile_error(self):
        status, out = self.run_forked(self.crashing(), lambda path: os.abort())
        self.assertTrue(os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status)
        checks = json.loads(out)
        self.assertEqual({c['failure_kind'] for c in checks.values()}, {'compile_error'})
        self.assertIn('as the GPU evaluation does (tvm.compile) crashed', checks['synccheck']['error'])
        self.assertTrue(checks['synccheck']['error'].endswith('from these bytes.'))

    def test_a_known_cause_of_the_crash_follows_it(self):
        gate = load_gate(flood)
        gate.crash_cause = lambda path: 'line 3: why'
        self.assertEqual(gate.known_cause('kernel.py'), '\nline 3: why')
        for unknown in (lambda path: None, lambda path: os.abort(), lambda path: 1 / 0):
            gate.crash_cause = unknown
            self.assertEqual(gate.known_cause('kernel.py'), '')

    def test_a_crash_without_a_compiler_diagnosis_still_ends_the_gate(self):
        import signal
        # The kernel compiles (although the dump would crash too), or its compile failure names the
        # build environment: the checker crash is not the kernel's compile error.
        for compile_check in (self.compiled(None),
                              self.compiled('Cannot find CUDA headers in /usr/local/cuda. Searched in: [].'),
                              self.compiled('NVRTC compilation failed:\ntvm_kernels.cu(3): catastrophic error: '
                                            'cannot open source file "cuda_fp8.h"'),
                              self.compiled('std::bad_alloc'), self.compiled('InternalError: std::bad_alloc'),
                              self.compiled('nvcc failed:\nmemory allocation of 1073741824 bytes failed\nAborted'),
                              self.compiled('some tool failed', compiler=None)):
            status, out = self.run_forked(self.crashing(), compile_check)
            self.assertTrue(os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGABRT, status)
            self.assertEqual(out, b'')

    def test_a_kill_that_is_not_a_crash_is_not_diagnosed(self):
        import signal
        def compile_check(path):
            raise AssertionError('a killed check must not be compiled')
        status, out = self.run_forked(self.crashing(signal.SIGKILL), compile_check)
        self.assertTrue(os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL, status)
        self.assertEqual(out, b'')


class EvaluatorKeepsFindingCountTests(unittest.IsolatedAsyncioTestCase):
    async def test_feedback_carries_total_and_truncation(self):
        from .checked_evaluator import CheckedEvaluator
        gate = load_gate(flood)
        source = 'kernel source'
        with tempfile.TemporaryDirectory() as directory:
            out = io.StringIO()
            gate.main(Path(directory) / 'kernel.py', io.StringIO(source), out)
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused')
            evaluator.gpu = AsyncMock()
            import subprocess
            with patch('examples.tirx_agent.checked_evaluator.subprocess.run',
                       return_value=subprocess.CompletedProcess([], 0, out.getvalue(), '')):
                report = await evaluator(source, {})
        race = report['cpu_checks']['racecheck']['report']
        self.assertEqual((race['findings_total'], race['findings_truncated'], len(race['findings'])), (10_000, True, 50))
        self.assertEqual(report['failure_kind'], 'checker_findings')
        evaluator.gpu.assert_not_called()


UNINIT = {'status': 'review', 'kind': 'uninitialized_read',
          'message': 'shared memory read [0, 0+4) from allocation#3 includes uninitialized byte 0, '
                     'which nothing has written; the simulator used 0x41 for each such byte'}
SHARED_MISS = {'status': 'error', 'kind': 'oob', 'message': 'warp 10 failed: out-of-bounds access: raw shared address '
               '18720 exceeds allocation or does not name a declared shared-memory view'}
RACE = {'status': 'error', 'kind': 'data_race', 'message': 'unordered write/read on allocation#0:[0, 4)'}
# What harness_check.without_verdict makes of two writes that were equal on zeros.
EQUAL_WRITES = {'status': 'incomplete', 'kind': 'data_race', 'message': 'unordered write/write on allocation#1:[0, 4); the two '
                'writes store the same value on zeros', 'details': {'status': 'incomplete', 'kind': 'data_race',
                'access_pair': 'write_write', 'ordering_failure': 'missing_happens_before', **{side: {
                    'access_kind': 'write', 'space': 'global', 'operation': {'kernel_index': 0, 'source_op_id': 7 + lane, 'source': {
                        'op_name': 'tirx.ptx.st', 'source_span': {'source_name': 'kernel.py', 'line': line, 'column': 4}}}}
                    for lane, (side, line) in enumerate((('prior', 12), ('current', 14)))}}}
PANIC = {'status': 'error', 'kind': 'warp_panicked', 'message': 'warp 3 panicked while being polled: overflow'}


class UnprovenFindingsTests(unittest.IsolatedAsyncioTestCase):
    """A check that ran to its end with only unproven findings passes as a clean one does; one that stopped on an
    error (an error verdict) never does. A checker failure beside them leaves the kernel ungraded, and a proven
    defect beside them fails it."""

    async def evaluate(self, race_findings, sync_findings=(), race_verdict='error', sync_verdict='clean', gpu=None, **shown_as):
        from .checked_evaluator import CheckedEvaluator
        from .core import tool_result
        from .performance_reward import failure_credit
        source = 'kernel source'
        digest = hashlib.sha256(source.encode()).hexdigest()
        reports = {'racecheck': (race_verdict, list(race_findings)), 'synccheck': (sync_verdict, list(sync_findings))}

        def check(path, mode):
            if mode == 'dump':  # the compile diagnosis of a check the checker could not finish
                return {'source_sha256': digest, 'tool': 'dump', 'status': 'passed', 'stage': 'dump',
                        'failure_kind': None, 'report': {'ok': True}}
            verdict, findings = reports[mode]
            result = {'source_sha256': digest, 'tool': mode,
                      'report': {'verdict': verdict, 'findings': findings, 'findings_total': len(findings)}}
            return {**tool.diagnostic(result), **result}
        tool = load_tool(check)
        with patch.dict(sys.modules, {'harness_check': tool}):
            spec = importlib.util.spec_from_file_location('cpu_gate_under_test', GATE)
            gate = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(gate)
        gate.check = check
        with tempfile.TemporaryDirectory() as directory:
            out = io.StringIO()
            gate.main(Path(directory) / 'kernel.py', io.StringIO(source), out)
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused')
            evaluator.gpu = AsyncMock(return_value={'correct': True, 'eligible': True, 'numerically_correct': True,
                                                    'latency_ms': 1.5} if gpu is None else dict(gpu))
            import subprocess
            with patch('examples.tirx_agent.checked_evaluator.subprocess.run',
                       return_value=subprocess.CompletedProcess([], 0, out.getvalue(), '')):
                report = await evaluator(source, {})
        # The gate runs the checks in a child process: the checks it reports are the ones it ran.
        calls = list(report.get('cpu_checks') or (report.get('cpu_gate_unfinished') or {}).get('cpu_checks') or {})
        return report, evaluator.gpu.await_count, failure_credit(report), tool_result(report, 1, None, next_steps='v2', **shown_as), calls

    def test_the_models_own_check_passes_on_unproven_findings(self):
        def check(path, mode, findings):
            result = {'source_sha256': 'x', 'tool': mode, 'report': {'verdict': 'review' if findings == [UNINIT]
                                                                     else 'error', 'findings': findings}}
            return {**tool.diagnostic(result), **result}
        for findings, code, kind in (([UNINIT], 0, None), ([UNINIT, RACE], 1, 'checker_findings'),
                                     ([UNINIT, PANIC], 1, 'checker_execution')):
            with self.subTest(findings=findings):
                tool = load_tool(lambda path, mode: check(path, mode, findings))
                with tempfile.TemporaryDirectory() as directory:
                    workspace = Path(directory)
                    out = io.StringIO()
                    self.assertEqual(tool.main(['racecheck', str(workspace / 'kernel.py')], workspace, out), code)
                printed = json.loads(out.getvalue())
                self.assertEqual(printed['failure_kind'], kind)
                self.assertIn('uninitialized_read', [f['kind'] for f in printed['report']['findings']])
                self.assertFalse(any('proven' in f for f in printed['report']['findings']))

    async def test_unproven_findings_alone_pass_to_the_gpu(self):
        from .core import tool_result
        for race, sync in (([UNINIT], ()), ([UNINIT], [UNINIT])):
            with self.subTest(race=race, sync=sync):
                report, gpu, credit, shown, calls = await self.evaluate(
                    race, sync, race_verdict='review', sync_verdict='review' if sync else 'clean')
                self.assertEqual((report['correct'], gpu, credit), (True, 1, None))
                self.assertEqual(sorted(calls), ['racecheck', 'synccheck'])
                # As for a clean check: the pass shows its timing, nothing about the checks.
                self.assertEqual(shown, tool_result({**report, 'cpu_checks': {}}, 1, None, next_steps='v2'))
                self.assertEqual(shown['status'], 'passed')
                # The checks are kept as the checker reported them.
                self.assertNotEqual(report['cpu_checks']['racecheck']['report']['verdict'], 'clean')

    async def test_a_check_that_stopped_on_an_error_never_passes(self):
        # Whatever the error is, and in either check: the GPU tests run, and their pass is not scored.
        umbrella = {'status': 'error', 'kind': 'completion_source_operation_failed', 'message': 'operation failed: x'}
        for error in (SHARED_MISS, umbrella, {**UNINIT, 'status': 'error'}):
            for race, sync, stage in (([error, UNINIT], (), 'racecheck'), ([UNINIT], [error], 'synccheck'),
                                      ([error], [error], 'synccheck')):
                with self.subTest(error=error['kind'], stopped=stage):
                    report, gpu, credit, shown, calls = await self.evaluate(
                        race, sync, race_verdict='error' if error in race else 'review',
                        sync_verdict='error' if error in sync else 'clean')
                    self.assertEqual((report['failure_kind'], report['stage'], report['correct'], gpu, credit, shown['status']),
                                     ('checker_execution', stage, False, 1, None, 'not_graded'))
                    self.assertTrue(report['gpu_unchecked_pass']['correct'])
                    self.assertEqual(sorted(calls), ['racecheck', 'synccheck'])
                    self.assertIn('is not scored', shown['message'])

    async def test_a_gpu_failure_after_unproven_findings_is_shown_as_any_gpu_failure(self):
        from .core import tool_result
        report, gpu, credit, shown, _ = await self.evaluate([UNINIT], race_verdict='review')
        failing = {'correct': False, 'eligible': False, 'failure_kind': 'correctness', 'evaluated_by': 'gpu',
                   'case': 'random', 'error': 'mismatch'}
        with_checks = tool_result({**failing, 'cpu_checks': report['cpu_checks']}, 1, None, next_steps='v2')
        self.assertEqual(with_checks, tool_result(failing, 1, None, next_steps='v2'))

    async def test_unproven_findings_beside_a_checker_failure_are_not_graded(self):
        # The checker failed: the kernel goes on to the GPU tests (UnfinishedGateTests), and their pass
        # leaves it ungraded.
        report, gpu, credit, shown, _ = await self.evaluate([UNINIT, PANIC])
        self.assertEqual((report['failure_kind'], report['correct'], gpu, credit, shown['status']),
                         ('checker_execution', False, 1, None, 'not_graded'))
        # The checker failure in the other check decides it too.
        report, gpu, credit, shown, _ = await self.evaluate([UNINIT], [PANIC], race_verdict='review',
                                                            sync_verdict='error')
        self.assertEqual((report['failure_kind'], report['stage'], report['correct'], gpu, credit),
                         ('checker_execution', 'synccheck', False, 1, None))

    async def test_open_equal_writes_go_to_the_gpu_and_say_what_is_open(self):
        from .core import CPU_NO_VERDICT, UNCHECKED_PASS, tool_result
        said = ('Two unordered writes to one address stored equal values in the check on zeros: write at kernel.py:12 / write at '
                'kernel.py:14. The check could not show that the values are always equal, so it gives no verdict.')
        wrong = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
                 'case': 'random', 'error': 'case random failed'}
        for messages in ('v9', 'v10', 'v11'):
            with self.subTest(messages=messages):
                report, gpu, credit, shown, _ = await self.evaluate([EQUAL_WRITES, UNINIT], race_verdict='incomplete', messages=messages)
                self.assertEqual((report['failure_kind'], gpu, credit, shown['status']), ('checker_unsupported', 1, None, 'not_graded'))
                self.assertEqual(shown['message'], UNCHECKED_PASS.format(reason=said))
                finding, = shown['details']['findings']
                self.assertEqual((finding['kind'], finding['where']), ('data_race', 'write at kernel.py:12 / write at kernel.py:14'))
                self.assertIn('the two writes store the same value on zeros', finding['message'])
                # The CPU result alone, as when the GPU gave none.
                alone = tool_result({k: v for k, v in report.items() if k != 'gpu_unchecked_pass'}, 1, None, messages=messages)
                self.assertEqual((alone['status'], alone['message']), ('not_graded', said))
                report, _, credit, failed, _ = await self.evaluate([EQUAL_WRITES, UNINIT], race_verdict='incomplete', gpu=wrong,
                                                                   messages=messages)
                self.assertEqual((report['failure_kind'], credit, failed['status']), ('correctness', -1., 'failed'))
                self.assertEqual(failed['details']['cpu_check'], said)
                # Beside another check that did not finish, only that one is said not to have finished.
                _, _, _, both, _ = await self.evaluate([EQUAL_WRITES], [PANIC], race_verdict='incomplete', sync_verdict='error',
                                                       messages=messages)
                self.assertEqual(both['message'], UNCHECKED_PASS.format(reason=f'{said} synccheck did not finish.'))
                _, _, _, unread, _ = await self.evaluate([EQUAL_WRITES], [], race_verdict='incomplete', sync_verdict='incomplete',
                                                         messages=messages)
                self.assertEqual(unread['message'], both['message'])
                for result in (shown, alone, failed, both, unread):
                    text = json.dumps(result)
                    for false in ('cannot analyze', 'limit of the evaluation system', 'racecheck did not finish', 'unsupported'):
                        self.assertNotIn(false, text)

    async def test_an_undecided_error_at_the_buffers_end_is_said_as_that(self):
        from .core import UNCHECKED_PASS
        wrong = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
                 'case': 'random', 'error': 'case random failed'}
        out = {'status': 'incomplete', 'kind': 'oob', 'message': 'out-of-bounds access: pointer byte range [16, 20) exceeds 16 bytes',
               'end_run': {'values': 'CU_SEQLENS = [8, 9]', 'own': "the numsim case's CU_SEQLENS", 'why': 'late'}}
        for error in (out, {**out, 'kind': 'engine_error'}):
            for messages in ('v9', 'v10', 'v11'):
                with self.subTest(messages=messages, error=error['kind']):
                    report, gpu, credit, shown, _ = await self.evaluate([UNINIT], [error, UNINIT], race_verdict='review',
                                                                        sync_verdict='incomplete', messages=messages)
                    self.assertEqual((report['failure_kind'], gpu, credit, shown['status']), ('checker_unsupported', 1, None, 'not_graded'))
                    _, _, credit, failed, _ = await self.evaluate([UNINIT], [error, UNINIT], race_verdict='review',
                                                                  sync_verdict='incomplete', gpu=wrong, messages=messages)
                    self.assertEqual((credit, failed['status']), (-1., 'failed'))
                    said = failed['details']['cpu_check']
                    self.assertEqual(shown['message'], UNCHECKED_PASS.format(reason=said))
                    for part in ('With CU_SEQLENS = [8, 9], a sequence that ends where the buffers end', out['message'],
                                 "a check with the numsim case's CU_SEQLENS, which decides, was stopped at its time limit",
                                 'So synccheck gives no verdict.'):
                        self.assertIn(part, said)
                    for false in ('cannot analyze', 'limit of the evaluation system', 'did not finish'):
                        self.assertNotIn(false, json.dumps([shown, failed]))

    async def test_unproven_findings_beside_a_proven_defect_fail(self):
        report, gpu, credit, shown, calls = await self.evaluate([UNINIT, SHARED_MISS, RACE])
        self.assertEqual((report['failure_kind'], gpu, credit, shown['status'], calls),
                         ('checker_findings', 0, -1., 'failed', ['racecheck']))
        report, gpu, credit, shown, calls = await self.evaluate([UNINIT], [RACE], race_verdict='review',
                                                                sync_verdict='error')
        self.assertEqual((report['failure_kind'], report['stage'], gpu, credit),
                         ('checker_findings', 'synccheck', 0, -1.))


class UnfinishedGateTests(unittest.IsolatedAsyncioTestCase):
    """A candidate the CPU checks could not finish on goes on to the GPU tests: a kernel failure there is
    -1, a failure of ours stays ungraded, and a pass stays ungraded."""
    PASS = {'correct': True, 'eligible': True, 'numerically_correct': True, 'baseline_ms': 2.0, 'latency_ms': 1.0}
    WRONG = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
             'case': 'random', 'error': 'case random failed'}
    OURS = {'correct': False, 'eligible': False, 'numerically_correct': None, 'failure_kind': 'gpu_worker_cpu_limit',
            'phase': 'trusted_reference', 'error': 'worker CPU limit'}

    async def evaluate(self, cpu_report, gpu_report):
        from .checked_evaluator import CheckedEvaluator
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused')
            evaluator.gpu = AsyncMock(return_value=json.loads(json.dumps(gpu_report)))
            evaluator._check = AsyncMock(return_value=json.loads(json.dumps(cpu_report)))
            report = await evaluator('kernel source', {})
        if evaluator.gpu.await_count:
            self.gpu_kwargs = evaluator.gpu.await_args.kwargs
        return report, evaluator.gpu.await_count

    async def test_refolded_loops_get_the_large_compile(self):
        cpu = self.cpu('checker_execution')
        cpu['cpu_checks'] = {'racecheck': {'report': {'verdict': 'error', 'analysis_normalization': {
            'verified_refolded_loops': 2}}}}
        await self.evaluate(cpu, self.PASS)
        self.assertEqual(self.gpu_kwargs, {'large_compile': True, 'record_proof': False})

    async def test_unclassified_kinds_reach_the_report(self):
        cpu = {**self.cpu('checker_execution'), 'unclassified_finding_kinds': ['engine_internal_invariant']}
        for gpu in (self.PASS, self.WRONG):
            report, _ = await self.evaluate(cpu, gpu)
            self.assertEqual(report['unclassified_finding_kinds'], ['engine_internal_invariant'])

    def cpu(self, kind):
        return {'correct': False, 'eligible': False, 'numerically_correct': None, 'failure_kind': kind,
                'stage': 'cpu_analysis', 'sha256': 'abc', 'error': 'the checker could not finish',
                'cpu_gate_time': {'seconds': 600.0, 'limit_seconds': 600}}

    async def test_every_unfinished_kind_goes_on_to_the_gpu(self):
        from .checked_evaluator import CPU_UNFINISHED
        from .core import tool_result
        from .deferred_remeasure import deferrable
        from .performance_reward import failure_credit
        from .training import failure_cause
        self.assertEqual(CPU_UNFINISHED, {'cpu_check_budget_exceeded', 'cpu_check_memory_exceeded',
                                          'cpu_check_execution', 'cpu_check_crashed', 'cpu_check_output_exceeded',
                                          'checker_execution', 'checker_unsupported'})
        for kind in sorted(CPU_UNFINISHED):
            with self.subTest(kind=kind):
                # A pass: ungraded, kept out of every incumbent, shown as a GPU pass that is not scored. The GPU measure
                # does not prove the bytes (KcoralEvaluator record_proof).
                report, calls = await self.evaluate(self.cpu(kind), self.PASS)
                self.assertEqual(self.gpu_kwargs, {'large_compile': False, 'record_proof': False})
                self.assertEqual((calls, report['correct'], report['failure_kind'], failure_credit(report)),
                                 (1, False, kind, None))
                self.assertEqual(report['gpu_unchecked_pass']['latency_ms'], 1.0)
                self.assertIs(failure_cause({'id': 3, 'report': report})['gpu_passed'], True)
                self.assertNotIn('gpu_passed', failure_cause({'id': 3, 'report': self.cpu(kind)}))
                self.assertFalse(deferrable(report))
                shown = tool_result(report, 3, None, next_steps='v2', cpu_time=True)
                self.assertRegex(shown.pop('message'), '^The kernel passed the GPU tests, but the CPU checks reached no '
                                                       'verdict on it, so this candidate is not scored. ')
                shown.pop('details', None)
                self.assertEqual(shown, {'candidate': 3, 'status': 'not_graded', 'latency_ms': 1.0, 'best': None})
                best = {'id': 1, 'report': {'correct': True, 'latency_ms': 2.0}}
                self.assertEqual(tool_result(report, 3, best, next_steps=True)['best'], {'candidate': 1, 'latency_ms': 2.0})
                # A failure of the kernel: -1, shown as any GPU failure.
                report, _ = await self.evaluate(self.cpu(kind), self.WRONG)
                self.assertEqual((report['failure_kind'], failure_credit(report), report['evaluated_by']),
                                 ('correctness', -1., 'gpu'))
                self.assertEqual(report['cpu_gate_unfinished']['failure_kind'], kind)
                # Beside it, why the CPU checks did not finish.
                shown = tool_result(report, 3, None, next_steps='v2')
                self.assertRegex(shown['details'].pop('cpu_check'), "^The CPU safety check(s|er|er's) ")
                plain = {**self.WRONG, 'evaluated_by': 'gpu'}
                self.assertEqual(shown, tool_result(plain, 3, None, next_steps='v2'))
                # A failure of ours: ungraded and deferrable, as for any candidate.
                report, _ = await self.evaluate(self.cpu(kind), self.OURS)
                self.assertEqual((report['failure_kind'], failure_credit(report)), ('gpu_worker_cpu_limit', None))
                self.assertTrue(deferrable(report))

    async def test_a_gpu_failure_says_which_cpu_check_did_not_finish_and_why(self):
        # The GQA window episode 12: the gate ran out of memory, and the crash on the GPU was all that evaluate said.
        from .core import tool_result
        crash = {**self.WRONG, 'failure_kind': 'gpu_runtime_error', 'error': 'CUDA error: an illegal memory access was encountered'}
        race = {'unfinished': ['racecheck'], 'not_started': ['synccheck']}
        sync = {'unfinished': ['synccheck'], 'not_started': []}
        blocked = {name: {'tool': name, 'failure_kind': 'checker_execution', 'report': {}} for name in ('racecheck', 'synccheck')}
        for cpu, text in (
                ({**self.cpu('cpu_check_memory_exceeded'), 'cpu_checks_stopped': race},
                 'The CPU safety checks ran out of memory while analyzing this kernel. racecheck did not finish. synccheck was not started.'),
                ({**self.cpu('cpu_check_budget_exceeded'), 'budget_seconds': 70, 'cpu_checks_stopped': sync},
                 'The CPU safety checks did not finish within their 70 s limit. synccheck did not finish.'),
                ({**self.cpu('cpu_check_memory_exceeded')}, 'The CPU safety checks ran out of memory while analyzing this kernel.'),
                ({**self.cpu('checker_execution'), 'cpu_checks': blocked}, 'racecheck and synccheck did not finish.')):
            with self.subTest(text=text):
                report, _ = await self.evaluate(cpu, crash)
                shown = tool_result(report, 2, None, messages='v11', next_steps='v2')
                self.assertEqual((shown['status'], shown['stage'], shown['details']['cpu_check']), ('failed', 'gpu_run', text))
                report, _ = await self.evaluate(cpu, self.PASS)
                self.assertTrue(tool_result(report, 2, None, messages='v11')['message'].endswith('is not scored. ' + text))

    async def test_other_gate_outcomes_never_reach_the_gpu(self):
        for kind in ('checker_findings', 'compile_error', 'trace_error', 'source_contract'):
            with self.subTest(kind=kind):
                report, calls = await self.evaluate(self.cpu(kind), self.PASS)
                self.assertEqual((calls, report['failure_kind'], report['correct']), (0, kind, False))
                self.assertNotIn('gpu_unchecked_pass', report)

    async def test_an_unsupported_check_beside_a_clean_one_runs_the_gpu_end_to_end(self):
        from .checked_evaluator import CheckedEvaluator
        source = 'kernel source'
        digest = hashlib.sha256(source.encode()).hexdigest()
        checks = {'synccheck': {'source_sha256': digest, 'tool': 'synccheck', 'status': 'unsupported',
                                'stage': 'synccheck', 'failure_kind': 'checker_unsupported',
                                'report': {'verdict': 'incomplete', 'findings': []}},
                  'racecheck': {'source_sha256': digest, 'tool': 'racecheck', 'status': 'passed', 'stage': 'racecheck',
                                'failure_kind': None, 'report': {'verdict': 'clean', 'findings': []}}}
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused')
            evaluator.gpu = AsyncMock(return_value=dict(self.PASS))
            with patch('examples.tirx_agent.checked_evaluator.subprocess.run',
                       return_value=subprocess.CompletedProcess([], 0, json.dumps(checks), '')):
                report = await evaluator(source, {})
        self.assertEqual((report['failure_kind'], report['correct'], evaluator.gpu.await_count),
                         ('checker_unsupported', False, 1))
        self.assertEqual(report['cpu_checks']['synccheck']['failure_kind'], 'checker_unsupported')


class OverflowDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_overflow_leaves_the_candidate_ungraded_with_the_stream_and_its_size(self):
        """The gate's output is bounded by construction, so an overflow is a wrapper bug: logged and
        recorded, the candidate not graded (not -1, not correct), the GPU never reached, the run on."""
        from .checked_evaluator import CheckedEvaluator
        from .core import tool_result
        from .performance_reward import failure_credit

        class Overflowing:
            timing, ready = {}, {}
            async def __aenter__(self):
                return self
            async def __aexit__(self, *_):
                return None
            async def request(self, method, **kwargs):
                return {'exit_code': 0, 'timed_out': False, 'truncated': True, 'stdout': b'{"partial', 'stderr': 'tail',
                        'stdout_bytes': 12, 'stdout_limit': 1_000_000, 'stderr_bytes': 2_345_678, 'stderr_limit': 16000}
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused', execution_runtime={'backend': 'enroot'})
            evaluator.gpu = AsyncMock(return_value={'correct': True, 'eligible': True, 'latency_ms': 1.0})
            with patch('examples.tirx_agent.checked_evaluator.make_environment', return_value=Overflowing()):
                with patch('sys.stdout', new=io.StringIO()) as log:
                    report = await evaluator('source', {})
            # The overflow is the gate's, not the kernel's: the candidate goes on to the GPU tests, and
            # their pass leaves it ungraded (UnfinishedGateTests). Below: the gate's own report.
            evaluator.gpu.assert_awaited_once()
            self.assertTrue(report.pop('gpu_unchecked_pass')['correct'])
            self.assertEqual((report['failure_kind'], report['evaluated_by'], report['correct']),
                             ('cpu_check_output_exceeded', 'cpu_gate', False))
            self.assertEqual(report['checker_output_overflow']['stderr_bytes'], 2_345_678)
            self.assertEqual(report['cpu_gate_time']['limit_seconds'], 600)
            self.assertIsNone(failure_credit(report))
            self.assertIn('CHECKER OUTPUT OVERFLOW', log.getvalue())
            saved = json.loads((Path(directory) / 'preflight-001.json').read_text())
            self.assertEqual(saved['checker_output_overflow']['stderr_limit'], 16000)
            self.assertEqual((Path(directory) / 'preflight-001.stdout').read_bytes(), b'{"partial')
            shown = tool_result(report, 3, None)
            self.assertEqual((shown['status'], shown['stage']), ('not_graded', 'cpu_check'))
            self.assertIn('capture limit', shown['message'])
            self.assertIn('could not be checked', shown['message'])
            self.assertNotIn('details', shown)


def killed_gate(exit_code=137, checks_seconds=599.76, clean=False, cpu_seconds=None, oom_kills=0, cpu_time_limit=None,
                message='Killed', clean_seconds=300):
    """An Enroot gate as the 2026-11-24 step-9 episode's: RLIMIT_CPU (enroot_entry.py) killed the
    checker at its budget; the shell exited 128 + SIGKILL and printed "Killed"; the worker's own
    wall-clock limit did not fire (timed_out False). clean: a gate that passed instead. cpu_seconds:
    the CPU time the worker reports for the gate's processes (none: a worker without it).
    oom_kills: the OOM kills the worker counted in its step cgroup (None: a worker without it).
    message: the gate's own last stderr line. clean_seconds: how long the checks of a clean gate took."""
    start = 1_700_000_000.0
    marks = (f'tirx-gate-timing registry_copy_start {start - 0.2}\ntirx-gate-timing registry_copy_done {start - 0.1}\n'
             f'tirx-gate-timing python_start {start}\n')

    class Gate:
        ready = {}

        def __init__(self):
            self.timing = {'request_sent': start - 0.3, 'result_received': start + checks_seconds + 0.01}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def request(self, method, **kwargs):
            if clean:
                sha = hashlib.sha256(kwargs['source'].encode()).hexdigest()
                checks = {n: {'source_sha256': sha, 'tool': n, 'report': {'verdict': 'clean'}}
                          for n in ('synccheck', 'racecheck')}
                return {'exit_code': 0, 'timed_out': False, 'truncated': False,
                        'stdout': json.dumps(checks).encode(),
                        'stderr': marks + f'tirx-gate-timing python_done {start + clean_seconds}\n'}
            used = {} if cpu_seconds is None else {'worker_cpu_seconds': {'user': cpu_seconds - 2., 'system': 2.}}
            if oom_kills is not None:
                used['oom_kills'] = oom_kills
            if cpu_time_limit is not None:
                used['cpu_time_limit'] = cpu_time_limit
            return {'exit_code': exit_code, 'timed_out': False, 'truncated': False, 'stdout': b'',
                    'stderr': marks + f'{message}\ntirx-gate-timing python_done {start + checks_seconds}\n', **used}
    return Gate()


def check_out_of_memory():
    """A gate that exits 0 with a check whose rustc build ran out of the sandbox's memory."""
    gate = killed_gate(clean=True)
    clean_request = gate.request

    async def request(method, **kwargs):
        checked = await clean_request(method, **kwargs)
        checks = json.loads(checked['stdout'])
        checks['synccheck'] = {**checks['synccheck'], 'report': {}, 'failure_kind': 'checker_execution',
                               'error': 'Generated Rust build failed: memory allocation of 92280 bytes failed'}
        return {**checked, 'stdout': json.dumps(checks).encode()}
    gate.request = request
    return gate


class UnseededSandboxTests(unittest.IsolatedAsyncioTestCase):
    """A gate sandbox without the prebuilt simulator cache is ours to fix: one new sandbox, then ungraded without the GPU."""

    async def evaluate(self, *seeds, runtime=None):
        from .checked_evaluator import CheckedEvaluator
        gates = []
        for seeded in seeds:
            gate = killed_gate(clean=True)
            gate.ready = {'numsim_prebuilt': {'seeded': seeded, **({} if seeded else {'reason': 'manifest hash mismatch'})}}
            gate.request = AsyncMock(side_effect=gate.request)
            gates.append(gate)
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused', execution_runtime=runtime or {'backend': 'enroot'})
            evaluator.gpu = AsyncMock(return_value={'correct': True, 'eligible': True, 'latency_ms': 1.0})
            with patch('examples.tirx_agent.checked_evaluator.make_environment', side_effect=gates), \
                    patch('sys.stdout', new=io.StringIO()):
                report = await evaluator('source', {})
            files = sorted(p.name for p in Path(directory).glob('*.timing.json'))
            saved = json.loads((Path(directory) / 'preflight-001.json').read_text())
        return report, [gate.request.await_count for gate in gates], evaluator.gpu, files, saved

    async def test_a_new_sandbox_gives_the_verdict(self):
        report, requests, gpu, files, _ = await self.evaluate(False, True)
        self.assertEqual((report['correct'], report['evaluated_by']), (True, 'gpu'))
        self.assertEqual(requests, [0, 1])  # no check ran in the unseeded one
        gpu.assert_awaited_once()
        self.assertEqual(files, ['preflight-001-unseeded.timing.json', 'preflight-001.timing.json'])

    async def test_a_second_unseeded_sandbox_leaves_the_kernel_ungraded_and_says_the_fault_is_ours(self):
        from .core import tool_result
        from .performance_reward import failure_credit
        report, requests, gpu, _, saved = await self.evaluate(False, False)
        self.assertEqual((report['failure_kind'], report['evaluated_by'], report['correct']), ('cpu_check_sandbox', 'cpu_gate', False))
        self.assertEqual(requests, [0, 0])
        gpu.assert_not_called()  # a GPU failure would be -1 for a kernel that the CPU checks never saw
        self.assertIsNone(failure_credit(report))
        self.assertIn('manifest hash mismatch', saved['error'])
        for version in ('v9', 'v10', 'v11'):
            shown = tool_result(report, 1, None, messages=version, next_steps='v2')
            self.assertEqual((shown['status'], shown['stage']), ('not_graded', 'cpu_check'))
            self.assertEqual(shown['message'], 'The evaluation system could not set up the sandbox of its CPU safety checks, so they '
                             'did not run. This is a limit of the evaluation system, not a defect found in the kernel. The kernel '
                             'was not graded.')
            self.assertEqual(shown['next_step'], 'No verdict was reached. This outcome can differ between evaluations of the same kernel.py.')
            self.assertNotIn('manifest', json.dumps(shown))

    async def after_first(self, first, gpu_report, *later):
        """The report of a kernel whose first gate run is `first` and whose larger or repeated run finds no seeded sandbox;
        with `later`, those of the evaluator, of the same bytes evaluated again with these gates, and the gates started."""
        from .checked_evaluator import CheckedEvaluator
        gates = [killed_gate(clean=True), killed_gate(clean=True)]
        for gate in gates:
            gate.ready = {'numsim_prebuilt': {'seeded': False, 'reason': 'manifest hash mismatch'}}
            gate.request = AsyncMock()
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused', execution_runtime={'backend': 'enroot'})
            evaluator.gpu = AsyncMock(side_effect=lambda *_, **__: dict(gpu_report))
            with patch('examples.tirx_agent.checked_evaluator.make_environment', side_effect=[first, *gates, *later]) as made, \
                    patch('sys.stdout', new=io.StringIO()):
                report = await evaluator('source', {})
                self.assertEqual((made.call_count, evaluator.gpu.await_count), (3, 1))
                again = await evaluator('source', {}) if later else None
            limits = [call.kwargs['command_timeout'] for call in made.call_args_list]
        for gate in gates:
            gate.request.assert_not_called()
        return (report, again, limits) if later else report

    async def test_an_overrun_keeps_its_result_when_the_longer_run_gets_no_seeded_sandbox(self):
        from .core import tool_result
        from .performance_reward import failure_credit
        race = 'tirx-gate-timing racecheck_start 1.0\nKilled'
        text = 'The CPU safety checks did not finish within their 600 s limit. racecheck did not finish. synccheck was not started.'
        first = await self.after_first(killed_gate(message=race), UnfinishedGateTests.PASS)
        self.assertEqual((first['failure_kind'], first['correct'], first['budget_seconds'], failure_credit(first)),
                         ('cpu_check_budget_exceeded', False, 600, None))
        self.assertIn('manifest hash mismatch', first['escalation_not_started'])
        shown = tool_result(first, 1, None, messages='v11', next_steps='v2', cpu_time=True)
        self.assertEqual((shown['status'], shown['message'].endswith('is not scored. ' + text)), ('not_graded', True))
        failed = await self.after_first(killed_gate(message=race), UnfinishedGateTests.WRONG)
        self.assertEqual((failed['failure_kind'], failure_credit(failed)), ('correctness', -1.))
        shown = tool_result(failed, 1, None, messages='v11', next_steps='v2', cpu_time=True)
        self.assertEqual((shown['details']['cpu_check'], shown['cpu_check_time']), (text, '600 s of 600 s limit'))
        self.assertNotIn('could not set up', json.dumps(shown))

    async def test_the_same_bytes_then_go_straight_to_the_longer_run(self):
        from .checked_evaluator import ESCALATION_SECONDS
        def unseeded():
            gate = killed_gate(clean=True)
            gate.ready = {'numsim_prebuilt': {'seeded': False, 'reason': 'manifest hash mismatch'}}
            return gate
        first, again, limits = await self.after_first(killed_gate(), UnfinishedGateTests.PASS, killed_gate(clean=True))
        self.assertEqual((first['correct'], again['correct'], again.get('cpu_checks_reused_from')), (False, True, None))
        self.assertEqual(limits, [600] + [ESCALATION_SECONDS] * 3)
        # The longer run overruns too: that is the kernel's own result. No sandbox again: the first run's, once more.
        _, again, _ = await self.after_first(killed_gate(), UnfinishedGateTests.PASS, killed_gate(checks_seconds=ESCALATION_SECONDS - .2))
        self.assertEqual((again['failure_kind'], again['budget_seconds'], [run['attempt'] for run in again['cpu_check_timeouts']]),
                         ('cpu_check_budget_exceeded', ESCALATION_SECONDS, ['preflight-001', 'preflight-002-escalated']))
        first, again, _ = await self.after_first(killed_gate(), UnfinishedGateTests.PASS, unseeded(), unseeded())
        for key in ('failure_kind', 'budget_seconds', 'cpu_check_timeouts', 'cpu_gate_time', 'escalation_not_started'):
            self.assertEqual(again[key], first[key], key)

    def test_a_check_without_its_longer_run_is_not_said_to_end_the_same_again(self):
        from .core import NEXT_STEP_NOT_GRADED, NEXT_STEP_NOT_GRADED_SAME, tool_result
        for report, ours in (({'failure_kind': 'cpu_check_budget_exceeded', 'budget_seconds': 600}, {'escalation_not_started': 'x'}),
                             ({'failure_kind': 'cpu_check_crashed'}, {'retry_outcome': 'not_started'})):
            for extra, text in (({}, NEXT_STEP_NOT_GRADED_SAME), (ours, NEXT_STEP_NOT_GRADED)):
                shown = tool_result({'evaluated_by': 'cpu_gate', 'stage': 'cpu_analysis', **report, **extra}, 1, None, messages='v11', next_steps='v2')
                self.assertEqual(shown['next_step'], text)

    async def test_a_crash_keeps_its_result_when_the_repeat_gets_no_seeded_sandbox(self):
        from .core import tool_result
        from .performance_reward import failure_credit
        crash = killed_gate(exit_code=134, checks_seconds=50., message='tirx-gate-timing racecheck_start 1.0\nAborted')
        report = await self.after_first(crash, UnfinishedGateTests.PASS)
        self.assertEqual((report['failure_kind'], report['retry_outcome'], report['exit_code'], failure_credit(report)),
                         ('cpu_check_crashed', 'not_started', 134, None))
        self.assertEqual(report['cpu_checks_stopped'], {'unfinished': ['racecheck'], 'not_started': ['synccheck']})
        self.assertIn('manifest hash mismatch', report['retry']['error'])
        self.assertTrue(tool_result(report, 1, None, messages='v11')['message'].endswith(
            'is not scored. The CPU safety checker crashed, and the evaluation system could not set up the sandbox to repeat '
            'it. racecheck did not finish. synccheck was not started.'))

    async def test_a_validation_may_ask_for_cold_sandboxes(self):
        report, requests, _, _, _ = await self.evaluate(False, runtime={'backend': 'enroot', 'numsim_prebuilt': False})
        self.assertEqual((report['correct'], requests), (True, [1]))


class BudgetKillTests(unittest.IsolatedAsyncioTestCase):
    """The CPU-time limit ending the checks at the budget is a timeout, not an execution error."""

    async def evaluate(self, *gates, runtime=None, kept_seconds=None, **options):
        from .checked_evaluator import CheckedEvaluator
        with tempfile.TemporaryDirectory() as directory:
            evaluator = CheckedEvaluator(Path(directory), 'img', 'http://unused',
                                         execution_runtime=runtime or {'backend': 'enroot'}, **options)
            evaluator.kept_seconds = kept_seconds
            self.assertEqual(evaluator.cpu_gate_seconds, 600)
            evaluator.gpu = AsyncMock(return_value={'correct': True, 'eligible': True, 'latency_ms': 1.0})
            with patch('examples.tirx_agent.checked_evaluator.make_environment', side_effect=list(gates)) as made:
                report = await evaluator('source', {})
                timing = json.loads((Path(directory) / 'preflight-001.timing.json').read_text())
            self.made = made
            report, gpu = self.cpu_side(report, evaluator.gpu)
            return report, made.call_count, gpu, timing

    def gates(self):
        """(files, memory, time limit) of each gate sandbox, in order."""
        return [(Path(c.kwargs['log_dir']).name.removesuffix('.sandbox'), c.kwargs['memory'], c.kwargs['command_timeout'])
                for c in self.made.call_args_list]

    def cpu_side(self, report, gpu):
        """(the CPU gate's report, the GPU's calls for a graded evaluation). A gate that could not finish
        (CPU_UNFINISHED) sends the candidate to the GPU tests, which pass here: the candidate stays
        ungraded with the gate's report and the pass beside it (UnfinishedGateTests); the tests below
        look at the gate's report, and that follow-up GPU run is not a graded one."""
        from .checked_evaluator import CPU_UNFINISHED
        if report.get('failure_kind') in CPU_UNFINISHED:
            gpu.assert_awaited_once()
            self.assertEqual(report['gpu_unchecked_pass']['correct'], True)
            return {k: v for k, v in report.items() if k != 'gpu_unchecked_pass'}, AsyncMock()
        self.assertNotIn('gpu_unchecked_pass', report)
        return report, gpu

    async def test_killed_at_the_budget_and_at_the_escalated_limit_is_an_ungraded_overrun(self):
        # The step-9 candidate: an overrun is the checker's cost, so it is not graded (-1 before). The
        # first kill at the task's budget runs the same bytes again with the escalated resources; only
        # a kill at that limit too leaves the candidate ungraded.
        from .checked_evaluator import ESCALATION_CPUS, ESCALATION_SECONDS
        from .performance_reward import failure_credit
        report, gates, gpu, timing = await self.evaluate(killed_gate(), killed_gate(checks_seconds=1799.))
        self.assertEqual((report['failure_kind'], gates), ('cpu_check_budget_exceeded', 2))
        self.assertIsNone(failure_credit(report))
        self.assertEqual(report['budget_seconds'], ESCALATION_SECONDS)
        kills = [t['budget_kill'] for t in report['cpu_check_timeouts']]
        self.assertEqual([(k['exit_code'], k['elapsed_seconds'], k['elapsed_from'], k['budget_seconds']) for k in kills],
                         [(137, 599.76, 'python_start', 600), (137, 1799., 'python_start', 1800)])
        self.assertEqual(timing['budget_kill']['budget_seconds'], 600)
        gpu.assert_not_called()
        # The first run has the task's budget and the runtime's CPUs; the escalated one 8 CPUs and its limit.
        first, second = (call.kwargs for call in self.made.call_args_list)
        self.assertEqual((first['command_timeout'], first['runtime']), (600, {'backend': 'enroot'}))
        self.assertEqual((second['command_timeout'], second['runtime']),
                         (ESCALATION_SECONDS, {'backend': 'enroot', 'sandbox_cpus': ESCALATION_CPUS}))
        self.assertTrue(str(second['log_dir']).endswith('preflight-001-escalated.sandbox'))

    async def test_a_racecheck_only_gate_result_is_that_fault(self):
        # A definite racecheck fault leaves synccheck out of the gate's output (cpu_gate.definite_fault).
        def race_only(drop):
            gate = killed_gate(clean=True)
            clean_request = gate.request

            async def request(method, **kwargs):
                checked = await clean_request(method, **kwargs)
                checks = json.loads(checked['stdout'])
                checks['racecheck'] = {**checks['racecheck'], 'status': 'failed', 'stage': 'racecheck',
                                       'failure_kind': 'checker_findings',
                                       'report': {'verdict': 'error', 'findings': [{'kind': 'data_race'}]}}
                del checks[drop]
                return {**checked, 'stdout': json.dumps(checks).encode()}
            gate.request = request
            return gate
        report, gates, gpu, _ = await self.evaluate(race_only('synccheck'))
        self.assertEqual((report['failure_kind'], report['stage'], list(report['cpu_checks']), gates),
                         ('checker_findings', 'racecheck', ['racecheck'], 1))
        gpu.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, 'identity mismatch'):
            await self.evaluate(race_only('racecheck'))

    async def test_gate_cpus_size_the_gate_apart_from_the_tool_sandboxes(self):
        # gate_cpus sizes the gate's sandbox; the tool sandboxes keep sandbox_cpus. Without gate_cpus
        # the gate has sandbox_cpus, as before.
        from .checked_evaluator import ESCALATION_SECONDS
        runtime = {'backend': 'enroot', 'sandbox_cpus': 2, 'gate_cpus': 8}
        report, gates, _, _ = await self.evaluate(killed_gate(clean=True), runtime=runtime)
        self.assertTrue(report['correct'] and gates == 1)
        self.assertEqual(self.made.call_args.kwargs['runtime'], {**runtime, 'sandbox_cpus': 8})
        await self.evaluate(killed_gate(clean=True), runtime={'backend': 'enroot', 'sandbox_cpus': 4})
        self.assertEqual(self.made.call_args.kwargs['runtime'], {'backend': 'enroot', 'sandbox_cpus': 4})
        # An overrun at 8 CPUs is escalated in time only; an overrun at 4 still gets 8 CPUs.
        for cpus in (8, 4):
            runtime = {'backend': 'enroot', 'sandbox_cpus': 2, 'gate_cpus': cpus}
            report, gates, _, _ = await self.evaluate(killed_gate(), killed_gate(clean=True), runtime=runtime)
            self.assertTrue(report['correct'] and gates == 2)
            first, second = (call.kwargs for call in self.made.call_args_list)
            self.assertEqual(first['runtime']['sandbox_cpus'], cpus)
            self.assertEqual((second['command_timeout'], second['runtime']['sandbox_cpus']), (ESCALATION_SECONDS, 8))
            self.assertEqual(report['cpu_gate_escalated']['cpus'], 8)

    async def test_killed_at_the_budget_then_clean_when_escalated_reaches_the_gpu(self):
        report, gates, gpu, _ = await self.evaluate(killed_gate(exit_code=152), killed_gate(clean=True))
        self.assertTrue(report['correct'] and gates == 2)
        gpu.assert_awaited_once()
        escalated = report['cpu_gate_escalated']
        self.assertEqual(escalated['first_attempt']['budget_kill']['exit_code'], 152)
        self.assertEqual(escalated['first_attempt']['cpu_gate_time'], {'seconds': 599.8, 'limit_seconds': 600})
        self.assertEqual(report['cpu_gate_time'], {'seconds': 300.0, 'limit_seconds': 1800})

    async def test_the_report_says_which_inputs_a_check_ran_on(self):
        gate = killed_gate(clean=True)
        clean_request = gate.request

        async def request(method, **kwargs):
            checked = await clean_request(method, **kwargs)
            checks = json.loads(checked['stdout'])
            checks['racecheck']['report'].update(inputs='Checked with N = [1].', native={'access_count': 1})
            return {**checked, 'stdout': json.dumps(checks).encode()}
        gate.request = request
        report, *_ = await self.evaluate(gate)
        self.assertEqual(report['cpu_checks']['racecheck']['report'], {'verdict': 'clean', 'inputs': 'Checked with N = [1].'})
        self.assertEqual(report['cpu_checks']['synccheck']['report'], {'verdict': 'clean'})

    async def test_an_overrun_costs_the_model_clock_the_budget_at_most(self):
        # The overrun first attempt produced no verdict, and the escalated run beyond the task's budget
        # is the checker's cost: both leave the model's clock, which an overrun charged the budget before.
        from . import episode_clock

        async def waits(*gates):
            clock = episode_clock.EpisodeClock(5400, cap_seconds=16200)
            token = episode_clock.CLOCK.set(clock)
            try:
                await self.evaluate(*gates)
            finally:
                episode_clock.CLOCK.reset(token)
            return {kind: round(seconds, 2) for kind, seconds in clock.waits.items()}
        # Escalated run of 300 s, inside the 600 s budget: only the overrun attempt leaves.
        self.assertEqual(await waits(killed_gate(), killed_gate(clean=True)), {'cpu_gate_overrun': 599.76})
        # Escalated run killed at 1799 s: its 1199 s beyond the budget leave too.
        self.assertEqual(await waits(killed_gate(), killed_gate(checks_seconds=1799.)),
                         {'cpu_gate_overrun': 1798.76})
        self.assertEqual(await waits(killed_gate(clean=True)), {})

    async def test_one_gate_run_has_the_retrys_resources_and_costs_the_model_clock_the_same(self):
        from . import episode_clock
        from .checked_evaluator import ESCALATION_CPUS, ESCALATION_SECONDS
        runtime = {'backend': 'enroot', 'sandbox_cpus': 4}

        async def one(*gates):
            clock = episode_clock.EpisodeClock(5400, cap_seconds=16200)
            token = episode_clock.CLOCK.set(clock)
            try:
                report, count, _, _ = await self.evaluate(*gates, runtime=runtime, one_gate_run=True)
            finally:
                episode_clock.CLOCK.reset(token)
            for call in self.made.call_args_list:
                self.assertEqual((call.kwargs['command_timeout'], call.kwargs['runtime']['sandbox_cpus']),
                                 (ESCALATION_SECONDS, ESCALATION_CPUS))
            return report, count, {kind: round(seconds, 2) for kind, seconds in clock.waits.items()}
        # Inside the budget, beyond it, and stopped at the one limit: never a second run.
        report, count, waits = await one(killed_gate(clean=True))
        self.assertEqual((report['correct'], count, waits), (True, 1, {}))
        self.assertEqual(report['cpu_gate_time'], {'seconds': 300.0, 'limit_seconds': ESCALATION_SECONDS})
        report, count, waits = await one(killed_gate(clean=True, clean_seconds=900))
        self.assertEqual((report['correct'], count, waits), (True, 1, {'cpu_gate_overrun': 300.}))
        report, count, waits = await one(killed_gate(checks_seconds=1799.))
        self.assertEqual((report['failure_kind'], count, waits), ('cpu_check_budget_exceeded', 1, {'cpu_gate_overrun': 1199.}))
        self.assertEqual([t['attempt'] for t in report['cpu_check_timeouts']], ['preflight-001'])
        self.assertNotIn('cpu_gate_escalated', report)
        # A crash is still repeated once, with the same resources.
        report, count, _ = await one(killed_gate(exit_code=134, checks_seconds=244.), killed_gate(clean=True))
        self.assertEqual((report['correct'], count), (True, 2))
        self.assertEqual(report['cpu_gate_one_run'], 'one_cpu_gate_run')

    async def test_a_short_one_run_that_crashed_with_an_oom_kill_is_repeated(self):
        """As without the option: only a crash beyond the budget ends without a repeat, as one of the escalated run does."""
        for option in ({'one_gate_run': True}, {'known_long': lambda sha256: True}):
            for seconds, kind, runs in ((244., None, 2), (900., 'cpu_check_memory_exceeded', 1)):
                report, count, _, _ = await self.evaluate(killed_gate(exit_code=134, checks_seconds=seconds, oom_kills=1),
                                                          killed_gate(clean=True), **option)
                self.assertEqual((report['correct'], report.get('failure_kind'), count), (kind is None, kind, runs))

    async def test_bytes_known_to_overrun_have_the_retrys_resources_at_once(self):
        from . import episode_clock
        from .checked_evaluator import ESCALATION_CPUS, ESCALATION_SECONDS
        runtime = {'backend': 'enroot', 'sandbox_cpus': 4}
        for known, wanted in ((True, (ESCALATION_SECONDS, ESCALATION_CPUS)), (False, (600, 4))):
            asked, clock = [], episode_clock.EpisodeClock(5400, cap_seconds=16200)
            token = episode_clock.CLOCK.set(clock)
            try:
                report, count, _, _ = await self.evaluate(killed_gate(clean=True, clean_seconds=900 if known else 300), runtime=runtime,
                                                          known_long=lambda sha256: asked.append(sha256) or known)
            finally:
                episode_clock.CLOCK.reset(token)
            call = self.made.call_args
            self.assertEqual((call.kwargs['command_timeout'], call.kwargs['runtime']['sandbox_cpus']), wanted)
            self.assertEqual((report['correct'], count, asked), (True, 1, [report['sha256']]))
            self.assertEqual(report.get('cpu_gate_one_run'), 'long_check_from_probe' if known else None)
            from .core import tool_result
            self.assertNotIn('one_run', json.dumps(tool_result(report, 1, None, next_steps='v2')))
            # As a retry costs the model's clock: the budget at most.
            self.assertEqual({k: round(v) for k, v in clock.waits.items()}, {'cpu_gate_overrun': 300} if known else {})

    async def test_kept_steps_that_ran_longer_than_the_budget_have_the_retrys_limit_and_no_say_in_the_verdict(self):
        from .checked_evaluator import CPU_GATE_SECONDS, ESCALATION_SECONDS
        for seconds, limit in ((CPU_GATE_SECONDS + 1, ESCALATION_SECONDS), (float('inf'), ESCALATION_SECONDS), (CPU_GATE_SECONDS, 600),
                               (float('nan'), 600), (None, 600)):
            report, count, _, _ = await self.evaluate(killed_gate(clean=True), kept_seconds=seconds and AsyncMock(return_value=seconds))
            self.assertEqual((report['correct'], count, self.made.call_args.kwargs['command_timeout']), (True, 1, limit), seconds)

    def test_a_long_check_is_guessed_from_a_command_on_the_same_bytes(self):
        from .checked_evaluator import CPU_GATE_SECONDS, long_check

        def call(command='python /opt/harness_check.py probe kernel.py 2>&1 | tail -4', seconds=CPU_GATE_SECONDS + 1, sha='a'):
            return {'action': {'name': 'run_command', 'arguments': {'command': command}}, 'command_seconds': seconds,
                    'artifact_sha256': sha}
        self.assertTrue(long_check([call()], 'a'))
        self.assertTrue(long_check([{'action': None, 'parallel_calls': [call('ls'), call()]}], 'a'))
        # Other bytes, a check inside the budget, another command, an evaluate, a turn without a call, no record.
        self.assertFalse(long_check([call(sha='b'), call(seconds=CPU_GATE_SECONDS), call('python .tirx/run_kernel.py kernel.py'),
                                     {'action': {'name': 'evaluate', 'arguments': {}}, 'artifact_sha256': 'a'}, {}], 'a'))
        self.assertFalse(long_check(None, 'a'))

    async def test_one_gate_run_and_the_gpu_before_the_retry_exclude_each_other(self):
        from .generate import long_check_setting, one_gate_run_setting
        self.assertEqual([one_gate_run_setting(c) for c in ({}, {'one_cpu_gate_run': True}, {'gpu_before_cpu_retry': True})],
                         [False, True, False])
        with self.assertRaisesRegex(ValueError, 'exclude each other'):
            one_gate_run_setting({'one_cpu_gate_run': True, 'gpu_before_cpu_retry': True})
        with self.assertRaisesRegex(ValueError, 'must be true or false'):
            one_gate_run_setting({'one_cpu_gate_run': 1})
        self.assertEqual([long_check_setting(c) for c in ({}, {'long_check_from_probe': True})], [False, True])
        for config in ({'long_check_from_probe': True, 'gpu_before_cpu_retry': True}, {'long_check_from_probe': 1},
                       {'long_check_from_probe': True, 'sandbox_command_seconds': 600}):
            with self.assertRaises(ValueError):
                long_check_setting(config)

    async def test_a_crash_in_the_escalated_run_is_retried_with_the_escalated_resources(self):
        from .checked_evaluator import ESCALATION_SECONDS
        report, gates, gpu, _ = await self.evaluate(killed_gate(), killed_gate(exit_code=134, checks_seconds=244.),
                                                    killed_gate(clean=True))
        self.assertTrue(report['correct'] and gates == 3)
        retry = self.made.call_args_list[2].kwargs
        self.assertEqual(retry['command_timeout'], ESCALATION_SECONDS)
        self.assertTrue(str(retry['log_dir']).endswith('preflight-001-escalated-retry1.sandbox'))

    async def test_early_kill_stays_an_execution_error(self):
        # The same signal long before the budget is not the budget; without an OOM kill in the
        # worker's count, not the memory limit either.
        report, gates, gpu, _ = await self.evaluate(killed_gate(checks_seconds=30.))
        self.assertEqual((report['failure_kind'], report['exit_code'], gates), ('cpu_check_execution', 137, 1))
        self.assertNotIn('cpu_check_timeouts', report)
        gpu.assert_not_called()

    async def test_early_kill_at_the_cpu_time_limit_keeps_its_kind_and_records_the_limit(self):
        # claude-grouped_fp8_gemm-1, preflight-001: killed (137) after 209.6 s of wall time on the
        # 600 s budget; RLIMIT_CPU counts every thread, so the checker had used its 600 s of CPU time.
        from .core import tool_result
        from .performance_reward import failure_credit
        report, gates, gpu, timing = await self.evaluate(killed_gate(checks_seconds=209.6, cpu_seconds=612.5))
        self.assertEqual((report['failure_kind'], report['exit_code'], gates), ('cpu_check_execution', 137, 1))
        self.assertIsNone(failure_credit(report))
        self.assertEqual(report['cpu_limit_kill'], {'exit_code': 137, 'cpu_seconds': 612.5, 'limit_seconds': 600})
        self.assertEqual(timing['cpu_limit_kill'], report['cpu_limit_kill'])
        self.assertNotIn('cpu_check_timeouts', report)
        gpu.assert_not_called()
        for messages in ('v9', 'v10', 'v11'):
            self.assertIn('per-process CPU-time limit of 600 s', tool_result(report, 1, None, messages=messages)['message'])
        # The same early kill with little CPU time, or from a worker that does not report CPU time,
        # records no CPU-time limit.
        for gate in (killed_gate(checks_seconds=30., cpu_seconds=80.), killed_gate(checks_seconds=209.6)):
            report, _, _, _ = await self.evaluate(gate)
            self.assertEqual(report['failure_kind'], 'cpu_check_execution')
            self.assertNotIn('cpu_limit_kill', report)

    async def test_the_worker_reported_cpu_time_limit_decides_a_cpu_time_kill(self):
        # The worker sets the gate's RLIMIT_CPU to the budget on every allotted CPU (4 x 600 s) and
        # reports it: 612.5 s of CPU is then no CPU-time kill, and a kill at 2400 s is one, at that limit.
        report, _, _, _ = await self.evaluate(killed_gate(checks_seconds=209.6, cpu_seconds=612.5, cpu_time_limit=2400))
        self.assertEqual(report['failure_kind'], 'cpu_check_execution')
        self.assertNotIn('cpu_limit_kill', report)
        report, _, _, _ = await self.evaluate(killed_gate(checks_seconds=300., cpu_seconds=2400.4, cpu_time_limit=2400))
        self.assertEqual(report['cpu_limit_kill'], {'exit_code': 137, 'cpu_seconds': 2400.4, 'limit_seconds': 2400})

    async def test_checker_crashing_twice_is_ungraded(self):
        # The 2026-11-24 six-task step-1 candidate: NumSim aborted (exit 134) after 244 s.
        from .performance_reward import failure_credit
        report, gates, gpu, _ = await self.evaluate(killed_gate(exit_code=134, checks_seconds=244.),
                                                    killed_gate(exit_code=134, checks_seconds=240.))
        self.assertEqual((report['failure_kind'], report['exit_codes'], gates), ('cpu_check_crashed', [134, 134], 2))
        self.assertIsNone(failure_credit(report))
        gpu.assert_not_called()

    async def test_checker_crash_then_passing_reaches_the_gpu(self):
        report, gates, gpu, _ = await self.evaluate(killed_gate(exit_code=139, checks_seconds=10.),
                                                    killed_gate(clean=True))
        self.assertTrue(report['correct'] and gates == 2)
        gpu.assert_awaited_once()

    async def test_kill_before_the_wall_clock_budget_is_still_the_budget(self):
        # The 2026-11-24 six-task step-1 silu candidate: RLIMIT_CPU counts every thread, so the
        # checker was killed at 629 s of wall time on its 649 s budget (97%).
        report, gates, gpu, _ = await self.evaluate(killed_gate(checks_seconds=582.), killed_gate(checks_seconds=1650.))
        self.assertEqual((report['failure_kind'], gates), ('cpu_check_budget_exceeded', 2))
        gpu.assert_not_called()

    async def test_checker_out_of_memory_is_ungraded(self):
        # The 2026-11-24 six-task attention candidate: rustc building the generated program ran
        # out of the sandbox's memory, and the gate reported checker_execution with exit 0.
        def oom_gate():
            gate = killed_gate(clean=True)
            clean_request = gate.request

            async def request(method, **kwargs):
                checked = await clean_request(method, **kwargs)
                checks = json.loads(checked['stdout'])
                checks['synccheck'] = {**checks['synccheck'], 'report': {}, 'failure_kind': 'checker_execution',
                                       'error': 'Generated Rust build failed: memory allocation of 92280 bytes failed'}
                return {**checked, 'stdout': json.dumps(checks).encode()}
            gate.request = request
            return gate
        report, gates, gpu, _ = await self.evaluate(oom_gate())
        self.assertEqual((report['failure_kind'], report['exit_code'], gates), ('cpu_check_memory_exceeded', 0, 1))
        self.assertEqual(report['cpu_checks_stopped'], {'unfinished': ['synccheck'], 'not_started': []})
        gpu.assert_not_called()

    async def test_rustc_killed_by_the_memory_limit_is_ungraded(self):
        # The v12p gqa_causal_prefill candidate 22cff218: rustc building the 84 MB generated checker
        # peaked above the 32 GB sandbox and the OOM killer's SIGKILL left it no output. The
        # harness names the signal; an older harness reports an empty log.
        key = 'ab' * 32
        for error in (f'Generated Rust build failed for {key} (rustc was killed by SIGKILL):\n',
                      f'Generated Rust build failed for {key}:\n'):
            with self.subTest(error=error):
                def oom_gate():
                    gate = killed_gate(clean=True)
                    clean_request = gate.request

                    async def request(method, **kwargs):
                        checked = await clean_request(method, **kwargs)
                        checks = json.loads(checked['stdout'])
                        checks['racecheck'] = {**checks['racecheck'], 'report': {},
                                               'failure_kind': 'checker_execution', 'error': error}
                        return {**checked, 'stdout': json.dumps(checks).encode()}
                    gate.request = request
                    return gate
                report, gates, gpu, _ = await self.evaluate(oom_gate())
                self.assertEqual((report['failure_kind'], report['exit_code'], gates),
                                 ('cpu_check_memory_exceeded', 0, 1))
                gpu.assert_not_called()

    async def test_an_engine_error_keeps_its_message_for_the_logs(self):
        # The v12q ql-lc256b grouped_fp8_gemm candidate 57a6f507 (5444594.357, episode 15): both checks
        # ended with an engine_error in their reports and no error of their own, so the episode's
        # exclusion record said nothing. The message reaches the logs, once, without a retry; what the
        # model is shown is unchanged.
        from .core import tool_result
        from .training import failure_cause
        engine = 'warp 6 failed: raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits'

        def engine_gate():
            gate = killed_gate(clean=True)
            clean_request = gate.request

            async def request(method, **kwargs):
                checked = await clean_request(method, **kwargs)
                checks = json.loads(checked['stdout'])
                for name in checks:
                    checks[name] = {**checks[name], 'status': 'failed', 'failure_kind': 'checker_execution',
                                    'stage': name, 'report': {
                                        'verdict': 'error', 'summary': f'{name} ERROR (1 findings, native execution)',
                                        'findings': [{'status': 'error', 'kind': 'engine_error', 'message': engine}],
                                        'native': {'execution_error': {'kind': 'engine_error', 'message': engine}}}}
                return {**checked, 'stdout': json.dumps(checks).encode()}
            gate.request = request
            return gate
        report, gates, gpu, _ = await self.evaluate(engine_gate())
        self.assertEqual((report['failure_kind'], gates, report['checker_error']), ('checker_execution', 1, engine))
        # The message came from the kept finding: the gate drops the report's native part.
        self.assertNotIn('native', report['cpu_checks']['synccheck']['report'])
        gpu.assert_not_called()
        self.assertEqual(failure_cause({'id': 1, 'report': report})['error'], engine)
        shown = tool_result(report, 1, None, messages='v11')
        self.assertNotIn(engine, json.dumps(shown))
        # A check with its own error keeps it (and adds nothing), and the kept message is bounded.
        from .checked_evaluator import CHECKER_ERROR_CHARS, checker_message
        self.assertEqual(checker_message({'error': 'own', 'report': {'summary': 'other'}}), 'own')
        self.assertEqual(len(checker_message({'report': {'summary': 'x' * 9000}})), CHECKER_ERROR_CHARS + 3)
        self.assertIsNone(checker_message({'report': {'findings': [{}], 'summary': ' '}}))
        for findings in ('text', {'message': 'x'}, [None], ['text']):
            self.assertEqual(checker_message({'report': {'findings': findings, 'summary': 's'}}), 's')
        self.assertIsNone(checker_message({'report': 'text'}))

    async def test_a_silent_rustc_kill_records_the_oom_kills(self):
        # The v12q qc-lc256b gqa_window_attention candidate 3ac49377 (5444594.0, episode 5): the
        # builds failed with Rust's allocation abort, or with an empty log (the OOM killer's SIGKILL).
        # The worker's OOM-kill count is kept as evidence.
        key = 'ab' * 32

        def oom_gate(error, kills):
            gate = killed_gate(clean=True)
            clean_request = gate.request

            async def request(method, **kwargs):
                checked = await clean_request(method, **kwargs)
                checks = json.loads(checked['stdout'])
                checks['racecheck'] = {**checks['racecheck'], 'report': {},
                                       'failure_kind': 'checker_execution', 'error': error}
                return {**checked, 'stdout': json.dumps(checks).encode(), 'oom_kills': kills}
            gate.request = request
            return gate
        for error, kills in ((f'Generated Rust build failed for {key}:\nmemory allocation of 136976 bytes failed', 0),
                             (f'Generated Rust build failed for {key}:\n', 1)):
            report, gates, gpu, _ = await self.evaluate(oom_gate(error, kills))
            self.assertEqual((report['failure_kind'], report['oom_kills'], gates), ('cpu_check_memory_exceeded', kills, 1))
            gpu.assert_not_called()

    async def test_rustc_compile_error_is_not_out_of_memory(self):
        from .checked_evaluator import CHECKER_OOM
        key = 'ab' * 32
        self.assertIsNone(CHECKER_OOM.search(
            f'Generated Rust build failed for {key} (rustc exited with status 1):\nerror[E0308]: mismatched types'))
        self.assertIsNone(CHECKER_OOM.search(f'Generated Rust build failed for {key}:\nerror[E0308]: mismatched types'))

    async def test_killed_by_the_memory_limit_is_out_of_memory(self):
        # The 2026-12-09 add_rmsnorm candidate (5231244.1568, episode 8): the gate's shell printed
        # "Killed" and exited 137 after 81 s of a 600 s budget, with little CPU time. That is the
        # sandbox's memory limit, so it takes the out-of-memory path: ungraded.
        from .core import tool_result
        from .performance_reward import failure_credit
        for reported in (1, None):  # the worker's OOM-kill count, or a worker without one
            with self.subTest(oom_kills=reported):
                report, gates, gpu, timing = await self.evaluate(
                    killed_gate(checks_seconds=81., cpu_seconds=150., oom_kills=reported))
                self.assertEqual((report['failure_kind'], report['exit_code'], gates),
                                 ('cpu_check_memory_exceeded', 137, 1))
                self.assertEqual(report['memory_kill'], {'exit_code': 137, 'oom_kills': reported, 'memory_limit': '64g'})
                self.assertEqual(timing['memory_kill'], report['memory_kill'])
                self.assertNotIn('cpu_limit_kill', report)
                self.assertIsNone(failure_credit(report))
                gpu.assert_not_called()
                shown = tool_result(report, 1, None, messages='v10')
                self.assertEqual(shown['status'], 'not_graded')
                # The limit that was reached, and nothing about what the memory use depends on.
                self.assertEqual(shown['message'], 'The CPU safety checks ran out of memory while analyzing this kernel. '
                                                   'The CPU checks reached no verdict on this kernel.')
                # The current gate sends such a candidate on to the GPU tests: no "not graded" ending here.
                self.assertTrue(shown['message'].endswith(' The CPU checks reached no verdict on this kernel.'))
                self.assertNotIn('not graded', shown['message'])
                self.assertEqual(tool_result(report, 1, None, messages='v9')['message'],
                                 'The CPU safety checks ran out of memory. This is a limit of the evaluation '
                                 'system, not a defect found in the kernel. The kernel was not graded.')

    @contextlib.contextmanager
    def clock(self, left=5400., **options):
        """The running episode's clock, with `left` seconds of the model's time."""
        from . import episode_clock
        now = [0.]
        clock = episode_clock.EpisodeClock(5400, cap_seconds=options.get('cap', 16200), now=lambda: now[0])
        now[0] = 5400 - left
        if options.get('disarm'):
            clock.disarm()
        token = episode_clock.CLOCK.set(clock)
        try:
            yield clock, now
        finally:
            episode_clock.CLOCK.reset(token)

    def after(self, gate, now, seconds):
        """The gate, which takes `seconds` of the clock's time."""
        request = gate.request

        async def slow(*args, **kwargs):
            now[0] += seconds
            return await request(*args, **kwargs)
        gate.request = slow
        return gate

    async def test_a_crash_repeat_is_not_the_models_time_and_runs_with_little_of_it_left(self):
        for code in (134, 139):
            crash = lambda: killed_gate(exit_code=code, checks_seconds=244.)
            for repeat, passed in ((killed_gate(clean=True), True), (crash(), False)):
                with self.subTest(code=code, passed=passed), self.clock(left=100.) as (clock, now):
                    report, gates, _, _ = await self.evaluate(self.after(crash(), now, 50.), self.after(repeat, now, 1000.))
                    self.assertEqual((report['correct'], gates), (passed, 2))
                    self.assertEqual(dict(clock.waits), {'cpu_gate_crash_retry': 1000.})
                    self.assertEqual(clock.model_seconds(), 5350.)  # the first run is the model's

    async def test_every_gate_run_is_in_the_time_record(self):
        run = lambda seconds, **options: killed_gate(checks_seconds=seconds, **options)
        report, gates, _, _ = await self.evaluate(run(599.76), run(200., exit_code=134), run(300., clean=True))
        self.assertTrue(report['correct'] and gates == 3)
        self.assertEqual([(r['attempt'], r.get('checks')) for r in report['cpu_gate_runs']],
                         [('preflight-001', 599.76), ('preflight-001-escalated', 200.), ('preflight-001-escalated-retry1', 300.)])
        self.assertTrue(all('total' in r for r in report['cpu_gate_runs']))
        report, _, _, _ = await self.evaluate(run(300., clean=True))
        self.assertNotIn('cpu_gate_runs', report)  # one run: cpu_gate_time

    async def test_a_gate_without_a_sandbox_is_the_runs_to_retry_or_exclude(self):
        from .environment import SandboxInfrastructureError

        def absent():
            gate = killed_gate(clean=True)

            async def fail(*_, **__):
                raise SandboxInfrastructureError('Enroot worker RPC failed')
            gate.request = fail
            return gate
        for gates in ((absent(),), (killed_gate(exit_code=134, checks_seconds=50.), absent())):
            with self.assertRaises(SandboxInfrastructureError):
                await self.evaluate(*gates)

    async def test_a_repeat_does_not_say_that_a_check_the_first_run_reached_was_not_started(self):
        from .core import tool_result
        race = 'tirx-gate-timing racecheck_start 1.0\n'
        sync = race + 'tirx-gate-timing synccheck_start 2.0\n'
        for repeat, text in (
                (dict(), 'The CPU safety checker crashed, and its repeat on the same kernel did not finish within its 600 s limit.'),
                (dict(checks_seconds=80., oom_kills=1),
                 'The CPU safety checker crashed, and its repeat on the same kernel ran out of memory.'),
                (dict(exit_code=134, checks_seconds=80.), 'The CPU safety checker crashed twice.')):
            with self.subTest(text=text):
                report, _, _, _ = await self.evaluate(killed_gate(exit_code=134, checks_seconds=244., message=sync + 'Aborted'),
                                                      killed_gate(message=race + 'Killed', **repeat))
                self.assertEqual(report['cpu_checks_stopped'], {'unfinished': ['racecheck'], 'not_started': []})
                gpu = {'failure_kind': 'gpu_runtime_error', 'evaluated_by': 'gpu', 'error': 'CUDA error', 'cpu_gate_unfinished': report}
                self.assertEqual(tool_result(gpu, 2, None, messages='v11')['details']['cpu_check'], text + ' racecheck did not finish.')
        # A single run that stopped in racecheck did not reach synccheck.
        report, _, _, _ = await self.evaluate(killed_gate(checks_seconds=80., oom_kills=1, message=race + 'Killed'))
        self.assertEqual(report['cpu_checks_stopped'], {'unfinished': ['racecheck'], 'not_started': ['synccheck']})

    async def test_a_crash_then_a_timed_out_repeat_keeps_the_crash(self):
        report, gates, _, _ = await self.evaluate(killed_gate(exit_code=134, checks_seconds=244.), killed_gate())
        self.assertEqual((report['failure_kind'], report['retry_outcome'], report['exit_code'], gates),
                         ('cpu_check_crashed', 'timed_out', 134, 2))
        self.assertEqual(report['first_attempt']['crash'], 134)

    async def test_a_gate_out_of_memory_is_not_repeated(self):
        from .checked_evaluator import ESCALATION_SECONDS
        from .performance_reward import failure_credit
        killed = lambda: killed_gate(checks_seconds=81., oom_kills=1)
        for gates in ((killed(),), (check_out_of_memory(),), (killed_gate(), killed()), (killed_gate(), check_out_of_memory())):
            with self.subTest(gates=len(gates)):
                report, count, gpu, _ = await self.evaluate(*gates)
                self.assertEqual((report['failure_kind'], report['memory_limit'], count),
                                 ('cpu_check_memory_exceeded', '64g', len(gates)))
                self.assertIsNone(failure_credit(report))
                self.assertNotIn('cpu_checks', report)
                gpu.assert_not_called()
        self.assertEqual(self.gates(), [('preflight-001', '64g', 600), ('preflight-001-escalated', '64g', ESCALATION_SECONDS)])

    async def test_every_ending_of_the_escalated_run(self):
        # NVFP4 5483315.0 episode 10: 600 s, then two runs of 46 min that both died of memory, then the GPU.
        def finding():
            gate = killed_gate(clean=True)
            clean = gate.request

            async def request(method, **kwargs):
                checked = await clean(method, **kwargs)
                race = json.loads(checked['stdout'])['racecheck']
                race.update(status='failed', failure_kind='checker_findings',
                            report={'verdict': 'error', 'findings': [{'kind': 'data_race', 'proven': True}]})
                return {**checked, 'stdout': json.dumps({'racecheck': race}).encode()}
            gate.request = request
            return gate
        crash = lambda code, **options: killed_gate(exit_code=code, checks_seconds=1000., message='Aborted', **options)
        memory, crashed = 'cpu_check_memory_exceeded', 'cpu_check_crashed'
        for name, gates, kind, runs in (
                ('time', [killed_gate(checks_seconds=1799.)], 'cpu_check_budget_exceeded', 2),
                ('killed for memory', [killed_gate(checks_seconds=1000., oom_kills=1)], memory, 2),
                ('a check out of memory', [check_out_of_memory()], memory, 2),
                ('failed allocation', [killed_gate(exit_code=134, checks_seconds=1000.,
                                                   message='memory allocation of 92280 bytes failed')], memory, 2),
                ('abort after an OOM kill', [crash(134, oom_kills=1)], memory, 2),
                ('segfault after an OOM kill', [crash(139, oom_kills=2)], memory, 2),
                ('crash, then crash', [crash(134, oom_kills=0), crash(134, oom_kills=0)], crashed, 3),
                ('crash, then memory', [crash(134), killed_gate(checks_seconds=1000., oom_kills=1)], crashed, 3),
                ('crash, then clean', [crash(139), killed_gate(clean=True)], None, 3),
                ('proven defect', [finding()], 'checker_findings', 2),
                ('clean', [killed_gate(clean=True)], None, 2)):
            with self.subTest(name):
                # evaluate() (cpu_side) requires exactly one GPU run after every ending without a verdict.
                report, count, gpu, _ = await self.evaluate(killed_gate(), *gates)
                self.assertEqual((report.get('failure_kind'), count), (kind, runs))
                self.assertEqual(report['correct'], kind is None)
                self.assertEqual(gpu.await_count, int(kind is None))
        # The first, short run is as before: a crash with an OOM kill is repeated once.
        report, count, _, _ = await self.evaluate(crash(134, oom_kills=1), killed_gate(clean=True))
        self.assertTrue(report['correct'] and count == 2)

    async def test_a_rust_allocation_abort_is_out_of_memory_not_a_crash(self):
        aborted = lambda message: killed_gate(exit_code=134, checks_seconds=50., message=message)
        report, gates, _, _ = await self.evaluate(aborted('memory allocation of 34359738368 bytes failed'))
        self.assertEqual((report['failure_kind'], gates), ('cpu_check_memory_exceeded', 1))
        # Exit 134 with any other message is still a crash, and is repeated once.
        report, gates, _, _ = await self.evaluate(aborted('Aborted'), aborted('Aborted'))
        self.assertEqual((report['failure_kind'], gates), ('cpu_check_crashed', 2))

    async def test_a_crash_then_a_repeat_out_of_memory_keeps_the_crash(self):
        from .core import tool_result
        for repeat in (killed_gate(checks_seconds=81., oom_kills=1), check_out_of_memory()):
            report, gates, _, _ = await self.evaluate(killed_gate(exit_code=134, checks_seconds=50.), repeat)
            self.assertEqual((report['failure_kind'], report['retry_outcome'], gates), ('cpu_check_crashed', 'out_of_memory', 2))
            self.assertEqual(report['retry']['attempt'], 'preflight-001-retry1')
            self.assertEqual(tool_result(report, 1, None, messages='v11')['message'],
                             'The CPU safety checker crashed, and its repeat on the same kernel ran out of memory. '
                             'This is a limit of the evaluation system, not a defect found in the kernel. The kernel '
                             'was not graded.')

    async def test_budget_and_cpu_time_kills_are_never_out_of_memory(self):
        # The budget and the CPU-time limit are decided first, even when the memory limit also fired.
        report, gates, _, _ = await self.evaluate(killed_gate(oom_kills=1), killed_gate(checks_seconds=1750., oom_kills=1))
        self.assertEqual((report['failure_kind'], gates), ('cpu_check_budget_exceeded', 2))
        report, gates, _, _ = await self.evaluate(killed_gate(checks_seconds=209.6, cpu_seconds=612.5, oom_kills=1))
        self.assertEqual((report['failure_kind'], gates), ('cpu_check_execution', 1))
        self.assertIn('cpu_limit_kill', report)
        # SIGXCPU is the CPU-time limit's own signal, never the memory limit's.
        report, _, _, _ = await self.evaluate(killed_gate(exit_code=152, checks_seconds=30., oom_kills=None))
        self.assertEqual(report['failure_kind'], 'cpu_check_execution')

    def test_memory_kill_needs_a_sigkill_and_an_oom_kill_when_counted(self):
        from .core import memory_kill
        self.assertTrue(memory_kill(137, False, 1))
        self.assertTrue(memory_kill(-9, False, None))
        self.assertFalse(memory_kill(137, False, 0))
        self.assertFalse(memory_kill(137, True, 1))
        self.assertFalse(memory_kill(1, False, 1))
        self.assertFalse(memory_kill(152, False, 1))

    async def test_reports_name_whether_the_gate_or_the_gpu_ended_them(self):
        # The model's tool_result names the CPU check's stage only for reports the gate ended.
        report, gates, _, _ = await self.evaluate(killed_gate(checks_seconds=30.))
        self.assertEqual((report['failure_kind'], report['evaluated_by'], gates), ('cpu_check_execution', 'cpu_gate', 1))
        report, _, gpu, _ = await self.evaluate(killed_gate(clean=True))
        self.assertEqual(report['evaluated_by'], 'gpu')

    async def test_reports_carry_the_gate_time_and_results_show_it_when_asked(self):
        # evaluate_cpu_time: every result whose gate ran says how long the checks took of their limit.
        from .core import tool_result
        # An overrun's result shows its escalated run, against that run's limit, after which there is no other.
        rerun = '; a check that takes longer is run again with a 1800 s limit'
        cases = (((killed_gate(clean=True),), 'passed', '300 s of 600 s limit' + rerun, 600),
                 ((killed_gate(checks_seconds=209.6, cpu_seconds=612.5),), 'not_graded', '210 s of 600 s limit' + rerun, 600),
                 ((killed_gate(checks_seconds=599.76), killed_gate(checks_seconds=1799.)), 'not_graded',
                  '1799 s of 1800 s limit', 1800))
        for gates, status, shown_time, limit in cases:
            report, _, _, _ = await self.evaluate(*gates)
            report.setdefault('latency_ms', 1.)  # the stub GPU report of a pass has no timing
            with self.subTest(status=status, shown=shown_time):
                self.assertEqual(report['cpu_gate_time']['limit_seconds'], limit)
                shown = tool_result(report, 1, None, messages='v10', cpu_time=True)
                self.assertEqual((shown['status'], shown['cpu_check_time']), (status, shown_time))
                off = tool_result(report, 1, None, messages='v10')
                self.assertNotIn('cpu_check_time', off)
                self.assertEqual({k: v for k, v in shown.items() if k != 'cpu_check_time'}, off)
        # A failed result (checker findings) shows it too; a report without the gate's time does not.
        findings = {'correct': False, 'eligible': False, 'failure_kind': 'checker_findings', 'evaluated_by': 'cpu_gate',
                    'cpu_checks': {'racecheck': {'tool': 'racecheck', 'failure_kind': 'checker_findings',
                                                 'report': {'verdict': 'findings', 'summary': 'race', 'findings': []}}},
                    'cpu_gate_time': {'seconds': 412.4, 'limit_seconds': 600}}
        shown = tool_result(findings, 2, None, messages='v10', cpu_time=True)
        self.assertEqual((shown['status'], shown['cpu_check_time']), ('failed', '412 s of 600 s limit' + rerun))
        # The stored grade of an unchanged start kernel: no check ran.
        passed = {'correct': True, 'latency_ms': 1., 'cpu_gate_time': {'seconds': 557., 'limit_seconds': 600}}
        self.assertEqual(tool_result(passed, 3, None, cpu_time=True)['cpu_check_time'], '557 s of 600 s limit' + rerun)
        self.assertNotIn('cpu_check_time', tool_result({**passed, 'start_graded_from': {}}, 3, None, cpu_time=True))
        gpu_only = {'correct': False, 'failure_kind': 'gpu_timeout', 'evaluated_by': 'gpu'}
        self.assertNotIn('cpu_check_time', tool_result(gpu_only, 3, None, cpu_time=True))

    def test_gate_seconds_prefers_the_checks_then_the_request(self):
        from .checked_evaluator import gate_seconds
        self.assertEqual(gate_seconds({'checks': 6., 'gate_request': 70.2, 'total': 90.}), 6.)
        self.assertEqual(gate_seconds({'gate_request': 70.2, 'total': 90.}), 70.2)
        self.assertEqual(gate_seconds({'total': 90.}), 90.)
        self.assertIsNone(gate_seconds({}))

    def test_budget_kill_needs_a_kill_signal_and_the_elapsed_budget(self):
        from .checked_evaluator import budget_kill
        marks = {'python_start': 0., 'python_done': 599.76, 'request_sent': 0., 'result_received': 600.06}
        self.assertEqual(budget_kill(137, marks, 600)['elapsed_seconds'], 599.76)
        self.assertEqual(budget_kill(-9, marks, 600)['exit_code'], -9)
        self.assertIsNone(budget_kill(1, marks, 600))  # a checker crash
        self.assertIsNone(budget_kill(137, {**marks, 'python_done': 400.}, 600))
        # Without the checks' marks, the whole request's wall time decides.
        self.assertEqual(budget_kill(137, {'request_sent': 0., 'result_received': 600.06}, 600)['elapsed_from'],
                         'request_sent')
        self.assertIsNone(budget_kill(137, {}, 600))


class AddressSpaceTests(unittest.TestCase):
    def test_a_sandbox_of_more_than_32_gb_has_twice_its_memory(self):
        from . import checked_evaluator, enroot_worker
        from .enroot_environment import size_bytes
        limit = {size: enroot_worker.address_space(size_bytes(size)) >> 30
                 for size in ('16g', checked_evaluator.CPU_GATE_MEMORY)}
        self.assertEqual(checked_evaluator.CPU_GATE_MEMORY, '64g')
        self.assertEqual(limit, {'16g': 64, '64g': 128})
        # It is the limit the sandbox's entry script gets.
        self.assertIn("'/opt/tirx-exec.py', str(address_space(args.memory))", Path(enroot_worker.__file__).read_text())


class FreshGateProcessTests(unittest.TestCase):
    """The gate's process imports no TIRx library before it loads the kernel; what a library changes when it is
    first imported there (tvm_tirx sets sys.excepthook) must not be taken for the kernel's doing."""
    LIBRARIES = ('tvm_ffi', 'tvm_tirx', 'tirx_kernels')
    LOAD = """if True:
        import json, sys
        sys.path.insert(0, sys.argv[1])
        import cpu_gate
        early = sorted(m for m in sys.modules if m.startswith(('tvm', 'tirx')))
        assert not early, f'loaded before the kernel: {early}'
        from harness_check import bounded_load
        path, entry, parameters = sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
        bounded_load(path, entry=entry, parameters=tuple(parameters))
        assert 'tvm_tirx' in sys.modules, 'the kernel did not load the real libraries'
        print('loaded')
        """

    def test_a_start_kernel_loads_in_a_process_that_imported_only_the_gate(self):
        missing = [name for name in self.LIBRARIES if importlib.util.find_spec(name) is None]
        if missing:
            self.skipTest(f'needs the real TIRx libraries of the sandbox image; missing here: {", ".join(missing)}')
        setup = GATE.parent
        kernels = {}  # one start kernel of each task
        for variant in json.loads((setup / 'start-kernels/variants.json').read_text())['variants'].values():
            kernels.setdefault(variant['task'], variant['sha256'])
        self.assertTrue(kernels)
        for task, sha in kernels.items():
            spec = json.loads((setup / f'tasks/{task}.json').read_text())
            with self.subTest(task=task):
                run = subprocess.run(
                    [sys.executable, '-c', self.LOAD, str(setup), str(setup / f'start-kernels/kernels/{sha}.py'),
                     spec['entry'], json.dumps(spec['parameters'])], capture_output=True, text=True, timeout=600)
                self.assertEqual((run.returncode, run.stdout), (0, 'loaded\n'), run.stderr[-3000:])


class GateCommandLineTests(unittest.TestCase):
    """The gate runs only as evaluate's step (`cpu_gate.py --gate`); run by hand in the model's sandbox
    (r ep1 t98: `cd /opt && python cpu_gate.py --help` emptied /workspace/kernel.py) it refuses and
    writes nothing."""

    def test_only_the_gate_flag_runs_the_gate(self):
        gate = load_gate(flood)
        for argv in ([], ['--help'], ['-h'], ['kernel.py'], ['--gate', 'x'], ['--gate=1'],
                     ['--gate', '--entry', 'probe'], ['--entry', 'probe']):
            ran, err = [], io.StringIO()
            with self.subTest(argv=argv), patch('sys.stderr', err):
                self.assertEqual(gate.script(argv, run=lambda: ran.append(1)), 2)
                self.assertEqual(ran, [])
                self.assertIn('nothing was read or written', err.getvalue())
        ran = []
        self.assertEqual(gate.script(['--gate'], run=lambda: ran.append(1)), 0)
        self.assertEqual(ran, [1])

    def test_the_gate_and_the_workers_check_only_the_tasks_entry(self):
        """The gate's checks name no entry, so harness_check checks the task's own (GateOrderTests' check stand-ins
        take a path and a mode only), and no trusted file reads a test kernel's name."""
        seen = []

        def check(*args, **kwargs):
            seen.append((args[1:], kwargs))
            return {'source_sha256': 'x', 'tool': args[1], 'status': 'unsupported', 'stage': args[1],
                    'failure_kind': 'checker_unsupported'}
        load_gate(check).checks_and_diagnosis('kernel.py')
        self.assertEqual(seen, [((mode,), {}) for mode in ('racecheck', 'synccheck', 'dump')])
        for name in ('cpu_gate', 'task_worker', 'staged_measure', 'profile_worker'):
            source = GATE.with_name(f'{name}.py').read_text()
            self.assertNotIn('--entry', source, name)
            self.assertNotIn('parameters=None', source, name)

    def test_a_refused_run_leaves_the_workspace_kernel_untouched(self):
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # /opt as the image has it: the gate beside harness_check.py (reduced to the names it imports).
            opt = root / 'opt'
            opt.mkdir()
            (opt / 'cpu_gate.py').write_bytes(GATE.read_bytes())
            (opt / 'harness_check.py').write_text('ENVIRONMENT_ERRORS = bound_result = check = compile_check = crash_cause = None\n')
            kernel = root / 'kernel.py'
            kernel.write_text('the model kernel\n')
            for argv in (['--help'], []):
                done = subprocess.run([sys.executable, str(opt / 'cpu_gate.py'), *argv], cwd=opt, input='',
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertEqual(done.stdout, '')
                self.assertIn('not a command for this workspace', done.stderr)
            self.assertEqual(kernel.read_text(), 'the model kernel\n')
            self.assertEqual(sorted(p.name for p in root.iterdir()), ['kernel.py', 'opt'])
            self.assertEqual(sorted(p.name for p in opt.iterdir() if p.name != '__pycache__'),
                             ['cpu_gate.py', 'harness_check.py'])

    def test_the_gate_commands_pass_the_flag(self):
        worker = (Path(__file__).with_name('enroot_worker.py')).read_text()
        self.assertIn('{ python /opt/cpu_gate.py --gate; s=$?', worker)
        evaluator = (Path(__file__).with_name('checked_evaluator.py')).read_text()
        self.assertIn("python /opt/cpu_gate.py --gate']", evaluator)


if __name__ == '__main__':
    unittest.main()
