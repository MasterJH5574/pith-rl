"""Every active task runs in the one shared runner (task_worker.py) and is graded by the same rules.

python3 -m unittest examples.tirx_agent.test_shared_runner -v

The first class fails when a task brings a runner of its own, the second when the sandbox tools branch on a task's
name. The third runs stand-in failures of a kernel through
remote_executor's staged measure (test_staged_measure's stubs, no GPU); the client grades what each reports.
"""
import ast
from dataclasses import make_dataclass
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from unittest.mock import MagicMock

from . import task_registry
from . import test_b200
from . import test_staged_measure as stubs
from .core import tool_result
from .kcoral_evaluator import trusted_files
from .performance_reward import COMPILER, failure_credit

BASE = stubs.BASE
setUpModule, tearDownModule = test_b200.setUpModule, test_b200.tearDownModule

# What the stand-in kernel does at one call; BEHAVIOUR is {call number: {action: value}}.
ACTIONS = r'''
import os, signal
BEHAVIOUR = %(behaviour)r
calls = 0
def before(arrays):
    global calls
    calls += 1
    action = BEHAVIOUR.get(str(calls), {})
    if 'raise' in action:
        raise RuntimeError(action['raise'])
    if 'read_back' in action:
        def numpy():
            raise RuntimeError(action['read_back'])
        arrays[-1].numpy = numpy
    if 'crash' in action:
        os.kill(os.getpid(), signal.SIGSEGV)
    while 'spin' in action:
        pass
    return action
def after(action, arrays):
    if 'wrong' in action:
        arrays[-1].data.view('uint8')[...] = 0x7f
    if 'input' in action:
        arrays[0].data.view('uint8').reshape(-1)[:2] ^= 1
'''
KERNEL = ACTIONS + r'''
import importlib
from task_worker import from_torch, to_torch
ORACLE = importlib.import_module(%(oracle)r)
def main(*arrays):
    action = before(arrays)
    state = {name: array.data.reshape(shape) for array, (name, shape, *_) in zip(arrays, ORACLE.BUFFERS)}
    tensors = [to_torch(state[name], 'cpu') for name, *_ in ORACLE.BUFFERS]
    dtypes = {name: dtype for name, _, dtype, _ in ORACLE.BUFFERS}
    for name, value in ORACLE.torch_reference(*tensors).items():
        state[name][...] = from_torch(value, dtypes[name])
    after(action, arrays)
'''
ILLEGAL = 'CUDA: an illegal memory access was encountered'
RUN = 'candidate_run case 2'
# name: (what the kernel does in the second case, the client's failure_kind, the phase in the envelope, requests sent)
FAILURES = {
    'launch failure': ({'raise': 'CUDALaunch Error: CUDA_ERROR_INVALID_VALUE\n grid=(0,1,1)'}, 'gpu_execution_error', RUN, 2),
    'illegal address': ({'raise': ILLEGAL}, 'gpu_execution_error', RUN, 1),
    'illegal address at the read-back': ({'read_back': ILLEGAL}, 'gpu_environment_error', 'trusted_check case 2', 2),
    'ECC error': ({'raise': 'CUDA: uncorrectable ECC error encountered'}, 'gpu_environment_error', RUN, 1),
    'out of memory': ({'raise': 'cudaErrorMemoryAllocation (2): out of memory'}, 'gpu_environment_error', RUN, 1),
    'device unavailable': ({'raise': 'CUDA-capable device(s) is/are busy or unavailable'}, 'gpu_environment_error', RUN, 1),
    'host exception': ({'raise': 'Mismatched A.shape[0] on argument #0'}, 'gpu_evaluator_error', RUN, 1),
    'refused tensor map': ({'raise': test_b200.GpuFaultFeedbackTests.BOX}, 'gpu_execution_error', RUN, 1),
    'host crash': ({'crash': 1}, 'runtime_crash', RUN, 1),
    'hang': ({'spin': 1}, 'kernel_timeout', RUN, 2),
    'wrong output': ({'wrong': 1}, 'correctness', 'trusted_check case 2', 1),
    'changed input': ({'input': 1}, 'correctness', 'trusted_check case 2', 1),
}


TASKS = ('gemm', 'silu_and_mul')


def measure(task, behaviour):
    with mock.patch.object(stubs, 'KERNEL', KERNEL):
        return stubs.measure(task, behaviour, True)


def graded(*envelopes):
    """(the client's report, requests sent) of a judge that answers with these envelopes in turn, the last one again."""
    Result = make_dataclass('Result', ['status', 'results', 'request_id'])
    Failed = make_dataclass('Failed', ['status', 'results', 'request_id', 'error'])
    source = 'candidate'
    with tempfile.TemporaryDirectory() as root:
        evaluator = test_b200.make_evaluator(root)

        def answer(envelope):
            if 'raised' in envelope:
                return Failed('FAILED', {}, 'r', {'kind': 'engine', 'message': envelope['raised']})
            hashes = test_b200.judge_hashes(evaluator, source)
            envelope = {**envelope, 'source_hashes': hashes, 'device_uuid': evaluator.expected_device_uuid,
                        'artifact_sha256': test_b200.DIGESTS}
            if envelope['exit_code'] == 0:
                envelope['stdout'] = json.dumps({
                    **json.loads(envelope['stdout']), 'sha256': hashes['kernel.py'], 'task_id': evaluator.task_id,
                    'reference_sha256': evaluator.hashes[evaluator.reference_name], 'compiler_version': COMPILER})
            return Result('COMPLETED', {'evaluation': envelope}, 'r')
        client = MagicMock()
        client.__enter__.return_value = client
        client.health.return_value = {'versions': {'tvm_tirx': COMPILER}, 'target': {'arch': 'sm_100a'}, 'instance_id': 'test'}
        answers = [answer(envelope) for envelope in envelopes]
        client.execute.side_effect = answers + answers[-1:] * 5
        with mock.patch('examples.tirx_agent.kcoral_evaluator.Client', return_value=client):
            return test_b200.evaluate(evaluator, source, Path(root) / 'evaluation'), client.execute.call_count


class SharedRunnerTests(unittest.TestCase):
    def test_every_active_task_uses_the_shared_runner(self):
        for name, task in task_registry.tasks('active').items():
            for label, shape in task.shapes.items():
                with self.subTest(task=name, shape=label), tempfile.TemporaryDirectory() as directory:
                    _, worker, reference, files = trusted_files(name, label)
                    module = reference.removesuffix('.py')
                    self.assertEqual(files[worker], "import json\nfrom task_worker import main\n"
                                     f"print(json.dumps(main('{module}')))\n")
                    self.assertEqual(files['task_worker.py'], (BASE / 'task_worker.py').read_text())
                    self.assertEqual(shape.oracle['module'], reference)
                    self.assertEqual(set(shape.artifacts), {'prepare.json', 'candidate.so'})
                    evaluator = test_b200.make_evaluator(directory, task=name, size=label)
                    self.assertEqual(evaluator.staged, (BASE / 'staged_measure.py').read_text())
                    # The judge's own reading of the entry: the staged measure of this oracle module.
                    self.assertEqual(stubs.executor().staged_oracle({**files, 'staged_measure.py': ''}, worker), module)

    def test_no_other_runner_is_accepted_or_exists(self):
        entries = {shape.worker for task in task_registry.tasks().values() for shape in task.shapes.values()}
        self.assertEqual(stubs.executor().ENTRIES, entries | {'probe_worker.py'})  # the judge's health check
        runners = {path.name for path in BASE.glob('*.py')
                   if {'prepare', 'measure', 'main'} <= {node.name for node in ast.parse(path.read_text()).body
                                                         if isinstance(node, ast.FunctionDef)}}
        self.assertEqual(runners, {'task_worker.py'})

    def test_the_runner_syncs_the_kernel_before_our_next_phase(self):
        # So that an asynchronous fault of the kernel is raised in the kernel's phase, never in ours.
        for name in ('task_worker.py', 'staged_measure.py'):
            lines = [line.strip() for line in (BASE / name).read_text().splitlines()]
            check, = [i for i, line in enumerate(lines) if line == "phase('trusted_check', f'case {runs[0]}')"]  # after a launch
            before = [line for line in lines[check - 4:check] if not line.startswith('mark(')]
            self.assertTrue(before[-1].endswith('dev.sync()'), (name, before))


class SharedChecksTests(unittest.TestCase):
    # What a sandbox, its gate and the judge run. The registry is where a task differs from the others.
    TOOLS = ('harness_check.py', 'cpu_gate.py', 'checker_compat.py', 'factory_contract.py', 'exploration_contract.py',
             'public_case.py', 'run_kernel.py', 'precompile.py', 'task_worker.py', 'staged_measure.py',
             'remote_executor.py', 'remote_runner.py', 'rl/build_task_guides.py', 'rl/build_kernel_catalog.py',
             'rl/repin_knowledge_base.py', 'rl/validate_tirx_runtime.py')
    # The rest of examples/tirx_agent is the controller; of it, explore_b200.py names the image key and inference.py
    # the model's attention backend.
    OTHERS = ('explore_b200.py', 'inference.py')

    def test_no_tool_chooses_by_a_tasks_name(self):
        names = set(task_registry.tasks()) | {'attention'}
        paths = [BASE / name for name in self.TOOLS] + [
            path for path in Path(__file__).parent.glob('*.py')
            if not path.name.startswith('test_') and path.name not in self.OTHERS]
        for path in paths:
            tree = ast.parse(path.read_text())
            found = [f'line {node.lineno}: {ast.unparse(node)}' for node in ast.walk(tree)
                     if isinstance(node, (ast.Compare, ast.Match, ast.Subscript, ast.Dict))
                     for part in ast.iter_child_nodes(node)
                     for leaf in ([part] if isinstance(part, ast.Constant) else ast.walk(part)
                                  if isinstance(node, (ast.Compare, ast.Match)) else [])
                     if isinstance(leaf, ast.Constant) and leaf.value in names]
            with self.subTest(file=path.name):
                self.assertEqual(found, [])
                self.assertNotIn('LEGACY_TASKS', path.read_text())

    def test_every_sandbox_reads_its_task_from_the_registry(self):
        for name, task in task_registry.tasks().items():
            for label in task.shapes:
                with self.subTest(task=name, shape=label):
                    shape = task_registry.sandbox_shape(name, label)
                    self.assertEqual(shape, None if label == task.default_shape else label)
                    pins = (task_registry.task_file_pins([name])[name] if shape is None
                            else task_registry.shape_file_pins([name])[name][shape])
                    self.assertTrue({f'/opt/tirx-tasks/{name}.json', f"/opt/tirx-docs/{task.sandbox['docs']}",
                                     f"/opt/{task.shape(label).oracle['module']}"} <= set(pins))


class ErrorRuleTests(unittest.TestCase):
    def test_every_failure_is_graded_as_in_the_other_tasks(self):
        for name, (action, kind, phase, requests) in FAILURES.items():
            for task in TASKS:
                with self.subTest(failure=name, task=task):
                    envelope = measure(task, {'2': action})
                    if name == 'hang':
                        self.assertIn('last phase candidate_run case 2', envelope['raised'])
                    else:
                        self.assertEqual(envelope['phase'], phase)
                    report, sent = graded(envelope)
                    self.assertEqual((report['failure_kind'], sent), (kind, requests))
                    self.assertEqual(failure_credit(report),
                                     None if kind in ('gpu_environment_error', 'gpu_evaluator_error') else -1.)
                    if name == 'refused tensor map':
                        self.assertEqual(report['refused_tensor_map'], 'boxDim')

    def test_a_correct_gemm_passes_every_case(self):
        envelope = measure('gemm', {})
        report = json.loads(envelope['stdout'])
        self.assertTrue(report['correct'])
        self.assertEqual(len(report['correctness_cases']), 9)

    def test_only_the_second_run_can_blame_the_kernel_for_an_error_in_our_phase(self):
        def answer(exit_code, phase, error):
            base = {'exit_code': exit_code, 'stderr': '', 'stdout': '', 'isolation': 'test', 'worker_step': 'measure', 'phase': phase}
            if exit_code:
                return {**base, 'stderr': error}
            failed = {'failure_kind': 'execution', 'error': error} if error else {
                'failure_kind': None, 'latency_ms': 0.5, 'candidate_samples_ms': [0.5]}
            return {**base, 'stdout': json.dumps({'correct': not error, 'eligible': not error, 'numerically_correct': not error, **failed})}
        other = 'CUDA error 999'
        case = {'ok': False, 'failed_elements': 3, 'case': 'random_1'}
        wrong = {**answer(0, 'trusted_check case 1', None), 'stdout': json.dumps({
            'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
            'case': 'random_1', 'error': str(case), 'correctness_cases': [case]})}
        for first, second, kind in [
                (answer(70, 'trusted_check case 1', ILLEGAL), answer(134, RUN, ILLEGAL), 'gpu_execution_error'),
                (answer(70, 'trusted_check case 1', ILLEGAL), answer(0, RUN, ILLEGAL), 'gpu_execution_error'),
                (answer(0, RUN, other), wrong, 'gpu_execution_unconfirmed'),
                (answer(0, RUN, other), answer(0, 'trusted_timing', None), 'gpu_execution_unconfirmed'),
                (answer(0, 'trusted_check case 1', other), answer(0, 'trusted_check case 1', other), 'gpu_environment_error'),
                (answer(0, 'trusted_check case 1', other), answer(0, RUN, other), 'gpu_execution_unconfirmed'),
                (answer(0, RUN, other), answer(0, 'trusted_check case 1', other), 'gpu_execution_unconfirmed'),
                (answer(0, RUN, other), answer(0, RUN, other), 'gpu_execution_error')]:
            with self.subTest(first=first, second=second):
                report, sent = graded(first, second)
                self.assertEqual((report['failure_kind'], sent), (kind, 2))
                self.assertEqual(failure_credit(report), -1. if kind == 'gpu_execution_error' else None)
        # A repeat that passes or finds a wrong result is the result: the model is told nothing of the first run, which
        # is kept for us.
        passed = {**answer(0, 'trusted_timing', None), 'stdout': json.dumps(
            {'correct': True, 'eligible': True, 'numerically_correct': True, 'failure_kind': None, 'latency_ms': 0.5,
             'candidate_samples_ms': [0.5]})}
        for second, kind, credit in ((passed, None, None), (wrong, 'correctness', -1.)):
            clean = graded(second)[0]
            for first in (answer(70, 'trusted_check case 1', ILLEGAL), answer(0, 'trusted_setup', other)):
                with self.subTest(first=first, second=second):
                    report, sent = graded(first, second)
                    self.assertEqual((report['correct'], report.get('failure_kind'), failure_credit(report), sent),
                                     (kind is None, kind, credit, 2))
                    rerun = report['execution_rerun']
                    self.assertEqual((rerun['used'], rerun['failure_kind'], rerun['first']['phase']),
                                     ('evaluation-rerun', kind, first['phase']))
                    self.assertIn(ILLEGAL if first['exit_code'] else other, rerun['first']['error'])
                    self.assertEqual(rerun['service_request_id'], report['service_request_id'])
                    self.assertEqual(set(report) - set(clean), {'execution_rerun'})
                    self.assertEqual(tool_result(report, 1, None), tool_result(clean, 1, None))
        # In the kernel's phase, or from a worker without phase lines, one run is enough, as before.
        for phase in (RUN, 'candidate_timing', None):
            report, sent = graded(answer(134, phase, ILLEGAL))
            self.assertEqual((report['failure_kind'], report['phase'], sent), ('gpu_runtime_error', phase, 1))


if __name__ == '__main__':
    unittest.main()
