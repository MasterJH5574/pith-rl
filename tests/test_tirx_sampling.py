"""Torch-free tests of the rollout-only sampling arm (examples/tirx_agent/sampling.py): full-support
sampling is unchanged without "rollout_sampling", the arm's flags and requests carry its top-p/top-k,
any mismatch between the two is refused, and training refuses the arm.

Runs with unittest (python3 -m unittest tests.test_tirx_sampling) or pytest.
"""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
RL = REPO / 'setup/tirx-b200/rl'
sys.path.insert(0, str(REPO))

from examples.tirx_agent import sampling  # noqa: E402
from examples.tirx_agent.generate import validate_sampling  # noqa: E402

ARM = RL / 'v11-edit-compaction-qwen-sampling-config.json'
BASE = RL / 'v11-edit-compaction-config.json'


def slime_params(temperature=1.0, top_p=1.0, top_k=-1):
    """GenerateState.sampling_params as slime builds them from the rollout flags."""
    params = dict(temperature=temperature, top_p=top_p, top_k=top_k, max_new_tokens=8192, stop=None,
                  stop_token_ids=None, skip_special_tokens=False, no_stop_trim=True,
                  spaces_between_special_tokens=False)
    if top_p != 1.0:
        params['custom_params'] = {'return_top_p_token_ids': True}
    return params


def bench_arguments(config=None):
    """The driver argv run_rollout_bench.sh execs: a stand-in python captures it and runs `-m` itself."""
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / 'python').write_text(
            f'#!/bin/sh\n[ "$1" = -m ] && exec {sys.executable} "$@"\nprintf "%s\\0" "$@" > "$CAPTURE"\n')
        (scratch / 'python').chmod(0o755)
        env = dict(os.environ, PATH=f'{scratch}:{os.environ["PATH"]}', CAPTURE=str(scratch / 'argv'),
                   TIRX_RL_OUTPUT='/tmp/out', TIRX_HF_CHECKPOINT='/ckpt')
        env.pop('TIRX_RL_CONFIG', None)
        if config is not None:
            env['TIRX_RL_CONFIG'] = str(config)
        run = subprocess.run(['bash', str(RL / 'run_rollout_bench.sh')], env=env, capture_output=True, text=True)
        if run.returncode:
            return run, None
        return run, (scratch / 'argv').read_text().split('\0')[:-1]


def flag(argv, name):
    return argv[argv.index(name) + 1]


class DefaultUnchanged(unittest.TestCase):
    def test_configs_without_the_key_keep_full_support(self):
        for path in RL.glob('*config*.json'):
            if path != ARM:
                self.assertIsNone(sampling.configured(json.loads(path.read_text())), path.name)

    def test_request_is_byte_identical(self):
        params = slime_params()
        old = {**params, 'max_new_tokens': 4096, 'top_k': -1}
        self.assertEqual(json.dumps(sampling.request_params(params, None, 4096)), json.dumps(old))
        params['top_k'] = 0
        self.assertEqual(sampling.request_params(params, None, 7)['top_k'], -1)

    def test_validation_is_unchanged(self):
        validate_sampling(slime_params())
        validate_sampling(slime_params(top_k=0))
        for params in ({'top_p': .95}, {'temperature': .6}, {'top_k': 20}, {'min_p': .1},
                       {'repetition_penalty': 1.1}, {'presence_penalty': .5}):
            with self.assertRaisesRegex(ValueError, 'full-support'):
                validate_sampling(params)

    def test_launch_flags_are_unchanged(self):
        for config in (None, BASE):
            run, argv = bench_arguments(config)
            self.assertIsNotNone(argv, run.stderr)
            self.assertEqual(argv[argv.index('--rollout-temperature'):argv.index('--rollout-temperature') + 6],
                             ['--rollout-temperature', '1', '--rollout-top-p', '1', '--rollout-top-k', '-1'])

    def test_arm_config_is_the_base_plus_the_key(self):
        arm = json.loads(ARM.read_text())
        self.assertEqual(arm.pop('rollout_sampling'), {'top_p': 0.95, 'top_k': 20})
        self.assertEqual(arm, json.loads(BASE.read_text()))


class ArmAccepted(unittest.TestCase):
    def setUp(self):
        self.arm = sampling.configured(json.loads(ARM.read_text()))

    def test_launch_flags_carry_the_arm(self):
        run, argv = bench_arguments(ARM)
        self.assertIsNotNone(argv, run.stderr)
        self.assertEqual((flag(argv, '--rollout-temperature'), flag(argv, '--rollout-top-p'),
                          flag(argv, '--rollout-top-k')), ('1', '0.95', '20'))
        self.assertIn('--debug-rollout-only', argv)

    def test_slime_params_from_those_flags_pass(self):
        params = slime_params(top_p=float('0.95'), top_k=int('20'))
        validate_sampling(params, self.arm)
        request = sampling.request_params(params, self.arm, 4096)
        self.assertEqual((request['temperature'], request['top_p'], request['top_k'], request['max_new_tokens']),
                         (1.0, 0.95, 20, 4096))
        self.assertNotIn('custom_params', request)
        self.assertEqual(params['custom_params'], {'return_top_p_token_ids': True})  # not mutated

    def test_effective_params_recorded(self):
        self.assertEqual(sampling.effective(self.arm), {'temperature': 1, 'top_p': 0.95, 'top_k': 20, 'min_p': 0,
            'frequency_penalty': 0, 'presence_penalty': 0, 'repetition_penalty': 1})


class MismatchRejected(unittest.TestCase):
    def setUp(self):
        self.arm = sampling.configured(json.loads(ARM.read_text()))

    def test_requests_that_differ_from_the_config(self):
        for params in (slime_params(), slime_params(top_p=.95), slime_params(top_k=20),
                       slime_params(top_p=.9, top_k=20), slime_params(top_p=.95, top_k=40),
                       slime_params(temperature=.6, top_p=.95, top_k=20),
                       {**slime_params(top_p=.95, top_k=20), 'min_p': .05},
                       {**slime_params(top_p=.95, top_k=20), 'repetition_penalty': 1.05}):
            with self.assertRaisesRegex(ValueError, 'differs from the configured rollout_sampling'):
                validate_sampling(params, self.arm)
        with self.assertRaisesRegex(ValueError, 'full-support'):
            validate_sampling(slime_params(top_p=.95, top_k=20))

    def test_malformed_configs(self):
        for value in ({'top_p': .95}, {'top_p': .95, 'top_k': 20, 'min_p': 0}, {'top_p': 0, 'top_k': 20},
                      {'top_p': 1.5, 'top_k': 20}, {'top_p': .95, 'top_k': 0}, {'top_p': .95, 'top_k': 2.0},
                      {'top_p': True, 'top_k': 20}, {'top_p': 1, 'top_k': -1}, [0.95, 20]):
            with self.assertRaises(ValueError):
                sampling.configured({'rollout_sampling': value})
        with tempfile.TemporaryDirectory() as scratch:
            bad = Path(scratch) / 'config.json'
            bad.write_text(json.dumps({'rollout_sampling': {'top_p': .95}}))
            run, argv = bench_arguments(bad)
            self.assertIsNone(argv)
            self.assertIn('Could not derive the rollout sampling flags', run.stderr)


def stub_modules():
    """The modules generate() imports first, stubbed: the refusal precedes everything they serve."""
    modules = {}
    for name, attributes in (('slime.rollout.sglang_rollout', ['GenerateState']), ('slime.utils.http_utils', ['post']),
                             ('examples.tirx_agent.checked_evaluator', ['CheckedEvaluator']),
                             ('examples.tirx_agent.explore_b200', ['assistant_turn_end', 'observation_formatter']),
                             ('examples.tirx_agent.inference', ['TOOLS']),
                             ('examples.tirx_agent.kcoral_evaluator', ['BUSY_RETRIES', 'RETRYABLE_JUDGE_ERRORS',
                              'EvaluationInfrastructureError', 'judge_wait_seconds'])):
        module = ModuleType(name)
        for attribute in attributes:
            setattr(module, attribute, None)
        modules[name] = module
    return modules


class TrainingRefused(unittest.TestCase):
    def test_refuse_training(self):
        sampling.refuse_training({})
        sampling.refuse_training(json.loads(BASE.read_text()))
        with self.assertRaisesRegex(RuntimeError, 'not supported yet'):
            sampling.refuse_training(json.loads(ARM.read_text()))

    def generate(self, debug_rollout_only, params):
        from examples.tirx_agent import generate
        args = SimpleNamespace(debug_rollout_only=debug_rollout_only)
        with mock.patch.dict(sys.modules, stub_modules()), mock.patch.dict(os.environ, {'TIRX_RL_CONFIG': str(ARM)}):
            asyncio.run(generate.generate(args, SimpleNamespace(), params))

    def test_generate_refuses_the_arm_outside_rollout_only(self):
        with self.assertRaisesRegex(ValueError, 'not supported yet'):
            self.generate(False, slime_params(top_p=.95, top_k=20))
        with self.assertRaisesRegex(ValueError, 'differs from the configured'):
            self.generate(True, slime_params())

    def test_one_step_driver_refuses_the_arm(self):
        """run_async_pithtrain.sh and run_one_step*.sh all exec one_step_driver.py; it refuses before
        parsing (stand-ins for ray and slime, which these tests do not need)."""
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            for name, source in (('ray/__init__.py', ''), ('slime/__init__.py', ''), ('slime/utils/__init__.py', ''),
                                 ('slime/utils/arguments.py', 'def parse_args(**_):\n    raise SystemExit("parsed")\n'),
                                 ('slime/observability/__init__.py', ''),
                                 ('slime/observability/logging_utils.py', 'configure_logger = None\n')):
                (scratch / name).parent.mkdir(parents=True, exist_ok=True)
                (scratch / name).write_text(source)
            for config, expected in ((ARM, 'Training with truncated rollout sampling'), (BASE, 'parsed')):
                env = dict(os.environ, PYTHONPATH=f'{scratch}:{REPO}', TIRX_RL_CONFIG=str(config),
                           TIRX_RL_OUTPUT=str(scratch / 'out'))
                run = subprocess.run([sys.executable, str(RL / 'one_step_driver.py'), '--check-only'], cwd=REPO,
                                     env=env, capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn(expected, run.stderr)


if __name__ == '__main__':
    unittest.main()
