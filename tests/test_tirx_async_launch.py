"""
Torch-free tests of the asynchronous multi-step TIRx launch (run_async_pithtrain.sh):

  1. The arguments run_async_pithtrain.sh passes satisfy async_steps.require_async_scope, which
     refuses every departure from the authorized layout.
  2. The guards' per-step directories and the in-place-sync policy-crossing rule.
  3. defer_cpu_validation.py builds the async srun next to an unchanged one-step srun, and refuses
     incomplete or misplaced async options.
  4. rollout_timeline.py selects one group, and async_step_results.py writes each step's verdict
     and timeline from what the guards and episodes write.
  5. The cluster wrapper refuses a launch without a step count.

Runs with unittest (python -m unittest tests.test_tirx_async_launch) or pytest.
"""
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

REPO = Path(__file__).resolve().parents[1]
RL = REPO / 'setup/tirx-b200/rl'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(RL))

from examples.tirx_agent.async_steps import allows_policy_crossing, require_async_scope, step_output  # noqa: E402
from examples.tirx_agent.generate import policy_versions  # noqa: E402
import async_step_results  # noqa: E402
import rollout_timeline  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, RL / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launched_arguments(steps=3, save_every=None):
    """The driver's argv from run_async_pithtrain.sh, captured by a stand-in python."""
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / 'python').write_text('#!/bin/sh\nprintf "%s\\0" "$@" > "$CAPTURE"\n')
        (scratch / 'python').chmod(0o755)
        env = dict(os.environ, PATH=f'{scratch}:{os.environ["PATH"]}', CAPTURE=str(scratch / 'argv'),
                   TIRX_RL_OUTPUT='/tmp/out', TIRX_HF_CHECKPOINT='/ckpt', TIRX_PITHTRAIN_LOAD='/step0',
                   TIRX_ASYNC_STEPS=str(steps))
        if save_every is not None:
            env['TIRX_SAVE_EVERY'] = str(save_every)
        run = subprocess.run(['bash', str(RL / 'run_async_pithtrain.sh')], env=env, capture_output=True, text=True)
        if run.returncode:
            return run, None
        return run, (scratch / 'argv').read_text().split('\0')[:-1]


def namespace(argv):
    """argv as the fields require_async_scope reads (slime's defaults for absent flags)."""
    fields = dict(colocate=False, offload_train=None, use_rollout_logprobs=False, use_tis=False,
                  flush_cache_interval=1, train_env_vars={})
    script, *argv = argv
    assert script.endswith('one_step_driver.py')
    i = 0
    while i < len(argv):
        name = argv[i].removeprefix('--').replace('-', '_')
        if i + 1 < len(argv) and not argv[i + 1].startswith('--'):
            value = argv[i + 1]
            value = json.loads(value) if value.startswith('{') else int(value) if value.lstrip('-').isdigit() else value
            i += 2
        elif name.startswith('no_'):
            name, value, i = name.removeprefix('no_'), False, i + 1
        else:
            value, i = True, i + 1
        fields[name] = value
    return SimpleNamespace(**fields)


class LaunchScope(unittest.TestCase):
    def test_launcher_arguments_are_the_authorized_scope(self):
        for steps, save_every in ((3, None), (3, 1), (1, None)):
            run, argv = launched_arguments(steps, save_every)
            self.assertEqual(run.returncode, 0, run.stderr)
            args = namespace(argv)
            require_async_scope(args, steps)
            self.assertEqual(args.save_interval, save_every or steps)
            self.assertEqual(args.save, '/tmp/out/checkpoint')
            self.assertEqual(args.load, '/step0')
            self.assertEqual(args.prompt_data, 'setup/tirx-b200/rl/gemm.jsonl')
            self.assertTrue(allows_policy_crossing(args))
            with self.assertRaisesRegex(ValueError, 'num-rollout'):
                require_async_scope(args, steps + 1)

    def test_scope_refuses_departures(self):
        _, argv = launched_arguments()
        departures = dict(flush_cache_interval=1, sglang_server_concurrency=40, use_rollout_logprobs=True,
                          use_tis=False, colocate=True, offload_train=True, train_env_vars={},
                          save_interval=4, update_weight_transport='disk', eval_interval=1,
                          data_source_path='examples.tirx_agent.one_step.OneGroupDataSource',
                          rollout_function_path='slime.rollout.sglang_rollout.generate_rollout')
        for name, value in departures.items():
            args = namespace(argv)
            setattr(args, name, value)
            with self.assertRaises(ValueError, msg=name):
                require_async_scope(args, 3)

    def test_launcher_refuses_bad_save_cadence(self):
        run, argv = launched_arguments(steps=2, save_every=3)
        self.assertEqual(run.returncode, 2)
        self.assertIsNone(argv)

    def test_cluster_wrapper_requires_a_step_count(self):
        env = {k: v for k, v in os.environ.items() if k != 'TIRX_ASYNC_STEPS'}
        run = subprocess.run(['bash', str(RL / 'cluster_async_pithtrain.sh'), 'r.json', 'step0'],
                             env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn('TIRX_ASYNC_STEPS', run.stderr)

    def test_scripts_parse(self):
        for name in ('run_async_pithtrain.sh', 'cluster_async_pithtrain.sh', 'cluster_one_step_pithtrain.sh',
                     'pithtrain_ray_node.sh', 'megatron_env.sh', 'node_local_output.sh', 'run_one_step_pithtrain.sh'):
            self.assertEqual(subprocess.run(['bash', '-n', str(RL / name)]).returncode, 0, name)


class StepLayout(unittest.TestCase):
    def test_step_output(self):
        self.assertEqual(step_output('/o', 1, 0), Path('/o'))
        self.assertEqual(step_output('/o', 3, 2), Path('/o/steps/rollout-2'))

    def test_policy_crossing_only_under_in_place_syncs(self):
        self.assertFalse(allows_policy_crossing(SimpleNamespace(flush_cache_interval=1)))
        self.assertFalse(allows_policy_crossing(SimpleNamespace()))
        self.assertTrue(allows_policy_crossing(SimpleNamespace(flush_cache_interval=0)))
        paused = {'weight_version': '3', 'weight_versions': [{'version': '2'}, {'version': '3'}]}
        with self.assertRaisesRegex(ValueError, 'crossed'):
            policy_versions(paused)
        self.assertEqual(policy_versions(paused, allow_crossing=True), {'2', '3'})
        self.assertEqual(policy_versions({'weight_version': '1'}, allow_crossing=True), {'1'})
        with self.assertRaisesRegex(ValueError, 'order'):
            policy_versions({'weight_version': '2', 'weight_versions': [{'version': '3'}]}, allow_crossing=True)
        with self.assertRaisesRegex(ValueError, 'provenance'):
            policy_versions({'weight_version': None}, allow_crossing=True)


class DeferredLaunch(unittest.TestCase):
    defer = load('defer_cpu_validation')
    result = '/w/pithtrain-contexts/3185709.122/group-alignment.json'
    step0 = '/w/pithtrain-checkpoints/qwen38-27b-step0'

    def test_one_step_command_is_unchanged(self):
        expected = (
            'env -u SLURM_OVERLAP srun --jobid=3280666 --partition=lowprio --exact '
            '--nodes=2 --nodelist=fs-mbz-gpu-086,fs-mbz-gpu-266 --ntasks-per-node=1 --kill-on-bad-exit=1 '
            '--cpus-per-task=32 --cpu-bind=cores --gres=gpu:8 --mem=1200G --time=480:00 '
            '--job-name=pith-rl/tirx-one-step-pithtrain '
            'bash pith-rl/tirx-rl-pithtrain/setup/tirx-b200/rl/cluster_one_step_pithtrain.sh '
            + self.result + ' ' + self.step0)
        self.assertEqual(self.defer.pithtrain_command('one-step-pithtrain', '3280666',
            'fs-mbz-gpu-086,fs-mbz-gpu-266', self.result, self.step0), expected)

    def test_async_command(self):
        command = self.defer.pithtrain_command('async-pithtrain', '3280666', 'fs-mbz-gpu-086,fs-mbz-gpu-266',
                                               self.result, self.step0, 3, 2, 'setup/tirx-b200/rl/tasks.jsonl')
        words = shlex.split(command)
        self.assertEqual(words[:3], ['TIRX_ASYNC_STEPS=3', 'TIRX_SAVE_EVERY=2',
                                     'TIRX_PROMPT_DATA=setup/tirx-b200/rl/tasks.jsonl'])
        self.assertIn('--time=960:00', words)
        self.assertIn('--nodelist=fs-mbz-gpu-086,fs-mbz-gpu-266', words)
        self.assertEqual(words[-3:], ['pith-rl/tirx-rl-pithtrain/setup/tirx-b200/rl/cluster_async_pithtrain.sh',
                                      self.result, self.step0])
        plain = shlex.split(self.defer.pithtrain_command('async-pithtrain', '1', 'a,b', 'r', 's', 1))
        self.assertEqual(plain[0], 'TIRX_ASYNC_STEPS=1')
        self.assertIn('--time=480:00', plain)

    def test_argument_errors(self):
        common = ['--nodes', 'a,b', '--pithtrain-load', 's', '--context-result', 'r', '--expected-allocation', '1']
        for extra in (['--mode', 'async-pithtrain'],
                      ['--mode', 'async-pithtrain', '--steps', '0'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--save-every', '3'],
                      ['--mode', 'one-step-pithtrain', '--steps', '2'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--nodes', 'a']):
            run = subprocess.run([sys.executable, str(RL / 'defer_cpu_validation.py'), *common, *extra],
                                 capture_output=True, text=True, cwd=REPO)
            self.assertEqual(run.returncode, 2, (extra, run.stderr))


def write(path, value, when):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    os.utime(path, (when, when))


def trace(run, group, episode, start, versions):
    directory = run / 'train' / f'group-{group}-episode-{episode}'
    write(directory / 'manifest.json', {}, start)
    meta = {'request_received_ts': start + 1, 'response_sent_to_client_ts': start + 11,
            'request_finished_ts': start + 11, 'prompt_tokens': 100, 'cached_tokens': 80,
            'completion_tokens': 50, 'queue_time': 0.5, 'finish_reason': {'type': 'stop'}}
    write(directory / 'inference' / 'generation-0001.json', {'request': {}, 'output': {'meta_info': meta}}, start + 11)
    write(directory / 'episode.json', {'metadata': {'tirx_policy_versions': versions}}, start + 20)


class StepResults(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.run = Path(self.scratch.name)
        for episode in (0, 1):
            trace(self.run, 0, episode, 1000 + episode, ['1'])
        for episode in (20, 21):
            trace(self.run, 1, episode, 2000 + episode, ['1', '2'] if episode == 20 else ['2'])
        alignment = {'status': 'within_budget', 'actions': 100, 'extreme_tokens': 0}
        for rollout_id, episodes in ((0, (0, 1)), (1, (20, 21))):
            directory = self.run / 'steps' / f'rollout-{rollout_id}'
            write(directory / 'fresh-replay-rank-0.json', {'status': 'passed', 'batch_alignment': alignment,
                  'episodes': [{'episode': e} for e in episodes]}, 0)
            for rank in range(2 if rollout_id == 0 else 1):
                write(directory / f'optimizer-completed-rank-{rank}.json',
                      {'status': 'completed', 'grad_norm': 0.5}, 0)

    def tearDown(self):
        self.scratch.cleanup()

    def test_timeline_selects_one_group(self):
        self.assertEqual(rollout_timeline.groups(self.run), [0, 1])
        summary, episodes = rollout_timeline.group_timeline(self.run, 1)
        self.assertEqual([e['episode'] for e in episodes], ['group-1-episode-20', 'group-1-episode-21'])
        self.assertEqual(summary['group_wall'], 21)
        self.assertEqual(summary['sum']['generation'], 20)
        whole, _ = rollout_timeline.group_timeline(self.run)
        self.assertEqual(whole['episodes'], 4)
        with self.assertRaises(ValueError):
            rollout_timeline.group_timeline(self.run, 7)

    def test_timeline_counts_reused_rechecks_apart_from_judge_calls(self):
        # A reused final triple sends no request and writes no evaluation file.
        directory = self.run / 'train' / 'group-1-episode-21'
        score = {'rechecks_reused_from': {'phase': 'acquisition', 'requests': [['i', '1'], ['i', '2'], ['i', '3']]}}
        write(directory / 'episode.json', {'metadata': {'tirx_policy_versions': ['2'],
                                                        'tirx_performance_score': score}}, 2041)
        summary, episodes = rollout_timeline.group_timeline(self.run, 1)
        self.assertEqual([e['reused_rechecks'] for e in episodes], [0, 3])
        self.assertEqual((summary['reused_rechecks'], summary['judge_calls']), (3, 0))

    def test_step_results(self):
        results = async_step_results.summarize(self.run, 3, 2)
        self.assertEqual([r['status'] for r in results], ['passed', 'incomplete'])
        first, second = results
        self.assertEqual((first['groups'], first['policy_versions'], first['max_staleness']), ([0], [1], 0))
        self.assertEqual((second['groups'], second['policy_versions'], second['max_staleness']), ([1], [1, 2], 1))
        self.assertEqual(second['optimizer']['completed_ranks'], 1)
        self.assertEqual(first['timeline']['finished_episodes'], 2)
        for rollout_id in (0, 1):
            directory = self.run / 'steps' / f'rollout-{rollout_id}'
            self.assertEqual(json.loads((directory / 'driver-result.json').read_text())['rollout_id'], rollout_id)
            self.assertEqual(json.loads((directory / 'rollout-timeline.json').read_text())['group']['group'], rollout_id)
        self.assertFalse((self.run / 'steps' / 'rollout-2').exists())
        write(self.run / 'steps' / 'rollout-1' / 'optimizer-completed-rank-1.json', {'status': 'failed'}, 0)
        self.assertEqual([r['status'] for r in async_step_results.summarize(self.run, 3, 2)], ['passed', 'failed'])


if __name__ == '__main__':
    unittest.main()
