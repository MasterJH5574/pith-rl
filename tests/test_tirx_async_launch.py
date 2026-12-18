"""
Torch-free tests of the asynchronous multi-step TIRx launch (run_async_pithtrain.sh):

  1. The arguments run_async_pithtrain.sh passes satisfy async_steps.require_async_scope, which
     refuses every departure from the authorized layout.
  2. The guards' per-step directories and the in-place-sync policy-crossing rule.
  3. defer_cpu_validation.py builds the async srun next to an unchanged one-step srun, and refuses
     incomplete or misplaced async options.
  4. rollout_timeline.py selects one group, and async_step_results.py writes each step's verdict
     and timeline from what the guards and episodes write, with one or two groups per step.
  5. The cluster wrapper refuses a launch without a step count or with more than two groups.
  6. A durable checkpoint root commits every save, and a resume continues from its commit.
  7. The colocated one-node smoke run (run_smoke_pithtrain.sh) passes async_steps.require_smoke_scope,
     commits every update to its durable root and resumes from the commit, and its cluster wrapper
     refuses a missing or non-shared root and step-count departures.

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

from examples.tirx_agent.async_steps import (  # noqa: E402
    allows_policy_crossing, require_async_scope, require_smoke_scope, staleness_bound, step_output)
from examples.tirx_agent.generate import policy_versions  # noqa: E402
import async_step_results  # noqa: E402
import rollout_timeline  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, RL / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launched_arguments(steps=3, save_every=None, groups=None, **extra):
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
        if groups is not None:
            env['TIRX_GROUPS_IN_FLIGHT'] = str(groups)
        env.update(extra)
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
            self.assertFalse(getattr(args, 'commit_checkpoints', False))
            self.assertTrue(args.save_without_drain)
            self.assertEqual(args.prompt_data, 'setup/tirx-b200/rl/gemm.jsonl')
            self.assertTrue(allows_policy_crossing(args))
            with self.assertRaisesRegex(ValueError, 'num-rollout'):
                require_async_scope(args, steps + 1)

    def test_two_groups_in_flight_train_together(self):
        run, argv = launched_arguments(3, groups=2)
        self.assertEqual(run.returncode, 0, run.stderr)
        args = namespace(argv)
        require_async_scope(args, 3, 2)
        self.assertEqual((args.sglang_server_concurrency, args.rollout_batch_size, args.global_batch_size),
                         (40, 2, 40))
        with self.assertRaisesRegex(ValueError, 'rollout-batch-size'):
            require_async_scope(args, 3, 1)
        # Two in flight but one per step is not the authorized layout, nor is a third group.
        args.rollout_batch_size, args.global_batch_size = 1, 20
        with self.assertRaisesRegex(ValueError, 'rollout-batch-size'):
            require_async_scope(args, 3, 2)
        _, argv = launched_arguments(3)
        with self.assertRaisesRegex(ValueError, 'groups in flight'):
            require_async_scope(namespace(argv), 3, 3)
        for groups in (0, 3, 'x'):
            run, argv = launched_arguments(3, groups=groups)
            self.assertEqual(run.returncode, 2, groups)
            self.assertIsNone(argv)

    def test_durable_checkpoint_root_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            run, argv = launched_arguments(3, TIRX_CHECKPOINT_ROOT=root)
            self.assertEqual(run.returncode, 0, run.stderr)
            args = namespace(argv)
            require_async_scope(args, 3)
            self.assertEqual((args.save, args.load, args.commit_checkpoints), (root, '/step0', True))
            self.assertEqual(args.save_interval, 1)  # a durable root saves every update by default
            _, argv = launched_arguments(3, 2, TIRX_CHECKPOINT_ROOT=root)
            self.assertEqual(namespace(argv).save_interval, 2)
            # Nothing committed yet: a resume starts from the step-0 root.
            run, argv = launched_arguments(3, 1, TIRX_CHECKPOINT_ROOT=root, TIRX_RESUME='1')
            self.assertEqual(namespace(argv).load, '/step0')
            self.assertIn('No checkpoint committed', run.stdout)
            Path(root, 'checkpoint-commit.json').write_text('{}')
            run, argv = launched_arguments(3, 1, TIRX_CHECKPOINT_ROOT=root, TIRX_RESUME='1')
            args = namespace(argv)
            self.assertEqual((args.save, args.load), (root, root))
            require_async_scope(args, 3)
        run, argv = launched_arguments(3, TIRX_RESUME='1')
        self.assertEqual(run.returncode, 2)
        self.assertIsNone(argv)

    def test_cluster_wrapper_checks_the_checkpoint_root(self):
        for extra, message in (({'TIRX_CHECKPOINT_ROOT': '/tmp/ckpt'}, 'shared storage'),
                               ({'TIRX_CHECKPOINT_ROOT': 'relative'}, 'shared storage'),
                               ({'TIRX_CHECKPOINT_ROOT': '/mnt/weka/../tmp/c'}, 'shared storage'),
                               ({'TIRX_RESUME': '1'}, 'TIRX_RESUME')):
            env = dict(os.environ, TIRX_ASYNC_STEPS='3', **extra)
            run = subprocess.run(['bash', str(RL / 'cluster_async_pithtrain.sh'), 'r.json', 'step0'],
                                 env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, extra)
            self.assertIn(message, run.stderr)

    def test_staleness_bound_is_the_pool(self):
        self.assertEqual([staleness_bound(g) for g in (1, 2)], [1, 2])

    def test_scope_refuses_departures(self):
        _, argv = launched_arguments()
        departures = dict(flush_cache_interval=1, sglang_server_concurrency=40, use_rollout_logprobs=True,
                          use_tis=False, colocate=True, offload_train=True, train_env_vars={},
                          save_interval=4, update_weight_transport='disk', eval_interval=1,
                          save_without_drain=False,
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

    def test_cluster_wrapper_refuses_three_groups(self):
        env = dict(os.environ, TIRX_ASYNC_STEPS='3', TIRX_GROUPS_IN_FLIGHT='3')
        run = subprocess.run(['bash', str(RL / 'cluster_async_pithtrain.sh'), 'r.json', 'step0'],
                             env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn('TIRX_GROUPS_IN_FLIGHT', run.stderr)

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

    def test_two_group_command(self):
        words = shlex.split(self.defer.pithtrain_command('async-pithtrain', '3280666', 'fs-mbz-gpu-086,fs-mbz-gpu-266',
                                                         self.result, self.step0, 3, None, None, 2))
        self.assertEqual(words[:2], ['TIRX_ASYNC_STEPS=3', 'TIRX_GROUPS_IN_FLIGHT=2'])
        self.assertIn('--time=1440:00', words)
        words = shlex.split(self.defer.pithtrain_command('async-pithtrain', '1', 'a,b', 'r', 's', 1, None, None,
                                                         2, '24,16'))
        self.assertEqual(words[:3], ['TIRX_ASYNC_STEPS=1', 'TIRX_GROUPS_IN_FLIGHT=2', 'TIRX_SANDBOX_SLOTS=24,16'])
        self.assertIn('--time=720:00', words)

    def test_resume_command(self):
        words = shlex.split(self.defer.pithtrain_command('async-pithtrain', '1', 'a,b', 'r', 's', 30, 1, None, 1,
                                                         None, '/w/async-checkpoints/run1', True))
        self.assertEqual(words[:4], ['TIRX_ASYNC_STEPS=30', 'TIRX_SAVE_EVERY=1',
                                     'TIRX_CHECKPOINT_ROOT=/w/async-checkpoints/run1', 'TIRX_RESUME=1'])
        words = shlex.split(self.defer.pithtrain_command('async-pithtrain', '1', 'a,b', 'r', 's', 30,
                                                         checkpoint_root='/mnt/weka/c'))
        self.assertEqual(words[:3], ['TIRX_ASYNC_STEPS=30', 'TIRX_SAVE_EVERY=1', 'TIRX_CHECKPOINT_ROOT=/mnt/weka/c'])
        plain = self.defer.pithtrain_command('async-pithtrain', '1', 'a,b', 'r', 's', 3)
        self.assertNotIn('TIRX_SAVE_EVERY', plain)
        self.assertNotIn('TIRX_CHECKPOINT_ROOT', plain)
        self.assertNotIn('TIRX_RESUME', plain)
        self.assertNotIn('TIRX_RL_CONFIG', plain)
        arm = shlex.split(self.defer.pithtrain_command('async-pithtrain', '1', 'a,b', 'r', 's', 3,
                                                       rl_config='/w/arms/two-phase.json'))
        self.assertIn('TIRX_RL_CONFIG=/w/arms/two-phase.json', arm[:arm.index('env')])
        other = shlex.split(self.defer.pithtrain_command('async-pithtrain', '1', 'a,b', 'r', 's', 3,
                                                         checkout='pith-rl/arm-edit'))
        self.assertIn('pith-rl/arm-edit/setup/tirx-b200/rl/cluster_async_pithtrain.sh', other)
        self.assertNotIn('TIRX_SOURCE_EXECUTOR', plain)
        candidate = shlex.split(self.defer.pithtrain_command('async-pithtrain', '1', 'a,b', 'r', 's', 3,
                                                             executor='/w/candidate/executor.json'))
        self.assertIn('TIRX_SOURCE_EXECUTOR=/w/candidate/executor.json', candidate[:candidate.index('env')])

    def test_argument_errors(self):
        common = ['--array', '7', '--nodes', 'a,b', '--pithtrain-load', 's', '--context-result', 'r',
                  '--expected-allocation', '1']
        for extra in (['--mode', 'async-pithtrain'],
                      ['--mode', 'async-pithtrain', '--steps', '0'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--save-every', '3'],
                      ['--mode', 'one-step-pithtrain', '--steps', '2'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--nodes', 'a'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--groups-in-flight', '3'],
                      ['--mode', 'one-step-pithtrain', '--groups-in-flight', '2'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--sandbox-slots', '0,24'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--sandbox-slots', '24'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--resume'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--checkpoint-root', 'relative'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--checkpoint-root', '/tmp/c'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--checkpoint-root', '/w/c'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--checkpoint-root', '/mnt/weka/../tmp/c'],
                      ['--mode', 'one-step-pithtrain', '--checkpoint-root', '/w/c'],
                      ['--mode', 'one-step-pithtrain', '--resume'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--rl-config', 'relative.json'],
                      ['--mode', 'one-step-pithtrain', '--rl-config', '/w/arm.json'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--checkout', '/abs/checkout'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--checkout', 'pith-rl/../x'],
                      ['--mode', 'async-pithtrain', '--steps', '2', '--executor', 'relative.json'],
                      ['--mode', 'one-step-pithtrain', '--executor', '/w/executor.json']):
            run = subprocess.run([sys.executable, str(RL / 'defer_cpu_validation.py'), *common, *extra],
                                 capture_output=True, text=True, cwd=REPO)
            self.assertEqual(run.returncode, 2, (extra, run.stderr))
        run = subprocess.run([sys.executable, str(RL / 'defer_cpu_validation.py'), *common[2:],
                              '--mode', 'async-pithtrain', '--steps', '2'], capture_output=True, text=True, cwd=REPO)
        self.assertEqual(run.returncode, 2)
        self.assertIn('--array', run.stderr)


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

    def test_resumed_attempt_reports_its_own_steps(self):
        # A resume from committed step 1 ran rollouts 1 .. 2 only; rollout 0 is another attempt's.
        import shutil
        shutil.rmtree(self.run / 'steps' / 'rollout-0')
        results = async_step_results.summarize(self.run, 3, 1, start=1)
        self.assertEqual([(r['rollout_id'], r['status']) for r in results], [(1, 'passed')])
        self.assertEqual(async_step_results.summarize(self.run, 3, 1), [])

    def test_step_result_records_excluded_episodes(self):
        directory = self.run / 'steps' / 'rollout-0'
        replay = json.loads((directory / 'fresh-replay-rank-0.json').read_text())
        replay.update(episodes=[{'episode': 0}], excluded_episodes=[1])
        write(directory / 'fresh-replay-rank-0.json', replay, 0)
        excluded = {'reason': 'Acquisition needs evaluator adjudication: ungraded', 'failure_kind': 'ungraded',
                    'failure_kinds': ['cpu_check_timeout']}
        write(self.run / 'train' / 'group-0-episode-1' / 'excluded.json', excluded, 0)
        result = async_step_results.step_result(self.run, 0, 2)
        self.assertEqual((result['status'], result['episodes'], result['groups']), ('passed', 2, [0]))
        self.assertEqual(result['excluded_episodes'], [{'episode': 1, 'group': 0, **excluded}])
        self.assertEqual((result['excluded_count'], result['withheld_groups'], result['withheld']), (1, [], False))


class TwoGroupStepResults(unittest.TestCase):
    """Two groups per step: step 0 trains groups 0 and 1, step 1 groups 2 and 3."""

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.run = Path(self.scratch.name)
        layout = {0: ((0, (0, 1), ['1']), (1, (20, 21), ['1'])),
                  1: ((2, (40, 41), ['1', '2']), (3, (60, 61), ['2']))}
        alignment = {'status': 'within_budget', 'actions': 100, 'extreme_tokens': 0}
        for rollout_id, groups in layout.items():
            episodes = []
            for group, ids, versions in groups:
                for episode in ids:
                    trace(self.run, group, episode, 1000 * (group + 1) + episode, versions)
                    write(self.run / 'train' / f'group-{group}-episode-{episode}' / 'commands' / 'placement.json',
                          {'node': f'node-{episode % 2}'}, 0)
                episodes += ids
            directory = self.run / 'steps' / f'rollout-{rollout_id}'
            write(directory / 'fresh-replay-rank-0.json', {'status': 'passed', 'batch_alignment': alignment,
                  'episodes': [{'episode': e} for e in episodes]}, 0)
            write(directory / 'optimizer-completed-rank-0.json', {'status': 'completed', 'grad_norm': 0.5}, 0)

    def tearDown(self):
        self.scratch.cleanup()

    def test_both_groups_reported_per_step(self):
        first, second = async_step_results.summarize(self.run, 2, 1, 2)
        self.assertEqual([first['status'], second['status']], ['passed', 'passed'])
        self.assertEqual((first['groups'], first['max_staleness']), ([0, 1], 0))
        self.assertEqual((second['groups'], second['policy_versions'], second['max_staleness']), ([2, 3], [1, 2], 1))
        self.assertEqual(second['staleness_bound'], 2)
        self.assertEqual([t['group'] for t in second['timelines']], [2, 3])
        self.assertEqual(second['timelines'][0]['sandbox_nodes'], {'node-0': 1, 'node-1': 1})
        self.assertNotIn('timeline', second)
        timeline = json.loads((self.run / 'steps' / 'rollout-1' / 'rollout-timeline.json').read_text())
        self.assertEqual([g['group']['group'] for g in timeline['groups']], [2, 3])

    def test_one_group_per_step_layout_flags_two(self):
        first = async_step_results.summarize(self.run, 2, 1, 1)[0]
        self.assertEqual(first['status'], 'failed')
        self.assertIn('expected 1 per step', first['problems'][0])

    def test_staleness_beyond_the_bound_fails_the_step(self):
        # A group that started under policy 1 and trained at rollout 3 (trainer version 4) is 3 behind.
        directory = self.run / 'steps' / 'rollout-3'
        for name in ('fresh-replay-rank-0.json', 'optimizer-completed-rank-0.json'):
            write(directory / name, json.loads((self.run / 'steps' / 'rollout-0' / name).read_text()), 0)
        result = async_step_results.step_result(self.run, 3, 1, 2)
        self.assertEqual((result['max_staleness'], result['status']), (3, 'failed'))
        self.assertIn('above the bound 2', result['problems'][0])

    def exclude(self, rollout_id, masked, excluded):
        """The guard lists `masked` episodes; those in `excluded` carry an excluded.json."""
        directory = self.run / 'steps' / f'rollout-{rollout_id}'
        replay = json.loads((directory / 'fresh-replay-rank-0.json').read_text())
        replay['episodes'] = [e for e in replay['episodes'] if e['episode'] not in masked]
        replay['excluded_episodes'] = sorted(masked)
        write(directory / 'fresh-replay-rank-0.json', replay, 0)
        for group, episode in excluded:
            write(self.run / 'train' / f'group-{group}-episode-{episode}' / 'excluded.json',
                  {'reason': 'ungraded', 'failure_kind': 'ungraded', 'failure_kinds': ['checker_unsupported']}, 0)
        return directory

    def test_excluded_episode_in_each_group_in_flight(self):
        self.exclude(0, {1, 21}, [(0, 1), (1, 21)])
        result = async_step_results.summarize(self.run, 2, 1, 2)[0]
        self.assertEqual((result['status'], result['groups'], result['episodes']), ('passed', [0, 1], 4))
        self.assertEqual([(e['episode'], e['group']) for e in result['excluded_episodes']], [(1, 0), (21, 1)])
        self.assertEqual((result['excluded_count'], result['withheld_groups']), (2, []))

    def test_withheld_group_and_withheld_step(self):
        # Rollout 0: group 0 withheld (episode 1 excluded, its sibling 0 masked with it); group 1 trains.
        self.exclude(0, {0, 1}, [(0, 1)])
        result = async_step_results.step_result(self.run, 0, 1, 2)
        self.assertEqual((result['status'], result['groups'], result['withheld_groups']), ('passed', [0, 1], [0]))
        self.assertEqual(result['excluded_count'], 1)
        # Rollout 1: both groups withheld; the step passes with its update skipped on every rank.
        directory = self.exclude(1, {40, 41, 60, 61}, [(2, 40), (3, 61)])
        replay = json.loads((directory / 'fresh-replay-rank-0.json').read_text())
        write(directory / 'fresh-replay-rank-0.json', {**replay, 'withheld': True}, 0)
        result = async_step_results.step_result(self.run, 1, 1, 2)
        self.assertEqual((result['status'], result['problems']), ('failed', ["optimizer ['completed'] on a step expected skipped"]))
        write(directory / 'optimizer-completed-rank-0.json', {'status': 'skipped', 'grad_norm': 0.}, 0)
        result = async_step_results.step_result(self.run, 1, 1, 2)
        self.assertEqual((result['status'], result['withheld'], result['withheld_groups']), ('passed', True, [2, 3]))
        self.assertEqual(result['optimizer']['skipped_ranks'], 1)


def smoke_arguments(steps=3, **extra):
    """The driver's argv from run_smoke_pithtrain.sh, as slime parses it (--colocate offloads both
    sides), captured by a stand-in python."""
    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / 'python').write_text('#!/bin/sh\nprintf "%s\\0" "$@" > "$CAPTURE"\n')
        (scratch / 'python').chmod(0o755)
        env = dict(os.environ, PATH=f'{scratch}:{os.environ["PATH"]}', CAPTURE=str(scratch / 'argv'),
                   TIRX_RL_OUTPUT='/tmp/out', TIRX_HF_CHECKPOINT='/ckpt', TIRX_PITHTRAIN_LOAD='/step0',
                   TIRX_SMOKE_STEPS=str(steps), TIRX_PROMPT_DATA='smoke.jsonl')
        for key in ('TIRX_WANDB_NAME', 'TIRX_WANDB_OFFLINE', 'TIRX_WANDB_HOST'):
            env.pop(key, None)
        env.setdefault('TIRX_CHECKPOINT_ROOT', '/mnt/weka/ckpt')
        env.update(extra)
        run = subprocess.run(['bash', str(RL / 'run_smoke_pithtrain.sh')], env=env, capture_output=True, text=True)
        if run.returncode:
            return run, None
        args = namespace((scratch / 'argv').read_text().split('\0')[:-1])
        if args.colocate:
            args.offload_train = args.offload_rollout = True
        return run, args


class SmokeScope(unittest.TestCase):
    def test_launcher_arguments_are_the_smoke_scope(self):
        for steps in (1, 2, 3):
            run, args = smoke_arguments(steps)
            self.assertEqual(run.returncode, 0, run.stderr)
            require_smoke_scope(args, steps)
            self.assertEqual((args.save, args.save_interval, args.commit_checkpoints), ('/mnt/weka/ckpt', 1, True))
            self.assertFalse(hasattr(args, 'use_wandb'))
            self.assertEqual((args.load, args.prompt_data, args.rollout_max_context_len), ('/step0', 'smoke.jsonl', 131072))
            self.assertFalse(allows_policy_crossing(args))
            self.assertEqual(step_output('/o', args.num_rollout, 0), Path('/o') if steps == 1 else Path('/o/steps/rollout-0'))
            with self.assertRaisesRegex(ValueError, 'num-rollout'):
                require_smoke_scope(args, steps % 3 + 1)
            with self.assertRaisesRegex(ValueError, 'colocated smoke'):
                require_smoke_scope(args, 4)

    def test_wandb_run_naming_and_escape_hatch(self):
        name = 'smoke-20261218-a1'
        for offline, mode in (('0', 'online'), ('1', 'offline')):
            run, args = smoke_arguments(2, TIRX_WANDB_NAME=name, TIRX_WANDB_OFFLINE=offline)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual((args.use_wandb, args.wandb_mode, args.wandb_team, args.wandb_project, args.wandb_group,
                              args.wandb_host, args.wandb_dir, args.disable_wandb_random_suffix),
                             (True, mode, 'PithRL', 'tirx-b200-rl', name, 'https://api.forge.coreweave.com',
                              '/tmp/out/wandb', True))
            self.assertFalse(hasattr(args, 'wandb_key'))
        for extra in ({'TIRX_WANDB_OFFLINE': '1'}, {'TIRX_WANDB_NAME': name, 'TIRX_WANDB_OFFLINE': 'x'},
                      {'TIRX_WANDB_NAME': 'a b'}):
            run, args = smoke_arguments(2, **extra)
            self.assertEqual(run.returncode, 2, extra)
        _, argv = launched_arguments(3, TIRX_WANDB_NAME='trial-20261218-v12r-lc128')
        args = namespace(argv)
        require_async_scope(args, 3)
        self.assertEqual((args.wandb_group, args.wandb_mode), ('trial-20261218-v12r-lc128', 'online'))
        _, argv = launched_arguments(3)
        self.assertFalse(hasattr(namespace(argv), 'use_wandb'))

    def test_scope_refuses_departures(self):
        _, base = smoke_arguments(2)
        departures = dict(colocate=False, offload_train=False, offload_rollout=False, flush_cache_interval=0,
                          use_tis=False, use_rollout_logprobs=True, rollout_batch_size=2, global_batch_size=40,
                          sglang_server_concurrency=40, rollout_num_gpus=16, eval_interval=1,
                          save=None, commit_checkpoints=False, save_interval=2,
                          rollout_function_path='slime.rollout.fully_async_rollout.generate_rollout_fully_async',
                          data_source_path='examples.tirx_agent.one_step.OneGroupDataSource')
        for name, value in departures.items():
            args = SimpleNamespace(**vars(base))
            setattr(args, name, value)
            with self.assertRaises(ValueError, msg=name):
                require_smoke_scope(args, 2)

    def test_resume_from_the_commit(self):
        with tempfile.TemporaryDirectory() as root:
            run, args = smoke_arguments(3, TIRX_CHECKPOINT_ROOT=root, TIRX_RESUME='1')
            self.assertEqual((args.save, args.load), (root, '/step0'))
            self.assertIn('No checkpoint committed', run.stdout)
            Path(root, 'checkpoint-commit.json').write_text('{}')
            run, args = smoke_arguments(3, TIRX_CHECKPOINT_ROOT=root, TIRX_RESUME='1')
            self.assertEqual((args.save, args.load), (root, root))
            require_smoke_scope(args, 3)
            _, args = smoke_arguments(3, TIRX_CHECKPOINT_ROOT=root)
            self.assertEqual(args.load, '/step0')  # a new run; slime refuses a root holding a commit
        run, args = smoke_arguments(3, TIRX_CHECKPOINT_ROOT='')
        self.assertEqual(run.returncode, 1)
        self.assertIsNone(args)

    def test_launcher_refuses_bad_step_counts(self):
        for steps in (0, 4, 'x'):
            run, args = smoke_arguments(steps)
            self.assertEqual(run.returncode, 2, steps)
            self.assertIsNone(args)

    def test_cluster_wrapper_refuses_departures(self):
        ok = {'TIRX_SMOKE_STEPS': '2', 'TIRX_CHECKPOINT_ROOT': '/mnt/weka/x'}
        for extra, message in (({}, 'TIRX_SMOKE_STEPS'), ({**ok, 'TIRX_SMOKE_STEPS': '4'}, 'TIRX_SMOKE_STEPS'),
                               ({'TIRX_SMOKE_STEPS': '2'}, 'shared storage'),
                               ({**ok, 'TIRX_CHECKPOINT_ROOT': '/tmp/c'}, 'shared storage'),
                               ({**ok, 'TIRX_CHECKPOINT_ROOT': 'rel'}, 'shared storage'),
                               ({**ok, 'TIRX_CHECKPOINT_ROOT': '/mnt/weka/../tmp/c'}, 'shared storage'),
                               ({**ok, 'TIRX_RESUME': '2'}, 'TIRX_RESUME'),
                               ({**ok, 'TIRX_ASYNC_STEPS': '2'}, 'async'),
                               ({**ok, 'SLURM_STEP_NUM_NODES': '2'}, 'one node')):
            env = {k: v for k, v in os.environ.items()
                   if k not in ('TIRX_SMOKE_STEPS', 'TIRX_CHECKPOINT_ROOT', 'TIRX_RESUME', 'TIRX_ASYNC_STEPS',
                                'SLURM_STEP_NUM_NODES')}
            env.update(extra)
            run = subprocess.run(['bash', str(RL / 'cluster_smoke_pithtrain.sh'), 'r.json', 'step0'],
                                 env=env, capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, extra)
            self.assertIn(message, run.stderr)

    def test_smoke_rows_are_one_group_each(self):
        rows = [json.loads(line) for line in (RL / 'data/smoke-c131072/smoke.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(sum('start_kernel' in row['metadata'] for row in rows), 1)

    def test_scripts_parse(self):
        for name in ('run_smoke_pithtrain.sh', 'cluster_smoke_pithtrain.sh', 'cluster_pithtrain_contexts.sh'):
            self.assertEqual(subprocess.run(['bash', '-n', str(RL / name)]).returncode, 0, name)


if __name__ == '__main__':
    unittest.main()
