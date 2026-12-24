"""
Torch-free tests of the training trial's scripts: the command of launch_trial.py, the alerts of watch_trial.py on
heartbeats of run_heartbeat.py, and what trial_step.sh leaves behind. The bound of check_saved_checkpoint.py needs torch.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
RL = REPO / 'setup/tirx-b200/rl'
sys.path[:0] = [str(REPO), str(RL)]

import actor_watch  # noqa: E402
import launch_trial  # noqa: E402
import run_heartbeat  # noqa: E402
import watch_trial  # noqa: E402

HOUR = 3600


def beat(at, util=50, in_flight=0, finished=0, running=(), age=0, size=0, complete=False, progress=True):
    return {'time': at, 'gpus': [[util, 1000]] * 8, 'worker': None,
            'console': {'age': age, 'running': list(running), 'last': 'x'},
            'checkpoint': {'files': 1, 'bytes': size, 'complete': complete},
            'progress': {'rollout_id': 0, 'in_flight': in_flight, 'finished': finished, 'updated_at': at} if progress else None}


class Command(unittest.TestCase):
    def arguments(self, **changed):
        values = {'job': '5483315', 'nodes': 'a,b', 'arm_dir': '/v/arm', 'config': '/v/c.json', 'replay': '/v/r.json',
                  'step0': '/v/s', 'venv': '/v/venv', 'pithtrain_src': '/v/pith', 'name': 'trial-1', 'steps': 3,
                  'prompt_data': 'rows.jsonl', 'dry_run': False, 'alignment_policy': None, 'alignment_limits': None,
                  'alignment_wait': None, 'alignment_no_answer': None, 'check_engine_weights': True, **changed}
        return SimpleNamespace(**values)

    def test_the_weight_check_is_on_unless_turned_off(self):
        given = [word for name in ('arm-dir', 'config', 'replay', 'step0', 'venv', 'pithtrain-src') for word in (f'--{name}', '/v')]
        for option, value in ([], 1), (['--no-check-engine-weights'], 0):
            printed = io.StringIO()
            with mock.patch.object(sys, 'argv', ['launch_trial.py', '--job', '1', '--nodes', 'a,b', '--prompt-data', 'rows', *given, *option]), \
                    mock.patch.object(launch_trial, 'problems', return_value=[]), contextlib.redirect_stdout(printed):
                launch_trial.main()
            self.assertIn(f'TIRX_CHECK_ENGINE_WEIGHTS={value} ', printed.getvalue())

    def test_the_trial_and_its_dry_run(self):
        words = shlex.split(launch_trial.command(self.arguments()))
        environment = words[:words.index('env')]
        self.assertLess({'TIRX_ASYNC_STEPS=3', 'TIRX_PITHTRAIN_VENV=/v/venv', 'TIRX_PITHTRAIN_SRC=/v/pith',
                         'TRIAL_ARM_DIR=/v/arm', 'TRIAL_CONFIG=/v/c.json', 'TIRX_STEP_NODES=a,b'}, set(environment))
        self.assertFalse([word for word in words if 'CHECKPOINT_ROOT' in word or 'overlap' in word])
        self.assertEqual([w for w in words if w.startswith(('--mem', '--gres'))],
                         ['--gres=gpu:8', '--mem=1500G', '--gres=gpu:8', '--mem=300G'])
        self.assertEqual(words.count(f'{RL}/trial_step.sh'), 2)
        dry = shlex.split(launch_trial.command(self.arguments(dry_run=True)))
        self.assertIn('TIRX_DRY_RUN=1', dry)
        self.assertEqual([w for w in dry if w.startswith(('--mem', '--gres'))], ['--gres=none', '--mem=40G'] * 2)
        self.assertFalse([word for word in words if 'ALIGNMENT' in word])
        self.assertIn('TIRX_CHECK_ENGINE_WEIGHTS=1', words)
        self.assertIn('TIRX_CHECK_ENGINE_WEIGHTS=0', shlex.split(launch_trial.command(self.arguments(check_engine_weights=False))))
        changed = shlex.split(launch_trial.command(self.arguments(alignment_limits='{"group_k3_kl_max": 0.004}', alignment_wait='90')))
        self.assertLess({'TIRX_ALIGNMENT_LIMITS={"group_k3_kl_max": 0.004}', 'TIRX_ALIGNMENT_WAIT_MINUTES=90'}, set(changed))


class Watching(unittest.TestCase):
    def run_watch(self, beats, wandb=None):
        """The lines of one Watch over [(trainer, engine)] heartbeats read a minute after they were written."""
        watch, lines = watch_trial.Watch(), []
        for trainer, engine in beats:
            lines += watch.update({0: trainer, 1: engine}, wandb, max(trainer['time'], engine['time']) + 30)
        return lines

    def minutes(self, count, trainer, engine=None, start=0):
        return [(beat((start + i) * 60, **trainer), beat((start + i) * 60, **(engine or {}))) for i in range(count)]

    def alerts(self, *args, **kwargs):
        return [line.split(':')[0] for line in self.run_watch(*args, **kwargs) if line.startswith('ALERT')]

    def test_a_healthy_run_alerts_nothing(self):
        beats = self.minutes(60, {'progress': False, 'util': 0})
        for i in range(120):  # the trainer waits, an episode finishes every ten minutes
            beats += self.minutes(1, {'util': 0, 'in_flight': 20 - i // 10, 'finished': i // 10, 'age': i * 60 % 1200}, start=60 + i)
        beats += self.minutes(8, {'util': 90, 'running': ['actor_train', 'train']}, start=180)
        beats += [(beat(m * 60, util=0, running=['save_model'], size=(m - 187) << 35), beat(m * 60, util=0)) for m in range(188, 194)]
        lines = self.run_watch(beats)
        self.assertFalse([line for line in lines if 'ALERT' in line], lines)
        self.assertIn('the first training phase started', lines)
        self.assertIn('the checkpoint save started', lines)

    def test_alerts(self):
        flying = {'in_flight': 20, 'util': 0}
        self.assertEqual(self.alerts(self.minutes(30, flying, {'util': 0})), ['ALERT engine'])
        self.assertEqual(self.alerts(self.minutes(100, {'progress': False})), ['ALERT start'])
        self.assertEqual(self.alerts(self.minutes(110, flying)), ['ALERT rollout'])
        self.assertEqual(self.alerts(self.minutes(20, {'util': 0, 'running': ['train']})), ['ALERT trainer'])
        self.assertEqual(self.alerts(self.minutes(10, {'util': 0, 'running': ['save_model'], 'size': 5})), ['ALERT save'])
        silent = self.minutes(40, {'progress': False, 'age': 0}) + self.minutes(1, {'progress': False, 'age': 2400}, start=40)
        self.assertEqual(self.alerts(silent), ['ALERT log'])
        self.assertEqual(self.alerts(self.minutes(40, {'in_flight': 20}), wandb={}), ['ALERT wandb'])
        watch = watch_trial.Watch()
        watch.update({0: beat(0), 1: beat(0)}, None, 0)
        self.assertEqual([line.split(':')[0] for line in watch.update({0: beat(0), 1: beat(900)}, None, 900)],
                         ['ALERT heartbeat of node 0'])

    def test_a_held_batch_alerts_once_a_check_and_reports_its_end(self):
        watch, now = watch_trial.Watch(), 1000.
        alert = {'id': 'x-check-1', 'state': 'waiting', 'failures': ['group_k3_kl 0.0040 above 0.003'], 'deadline': 3600.,
                 'decision_file': '/d/decision.json', 'no_answer': {'action': 'stop'}}
        lines = watch.update({}, None, now, [alert])
        self.assertEqual(lines, ['ALERT held x-check-1: group_k3_kl 0.0040 above 0.003. Decide in /d/decision.json by '
                                 '01:00Z, else stop (decide_alignment.py)'])
        self.assertEqual(watch.update({}, None, now, [alert]), [])
        self.assertIn('ALERT held x-check-2', watch.update({}, None, now, [{**alert, 'id': 'x-check-2'}])[0])
        ended = {**alert, 'id': 'x-check-2', 'state': 'continued', 'decision': {'action': 'skip'}}
        self.assertEqual(watch.update({}, None, now, [ended]),
                         ['held x-check-2: continued after skip', 'cleared: held x-check-2'])

    def test_the_end(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            self.assertIsNone(watch_trial.ending(results))
            (results / 'console.log').write_text('')
            self.assertIsNone(watch_trial.ending(results))
            (results / 'exit-node0').write_text('0\n')
            self.assertFalse(watch_trial.ending(results)[0])
            for name in ('driver-result', 'checkpoint-verification'):
                (results / f'{name}.json').write_text('{"status": "passed"}')
            self.assertTrue(watch_trial.ending(results)[0])

    def test_heartbeat_reads_the_runs_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory, 'output')
            (output / 'checkpoint/torch-dcp/00000003').mkdir(parents=True)
            (output / 'checkpoint/torch-dcp/00000003/a.distcp').write_bytes(b'12345')
            (output / 'checkpoint/rollout-progress.json').write_text('{"in_flight": 3}')
            (output / 'console.log').write_text('Timer train_wait start\nTimer train_wait end (elapsed: 1s)\nTimer train start\n')
            state = run_heartbeat.state(Path(directory), 100.)
            self.assertEqual((state['progress'], state['checkpoint'], state['console']['running']),
                             ({'in_flight': 3}, {'files': 1, 'bytes': 5, 'complete': False}, ['train']))


def actor(name, state='ALIVE', kind=None, reason=None, message=''):
    """An entry of Ray's actor table; the protobuf's few members that actor_watch reads."""
    names = {1: 'WORKER_DIED', 3: 'NODE_DIED', 4: 'RAY_KILL', 5: 'OUT_OF_SCOPE'}

    class Died:
        DESCRIPTOR = SimpleNamespace(fields_by_name={'reason': SimpleNamespace(enum_type=SimpleNamespace(
            values_by_number={number: SimpleNamespace(name=text) for number, text in names.items()}))})
    died = Died()
    died.reason, died.error_message = reason, message
    return {'ActorClassName': name, 'State': state, 'Pid': 7, 'Address': {'IPAddress': '10.0.0.1'},
            'DeathCause': SimpleNamespace(WhichOneof=lambda _: kind, actor_died_error_context=died)}


class ActorWatch(unittest.TestCase):
    ended = 'actor_died_error_context'
    healthy = {'a': actor('TrainRayActor'), 'b': actor('InfoActor', 'DEAD', ended, 4), 'c': actor('Lock', 'DEAD', ended, 5),
               'd': actor('X', 'DEAD', ended, 1, 'Worker exit type: INTENDED_USER_EXIT Worker exit detail')}

    def test_only_unasked_ends_count(self):
        self.assertEqual(actor_watch.deaths(self.healthy), [])
        found = actor_watch.deaths({**self.healthy, 'e': actor('SGLangEngine', 'DEAD', self.ended, 1, 'Worker exit type: SYSTEM_ERROR x'),
                                    'f': actor('TrainRayActor', 'DEAD', self.ended, 3),
                                    'g': actor('Bad', 'DEAD', 'creation_task_failure_context')})
        self.assertEqual([text.split(' ')[0] for text in found], ['SGLangEngine', 'TrainRayActor', 'Bad'])
        self.assertIn('SYSTEM_ERROR', found[0])

    def test_a_death_ends_the_driver_with_its_cause(self):
        calls, tables = [], iter([self.healthy, ConnectionError('Ray is busy'),
                                  {'e': actor('SGLangEngine', 'DEAD', self.ended, 1, 'gone')}])

        def table():
            value = next(tables)
            if isinstance(value, Exception):
                raise value
            return value
        with tempfile.TemporaryDirectory() as directory, mock.patch.multiple(actor_watch, EVERY=0.01, GRACE=0.01):
            actor_watch.watch(Path(directory), threading.Event(), table, end=lambda code: calls.append(code),
                              interrupt=lambda: calls.append('interrupt'))
            self.assertEqual(calls, ['interrupt', 1])
            result = json.loads((Path(directory) / 'driver-result.json').read_text())
        self.assertEqual(result['status'], 'failed')
        self.assertIn('SGLangEngine', result['actors'][0])


class Cleaning(unittest.TestCase):
    def test_a_killed_steps_sandboxes_are_cancelled(self):
        with mock.patch.object(launch_trial.subprocess, 'run') as run:
            launch_trial.clean(SimpleNamespace(job='12', nodes='n0,n1'), '12.3')
        self.assertEqual(run.call_args_list[0].args[0][1:], [
            str(RL / 'cancel_sandbox_steps.py'), '--job', '12', '--state-root', '/tmp/tirx-run-12.3/output/workers'])
        self.assertEqual(run.call_count, 3)


class Step(unittest.TestCase):
    def test_it_cleans_only_its_own_files(self):
        """trial_step.sh around a stand-in run that leaves a checkpoint, on a job and step of its own."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rl = root / 'setup/tirx-b200/rl'
            rl.mkdir(parents=True)
            for name in ('trial_step.sh', 'run_heartbeat.py'):
                (rl / name).write_text((RL / name).read_text())
            (rl / 'cluster_async_pithtrain.sh').write_text(
                'o=/tmp/tirx-run-$SLURM_JOB_ID.$SLURM_STEP_ID/output; mkdir -p $o/checkpoint; echo "$@" > $o/console.log\n'
                'env > "$ENV_FILE"; [[ -z ${PUBLISH:-} ]] || cp $o/console.log "$PUBLISH/"; exit 7\n')
            (root / 'arm').mkdir()
            for name in ('executor.json', 'task-runtime.json', 'config.json'):
                (root / 'arm' / name).write_text('{}')
            job = str(9 * 10**8 + os.getpid())
            local, other = Path(f'/tmp/tirx-run-{job}.4'), Path(f'/tmp/tirx-run-{job}.5')
            other.mkdir()
            self.addCleanup(lambda: subprocess.run(['rm', '-rf', str(local), str(other)]))
            environment = dict(os.environ, SLURM_JOB_ID=job, SLURM_STEP_ID='4', SLURM_NODEID='0', TIRX_DRY_RUN='1',
                               TRIAL_ARM_DIR=str(root / 'arm'), TRIAL_CONFIG=str(root / 'arm/config.json'),
                               TRIAL_NAME='t', ENV_FILE=str(root / 'env'), TIRX_CHECKPOINT_ROOT='/mnt/weka/x')
            for publish in (root / f'workspace/async-pithtrain/{job}.4', None):
                run = subprocess.run(['bash', str(rl / 'trial_step.sh'), 'replay', 'step0'], capture_output=True, text=True,
                                     timeout=60, env={**environment, **({'PUBLISH': str(publish)} if publish else {})})
                self.assertEqual(run.returncode, 7, run.stdout + run.stderr)
                self.assertTrue(other.exists())
                self.assertFalse((local / 'output/checkpoint').exists())
                self.assertEqual(local.exists(), publish is None, run.stdout + run.stderr)
                self.assertEqual((root / f'workspace/async-pithtrain/{job}.4/exit-node0').read_text(), '7\n')
                passed = (root / 'env').read_text()
                self.assertIn(f'TIRX_WANDB_NAME=t-{job}.4\n', passed)
                self.assertNotIn('TIRX_CHECKPOINT_ROOT', passed)
                subprocess.run(['rm', '-rf', str(root / 'workspace')])
            # The weights saved for a held batch stay, whether or not the results were published; the rest goes as before.
            fake = rl / 'cluster_async_pithtrain.sh'
            fake.write_text(fake.read_text().replace('exit 7', 'touch $o/keep-checkpoint $o/checkpoint/weights; mkdir $o/../ray; exit 0'))
            for publish in (None, root / f'workspace/async-pithtrain/{job}.4'):
                subprocess.run(['rm', '-rf', str(local)])
                run = subprocess.run(['bash', str(rl / 'trial_step.sh'), 'replay', 'step0'], capture_output=True, text=True,
                                     timeout=60, env={**environment, **({'PUBLISH': str(publish)} if publish else {})})
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                self.assertTrue((local / 'output/checkpoint/weights').exists())
                if publish:
                    self.assertEqual(sorted(p.name for p in local.iterdir()), ['output'])
                    self.assertEqual(sorted(p.name for p in (local / 'output').iterdir()), ['checkpoint', 'keep-checkpoint'])
                    self.assertIn('KEPT the weights', run.stdout)


class RayNode(unittest.TestCase):
    def head(self, root, **environment):
        """pithtrain_ray_node.sh's head with a stand-in `ray` that refuses invisible GPUs as Ray does."""
        (root / 'bin').mkdir()
        (root / 'bin/ray').write_text(
            '#!/bin/bash\necho "$CUDA_VISIBLE_DEVICES $*" >> "$RAY_CALLS"\n'
            '[[ $1 != start || $CUDA_VISIBLE_DEVICES == 0,1,2,3,4,5,6,7 ]]\n')
        (root / 'bin/python').write_text('#!/bin/bash\n[[ "$*" == "- ip:1" ]]\n')
        for name in ('ray', 'python'):
            (root / 'bin' / name).chmod(0o755)
        (root / 'setup/tirx-b200/rl').mkdir(parents=True)
        (root / 'setup/tirx-b200/rl/run.sh').write_text('echo "$CUDA_VISIBLE_DEVICES run" >> "$RAY_CALLS"\nexit 5\n')
        inherited = {name: value for name, value in os.environ.items() if name != 'TIRX_DRY_RUN'}
        done = subprocess.run(['bash', str(RL.resolve() / 'pithtrain_ray_node.sh'), 'head', str(root), 'ip', '1', str(root / 'ray')],
                              cwd=root, capture_output=True, text=True, timeout=60,
                              env={**inherited, 'RAY_CALLS': str(root / 'calls'), 'TIRX_RUN_SCRIPT': 'run.sh', **environment})
        return done.returncode, (root / 'calls').read_text().splitlines()

    def test_a_real_run_needs_its_gpus(self):
        start = (' start --head --node-ip-address=ip --port=1 --num-gpus=8 --num-cpus=48 --temp-dir={}/ray'
                 ' --include-dashboard=false --disable-usage-stats')
        for visible, code in (('0,1,2,3,4,5,6,7', 5), ('-1', 1), ('', 1)):
            with self.subTest(visible=visible), tempfile.TemporaryDirectory() as directory:
                status, calls = self.head(Path(directory), CUDA_VISIBLE_DEVICES=visible)
                expected = [visible + start.format(directory)]
                if code == 5:
                    expected += [f'{visible} run', f'{visible} stop --force']
                self.assertEqual((status, calls), (code, expected))

    def test_a_dry_run_stops_only_its_own_ray(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            own, other = (subprocess.Popen(['bash', '-c', 'sleep 60; :', path])
                          for path in (f'{root}/ray/session_1/sockets', f'{root}/other/session_1/sockets'))
            self.addCleanup(lambda: [process.kill() or process.wait() for process in (own, other)])
            status, calls = self.head(root, CUDA_VISIBLE_DEVICES='-1', TIRX_DRY_RUN='1')
            self.assertEqual((status, len(calls), calls[1]), (5, 2, '-1 run'))
            self.assertRegex(calls[0], '^0,1,2,3,4,5,6,7 start --head .*--num-gpus=8 ')
            self.assertIsNotNone(own.poll())
            self.assertIsNone(other.poll())


class CheckpointBound(unittest.TestCase):
    def test_compare(self):
        try:
            import torch
        except ImportError:
            self.skipTest('needs torch')
        from check_saved_checkpoint import compare
        reference = torch.randn(1000)
        self.assertEqual(compare(reference, reference.clone(), 1e-6, 3), ([], 0., 0))
        problems, largest, moved = compare(reference, reference + 2e-6, 1e-6, 3)
        self.assertEqual((problems, moved > 900, largest < 3e-6), ([], True, True))
        self.assertEqual(compare(reference, reference.roll(1), 1e-6, 3)[0], ['moved too far'])
        self.assertEqual(compare(reference, reference * float('nan'), 1e-6, 3)[0], ['not finite'])


if __name__ == '__main__':
    unittest.main()
