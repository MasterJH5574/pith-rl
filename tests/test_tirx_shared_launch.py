"""
Torch-free tests of what a rollout-only run and a training run share at launch:

  1. The launch scripts themselves (cluster_rollout_bench.sh, cluster_one_step_pithtrain.sh,
     cluster_async_pithtrain.sh), run in a copy of the repository whose cluster parts are stand-ins: the driver's
     arguments and the run's executor.json.
  2. The refusals before anything starts: a start kernel without a correctness record, a context the trainer cannot
     take, a task that must not be trained on, a PithTrain source that is missing or too old.
  3. prepare_launch.py's reading of the run's prompt data and of the stored records, and its NumSim layer.

Runs with unittest (python -m unittest tests.test_tirx_shared_launch) or pytest.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
RL = 'setup/tirx-b200/rl'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / RL))

from examples.tirx_agent import start_grade, start_kernel, task_registry  # noqa: E402
from examples.tirx_agent.async_steps import require_training_context, training_context  # noqa: E402
import prepare_launch  # noqa: E402

DIGEST = json.loads((REPO / 'setup/tirx-b200/runtime.json').read_text())['images']['gemm'].removeprefix('sha256:')  # check_image
CONFIG = {'context_tokens': 131072, 'episode_turns': 180}
BUDGET = 'Budget: 180 turns, 131072 context tokens.'
# The stand-in python of the containers: it runs -c, answers the Ray readiness check, and records a driver's launch.
PYTHON = '''#!/bin/bash
case $1 in
  -c) exec python3 "$@" ;;
  -) cat > /dev/null; exit 0 ;;
esac
printf '%s\\0' "$@" > "$CAPTURE/argv"
env -0 > "$CAPTURE/env"
echo '{}' > "$TIRX_RL_OUTPUT/driver-result.json"
'''
UV = '''#!/bin/bash
while [[ $1 != python ]]; do shift; done
shift
case $1 in */probe_remote_cuda.py) exit 0 ;; esac
exec python3 "$@"
'''
NVIDIA_SMI = '''#!/bin/bash
[[ $1 != --query-gpu=uuid ]] || printf 'GPU-%s\\n' 0 1 2 3 4 5 6 7
'''


def executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


class Launch:
    """One launch of a cluster script of the repository `source`, in a directory of its own."""

    def __init__(self, script, arguments, config, source=REPO, image=DIGEST, **environment):
        self.root = Path(tempfile.mkdtemp(prefix='tirx-launch-')).resolve()
        repo, home, self.capture = self.root / 'repo', self.root / 'home', self.root / 'capture'
        (repo / RL).mkdir(parents=True)
        self.capture.mkdir()
        for name in ('examples', 'slime'):
            (repo / name).symlink_to(source / name)
        stand_ins = {'with_kcoral_tunnel.sh': 'exec "$@"\n', 'megatron_env.sh': 'exec "$@"\n',
                     'prepare_local_rootfs.sh': f'echo local >> "{self.capture}/localized"; echo "{self.root}/local/x"\n'}
        for directory in (source / 'setup/tirx-b200', source / RL):
            for entry in directory.iterdir():
                if entry.name == 'rl' or entry.name in stand_ins:
                    continue
                target = repo / directory.relative_to(source) / entry.name
                if directory.name == 'rl' and entry.suffix in ('.py', '.sh'):  # some name their neighbours by real path
                    shutil.copy(entry, target)
                else:
                    target.symlink_to(entry)
        for name, text in stand_ins.items():
            executable(repo / RL / name, '#!/bin/bash\n' + text)
        venv, runtime = repo / '.venv-pithtrain', repo / 'workspace/runtime'
        executable(venv / 'bin/python', PYTHON)
        (venv / 'environment-versions.json').write_text(json.dumps({'pithtrain_dir': str(self.root / 'pithtrain')}))
        training = self.root / 'pithtrain/pithtrain/modules/training.py'
        training.parent.mkdir(parents=True)
        training.write_text('cfg.prepare(model)\n')
        for name, text in {'uv': UV, 'nvidia-smi': NVIDIA_SMI, 'ray': '#!/bin/bash\n', 'python': PYTHON,
                           'scontrol': '#!/bin/bash\nexit 1\n', 'sacct': '#!/bin/bash\n',
                           'scancel': '#!/bin/bash\n'}.items():
            executable(home / '.local/bin' / name, text)
        (repo / 'workspace/models/Qwen3.8-27B').mkdir(parents=True)
        (runtime / 'controller-venv').mkdir(parents=True)
        (runtime / 'controller-venv/pyvenv.cfg').write_text('home = /base/workspace/python/bin\n')
        (runtime / 'checkpoint-verification.json').write_text(json.dumps(
            {'status': 'passed', 'checkpoint': str(repo / 'workspace/models/Qwen3.8-27B')}))
        for place in ('shared', 'local'):  # the shared extraction of the task image and the node's own
            (self.root / place / 'x/opt').mkdir(parents=True)
            (self.root / place / 'x/opt/task-provenance.json').write_text('{}')
            (self.root / place / 'x.image-sha256').write_text(image + '\n')
        validated = runtime / 'tirx-enroot/validated'
        validated.mkdir(parents=True)
        task = {'rootfs': str(self.root / 'shared/x'), 'source_image': f'sha256:{image}', 'node': 'validation'}
        (validated / 'executor.json').write_text(json.dumps(
            {'runtime_id': 'r', 'validated': True, 'sandbox_cpus': 4, 'numsim_layer': '/layer.json',
             'execution_sha256': {'enroot_worker.py': hashlib.sha256(
                 (source / 'examples/tirx_agent/enroot_worker.py').read_bytes()).hexdigest()},
             'tasks': {'gemm': task, 'attention': dict(task)}}))
        (validated / 'task-runtime.json').write_text('{}')
        (validated / 'config.json').write_text(json.dumps(config))
        replay, step0 = self.root / 'replay.json', self.root / 'step0'
        replay.write_text(json.dumps({'kind': 'group_replay'}))
        (step0 / 'torch-dcp/00000000').mkdir(parents=True)
        if script != 'cluster_rollout_bench.sh':
            arguments = [str(replay), str(step0), *arguments]
        job = f'test{os.getpid()}{self.root.name[-8:]}'
        inherited = {k: v for k, v in os.environ.items() if not k.startswith(('TIRX_', 'SLURM', 'PITH_'))}
        self.run = subprocess.run(
            ['bash', str(repo / RL / script), *arguments], cwd=self.root, capture_output=True, text=True, timeout=120,
            env={**inherited, 'HOME': str(home), 'CAPTURE': str(self.capture), 'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5,6,7',
                 'SLURM_JOB_ID': job, 'SLURM_STEP_ID': '3', 'SLURM_NODEID': '0', 'SLURMD_NODENAME': 'localhost',
                 'TIRX_PUBLISH_ATTEMPTS': '1',
                 **({} if script == 'cluster_rollout_bench.sh' else {'TIRX_STEP_NODES': 'localhost,engines'}),
                 **environment})
        shutil.rmtree(f'/tmp/tirx-run-{job}.3', ignore_errors=True)
        self.output = self.run.stdout + self.run.stderr
        published = list((repo / 'workspace').glob('*/*/console.log'))
        self.results = published[0].parent if published else None
        self.output += published[0].read_text() if published else ''

        def plain(text):
            return text.replace(str(self.root), 'ROOT').replace(job, 'JOB')
        argv, executor = self.capture / 'argv', self.results and self.results / 'executor.json'
        self.argv = plain(argv.read_text()).split('\0')[:-1] if argv.exists() else None
        self.executor = json.loads(plain(executor.read_text())) if executor and executor.exists() else None
        env = self.capture / 'env'
        self.env = {k: v for k, v in (line.split('=', 1) for line in plain(env.read_text()).split('\0')[:-1])
                    if k.startswith(('TIRX_', 'PITH_', 'OMP_'))} if env.exists() else None
        self.localized = (self.capture / 'localized').exists()
        shutil.rmtree(self.root)

    @property
    def options(self):
        """{option: value, or True for a flag} as argparse ends up with them: the last of an option counts."""
        found, items = {}, self.argv[1:]
        for i, item in enumerate(items):
            if item.startswith('--'):
                value = items[i + 1] if i + 1 < len(items) and not items[i + 1].startswith('--') else True
                found[item] = value
        return found


ROLLOUT, ONE_STEP, ASYNC = 'cluster_rollout_bench.sh', 'cluster_one_step_pithtrain.sh', 'cluster_async_pithtrain.sh'
# What decides the episodes and how the engines serve them.
SHARED = ('--hf-checkpoint', '--rollout-num-gpus', '--rollout-num-gpus-per-engine', '--sglang-server-concurrency',
          '--sglang-mem-fraction-static', '--rollout-function-path', '--custom-generate-function-path',
          '--custom-reward-post-process-path', '--prompt-data', '--input-key', '--metadata-key', '--rollout-batch-size',
          '--n-samples-per-prompt', '--rollout-max-context-len', '--rollout-max-response-len', '--rollout-temperature',
          '--rollout-top-p', '--rollout-top-k')


def rows(directory, *variants, plain='silu_and_mul', prompt=f'p\n{BUDGET}', task_id=None):
    """A --prompt-data file with a row of a plain task and one of each start-kernel variant."""
    path = Path(directory) / 'rows.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in (
        {'prompt': prompt, 'metadata': {'task': plain, 'task_id': task_id or task_registry.get_task(plain).shape().task_id}},
        *(start_kernel.row(v, 180, 131072) for v in variants))))
    return str(path)


class LaunchScripts(unittest.TestCase):
    def test_a_rollout_run(self):
        data = f'{RL}/data/t180-c131072/gemm.jsonl'
        launch = Launch(ROLLOUT, ['v-arm-gemm', '--prompt-data', data, '--sglang-max-mamba-cache-size', '600'],
                        {'context_tokens': 131072})
        self.assertEqual(launch.run.returncode, 0, launch.output)
        self.assertEqual(launch.argv[0], f'{RL}/rollout_bench_driver.py')
        options = launch.options
        self.assertEqual((options['--rollout-max-context-len'], options['--prompt-data'], options['--sglang-server-concurrency'],
                          options['--sglang-max-mamba-cache-size'], options['--debug-rollout-only']),
                         ('131072', data, '20', '600', True))
        host, workers = socket.gethostname(), '/tmp/tirx-run-JOB.3/output/workers'
        self.assertEqual(launch.executor['placement'], {'nodes': [{'node': host, 'slots': 24, 'state_directory': workers}]})
        self.assertEqual(launch.executor['tasks']['gemm'],
                         {'rootfs': 'ROOT/local/x', 'source_image': f'sha256:{DIGEST}', 'node': host,
                          'shared_rootfs': 'ROOT/shared/x'})
        self.assertEqual(launch.executor['numsim_layer'], '/layer.json')

    def test_a_training_run_generates_as_a_rollout_run(self):
        config = CONFIG
        data = {'TIRX_PROMPT_DATA': f'{RL}/data/t180-c131072/silu_and_mul.jsonl'}
        rollout = Launch(ROLLOUT, ['label'], config, **data).options
        for script, environment in ((ONE_STEP, {}), (ASYNC, {'TIRX_ASYNC_STEPS': '2'})):
            launch = Launch(script, [], config, **data, **environment)
            self.assertEqual(launch.run.returncode, 0, launch.output)
            self.assertEqual(launch.argv[0], f'{RL}/one_step_driver.py')
            self.assertEqual({k: launch.options[k] for k in SHARED}, {k: rollout[k] for k in SHARED})
            # The container sees the replay evidence and the step-0 checkpoint wherever they lie.
            self.assertLess({'ROOT', 'ROOT/step0'}, set(launch.env['TIRX_EXTRA_RO_MOUNTS'].split(',')))
            self.assertEqual([(n['node'], n['slots']) for n in launch.executor['placement']['nodes']], [('engines', 24)])
        two = Launch(ASYNC, [], config, **data, TIRX_ASYNC_STEPS='2', TIRX_GROUPS_IN_FLIGHT='2')
        self.assertEqual((two.options['--sglang-server-concurrency'], two.options['--rollout-batch-size'],
                          two.options['--global-batch-size']), ('40', '2', '40'))
        self.assertEqual([(n['node'], n['slots']) for n in two.executor['placement']['nodes']],
                         [('localhost', 24), ('engines', 24)])

    def test_every_launch_refuses_the_image_of_another_checkout(self):
        # The gate and the checkers in the image change together (localize_rootfs.check_image).
        data = {'TIRX_PROMPT_DATA': f'{RL}/data/t180-c131072/silu_and_mul.jsonl'}
        for script, arguments, environment in ((ROLLOUT, ['label'], {}), (ONE_STEP, [], {}), (ASYNC, [], {'TIRX_ASYNC_STEPS': '2'})):
            with self.subTest(script):
                launch = Launch(script, arguments, CONFIG, image='ab' * 32, **data, **environment)
                self.assertNotEqual(launch.run.returncode, 0)
                self.assertIn('this checkout belongs to', launch.output)
                self.assertFalse(launch.localized or launch.argv or launch.executor)

    def test_training_refuses_a_context_the_trainer_cannot_take(self):
        launch = Launch(ONE_STEP, [], {**CONFIG, 'context_tokens': 131070})
        self.assertNotEqual(launch.run.returncode, 0)
        self.assertIn('131070', launch.output)
        self.assertFalse(launch.localized or launch.argv)

    def test_only_training_refuses_a_held_task(self):
        with tempfile.TemporaryDirectory() as directory:
            data = rows(directory, plain='moe_routing')
            self.assertEqual(Launch(ROLLOUT, ['label', '--prompt-data', data], CONFIG).run.returncode, 0)
            launch = Launch(ASYNC, [], CONFIG, TIRX_ASYNC_STEPS='2', TIRX_PROMPT_DATA=data)
            self.assertNotEqual(launch.run.returncode, 0)
            self.assertIn('moe_routing is held back from training', launch.output)
            self.assertFalse(launch.localized or launch.argv)

    def test_every_run_refuses_a_pithtrain_without_prepare(self):
        with tempfile.TemporaryDirectory() as directory:
            old = Path(directory, 'old/pithtrain/modules/training.py')
            old.parent.mkdir(parents=True)
            old.write_text('init_hook\n')
            for source in ('old', 'missing'):
                for script, extra in ((ROLLOUT, {}), (ASYNC, {'TIRX_ASYNC_STEPS': '2'})):
                    launch = Launch(script, ['label'] if script == ROLLOUT else [], CONFIG,
                                    TIRX_PITHTRAIN_SRC=str(Path(directory, source)), **extra)
                    self.assertEqual(launch.run.returncode, 2, launch.output)
                    self.assertIn('No PithTrain with training.prepare', launch.output)
                    self.assertFalse(launch.argv)

    def test_both_refuse_a_start_kernel_without_a_record(self):
        config = {**CONFIG, 'start_kernel_pregraded': True}
        variant = start_kernel.get_variant('gemm_swiglu__start_slow_3f3f04f6')
        with tempfile.TemporaryDirectory() as directory:
            data = rows(directory, variant.id)
            try:
                start_kernel.require_row_timed(start_kernel.row(variant.id, 180, 131072)['metadata'])
            except ValueError as error:
                self.skipTest(f'every run refuses it until its time is recorded: {error}')
            source = Path(directory).resolve() / 'source'  # this checkout without the variant's record
            shutil.copytree(REPO / 'examples', source / 'examples')
            (source / 'slime').symlink_to(REPO / 'slime')
            shutil.copytree(REPO / 'setup/tirx-b200', source / 'setup/tirx-b200',
                            ignore=shutil.ignore_patterns(f'{variant.sha256}.json'))
            for repo, refused in ((REPO, False), (source, True)):
                for launch in (Launch(ROLLOUT, ['label', '--prompt-data', data], config, repo),
                               Launch(ASYNC, [], config, repo, TIRX_ASYNC_STEPS='2', TIRX_PROMPT_DATA=data)):
                    self.assertEqual(launch.run.returncode != 0, refused, launch.output)
                    if refused:
                        self.assertIn(f'{variant.id}: no correctness record', launch.output)
                        self.assertIn('check_start_kernels.sh', launch.output)
                        self.assertFalse(launch.localized or launch.argv or launch.executor)


class StartKernels(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.records = self.root / 'correctness'
        self.records.mkdir()
        self.addCleanup(start_grade.failed_kernels.cache_clear)
        self.first, self.second = list(start_kernel.variants().values())[:2]

    def record(self, variant, **changed):
        report = {'correct': changed.pop('correct', True)}
        start_grade.write_json(self.records / f'{variant.sha256}.json', {
            **start_grade.correctness_record(variant, report, {}, False), **changed})

    def check(self, *variants, data=None, **config):
        path = self.root / 'config.json'
        path.write_text(json.dumps({'start_kernel_pregraded': True, **config}))
        start_grade.failed_kernels.cache_clear()
        return prepare_launch.check_start_kernels({'TIRX_RL_CONFIG': str(path)}, [
            '--prompt-data', data or rows(self.root, *(v.id for v in variants))], self.records)

    def test_a_record_for_every_start_kernel_admits_the_run(self):
        self.record(self.first)
        self.assertEqual(self.check(self.first), [self.first.id])
        self.assertEqual(self.check(), [])

    def test_a_missing_or_invalid_record_is_named(self):
        self.record(self.first)
        with self.assertRaisesRegex(RuntimeError, f'{self.second.id}: no correctness record.*check_start_kernels.sh') as error:
            self.check(self.first, self.second)
        self.assertNotIn(self.first.id, str(error.exception))
        self.record(self.second, schema=1)
        with self.assertRaisesRegex(RuntimeError, f'{self.second.id}: the correctness record is of another schema'):
            self.check(self.second)

    def test_a_stored_failure_of_any_start_kernel_refuses(self):
        # start_grade.configure refuses every episode then, whatever the run's own kernel.
        self.record(self.first)
        self.record(self.second, correct=False)
        for variants in ((self.second,), (self.first,), ()):
            with self.assertRaisesRegex(RuntimeError, f'{self.second.id}: failed its check'):
                self.check(*variants)

    def test_off_checks_nothing(self):
        self.assertEqual(self.check(self.second, start_kernel_pregraded=False), [])
        with self.assertRaisesRegex(RuntimeError, 'true or false'):
            self.check(self.second, start_kernel_pregraded='yes')

    def test_a_slice_of_the_data(self):
        self.record(self.first)
        data = rows(self.root, self.first.id, self.second.id)
        self.assertEqual(self.check(data=data + '@[0:2]'), [self.first.id])
        with self.assertRaisesRegex(RuntimeError, self.second.id):
            self.check(data=data + '@[-1:]')
        with self.assertRaisesRegex(RuntimeError, 'need .jsonl'):
            self.check(data='rows.parquet')


class PromptData(unittest.TestCase):
    def test_the_last_argument_counts_then_the_variable_then_the_default(self):
        read = prepare_launch.prompt_data
        self.assertEqual(read(['--prompt-data', 'a', '--x', '1', '--prompt-data=b'], {'TIRX_PROMPT_DATA': 'c'}), 'b')
        self.assertEqual(read(['--eval-prompt-data', 'a'], {'TIRX_PROMPT_DATA': 'c'}), 'c')
        self.assertEqual(read([], {}), f'{RL}/gemm.jsonl')

    def test_training_context(self):
        require_training_context(131072, 131072)
        for context, length in ((131072, 32768), (32768, 131072), (None, 32768)):
            with self.assertRaisesRegex(ValueError, 'sequence_length'):
                require_training_context(context, length)

    def test_the_trainers_context_is_the_configs(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory, 'config.json')
            config.write_text(json.dumps(CONFIG))
            self.assertEqual(training_context(config), 131072)
            for bad in (None, 0, 131070, '131072'):
                config.write_text(json.dumps({'context_tokens': bad}))
                with self.assertRaises(ValueError):
                    training_context(config)


class TrainingRows(unittest.TestCase):
    def check(self, **row):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory, 'config.json')
            config.write_text(json.dumps(CONFIG))
            return prepare_launch.check_training_rows(
                {'TIRX_RL_CONFIG': str(config), 'TIRX_PROMPT_DATA': rows(directory, **row)})

    def test_rows_of_the_registry_train(self):
        self.assertEqual(self.check(), ['silu_and_mul'])
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory, 'config.json')
            config.write_text(json.dumps(CONFIG))
            for data in ('tasks.jsonl', 'data/t180-c131072/tasks.jsonl', 'data/t180-c131072/trial.jsonl'):
                self.assertTrue(prepare_launch.check_training_rows(
                    {'TIRX_RL_CONFIG': str(config), 'TIRX_PROMPT_DATA': str(REPO / RL / data)}))

    def test_refusals(self):
        with self.assertRaisesRegex(RuntimeError, 'top_k_top_p is held back'):
            self.check(plain='top_k_top_p')
        for task in ('gdn_verify', 'kda_decode', 'kda_prefill', 'grouped_mxfp8_gemm'):
            with self.subTest(task), self.assertRaisesRegex(RuntimeError, f'{task} is reserved for evaluation'):
                self.check(plain=task)
        with self.assertRaisesRegex(RuntimeError, r'^.*gemm \(old\) is not an active task'):
            self.check(plain='gemm', task_id='old')
        with self.assertRaisesRegex(RuntimeError, 'does not state'):
            self.check(prompt='Budget: 60 turns, 32768 context tokens.')
        with mock.patch.object(prepare_launch.task_registry, 'split', return_value='heldout'), \
                self.assertRaisesRegex(RuntimeError, 'silu_and_mul is held out'):
            self.check()


class NumsimLayer(unittest.TestCase):
    def test_the_layer_is_on_shared_storage_and_a_failure_builds_cold(self):
        with tempfile.TemporaryDirectory() as directory:
            layer = Path(directory, 'layer.json')
            layer.write_text('{}')
            environ = {'TIRX_RL_OUTPUT': directory, 'TIRX_SOURCE_EXECUTOR': '/executor.json', 'TIRX_RL_RUNTIME': '/shared'}
            for code, printed, expected in ((0, f'built\n{layer}\n', str(layer)), (1, f'{layer}\n', None),
                                            (0, '/missing.json\n', None), (0, '', None)):
                with mock.patch.object(prepare_launch.subprocess, 'run',
                                       return_value=subprocess.CompletedProcess([], code, printed)) as run:
                    self.assertEqual(prepare_launch.numsim_layer(environ), expected)
                self.assertEqual(run.call_args.args[0][2:], ['/executor.json', '/shared/numsim-layers'])


if __name__ == '__main__':
    unittest.main()
