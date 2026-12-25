"""start_steps.py: the recorded check steps of the unchanged start kernel answer an episode's checks of it."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from . import enroot_worker, start_kernel, start_steps
from .environment import make_environment
from .task_registry import BASE
from .test_check_reuse import PROBE, VARIANT, WRONG, Reuse
from .test_harness_messages import load


class StartTests(Reuse):
    RUNTIME = {'runtime_id': 'r1', 'task_files': {VARIANT.task: {'/opt/a': 'x'}}, 'gate_files': {'/opt/b': 'y'}}
    PARTS = start_steps.identity(VARIANT, 'image', RUNTIME)

    def record(self, tool):
        """The record of a probe in this workspace, whose own store is then gone."""
        self.check(tool, source=VARIANT.source)
        files = {file.name: file.read_text() for file in self.store().iterdir()}
        self.store().rename(self.root / f'moved{len(self.ran)}')
        return start_steps.record(self.PARTS, files, 12.34)

    def mounted(self, tool, content):
        path = start_steps.save(content, self.root / 'records')
        found, said = start_steps.find(VARIANT, 'image', self.RUNTIME, directory=self.root / 'records')
        self.assertEqual((found['path'], said['available'], said['seconds']), (str(path), True, 12.3))
        for name, data in enroot_worker.start_steps(found['path'], found['sha256'], VARIANT.sha256).items():
            file = self.root / name.removeprefix('/opt/')
            file.parent.mkdir(exist_ok=True)
            file.write_bytes(data)
        return found

    def test_the_recorded_steps_answer_every_check_of_the_start_kernel(self):
        with self.harness() as tool:
            self.mounted(tool, self.record(tool))
            for mode in ('racecheck', 'probe', 'dump'):
                ran, note = self.runs(tool, mode, source=VARIANT.source)
                self.assertEqual(ran, [])
                self.assertIn('made before this episode at ', note)
            self.assertFalse(self.store().exists())
            self.assertTrue((self.work / 'kernel.cuda').exists())
            changed = VARIANT.source + '# mine\n'
            self.assertEqual(self.runs(tool, source=changed), (list(PROBE), None))
            self.assertEqual(self.runs(tool, 'racecheck', '--entry', 'x', source=VARIANT.source)[0], ['racecheck'])
            self.assertEqual(self.runs(tool, file='copy.py', source=VARIANT.source)[0], list(PROBE))

    def test_a_record_of_another_checker_or_task_is_ignored(self):
        with self.harness() as tool:
            self.mounted(tool, self.record(tool))
            with mock.patch.dict(os.environ, {'TIRX_TASK': 'gemm'}):
                self.assertEqual(self.runs(tool, source=VARIANT.source)[0], list(PROBE))
            digests = tool.digests
            tool.digests = lambda files: [*digests(files), ['checker', 'new']]
            self.assertEqual(self.runs(tool, source=VARIANT.source)[0], list(PROBE))
            tool.digests = digests
            for file in tool.START_STEPS.iterdir():
                file.write_text(file.read_text()[:-1])
            self.assertEqual(self.runs(tool, source=VARIANT.source)[0], list(PROBE))

    def test_a_run_finds_the_record_of_its_own_setup_only(self):
        with self.harness() as tool:
            content = self.record(tool)
        directory = self.root / 'records'
        find = lambda variant=VARIANT, image='image', runtime=self.RUNTIME, shape=None: start_steps.find(  # noqa: E731
            variant, image, runtime, shape, directory)
        self.assertEqual(find(), (None, {'available': False, 'reason': 'no record of this start kernel for this setup'}))
        path = start_steps.save(content, directory)
        self.assertEqual([p.name for p in directory.iterdir()], [path.name])
        self.assertEqual(find()[0], {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        for other in ({'image': 'image2'}, {'runtime': {**self.RUNTIME, 'gate_files': {'/opt/b': 'z'}}},
                      {'runtime': {**self.RUNTIME, 'runtime_id': 'r2'}}, {'runtime': {**self.RUNTIME, 'execution_sha256': 'e'}},
                      {'runtime': {**self.RUNTIME, 'task_masks': {VARIANT.task: ['/opt/c']}}}, {'shape': 's'},
                      {'variant': start_kernel.get_variant('gqa_causal_prefill__start_best_91449370')}):
            self.assertIsNone(find(**other)[0], other)
        for text, reason in (('{', 'unreadable'), ('[]', 'unreadable'), (json.dumps({**content, 'schema': 0}), 'another setup')):
            path.write_text(text)
            self.assertIn(reason, find()[1]['reason'])
        with self.assertRaisesRegex(ValueError, 'more than'):
            start_steps.save({**content, 'steps': {'a': 'x' * enroot_worker.START_STEPS_LIMIT}}, directory)

    def test_only_a_whole_passed_probe_of_these_bytes_is_recorded(self):
        with self.harness() as tool:
            content = self.record(tool)
            files = content['steps']
            self.assertEqual(len(files), 4)
            for wrong in (dict(list(files.items())[1:]), {**files, 'x': next(iter(files.values()))}, {n: t + ' ' for n, t in files.items()}):
                with self.assertRaises(ValueError):
                    start_steps.record(self.PARTS, wrong, 1)
            with self.assertRaisesRegex(ValueError, 'not a passed step'):
                start_steps.record({**self.PARTS, 'sha256': '0' * 64}, files, 1)
        with self.harness(numsim=WRONG) as tool, self.assertRaisesRegex(ValueError, 'numsim failed'):
            self.record(tool)

    def test_the_worker_mounts_only_the_bytes_the_controller_read(self):
        with self.harness() as tool:
            content = self.record(tool)
            found = self.mounted(tool, content)
        for arguments in ((found['path'], 'f' * 64, VARIANT.sha256), (found['path'], found['sha256'], 'e' * 64),
                          (found['path'], found['sha256'], None)):
            with self.assertRaises(RuntimeError):
                enroot_worker.start_steps(*arguments)
        path = start_steps.save({**content, 'steps': {'../harness_check.py': ''}}, self.root / 'records')
        with self.assertRaisesRegex(RuntimeError, 'names a file'):
            enroot_worker.start_steps(path, hashlib.sha256(path.read_bytes()).hexdigest(), VARIANT.sha256)

    def test_the_recorder_makes_a_record_from_a_sandbox(self):
        script = load(BASE / 'rl/record_start_steps.py', 'record_start_steps')
        with self.harness() as tool:
            self.assertEqual(script.STORE, f'/workspace/{tool.STEP_STORE}')
            seeded = []

            class Sandbox:
                async def run(_, command):  # noqa: N805
                    out = ''
                    if 'harness_check.py probe' in command:
                        self.check(tool, source=VARIANT.source)
                    elif command.startswith(('ls ', 'python3 -c')):
                        process = await asyncio.create_subprocess_shell(
                            command.replace('/workspace', str(self.work)), stdout=asyncio.subprocess.PIPE)
                        out = (await process.communicate())[0].decode()
                    return {'exit_code': 0, 'timed_out': False, 'truncated': len(out) > 16000, 'output': out}

            async def seed(env, variant=None):
                seeded.append(variant)
            with mock.patch.object(script.run_tool, 'seed', seed), mock.patch.object(script.start_kernel, 'seed', seed), \
                    mock.patch.object(script, 'PIECE', 500):
                content = asyncio.run(script.probe(Sandbox(), VARIANT, self.PARTS))
            self.assertEqual(seeded, [None, VARIANT])
            self.assertEqual(content['steps'], {file.name: file.read_text() for file in self.store().iterdir()})


class SandboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_only_a_sandbox_with_check_reuse_gets_the_record(self):
        record = {'path': '/p', 'sha256': 'd'}
        for given, passed in (({'check_reuse': True}, []), ({'start_steps': record}, []),
                              ({'check_reuse': True, 'start_steps': record}, ['--start-steps', '/p', 'd'])):
            with self.subTest(given), tempfile.TemporaryDirectory() as directory:
                runtime = {'validated': True, 'runtime_id': 'test', 'python': 'python', 'state_directory': directory,
                           'backend': 'enroot', 'task_files': {'gemm': {'/opt/a': {}}},
                           'tasks': {'gemm': {'source_image': 'img', 'rootfs': '/rootfs'}}}
                env = make_environment('img', task='gemm', runtime=runtime, **given)
                with mock.patch.dict(os.environ, {'SLURM_JOB_ID': '1'}), mock.patch(
                        'asyncio.create_subprocess_exec', new=mock.AsyncMock(side_effect=RuntimeError('stop'))) as spawn:
                    with self.assertRaises(RuntimeError):
                        await env.__aenter__()
                argv = list(spawn.call_args.args)
                self.assertEqual(argv[argv.index('--start-steps'):][:3] if '--start-steps' in argv else [], passed)

    def test_the_worker_and_the_tool_name_the_same_folder_and_steps(self):
        text = (BASE / 'harness_check.py').read_text()
        self.assertIn(f"START_STEPS = Path('{enroot_worker.START_STEPS}')", text)
        self.assertIn(f'PROBE_STEPS = {start_steps.STEPS}', text)


if __name__ == '__main__':
    unittest.main()
