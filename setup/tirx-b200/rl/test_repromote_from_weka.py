"""repromote_from_weka.{py,sh}: placement-only checks, and the script end to end on a fake runtime.

The end-to-end cases run the real script, localize_rootfs.py and prepare_local_rootfs.sh on a tiny
squashfs (mksquashfs/unsquashfs), with a fake `enroot` (unsquashfs) and a fake activation gate in
place of validate_worker_scheduling.sh. Temporary trees live under the repo's ignored workspace/,
because the script refuses /tmp placements.
usage: python3 setup/tirx-b200/rl/test_repromote_from_weka.py
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import repromote_from_weka as rp  # noqa: E402

EXECUTION_FILES = rp.EXECUTION_FILES
CONFIG = {'runtime_id': 'placeholder', 'judge_url': 'http://127.0.0.1:8901', 'context_tokens': 32768}

# The script and its helper refuse an image or extraction under /tmp, and the fixture lives in this checkout.
needs_shared_checkout = unittest.skipIf(REPO.is_relative_to('/tmp'), 'this checkout is under /tmp, which re-promotion refuses')

FAKE_ENROOT = r'''#!/usr/bin/env bash
set -euo pipefail
case $1 in
  create) [[ $2 == --name ]]; unsquashfs -q -n -d "$ENROOT_DATA_PATH/$3" "$4" >/dev/null
          if [[ ${FAKE_ENROOT_FAIL:-} == 1 ]]; then exit 1; fi ;;
  remove) [[ $2 == --force ]]; rm -rf -- "${ENROOT_DATA_PATH:?}/$3" ;;
  *) exit 2 ;;
esac
'''

# Stands in for validate_worker_scheduling.sh: writes what promote_enroot_runtime.py would, in the
# same order, or misbehaves as FAKE_GATE asks.
FAKE_GATE = r'''#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.."
[[ $TIRX_ACTIVATE_CANDIDATE == 1 && $TIRX_VALIDATION_SANDBOX_CPUS == 4 ]]
python3 - <<'PY'
import json, os
from pathlib import Path
v = Path('workspace/runtime/tirx-enroot/validated')
mode = os.environ.get('FAKE_GATE', 'ok')
if mode == 'fail-early':
    raise SystemExit(1)
given = json.loads(Path(os.environ['TIRX_VALIDATED_EXECUTOR']).read_text())
runtime = json.loads((v / 'task-runtime.json').read_text())
runtime['image_path'] = given['image_path']
if mode == 'runtime-drift':
    runtime['harness_commit'] = 'other'
(v / 'task-runtime.json').write_text(json.dumps(runtime, indent=2) + '\n')
if mode == 'fail-mid':
    raise SystemExit(1)
given.update(cpu_validation='new/controls/results.json', state_directory='new/candidate/sandboxes')
(v / 'executor.json').write_text(json.dumps(given, indent=2) + '\n')
PY
'''


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n' if not isinstance(value, str) else value)
    return path


class Fixture:
    """A repo-shaped tree with a live node-local runtime and a Weka copy of the same image."""

    def __init__(self, root, squashfs=True):
        self.root = Path(root)
        self.runtime = self.root / 'workspace/runtime/tirx-enroot'
        source = self.root / 'image-source'
        write(source / 'opt/marker.txt', 'image content\n')
        write(source / 'opt/task-provenance.json',
              {'/opt/marker.txt': hashlib.sha256(b'image content\n').hexdigest()})
        if squashfs:
            image = self.root / 'built.sqsh'
            subprocess.run(['mksquashfs', str(source), str(image), '-quiet', '-no-progress', '-all-root'],
                           check=True, stdout=subprocess.DEVNULL)
            self.digest = hashlib.sha256(image.read_bytes()).hexdigest()
            self.weka_image = self.runtime / f'tirx-{self.digest}.sqsh'
            self.weka_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(image, self.weka_image)
        else:
            self.digest = 'c' * 64
            self.weka_image = write(self.runtime / f'tirx-{self.digest}.sqsh', 'image')
        self.sha12 = self.digest[:12]
        self.runtime_id = 'stable010-enroot-' + self.sha12
        identity = 'sha256:' + self.digest
        for name in EXECUTION_FILES:
            write(self.root / 'examples/tirx_agent' / name, f'# {name}\n')
        hashes = {name: hashlib.sha256(f'# {name}\n'.encode()).hexdigest() for name in EXECUTION_FILES}
        write(self.root / 'setup/tirx-b200/rl/config.json', CONFIG)
        node_local = f'/tmp/pith-rl-tirx-rootfs-4688-3280666/validated-{self.sha12}'
        self.validated = self.runtime / 'validated'
        write(self.validated / 'executor.json', {
            'runtime_id': self.runtime_id, 'validated': True, 'enroot': '/usr/bin/enroot', 'python': '/venv/python',
            'state_directory': 'old/sandboxes', 'cpu_validation': 'old/controls/results.json',
            'image_path': f'/tmp/pith-rl-sandbox-candidates-4688-3280666/tirx-{self.digest}.sqsh',
            'tasks': {t: {'rootfs': node_local, 'source_image': identity, 'node': 'fs-mbz-gpu-086'}
                      for t in ('gemm', 'attention')},
            'execution_sha256': hashes, 'sandbox_cpus': 4})
        write(self.validated / 'task-runtime.json', {
            'runtime_id': self.runtime_id, 'images': {'gemm': identity, 'attention': identity},
            'image_format': 'enroot-squashfs', 'harness_commit': 'bf7b0e0c',
            'image_path': f'/tmp/pith-rl-sandbox-candidates-4688-3280666/tirx-{self.digest}.sqsh'})
        write(self.validated / 'config.json', CONFIG | {'runtime_id': self.runtime_id})
        self.candidate = self.runtime / f'candidates/v3-{self.sha12}'
        task = {'source_image': identity, 'rootfs': None, 'node': None}
        write(self.candidate / 'image.json', {'image_path': '/tmp/somewhere.sqsh', 'tasks': {'gemm': task, 'attention': task}})
        self.originals = {n: (self.validated / n).read_bytes() for n in ('executor.json', 'task-runtime.json', 'config.json')}

    def shared_rootfs(self):
        """A shared extraction as prepare_and_validate_tirx.sh lays it out."""
        root = self.runtime / f'validated-rootfs/validated-{self.sha12}'
        shutil.copytree(self.root / 'image-source', root)
        write(root.with_name(root.name + '.image-sha256'), self.digest + '\n')
        return root


def scratch():
    base = REPO / 'workspace'
    base.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(prefix='test-repromote-', dir=base)


class HelperTest(unittest.TestCase):
    def setUp(self):
        self.directory = scratch()
        self.f = Fixture(self.directory.name, squashfs=False)

    def tearDown(self):
        self.directory.cleanup()

    def test_check_accepts_the_live_image(self):
        result = rp.check(self.f.candidate, self.f.validated, self.f.root)
        self.assertEqual(result['runtime_id'], self.f.runtime_id)
        self.assertEqual(result['sandbox_cpus'], 4)

    def test_check_refuses_other_executor_files(self):
        write(self.f.root / 'examples/tirx_agent/enroot_worker.py', '# changed\n')
        with self.assertRaisesRegex(RuntimeError, 'enroot_worker.py'):
            rp.check(self.f.candidate, self.f.validated, self.f.root)

    def test_check_refuses_a_config_change_unless_allowed(self):
        write(self.f.root / 'setup/tirx-b200/rl/config.json', CONFIG | {'context_tokens': 1})
        with self.assertRaisesRegex(RuntimeError, 'context_tokens'):
            rp.check(self.f.candidate, self.f.validated, self.f.root)
        rp.check(self.f.candidate, self.f.validated, self.f.root, allow_config_change=True)

    def test_check_refuses_another_image(self):
        write(self.f.candidate / 'image.json', {'tasks': {'gemm': {'source_image': 'sha256:' + 'd' * 64}}})
        with self.assertRaisesRegex(RuntimeError, 'not stable010-enroot-dddd'):
            rp.check(self.f.candidate, self.f.validated, self.f.root)

    @needs_shared_checkout
    def test_input_points_at_the_shared_placement_only(self):
        shared = self.f.shared_rootfs()
        output = self.f.root / 'input.json'
        executor = rp.make_input(self.f.candidate, self.f.validated, self.f.weka_image, shared, output, host='node-x')
        live = json.loads((self.f.validated / 'executor.json').read_text())
        self.assertEqual(json.loads(output.read_text()), executor)
        self.assertEqual(executor['image_path'], str(self.f.weka_image.resolve()))
        for task in executor['tasks'].values():
            self.assertEqual((task['rootfs'], task['node']), (str(shared.resolve()), 'node-x'))
        for key in ('runtime_id', 'execution_sha256', 'sandbox_cpus', 'python', 'enroot'):
            self.assertEqual(executor[key], live[key])

    @needs_shared_checkout
    def test_input_verifies_the_extraction(self):
        shared = self.f.shared_rootfs()
        (shared / 'opt/marker.txt').write_text('tampered\n')
        with self.assertRaisesRegex(RuntimeError, 'provenance'):
            rp.make_input(self.f.candidate, self.f.validated, self.f.weka_image, shared, self.f.root / 'i.json')
        shared.with_name(shared.name + '.image-sha256').write_text('e' * 64)
        with self.assertRaisesRegex(RuntimeError, 'not an extraction'):
            rp.make_input(self.f.candidate, self.f.validated, self.f.weka_image, shared, self.f.root / 'i.json')

    def activate(self, shared, **runtime_changes):
        """What a correct activation writes, plus optional drift."""
        backup = self.f.root / 'backup'
        shutil.copytree(self.f.validated, backup)
        executor = rp.make_input(self.f.candidate, self.f.validated, self.f.weka_image, shared, self.f.root / 'i.json')
        write(self.f.validated / 'executor.json', executor | {'cpu_validation': 'new'})
        runtime = json.loads((backup / 'task-runtime.json').read_text())
        write(self.f.validated / 'task-runtime.json', runtime | {'image_path': executor['image_path']} | runtime_changes)
        return backup

    @needs_shared_checkout
    def test_verify_accepts_a_placement_change(self):
        shared = self.f.shared_rootfs()
        result = rp.verify(self.activate(shared), self.f.validated, self.f.weka_image, shared)
        self.assertEqual(result['runtime_id'], self.f.runtime_id)
        self.assertEqual(result['changed']['image_path'][1], str(self.f.weka_image.resolve()))

    @needs_shared_checkout
    def test_verify_refuses_any_other_change(self):
        shared = self.f.shared_rootfs()
        backup = self.activate(shared, harness_commit='other')
        with self.assertRaisesRegex(RuntimeError, 'harness_commit'):
            rp.verify(backup, self.f.validated, self.f.weka_image, shared)
        write(self.f.validated / 'task-runtime.json',
              json.loads((backup / 'task-runtime.json').read_text()) | {'image_path': str(self.f.weka_image.resolve())})
        executor = json.loads((self.f.validated / 'executor.json').read_text())
        write(self.f.validated / 'executor.json', executor | {'sandbox_cpus': 2})
        with self.assertRaisesRegex(RuntimeError, 'sandbox_cpus'):
            rp.verify(backup, self.f.validated, self.f.weka_image, shared)


@unittest.skipUnless(shutil.which('mksquashfs') and shutil.which('unsquashfs'), 'needs squashfs-tools')
@needs_shared_checkout
class ScriptTest(unittest.TestCase):
    def setUp(self):
        self.directory = scratch()
        self.f = Fixture(self.directory.name)
        rl = self.f.root / 'setup/tirx-b200/rl'
        for name in ('repromote_from_weka.sh', 'repromote_from_weka.py', 'localize_rootfs.py', 'prepare_local_rootfs.sh'):
            shutil.copy(HERE / name, rl / name)
        write(rl / 'validate_worker_scheduling.sh', FAKE_GATE)
        enroot = write(self.f.root / 'bin/enroot', FAKE_ENROOT)
        enroot.chmod(0o755)
        self.job = f'test{os.getpid()}'
        self.env = os.environ | {'PATH': f'{enroot.parent}:{os.environ["PATH"]}', 'SLURM_JOB_ID': self.job,
                                 'SLURM_STEP_ID': '7', 'TIRX_REPROMOTE_PYTHON': sys.executable}
        self.local = Path(f'/tmp/pith-rl-tirx-rootfs-{os.getuid()}-{self.job}')

    def tearDown(self):
        for path in (self.local, Path(f'/tmp/pith-rl-tirx-rootfs-run-{os.getuid()}-{self.job}-7'),
                     Path(f'/tmp/pith-rl-tirx-repromote-run-{os.getuid()}-{self.job}-7')):
            shutil.rmtree(path, ignore_errors=True)
        self.directory.cleanup()

    def run_script(self, *args, gate='ok'):
        return subprocess.run(['bash', str(self.f.root / 'setup/tirx-b200/rl/repromote_from_weka.sh'), *args],
                              env=self.env | {'FAKE_GATE': gate}, capture_output=True, text=True)

    def live(self):
        return {n: (self.f.validated / n).read_bytes() for n in self.f.originals}

    def test_repromotes_and_rolls_back(self):
        result = self.run_script(str(self.f.candidate))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        executor = json.loads((self.f.validated / 'executor.json').read_text())
        shared = (self.f.runtime / f'validated-rootfs/validated-{self.f.sha12}').resolve()
        self.assertEqual(executor['image_path'], str(self.f.weka_image.resolve()))
        self.assertEqual({t['rootfs'] for t in executor['tasks'].values()}, {str(shared)})
        self.assertEqual(shared.with_name(shared.name + '.image-sha256').read_text().strip(), self.f.digest)
        # The per-run localization ran from the Weka image on this node.
        self.assertTrue((self.local / f'validated-{self.f.sha12}/opt/marker.txt').is_file())
        self.assertIn('node-local rootfs from the Weka image', result.stdout)
        backup = self.f.runtime / f'validated-backups/repromote-{self.job}.7'
        self.assertEqual({n: (backup / n).read_bytes() for n in self.f.originals}, self.f.originals)
        rollback = subprocess.run(['bash', str(self.f.root / 'setup/tirx-b200/rl/repromote_from_weka.sh'),
                                   '--rollback', str(backup)], capture_output=True, text=True)
        self.assertEqual(rollback.returncode, 0, rollback.stderr)
        self.assertEqual(self.live(), self.f.originals)
        # Idempotent: a second run reuses the shared extraction.
        again = self.run_script(str(self.f.candidate))
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertNotIn('shared extraction needs', again.stdout)

    def test_stage_only_activates_nothing(self):
        result = self.run_script('--stage-only', str(self.f.candidate))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.live(), self.f.originals)
        self.assertTrue((self.f.candidate / f'weka-repromote-{self.job}.7/input-executor.json').is_file())

    def test_restores_after_a_partial_activation(self):
        for gate in ('fail-mid', 'runtime-drift', 'fail-early'):
            result = self.run_script(str(self.f.candidate), gate=gate)
            self.assertNotEqual(result.returncode, 0, gate)
            self.assertEqual(self.live(), self.f.originals, gate)
        self.assertIn('restored', result.stdout + self.run_script(str(self.f.candidate), gate='fail-mid').stdout)

    def test_removes_a_failed_shared_extraction(self):
        result = subprocess.run(['bash', str(self.f.root / 'setup/tirx-b200/rl/repromote_from_weka.sh'), str(self.f.candidate)],
                                env=self.env | {'FAKE_ENROOT_FAIL': '1'}, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.live(), self.f.originals)
        self.assertEqual([p.name for p in (self.f.runtime / 'validated-rootfs').iterdir()], ['create.lock'])

    def test_refuses_a_corrupt_weka_copy(self):
        with self.f.weka_image.open('ab') as stream:
            stream.write(b'x')
        result = self.run_script(str(self.f.candidate))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.live(), self.f.originals)
        self.assertFalse((self.f.runtime / 'validated-backups').exists())
        self.assertFalse((self.f.runtime / 'validated-rootfs').exists())


if __name__ == '__main__':
    unittest.main()
