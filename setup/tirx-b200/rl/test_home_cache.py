"""A run starts with a home directory that takes no cache (the shared home once filled and `uv run` failed there).

    python3 setup/tirx-b200/rl/test_home_cache.py
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
UV = shutil.which('uv') or shutil.which('uv', path=str(Path.home() / '.local/bin'))
# As /usr/bin/enroot does before every command.
ENROOT = '#!/bin/bash\nset -e\nmkdir -p "${ENROOT_CACHE_PATH:-${XDG_CACHE_HOME:-$HOME/.cache}/enroot}"\nmkdir -p "$ENROOT_DATA_PATH/$3"\n'
UV_RUN = 'uv run --no-project --python /usr/bin/python3 python -c "print(\'uv ran\')"'


class HomeCache(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        # .cache is a file, so nothing can be created in it, by root either.
        (self.root / 'home').mkdir()
        (self.root / 'home/.cache').write_text('')
        (self.root / 'home').chmod(0o555)
        (self.root / 'bin').mkdir()
        (self.root / 'bin/enroot').write_text(ENROOT)
        (self.root / 'bin/enroot').chmod(0o755)
        self.job = f'homecache{os.getpid()}'
        for name in (f'tirx-run-{self.job}.7', f'pith-rl-tirx-rootfs-{os.getuid()}-{self.job}',
                     f'pith-rl-tirx-rootfs-run-{os.getuid()}-{self.job}-7'):
            self.addCleanup(shutil.rmtree, f'/tmp/{name}', True)

    def bash(self, script, *args, **extra):
        path = f"{self.root / 'bin'}:{Path(UV).parent if UV else ''}:/usr/bin:/bin"
        env = {'PATH': path, 'HOME': str(self.root / 'home'), 'SLURM_JOB_ID': self.job, 'SLURM_STEP_ID': '7',
               'SLURM_NODEID': '1', **extra}
        return subprocess.run(['bash', '-euo', 'pipefail', '-c', script, 'test', *map(str, args)], env=env,
                              capture_output=True, text=True, timeout=120)

    @unittest.skipUnless(UV, 'uv is not installed')
    def test_uv_runs_with_an_unwritable_home_cache(self):
        self.assertNotEqual(self.bash(UV_RUN).returncode, 0)  # the failure this prevents
        ran = self.bash(f'source "$1" "$2"; {UV_RUN}', HERE / 'node_local_output.sh', self.root / 'results',
                        UV_CACHE_DIR=str(self.root / 'home/.cache/uv'))
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertIn('uv ran', ran.stdout)
        self.assertFalse((self.root / 'results/cache').exists())  # caches are not published

    def test_every_cache_is_in_the_run_directory(self):
        names = ('XDG_CACHE_HOME UV_CACHE_DIR PIP_CACHE_DIR HF_HOME TORCH_HOME TRITON_CACHE_DIR CUDA_CACHE_PATH '
                 'ENROOT_CACHE_PATH WANDB_CACHE_DIR').split()
        ran = self.bash('source "$1" "$2"; trap - EXIT; for n in "${@:3}"; do printenv "$n"; done',
                        HERE / 'node_local_output.sh', self.root / 'results', *names,
                        **{name: str(self.root / 'home/.cache') for name in names})
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertEqual([line for line in ran.stdout.split()
                          if not line.startswith(f'/tmp/tirx-run-{self.job}.7/cache')], [])
        self.assertEqual(len(ran.stdout.split()), len(names))

    def test_the_rootfs_is_prepared_with_an_unwritable_home_cache(self):
        image = self.root / 'image.sqsh'
        image.write_bytes(b'image')
        digest = hashlib.sha256(b'image').hexdigest()
        (self.root / 'executor.json').write_text(json.dumps(
            {'image_path': str(image), 'tasks': {'gemm': {'source_image': 'sha256:' + digest}}}))
        ran = self.bash('bash "$1" "$2"', HERE / 'prepare_local_rootfs.sh', self.root / 'executor.json')
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertTrue(Path(ran.stdout.strip()).is_dir())

    def test_the_launch_scripts_redirect_before_they_use_uv(self):
        for name in ('cluster_rollout_bench.sh', 'cluster_one_step_pithtrain.sh', 'cluster_one_step.sh'):
            text = (HERE / name).read_text()
            source = re.search(r'^source .*node_local_output\.sh', text, re.M)
            first = re.search(r'^\s*(uv run|enroot|bash .*(with_kcoral_tunnel|megatron_env))', text, re.M)
            self.assertLess(source.start(), first.start(), name)


if __name__ == '__main__':
    unittest.main()
