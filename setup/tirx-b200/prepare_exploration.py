"""Build a reproducible, offline-at-runtime exploration image on a spacious disk.

Run with the pinned harness environment (provides pypandoc). This fetches the
official PTX manual and archives a specified local kernel repository commit.
"""
import argparse
import hashlib
import importlib.util
from importlib.metadata import distribution
import json
from pathlib import Path
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--context', required=True)
parser.add_argument('--kernels', required=True)
parser.add_argument('--commit', default='b7c4a6c38db20d430a96c7d18feda356d516d147')
parser.add_argument('--ptx', help='Reuse an archived PTX RST file instead of fetching current docs')
parser.add_argument('--tag', default='tirx-rollout:b200-exploration')
options = parser.parse_args()
base = Path(__file__).resolve().parent
context = Path(options.context).resolve()
context.mkdir(parents=True, exist_ok=True)
manual = context / 'wiki/references/manuals/ptx_isa.rst'
manual.parent.mkdir(parents=True, exist_ok=True)
if options.ptx:
    if Path(options.ptx).resolve() != manual:
        shutil.copy2(options.ptx, manual)
else:
    fetcher = distribution('tirx-harness').locate_file(
        'tirx_harness/_skills/tirx-wiki/scripts/fetch_references.py')
    spec = importlib.util.spec_from_file_location('fetcher', fetcher)
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    fetch._fetch_manual(context / 'wiki', 'ptx_isa', {'title': 'PTX ISA',
        'url': 'https://docs.nvidia.com/cuda/parallel-thread-execution/index.html'})
repository = context / 'kernel-reference'
repository.mkdir(exist_ok=True)
archive = context / 'kernels.tar'
with archive.open('wb') as stream:
    subprocess.run(['git', '-C', options.kernels, 'archive', '--format=tar', options.commit,
                    'README.md', 'tirx_kernels'], stdout=stream, check=True)
subprocess.run(['tar', 'xf', str(archive), '-C', str(repository)], check=True)
archive.unlink()
for name in ('Dockerfile.exploration', 'requirements-development.lock',
             'exploration_contract.py', 'harness_check.py', 'check_record.py', 'endless_iteration.py', 'public_case.py', 'cpu_gate.py',
             'factory_contract.py', 'zoo_reference.py', 'checker_compat.py'):
    shutil.copy2(base / name, context / name)
shutil.copy2(base / 'docs/GEMM.md', context / 'EXPLORATION.md')
manifest = {'kernels_commit': options.commit,
            'ptx_url': 'https://docs.nvidia.com/cuda/parallel-thread-execution/index.html',
            'ptx_sha256': hashlib.sha256(manual.read_bytes()).hexdigest()}
(context / 'manifest.json').write_text(json.dumps(manifest, indent=2))
subprocess.run(['docker', 'build', '-f', str(context / 'Dockerfile.exploration'),
                '-t', options.tag, str(context)], check=True)
