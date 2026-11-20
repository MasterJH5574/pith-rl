"""Trusted image-build finalization: public KB, source identity and offline Cargo."""
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import tirx_kernels
import tirx_kernels.gemm.fp16_bf16_gemm as public

wiki = Path('/opt/tirx-docs/tirx-wiki')
reference = Path(inspect.getfile(public))
if reference.read_bytes() != Path('/opt/zoo_reference.py').read_bytes():
    raise RuntimeError('Installed public GEMM source differs from the pinned reference')
repository = wiki / 'references/repos/tirx-kernels'
if repository.exists():
    shutil.rmtree(repository)
repository.mkdir(parents=True)
shutil.copytree(Path(tirx_kernels.__file__).parent, repository / 'tirx_kernels')

fetcher = wiki / 'scripts/fetch_references.py'
spec = importlib.util.spec_from_file_location('tirx_reference_fetcher', fetcher)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
catalog = json.loads((wiki / 'references/sources.json').read_text())
excluded = {f'manuals/{name}' for name in catalog['manuals'] if name != 'ptx_isa'}
excluded.update(f'repositories/{name}' for name in catalog['repositories'])
if not (wiki / 'references/manuals/ptx_isa.rst').exists():
    module.materialize_references(wiki, excluded=excluded)

# The compiled frontend and the NumSim execution engine have distinct Cargo
# dependency graphs. Prefetch both while the trusted builder has network access.
import tirx_harness
package = Path(tirx_harness.__file__).parent
for manifest in sorted(package.rglob('Cargo.toml')):
    if (manifest.parent / 'Cargo.lock').exists():
        subprocess.run(['cargo', 'fetch', '--locked', '--manifest-path', str(manifest)], check=True)

# NumSim also synthesizes a Cargo manifest (including pyo3) at execution time.
# Prime that graph using an operator-only fixture, with a disposable HOME/cache.
sys.path[:0] = ['/opt', '/input']
from test_rc0 import SOURCE
from factory_contract import load_kernel
from checker_compat import normalize_for_checks
import numpy as np
with tempfile.TemporaryDirectory(prefix='tirx-prime-') as temporary:
    os.environ['HOME'] = temporary
    os.environ['XDG_CACHE_HOME'] = temporary
    source = Path(temporary) / 'control.py'
    source.write_text(SOURCE)
    function, _ = normalize_for_checks(load_kernel(source))
    inputs = {str(p.name): np.zeros((8, 8), dtype='uint16') for p in function.params}
    report = tirx_harness.synccheck(function, inputs).to_dict()
    if report['verdict'] != 'clean':
        raise RuntimeError(report)

files = [Path('/opt/cuda-toolchain.txt'), Path('/usr/local/cuda/bin/nvcc'),
         wiki / 'references/manuals/ptx_isa.rst', reference,
         Path('/opt/harness-commit.txt'), Path('/opt/native.lock')]
blogs = list((wiki / 'references/blogs/colfax').glob('*'))
if not any(path.is_file() for path in blogs):
    raise RuntimeError('The pinned Colfax reference corpus is missing')
files += [path for path in blogs if path.is_file()]
provenance = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
Path('/opt/task-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
# The build checkout is not part of the public material available to the policy.
shutil.rmtree('/opt/harness-source', ignore_errors=True)
