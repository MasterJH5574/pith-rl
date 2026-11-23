"""Trusted image build: install the task registry the sandbox's checks and worker read.

Invoked by install_sandbox_additions.sh inside the writable build container, with this checkout's
setup/tirx-b200 mounted at /input. For every task in /input/tasks/index.json it installs:

- /opt/tirx-tasks/<task>.json, byte for byte: the Enroot worker accepts a task only
  if the image carries it and mounts its guide, and harness_check.py reads its entry, buffers and
  oracle from it;
- for a registry task (not GEMM or attention, whose files install_tirx_runtime.sh installs): its
  trusted files (the oracle module, its helpers and task_worker.py, which harness_check.py's NumSim
  case uses) into /opt, and its guide into /opt/tirx-docs.

Only a task file may be replaced; any other existing file must be identical. Every installed file is pinned in
/opt/task-provenance.json, which promotion verifies.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

LEGACY_TASKS = ('gemm', 'attention')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(source):
    """{destination relative to the image root: source file} for every registry file the image carries."""
    index = json.loads((source / 'tasks/index.json').read_text())
    files = {}
    for name in index['tasks']:
        spec = json.loads((source / f'tasks/{name}.json').read_text())
        if spec['name'] != name or spec['sandbox']['tirx_task'] != name:
            raise RuntimeError(f'tasks/{name}.json does not describe {name}')
        files[f'opt/tirx-tasks/{name}.json'] = source / f'tasks/{name}.json'
        if name in LEGACY_TASKS:
            continue
        for file in spec['trusted_files']:
            if '/' in file:
                raise RuntimeError(f'{name}: trusted file {file} is not a top-level file')
            files[f'opt/{file}'] = source / file
        docs = spec['sandbox']['docs']
        if '/' in docs:
            raise RuntimeError(f'{name}: guide {docs} is not a top-level file')
        files[f'opt/tirx-docs/{docs}'] = source / 'docs' / docs
    return files


def install(source, root):
    installed = {}
    for relative, origin in plan(source).items():
        target = root / relative
        data = origin.read_bytes()
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise RuntimeError(f'/{relative} is not a regular file')
        if target.exists() and target.read_bytes() != data and not relative.startswith('opt/tirx-tasks/'):
            # Layering on an image that already carries the registry: a task file may be updated
            # (e.g. its CPU-gate budget), any other file must be identical.
            raise RuntimeError(f'/{relative} already exists with other contents')
        if not target.exists() or target.read_bytes() != data:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
            os.chmod(target, 0o644)
        installed['/' + relative] = sha256(target)
    (root / 'opt/tirx-tasks').chmod(0o755)
    provenance_path = root / 'opt/task-provenance.json'
    provenance = json.loads(provenance_path.read_text())
    provenance.update(installed)
    temporary = provenance_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(provenance, indent=2) + '\n')
    os.replace(temporary, provenance_path)
    return installed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', default='/input', help='the checkout\'s setup/tirx-b200')
    parser.add_argument('--root', default='/', help='the image root (tests only)')
    args = parser.parse_args(argv)
    installed = install(Path(args.source), Path(args.root))
    print(json.dumps({'task_registry': sorted(installed)}))


if __name__ == '__main__':
    main()
