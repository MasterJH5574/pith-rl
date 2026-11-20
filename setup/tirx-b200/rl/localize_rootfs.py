"""Point a run's executor at a node-local extraction of the validated task image.

The validated executor names the shared (Weka) extraction. Twenty concurrent sandboxes compiling the
CPU checkers from it are I/O bound: the reference probe takes a median 422 s with 16 at once from
Weka against 304 s from local disk (305 s for one sandbox alone). The checks, the image and the
executor code are unchanged; only where the read-only root filesystem lives.

localize(runtime) runs prepare_local_rootfs.sh on this node (squashfs checksum against the
validated image digest, `enroot create`, the digest marker), then checks the extraction like the
shared one: the marker equals the task image and every file of /opt/task-provenance.json has its
recorded SHA-256, as promote_enroot_runtime.py checks at promotion. It sets each task's rootfs to
the local path and records the shared one as shared_rootfs. Call it inside a Slurm step on the node
that will host the sandbox steps (task['node']).

seed_gate_build_cache(runtime), called after localize(runtime), builds (or reuses) this node's
trusted CPU-gate build-cache seed with gate_build_cache.py and records it as runtime['gate_cache'],
which only CheckedEvaluator's gate sandboxes use. TIRX_GATE_BUILD_CACHE=0 skips it. If seeding
fails, gates stay cold: slower, never different.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def verify_extraction(root, image):
    root = Path(root)
    if root.with_name(root.name + '.image-sha256').read_text().strip() != image.removeprefix('sha256:'):
        raise RuntimeError(f'{root} is not an extraction of {image}')
    provenance = json.loads((root / 'opt/task-provenance.json').read_text())
    for path, digest in provenance.items():
        if hashlib.sha256((root / path.lstrip('/')).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Task provenance mismatch in the local extraction: {path}')


def localize(runtime):
    images = {task['source_image'] for task in runtime['tasks'].values()}
    if len(images) != 1:
        raise RuntimeError(f'Expected one task image, got {images}')
    with tempfile.NamedTemporaryFile('w', suffix='.json') as executor:
        json.dump(runtime, executor)
        executor.flush()
        local = subprocess.run(['bash', str(HERE / 'prepare_local_rootfs.sh'), executor.name],
                               check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    image = images.pop()
    verify_extraction(local, image)
    for task in runtime['tasks'].values():
        task['shared_rootfs'] = task['rootfs']
        task['rootfs'] = local
    return local


def seed_gate_build_cache(runtime):
    if os.environ.get('TIRX_GATE_BUILD_CACHE', '1') == '0':
        return None
    try:
        with tempfile.NamedTemporaryFile('w', suffix='.json') as executor:
            json.dump(runtime, executor)
            executor.flush()
            completed = subprocess.run([runtime['python'], str(HERE / 'gate_build_cache.py'), executor.name],
                                       stdout=subprocess.PIPE, text=True, check=True)
        seed = json.loads(completed.stdout.strip().splitlines()[-1])
    except Exception as error:
        print(f'CPU gate build-cache seeding failed ({error}); gates build cold', file=sys.stderr, flush=True)
        return None
    runtime['gate_cache'] = seed
    return seed
