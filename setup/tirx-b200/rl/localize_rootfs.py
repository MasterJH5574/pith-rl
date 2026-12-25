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

The extraction's path depends only on the user, the allocation and the image digest, so every node
of a step that localizes the same validated executor gets the same path. As a script
(`localize_rootfs.py <executor.json>`) it localizes on this node, for the second node of the
PithTrain layout when sandboxes spread over both (cluster_one_step_pithtrain.sh), and prints the
path, the node and its CPU model (the image's prebuilt NumSim cache is keyed to the build node's).

require_prebuilt(runtime), which the script calls too, then refuses a node whose sandboxes would not get
that cache: every launcher calls it on each node that takes sandboxes, before an engine or a trainer starts.
"""
import hashlib
import json
import os
from pathlib import Path
import socket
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


def check_image(runtime, manifest=HERE.parent / 'runtime.json', release=HERE / 'release.json'):
    """This checkout's code runs only on the image that runtime.json names, and only when that image has release.json's TIRx.
    The CPU gate and the checkers in the image change together: the racecheck of the images from December 24 on lists the
    unordered writes of equal bytes instead of refusing them, and a gate that does not read the list would call such a
    kernel clean. Evaluations are refused unless the judge has release.json's TIRx, so between a new pin and the promotion
    of its image no run may start."""
    images = {task['source_image'] for task in runtime['tasks'].values()}
    promoted, pinned = json.loads(Path(manifest).read_text()), json.loads(Path(release).read_text())['compiler']
    want = promoted['images']['gemm']
    if images != {want}:
        raise RuntimeError(f'The executor runs image {sorted(images)}, this checkout belongs to {want} (setup/tirx-b200/runtime.json)')
    if promoted['compiler'] != pinned:
        raise RuntimeError(f"This checkout pins TIRx {pinned} (setup/tirx-b200/rl/release.json), but its image has TIRx "
                           f"{promoted['compiler']} (setup/tirx-b200/runtime.json): every evaluation would fail. Promote the "
                           'image with the pinned TIRx first, or use the checkout from before the pin.')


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


def require_prebuilt(runtime):
    """Refuse a run whose sandboxes on this node would start without the prebuilt simulator cache: the CPU gate grades no
    kernel there (checked_evaluator.UnseededGateSandbox), so the whole run would give no grade. Seeds a scratch directory
    as a sandbox's worker does (enroot_worker), from the run's NumSim layer or the localized image. Call it after
    localize(), on each node that takes sandboxes. None for a runtime that asks for cold sandboxes (a validation)."""
    if runtime.get('numsim_prebuilt', True) is False:
        return None
    sys.path.insert(0, str(HERE.parents[2]))
    from examples.tirx_agent import enroot_worker
    from examples.tirx_agent.enroot_environment import numsim_layer
    task = next(iter(runtime['tasks']))
    layer = numsim_layer(runtime, task)
    with tempfile.TemporaryDirectory(prefix='pith-rl-seed-check-') as workspace:
        if layer:
            seed = enroot_worker.seed_from_layer(layer['cache'], layer['manifest_sha256'], workspace)
        else:
            seed = enroot_worker.seed_from_image(runtime['tasks'][task]['rootfs'], workspace)
    if not seed['seeded']:
        raise RuntimeError(
            f'Run not started: no sandbox on {socket.gethostname()} would get the prebuilt simulator cache '
            f'({"NumSim layer " + layer["cache"] if layer else "the image cache"}: {seed["reason"]}), and without it no '
            'kernel is graded. Build a layer on this node (setup/tirx-b200/rl/prebuild_numsim_layer.sh) and name its '
            'layer.json in TIRX_NUMSIM_LAYER, or run on a node that the cache fits.')
    return seed


def cpu_model():
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('model name'):
            return line.split(':', 1)[1].strip()
    return None


if __name__ == '__main__':
    runtime = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps({'node': socket.gethostname(), 'rootfs': localize(runtime), 'cpu_model': cpu_model(),
                      'numsim_prebuilt': require_prebuilt(runtime)}), flush=True)
