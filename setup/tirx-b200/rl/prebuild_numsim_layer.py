"""Trusted arm-launch step: build the NumSim prebuilt cache for this node's CPU beside a staged image.

The image's own prebuild (prebuild_numsim_cache.py, run by build_sandbox_image.sh) is keyed to the
build node's CPU: generated code uses target-cpu=native, and the worker seeds a workspace only on a
node with the manifest's CPU identity. An image built on a cpuonly node (AMD EPYC) therefore runs
cold on the rollout nodes (Intel Xeon 8468). This step, run once per CPU model on a rollout node
before the arm starts, repeats the same reference run (prebuild_numsim_cache.reference_build: the
production gate and the model's numsim on controls/gemm.py, read-only rootfs, exact sandbox
environment) against the node-local extraction of the staged image and exports the cache to
<output>/<image sha12>-<cpu sha12>/ with layer.json beside it. The image and its digest do not
change, so its validation stands; the worker copies the layer into each workspace only after
hashing every file against the manifest whose SHA-256 layer.json records (enroot_worker
seed_build_cache), and the harness still checks each dependency build's identity, so a layer from
another image is a miss, never a wrong build.

usage (inside a CPU step on a rollout node; see prebuild_numsim_layer.sh):
  prebuild_numsim_layer.py <node-local rootfs dir> <image sha256> <output root> <scratch dir>
prints the layer.json path; an existing layer for this image and CPU identity is reused.
"""
import json
import os
from pathlib import Path
import shutil
import socket
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / 'examples/tirx_agent'))
import enroot_worker as worker  # noqa: E402
from prebuild_numsim_cache import changes, listing, reference_build  # noqa: E402


def layer_name(image_sha256, cpu):
    return f'{image_sha256.removeprefix("sha256:")[:12]}-{cpu[:12]}'


def existing(output, image_sha256):
    """layer.json of a finished layer for this image whose CPU identity this node accepts, or None."""
    for cpu in sorted(worker.compatible_cpu_identities()):
        record = output / layer_name(image_sha256, cpu) / 'layer.json'
        if record.is_file():
            data = json.loads(record.read_text())
            if data.get('image_sha256') == image_sha256 and data.get('cpu') == cpu:
                return record
    return None


def main():
    rootfs, image_sha256 = Path(sys.argv[1]).resolve(strict=True), 'sha256:' + sys.argv[2].removeprefix('sha256:')
    output, scratch = Path(sys.argv[3]), Path(sys.argv[4])
    output.mkdir(parents=True, exist_ok=True)
    found = existing(output, image_sha256)
    if found:
        print(found)
        return
    # The worker starts sandboxes from this extraction as ENROOT_DATA_PATH=<parent>, name <basename>.
    if Path(os.environ.get('ENROOT_DATA_PATH', '')).resolve() != rootfs.parent:
        raise RuntimeError(f'Set ENROOT_DATA_PATH to {rootfs.parent}')
    build, run, before = reference_build(rootfs.name, rootfs, scratch)
    name = layer_name(image_sha256, worker.cpu_identity())
    final, partial = output / name, output / f'{name}.partial-{socket.gethostname()}-{os.getpid()}'
    try:
        partial.mkdir()
        exported = worker.export_build_cache(build, partial / 'cache')
        record = {'format': 1, 'image_sha256': image_sha256, 'cpu': worker.cpu_identity(),
                  'cpu_model': worker.cpu_model(), 'cache': 'cache', **exported, **run,
                  'step': f"{os.environ.get('SLURM_JOB_ID')}.{os.environ.get('SLURM_STEP_ID')}"}
        (partial / 'layer.json').write_text(json.dumps(record, indent=2) + '\n')
        for path in [partial, partial / 'cache', *(partial / 'cache').rglob('*')]:
            if path.is_dir() and not path.is_symlink():
                path.chmod(0o555)
        partial.rename(final)  # another node of this CPU model may have finished first
    except OSError:
        if not (final / 'layer.json').is_file():
            raise
    finally:
        if partial.exists():
            for path in [partial, *partial.rglob('*')]:
                if path.is_dir() and not path.is_symlink():
                    path.chmod(0o755)
            shutil.rmtree(partial)
    changed = changes(before, listing(rootfs))
    if changed:
        raise RuntimeError(f'The layer prebuild changed the rootfs: {changed[:20]}')
    shutil.rmtree(scratch / 'workspace', ignore_errors=True)
    shutil.rmtree(scratch / 'tmp', ignore_errors=True)
    print(final / 'layer.json')


if __name__ == '__main__':
    main()
