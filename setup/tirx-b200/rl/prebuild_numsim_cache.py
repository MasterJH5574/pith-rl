"""Trusted image build step: bake the CPU gate's NumSim dependency builds into the sandbox image.

A sandbox starts with an empty HOME (/workspace), so its first synccheck/racecheck used to build
the NumSim engine from scratch twice (analysis-core, then analysis): about 185 s of a CPU gate
whose checks take seconds, and the same for the model's own checker calls. Called by
build_sandbox_image.sh on the stopped build container, after the additions are installed:

1. runs the production gate command (enroot_worker.GATE_COMMAND: registry copy, then
   /opt/cpu_gate.py, i.e. synccheck and racecheck) on controls/gemm.py (hash checked against
   controls/provenance.json) in that container, with the root filesystem read-only
   (ENROOT_ROOTFS_WRITABLE=no, as the worker sets it, probed before the gate; the site
   enroot.conf may default to writable, which let Python write bytecode into /opt), the exact
   sandbox environment (enroot_worker.sandbox_environment: PATH, HOME=/workspace, CARGO_HOME,
   RUSTUP_HOME, /opt/venv python) and scratch /workspace and /tmp, so the dependency keys equal
   the ones every sandbox computes;
   then, in the same workspace, the model's own `python /opt/harness_check.py numsim` (the
   probe tool runs it too), whose plain `python` feature set is the third dependency build;
2. exports only cargo-target/ and dependencies/ (no per-kernel artifact) to
   /opt/tirx-numsim-build with a manifest of file hashes, the CPU identity and the CPU model;
3. records the prebuild in /opt/sandbox-additions.json and pins the manifest in
   /opt/task-provenance.json, which promotion and localization verify against the image digest.

Generated code uses target-cpu=native. A sandbox on a node whose CPU differs from this build node
skips the prebuilt cache (the worker compares the CPU identity) and builds cold, so the launchers
refuse such a node (localize_rootfs.require_prebuilt), unless the run was given a layer built on one
(prebuild_numsim_layer.py, TIRX_NUMSIM_LAYER).

usage: prebuild_numsim_cache.py <enroot container name> <container rootfs dir> <scratch dir>
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import stat
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'examples/tirx_agent'))
import enroot_worker as worker  # noqa: E402  (stdlib only; the sandbox environment and cache format)
import task_registry  # noqa: E402  (stdlib only; the files a sandbox mounts)

GATE_SECONDS = 1800
RECORDS = ('opt/sandbox-additions.json', 'opt/task-provenance.json')
PROBE = '/opt/.tirx-prebuild-readonly-probe'
# enroot's start hooks rewrite these on every start, before the rootfs turns read-only. They are
# not prebuild output; compare_image_trees still checks the exported image against the base.
ENROOT_HOOK_PATHS = frozenset(('.lock', 'etc/apt/apt.conf.d/enroot', 'etc/group', 'etc/localtime', 'etc/passwd'))
# The copies through which the hook 10-shadow.sh rewrites the last two (mktemp's names, and what grpck, pwck and the
# hook derive from them). They last a moment, but another container that starts on the same rootfs has its own.
ENROOT_HOOK_COPY = re.compile(r'etc/\.(?:passwd|group)\.[A-Za-z0-9]{6}(?![A-Za-z0-9])[^/]*')


def listing(rootfs):
    """Every path of the rootfs: type, mode, and for non-directories size, mtime and link target."""
    entries = {}
    for directory, dirnames, filenames in os.walk(rootfs):
        for name in dirnames + filenames:
            path = os.path.join(directory, name)
            relative = os.path.relpath(path, rootfs)
            if ENROOT_HOOK_COPY.fullmatch(relative):
                continue
            info = os.lstat(path)
            if stat.S_ISDIR(info.st_mode):
                entries[relative] = ('d', info.st_mode)
            else:
                entries[relative] = ('l' if stat.S_ISLNK(info.st_mode) else 'f', info.st_mode, info.st_size,
                                     info.st_mtime_ns, os.readlink(path) if stat.S_ISLNK(info.st_mode) else None)
    return entries


def changes(before, after):
    return sorted(path for path in before.keys() | after.keys()
                  if before.get(path) != after.get(path) and path not in ENROOT_HOOK_PATHS)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference():
    provenance = json.loads((HERE / 'controls/provenance.json').read_text())['gemm']
    source = (HERE / 'controls/gemm.py').read_text()
    if hashlib.sha256(source.encode()).hexdigest() != provenance['sha256']:
        raise RuntimeError('The prebuild reference kernel differs from its recorded provenance')
    return source, provenance['sha256']


def sandbox_opt(rootfs, scratch):
    """(command prefix, enroot --mount arguments) that give the container the /opt of a gemm sandbox: the
    image's files with this checkout's task and gate files over them (enroot_worker.opt_view)."""
    pins = {**task_registry.task_file_pins(['gemm'])['gemm'], **task_registry.gate_file_pins()}
    files = {path: (task_registry.BASE / pin['source']).read_bytes() for path, pin in pins.items()}
    # As in the worker: the image's /opt through a mount of its own, because enroot mounts the view over
    # <rootfs>/opt before the image's entries.
    image_opt = scratch / 'image-opt'
    image_opt.mkdir()
    own = f'{rootfs}/opt/'
    mounts = [f'{image_opt}/{item[len(own):]}' if item.startswith(own) else item
              for item in worker.opt_view(rootfs / 'opt', scratch / 'opt', files)]
    return ['unshare', '--user', '--map-root-user', '--mount', '/bin/sh', '-c',
            'mount --make-rprivate / && mount --bind "$0" "$1" && shift && exec "$@"',
            f'{rootfs}/opt', str(image_opt)], mounts


def reference_build(container, rootfs, scratch):
    """Steps 1 and the checks of this module's docstring, in the read-only container: returns the
    workspace's NumSim build cache (three dependency builds) and the run's record. The image build
    exports it into the image (main); prebuild_numsim_layer.py exports it beside a staged image."""
    rootfs, scratch = Path(rootfs), Path(scratch)
    workspace, temporary = scratch / 'workspace', scratch / 'tmp'
    workspace.mkdir(mode=0o700, parents=True)
    temporary.mkdir()
    temporary.chmod(0o1777)
    source, digest = reference()
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    # Like a sandbox (enroot_worker sets the same), whatever the site enroot.conf default is.
    environment = dict(os.environ, ENROOT_ROOTFS_WRITABLE='no')
    mounts = ['--mount', f'{workspace}:/workspace:none:bind,rw', '--mount', f'{temporary}:/tmp:none:bind,rw']
    # enroot's start hooks rewrite .lock, /etc/passwd, /etc/group, /etc/localtime and
    # /etc/apt/apt.conf.d/enroot before the rootfs turns read-only; the install step's start already
    # did, and the v2 export plus compare_image_trees showed no such difference. Take the baseline
    # after one no-op start, so later starts and the gate must change nothing at all.
    warmup = subprocess.run(['enroot', 'start', '--root', *mounts, container, '/bin/true'],
                            env=environment, capture_output=True, text=True, timeout=120)
    if warmup.returncode:
        raise RuntimeError(f'The build container did not start: {warmup.stderr[-2000:]}')
    before = listing(rootfs)
    probe = subprocess.run(['enroot', 'start', '--root', *mounts, container, '/bin/sh', '-c',
                            f'if touch {PROBE} 2>/dev/null; then rm -f {PROBE}; exit 1; fi'],
                           env=environment, capture_output=True, text=True, timeout=120)
    if probe.returncode:
        raise RuntimeError(f'The prebuild rootfs is writable; refusing to run the gate: {probe.stderr[-2000:]}')
    changed = changes(before, listing(rootfs))
    if changed:
        raise RuntimeError(f'A second start of the read-only build container changed the rootfs: {changed[:20]}')
    prefix, view = sandbox_opt(rootfs, scratch)
    mounts += view
    started = time.monotonic()
    completed = subprocess.run(
        [*prefix, 'enroot', 'start', '--root', *mounts,
         container, '/usr/bin/env', '-i', *worker.sandbox_environment('gemm', cpus),
         '/bin/sh', '-c', 'cd /workspace && ' + worker.GATE_COMMAND],
        input=source, capture_output=True, text=True, timeout=GATE_SECONDS, env=environment)
    seconds = round(time.monotonic() - started, 1)
    (scratch / 'gate.stdout').write_text(completed.stdout)
    (scratch / 'gate.stderr').write_text(completed.stderr)
    # Nothing outside the scratch mounts may have changed (no bytecode, caches or logs in the image).
    changed = changes(before, listing(rootfs))
    if changed:
        raise RuntimeError(f'The prebuild changed the rootfs ({len(changed)} paths): {changed[:20]}')
    if completed.returncode:
        raise RuntimeError(f'Reference CPU gate failed ({completed.returncode}): {completed.stderr[-3000:]}')
    checks = json.loads(completed.stdout)
    for mode in ('synccheck', 'racecheck'):
        if checks[mode]['source_sha256'] != digest or checks[mode]['report']['verdict'] != 'clean':
            raise RuntimeError(f'Reference CPU gate is not clean: {mode}: {checks[mode]}')
    # The model's own numsim (also run by its probe tool) builds a third feature set (python only).
    # Same container, environment and workspace (kernel.py and the registry the gate left there),
    # through the same command the model runs.
    started = time.monotonic()
    numsim = subprocess.run(
        [*prefix, 'enroot', 'start', '--root', *mounts,
         container, '/usr/bin/env', '-i', *worker.sandbox_environment('gemm', cpus),
         '/bin/sh', '-c', 'cd /workspace && python /opt/harness_check.py numsim /workspace/kernel.py'],
        capture_output=True, text=True, timeout=GATE_SECONDS, env=environment)
    numsim_seconds = round(time.monotonic() - started, 1)
    (scratch / 'numsim.stdout').write_text(numsim.stdout)
    (scratch / 'numsim.stderr').write_text(numsim.stderr)
    changed = changes(before, listing(rootfs))
    if changed:
        raise RuntimeError(f'The numsim prebuild changed the rootfs ({len(changed)} paths): {changed[:20]}')
    try:
        numsim_result = json.loads(numsim.stdout)
    except ValueError:
        raise RuntimeError(f'Reference numsim produced no report ({numsim.returncode}): {numsim.stderr[-3000:]}')
    if numsim_result.get('source_sha256') != digest or numsim_result.get('tool') != 'numsim':
        raise RuntimeError(f'Reference numsim identity mismatch: {numsim_result}')
    build = workspace / worker.BUILD_CACHE
    keys = sorted(os.listdir(build / 'dependencies'))
    if len(keys) != 3:  # one dependency build per feature set: analysis-core, analysis, numsim
        raise RuntimeError(f'Expected three NumSim dependency builds, found {keys}; numsim: {numsim_result}')
    record = {'build_node': socket.gethostname(),
              'reference': 'setup/tirx-b200/rl/controls/gemm.py', 'reference_sha256': digest,
              'gate_seconds': seconds, 'numsim_seconds': numsim_seconds,
              'numsim_status': {k: numsim_result.get(k) for k in ('status', 'failure_kind')},
              'environment': worker.sandbox_environment('gemm', cpus)}
    return build, record, before


def main():
    container, rootfs, scratch = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    destination = rootfs / worker.PREBUILT
    if destination.exists():
        raise RuntimeError(f'{destination} already exists')
    build, run, before = reference_build(container, rootfs, scratch)
    exported = worker.export_build_cache(build, destination)
    # Only the export dir is new.
    after = listing(rootfs)
    changed = [path for path in changes(before, after) if path != str(worker.PREBUILT)
               and not path.startswith(str(worker.PREBUILT) + os.sep)]
    if changed:
        raise RuntimeError(f'The prebuild export changed paths outside {worker.PREBUILT}: {changed[:20]}')

    record_path = rootfs / 'opt/sandbox-additions.json'
    record = json.loads(record_path.read_text())
    record['numsim_prebuild'] = {
        'path': '/' + str(worker.PREBUILT), **exported, **run,
        'note': 'Seeded into every sandbox workspace only on nodes with this CPU identity; others build cold.'}
    record_path.write_text(json.dumps(record, indent=2) + '\n')
    provenance_path = rootfs / 'opt/task-provenance.json'
    provenance = json.loads(provenance_path.read_text())
    provenance['/' + str(worker.PREBUILT / 'manifest.json')] = sha256(destination / 'manifest.json')
    provenance['/opt/sandbox-additions.json'] = sha256(record_path)
    provenance_path.write_text(json.dumps(provenance, indent=2) + '\n')
    for path, expected in provenance.items():
        if sha256(rootfs / path.lstrip('/')) != expected:
            raise RuntimeError(f'Task provenance mismatch: {path}')
    changed = [path for path in changes(before, listing(rootfs)) if path not in RECORDS
               and path != str(worker.PREBUILT) and not path.startswith(str(worker.PREBUILT) + os.sep)]
    if changed:
        raise RuntimeError(f'The prebuild changed paths outside {worker.PREBUILT} and its records: {changed[:20]}')
    shutil.rmtree(scratch / 'workspace', ignore_errors=True)  # build_sandbox_image.sh removes any remainder
    shutil.rmtree(scratch / 'tmp', ignore_errors=True)
    print(json.dumps({k: v for k, v in record['numsim_prebuild'].items() if k != 'environment'}))


if __name__ == '__main__':
    main()
