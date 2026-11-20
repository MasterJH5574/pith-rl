"""Trusted image build step: bake the CPU gate's NumSim dependency builds into the sandbox image.

A sandbox starts with an empty HOME (/workspace), so its first synccheck/racecheck used to build
the NumSim engine from scratch twice (analysis-core, then analysis): about 185 s of a CPU gate
whose checks take seconds, and the same for the model's own checker calls. Called by
build_sandbox_image.sh on the stopped build container, after the additions are installed:

1. runs the production gate command (enroot_worker.GATE_COMMAND: registry copy, then
   /opt/cpu_gate.py, i.e. synccheck and racecheck) on controls/gemm.py (hash checked against
   controls/provenance.json) in that container, with the read-only root filesystem, the exact
   sandbox environment (enroot_worker.sandbox_environment: PATH, HOME=/workspace, CARGO_HOME,
   RUSTUP_HOME, /opt/venv python) and scratch /workspace and /tmp, so the dependency keys equal
   the ones every sandbox computes;
2. exports only cargo-target/ and dependencies/ (no per-kernel artifact) to
   /opt/tirx-numsim-build with a manifest of file hashes, the CPU identity and the CPU model;
3. records the prebuild in /opt/sandbox-additions.json and pins the manifest in
   /opt/task-provenance.json, which promotion and localization verify against the image digest.

Generated code uses target-cpu=native. A sandbox on a node whose CPU differs from this build node
skips the prebuilt cache (the worker compares the CPU identity) and builds cold, as before.

usage: prebuild_numsim_cache.py <enroot container name> <container rootfs dir> <scratch dir>
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'examples/tirx_agent'))
import enroot_worker as worker  # noqa: E402  (stdlib only; the sandbox environment and cache format)

GATE_SECONDS = 1800


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference():
    provenance = json.loads((HERE / 'controls/provenance.json').read_text())['gemm']
    source = (HERE / 'controls/gemm.py').read_text()
    if hashlib.sha256(source.encode()).hexdigest() != provenance['sha256']:
        raise RuntimeError('The prebuild reference kernel differs from its recorded provenance')
    return source, provenance['sha256']


def main():
    container, rootfs, scratch = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    destination = rootfs / worker.PREBUILT
    if destination.exists():
        raise RuntimeError(f'{destination} already exists')
    workspace, temporary = scratch / 'workspace', scratch / 'tmp'
    workspace.mkdir(mode=0o700, parents=True)
    temporary.mkdir()
    temporary.chmod(0o1777)
    source, digest = reference()
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
    started = time.monotonic()
    # No --rw: like a sandbox, nothing outside the scratch /workspace and /tmp is writable.
    completed = subprocess.run(
        ['enroot', 'start', '--root',
         '--mount', f'{workspace}:/workspace:none:bind,rw', '--mount', f'{temporary}:/tmp:none:bind,rw',
         container, '/usr/bin/env', '-i', *worker.sandbox_environment('gemm', cpus),
         '/bin/sh', '-c', 'cd /workspace && ' + worker.GATE_COMMAND],
        input=source, capture_output=True, text=True, timeout=GATE_SECONDS)
    seconds = round(time.monotonic() - started, 1)
    (scratch / 'gate.stdout').write_text(completed.stdout)
    (scratch / 'gate.stderr').write_text(completed.stderr)
    if completed.returncode:
        raise RuntimeError(f'Reference CPU gate failed ({completed.returncode}): {completed.stderr[-3000:]}')
    checks = json.loads(completed.stdout)
    for mode in ('synccheck', 'racecheck'):
        if checks[mode]['source_sha256'] != digest or checks[mode]['report']['verdict'] != 'clean':
            raise RuntimeError(f'Reference CPU gate is not clean: {mode}: {checks[mode]}')
    build = workspace / worker.BUILD_CACHE
    keys = sorted(os.listdir(build / 'dependencies'))
    if len(keys) != 2:  # one dependency build per checker feature set (analysis-core, analysis)
        raise RuntimeError(f'Expected two NumSim dependency builds, found {keys}')
    exported = worker.export_build_cache(build, destination)

    record_path = rootfs / 'opt/sandbox-additions.json'
    record = json.loads(record_path.read_text())
    record['numsim_prebuild'] = {
        'path': '/' + str(worker.PREBUILT), **exported, 'build_node': socket.gethostname(),
        'reference': 'setup/tirx-b200/rl/controls/gemm.py', 'reference_sha256': digest,
        'gate_seconds': seconds, 'environment': worker.sandbox_environment('gemm', cpus),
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
    shutil.rmtree(workspace, ignore_errors=True)  # build_sandbox_image.sh removes any remainder
    shutil.rmtree(temporary, ignore_errors=True)
    print(json.dumps({k: v for k, v in record['numsim_prebuild'].items() if k != 'environment'}))


if __name__ == '__main__':
    main()
