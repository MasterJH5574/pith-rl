"""Trusted, once per node and allocation: seed the CPU gate's NumSim build cache.

Every CPU gate runs in a fresh sandbox whose HOME (/workspace) is an empty tmpfs, so it cold-builds
the NumSim engine twice (synccheck's analysis-core and racecheck's analysis features), about 185 s
of a gate whose checks take seconds. This step runs the production gate once, through the
production worker (same rootfs, environment, PATH, CARGO_HOME, RUSTUP_HOME, python and HOME as every
gate), on the fixed operator control kernel controls/gemm.py, and has the worker export the resulting
cargo-target/ and dependencies/ (never per-kernel artifacts) with a manifest of file hashes. Gate
workers then copy a verified seed into their fresh tmpfs before the checks; a mismatch leaves the
gate cold. Seeds are per node: generated code uses target-cpu=native, which the harness keys only
as the literal 'native'.

usage (in a step of the allocation, on the node that hosts the gates, after localize_rootfs):
  gate_build_cache.py <executor.json> [--root DIR]
Prints {"path", "manifest_sha256", ...} for the executor's gate_cache as the last stdout line.
"""
import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from examples.tirx_agent.checked_evaluator import CPU_GATE_SECONDS  # noqa: E402
from examples.tirx_agent.enroot_environment import EnrootEnvironment  # noqa: E402

WORKER = REPO / 'examples/tirx_agent/enroot_worker.py'


def reference():
    provenance = json.loads((HERE / 'controls/provenance.json').read_text())['gemm']
    source = (HERE / 'controls/gemm.py').read_text()
    if hashlib.sha256(source.encode()).hexdigest() != provenance['sha256']:
        raise RuntimeError('The gate-cache reference kernel differs from its recorded provenance')
    return source, provenance['sha256']


def seed_directory(runtime, root):
    images = {task['source_image'] for task in runtime['tasks'].values()}
    rootfs = {task['rootfs'] for task in runtime['tasks'].values()}
    if len(images) != 1 or len(rootfs) != 1:
        raise RuntimeError(f'Expected one task image and rootfs, got {images} {rootfs}')
    # The worker defines the gate environment and the seed format, so it is part of the identity.
    worker = hashlib.sha256(WORKER.read_bytes()).hexdigest()[:12]
    return Path(root) / f'{images.pop().removeprefix("sha256:")[:12]}-worker-{worker}'


async def build(runtime, staging, log_dir):
    source, digest = reference()
    image = runtime['tasks']['gemm']['source_image']
    async with EnrootEnvironment(image, task='gemm', runtime=runtime, log_dir=log_dir, memory='16g',
                                 workspace_size='2g', command_timeout=CPU_GATE_SECONDS,
                                 export_gate_cache=staging) as env:
        result = await env.request('cpu_gate', source=source)
    (log_dir / 'gate.json').write_text(json.dumps(
        {**result, 'stdout': result['stdout'].decode(errors='replace'), 'timing': env.timing}, indent=2))
    if result['exit_code'] or result['timed_out'] or result['truncated']:
        raise RuntimeError(f'Reference CPU gate failed: {result["stderr"][-2000:]}')
    checks = json.loads(result['stdout'])
    for mode in ('synccheck', 'racecheck'):
        if checks[mode]['source_sha256'] != digest or checks[mode]['report']['verdict'] != 'clean':
            raise RuntimeError(f'Reference CPU gate is not clean: {mode}')
    exported = result['gate_cache'].get('exported')
    # One dependency build per checker feature set (analysis-core, analysis).
    if not exported or len(exported['dependency_keys']) != 2:
        raise RuntimeError(f'Unexpected gate build cache: {result["gate_cache"]}')
    return exported


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('executor')
    parser.add_argument('--root', default=None)
    args = parser.parse_args()
    allocation = os.environ.get('SLURM_JOB_ID')
    if not allocation:
        raise RuntimeError('Seeding runs inside the authorized allocation, on the gates\' node')
    runtime = json.loads(Path(args.executor).read_text()) | {'backend': 'enroot'}
    runtime.pop('gate_cache', None)
    root = Path(args.root or f'/tmp/pith-rl-tirx-gate-cache-{os.getuid()}-{allocation}')
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    destination = seed_directory(runtime, root)
    with (root / 'seed.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if not (destination / 'manifest.json').is_file():
            staging = root / f'staging-{os.getpid()}'
            log_dir = root / f'logs-{os.getpid()}'
            shutil.rmtree(staging, ignore_errors=True)
            log_dir.mkdir()
            try:
                asyncio.run(build(runtime, staging, log_dir))
                staging.rename(destination)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            print(f'Built gate build-cache seed {destination} (logs {log_dir})', file=sys.stderr, flush=True)
        manifest = (destination / 'manifest.json').read_bytes()
    summary = json.loads(manifest)
    _, digest = reference()
    print(json.dumps({'path': str(destination), 'manifest_sha256': hashlib.sha256(manifest).hexdigest(),
                      'bytes': summary['bytes'], 'entries': len(summary['entries']),
                      'dependency_keys': summary['dependency_keys'],
                      'reference': 'setup/tirx-b200/rl/controls/gemm.py', 'reference_sha256': digest}))


if __name__ == '__main__':
    main()
