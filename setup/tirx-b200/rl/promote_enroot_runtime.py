"""Publish controller configuration only after the exact image's CPU gates pass."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.task_registry import (controls, gate_file_pins, get_task, knowledge_base, shape_controls, shape_file_pins,  # noqa: E402
                                               task_file_pins, task_masks, tasks as registry_tasks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rootfs', required=True)
    parser.add_argument('--results', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Image verification belongs in a CPU Slurm step')
    root = Path(args.rootfs).resolve(strict=True)
    results = json.loads(Path(args.results).read_text())
    # The checker controls, and the reference kernel of every task (and non-default shape) that has one.
    expected = {'safe-shared', 'race', 'barrier', 'bounds', 'bad-api', 'source-contract',
                'wrong-numerics', *controls(), *(f'{task}_{shape}' for task, shape in shape_controls())}
    if not results.get('passed') or set(results['controls']) != expected:
        raise RuntimeError('All CPU controls must pass before promotion')
    if results['rootfs'] != str(root):
        raise RuntimeError('Results belong to a different root filesystem')
    repo = Path(__file__).resolve().parents[3]
    for name, expected_hash in results['execution_sha256'].items():
        if hashlib.sha256((repo / 'examples/tirx_agent' / name).read_bytes()).hexdigest() != expected_hash:
            raise RuntimeError('Executor changed since validation: ' + name)
    versions = json.loads((root / 'opt/runtime-versions.json').read_text())
    release = json.loads(Path(__file__).with_name('release.json').read_text())
    assert versions['apache-tvm-tirx'] == release['compiler']
    for name, version in release['versions'].items():
        assert versions[name] == version, (name, versions[name], version)
    commit = (root / 'opt/harness-commit.txt').read_text().strip()
    # A layered revision (v4: install_sandbox_harness.py) pins its own harness; else the release one.
    additions = json.loads(Path(__file__).with_name('sandbox-additions.json').read_text())
    expected = additions.get('harness', {}).get('commit') or release['harness_commit']
    if not expected or commit != expected:
        raise RuntimeError(f'Harness {commit} is not the expected harness {expected}')
    provenance = json.loads((root / 'opt/task-provenance.json').read_text())
    for path, digest in provenance.items():
        if hashlib.sha256((root / path.lstrip('/')).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Task provenance mismatch: {path}')
    for task in [*controls(), *(f'{task}_{shape}' for task, shape in shape_controls())]:
        report = results['controls'][task]['reports']['cpu_gate']
        assert all(report[mode]['report']['verdict'] == 'clean' for mode in ('synccheck', 'racecheck'))
        # The evaluator's own build of each control (the judge's prepare step) exported its libraries.
        assert 'candidate.so' in results['controls'][task]['reports']['judge_prepare']['artifact_sha256']
    # Every registry task runs on this rootfs: GEMM and attention from the image's own files, the
    # others from their specification files, mounted at sandbox start and pinned here. The pins must
    # be the ones the controls were validated with, and this checkout must still match them.
    tasks = list(registry_tasks())
    # The knowledge-base options (TIRX_KNOWLEDGE_BASE) the controls were validated with, recorded in the
    # executor for generate.py to check against the RL config's.
    options = list(knowledge_base())
    if results.get('knowledge_base', []) != options:
        raise RuntimeError(f"Validated with knowledge-base options {results.get('knowledge_base', [])}, "
                           f'promoting with {options}; set TIRX_KNOWLEDGE_BASE as validated')
    pins = task_file_pins(tasks)
    if results.get('task_files') != pins:
        raise RuntimeError('Task specification files changed since validation; re-run validate_tirx_runtime.py')
    # Each non-default shape's files (its guide at the task's guide path), pinned as validated.
    shape_pins = shape_file_pins(tasks)
    if results.get('shape_files') != shape_pins:
        raise RuntimeError('Task shape files changed since validation; re-run validate_tirx_runtime.py')
    # The CPU gate's files are mounted from this checkout the same way, pinned as validated.
    gate_pins = gate_file_pins()
    if results.get('gate_files') != gate_pins:
        raise RuntimeError('CPU gate files changed since validation; re-run validate_tirx_runtime.py')
    # Each task's sandbox masks, as validated (every control ran with its task's masks in place).
    masks = task_masks(tasks)
    if results.get('task_masks') != masks:
        raise RuntimeError('Sandbox masks changed since validation; re-run validate_tirx_runtime.py')
    images = list(dict.fromkeys(get_task(task).sandbox['image'] for task in tasks))
    image = Path(args.image).resolve(strict=True)
    with image.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if root.with_name(root.name + '.image-sha256').read_text().strip() != digest:
        raise RuntimeError('The validated extraction does not match this image')
    identity = 'sha256:' + digest
    runtime_id = 'stable010-enroot-' + digest[:12]
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    task_runtime = {'runtime_id': runtime_id, 'images': {image: identity for image in images},
                    'image_format': 'enroot-squashfs', 'compiler': release['compiler'], 'ffi': '0.1.16',
                    'harness_commit': commit, 'image_path': str(image), 'versions': versions,
                    'note': 'Reconstructed CPU runtime; original Docker cohorts remain unchanged.'}
    executor = {'runtime_id': runtime_id, 'validated': True, 'enroot': '/usr/bin/enroot',
                'python': sys.executable, 'state_directory': str(output / 'sandboxes'),
                'tasks': {task: {'rootfs': str(root), 'source_image': identity,
                                 'node': None} for task in tasks},
                'cpu_validation': str(Path(args.results).resolve()), 'image_path': str(image),
                'execution_sha256': results['execution_sha256'], 'task_files': pins, 'shape_files': shape_pins,
                'gate_files': gate_pins, 'task_masks': masks,
                'knowledge_base': options}
    original = Path(__file__).with_name('config.json')
    config = json.loads(original.read_text()) | {'runtime_id': runtime_id}
    for name, value in [('task-runtime.json', task_runtime), ('executor.json', executor), ('config.json', config)]:
        temporary = output / (name + '.tmp')
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        temporary.replace(output / name)
    print(json.dumps({'runtime_id': runtime_id, 'image': identity, 'output': str(output)}))


if __name__ == '__main__':
    main()
