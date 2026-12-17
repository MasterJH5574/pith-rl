"""Checks and the candidate input for repromote_from_weka.sh (same image, shared placement).

The live validated executor may name a node-local squashfs and extraction (TIRX_IMAGE_STORE in
/tmp). Re-promotion keeps the image digest, and so the runtime ID, task images, task provenance and
execution_sha256. It changes only where the image and its shared extraction live:
  image_path            -> the Weka copy of the same squashfs
  tasks.*.rootfs        -> the shared Weka extraction (validated-rootfs/validated-<sha12>)
  tasks.*.node          -> the host that ran the gate (run launchers replace it with their own)
  cpu_validation, state_directory -> the new evidence directory
validate_worker_scheduling.sh then regenerates every one of these with promote_enroot_runtime.py;
this module only writes its input and checks the result.

  check  --candidate C --validated DIR --repo R [--allow-config-change]
  input  --candidate C --validated DIR --image SQSH --shared-rootfs ROOT --output JSON
  verify --backup DIR --validated DIR --image SQSH --shared-rootfs ROOT
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from localize_rootfs import verify_extraction  # noqa: E402

EXECUTION_FILES = ('enroot_entry.py', 'enroot_worker.py', 'enroot_environment.py')


def load(path):
    return json.loads(Path(path).read_text())


def candidate_digest(candidate):
    images = {task['source_image'] for task in load(Path(candidate) / 'image.json')['tasks'].values()}
    if len(images) != 1:
        raise RuntimeError(f'Expected one candidate image, got {images}')
    return images.pop().removeprefix('sha256:')


def check(candidate, validated, repo, allow_config_change=False):
    """The live runtime is the candidate's image, and activation would change nothing else."""
    validated, repo = Path(validated), Path(repo)
    digest = candidate_digest(candidate)
    executor = load(validated / 'executor.json')
    runtime = load(validated / 'task-runtime.json')
    config = load(validated / 'config.json')
    runtime_id = 'stable010-enroot-' + digest[:12]
    if executor['runtime_id'] != runtime_id or runtime['runtime_id'] != runtime_id or config['runtime_id'] != runtime_id:
        raise RuntimeError(f'The live runtime is not {runtime_id}: '
                           f'{executor["runtime_id"]}, {runtime["runtime_id"]}, {config["runtime_id"]}')
    identity = 'sha256:' + digest
    if {task['source_image'] for task in executor['tasks'].values()} != {identity}:
        raise RuntimeError('Live executor task images differ from the candidate')
    if set(runtime['images'].values()) != {identity}:
        raise RuntimeError('Live task runtime images differ from the candidate')
    # validate_worker_scheduling.sh pins the executor files of this checkout. They must equal the
    # live ones, or activation would lock out the other checkouts (cluster_one_step*.sh refuse).
    current = {name: hashlib.sha256((repo / 'examples/tirx_agent' / name).read_bytes()).hexdigest()
               for name in EXECUTION_FILES}
    if current != executor['execution_sha256']:
        changed = sorted(name for name in current if current[name] != executor['execution_sha256'].get(name))
        raise RuntimeError(f'This checkout has different executor files than the live executor: {changed}')
    # Activation rebuilds config.json from the repo's rl/config.json, and running rollouts re-read
    # validated/config.json for every episode: a difference would reach them mid-run.
    rebuilt = load(repo / 'setup/tirx-b200/rl/config.json') | {'runtime_id': runtime_id}
    if rebuilt != config:
        keys = sorted(k for k in rebuilt.keys() | config.keys() if rebuilt.get(k) != config.get(k))
        message = f'Activation would change validated/config.json keys {keys}'
        if not allow_config_change:
            raise RuntimeError(message + ' (TIRX_REPROMOTE_ALLOW_CONFIG_CHANGE=1 accepts it)')
        print('WARNING:', message, flush=True)
    return {'runtime_id': runtime_id, 'image': identity, 'live_image_path': executor['image_path'],
            'live_rootfs': sorted({task['rootfs'] for task in executor['tasks'].values()}),
            'sandbox_cpus': executor.get('sandbox_cpus'), 'gate_cpus': executor.get('gate_cpus')}


def make_input(candidate, validated, image, shared_rootfs, output, host=None):
    """The live executor pointed at the Weka image and shared extraction: the gate's input only."""
    digest = candidate_digest(candidate)
    image, shared_rootfs = Path(image).resolve(strict=True), Path(shared_rootfs).resolve(strict=True)
    if str(image).startswith('/tmp/') or str(shared_rootfs).startswith('/tmp/'):
        raise RuntimeError('The image and its shared extraction must be on shared storage, not /tmp')
    # The marker and every provenance hash, as at promotion and as localize_rootfs.py checks.
    verify_extraction(shared_rootfs, 'sha256:' + digest)
    executor = load(Path(validated) / 'executor.json')
    executor['image_path'] = str(image)
    for task in executor['tasks'].values():
        if task['source_image'] != 'sha256:' + digest:
            raise RuntimeError('Live executor task images differ from the candidate')
        task.pop('shared_rootfs', None)
        task['rootfs'] = str(shared_rootfs)
        task['node'] = host or socket.gethostname()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(executor, indent=2) + '\n')
    temporary.replace(output)
    return executor


def verify(backup, validated, image, shared_rootfs):
    """After activation: same runtime and executor pins, new placement only."""
    backup, validated = Path(backup), Path(validated)
    image, shared_rootfs = str(Path(image).resolve(strict=True)), str(Path(shared_rootfs).resolve(strict=True))
    old, new = load(backup / 'executor.json'), load(validated / 'executor.json')
    problems = []
    for key in ('runtime_id', 'validated', 'execution_sha256', 'sandbox_cpus', 'gate_cpus', 'enroot', 'python'):
        if old.get(key) != new.get(key):
            problems.append(f'executor {key}: {old.get(key)!r} -> {new.get(key)!r}')
    if new['image_path'] != image:
        problems.append(f'executor image_path {new["image_path"]} is not {image}')
    if set(new['tasks']) != set(old['tasks']):
        problems.append(f'executor tasks {sorted(old["tasks"])} -> {sorted(new["tasks"])}')
    for name, task in new['tasks'].items():
        if task['source_image'] != old['tasks'].get(name, {}).get('source_image'):
            problems.append(f'{name} source_image changed')
        if task['rootfs'] != shared_rootfs:
            problems.append(f'{name} rootfs {task["rootfs"]} is not {shared_rootfs}')
    old_runtime, new_runtime = load(backup / 'task-runtime.json'), load(validated / 'task-runtime.json')
    if old_runtime | {'image_path': image} != new_runtime:
        keys = sorted(k for k in old_runtime.keys() | new_runtime.keys()
                      if k != 'image_path' and old_runtime.get(k) != new_runtime.get(k))
        problems.append(f'task-runtime.json changed beyond image_path: {keys or "image_path"}')
    if load(backup / 'config.json') != load(validated / 'config.json'):
        problems.append('config.json changed')
    if problems:
        raise RuntimeError('Re-promotion verification failed:\n  ' + '\n  '.join(problems))
    changed = {'image_path': [old['image_path'], new['image_path']],
               'rootfs': [sorted({t['rootfs'] for t in old['tasks'].values()}), shared_rootfs],
               'node': [sorted({str(t['node']) for t in old['tasks'].values()}),
                        sorted({str(t['node']) for t in new['tasks'].values()})],
               'cpu_validation': [old.get('cpu_validation'), new.get('cpu_validation')]}
    return {'runtime_id': new['runtime_id'], 'changed': changed}


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('check')
    p.add_argument('--candidate', required=True)
    p.add_argument('--validated', required=True)
    p.add_argument('--repo', required=True)
    p.add_argument('--allow-config-change', action='store_true')
    p = sub.add_parser('input')
    p.add_argument('--candidate', required=True)
    p.add_argument('--validated', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--shared-rootfs', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('verify')
    p.add_argument('--backup', required=True)
    p.add_argument('--validated', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--shared-rootfs', required=True)
    args = parser.parse_args(argv)
    if args.command == 'check':
        result = check(args.candidate, args.validated, args.repo, args.allow_config_change)
    elif args.command == 'input':
        executor = make_input(args.candidate, args.validated, args.image, args.shared_rootfs, args.output)
        result = {'input': args.output, 'image_path': executor['image_path'],
                  'rootfs': executor['tasks']['gemm']['rootfs'], 'node': executor['tasks']['gemm']['node']}
    else:
        result = verify(args.backup, args.validated, args.image, args.shared_rootfs)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
