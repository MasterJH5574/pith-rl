"""Run the frozen Qwen baseline over preregistered seeds, retaining failures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name('baselines')/'qwen38-27b.json'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify(manifest):
    for name, expected in manifest['source_sha256'].items():
        if sha256(ROOT/name) != expected:
            raise RuntimeError(f'Frozen source changed: {name}; define a new baseline before running')
    model = Path(manifest['model']['path'])
    for name, record in manifest['model']['files'].items():
        path = model/name
        if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
            raise RuntimeError(f'Frozen model file changed: {path}')
    python = os.environ['B200_PYTHON']
    versions = json.loads(subprocess.check_output([python, '-c',
        'import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in '+
        repr(list(manifest['packages']))+'}))'], text=True))
    if versions != manifest['packages']:
        raise RuntimeError(f'Inference packages changed: {versions}')
    image = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}',
                                     manifest['image']], text=True).strip()
    if image != manifest['image']:
        raise RuntimeError('Frozen image unavailable')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    # Fail before loading weights or creating an episode on an occupied device.
    python = os.environ['B200_PYTHON']
    gpu = os.environ['INFERENCE_GPU_UUID']
    subprocess.run([python, str(ROOT/'setup/tirx-b200/check_idle.py'), gpu], check=True)
    subprocess.run([python, '-c',
        'import torch; x=torch.ones(1,device="cuda"); assert x.item()==1; torch.cuda.synchronize()'],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), check=True)
    verify(manifest)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pinned = out/'baseline.json'
    if pinned.exists() and pinned.read_bytes() != MANIFEST.read_bytes():
        raise RuntimeError('Output directory belongs to another baseline')
    if not pinned.exists():
        if any(out.iterdir()):
            raise RuntimeError('Use a new output directory')
        shutil.copy2(MANIFEST, pinned)
    for seed in manifest['reliability']['seeds']:
        episode = out/f'seed-{seed}'
        if episode.exists():
            result_file = episode/'result.json'
            if not result_file.exists() or json.loads(result_file.read_text()).get('failure_kind') == 'infrastructure':
                raise RuntimeError(f'Inspect incomplete/infrastructure attempt before continuing: {episode}')
            continue  # A completed model failure counts; never resample it.
        argv = [str(ROOT/'setup/tirx-b200/run-exploration.sh'), '--output', str(episode),
                '--model', manifest['model']['path'], '--seed', str(seed), *manifest['arguments']]
        with (out/f'seed-{seed}.log').open('w') as log:
            process = subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        result_file = episode/'result.json'
        result = json.loads(result_file.read_text()) if result_file.exists() else {}
        if process.returncode not in (0, 2) or not result or result.get('failure_kind') == 'infrastructure':
            raise RuntimeError(f'Infrastructure attempt retained; batch stopped: {episode}')
    results = [json.loads((out/f'seed-{seed}'/'result.json').read_text())
               for seed in manifest['reliability']['seeds']]
    summary = {'episodes': len(results), 'correct': sum(r['success'] is True for r in results),
               'seeds': manifest['reliability']['seeds'], 'baseline_sha256': sha256(pinned)}
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
