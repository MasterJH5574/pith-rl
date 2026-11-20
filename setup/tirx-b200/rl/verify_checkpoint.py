"""Check the destination checkpoint against the source-host handoff hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    baseline = Path(__file__).resolve().parents[1] / 'baselines/qwen38-27b.json'
    manifest = json.loads(baseline.read_text())['model']

    def verify(item):
        name, expected = item
        path = args.checkpoint / name
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        actual = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
        if actual != expected:
            raise ValueError(f'Checkpoint mismatch for {name}: {actual} != {expected}')
        print(f'Verified {name}', flush=True)
        return name, actual

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        files = dict(pool.map(verify, manifest['files'].items()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        'status': 'passed', 'checkpoint': str(args.checkpoint.resolve()),
        'source_checkpoint': manifest['path'], 'files': files,
    }, indent=2))


if __name__ == '__main__':
    main()
