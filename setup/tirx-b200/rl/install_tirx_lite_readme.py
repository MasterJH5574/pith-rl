"""Install this checkout's TIRx-lite README over the release's (image build; tirx-kernels 0.1.3 only).

The guides name tirx_kernels/tirx_lite/README.md as the API reference for txl. The release README
leaves out rules that rollouts kept failing on: the txl.ptx spelling and destination-first operand
order, one ptr_to index per dimension, scalar math (txl.exp and the PTX ex2 = 2^x forms) and an
index of signatures. tirx_lite_README.md is the release text plus those sections, all generic API
documentation; docs-patches/txl-readme.patch is the same change as an upstream patch. The installed
file must be the pinned release's bytes, or the build stops.

usage: install_tirx_lite_readme.py <site-packages>/tirx_kernels/tirx_lite/README.md <record.json>
"""
import hashlib
import json
from pathlib import Path
import sys

RELEASE_SHA256 = 'b6a5e6425b4370f138bf64b3e991060f08e52ea382e7ff088e8ad7ce66fc21d1'  # tirx-kernels 0.1.3
SOURCE = Path(__file__).with_name('tirx_lite_README.md')


def main(path, record):
    path = Path(path)
    new = SOURCE.read_bytes()
    after = hashlib.sha256(new).hexdigest()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    if before == after:  # a resumed build container
        print('already installed', path)
        return
    if before != RELEASE_SHA256:
        raise RuntimeError(f'{path} is not the pinned tirx-kernels release README (sha256 {before})')
    path.write_bytes(new)
    Path(record).write_text(json.dumps({'file': str(path), 'release_sha256': before, 'installed_sha256': after,
                                        'source': 'setup/tirx-b200/rl/tirx_lite_README.md'}, indent=2) + '\n')
    print('installed', path, before[:12], '->', after[:12])


if __name__ == '__main__':
    main(*sys.argv[1:])
