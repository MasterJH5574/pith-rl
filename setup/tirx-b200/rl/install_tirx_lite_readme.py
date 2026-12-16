"""Install this checkout's TIRx-lite README over the release's (image build; tirx-kernels 0.1.3 and 4ce92291, whose README is the same).

The guides name tirx_kernels/tirx_lite/README.md as the API reference for txl. The release README
leaves out rules that rollouts kept failing on: the txl.ptx spelling and destination-first operand
order, one ptr_to index per dimension, scalar math (txl.exp and the PTX ex2 = 2^x forms) and an
index of signatures. tirx_lite_README.md is the release text plus those sections, all generic API
documentation; docs-patches/txl-readme.patch is the same change as an upstream patch. The installed
file must be the pinned release's bytes, or the build stops.

It also installs tirx_lite_examples/ as tirx_lite/examples/ beside the README: a few tiny kernels,
each showing one API feature (a global load/store, a warp shuffle, ex2, a shared buffer, a loop) and
none any task's structure. The README's last line of its introduction points there.

It also installs tirx_lite_docs/ as tirx_lite/docs/: API reference pages for the asynchronous
instruction families (tcgen05 and tensor memory, memory proxies, mbarrier, block-scaled MMA, TMA
limits), linked from the README's "Asynchronous instructions" section.

usage: install_tirx_lite_readme.py <site-packages>/tirx_kernels/tirx_lite/README.md <record.json>
"""
import hashlib
import json
from pathlib import Path
import sys

RELEASE_SHA256 = 'b6a5e6425b4370f138bf64b3e991060f08e52ea382e7ff088e8ad7ce66fc21d1'  # tirx-kernels 0.1.3
SOURCE = Path(__file__).with_name('tirx_lite_README.md')
EXAMPLES = Path(__file__).with_name('tirx_lite_examples')
DOCS = Path(__file__).with_name('tirx_lite_docs')


def install_examples(directory, source=EXAMPLES, pattern='*.py'):
    """{file name: sha256} of the files `source/pattern` (default: the examples), written to `directory`
    (created; files only, read-only)."""
    if directory.exists() and not directory.is_dir():
        raise RuntimeError(f'{directory} exists and is not a directory')
    directory.mkdir(exist_ok=True)
    sources = sorted(source.glob(pattern))
    extra = {p.name for p in directory.iterdir()} - {p.name for p in sources}
    if extra:
        raise RuntimeError(f'{directory} has files other than {source.name}: {sorted(extra)}')
    digests = {}
    for source in sources:
        data = source.read_bytes()
        (directory / source.name).write_bytes(data)
        (directory / source.name).chmod(0o644)
        digests[source.name] = hashlib.sha256(data).hexdigest()
    return digests


def main(path, record):
    path = Path(path)
    new = SOURCE.read_bytes()
    after = hashlib.sha256(new).hexdigest()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    examples = install_examples(path.with_name('examples'))
    docs = install_examples(path.with_name('docs'), DOCS, '*.md')
    if before == after:  # a resumed build container
        print('already installed', path)
        return
    if before != RELEASE_SHA256:
        raise RuntimeError(f'{path} is not the pinned tirx-kernels release README (sha256 {before})')
    path.write_bytes(new)
    Path(record).write_text(json.dumps({'file': str(path), 'release_sha256': before, 'installed_sha256': after,
                                        'source': 'setup/tirx-b200/rl/tirx_lite_README.md',
                                        'examples': {'directory': str(path.with_name('examples')),
                                                     'source': 'setup/tirx-b200/rl/tirx_lite_examples',
                                                     'files': examples},
                                        'docs': {'directory': str(path.with_name('docs')),
                                                 'source': 'setup/tirx-b200/rl/tirx_lite_docs',
                                                 'files': docs}}, indent=2) + '\n')
    print('installed', path, before[:12], '->', after[:12], 'with', len(examples), 'examples and',
          len(docs), 'doc pages')


if __name__ == '__main__':
    main(*sys.argv[1:])
