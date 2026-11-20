"""Verify and restore the lossless artifact snapshot into an empty directory.

Usage: python restore_artifacts.py /path/to/empty-destination
Requires the zstd executable. Does not overwrite an active experiment tree.
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

base = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
if out.exists() and any(out.iterdir()):
    raise SystemExit('Restore to an empty directory, then copy selected files into your checkout.')
checks = {}
for line in (base / 'SHA256SUMS').read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    checks[name] = digest
parts = sorted(base.glob('artifact-snapshot.tar.zst.part-*'))
if not parts: raise SystemExit('No archive parts beside this script')
for path in parts:
    if hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() != checks[path.name]:
        raise SystemExit('Checksum mismatch: ' + path.name)
out.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryFile() as compressed:
    for path in parts:
        with path.open('rb') as source:
            while data := source.read(8*1024*1024): compressed.write(data)
    compressed.seek(0)
    process = subprocess.Popen(['zstd','-d','-c','-q'], stdin=compressed, stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
            # Python 3.12+ data filter prevents paths escaping the destination.
            archive.extractall(out, filter='data')
    finally:
        process.stdout.close()
    if process.wait(): raise SystemExit('Archive decompression failed')
print('Restored to', out)
