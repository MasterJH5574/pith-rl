"""Trusted image build: pinned reference documents, the additions record and task provenance.

Runs inside the writable build container (install_sandbox_additions.sh) with network access.
Repositories are shallow, sparse, docs-only copies of one pinned commit each: only text source
and documentation suffixes, no submodules, no file above the size cap, no .git. Manuals use the
wiki's own fetcher and Pandoc, like the existing ptx_isa.rst. Each repository copy records its
commit and a per-file SHA-256 manifest in /opt/sandbox-additions.json, which /opt/task-provenance.json
covers together with the new manual and README files.
"""
import datetime
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

WIKI = Path('/opt/tirx-docs/tirx-wiki')
REPOS = WIKI / 'references/repos'
RECORD = Path('/opt/sandbox-additions.json')
PROVENANCE = Path('/opt/task-provenance.json')
LICENSES = ('LICENSE', 'LICENSE.txt', 'COPYING')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args, cwd):
    subprocess.run(['git', '-c', 'advice.detachedHead=false', *args], cwd=cwd, check=True)


def checkout(url, commit, paths, directory):
    directory.mkdir()
    git('init', '-q', cwd=directory)
    git('remote', 'add', 'origin', url, cwd=directory)
    git('sparse-checkout', 'set', '--no-cone', *paths, cwd=directory)
    git('fetch', '-q', '--depth', '1', '--no-tags', '--filter=blob:none', 'origin', commit, cwd=directory)
    git('checkout', '-q', 'FETCH_HEAD', cwd=directory)
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=directory, check=True,
                          capture_output=True, text=True).stdout.strip()
    if head != commit:
        raise RuntimeError(f'{url}: fetched {head}, pinned {commit}')
    shutil.rmtree(directory / '.git')


def docs_only(directory, suffixes, cap):
    """Drop everything but small text files; returns {relative path: sha256}."""
    kept, dropped = {}, 0
    for path in sorted(directory.rglob('*')):
        if path.is_symlink() or (path.is_file() and not (
                (path.suffix in suffixes or path.name in LICENSES) and path.stat().st_size <= cap)):
            path.unlink()
            dropped += 1
        elif path.is_file():
            kept[str(path.relative_to(directory))] = sha256(path)
    for path in sorted(directory.rglob('*'), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    return kept, dropped


def snapshot_note(title, url, commit, paths, cap):
    return (f'# {title} reference snapshot\n\n'
            f'Read-only documentation copy of <{url}> at commit `{commit}`.\n'
            f'Included upstream paths: {", ".join(f"`{p}`" for p in paths)}.\n\n'
            f'This is not a buildable checkout: submodules, binary and media files, and files larger '
            f'than {cap // 1024} KiB are omitted. Behavior described here applies to this commit, '
            f'not necessarily to the upstream default branch.\n')


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    added_packages = [line.split('\t')[:2] for line in Path(sys.argv[2]).read_text().splitlines() if line]
    references = spec['references']
    suffixes, cap = set(references['suffixes']), references['file_cap_bytes']
    catalog = json.loads((WIKI / 'references/sources.json').read_text())
    record = {'revision': spec['revision'], 'built_at': datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds'),
              'apt': {'snapshot': spec['apt']['snapshot'], 'requested': spec['apt']['packages'],
                      'installed': [{'package': p, 'version': v} for p, v in added_packages]},
              'removed': spec['removed'], 'manuals': {}, 'repositories': {},
              'trusted_files': {path: {'sha256': sha256(Path(path)), 'note': note}
                                for path, note in spec.get('trusted_files', {}).items()}}
    provenance_files = []

    # Manuals: the wiki fetcher materializes the current pages, converted to RST with Pandoc.
    fetcher = WIKI / 'scripts/fetch_references.py'
    module_spec = importlib.util.spec_from_file_location('tirx_reference_fetcher', fetcher)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    for name in references['manuals']:
        entry = catalog['manuals'][name]
        fetched_at = datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
        path = module._fetch_manual(WIKI, name, entry)
        text = path.read_text()
        pages = len(re.findall(r'^\s*Source: https://', text, re.MULTILINE))
        if pages < 2 or len(text) < 100_000:
            raise RuntimeError(f'{name}: suspiciously small manual ({pages} pages, {len(text)} bytes)')
        record['manuals'][name] = {'url': entry['url'], 'fetched_at': fetched_at, 'pages': pages,
                                   'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)}
        provenance_files.append(path)

    # Repositories: sparse docs-only copies of pinned commits.
    with tempfile.TemporaryDirectory(prefix='references-') as temporary:
        for name, pin in references['repositories'].items():
            entry = catalog['repositories'][name]
            source = Path(temporary) / name
            checkout(entry['url'], pin['commit'], pin['paths'], source)
            files, dropped = docs_only(source, suffixes, cap)
            if not files:
                raise RuntimeError(f'{name}: nothing left after the docs-only filter')
            destination = REPOS / name
            if name == 'tirx-kernels':
                # The installed package copy (tirx_kernels/) stays; add the root files the INDEX promises.
                for relative in files:
                    if (destination / relative).exists():
                        raise RuntimeError(f'{name}: {relative} already exists')
                    shutil.copy2(source / relative, destination / relative)
                    provenance_files.append(destination / relative)
            else:
                if destination.exists():
                    raise RuntimeError(f'{destination} already exists')
                shutil.copytree(source, destination)
                (destination / 'SNAPSHOT.md').write_text(
                    snapshot_note(entry['title'], entry['url'], pin['commit'], pin['paths'], cap))
            manifest = ''.join(f'{digest}  {path}\n' for path, digest in sorted(files.items()))
            record['repositories'][name] = {
                'url': entry['url'], 'commit': pin['commit'], 'paths': pin['paths'], 'destination': str(destination),
                'files': len(files), 'bytes': sum((destination / p).stat().st_size for p in files),
                'dropped': dropped, 'manifest_sha256': hashlib.sha256(manifest.encode()).hexdigest(),
                'manifest': files}
    for name, entry in record['repositories'].items():
        for relative, digest in entry['manifest'].items():
            if sha256(Path(entry['destination']) / relative) != digest:
                raise RuntimeError(f'{name}: {relative} changed after copying')
    subprocess.run(['chmod', '-R', 'a+rX', str(WIKI / 'references')], check=True)
    total = sum(e['bytes'] for e in record['repositories'].values()) + sum(m['bytes'] for m in record['manuals'].values())
    record['reference_bytes'] = total
    if total > 300 * 1024**2:
        raise RuntimeError(f'References exceed the 300 MB budget: {total}')
    RECORD.write_text(json.dumps(record, indent=2) + '\n')

    provenance = json.loads(PROVENANCE.read_text())
    for path in [*provenance_files, *map(Path, record['trusted_files']), RECORD, Path('/opt/os-packages.txt')]:
        provenance[str(path)] = sha256(path)
    temporary = PROVENANCE.with_suffix('.tmp')
    temporary.write_text(json.dumps(provenance, indent=2) + '\n')
    os.replace(temporary, PROVENANCE)
    for path, digest in provenance.items():
        if sha256(path) != digest:
            raise RuntimeError(f'Task provenance mismatch: {path}')
    print(json.dumps({'reference_bytes': total, 'manuals': list(record['manuals']),
                      'repositories': {n: e['files'] for n, e in record['repositories'].items()}}))


if __name__ == '__main__':
    main()
