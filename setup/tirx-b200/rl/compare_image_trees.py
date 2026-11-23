"""Package-list and file-tree diff of two extracted task images (base vs candidate revision).

Every path is compared by type, permission bits, size, content SHA-256 and symlink target
(ownership and mtimes are extraction artifacts). Differences are classified against the
additions record (/opt/sandbox-additions.json in the candidate): files owned by newly installed
packages, the pinned references, the removed paths, and the package-database and bookkeeping
files an install necessarily rewrites. Anything else is unexpected and fails the comparison.
A revision that replaces the harness (install_sandbox_harness.py) may also change exactly the files
its record lists, with the recorded bytes, and the prebuilt NumSim cache it rebuilds.
The task registry (install_task_registry.py) may add exactly the files its plan lists for this
checkout, with this checkout's bytes, and the /opt/tirx-tasks directory.
usage: compare_image_trees.py BASE_ROOT CANDIDATE_ROOT OUTPUT_DIR
"""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from install_task_registry import plan as registry_plan  # noqa: E402

# Rewritten by any dpkg/apt transaction, ldconfig trigger or update-alternatives call.
BOOKKEEPING = ('var/lib/dpkg/', 'var/log/', 'var/cache/debconf/', 'etc/ld.so.cache', 'var/cache/ldconfig/',
               'etc/alternatives/',
               'var/lib/apt/extended_states')
# Records the additions step itself regenerates.
RECORDS = ('opt/task-provenance.json', 'opt/os-packages.txt', 'opt/sandbox-additions.json')


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def scan(root):
    entries, files = {}, []
    for directory, subdirectories, names in os.walk(root):
        for name in subdirectories + names:
            path = os.path.join(directory, name)
            relative = os.path.relpath(path, root)
            info = os.lstat(path)
            mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISLNK(info.st_mode):
                entries[relative] = ('l', mode, os.readlink(path))
            elif stat.S_ISDIR(info.st_mode):
                entries[relative] = ('d', mode, None)
            elif stat.S_ISREG(info.st_mode):
                entries[relative] = ('f', mode, info.st_size)
                files.append(relative)
            else:
                entries[relative] = ('o', mode, stat.S_IFMT(info.st_mode))
    with ProcessPoolExecutor(max_workers=int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))) as pool:
        digests = pool.map(file_hash, [os.path.join(root, f) for f in files], chunksize=256)
        for relative, digest in zip(files, digests):
            kind, mode, size = entries[relative]
            entries[relative] = (kind, mode, f'{size}:{digest}')
    return entries


def packages(root):
    result, current = {}, {}
    for line in (Path(root) / 'var/lib/dpkg/status').read_text().splitlines() + ['']:
        if not line:
            if current:
                result[f"{current['Package']}:{current.get('Architecture', '')}"] = (current.get('Version'), current.get('Status'))
            current = {}
        elif not line.startswith(' ') and ':' in line:
            key, value = line.split(':', 1)
            current[key] = value.strip()
    return result


def owned_files(root, names):
    owned = set()
    for name in names:
        package, architecture = name.split(':')
        for candidate in (f'{package}:{architecture}.list', f'{package}.list'):
            listing = Path(root) / 'var/lib/dpkg/info' / candidate
            if listing.exists():
                owned.update(line.lstrip('/') for line in listing.read_text().splitlines() if line not in ('/.', ''))
                break
        else:
            raise RuntimeError(f'No file list for new package {name}')
    return owned


def main():
    base, candidate, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    output.mkdir(parents=True, exist_ok=True)
    old_packages, new_packages = packages(base), packages(candidate)
    package_diff = {
        'added': {k: v[0] for k, v in sorted(new_packages.items()) if k not in old_packages},
        'removed': sorted(set(old_packages) - set(new_packages)),
        'changed': {k: [old_packages[k], new_packages[k]] for k in sorted(old_packages)
                    if k in new_packages and old_packages[k] != new_packages[k]}}
    record = json.loads((candidate / 'opt/sandbox-additions.json').read_text())
    removed_roots = [p.lstrip('/') for p in record['removed']]
    reference_roots = [str(Path(m['path']).relative_to('/')) for m in record['manuals'].values()]
    for entry in record['repositories'].values():
        destination = Path(entry['destination']).relative_to('/')
        if entry['url'].endswith('/tirx-kernels.git'):
            reference_roots += [str(destination / p) for p in entry['manifest']]
        else:
            reference_roots.append(str(destination))
    owned = owned_files(candidate, package_diff['added'])
    # The NumSim dependency builds baked in by prebuild_numsim_cache.py (pinned by task provenance).
    prebuilt = [p.lstrip('/') for p in [record.get('numsim_prebuild', {}).get('path')] if p]
    # A layered revision rebuilds the prebuild its base already had: any change there (pinned by provenance).
    prebuilt_changes = ('added', 'modified', 'removed') if 'base_revision' in record else ('added',)
    # A replaced harness: the installed files, their bytecode, the wheel and the commit file, only with
    # the recorded bytes, and only the recorded removals (with their bytecode).
    harness = record.get('harness', {})
    harness_files = {p.lstrip('/'): d for p, d in {**harness.get('installed', {}), **harness.get('bytecode', {})}.items()}
    if harness:
        harness_files['opt/harness-commit.txt'] = hashlib.sha256((harness['commit'] + '\n').encode()).hexdigest()
        harness_files[harness['wheel'].lstrip('/')] = harness['wheel_sha256']
    harness_removed = {p.lstrip('/') for p in harness.get('removed', [])}

    def removed_bytecode(path):
        parent, _, name = path.rpartition('/__pycache__/')
        return bool(parent) and name.endswith('.pyc') and f"{parent}/{name.split('.')[0]}.py" in harness_removed
    # Trusted harness files replaced from the checkout: only these paths, only with the recorded bytes.
    trusted = {p.lstrip('/'): e['sha256'] for p, e in record.get('trusted_files', {}).items()}

    # Task registry files from this checkout's setup/tirx-b200: only these paths, only these bytes.
    registry = {relative: hashlib.sha256(source.read_bytes()).hexdigest()
                for relative, source in registry_plan(Path(__file__).resolve().parents[1]).items()}

    old, new = scan(base), scan(candidate)
    under = lambda path, roots: any(path == r or path.startswith(r.rstrip('/') + '/') for r in roots)

    def classify(path, change):
        if change == 'removed' and under(path, removed_roots):
            return 'removed-driver'
        if change != 'removed' and under(path, reference_roots):
            return 'references'
        if change == 'modified' and path in trusted and new[path][0] == 'f' and new[path][2].endswith(':' + trusted[path]):
            return 'trusted-gate'
        if (change != 'removed' and path in registry and new[path][0] == 'f'
                and new[path][2].endswith(':' + registry[path])):
            return 'task-registry'
        if change == 'added' and path == 'opt/tirx-tasks' and new[path][0] == 'd':
            return 'task-registry'
        if change in prebuilt_changes and under(path, prebuilt):
            return 'numsim-prebuild'
        if (change != 'removed' and path in harness_files and new[path][0] == 'f'
                and new[path][2].endswith(':' + harness_files[path])):
            return 'harness'
        if change == 'removed' and (path in harness_removed or removed_bytecode(path)):
            return 'harness'
        if change != 'removed' and path in owned:
            return 'new-packages'
        if path in RECORDS:
            return 'records'
        if under(path, [b.rstrip('/') for b in BOOKKEEPING]):
            return 'package-bookkeeping'
        if change == 'added' and new[path][0] == 'l' and new[path][2].startswith('/etc/alternatives/'):
            return 'package-bookkeeping'
        return 'UNEXPECTED'

    differences = []
    for path in sorted(old.keys() | new.keys()):
        if path not in new:
            change = 'removed'
        elif path not in old:
            change = 'added'
        elif old[path] == new[path]:
            continue
        elif old[path][0] == new[path][0] == 'd' and old[path][1] == new[path][1]:
            continue
        else:
            change = 'modified'
        differences.append({'path': '/' + path, 'change': change, 'class': classify(path, change),
                            'old': old.get(path), 'new': new.get(path)})
    summary = {}
    for item in differences:
        key = f"{item['class']}/{item['change']}"
        summary[key] = summary.get(key, 0) + 1
    unexpected = [d for d in differences if d['class'] == 'UNEXPECTED']
    passed = not unexpected and not package_diff['removed'] and not package_diff['changed']
    unchanged = sum(1 for path in old if path in new and old[path] == new[path])
    report = {'passed': passed, 'base': str(base), 'candidate': str(candidate),
              'base_entries': len(old), 'candidate_entries': len(new), 'unchanged_entries': unchanged,
              'packages': {'base': len(old_packages), 'candidate': len(new_packages), **package_diff},
              'summary': dict(sorted(summary.items())), 'unexpected': unexpected}
    (output / 'diff-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    with (output / 'diff-full.jsonl').open('w') as stream:
        for item in differences:
            stream.write(json.dumps(item) + '\n')
    print(json.dumps({k: report[k] for k in ('passed', 'base_entries', 'candidate_entries', 'unchanged_entries', 'summary')}
                     | {'packages_added': list(package_diff['added']), 'packages_changed': package_diff['changed'],
                        'packages_removed': package_diff['removed'], 'unexpected': [d['path'] for d in unexpected][:50]}, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
