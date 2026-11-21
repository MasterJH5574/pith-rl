"""Trusted image build: replace the installed tirx-harness of a sandbox image revision.

For a sandbox-additions.json revision with "base_revision" and "harness" (build_sandbox_image.sh
on top of that base revision's image). Runs inside the writable build container with the harness
checkout mounted read-only at /harness, offline:

1. checks the base: its /opt/sandbox-additions.json revision and /opt/harness-commit.txt;
2. builds the wheel from a copy of the checkout, which must be the pinned commit with no local
   change, the way install_tirx_runtime.sh built the base one (setuptools-scm's version pinned,
   the image's own setuptools, Rust toolchain and offline Cargo registry, copied to scratch so
   /opt/cargo is untouched);
3. checks every wheel file against the commit's Git blob (only the Rust frontend extension and
   its identity are generated), the skills and console entry point unchanged, so /opt/tirx-docs
   and /opt/venv/bin/tirx-harness stay valid, and the wheel name unchanged (direct_url.json and
   /opt/native.lock name it);
4. uninstalls the old files by their RECORD and installs the wheel into /opt/venv, keeping the
   installer's bookkeeping files, then replaces /opt/wheels/<wheel> and /opt/harness-commit.txt;
5. removes the base's prebuilt NumSim cache (its dependency keys depend on the harness; the
   prebuild step rebuilds it) and records the change in /opt/sandbox-additions.json and
   /opt/task-provenance.json.
"""
import base64
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

SPEC = Path('/input/rl/sandbox-additions.json')
SOURCE = Path('/harness')
PYTHON = '/opt/venv/bin/python'
SITE = Path('/opt/venv/lib/python3.12/site-packages')
WHEELS = Path('/opt/wheels')
COMMIT_FILE = Path('/opt/harness-commit.txt')
RECORD = Path('/opt/sandbox-additions.json')
PROVENANCE = Path('/opt/task-provenance.json')
PREBUILT = Path('/opt/tirx-numsim-build')
PACKAGE = 'tirx_harness/'
SKILLS = 'tirx_harness/_skills/'
GENERATED = {'tirx_harness/numsim/_tvm_rust_ext.abi3.so', 'tirx_harness/numsim/_tvm_rust_ext.identity'}
METADATA = {'METADATA', 'WHEEL', 'RECORD', 'entry_points.txt', 'top_level.txt', 'licenses/LICENSE'}
# Written by the installer, not part of the wheel: kept with their bytes.
INSTALLER_FILES = ('INSTALLER', 'direct_url.json', 'REQUESTED', 'uv_cache.json')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256(Path(path).read_bytes())


def git(*args):
    return subprocess.run(['git', '-c', 'safe.directory=*', '-C', str(SOURCE), *args], check=True,
                          capture_output=True).stdout


def blob_id(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def record_hash(data):
    return 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b'=').decode()


def read_record(text):
    return [row for row in csv.reader(io.StringIO(text)) if row]


def build_wheel(harness, scratch):
    head = git('rev-parse', 'HEAD').decode().strip()
    if head != harness['commit']:
        raise RuntimeError(f'/harness is at {head}, the revision pins {harness["commit"]}')
    status = git('status', '--porcelain', '--untracked-files=all', '--ignored').decode()
    if status.strip():
        raise RuntimeError(f'/harness is not a clean checkout:\n{status[:2000]}')
    source, cargo, output = scratch / 'src', scratch / 'cargo', scratch / 'wheel'
    shutil.copytree(SOURCE, source, symlinks=True)
    shutil.copytree('/opt/cargo', cargo, symlinks=True)
    (scratch / 'home').mkdir()
    output.mkdir()
    environment = {
        'PATH': '/opt/venv/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin',
        'HOME': str(scratch / 'home'), 'CARGO_HOME': str(cargo), 'RUSTUP_HOME': '/opt/rustup',
        'CARGO_NET_OFFLINE': 'true', 'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': str(scratch),
        'SETUPTOOLS_SCM_PRETEND_VERSION': harness['version'],
        'GIT_CONFIG_COUNT': '1', 'GIT_CONFIG_KEY_0': 'safe.directory', 'GIT_CONFIG_VALUE_0': '*'}
    log = scratch / 'build.log'
    with log.open('w') as stream:
        built = subprocess.run(
            [PYTHON, '-c', 'import sys; from setuptools import build_meta; print(build_meta.build_wheel(sys.argv[1]))',
             str(output)], cwd=source, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    if built.returncode:
        raise RuntimeError(f'Wheel build failed ({built.returncode}):\n{log.read_text()[-6000:]}')
    [wheel] = output.glob('*.whl')
    return wheel


def check_wheel(wheel, harness, installed):
    """{member: bytes} of the wheel, after checking it against the commit and the installed copy."""
    entries = {}
    for entry in git('ls-tree', '-r', '-z', 'HEAD').split(b'\0'):
        if entry:
            meta, path = entry.split(b'\t', 1)
            mode, _, blob = meta.decode().split()
            entries[path.decode()] = (mode, blob)

    def resolve(path, depth=0):
        """Blob of a tracked path; a tracked symlink (the wheel holds its target's bytes) is followed."""
        mode, blob = entries[path]
        if mode != '120000':
            return blob
        target = os.path.normpath(os.path.join(os.path.dirname(path), git('cat-file', 'blob', blob).decode()))
        if depth > 8 or target not in entries:
            raise RuntimeError(f'Unresolvable tracked symlink: {path}')
        return resolve(target, depth + 1)
    tree = {path: resolve(path) for path in entries}
    dist_info = f'tirx_harness-{harness["version"]}.dist-info/'
    with zipfile.ZipFile(wheel) as archive:
        members = {info.filename: archive.read(info) for info in archive.infolist() if not info.is_dir()}
        modes = {info.filename: (info.external_attr >> 16) & 0o777 for info in archive.infolist()}
    for row in read_record(members[dist_info + 'RECORD'].decode()):
        path, digest, size = row
        if path != dist_info + 'RECORD' and (record_hash(members[path]) != digest or len(members[path]) != int(size)):
            raise RuntimeError(f'Wheel RECORD mismatch: {path}')
    for name, data in members.items():
        if name.startswith(dist_info):
            if name.removeprefix(dist_info) not in METADATA:
                raise RuntimeError(f'Unexpected wheel metadata file: {name}')
        elif not name.startswith(PACKAGE):
            raise RuntimeError(f'Wheel file outside the package: {name}')
        elif name not in GENERATED:
            origin = 'skills/' + name.removeprefix(SKILLS) if name.startswith(SKILLS) else 'tools/src/' + name
            if tree.get(origin) != blob_id(data):
                raise RuntimeError(f'Wheel file differs from {harness["commit"]}:{origin}')
    for name in GENERATED:
        if name not in members:
            raise RuntimeError(f'Wheel lacks {name}')
    # Package files dropped since the base must be gone from the commit too.
    removed = sorted(p for p in installed if p.startswith(PACKAGE) and p not in members)
    for name in removed:
        if 'tools/src/' + name in tree:
            raise RuntimeError(f'Wheel lacks {name}, which the commit has')
    for name in [n for n in installed if n.startswith(SKILLS)] + [n for n in members if n.startswith(SKILLS)]:
        if sha256(members.get(name, b'')) != installed.get(name):
            raise RuntimeError(f'Skill file changed ({name}); /opt/tirx-docs would need a reinstall')
    if sha256(members[dist_info + 'entry_points.txt']) != installed.get(dist_info + 'entry_points.txt'):
        raise RuntimeError('Console entry points changed')
    return members, modes, removed


def main():
    spec = json.loads(SPEC.read_text())
    harness = spec['harness']
    record = json.loads(RECORD.read_text())
    if record['revision'] != spec['base_revision']:
        raise RuntimeError(f'Base image is revision {record["revision"]}, expected {spec["base_revision"]}')
    if COMMIT_FILE.read_text().strip() != harness['base_commit']:
        raise RuntimeError(f'Base harness is {COMMIT_FILE.read_text().strip()}, expected {harness["base_commit"]}')
    [dist] = SITE.glob('tirx_harness-*.dist-info')
    dist_info = dist.name + '/'
    if dist.name != f'tirx_harness-{harness["version"]}.dist-info':
        raise RuntimeError(f'Installed {dist.name}, the revision pins version {harness["version"]}')
    old_rows = read_record((dist / 'RECORD').read_text())
    installed = {}
    for path, _, _ in old_rows:
        target = (SITE / path).resolve()
        if target.is_relative_to(SITE):
            installed[str(target.relative_to(SITE))] = file_sha256(target)
    direct_url = json.loads((dist / 'direct_url.json').read_text())['url']
    wheel_name = direct_url.removeprefix('file://' + str(WHEELS) + '/')

    with tempfile.TemporaryDirectory(prefix='sandbox-harness-', dir='/tmp') as temporary:
        scratch = Path(temporary)
        wheel = build_wheel(harness, scratch)
        if wheel.name != wheel_name:
            raise RuntimeError(f'Built {wheel.name}; the installed one is {wheel_name}')
        members, modes, removed = check_wheel(wheel, harness, installed)

        # Uninstall by RECORD, keeping the installer's own files and the console script's bytes. The
        # only files the RECORD may miss are those and bytecode of package modules (the base build
        # imported the package with bytecode on); the same modules get fresh bytecode below.
        kept = {name: (dist / name).read_bytes() for name in INSTALLER_FILES if (dist / name).exists()}
        listed = {Path(os.path.normpath(SITE / path)) for path, _, _ in old_rows}
        bytecode = []
        for path in sorted([*(SITE / 'tirx_harness').rglob('*'), *dist.rglob('*')]):
            if path.is_dir() or path in listed:
                continue
            relative = path.relative_to(SITE)
            if path.parent == dist and path.name in kept:
                path.unlink()
            elif (path.parent.name == '__pycache__' and path.name.endswith('.cpython-312.pyc')
                  and Path(os.path.normpath(SITE / path.parent.parent / (path.name.split('.')[0] + '.py'))) in listed):
                bytecode.append(str(relative))
                path.unlink()
            else:
                raise RuntimeError(f'Installed file not in the RECORD: {relative}')
        scripts = {}
        for path, _, _ in old_rows:
            target = Path(os.path.normpath(SITE / path))
            if not target.is_relative_to('/opt/venv'):
                raise RuntimeError(f'RECORD entry outside the venv: {path}')
            if not target.is_relative_to(SITE):
                scripts[path] = (target.read_bytes(), target.stat().st_mode & 0o777)
            target.unlink()
        for root in (SITE / 'tirx_harness', dist):
            for directory in sorted((p for p in root.rglob('*') if p.is_dir()), key=lambda p: -len(p.parts)):
                directory.rmdir()  # fails on anything the RECORD did not list
            root.rmdir()

        rows = []
        for name, data in members.items():
            if name == dist_info + 'RECORD':
                continue
            target = SITE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            target.chmod(0o755 if modes[name] & 0o111 else 0o644)
            rows.append([name, record_hash(data), str(len(data))])
        for name, data in kept.items():
            (dist / name).write_bytes(data)
            (dist / name).chmod(0o644)
            rows.append([dist_info + name, record_hash(data), str(len(data))])
        for path, (data, mode) in scripts.items():
            target = Path(os.path.normpath(SITE / path))
            target.write_bytes(data)
            target.chmod(mode)
            rows.append([path, record_hash(data), str(len(data))])
        rows.append([dist_info + 'RECORD', '', ''])
        # Bytecode for the same modules as before (timestamp-based, like the base's), outside the RECORD.
        sources = [str(SITE / Path(p).parent.parent / (Path(p).name.split('.')[0] + '.py')) for p in bytecode]
        bytecode = [p for p, s in zip(bytecode, sources) if Path(s).exists()]
        sources = [s for s in sources if Path(s).exists()]
        subprocess.run([PYTHON, '-I', '-c', 'import py_compile, sys\nfor s in sys.argv[1:]: py_compile.compile(s, doraise=True)',
                        *sources], check=True, env={'PATH': '/usr/bin:/bin'})
        if sorted(str(p.relative_to(SITE)) for p in (SITE / 'tirx_harness').rglob('*.pyc')) != sorted(bytecode):
            raise RuntimeError('Unexpected bytecode after the reinstall')
        text = io.StringIO()
        csv.writer(text, lineterminator='\n').writerows(rows)
        (dist / 'RECORD').write_text(text.getvalue())
        (dist / 'RECORD').chmod(0o644)

        partial = WHEELS / (wheel.name + '.partial')
        shutil.copyfile(wheel, partial)
        partial.chmod(0o644)
        os.replace(partial, WHEELS / wheel.name)
        wheel_sha256 = file_sha256(WHEELS / wheel.name)
        build_log_tail = (scratch / 'build.log').read_text()[-2000:]
    COMMIT_FILE.write_text(harness['commit'] + '\n')

    # Fresh interpreter: the installed package, its ABI, version and frontend identity.
    probe = subprocess.run(
        [PYTHON, '-I', '-c', 'import importlib.metadata as m, json, tirx_harness, tirx_harness.numsim.abi as a; '
         'print(json.dumps({"file": tirx_harness.__file__, "abi": a.NUMSIM_ABI_VERSION, '
         '"version": m.version("tirx-harness")}))'],
        env={'PATH': '/opt/venv/bin:/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1', 'HOME': '/tmp'},
        capture_output=True, text=True, check=True)
    loaded = json.loads(probe.stdout.strip().splitlines()[-1])
    if (not Path(loaded['file']).is_relative_to(SITE) or loaded['abi'] != harness['numsim_abi']
            or loaded['version'] != harness['version']):
        raise RuntimeError(f'Installed harness mismatch: {loaded}')
    for path, digest, size in read_record((dist / 'RECORD').read_text()):
        if digest and record_hash(Path(os.path.normpath(SITE / path)).read_bytes()) != digest:
            raise RuntimeError(f'Installed file differs from RECORD: {path}')
    if f'tirx-harness @ file://{WHEELS}/{wheel_name}' not in Path('/opt/native.lock').read_text().splitlines():
        raise RuntimeError('/opt/native.lock does not name the installed wheel')
    if json.loads(Path('/opt/runtime-versions.json').read_text())['tirx-harness'] != harness['version']:
        raise RuntimeError('/opt/runtime-versions.json disagrees with the harness version')

    # The base's NumSim prebuild was keyed by the old harness; prebuild_numsim_cache.py rebuilds it.
    previous_prebuild = record.pop('numsim_prebuild', None)
    shutil.rmtree(PREBUILT, ignore_errors=True)
    installed_files = {str(Path(os.path.normpath(SITE / path))): file_sha256(Path(os.path.normpath(SITE / path)))
                       for path, _, _ in read_record((dist / 'RECORD').read_text())}
    record['base'] = {'revision': record['revision'], 'built_at': record['built_at'], 'harness_commit': harness['base_commit'],
                      'numsim_prebuild': {k: previous_prebuild[k] for k in ('manifest_sha256', 'dependency_keys')}
                      if previous_prebuild else None}
    record['revision'], record['base_revision'] = spec['revision'], spec['base_revision']
    record['built_at'] = datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds')
    record['harness'] = {
        **harness, 'wheel': str(WHEELS / wheel_name), 'wheel_sha256': wheel_sha256,
        'frontend_identity': members['tirx_harness/numsim/_tvm_rust_ext.identity'].decode().strip(),
        'installed': installed_files, 'removed': [str(SITE / p) for p in removed],
        'bytecode': {str(SITE / p): file_sha256(SITE / p) for p in bytecode}}
    RECORD.write_text(json.dumps(record, indent=2) + '\n')
    provenance = json.loads(PROVENANCE.read_text())
    provenance.pop(str(PREBUILT / 'manifest.json'), None)
    for path in (COMMIT_FILE, WHEELS / wheel_name, dist / 'RECORD', RECORD):  # RECORD pins the installed files
        provenance[str(path)] = file_sha256(path)
    temporary = PROVENANCE.with_suffix('.tmp')
    temporary.write_text(json.dumps(provenance, indent=2) + '\n')
    os.replace(temporary, PROVENANCE)
    for path, digest in provenance.items():
        if file_sha256(path) != digest:
            raise RuntimeError(f'Task provenance mismatch: {path}')
    print(build_log_tail.splitlines()[-1] if build_log_tail else '')
    print(json.dumps({'harness': harness['commit'], 'wheel_sha256': wheel_sha256, 'loaded': loaded,
                      'files': len(installed_files), 'removed': removed,
                      'frontend_identity': record['harness']['frontend_identity']}))


if __name__ == '__main__':
    main()
