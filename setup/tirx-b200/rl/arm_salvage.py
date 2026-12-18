#!/usr/bin/env python3
"""Salvage of a rollout-only arm run (one group of twenty siblings) that a kill cut short.

An arm run is keyed by its dispatcher name. Its parts are the steps that ran it: the first, and one
more each time a kill (preemption, the allocation's time limit) made the dispatcher requeue it. On
shared storage, <root>/<name>/ holds

  parts/<job.step>.json           the part's plan: siblings it runs, episodes it carries, identity
  parts/<job.step>.end.json       how it ended: exit status, SIGTERM time, first interrupted episode
  parts/<job.step>.heartbeat      touched by every collect while the part runs
  episodes/<job.step>/<ep>.tar.gz each fully finished episode's directory, copied as it finishes
  episodes/<job.step>/<ep>.json   its record, written last: the copy is complete once this exists
  views/<results dir name>/       the run's twenty episodes as one run directory, for the reports

An episode counts only when it fully finished: generate returned it (no tirx_interrupted), graded
(completed or truncated with a reward, so its final rechecks ran) or deliberately left ungraded
(tirx_excluded). It must also have finished before the part began to stop: an episode that ended in
the minute before the part's SIGTERM, or after its first interrupted sibling, may have ended because
of the stop (a killed sandbox reads as an infrastructure failure), so it is run again. A part that
was killed hard (no end record) stops at its last heartbeat. Everything else is run again from
scratch; nothing is resumed or graded partially.

A requeued part carries the previous part's carried and finished episodes and runs only the rest
(20 - carried) when its identity (arm, task, config, executor, task runtime, prompt rows, the
checkout's code) equals the previous part's; otherwise it starts over. The final part's carried and
finished episodes are the run.

usage (stdlib only; python3 on the GPU node and on cpuonly):
  arm_salvage.py plan    --salvage S --part P --label L --results DIR --output OUT --identity-* ...
  arm_salvage.py collect --salvage S --part P --output OUT
  arm_salvage.py end     --salvage S --part P --output OUT --status N [--term-at T]
  arm_salvage.py view    --part-dir RESULTS --out VIEW
  arm_salvage.py status  --salvage S
  arm_salvage.py prune   --salvage S
  arm_salvage.py checkout --source CHECKOUT --root DIR --module partial_group.py
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time

SIBLINGS = 20
# An episode that ended this close before its part began to stop is run again.
STOP_MARGIN_SECONDS = 60
# A part without an end record whose heartbeat (every collect, each minute) is younger than this may
# still be running; a new part waits for it to go stale.
LIVE_SECONDS = 180
EPISODE_RE = re.compile(r'^group-0-episode-(\d+)$')
NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._+-]*$')
# Directories of the salvage root that are not runs.
RESERVED = ('bin', 'checkouts', 'deploy')
# Files of the checkout that run an episode; the salvage additions are left out, so a checkout and its
# copy with them have the same identity.
CODE_DIRS = ('examples/tirx_agent', 'slime', 'slime_plugins', 'setup/tirx-b200/rl')
CODE_FILES = ('train.py',)
NOT_CODE = ('examples/tirx_agent/partial_group.py', 'examples/tirx_agent/test_partial_group.py',
            'setup/tirx-b200/rl/arm_salvage.py', 'setup/tirx-b200/rl/test_arm_salvage.py')


def write_json(path, value):
    """Write atomically: a reader sees the old file, the new one, or none, never a torn one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name + '.')
    os.fchmod(fd, 0o664)  # mkstemp's 0600 would hide the record from the group's readers
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
    os.replace(temporary, path)


def read_json(path):
    with open(path) as stream:
        return json.load(stream)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def finished(episode):
    """(True, 'graded' | 'ungraded') for a fully finished episode record, else (False, why)."""
    if not isinstance(episode, dict) or not isinstance(episode.get('metadata'), dict):
        return False, 'not an episode record'
    metadata = episode['metadata']
    if metadata.get('tirx_interrupted'):
        return False, 'interrupted'
    if metadata.get('tirx_excluded'):
        return True, 'ungraded'
    if episode.get('status') in ('completed', 'truncated') and episode.get('reward') is not None:
        return True, 'graded'
    return False, f'status {episode.get("status")} reward {episode.get("reward")}'


def episode_dirs(output):
    """This part's episode directories (output/train/group-0-episode-<i>), by index."""
    train = Path(output) / 'train'
    found = [(int(m.group(1)), d) for d in (train.iterdir() if train.is_dir() else ())
             if (m := EPISODE_RE.match(d.name)) and d.is_dir()]
    return [d for _, d in sorted(found)]


class Salvage:
    def __init__(self, root):
        self.root = Path(root)
        if not NAME_RE.match(self.root.name) or self.root.name in RESERVED:
            raise ValueError(f'Not a run name: {self.root.name!r}')

    def part_file(self, part, suffix='.json'):
        return self.root / 'parts' / f'{part}{suffix}'

    def parts(self):
        """Every part's plan, in the order they started."""
        directory = self.root / 'parts'
        plans = [read_json(p) for p in directory.glob('*.json') if not p.name.endswith('.end.json')] \
            if directory.is_dir() else []
        return sorted(plans, key=lambda plan: (plan['started'], plan['part']))

    def end(self, part):
        path = self.part_file(part, '.end.json')
        return read_json(path) if path.exists() else None

    def heartbeat(self, part):
        """The node's clock at the part's last collect (the file's mtime would be the server's)."""
        path = self.part_file(part, '.heartbeat')
        try:
            return read_json(path)['at']
        except (OSError, ValueError, KeyError):
            return None

    def beat(self, part):
        write_json(self.part_file(part, '.heartbeat'), {'at': time.time()})

    def cutoff(self, plan):
        """Episodes of this part count only if they finished before this time (None: all count)."""
        end = self.end(plan['part'])
        if end is None:
            # Killed hard (SIGKILL, node loss): its last sign of life, else its start.
            last = self.heartbeat(plan['part']) or plan['started']
            return last - STOP_MARGIN_SECONDS
        stops = [t for t in (end.get('term_at'), end.get('stop_at')) if t is not None]
        return min(stops) - STOP_MARGIN_SECONDS if stops else None

    def records(self, part):
        directory = self.root / 'episodes' / part
        found = []
        for path in directory.glob('*.json') if directory.is_dir() else ():
            if EPISODE_RE.match(path.stem):
                found.append(read_json(path))
        return sorted(found, key=lambda r: int(EPISODE_RE.match(r['episode']).group(1)))

    def finished_records(self, plan):
        cutoff = self.cutoff(plan)
        return [r for r in self.records(plan['part']) if cutoff is None or r['episode_mtime'] < cutoff]

    def live(self, plan, now=None):
        if self.end(plan['part']) is not None:
            return False
        beat = self.heartbeat(plan['part']) or plan['started']
        return (now or time.time()) - beat < LIVE_SECONDS

    def episodes(self, plan):
        """The run as of this part: its carried episodes, then its own finished ones."""
        own = [{'part': plan['part'], 'episode': r['episode']} for r in self.finished_records(plan)]
        return list(plan['carried']) + own


def tree_entries(root):
    """Every file and symlink under root, without following symlinked directories or entering
    __pycache__."""
    for directory, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for name in files + [d for d in dirs if os.path.islink(os.path.join(directory, d))]:
            yield Path(directory) / name


def code_identity(checkout):
    digest = hashlib.sha256()
    checkout = Path(checkout)
    files = [checkout / f for f in CODE_FILES if (checkout / f).is_file()]
    for top in CODE_DIRS:
        files += [p for p in tree_entries(checkout / top)
                  if p.suffix in ('.py', '.sh', '.json') and p.is_file() and not p.is_symlink()]
    for path in sorted(files):
        relative = path.relative_to(checkout).as_posix()
        if relative in NOT_CODE:
            continue
        digest.update(relative.encode() + b'\0' + sha256_file(path).encode() + b'\n')
    return digest.hexdigest()


def identity(args):
    return {'arm': args.arm, 'task': args.task, 'image': args.image, 'extra': args.extra,
            'config_sha256': sha256_file(args.config), 'executor_sha256': sha256_file(args.executor),
            'task_runtime_sha256': sha256_file(args.task_runtime),
            'prompt_data_sha256': sha256_file(args.prompt_data), 'code_sha256': code_identity(args.checkout)}


def plan(args):
    salvage = Salvage(args.salvage)
    if salvage.part_file(args.part).exists():
        raise SystemExit(f'Part {args.part} was planned already')
    mine = identity(args)
    previous = salvage.parts()
    latest = previous[-1] if previous else None
    carried, why = [], 'first part'
    if latest is not None:
        # A part killed hard has no end record; give its heartbeat time to go stale.
        waited = 0
        while salvage.live(latest) and waited <= LIVE_SECONDS + 60:
            time.sleep(30)
            waited += 30
        if salvage.live(latest):
            print(f'Part {latest["part"]} of {salvage.root.name} is still running '
                  f'(no end record, heartbeat within {LIVE_SECONDS} s); not starting another', file=sys.stderr)
            return 3
        changed = sorted(k for k in mine if latest['identity'].get(k) != mine[k])
        if changed:
            why = f'identity differs from part {latest["part"]} in {", ".join(changed)}: starting over'
        else:
            carried = salvage.episodes(latest)
            why = f'carries {len(carried)} finished episodes through part {latest["part"]}'
    if len(carried) > args.siblings:
        raise SystemExit(f'{len(carried)} carried episodes exceed the {args.siblings} siblings')
    siblings = args.siblings - len(carried)
    if 0 < siblings < args.siblings and not args.can_partial:
        carried, siblings, why = [], args.siblings, why + '; this checkout cannot run a partial group: starting over'
    record = {'part': args.part, 'run_name': salvage.root.name, 'salvage': str(salvage.root), 'label': args.label,
              'results': args.results, 'node': socket.gethostname(), 'started': time.time(),
              'group_siblings': args.siblings, 'siblings': siblings, 'carried': carried, 'why': why,
              'identity': mine}
    write_json(salvage.part_file(args.part), record)
    salvage.beat(args.part)
    if args.output:
        write_json(Path(args.output) / 'salvage.json', record)
    print(f'salvage {salvage.root.name}: part {args.part} runs {siblings} of {args.siblings} siblings; {why}',
          file=sys.stderr)
    print(siblings)
    return 0


def collect(args):
    """Copy this part's newly finished episodes to the salvage directory (idempotent)."""
    salvage = Salvage(args.salvage)
    salvage.beat(args.part)
    plan_record = read_json(salvage.part_file(args.part))
    cutoff = salvage.cutoff(plan_record) if salvage.end(args.part) else None
    target = salvage.root / 'episodes' / args.part
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for directory in episode_dirs(args.output):
        record_path = target / f'{directory.name}.json'
        source = directory / 'episode.json'
        if record_path.exists() or not source.is_file():
            continue
        mtime = source.stat().st_mtime
        if cutoff is not None and mtime >= cutoff:
            continue
        try:
            episode = read_json(source)
        except (OSError, ValueError):
            continue  # generate writes episode.json atomically; a failed read is tried again next time
        ok, kind = finished(episode)
        if not ok:
            continue
        archive = target / f'{directory.name}.tar.gz'
        temporary = target / f'.{directory.name}.tar.gz.{os.getpid()}'
        try:
            subprocess.run(['tar', '-C', str(directory.parent), '-czf', str(temporary), directory.name],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            os.replace(temporary, archive)
        except (OSError, subprocess.CalledProcessError) as error:
            temporary.unlink(missing_ok=True)
            print(f'salvage: could not copy {directory} ({error}); retrying later', file=sys.stderr)
            continue
        metadata = episode['metadata']
        score = metadata.get('tirx_performance_score') or {}
        write_json(record_path, {
            'part': args.part, 'episode': directory.name, 'kind': kind, 'episode_mtime': mtime,
            'episode_sha256': sha256_file(source), 'episode_bytes': source.stat().st_size,
            'archive_sha256': sha256_file(archive), 'collected_at': time.time(),
            'status': episode.get('status'), 'reward': episode.get('reward'),
            'termination': metadata.get('tirx_termination'), 'failure_kind': score.get('failure_kind'),
            'real_seconds': (metadata.get('tirx_episode_clock') or {}).get('real_seconds')})
        copied += 1
    if copied:
        print(f'salvage: copied {copied} finished episode(s) of part {args.part}', file=sys.stderr)
    return 0


def end(args):
    """Record how the part ended, before its last collect: the stop bounds the episodes that count."""
    salvage = Salvage(args.salvage)
    interrupted = []
    # On SIGTERM the stop is known and the kill wait is short: no reading of twenty large records then.
    for directory in episode_dirs(args.output) if args.output and args.term_at is None else ():
        source = directory / 'episode.json'
        try:
            if not finished(read_json(source))[0]:
                interrupted.append(source.stat().st_mtime)
        except (OSError, ValueError):
            continue
    previous = salvage.end(args.part) or {}
    record = {'part': args.part, 'status': args.status, 'ended_at': time.time(),
              'term_at': args.term_at if args.term_at is not None else previous.get('term_at'),
              'stop_at': min(interrupted) if interrupted else previous.get('stop_at')}
    write_json(salvage.part_file(args.part, '.end.json'), record)
    return 0


def locate(salvage, plans, entry):
    """The episode directory of a run entry: the published copy when it is the salvaged one, else the
    salvage copy, unpacked under extracted/ once."""
    part, episode = entry['part'], entry['episode']
    record = read_json(salvage.root / 'episodes' / part / f'{episode}.json')
    results = plans.get(part, {}).get('results')
    published = Path(results) / 'train' / episode if results else None
    if published and (published / 'episode.json').is_file() and \
            (published / 'episode.json').stat().st_size == record['episode_bytes'] and \
            sha256_file(published / 'episode.json') == record['episode_sha256']:
        return published, 'published', record
    unpacked = salvage.root / 'extracted' / part
    if not (unpacked / episode / 'episode.json').is_file():
        unpacked.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=unpacked, prefix=f'.{episode}.'))
        subprocess.run(['tar', '-C', str(staging), '-xzf', str(salvage.root / 'episodes' / part / f'{episode}.tar.gz')],
                       check=True)
        os.replace(staging / episode, unpacked / episode)
        staging.rmdir()
    return unpacked / episode, 'salvage', record


def view(args):
    """The run of a final part's results directory as one run directory of numbered episodes, with
    salvage-manifest.json naming where each came from; a symlink per episode, nothing copied."""
    part_dir = Path(args.part_dir)
    final = read_json(part_dir / 'salvage.json')
    salvage = Salvage(final['salvage'])
    plans = {p['part']: p for p in salvage.parts()}
    final = plans[final['part']]
    entries = salvage.episodes(final)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=out.parent, prefix=f'.{out.name}.'))
    slots = []
    for slot, entry in enumerate(entries):
        path, source, record = locate(salvage, plans, entry)
        plan_record = plans[entry['part']]
        end_record = salvage.end(entry['part']) or {}
        (staging / 'train').mkdir(exist_ok=True)
        os.symlink(path, staging / 'train' / f'group-0-episode-{slot}')
        slots.append({'slot': slot, 'part': entry['part'], 'episode': entry['episode'], 'source': source,
                      'path': str(path), 'kind': record['kind'], 'reward': record['reward'],
                      'part_siblings': plan_record['siblings'], 'part_label': plan_record['label'],
                      'part_results': plan_record['results'], 'part_status': end_record.get('status')})
    parts = []
    for part in dict.fromkeys(s['part'] for s in slots):
        plan_record, end_record = plans[part], salvage.end(part) or {}
        parts.append({'part': part, 'siblings': plan_record['siblings'], 'carried': len(plan_record['carried']),
                      'episodes_in_run': sum(1 for s in slots if s['part'] == part), 'node': plan_record['node'],
                      'started': plan_record['started'], 'status': end_record.get('status'),
                      'term_at': end_record.get('term_at'), 'results': plan_record['results'],
                      'why': plan_record['why']})
    manifest = {'run_name': salvage.root.name, 'final_part': final['part'], 'group_siblings': final['group_siblings'],
                'episodes': len(slots), 'complete': len(slots) == final['group_siblings'], 'parts': parts,
                'slots': slots}
    write_json(staging / 'salvage-manifest.json', manifest)
    if out.exists():
        shutil.rmtree(out)
    os.replace(staging, out)
    print(f'{salvage.root.name}: {len(slots)}/{final["group_siblings"]} episodes from '
          + ', '.join(f'{p["part"]} ({p["episodes_in_run"]})' for p in parts))
    return 0


def status(args):
    salvage = Salvage(args.salvage)
    for plan_record in salvage.parts():
        end_record = salvage.end(plan_record['part'])
        own = salvage.finished_records(plan_record)
        print(f'{plan_record["part"]} {plan_record["label"]} ran {plan_record["siblings"]} carried '
              f'{len(plan_record["carried"])} finished {len(own)} (copied {len(salvage.records(plan_record["part"]))}) '
              f'end={end_record and end_record["status"]} live={salvage.live(plan_record)}: {plan_record["why"]}')
    return 0


def prune(args):
    """Drop the archives of a complete run whose episodes are in their parts' published directories."""
    salvage = Salvage(args.salvage)
    plans = {p['part']: p for p in salvage.parts()}
    if not plans:
        return 0
    final = list(plans.values())[-1]
    entries = salvage.episodes(final)
    if len(entries) != final['group_siblings'] or salvage.live(final) or salvage.end(final['part']) is None:
        print(f'{salvage.root.name}: not complete; nothing pruned')
        return 0
    removed = 0
    for entry in entries:
        path, source, _ = locate(salvage, plans, entry)
        archive = salvage.root / 'episodes' / entry['part'] / f'{entry["episode"]}.tar.gz'
        if source == 'published' and archive.exists():
            # The record stays, so the episode still counts; locate() then needs the published copy.
            record_path = archive.parent / f'{entry["episode"]}.json'
            write_json(record_path, {**read_json(record_path), 'archive_pruned_for': str(path)})
            archive.unlink()
            removed += 1
    print(f'{salvage.root.name}: pruned {removed} archive(s) held in published directories')
    return 0


def checkout(args):
    """A copy of a checkout without examples/tirx_agent/partial_group.py, plus that one file, for the
    partial parts of its arms (live checkouts are never changed). Every file of the source tree is
    verified equal in the copy; workspace/ entries are links to the source's, rollout-bench included,
    so results land where the arm's always do. Built once per source and code identity; prints its path."""
    source = Path(args.source).resolve()
    module = Path(args.module)
    if (source / 'examples/tirx_agent/partial_group.py').exists():
        print(source)
        return 0
    key = f'{source.name}-{hashlib.sha256(str(source).encode()).hexdigest()[:8]}-{code_identity(source)[:12]}'
    root = Path(args.root)
    target = root / key
    if (target / '.salvage-checkout.json').is_file():
        print(target)
        return 0
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=root, prefix=f'.{key}.'))
    tree = staging / 'tree'
    try:
        shutil.copytree(source, tree, symlinks=True,
                        ignore=lambda d, names: [n for n in names if n == '__pycache__'
                                                 or (Path(d) == source and n == 'workspace')])
        workspace = source / 'workspace'
        if workspace.is_symlink() or not workspace.is_dir():
            os.symlink(os.readlink(workspace) if workspace.is_symlink() else workspace, tree / 'workspace')
        else:
            (tree / 'workspace').mkdir()
            for entry in workspace.iterdir():
                link = os.readlink(entry) if entry.is_symlink() else str(entry)
                os.symlink(link, tree / 'workspace' / entry.name)
        shutil.copyfile(module, tree / 'examples/tirx_agent/partial_group.py')
        differ = []
        for path in (p for top in source.iterdir() if top.name not in ('workspace', '__pycache__')
                     for p in (tree_entries(top) if top.is_dir() and not top.is_symlink() else [top])):
            relative = path.relative_to(source)
            copy = tree / relative
            if path.is_symlink():
                if not copy.is_symlink() or os.readlink(copy) != os.readlink(path):
                    differ.append(str(relative))
            elif path.is_file() and (copy.is_symlink() or not copy.is_file() or sha256_file(copy) != sha256_file(path)):
                differ.append(str(relative))
        if differ or code_identity(tree) != code_identity(source):
            raise SystemExit(f'Copy of {source} differs: {differ[:5]}')
        write_json(tree / '.salvage-checkout.json', {'source': str(source), 'module_sha256': sha256_file(module),
                                                     'code_sha256': code_identity(source), 'created': time.time()})
        try:
            os.rename(tree, target)
        except OSError:
            if not (target / '.salvage-checkout.json').is_file():  # not another step's finished copy
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(target)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('plan')
    p.add_argument('--salvage', required=True)
    p.add_argument('--part', required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--results', required=True)
    p.add_argument('--output')
    p.add_argument('--siblings', type=int, default=SIBLINGS)
    p.add_argument('--can-partial', type=int, choices=(0, 1), required=True)
    for name in ('arm', 'task', 'image', 'config', 'executor', 'task-runtime', 'prompt-data', 'checkout'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--extra', default='')
    p = commands.add_parser('collect')
    for name in ('salvage', 'part', 'output'):
        p.add_argument('--' + name, required=True)
    p = commands.add_parser('end')
    for name in ('salvage', 'part'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--output')
    p.add_argument('--status', type=int, required=True)
    p.add_argument('--term-at', type=float)
    p = commands.add_parser('view')
    p.add_argument('--part-dir', required=True)
    p.add_argument('--out', required=True)
    for name in ('status', 'prune'):
        commands.add_parser(name).add_argument('--salvage', required=True)
    p = commands.add_parser('checkout')
    for name in ('source', 'root', 'module'):
        p.add_argument('--' + name, required=True)
    args = parser.parse_args(argv)
    return {'plan': plan, 'collect': collect, 'end': end, 'view': view, 'status': status, 'prune': prune,
            'checkout': checkout}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
