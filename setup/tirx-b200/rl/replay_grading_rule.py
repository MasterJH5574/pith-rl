"""Recorded episodes under the grading rule of score v7 and the present one (performance_reward.no_incumbent_score).

Both grade an episode with a correct kernel on its fastest. Without one, v7 gave -1 when any kernel had
failed with a verdict; the present rule gives -1 only when every kernel did, or when kernel.py ended
missing or unusable. (v8 looked at the last kernel alone.) Reads records only, sends nothing,
and prints every episode whose outcome changes. Verdicts are read with today's failure kinds, so an
episode another change since its run already grades differently (a failed recheck, a kind that is no longer a
verdict) is listed apart.

A run that was killed and requeued has its episodes in several directories: each part's, and the salvage views
(arm_salvage.py: ROOT/<run>/views/<part>/train, a link per episode). Directories that share an episode are
one run, and its group is the one of them with the most finished episodes, copies included. What a salvage
directory under a ROOT records and no directory read held is read from its archive, those of a run as one
group; an archive that is gone or broken is listed as not covered.

usage: replay_grading_rule.py ROOT... [--json FILE] [--jobs N]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.performance_reward import failure_credit, no_incumbent_score  # noqa: E402
from examples.tirx_agent.training import MAX_UNGRADED_PER_GROUP  # noqa: E402

EPISODE = re.compile(r'group-(\d+)-episode-(\d+)$')
# Large trees that hold no episodes.
SKIPPED = {'.git', 'site-packages', 'node_modules', 'rootfs', 'sandboxes', 'controller-venv'}
# Exclusions no grading rule decides.
OTHER_CAUSES = {'sandbox_infrastructure', 'inference_rejected', 'wait_cap_no_candidate'}


def episode_files(roots):
    """Every ROOT/**/train/group-G-episode-I/episode.json, through a view's links to episodes; episode
    directories are not searched further, nor other linked directories."""
    for root in roots:
        for directory, names, others in os.walk(root):  # a link to nothing is among the others
            if Path(directory).name == 'train':
                yield from (Path(directory) / name / 'episode.json' for name in sorted(names + others)
                           if EPISODE.match(name))
                names[:] = [name for name in names if not EPISODE.match(name)]
            names[:] = sorted(name for name in names if name not in SKIPPED)


def salvage_records(roots):
    """[(the record of an episode salvaged under the roots, its archive)]: arm_salvage.py's
    <run>/episodes/<part>/<episode>.json, which exists once the copy is complete, beside its .tar.gz."""
    for root in roots:
        for pattern in ('episodes/*/*.json', '*/episodes/*/*.json'):  # a run's directory, or the root of all runs
            for path in sorted(Path(root).glob(pattern)):
                if EPISODE.match(path.stem):
                    yield json.loads(path.read_text()), path.with_suffix('.tar.gz')


def last_change(meta):
    """The record of the last call that may have changed kernel.py; {} without one."""
    for event in reversed(meta.get('tirx_events') or []):
        for call in reversed([event, *event.get('parallel_calls', [])]):
            action = call.get('action') or {}
            refused = '\0' in str((action.get('arguments') or {}).get('command'))  # never ran
            if 'artifact_sha256' in call or action.get('name') in ('run_command', 'edit_file') and not refused:
                return call
    return {}


def final_digest(meta, stub=None):
    """The sha256 of kernel.py at the episode's end as its record shows it: the finalizer's own evaluation,
    else the bytes after the last call that may have changed the file. None when that call left no readable
    file, or the untouched stub (core.finalize)."""
    if meta.get('tirx_terminal_evaluation'):
        return meta['tirx_candidates'][-1]['sha256']
    if meta.get('tirx_terminal_artifact_error'):
        return None
    digest = last_change(meta).get('artifact_sha256')
    return None if digest == stub else digest


def final_unclear(meta):
    """Whether the record cannot tell which kernel.py the episode left: the file was not read after the last
    call that may have changed it (the real-time cap cut the call, or the read failed), nor evaluated at the end."""
    call = last_change(meta)
    return bool('artifact_sha256' not in call and ('wait_cap' in call or 'artifact_error' in call)
                and not meta.get('tirx_terminal_evaluation') and not meta.get('tirx_terminal_artifact_error'))


def v7_reward(candidates):
    """no_incumbent_score of v7: -1 when any candidate failed with a verdict, or there is none."""
    return None if candidates and all(failure_credit(c['report']) is None for c in candidates) else -1.


def named(reward, correct=False):
    return 'reward' if correct else 'ungraded' if reward is None else '-1' if reward == -1 else 'reward'


def describe(candidates, final, artifact_error=None):
    shown = [f"{c['id']}:" + ('correct' if c['report'].get('correct') else
                              c['report'].get('failure_kind') or 'no kind')
             + ('' if c['report'].get('correct') or failure_credit(c['report']) == -1 else '?') for c in candidates]
    restored = [c['id'] for c in candidates if c['sha256'] == final]
    note = f' (kernel.py ends as {restored[-1]})' if restored and restored[-1] != candidates[-1]['id'] else ''
    note += f' (final kernel.py: {artifact_error})' if artifact_error else '' if final else ' (no final kernel.py)'
    return (' '.join(shown) or 'no candidate') + note


def replay(meta, stub=None):
    """(recorded, v7, present, reason) of one episode's metadata; None when no rule decided its end."""
    score = meta.get('tirx_performance_score')
    causes = {c.get('failure_kind') for c in (meta.get('tirx_excluded') or {}).get('candidates', [])}
    if (not score or meta.get('tirx_termination') in (None, 'inference_abort') or 'tirx_sandbox_failure' in meta
            or 'tirx_interrupted' in meta or causes & OTHER_CAUSES or score.get('failure_kind') in OTHER_CAUSES):
        return None
    candidates = [{**c, 'report': c.get('deferred_report', c['report'])} for c in meta.get('tirx_candidates', [])]
    recorded, final, error = named(score.get('reward')), final_digest(meta, stub), meta.get('tirx_terminal_artifact_error')
    reason = describe(candidates, final, error)
    start = meta['tirx_start_kernel']['sha256'] if (meta.get('tirx_start_correct') or {}).get('enabled') else None
    if start and score.get('unjudged_candidates'):  # not graded for these, also beside a correct kernel (withhold_unjudged)
        return recorded, 'ungraded', 'ungraded', reason
    if (any(c['report'].get('correct') and c['report'].get('eligible', True) for c in candidates)
            or score.get('start_kernel_unevaluated')):  # graded as its start kernel (start_kernel_score)
        return recorded, 'reward', 'reward', reason
    present = no_incumbent_score(meta.get('task_id'), candidates, final)['reward']
    return recorded, named(v7_reward(candidates)), named(present), reason


def row(path):
    try:
        content = path.read_bytes()
        sample = json.loads(content)
    except FileNotFoundError:
        # Still running, or its process was killed; or a view's link to a directory that is gone.
        return {'path': str(path), 'gone' if path.parent.is_symlink() and not path.parent.exists() else 'unfinished': True}
    except (OSError, ValueError) as error:
        return {'path': str(path), 'error': f'{type(error).__name__}: {error}'}
    meta = sample.get('metadata') or {}
    out = {'path': str(path), 'run': str(path.parents[2]), 'group': int(EPISODE.match(path.parent.name)[1]),
           # A salvaged episode's copies are its bytes, with its first trace directory.
           'sha256': hashlib.sha256(content).hexdigest(),
           'trace': meta.get('tirx_trace_directory') or str(path.parent),
           'interrupted': 'tirx_interrupted' in meta, 'excluded': bool(meta.get('tirx_excluded')),
           'task': meta.get('start_kernel') or meta.get('task') or meta.get('task_id'),
           'termination': meta.get('tirx_termination'), 'version': (meta.get('tirx_performance_score') or {}).get('version')}
    try:
        stub = path.with_name('kernel-stub.py')
        outcome = replay(meta, hashlib.sha256(stub.read_bytes()).hexdigest() if stub.exists() else None)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return {**out, 'error': f'{type(error).__name__}: {error}'}
    if final_unclear(meta):
        out['unclear'] = True
    return out if outcome is None else {**out, **dict(zip(('recorded', 'v7', 'present', 'reason'), outcome))}


def archived_row(archive):
    """row() of an episode that only its salvage archive (<episode>/episode.json, kernel-stub.py, ...) holds."""
    try:
        with tempfile.TemporaryDirectory() as directory, tarfile.open(archive) as files:
            path = Path(directory, 'run/train', archive.name.removesuffix('.tar.gz'), 'episode.json')
            path.parent.mkdir(parents=True)
            for member in files:
                name = Path(member.name).name
                if name in ('episode.json', 'kernel-stub.py') and member.name.count('/') == 1 and member.isfile():
                    path.with_name(name).write_bytes(files.extractfile(member).read())
            out = row(path)
    except (OSError, EOFError, tarfile.TarError):
        return None
    return {**out, 'path': str(archive), 'run': str(archive.parents[2]), 'archived': True}


def final_groups(episodes):
    """{(run, group): {identity: row}} of the final directory of each run: of the directories that share an
    episode, the one with the most finished ones (the last in name order of equals)."""
    directories, holders = {}, {}
    for r in episodes:
        key = r['run'], r['group']
        directories.setdefault(key, {}).setdefault((r['trace'], r['sha256']), r)
        holders.setdefault((r['trace'], r['sha256']), []).append(key)
    final, seen = {}, set()
    for start in directories:
        related, pending = set(), [start]
        while pending:
            key = pending.pop()
            if key not in seen:
                seen.add(key)
                related.add(key)
                pending += [other for identity in directories[key] for other in holders[identity]]
        if related:
            best = max(related, key=lambda key: (sum(not r['interrupted'] for r in directories[key].values()), key))
            final[best] = directories[best]
    return final


def summarize(rows, salvaged=()):
    """The report's parts from every file's row, each episode counted once and as its run's final group has it."""
    read, errors, gone, unfinished = [], [], [], 0
    for r in rows:
        if 'unfinished' in r:
            unfinished += 1
        elif 'gone' in r:
            gone.append(r['path'])
        elif 'error' in r:
            errors.append(r)
        else:
            read.append(r)
    groups = final_groups(read)
    episodes = {}
    for r in [r for members in groups.values() for r in members.values()] + read:
        episodes.setdefault((r['trace'], r['sha256']), r)
    copies, episodes = len(read) - len(episodes), list(episodes.values())
    decided = [r for r in episodes if 'present' in r]
    held = {r['sha256'] for r in read}
    # As training counts a group: every excluded sibling, whatever excluded it.
    withheld = {rule: sorted(f'{run} group {group}' for (run, group), members in groups.items()
                             if sum(m[rule] == 'ungraded' if rule in m else m['excluded'] for m in members.values())
                             > MAX_UNGRADED_PER_GROUP)
                for rule in ('v7', 'present')}
    return {'files': len(read) + len(errors), 'archived': sum('archived' in r for r in read), 'copies': copies, 'unfinished': unfinished, 'errors': errors,
            'undecided_by_any_rule': len(episodes) - len(decided), 'episodes': len(decided),
            'totals': {rule: dict(Counter(r[rule] for r in decided)) for rule in ('recorded', 'v7', 'present')},
            'changed': [r for r in decided if r['v7'] != r['present']],
            'changed_since_the_run': [r for r in decided if r['recorded'] != r['v7']],
            # Replayed as if the file were gone, so as -1.
            'final_unclear': [r for r in decided if r.get('unclear') and r['present'] != 'reward'],
            'groups': len(groups), 'groups_over_the_ungraded_limit': withheld,
            'groups_under_twenty': sorted(
                f'{run} group {group}: {count}' for (run, group), members in groups.items()
                if (count := sum(not m['interrupted'] for m in members.values())) < 20),
            'outside_final_groups': len(episodes) - sum(map(len, groups.values())),
            'not_covered': sorted(f"{archive}{'' if archive.exists() else ' (gone)'}: recorded {record.get('kind')}, "
                                  f"reward {record.get('reward')}" for record, archive in salvaged
                                  if record.get('episode_sha256') not in held)
            + [f'{path}: linked, its directory is gone' for path in sorted(gone)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows, salvaged = list(pool.map(row, episode_files(args.roots), chunksize=4)), list(salvage_records(args.roots))
        held = {r.get('sha256') for r in rows}
        archives = [archive for record, archive in salvaged if record.get('episode_sha256') not in held]
        result = summarize(rows + [r for r in pool.map(archived_row, archives) if r], salvaged)
    print(f"{result['files']} files ({result['archived']} from salvage archives): {result['episodes']} episodes a grading rule decided, "
          f"{result['undecided_by_any_rule']} ended otherwise (stopped, sandbox failure, no candidate at the cap), "
          f"{result['copies']} copies in other parts or views of their run, {len(result['errors'])} unreadable; "
          f"{result['unfinished']} episode directories without an episode.json")
    for rule, counts in result['totals'].items():
        print(f'{rule:9}', ', '.join(f'{name} {count}' for name, count in sorted(counts.items())))
    for rule, names in result['groups_over_the_ungraded_limit'].items():
        print(f"groups with more than {MAX_UNGRADED_PER_GROUP} ungraded, {rule}: {len(names)} of {result['groups']}",
              *names, sep='\n  ')
    print(f"{len(result['groups_under_twenty'])} groups have fewer than twenty finished episodes (--json lists them); "
          f"{result['outside_final_groups']} episodes were run again in a later part, so are in no final group")
    print(f"\nWithout a correct kernel, the record cannot tell the final kernel.py: {len(result['final_unclear'])}",
          *(r['path'] for r in result['final_unclear']), sep='\n')
    print(f"\nNot covered, episodes recorded in a salvage directory that could not be read: {len(result['not_covered'])}",
          *result['not_covered'], sep='\n')
    print('\nIn a reason, "?" marks a kernel without a verdict.')
    for title, key, old in (('Changed by the rule', 'changed', 'v7'),
                            ('Graded otherwise when they ran, by an earlier change', 'changed_since_the_run', 'recorded')):
        new = 'present' if old == 'v7' else 'v7'
        moves = Counter(f'{r[old]} -> {r[new]}' for r in result[key])
        print(f'\n{title}: {len(result[key])}', dict(moves))
        for r in sorted(result[key], key=lambda r: r['path']):
            print(f"{r[old]} -> {r[new]}\t{r['task']}\t{r['termination']}\t{r['reason']}\t{r['path']}")
    for r in result['errors']:
        print(f"unreadable\t{r['error']}\t{r['path']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
