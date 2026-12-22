"""Recorded episodes under the grading rule of score v7 and the present one (performance_reward.no_incumbent_score).

Both grade an episode with a correct kernel on its fastest. Without one, v7 gave -1 when any kernel had
failed with a verdict; the present rule looks at the last kernel alone. Reads episode.json files only, sends
nothing, and prints every episode whose outcome changes. Verdicts are read with today's failure kinds, so an
episode another change since its run already grades differently (a failed recheck, a kind that is no longer a
verdict) is listed apart. The rule does not grade an episode whose final kernel.py could not be read in time;
runs before it recorded that as 'unreadable', as they did a file that is not UTF-8, so those are graded here
as if it were not UTF-8, and counted and listed for a look.

usage: replay_grading_rule.py ROOT... [--json FILE] [--jobs N]
"""
import argparse
import hashlib
import json
import os
import re
import sys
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
    """Every ROOT/**/train/group-G-episode-I/episode.json; episode directories are not searched further."""
    for root in roots:
        for directory, names, _ in os.walk(root):
            if Path(directory).name == 'train':
                yield from (Path(directory) / name / 'episode.json' for name in sorted(names) if EPISODE.match(name))
                names[:] = [name for name in names if not EPISODE.match(name)]
            names[:] = sorted(name for name in names if name not in SKIPPED)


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
    note += f' (final kernel.py: {artifact_error})' if artifact_error else ''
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
    if any(c['report'].get('correct') and c['report'].get('eligible', True) for c in candidates):
        return recorded, 'reward', 'reward', reason
    present = no_incumbent_score(meta.get('task_id'), candidates, final, final_unknown=error == 'read_failed')['reward']
    return recorded, named(v7_reward(candidates)), named(present), reason


def row(path):
    try:
        sample = json.loads(path.read_text())
    except FileNotFoundError:
        return {'path': str(path), 'unfinished': True}  # still running, or its process was killed
    except (OSError, ValueError) as error:
        return {'path': str(path), 'error': f'{type(error).__name__}: {error}'}
    meta = sample.get('metadata') or {}
    out = {'path': str(path), 'run': str(path.parents[2]), 'group': int(EPISODE.match(path.parent.name)[1]),
           # A salvaged episode is copied into later parts of its arm with its first trace directory.
           'identity': meta.get('tirx_trace_directory') or str(path.parent),
           'task': meta.get('start_kernel') or meta.get('task') or meta.get('task_id'),
           'termination': meta.get('tirx_termination'), 'version': (meta.get('tirx_performance_score') or {}).get('version')}
    try:
        stub = path.with_name('kernel-stub.py')
        outcome = replay(meta, hashlib.sha256(stub.read_bytes()).hexdigest() if stub.exists() else None)
    except (KeyError, TypeError, ValueError) as error:
        return {**out, 'error': f'{type(error).__name__}: {error}'}
    if final_unclear(meta):
        out['unclear'] = True
    if meta.get('tirx_terminal_artifact_error') == 'unreadable':
        out['unreadable'] = True
    return out if outcome is None else {**out, **dict(zip(('recorded', 'v7', 'present', 'reason'), outcome))}


def summarize(rows):
    """The report's parts from every file's row, each episode counted once."""
    episodes, errors, seen, copies, unfinished = [], [], set(), 0, 0
    for r in rows:
        if 'unfinished' in r:
            unfinished += 1
        elif 'error' in r:
            errors.append(r)
        elif r['identity'] in seen:
            copies += 1
        else:
            seen.add(r['identity'])
            episodes.append(r)
    decided = [r for r in episodes if 'present' in r]
    groups = {}
    for r in decided:
        groups.setdefault((r['run'], r['group']), []).append(r)
    withheld = {rule: sorted(f'{run} group {group}' for (run, group), members in groups.items()
                             if sum(m[rule] == 'ungraded' for m in members) > MAX_UNGRADED_PER_GROUP)
                for rule in ('v7', 'present')}
    return {'files': len(episodes) + len(errors) + copies, 'copies': copies, 'unfinished': unfinished, 'errors': errors,
            'undecided_by_any_rule': len(episodes) - len(decided), 'episodes': len(decided),
            'totals': {rule: dict(Counter(r[rule] for r in decided)) for rule in ('recorded', 'v7', 'present')},
            'changed': [r for r in decided if r['v7'] != r['present']],
            'changed_since_the_run': [r for r in decided if r['recorded'] != r['v7']],
            # Replayed as if the file were gone, so on the last evaluated kernel.
            'final_unclear': [r for r in decided if r.get('unclear') and r['present'] != 'reward'],
            # Ungraded instead of -1 if the read had timed out.
            'maybe_timed_out': [r for r in decided if r.get('unreadable') and r['present'] == '-1'],
            'groups': len(groups), 'groups_over_the_ungraded_limit': withheld}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', nargs='+', type=Path)
    parser.add_argument('--json', type=Path)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        result = summarize(pool.map(row, episode_files(args.roots), chunksize=4))
    print(f"{result['files']} files: {result['episodes']} episodes a grading rule decided, "
          f"{result['undecided_by_any_rule']} ended otherwise (stopped, sandbox failure, no candidate at the cap), "
          f"{result['copies']} salvaged copies, {len(result['errors'])} unreadable; "
          f"{result['unfinished']} episode directories without an episode.json")
    for rule, counts in result['totals'].items():
        print(f'{rule:9}', ', '.join(f'{name} {count}' for name, count in sorted(counts.items())))
    for rule, names in result['groups_over_the_ungraded_limit'].items():
        print(f"groups with more than {MAX_UNGRADED_PER_GROUP} ungraded, {rule}: {len(names)} of {result['groups']}")
    print(f"\nWithout a correct kernel, the record cannot tell the final kernel.py: {len(result['final_unclear'])}",
          *(r['path'] for r in result['final_unclear']), sep='\n')
    print('\nIn a reason, "?" marks a kernel without a verdict.')
    for title, key, old in (('Changed by the rule', 'changed', 'v7'),
                            ('Graded otherwise when they ran, by an earlier change', 'changed_since_the_run', 'recorded')):
        new = 'present' if old == 'v7' else 'v7'
        moves = Counter(f'{r[old]} -> {r[new]}' for r in result[key])
        print(f'\n{title}: {len(result[key])}', dict(moves))
        for r in sorted(result[key], key=lambda r: r['path']):
            print(f"{r[old]} -> {r[new]}\t{r['task']}\t{r['termination']}\t{r['reason']}\t{r['path']}")
    print(f"\n-1 with a final kernel.py that timed out or is not UTF-8, the record does not say which: "
          f"{len(result['maybe_timed_out'])}")
    for r in sorted(result['maybe_timed_out'], key=lambda r: r['path']):
        print(f"{r['task']}\t{r['termination']}\t{r['reason']}\t{r['path']}")
    for r in result['errors']:
        print(f"unreadable\t{r['error']}\t{r['path']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
