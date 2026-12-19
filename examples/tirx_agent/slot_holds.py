"""Summarise the kcoral slot hold log (kcoral_evaluator.log_slot_hold) over a window.

python3 -m examples.tirx_agent.slot_holds [LOG_OR_DIR ...] [--hours 6 | --since T --until T]
                                          [--run NAME] [--kind KIND] [--json]

LOG_OR_DIR defaults to $TIRX_RL_RUNTIME/kcoral-slot-holds. T is epoch seconds or an ISO time (UTC
unless it names a zone); the window defaults to the span of the records read. Reports:

- occupancy: held slot-seconds over the window's slot-seconds, the mean number held, the time with
  every slot held, and each slot's share;
- holders by kind (and by program for 'other'): holds, held seconds, mean hold, wait p50/p90, and the
  outcomes that were not 'ok';
- handover gaps: on one slot, from a release to the next acquire while some waiter was already
  queued (its wait began before the release): slot time no one used although someone wanted it;
- unreleased: acquisitions noted in <day>.acquired (kcoral_evaluator.mark_slot_acquired) with no
  hold line, with their host, pid and start. One whose slot was acquired again since was released
  without a line (its process was killed); the others may still be held. On this host the pid is
  checked for life. Report only.

Waits that never got a slot (acquired null; released is when the wait ended) count as abandoned and
hold nothing. Pure stdlib, so it
runs anywhere the log is readable.
"""
import argparse
import bisect
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys

SLOTS = 6  # kcoral_evaluator.KCORAL_MAX_IN_FLIGHT


def parse_time(text):
    try:
        return float(text)
    except ValueError:
        moment = datetime.fromisoformat(text)
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()


def log_files(paths, suffix='.log'):
    for path in map(Path, paths):
        if path.is_dir():
            yield from sorted(path.glob('*' + suffix))
        elif path.suffix == suffix:
            yield path


def read_records(paths, suffix='.log'):
    """(records, malformed line count) from the given logs (suffix '.acquired': the acquisition notes)."""
    records, malformed = [], 0
    for path in log_files(paths, suffix):
        with open(path, encoding='utf-8', errors='replace') as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                    float(record['wait_start'])
                except (ValueError, KeyError, TypeError):
                    malformed += 1
                    continue
                records.append(record)
    return records, malformed


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def held(record):
    return record.get('acquired') is not None and record.get('released') is not None


def summarise(records, since=None, until=None, slots=SLOTS):
    """The report over [since, until]: records whose wait or hold overlaps it, holds clipped to it."""
    ends = [r.get('released') or r.get('acquired') or r['wait_start'] for r in records]
    since = min((r['wait_start'] for r in records), default=0.0) if since is None else since
    until = max(ends, default=since) if until is None else until
    window = max(until - since, 1e-9)
    chosen = [r for r, end in zip(records, ends) if end >= since and r['wait_start'] <= until]
    holds = [r for r in chosen if held(r)]

    def clip(record):
        return max(record['acquired'], since), min(record['released'], until)

    # Occupancy: a sweep over clipped hold intervals.
    events = sorted([(a, 1) for a, b in map(clip, holds) if b > a] + [(b, -1) for a, b in map(clip, holds) if b > a])
    busy, last, full, slot_seconds = 0, since, 0.0, 0.0
    for moment, step in events:
        if busy >= slots:
            full += moment - last
        slot_seconds += busy * (moment - last)
        busy, last = busy + step, moment
    per_slot = defaultdict(float)
    for record in holds:
        a, b = clip(record)
        per_slot[record.get('slot')] += max(0.0, b - a)

    by_kind = defaultdict(list)
    for record in chosen:
        kind = record.get('kind') or 'other'
        if kind == 'other' and record.get('program'):
            kind = f"other:{record['program']}"
        by_kind[kind].append(record)
    kinds = {}
    for kind, group in sorted(by_kind.items()):
        group_holds = [r for r in group if held(r)]
        hold_seconds = [r['released'] - r['acquired'] for r in group_holds]
        waits = [r['acquired'] - r['wait_start'] for r in group_holds]
        outcomes = defaultdict(int)
        for r in group:
            if r.get('outcome') != 'ok':
                outcomes[r.get('outcome') or 'unknown'] += 1
        kinds[kind] = {'holds': len(group_holds), 'abandoned': len(group) - len(group_holds),
                       'held_seconds': round(sum(hold_seconds), 1),
                       'mean_hold_seconds': round(sum(hold_seconds) / len(hold_seconds), 2) if hold_seconds else None,
                       'wait_p50_seconds': percentile(waits, .5), 'wait_p90_seconds': percentile(waits, .9),
                       'not_ok': dict(outcomes)}

    # Handover gaps: consecutive holds of one slot with a waiter already queued at the release.
    # Waiters queued at a moment: a step function over [wait_start, acquired or end of the wait).
    steps = sorted([(r['wait_start'], 1) for r in chosen]
                   + [(r['acquired'] if held(r) else r.get('released') or r['wait_start'], -1) for r in chosen])
    moments, counts, waiting = [], [], 0
    for moment, step in steps:
        waiting += step
        moments.append(moment)
        counts.append(waiting)

    def queued_at(moment):
        index = bisect.bisect_left(moments, moment) - 1  # strictly before: not the hold's own successor's end
        return counts[index] if index >= 0 else 0

    gaps = []
    by_slot = defaultdict(list)
    for record in holds:
        by_slot[record.get('slot')].append(record)
    for group in by_slot.values():
        group.sort(key=lambda r: r['acquired'])
        for before, after in zip(group, group[1:]):
            release = before['released']
            if since <= release <= until and queued_at(release) > 0:
                gaps.append(max(0.0, after['acquired'] - release))
    return {
        'window': {'since': since, 'until': until, 'seconds': round(window, 1)},
        'records': len(chosen), 'holds': len(holds), 'abandoned': len(chosen) - len(holds),
        'occupancy': {'slots': slots, 'utilisation': round(slot_seconds / (slots * window), 4),
                      'mean_held': round(slot_seconds / window, 3),
                      'all_held_fraction': round(full / window, 4),
                      'per_slot': {str(k): round(v / window, 4) for k, v in sorted(per_slot.items(), key=str)}},
        'kinds': kinds,
        'handover_gaps': {'count': len(gaps), 'total_seconds': round(sum(gaps), 1),
                          'p50_seconds': percentile(gaps, .5), 'p90_seconds': percentile(gaps, .9),
                          'max_seconds': max(gaps, default=None)},
        'hosts': sorted({r.get('host') for r in chosen if r.get('host')}),
    }


def pid_alive(host, pid):
    """True or False for a pid of this host; None for another host's."""
    if host != socket.gethostname() or not isinstance(pid, int):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True  # exists, owned by someone else
    return True


def unreleased(markers, records, until=None, alive=pid_alive):
    """The acquisitions noted in markers with no hold line in records, oldest first."""
    def key(r):
        return (r.get('host'), r.get('pid'), r.get('slot'), r.get('acquired'))

    released = {key(r) for r in records if held(r)}
    taken = defaultdict(list)  # slot -> acquisition times, from either source
    for r in [*markers, *records]:
        if r.get('acquired') is not None:
            taken[r.get('slot')].append(r['acquired'])
    found = []
    for marker in sorted(markers, key=lambda r: r['acquired']):
        if key(marker) in released or (until is not None and marker['acquired'] > until):
            continue
        later = min((t for t in taken[marker.get('slot')] if t > marker['acquired']), default=None)
        found.append({'slot': marker.get('slot'), 'host': marker.get('host'), 'pid': marker.get('pid'),
                      'acquired': marker['acquired'], 'kind': marker.get('kind'), 'run': marker.get('run'),
                      'program': marker.get('program'),
                      'status': 'released without a line' if later is not None else 'may still be held',
                      'slot_taken_again': later, 'pid_alive': alive(marker.get('host'), marker.get('pid'))})
    return found


def stamp(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime('%Y-%m-%d %H:%M:%S')


def show_unreleased(report):
    if not report.get('unreleased'):
        return 'acquired, never released: none'
    lines = ['acquired, never released (no hold line):']
    now = datetime.now(timezone.utc).timestamp()
    for u in report['unreleased']:
        alive = {True: 'alive', False: 'dead', None: 'pid not checked (another host)'}[u['pid_alive']]
        lines.append(f"  slot {u['slot']} {u['host']} pid {u['pid']} ({alive}) {u['kind']} {u['program'] or ''} "
                     f"since {stamp(u['acquired'])} UTC ({now - u['acquired']:.0f} s ago): {u['status']}")
    return '\n'.join(lines)


def show(report, malformed):
    def num(value, digits=1):
        return '-' if value is None else f'{value:.{digits}f}'

    w, o, g = report['window'], report['occupancy'], report['handover_gaps']
    lines = [f"window {stamp(w['since'])} .. {stamp(w['until'])} UTC ({w['seconds']:.0f} s); "
             f"{report['holds']} holds, {report['abandoned']} abandoned waits"
             + (f', {malformed} malformed lines' if malformed else ''),
             f"occupancy {o['utilisation']:.1%} of {o['slots']} slots (mean {o['mean_held']:.2f} held), "
             f"all held {o['all_held_fraction']:.1%} of the time",
             'per slot: ' + ', '.join(f'{k}: {v:.0%}' for k, v in o['per_slot'].items()),
             '', f"{'kind':<28}{'holds':>7}{'aband':>7}{'held s':>10}{'mean s':>9}{'wait p50':>10}{'wait p90':>10}  not ok"]
    for kind, k in report['kinds'].items():
        lines.append(f"{kind[:27]:<28}{k['holds']:>7}{k['abandoned']:>7}{k['held_seconds']:>10.0f}"
                     f"{num(k['mean_hold_seconds']):>9}{num(k['wait_p50_seconds']):>10}{num(k['wait_p90_seconds']):>10}"
                     f"  {', '.join(f'{n} {c}' for n, c in k['not_ok'].items()) or '-'}")
    lines += ['', f"handover gaps with a waiter queued: {g['count']}, total {g['total_seconds']:.1f} s, "
                  f"p50 {num(g['p50_seconds'], 2)} s, p90 {num(g['p90_seconds'], 2)} s, max {num(g['max_seconds'], 2)} s",
              'hosts: ' + (', '.join(report['hosts']) or '-'), '', show_unreleased(report)]
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('paths', nargs='*', help='hold logs or directories of them')
    parser.add_argument('--since', type=parse_time)
    parser.add_argument('--until', type=parse_time)
    parser.add_argument('--hours', type=float, help='the window ending at --until (default now)')
    parser.add_argument('--run', help='only records of this run')
    parser.add_argument('--kind', help='only records of this kind')
    parser.add_argument('--slots', type=int, default=SLOTS)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    paths = args.paths
    if not paths:
        runtime = os.environ.get('TIRX_RL_RUNTIME')
        if not runtime:
            parser.error('give a log or directory, or set TIRX_RL_RUNTIME')
        paths = [os.path.join(runtime, 'kcoral-slot-holds')]
    if args.hours is not None:
        args.until = args.until if args.until is not None else datetime.now(timezone.utc).timestamp()
        args.since = args.until - args.hours * 3600
    records, malformed = read_records(paths)
    markers, _ = read_records(paths, '.acquired')

    def chosen(r):
        return (args.run is None or r.get('run') == args.run) and (args.kind is None or r.get('kind') == args.kind)

    open_holds = [u for u in unreleased(markers, records, args.until) if chosen(u)]
    records = [r for r in records if chosen(r)]
    if not records and not open_holds:
        print('no records', file=sys.stderr)
        return 1
    if not records:
        report = {'holds': 0, 'unreleased': open_holds}
        print(json.dumps(report, indent=2) if args.json else show_unreleased(report))
        return 0
    report = summarise(records, args.since, args.until, args.slots)
    report['unreleased'] = open_holds
    print(json.dumps({**report, 'malformed_lines': malformed}, indent=2) if args.json else show(report, malformed))
    return 0


if __name__ == '__main__':
    sys.exit(main())
