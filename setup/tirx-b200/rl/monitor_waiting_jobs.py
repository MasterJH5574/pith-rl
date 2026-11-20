"""Read-only live status page for the three TIRx/PithTrain validation launchers."""
import argparse
import fcntl
import json
import os
import re
from pathlib import Path
import shlex
import subprocess
import time
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]
PAGE = ROOT / 'artifacts/tirx-b200/LIVE-STATUS.md'
TASKS = [
    ('PithTrain full 27B checkpoint diagnostic', 'pithtrain-checkpoint', 'pith-train/qwen38-checkpoint'),
    ('Upstream harness timing and scoring', 'harness-timing', 'pith-rl/harness-validation'),
    ('Graph timing diagnostic (not training)', 'graph-timing', 'pith-rl/graph-output-validation'),
    ('CPU worker scheduling repair', 'worker-scheduling', 'pith-rl/worker-scheduling'),
    ('Complete BF16 conversation and replay', 'contexts', 'pith-rl/tirx-contexts-smoke'),
    ('Native-FLA numerical replay', 'contexts-replay', 'pith-rl/tirx-contexts-replay-smoke'),
    ('PithTrain GPU validation', 'pithtrain-validation', 'pith-train/qwen38-gpu-validation'),
    ('Twenty-episode group and one update', 'one-step', 'pith-rl/tirx-one-step'),
]


def launcher_alive(mode):
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            args = (entry / 'cmdline').read_bytes().split(b'\0')
        except (OSError, PermissionError):
            continue
        if mode == 'graph-timing':
            if any(a.endswith(b'/watch_graph_timing.py') for a in args):
                return True
        elif mode == 'worker-scheduling':
            if any(a.endswith(b'/watch_worker_scheduling.py') for a in args):
                return True
        elif mode in ('pithtrain-validation', 'pithtrain-checkpoint'):
            if any(a.endswith(b'/defer_pithtrain_validation.py') for a in args):
                if (b'--checkpoint' in args) == (mode == 'pithtrain-checkpoint'):
                    return True
        elif any(a.endswith(b'/defer_cpu_validation.py') for a in args):
            selector = b'--queue-name' if b'--queue-name' in args else b'--mode'
            if selector in args:
                i = args.index(selector)
                if i + 1 < len(args) and args[i + 1].decode() == mode:
                    return True
    return False


def classify(state, alive, steps, checked_at, cluster_error, job_name):
    raw = state.get('status', 'UNKNOWN')
    if raw == 'SUPERSEDED':
        return '— Superseded', state.get('reason', 'Replaced by a validated path; no success claimed for this check.')
    if raw == 'SUCCEEDED':
        return '✅ Succeeded', 'Launcher completed with exit code 0; the scope is this check only.'
    if raw == 'FAILED':
        return '❌ Failed', f"Launcher reported failure (exit {state.get('exit_code', 'unknown')}); see logs."
    if raw in ('INTERRUPTED', 'ALLOCATION_REVALIDATION_REQUIRED'):
        return '⏸ Interrupted', 'Allocation/preemption needs inspection before restarting.'
    if not alive:
        return '⚠ Stopped / stale', 'No live launcher found; this request will not start automatically.'
    if raw.startswith('WAITING'):
        reason = 'Waiting for GPUs; not yet a submitted Slurm step.'
        if raw == 'WAITING_FOR_ENVIRONMENT':
            reason = ('Waiting for B200 CUDA preflight; no training GPUs reserved.'
                      if state.get('preflight') else 'Waiting for environment validation.')
        elif raw in ('WAITING_FOR_ARRAY', 'WAITING_AFTER_PREEMPTION'):
            reason = 'Waiting for an available allocation.'
        blockers = state.get('blocking_steps', [])
        if blockers:
            reason += ' Occupied by: ' + ', '.join(blockers) + '.'
        return '⏳ Waiting', reason
    if raw == 'SUBMITTING_OR_RUNNING':
        if cluster_error or not checked_at:
            return '⚠ Unverified', 'Submitted; live Slurm lookup unavailable. Running status is not confirmed.'
        # Never use a snapshot from before this submission to claim it is running.
        updated = datetime.fromisoformat(state['updated_utc'].replace('Z', '+00:00')).timestamp()
        if checked_at < updated:
            return '⏳ Submitted', 'Waiting for the next Slurm check to confirm execution.'
        matches = [s for s in steps if s['name'] == job_name]
        active = [s for s in matches if s['state'] in ('RUNNING', 'COMPLETING')]
        if active:
            return '▶ Running', ', '.join(s['id'] + ' on ' + s['nodes'] for s in active)
        if matches:
            return '⏳ Queued in Slurm', ', '.join(s['id'] + ': ' + s['state'] for s in matches)
        return '⏳ Submitted / finishing', 'No active step in the latest Slurm snapshot; awaiting launcher result.'
    return '⚠ Unknown', f'Unrecognized launcher state: {raw}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    monitor = ROOT / 'workspace/job-monitor'
    monitor.mkdir(parents=True, exist_ok=True)
    lock = (monitor / 'monitor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (monitor / 'pid').write_text(str(os.getpid()) + '\n')
    steps, checked_at, cluster_error, next_check = [], 0., None, 0.
    while True:
        now = time.time()
        if now >= next_check:
            allocations = set()
            for _, mode, _ in TASKS:
                try:
                    state = json.loads((ROOT / 'workspace' / (mode + '-queue') / 'status.json').read_text())
                    if state.get('status') in ('SUCCEEDED', 'FAILED', 'INTERRUPTED', 'ALLOCATION_REVALIDATION_REQUIRED', 'SUPERSEDED'):
                        continue
                    allocation = str(state.get('allocation', ''))
                    if allocation.isdigit():
                        allocations.add(allocation)
                except (OSError, ValueError):
                    pass
            command = ('for monitor_allocation in ' + ' '.join(sorted(allocations))
                       + '; do scontrol show step "$monitor_allocation" -o || exit; done') if allocations else 'true'
            try:
                result = subprocess.run(['ssh', '-o', 'IdentityAgent=none', '-o', 'ConnectTimeout=10',
                    'ifm', 'ssh ifm-l001 ' + shlex.quote(command)],
                    capture_output=True, text=True, timeout=30)
                if result.returncode:
                    raise RuntimeError(result.stderr.strip()[:300])
                steps = []
                for line in result.stdout.splitlines():
                    fields = dict(re.findall(r'(StepId|Name|State|NodeList)=([^ ]+)', line))
                    if len(fields) == 4:
                        steps.append({'id': fields['StepId'], 'name': fields['Name'],
                                      'state': fields['State'], 'nodes': fields['NodeList']})
                checked_at, cluster_error = time.time(), None
            except (OSError, subprocess.TimeoutExpired, RuntimeError) as error:
                cluster_error = str(error)
            next_check = time.time() + 180
        lines = ['# Live validation status', '',
            'Updated: **' + datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %I:%M:%S %p %Z') + '**', '',
            'This page refreshes on disk every 15 seconds. Reopen or refresh it to see changes. '
            'Slurm is checked every 3 minutes; state transitions may take that long to appear.', '',
            '| Check | Status | Detail |', '|---|---|---|']
        records = []
        for title, mode, job_name in TASKS:
            queue = ROOT / 'workspace' / (mode + '-queue')
            try:
                state = json.loads((queue / 'status.json').read_text())
                label, detail = classify(state, launcher_alive(mode), steps, checked_at, cluster_error, job_name)
            except (OSError, ValueError, KeyError) as error:
                state, label, detail = {}, '⚠ Unavailable', str(error)
            lines.append(f'| {title} | {label} | {detail.replace(chr(10), " ").replace("|", "/")} |')
            log = Path(state.get('launch_log', queue / (str(state.get('allocation', '')) + '.log')))
            if not log.exists():
                candidates = list(queue.glob('launcher*.log'))
                log = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else queue / 'launcher.log'
            records.append({'name': title, 'status': label, 'detail': detail, 'launcher': state})
            records[-1]['links'] = f'- **{title}:** [raw status]({queue / "status.json"}) · [launcher log]({log})'
        lines += ['', '## Logs and interpretation', ''] + [r['links'] for r in records]
        lines += ['', '- **Waiting** means a live launcher is waiting; it reserves no GPUs.',
            '- **Running** is confirmed by Slurm at the last cluster check.',
            '- **Failed** means a nonzero launcher result. **Interrupted** identifies preemption/allocation loss separately.',
            '- **Succeeded** means this validation command exited successfully. It does not mean the entire RL plan or a policy update is complete.',
            '- If the update timestamp stops advancing for over two minutes, the monitor may have stopped.', '']
        if cluster_error:
            lines += ['Cluster lookup warning: ' + cluster_error.replace('\n', ' '), '']
        elif checked_at:
            lines += ['Last successful Slurm check: ' + datetime.fromtimestamp(checked_at, ZoneInfo('America/New_York')).strftime('%I:%M:%S %p %Z') + '.', '']
        temporary = PAGE.with_suffix('.tmp')
        temporary.write_text('\n'.join(lines))
        temporary.replace(PAGE)
        snapshot = monitor / 'status.tmp'
        snapshot.write_text(json.dumps({'updated_unix': time.time(), 'slurm_checked_unix': checked_at,
            'cluster_error': cluster_error, 'checks': records}, indent=2) + '\n')
        snapshot.replace(monitor / 'status.json')
        if args.once:
            return
        time.sleep(15)


if __name__ == '__main__':
    main()
