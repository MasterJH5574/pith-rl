"""Cancel the sandbox steps one run started and left running.

A run's sandboxes are Slurm steps of its allocation (enroot_environment.py: srun ... --job-name
pith-rl/tirx-enroot ... --state <state directory>/tirx-enroot-XXXX). When the run's own step is
cancelled, Slurm kills the local srun clients, but each remote worker keeps waiting on its stdin,
so its step holds 4 CPUs and 16 GB until its --time limit (four hours) ends it. Later runs on the
node then cannot start their sandboxes.

node_local_output.sh calls this from its EXIT trap with the run's state directories, which name
the run's own job and step (/tmp/tirx-run-<job>.<step>/output/workers, sandbox-state/<job>.<step>).
A step is cancelled only when it is a RUNNING pith-rl/tirx-enroot step of this allocation whose
submit line passes --state under one of those directories, so another run's or another user's
steps never match.
usage: cancel_sandbox_steps.py --job <SLURM_JOB_ID> --state-root <dir> [--state-root <dir>] [--dry-run]
"""
import argparse
import subprocess
import sys

JOB_NAME = 'pith-rl/tirx-enroot'
FIELDS = 'JobID,JobName,State,SubmitLine'


def select_steps(sacct_output, job, state_roots):
    """The step IDs (<job>.<step>) of this run's running sandbox steps in `sacct -P -n -o FIELDS`."""
    roots = [root.rstrip('/') + '/' for root in state_roots if root and root.strip('/')]
    if not roots:
        raise ValueError('Name at least one state directory of this run')
    selected = []
    for line in sacct_output.splitlines():
        parts = line.split('|', 3)
        if len(parts) != 4:
            continue
        step_id, name, state, submit = parts
        step = step_id.rsplit('.', 1)[-1] if '.' in step_id else ''
        if name != JOB_NAME or state != 'RUNNING' or not step.isdigit():
            continue
        words = submit.split()
        if f'--jobid={job}' not in words:
            continue
        states = [words[i + 1] for i, word in enumerate(words[:-1]) if word == '--state']
        if len(states) == 1 and any(states[0].startswith(root) for root in roots):
            selected.append(f'{job}.{step}')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--job', required=True)
    parser.add_argument('--state-root', action='append', default=[], required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    listing = subprocess.run(['sacct', '-j', args.job, '-n', '-P', '-o', FIELDS],
                             capture_output=True, text=True, timeout=30)
    if listing.returncode:
        print(f'cancel_sandbox_steps: sacct failed: {listing.stderr.strip()}', file=sys.stderr)
        return 1
    steps = select_steps(listing.stdout, args.job, args.state_root)
    if not steps:
        print('No sandbox steps of this run are left running', flush=True)
        return 0
    print(f'{"Would cancel" if args.dry_run else "Cancelling"} {len(steps)} sandbox step(s) this run left '
          f'running: {" ".join(steps)}', flush=True)
    if args.dry_run:
        return 0
    return subprocess.run(['scancel', *steps], timeout=30).returncode


if __name__ == '__main__':
    sys.exit(main())
