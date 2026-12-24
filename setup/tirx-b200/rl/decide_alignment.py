"""Answer a batch that failed the alignment check and waits (examples/tirx_agent/alignment_hold.py).

usage: decide_alignment.py <results dir of the run> --by NAME [--reason TEXT] ACTION
  show                              what waits, its values and its worst episodes; writes nothing
  accept --limits JSON [--run]      train on it if it passes under these limits; --run keeps them for later batches
  drop EPISODE [EPISODE ...]        leave these episodes out, then check again
  skip                              no update with this batch; the run goes on
  stop                              end the run cleanly; the weights are saved
It refuses to answer a run that no longer beats, and to replace an answer that the run has not read yet.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.alignment_hold import answerable, checked, write  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('--by', default='unnamed')
    parser.add_argument('--reason')
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('show', 'skip', 'stop'):
        actions.add_parser(name)
    accept = actions.add_parser('accept')
    accept.add_argument('--limits', type=json.loads, required=True)
    accept.add_argument('--run', action='store_true')
    actions.add_parser('drop').add_argument('episodes', type=int, nargs='+')
    args = parser.parse_args()
    alerts = [json.loads(path.read_text()) for path in args.results.glob('alignment/rollout-*/alert.json')]
    waiting = [alert for alert in alerts if alert['state'] in ('saving', 'waiting')]
    if len(waiting) != 1:
        sys.exit(f'{len(waiting)} batches wait for a decision under {args.results}')
    alert = waiting[0]
    if args.action == 'show':
        worst = sorted(alert['episodes'], key=lambda row: -row['k3_kl'])[:5]
        print(json.dumps({**{key: alert.get(key) for key in (
            'id', 'state', 'failures', 'refused', 'standing', 'pending_run_limits', 'updated_at', 'measured', 'policy', 'weights', 'deadline', 'no_answer')},
            'worst_episodes': worst}, indent=1))
        return
    decision = {'id': alert['id'], 'action': args.action, 'by': args.by, 'reason': args.reason}
    if args.action == 'accept':
        decision.update(limits=args.limits, scope='run' if args.run else 'batch')
    if args.action == 'drop':
        decision['episodes'] = args.episodes
    # The run's own folder name, wherever the container saw it.
    path = args.results / 'alignment' / f'rollout-{alert["rollout_id"]}' / 'decision.json'
    try:
        checked(decision, alert)
        answerable(alert, path, time.time())
    except ValueError as error:
        sys.exit(f'Not written: {error}')
    write(path, decision)
    print('Wrote', path, json.dumps(decision))
    if pending := alert.get('pending_run_limits'):
        print('Limits for the run from earlier answers, not in force yet:', json.dumps(pending),
              '- in force for the rest of the run if this answer settles the batch' if args.action == 'accept'
              else '- this answer gives them up if it settles the batch')


if __name__ == '__main__':
    main()
