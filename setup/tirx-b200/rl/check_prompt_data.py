"""Refuse a run whose prompt data names a task or start kernel without a reference time of the current timer.

The launch scripts call it before they prepare the node; generate.py refuses the same rows, but only after
the engines have loaded. Standard library only.
usage: check_prompt_data.py [any arguments of the run; its last --prompt-data counts, default gemm.jsonl]
"""
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from examples.tirx_agent import start_kernel


def prompt_data(args):
    path = 'setup/tirx-b200/rl/gemm.jsonl'
    for index, arg in enumerate(args):
        if arg == '--prompt-data':
            path = args[index + 1]
        elif arg.startswith('--prompt-data='):
            path = arg.partition('=')[2]
    return path


def refusals(path):
    """Why a run cannot use this file, one line for each task or start kernel."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    found = [] if rows else ['it has no rows']
    for row in rows:
        try:
            start_kernel.require_row_timed(row['metadata'])
        except ValueError as error:
            found.append(str(error))
    return list(dict.fromkeys(found))


if __name__ == '__main__':
    data = prompt_data(sys.argv[1:])
    if problems := refusals(data):
        raise SystemExit(f'REFUSED: no scored run on {data}:\n  ' + '\n  '.join(problems))
