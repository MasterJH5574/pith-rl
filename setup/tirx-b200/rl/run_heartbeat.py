"""Every minute, write what one node of a training run is doing to a file on shared storage, for watch_trial.py.

The run's own output stays on the node's /tmp until it ends. The heartbeat holds the GPUs' use, the age and the
last timer of the logs, the size of the checkpoint being saved and the rollout's progress record
(examples/tirx_agent/rollout_progress.py). It only reads the run's files; a failed read or write is skipped.

usage: run_heartbeat.py </tmp/tirx-run-<job>.<step>> <heartbeat file> [--every SECONDS]
"""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time

TIMER = re.compile(r'Timer (\w+) (start|end)')
TAIL_BYTES = 1 << 20


def gpu_use():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return [[int(value) for value in line.split(',')] for line in out.splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def log_state(path, now):
    """The log's age, its last line and the trainer phase: the timers started and not ended, oldest first."""
    try:
        size = path.stat().st_size
        with path.open('rb') as file:
            file.seek(max(0, size - TAIL_BYTES))
            text = file.read().decode(errors='replace')
        age = now - path.stat().st_mtime
    except OSError:
        return None
    running = []
    for name, event in TIMER.findall(text):
        if name in running:
            running.remove(name)
        if event == 'start':
            running.append(name)
    lines = text.splitlines()
    return {'age': round(age), 'bytes': size, 'running': running, 'last': lines[-1][-300:] if lines else ''}


def checkpoint_state(root):
    files = [path for path in root.rglob('*') if path.is_file()] if root.is_dir() else []
    size = 0
    for path in files:
        try:
            size += path.stat().st_size
        except OSError:
            pass
    return {'files': len(files), 'bytes': size, 'complete': any(path.name == '.metadata' for path in files)}


def state(run_local, now):
    output = run_local / 'output'
    try:
        progress = json.loads((output / 'checkpoint/rollout-progress.json').read_text())
    except (OSError, ValueError):
        progress = None
    return {'time': now, 'host': socket.gethostname(), 'gpus': gpu_use(),
            'console': log_state(output / 'console.log', now),
            'worker': next((log_state(path, now) for path in output.glob('worker-node*.log')), None),
            'checkpoint': checkpoint_state(output / 'checkpoint/torch-dcp'), 'progress': progress}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_local', type=Path)
    parser.add_argument('file', type=Path)
    parser.add_argument('--every', type=float, default=60)
    args = parser.parse_args()
    while os.getppid() != 1:  # the step's script is gone
        try:
            temporary = args.file.with_suffix('.tmp')
            temporary.write_text(json.dumps(state(args.run_local, time.time())))
            temporary.replace(args.file)
        except OSError as error:
            print('Heartbeat not written:', repr(error), flush=True)
        time.sleep(args.every)


if __name__ == '__main__':
    main()
