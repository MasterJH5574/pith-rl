"""Wait for a whole idle node in the inspected allocation, then run one eight-GPU PithTrain script.

usage: defer_pithtrain_sweep.py [--array 2394207|3006977] --allocation ID --verified-holder-step STEP --script validation/X.sh
       [--nodes fs-mbz-gpu-832,...] [--queue NAME] [--time MINUTES]

Only the named holder step is exempt; any other GPU-reserving step on a node (including unknown
multi-node reservations) blocks it. Stops if the allocation is replaced.
"""
import argparse
import json
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--array', type=int, choices=(2394207, 3006977), default=2394207)
    parser.add_argument('--allocation', required=True)
    parser.add_argument('--verified-holder-step', required=True)
    parser.add_argument('--script', required=True, help='Path inside the PithTrain checkout')
    parser.add_argument('--nodes', default='fs-mbz-gpu-832,fs-mbz-gpu-713,fs-mbz-gpu-650')
    parser.add_argument('--queue', default='pithtrain-sweep')
    parser.add_argument('--time', type=int, default=150)
    args = parser.parse_args()
    helpers = runpy.run_path(str(Path(__file__).with_name('defer_cpu_validation.py')))
    remote = helpers['remote']
    queue = Path(__file__).resolve().parents[3] / 'workspace' / (args.queue + '-queue')
    queue.mkdir(parents=True, exist_ok=True)
    root = 'pith-train/qwen38-handoff-validation'

    def state(status, **fields):
        temporary = queue / 'status.tmp'
        temporary.write_text(json.dumps({'status': status, 'array': args.array, 'allocation': args.allocation, 'script': args.script,
            'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **fields}, indent=2) + '\n')
        temporary.replace(queue / 'status.json')

    while True:
        jobs = remote(f"squeue -h -j {args.array} -t RUNNING -o '%A'", capture_output=True, text=True, timeout=45)
        if jobs.returncode or args.allocation not in jobs.stdout.split():
            state('ALLOCATION_REVALIDATION_REQUIRED')
            return
        steps = remote('scontrol show step ' + shlex.quote(args.allocation) + ' -o',
                       capture_output=True, text=True, timeout=45)
        if steps.returncode:
            state('ALLOCATION_REVALIDATION_REQUIRED')
            return
        node_lists = {}
        for hosts in set(re.findall(r'\bNodeList=([^ ]+)', steps.stdout)):
            if '[' in hosts:
                expanded = remote('scontrol show hostnames ' + shlex.quote(hosts),
                                  capture_output=True, text=True, timeout=45)
                if expanded.returncode == 0:
                    node_lists[hosts] = expanded.stdout.split()
        free, blocking = None, {}
        for node in args.nodes.split(','):
            blockers = helpers['gpu_blocking_steps'](steps.stdout, [args.verified_holder_step], node,
                                                     capacity=8, required=8, node_lists=node_lists)
            if not blockers:
                free = node
                break
            blocking[node] = blockers
        if free is None:
            state('WAITING_FOR_GPU_STEPS', blocking_steps=blocking)
            time.sleep(300)
            continue
        stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        remote_log = f'workspace/{args.queue}-{stamp}.log'
        command = (
            f'cd ~/{root} && env -u SLURM_OVERLAP srun --jobid={shlex.quote(args.allocation)} '
            f'--partition=lowprio --exact -W 0 --nodes=1 --nodelist={shlex.quote(free)} '
            f'--ntasks=1 --cpus-per-task=32 --gres=gpu:8 --mem=600G --time={args.time}:00 '
            f'--job-name=pith-train/{args.queue} --output=' + shlex.quote(remote_log) + ' '
            '--container-image=/mnt/weka/shrd/ci/haok/images/nvidia/cuda:13.0.0-devel-ubuntu24.04.sqsh '
            '--container-mounts="$HOME:$HOME,/mnt/weka/shrd/ci/haok:/mnt/weka/shrd/ci/haok" '
            '--container-workdir="$PWD" bash ' + shlex.quote(args.script) + '; '
            'rc=$?; tail -n 60 ' + shlex.quote(remote_log) + '; exit "$rc"')
        state('SUBMITTING_OR_RUNNING', node=free, remote_log=remote_log)
        with (queue / f'{args.allocation}-{stamp}.log').open('a') as log:
            result = remote(command, stdout=log, stderr=subprocess.STDOUT)
        state('SUCCEEDED' if result.returncode == 0 else 'FAILED', node=free, exit_code=result.returncode,
              remote_log=remote_log, launch_log=str(queue / f'{args.allocation}-{stamp}.log'))
        return


if __name__ == '__main__':
    main()
