"""Wait for the isolated PithTrain environment and an inspected GPU allocation."""
import argparse
import json
import re
from pathlib import Path
import runpy
import shlex
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--allocation', required=True)
    parser.add_argument('--node', required=True)
    parser.add_argument('--verified-holder-step', required=True)
    parser.add_argument('--distributed', action='store_true', help='Two-GPU PP2 and DP2/FSDP checks')
    parser.add_argument('--checkpoint', action='store_true', help='Full 27B load and forward probability diagnostic')
    args = parser.parse_args()
    if args.checkpoint and args.distributed:
        parser.error('Choose checkpoint or distributed validation')
    required_gpus = 2 if args.distributed or args.checkpoint else 1
    job_name = 'pith-train/qwen38-checkpoint' if args.checkpoint else 'pith-train/qwen38-gpu-validation'
    helpers = runpy.run_path(str(Path(__file__).with_name('defer_cpu_validation.py')))
    remote = helpers['remote']
    queue = Path(__file__).resolve().parents[3] / ('workspace/pithtrain-checkpoint-queue' if args.checkpoint else 'workspace/pithtrain-validation-queue')
    queue.mkdir(parents=True, exist_ok=True)
    root = 'pith-train/qwen38-handoff-validation'

    def state(status, **fields):
        (queue / 'status.json').write_text(json.dumps({
            'status': status, 'allocation': args.allocation, 'node': args.node,
            'scope': 'Full 27B checkpoint and probability diagnostic' if args.checkpoint else 'PP2 and DP2/FSDP' if args.distributed else 'operators and PP1 ordinary/packed',
            'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            **fields}, indent=2) + '\n')

    while True:
        jobs = remote("squeue -h -j 2394207 -t RUNNING -o '%A'", capture_output=True, text=True, timeout=45)
        if jobs.returncode or args.allocation not in jobs.stdout.split():
            state('ALLOCATION_REVALIDATION_REQUIRED')
            return
        ready = remote(f'test -s ~/{root}/workspace/environment-ready.json')
        if ready.returncode:
            state('WAITING_FOR_ENVIRONMENT')
            time.sleep(180)
            continue
        steps = remote('scontrol show step ' + shlex.quote(args.allocation) + ' -o',
                       capture_output=True, text=True, timeout=45)
        if steps.returncode:
            state('ALLOCATION_REVALIDATION_REQUIRED')
            return
        node_lists = {}
        for hosts in set(re.findall(r'\bNodeList=([^ ]+)', steps.stdout)):
            if '[' not in hosts:
                continue
            expanded = remote('scontrol show hostnames ' + shlex.quote(hosts),
                              capture_output=True, text=True, timeout=45)
            if expanded.returncode == 0:
                node_lists[hosts] = expanded.stdout.split()
        # Conservative: unknown multi-node reservations remain blocking.
        blockers = helpers['gpu_blocking_steps'](steps.stdout,
            [args.verified_holder_step], args.node, capacity=8, required=required_gpus,
            node_lists=node_lists)
        if blockers:
            state('WAITING_FOR_GPU_STEPS', blocking_steps=blockers)
            time.sleep(180)
            continue
        remote_log = 'workspace/gpu-validation-' + time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '.log'
        command = (
            f'cd ~/{root} && env -u SLURM_OVERLAP srun --jobid={shlex.quote(args.allocation)} '
            f'--partition=lowprio --exact -W 0 --nodes=1 --nodelist={shlex.quote(args.node)} '
            f'--ntasks=1 --cpus-per-task=8 --gres=gpu:{required_gpus} --mem=256G --time=50:00 '
            f'--job-name={job_name} --output=' + shlex.quote(remote_log) + ' '
            '--container-image=/mnt/weka/shrd/ci/haok/images/nvidia/cuda:13.0.0-devel-ubuntu24.04.sqsh '
            '--container-mounts="$HOME:$HOME,/mnt/weka/shrd/ci/haok:/mnt/weka/shrd/ci/haok" '
            '--container-workdir="$PWD" bash validation/' + ('checkpoint.sh' if args.checkpoint else 'distributed.sh' if args.distributed else 'gpu.sh') + '; '
            'validation_rc=$?; tail -n 100 ' + shlex.quote(remote_log) + '; exit "$validation_rc"')
        state('SUBMITTING_OR_RUNNING', remote_log=remote_log)
        with (queue / f'{args.allocation}.log').open('a') as log:
            result = remote(command, stdout=log, stderr=subprocess.STDOUT)
        state('SUCCEEDED' if result.returncode == 0 else 'FAILED', exit_code=result.returncode,
              remote_log=remote_log, launch_log=str(queue / f'{args.allocation}.log'))
        return


if __name__ == '__main__':
    main()
