"""Deferred validation in a user-authorized Slurm array.

No builds run on login nodes. CPU validation retries preemption. GPU smoke
stops on preemption so it cannot race the other experiment's allocation restart.
"""
import argparse
import fcntl
import json
import os
import re
from pathlib import Path
import shlex
import subprocess
import time

REPO = Path(__file__).resolve().parents[3]
# How often the launcher checks the allocation and its free GPUs while it waits.
POLL_SECONDS = 30


def remote(command, **kwargs):
    return subprocess.run(['ssh', '-o', 'IdentityAgent=none', 'ifm',
                           'ssh ifm-l001 ' + shlex.quote(command)], **kwargs)



def gpu_blocking_steps(step_text, verified_holders, node=None, *, capacity=None, required=1, node_lists=None):
    blockers = []
    reserved, known = 0, True
    for line in step_text.splitlines():
        if not line.startswith('StepId=') or not any(int(n) > 0 for n in
                re.findall(r'gres/gpu(?::[^=, ]+)?=(\d+)', line)):
            continue
        step = line.split()[0].split('=', 1)[1]
        if step in verified_holders:
            continue
        match = re.search(r'\bNodeList=([^ ]+)', line)
        expanded = (node_lists or {}).get(match[1]) if match else None
        if node and expanded and node not in expanded:
            continue
        # Exclude only an unambiguous reservation on different nodes. A
        # compressed/unknown host list stays blocking rather than being guessed.
        if (node and match and match[1] not in ('(null)', 'None')
                and '[' not in match[1] and node not in match[1].split(',')):
            continue
        blockers.append(step)
        tres = re.search(r'\bTRES=([^ ]+)', line)
        if not match or (match[1] != node and expanded != [node]) or not tres:
            known = False
        else:
            counts = re.findall(r'gres/gpu(?::[^=, ]+)?=(\d+)', tres[1])
            if not counts:
                known = False
            reserved += sum(map(int, counts))
    if capacity is not None and known and reserved + required <= capacity:
        return []
    return blockers


def pithtrain_command(mode, allocation, nodes, context_result, pithtrain_load, steps=None,
                      save_every=None, prompt_data=None, groups=1, sandbox_slots=None,
                      checkpoint_root=None, resume=False, rl_config=None,
                      checkout='pith-rl/tirx-rl-pithtrain', executor=None, wandb_name=None,
                      pithtrain_src=None):
    """The two-node srun of the PithTrain one-step, or of the asynchronous run of `steps` updates
    with `groups` groups in flight (each step trains on all of them), checkpointing to the durable
    `checkpoint_root` and, with `resume`, continuing from its committed checkpoint. `checkout` is the
    cluster checkout that runs it, relative to the home directory."""
    if mode == 'async-pithtrain':
        script, name = 'cluster_async_pithtrain.sh', 'tirx-async-pithtrain'
        # The one-step's 8 h covered one group; allow about 4 h more per further step. Two groups
        # share the judge and the engine, so allow half as long again.
        minutes = (480 + 240 * (steps - 1)) * (groups + 1) // 2
        environment = f'TIRX_ASYNC_STEPS={steps} '
        if groups != 1:
            environment += f'TIRX_GROUPS_IN_FLIGHT={groups} '
        if sandbox_slots is not None:
            environment += f'TIRX_SANDBOX_SLOTS={sandbox_slots} '
        if checkpoint_root is not None and save_every is None:
            save_every = 1  # run_async_pithtrain.sh's default with a durable root, made explicit
        if save_every is not None:
            environment += f'TIRX_SAVE_EVERY={save_every} '
        if prompt_data is not None:
            environment += f'TIRX_PROMPT_DATA={shlex.quote(prompt_data)} '
        if checkpoint_root is not None:
            environment += f'TIRX_CHECKPOINT_ROOT={shlex.quote(checkpoint_root)} '
        if resume:
            environment += 'TIRX_RESUME=1 '
        if rl_config is not None:
            environment += f'TIRX_RL_CONFIG={shlex.quote(rl_config)} '
        if executor is not None:
            environment += f'TIRX_SOURCE_EXECUTOR={shlex.quote(executor)} '
        if wandb_name is not None:
            environment += f'TIRX_WANDB_NAME={shlex.quote(wandb_name)} '
    else:
        script, name, minutes, environment = 'cluster_one_step_pithtrain.sh', 'tirx-one-step-pithtrain', 480, ''
    if pithtrain_src is not None:
        environment += f'TIRX_PITHTRAIN_SRC={shlex.quote(pithtrain_src)} '
    # Each node's --mem of its 1,575 GB: the engine's step leaves room for the sandboxes, and the trainer's has
    # its node to itself unless sandboxes go there too, a second group's by default (cluster_one_step_pithtrain.sh).
    slots = sandbox_slots or ('24,24' if groups > 1 else '0,24')
    trainer_memory = '1500G' if int(slots.split(',')[0]) == 0 else '800G'
    # A heterogeneous step: its options are given for each side. A failure on one side ends the other, which would
    # otherwise wait on it. --mpi=none: nothing here is an MPI program, and Slurm's PMI server failed such a launch.
    return (environment + 'TIRX_STEP_NODES=' + shlex.quote(nodes) + ' env -u SLURM_OVERLAP srun ' + ' : '.join(
        f'--jobid={allocation} --partition=lowprio --exact --mpi=none --nodes=1 --nodelist={shlex.quote(node)} '
        f'--ntasks=1 --kill-on-bad-exit=1 --cpus-per-task=32 --cpu-bind=cores --gres=gpu:8 --mem={memory} '
        f'--time={minutes}:00 --job-name=pith-rl/{name} bash {shlex.quote(checkout)}/setup/tirx-b200/rl/{script} '
        + shlex.quote(context_result) + ' ' + shlex.quote(pithtrain_load)
        for node, memory in zip(nodes.split(','), (trainer_memory, '300G'), strict=True)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--array', type=int, required=True,
                        help='The Slurm job array whose running element hosts the run')
    parser.add_argument('--queue-name', choices=('contexts',),
                        help='Track replay of an existing capture in its original contexts queue')
    parser.add_argument('--expected-allocation', help='Stop if this inspected allocation is replaced')
    parser.add_argument('--mode', choices=('cpu', 'megatron', 'sglang', 'replay', 'contexts', 'contexts-replay', 'sglang-replay', 'sglang-prefix', 'sglang-decode', 'optimizer', 'startup', 'one-step', 'one-step-pithtrain', 'async-pithtrain'), default='cpu')
    parser.add_argument('--generation', help='Cluster generation.json path for frozen replay')
    parser.add_argument('--judge-preflight-status', help='CPU-only judge preflight exit-status.txt required before GPU reservation')
    parser.add_argument('--context-result', help='Passed cluster broad-replay result.json for the one-step run')
    parser.add_argument('--context-input', help='Existing cluster contexts.json for replay without regeneration')
    parser.add_argument('--diagnostic-compaction-trigger', type=float)
    parser.add_argument('--diagnostic-token-budget', type=int)
    parser.add_argument('--diagnostic-max-turns', type=int)
    parser.add_argument('--initial-recovery', action='store_true', help='Optimizer-only initial checkpoint save and fresh-process restore, with zero updates')
    parser.add_argument('--allow-spare-gpus', action='store_true',
        help='Allow unused capacity on the selected eight-GPU H200 node; still require assigned-device idleness')
    parser.add_argument('--node', help='Restrict the request and reservation check to one allocated node')
    parser.add_argument('--nodes', help='one-step-pithtrain: the two allocated nodes, trainer first, comma-separated')
    parser.add_argument('--pithtrain-load', help='one-step-pithtrain: the step-0 DCP root (holding torch-dcp/)')
    parser.add_argument('--steps', type=int, help='async-pithtrain: rollout groups and optimizer updates')
    parser.add_argument('--save-every', type=int, help='async-pithtrain: also save after every K-th update '
                        '(default: every update with --checkpoint-root, else only after the last; one '
                        'checkpoint is kept)')
    parser.add_argument('--prompt-data', help='async-pithtrain: task rows, relative to the cluster checkout '
                        '(default setup/tirx-b200/rl/gemm.jsonl; tasks.jsonl alternates the active tasks)')
    parser.add_argument('--rl-config', help='async-pithtrain: absolute path of the RL config '
                        '(default: the validated runtime\'s config.json), e.g. an arm with another credit_mode')
    parser.add_argument('--executor', help='async-pithtrain: absolute path of a validated candidate '
                        'executor.json for an arm (default: the validated runtime\'s executor.json)')
    parser.add_argument('--checkout', default='pith-rl/tirx-rl-pithtrain',
                        help='PithTrain modes: the cluster checkout that runs the job, relative to the home '
                        'directory (default %(default)s), e.g. a separate checkout for an arm with other code')
    parser.add_argument('--groups-in-flight', type=int, choices=(1, 2),
                        help='async-pithtrain: groups the rollout worker keeps in flight, and so groups per '
                        'optimizer step (default 1)')
    parser.add_argument('--sandbox-slots', help='async-pithtrain: sandbox steps per node, "<node 0>,<node 1>" '
                        '(default 0,24 with one group, 24,24 with two)')
    parser.add_argument('--checkpoint-root', help='async-pithtrain: durable checkpoint directory on shared '
                        'storage (absolute); each save commits there and then deletes the previous one')
    parser.add_argument('--wandb-name', help='async-pithtrain: log to W&B as this run (wandb_args.sh; default: no W&B)')
    parser.add_argument('--pithtrain-src', help='PithTrain modes: absolute path of the PithTrain source to train with '
                        '(default: the checkout the venv was built from)')
    parser.add_argument('--resume', action='store_true', help='async-pithtrain: continue from the checkpoint '
                        'committed under --checkpoint-root (or start from --pithtrain-load if none is yet)')
    parser.add_argument('--verified-holder-step', action='append', default=[],
                        help='Exact step ID independently verified to run only the allocation heartbeat')
    args = parser.parse_args()
    mode = args.mode
    if args.queue_name and mode != 'contexts-replay':
        parser.error('--queue-name requires contexts-replay')
    if args.initial_recovery and mode != 'optimizer':
        parser.error('--initial-recovery requires optimizer mode')
    if args.diagnostic_compaction_trigger is not None and (mode != 'contexts' or not 0 < args.diagnostic_compaction_trigger < 1):
        parser.error('Diagnostic compaction trigger requires contexts and a fraction between zero and one')
    if args.diagnostic_token_budget is not None and (mode != 'contexts' or args.diagnostic_token_budget <= 0):
        parser.error('Diagnostic token budget requires contexts and a positive budget')
    if args.diagnostic_max_turns is not None and (mode != 'contexts' or args.diagnostic_max_turns < 4):
        parser.error('Diagnostic turn budget requires contexts and at least four turns')
    if mode == 'replay' and not args.generation:
        parser.error('--generation is required for replay')
    pithtrain = mode in ('one-step-pithtrain', 'async-pithtrain')
    if args.judge_preflight_status and mode not in ('one-step', 'one-step-pithtrain', 'async-pithtrain'):
        parser.error('--judge-preflight-status requires one-step')
    if mode in ('one-step', 'one-step-pithtrain', 'async-pithtrain') and not args.context_result:
        parser.error('--context-result is required for one-step')
    if pithtrain and (not args.pithtrain_load or not args.nodes or len(args.nodes.split(',')) != 2):
        parser.error(f'{mode} requires --pithtrain-load and --nodes trainer,engines')
    if ((args.steps, args.save_every, args.prompt_data, args.groups_in_flight, args.sandbox_slots,
         args.checkpoint_root, args.rl_config, args.executor, args.wandb_name) != (None,) * 9 or args.resume) \
            and mode != 'async-pithtrain':
        parser.error('--steps, --save-every, --prompt-data, --groups-in-flight, --sandbox-slots, '
                     '--checkpoint-root, --rl-config, --executor, --wandb-name and --resume require async-pithtrain')
    if args.pithtrain_src is not None and not (pithtrain and args.pithtrain_src.startswith('/')):
        parser.error('--pithtrain-src is an absolute path on the cluster, for the PithTrain modes')
    if args.executor is not None and not args.executor.startswith('/'):
        parser.error('--executor must be an absolute path on the cluster')
    if args.checkout.startswith('/') or '..' in args.checkout.split('/'):
        parser.error('--checkout is a path under the home directory, without ..')
    if args.rl_config is not None and not args.rl_config.startswith('/'):
        parser.error('--rl-config must be an absolute path on the cluster')
    if args.checkpoint_root is not None:
        # Lexically normalized here; the cluster wrapper resolves symlinks on the cluster and
        # checks again.
        args.checkpoint_root = os.path.normpath(args.checkpoint_root)
        if not args.checkpoint_root.startswith('/mnt/weka/'):
            parser.error('--checkpoint-root is an absolute directory on shared storage under /mnt/weka/')
    if args.resume and args.checkpoint_root is None:
        parser.error('--resume requires --checkpoint-root')
    if args.sandbox_slots is not None and (not re.fullmatch(r'[0-9]+,[0-9]+', args.sandbox_slots)
                                           or not any(map(int, args.sandbox_slots.split(',')))):
        parser.error('--sandbox-slots is "<node 0 slots>,<node 1 slots>", not both 0')
    if mode == 'async-pithtrain' and (args.steps is None or args.steps < 1):
        parser.error('async-pithtrain requires --steps N >= 1')
    if args.save_every is not None and not 1 <= args.save_every <= args.steps:
        parser.error('--save-every must lie between 1 and --steps')
    if mode in ('contexts-replay', 'sglang-replay', 'sglang-prefix', 'sglang-decode') and not args.context_input:
        parser.error('--context-input is required for context replay modes')
    if args.allow_spare_gpus and not args.node:
        parser.error('--allow-spare-gpus requires an explicit allocated node')
    queue_name = args.queue_name or mode
    QUEUE = REPO / ('workspace/validation-queue' if mode == 'cpu' else f'workspace/{queue_name}-queue')
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / 'launcher.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempts = 0
        run_id = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())

        def state(status, **fields):
            temporary = QUEUE / 'status.tmp'
            temporary.write_text(json.dumps({'status': status, 'array': args.array,
                'attempts': attempts, 'node': args.node, 'allow_spare_gpus': args.allow_spare_gpus, 'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                **fields}, indent=2) + '\n')
            temporary.replace(QUEUE / 'status.json')

        while True:
            state('WAITING_FOR_ARRAY')
            try:
                query = remote(f"squeue -h -j {args.array} -t RUNNING -o '%A'",
                               capture_output=True, text=True, timeout=45)
            except subprocess.TimeoutExpired:
                time.sleep(POLL_SECONDS)
                continue
            jobs = query.stdout.split()
            if query.returncode:
                time.sleep(POLL_SECONDS)
                continue
            if args.expected_allocation and args.expected_allocation not in jobs:
                state('ALLOCATION_REVALIDATION_REQUIRED', expected_allocation=args.expected_allocation, running_allocations=jobs)
                return
            if not jobs:
                time.sleep(POLL_SECONDS)
                continue
            allocation = args.expected_allocation or jobs[0]
            if not allocation.isdigit():
                state('FAILED', error='Unexpected allocation ID', output=query.stdout)
                return
            if args.judge_preflight_status:
                readiness = remote('cat ' + shlex.quote(args.judge_preflight_status),
                                   capture_output=True, text=True, timeout=45)
                if readiness.returncode:
                    state('WAITING_FOR_ENVIRONMENT', allocation=allocation,
                          preflight=args.judge_preflight_status,
                          launch_log=str(REPO / 'workspace/judge-readiness-retry.log'))
                    time.sleep(POLL_SECONDS)
                    continue
                if readiness.stdout.strip() != 'exit_code=0':
                    state('FAILED', allocation=allocation,
                          exit_code=1, error='CPU-only B200 preflight failed; no training GPUs requested',
                          launch_log=str(REPO / 'workspace/judge-readiness-retry.log'),
                          preflight=args.judge_preflight_status, result=readiness.stdout.strip())
                    return
            if mode != 'cpu':
                try:
                    steps = remote('scontrol show step ' + allocation + ' -o',
                                   capture_output=True, text=True, timeout=45)
                except subprocess.TimeoutExpired:
                    time.sleep(POLL_SECONDS)
                    continue
                if steps.returncode:
                    time.sleep(POLL_SECONDS)
                    continue
                node_lists = {}
                if args.node or args.nodes:
                    compressed = set()
                    for line in steps.stdout.splitlines():
                        if not line.startswith('StepId=') or line.split()[0].split('=', 1)[1] in args.verified_holder_step:
                            continue
                        match = re.search(r'\bNodeList=([^ ]+)', line)
                        if match and '[' in match[1]:
                            compressed.add(match[1])
                    for hosts in sorted(compressed):
                        try:
                            expanded = remote('scontrol show hostnames ' + shlex.quote(hosts),
                                              capture_output=True, text=True, timeout=45)
                        except subprocess.TimeoutExpired:
                            continue
                        if expanded.returncode == 0 and expanded.stdout.split():
                            node_lists[hosts] = expanded.stdout.split()
                if pithtrain:
                    # Both nodes must have all eight GPUs free of every step but the verified holder.
                    blockers = {}
                    for node in args.nodes.split(','):
                        found = gpu_blocking_steps(steps.stdout, args.verified_holder_step, node,
                            capacity=8, required=8, node_lists=node_lists)
                        if found:
                            blockers[node] = found
                else:
                    blockers = gpu_blocking_steps(steps.stdout, args.verified_holder_step, args.node,
                        capacity=8 if args.allow_spare_gpus else None,
                        required=8 if mode in ('one-step', 'startup') else 4 if mode in ('optimizer', 'contexts') else 1,
                        node_lists=node_lists)
                if blockers:
                    state('WAITING_FOR_GPU_STEPS', allocation=allocation, blocking_steps=blockers)
                    time.sleep(POLL_SECONDS)
                    continue
            attempts += 1
            log = QUEUE / f'attempt-{run_id}-{attempts:03d}-{allocation}.log'
            command = (
                f'srun --jobid={allocation} --partition=lowprio --overlap --exact '
                '--nodes=1 --ntasks=1 --cpus-per-task=4 --cpu-bind=cores '
                '--gres=none --mem=16G --time=90:00 '
                '--job-name=pith-rl/tirx-runtime-validation '
                'bash pith-rl/tirx-rl-integration/setup/tirx-b200/rl/queued_cpu_validation.sh')
            if mode != 'cpu':
                # The step check above and the device-use check in cluster_smoke
                # are required: Slurm can share with an overlapping holder even
                # when this request does not specify --overlap.
                command = (
                    f'env -u SLURM_OVERLAP srun --jobid={allocation} --partition=lowprio --exact '
                    '--nodes=1 --ntasks=1 --cpus-per-task=4 --cpu-bind=cores '
                    # A contexts capture serves the Megatron arm's TP4 engine; replays use one GPU.
                    f'--gres=gpu:{4 if mode == "contexts" else 1} --mem=128G --time=45:00 '
                    f'--job-name=pith-rl/tirx-{queue_name}-smoke '
                    'bash pith-rl/tirx-rl-integration/setup/tirx-b200/rl/cluster_smoke.sh'
                    + (' --sglang' if mode == 'sglang' else
                       ' --replay ' + shlex.quote(args.generation) if mode == 'replay' else
                       ' --contexts' if mode == 'contexts' else
                       ' --' + mode + ' ' + shlex.quote(args.context_input)
                       if mode in ('contexts-replay', 'sglang-replay', 'sglang-prefix', 'sglang-decode') else ''))
            if mode in ('one-step', 'startup', 'optimizer'):
                # Node budget (128 CPUs, 1,575 GB): this step 32 CPUs / 1,100 GB leaves 96 CPUs and
                # 474 GB for the rollout's sandbox steps: 24 at once with the config's sandbox_memory at 16g,
                # 14 at 32 GB.
                memory_gib = 1000 if mode == 'startup' else 1100
                if mode == 'optimizer' and not args.initial_recovery:
                    memory_gib = 512
                command = (
                    f'env -u SLURM_OVERLAP srun --jobid={allocation} --partition=lowprio --exact '
                    '--nodes=1 --ntasks=1 --cpus-per-task=32 --cpu-bind=cores '
                    f'--gres=gpu:{4 if mode == "optimizer" else 8} --mem={memory_gib}G --time={120 if mode in ("startup", "optimizer") else 360}:00 '
                    f'--job-name=pith-rl/tirx-{mode} '
                    'bash pith-rl/tirx-rl-integration/setup/tirx-b200/rl/cluster_one_step.sh '
                    + ('--startup-only' if mode == 'startup' else '--optimizer-only' if mode == 'optimizer' else shlex.quote(args.context_result)))
            if pithtrain:
                command = pithtrain_command(mode, allocation, args.nodes, args.context_result,
                    args.pithtrain_load, args.steps, args.save_every, args.prompt_data,
                    args.groups_in_flight or 1, args.sandbox_slots, args.checkpoint_root, args.resume,
                    args.rl_config, args.checkout, args.executor, args.wandb_name, args.pithtrain_src)
            if args.node:
                command = command.replace('--nodes=1 ', '--nodes=1 --nodelist=' + shlex.quote(args.node) + ' ', 1)
            if args.initial_recovery:
                command = 'TIRX_INITIAL_RECOVERY=1 ' + command
            if args.diagnostic_compaction_trigger is not None:
                command = f'TIRX_DIAGNOSTIC_COMPACTION_TRIGGER={args.diagnostic_compaction_trigger} ' + command
            if args.diagnostic_token_budget is not None:
                command = f'TIRX_DIAGNOSTIC_TOKEN_BUDGET={args.diagnostic_token_budget} ' + command
            if args.diagnostic_max_turns is not None:
                command = f'TIRX_DIAGNOSTIC_MAX_TURNS={args.diagnostic_max_turns} ' + command
            state('SUBMITTING_OR_RUNNING', allocation=allocation, launch_log=str(log))
            with log.open('w') as stream:
                result = remote(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode == 0:
                state('SUCCEEDED', allocation=allocation, launch_log=str(log))
                return
            detail = log.read_text(errors='replace')[-8000:]
            if ('DUE TO PREEMPTION' in detail or 'Job is pending execution' in detail
                    or 'Expired or invalid job' in detail):
                if mode != 'cpu':
                    state('INTERRUPTED', allocation=allocation, launch_log=str(log))
                    return
                state('WAITING_AFTER_PREEMPTION', allocation=allocation, launch_log=str(log))
                time.sleep(POLL_SECONDS)
                continue
            state('FAILED', allocation=allocation, exit_code=result.returncode,
                  launch_log=str(log), error=detail)
            return


if __name__ == '__main__':
    main()
