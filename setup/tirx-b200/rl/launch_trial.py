"""Start a short training trial on the two nodes of a running allocation, from the login node.

One step with a task on each node, the first the trainer's and the second the engine's, built by the shared launcher
(defer_cpu_validation.pithtrain_command) and running trial_step.sh. Without --go it checks the inputs and prints the
command. With --go it runs the step in the foreground, its output in a file, and afterwards removes what a killed
step left on its two nodes. --dry-run is the whole chain without a GPU or a judge request: the containers, the
executor and task image, the NumSim layer, Ray over the two nodes, the W&B login from both sides of the container,
every launch check and the driver's arguments; it stops where the trainer would start.

usage: launch_trial.py --job JOB --nodes TRAINER,ENGINE --arm-dir DIR --config FILE --replay FILE --step0 DIR
         --venv DIR --pithtrain-src DIR [--name NAME] [--steps 2] [--prompt-data FILE] [--dry-run] [--go]
         [--alignment-policy NAME] [--alignment-limits JSON] [--alignment-wait MINUTES] [--alignment-no-answer stop|skip]
         (examples/tirx_agent/alignment_policy.py)
         [--no-check-engine-weights]  do not compare them after every sync (examples/tirx_agent/engine_weights.py)
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(CHECKOUT)]
from defer_cpu_validation import pithtrain_command  # noqa: E402
from examples.tirx_agent.alignment_policy import hold_options, run_policy  # noqa: E402

ROWS = 'setup/tirx-b200/rl/data/t{episode_turns}-c{context_tokens}/trial.jsonl'
HOURS_PER_STEP = 2.5  # the trial's groups took 2.0 to 2.7 hours without a trainer


def slurm(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def problems(args):
    """What is wrong with the inputs, without starting anything."""
    found = [f'{path} is missing' for path in (
        args.arm_dir / 'executor.json', args.arm_dir / 'task-runtime.json', args.config, args.replay,
        args.step0 / 'torch-dcp/00000000/.metadata', args.venv / 'environment-versions.json',
        args.pithtrain_src / 'pithtrain/modules/training.py', CHECKOUT / args.prompt_data) if not path.exists()]
    if len(set(args.nodes.split(','))) != 2:
        found.append('--nodes names the trainer node and the engine node')
    if not found:
        rows = [json.loads(line) for line in (CHECKOUT / args.prompt_data).read_text().splitlines()]
        if len(rows) < args.steps:
            print(f'Note: {len(rows)} rows for {args.steps} updates; the first ones repeat')
        if json.loads(args.config.read_text())['runtime_id'] != json.loads((args.arm_dir / 'executor.json').read_text())['runtime_id']:
            found.append('the config and the executor name different runtimes')
    return found


def allocation_problems(args):
    """What stands against the step in the allocation now."""
    line = slurm('squeue', '-h', '-j', args.job, '-o', '%T %N %L').split()
    if not line or line[0] != 'RUNNING':
        return [f'job {args.job} is not running']
    nodes = slurm('scontrol', 'show', 'hostnames', line[1]).split()
    found = [f'{node} is not in job {args.job} ({", ".join(nodes)})' for node in args.nodes.split(',') if node not in nodes]
    days, clock = line[2].split('-') if '-' in line[2] else ('0', line[2])
    parts = [int(part) for part in clock.split(':')]
    left = int(days) * 24 + sum(part / 60 ** i for i, part in enumerate(([0] * (3 - len(parts)) + parts)))
    needed = 1 if args.dry_run else 0.5 + HOURS_PER_STEP * args.steps
    if left < needed:
        found.append(f'job {args.job} has {left:.1f} hours left; the trial may need {needed}')
    return found


def alignment_options(args):
    """The run's alignment options that were given, by their variable's name."""
    return {f'TIRX_ALIGNMENT_{name}': value for name, value in (
        ('POLICY', args.alignment_policy), ('LIMITS', args.alignment_limits), ('WAIT_MINUTES', args.alignment_wait),
        ('NO_ANSWER', args.alignment_no_answer)) if value is not None}


def command(args):
    environment = ''.join(f'{name}={shlex.quote(str(value))} ' for name, value in (
        ('TRIAL_ARM_DIR', args.arm_dir), ('TRIAL_CONFIG', args.config), ('TRIAL_NAME', args.name),
        *alignment_options(args).items(), ('TIRX_CHECK_ENGINE_WEIGHTS', int(args.check_engine_weights))))
    return pithtrain_command('async-pithtrain', args.job, args.nodes, str(args.replay), str(args.step0), steps=args.steps,
                             prompt_data=args.prompt_data, checkout=str(CHECKOUT), pithtrain_src=str(args.pithtrain_src),
                             venv=str(args.venv), step_script='trial_step.sh', extra_environment=environment,
                             dry_run=args.dry_run)


def clean(args, step):
    """End the sandbox steps that the step `<job>.<step>` started and remove what it left on its nodes: only steps
    and paths that carry its job and its step. scancel kills a step at once, so its own exit trap did not run."""
    job, number = step.split('.')
    subprocess.run([sys.executable, str(HERE / 'cancel_sandbox_steps.py'), '--job', job,
                    '--state-root', f'/tmp/tirx-run-{step}/output/workers'])
    script = (f'for path in /tmp/tirx-run-{step} /tmp/pith-rl-tirx-enroot-{job}-{number} '
              f'/tmp/pith-rl-numsim-layer-$UID-{job}-{number} /tmp/pith-rl-tirx-enroot-$UID-{job}/training-etc-{number}.*; do '
              '[ -e "$path" ] || continue; '
              'if [ -e "$path/output/keep-checkpoint" ]; then echo "$(hostname): results and weights kept in $path/output"; '
              'elif [ -e "$path/output" ]; then rm -rf "$path/output/checkpoint"; echo "$(hostname): results kept in $path/output"; '
              'else chmod -R u+w "$path"; rm -rf "$path"; echo "$(hostname): removed $path"; fi; done')
    for node in args.nodes.split(','):
        subprocess.run(['env', '-u', 'SLURM_OVERLAP', 'srun', f'--jobid={args.job}', '--partition=lowprio', '--exact',
                        '--mpi=none', '--nodes=1', f'--nodelist={node}', '--ntasks=1', '--cpus-per-task=1', '--mem=2G',
                        '--gres=none', '--time=20', '--job-name=pith-rl/trial-clean', 'bash', '-c', script], stdin=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True, help='The raw job id, as squeue -o %%A prints it')
    parser.add_argument('--nodes', required=True)
    for name in ('arm-dir', 'config', 'replay', 'step0', 'venv', 'pithtrain-src'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--name', default=time.strftime('trial-%Y%m%d', time.gmtime()))
    parser.add_argument('--steps', type=int, default=2, choices=(1, 2, 3))
    parser.add_argument('--prompt-data')
    for name in ('policy', 'limits', 'wait', 'no-answer'):
        parser.add_argument('--alignment-' + name)
    parser.add_argument('--check-engine-weights', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--go', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'\d+', args.job) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', args.name):
        parser.error('--job is a raw job id; --name is letters, digits, "_" and "-"')
    try:
        print('Alignment policy:', json.dumps(run_policy(alignment_options(args))))
        hold_options(alignment_options(args))
    except ValueError as error:
        parser.error(str(error))
    for name in ('arm_dir', 'config', 'replay', 'step0', 'venv', 'pithtrain_src'):
        setattr(args, name, getattr(args, name).resolve())
    if args.prompt_data is None:
        args.prompt_data = ROWS.format(**json.loads(args.config.read_text()))
    found = problems(args) + (allocation_problems(args) if args.go else [])
    if found:
        sys.exit('Not started: ' + '; '.join(found))
    line = command(args)
    print(line, flush=True)
    if not args.go:
        return
    log = CHECKOUT / 'workspace/async-pithtrain' / f'launch-{args.name}-{args.job}-{int(time.time())}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    print('Output:', log, flush=True)
    with log.open('w') as file:
        process = subprocess.Popen(['bash', '-c', 'exec ' + ('env ' + line)], stdin=subprocess.DEVNULL, stdout=file, stderr=file)
        step = None
        while process.poll() is None:
            if step is None and (match := re.search(rf'^\[trial ({args.job}\.\d+)\]', log.read_text(), re.MULTILINE)):
                step = match[1]
                print(f'Step {step}; results: {CHECKOUT}/workspace/async-pithtrain/{step}; W&B run {args.name}-{step}', flush=True)
            time.sleep(5)
    print(f'srun returned {process.returncode}', flush=True)
    if step is None and (match := re.search(rf'^\[trial ({args.job}\.\d+)\]', log.read_text(), re.MULTILINE)):
        step = match[1]
    if process.returncode and step:
        if slurm('squeue', '-h', '-j', args.job, '-o', '%T').strip() == 'RUNNING':
            clean(args, step)
        else:
            print(f'Job {args.job} has ended (preempted?), and its nodes\' /tmp with it. Start again in a new allocation.')
    sys.exit(process.returncode)


if __name__ == '__main__':
    main()
