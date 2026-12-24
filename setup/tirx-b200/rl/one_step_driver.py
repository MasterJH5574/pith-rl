"""Own an isolated Ray session and run the existing train loop: one update (run_one_step_pithtrain.sh), or
TIRX_ASYNC_STEPS asynchronous updates (run_async_pithtrain.sh, examples/tirx_agent/async_steps.py)."""
import json
import os
from pathlib import Path
import sys

if os.environ.get('TIRX_DRY_RUN') == '1':
    # No GPU: some kernel modules read the device's architecture when they are imported.
    import types
    import torch
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_capability = lambda *_, **__: (10, 0)
    torch.cuda.get_device_properties = lambda *_, **__: types.SimpleNamespace(
        name='dry run', major=10, minor=0, multi_processor_count=148, total_memory=150 * 2**30)

import ray
from slime.utils.arguments import parse_args
from slime.observability.logging_utils import configure_logger

check_only = '--check-only' in sys.argv
if check_only:
    sys.argv.remove('--check-only')
args, restore = parse_args(return_restore_plan=True)
output = Path(os.environ['TIRX_RL_OUTPUT'])
async_steps = int(os.environ['TIRX_ASYNC_STEPS']) if os.environ.get('TIRX_ASYNC_STEPS') else None
# Groups in flight, and so groups per step (run_async_pithtrain.sh, async_steps.py).
groups = int(os.environ.get('TIRX_GROUPS_IN_FLIGHT') or 1)
output.mkdir(parents=True, exist_ok=True)
(output / 'parsed-args.json').write_text(json.dumps(vars(args), indent=2, default=str))
if check_only:
    print('Single-update CLI and eval configuration parsed successfully', flush=True)
    sys.exit(0)

# Mandatory gates belong to this launch, not to an operator's recollection.
if args.train_backend != 'pithtrain':
    raise RuntimeError('TIRx training runs on the PithTrain backend')
report = json.loads(Path(os.environ['TIRX_CONTEXT_REPLAY_RESULT']).read_text())
# The engines run the inference recipe; the gate's capture must have run it at their TP size.
from examples.tirx_agent.rollout_recipe import training_recipe
from examples.tirx_agent.one_step import require_rollout_correction
from examples.tirx_agent.probability_alignment import validate_group_report, validate_pithtrain_broad_report
from examples.tirx_agent.alignment_policy import hold_options, run_policy
from examples.tirx_agent.async_steps import require_async_scope, require_training_context
recipe = training_recipe(args)
require_rollout_correction(args)
print('Inference recipe:', recipe, flush=True)
distributed = args.pithtrain.distributed
layout = {'pp': distributed.pipeline_parallel_size, 'cp': distributed.context_parallel_size}
# The replay's measured values are held against this run's limits, whatever they are.
limits, (hold_seconds, no_answer) = run_policy(), hold_options()
print('Alignment policy:', json.dumps(limits), f'; a failed batch waits {hold_seconds:.0f} s for a decision, then: {no_answer}', flush=True)
evidence = dict(limits=limits, directory=Path(os.environ['TIRX_CONTEXT_REPLAY_RESULT']).parent)
if report.get('kind') == 'group_replay':
    # Group evidence (episode_alignment.py summarize) in place of a single capture.
    measured = validate_group_report(report, args.hf_checkpoint, recipe, trainer='pithtrain', layout=layout, **evidence)
else:
    measured = validate_pithtrain_broad_report(report, args.hf_checkpoint, layout, recipe=recipe, **evidence)
print('Replay evidence measured:', json.dumps(measured), flush=True)
if async_steps is not None:
    require_async_scope(args, async_steps, groups)
elif (args.num_rollout, args.global_batch_size, args.n_samples_per_prompt) != (1, 20, 20):
    raise RuntimeError('Unexpected scope: only one update on twenty fresh siblings is authorized')
require_training_context(args.rollout_max_context_len, args.pithtrain.training.sequence_length)
# Under slime's rollout correction (--use-tis) the run takes the frozen trainer's old log-probs and
# corrects the train/inference gap with the TIS weights; SGLang's would count that gap twice.
if args.normalize_advantages or args.use_rollout_logprobs or not args.use_tis:
    raise RuntimeError('Require episode normalization and the backend\'s validated old-log-prob source')
if (args.rollout_data_postprocess_path != 'examples.tirx_agent.one_step.guard_frozen_batch_pithtrain'
        or args.custom_pithtrain_before_optimizer_step_hook_path
        != 'examples.tirx_agent.one_step.guard_optimizer_step_pithtrain'
        or args.held_batch_path != 'examples.tirx_agent.alignment_hold.settle'):
    raise RuntimeError('The run requires its replay and optimizer guards')
# Ray workers inherit explicit experiment environment, never another user's Ray
# cluster. The enclosing Slurm step supplies the verified idle GPUs.
env = {name: value for name, value in os.environ.items()
       if name.startswith('TIRX_') or name in ('PYTHONPATH', 'SLURM_JOB_ID', 'SLURM_JOB_UID',
           'SLURM_JOB_USER', 'PITH_TIRX_JUDGE_WAIT_SECONDS', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE',
           # W&B's host, mode and credentials file for the trainer ranks' shared-mode runs.
           'WANDB_BASE_URL', 'WANDB_MODE', 'NETRC')}
import tempfile
# The launcher's node-local per-step directory; used as is, since Ray's socket paths must stay short.
ray_dir = os.environ.get('TIRX_RAY_TEMP') or tempfile.mkdtemp(prefix='pith-rl-one-step-')
ray_address = os.environ.get('TIRX_RAY_ADDRESS')
if ray_address:  # a multi-node step started the cluster; this process is a client on its head node
    ray.init(address=ray_address, runtime_env={'env_vars': env})
else:
    ray.init(address='local', num_gpus=int(os.environ.get('TIRX_RAY_NUM_GPUS', '6')), num_cpus=24,
        include_dashboard=False, _temp_dir=ray_dir, runtime_env={'env_vars': env})
if os.environ.get('TIRX_DRY_RUN') == '1':
    # Every check has passed and Ray spans the nodes. No actor starts; a small file stands in for the checkpoint.
    nodes = sorted((node['NodeManagerHostname'], node['Resources'].get('GPU', 0)) for node in ray.nodes() if node['Alive'])
    if [gpus for _, gpus in nodes] != [8, 8]:
        raise RuntimeError(f'Ray does not span two nodes of eight GPUs: {nodes}')
    for path in (Path(args.load, 'torch-dcp', '00000000', '.metadata'), Path(args.hf_checkpoint, 'config.json')):
        if not path.is_file():
            raise RuntimeError(f'The container does not see {path}')
    if args.use_wandb and args.wandb_mode == 'online':
        import subprocess
        subprocess.run([sys.executable, 'setup/tirx-b200/rl/wandb_login_check.py', args.wandb_host], check=True)
    Path(args.save).mkdir(parents=True, exist_ok=True)
    Path(args.save, 'dry-run').write_text('no checkpoint')
    (output / 'driver-result.json').write_text(json.dumps({'status': 'dry_run', 'ray_nodes': nodes}, indent=2))
    ray.shutdown()
    sys.exit(0)
ranks = args.actor_num_nodes * args.actor_num_gpus_per_node
updates = async_steps or 1
# A resumed asynchronous run (run_async_pithtrain.sh, TIRX_RESUME=1) continues from the committed
# step of its checkpoint root: rollouts start .. N - 1 run here, the earlier ones were trained and
# verified by the attempts before it. The step count stays N in total.
start = 0
if async_steps is not None and getattr(args, 'commit_checkpoints', False):
    from slime.data.checkpoint import committed_resume
    commit = committed_resume(args)
    if commit is not None:
        start = commit['step']
        if commit['num_rollout'] != async_steps or start >= async_steps:
            raise RuntimeError(f'Checkpoint of step {start} of {commit["num_rollout"]} cannot resume a '
                               f'{async_steps}-step run')
        print(f'Resuming from committed step {start} of {async_steps} (rollout {start - 1} trained, '
              f'serving version {commit["weight_version"]})', flush=True)
if async_steps is not None:
    print(f'Saving every {args.save_interval} update(s) to {args.save}'
          + (' (committed, latest kept)' if getattr(args, 'commit_checkpoints', False) else ''), flush=True)
if os.environ.get('TIRX_CHECKPOINT_ROOT'):
    # Slurm's SIGTERM (preemption, cancel) unwinds the driver, so train.main releases the root's
    # lease and a relaunch need not wait for it to go stale.
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
step_results = None
if async_steps is not None:
    # Per-step driver-result.json and rollout timeline, refreshed while the run goes.
    import threading
    from async_step_results import summarize
    stop = threading.Event()

    def refresh_steps():
        while not stop.wait(300):
            try:
                summarize(output, async_steps, ranks, groups, start)
            except Exception as error:
                print('Per-step results not refreshed:', repr(error), flush=True)

    step_results = threading.Thread(target=refresh_steps, name='tirx-step-results', daemon=True)
    step_results.start()
from actor_watch import start as watch_actors
actors_watched = watch_actors(output)
try:
    from train import main
    from examples.tirx_agent.async_steps import step_output
    configure_logger()
    main(args, restore)
    from examples.tirx_agent.alignment_hold import stopped_result
    stopped = stopped_result(output, start, updates)
    if stopped is not None:
        (output / 'driver-result.json').write_text(json.dumps(stopped, indent=2))
        print('STOPPED by the alignment check:', json.dumps(stopped), flush=True)
        sys.exit(0)
    probe_name = 'post-update-probe.json'
    probe = json.loads((output / probe_name).read_text())
    if probe['status'] != 'passed':
        raise RuntimeError('Synchronized weights did not pass generation probe')
    if probe.get('weight_version') != str(updates + 1):
        raise RuntimeError(f'Engines do not serve weight version {updates + 1} after {updates} updates')
    skipped = []
    for rollout_id in range(start, updates):
        directory = step_output(output, args.num_rollout, rollout_id)
        # A step whose groups were all withheld (too many ungraded siblings) skips its update on
        # every rank (one_step.guard_optimizer_step_pithtrain); its fresh replay says so.
        withheld = async_steps is not None and json.loads(
            (directory / 'fresh-replay-rank-0.json').read_text()).get('withheld', False)
        for rank in range(ranks):
            completion = json.loads((directory / f'optimizer-completed-rank-{rank}.json').read_text())
            if completion['status'] != ('skipped' if withheld else 'completed'):
                raise RuntimeError(f'Optimizer completion is unverified on rank {rank} of rollout {rollout_id}')
        if withheld:
            skipped.append(rollout_id)
    result = {'status': 'passed', 'optimizer_updates_requested': updates,
        'optimizer_updates_completed': updates - len(skipped), 'optimizer_updates_skipped': skipped,
        'probe': probe_name, 'probe_status': probe['status'], 'weight_version': probe.get('weight_version')}
    if start:
        result.update(resumed_from_step=start, optimizer_updates_this_attempt=updates - start)
    if async_steps is not None:
        result['save_interval'] = args.save_interval
    if async_steps is not None:
        steps = summarize(output, async_steps, ranks, groups, start)
        result['steps'] = [step['status'] for step in steps]
        # How often an ungraded episode was excluded, per step, and which groups were withheld.
        result['excluded_episodes_per_step'] = [step.get('excluded_count', 0) for step in steps]
        result['withheld_groups'] = sorted(g for step in steps for g in step.get('withheld_groups', []))
        if result['steps'] != ['passed'] * (async_steps - start):
            raise RuntimeError(f'Per-step verdicts are not all passed: {result["steps"]}')
    (output / 'driver-result.json').write_text(json.dumps(result, indent=2))
finally:
    actors_watched.set()
    if step_results is not None:
        stop.set()
        try:
            summarize(output, async_steps, ranks, groups, start)
        except Exception as error:
            print('Per-step results not written:', repr(error), flush=True)
    ray.shutdown()
