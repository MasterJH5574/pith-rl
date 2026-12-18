"""Own an isolated Ray session and run the existing train loop: one update (run_one_step*.sh),
TIRX_ASYNC_STEPS asynchronous updates (run_async_pithtrain.sh, examples/tirx_agent/async_steps.py), or
TIRX_SMOKE_STEPS colocated updates on one node (run_smoke_pithtrain.sh)."""
import json
import os
from pathlib import Path
import sys

import ray
from slime.utils.arguments import parse_args
from slime.observability.logging_utils import configure_logger

check_only = '--check-only' in sys.argv
startup_only = '--startup-only' in sys.argv
if startup_only:
    sys.argv.remove('--startup-only')
if check_only:
    sys.argv.remove('--check-only')
args, restore = parse_args(return_restore_plan=True)
output = Path(os.environ['TIRX_RL_OUTPUT'])
async_steps = int(os.environ['TIRX_ASYNC_STEPS']) if os.environ.get('TIRX_ASYNC_STEPS') else None
smoke_steps = int(os.environ['TIRX_SMOKE_STEPS']) if os.environ.get('TIRX_SMOKE_STEPS') else None
if async_steps is not None and smoke_steps is not None:
    raise RuntimeError('Set TIRX_ASYNC_STEPS or TIRX_SMOKE_STEPS, not both')
# Groups in flight, and so groups per step (run_async_pithtrain.sh, async_steps.py).
groups = int(os.environ.get('TIRX_GROUPS_IN_FLIGHT') or 1)
output.mkdir(parents=True, exist_ok=True)
(output / 'parsed-args.json').write_text(json.dumps(vars(args), indent=2, default=str))
if check_only:
    print('Single-update CLI and eval configuration parsed successfully', flush=True)
    sys.exit(0)

# Mandatory gates belong to this launch, not to an operator's recollection.
if startup_only:
    if args.num_rollout != 0 or args.data_source_path != 'examples.tirx_agent.one_step.NoTrainingDataSource':
        raise RuntimeError('Startup validation requires zero updates and no training admission')
    if args.start_rollout_id != 0 or getattr(args, 'update_weight_start_version', None) not in (None, 0):
        raise RuntimeError('Startup validation must use the initial frozen checkpoint')
else:
    report = json.loads(Path(os.environ['TIRX_CONTEXT_REPLAY_RESULT']).read_text())
    # The engines run the inference recipe; the gate's capture must have run it at their TP size.
    from examples.tirx_agent.rollout_recipe import training_recipe
    from examples.tirx_agent.one_step import require_rollout_correction
    recipe = training_recipe(args)
    require_rollout_correction(args)
    print('Inference recipe:', recipe, flush=True)
    if report.get('kind') == 'group_replay':
        # Group evidence (episode_alignment.py summarize) in place of a single capture.
        from examples.tirx_agent.probability_alignment import validate_group_report
        layout = None
        if args.train_backend == 'pithtrain':
            from slime.utils.misc import load_function
            dist_cfg = load_function(args.pithtrain_config).distributed
            layout = {'pp': dist_cfg.pipeline_parallel_size, 'cp': dist_cfg.context_parallel_size}
        validate_group_report(report, args.hf_checkpoint, recipe, trainer=args.train_backend, layout=layout)
    elif args.train_backend == 'pithtrain':
        from examples.tirx_agent.probability_alignment import validate_pithtrain_broad_report
        from slime.utils.misc import load_function
        dist_cfg = load_function(args.pithtrain_config).distributed
        validate_pithtrain_broad_report(report, args.hf_checkpoint,
            {'pp': dist_cfg.pipeline_parallel_size, 'cp': dist_cfg.context_parallel_size},
            recipe=recipe)
    else:
        from examples.tirx_agent.probability_alignment import validate_broad_report
        validate_broad_report(report, args.hf_checkpoint, recipe=recipe)
    if async_steps is not None:
        if args.train_backend != 'pithtrain':
            raise RuntimeError('The asynchronous run is the PithTrain arm')
        from examples.tirx_agent.async_steps import require_async_scope
        require_async_scope(args, async_steps, groups)
    elif smoke_steps is not None:
        if args.train_backend != 'pithtrain':
            raise RuntimeError('The colocated smoke run is the PithTrain arm')
        from examples.tirx_agent.async_steps import require_smoke_scope
        require_smoke_scope(args, smoke_steps)
    elif (args.num_rollout, args.global_batch_size, args.n_samples_per_prompt) != (1, 20, 20):
        raise RuntimeError('Unexpected scope: only one update on twenty fresh siblings is authorized')
pithtrain = args.train_backend == 'pithtrain'
# Under slime's rollout correction (--use-tis) both arms take the frozen trainer's old log-probs and
# correct the train/inference gap with the TIS weights; SGLang's would count that gap twice.
if args.normalize_advantages or args.use_rollout_logprobs or not args.use_tis:
    raise RuntimeError('Require episode normalization and the backend\'s validated old-log-prob source')
if pithtrain and (args.rollout_data_postprocess_path != 'examples.tirx_agent.one_step.guard_frozen_batch_pithtrain'
        or args.custom_pithtrain_before_optimizer_step_hook_path
        != 'examples.tirx_agent.one_step.guard_optimizer_step_pithtrain'):
    raise RuntimeError('The PithTrain arm requires its replay and optimizer guards')
# Ray workers inherit explicit experiment environment, never another user's Ray
# cluster. The enclosing Slurm step supplies the verified idle GPUs (eight for the Megatron arm).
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
ranks = args.actor_num_nodes * args.actor_num_gpus_per_node
updates = 0 if startup_only else async_steps or smoke_steps or 1
# A resumed asynchronous run (run_async_pithtrain.sh, TIRX_RESUME=1) continues from the committed
# step of its checkpoint root: rollouts start .. N - 1 run here, the earlier ones were trained and
# verified by the attempts before it. The step count stays N in total.
start = 0
multi_steps = async_steps if async_steps is not None else smoke_steps
if multi_steps is not None and getattr(args, 'commit_checkpoints', False):
    from slime.data.checkpoint import committed_resume
    commit = committed_resume(args)
    if commit is not None:
        start = commit['step']
        if commit['num_rollout'] != multi_steps or start >= multi_steps:
            raise RuntimeError(f'Checkpoint of step {start} of {commit["num_rollout"]} cannot resume a '
                               f'{multi_steps}-step run')
        print(f'Resuming from committed step {start} of {multi_steps} (rollout {start - 1} trained, '
              f'serving version {commit["weight_version"]})', flush=True)
if multi_steps is not None and args.save:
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
try:
    from train import main
    from examples.tirx_agent.async_steps import step_output
    configure_logger()
    main(args, restore)
    probe_name = 'initial-sync-probe.json' if startup_only else 'post-update-probe.json'
    probe = json.loads((output / probe_name).read_text())
    if probe['status'] != 'passed':
        raise RuntimeError('Synchronized weights did not pass generation probe')
    if not startup_only and probe.get('weight_version') != str(updates + 1):
        raise RuntimeError(f'Engines do not serve weight version {updates + 1} after {updates} updates')
    if startup_only and (output / 'train').exists():
        raise RuntimeError('Startup check unexpectedly admitted training episodes')
    skipped = []
    for rollout_id in range(start, updates):
        directory = step_output(output, args.num_rollout, rollout_id)
        # A step whose groups were all withheld (too many ungraded siblings) skips its update on
        # every rank (one_step.guard_optimizer_step_pithtrain); its fresh replay says so.
        withheld = (async_steps or smoke_steps) is not None and json.loads(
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
    if multi_steps is not None:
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
    if step_results is not None:
        stop.set()
        try:
            summarize(output, async_steps, ranks, groups, start)
        except Exception as error:
            print('Per-step results not written:', repr(error), flush=True)
    ray.shutdown()
