"""Scope of the asynchronous multi-step TIRx run on the PithTrain backend (run_async_pithtrain.sh).

The run is slime's fully-async layout as parity/run-qwen3-30B-A3B-rl-pithtrain.sh sets it with
ASYNC=1: the fully-async rollout worker generates the next group while the trainer steps, and every
new policy is broadcast into the engines over NCCL. Three settings differ from that script, each
because a TIRx episode is a long multi-turn agent episode rather than one math response:

- --flush-cache-interval 0. A flushing sync aborts in-flight requests, and an aborted TIRx turn
  cannot resume (core.py ends the episode ungraded). Every sync after the first therefore pauses
  generation in place, as PipelineRL and slime's in-place mode do, and an episode may continue under
  the next policy. Each token keeps the log-prob of the policy that sampled it.
- slime's TIS/MIS correction (--use-tis) on the trainer's own old log-probs, which the alignment
  guard also checks, instead of --use-rollout-logprobs. slime refuses both at once.
- --sglang-server-concurrency 20. Main sizes the worker to one step's worth of requests (256 over
  two engines is 64 groups x 8, the step's batch); one TIRx step is one group of 20 siblings. The
  worker then keeps one group in flight and at most one finished group queued, so a group trains at
  most one policy behind the one that started it.

Torch-free, so the launch checks and the step layout are tested without the training stack.
"""
from pathlib import Path

FULLY_ASYNC = 'slime.rollout.fully_async_rollout.generate_rollout_fully_async'
EVAL_FUNCTION = 'slime.rollout.sglang_rollout.generate_rollout'
DATA_SOURCE = 'examples.tirx_agent.one_step.BoundedGroupDataSource'
GROUP_SIZE = 20


def step_output(output, num_rollout, rollout_id):
    """Where the guards of one rollout write: the run directory itself for the one-step run (as
    before), steps/rollout-<id>/ when the run authorizes several updates."""
    output = Path(output)
    return output if num_rollout == 1 else output / 'steps' / f'rollout-{rollout_id}'


def allows_policy_crossing(args):
    """True when a weight sync pauses in-flight generation in place (--flush-cache-interval other
    than 1), so one episode, and one group, may span consecutive policy versions."""
    return getattr(args, 'flush_cache_interval', 1) != 1


def require_async_scope(args, steps):
    """Refuse any launch that is not the authorized asynchronous run of `steps` updates."""
    problems = []

    def expect(name, value):
        if getattr(args, name, None) != value:
            problems.append(f'--{name.replace("_", "-")} {getattr(args, name, None)!r}, expected {value!r}')

    if steps < 1:
        problems.append(f'{steps} steps')
    for name, value in dict(num_rollout=steps, rollout_batch_size=1, n_samples_per_prompt=GROUP_SIZE,
                            global_batch_size=GROUP_SIZE, rollout_function_path=FULLY_ASYNC,
                            eval_function_path=EVAL_FUNCTION, data_source_path=DATA_SOURCE,
                            update_weight_transport='nccl', eval_interval=steps,
                            use_tis=True, use_rollout_logprobs=False).items():
        expect(name, value)
    if getattr(args, 'colocate', False) or getattr(args, 'offload_train', False):
        problems.append('the async trainer must stay resident on GPUs of its own (no --colocate, --no-offload-train)')
    if getattr(args, 'flush_cache_interval', 1) > 0:
        problems.append('--flush-cache-interval must be <= 0: an aborted TIRx turn cannot resume')
    engines = max(1, args.rollout_num_gpus // args.rollout_num_gpus_per_engine)
    if args.sglang_server_concurrency * engines != GROUP_SIZE:
        problems.append(f'{args.sglang_server_concurrency} requests x {engines} engines in flight; '
                        f'one step is {GROUP_SIZE} siblings')
    if (getattr(args, 'train_env_vars', None) or {}).get('SLIME_ENABLE_EXPANDABLE_SEGMENTS') != '1':
        problems.append('the async trainer runs with expandable segments (--train-env-vars)')
    interval = getattr(args, 'save_interval', None)
    if not getattr(args, 'save', None) or not interval or interval < 1 or interval > steps:
        problems.append('save the final checkpoint: --save and --save-interval between 1 and the step count')
    if problems:
        raise ValueError('Not the authorized asynchronous TIRx run: ' + '; '.join(problems))
