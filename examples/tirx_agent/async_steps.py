"""Scope of the asynchronous multi-step TIRx run on the PithTrain backend (run_async_pithtrain.sh).

The run is slime's fully-async layout as parity/run-qwen3-30B-A3B-rl-pithtrain.sh sets it with
ASYNC=1: the fully-async rollout worker generates the next groups while the trainer steps, and every
new policy is broadcast into the engines over NCCL. Three settings differ from that script, each
because a TIRx episode is a long multi-turn agent episode rather than one math response:

- --flush-cache-interval 0. A flushing sync aborts in-flight requests, and an aborted TIRx turn
  cannot resume (core.py ends the episode ungraded). Every sync after the first therefore pauses
  generation in place, as PipelineRL and slime's in-place mode do, and an episode may continue under
  the next policy. Each token keeps the log-prob of the policy that sampled it.
- slime's TIS/MIS correction (--use-tis) on the trainer's own old log-probs, which the alignment
  guard also checks, instead of --use-rollout-logprobs. slime refuses both at once.
- --sglang-server-concurrency 20 x G for G groups in flight (TIRX_GROUPS_IN_FLIGHT, 1 or 2).

Checkpoints never wait for the groups in flight (--save-without-drain, which ASYNC=1 does not
set): a group takes hours, so draining would idle the trainer and hold back the weight update. The
save records every group not yet trained on as unconsumed prompts; a resume regenerates them.

Groups in flight. slime's AsyncRolloutWorker keeps sglang_server_concurrency x engines /
n_samples_per_prompt groups in flight, and stops admitting new ones while as many finished groups
wait in its queue. Main sizes that pool to one step's batch (256 requests over two engines is 64
groups x 8, the --rollout-batch-size); this run follows the same rule, so G groups in flight means
--rollout-batch-size G and --global-batch-size 20 x G: each optimizer step trains on G groups, one
step per rollout as before. Keeping G in flight while a step trains only one would make the
worker's lag grow with G instead (the pool stays full while steps consume one group each).

Staleness. slime has no staleness limit of its own: the bound follows from that pool. With G = 1 a
group starts when the previous one is collected and trains at most one policy behind
(staleness <= 1). With G = 2 a group usually starts while the previous step's two groups train,
so it trains one policy behind; when the other slot finishes two groups first (one group laps
it), it trains two behind. staleness_bound(G) = G is what async_step_results.py checks each step
against; a step beyond it is recorded as failed, since the alignment guard alone would not say why.

Torch-free, so the launch checks and the step layout are tested without the training stack.
"""
from pathlib import Path

FULLY_ASYNC = 'slime.rollout.fully_async_rollout.generate_rollout_fully_async'
EVAL_FUNCTION = 'slime.rollout.sglang_rollout.generate_rollout'
DATA_SOURCE = 'examples.tirx_agent.one_step.BoundedGroupDataSource'
GROUP_SIZE = 20
# Groups the worker may keep in flight. Two is what the two-node layout's sandbox slots (24 per
# node, 4 CPUs and 16 GB each) and one TP8 engine carry; more needs another node.
MAX_GROUPS_IN_FLIGHT = 2


def step_output(output, num_rollout, rollout_id):
    """Where the guards of one rollout write: the run directory itself for the one-step run (as
    before), steps/rollout-<id>/ when the run authorizes several updates."""
    output = Path(output)
    return output if num_rollout == 1 else output / 'steps' / f'rollout-{rollout_id}'


def allows_policy_crossing(args):
    """True when a weight sync pauses in-flight generation in place (--flush-cache-interval other
    than 1), so one episode, and one group, may span consecutive policy versions."""
    return getattr(args, 'flush_cache_interval', 1) != 1


def staleness_bound(groups):
    """How many policies behind the trainer a group may have started (see the module docstring)."""
    return groups


def require_async_scope(args, steps, groups=1):
    """Refuse any launch that is not the authorized asynchronous run of `steps` updates with
    `groups` groups in flight, each step training on all of them."""
    problems = []

    def expect(name, value):
        if getattr(args, name, None) != value:
            problems.append(f'--{name.replace("_", "-")} {getattr(args, name, None)!r}, expected {value!r}')

    if steps < 1:
        problems.append(f'{steps} steps')
    if groups not in range(1, MAX_GROUPS_IN_FLIGHT + 1):
        problems.append(f'{groups} groups in flight; authorized 1 to {MAX_GROUPS_IN_FLIGHT}')
    for name, value in dict(num_rollout=steps, rollout_batch_size=groups, n_samples_per_prompt=GROUP_SIZE,
                            global_batch_size=GROUP_SIZE * groups, rollout_function_path=FULLY_ASYNC,
                            eval_function_path=EVAL_FUNCTION, data_source_path=DATA_SOURCE,
                            update_weight_transport='nccl', eval_interval=steps,
                            use_tis=True, use_rollout_logprobs=False, save_without_drain=True).items():
        expect(name, value)
    if getattr(args, 'colocate', False) or getattr(args, 'offload_train', False):
        problems.append('the async trainer must stay resident on GPUs of its own (no --colocate, --no-offload-train)')
    if getattr(args, 'flush_cache_interval', 1) > 0:
        problems.append('--flush-cache-interval must be <= 0: an aborted TIRx turn cannot resume')
    engines = max(1, args.rollout_num_gpus // args.rollout_num_gpus_per_engine)
    if args.sglang_server_concurrency * engines != GROUP_SIZE * groups:
        problems.append(f'{args.sglang_server_concurrency} requests x {engines} engines in flight; '
                        f'{groups} groups in flight are {GROUP_SIZE * groups} siblings')
    if (getattr(args, 'train_env_vars', None) or {}).get('SLIME_ENABLE_EXPANDABLE_SEGMENTS') != '1':
        problems.append('the async trainer runs with expandable segments (--train-env-vars)')
    interval = getattr(args, 'save_interval', None)
    if not getattr(args, 'save', None) or not interval or interval < 1 or interval > steps:
        problems.append('save the final checkpoint: --save and --save-interval between 1 and the step count')
    if problems:
        raise ValueError('Not the authorized asynchronous TIRx run: ' + '; '.join(problems))


SMOKE_ROLLOUT = 'slime.rollout.sglang_rollout.generate_rollout'
# Updates the colocated smoke run (run_smoke_pithtrain.sh) may take: enough to see a second and third
# policy generate and train.
MAX_SMOKE_STEPS = 3


def require_smoke_scope(args, steps):
    """Refuse any launch that is not the colocated one-node smoke run: `steps` synchronous updates of
    one twenty-sibling group each, the trainer and one TP8 engine taking turns on the same eight GPUs
    (slime's --colocate, which offloads each side while the other runs), and a commit after every
    update to a durable root (--commit-checkpoints, the latest commit kept), so a preempted run
    resumes from its last update."""
    problems = []

    def expect(name, value):
        if getattr(args, name, None) != value:
            problems.append(f'--{name.replace("_", "-")} {getattr(args, name, None)!r}, expected {value!r}')

    if not 1 <= steps <= MAX_SMOKE_STEPS:
        problems.append(f'{steps} steps; the smoke run takes 1 to {MAX_SMOKE_STEPS}')
    for name, value in dict(num_rollout=steps, rollout_batch_size=1, n_samples_per_prompt=GROUP_SIZE,
                            global_batch_size=GROUP_SIZE, rollout_function_path=SMOKE_ROLLOUT,
                            eval_function_path=EVAL_FUNCTION, data_source_path=DATA_SOURCE,
                            eval_interval=steps, colocate=True, offload_train=True, offload_rollout=True,
                            flush_cache_interval=1, use_tis=True, use_rollout_logprobs=False).items():
        expect(name, value)
    if args.rollout_num_gpus != args.actor_num_nodes * args.actor_num_gpus_per_node:
        problems.append('the engines must take exactly the trainer\'s GPUs (--colocate)')
    if args.sglang_server_concurrency * max(1, args.rollout_num_gpus // args.rollout_num_gpus_per_engine) != GROUP_SIZE:
        problems.append('one group of twenty siblings in flight')
    if not getattr(args, 'save', None) or not getattr(args, 'commit_checkpoints', False) \
            or getattr(args, 'save_interval', None) != 1:
        problems.append('commit every update to a durable root (--save, --commit-checkpoints, --save-interval 1)')
    if problems:
        raise ValueError('Not the authorized colocated smoke run: ' + '; '.join(problems))
