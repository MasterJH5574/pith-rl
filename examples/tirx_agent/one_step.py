"""Admission boundary for the single-update TIRx integration experiment."""
from slime.data.data_source import RolloutDataSource


class BoundedGroupDataSource(RolloutDataSource):
    """slime's dataset cursor (--prompt-data, epochs, --rollout-shuffle), admitting exactly
    --num-rollout x --rollout-batch-size groups of twenty siblings: --rollout-batch-size (1 or 2,
    async_steps.MAX_GROUPS_IN_FLIGHT) groups per optimizer step.

    The fully-async worker asks for the next group as soon as one is in flight; past the authorized
    count it gets none, so no episode starts that no step would train on. The source is read-only,
    so a failed group cannot be silently replaced or rebuffered. Every row must name the cohort's
    task identity (generate.TASK_IDS: GEMM v9, attention v6), so no group mixes in v8/v5 tasks.
    """

    def __init__(self, args):
        from .async_steps import MAX_GROUPS_IN_FLIGHT
        if (args.num_rollout < 1 or args.n_samples_per_prompt != 20
                or not 1 <= args.rollout_batch_size <= MAX_GROUPS_IN_FLIGHT):
            raise ValueError('TIRx training admits groups of twenty siblings of one prompt, '
                             f'1 to {MAX_GROUPS_IN_FLIGHT} groups per rollout')
        super().__init__(args)
        if self.dataset is None or not len(self.dataset):
            raise ValueError('TIRx training requires task prompts')
        from .generate import TASK_IDS
        # Built on the rollout actor's main thread, the one place its SIGTERM handler can be
        # installed: a cancel then closes the episodes' sandboxes before the process exits.
        from . import cancellation
        cancellation.install()
        for sample in self.dataset.samples:
            metadata = sample.metadata or {}
            if TASK_IDS.get(metadata.get('task')) != metadata.get('task_id'):
                raise ValueError(f'Task row outside the cohort {sorted(TASK_IDS.values())}: {metadata}')

    def get_samples(self, num_samples):
        if num_samples < 0:
            raise ValueError('Cannot request a negative number of prompt groups')
        remaining = self.args.num_rollout * self.args.rollout_batch_size - self.sample_group_index
        if not num_samples or remaining <= 0:
            return []
        return super().get_samples(min(num_samples, remaining))


class OneGroupDataSource(BoundedGroupDataSource):
    """Use the framework's persisted cursor, but admit exactly twenty siblings.

    The async worker may request another group as soon as the first is consumed.
    Returning no further prompts keeps the initial cohort frozen during training
    and checkpointing. Failed groups cannot be silently replaced or rebuffered.
    """

    def __init__(self, args):
        if (args.num_rollout, args.rollout_batch_size, args.n_samples_per_prompt) != (1, 1, 20):
            raise ValueError('One-step TIRx requires one rollout with twenty siblings of one prompt')
        RolloutDataSource.__init__(self, args)
        if self.dataset is None or len(self.dataset) != 1:
            raise ValueError('One-step TIRx requires exactly one task prompt')


class NoTrainingDataSource(RolloutDataSource):
    """Start the real async infrastructure without admitting training episodes."""

    def __init__(self, args):
        if args.num_rollout != 0:
            raise ValueError('Startup validation must request zero training rollouts')
        super().__init__(args)

    def get_samples(self, num_samples):
        return []


async def probe_updated_policy(args, sample, sampling_params, evaluation=False):
    """Evaluation-only protocol check after the initial sync, or after the final update sync.

    The initial sync publishes weight version 1 and every update one more, so after the run's last
    update the engines must serve version --num-rollout + 1 (2 for the one-step run)."""
    import json
    import math
    import os
    from pathlib import Path
    from slime.rollout.sglang_rollout import GenerateState
    from slime.utils.http_utils import post
    from .generate import policy_versions

    if not evaluation:
        raise ValueError('The weight-sync probe is evaluation-only')
    expected = str((sample.metadata or {}).get('expected_weight_version', args.num_rollout + 1))
    if expected != str(args.num_rollout + 1):
        raise ValueError(f'Probe expects weight version {expected} after {args.num_rollout} updates; '
                         'the initial-sync probe is restricted to zero-update startup validation')
    tokenizer = GenerateState(args).tokenizer
    ids = tokenizer.apply_chat_template([{'role': 'user', 'content': sample.prompt}],
        tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True)
    request = {'input_ids': ids, 'return_logprob': True, 'sampling_params': {
        'temperature': 1., 'top_p': 1., 'top_k': -1, 'max_new_tokens': 32}}
    output = await post(f'http://{args.sglang_router_ip}:{args.sglang_router_port}/generate', request)
    filename = 'initial-sync-probe.json' if expected == '1' else 'post-update-probe.json'
    path = Path(os.environ['TIRX_RL_OUTPUT']) / filename
    record = {'request': request, 'response': output, 'status': 'checking',
              'purpose': 'weight-sync protocol validity; not kernel performance'}
    path.write_text(json.dumps(record, indent=2))
    try:
        if policy_versions(output['meta_info']) != {expected}:
            raise ValueError(f'Expected synchronized weight version {expected}')
        pairs = output['meta_info']['output_token_logprobs']
        if not pairs or len(pairs) != output['meta_info']['completion_tokens']:
            raise ValueError('Missing or misaligned probe token probabilities')
        if any(not math.isfinite(p[0]) or type(p[1]) is not int or not 0 <= p[1] < len(tokenizer) for p in pairs):
            raise ValueError('Invalid probe token IDs or probabilities')
        sample.tokens = list(ids)
        sample.response_length = 0
        sample.loss_mask = []
        sample.rollout_log_probs = []
        sample.weight_versions = []
        sample.append_response_tokens(args, tokens=[p[1] for p in pairs], log_probs=[p[0] for p in pairs],
            trainable=True, meta_info=output['meta_info'])
        sample.response = tokenizer.decode([p[1] for p in pairs])
        sample.status = sample.Status.COMPLETED
        sample.reward = 1.  # Only the evaluation metric: protocol validity, not task reward.
        record.update(status='passed', generated_tokens=len(pairs), weight_version=expected)
        return sample
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        path.write_text(json.dumps(record, indent=2))


def frozen_batch_report(data, episodes=20):
    """Check all sampled actions in the fresh batch (`episodes` siblings), excluding observations.

    An episode without actions in this batch counts toward `episodes` and is listed in
    excluded_episodes; it has nothing to check. It is either an ungraded episode's placeholder (one
    masked token, training.excluded_episode) or a sibling of a group withheld for too many of them
    (slime masks its loss, training.post_process_rewards). training.post_process_rewards, which
    knows the groups, enforces MAX_UNGRADED_PER_GROUP. A graded episode exports no context without
    actions, so inside an episode that has actions, an empty context mask is still a defect."""
    import torch
    from examples.tirx_agent.probability_alignment import POLICY, alignment_report

    if 'log_probs' not in data:
        raise ValueError('The fresh group must be replayed before the optimizer step')
    # The Megatron actor delivers plain Python lists here; tests may pass tensors.
    ids = [int(i) for i in data['rollout_ids']]
    if len(set(ids)) != episodes or len(data['num_microbatches']) != 1:
        raise ValueError(f'Require {episodes} original episodes and exactly one optimizer step')
    reports = []
    episodes = {}
    masked = {}
    for rid, mask in zip(ids, data['loss_masks'], strict=True):
        masked[rid] = masked.get(rid, True) and not torch.as_tensor(mask).any()
    excluded = sorted(rid for rid, empty in masked.items() if empty)
    for rid, trainer, rollout, mask in zip(ids, data['log_probs'], data['rollout_log_probs'], data['loss_masks'], strict=True):
        if trainer.shape != rollout.shape or mask.shape != trainer.shape:
            raise ValueError('Fresh replay lost its response masks')
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError('Invalid action mask')
        if masked[rid]:
            continue  # excluded or withheld: no actions in this batch
        if not mask.any():
            raise ValueError('Empty action mask in an episode that has actions')
        mask = mask.bool()
        ratios = (trainer[mask] - rollout[mask]).exp()
        outside = (~torch.isfinite(ratios)) | (ratios < .8) | (ratios > 1.2)
        t, b = trainer[mask].tolist(), rollout[mask].tolist()
        pair = episodes.setdefault(rid, ([], []))
        pair[0].extend(t)
        pair[1].extend(b)
        try:
            alignment = alignment_report(t, b)
        except ValueError as error:
            alignment = {'status': 'outside_budget', 'error': str(error)}
        reports.append({'episode': rid, 'actions': int(mask.sum()), 'outside': int(outside.sum()),
            'ratio_min': float(ratios.min()), 'ratio_max': float(ratios.max()), 'alignment': alignment})
    episode_reports = []
    for rid, (t, b) in episodes.items():
        try:
            alignment = alignment_report(t, b)
        except ValueError as error:
            alignment = {'status': 'outside_budget', 'error': str(error)}
        episode_reports.append({'episode': rid, 'alignment': alignment})
    failed = any(r['alignment']['status'] != 'within_budget' for r in reports + episode_reports)
    return {'contexts': reports, 'episodes': episode_reports, 'excluded_episodes': excluded,
            'alignment_policy': POLICY.copy(), 'failed': failed, 'outside': sum(r['outside'] for r in reports)}


# The admission policy. Per-token handling is slime's own rollout correction in the loss
# (examples/train_infer_mismatch_helper: TIS truncation at 2, token rejection outside [0.5, 2],
# sequence veto below 1e-4), as verl, miles and IcePop do. The guard keeps only this batch-level
# health check, which fails closed: these frameworks log it, we withhold the update. It never masks
# tokens and never voids a group for rare extreme tokens; the correction handles those in the loss.
#
# Only the whole-batch thresholds gate the optimizer. The per-episode ones are recorded as warnings
# (per_episode_warnings): one episode's mean |r-1| sits close to the batch's own, so a 20-episode
# batch puts its largest episode near any fixed per-episode cap. Over 180 episodes of the async
# run, per-episode mean |r-1| had median 0.0175, p90 0.0188 and max 0.0202 (on-policy step 1 had
# max 0.0183); one episode at 0.0202 stopped the run while the batch had outside fraction 0.0041
# and extreme fraction 4.7e-5. An episode that is broadly off still moves the batch fractions.
ALIGNMENT_POLICY = {
    "mean_absolute_ratio_error_max": 0.02,          # per episode, warning only
    "outside_20_percent_fraction_max": 0.01,        # per episode, warning only
    "group_outside_20_percent_fraction_max": 0.005, # whole batch, gates
    "extreme_band": [0.5, 2.0],
    "group_extreme_fraction_max": 1e-3,             # whole batch, outside extreme_band, gates
}
# Recorded with every verdict. v1 also gated on the per-episode thresholds, so a v1 verdict that
# admitted would admit under v2 too (probability_alignment._check_batch_alignment accepts both).
ALIGNMENT_POLICY_VERSION = 'alignment-batch-gate-v2'
ROLLOUT_CORRECTION_ARGS = {
    "use_tis": True,
    "custom_tis_function_path": "examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp",
    "custom_config_path": "examples/train_infer_mismatch_helper/mis.yaml",
}


def require_rollout_correction(args):
    """The batch check admits rare extreme tokens only because slime's correction handles them in
    the loss, so a run without it fails before training."""
    if any(getattr(args, key, None) != value for key, value in ROLLOUT_CORRECTION_ARGS.items()):
        raise ValueError('The alignment guard requires slime rollout correction: --use-tis '
                         '--custom-tis-function-path {custom_tis_function_path} '
                         '--custom-config-path {custom_config_path}'.format(**ROLLOUT_CORRECTION_ARGS))


def batch_alignment_decision(data):
    """The batch-level admission verdict under ALIGNMENT_POLICY over all action tokens: failures
    (whole-batch thresholds) withhold the update; per_episode_warnings are recorded only. A context
    without actions (an excluded episode's placeholder) contributes nothing."""
    import torch

    policy = ALIGNMENT_POLICY
    low, high = policy["extreme_band"]
    episodes = {}
    for rid, trainer, rollout, mask in zip(data['rollout_ids'], data['log_probs'], data['rollout_log_probs'], data['loss_masks'], strict=True):
        mask = torch.as_tensor(mask).bool()
        if not mask.any():
            continue
        r = (torch.as_tensor(trainer) - torch.as_tensor(rollout)).double().exp()[mask]
        e = episodes.setdefault(int(rid), {'actions': 0, 'abs_error': 0., 'outside': 0, 'extreme': 0})
        e['actions'] += int(mask.sum())
        e['abs_error'] += float((r - 1).abs().nan_to_num(posinf=1e6).sum())
        e['outside'] += int(((~torch.isfinite(r)) | (r < .8) | (r > 1.2)).sum())
        e['extreme'] += int(((~torch.isfinite(r)) | (r < low) | (r > high)).sum())
    failures, warnings, summary = [], [], []
    for rid, e in sorted(episodes.items()):
        mean, outside = e['abs_error'] / e['actions'], e['outside'] / e['actions']
        if mean > policy["mean_absolute_ratio_error_max"]:
            warnings.append(f'episode {rid}: mean_absolute_ratio_error {mean:.4f}')
        if outside > policy["outside_20_percent_fraction_max"]:
            warnings.append(f'episode {rid}: outside_fraction {outside:.4f}')
        summary.append({'episode': rid, 'actions': e['actions'], 'mean_absolute_ratio_error': mean,
                        'outside_20_percent_fraction': outside, 'extreme_tokens': e['extreme']})
    actions = sum(e['actions'] for e in episodes.values())
    extreme_tokens = sum(e['extreme'] for e in episodes.values())
    # No actions at all: every group of the step was withheld (training.post_process_rewards).
    # Nothing trains, so there is nothing to admit; the optimizer hook skips the update.
    group_outside = sum(e['outside'] for e in episodes.values()) / actions if actions else None
    group_extreme = extreme_tokens / actions if actions else None
    if actions and group_outside > policy["group_outside_20_percent_fraction_max"]:
        failures.append(f'group outside_fraction {group_outside:.5f}')
    if actions and group_extreme > policy["group_extreme_fraction_max"]:
        failures.append(f'group extreme_fraction {group_extreme:.6f}')
    status = 'no_actions' if not actions else 'within_budget' if not failures else 'outside_budget'
    return {'policy': {**policy, 'extreme_band': list(policy['extreme_band']), 'version': ALIGNMENT_POLICY_VERSION},
            'status': status, 'failures': failures,
            'per_episode_warnings': warnings,
            'actions': actions, 'group_outside_20_percent_fraction': group_outside,
            'group_extreme_fraction': group_extreme, 'extreme_tokens': extreme_tokens,
            'episodes': summary}


def admit_batch(data, episodes=20):
    """The strict per-context report stays recorded as a diagnostic; the batch verdict admits. A
    batch without actions (every group withheld) passes as withheld: its update is skipped."""
    report = frozen_batch_report(data, episodes)
    report['strict_budget_failed'] = report['failed']
    report['batch_alignment'] = batch_alignment_decision(data)
    report['withheld'] = report['batch_alignment']['status'] == 'no_actions'
    report['failed'] = report['batch_alignment']['status'] not in ('within_budget', 'no_actions')
    return report


def guard_frozen_batch(args, rollout_id, data):
    """Withhold the actual update unless this fresh cohort also replays correctly."""
    import json
    import os
    from pathlib import Path
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu

    if rollout_id != 0 or mpu.get_data_parallel_world_size() != 1 or args.context_parallel_size != 1:
        raise ValueError('One-step guard expects rollout zero, DP=1 and CP=1')
    report = {'contexts': [], 'outside': 0, 'failed': False}
    require_rollout_correction(args)
    if mpu.is_pipeline_last_stage():
        try:
            report = admit_batch(data)
            if report['withheld']:
                raise ValueError('The one-step group was withheld; it has no update to make')
        except Exception as error:
            # Any defect must still reach the all_reduce, or the other stages wait forever.
            report.update(error=repr(error), outside=1, failed=True)
    bad = torch.tensor(int(report['failed']), device='cuda', dtype=torch.int64)
    # Propagate failures to every pipeline stage before any stage may train.
    dist.all_reduce(bad)
    report.update(status='passed' if bad.item() == 0 else 'failed',
        scope='fresh frozen twenty-sibling batch before any update')
    path = Path(os.environ['TIRX_RL_OUTPUT']) / f'fresh-replay-rank-{dist.get_rank()}.json'
    path.write_text(json.dumps(report, indent=2))
    if bad.item():
        raise ValueError('Fresh cohort probabilities do not align; optimizer withheld')


def guard_optimizer_step(args, rollout_id, step_id, model, optimizer, opt_param_scheduler):
    """An exclusive marker makes accidental second updates fail closed."""
    import json
    import os
    from pathlib import Path
    import torch.distributed as dist

    if rollout_id != 0 or step_id != 0:
        raise ValueError('Only the first optimizer step is authorized')
    output = Path(os.environ['TIRX_RL_OUTPUT'])
    replay = json.loads((output / f'fresh-replay-rank-{dist.get_rank()}.json').read_text())
    if replay['status'] != 'passed':
        raise ValueError('Fresh-batch replay did not pass')
    with (output / f'optimizer-entry-rank-{dist.get_rank()}.json').open('x') as stream:
        json.dump({'rollout_id': rollout_id, 'step_id': step_id, 'status': 'entered_not_yet_completed'}, stream)

    # An entry marker proves admission, not execution: invalid gradients can
    # make the framework skip optimizer.step(). Record its actual completion.
    original_step = optimizer.step
    rank = dist.get_rank()
    def audited_step(*step_args, **step_kwargs):
        import gc
        import math
        import torch
        # After a full-recompute backward the caching allocator can hold nearly all device
        # memory, and NCCL's first use of the grad-norm group allocates outside it (3092411.121
        # failed with "Failed to CUDA calloc 2097152 bytes" on the last stage). Hand the cached
        # blocks back to the driver before the step and record the headroom.
        memory = None
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            memory = {'free_gib': free / 2**30, 'total_gib': total / 2**30,
                      'allocated_gib': torch.cuda.memory_allocated() / 2**30,
                      'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30}
        call = output / f'optimizer-call-rank-{rank}.json'
        with call.open('x') as stream:
            json.dump({'status': 'started', 'rollout_id': rollout_id, 'step_id': step_id, 'memory': memory}, stream)
        record = {'status': 'failed', 'rollout_id': rollout_id, 'step_id': step_id}
        try:
            result = original_step(*step_args, **step_kwargs)
            norm = float(result[1])
            if not result[0] or not math.isfinite(norm):
                raise ValueError('Optimizer did not complete a finite successful update')
            record.update(status='completed', grad_norm=norm)
            return result
        except BaseException as error:
            record['error'] = repr(error)
            raise
        finally:
            temporary = output / f'optimizer-completed-rank-{rank}.tmp'
            temporary.write_text(json.dumps(record, indent=2))
            temporary.replace(output / f'optimizer-completed-rank-{rank}.json')
    optimizer.step = audited_step


def authorize_rollout(args, rollout_id):
    """The one-step run authorizes rollout zero; the asynchronous run (run_async_pithtrain.sh)
    rollouts 0 .. --num-rollout - 1, one optimizer update each."""
    if not 0 <= rollout_id < args.num_rollout:
        raise ValueError(f'Rollout {rollout_id} is outside the {args.num_rollout} authorized updates')


def guard_frozen_batch_pithtrain(args, rollout_id, data):
    """PithTrain counterpart of guard_frozen_batch, run by the PithTrain actor before training.

    data holds this data-parallel rank's share of the twenty siblings, with log_probs the
    trainer's no-grad replay of them. The shares are gathered over the training ranks, every rank
    checks the whole group, and the update is withheld everywhere unless the batch verdict admits. The
    asynchronous run applies the same check to every rollout's batch, written under
    steps/rollout-<id>/ (async_steps.step_output): with two groups in flight that batch is both
    groups, 40 episodes, and the group-level thresholds of ALIGNMENT_POLICY apply to the whole
    batch, the step's health check. Episodes without actions (excluded or withheld,
    frozen_batch_report) count toward the 40 and add no tokens to those fractions; a batch with no
    actions at all passes as withheld, and guard_optimizer_step_pithtrain skips its update.
    """
    import json
    import os
    import torch
    import torch.distributed as dist
    from pithtrain.contexts import distributed
    from .async_steps import step_output

    authorize_rollout(args, rollout_id)
    if distributed.pp_size != 1:
        raise ValueError('The PithTrain guard expects PP=1')
    require_rollout_correction(args)
    groups = getattr(args, 'rollout_batch_size', 1)
    keys = ('rollout_ids', 'log_probs', 'rollout_log_probs', 'loss_masks')
    local = {key: [torch.as_tensor(x).detach().cpu() if key != 'rollout_ids' else int(x) for x in data[key]]
             for key in keys}
    local['cp_rank'] = distributed.cp_rank
    shares = [None] * dist.get_world_size()
    dist.all_gather_object(shares, local)
    # Under context parallelism every cp rank holds the same whole samples: count each once.
    shares = [share for share in shares if share['cp_rank'] == 0]
    merged = {key: [x for share in shares for x in share[key]] for key in keys}
    merged['num_microbatches'] = data['num_microbatches']
    try:
        report = admit_batch(merged, 20 * groups)
    except Exception as error:
        report = {'contexts': [], 'outside': 1, 'failed': True, 'error': repr(error)}
    device = 'cuda' if dist.get_backend() == 'nccl' else 'cpu'
    bad = torch.tensor(int(report['failed']), device=device, dtype=torch.int64)
    dist.all_reduce(bad)  # every rank reaches this, so a defect on one cannot strand the others
    report.update(status='passed' if bad.item() == 0 else 'failed', rollout_id=rollout_id,
        scope=f'fresh batch of {groups} twenty-sibling group(s) before its update (PithTrain replay)')
    directory = step_output(os.environ['TIRX_RL_OUTPUT'], args.num_rollout, rollout_id)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f'fresh-replay-rank-{dist.get_rank()}.json').write_text(json.dumps(report, indent=2))
    if bad.item():
        raise ValueError('Fresh cohort probabilities do not align; optimizer withheld')


def prune_checkpoints(args, rollout_id):
    """Before the save that follows this rollout's update, delete the earlier checkpoints under
    --save: a node's /tmp holds one 27B checkpoint (about 300 GB of about 540 GB free), not two.
    Every step below the coming one is removed, complete or not, but never anything under --load.
    A durable checkpoint root (--commit-checkpoints) keeps its previous checkpoint until the new
    one is committed; slime deletes it then (slime.data.checkpoint.commit_latest_checkpoint)."""
    import shutil
    from pathlib import Path
    from slime.utils.misc import should_run_periodic_action

    if getattr(args, 'commit_checkpoints', False):
        return []
    if not args.save or not should_run_periodic_action(rollout_id, args.save_interval, None, args.num_rollout):
        return []
    root = Path(args.save, 'torch-dcp')
    load = Path(args.load).resolve() if getattr(args, 'load', None) else None
    removed = []
    for step in sorted(root.glob('[0-9]' * 8)):
        if int(step.name) > rollout_id or (load is not None and step.resolve().is_relative_to(load)):
            continue
        shutil.rmtree(step)
        removed.append(step.name)
    return removed


def guard_optimizer_step_pithtrain(args, rollout_id, step_id, gradient_norm, optimizers):
    """PithTrain counterpart of guard_optimizer_step, run after clipping and before any optimizer
    step: exactly one update per authorized rollout, a passed fresh replay, a finite gradient norm,
    and a record of the optimizer's actual completion, in the files one_step_driver.py checks. A
    replay that passed as withheld (no actions: every group withheld) skips the update ('skipped').
    Later calls within the rollout fail on the exclusive markers. In a multi-step run, rank 0 then
    deletes the previous checkpoint if this rollout saves (prune_checkpoints)."""
    import json
    import math
    import os
    import torch.distributed as dist
    from .async_steps import step_output

    authorize_rollout(args, rollout_id)
    if step_id != 0:
        raise ValueError('Only one optimizer step per rollout is authorized')
    output = step_output(os.environ['TIRX_RL_OUTPUT'], args.num_rollout, rollout_id)
    rank = dist.get_rank()
    replay = json.loads((output / f'fresh-replay-rank-{rank}.json').read_text())
    if replay['status'] != 'passed':
        raise ValueError('Fresh-batch replay did not pass')
    norm = float(gradient_norm)
    with (output / f'optimizer-entry-rank-{rank}.json').open('x') as stream:
        json.dump({'rollout_id': rollout_id, 'step_id': step_id, 'grad_norm': norm,
                   'status': 'entered_not_yet_completed'}, stream)
    if not math.isfinite(norm):
        raise ValueError('Non-finite gradient norm; optimizer withheld')
    if len(optimizers) != 1:
        raise ValueError('The TIRx run is authorized for exactly one optimizer')
    (optimizer,) = optimizers
    # Wrap the optimizer's own step, not the previous rollout's wrapper.
    original_step = optimizer.__dict__.setdefault('_tirx_unaudited_step', optimizer.step)

    def audited_step(*step_args, **step_kwargs):
        with (output / f'optimizer-call-rank-{rank}.json').open('x') as stream:
            json.dump({'status': 'started', 'rollout_id': rollout_id, 'step_id': step_id}, stream)
        record = {'status': 'failed', 'rollout_id': rollout_id, 'step_id': step_id, 'grad_norm': norm}
        try:
            if replay.get('withheld'):
                # Every group of this step was withheld (training.post_process_rewards): the
                # gradient is zero, and an optimizer step would still move the weights by its
                # momentum and weight decay. Skip it; the scheduler, the weight sync and the next
                # rollout go on as after any update.
                result = None
                record.update(status='skipped', reason='every group of the step was withheld')
            else:
                result = original_step(*step_args, **step_kwargs)
                record['status'] = 'completed'
            if rank == 0 and args.num_rollout > 1:
                try:
                    record['pruned_checkpoints'] = prune_checkpoints(args, rollout_id)
                except Exception as error:  # the update stands; the save then fails on space
                    record['prune_error'] = repr(error)
            return result
        except BaseException as error:
            record['error'] = repr(error)
            raise
        finally:
            temporary = output / f'optimizer-completed-rank-{rank}.tmp'
            temporary.write_text(json.dumps(record, indent=2))
            temporary.replace(output / f'optimizer-completed-rank-{rank}.json')

    optimizer.step = audited_step
