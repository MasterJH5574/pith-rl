"""CPU contracts for complete episodes crossing the TIRx/trainer boundary."""
import asyncio
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from slime.utils.types import Sample
from examples.tirx_agent.core import run_episode
from examples.tirx_agent import training
from examples.tirx_agent.generate import policy_versions, validate_sampling
from examples.tirx_agent.performance_reward import VERSION, CALIBRATION, group_advantages
from examples.tirx_agent.test_core import Tokenizer, Environment
from examples.tirx_agent.training import (MAX_UNGRADED_PER_GROUP, excluded_episode, exclusion_causes, export_episode,
                                          post_process_rewards, UngradedEpisode)

NUM_GPUS = 0
TASK = 'gemm_bf16_b200_open_nt_128_rc2_v6'
ARGS = SimpleNamespace(n_samples_per_prompt=20, normalize_advantages=False)


def episode(index=0):
    latency = .005 * (1 + index / 4)
    reward = math.log1p(CALIBRATION[TASK][0] / latency)
    score = dict(version=VERSION, task_id=TASK, sha256=str(index),
                 median_latency_ms=latency, reward=reward)
    return Sample(group_index=0, index=index, rollout_id=index, prompt='task',
        tokens=[1,2,3,4,5], response_length=3, loss_mask=[1,0,1],
        rollout_log_probs=[-.1,0.,-.2], weight_versions=['v0'], reward=reward,
        status=Sample.Status.COMPLETED, metadata={'tirx_performance_score':score,
        'tirx_policy_versions':['v0'], 'tirx_token_costs':{'generated_tokens':2}})


def compacted(index=0, landed=True):
    sample = episode(index)
    old = dict(kind='execution', tokens=sample.tokens.copy(), response_length=3,
               loss_mask=[1,0,1], rollout_log_probs=[-.1,0.,-.2], weight_versions=['v0'])
    summary = dict(kind='summary', tokens=[9,10,11], response_length=2,
                   loss_mask=[1,1], rollout_log_probs=[-.3,-.4], weight_versions=['v0'], landed=landed)
    sample.metadata['tirx_closed_segments'] = [old, summary]
    sample.metadata['tirx_token_costs']['generated_tokens'] = 6
    sample.metadata['tirx_inference_only'] = True
    return sample


@pytest.mark.parametrize('landed', [True, False])
def test_summary_and_execution_are_disjoint_training_contexts(landed):
    source = compacted(landed=landed)
    rows = export_episode(source)
    assert len(rows) == 3
    assert sum(sum(s.loss_mask) for s in rows) == 6
    assert {s.rollout_id for s in rows} == {source.rollout_id}
    assert all(s.metadata.get('tirx_inference_only') is None for s in rows)
    assert rows[1].tokens == [9,10,11]  # exact original summary context, not retokenized note
    rows[0].tokens.append(99)
    assert source.metadata['tirx_closed_segments'][0]['tokens'] == [1,2,3,4,5]


def test_segments_do_not_change_group_normalization_or_episode_count():
    episodes = [compacted(0)] + [episode(i) for i in range(1,20)]
    expected = group_advantages([s.metadata['tirx_performance_score'] for s in episodes])
    rows = [row for s in episodes for row in export_episode(s)]
    raw, advantages = post_process_rewards(ARGS, rows)
    assert len(rows) == 22
    assert advantages == [expected[0]] * 3 + expected[1:]
    assert raw == [s.reward for s in rows]
    _, reverse = post_process_rewards(ARGS, rows[::-1])
    assert reverse == pytest.approx(advantages[::-1])


@pytest.mark.parametrize('landed', [True, False])
def test_framework_conversion_and_schedule_preserve_compacted_episodes(landed):
    from slime.data.batch_builder import BatchBuilder
    from slime.observability.rollout_data_utils import tensorize_rollout_data_for_training
    from slime.utils.dp_schedule import build_dp_schedule

    episodes = [compacted(0, landed=landed)] + [episode(i) for i in range(1, 20)]
    rows = [Sample.from_dict(json.loads(json.dumps(row.to_dict())))
            for source in episodes for row in export_episode(source)]
    args = SimpleNamespace(**vars(ARGS),
        custom_reward_post_process_path='examples.tirx_agent.training.post_process_rewards',
        custom_convert_samples_to_train_data_path=None,
        micro_batch_size=1, use_dynamic_batch_size=False,
        balance_data=False, balance_by_flops=False)
    data = BatchBuilder(args).convert(rows)
    assert data['rollout_ids'] == [0, 0, 0] + list(range(1, 20))
    assert data['rollout_mask_sums'] == [6, 6, 6] + [2] * 19
    assert data['rollout_log_probs'] == [row.rollout_log_probs for row in rows]
    assert data['loss_masks'] == [row.loss_mask for row in rows]
    assert data['tokens'] == [row.tokens for row in rows]
    expected = group_advantages([source.metadata['tirx_performance_score'] for source in episodes])
    assert data['rewards'] == [expected[0]] * 3 + expected[1:]

    lengths = [len(tokens) for tokens in data['tokens']]
    partitions, microbatches, counts, batch_sizes = build_dp_schedule(
        args, dict(dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1),
        lengths, global_batch_size=20, rollout_indices=data['rollout_ids'])
    assert batch_sizes == [20]  # Twenty episodes, even with twenty-two contexts.
    tensorize_rollout_data_for_training(data)
    contributions = [0.] * 20
    seen = []
    for partition, batches in zip(partitions, microbatches, strict=True):
        assert len(batches) == sum(counts)
        for batch in batches:
            for local_index in batch:
                index = partition[local_index]
                seen.append(index)
                # Whole-episode denominators remain valid when segments land in
                # different microbatches/ranks; their normalized weights sum to one.
                rid = int(data['rollout_ids'][index])
                contributions[rid] += float(data['loss_masks'][index].sum() / data['rollout_mask_sums'][index])
    assert sorted(seen) == list(range(len(rows)))
    assert contributions == pytest.approx([1.] * 20)


def test_duplicate_sources_and_five_percent_ties_have_no_artificial_gradient():
    episodes = [episode(i) for i in range(20)]
    for s in episodes:
        s.metadata['tirx_performance_score']['sha256'] = 'same-verified-source'
    rows = [row for s in episodes for row in export_episode(s)]
    assert post_process_rewards(ARGS, rows)[1] == [0.] * 20


@pytest.mark.parametrize('damage,match', [
    ('unknown','verified terminal'), ('mixed','exactly one'),
    ('context_version','provenance'), ('missing_tokens','lost or duplicated'),
    ('bad_mask','Invalid loss mask'), ('bad_logp','behavior'), ('misaligned','Misaligned')])
def test_export_rejects_broken_training_records(damage, match):
    s = compacted()
    if damage == 'unknown': s.metadata['tirx_performance_score']['reward'] = None
    if damage == 'mixed': s.metadata['tirx_policy_versions'].append('v1')
    if damage == 'context_version': s.metadata['tirx_closed_segments'][1]['weight_versions'] = []
    if damage == 'missing_tokens': s.metadata['tirx_token_costs']['generated_tokens'] += 1
    if damage == 'bad_mask': s.loss_mask[0] = 2
    if damage == 'bad_logp': s.rollout_log_probs[0] = float('nan')
    if damage == 'misaligned': s.tokens = [1]
    with pytest.raises((ValueError, UngradedEpisode), match=match): export_episode(s)


def test_incomplete_group_and_second_whitening_are_rejected():
    rows = [row for i in range(19) for row in export_episode(episode(i))]
    with pytest.raises(ValueError, match='20 siblings'): post_process_rewards(ARGS, rows)
    with pytest.raises(ValueError, match='whitening'):
        post_process_rewards(SimpleNamespace(n_samples_per_prompt=20, normalize_advantages=True), rows)
    rows.append(deepcopy(rows[0]))
    with pytest.raises(ValueError, match='Duplicate training context'): post_process_rewards(ARGS, rows)


def cpu_gate_ungraded(index, kinds=('cpu_check_timeout',), group=0):
    """An episode with no verified kernel whose unknown candidates are `kinds`, as core.py ends it."""
    sample = episode(index)
    sample.group_index = group
    sample.status = Sample.Status.ABORTED
    sample.reward = None
    sample.metadata['task_id'] = TASK
    sample.metadata['tirx_termination'] = 'max_turns'
    sample.metadata['tirx_candidates'] = [
        {'id': 1, 'sha256': 'a', 'report': {'correct': False, 'failure_kind': 'compile_error'}},
        *({'id': 2 + n, 'sha256': f'b{n}', 'report': {'correct': False, 'eligible': False,
           'numerically_correct': None, 'failure_kind': kind}} for n, kind in enumerate(kinds))]
    sample.metadata['tirx_performance_score'] = dict(version=VERSION, task_id=TASK, reward=None,
                                                     failure_kind='ungraded')
    return sample


def ungraded(index, group=0):
    """The placeholder generate.py trains on for an episode the CPU gate left ungraded."""
    sample = cpu_gate_ungraded(index, group=group)
    return excluded_episode(sample, 'Acquisition needs evaluator adjudication: ungraded',
                            exclusion_causes(sample))


@pytest.mark.parametrize('kinds', [
    ('cpu_check_budget_exceeded',), ('checker_unsupported',), ('checker_execution',), ('cpu_check_execution',),
    ('cpu_check_output_exceeded',),
    ('cpu_check_budget_exceeded', 'checker_unsupported'),
    # GPU-side outcomes without a verdict are excluded too; none stops the run.
    ('checker_unsupported', 'gpu_worker_killed'), ('gpu_worker_cpu_limit',), ('gpu_environment_error',),
    ('gpu_execution_unconfirmed',), ('gpu_evaluator_error',), ('gpu_timeout',), ('not_seen_yet',)])
def test_every_ungraded_episode_is_excluded(kinds):
    causes = exclusion_causes(cpu_gate_ungraded(0, kinds))
    assert [c['failure_kind'] for c in causes] == list(kinds)  # the graded compile error is not a cause


def test_an_exclusion_records_each_candidates_own_error():
    sample = cpu_gate_ungraded(0, ('checker_execution', 'gpu_worker_killed'))
    gate, gpu = (c['report'] for c in sample.metadata['tirx_candidates'][1:])
    gate.update(evaluated_by='cpu_gate', stage='checker_execution', cpu_checks={'synccheck': {
        'error': 'Generated Rust build failed: memory allocation of 92280 bytes failed'}})
    gpu.update(evaluated_by='gpu', stage='gpu_worker', exit_code=137, error='The isolated evaluation worker exhausted')
    causes = exclusion_causes(sample)
    assert [(c['stage'], c['exit_code']) for c in causes] == [('checker_execution', None), ('gpu_worker', 137)]
    assert 'memory allocation' in causes[0]['error'] and 'worker exhausted' in causes[1]['error']


def test_consecutive_mostly_excluded_steps_stop_the_run():
    from examples.tirx_agent import training
    training._excluded_streak[0] = 0
    training.note_step_exclusions(11, 20)
    training.note_step_exclusions(10, 20)  # at half: the streak resets
    training.note_step_exclusions(11, 20)
    with pytest.raises(training.SystemicCheckerFailure):
        training.note_step_exclusions(40, 40)
    training._excluded_streak[0] = 0


def test_graded_and_aborted_episodes_are_not_excludable():
    assert exclusion_causes(episode(0)) is None
    aborted = cpu_gate_ungraded(0)  # an inference abort, even after a CPU-gate timeout
    aborted.metadata['tirx_termination'] = 'inference_abort'
    assert exclusion_causes(aborted) is None
    del aborted.metadata['tirx_performance_score']
    aborted.metadata['tirx_termination'] = 'max_turns'
    assert exclusion_causes(aborted) is None
    with pytest.raises(ValueError, match='candidates that left it ungraded'):
        excluded_episode(cpu_gate_ungraded(0), 'ungraded', None)


def test_a_winner_whose_evaluation_is_unverified_is_excluded():
    # performance_reward.final_score: its kind, not no_incumbent_score's 'ungraded'.
    kind = 'unverified_evaluation'
    sample = cpu_gate_ungraded(0)
    sample.metadata['tirx_termination'] = 'first_correct'
    sample.metadata['tirx_best'] = {'id': 1, 'sha256': 'w'}
    sample.metadata['tirx_report'] = {'correct': True, 'eligible': True, 'numerically_correct': True,
                                      'failure_kind': kind, 'sha256': 'w'}
    sample.metadata['tirx_performance_score'].update(failure_kind=kind)
    causes = exclusion_causes(sample)
    assert causes == [{'candidate_id': 1, 'sha256': 'w', 'failure_kind': kind, 'stage': 'final_score',
                       'exit_code': None, 'error': None}]
    assert excluded_episode(sample, 'no verdict', causes).remove_sample


def evaluation_infrastructure_error(monkeypatch):
    """kcoral_evaluator.EvaluationInfrastructureError; the kcoral client is stubbed when absent."""
    from types import ModuleType
    try:
        import kcoral.client  # noqa: F401
    except ImportError:
        errors = ModuleType('kcoral.errors')
        errors.KCoralError = errors.TransportError = type('KCoralError', (Exception,), {})
        client = ModuleType('kcoral.client')
        client.Client = client.Program = object
        for name, module in (('kcoral', ModuleType('kcoral')), ('kcoral.client', client), ('kcoral.errors', errors)):
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.delitem(sys.modules, 'examples.tirx_agent.kcoral_evaluator', raising=False)
    from examples.tirx_agent.kcoral_evaluator import EvaluationInfrastructureError
    return EvaluationInfrastructureError


def test_infrastructure_errors_are_not_ungraded_episodes(monkeypatch):
    """generate.py catches UngradedEpisode only; these propagate and stop the run."""
    from examples.tirx_agent.environment import SandboxInfrastructureError
    EvaluationInfrastructureError = evaluation_infrastructure_error(monkeypatch)
    for error in (SandboxInfrastructureError, EvaluationInfrastructureError):
        assert not issubclass(error, UngradedEpisode)


@pytest.mark.parametrize('outcome', ['checker_unsupported', 'cpu_check_budget_exceeded', 'gpu_worker_killed',
                                     'gpu_environment_error', 'judge_error', 'sandbox_error', 'inference_abort'])
def test_episode_outcome_decides_exclusion_or_stop(tmp_path, monkeypatch, outcome):
    """Through core.run_episode and generate.exclude_ungraded, as generate() handles an episode."""
    from examples.tirx_agent.environment import SandboxInfrastructureError
    from examples.tirx_agent.generate import exclude_ungraded
    EvaluationInfrastructureError = evaluation_infrastructure_error(monkeypatch)

    async def run():
        tokenizer, env = Tokenizer(), Environment()
        sample = Sample(prompt='Write a kernel', group_index=0, index=3, rollout_id=3,
                        metadata={'task_id': TASK})
        texts = iter(['{"name":"run_command","arguments":{"command":"write"}}',
                      '{"name":"evaluate","arguments":{}}', '{"name":"submit","arguments":{}}'])

        calls = 0

        async def infer(ids, budget):
            nonlocal calls
            calls += 1
            tokens = tokenizer.encode(next(texts))
            # inference_abort: the engine aborts the turn after a CPU-gate timeout was observed.
            finish = 'abort' if outcome == 'inference_abort' and calls == 3 else 'stop'
            return {'meta_info': {'output_token_logprobs': [[-.2, i, None] for i in tokens],
                    'finish_reason': {'type': finish}, 'weight_version': '1'}}

        async def evaluate(source, metadata):
            if outcome == 'judge_error':
                raise EvaluationInfrastructureError('kcoral connection lost before a response; retry')
            if outcome == 'sandbox_error':
                raise SandboxInfrastructureError('Enroot worker exited')
            kind = 'cpu_check_budget_exceeded' if outcome == 'inference_abort' else outcome
            return {'correct': False, 'eligible': False, 'numerically_correct': None, 'failure_kind': kind}

        await run_episode(SimpleNamespace(), sample, tokenizer, infer, env, evaluate,
                          max_turns=3, max_context=16384, stop_on_correct=True)
        return sample

    if outcome in ('judge_error', 'sandbox_error'):
        with pytest.raises((EvaluationInfrastructureError, SandboxInfrastructureError)):
            asyncio.run(run())
        return
    sample = asyncio.run(run())
    assert sample.status == Sample.Status.ABORTED and sample.reward is None
    placeholder = exclude_ungraded(sample, UngradedEpisode('Acquisition needs evaluator adjudication: ungraded'),
                                   tmp_path)
    if outcome != 'inference_abort':
        assert placeholder.remove_sample and placeholder.rollout_id == 3
        record = json.loads((tmp_path / 'excluded.json').read_text())
        assert record['failure_kinds'] == [outcome] and record['failure_kind'] == 'ungraded'
        # An evaluation rollout is never excluded.
        assert exclude_ungraded(sample, UngradedEpisode('ungraded'), tmp_path, evaluation=True) is None
    else:
        assert placeholder is None and not (tmp_path / 'excluded.json').exists()


def sandbox_failed(index, group=0, tmp_path=None):
    """The placeholder generate.py returns for an episode whose sandbox never started (its srun
    step stayed pending)."""
    from examples.tirx_agent.environment import SandboxInfrastructureError
    from examples.tirx_agent.generate import exclude_ungraded, sandbox_failure_cause
    sample = Sample(prompt='task', group_index=group, index=index, rollout_id=index,
                    metadata={'task_id': TASK, 'tirx_policy_versions': ['v0']})
    evidence = {'failure_kind': 'sandbox_infrastructure', 'call': 'start', 'node': 'fs-mbz-gpu-645',
                'step_pending': True, 'error_chain': ['SandboxInfrastructureError: Enroot worker RPC failed',
                                                      'TimeoutError: '],
                'summary': 'Sandbox step never started on fs-mbz-gpu-645: srun still waited for free CPUs'}
    return exclude_ungraded(sample, SandboxInfrastructureError('Enroot worker RPC failed'),
                            tmp_path or Path('/nonexistent'), causes=[sandbox_failure_cause(evidence)])


def test_a_failed_sandbox_excludes_only_its_episode_with_evidence(tmp_path):
    placeholder = sandbox_failed(7, tmp_path=tmp_path)
    assert placeholder.remove_sample and placeholder.rollout_id == 7 and not any(placeholder.loss_mask)
    record = json.loads((tmp_path / 'excluded.json').read_text())
    assert record['failure_kinds'] == ['sandbox_infrastructure']
    [cause] = record['candidates']
    assert cause['stage'] == 'start' and cause['sandbox']['node'] == 'fs-mbz-gpu-645'
    assert cause['sandbox']['step_pending'] and 'never started' in cause['error']
    # An evaluation rollout is never excluded, whatever the cause.
    from examples.tirx_agent.generate import exclude_ungraded
    assert exclude_ungraded(placeholder, 'x', tmp_path, evaluation=True, causes=record['candidates']) is None


def test_sandbox_failures_count_toward_the_group_guard(tmp_path):
    """One failed sandbox leaves its group training over the other nineteen; more than
    MAX_UNGRADED_PER_GROUP withhold the group, mixed with ungraded siblings or not."""
    rows = [row for i in range(19) for row in export_episode(episode(i))] + [sandbox_failed(19, tmp_path=tmp_path)]
    training._excluded_streak[0] = 0
    rewards = post_process_rewards(ARGS, rows)[1]
    assert rewards[:-1] == group_advantages([episode(i).metadata['tirx_performance_score'] for i in range(19)],
                                            excluded=1)
    graded = [episode(i) for i in range(9)]
    rows = ([row for s in graded for row in export_episode(s)] + [ungraded(i) for i in range(9, 14)]
            + [sandbox_failed(i, tmp_path=tmp_path / str(i)) for i in range(14, 20)])
    training._excluded_streak[0] = 0
    assert post_process_rewards(ARGS, rows)[1] == [0.] * 20
    assert all(row.remove_sample for row in rows)


def test_overrun_candidate_does_not_count_against_a_verified_kernel():
    """A candidate over the CPU budget twice is not graded; a later verified kernel grades the episode."""
    async def run():
        tokenizer, env = Tokenizer(), Environment()
        sample = Sample(prompt='Write a kernel', group_index=0, index=3, rollout_id=3,
                        metadata={'task_id': 'smoke'})
        texts = iter(['{"name":"run_command","arguments":{"command":"write"}}',
                      '{"name":"evaluate","arguments":{}}', '{"name":"evaluate","arguments":{}}'])
        reports = iter([{'correct': False, 'eligible': False, 'numerically_correct': None,
                         'failure_kind': 'cpu_check_budget_exceeded'},
                        {'correct': True, 'eligible': True, 'latency_ms': 1., 'baseline_ms': 2.}])

        async def infer(ids, budget):
            tokens = tokenizer.encode(next(texts))
            return {'meta_info': {'output_token_logprobs': [[-.2, i, None] for i in tokens],
                    'finish_reason': {'type': 'stop'}, 'weight_version': '1'}}

        async def evaluate(source, metadata):
            return next(reports, {'correct': True, 'eligible': True, 'latency_ms': 1., 'baseline_ms': 2.})

        await run_episode(SimpleNamespace(), sample, tokenizer, infer, env, evaluate,
                          max_turns=3, max_context=16384, stop_on_correct=True)
        return sample

    sample = asyncio.run(run())
    kinds = [c['report'].get('failure_kind') for c in sample.metadata['tirx_candidates']]
    assert kinds[0] == 'cpu_check_budget_exceeded' and sample.metadata['tirx_best']['id'] == 2
    assert sample.status != Sample.Status.ABORTED and sample.reward is not None and sample.reward > 0
    assert exclusion_causes(sample) is None


def test_ungraded_sibling_is_excluded_and_its_group_normalizes_over_the_rest():
    graded = [episode(i) for i in range(18)]
    rows = [row for s in graded for row in export_episode(s)] + [ungraded(18), ungraded(19)]
    placeholder = rows[-1]
    # slime's remove_sample placeholder; FAILED, since the fully-async worker requeues ABORTED groups.
    assert placeholder.remove_sample and placeholder.status == Sample.Status.FAILED
    assert placeholder.loss_mask == [0] and placeholder.rollout_id == 19
    assert placeholder.metadata['tirx_excluded']['failure_kinds'] == ['cpu_check_timeout']
    raw, advantages = post_process_rewards(ARGS, rows)
    expected = group_advantages([s.metadata['tirx_performance_score'] for s in graded], excluded=2)
    assert advantages == expected + [0., 0.]
    assert sum(expected) == pytest.approx(0, abs=1e-9)
    assert raw[-2:] == [0., 0.]
    _, reverse = post_process_rewards(ARGS, rows[::-1])
    assert reverse == pytest.approx(advantages[::-1])


def sibling(index, group):
    """A graded episode of `group`; episode IDs are unique across the step's groups."""
    sample = episode(index % 20)
    sample.group_index, sample.index, sample.rollout_id = group, index, index
    return sample


def test_two_groups_in_flight_each_normalize_over_their_own_graded_siblings():
    """groups_per_step = 2: one excluded episode in each group, normalized per group, never across."""
    first = [sibling(i, 4) for i in range(19)]
    second = [sibling(i, 5) for i in range(20, 38)]
    rows = ([row for s in first for row in export_episode(s, allow_crossing=True)] + [ungraded(19, group=4)]
            + [row for s in second for row in export_episode(s, allow_crossing=True)]
            + [ungraded(38, group=5), ungraded(39, group=5)])
    rows = rows[::2] + rows[1::2]  # the two groups interleaved, as a step may collect them
    _, advantages = post_process_rewards(ASYNC_ARGS, rows)
    by_episode = {(s.group_index, s.rollout_id): a for s, a in zip(rows, advantages, strict=True)}
    expected_first = group_advantages([s.metadata['tirx_performance_score'] for s in first], excluded=1)
    expected_second = group_advantages([s.metadata['tirx_performance_score'] for s in second], excluded=2)
    assert [by_episode[(4, i)] for i in range(19)] == expected_first
    assert [by_episode[(5, i)] for i in range(20, 38)] == expected_second
    assert by_episode[(4, 19)] == by_episode[(5, 38)] == by_episode[(5, 39)] == 0.
    for expected in (expected_first, expected_second):
        assert sum(expected) == pytest.approx(0, abs=1e-9)
    assert not any(s.remove_sample for s in rows if 'tirx_excluded' not in s.metadata)


def convert(rows, args=ARGS):
    from slime.data.batch_builder import BatchBuilder
    rows = [Sample.from_dict(json.loads(json.dumps(row.to_dict()))) for row in rows]
    args = SimpleNamespace(**vars(args),
        custom_reward_post_process_path='examples.tirx_agent.training.post_process_rewards',
        custom_convert_samples_to_train_data_path=None)
    return BatchBuilder(args).convert(rows)


def test_excluded_episode_has_no_loss_after_framework_conversion():
    data = convert([row for i in range(19) for row in export_episode(episode(i))] + [ungraded(19)])
    assert data['loss_masks'][-1] == [0] and data['rollout_mask_sums'][-1] == 0
    assert data['rewards'][-1] == 0. and data['rollout_ids'][-1] == 19
    assert data['rewards'][:19] == group_advantages(
        [episode(i).metadata['tirx_performance_score'] for i in range(19)], excluded=1)


def test_group_above_the_limit_is_withheld_and_the_other_group_still_trains():
    assert MAX_UNGRADED_PER_GROUP == 10
    withheld = [sibling(i, 0) for i in range(9)]
    trained = [sibling(i, 1) for i in range(20, 40)]
    rows = ([row for s in withheld for row in export_episode(s)] + [ungraded(i) for i in range(9, 20)]
            + [row for s in trained for row in export_episode(s)])
    training._excluded_streak[0] = 0
    data = convert(rows)
    # Group 0: eleven excluded, above the limit; all twenty siblings leave the loss with advantage 0.
    assert all(not any(m) for m in data['loss_masks'][:20]) and data['rewards'][:20] == [0.] * 20
    # Group 1 trains as if group 0 were not there.
    assert data['rewards'][20:] == group_advantages([s.metadata['tirx_performance_score'] for s in trained])
    assert all(any(m) for m in data['loss_masks'][20:])
    # slime's remove_sample marks the withheld siblings, and a second call still reads them as
    # graded episodes, not as malformed placeholders.
    rows = [row for s in withheld for row in export_episode(s)] + [ungraded(i) for i in range(9, 20)]
    training._excluded_streak[0] = 0
    assert post_process_rewards(ARGS, rows)[1] == [0.] * 20
    assert all(row.remove_sample for row in rows)
    assert all('tirx_withheld' in row.metadata for row in rows[:9])
    training._excluded_streak[0] = 0
    assert post_process_rewards(ARGS, rows)[1] == [0.] * 20


def test_missing_sibling_is_not_an_excluded_one():
    rows = [row for i in range(18) for row in export_episode(episode(i))] + [ungraded(18)]
    with pytest.raises(ValueError, match='20 siblings'):
        post_process_rewards(ARGS, rows)


@pytest.mark.parametrize('damage', ['unmasked', 'not_removed', 'graded_twice'])
def test_excluded_placeholder_must_be_masked_and_alone(damage):
    rows = [row for i in range(19) for row in export_episode(episode(i))] + [ungraded(19)]
    if damage == 'unmasked': rows[-1].loss_mask = [1]
    if damage == 'not_removed': rows[-1].remove_sample = False
    if damage == 'graded_twice': rows[-1].rollout_id = rows[-1].metadata['tirx_episode_id'] = 0
    with pytest.raises(ValueError, match='placeholder|both graded and excluded'):
        post_process_rewards(ARGS, rows)


@pytest.mark.parametrize('mutation', ['unknown','policy','score'])
def test_one_bad_sibling_withholds_every_advantage(mutation):
    rows = [row for i in range(20) for row in export_episode(episode(i))]
    if mutation == 'unknown': rows[-1].metadata['tirx_performance_score']['reward'] = None
    if mutation == 'policy': rows[-1].metadata['tirx_policy_versions'] = ['v1']
    if mutation == 'score': rows[-1].reward += 1
    with pytest.raises((ValueError, UngradedEpisode)): post_process_rewards(ARGS, rows)


ASYNC_ARGS = SimpleNamespace(n_samples_per_prompt=20, normalize_advantages=False, flush_cache_interval=0)


def crossed(index=0):
    """A compacted episode whose last context continued under the next policy after an in-place sync."""
    sample = compacted(index)
    for context in sample.metadata['tirx_closed_segments']:
        context['weight_versions'] = ['1']
    sample.weight_versions = ['1', '2']
    sample.metadata['tirx_policy_versions'] = ['1', '2']
    return sample


def test_async_episode_may_span_consecutive_policies():
    with pytest.raises(ValueError, match='exactly one'):
        export_episode(crossed())
    rows = export_episode(crossed(), allow_crossing=True)
    assert [row.weight_versions for row in rows] == [['1'], ['1'], ['1', '2']]
    assert all(row.metadata['tirx_policy_versions'] == ['1', '2'] for row in rows)
    foreign = crossed()
    foreign.metadata['tirx_closed_segments'][0]['weight_versions'] = ['3']
    with pytest.raises(ValueError, match='provenance'):
        export_episode(foreign, allow_crossing=True)


def test_async_group_normalizes_siblings_of_different_policies():
    episodes = [crossed(0)] + [episode(i) for i in range(1, 20)]
    rows = [row for s in episodes for row in export_episode(s, allow_crossing=True)]
    with pytest.raises(ValueError, match='Mixed or missing episode policy version|single frozen policy'):
        post_process_rewards(ARGS, rows)
    expected = group_advantages([s.metadata['tirx_performance_score'] for s in episodes])
    assert post_process_rewards(ASYNC_ARGS, rows)[1] == [expected[0]] * 3 + expected[1:]


def test_async_source_admits_the_authorized_groups_of_cohort_tasks(monkeypatch):
    from slime.data.data_source import RolloutDataSource
    from examples.tirx_agent.generate import TASK_IDS
    from examples.tirx_agent.one_step import BoundedGroupDataSource

    rows = [Sample(prompt=task, metadata={'task': task, 'task_id': TASK_IDS[task]}) for task in ('add_rmsnorm', 'silu_and_mul')]

    class Dataset:
        samples = rows
        def __len__(self): return len(self.samples)

    def init(source, args):
        source.args = args
        source.dataset = Dataset()
        source.consumers = {}
        source._restored_consumers = {}
        source.epoch_id = source.sample_group_index = source.sample_index = source.sample_offset = 0
        source.metadata = {}

    monkeypatch.setattr(RolloutDataSource, '__init__', init)
    args = SimpleNamespace(num_rollout=3, rollout_batch_size=1, n_samples_per_prompt=20, rollout_shuffle=False)
    source = BoundedGroupDataSource(args)
    groups = [group for _ in range(5) for group in source.get_samples(1)]
    assert [g[0].prompt for g in groups] == ['add_rmsnorm', 'silu_and_mul', 'add_rmsnorm']  # the next epoch wraps
    assert [g[0].group_index for g in groups] == [0, 1, 2]
    assert [s.index for g in groups for s in g] == list(range(60))
    assert source.get_samples(1) == []
    # Two groups in flight: two groups per step, so 3 steps admit 6 groups.
    two = BoundedGroupDataSource(SimpleNamespace(num_rollout=3, rollout_batch_size=2, n_samples_per_prompt=20,
                                                 rollout_shuffle=False))
    assert [g[0].group_index for _ in range(8) for g in two.get_samples(1)] == list(range(6))
    for size in (0, 3):
        with pytest.raises(ValueError, match='groups per rollout'):
            BoundedGroupDataSource(SimpleNamespace(num_rollout=3, rollout_batch_size=size, n_samples_per_prompt=20,
                                                   rollout_shuffle=False))
    with pytest.raises(RuntimeError, match='read-only'):
        source.add_samples([groups[0]])
    rows[1] = Sample(prompt='old', metadata={'task': 'gemm', 'task_id': 'gemm_bf16_b200_open_nt_128_stable_harness_v8'})
    with pytest.raises(ValueError, match='outside the cohort'):
        BoundedGroupDataSource(args)


def test_real_sample_tool_masks_and_continuation():
    async def run():
        tokenizer, env = Tokenizer(), Environment()
        s = Sample(prompt='Write a kernel', metadata={'task_id':'smoke'})
        texts = iter(['{"name":"run_command","arguments":{"command":"write"}}',
                      '{"name":"evaluate","arguments":{}}',
                      '{"name":"submit","arguments":{}}'])
        async def infer(ids, budget):
            tokens = tokenizer.encode(next(texts))
            return {'meta_info':{'output_token_logprobs':[[-.2,i,None] for i in tokens],
                    'finish_reason':{'type':'stop'}, 'weight_version':'v0'}}
        async def evaluate(source, metadata):
            return {'correct':True, 'eligible':True, 'latency_ms':1., 'baseline_ms':2.}
        await run_episode(SimpleNamespace(), s, tokenizer, infer, env, evaluate,
                          max_context=16384, stop_on_correct=True)
        count = sum(s.loss_mask)
        prefix = s.tokens.copy()
        await run_episode(SimpleNamespace(), s, tokenizer, infer, env, evaluate,
            max_context=16384, max_generated_tokens=1000,
            continuation_observation={'tool_result':{'status':'passed'}})
        assert s.tokens[:len(prefix)] == prefix
        assert sum(s.loss_mask) > count
        assert s.weight_versions == ['v0'] * 3
        assert len(s.rollout_log_probs) == len(s.loss_mask) == s.response_length
        assert all(p == 0 for p,m in zip(s.rollout_log_probs,s.loss_mask) if m == 0)
    asyncio.run(run())


@pytest.mark.parametrize('params', [{'top_p':.95}, {'temperature':.6}, {'top_k':20}, {'min_p':.1}])
def test_sampling_gate(params):
    with pytest.raises(ValueError, match='full-support'): validate_sampling(params)


def test_version_gate():
    assert policy_versions({'weight_version':'0', 'weight_versions':[{'version':'0'}]}) == {'0'}
    for meta in ({}, {'weight_version':None}, {'weight_version':'1','weight_versions':[{'version':'0'}]}):
        with pytest.raises(ValueError): policy_versions(meta)


# Acquisition compacts at its third exchange. The optimization phase starts from a second,
# forced compaction only when the window is still past the trigger there (a failed summary, or a
# tiny trigger); otherwise the episode keeps its last compaction for later.
@pytest.mark.parametrize('accept_summary,trigger,optimization_compacts', [
    (True, .15, False), (False, .15, True), (True, .01, True), (False, .01, True)])
def test_actual_compaction_then_phase_continuation_preserves_accounting(accept_summary, trigger, optimization_compacts):
    from examples.tirx_agent.compaction import Checkpoint

    class NativeTokenizer(Tokenizer):
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            text = ''.join('<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' for m in messages)
            if add_generation_prompt: text += '<|im_start|>assistant\n'
            return self.encode(text) if tokenize else text

    class VerboseEnvironment(Environment):
        async def run(self, command):
            await super().run(command)
            return {'output':'x' * 1000, 'exit_code':0}

    async def run():
        tok, env, cp = NativeTokenizer(), VerboseEnvironment(), Checkpoint(trigger)
        s = Sample(group_index=0, index=0, rollout_id=0, prompt='Write a kernel',
                   metadata={'task_id':'smoke', 'tirx_policy_versions':['v0']})
        calls = iter(['{"name":"run_command","arguments":{"command":"write"}}'] * 3 +
                     ['{"name":"evaluate","arguments":{}}', '{"name":"submit","arguments":{}}'])
        sampled = []  # (token, log-prob) in sampling order; each log-prob is distinct
        async def infer(ids, remaining):
            if 'Write a factual continuation checkpoint' in tok.decode(ids):
                text = 'Kernel saved; evaluate next.' if accept_summary else '<tool_call>'
            else: text = next(calls)
            output = tok.encode(text)
            pairs = [[-(len(sampled) + n + 1) / 1e4, i, None] for n, i in enumerate(output)]
            sampled.extend((i, p) for p, i, _ in pairs)
            return {'meta_info':{'output_token_logprobs':pairs,
                    'finish_reason':{'type':'stop'}, 'weight_version':'v0'}}
        async def evaluate(source, metadata):
            return {'correct':True, 'eligible':True, 'latency_ms':1., 'baseline_ms':2.}
        def format_observation(observation):
            import json
            return '<|im_start|>user\n' + json.dumps(observation) + '<|im_end|>\n<|im_start|>assistant\n'
        options = dict(instruction_text='Use tools.', max_context=20000, max_observation_tokens=2000,
                       max_generated_tokens=5000, compaction=cp, format_observation=format_observation)
        await run_episode(SimpleNamespace(), s, tok, infer, env, evaluate, stop_on_correct=True, **options)
        assert cp.attempts == 1
        assert s.metadata['tirx_closed_segments'][1]['landed'] == accept_summary
        first_count = len(sampled)
        await run_episode(SimpleNamespace(), s, tok, infer, env, evaluate,
            continuation_observation={'tool_result':{'status':'passed'}}, **options)
        assert s.metadata['tirx_termination'] == 'submitted'
        assert len(sampled) > first_count
        assert s.metadata['tirx_token_costs']['generated_tokens'] == len(sampled)
        summaries = [(c['kind'], c.get('landed')) for c in s.metadata['tirx_closed_segments']]
        expected = [('execution', None), ('summary', accept_summary)]
        if optimization_compacts:
            expected += [('execution', None), ('summary', accept_summary)]
        assert summaries == expected
        assert cp.attempts == 1 + optimization_compacts
        # Replace only the mock evaluator's synthetic score to test the real export boundary.
        s.metadata['tirx_performance_score'] = episode().metadata['tirx_performance_score']
        s.reward = s.metadata['tirx_performance_score']['reward']
        rows = export_episode(s)
        # One training sample per context: executions alternate with their summaries, and the
        # last execution context holds the optimization turns.
        assert [row.metadata['tirx_context_kind'] for row in rows] == [k for k, _ in expected] + ['execution']
        assert [row.metadata['tirx_segment'] for row in rows] == list(range(len(rows)))
        trained = []
        for row in rows:
            response = row.tokens[len(row.tokens) - row.response_length:]
            assert len(row.loss_mask) == len(row.rollout_log_probs) == row.response_length
            trained += [(t, p) for t, m, p in zip(response, row.loss_mask, row.rollout_log_probs) if m]
            # A context's prompt is never trained: a summary sample's prompt is the dialogue it
            # summarizes, and a resumed execution starts from the note and recent exchanges.
            assert all(p == 0 for p, m in zip(row.rollout_log_probs, row.loss_mask) if not m)
        # Every sampled token trains exactly once, in order, with its own log-prob.
        assert trained == sampled
    asyncio.run(run())


def test_one_step_source_admits_one_group_and_preserves_cursor(monkeypatch):
    from slime.data.data_source import RolloutDataSource
    from examples.tirx_agent.one_step import OneGroupDataSource, NoTrainingDataSource

    class Dataset:
        samples = [Sample(prompt='kernel task')]
        def __len__(self): return len(self.samples)

    def init(source, args):
        source.args = args
        source.dataset = Dataset()
        source.consumers = {}
        source._restored_consumers = {}
        source.epoch_id = source.sample_group_index = source.sample_index = source.sample_offset = 0
        source.metadata = {}

    monkeypatch.setattr(RolloutDataSource, '__init__', init)
    args = SimpleNamespace(num_rollout=1, rollout_batch_size=1, n_samples_per_prompt=20,
                           rollout_shuffle=False)
    source = OneGroupDataSource(args)
    assert source.get_samples(0) == []
    group, = source.get_samples(50)
    assert len(group) == 20
    assert [sample.index for sample in group] == list(range(20))
    assert {sample.group_index for sample in group} == {0}
    assert source.get_samples(1) == []
    restored = OneGroupDataSource(args)
    restored.load_state_dict(source.state_dict())
    assert restored.get_samples(1) == []
    with pytest.raises(RuntimeError, match='read-only'):
        restored.add_samples([group])
    with pytest.raises(ValueError, match='zero training rollouts'):
        NoTrainingDataSource(args)
    args.num_rollout = 0
    startup = NoTrainingDataSource(args)
    assert startup.get_samples(50) == []
    assert startup.sample_group_index == startup.sample_index == 0


@pytest.mark.parametrize('field,value', [('num_rollout', 2), ('rollout_batch_size', 2), ('n_samples_per_prompt', 19)])
def test_one_step_source_rejects_expanded_training_scope(field, value):
    from examples.tirx_agent.one_step import OneGroupDataSource
    config = dict(num_rollout=1, rollout_batch_size=1, n_samples_per_prompt=20)
    config[field] = value
    with pytest.raises(ValueError, match='twenty siblings'):
        OneGroupDataSource(SimpleNamespace(**config))


def test_fresh_batch_of_two_groups_needs_all_forty_episodes():
    import torch
    from examples.tirx_agent.one_step import admit_batch
    data = dict(rollout_ids=torch.arange(40), num_microbatches=[40],
        log_probs=[torch.tensor([-.2, -100.]) for _ in range(40)],
        rollout_log_probs=[torch.tensor([-.2, 0.]) for _ in range(40)],
        loss_masks=[torch.tensor([1, 0]) for _ in range(40)])
    assert not admit_batch(data, 40)['failed']
    with pytest.raises(ValueError, match='Require 20 original'):
        admit_batch(data)


def forty_episodes():
    import torch
    return dict(rollout_ids=list(range(40)), num_microbatches=[40],
        log_probs=[torch.tensor([-.2, -100.]) for _ in range(40)],
        rollout_log_probs=[torch.tensor([-.2, 0.]) for _ in range(40)],
        loss_masks=[torch.tensor([1, 0]) for _ in range(40)])


def test_fresh_batch_guard_skips_episodes_without_actions():
    """Two groups in flight: one excluded placeholder in each group (episodes 5 and 30)."""
    import torch
    from examples.tirx_agent.one_step import admit_batch
    data = forty_episodes()
    for e in (5, 30):  # placeholders: one masked token, a replayed log-prob far from the rollout's
        data['log_probs'][e], data['rollout_log_probs'][e] = torch.tensor([-30.]), torch.tensor([0.])
        data['loss_masks'][e] = torch.tensor([0])
    report = admit_batch(data, 40)
    assert not report['failed'] and not report['withheld'] and report['excluded_episodes'] == [5, 30]
    assert report['batch_alignment']['actions'] == 38
    assert report['batch_alignment']['group_extreme_fraction'] == 0
    assert {c['episode'] for c in report['contexts']} == set(range(40)) - {5, 30}
    # One episode that is far off is left out; more than a tenth of the batch's episodes stop it.
    data['log_probs'][7] = torch.tensor([-10., -100.])
    report = admit_batch(data, 40)
    assert not report['failed'] and report['batch_alignment']['drop_episodes'] == [7]
    assert report['batch_alignment']['actions'] == 37 and report['batch_alignment']['before_drops']['actions'] == 38
    for e in range(8, 12):
        data['log_probs'][e] = torch.tensor([-10., -100.])
    report = admit_batch(data, 40)
    assert report['failed'] and not report['batch_alignment']['drop_episodes']


def test_a_group_of_different_reward_terms_is_withheld_and_the_other_group_still_trains():
    mixed, trained = [sibling(i, 0) for i in range(20)], [sibling(i, 1) for i in range(20, 40)]
    mixed[3].metadata['tirx_performance_score']['reward_formula'] = {'formula': 'gate_log', 'reference_ms': .1}
    rows = [row for s in mixed + trained for row in export_episode(s)]
    training._excluded_streak[0] = 0
    advantages = post_process_rewards(ARGS, rows)[1]
    assert advantages[:20] == [0.] * 20 and all(row.remove_sample for row in rows[:20])
    assert rows[0].metadata['tirx_withheld'] == 'siblings graded under different reward terms'
    assert advantages[20:] == group_advantages([s.metadata['tirx_performance_score'] for s in trained])
    assert not any(row.remove_sample for row in rows[20:])


def test_fresh_batch_guard_admits_a_withheld_group_and_passes_an_all_withheld_batch():
    import torch
    from examples.tirx_agent.one_step import admit_batch
    data = forty_episodes()
    for e in range(20):  # group 0 withheld: every sibling masked by slime (remove_sample)
        data['loss_masks'][e] = torch.tensor([0, 0])
    report = admit_batch(data, 40)
    assert not report['failed'] and not report['withheld'] and report['excluded_episodes'] == list(range(20))
    assert report['batch_alignment']['actions'] == 20
    for e in range(20, 40):
        data['loss_masks'][e] = torch.tensor([0, 0])
    report = admit_batch(data, 40)
    assert not report['failed'] and report['withheld'] and report['batch_alignment']['status'] == 'no_actions'
    assert report['batch_alignment']['actions'] == 0 and report['excluded_episodes'] == list(range(40))
    # An empty context inside an episode that still has actions remains a defect.
    data = forty_episodes()
    data['rollout_ids'].append(3)
    data['num_microbatches'] = [41]
    for key, value in (('log_probs', [-.2, -.2]), ('rollout_log_probs', [-.2, -.2]), ('loss_masks', [0, 0])):
        data[key].append(torch.tensor(value))
    with pytest.raises(ValueError, match='Empty action mask'):
        admit_batch(data, 40)


def test_fresh_batch_replay_guard_masks_observations_and_checks_all_episodes():
    import torch
    from examples.tirx_agent.one_step import frozen_batch_report
    data = dict(rollout_ids=torch.arange(20), num_microbatches=[20],
        log_probs=[torch.tensor([-.2, -100.]) for _ in range(20)],
        rollout_log_probs=[torch.tensor([-.2, 0.]) for _ in range(20)],
        loss_masks=[torch.tensor([1, 0]) for _ in range(20)])
    assert frozen_batch_report(data)['outside'] == 0
    assert not frozen_batch_report(data)['failed']
    data['log_probs'][-1][0] = -10.
    assert frozen_batch_report(data)['outside'] == 1
    assert frozen_batch_report(data)['failed']
    data['log_probs'][-1][0] = float('nan')
    assert frozen_batch_report(data)['outside'] == 1
    assert frozen_batch_report(data)['failed']
    data['rollout_ids'][-1] = 0
    with pytest.raises(ValueError, match='Require 20 original'):
        frozen_batch_report(data)
    data['rollout_ids'][-1] = 19
    data['loss_masks'][-1] = torch.tensor([2, 0])
    with pytest.raises(ValueError, match='action mask'):
        frozen_batch_report(data)


def test_sglang_prefill_replay_aligns_ids_and_masks_observations(tmp_path):
    import runpy
    replay = runpy.run_path(str(Path(__file__).resolve().parents[1] /
        'setup/tirx-b200/rl/sglang_context_replay.py'))['replay_contexts']
    source = tmp_path / 'contexts.json'
    source.write_text(json.dumps({'status': 'passed', 'checkpoint': 'frozen', 'contexts': [{
        'tokens': [10, 11, 12, 13, 14], 'response_length': 3, 'kind': 'execution',
        'rollout_log_probs': [-.1, 0., -.3], 'loss_mask': [1, 0, 1]}]}))
    pairs = [[None, 10, None], [-.2, 11, None], [-.1, 12, None], [-100., 13, None], [-.3, 14, None]]

    def request(path, payload):
        assert path == '/generate' and payload['logprob_start_len'] == 0
        return {'meta_info': {'weight_version': 'frozen-checkpoint-smoke',
                             'input_token_logprobs': pairs}}

    result = replay(source, tmp_path, 'frozen', request)
    assert result['contexts'][0]['action_tokens'] == 2
    assert result['contexts'][0]['ratio_min'] == result['contexts'][0]['ratio_max'] == 1
    pairs.pop(0)  # The alternative API representation omits the first prompt token.
    assert replay(source, tmp_path, 'frozen', request)['status'] == 'passed'
    pairs[-1][1] = 99
    with pytest.raises(ValueError, match='token IDs'):
        replay(source, tmp_path, 'frozen', request)
    pairs[-1][1] = 14
    pairs[-1][0] = -1.
    with pytest.raises(ValueError, match='prefill/decode mismatch'):
        replay(source, tmp_path, 'frozen', request)
    assert json.loads((tmp_path / 'prefill-result.json').read_text())['contexts'][0]['outside_0_8_to_1_2'] == 1


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.parametrize('outcome', ['success', 'skipped', 'nonfinite', 'exception'])
def test_optimizer_guard_records_actual_completion_and_rejects_second_call(tmp_path, monkeypatch, outcome):
    import torch.distributed as dist
    from examples.tirx_agent.one_step import guard_optimizer_step
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    monkeypatch.setattr(dist, 'get_rank', lambda: 0)
    (tmp_path / 'fresh-replay-rank-0.json').write_text(json.dumps({'status': 'passed'}))
    calls = []
    def step():
        calls.append(True)
        if outcome == 'exception':
            raise RuntimeError('interrupted optimizer')
        return outcome != 'skipped', float('nan') if outcome == 'nonfinite' else 2., 0
    optimizer = SimpleNamespace(step=step)
    guard_optimizer_step(None, 0, 0, None, optimizer, None)
    assert not (tmp_path / 'optimizer-completed-rank-0.json').exists()
    if outcome == 'success':
        assert optimizer.step() == (True, 2., 0)
    else:
        with pytest.raises((ValueError, RuntimeError)):
            optimizer.step()
    record = json.loads((tmp_path / 'optimizer-completed-rank-0.json').read_text())
    assert record['status'] == ('completed' if outcome == 'success' else 'failed')
    with pytest.raises(FileExistsError):
        optimizer.step()
    assert len(calls) == 1


def test_incomplete_probability_diagnostic_cannot_claim_full_coverage(tmp_path):
    import runpy
    replay = runpy.run_path(str(Path(__file__).resolve().parents[1] /
        'setup/tirx-b200/rl/sglang_context_replay.py'))['replay_contexts']
    source = tmp_path / 'contexts.json'
    manifest = {'checkpoint': 'frozen', 'purpose': 'diagnostic only; ungraded, never train',
        'generated_tokens': 1, 'contexts': [{'tokens': [10, 11], 'response_length': 1,
        'kind': 'execution', 'loss_mask': [1], 'rollout_log_probs': [-.2]}]}
    source.write_text(json.dumps(manifest))
    def request(path, payload):
        return {'meta_info': {'weight_version': 'frozen-checkpoint-smoke',
            'input_token_logprobs': [[None, 10, None], [-.2, 11, None]]}}
    with pytest.raises(ValueError, match='validated capture'):
        replay(source, tmp_path, 'frozen', request)
    report = replay(source, tmp_path, 'frozen', request, allow_incomplete=True)
    assert report['status'] == 'diagnostic_passed' and not report['coverage_complete']
    assert 'status' not in json.loads(source.read_text())
    manifest['generated_tokens'] = 2
    source.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='action accounting'):
        replay(source, tmp_path, 'frozen', request, allow_incomplete=True)


def test_diagnostic_scheduler_respects_node_reservations_and_unknown_hostlists():
    import runpy
    blockers = runpy.run_path(str(Path(__file__).resolve().parents[1] /
        'setup/tirx-b200/rl/defer_cpu_validation.py'))['gpu_blocking_steps']
    text = '\n'.join([
        'StepId=3006977_80.5 NodeList=node-[108,298] TRES=cpu=256,gres/gpu=16',
        'StepId=3006977_80.10 NodeList=node-298 TRES=cpu=128,gres/gpu=8',
        'StepId=3006977_80.11 NodeList=node-108 TRES=cpu=16,gres/gpu=1',
        'StepId=3006977_80.12 NodeList=node-[101,102] TRES=gres/gpu=2',
        'StepId=3006977_80.13 NodeList=node-108 TRES=cpu=4,mem=16G'])
    assert blockers(text, ['3006977_80.5'], 'node-108') == ['3006977_80.11', '3006977_80.12']
    assert blockers(text, ['3006977_80.5']) == ['3006977_80.10', '3006977_80.11', '3006977_80.12']
    assert blockers(text, [], 'node-108')[0] == '3006977_80.5'
    assert blockers(text, ['3006977_80.5'], 'node-108', capacity=8) == ['3006977_80.11', '3006977_80.12']
    exact = '\n'.join(line for line in text.splitlines() if '.12 ' not in line)
    assert blockers(exact, ['3006977_80.5'], 'node-108', capacity=8) == []
    assert blockers(exact, ['3006977_80.5'], 'node-108', capacity=8, required=8) == ['3006977_80.11']
    assert blockers(text, ['3006977_80.5'], 'node-108', capacity=8,
                    node_lists={'node-[101,102]': ['node-101', 'node-102']}) == []
    assert blockers(text, ['3006977_80.5'], 'node-108', capacity=8,
                    node_lists={'node-[101,102]': ['node-108', 'node-102']}) == ['3006977_80.11', '3006977_80.12']


def test_prefix_probe_excludes_target_from_input_and_validates_score_identity(tmp_path):
    import runpy
    probe = runpy.run_path(str(Path(__file__).resolve().parents[1] /
        'setup/tirx-b200/rl/sglang_prefix_probe.py'))['probe_prefixes']
    source = tmp_path / 'points.json'
    source.write_text(json.dumps({'checkpoint': 'frozen', 'points': [{
        'prefix': [10, 11], 'token': 12, 'recorded_logprob': -.2, 'prefill_logprob': -.4}]}))
    pair = [-.2, 12, None]
    def request(path, payload):
        assert payload['input_ids'] == [10, 11]
        assert payload['token_ids_logprob'] == [12]
        return {'meta_info': {'weight_version': 'frozen-checkpoint-smoke',
            'output_token_ids_logprobs': [[pair]]}}
    result = probe(source, tmp_path, 'frozen', request)
    assert result['status'] == 'diagnostic_complete'
    assert result['points'][0]['prefix_vs_recorded'] == 1
    pair[1] = 99
    with pytest.raises(ValueError, match='target-token'):
        probe(source, tmp_path, 'frozen', request)


@pytest.mark.parametrize('fused', [False, True])
def test_cpu_adam_checkpoint_initialization_preserves_weights_and_first_update(fused):
    import torch
    from slime.backends.megatron_utils.transformer_engine import _initialize_cpu_adam_checkpoint_state
    param = torch.nn.Parameter(torch.tensor([1., -2., .5]))
    reference = torch.nn.Parameter(param.detach().clone())
    adam = torch.optim.AdamW([param], lr=.01, fused=fused)
    reference_adam = torch.optim.AdamW([reference], lr=.01, fused=fused)
    hybrid = SimpleNamespace(gpu_optimizer=None, cpu_optimizers=[adam])
    def sync():
        hybrid.state = {param: {**adam.state[param], 'master_param': param}}
    hybrid._sync_sub_optimizers_state_to_hdo = sync
    before = param.detach().clone()
    _initialize_cpu_adam_checkpoint_state(hybrid)
    assert torch.equal(param, before) and param.grad is None
    assert adam.state[param]['step'].item() == 0
    assert not adam.state[param]['exp_avg'].any()
    assert hybrid.state[param]['master_param'] is param
    param.grad = torch.tensor([.2, -.3, .7])
    reference.grad = param.grad.clone()
    adam.step()
    reference_adam.step()
    assert torch.equal(param, reference)
    moment = adam.state[param]['exp_avg'].clone()
    _initialize_cpu_adam_checkpoint_state(hybrid)
    assert adam.state[param]['step'].item() == 1
    assert torch.equal(adam.state[param]['exp_avg'], moment)


@pytest.mark.parametrize('phase', ['acquisition', 'optimization'])
def test_wall_clock_deadline_is_trained_like_the_turn_limit(phase):
    """An episode past its wall-clock deadline is graded and exported, never excluded; in the
    optimization phase it keeps the first-correct kernel without a new compaction or turn."""
    import time
    from examples.tirx_agent.compaction import Checkpoint

    async def run():
        tok, env, cp = Tokenizer(), Environment(), Checkpoint(.01)
        s = Sample(group_index=0, index=0, rollout_id=0, prompt='Write a kernel',
                   metadata={'task_id':'smoke', 'tirx_policy_versions':['v0']})
        calls = iter(['{"name":"run_command","arguments":{"command":"write"}}',
                      '{"name":"evaluate","arguments":{}}'])
        async def infer(ids, remaining):
            output = tok.encode(next(calls))
            return {'meta_info':{'output_token_logprobs':[[-.1, i, None] for i in output],
                    'finish_reason':{'type':'stop'}, 'weight_version':'v0'}}
        async def evaluate(source, metadata):
            return {'correct':True, 'eligible':True, 'latency_ms':1., 'baseline_ms':2.}
        options = dict(max_context=20000, max_generated_tokens=5000, compaction=cp,
                       evaluate_final_candidate=True)
        if phase == 'acquisition':
            await run_episode(SimpleNamespace(), s, tok, infer, env, evaluate, stop_on_correct=True,
                              deadline=time.monotonic() - 1, **options)
            assert s.response_length == 0 and s.reward == -1
        else:
            await run_episode(SimpleNamespace(), s, tok, infer, env, evaluate, stop_on_correct=True, **options)
            assert s.metadata['tirx_termination'] == 'first_correct'
            attempts, generated = cp.attempts, sum(s.loss_mask)
            await run_episode(SimpleNamespace(), s, tok, infer, env, evaluate, deadline=time.monotonic() - 1,
                continuation_observation={'tool_result':{'status':'passed'}},
                **options)
            assert (cp.attempts, sum(s.loss_mask)) == (attempts, generated)
            assert s.metadata['tirx_best']['id'] == 1 and s.reward == 2.
        assert s.metadata['tirx_termination'] == 'wall_clock' and s.status == Sample.Status.TRUNCATED
        return s

    s = asyncio.run(run())
    assert exclusion_causes(s) is None
    if phase == 'optimization':
        s.metadata['tirx_performance_score'] = episode().metadata['tirx_performance_score']
        s.reward = s.metadata['tirx_performance_score']['reward']
        assert sum(sum(row.loss_mask) for row in export_episode(s)) == s.metadata['tirx_token_costs']['generated_tokens']


def test_gpu_outcomes_without_a_verdict_are_not_graded():
    from examples.tirx_agent.performance_reward import failure_credit
    for kind in ('gpu_timeout', 'gpu_environment_error', 'gpu_execution_unconfirmed', 'gpu_evaluator_error'):
        assert failure_credit({'failure_kind': kind}) is None
    for kind in ('gpu_execution_error', 'gpu_runtime_error', 'correctness'):
        assert failure_credit({'failure_kind': kind}) == -1.
