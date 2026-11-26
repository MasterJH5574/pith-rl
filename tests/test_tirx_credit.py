"""CPU contracts of the two-phase and stairs credit modes (examples/tirx_agent/credit.py) at the
episode-to-trainer boundary: export_episode and post_process_rewards with slime's Sample."""
import asyncio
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
from examples.tirx_agent.performance_reward import VERSION, CALIBRATION, group_advantages
from examples.tirx_agent.test_core import Tokenizer, Environment
from examples.tirx_agent.training import (MAX_UNGRADED_PER_GROUP, excluded_episode, exclusion_causes, export_episode,
                                          log_credit_metrics, post_process_rewards)

NUM_GPUS = 0
TASK = 'gemm_bf16_b200_open_nt_128_rc2_v6'
REFERENCE = CALIBRATION[TASK][0]
ARGS = SimpleNamespace(n_samples_per_prompt=20, normalize_advantages=False)


def graded_score(latency, sha):
    return dict(version=VERSION, task_id=TASK, sha256=sha, median_latency_ms=latency,
                reward=math.log1p(REFERENCE / latency))


def credit_episode(index, first=None, best=None, group=0, stair=None):
    """One context: two generated tokens, an observation, two more, an observation (four sampled).
    `first`: the first correct kernel's latency, evaluated at the end of the first turn (offset 2).
    `best`: a later correct kernel's latency, evaluated at the end of the second turn (offset 5).
    `stair`: optionally a correct kernel between them, at offset 4 (a split second turn)."""
    candidates, score = [], dict(version=VERSION, task_id=TASK, reward=-1.)
    if first is not None:
        candidates.append({'id': 1, 'sha256': f'{index}-a', 'response_end': 2, 'costs': {'context_segment': 0},
                           'report': {'correct': True, 'eligible': True, 'latency_ms': first}})
        score = graded_score(first, f'{index}-a')
    if stair is not None:
        candidates.append({'id': 2, 'sha256': f'{index}-s', 'response_end': 4, 'costs': {'context_segment': 0},
                           'report': {'correct': True, 'eligible': True, 'latency_ms': stair}})
    if best is not None:
        candidates.append({'id': 3, 'sha256': f'{index}-b', 'response_end': 5, 'costs': {'context_segment': 0},
                           'report': {'correct': True, 'eligible': True, 'latency_ms': best}})
        if best < first:
            score = graded_score(best, f'{index}-b')
    return Sample(group_index=group, index=index, rollout_id=index, prompt='task',
        tokens=[7, 8, 11, 12, 0, 13, 14, 0], response_length=6, loss_mask=[1, 1, 0, 1, 1, 0],
        rollout_log_probs=[-.1, -.2, 0., -.3, -.4, 0.], weight_versions=['v0'], reward=score['reward'],
        status=Sample.Status.COMPLETED, metadata={'tirx_performance_score': score,
        'tirx_policy_versions': ['v0'], 'tirx_token_costs': {'generated_tokens': 4},
        'tirx_candidates': candidates})


def export(samples, mode='two_phase', options=None):
    return [row for s in samples for row in export_episode(s, credit_mode=mode, credit_options=options)]


def by_phase(rows, advantages):
    acquisition, optimization = {}, {}
    for row, value in zip(rows, advantages, strict=True):
        target = acquisition if row.metadata['tirx_credit']['phase'] == 'acquisition' else optimization
        target.setdefault(row.rollout_id, []).append(value)
    return acquisition, optimization


def test_default_mode_is_the_episode_export():
    for sample in (credit_episode(0, .01, .005), credit_episode(1)):
        default, explicit = export_episode(sample), export_episode(sample, credit_mode='episode')
        assert [r.to_dict() for r in default] == [r.to_dict() for r in explicit]
        assert len(default) == 1 and 'tirx_credit' not in default[0].metadata
        assert default[0].tokens == sample.tokens and default[0].loss_mask == sample.loss_mask
    group = [credit_episode(i, .01, .005 if i < 3 else None) for i in range(20)]
    _, advantages = post_process_rewards(ARGS, [r for s in group for r in export_episode(s)])
    assert advantages == group_advantages([s.metadata['tirx_performance_score'] for s in group])


def test_two_phase_split_is_token_exact():
    sample = credit_episode(0, .01, .005)
    rows = export_episode(sample, credit_mode='two_phase')
    assert [r.metadata['tirx_credit']['phase'] for r in rows] == ['acquisition', 'optimization']
    acquisition, optimization = rows
    # The acquisition piece ends with the first-correct turn; the optimization piece's prompt is
    # everything before it in the same context, so each token keeps its own prefix and log-prob.
    assert acquisition.tokens == [7, 8, 11, 12] and acquisition.response_length == 2
    assert optimization.tokens == sample.tokens and optimization.response_length == 4
    assert optimization.loss_mask == [0, 1, 1, 0] and optimization.rollout_log_probs == [0., -.3, -.4, 0.]
    assert [r.metadata['tirx_segment'] for r in rows] == [0, 1]
    assert [r.metadata['tirx_context'] for r in rows] == [0, 0]
    assert optimization.metadata['tirx_credit']['reward'] == pytest.approx(math.log(2))
    assert all(r.reward == sample.reward for r in rows)


def test_episode_without_a_correct_kernel_is_one_segment_with_its_reward():
    rows = export_episode(credit_episode(0), credit_mode='two_phase')
    assert len(rows) == 1 and rows[0].metadata['tirx_credit']['phase'] == 'acquisition'
    assert rows[0].reward == -1.


def test_group_with_no_improver():
    group = [credit_episode(i, .01 * (1 + i / 10), .01 * (1 + i / 10)) for i in range(12)]
    group += [credit_episode(i) for i in range(12, 20)]
    rows = export(group)
    _, advantages = post_process_rewards(ARGS, rows)
    acquisition, optimization = by_phase(rows, advantages)
    expected = group_advantages([s.metadata['tirx_performance_score'] for s in group])
    assert [acquisition[i][0] for i in range(20)] == expected  # today's reward and normalization
    assert sorted(optimization) == list(range(12)) and all(v == [0.] for v in optimization.values())


def test_group_with_one_improver():
    group = [credit_episode(0, .01, .005)] + [credit_episode(i, .01, .01) for i in range(1, 10)]
    group += [credit_episode(i) for i in range(10, 20)]
    rows = export(group)
    _, advantages = post_process_rewards(ARGS, rows)
    acquisition, optimization = by_phase(rows, advantages)
    expected = group_advantages([s.metadata['tirx_performance_score'] for s in group])
    assert [acquisition[i][0] for i in range(20)] == expected
    # Leave-one-out over the ten episodes that reached a correct kernel, no std division.
    assert optimization[0] == [pytest.approx(math.log(2))]
    assert all(optimization[i] == [pytest.approx(-math.log(2) / 9)] for i in range(1, 10))
    # Order-independent.
    _, reverse = post_process_rewards(ARGS, rows[::-1])
    assert reverse == pytest.approx(advantages[::-1])


def test_fewer_than_two_correct_siblings_zero_the_optimization_advantage():
    group = [credit_episode(0, .01, .005)] + [credit_episode(i) for i in range(1, 20)]
    rows = export(group)
    _, advantages = post_process_rewards(ARGS, rows)
    acquisition, optimization = by_phase(rows, advantages)
    assert optimization == {0: [0.]}
    assert [acquisition[i][0] for i in range(20)] == group_advantages(
        [s.metadata['tirx_performance_score'] for s in group])


def ungraded(index, group=0):
    """An episode the CPU gate alone left ungraded, as generate.py excludes it."""
    sample = credit_episode(index, group=group)
    sample.status, sample.reward = Sample.Status.ABORTED, None
    sample.metadata['task_id'] = TASK
    sample.metadata['tirx_termination'] = 'max_turns'
    sample.metadata['tirx_candidates'] = [{'id': 1, 'sha256': 'b', 'report': {
        'correct': False, 'eligible': False, 'numerically_correct': None, 'failure_kind': 'cpu_check_timeout'}}]
    sample.metadata['tirx_performance_score'] = dict(version=VERSION, task_id=TASK, reward=None,
                                                     failure_kind='ungraded')
    return excluded_episode(sample, 'ungraded', exclusion_causes(sample))


def test_excluded_siblings_leave_both_pools():
    group = [credit_episode(0, .01, .005), credit_episode(1, .01, .01), credit_episode(2, .01, .01)]
    group += [credit_episode(i) for i in range(3, 18)]
    rows = export(group) + [ungraded(18), ungraded(19)]
    _, advantages = post_process_rewards(ARGS, rows)
    assert advantages[-2:] == [0., 0.]
    acquisition, optimization = by_phase(rows[:-2], advantages[:-2])
    assert [acquisition[i][0] for i in range(18)] == group_advantages(
        [s.metadata['tirx_performance_score'] for s in group], excluded=2)
    assert optimization[0] == [pytest.approx(math.log(2))]
    assert optimization[1] == optimization[2] == [pytest.approx(-math.log(2) / 2)]


def test_withheld_group_zeroes_both_phases():
    graded = 20 - MAX_UNGRADED_PER_GROUP - 1
    group = [credit_episode(i, .01, .005 if i == 0 else .01) for i in range(graded)]
    rows = export(group) + [ungraded(i) for i in range(graded, 20)]
    training._excluded_streak[0] = 0  # one mostly-excluded step, not a streak
    _, advantages = post_process_rewards(ARGS, rows)
    assert advantages == [0.] * len(rows)
    assert all(row.remove_sample for row in rows)


def test_mixed_credit_modes_in_one_group_are_rejected():
    rows = export([credit_episode(i, .01, .01) for i in range(10)])
    rows += [r for i in range(10, 20) for r in export_episode(credit_episode(i, .01, .01))]
    with pytest.raises(ValueError, match='mixes credit modes'):
        post_process_rewards(ARGS, rows)


def test_stairs_cuts_rewards_and_segment_mean_loss():
    sample = credit_episode(0, .01, .005, stair=.008)
    rows = export_episode(sample, credit_mode='stairs', credit_options={'gamma': .5})
    credit = [r.metadata['tirx_credit'] for r in rows]
    assert [(c['phase'], c['segment']) for c in credit] == [
        ('acquisition', 0), ('optimization', 1), ('optimization', 2)]
    assert credit[0]['episode']['cuts'] == [[0, 2], [0, 4], [0, 5]]
    assert [r.response_length for r in rows] == [2, 2, 1]
    d1, d2 = math.log(.01 / .008), math.log(.008 / .005)
    assert credit[1]['reward'] == pytest.approx(d1 + .5 * d2) and credit[2]['reward'] == pytest.approx(d2)
    # Each of the three segments has one or two sampled tokens; the rollout's four tokens weigh
    # 1/4 each under slime's per-rollout mean, so the scales make each segment weigh 1/3.
    for row, c in zip(rows, credit):
        assert sum(row.loss_mask) * c['loss_scale'] / 4 == pytest.approx(1 / 3)
    trained = [(t, p) for r in rows for t, m, p in zip(r.tokens[-r.response_length:], r.loss_mask,
                                                       r.rollout_log_probs) if m]
    assert trained == [(11, -.1), (12, -.2), (13, -.3), (14, -.4)]


def test_stairs_pool_all_segments_of_the_group():
    group = [credit_episode(0, .01, .005, stair=.008), credit_episode(1, .01, .01)]
    group += [credit_episode(i) for i in range(2, 20)]
    rows = export(group, 'stairs', {'gamma': 1.})
    _, advantages = post_process_rewards(ARGS, rows)
    values = {(r.rollout_id, r.metadata['tirx_credit']['segment']): (a, r.metadata['tirx_credit'])
              for r, a in zip(rows, advantages, strict=True)}
    d1, d2 = math.log(.01 / .008), math.log(.008 / .005)
    # Episode 0's two segments against episode 1's one (reward 0), then scaled per segment.
    advantage, credit = values[(0, 1)]
    assert advantage == pytest.approx((d1 + d2) * credit['loss_scale'])
    advantage, credit = values[(0, 2)]
    assert advantage == pytest.approx(d2 * credit['loss_scale'])
    advantage, credit = values[(1, 1)]
    assert advantage == pytest.approx(-(d1 + d2 + d2) / 2 * credit['loss_scale'])


def test_framework_conversion_keeps_pieces_in_one_rollout():
    from slime.data.batch_builder import BatchBuilder

    group = [credit_episode(0, .01, .005)] + [credit_episode(i, .01, .01) for i in range(1, 20)]
    rows = [Sample.from_dict(json.loads(json.dumps(r.to_dict()))) for r in export(group)]
    args = SimpleNamespace(**vars(ARGS),
        custom_reward_post_process_path='examples.tirx_agent.training.post_process_rewards',
        custom_convert_samples_to_train_data_path=None)
    data = BatchBuilder(args).convert(rows)
    assert data['rollout_ids'] == [i for i in range(20) for _ in range(2)]
    assert data['rollout_mask_sums'] == [4] * 40
    assert data['rewards'][1] == pytest.approx(math.log(2))


def test_metrics_hook(monkeypatch):
    from slime.observability import logging_utils

    logged = []
    monkeypatch.setattr(logging_utils, 'log', lambda args, metrics, step_key: logged.append(metrics))
    args = SimpleNamespace(wandb_always_use_train_step=False)
    rows = export([credit_episode(0, .01, .005), credit_episode(1, .02, .02), credit_episode(2)])
    assert log_credit_metrics(3, args, rows, None, 0.) is False
    metrics, = logged
    assert metrics['credit/episodes'] == 3 and metrics['credit/optimization_segments'] == 2
    assert metrics['credit/optimization_improvement_rate'] == .5
    assert metrics['credit/optimization_reward_mean'] == pytest.approx(math.log(2) / 2)
    assert metrics['credit/first_speedup_mean'] == pytest.approx((REFERENCE / .01 + REFERENCE / .02) / 2)
    assert metrics['rollout/step'] == 3
    logged.clear()
    assert log_credit_metrics(3, args, export_episode(credit_episode(0, .01, .005)), None, 0.) is False
    assert logged == []  # nothing under credit_mode 'episode'


# A real two-phase episode (core.run_episode) with compaction: acquisition compacts at its third
# exchange, then evaluates its first correct kernel; the optimization phase improves twice (one
# change below the 5% threshold) and submits; the submitted kernel is evaluated once at the end.
@pytest.mark.parametrize('mode', ['two_phase', 'stairs'])
@pytest.mark.parametrize('accept_summary,trigger', [(True, .15), (False, .15), (True, .01), (False, .01)])
def test_real_episode_segments_are_token_exact(mode, accept_summary, trigger):
    from examples.tirx_agent.compaction import Checkpoint

    class NativeTokenizer(Tokenizer):
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **kwargs):
            text = ''.join('<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' for m in messages)
            if add_generation_prompt: text += '<|im_start|>assistant\n'
            return self.encode(text) if tokenize else text

    class KernelEnvironment(Environment):
        async def run(self, command):
            await super().run(command)
            self.source = '# kernel ' + command
            return {'output': 'x' * 1000, 'exit_code': 0}

    latency = {'# kernel a': 1., '# kernel b': .5, '# kernel c': .49, '# kernel d': .4}

    def call(name, command=None):
        return json.dumps({'name': name, 'arguments': {'command': command} if command else {}})

    async def run():
        tok, env, cp = NativeTokenizer(), KernelEnvironment(), Checkpoint(trigger)
        s = Sample(group_index=0, index=0, rollout_id=0, prompt='Write a kernel',
                   metadata={'task_id': 'smoke', 'tirx_policy_versions': ['v0']})
        calls = iter([call('run_command', 'a')] * 3 + [call('evaluate'),
                      call('run_command', 'b'), call('evaluate'), call('run_command', 'c'), call('evaluate'),
                      call('run_command', 'd'), call('submit')])
        sampled, checks = [], []  # checks: (tokens sampled so far, kernel) at each evaluate/submit
        async def infer(ids, remaining):
            if 'Write a factual continuation checkpoint' in tok.decode(ids):
                text = 'Kernel saved; evaluate next.' if accept_summary else '<tool_call>'
            else:
                text = next(calls)
            output = tok.encode(text)
            pairs = [[-(len(sampled) + n + 1) / 1e4, i, None] for n, i in enumerate(output)]
            sampled.extend((i, p) for p, i, _ in pairs)
            if '"evaluate"' in text or '"submit"' in text:
                checks.append((len(sampled), env.source))
            return {'meta_info': {'output_token_logprobs': pairs,
                    'finish_reason': {'type': 'stop'}, 'weight_version': 'v0'}}
        async def evaluate(source, metadata):
            return {'correct': True, 'eligible': True, 'latency_ms': latency[source], 'baseline_ms': 2.}
        def format_observation(observation):
            return '<|im_start|>user\n' + json.dumps(observation) + '<|im_end|>\n<|im_start|>assistant\n'
        options = dict(instruction_text='Use tools.', max_context=20000, max_observation_tokens=2000,
                       max_generated_tokens=5000, compaction=cp, format_observation=format_observation,
                       evaluate_final_candidate=True)
        await run_episode(SimpleNamespace(), s, tok, infer, env, evaluate, stop_on_correct=True, **options)
        await run_episode(SimpleNamespace(), s, tok, infer, env, evaluate,
            continuation_observation={'tool_result': {'status': 'passed'}}, **options)
        assert s.metadata['tirx_termination'] == 'submitted'
        return s, sampled, checks

    s, sampled, checks = asyncio.run(run())
    # The judge's grade of the submitted kernel, in the reward's own units (reference 2 ms).
    graded = s.metadata['tirx_best']
    s.metadata['tirx_performance_score'] = dict(version=VERSION, task_id='smoke', reference_ms=2.,
        sha256=graded['sha256'], median_latency_ms=.4, reward=math.log1p(2 / .4))
    s.reward = s.metadata['tirx_performance_score']['reward']
    rows = export_episode(s, credit_mode=mode)
    assert all(row.reward == s.reward for row in rows)
    # Every sampled token trains exactly once, in order, with its own log-prob; a piece's prompt is
    # its context's tokens before it.
    trained, by_segment = [], {}
    for row in rows:
        response = row.tokens[len(row.tokens) - row.response_length:]
        tokens = [(t, p) for t, m, p in zip(response, row.loss_mask, row.rollout_log_probs) if m]
        assert tokens and all(p == 0 for p, m in zip(row.rollout_log_probs, row.loss_mask) if not m)
        trained += tokens
        by_segment.setdefault(row.metadata['tirx_credit']['segment'], []).extend(tokens)
    assert trained == sampled
    assert [row.metadata['tirx_segment'] for row in rows] == list(range(len(rows)))
    # Segment boundaries: the first correct kernel (a), then in stairs the >5% improvements b and d,
    # not c (2% over b). The last cut is the final submit, after which nothing was sampled.
    stairs = [checks[0][0]] + ([checks[1][0], checks[3][0]] if mode == 'stairs' else [])
    assert [k for _, k in checks] == ['# kernel a', '# kernel b', '# kernel c', '# kernel d']
    bounds = [0] + stairs + [len(sampled)]
    expected = [sampled[a:b] for a, b in zip(bounds, bounds[1:]) if a < b]
    assert [by_segment[k] for k in sorted(by_segment)] == expected
    rewards = {row.metadata['tirx_credit']['segment']: row.metadata['tirx_credit']['reward'] for row in rows}
    if mode == 'two_phase':
        assert rewards == {0: None, 1: pytest.approx(math.log(2.5))}
    else:
        assert rewards == {0: None, 1: pytest.approx(math.log(2) + .4 * math.log(1.25)),
                           2: pytest.approx(math.log(1.25))}
