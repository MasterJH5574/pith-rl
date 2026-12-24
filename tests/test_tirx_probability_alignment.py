import math

import pytest

from examples.tirx_agent.probability_alignment import alignment_report

TP4, TP8 = {'tp_size': 4}, {'tp_size': 8}


def test_identity_and_sparse_errors():
    report = alignment_report([-1.] * 1000, [-1.] * 1000)
    assert report['status'] == 'within_budget'
    assert report['empirical_importance_ess_fraction'] == 1
    trainer = [-1.] * 1000
    trainer[0] += math.log(0.7)
    report = alignment_report(trainer, [-1.] * 1000)
    assert report['status'] == 'within_budget'
    assert report['outside_20_percent'] == 1
    assert report['unit_positive_advantage_surrogate_shift'] == pytest.approx(.0003)
    assert report['unit_negative_advantage_surrogate_shift'] == pytest.approx(-.0002)


def test_dense_errors_and_extreme_rare_token_fail():
    assert 'mean_absolute_ratio_error' in alignment_report([-1. + math.log(1.1)] * 100, [-1.] * 100)['failures']
    trainer = [-10.] * 1000
    trainer[0] += math.log(0.1)
    assert 'extreme_ratio' in alignment_report(trainer, [-10.] * 1000)['failures']
    assert 'outside_fraction' in alignment_report([-2.], [-1.])['failures']


@pytest.mark.parametrize('trainer,behavior', [([], []), ([-1.], []), ([float('nan')], [-1.]), ([float('-inf')], [-1.]), ([.1], [-1.])])
def test_invalid_probabilities_fail(trainer, behavior):
    with pytest.raises(ValueError):
        alignment_report(trainer, behavior)


def test_broad_admission_requires_exact_policy_and_trainable_settings():
    from copy import deepcopy
    from examples.tirx_agent.probability_alignment import POLICY, validate_broad_report
    alignment = alignment_report([-1.], [-1.])
    report = dict(status='passed', alignment_policy=POLICY.copy(), coverage_complete=True,
        checkpoint='checkpoint', capture_deterministic_inference=False,
        capture_disable_radix_cache=False, capture_cuda_graph=True, capture_tp_size=4, qwen_gdn_backend='fla',
        capture_episode_interrupted=False, capture_infrastructure_error=None,
        episode_alignment=alignment, contexts=[{'alignment': alignment}] * 3, strict_budget_failed=False,
        batch_alignment=_verdict())
    validate_broad_report(report, 'checkpoint', TP4)
    # Reports from the concluded precision investigation still carry its fields, all False or '0'.
    validate_broad_report({**report, 'fla_disable_backend_dispatch': '0', 'fp32_lm_head': False,
        'capture_fp32_lm_head': False, 'sglang_batch_invariant': False, 'unfused_te_diagnostic': False,
        'capture_qk_rounding_diagnostic': False}, 'checkpoint', TP4)
    for field, value in [('status', 'diagnostic_passed'), ('coverage_complete', False),
                         ('alignment_policy', {}), ('capture_disable_radix_cache', True),
                         ('capture_tp_size', 1),
                         ('qwen_gdn_backend', 'native'), ('capture_episode_interrupted', True),
                         ('capture_infrastructure_error', 'worker crashed')]:
        changed = deepcopy(report)
        changed[field] = value
        with pytest.raises(ValueError):
            validate_broad_report(changed, 'checkpoint', TP4)
    with pytest.raises(ValueError):
        validate_broad_report(report, 'different-checkpoint', TP4)
    # The batch verdict admits, also when the strict budget failed; without it nothing does.
    validate_broad_report({**report, 'strict_budget_failed': True}, 'checkpoint', TP4)
    with pytest.raises(ValueError, match='batch alignment'):
        validate_broad_report({k: v for k, v in report.items() if k != 'batch_alignment'}, 'checkpoint', TP4)
    with pytest.raises(ValueError, match='batch alignment'):
        validate_broad_report({**report, 'batch_alignment': _verdict(k3=.0031)},
                              'checkpoint', TP4)
    # Captures from the earlier code hold the verdict under 'trial' (test_gates_accept_legacy_...).
    legacy = {k: v for k, v in report.items() if k not in ('batch_alignment', 'strict_budget_failed')}
    validate_broad_report({**legacy, 'v1_failed': True, 'trial': _legacy_verdict()}, 'checkpoint', TP4)


@pytest.mark.parametrize('id_type', ['list', 'tensor'])
def test_fresh_guard_accepts_sparse_outlier_but_rejects_bad_context(id_type):
    import torch
    from examples.tirx_agent.one_step import frozen_batch_report
    # The Megatron actor delivers rollout_ids as a list of ints and loss masks as int tensors.
    ids = list(range(20)) if id_type == 'list' else torch.arange(20)
    data = dict(rollout_ids=ids, num_microbatches=[20],
        log_probs=[torch.full((1000,), -1.) for _ in range(20)],
        rollout_log_probs=[torch.full((1000,), -1.) for _ in range(20)],
        loss_masks=[torch.ones(1000, dtype=torch.int) for _ in range(20)])
    data['log_probs'][0][0] += math.log(.7)
    assert frozen_batch_report(data)['outside'] == 1
    assert not frozen_batch_report(data)['failed']
    # A bad short context cannot be hidden by the other 20,000 actions.
    data['rollout_ids'] = [*data['rollout_ids'], 0]
    data['log_probs'].append(torch.tensor([-1. + math.log(.7)]))
    data['rollout_log_probs'].append(torch.tensor([-1.]))
    data['loss_masks'].append(torch.ones(1))
    assert frozen_batch_report(data)['failed']


def test_fresh_guard_fails_closed_on_any_defect_after_reaching_all_reduce(tmp_path, monkeypatch):
    """A crash in the report must still reach the collective, or other pipeline stages hang."""
    import json
    import sys
    from types import ModuleType
    import torch
    import torch.distributed as dist
    import examples.tirx_agent.one_step as one_step

    state = ModuleType('megatron.core.parallel_state')
    state.get_data_parallel_world_size = lambda: 1
    state.is_pipeline_last_stage = lambda: True
    core = ModuleType('megatron.core')
    core.parallel_state = state
    for name, module in (('megatron', ModuleType('megatron')), ('megatron.core', core),
                         ('megatron.core.parallel_state', state)):
        monkeypatch.setitem(sys.modules, name, module)
    reduced = []
    monkeypatch.setattr(dist, 'all_reduce', lambda tensor: reduced.append(int(tensor.item())))
    monkeypatch.setattr(dist, 'get_rank', lambda: 3)
    monkeypatch.setattr(torch, 'tensor', lambda value, **kw: torch.as_tensor(value, dtype=kw.get('dtype')))
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    def broken(data, *_):
        raise AttributeError('unexpected field type')
    monkeypatch.setattr(one_step, 'frozen_batch_report', broken)
    with pytest.raises(ValueError, match='optimizer withheld'):
        one_step.guard_frozen_batch(_correction_args(), 0, {})
    assert reduced == [1]
    report = json.loads((tmp_path / 'fresh-replay-rank-3.json').read_text())
    assert report['status'] == 'failed' and 'unexpected field type' in report['error']


def _fake_megatron(monkeypatch, tmp_path):
    import sys
    from types import ModuleType
    import torch
    import torch.distributed as dist

    state = ModuleType('megatron.core.parallel_state')
    state.get_data_parallel_world_size = lambda: 1
    state.is_pipeline_last_stage = lambda: True
    core = ModuleType('megatron.core')
    core.parallel_state = state
    for name, module in (('megatron', ModuleType('megatron')), ('megatron.core', core),
                         ('megatron.core.parallel_state', state)):
        monkeypatch.setitem(sys.modules, name, module)
    reduced = []
    monkeypatch.setattr(dist, 'all_reduce', lambda tensor: reduced.append(int(tensor.item())))
    monkeypatch.setattr(dist, 'get_rank', lambda: 3)
    original = torch.tensor
    monkeypatch.setattr(torch, 'tensor', lambda value, **kw: original(value, dtype=kw.get('dtype')))
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    return reduced


def _group(extreme_episodes=(0,)):
    import torch
    data = dict(rollout_ids=list(range(20)), num_microbatches=[20],
        log_probs=[torch.full((5000,), -1.) for _ in range(20)],
        rollout_log_probs=[torch.full((5000,), -1.) for _ in range(20)],
        loss_masks=[torch.ones(5000, dtype=torch.int) for _ in range(20)])
    for e in extreme_episodes:
        data['log_probs'][e][7] += math.log(.2)  # one ratio of 0.2: v1 extreme_ratio
    return data


def test_guard_admits_lone_extreme_token_without_masking(tmp_path, monkeypatch):
    """The strict budget would withhold on one extreme ratio; the batch check admits it and leaves
    the loss masks alone, since slime's rollout correction rejects it in the loss."""
    import json
    import examples.tirx_agent.one_step as one_step

    reduced = _fake_megatron(monkeypatch, tmp_path)
    data = _group()
    one_step.guard_frozen_batch(_correction_args(), 0, data)
    assert reduced == [0]
    report = json.loads((tmp_path / 'fresh-replay-rank-3.json').read_text())
    assert report['status'] == 'passed' and report['strict_budget_failed'] is True
    assert report['batch_alignment']['extreme_tokens'] == 1 and 'trial' not in report
    assert all(int(m.sum()) == 5000 for m in data['loss_masks'])


def test_guard_records_per_episode_excess_as_a_warning(tmp_path, monkeypatch):
    """The step-9 case: one episode above the per-episode caps while the batch is within budget.
    The update goes ahead and the episode is named in per_episode_warnings."""
    import json
    import examples.tirx_agent.one_step as one_step

    reduced = _fake_megatron(monkeypatch, tmp_path)
    data = _group(extreme_episodes=())
    data['log_probs'][3][:100] += math.log(.7)    # 2% of one episode outside [0.8, 1.2]
    data['log_probs'][5][:] += math.log(1.0202)   # mean |r-1| 0.0202 in another
    one_step.guard_frozen_batch(_correction_args(), 0, data)
    assert reduced == [0]
    verdict = json.loads((tmp_path / 'fresh-replay-rank-3.json').read_text())['batch_alignment']
    assert verdict['status'] == 'within_budget' and verdict['failures'] == []
    assert verdict['policy']['version'] == 'alignment-k3-gate-v3'
    assert verdict['per_episode_warnings'] == ['episode 3: outside_20_percent_fraction 0.0200',
                                               'episode 5: mean_absolute_ratio_error 0.0202']


def test_guard_withholds_when_misalignment_is_broad(tmp_path, monkeypatch):
    import json
    import examples.tirx_agent.one_step as one_step

    _fake_megatron(monkeypatch, tmp_path)
    data = _group(extreme_episodes=())
    for e in range(20):
        data['log_probs'][e][:300] += math.log(.7)  # 6% of every episode: k3_kl 0.0034, below the limit of an episode
    with pytest.raises(ValueError, match='optimizer withheld'):
        one_step.guard_frozen_batch(_correction_args(), 0, data)
    verdict = json.loads((tmp_path / 'fresh-replay-rank-3.json').read_text())['batch_alignment']
    assert verdict['failures'] == ['group_k3_kl 0.003400 above group_k3_kl_max 0.003'] and not verdict['drop_episodes']
    assert len(verdict['warnings']) == 2 and len(verdict['per_episode_warnings']) == 20


def test_guard_withholds_when_extremes_are_not_rare(tmp_path, monkeypatch):
    import json
    import examples.tirx_agent.one_step as one_step

    _fake_megatron(monkeypatch, tmp_path)
    data = _group(extreme_episodes=())
    for log_probs in data['log_probs']:
        log_probs[:6] += math.log(.2)  # 120 of 100,000 extreme: every per-episode limit holds
    with pytest.raises(ValueError, match='optimizer withheld'):
        one_step.guard_frozen_batch(_correction_args(), 0, data)
    report = json.loads((tmp_path / 'fresh-replay-rank-3.json').read_text())
    assert report['batch_alignment']['failures'] == ['group_extreme_fraction 0.001200 above group_extreme_fraction_max 0.001']


def _correction_args(**changes):
    from types import SimpleNamespace
    import examples.tirx_agent.one_step as one_step
    args = SimpleNamespace(context_parallel_size=1, **one_step.ROLLOUT_CORRECTION_ARGS)
    vars(args).update(changes)
    return args


def test_guard_requires_slime_correction_in_the_loss(tmp_path, monkeypatch):
    import examples.tirx_agent.one_step as one_step

    _fake_megatron(monkeypatch, tmp_path)
    for changes in (dict(use_tis=False), dict(custom_tis_function_path=None), dict(custom_config_path=None)):
        with pytest.raises(ValueError, match='requires slime rollout correction'):
            one_step.guard_frozen_batch(_correction_args(**changes), 0, _group())


def test_slime_mis_config_masks_truncates_and_vetoes():
    """The standing policy delegates per-token handling to slime's mis.py with its mis.yaml:
    ratios outside [0.5, 2] are rejected, kept weights are capped at 2, and a ratio below 1e-4
    rejects the whole sequence."""
    from pathlib import Path
    from types import SimpleNamespace
    import torch
    import yaml
    from examples.train_infer_mismatch_helper.mis import compute_mis_weights

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / 'examples/train_infer_mismatch_helper/mis.yaml').read_text())
    args = SimpleNamespace(**config)
    rollout = [torch.full((6,), -1.), torch.full((6,), -1.)]
    train = [r.clone() for r in rollout]
    train[0][1] += math.log(.2)    # extreme low: rejected
    train[0][2] += math.log(3.)    # extreme high: rejected
    train[0][3] += math.log(1.5)   # kept, weighted
    train[1][4] += math.log(1e-5)  # below the veto: the whole sequence is rejected
    masks = [torch.ones(6), torch.ones(6)]
    weights, kept, _ = compute_mis_weights(args, train_log_probs=train, rollout_log_probs=rollout, loss_masks=masks)
    assert kept[0].tolist() == [1, 0, 0, 1, 1, 1] and kept[1].sum() == 0
    assert weights[0][3] / weights[0][0] == pytest.approx(1.5)
    assert weights[0][2] / weights[0][0] == pytest.approx(2.)  # truncated (and rejected)


def _verdict(k3=8e-4, extreme=5e-5, outside=.004, **fields):
    """A verdict as this code writes it, with the measured values the start-up check reads."""
    from examples.tirx_agent.alignment_policy import policy
    return {'policy': policy(), 'status': 'within_budget', 'actions': 1000, 'group_k3_kl': k3,
            'group_extreme_fraction': extreme, 'group_outside_20_percent_fraction': outside, **fields}


def test_start_up_judges_measured_values_by_the_limits_of_this_run():
    """Not by the limits the replay was judged with: a looser or stricter run reads the same evidence."""
    from examples.tirx_agent.alignment_policy import policy
    from examples.tirx_agent.probability_alignment import validate_pithtrain_broad_report

    def check(limits, **values):
        return validate_pithtrain_broad_report(_pithtrain_report(batch_alignment=_verdict(**values)), 'ckpt',
                                               {'pp': 1, 'cp': 8}, TP8, limits=limits)
    assert check(policy(), status='outside_budget')['group_k3_kl'] == 8e-4
    check(policy(changes={'group_k3_kl_max': .004}), k3=.0035)
    with pytest.raises(ValueError, match='above group_k3_kl_max 0.0005'):
        check(policy(changes={'group_k3_kl_max': .0005}))
    old = policy('alignment-batch-gate-v2')
    check(old, k3=None)  # the old rule does not ask for it
    with pytest.raises(ValueError, match='group_outside_20_percent_fraction'):
        check(old, outside=.0051)
    # Values without the episodes that were left out are not the evidence's.
    with pytest.raises(ValueError, match='above group_k3_kl_max'):
        check(policy(), before_drops={'group_k3_kl': .0032})


def test_start_up_measures_older_evidence_from_its_stored_ratios(tmp_path):
    import json
    from examples.tirx_agent.probability_alignment import validate_pithtrain_broad_report
    layout = {'pp': 1, 'cp': 8}
    report = _pithtrain_report(generated_tokens=4)
    del report['batch_alignment']['group_k3_kl']
    with pytest.raises(ValueError, match='lacks a value'):
        validate_pithtrain_broad_report(report, 'ckpt', layout, TP8, directory=tmp_path)
    for index, ratios in enumerate(([1., 1.05], [.96, 1.])):
        (tmp_path / f'context-{index}.json').write_text(json.dumps({'action_ratios': ratios}))
    measured = validate_pithtrain_broad_report(report, 'ckpt', layout, TP8, directory=tmp_path)
    assert measured['group_k3_kl'] == pytest.approx((.05 - math.log(1.05) - .04 - math.log(.96)) / 4)
    (tmp_path / 'context-1.json').write_text(json.dumps({'action_ratios': [.5, 1.]}))
    with pytest.raises(ValueError, match='above group_k3_kl_max'):
        validate_pithtrain_broad_report(report, 'ckpt', layout, TP8, directory=tmp_path)
    (tmp_path / 'context-1.json').write_text(json.dumps({'action_ratios': [1.]}))  # one ratio is missing
    with pytest.raises(ValueError, match='lacks a value'):
        validate_pithtrain_broad_report(report, 'ckpt', layout, TP8, directory=tmp_path)


def _legacy_verdict(status='within_budget'):
    """The batch verdict as reports written before the rename hold it: under 'trial', with a
    policy version and guard_masks."""
    verdict = _verdict(k3=8e-4 if status == 'within_budget' else .0031, status=status)
    return {**verdict, 'policy': {'extreme_band': [.5, 2.], 'version': 'rollout-correction-v1', 'guard_masks': False}}


def _pithtrain_report(**changes):
    report = {'status': 'passed', 'coverage_complete': True, 'checkpoint': 'ckpt', 'trainer': 'pithtrain',
              'contexts': [{}, {}, {}], 'layout': {'pp': 1, 'cp': 8, 'fsdp': 8},
              'capture_deterministic_inference': False, 'capture_disable_radix_cache': False,
              'capture_cuda_graph': True, 'capture_tp_size': 8,
              'capture_episode_interrupted': False, 'capture_infrastructure_error': None,
              'strict_budget_failed': True,
              'batch_alignment': _verdict()}
    report.update(changes)
    return report


def test_pithtrain_gate_admits_batch_verdict_in_the_training_layout():
    from examples.tirx_agent.probability_alignment import validate_pithtrain_broad_report
    layout = {'pp': 1, 'cp': 8}
    validate_pithtrain_broad_report(_pithtrain_report(), 'ckpt', layout, TP8)
    validate_pithtrain_broad_report(_pithtrain_report(
        capture_fp32_lm_head=False, capture_qk_rounding_diagnostic=False), 'ckpt', layout, TP8)
    for changes, message in [
            (dict(layout={'pp': 1, 'cp': 1}), 'layout'),
            (dict(batch_alignment=_verdict(k3=.0031)), 'batch alignment'),
            (dict(batch_alignment=_verdict(extreme=.0011)), 'batch alignment'),
            (dict(batch_alignment=_verdict(k3=None)), 'batch alignment'),
            (dict(batch_alignment=_verdict(actions=0)), 'batch alignment'),
            (dict(batch_alignment=None), 'batch alignment'),
            (dict(coverage_complete=False), 'complete'),
            (dict(trainer='megatron'), 'complete'),
            (dict(capture_disable_radix_cache=True), 'recipe'),
            (dict(capture_tp_size=4), 'recipe'),
            (dict(capture_episode_interrupted=True), 'Interrupted'),
            (dict(capture_infrastructure_error='worker crashed'), 'infrastructure')]:
        with pytest.raises(ValueError, match=message):
            validate_pithtrain_broad_report(_pithtrain_report(**changes), 'ckpt', layout, TP8)


@pytest.mark.parametrize('version', ['rollout-correction-v1', 'mask-extremes-trial-v2'])
def test_gates_accept_legacy_trial_verdict_with_matching_thresholds(version):
    """Captures from the earlier code record the verdict under 'trial'; only its values count."""
    from examples.tirx_agent.probability_alignment import validate_pithtrain_broad_report
    layout = {'pp': 1, 'cp': 8}
    legacy = _legacy_verdict()
    legacy['policy']['version'] = version
    report = _pithtrain_report(v1_failed=True, trial=legacy)
    del report['batch_alignment'], report['strict_budget_failed']
    validate_pithtrain_broad_report(report, 'ckpt', layout, TP8)
    with pytest.raises(ValueError, match='batch alignment'):
        validate_pithtrain_broad_report({**report, 'trial': _legacy_verdict('outside_budget')}, 'ckpt', layout, TP8)
    stricter = _legacy_verdict()
    stricter['policy']['extreme_band'] = [.4, 2.]  # its extreme share is another one
    with pytest.raises(ValueError, match='batch alignment'):
        validate_pithtrain_broad_report({**report, 'trial': stricter}, 'ckpt', layout, TP8)


def test_gate_requires_the_inference_recipe_at_the_training_tp_size():
    """The one inference recipe; a capture admits only training engines of its TP size."""
    from types import SimpleNamespace
    from examples.tirx_agent.probability_alignment import validate_pithtrain_broad_report
    from examples.tirx_agent.rollout_recipe import capture_recipe, training_recipe
    layout = {'pp': 1, 'cp': 8}
    assert capture_recipe(_pithtrain_report()) == TP8
    validate_pithtrain_broad_report(_pithtrain_report(), 'ckpt', layout, TP8)
    old = dict(capture_deterministic_inference=True, capture_disable_radix_cache=True, capture_cuda_graph=False)
    for report, recipe in [
            (_pithtrain_report(**old), TP8),                                   # the retired recipe
            (_pithtrain_report(capture_tp_size=8), TP4),                       # TP differs
            (_pithtrain_report(capture_cuda_graph=False), TP8),                # a partial recipe
            ({k: v for k, v in _pithtrain_report().items() if k != 'capture_tp_size'}, TP8)]:
        with pytest.raises(ValueError, match='recipe'):
            validate_pithtrain_broad_report(report, 'ckpt', layout, recipe)
    args = SimpleNamespace(sglang_enable_deterministic_inference=False, sglang_disable_radix_cache=False,
                           sglang_disable_cuda_graph=False, rollout_num_gpus_per_engine=8)
    assert training_recipe(args) == TP8
    for flag, value in (('sglang_enable_deterministic_inference', True), ('sglang_disable_radix_cache', True),
                        ('sglang_disable_cuda_graph', True)):
        with pytest.raises(ValueError, match='inference recipe'):
            training_recipe(SimpleNamespace(**{**vars(args), flag: value}))

def _group_report(**changes):
    report = {'kind': 'group_replay', 'checkpoint': 'ckpt', 'trainer': 'pithtrain',
              'layout': {'pp': 1, 'cp': 8, 'fsdp': 8}, 'capture_deterministic_inference': False,
              'capture_disable_radix_cache': False, 'capture_cuda_graph': True, 'capture_tp_size': 8,
              'group_size': 20, 'episodes_covered': 20, 'coverage_complete': True,
              'batch_alignment': _verdict()}
    report.update(changes)
    return report


def test_group_replay_report_admits_as_gate_evidence():
    from examples.tirx_agent.probability_alignment import validate_group_report
    layout = {'pp': 1, 'cp': 8}
    validate_group_report(_group_report(), 'ckpt', TP8, trainer='pithtrain', layout=layout)
    validate_group_report(_group_report(trainer='megatron', layout='one context per forward', capture_tp_size=4),
                          'ckpt', TP4, trainer='megatron')
    for changes, message in [
            (dict(kind=None), 'complete group replay'),
            (dict(coverage_complete=False), 'complete group replay'),
            (dict(checkpoint='other'), 'complete group replay'),
            (dict(trainer='megatron'), 'complete group replay'),
            (dict(episodes_covered=19), 'full group'),
            (dict(group_size=None), 'full group'),
            (dict(layout={'pp': 1, 'cp': 1}), 'layout'),
            (dict(capture_tp_size=4), 'recipe'),
            (dict(capture_disable_radix_cache=True), 'recipe'),
            (dict(batch_alignment=_verdict(k3=.0031)), 'batch alignment')]:
        with pytest.raises(ValueError, match=message):
            validate_group_report(_group_report(**changes), 'ckpt', TP8, trainer='pithtrain', layout=layout)


def test_group_summary_judges_episodes_as_units(tmp_path):
    """summarize: per-episode limits apply per sibling and group limits to all actions."""
    import importlib.util
    import json
    import math
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('episode_alignment', Path(__file__).resolve().parents[1]
                                                  / 'setup/tirx-b200/rl/episode_alignment.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    contexts, owners = [], []
    for episode in range(20):
        contexts.append({'loss_mask': [1] * 100})
        owners.append(f'group-0-episode-{episode}')
    manifest = {'contexts': contexts, 'episode_of_context': owners, 'generated_tokens': 2000,
                'deterministic_inference': False, 'disable_radix_cache': False, 'cuda_graph': True,
                'tp_size': 8, 'group_size': 20, 'group_episodes': 20, 'source_run': 'run'}
    (tmp_path / 'contexts.json').write_text(json.dumps(manifest))
    (tmp_path / 'trainer').mkdir()
    (tmp_path / 'trainer/result.json').write_text(json.dumps(
        {'checkpoint': 'ckpt', 'trainer': 'pithtrain', 'layout': {'pp': 1, 'cp': 8}}))
    for index in range(20):
        ratios = [1.01] * 100
        if index == 0:
            ratios[0] = 1.5  # one sibling: 1% outside [0.8, 1.2], within its 1% limit; group 0.05%
        (tmp_path / f'trainer/context-{index}.json').write_text(json.dumps({'action_ratios': ratios}))
    module.summarize(tmp_path / 'contexts.json', tmp_path)
    report = json.loads((tmp_path / 'group-alignment.json').read_text())
    assert report['coverage_complete'] and report['episodes_covered'] == 20
    assert report['batch_alignment']['status'] == 'within_budget'
    assert len(report['batch_alignment']['episodes']) == 20
    assert math.isclose(report['batch_alignment']['group_outside_20_percent_fraction'], 1 / 2000)
    # A missing context breaks coverage.
    (tmp_path / 'trainer/context-3.json').unlink()
    module.summarize(tmp_path / 'contexts.json', tmp_path)
    assert not json.loads((tmp_path / 'group-alignment.json').read_text())['coverage_complete']
