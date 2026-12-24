"""A batch that fails the alignment check: the policy and its options, what the trainer does with each decision, and the
real train.py loop around it, with stand-ins only for Ray, the model and the engines."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.distributed as dist

from examples.tirx_agent import alignment_batch, alignment_hold, alignment_policy
from examples.tirx_agent.one_step import (ROLLOUT_CORRECTION_ARGS, guard_frozen_batch_pithtrain,
                                          guard_optimizer_step_pithtrain)

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]
TOKENS = 1000
BAD = .083  # every log-prob off by this: k3_kl 0.0035


# The policy and its options

def test_the_default_policy_is_the_approved_rule():
    policy = alignment_policy.run_policy({})
    assert policy['version'] == 'alignment-k3-gate-v3' and policy['changed'] == []
    assert (policy['group_k3_kl_max'], policy['group_extreme_fraction_max'], policy['episode_k3_kl_max']) == (.003, .001, .005)
    assert policy['group_outside_20_percent_fraction_max'] is None
    assert (policy['group_outside_20_percent_fraction_warn'], policy['group_k3_kl_warn']) == (.01, .0016)
    assert alignment_policy.hold_options({}) == (1800, 'stop')
    old = alignment_policy.run_policy({'TIRX_ALIGNMENT_POLICY': 'alignment-batch-gate-v2'})
    assert (old['group_outside_20_percent_fraction_max'], old['group_k3_kl_max'], old['episode_k3_kl_max']) == (.005, None, None)


def test_every_number_is_an_option_and_the_record_names_the_changed_ones():
    changes = {name: [.4, 3.] if name == 'extreme_band' else False if name == 'stop_on_version_mismatch' else .0123
               for name in alignment_policy.POLICIES[alignment_policy.DEFAULT_POLICY]}
    policy = alignment_policy.run_policy({'TIRX_ALIGNMENT_LIMITS': json.dumps(changes)})
    assert {name: policy[name] for name in changes} == changes and policy['changed'] == sorted(changes)
    assert alignment_policy.change(policy, {'group_k3_kl_max': .003})['changed'] == sorted(set(changes) - {'group_k3_kl_max'})


@pytest.mark.parametrize('limits', ['x', '[]', '{"k3": 1}', '{"group_k3_kl_max": "1"}', '{"group_k3_kl_max": NaN}',
                                    '{"group_k3_kl_max": -1}', '{"group_k3_kl_max": true}', '{"extreme_band": [2, 3]}',
                                    '{"group_extreme_fraction_max": 1.5}', '{"dropped_episode_fraction_max": null}',
                                    '{"group_k3_kl_max": null, "group_extreme_fraction_max": null}'])
def test_bad_limits_are_refused(limits):
    with pytest.raises(ValueError):
        alignment_policy.run_policy({'TIRX_ALIGNMENT_LIMITS': limits})


def test_bad_options_are_refused():
    for name, value in (('POLICY', 'v9'), ('WAIT_MINUTES', 'soon'), ('WAIT_MINUTES', '-1'), ('WAIT_MINUTES', 'inf'), ('NO_ANSWER', 'accept')):
        with pytest.raises(ValueError):
            alignment_policy.run_policy({f'TIRX_ALIGNMENT_{name}': value})
            alignment_policy.hold_options({f'TIRX_ALIGNMENT_{name}': value})


# The trainer's side

@pytest.fixture
def trainer(monkeypatch, tmp_path):
    """One training rank: pithtrain's layout and a gloo group of one."""
    try:
        from pithtrain.contexts import distributed
    except ImportError:
        distributed = SimpleNamespace()
        for name, fields in (('pithtrain', {}), ('pithtrain.contexts', {'distributed': distributed})):
            module = ModuleType(name)
            module.__dict__.update(fields)
            monkeypatch.setitem(sys.modules, name, module)
    for name, value in dict(pp_size=1, cp_size=1, cp_rank=0).items():
        monkeypatch.setattr(distributed, name, value, raising=False)
    for name in list(os.environ):
        if name.startswith('TIRX_'):
            monkeypatch.delenv(name)
    output, shared = tmp_path / 'output', tmp_path / 'shared'
    output.mkdir()
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(output))
    monkeypatch.setenv('TIRX_ALIGNMENT_DIR', str(shared))
    monkeypatch.setattr(alignment_hold, 'POLL_SECONDS', .01)
    monkeypatch.setenv('TIRX_ALIGNMENT_WAIT_MINUTES', '.5')  # an unexpected hold fails its test instead of hanging it
    monkeypatch.setattr(alignment_hold, '_skipped', [])
    dist.init_process_group('gloo', init_method=f'file://{tmp_path}/store', rank=0, world_size=1)
    yield SimpleNamespace(output=output, shared=shared)
    dist.destroy_process_group()


def batch(groups=1, shift=None, first=0):
    """20 x `groups` episodes of TOKENS actions and one observation; shift: {episode: log-prob error}."""
    ids = list(range(first, first + 20 * groups))
    raw = [float(rid % 20 % 4) for rid in ids]
    mean = sum(raw) / len(raw)
    sigma = math.sqrt(sum((x - mean) ** 2 for x in raw) / len(raw))
    rewards = [(x - mean) / (sigma + 1e-6) for x in raw]
    rollout = [torch.full((TOKENS + 1,), -1.) for _ in ids]
    return dict(rollout_ids=ids, num_microbatches=[len(ids)], rewards=rewards, rollout_log_probs=rollout,
                log_probs=[r + (shift or {}).get(rid, 0.) for rid, r in zip(ids, rollout, strict=True)],
                tokens=[torch.zeros(TOKENS + 6, dtype=torch.long) for _ in ids],
                loss_masks=[torch.tensor([1] * TOKENS + [0]) for _ in ids],
                rollout_mask_sums=torch.full((len(ids),), float(TOKENS)),
                advantages=[torch.full((TOKENS + 1,), x) for x in rewards], returns=[torch.full((TOKENS + 1,), x) for x in rewards],
                weight_versions=[['1'] for _ in ids])


def arguments(**fields):
    return SimpleNamespace(**{**ROLLOUT_CORRECTION_ARGS, 'num_rollout': 3, 'rollout_batch_size': 1, 'start_rollout_id': 0,
                              'held_batch_path': 'examples.tirx_agent.alignment_hold.settle', 'flush_cache_interval': 0,
                              'save': None, 'save_interval': 3, 'load': None, **fields})


def replay(trainer, rollout_id=0):
    return json.loads((trainer.output / f'steps/rollout-{rollout_id}/fresh-replay-rank-0.json').read_text())


def test_report_carries_the_policy_and_the_new_measures(trainer):
    assert guard_frozen_batch_pithtrain(arguments(), 0, batch(shift={e: .02 for e in range(20)})) is None
    verdict = replay(trainer)['batch_alignment']
    assert verdict['policy'] == alignment_policy.run_policy()
    k3 = math.exp(.02) - 1 - .02
    assert verdict['group_k3_kl'] == pytest.approx(k3, rel=1e-3)
    assert verdict['group_mean_signed_ratio_error'] == pytest.approx(math.exp(.02) - 1, rel=1e-4)
    assert len(verdict['episodes']) == 20 and verdict['episodes'][3]['k3_kl'] == pytest.approx(k3, rel=1e-3)
    record = alignment_batch.metrics(replay(trainer))
    assert record['rollout/alignment/k3_kl'] == verdict['group_k3_kl'] and record['rollout/alignment/held'] == 0
    assert record['rollout/alignment/episode_k3_kl/03'] == verdict['episodes'][3]['k3_kl']


def test_warnings_do_not_stop(trainer):
    data = batch()
    for log_probs in data['log_probs']:
        log_probs[:20] += .3  # 2% of the tokens: k3_kl 0.001
    assert guard_frozen_batch_pithtrain(arguments(), 0, data) is None
    report = replay(trainer)
    assert report['status'] == 'passed'
    assert report['batch_alignment']['warnings'] == [
        'group_outside_20_percent_fraction 0.020000 above group_outside_20_percent_fraction_warn 0.01']


def test_one_bad_episode_is_left_out_and_its_group_normalized_again(trainer):
    data = batch(shift={3: .3})
    assert guard_frozen_batch_pithtrain(arguments(), 0, data) is None
    report = replay(trainer)
    assert report['dropped_episodes'] == [3] and report['excluded_episodes'] == [3] and not report['withheld']
    assert report['batch_alignment']['group_k3_kl'] == pytest.approx(0, abs=1e-9)
    assert report['batch_alignment']['before_drops']['group_k3_kl'] > .002
    assert len(report['batch_alignment']['episodes']) == 20  # the report still shows the episode left out
    assert not data['loss_masks'][3].any() and data['rollout_mask_sums'][3] == 0
    kept = [e for e in range(20) if e != 3]
    raw = [float(e % 4) for e in kept]
    mean = sum(raw) / 19
    sigma = math.sqrt(sum((x - mean) ** 2 for x in raw) / 19)
    assert [data['rewards'][e] for e in kept] == pytest.approx([(x - mean) / (sigma + 1e-6) for x in raw], abs=1e-5)
    for e in kept:
        assert data['loss_masks'][e].sum() == TOKENS
        assert torch.allclose(data['advantages'][e], torch.full((TOKENS + 1,), data['rewards'][e]))


def test_many_bad_episodes_hold_the_batch_unchanged(trainer):
    data = batch(shift={3: .3, 4: .3, 5: .3})
    before = [mask.clone() for mask in data['loss_masks']]
    held = guard_frozen_batch_pithtrain(arguments(), 0, data)
    assert held['held'] and '3 episodes above episode_k3_kl_max' in held['failures'][0]
    assert all(torch.equal(a, b) for a, b in zip(before, data['loss_masks'], strict=True))
    assert replay(trainer)['status'] == 'held' and held['policy'] == alignment_policy.run_policy()
    import numpy
    values = numpy.load(held['values'])
    assert values['trainer_logprobs'].shape == values['loss_masks'].shape == (20 * (TOKENS + 1),)
    assert values['tokens'].shape == (20 * (TOKENS + 6),) and values['weight_versions'][0] == '1'
    assert (values['trainer_logprobs'] - values['engine_logprobs']).reshape(20, -1)[3, 0] == pytest.approx(.3)
    # The optimizer's own guard refuses a batch that is still held.
    with pytest.raises(ValueError, match='did not pass'):
        guard_optimizer_step_pithtrain(arguments(), 0, 0, torch.tensor(1.), (SimpleNamespace(step=None),))


def test_a_defect_is_held_too_and_without_the_option_it_raises(trainer):
    data = batch()
    data['rollout_ids'][-1] = 0
    assert 'original episodes' in guard_frozen_batch_pithtrain(arguments(), 0, data)['failures'][0]
    with pytest.raises(ValueError, match='optimizer withheld'):
        guard_frozen_batch_pithtrain(arguments(held_batch_path=None), 1, data)


def test_credit_pieces_are_not_dropped_from(trainer):
    data = batch(shift={3: .3})
    data['rollout_ids'][1] = 0  # two pieces of one episode with their own advantages
    with pytest.raises(ValueError, match='credit mode'):
        alignment_batch.leave_out(data, [3])


def test_a_group_with_too_many_left_out_is_withheld():
    data = batch(groups=2)
    masked, advantages, withheld = alignment_batch.leave_out(data, list(range(11)) + [25])
    assert masked == set(range(20)) | {25} and withheld == [0]
    assert set(advantages) == set(range(20, 40)) - {25}


def test_the_allowed_staleness_never_holds_a_batch(trainer):
    # One group in flight may train one policy behind, two may train two; an episode may span several versions.
    for groups, versions in ((1, ['3', '4']), (1, ['3']), (2, ['2', '3', '4']), (2, ['2'])):
        data = batch(groups=groups)
        data['weight_versions'] = [versions] * (20 * groups)
        assert guard_frozen_batch_pithtrain(arguments(rollout_batch_size=groups, trained_weight_version=4), 0, data) is None
        assert replay(trainer)['policy_versions']['problems'] == []


def test_a_policy_the_run_does_not_allow_holds_the_batch(trainer, monkeypatch):
    def fresh():
        data = batch()
        data['weight_versions'] = [['4', '3'] for _ in range(20)]
        data['weight_versions'][2], data['weight_versions'][4], data['weight_versions'][5] = ['2', '3'], ['5'], []
        return data
    args, data = arguments(trained_weight_version=4), fresh()
    held = guard_frozen_batch_pithtrain(args, 0, data)
    versions = replay(trainer)['policy_versions']
    assert versions['actions_by_age'] == {'-1': TOKENS, '1': 17 * TOKENS, '2': TOKENS} and versions['bound'] == 1
    assert held['failures'] == versions['problems'] == [
        'episode 2: versions [2, 3], the trainer holds 4', 'episode 4: versions [5], the trainer holds 4', 'episode 5: versions []']
    # Each decision can settle it: dropping some of them is not enough, dropping all of them is.
    drop = {'action': 'drop', 'check': 1, 'episodes': [2, 4]}
    assert guard_frozen_batch_pithtrain(args, 0, data, decision=drop)['failures'] == ['episode 5: versions []']
    assert guard_frozen_batch_pithtrain(args, 0, data, decision={**drop, 'episodes': [2, 4, 5]}) is None
    assert guard_frozen_batch_pithtrain(args, 0, fresh(), decision={'action': 'skip', 'check': 1}) is None
    accept = {'action': 'accept', 'check': 1, 'limits': {'stop_on_version_mismatch': False}}
    assert guard_frozen_batch_pithtrain(args, 0, fresh(), decision=accept) is None
    assert len(replay(trainer)['policy_versions']['problems']) == 3  # still reported
    # Without allowed crossing every token must come from the trainer's own version.
    data = batch()
    data['weight_versions'] = [['3']] * 20
    assert guard_frozen_batch_pithtrain(arguments(trained_weight_version=4, flush_cache_interval=1), 0, data)['held']
    del data['weight_versions']
    assert 'does not carry' in guard_frozen_batch_pithtrain(args, 0, data)['failures'][0]
    monkeypatch.setenv('TIRX_ALIGNMENT_POLICY', 'alignment-batch-gate-v2')
    assert guard_frozen_batch_pithtrain(args, 0, fresh()) is None


def test_the_report_gives_k3_kl_by_weight_age(trainer):
    data = batch(shift={e: .02 for e in range(10)})
    data['weight_versions'] = [['3']] * 10 + [['4']] * 10
    assert guard_frozen_batch_pithtrain(arguments(trained_weight_version=4), 0, data) is None
    by_age = replay(trainer)['policy_versions']['k3_kl_by_age']
    assert by_age['1'] == pytest.approx(math.exp(.02) - 1.02, rel=1e-3) and by_age['0'] == pytest.approx(0, abs=1e-9)
    assert alignment_batch.metrics(replay(trainer))['rollout/alignment/k3_kl_by_age/1'] == by_age['1']


def test_a_version_failure_is_not_within_budget(trainer):
    data = batch()
    data['weight_versions'][2] = ['1']
    assert guard_frozen_batch_pithtrain(arguments(trained_weight_version=4), 0, data)['held']
    assert replay(trainer)['batch_alignment']['status'] == 'outside_budget'


@pytest.mark.parametrize('key', ['log_probs', 'rollout_log_probs'])
@pytest.mark.parametrize('position', [5, TOKENS])  # an action, the observation
@pytest.mark.parametrize('value', [math.nan, -math.inf])
def test_a_log_prob_that_is_not_finite_holds_the_batch(trainer, key, position, value):
    data = batch()
    data[key][3][position] = value
    held = guard_frozen_batch_pithtrain(arguments(), 0, data)
    assert held['failures'][0] == 'log-probs that are not finite, by episode: {3: 1}'
    assert replay(trainer)['dropped_episodes'] == []
    # No limits accept it.
    loose = {'group_k3_kl_max': 1e9, 'group_extreme_fraction_max': 1., 'episode_k3_kl_max': None}
    accept = {'action': 'accept', 'check': 1, 'limits': loose}
    assert guard_frozen_batch_pithtrain(arguments(), 0, data, decision=accept)['held']


@pytest.mark.parametrize('decision', [{'action': 'drop', 'episodes': [3]}, {'action': 'skip'}])
def test_what_is_not_finite_reaches_neither_the_loss_nor_the_gradient(trainer, decision):
    data = batch()
    data['tokens'][3][7] = 9
    weights = torch.zeros(10, requires_grad=True)
    with torch.no_grad():
        weights[9] = math.nan  # a token that the model turns into NaN, whenever it runs

    def loss():
        total = 0.
        for i in range(20):
            log_probs = weights[data['tokens'][i]][-(TOKENS + 1):] - 1.
            ratio = torch.exp(log_probs - data['log_probs'][i]) * torch.exp(data['log_probs'][i] - data['rollout_log_probs'][i])
            total = total + (ratio * data['advantages'][i] * data['loss_masks'][i]).sum()
        return total
    data['log_probs'][3][2] = math.nan
    data['rollout_log_probs'][3][4] = math.nan
    assert guard_frozen_batch_pithtrain(arguments(), 0, data)['held']
    assert not torch.isfinite(torch.autograd.grad(loss(), weights)[0]).all()
    tokens = data['tokens'][4].clone()
    assert guard_frozen_batch_pithtrain(arguments(), 0, data, decision={**decision, 'check': 1}) is None
    value = loss()
    assert torch.isfinite(value) and torch.isfinite(torch.autograd.grad(value, weights)[0]).all()
    assert not data['tokens'][3].any() and data['tokens'][3].dtype == torch.long and torch.equal(data['tokens'][4], tokens)


def _two_ranks(rank, folder):
    module = ModuleType('pithtrain.contexts')
    module.distributed = SimpleNamespace(pp_size=1, cp_size=2, cp_rank=rank)
    sys.modules.update({'pithtrain': ModuleType('pithtrain'), 'pithtrain.contexts': module})
    os.environ['TIRX_RL_OUTPUT'] = folder
    dist.init_process_group('gloo', init_method=f'file://{folder}/store', rank=rank, world_size=2)
    data, args = batch(shift={e: .3 for e in (3, 4, 5)}), arguments()
    held = guard_frozen_batch_pithtrain(args, 0, data)
    decision = {'action': 'drop', 'episodes': [3, 4, 5], 'check': held['check']}
    result = guard_frozen_batch_pithtrain(args, 0, data, decision=decision)
    Path(folder, f'rank-{rank}.json').write_text(json.dumps(
        {'held': held['held'], 'after': result, 'masks': [int(m.sum()) for m in data['loss_masks']], 'rewards': data['rewards']}))
    dist.destroy_process_group()


def test_every_rank_holds_and_applies_the_same_decision(tmp_path):
    torch.multiprocessing.spawn(_two_ranks, args=(str(tmp_path),), nprocs=2)
    first, second = (json.loads((tmp_path / f'rank-{rank}.json').read_text()) for rank in range(2))
    assert first == second and first['held'] and first['after'] is None
    assert [e for e, actions in enumerate(first['masks']) if not actions] == [3, 4, 5]
    assert len(list(tmp_path.glob('steps/rollout-0/held-batch-rank-*.npz'))) == 1


# The training loop

class Remote:
    """obj.method.remote(...) as a direct call."""
    def __init__(self, target):
        self._target = target

    def __getattr__(self, name):
        return SimpleNamespace(remote=getattr(self._target, name))


class Manager:
    def __init__(self, args):
        self.args, self.saves, self.version = args, [], 0

    def save(self, rollout_id, batch_untrained=False):
        self.saves.append((rollout_id, batch_untrained))
        path = Path(self.args.save, 'rollout', f'global_dataset_state_dict_{rollout_id}.pt')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'state')

    def generate(self, rollout_id):
        return rollout_id

    def get_weight_version(self):
        return str(self.version)

    def pause_rollout_admission(self):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


class Trainers:
    """The training ranks: the real guards around a counter for the weights."""
    def __init__(self, args, manager, batches):
        self.args, self.manager, self.batches = args, manager, batches
        self.updates, self.trained = 0, []
        self.optimizer = SimpleNamespace(step=self.step)

    def step(self):
        self.updates += 1

    def async_train(self, rollout_id, reference):
        self.data = self.batches[rollout_id]
        self.args.trained_weight_version = self.manager.version  # as the actor sets it
        self.data['weight_versions'] = [[str(max(self.manager.version - 1, 1))] for _ in self.data['rollout_ids']]
        return self.run(rollout_id)

    def async_train_held(self, rollout_id, decision):
        return self.run(rollout_id, decision=decision)

    def run(self, rollout_id, **decision):
        held = guard_frozen_batch_pithtrain(self.args, rollout_id, self.data, **decision)
        if held is None:
            guard_optimizer_step_pithtrain(self.args, rollout_id, 0, torch.tensor(1.), (self.optimizer,))
            self.optimizer.step()
            self.trained.append((rollout_id, sum(bool(mask.any()) for mask in self.data['loss_masks'])))
        return [held]

    def save_model(self, rollout_id, force_sync=False):
        path = Path(self.args.save, 'torch-dcp', f'{rollout_id + 1:08d}')
        path.mkdir(parents=True)
        (path / '.metadata').write_text(json.dumps({'updates': self.updates}))

    def update_weights(self):
        self.manager.version += 1

    def clear_memory(self):
        pass


@pytest.fixture
def loop(trainer, monkeypatch):
    """run(batches, decisions): train.train on them, a thread answering each new alert with the next decision."""
    train = pytest.importorskip('train')
    monkeypatch.setattr(train.ray, 'get', lambda value, **_: value)

    def run(batches, decisions=(), **fields):
        args = arguments(**{'save': str(trainer.output / 'checkpoint'), 'num_rollout': len(batches), 'save_interval': len(batches),
                            'eval_interval': None, 'release_train': False, 'offload_rollout': False, 'offload_train': False,
                            'use_critic': False, 'check_weight_update_equal': False, 'num_critic_only_steps': 0,
                            'rollout_data_transport': 'object-store', 'debug_train_only': False, 'debug_rollout_only': False,
                            'train_backend': 'pithtrain', **fields})
        manager = Manager(args)
        trainers = Trainers(args, manager, batches)
        monkeypatch.setattr(train, 'create_training_models', lambda *_: (trainers, None))
        done, alerts = threading.Event(), []

        def answer():
            waiting = list(decisions)
            while waiting and not done.is_set():
                for path in trainer.shared.glob('rollout-*/alert.json'):
                    alert = json.loads(path.read_text())
                    if alert['state'] == 'waiting' and alert['id'] not in [a['id'] for a in alerts]:
                        alerts.append(alert)
                        alignment_hold.write(path.with_name('decision.json'), {'id': alert['id'], 'by': 'test', **waiting.pop(0)})
                time.sleep(.005)
        thread = threading.Thread(target=answer)
        thread.start()
        try:
            train.train(args, None, Remote(manager), None, None)
        finally:
            done.set()
            thread.join()
        return SimpleNamespace(trainers=trainers, manager=manager, alerts=alerts, args=args, decisions=decisions)
    return run


def alert_of(trainer, rollout_id):
    return json.loads((trainer.shared / f'rollout-{rollout_id}/alert.json').read_text())


def everywhere(first=0):
    return batch(shift={e: BAD for e in range(first, first + 20)}, first=first)


def test_a_healthy_run_is_not_touched(loop, trainer):
    run = loop([batch(), batch(first=20)])
    assert run.trainers.trained == [(0, 20), (1, 20)] and not trainer.shared.exists()
    assert alignment_hold.stopped_result(trainer.output, 0, 2) is None
    assert run.manager.saves == [(1, False)] and not (trainer.output / alignment_hold.KEEP).exists()


def test_accept_under_given_limits_is_for_this_batch(loop, trainer):
    run = loop([batch(), everywhere(20), everywhere(40)],
               [{'action': 'accept', 'limits': {'group_k3_kl_max': .004}}, {'action': 'accept', 'limits': {'group_k3_kl_max': .005}}])
    assert run.trainers.trained == [(0, 20), (1, 20), (2, 20)] and len(run.alerts) == 2  # held again at the next batch
    report = replay(trainer, 1)
    assert report['decision']['by'] == 'test' and report['batch_alignment']['policy']['group_k3_kl_max'] == .004
    assert report['batch_alignment']['policy']['changed'] == ['group_k3_kl_max']
    first = json.loads((trainer.output / 'steps/rollout-1/alignment-check-1.json').read_text())
    assert first['status'] == 'held' and first['batch_alignment']['policy']['group_k3_kl_max'] == .003
    # The weights of rollout 0 were saved while it waited, with the held batch untrained.
    assert run.alerts[0]['weights']['step'] == 1 and run.manager.saves[0] == (0, True)
    assert alert_of(trainer, 1)['state'] == 'continued' and not (trainer.output / alignment_hold.KEEP).exists()
    assert [p.name for p in (trainer.output / 'checkpoint/torch-dcp').iterdir()] == ['00000003']


def test_accept_for_the_run_keeps_the_limits(loop, trainer):
    run = loop([everywhere(), everywhere(20)], [{'action': 'accept', 'scope': 'run', 'limits': {'group_k3_kl_max': .004}}])
    assert run.trainers.updates == 2 and len(run.alerts) == 1
    assert replay(trainer, 1)['batch_alignment']['policy']['changed'] == ['group_k3_kl_max']


def test_accept_under_limits_it_fails_waits_again(loop, trainer):
    run = loop([everywhere(), batch(first=20)],
               [{'action': 'accept', 'limits': {'group_k3_kl_max': .0031}}, {'action': 'skip'}])
    assert [a['id'].split('-check-')[1] for a in run.alerts] == ['1', '2']
    assert run.trainers.updates == 1 and replay(trainer)['decision']['action'] == 'skip'


def test_drop_named_episodes(loop, trainer):
    run = loop([batch(shift={3: .3, 4: .3, 5: .3}), batch(first=20)], [{'action': 'drop', 'episodes': [3, 4, 5]}])
    assert run.trainers.trained == [(0, 17), (1, 20)]
    assert replay(trainer)['dropped_episodes'] == [3, 4, 5] and replay(trainer)['batch_alignment']['actions'] == 17 * TOKENS


def test_decisions_on_one_batch_add_up(loop, trainer):
    data = batch(shift={**{e: .3 for e in (3, 4, 5)}, **{e: .083 for e in range(6, 20)}})
    run = loop([data, everywhere(20)], [{'action': 'drop', 'episodes': [0]}, {'action': 'accept', 'limits': {'group_k3_kl_max': .004}},
                                        {'action': 'drop', 'episodes': [3, 4, 5]}, {'action': 'skip'}])
    report = replay(trainer)
    assert report['dropped_episodes'] == [0, 3, 4, 5] and report['batch_alignment']['policy']['group_k3_kl_max'] == .004
    assert run.trainers.trained == [(0, 16), (1, 0)]  # the accepted limit was the first batch's: the second is held
    assert run.alerts[2]['standing'] == {'episodes': [0], 'limits': {'group_k3_kl_max': .004}, 'run_limits': {}}


@pytest.mark.parametrize('end', [{'action': 'accept', 'limits': {'episode_k3_kl_max': .1, 'group_k3_kl_max': .02}},
                                 {'action': 'drop', 'episodes': [3, 4, 5]}, {'action': 'skip'}])
def test_limits_for_the_run_come_into_force_only_when_a_batch_is_accepted(loop, trainer, end):
    data = batch(shift={**{e: .3 for e in (3, 4, 5)}, **{e: .083 for e in range(6, 20)}})
    run = loop([data, everywhere(20)], [{'action': 'accept', 'scope': 'run', 'limits': {'group_k3_kl_max': .004}}, end,
                                        {'action': 'skip'}])
    assert run.alerts[1]['pending_run_limits'] == {'group_k3_kl_max': .004}
    policy = replay(trainer, 1)['batch_alignment']['policy']
    if end['action'] == 'accept':  # its own limits were the first batch's
        assert len(run.alerts) == 2 and policy['changed'] == ['group_k3_kl_max'] and policy['group_k3_kl_max'] == .004
    else:  # the second batch is held under the run's own limits
        assert len(run.alerts) == 3 and policy['changed'] == []


def test_dropping_an_unknown_episode_changes_nothing(loop, trainer):
    run = loop([everywhere()], [{'action': 'drop', 'episodes': [77]}, {'action': 'stop'}])
    assert '[77] have no actions' in run.alerts[1]['refused'] and run.trainers.updates == 0


def test_skip_makes_no_update_and_the_run_goes_on(loop, trainer):
    run = loop([batch(), everywhere(20), batch(first=40)], [{'action': 'skip'}])
    assert run.trainers.updates == 2 and run.trainers.trained == [(0, 20), (1, 0), (2, 20)]
    completed = json.loads((trainer.output / 'steps/rollout-1/optimizer-completed-rank-0.json').read_text())
    assert (completed['status'], completed['reason']) == ('skipped', 'the batch was skipped')
    assert run.manager.version == 4


def test_stop_leaves_a_checkpoint_that_a_resume_accepts(loop, trainer):
    from slime.data.checkpoint import read_latest_commit
    run = loop([batch(), everywhere(20), batch(first=40)], [{'action': 'stop'}])
    assert run.trainers.trained == [(0, 20)]
    commit = read_latest_commit(run.args.save)
    assert (commit['step'], commit['weight_version'], commit['num_rollout']) == (1, '2', 3)
    stopped = json.loads((trainer.output / alignment_hold.STOPPED).read_text())
    assert stopped['state'] == 'stopped' and stopped['weights']['step'] == 1 and stopped['decision']['action'] == 'stop'
    assert (trainer.output / alignment_hold.KEEP).exists() and (trainer.shared / 'rollout-1/held-batch.npz').exists()
    result = alignment_hold.stopped_result(trainer.output, 0, 3)
    assert (result['status'], result['checkpoint_step'], result['rollout_id']) == ('stopped', 1, 1)
    assert (result['optimizer_updates_completed'], result['optimizer_updates_requested']) == (1, 3)
    # What the monitor prints and how the trial's checkpoint check finds the step.
    sys.path.insert(0, str(ROOT / 'setup/tirx-b200/rl'))
    import watch_trial
    (trainer.output / 'driver-result.json').write_text(json.dumps(result))
    (trainer.output / 'exit-node0').write_text('0')
    passed, text = watch_trial.ending(trainer.output)
    assert not passed and 'stopped at rollout 1, a batch failed the alignment check' in text


def test_no_answer_saves_and_stops_by_default(loop, trainer, monkeypatch):
    monkeypatch.setenv('TIRX_ALIGNMENT_WAIT_MINUTES', '.002')
    run = loop([batch(), everywhere(20), batch(first=40)])
    assert run.trainers.updates == 1 and alert_of(trainer, 1)['state'] == 'stopped'
    assert alert_of(trainer, 1)['decision']['by'].startswith('no answer within')


def test_no_answer_can_skip_but_never_twice_in_a_row(loop, trainer, monkeypatch):
    monkeypatch.setenv('TIRX_ALIGNMENT_WAIT_MINUTES', '.002')
    monkeypatch.setenv('TIRX_ALIGNMENT_NO_ANSWER', 'skip')
    run = loop([everywhere(), batch(first=20), everywhere(40), everywhere(60), batch(first=80)])
    assert run.trainers.trained == [(0, 0), (1, 20), (2, 0)]
    assert [alert_of(trainer, r)['state'] for r in (0, 2, 3)] == ['continued', 'continued', 'stopped']


def test_a_batch_that_cannot_be_skipped_stops_the_run(loop, trainer, monkeypatch):
    monkeypatch.setenv('TIRX_ALIGNMENT_WAIT_MINUTES', '.002')
    monkeypatch.setenv('TIRX_ALIGNMENT_NO_ANSWER', 'skip')
    data = batch()
    data['rollout_ids'][-1] = 0
    run = loop([data, batch(first=20)])
    assert run.trainers.trained == [] and alert_of(trainer, 0)['state'] == 'stopped'
    assert alert_of(trainer, 0)['weights']['step'] is None and not (trainer.output / alignment_hold.KEEP).exists()


def test_durable_root_already_holds_the_weights(loop, trainer):
    from slime.data.checkpoint import read_latest_commit
    run = loop([batch(), everywhere(20), batch(first=40)], [{'action': 'stop'}], save_interval=1, commit_checkpoints=True)
    assert run.manager.saves == [(0, False)] and read_latest_commit(run.args.save)['step'] == 1


def test_weights_that_could_not_be_saved_are_tried_again_at_the_stop(loop, trainer, monkeypatch):
    real, calls = Trainers.save_model, []

    def save_model(self, rollout_id, force_sync=False):
        calls.append(rollout_id)
        if len(calls) == 1:
            raise OSError('No space left on device')
        real(self, rollout_id, force_sync)
    monkeypatch.setattr(Trainers, 'save_model', save_model)
    run = loop([batch(), everywhere(20), batch(first=40)], [{'action': 'stop'}])
    assert calls == [0, 0] and 'No space' in run.alerts[0]['weights']['error'] and alert_of(trainer, 1)['weights']['step'] == 1


def test_saved_weights_outlive_a_failure_later_in_the_save(loop, trainer, monkeypatch):
    saves = []
    real = Trainers.save_model
    monkeypatch.setattr(Trainers, 'save_model', lambda self, *a, **k: (saves.append(a), real(self, *a, **k)))

    def broken(self, *args, **kwargs):
        raise RuntimeError('rollout worker died')
    monkeypatch.setattr(Manager, 'save', broken)
    with pytest.raises(RuntimeError, match='worker died'):
        loop([batch(), everywhere(20), batch(first=40)], [{'action': 'stop'}])
    keep = json.loads((trainer.output / alignment_hold.KEEP).read_text())
    assert keep['step'] == 1 and 'no rollout state' in keep['incomplete'] and len(saves) == 1  # not written twice
    assert (trainer.output / 'checkpoint/torch-dcp/00000001/.metadata').exists()
    assert alert_of(trainer, 1)['state'] == 'interrupted' and alert_of(trainer, 1)['weights']['step'] == 1


def test_a_retry_completes_the_save_or_accepts_its_commit(loop, trainer, monkeypatch):
    import slime.data.checkpoint as checkpoint
    real, calls = checkpoint.commit_latest_checkpoint, []

    def commit(*args, **kwargs):
        calls.append(args)
        real(*args, **kwargs)
        raise OSError('rmtree failed')
    monkeypatch.setattr(checkpoint, 'commit_latest_checkpoint', commit)
    run = loop([batch(), everywhere(20), batch(first=40)], [{'action': 'stop'}])
    assert len(calls) == 1 and 'rmtree' in run.alerts[0]['weights']['error']
    assert checkpoint.read_latest_commit(run.args.save)['step'] == 1 and alert_of(trainer, 1)['state'] == 'stopped'
    keep = json.loads((trainer.output / alignment_hold.KEEP).read_text())
    assert keep['complete'] and 'incomplete' not in keep


# The decision file

def test_bad_decision_files_are_refused_and_the_wait_goes_on(trainer):
    hold = alignment_hold.Hold(trainer.output, 0)
    hold.alert.update(id='run-check-2', failures=['x'], policy=alignment_policy.run_policy(), values=None)
    hold.shared.mkdir(parents=True)
    good = {'id': 'run-check-2', 'action': 'drop', 'episodes': [1]}
    texts = ['{"id": "run-che', b'{"by": "\xff', '[]', json.dumps({**good, 'id': 'run-check-1'}), json.dumps({**good, 'episodes': ['1']}),
             json.dumps({'id': 'run-check-2', 'action': 'accept'}), json.dumps({**good, 'scope': 'run'}),
             json.dumps({'id': 'run-check-2', 'action': 'accept', 'limits': {'nonsense': 1}}), json.dumps(good)]
    seen = []

    def sleep(_):
        seen.append(hold.alert.get('refused'))
        text = texts[len(seen) - 1]
        (hold.shared / 'decision.json').write_bytes(text if isinstance(text, bytes) else text.encode())
    assert hold.wait(60, sleep) == good
    assert len(seen) == len(texts) and all(seen[1:]) and "not for 'run-check-2'" in seen[4]


def test_an_unwritable_shared_folder_does_not_end_the_wait(trainer, monkeypatch):
    trainer.shared.write_text('a file where the folder should be')
    hold = alignment_hold.Hold(trainer.output, 0)
    hold.alert.update(id='a', failures=['x'], policy=alignment_policy.run_policy(), values=None)
    assert hold.wait(.05, time.sleep) is None
    assert json.loads((trainer.output / 'steps/rollout-0/alignment-alert.json').read_text())['state'] == 'waiting'


def test_the_decision_tool(trainer):
    results = trainer.output.parent / 'results'
    hold = alignment_hold.Hold(trainer.output, 1)
    hold.shared = results / 'alignment/rollout-1'
    hold.alert.update(id='run-check-1', policy=alignment_policy.run_policy(), failures=['x'], values=None,
                      episodes=[{'episode': e, 'k3_kl': e / 1000} for e in range(20)])
    hold.update(state='waiting')

    def tool(*words):
        return subprocess.run([sys.executable, str(ROOT / 'setup/tirx-b200/rl/decide_alignment.py'), str(results), '--by', 'me', *words],
                              capture_output=True, text=True)
    assert json.loads(tool('show').stdout)['worst_episodes'][0]['episode'] == 19 and hold.read() is None
    assert tool('accept', '--limits', '{"nonsense": 1}').returncode and hold.read() is None
    assert tool('accept', '--limits', '{"group_k3_kl_max": 0.004}', '--run').returncode == 0
    decision = hold.read()
    assert (decision['limits'], decision['scope']) == ({'group_k3_kl_max': .004}, 'run') and hold.read() is None  # once
    # An answer that the run has not taken or refused is never replaced, readable or not.
    hold.update(id='run-check-2')
    path = hold.shared / 'decision.json'
    assert tool('drop', '3', '7').returncode == 0
    assert 'pending' in tool('skip').stderr and json.loads(path.read_text())['episodes'] == [3, 7]
    path.write_bytes(b'\xff')
    assert 'pending' in tool('skip').stderr and hold.read() is None
    assert tool('skip').returncode == 0 and hold.read()['action'] == 'skip'
    # Limits for the run that wait for an accept are shown.
    hold.update(id='run-check-2b', pending_run_limits={'group_k3_kl_max': .004})
    assert json.loads(tool('show').stdout)['pending_run_limits'] == {'group_k3_kl_max': .004}
    assert 'not in force yet: {"group_k3_kl_max": 0.004} - this answer gives them up' in tool('skip').stdout
    # A run that no longer beats is not answered.
    hold.update(id='run-check-3')
    hold.now = lambda: time.time() - 400
    hold.update()
    assert 'no longer waits' in tool('skip').stderr and json.loads(path.read_text())['id'] == 'run-check-2b'
    hold.now = time.time
    hold.update(state='continued')
    assert '0 batches wait' in tool('skip').stderr


# A crash while it waits

WAITING = '''
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
from examples.tirx_agent import alignment_hold, alignment_policy
alignment_hold.POLL_SECONDS = .05
output = Path(os.environ['TIRX_RL_OUTPUT'])
values = output / 'values.npz'; values.write_bytes(b'values')
args = SimpleNamespace(save=str(output / 'checkpoint'), num_rollout=3, save_interval=3, load=None)
def save(model_saved, on_model_saved):
    (output / 'checkpoint').mkdir(); (output / 'checkpoint/weights').write_text('1'); return 1
def applied(decision):
    raise RuntimeError('a training rank died')
held = {'held': True, 'check': 1, 'failures': ['x'], 'measured': {}, 'policy': alignment_policy.run_policy(),
        'episodes': [], 'report': 'r', 'values': str(values)}
alignment_hold.settle(args, 1, [held], train_held=applied, save_weights=save)
'''


@pytest.mark.parametrize('how', ['actor_watch', 'killed', 'rank_dies'])
def test_a_crash_while_waiting_leaves_the_weights_and_the_evidence(trainer, how):
    process = subprocess.Popen([sys.executable, '-c', WAITING], cwd=ROOT, env={**os.environ, 'PYTHONPATH': os.pathsep.join(
        [str(ROOT), os.environ.get('PYTHONPATH', '')])}, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    path = trainer.shared / 'rollout-1/alert.json'
    try:
        deadline = time.monotonic() + 60
        while not (path.exists() and json.loads(path.read_text())['state'] == 'waiting'):
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(.02)
        if how == 'rank_dies':
            alignment_hold.write(path.with_name('decision.json'), {'id': json.loads(path.read_text())['id'], 'action': 'skip'})
        else:  # actor_watch.py interrupts the driver
            process.send_signal(signal.SIGINT if how == 'actor_watch' else signal.SIGKILL)
        assert process.wait(30) != 0
    finally:
        if process.poll() is None:
            process.kill()
    alert = json.loads(path.read_text())
    assert alert['state'] == ('waiting' if how == 'killed' else 'interrupted')
    assert alert['weights']['step'] == 1 and (trainer.output / 'checkpoint/weights').exists()
    assert json.loads((trainer.output / alignment_hold.KEEP).read_text())['step'] == 1
    assert (path.parent / 'held-batch.npz').read_bytes() == b'values'
    assert not (trainer.output / alignment_hold.STOPPED).exists()


# The pieces that need the training container or slime's manager

def test_the_actor_keeps_a_held_batch_and_trains_it_after_the_decision():
    pytest.importorskip('pithtrain')
    try:
        from slime.backends.pithtrain_utils.actor import PithTrainRayActor
    except Exception as error:  # some kernels ask for a GPU when they are imported
        pytest.skip(f'the actor does not import here: {error!r}')
    calls, answers = [], iter(['held', 'held again', None])
    actor = object.__new__(getattr(PithTrainRayActor, '__ray_actor_class__', PithTrainRayActor))
    actor.args = SimpleNamespace(held_batch_path='x')
    data = {}

    def hook(args, rollout_id, rollout_data, **decision):
        calls.append(decision)
        assert rollout_data is data
        return next(answers)
    actor.rollout_data_postprocess = hook
    actor._held_batch = data
    actor._train_rollout = lambda rollout_id, rollout_data: calls.append(('trained', rollout_id, rollout_data is data))
    assert [actor.train_held(4, {'n': n}) for n in range(3)] == ['held', 'held again', None]
    assert calls == [{'decision': {'n': 0}}, {'decision': {'n': 1}}, {'decision': {'n': 2}}, ('trained', 4, True)]
    assert actor._held_batch is None


def test_the_manager_marks_the_held_batch_only_while_it_saves():
    rollout = pytest.importorskip('slime.ray.rollout')
    manager_class = getattr(rollout.RolloutManager, '__ray_actor_class__', None) or rollout.RolloutManager
    manager_class = getattr(getattr(manager_class, '__ray_metadata__', None), 'modified_class', manager_class)
    seen = []
    consumer = SimpleNamespace(save_taken=False, pause=lambda: False, resume=lambda: seen.append('resumed'),
                               forget_taken=lambda: seen.append('forgotten'))
    manager = SimpleNamespace(data_source=SimpleNamespace(consumers={'fully_async': consumer}, save=lambda _: seen.append(consumer.save_taken)),
                              batch_builder=SimpleNamespace(save=lambda _: None, training_completed=lambda _: None))
    manager_class.save(manager, 1, batch_untrained=True)
    manager_class.save(manager, 1)
    manager_class.training_completed(manager, 1)
    assert seen == [True, 'resumed', False, 'resumed', 'forgotten'] and consumer.save_taken is False
