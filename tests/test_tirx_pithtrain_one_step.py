"""
CPU tests for the PithTrain arm of the TIRx one-step run.

Pinned here:

  1. guard_frozen_batch_pithtrain gathers every data-parallel share, checks all twenty siblings, and
     withholds the update on every rank when one share misaligns.
  2. guard_optimizer_step_pithtrain admits exactly one update with a passed replay and a finite
     gradient norm, records the optimizer's actual completion in the files one_step_driver.py reads,
     and fails closed on a second step.
  3. make_log_prob_objective returns the response log-probs of a micro-batch at the rollout
     temperature and no loss.
  4. The PithTrain argument group accepts --custom-pithtrain-before-optimizer-step-hook-path.

PithTrain is stubbed when it is not installed; the guards only read pp_size and cp_size from it.
"""

import argparse
import json
import socket
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.distributed as dist

NUM_GPUS = 0


def correction_args():
    """The guard requires slime's rollout correction in the loss (run_one_step_pithtrain.sh)."""
    from examples.tirx_agent.one_step import ROLLOUT_CORRECTION_ARGS
    return SimpleNamespace(num_rollout=1, **ROLLOUT_CORRECTION_ARGS)


def run_args(num_rollout=1, **fields):
    """The launch arguments the optimizer guard reads."""
    return SimpleNamespace(**{'num_rollout': num_rollout, 'save': None, 'save_interval': None, 'load': None,
                              **fields})


def _stub(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.fixture
def pithtrain_context(monkeypatch):
    """pithtrain.contexts.distributed at pp1 / cp1, stubbed when PithTrain is absent."""
    try:
        from pithtrain.contexts import distributed
    except ImportError:
        distributed = SimpleNamespace()
        monkeypatch.setitem(sys.modules, "pithtrain", _stub("pithtrain"))
        monkeypatch.setitem(sys.modules, "pithtrain.contexts", _stub("pithtrain.contexts", distributed=distributed))
        monkeypatch.setitem(sys.modules, "pithtrain.pipeline", _stub("pithtrain.pipeline", Microbatch=object))
    for name, value in dict(pp_size=1, cp_size=1, cp_rank=0).items():
        monkeypatch.setattr(distributed, name, value, raising=False)
    return distributed


@pytest.fixture
def world():
    """A one-rank gloo process group, as the guards run collectives on every training rank."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def fresh_group(misaligned=None):
    data = dict(rollout_ids=list(range(20)), num_microbatches=[20], weight_versions=[['1']] * 20,
                log_probs=[torch.tensor([-.2, -100.]) for _ in range(20)],
                rollout_log_probs=[torch.tensor([-.2, 0.]) for _ in range(20)],
                loss_masks=[torch.tensor([1, 0]) for _ in range(20)])
    if misaligned is not None:
        data['log_probs'][misaligned] = torch.tensor([-10., -100.])
    return data


def test_frozen_batch_guard_passes_aligned_group(tmp_path, monkeypatch, pithtrain_context, world):
    from examples.tirx_agent.one_step import guard_frozen_batch_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    guard_frozen_batch_pithtrain(correction_args(), 0, fresh_group())
    report = json.loads((tmp_path / 'fresh-replay-rank-0.json').read_text())
    assert report['status'] == 'passed' and report['outside'] == 0 and len(report['contexts']) == 20


@pytest.mark.parametrize('defect', ['misaligned', 'duplicate', 'missing_replay'])
def test_frozen_batch_guard_withholds_update(tmp_path, monkeypatch, pithtrain_context, world, defect):
    from examples.tirx_agent.one_step import guard_frozen_batch_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    data = fresh_group(misaligned=7 if defect == 'misaligned' else None)
    if defect == 'misaligned':  # three of twenty: too many to leave out
        data['log_probs'][8] = data['log_probs'][9] = data['log_probs'][7]
    if defect == 'duplicate':
        data['rollout_ids'][-1] = 0
    if defect == 'missing_replay':
        data['log_probs'] = data['log_probs'][:-1]
    with pytest.raises((ValueError, KeyError)):
        guard_frozen_batch_pithtrain(correction_args(), 0, data)
    if defect != 'missing_replay':
        assert json.loads((tmp_path / 'fresh-replay-rank-0.json').read_text())['status'] == 'failed'


def test_frozen_batch_guard_refuses_other_layouts(tmp_path, monkeypatch, pithtrain_context, world):
    from examples.tirx_agent.one_step import guard_frozen_batch_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    with pytest.raises(ValueError, match='authorized'):
        guard_frozen_batch_pithtrain(correction_args(), 1, fresh_group())
    monkeypatch.setattr(pithtrain_context, 'pp_size', 2)
    with pytest.raises(ValueError, match='PP=1'):
        guard_frozen_batch_pithtrain(correction_args(), 0, fresh_group())


def test_frozen_batch_guard_admits_lone_extreme_token(tmp_path, monkeypatch, pithtrain_context, world):
    """A lone extreme ratio neither voids the group nor is masked by the guard: slime's rollout
    correction rejects it in the loss. The strict budget records it."""
    from examples.tirx_agent.one_step import guard_frozen_batch_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    data = dict(rollout_ids=list(range(20)), num_microbatches=[20], weight_versions=[['1']] * 20,
                log_probs=[torch.full((2000,), -.2) for _ in range(20)],
                rollout_log_probs=[torch.full((2000,), -.2) for _ in range(20)],
                loss_masks=[torch.ones(2000, dtype=torch.int) for _ in range(20)])
    data['log_probs'][4][9] = -2.  # ratio e^-1.8, about 0.17
    guard_frozen_batch_pithtrain(correction_args(), 0, data)
    report = json.loads((tmp_path / 'fresh-replay-rank-0.json').read_text())
    assert report['status'] == 'passed' and report['strict_budget_failed'] is True
    assert report['batch_alignment']['extreme_tokens'] == 1
    assert all(int(m.sum()) == 2000 for m in data['loss_masks'])


def test_frozen_batch_guard_requires_rollout_correction(tmp_path, monkeypatch, pithtrain_context, world):
    from examples.tirx_agent.one_step import guard_frozen_batch_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    with pytest.raises(ValueError, match='requires slime rollout correction'):
        guard_frozen_batch_pithtrain(SimpleNamespace(num_rollout=1, use_tis=False), 0, fresh_group())


@pytest.mark.parametrize('outcome', ['success', 'exception'])
def test_optimizer_guard_records_completion_and_rejects_second_step(tmp_path, monkeypatch, world, outcome):
    from examples.tirx_agent.one_step import guard_optimizer_step_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    (tmp_path / 'fresh-replay-rank-0.json').write_text(json.dumps({'status': 'passed'}))
    calls = []

    def step():
        calls.append(True)
        if outcome == 'exception':
            raise RuntimeError('interrupted optimizer')

    optimizer = SimpleNamespace(step=step)
    guard_optimizer_step_pithtrain(run_args(), 0, 0, torch.tensor(2.), (optimizer,))
    assert json.loads((tmp_path / 'optimizer-entry-rank-0.json').read_text())['grad_norm'] == 2.
    assert not (tmp_path / 'optimizer-completed-rank-0.json').exists()
    if outcome == 'success':
        optimizer.step()
    else:
        with pytest.raises(RuntimeError):
            optimizer.step()
    record = json.loads((tmp_path / 'optimizer-completed-rank-0.json').read_text())
    assert record['status'] == ('completed' if outcome == 'success' else 'failed')
    with pytest.raises(FileExistsError):
        optimizer.step()
    assert len(calls) == 1
    with pytest.raises(FileExistsError):  # a second admission fails on the entry marker
        guard_optimizer_step_pithtrain(run_args(), 0, 0, torch.tensor(2.), (optimizer,))


@pytest.mark.parametrize('defect', ['second_step', 'replay_failed', 'nonfinite', 'two_optimizers'])
def test_optimizer_guard_fails_closed(tmp_path, monkeypatch, world, defect):
    from examples.tirx_agent.one_step import guard_optimizer_step_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    status = 'failed' if defect == 'replay_failed' else 'passed'
    (tmp_path / 'fresh-replay-rank-0.json').write_text(json.dumps({'status': status}))
    calls = []
    optimizer = SimpleNamespace(step=lambda: calls.append(True))
    step_id = 1 if defect == 'second_step' else 0
    norm = torch.tensor(float('nan') if defect == 'nonfinite' else 1.)
    optimizers = (optimizer, optimizer) if defect == 'two_optimizers' else (optimizer,)
    with pytest.raises(ValueError):
        guard_optimizer_step_pithtrain(run_args(), 0, step_id, norm, optimizers)
    assert not (tmp_path / 'optimizer-completed-rank-0.json').exists() and not calls


def test_async_guards_audit_every_rollout_in_its_own_directory(tmp_path, monkeypatch, pithtrain_context, world):
    """The asynchronous run checks and audits each of its rollouts under steps/rollout-<id>/, wraps
    the optimizer's own step every time (not the previous rollout's wrapper), and refuses a rollout
    beyond the authorized count."""
    from examples.tirx_agent.one_step import guard_frozen_batch_pithtrain, guard_optimizer_step_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    args = SimpleNamespace(**{**vars(correction_args()), **vars(run_args(num_rollout=3))})
    calls = []
    optimizer = SimpleNamespace(step=lambda: calls.append(True))
    for rollout_id in range(3):
        data = fresh_group()
        data['weight_versions'] = [[str(rollout_id + 1)]] * 20  # each group from the trainer's own policy
        guard_frozen_batch_pithtrain(args, rollout_id, data)
        guard_optimizer_step_pithtrain(args, rollout_id, 0, torch.tensor(1.), (optimizer,))
        optimizer.step()
        directory = tmp_path / 'steps' / f'rollout-{rollout_id}'
        assert json.loads((directory / 'fresh-replay-rank-0.json').read_text())['rollout_id'] == rollout_id
        assert json.loads((directory / 'optimizer-completed-rank-0.json').read_text())['status'] == 'completed'
    assert len(calls) == 3 and not (tmp_path / 'fresh-replay-rank-0.json').exists()
    with pytest.raises(ValueError, match='authorized'):
        guard_frozen_batch_pithtrain(args, 3, fresh_group())
    with pytest.raises(ValueError, match='authorized'):
        guard_optimizer_step_pithtrain(args, 3, 0, torch.tensor(1.), (optimizer,))


def two_groups(masked=()):
    """One step's batch with two groups in flight; `masked` episodes have no actions."""
    data = dict(rollout_ids=list(range(40)), num_microbatches=[40], weight_versions=[['1']] * 40,
                log_probs=[torch.tensor([-.2, -100.]) for _ in range(40)],
                rollout_log_probs=[torch.tensor([-.2, 0.]) for _ in range(40)],
                loss_masks=[torch.tensor([1, 0]) for _ in range(40)])
    for e in masked:
        data['loss_masks'][e] = torch.tensor([0, 0])
    return data


def test_withheld_step_skips_its_update_and_the_run_goes_on(tmp_path, monkeypatch, pithtrain_context, world):
    """Two groups in flight. Rollout 0 trains with one excluded episode per group; rollout 1 has
    both groups withheld (every episode masked): its replay passes as withheld, the optimizer's own
    step is not called and the completion says 'skipped'. Rollout 2 trains as usual."""
    from examples.tirx_agent.one_step import guard_frozen_batch_pithtrain, guard_optimizer_step_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    args = SimpleNamespace(**{**vars(correction_args()), **vars(run_args(num_rollout=3)), 'rollout_batch_size': 2})
    calls = []
    optimizer = SimpleNamespace(step=lambda: calls.append(True))
    batches = [two_groups(masked=(4, 33)), two_groups(masked=range(40)), two_groups()]
    for rollout_id, data in enumerate(batches):
        data['weight_versions'] = [[str(rollout_id + 1)]] * 40
        guard_frozen_batch_pithtrain(args, rollout_id, data)
        guard_optimizer_step_pithtrain(args, rollout_id, 0, torch.tensor(0. if rollout_id == 1 else 1.), (optimizer,))
        optimizer.step()
    steps = [tmp_path / 'steps' / f'rollout-{r}' for r in range(3)]
    replays = [json.loads((s / 'fresh-replay-rank-0.json').read_text()) for s in steps]
    assert [r['status'] for r in replays] == ['passed'] * 3
    assert [r['withheld'] for r in replays] == [False, True, False]
    assert replays[0]['excluded_episodes'] == [4, 33] and replays[1]['excluded_episodes'] == list(range(40))
    completions = [json.loads((s / 'optimizer-completed-rank-0.json').read_text()) for s in steps]
    assert [c['status'] for c in completions] == ['completed', 'skipped', 'completed']
    assert len(calls) == 2


@pytest.mark.parametrize('rollout_id,saves', [(1, True), (0, False)])
def test_optimizer_guard_keeps_one_checkpoint_per_node(tmp_path, monkeypatch, world, rollout_id, saves):
    """Before a save (every 2nd update here, and the last), rank 0 deletes the earlier checkpoints
    under --save, never the step-0 checkpoint under --load."""
    from examples.tirx_agent.one_step import guard_optimizer_step_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path / 'out'))
    save, load = tmp_path / 'out' / 'checkpoint', tmp_path / 'step0'
    for root, step in ((save, 0), (load, 0)):
        (root / 'torch-dcp' / f'{step:08d}').mkdir(parents=True)
        (root / 'torch-dcp' / f'{step:08d}' / '.metadata').write_text('')
    args = run_args(num_rollout=4, save=str(save), save_interval=2, load=str(load))
    directory = tmp_path / 'out' / 'steps' / f'rollout-{rollout_id}'
    directory.mkdir(parents=True)
    (directory / 'fresh-replay-rank-0.json').write_text(json.dumps({'status': 'passed'}))
    optimizer = SimpleNamespace(step=lambda: None)
    guard_optimizer_step_pithtrain(args, rollout_id, 0, torch.tensor(1.), (optimizer,))
    optimizer.step()
    record = json.loads((directory / 'optimizer-completed-rank-0.json').read_text())
    assert record['pruned_checkpoints'] == (['00000000'] if saves else [])
    assert (save / 'torch-dcp' / '00000000').exists() != saves
    assert (load / 'torch-dcp' / '00000000' / '.metadata').exists()


def test_durable_checkpoint_root_keeps_its_commit_until_the_next(tmp_path, monkeypatch, world):
    """Under --commit-checkpoints the guard deletes nothing: the previous checkpoint is the only
    committed one until slime commits the next save and deletes it then."""
    from examples.tirx_agent.one_step import guard_optimizer_step_pithtrain
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path / 'out'))
    save = tmp_path / 'durable'
    (save / 'torch-dcp' / '00000001').mkdir(parents=True)
    args = run_args(num_rollout=4, save=str(save), save_interval=1, load=str(save), commit_checkpoints=True)
    directory = tmp_path / 'out' / 'steps' / 'rollout-1'
    directory.mkdir(parents=True)
    (directory / 'fresh-replay-rank-0.json').write_text(json.dumps({'status': 'passed'}))
    optimizer = SimpleNamespace(step=lambda: None)
    guard_optimizer_step_pithtrain(args, 1, 0, torch.tensor(1.), (optimizer,))
    optimizer.step()
    record = json.loads((directory / 'optimizer-completed-rank-0.json').read_text())
    assert record['pruned_checkpoints'] == [] and (save / 'torch-dcp' / '00000001').is_dir()


def test_log_prob_objective_scores_responses_without_loss(pithtrain_context, world):
    from slime.backends.pithtrain_utils.data import ObjectiveInputs
    from slime.backends.pithtrain_utils.loss import make_log_prob_objective
    torch.manual_seed(0)
    logits = torch.randn(1, 7, 11)
    targets = torch.randint(0, 11, (7,))
    spans = [(1, 2), (4, 3)]
    inputs = ObjectiveInputs(targets=targets, response_spans=spans, loss_masks=[torch.ones(2), torch.ones(3)],
                             sample_denominators=None,
                             advantages=None, rollout_log_probs=None)
    group = dist.new_group(ranks=[0])
    for temperature in (1.0, 0.5):
        args = SimpleNamespace(rollout_temperature=temperature, log_probs_chunk_size=-1)
        loss, values = make_log_prob_objective(args, group)((logits,), inputs)
        expected = (logits[0] / temperature).log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)
        expected = torch.cat([expected[1:3], expected[4:7]])
        assert loss is None and not values.requires_grad
        torch.testing.assert_close(values, expected, rtol=1e-5, atol=1e-5)


def test_pithtrain_arguments_accept_optimizer_hook():
    from slime.backends.pithtrain_utils.arguments import _add_pithtrain_arguments
    parser = _add_pithtrain_arguments(argparse.ArgumentParser())
    args = parser.parse_args(['--pithtrain-config', 'x.cfg', '--custom-pithtrain-before-optimizer-step-hook-path',
                              'examples.tirx_agent.one_step.guard_optimizer_step_pithtrain'])
    assert args.custom_pithtrain_before_optimizer_step_hook_path.endswith('guard_optimizer_step_pithtrain')
