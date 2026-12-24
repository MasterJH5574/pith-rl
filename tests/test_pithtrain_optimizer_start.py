"""The optimizer's step count through PithTrain's checkpoint load and save (slime/backends/pithtrain_utils/checkpoint.py):
the first update after a model-only load is Adam's first, and a resumed run continues where the saved one was."""
import json
import logging
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

pytest.importorskip('pithtrain')
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from pithtrain.contexts import logging as pith_logging, training
from pithtrain.modules import checkpoint as pithtrain_checkpoint

from examples.tirx_agent import one_step
from examples.tirx_agent.async_steps import step_output
from slime.backends.pithtrain_utils import checkpoint as ours

NUM_GPUS = 0
LR = 1e-3


def build():
    """A fresh trainer: other weights than the starting checkpoint's, Adam as the run has it, and a scheduler."""
    torch.manual_seed(1)
    training.model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    training.optimizers = (torch.optim.AdamW(training.model.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.),)
    training.schedulers = (torch.optim.lr_scheduler.LambdaLR(training.optimizers[0], lambda step: 1 / (1 + step)),)
    training.offloaded = False


def update(skip=False):
    """What _train_one_step does once the gradients are there. A skipped update still advances the schedule."""
    for index, parameter in enumerate(training.model.parameters()):
        parameter.grad = torch.full_like(parameter, 0.5 + index)
    if not skip:
        training.optimizers[0].step()
    training.optimizers[0].zero_grad(set_to_none=True)
    training.schedulers[0].step()


def steps():
    return {int(state['step']) for state in training.optimizers[0].state.values()}


def weights():
    return [parameter.detach().clone() for parameter in training.model.parameters()]


@pytest.fixture
def start(tmp_path, monkeypatch):
    """The root of a starting checkpoint that holds only the model, as pithtrain_hf2dcp.py writes it."""
    dist.init_process_group('gloo', init_method=f'file://{tmp_path}/store', rank=0, world_size=1)
    tensor = torch.tensor
    monkeypatch.setattr(torch, 'tensor', lambda *a, device=None, **k: tensor(*a, **k))  # its timing uses 'cuda'
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda: torch.zeros(4, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda state: None)
    monkeypatch.setattr(pith_logging, 'stdout', logging.getLogger('test'), raising=False)
    for name in ('model', 'optimizers', 'schedulers', 'offloaded'):
        monkeypatch.setattr(training, name, None, raising=False)
    build()
    with torch.no_grad():
        for parameter in training.model.parameters():
            parameter.mul_(2)
    root = tmp_path / 'start'
    dcp.save({'app': {'model': dict(training.model.state_dict())}}, checkpoint_id=root / 'torch-dcp/00000000')
    yield SimpleNamespace(root=root, saved=tmp_path / 'saved', weights=weights())
    dist.destroy_process_group()


def test_pithtrain_alone_starts_adam_at_step_one(start):
    """The defect. When this fails, PithTrain or torch no longer has it and checkpoint.py can go."""
    build()
    pithtrain_checkpoint.load_checkpoint(start.root, 0)
    assert steps() == {1}
    update()
    assert steps() == {2}
    for before, after in zip(start.weights, weights(), strict=True):
        assert torch.allclose((before - after) / LR, torch.full_like(before, .7406), atol=2e-3)


def test_the_first_update_after_a_model_only_load_is_adams_first(start):
    build()
    ours.load_checkpoint(start.root, 0)
    assert not training.optimizers[0].state and training.optimizers[0].param_groups[0]['lr'] == LR
    assert training.schedulers[0].last_epoch == 0
    for expected, loaded in zip(start.weights, weights(), strict=True):
        assert torch.equal(expected, loaded)
    update()
    assert steps() == {1} and training.schedulers[0].last_epoch == 1
    for before, after in zip(start.weights, weights(), strict=True):
        assert torch.allclose((before - after) / LR, torch.ones_like(before), atol=2e-3)


def test_a_resume_continues_like_the_run_that_saved(start):
    build()
    ours.load_checkpoint(start.root, 0)
    update()
    update()
    ours.save_checkpoint(start.saved, 2)
    assert steps() == {2}  # the save leaves the running optimizer alone
    moments = [state['exp_avg'].clone() for state in training.optimizers[0].state.values()]
    update()
    expected = weights()
    build()
    ours.load_checkpoint(start.saved, 2)
    assert steps() == {2} and training.schedulers[0].last_epoch == 2
    assert all(torch.equal(a, b['exp_avg']) for a, b in zip(moments, training.optimizers[0].state.values(), strict=True))
    update()
    assert steps() == {3} and all(map(torch.equal, expected, weights()))


def test_a_model_only_load_drops_an_earlier_state(start):
    build()
    update()
    ours.load_checkpoint(start.root, 0)
    assert not training.optimizers[0].state


def test_a_save_before_the_first_update_does_not_count_one(start):
    build()
    ours.load_checkpoint(start.root, 0)
    update(skip=True)
    ours.save_checkpoint(start.saved, 1)
    assert not training.optimizers[0].state
    update()
    expected = weights()
    assert steps() == {1} and training.schedulers[0].last_epoch == 2
    build()
    ours.load_checkpoint(start.saved, 1)
    assert steps() == {0} and training.schedulers[0].last_epoch == 1
    update()
    assert steps() == {1} and all(map(torch.equal, expected, weights()))


def test_saves_after_guarded_updates_that_were_skipped_and_made(start, tmp_path, monkeypatch):
    """The run's guard wraps the optimizer's step, which torch calls for an optimizer without state in the save."""
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path / 'out'))
    monkeypatch.setattr(one_step, 'authorize_rollout', lambda *_: None)
    args = SimpleNamespace(num_rollout=2, save=str(start.saved), save_interval=1, commit_checkpoints=True, load=None)
    build()
    ours.load_checkpoint(start.root, 0)
    for rollout_id, made in enumerate([0, 1]):
        output = Path(step_output(str(tmp_path / 'out'), 2, rollout_id))
        output.mkdir(parents=True, exist_ok=True)
        (output / 'fresh-replay-rank-0.json').write_text(json.dumps({'status': 'passed', 'withheld': not made}))
        one_step.guard_optimizer_step_pithtrain(args, rollout_id, 0, torch.tensor(1.), training.optimizers)
        update()
        ours.save_checkpoint(start.saved, rollout_id + 1)
        record = json.loads((output / 'optimizer-completed-rank-0.json').read_text())
        assert record['status'] == ('completed' if made else 'skipped')
        assert steps() == ({1} if made else set())
        with pytest.raises(FileExistsError):  # the save leaves the guard in place: one update a rollout
            training.optimizers[0].step()
    # The schedule was at step 1, half the learning rate, and this was Adam's first update.
    running = weights()
    for before, after in zip(start.weights, running, strict=True):
        assert torch.allclose((before - after) / LR, torch.full_like(before, .5), atol=2e-3)
    for step in (1, 2):
        build()
        ours.load_checkpoint(start.saved, step)
        assert steps() == {step - 1}
    assert all(map(torch.equal, running, weights()))
