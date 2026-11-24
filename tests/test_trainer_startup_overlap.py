"""The trainers start while the rollout engines initialize, when the two share no GPUs.

ServingCluster launches the engines without waiting for them (trainer_startup_overlaps_engines),
train() creates and initializes the training actors, then joins the engines
(RolloutManager.wait_engines_ready) before the first weight sync. Colocated and offload runs keep
waiting for the engines in the constructor, before any trainer exists.
"""

import importlib
import runpy
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from slime.data.checkpoint import RestorePlan
from slime.ray import serving as serving_module
from slime.ray.serving import ServingCluster, trainer_startup_overlaps_engines

NUM_GPUS = 0


def launch_args(**overrides):
    """The flags of setup/tirx-b200/rl/run_async_pithtrain.sh as parse_args leaves them."""
    values = dict(
        colocate=False,
        offload_rollout=False,
        offload_train=False,
        debug_train_only=False,
        debug_rollout_only=False,
        rollout_external=False,
        check_weight_update_equal=False,
        sequential_trainer_startup=False,
        ci_test=False,
    )
    values.update(overrides)
    return Namespace(**values)


def test_only_disjoint_gpus_without_offload_overlap():
    assert trainer_startup_overlaps_engines(launch_args())
    for field in (
        "colocate",
        "offload_rollout",
        "offload_train",
        "debug_train_only",
        "debug_rollout_only",
        "rollout_external",
        "check_weight_update_equal",
        "sequential_trainer_startup",
    ):
        assert not trainer_startup_overlaps_engines(launch_args(**{field: True})), field


@pytest.fixture
def events(monkeypatch):
    """Construct ServingCluster with fake placement, engines and Ray, recording what it waits on."""
    log = []
    handles = ["engine-0-init"]
    monkeypatch.setattr(
        importlib.import_module("slime.ray.placement_group"),
        "create_placement_groups",
        lambda args: {"actor": ("actor-pg", [0], [0]), "rollout": ("rollout-pg", [0], [0])},
    )
    deployment = importlib.import_module("slime.backends.sglang_utils.deployment")
    monkeypatch.setattr(deployment, "start_rollout_servers", lambda args, pg: log.append("launch") or ({}, handles))
    monkeypatch.setattr(serving_module, "retained_rollout_configuration", lambda args: {})
    monkeypatch.setattr(serving_module, "Lock", Mock())

    def get(refs, *args, **kwargs):
        if refs == handles:
            log.append("engines ready")
        return refs

    monkeypatch.setattr(serving_module.ray, "get", get)
    return log


def make_serving(args):
    serving = object.__new__(ServingCluster.__ray_metadata__.modified_class)
    serving.__init__(args, None)
    return serving


def test_constructor_leaves_engines_to_the_join(events):
    serving = make_serving(launch_args())
    assert events == ["launch"]
    serving.wait_engines_ready()
    assert events == ["launch", "engines ready"]
    serving.wait_engines_ready()  # later joins, and a reattached driver's, are no-ops
    assert events == ["launch", "engines ready"]


@pytest.mark.parametrize("field", ["colocate", "offload_rollout", "offload_train", "sequential_trainer_startup"])
def test_colocated_and_offload_constructors_wait(events, field):
    serving = make_serving(launch_args(**{field: True}))
    assert events == ["launch", "engines ready"]
    serving.wait_engines_ready()
    assert events == ["launch", "engines ready"]


def test_failed_engine_fails_the_join_and_the_session(events, monkeypatch):
    serving = make_serving(launch_args())
    monkeypatch.setattr(serving_module.ray, "get", Mock(side_effect=RuntimeError("engine died")))
    serving.dispose = Mock()
    with pytest.raises(RuntimeError, match="engine died"):
        serving.wait_engines_ready()
    serving.dispose.assert_called_once_with()
    with pytest.raises(RuntimeError, match="failed to initialize"):
        serving.validate_attachment(launch_args())


def test_manager_joins_through_its_serving_owner(monkeypatch):
    from slime.ray import rollout

    manager = object.__new__(rollout.RolloutManager.__ray_metadata__.modified_class)
    manager.serving = Mock()
    monkeypatch.setattr(rollout.ray, "get", lambda ref: ref)
    manager.wait_engines_ready()
    manager.serving.wait_engines_ready.remote.assert_called_once_with()
    manager.serving = None  # external or debug serving: nothing to join
    manager.wait_engines_ready()


def test_train_joins_engines_after_trainers_and_before_weight_sync(monkeypatch):
    # Argument parsing is outside this CPU test and imports SGLang server args.
    monkeypatch.setitem(sys.modules, "slime.utils.arguments", SimpleNamespace(parse_args=None))
    train = runpy.run_path(str(Path(__file__).resolve().parents[1] / "train.py"))["train"]
    order = []
    actor = Mock()
    actor.update_weights.side_effect = lambda: order.append("update_weights")
    manager = Mock()
    manager.wait_engines_ready.remote.side_effect = lambda: order.append("join engines")
    manager.training_ready.remote.side_effect = lambda: order.append("training_ready")

    def create_training_models(*args):
        order.append("create and init trainers")
        return actor, None

    monkeypatch.setitem(train.__globals__, "create_training_models", create_training_models)
    monkeypatch.setattr(train.__globals__["ray"], "get", lambda value: value)
    args = SimpleNamespace(
        release_train=False,
        offload_rollout=False,
        check_weight_update_equal=False,
        num_rollout=0,
        start_rollout_id=0,
        eval_interval=None,
    )
    train(args, {}, manager, 1, RestorePlan())
    assert order == ["create and init trainers", "join engines", "update_weights", "training_ready"]
