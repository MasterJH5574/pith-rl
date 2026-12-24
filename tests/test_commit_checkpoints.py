"""CPU tests of --commit-checkpoints (slime/data/checkpoint.py): one committed checkpoint under
--save, published only after the model and rollout saves return, the previous one deleted only
after that, and a resume that loads exactly the committed step."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import ray

from slime.data import checkpoint
from slime.data.checkpoint import (
    LATEST_COMMIT,
    commit_latest_checkpoint,
    committed_resume,
    prepare_latest_save,
    read_latest_commit,
    save_checkpoint,
)

NUM_GPUS = 0


def make_args(root, load=None, **overrides):
    values = dict(
        save=str(root), load=str(load) if load else None, commit_checkpoints=True, num_rollout=30,
        hf_checkpoint="/models/qwen", prompt_data="gemm.jsonl", n_samples_per_prompt=20,
        rollout_function_path="slime.rollout.fully_async_rollout.generate_rollout_fully_async",
        rollout_data_transport="object-store", debug_train_only=False, debug_rollout_only=False,
        release_train=False, use_critic=False, train_backend="pithtrain", save_debug_rollout_data=None,
        rollout_batch_size=1, global_batch_size=20, save_interval=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def write_model(root, rollout_id, ranks=2, complete=True):
    """What PithTrainRayActor.save_model leaves: torch-dcp/<rollout_id + 1> with DCP shards, RNG
    files and, once every rank has written, .metadata."""
    step = Path(root) / "torch-dcp" / f"{rollout_id + 1:08d}"
    step.mkdir(parents=True, exist_ok=True)
    for rank in range(ranks):
        (step / f"__{rank}_0.distcp").write_bytes(b"w" * (100 + rollout_id))
        (step / f"rng-rank-{rank:05d}.pt").write_bytes(b"r")
    if complete:
        (step / ".metadata").write_bytes(f"meta {rollout_id}".encode())
    return step


def write_rollout_state(root, rollout_id):
    path = Path(root) / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"cursor {rollout_id}".encode())
    return path


def save(root, rollout_id, args, weight_version=None):
    prepare_latest_save(args, rollout_id)
    write_model(root, rollout_id)
    write_rollout_state(root, rollout_id)
    commit_latest_checkpoint(args, rollout_id, weight_version=weight_version)


def test_commit_names_the_save_and_only_then_deletes_the_previous(tmp_path):
    step0 = tmp_path / "step0"
    write_model(step0, -1)  # the imported step-0 root, a separate --load
    root = tmp_path / "durable"
    args = make_args(root, load=step0)
    save(root, 0, args, weight_version=1)
    commit = read_latest_commit(root)
    assert (commit["rollout_id"], commit["step"], commit["weight_version"]) == (0, 1, 1)
    assert "torch-dcp/00000001/.metadata" in commit["files"]
    assert commit["files"]["rollout/global_dataset_state_dict_0.pt"]["sha256"]

    save(root, 1, args, weight_version=2)
    assert [p.name for p in (root / "torch-dcp").iterdir()] == ["00000002"]
    assert [p.name for p in (root / "rollout").iterdir()] == ["global_dataset_state_dict_1.pt"]
    assert read_latest_commit(root)["step"] == 2
    assert (step0 / "torch-dcp" / "00000000" / ".metadata").exists()  # never the --load root


def test_a_crash_before_the_commit_keeps_the_previous_checkpoint(tmp_path):
    root = tmp_path / "durable"
    args = make_args(root)
    save(root, 0, args, weight_version=1)
    # Rollout 1's model save finished, then the job died before the rollout state was written.
    prepare_latest_save(args, 1)
    write_model(root, 1)
    with pytest.raises(ValueError, match="rollout state"):
        commit_latest_checkpoint(args, 1)
    assert read_latest_commit(root)["step"] == 1
    assert sorted(p.name for p in (root / "torch-dcp").iterdir()) == ["00000001", "00000002"]
    # An interrupted model save (no .metadata) is refused the same way.
    write_rollout_state(root, 1)
    (root / "torch-dcp" / "00000002" / ".metadata").unlink()
    with pytest.raises(ValueError, match="Incomplete model"):
        commit_latest_checkpoint(args, 1)
    assert read_latest_commit(root)["step"] == 1


def test_resume_loads_the_commit_not_a_newer_partial_save(tmp_path):
    root = tmp_path / "durable"
    args = make_args(root, load=tmp_path / "step0")
    save(root, 2, args, weight_version=3)
    write_model(root, 3)  # complete on disk, but never committed
    resumed = make_args(root, load=root)
    assert committed_resume(resumed)["step"] == 3
    # The next attempt's save of rollout 3 replaces that leftover rather than writing into it.
    leftover = root / "torch-dcp" / "00000004" / "stale-shard"
    leftover.write_bytes(b"x")
    prepare_latest_save(resumed, 3)
    assert not (root / "torch-dcp" / "00000004").exists()
    with pytest.raises(FileExistsError, match="committed checkpoint"):
        prepare_latest_save(resumed, 2)


def test_resume_refusals(tmp_path):
    root = tmp_path / "durable"
    with pytest.raises(FileNotFoundError, match=LATEST_COMMIT):
        committed_resume(make_args(root, load=root))
    assert committed_resume(make_args(root, load=tmp_path / "step0")) is None  # a new run
    assert committed_resume(make_args(root, load=root, commit_checkpoints=False)) is None
    save(root, 0, make_args(root), weight_version=1)
    with pytest.raises(FileExistsError, match="resume with --load"):
        committed_resume(make_args(root, load=tmp_path / "step0"))
    with pytest.raises(ValueError, match="another model or input"):
        committed_resume(make_args(root, load=root, prompt_data="tasks.jsonl"))
    # Another batch shape, e.g. a relaunch with two groups in flight, would starve a bounded source.
    for change in (dict(rollout_batch_size=2, global_batch_size=40), dict(save_interval=3)):
        with pytest.raises(ValueError, match="batch shape"):
            committed_resume(make_args(root, load=root, **change))
    # A changed or missing component invalidates the commit.
    state = root / "rollout" / "global_dataset_state_dict_0.pt"
    state.write_bytes(b"cursor 9")
    with pytest.raises(ValueError, match="changed"):
        committed_resume(make_args(root, load=root))
    state.unlink()
    with pytest.raises(FileNotFoundError):
        committed_resume(make_args(root, load=root))


def test_save_checkpoint_commits_after_model_and_rollout_saves(tmp_path, monkeypatch):
    root = tmp_path / "durable"
    args = make_args(root)
    calls = []
    monkeypatch.setattr(ray, "get", lambda value: value)

    class Actor:
        args = SimpleNamespace(save=str(root))

        def save_model(self, rollout_id, force_sync=False):
            calls.append("model")
            write_model(root, rollout_id)

    def rollout_save(rollout_id):
        calls.append("rollout")
        assert not (root / LATEST_COMMIT).exists() or read_latest_commit(root)["rollout_id"] < rollout_id
        write_rollout_state(root, rollout_id)

    manager = SimpleNamespace(
        save=SimpleNamespace(remote=rollout_save),
        get_weight_version=SimpleNamespace(remote=lambda: 5),
        checkpoint_committed=SimpleNamespace(remote=lambda rollout_id: calls.append("recovery")),
    )
    save_checkpoint(args, 4, Actor(), None, manager, actor_trains=True)
    assert calls == ["model", "rollout"]
    commit = read_latest_commit(root)
    assert (commit["step"], commit["weight_version"]) == (5, 5)

    # A failed rollout save leaves the previous commit and its files in place.
    def failing(rollout_id):
        raise OSError("quota")

    manager.save = SimpleNamespace(remote=failing)
    with pytest.raises(OSError):
        save_checkpoint(args, 5, Actor(), None, manager, actor_trains=True)
    assert read_latest_commit(root)["step"] == 5 and (root / "torch-dcp" / "00000005").is_dir()

    # Without the flag nothing is committed or deleted, as before.
    plain = tmp_path / "plain"
    manager.save = SimpleNamespace(remote=lambda rollout_id: write_rollout_state(plain, rollout_id))
    Actor.save_model = lambda self, rollout_id, force_sync=False: write_model(plain, rollout_id)
    for rollout_id in (0, 1):
        save_checkpoint(make_args(plain, commit_checkpoints=False), rollout_id, Actor(), None, manager,
                        actor_trains=True)
    assert not (plain / LATEST_COMMIT).exists()
    assert sorted(p.name for p in (plain / "torch-dcp").iterdir()) == ["00000001", "00000002"]


def test_one_attempt_per_root(tmp_path, monkeypatch):
    """A second attempt cannot take a live attempt's root; a dead attempt's lease goes stale; and an
    attempt that lost its lease deletes and commits nothing."""
    root = tmp_path / "durable"
    first = checkpoint.RootLease.acquire(root, owner="job.1")
    try:
        with pytest.raises(RuntimeError, match="held by job.1"):
            checkpoint.RootLease.acquire(root, owner="job.2")
        save(root, 0, make_args(root), weight_version=1)  # the holder commits normally
        # job.1 stops beating (it died); after the stale window job.2 takes over.
        monkeypatch.setattr(checkpoint, "LEASE_STALE_SECONDS", 0)
        second = checkpoint.RootLease.acquire(root, owner="job.2")
        assert (root / checkpoint.LEASE).read_text() == "job.2"
        # Had job.1 lingered, this process would still map the root to job.1's lease object.
        checkpoint._held_leases[root.resolve()] = first
        write_model(root, 1)
        write_rollout_state(root, 1)
        with pytest.raises(RuntimeError, match="no longer holds"):
            commit_latest_checkpoint(make_args(root), 1)
        with pytest.raises(RuntimeError, match="no longer holds"):
            prepare_latest_save(make_args(root), 1)
        assert read_latest_commit(root)["step"] == 1 and (root / "torch-dcp" / "00000002").is_dir()
        checkpoint._held_leases[root.resolve()] = second
        second.release()
        assert not (root / checkpoint.LEASE).exists()
    finally:
        first._stop.set()
        checkpoint._held_leases.clear()


def test_marker_is_replaced_atomically(tmp_path):
    root = tmp_path / "durable"
    save(root, 0, make_args(root), weight_version=1)
    assert not list(root.glob("*.partial"))
    assert json.loads((root / LATEST_COMMIT).read_text())["version"] == 1
    assert checkpoint._pithtrain_step_dir(root, 0).name == "00000001"


@pytest.mark.parametrize(
    "overrides,message",
    [
        (dict(commit_checkpoints=True, train_backend="megatron", save="/s"), "--commit-checkpoints"),
        (dict(commit_checkpoints=True, train_backend="pithtrain", save=None), "--commit-checkpoints"),
        (dict(save_without_drain=True, rollout_function_path="slime.rollout.sglang_rollout.generate_rollout"),
         "--save-without-drain"),
        (dict(engine_weight_check_path="f", train_backend="megatron", save_without_drain=False), "needs the PithTrain backend"),
        (dict(engine_weight_check_path="f", train_backend="pithtrain", update_weight_transport="nccl",
              save_without_drain=False), "needs --save-without-drain"),
    ],
)
def test_flags_are_validated(monkeypatch, overrides, message):
    from test_megatron_argument_validation import load_slime_arguments_module, make_slime_validate_args

    module = load_slime_arguments_module(monkeypatch)
    args = make_slime_validate_args(**overrides)
    with pytest.raises(ValueError, match=message):
        module.slime_validate_args(args)
