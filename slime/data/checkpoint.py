"""Commit and validate model/source boundaries for straw checkpoint forks."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from straw.protocol import RecordSetRef


@dataclass(frozen=True)
class RestorePlan:
    """Startup decisions, separate from CLI configuration and live queue state."""

    mode: Literal["new", "resume", "snapshot", "empty"] = "new"
    root: str | None = None
    expected_current: str | None = None
    branch: dict | None = None
    queue_id: str | None = None
    dataset_cursor: str | None = None


@dataclass(frozen=True)
class SourceRestore:
    """Result of restoring a source, consumed by the training batch builder."""

    new_queue: bool = False
    source_ref: RecordSetRef | None = None


def save_checkpoint(args, rollout_id, actor_model, critic_model, rollout_manager, *, actor_trains, restore_plan=None):
    """Save training and rollout state, publishing a joint boundary for straw."""
    import ray

    from slime.ray.training_recovery import training_recovery_enabled

    straw_checkpoint = (
        args.rollout_data_transport == "straw"
        and actor_trains
        and not args.debug_train_only
        and not args.debug_rollout_only
    )
    recoverable = training_recovery_enabled(args)
    # A recovery boundary must wait for async model writes to finish before it
    # can declare earlier batches safe to discard.
    force_sync = straw_checkpoint or recoverable or args.release_train or rollout_id == args.num_rollout - 1
    if straw_checkpoint and (Path(args.save) / "rollout" / f"committed_{rollout_id}.json").exists():
        raise FileExistsError("Refusing to overwrite a committed straw checkpoint")
    latest_commit = getattr(args, "commit_checkpoints", False) and actor_trains
    if latest_commit:
        prepare_latest_save(args, rollout_id)
    if actor_trains:
        actor_model.save_model(rollout_id, force_sync=force_sync)
    if args.use_critic:
        critic_model.save_model(rollout_id, force_sync=force_sync)
    ray.get(rollout_manager.save.remote(rollout_id))
    if straw_checkpoint:
        # Failed saves raise above; publish only after all saves return.
        model_args = [actor_model.args]
        if args.use_critic:
            model_args.append(critic_model.args)
        weight_version = ray.get(rollout_manager.get_weight_version.remote())
        commit_checkpoint(
            args, rollout_id, model_args=model_args, restore_plan=restore_plan, weight_version=weight_version
        )
    elif latest_commit:
        try:
            weight_version = ray.get(rollout_manager.get_weight_version.remote())
        except Exception:  # the version is a cross-check on resume, not a reason to lose the save
            logging.getLogger(__name__).exception("Serving weight version unavailable; committing without it")
            weight_version = None
        commit_latest_checkpoint(args, rollout_id, weight_version=weight_version)
    if actor_trains and recoverable:
        # Notify recovery last. Any model, rollout, or joint-commit failure above
        # must leave the previous boundary and its replay batches intact.
        ray.get(rollout_manager.checkpoint_committed.remote(rollout_id))


def save_held_checkpoint(
    args,
    rollout_id,
    actor_model,
    rollout_manager,
    *,
    num_rollout_per_epoch=None,
    model_saved=False,
    on_model_saved=lambda step: None,
):
    """Save the weights as they are while the batch of rollout_id is held untrained (--held-batch-path), as the
    checkpoint of rollout_id - 1, committed as --commit-checkpoints does, so that a resume generates the held groups
    again. Returns its step, or None before the first update of this attempt: then the weights are the loaded ones.

    on_model_saved(step) is called once the weights are written. model_saved: an earlier call that failed got that
    far; the weights stay as they are and only the rest is done, nothing if it had committed them."""
    import ray

    from slime.utils.misc import should_run_periodic_action

    if rollout_id == args.start_rollout_id:
        return None
    previous = rollout_id - 1
    if model_saved:
        committed = read_latest_commit(args.save)
        if committed is not None and committed["rollout_id"] == previous:
            return rollout_id
    if not should_run_periodic_action(previous, args.save_interval, num_rollout_per_epoch, args.num_rollout):
        if not model_saved:
            prepare_latest_save(args, previous)
            actor_model.save_model(previous, force_sync=True)
        on_model_saved(rollout_id)
        ray.get(rollout_manager.save.remote(previous, batch_untrained=True))
    elif getattr(args, "commit_checkpoints", False):
        return rollout_id  # that save has committed them, with this batch's groups still unconsumed
    else:
        on_model_saved(rollout_id)
    try:
        weight_version = ray.get(rollout_manager.get_weight_version.remote())
    except Exception:
        logging.getLogger(__name__).exception("Serving weight version unavailable; committing without it")
        weight_version = None
    commit_latest_checkpoint(args, previous, weight_version=weight_version)
    return rollout_id


def _record_payloads(root, model):
    """Fsync a saved model directory and describe its files for a commit marker: every size, and
    the hash of the small metadata files (hashing the weights themselves would take too long)."""
    payloads = [p for p in model.rglob("*") if p.is_file()]
    if not payloads:
        raise ValueError(f"Missing model checkpoint payloads: {model}")
    files = {}
    for item in payloads:
        if item.is_symlink():
            raise ValueError(f"Checkpoint payload must not be a symlink: {item}")
        with item.open("rb") as stream:
            os.fsync(stream.fileno())
            entry = {"size": os.fstat(stream.fileno()).st_size}
            if item.name.endswith(".json") or item.name == ".metadata":
                entry["sha256"] = hashlib.sha256(stream.read()).hexdigest()
        files[str(item.relative_to(root))] = entry
    for directory in sorted(
        {model, model.parent, *(p.parent for p in payloads)}, key=lambda p: len(p.parts), reverse=True
    ):
        _fsync_directory(directory)
    return files


def _fsync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit_checkpoint(args, rollout_id, *, model_args, restore_plan=None, weight_version=None):
    """Publish the boundary after synchronous model saves and rollout snapshots.

    The driver waits for those calls; a save exception prevents this call.
    Model configurations supply the paths and optimizer/RNG retention policy.
    """
    from straw.reporting import write_report

    root = Path(args.save).resolve()
    path = root / "rollout" / f"committed_{rollout_id}.json"
    if path.exists():
        raise FileExistsError(f"Committed checkpoints are immutable: {path}")
    files = {}
    resumable = True
    for config in model_args:
        model = Path(config.save).resolve() / f"iter_{rollout_id:07d}"
        stateless = getattr(config, "use_stateless_adam", False)
        if stateless and not (model / "opt_param_scheduler.pt").is_file():
            raise ValueError(f"Missing stateless Adam scheduler checkpoint: {model}")
        resumable &= (stateless or not getattr(config, "no_save_optim", False)) and not getattr(
            config, "no_save_rng", False
        )
        if not model.is_relative_to(root):
            raise ValueError("Model checkpoint must be inside --save")
        files.update(_record_payloads(root, model))
    for name in ("queue_state", "builder_state"):
        item = root / "rollout" / f"{name}_{rollout_id}.json"
        if not item.exists():
            raise ValueError(f"Missing {name} checkpoint")
        files[str(item.relative_to(root))] = {
            "size": item.stat().st_size,
            "sha256": hashlib.sha256(item.read_bytes()).hexdigest(),
        }
    write_report(
        path,
        {
            "version": 1,
            "rollout_id": rollout_id,
            "files": files,
            "resumable": bool(resumable),
            # Manual restarts publish an extra initial sync, so the serving
            # version can advance independently of the training rollout ID.
            "weight_version": rollout_id + 1 if weight_version is None else weight_version,
            "rollout_data_dir": str(Path(args.rollout_data_dir).resolve()),
            "run_id": getattr(args, "rollout_queue_run_id", None) or "rollout",
        },
    )
    # Mirror the active branch's committed step at the logical root. Publish the
    # tracker first: a crash before the pointer update still selects this valid
    # commit, rather than mistaking the previous step for a user rollback.
    if restore_plan is not None and restore_plan.root is not None:
        logical_root = Path(restore_plan.root)
        current = logical_root / "rollout/current.json"
        value = json.loads(current.read_text())
        if Path(value["directory"]) != root:
            raise RuntimeError("Current branch changed while saving its checkpoint")
        write_report(logical_root / "latest_checkpointed_iteration.txt", rollout_id)
        value["tracker"] = str(rollout_id)
        write_report(current, value)


# The latest-only commit of --commit-checkpoints (PithTrain backend, non-straw transports). It
# follows commit_checkpoint above: the model and rollout saves return first, every file is fsynced
# and described (sizes, metadata hashes), and one marker naming them is published atomically. Only
# then are earlier saves under --save deleted, so a crash at any point leaves one committed
# checkpoint, and a resume never mistakes a newer partial save for a complete one.
LATEST_COMMIT = "checkpoint-commit.json"


def _pithtrain_step_dir(root, rollout_id):
    # PithTrainRayActor.save_model stores rollout r as step r + 1 under torch-dcp/.
    return Path(root) / "torch-dcp" / f"{rollout_id + 1:08d}"


def _rollout_state_path(root, rollout_id):
    return Path(root) / "rollout" / f"global_dataset_state_dict_{rollout_id}.pt"


def _write_json_atomic(path, value):
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _fsync_directory(path.parent)


def read_latest_commit(root):
    """The verified commit under a --commit-checkpoints root, or None when it holds none."""
    root = Path(root).resolve()
    path = root / LATEST_COMMIT
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    if value.get("version") != 1 or not value.get("resumable") or value["step"] != value["rollout_id"] + 1:
        raise ValueError(f"Checkpoint commit is incompatible: {path}")
    _verify_files(root, value)
    return value


def committed_resume(args):
    """Check a --commit-checkpoints launch and return the commit it resumes from, or None.

    --load naming the --save root resumes from its commit, which must exist; any other --load (an
    imported step-0 root) starts a new run, which needs a --save root without a commit, so the
    first save cannot delete another run's checkpoint.
    """
    if not getattr(args, "commit_checkpoints", False):
        return None
    save = Path(args.save).resolve()
    if args.load is None or Path(args.load).resolve() != save:
        if (save / LATEST_COMMIT).exists():
            raise FileExistsError(f"--save {args.save} holds a committed checkpoint; resume with --load {args.save}")
        return None
    value = read_latest_commit(save)
    if value is None:
        raise FileNotFoundError(f"--load {args.load} is the checkpoint root but holds no {LATEST_COMMIT}")
    if value["configuration"] != _initial_configuration(args):
        raise ValueError("The committed checkpoint belongs to another model or input configuration")
    if value["batch_shape"] != _batch_shape(args):
        # A different batch shape would read the saved cursor and unconsumed groups at another
        # pace: a bounded source then runs out of groups before the last steps.
        raise ValueError(f"The committed checkpoint has batch shape {value['batch_shape']}, not {_batch_shape(args)}")
    return value


def _batch_shape(args):
    return {
        key: getattr(args, key, None)
        for key in ("rollout_batch_size", "global_batch_size", "n_samples_per_prompt", "save_interval")
    }


# One attempt at a time per root: the attempt that commits also deletes, so a lingering earlier
# attempt must not delete a newer attempt's steps. A lease file is created with O_EXCL (atomic on
# shared POSIX filesystems such as Weka, where flock is not relied on) and holds the owner; the
# holder refreshes its mtime every minute. A lease left by a dead attempt is taken over once its
# heartbeat is LEASE_STALE_SECONDS old. Every deletion first checks that this attempt still owns it.
LEASE = "attempt.lease"
LEASE_STALE_SECONDS = 600
LEASE_HEARTBEAT_SECONDS = 60
_held_leases = {}


class RootLease:
    def __init__(self, root, owner):
        self.root, self.owner = Path(root).resolve(), owner
        self.path = self.root / LEASE
        self._stop = threading.Event()
        self._heartbeat = None

    @classmethod
    def acquire(cls, root, owner=None):
        owner = owner or (
            f"{os.environ.get('SLURM_JOB_ID', '-')}.{os.environ.get('SLURM_STEP_ID', '-')}"
            f"@{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        )
        lease = cls(root, owner)
        lease.root.mkdir(parents=True, exist_ok=True)
        for _ in range(3):
            try:
                fd = os.open(lease.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                try:
                    age = time.time() - lease.path.stat().st_mtime
                    holder = lease.path.read_text()
                except FileNotFoundError:
                    continue
                if age < LEASE_STALE_SECONDS:
                    raise RuntimeError(
                        f"Checkpoint root {lease.root} is held by {holder} (heartbeat {age:.0f} s ago); "
                        f"stop that attempt, or wait {LEASE_STALE_SECONDS} s after it died"
                    ) from None
                logging.getLogger(__name__).warning("Taking over the stale lease of %s (%.0f s)", holder, age)
                try:  # only one contender's rename of the stale lease succeeds
                    os.rename(lease.path, lease.path.with_name(f"{LEASE}.stale-{uuid.uuid4().hex}"))
                except FileNotFoundError:
                    pass
                continue
            with os.fdopen(fd, "w") as stream:
                stream.write(owner)
                stream.flush()
                os.fsync(stream.fileno())
            lease.check()
            lease._heartbeat = threading.Thread(target=lease._beat, name="checkpoint-lease", daemon=True)
            lease._heartbeat.start()
            _held_leases[lease.root] = lease
            return lease
        raise RuntimeError(f"Could not acquire the lease of checkpoint root {lease.root}")

    def _beat(self):
        while not self._stop.wait(LEASE_HEARTBEAT_SECONDS):
            try:
                if self.owned():
                    os.utime(self.path)
            except OSError:
                logging.getLogger(__name__).exception("Checkpoint lease heartbeat failed")

    def owned(self):
        try:
            return self.path.read_text() == self.owner
        except FileNotFoundError:
            return False

    def check(self):
        if not self.owned():
            raise RuntimeError(f"This attempt no longer holds the lease of checkpoint root {self.root}")

    def release(self):
        self._stop.set()
        _held_leases.pop(self.root, None)
        if self.owned():
            self.path.unlink()


def check_root_lease(root):
    """Before deleting under a root: fail if this process held its lease and has lost it."""
    lease = _held_leases.get(Path(root).resolve())
    if lease is not None:
        lease.check()


def prepare_latest_save(args, rollout_id):
    """Remove a leftover of this very save from an interrupted attempt; never the commit."""
    import shutil

    root = Path(args.save).resolve()
    check_root_lease(root)
    committed = read_latest_commit(root)
    if committed is not None and committed["rollout_id"] >= rollout_id:
        raise FileExistsError(f"Refusing to overwrite the committed checkpoint of rollout {committed['rollout_id']}")
    target = _pithtrain_step_dir(root, rollout_id)
    if target.exists():
        logging.getLogger(__name__).warning("Removing uncommitted checkpoint %s", target)
        shutil.rmtree(target)


def commit_latest_checkpoint(args, rollout_id, *, weight_version=None):
    """Publish the save of rollout_id as the one committed checkpoint, then delete the rest."""
    import shutil

    root = Path(args.save).resolve()
    model = _pithtrain_step_dir(root, rollout_id)
    if not (model / ".metadata").is_file():
        raise ValueError(f"Incomplete model checkpoint: {model}")
    check_root_lease(root)
    files = _record_payloads(root, model)
    state = _rollout_state_path(root, rollout_id)
    if not state.is_file():
        raise ValueError(f"Missing rollout state checkpoint: {state}")
    with state.open("rb") as stream:
        os.fsync(stream.fileno())
        files[str(state.relative_to(root))] = {
            "size": os.fstat(stream.fileno()).st_size,
            "sha256": hashlib.sha256(stream.read()).hexdigest(),
        }
    _fsync_directory(state.parent)
    _write_json_atomic(
        root / LATEST_COMMIT,
        {
            "version": 1,
            "rollout_id": rollout_id,
            "step": rollout_id + 1,
            "files": files,
            "resumable": True,
            "weight_version": weight_version,
            "num_rollout": args.num_rollout,
            "configuration": _initial_configuration(args),
            "batch_shape": _batch_shape(args),
        },
    )
    # Only now is the previous commit superseded. Never touch a separate --load root.
    load = Path(args.load).resolve() if getattr(args, "load", None) else None
    protected = load if load is not None and load != root else None
    for step in (root / "torch-dcp").glob("[0-9]" * 8):
        if step != model and not (protected is not None and step.resolve().is_relative_to(protected)):
            shutil.rmtree(step)
    for item in (root / "rollout").glob("global_dataset_state_dict_*.pt"):
        if item != state:
            item.unlink()


def _read_checkpoint(root, step):
    """Validate the joint commit, never infer completion from the model tracker."""
    path = root / "rollout" / f"committed_{step}.json"
    value = json.loads(path.read_text())
    if value.get("version") != 1 or value["rollout_id"] != step or not value["resumable"]:
        raise ValueError("Checkpoint is incompatible or omitted optimizer/RNG state")
    _verify_files(root, value)
    return value


def _verify_files(root, value):
    """Every file a commit names must still be present with its recorded size (and hash)."""
    for name, expected in value["files"].items():
        item = (root / name).resolve()
        if not item.is_relative_to(root) or item.stat().st_size != expected["size"]:
            raise ValueError(f"Checkpoint component missing or changed: {name}")
        if "sha256" in expected and hashlib.sha256(item.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"Checkpoint component changed: {name}")


def _read_empty_checkpoint(root, step):
    """Allow absent queue state, but never downgrade a broken saved snapshot."""
    for name in ("queue_state", "builder_state"):
        if (root / "rollout" / f"{name}_{step}.json").exists():
            raise ValueError("Queue snapshot exists without a complete joint commit; refusing empty-queue fallback")
    model = root / f"iter_{step:07d}"
    if not model.is_dir() or not any(path.is_file() for path in model.rglob("*")):
        raise FileNotFoundError(f"Requested model checkpoint does not exist: {model}")


def _select_checkpoint(directory, step, *, allow_empty=False):
    """Follow the current branch and its ancestors, excluding abandoned futures."""
    root = directory
    current = root / "rollout/current.json"
    if current.exists():
        root = Path(json.loads(current.read_text())["directory"]).resolve()
    visited = set()
    while root not in visited:
        visited.add(root)
        commits = list((root / "rollout").glob("committed_*.json"))
        if step is None and commits:
            step = max(int(path.stem.split("_")[-1]) for path in commits)
        if step is not None and (root / "rollout" / f"committed_{step}.json").exists():
            return root, step, _read_checkpoint(root, step)
        if step is not None and allow_empty and (root / f"iter_{step:07d}").exists():
            _read_empty_checkpoint(root, step)
            return root, step, None
        branch = root / "rollout/branch.json"
        if not branch.exists():
            break
        parent = json.loads(branch.read_text()).get("parent")
        if parent is None:
            break
        if step is not None and step > parent["step"]:
            break
        step = parent["step"] if step is None else step
        allow_empty = allow_empty or not parent.get("queue_snapshot", True)
        root = Path(parent["directory"]).resolve()
    raise ValueError(f"No committed model/source checkpoint for step {step} in {directory}'s branch history")


def _initial_configuration(args):
    """Bind pre-checkpoint WAL recovery to the original model and input stream."""
    return {
        key: getattr(args, key, None)
        for key in (
            "hf_checkpoint",
            "ref_load",
            "prompt_data",
            "input_key",
            "label_key",
            "metadata_key",
            "tool_key",
            "apply_chat_template",
            "n_samples_per_prompt",
            "rollout_seed",
            "rollout_shuffle",
            "rollout_function_path",
            "custom_generate_function_path",
            "custom_rm_path",
            "rollout_queue_run_id",
        )
    }


def resolve_checkpoint(args):
    """Return a configuration copy and an isolated checkpoint branch plan.

    Each checkpoint restore gets fresh queue authority and output files. A small
    current pointer lets callers keep using the same logical save directory.
    Before the first checkpoint, the original run can instead recover its WAL.
    Resolution never rewrites the caller's requested paths, even on failure.
    """
    args = copy.deepcopy(args)
    mode, dataset_cursor = "new", None
    if getattr(args, "rollout_data_transport", None) != "straw":
        return args, RestorePlan()
    if any(getattr(args, key, False) for key in ("debug_train_only", "debug_rollout_only", "load_debug_rollout_data")):
        return args, RestorePlan()
    if not getattr(args, "save", None):
        return args, RestorePlan()
    save_root = Path(args.save).resolve()
    current_path = save_root / "rollout/current.json"
    expected_current = current_path.read_text() if current_path.exists() else None
    load = getattr(args, "load", None)
    if load is None and expected_current is not None:
        load = str(save_root)
    root = Path(load).resolve() if load else None
    step = getattr(args, "ckpt_step", None)
    direct_commit = root is not None and root.is_file() and root.name.startswith("committed_")
    if direct_commit:
        selected_step = int(root.stem.split("_")[-1])
        if step is not None and step != selected_step:
            raise ValueError("--ckpt-step differs from the explicit checkpoint marker")
        step, root = selected_step, root.parent.parent
    is_checkpoint = root is not None and (
        direct_commit
        or (root / "rollout/current.json").exists()
        or (root / "rollout/branch.json").exists()
        or any((root / "rollout").glob("committed_*.json"))
    )
    selected = None
    if is_checkpoint:
        current = root / "rollout/current.json"
        pointer = json.loads(current.read_text()) if current.exists() else None
        active = Path(pointer["directory"]).resolve() if pointer else root
        if not direct_commit and step is None:
            tracker = root / "latest_checkpointed_iteration.txt"
            commits = list((active / "rollout").glob("committed_*.json"))
            if tracker.exists():
                text = tracker.read_text()
                tracked_step = int(text.strip())
                latest = max((int(path.stem.split("_")[-1]) for path in commits), default=-1)
                # A changed logical tracker is an explicit user selection; an
                # older physical tracker also selects a rollback. A newer
                # physical tracker may be an interrupted model save and cannot
                # override the joint commit. The recorded value also supports
                # an inherited tracker before the branch's first commit.
                logical_edit = (
                    pointer is not None
                    and "tracker" in pointer
                    and text.strip() != str(pointer["tracker"]).strip()
                    and root != active
                )
                if logical_edit or tracked_step < latest:
                    # An unchanged logical tracker may lag behind a child.
                    if logical_edit or root == active:
                        step = tracked_step
            if step is None and root != active:
                tracker = active / "latest_checkpointed_iteration.txt"
                if tracker.exists() and commits:
                    tracked_step = int(tracker.read_text().strip())
                    if tracked_step < max(int(path.stem.split("_")[-1]) for path in commits):
                        step = tracked_step
        branch_path = active / "rollout/branch.json"
        branch = json.loads(branch_path.read_text()) if branch_path.exists() else None
        if (
            not direct_commit
            and step is None
            and branch is not None
            and branch["parent"] is None
            and not any((active / "rollout").glob("committed_*.json"))
        ):
            if root != save_root:
                raise ValueError("Before the first checkpoint, restart using the original --save directory")
            if branch["initial_configuration"] != _initial_configuration(args):
                raise ValueError("Initial model/input configuration differs from the interrupted run")
            if args.rollout_data_dir is not None and Path(args.rollout_data_dir).resolve() != Path(branch["pool"]):
                raise ValueError("Interrupted run requires its original straw pool")
            args.load, args.save = branch["initial_load"], str(active)
            args.rollout_data_dir = branch["pool"]
            return args, RestorePlan("resume", str(save_root), expected_current, branch, branch["queue_id"])
        selected = (
            (root, step, _read_checkpoint(root, step))
            if direct_commit
            else _select_checkpoint(root, step, allow_empty=step is not None)
        )
    elif root is not None and (root / "latest_checkpointed_iteration.txt").exists():
        if step is None:
            step = int((root / "latest_checkpointed_iteration.txt").read_text().strip())
        _read_empty_checkpoint(root, step)
        selected = root, step, None
    elif root is not None and step is not None:
        raise FileNotFoundError(f"No model checkpoint tracker for requested step {step}: {root}")

    if selected is not None and not (selected[0] / "latest_checkpointed_iteration.txt").exists():
        raise FileNotFoundError(f"Model checkpoint tracker is missing: {selected[0]}")

    # Never overwrite existing checkpoint files, including a partially written
    # iteration without a commit marker. Repeated rollbacks use distinct paths.
    occupied = (
        expected_current is not None or any(save_root.glob("iter_*")) or (save_root / "rollout/branch.json").exists()
    )
    destination = (
        save_root / "branches" / uuid.uuid4().hex if occupied or (selected and selected[0] == save_root) else save_root
    )
    branch = {
        "version": 1,
        "parent": None,
        "initial_load": getattr(args, "load", None),
        "initial_configuration": _initial_configuration(args),
        "queue_id": f"run:{uuid.uuid4().hex}",
    }
    if selected is not None:
        root, step, value = selected
        if (
            getattr(args, "finetune", False)
            or getattr(args, "no_load_rng", False)
            or (getattr(args, "no_load_optim", False) and not getattr(args, "use_stateless_adam", False))
        ):
            raise ValueError("Checkpoint restoration requires model, scheduler, RNG and any stateful optimizer state")
        if args.start_rollout_id is not None and args.start_rollout_id != step + 1:
            raise ValueError("--start-rollout-id differs from the checkpoint")
        if value is not None:
            if (getattr(args, "rollout_queue_run_id", None) or "rollout") != value["run_id"]:
                raise ValueError("Checkpoint belongs to another straw run")
            if (
                args.rollout_data_dir is not None
                and Path(args.rollout_data_dir).resolve() != Path(value["rollout_data_dir"]).resolve()
            ):
                raise ValueError("Checkpoint restoration requires the original shared straw pool")
            args.rollout_data_dir = value["rollout_data_dir"]
            mode = "snapshot"
        else:
            mode = "empty"
            cursor = root / "rollout" / f"global_dataset_state_dict_{step}.pt"
            dataset_cursor = str(cursor) if cursor.exists() else None
            logging.getLogger(__name__).warning(
                "Model checkpoint %s step %s has no queue snapshot: starting a new empty queue; %s",
                root,
                step,
                (
                    f"restore dataset cursor from {cursor}"
                    if cursor.exists()
                    else "dataset restarts at offset 0 (not exact data replay)"
                ),
            )
        args.ckpt_step, args.start_rollout_id, args.load = step, step + 1, str(root)
        # Also seed the counter when an older model has no queue snapshot.
        args.update_weight_start_version = value["weight_version"] if value is not None else step + 1
        branch["parent"] = {"directory": str(root), "step": step, "queue_snapshot": value is not None}
    args.save = str(destination)
    return args, RestorePlan(mode, str(save_root), expected_current, branch, branch["queue_id"], dataset_cursor)
