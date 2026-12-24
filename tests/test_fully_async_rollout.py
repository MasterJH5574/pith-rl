"""CPU unit tests for the fully-async rollout worker's queue contract.

The module docstring of ``slime.rollout.fully_async_rollout`` promises that the
worker's output queue "stays warm" across ``generate_rollout`` calls: each call
takes ``rollout_batch_size`` completed groups and leaves the rest queued.

Three behaviours are pinned here:

  1. ``_generate_rollout_async`` consumes exactly ``rollout_batch_size`` groups
     and leaves the surplus in the queue. (It used to drain the whole queue and
     slice — throwing away fully generated, reward-scored groups whose prompts
     had already been consumed from the data buffer.)
  2. The task done-callback never blocks. It runs on the event-loop thread, so
     a bounded queue that filled up would freeze every in-flight generation.
  3. Backpressure exists anyway: ``_loop`` stops pulling new prompts while a
     full pool of completed groups is already waiting to be consumed.
"""

from __future__ import annotations

import asyncio
import copy
import sys
import threading
import time
import types
from collections import deque
from types import SimpleNamespace

# ``fully_async_rollout`` imports ``sglang_rollout``, which needs sglang_router
# and (transitively) transformers — both deliberately absent from the CPU CI
# env. The tests below never dial a server or touch a tokenizer, so stub the
# imports, same as tests/test_agent/test_agent_rollout_cpu.py.
try:
    import sglang_router  # noqa: F401
except ImportError:
    _router_stub = types.ModuleType("sglang_router")
    _router_stub.__version__ = "0.2.3"
    sys.modules["sglang_router"] = _router_stub
try:
    import transformers  # noqa: F401
except ImportError:
    _tf_stub = types.ModuleType("transformers")
    for _name in ("AutoProcessor", "AutoTokenizer", "PreTrainedTokenizerBase", "ProcessorMixin"):
        setattr(_tf_stub, _name, type(_name, (), {}))
    sys.modules["transformers"] = _tf_stub

import pytest

import slime.rollout.fully_async_rollout as fa
from slime.rollout.filter_hub.base_types import DynamicFilterOutput
from slime.utils.staleness import compute_staleness_metrics, sample_staleness
from slime.utils.types import Sample

NUM_GPUS = 0


def test_custom_data_source_keeps_original_entrypoint(monkeypatch):
    args = SimpleNamespace()
    # A custom data source may have its own unrelated scheduler attribute.
    source = SimpleNamespace(scheduler=object())
    expected = object()

    async def generate(received_args, rollout_id, received_source):
        assert received_args is args and received_source is source
        assert rollout_id == 3
        return expected

    monkeypatch.setattr(fa, "_get_worker", lambda args, source: _make_worker(monkeypatch))
    monkeypatch.setattr(fa, "_generate_rollout_async", generate)
    monkeypatch.setattr(fa, "run", asyncio.run)
    assert fa.generate_rollout_fully_async(args, 3, source) is expected


class _FakeGenerateState:
    def __init__(self, args):
        self.sampling_params = {}


class _FakeDataBuffer:
    """Finite fuel: one group per ``get_samples`` call until exhausted."""

    def __init__(self, groups):
        self._groups = deque(groups)
        self.requeued = []

    def get_samples(self, n):
        assert n == 1
        if not self._groups:
            return []
        return [self._groups.popleft()]

    def add_samples(self, groups):
        self.requeued.extend(groups)


def _make_group(index: int) -> list[Sample]:
    sample = Sample(index=index, prompt=f"p{index}")
    sample.status = Sample.Status.COMPLETED
    return [sample]


def _make_worker(monkeypatch, data_buffer=None, concurrency=4) -> fa.AsyncRolloutWorker:
    monkeypatch.setattr(fa, "GenerateState", _FakeGenerateState)
    args = SimpleNamespace(rollout_batch_size=4, n_samples_per_prompt=1)
    return fa.AsyncRolloutWorker(args, data_buffer or _FakeDataBuffer([]), concurrency=concurrency)


@pytest.mark.unit
def test_rollout_takes_target_groups_and_leaves_surplus_queued(monkeypatch):
    worker = _make_worker(monkeypatch)
    for gid in range(10):
        worker.output_queue.put((gid, _make_group(gid)))
    monkeypatch.setattr(fa, "_get_worker", lambda args, data_buffer: worker)

    args = SimpleNamespace(
        rollout_batch_size=4, rollout_data_transport="object-store", rollout_sample_filter_path=None
    )
    out = asyncio.run(fa._generate_rollout_async(args, rollout_id=0, data_buffer=None))

    assert len(out) == 4
    # FIFO: the oldest four groups ship first.
    assert [group[0].index for group in out] == [0, 1, 2, 3]
    # The other six are still queued for the next rollout, not thrown away.
    assert worker.queue_size() == 6
    assert [gid for gid, _ in worker.get_completed_groups()] == [4, 5, 6, 7, 8, 9]


@pytest.mark.unit
def test_get_completed_groups_limit(monkeypatch):
    worker = _make_worker(monkeypatch)
    for gid in range(5):
        worker.output_queue.put((gid, _make_group(gid)))

    assert [gid for gid, _ in worker.get_completed_groups(limit=2)] == [0, 1]
    assert [gid for gid, _ in worker.get_completed_groups()] == [2, 3, 4]
    assert worker.get_completed_groups(limit=3) == []


@pytest.mark.unit
def test_concurrency_is_scaled_by_samples_per_prompt(monkeypatch):
    monkeypatch.setattr(fa, "GenerateState", _FakeGenerateState)
    args = SimpleNamespace(n_samples_per_prompt=4)
    assert fa.AsyncRolloutWorker(args, _FakeDataBuffer([]), concurrency=10).concurrency == 2
    assert fa.AsyncRolloutWorker(args, _FakeDataBuffer([]), concurrency=2).concurrency == 1


@pytest.mark.unit
def test_dynamic_filter_drops_groups_and_refills(monkeypatch):
    worker = _make_worker(monkeypatch)
    for gid in range(8):
        group = _make_group(gid)
        group[0].reward = float(gid % 2)
        worker.output_queue.put((gid, group))
    monkeypatch.setattr(fa, "_get_worker", lambda args, data_buffer: worker)

    def keep_odd(args, group):
        return DynamicFilterOutput(keep=bool(group[0].reward), reason="even")

    monkeypatch.setattr(fa, "load_function", lambda path: keep_odd)
    args = SimpleNamespace(
        rollout_batch_size=3,
        rollout_data_transport="object-store",
        rollout_sample_filter_path=None,
        dynamic_sampling_filter_path="test.keep_odd",
    )
    result = asyncio.run(fa._generate_rollout_async(args, rollout_id=7, data_buffer=None))

    assert [group[0].index for group in result.samples] == [1, 3, 5]
    assert "_dropped_samples" not in result.metrics
    assert result.metrics["rollout/dynamic_filter/dropped_groups"] == 3
    assert result.metrics["rollout/dynamic_filter/dropped_ratio"] == 0.5
    assert result.metrics["rollout/dynamic_filter/drop_even"] == 3
    assert [gid for gid, _ in worker.get_completed_groups()] == [6, 7]


@pytest.mark.unit
@pytest.mark.parametrize(
    "versions,expected",
    [(["10"], 0), (["8"], 2), (["3", "10"], 7), ([], None), (["bad"], None), (["11"], None), (["²"], None)],
)
def test_sample_staleness_uses_oldest_valid_version(versions, expected):
    assert sample_staleness(SimpleNamespace(weight_versions=versions), 10) == expected


@pytest.mark.unit
def test_staleness_metrics_use_serving_snapshot():
    samples = [
        SimpleNamespace(weight_versions=["2"]),
        SimpleNamespace(weight_versions=["3"]),
        SimpleNamespace(weight_versions=[]),
    ]
    assert compute_staleness_metrics(samples, 10) == {
        "staleness/unknown_count": 1,
        "staleness/mean": 7.5,
        "staleness/max": 8,
    }
    assert compute_staleness_metrics(samples, None) == {}


@pytest.mark.unit
def test_done_callback_never_blocks_event_loop_thread(monkeypatch):
    """The callback runs on the loop thread; blocking there freezes every
    in-flight generation. Push more results than the old bounded-queue cap
    (1000) through it and require completion."""
    worker = _make_worker(monkeypatch)

    class _DoneTask:
        def __init__(self, gid):
            self._result = _make_group(gid)

        def result(self):
            return self._result

    def _push_all():
        for gid in range(1001):
            worker._make_done_cb(gid)(_DoneTask(gid))

    pusher = threading.Thread(target=_push_all, daemon=True)
    pusher.start()
    pusher.join(timeout=30)

    assert not pusher.is_alive(), "done-callback blocked on a full output queue"
    assert worker.queue_size() == 1001


@pytest.mark.unit
def test_loop_backpressure_stops_topping_up_when_queue_is_full(monkeypatch):
    """With instantly-completing generations and plenty of fuel, the queue must
    plateau around ``concurrency`` instead of absorbing the whole dataset."""
    concurrency = 3
    fuel = 60
    data_buffer = _FakeDataBuffer([_make_group(i) for i in range(fuel)])

    async def _instant_generate(args, group, sampling_params, evaluation):
        return group

    monkeypatch.setattr(fa, "generate_and_rm_group", _instant_generate)
    worker = _make_worker(monkeypatch, data_buffer=data_buffer, concurrency=concurrency)
    worker.poll_interval = 0.01

    worker.start()
    try:
        # Give the loop ample iterations to overshoot if it is going to.
        deadline = time.time() + 3.0
        max_seen = 0
        while time.time() < deadline:
            max_seen = max(max_seen, worker.queue_size())
            if max_seen > 2 * concurrency:
                break
            time.sleep(0.02)
    finally:
        worker.close()

    # In-flight tasks may still land after the gate check, so allow one pool
    # beyond the gate — but nothing near the unthrottled fuel size.
    assert 0 < max_seen <= 2 * concurrency, f"queue grew to {max_seen} with concurrency={concurrency}"


@pytest.mark.unit
def test_close_cancels_in_flight_tasks(monkeypatch):
    """Nothing reads the output queue after close(), and the driver gives the
    manager's dispose half of --rollout-cleanup-timeout: a wait for in-flight
    long responses outlasts that budget and fails a complete run."""
    started = threading.Event()

    async def _never_finish(args, group, sampling_params, evaluation):
        started.set()
        await asyncio.sleep(3600)

    monkeypatch.setattr(fa, "generate_and_rm_group", _never_finish)
    worker = _make_worker(monkeypatch, data_buffer=_FakeDataBuffer([_make_group(0)]), concurrency=1)
    worker.start()
    assert started.wait(timeout=5)

    begin = time.monotonic()
    worker.close()

    assert time.monotonic() - begin < 5
    assert not worker.worker_thread.is_alive()
    assert worker.error is None
    assert worker.queue_size() == 0
    assert worker.data_buffer.requeued == []


@pytest.mark.parametrize("transport", ["object-store", "straw"])
def test_local_worker_lifecycle_is_scoped_to_source(monkeypatch, transport):
    from slime.data.data_source import DataSource

    monkeypatch.setattr(fa, "GenerateState", _FakeGenerateState)
    monkeypatch.setattr(fa, "get_rollout_num_engines", lambda args: 1)

    async def generate(args, group, sampling_params, evaluation):
        await asyncio.sleep(0.01)
        return group

    monkeypatch.setattr(fa, "generate_and_rm_group", generate)
    args = SimpleNamespace(n_samples_per_prompt=1, sglang_server_concurrency=2, rollout_data_transport=transport)
    sources = [_FakeDataBuffer([_make_group(i) for i in range(20)]) for _ in range(2)]
    workers = [fa._get_worker(args, source) for source in sources]
    try:
        assert workers[0] is not workers[1]
        deadline = time.monotonic() + 5
        while not all(worker.queue_size() for worker in workers):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        for worker in workers:
            assert worker.pause() is False
            saved = worker.state_dict()
            queued = worker.queue_size()
            time.sleep(0.03)
            assert worker.queue_size() == queued and not worker.active
            replacement = fa.AsyncRolloutWorker(args, worker.data_buffer, concurrency=2)
            replacement.load_state_dict(saved)
            assert replacement.get_completed_groups() == worker.get_completed_groups()
    finally:
        for source in sources:
            DataSource.close(source)
    assert all(not worker.worker_thread.is_alive() for worker in workers)


@pytest.mark.parametrize("rollout_id", [0, 2])
def test_pithtrain_continuous_resume_requires_cursor(tmp_path, rollout_id):
    from slime.data.data_source import RolloutDataSourceWithBuffer

    source = object.__new__(RolloutDataSourceWithBuffer)
    source.args = SimpleNamespace(
        load=str(tmp_path), train_backend="pithtrain", loss_type="policy_loss",
        rollout_function_path="slime.rollout.fully_async_rollout.generate_rollout_fully_async",
        data_source_path="slime.data.data_source.RolloutDataSourceWithBuffer",
    )
    # Imported learner step zero has no previous rollout cursor.
    source.load(-1)
    with pytest.raises(FileNotFoundError, match="saved data cursor"):
        source.load(rollout_id)
    source.args.data_source_path = "custom.Source"
    source.load(rollout_id)


def test_pithtrain_continuous_resume_loads_ready_data(tmp_path):
    import torch
    from slime.data.data_source import RolloutDataSourceWithBuffer

    source = object.__new__(RolloutDataSourceWithBuffer)
    source.args = SimpleNamespace(
        load=str(tmp_path), train_backend="pithtrain", loss_type="policy_loss", rollout_shuffle=False,
        rollout_function_path="slime.rollout.fully_async_rollout.generate_rollout_fully_async",
        data_source_path="slime.data.data_source.RolloutDataSourceWithBuffer",
    )
    path = tmp_path / "rollout/global_dataset_state_dict_2.pt"
    path.parent.mkdir()
    state = dict(sample_offset=8, epoch_id=0, sample_index=8, sample_group_index=8)
    torch.save(state, path)
    with pytest.raises(ValueError, match="ready queue"):
        source.load(2)
    state["consumers"] = {"fully_async": {"ready": [(7, _make_group(7))]}}
    torch.save(state, path)
    source.load(2)
    assert source.sample_index == 8  # Prefetched cursor is allowed ahead of learner.
    saved = source._restored_consumers["fully_async"]["ready"][0][1][0]
    assert saved.index == 7 and saved.prompt == "p7"


class _CursorSource:
    """A read-only prompt cursor, as RolloutDataSource: get_samples advances it, state is the offset."""

    def __init__(self, total, cursor=0):
        self.total, self.cursor = total, cursor

    def get_samples(self, n):
        assert n == 1
        if self.cursor >= self.total:
            return []
        self.cursor += 1
        return [[Sample(index=self.cursor - 1, prompt=f"p{self.cursor - 1}")]]

    def add_samples(self, groups):
        raise RuntimeError("read-only")


def _gated_generate(released, started=None):
    """Generation that edits its samples in place, as the real one does, and finishes only once
    the test releases its prompt. `started` records the admission order."""

    async def generate(args, group, sampling_params, evaluation):
        if started is not None:
            started.append(group[0].index)
        for sample in group:
            sample.response = "generated"
            sample.status = Sample.Status.COMPLETED
        while group[0].index not in released:
            await asyncio.sleep(0.005)
        return group

    return generate


def _wait(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def _non_draining_worker(monkeypatch, source, concurrency=3):
    monkeypatch.setattr(fa, "GenerateState", _FakeGenerateState)
    args = SimpleNamespace(rollout_batch_size=1, n_samples_per_prompt=1, save_without_drain=True)
    return fa.AsyncRolloutWorker(args, source, concurrency=concurrency)


@pytest.mark.unit
def test_save_without_drain_does_not_wait_and_keeps_untrained_prompts(monkeypatch):
    """A save under --save-without-drain returns while a group is still in flight. Every group not
    yet taken for training, in flight or finished, is saved as its original prompts; a trained one
    is not. The live run keeps the in-flight group."""
    released = set()
    monkeypatch.setattr(fa, "generate_and_rm_group", _gated_generate(released))
    source = _CursorSource(total=6)
    worker = _non_draining_worker(monkeypatch, source)
    worker.start()
    try:
        _wait(lambda: source.cursor == 3)
        released.update({0, 1})
        _wait(lambda: worker.queue_size() == 2)
        trained = worker.get_completed_groups(limit=1)
        assert [group[0].index for _, group in trained] == [0]

        begin = time.monotonic()
        assert worker.pause() is False  # no drain by default under the flag
        cursor = source.cursor
        state = worker.state_dict()
        worker.resume()
        assert time.monotonic() - begin < 2 and 2 not in released

        assert state["ready"] == []
        assert [group[0].index for group in state["pending"]] == [1, 2]
        # Untouched prompts, not the generation in progress or done.
        assert all(sample.response == "" for group in state["pending"] for sample in group)
        assert cursor == 3

        # A save while the batch taken is held untrained keeps its prompts as well; once trained they are forgotten.
        worker.pause()
        worker.save_taken = True
        assert [group[0].index for group in worker.state_dict()["pending"]] == [0, 1, 2]
        worker.forget_taken()
        assert [group[0].index for group in worker.state_dict()["pending"]] == [1, 2]
        worker.save_taken = False
        worker.resume()

        # The live run still trains group 2 once it finishes.
        released.add(2)
        _wait(lambda: worker.queue_size() == 2)
        assert [group[0].index for _, group in worker.get_completed_groups(limit=2)] == [1, 2]
    finally:
        released.update(range(6))
        worker.close()


@pytest.mark.unit
def test_restore_regenerates_unconsumed_prompts_once_before_reading_on(monkeypatch):
    """Restoring that snapshot with its cursor trains every prompt exactly once overall: the
    groups trained before the save, then the saved ones, then the source from its cursor."""
    released, started = set(range(8)), []
    monkeypatch.setattr(fa, "generate_and_rm_group", _gated_generate(released, started))
    pending = [[Sample(index=i, prompt=f"p{i}")] for i in (1, 2)]
    source = _CursorSource(total=6, cursor=3)
    worker = _non_draining_worker(monkeypatch, source)
    worker.load_state_dict({"ready": [], "pending": pending})
    worker.start()
    try:
        produced = []
        deadline = time.monotonic() + 5
        while len(produced) < 5:
            assert time.monotonic() < deadline
            produced += [group[0].index for _, group in worker.get_completed_groups()]
            time.sleep(0.005)
        time.sleep(0.05)
        assert worker.get_completed_groups() == []
    finally:
        worker.close()
    assert sorted(produced) == [1, 2, 3, 4, 5]  # with the trained group 0: each prompt once
    assert started == [1, 2, 3, 4, 5]  # the saved prompts first, then the source from its cursor


@pytest.mark.unit
def test_default_save_still_drains(monkeypatch):
    """Without the flag a save waits for the groups in flight, as before."""
    released = set()
    monkeypatch.setattr(fa, "generate_and_rm_group", _gated_generate(released))
    worker = _make_worker(monkeypatch, data_buffer=_CursorSource(total=1), concurrency=1)
    worker.start()
    try:
        _wait(lambda: worker.data_buffer.cursor == 1)
        saver = threading.Thread(target=worker.pause, daemon=True)
        saver.start()
        saver.join(timeout=0.3)
        assert saver.is_alive()  # waiting on the group in flight
        released.add(0)
        saver.join(timeout=5)
        assert not saver.is_alive()
        assert [group[0].index for _, group in worker.state_dict()["ready"]] == [0]
        assert "pending" not in worker.state_dict()
    finally:
        released.add(0)
        worker.close()


@pytest.mark.unit
def test_resume_requires_a_fresh_pause_acknowledgement(monkeypatch):
    """After resume() a pause() must wait for the loop again, not return on the old acknowledgement,
    or a snapshot could race an admission still under way."""
    worker = _make_worker(monkeypatch)
    worker.admission_paused = True
    worker.resume()
    assert worker.admission_paused is False


@pytest.mark.unit
def test_aborted_requeue_is_atomic_with_the_snapshot(monkeypatch):
    """A requeue of an aborted group moves it from the admitted prompts to the source's buffer in
    one step under the snapshot lock, so a save sees it exactly once."""
    buffered = []
    source = SimpleNamespace(add_samples=buffered.extend)
    worker = _non_draining_worker(monkeypatch, source)
    group = [Sample(index=7, prompt="p7")]
    worker.admitted[3] = copy.deepcopy(group)
    group[0].status = Sample.Status.ABORTED
    done = SimpleNamespace(result=lambda: group)
    callback = threading.Thread(target=worker._make_done_cb(3), args=(done,), daemon=True)
    with worker.snapshot_lock:
        callback.start()
        callback.join(timeout=0.2)
        assert callback.is_alive()  # held off while the source and worker are snapshotted
        assert (buffered, list(worker.admitted)) == ([], [3])
    callback.join(timeout=5)
    assert (buffered, worker.admitted) == ([group], {})


@pytest.mark.unit
def test_non_draining_restore_refuses_finished_groups(monkeypatch):
    """Finished groups from a draining save have no prompt copy a later save could keep."""
    worker = _non_draining_worker(monkeypatch, _CursorSource(total=1))
    with pytest.raises(ValueError, match="finished groups"):
        worker.load_state_dict({"ready": [(0, _make_group(0))]})
    worker.load_state_dict({"ready": [], "pending": [_make_group(1)]})
    assert [group[0].index for group in worker.pending] == [1]


def test_rollout_manager_save_without_drain_round_trip(monkeypatch, tmp_path):
    """RolloutManager.save under the flag: the data source's file holds the cursor and the
    unconsumed prompts, and a new source and worker restored from it continue from both."""
    import torch

    from slime.data.data_source import RolloutDataSource
    from slime.ray.rollout import RolloutManager

    released = set()
    monkeypatch.setattr(fa, "generate_and_rm_group", _gated_generate(released))
    monkeypatch.setattr(fa, "GenerateState", _FakeGenerateState)
    monkeypatch.setattr(fa, "get_rollout_num_engines", lambda args: 1)

    def make_args():
        return SimpleNamespace(
            prompt_data=None, n_samples_per_prompt=1, rollout_shuffle=False, save=str(tmp_path),
            load=str(tmp_path), save_without_drain=True, sglang_server_concurrency=2,
            rollout_data_transport="object-store", train_backend="pithtrain", loss_type="policy_loss",
            rollout_function_path="slime.rollout.fully_async_rollout.generate_rollout_fully_async",
            data_source_path="examples.tirx_agent.one_step.BoundedGroupDataSource",
        )

    source = RolloutDataSource(make_args())
    worker = fa._get_worker(source.args, source)
    manager = SimpleNamespace(data_source=source, batch_builder=SimpleNamespace(save=lambda rollout_id: None))
    try:
        _wait(lambda: source.sample_group_index == 2)
        begin = time.monotonic()
        RolloutManager.__ray_actor_class__.save(manager, 4)
        assert time.monotonic() - begin < 2  # the two groups are still in flight
        assert worker.paused is False  # admission resumed after the save
    finally:
        released.update(range(10))
        source.close()
    state = torch.load(tmp_path / "rollout/global_dataset_state_dict_4.pt", weights_only=False)
    assert state["sample_group_index"] == 2
    assert [group[0].group_index for group in state["consumers"]["fully_async"]["pending"]] == [0, 1]

    restored = RolloutDataSource(make_args())
    restored.load(4)
    replacement = fa._get_worker(restored.args, restored)
    try:
        _wait(lambda: replacement.queue_size() >= 2)
        first = [group[0].group_index for _, group in replacement.get_completed_groups(limit=2)]
    finally:
        restored.close()
    assert sorted(first) == [0, 1] and restored.sample_group_index >= 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
