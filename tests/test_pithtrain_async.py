"""
CPU tests for asynchronous RL on the PithTrain backend.

Pinned here:

  1. validate_args accepts a disaggregated (no --colocate) run, refuses an asynchronous rollout
     without --use-rollout-logprobs or with --colocate, and still accepts the colocated sync config.
  2. The policy objective under --use-rollout-logprobs takes the PPO ratio against the behavior
     log-probs SGLang recorded, matching the formula of policy_loss_function on the Megatron backend.
  3. The NCCL transport pauses engines as the Megatron transport does under --flush-cache-interval,
     and broadcasts each bucket from rank 0 after announcing it to every engine.

Parts 2 and 3 import PithTrain and are skipped without it.
"""

from __future__ import annotations

import __future__
import argparse
import ast
import copy
import socket
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

NUM_GPUS = 0

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from slime.backends.pithtrain_utils.arguments import is_async_rollout, validate_args

FULLY_ASYNC = "slime.rollout.fully_async_rollout.generate_rollout_fully_async"
SYNC = "slime.rollout.sglang_rollout.generate_rollout"


class _Args(argparse.Namespace):
    """
    A namespace whose unset flags read as None, like the defaults of most slime arguments.
    """

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


def _rl_args(tmp_path, **overrides):
    (tmp_path / "torch-dcp").mkdir(exist_ok=True)
    training = SimpleNamespace(
        moe_load_balance_coef=0,
        sequence_length=8704,
        global_batch_size=None,
        max_steps=None,
        micro_batch_size=None,
        save_location=None,
        save_interval=None,
    )
    args = _Args(
        pithtrain=SimpleNamespace(distributed=SimpleNamespace(context_parallel_size=1), training=training),
        loss_type="policy_loss",
        compute_advantages_and_returns=True,
        advantage_estimator="grpo",
        rollout_top_p=1.0,
        use_tis=False,
        use_opsm=False,
        get_mismatch_metrics=False,
        use_critic=False,
        kl_coef=0.0,
        use_kl_loss=False,
        use_opd=False,
        update_weight_mode="full",
        update_weight_transport="nccl",
        rollout_function_path=SYNC,
        flush_cache_interval=1,
        colocate=True,
        use_rollout_logprobs=False,
        rollout_data_transport="object-store",
        release_train=False,
        use_routing_replay=True,
        use_rollout_routing_replay=True,
        num_experts=128,
        enable_mtp_training=False,
        recompute_loss_function=False,
        load=str(tmp_path),
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=8192,
        rollout_batch_size=64,
        n_samples_per_prompt=8,
        global_batch_size=512,
        num_rollout=64,
        debug_train_only=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_colocated_sync_config_still_validates(tmp_path):
    args = _rl_args(tmp_path)
    validate_args(args)
    assert args.pithtrain.training.max_steps == 64


def test_async_config_validates_without_colocate(tmp_path):
    args = _rl_args(tmp_path, colocate=False, rollout_function_path=FULLY_ASYNC, use_rollout_logprobs=True)
    assert is_async_rollout(args)
    validate_args(args)


def test_disaggregated_sync_config_validates(tmp_path):
    """
    Engines on separate GPUs with the synchronous rollout: every sample comes from the current policy.
    """
    args = _rl_args(tmp_path, colocate=False)
    assert not is_async_rollout(args)
    validate_args(args)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(rollout_function_path=FULLY_ASYNC),
        dict(flush_cache_interval=0),
        dict(flush_cache_interval=8),
    ],
)
def test_async_rollout_requires_behavior_log_probs(tmp_path, overrides):
    args = _rl_args(tmp_path, colocate=False, **overrides)
    assert is_async_rollout(args)
    with pytest.raises(ValueError, match="--use-rollout-logprobs"):
        validate_args(args)


def test_async_rollout_refuses_colocate(tmp_path):
    args = _rl_args(tmp_path, rollout_function_path=FULLY_ASYNC, use_rollout_logprobs=True)
    with pytest.raises(ValueError, match="--colocate"):
        validate_args(args)


def test_disk_transport_still_refused(tmp_path):
    args = _rl_args(tmp_path, colocate=False, update_weight_transport="disk")
    with pytest.raises(ValueError, match="disk"):
        validate_args(args)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def single_rank_group():
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", world_size=1, rank=0)
    yield dist.new_group(ranks=[0], backend="gloo")
    if created:  # later test files initialize their own process group
        dist.destroy_process_group()


def _reference_pg_loss(log_probs, behavior, advantages, masks, lengths, eps):
    """
    The PPO term of policy_loss_function with old_log_probs = rollout_log_probs, per-sample mean.
    """
    ratio = (log_probs - behavior).exp()
    pg = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(1 - eps, 1 + eps))
    return sum((chunk * mask).sum() / mask.sum() for chunk, mask in zip(pg.split(lengths), masks, strict=True))


def test_policy_objective_uses_behavior_log_probs(single_rank_group):
    """
    The PPO ratio is taken against a stale behavior policy, whose ratios fall inside and outside the
    clip range on both sides, and the loss matches policy_loss_function. Two packed samples score
    positions [2, 6) and [8, 11). Without --use-rollout-logprobs the ratio is 1 and the loss is -A.
    """
    pytest.importorskip("pithtrain")
    from slime.backends.pithtrain_utils.data import ObjectiveInputs
    from slime.backends.pithtrain_utils.loss import make_policy_objective

    torch.manual_seed(0)
    vocab, total = 11, 12
    logits = torch.randn(1, total, vocab, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab, (total,))
    spans = [(2, 4), (8, 3)]
    lengths = [length for _, length in spans]
    masks = [torch.tensor([1, 1, 0, 1]), torch.tensor([1, 1, 1])]
    advantages = torch.tensor([1.0, 1.0, 1.0, 1.0, -0.5, -0.5, -0.5])
    log_probs = torch.cat(
        [
            torch.log_softmax(logits[0, s : s + n], -1).gather(-1, targets[s : s + n, None]).squeeze(-1)
            for s, n in spans
        ]
    ).detach()
    behavior = (log_probs + torch.tensor([0.05, -0.4, 0.3, 0.0, 0.5, -0.1, -0.3])).requires_grad_()

    inputs = ObjectiveInputs(
        targets=targets,
        response_spans=spans,
        loss_masks=masks,
        sample_denominators=None,
        advantages=advantages,
        rollout_log_probs=behavior,
    )
    args = argparse.Namespace(
        use_rollout_logprobs=True,
        entropy_coef=0.0,
        eps_clip=0.2,
        eps_clip_high=0.2,
        eps_clip_c=None,
        log_probs_chunk_size=-1,
        calculate_per_token_loss=False,
        rollout_temperature=1.0,
    )
    objective = make_policy_objective(args, single_rank_group, cp_size=1)
    loss, metrics = objective((logits,), inputs)

    expected = _reference_pg_loss(log_probs, behavior, advantages, [m.float() for m in masks], lengths, 0.2)
    torch.testing.assert_close(loss.detach(), expected, rtol=1e-5, atol=1e-6)
    assert metrics["pg_clipfrac"] > 0
    loss.backward()
    assert logits.grad.abs().sum() > 0
    assert behavior.grad is None

    for malformed in (behavior[:1], behavior[:, None], behavior.detach() * float("nan"),
                      behavior.detach() * float("inf")):
        with pytest.raises(ValueError, match="behavior log-probs"):
            objective((logits,), replace(inputs, rollout_log_probs=malformed))
    args.use_rollout_logprobs = False
    loss_on_policy, _ = make_policy_objective(args, single_rank_group, cp_size=1)((logits,), inputs)
    ones = torch.ones_like(log_probs)
    expected_on_policy = _reference_pg_loss(ones, ones, advantages, [m.float() for m in masks], lengths, 0.2)
    torch.testing.assert_close(loss_on_policy.detach(), expected_on_policy, rtol=1e-5, atol=1e-6)


class _Call:
    def __init__(self, log, engine, method):
        self.log, self.engine, self.method = log, engine, method

    def remote(self, *args, **kwargs):
        self.log.append((self.engine, self.method, kwargs))
        return (self.engine, self.method)


class _FakeEngine:
    def __init__(self, index, log):
        self.index, self.log = index, log

    def __getattr__(self, method):
        return _Call(self.log, self.index, method)


@pytest.mark.parametrize(
    "interval, start, expected",
    [
        (1, 0, {1: True, 2: True, 3: True}),
        (0, 0, {1: True, 2: False, 3: False, 9: False}),
        (2, 0, {1: True, 2: False, 3: True, 4: False}),
        (0, 16, {17: True, 18: False}),
    ],
)
def test_pause_follows_flush_cache_interval(monkeypatch, interval, start, expected):
    """
    expected maps a weight version to whether its sync flushes; the first after the start always does.
    """
    pytest.importorskip("pithtrain")
    from slime.backends.pithtrain_utils import update_weight_distributed as module

    monkeypatch.setattr(module.ray, "get", lambda refs: refs)
    log = []
    updater = module.UpdateWeightFromDistributed(
        argparse.Namespace(flush_cache_interval=interval, update_weight_start_version=start)
    )
    updater._engines = [_FakeEngine(i, log) for i in range(2)]
    for version, flush in expected.items():
        log.clear()
        updater.weight_version = version
        updater._pause_engines()
        modes = {kwargs["mode"] for _, method, kwargs in log if method == "pause_generation"}
        flushes = [engine for engine, method, _ in log if method == "flush_cache"]
        assert modes == {"abort" if flush else "in_place"}
        assert flushes == ([0, 1] if flush else [])


def _bucket():
    return [
        ("model.layers.0.mlp.gate.weight", torch.arange(6, dtype=torch.float32).reshape(2, 3)),
        ("lm_head.weight", torch.tensor([7.0, 8.0], dtype=torch.bfloat16)),
    ]


def _bucket_rank(rank, port, queue):
    """
    Rank 0 sends a bucket to two fake engines; rank 1 plays the engine side, one receiving broadcast
    per announced tensor in bucket order.
    """
    from slime.backends.pithtrain_utils.update_weight_distributed import send_bucket

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=2, rank=rank)
    named = _bucket()
    if rank == 0:
        log = []
        refs = send_bucket("g", dist.group.WORLD, 5, [_FakeEngine(0, log), _FakeEngine(1, log)], named)
        queue.put(("sender", refs, log))
    else:
        received = []
        for _, like in named:
            tensor = torch.empty_like(like)
            dist.broadcast(tensor, 0)
            received.append(tensor)
        queue.put(("receiver", [t.float().tolist() for t in received], None))
    dist.destroy_process_group()


def test_send_bucket_announces_then_broadcasts_from_rank0():
    pytest.importorskip("pithtrain")

    port = _free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_bucket_rank, args=(rank, port, queue)) for rank in range(2)]
    for proc in procs:
        proc.start()
    results = {}
    for _ in procs:
        role, payload, log = queue.get(timeout=120)
        results[role] = (payload, log)
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0

    named = _bucket()
    refs, log = results["sender"]
    assert refs == [(0, "update_weights_from_distributed"), (1, "update_weights_from_distributed")]
    assert len(log) == 2
    for _, _, kwargs in log:
        assert kwargs["names"] == [name for name, _ in named]
        assert kwargs["dtypes"] == [t.dtype for _, t in named]
        assert kwargs["shapes"] == [t.shape for _, t in named]
        assert kwargs["group_name"] == "g" and kwargs["weight_version"] == "5"
    assert results["receiver"][0] == [t.float().tolist() for _, t in named]


def test_send_bucket_over_pynccl_announces_then_broadcasts_each_tensor():
    # The two-env (--train-python) group: the same announcements as the torch group, then each
    # tensor broadcast from rank 0 through the PyNcclCommunicator, and a wait before returning.
    pytest.importorskip("pithtrain")
    from slime.backends.pithtrain_utils import update_weight_distributed as uwd

    calls = []

    class Engine:
        def __init__(self, index):
            self.update_weights_from_distributed = SimpleNamespace(
                remote=lambda **kwargs: calls.append(("announce", index, kwargs)) or index
            )

    group = object.__new__(uwd.PyncclGroup)
    group.comm = SimpleNamespace(broadcast=lambda tensor, src: calls.append(("broadcast", tensor, src)))
    named = [("a", torch.ones(2)), ("b", torch.zeros(3, dtype=torch.bfloat16))]
    stream = mock.Mock()
    with mock.patch.object(uwd.torch.cuda, "current_stream", return_value=stream):
        refs = uwd.send_bucket("g", group, 7, [Engine(0), Engine(1)], named)
    assert refs == [0, 1]
    assert [c[0] for c in calls] == ["announce", "announce", "broadcast", "broadcast"]
    assert calls[0][2]["names"] == ["a", "b"] and calls[0][2]["weight_version"] == "7"
    assert calls[0][2]["dtypes"] == [torch.float32, torch.bfloat16]
    assert [c[1] for c in calls[2:]] == [t for _, t in named] and {c[2] for c in calls[2:]} == {0}
    stream.synchronize.assert_called_once()


def test_rollout_side_args_drop_the_trainer_config_only_with_train_python():
    # Rollout-side actors never unpickle the PithTrain config when the trainer runs elsewhere.
    from slime.ray.utils import rollout_side_args

    cfg = object()
    args = argparse.Namespace(train_python="/t/bin/python", pithtrain=cfg, hf_checkpoint="/m")
    stripped = rollout_side_args(args)
    assert stripped is not args and stripped.pithtrain is None and stripped.hf_checkpoint == "/m"
    assert args.pithtrain is cfg
    for unchanged in (argparse.Namespace(train_python=None, pithtrain=cfg), argparse.Namespace(lr=1.0)):
        assert rollout_side_args(unchanged) is unchanged


class ResumeGuardsTest(unittest.TestCase):
    def test_publication_seed_through_startup(self):
        # Execute the production methods without importing Ray/PithTrain/CUDA.
        # Only infrastructure is mocked; attachment and learner version selection
        # remain in the executed code, so an injected zero cannot hide this bug.
        root = Path(__file__).resolve().parents[1]

        def methods(path, class_name, names, namespace, base=object):
            tree = ast.parse((root / path).read_text())
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
            cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
            cls.decorator_list = []
            cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
            for method in cls.body:
                method.decorator_list = []
            namespace["Base"] = base
            exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                         str(root / path), "exec", flags=__future__.annotations.compiler_flag), namespace)
            return namespace[class_name]

        resume_cls = methods("slime/ray/training_recovery.py", "TrainingResume", {"apply"},
                             {"copy": copy})

        def resume_plan(plan, checkpoint, version, reused):
            resume = resume_cls()
            resume.checkpoint, resume.weight_version = checkpoint, version
            return resume

        recovery = ModuleType("slime.ray.training_recovery")
        recovery.TrainingResume = resume_plan
        queue = ModuleType("slime.data.queue_data_source")
        queue.QueueDataSource = type("QueueDataSource", (), {})
        manager_cls = methods("slime/ray/rollout.py", "RolloutManager",
                              {"attach_training", "register_training_actors"},
                              {"ray": SimpleNamespace(get=lambda value: value)})

        class BaseActor:
            def init(self, args, *unused):
                self.args = args

        from slime.backends.pithtrain_utils.checkpoint_validation import validate_load, validate_start_id
        from slime.data.checkpoint import committed_resume

        runtime = {name: mock.MagicMock() for name in (
            "dist", "distributed", "init_tracking", "TrainProfiler", "setup_logging",
            "setup_torch_runtime", "setup_device_mesh", "setup_training", "min_chunks",
            "load_checkpoint", "clear_memory", "training", "precompute_fp8_param_scales",
            "skips_weight_init",
        )}
        runtime.update(Path=Path, os=SimpleNamespace(environ={"LOCAL_RANK": "0"}),
                       DualPipeV=type("DualPipeV", (), {}),
                       validate_load=validate_load, validate_start_id=validate_start_id,
                       committed_resume=committed_resume)
        # Capture the seed as the real updater constructors do.
        for name in ("UpdateWeightToTensor", "UpdateWeightFromDistributed"):
            runtime[name] = lambda args: SimpleNamespace(weight_version=args.update_weight_start_version)
        actor_cls = methods("slime/backends/pithtrain_utils/actor.py", "PithTrainRayActor",
                            {"init"}, runtime, BaseActor)

        for colocate in (False, True):
            # Retained versions below and above the learner step stay authoritative.
            for step, reused, serving_version, expected in (
                (None, False, 0, 0), (0, False, 0, 0), (3, False, 0, 3),
                (3, True, 2, 2), (3, True, 9, 9),
            ):
                with self.subTest(step=step, reused=reused, version=serving_version, colocate=colocate):
                    args = SimpleNamespace(
                        load="checkpoint", start_rollout_id=None, debug_rollout_only=False, hf_checkpoint="/hf",
                        pithtrain=SimpleNamespace(distributed=None), use_rollout_routing_replay=False,
                        colocate=colocate, offload_train=False,
                    )
                    manager = manager_cls()
                    manager.pause_rollout_admission = lambda: False
                    manager._recovery_admission_was_paused = None
                    manager.recovery = None
                    manager.serving = mock.Mock()
                    manager.serving.get_weight_version.remote.return_value = serving_version
                    manager.batch_builder = SimpleNamespace()
                    deployment = SimpleNamespace(placements={"rollout": None}, servers=[],
                                                 reused=reused, restore_plan=None, engine_lock=None)
                    with mock.patch.dict(sys.modules, {
                        "slime.data.queue_data_source": queue, "slime.ray.training_recovery": recovery,
                    }):
                        args = manager.attach_training(args, deployment).apply(args)
                        configuration = manager.register_training_actors("actor", [], args)
                    vars(args).update(configuration)
                    self.assertEqual(args.update_weight_start_version, serving_version if reused else 0)
                    runtime["find_checkpoint"] = lambda path: step
                    actor = actor_cls()
                    runtime["load_checkpoint"].reset_mock()
                    if step is None:
                        # Nothing under --load would train the random init; the backend has no other weights.
                        with self.assertRaisesRegex(FileNotFoundError, "no complete checkpoint"):
                            actor.init(args, "actor")
                        runtime["load_checkpoint"].assert_not_called()
                        continue
                    self.assertEqual(actor.init(args, "actor"), step)
                    self.assertEqual(actor.weight_updater.weight_version, expected)
                    self.assertEqual(actor.args.update_weight_start_version, expected)
                    runtime["load_checkpoint"].assert_called_with(Path("checkpoint"), step)

    def test_commit_selects_the_step_and_serving_version(self):
        # --commit-checkpoints: the actor loads the committed step even when a newer complete save
        # sits beside it, and the engines continue from the version the commit recorded.
        import json
        import tempfile

        from slime.backends.pithtrain_utils.checkpoint_validation import validate_load, validate_start_id
        from slime.data.checkpoint import LATEST_COMMIT, _batch_shape, _initial_configuration, committed_resume

        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "slime/backends/pithtrain_utils/actor.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PithTrainRayActor")
        cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
        cls.decorator_list = []
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "init"]
        cls.body[0].decorator_list = []

        class BaseActor:
            def init(self, args, *unused):
                self.args = args

        runtime = {name: mock.MagicMock() for name in (
            "dist", "distributed", "init_tracking", "TrainProfiler", "setup_logging", "setup_torch_runtime",
            "setup_device_mesh", "setup_training", "min_chunks", "load_checkpoint", "clear_memory", "training",
            "precompute_fp8_param_scales", "skips_weight_init",
        )}
        runtime.update(Base=BaseActor, Path=Path, os=SimpleNamespace(environ={"LOCAL_RANK": "0"}),
                       DualPipeV=type("DualPipeV", (), {}),
                       validate_load=validate_load, validate_start_id=validate_start_id,
                       committed_resume=committed_resume, find_checkpoint=lambda path: 5)
        for name in ("UpdateWeightToTensor", "UpdateWeightFromDistributed"):
            runtime[name] = lambda args: SimpleNamespace(weight_version=args.update_weight_start_version)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), "actor.py", "exec",
                     flags=__future__.annotations.compiler_flag), runtime)

        with tempfile.TemporaryDirectory() as scratch:
            save = Path(scratch)
            args = SimpleNamespace(
                load=str(save), save=str(save), commit_checkpoints=True, start_rollout_id=None,
                debug_rollout_only=False, pithtrain=SimpleNamespace(distributed=None),
                use_rollout_routing_replay=False, colocate=False, offload_train=False,
                update_weight_start_version=0, hf_checkpoint="/hf", prompt_data="gemm.jsonl",
            )
            state = save / "rollout" / "global_dataset_state_dict_2.pt"
            state.parent.mkdir()
            state.write_bytes(b"cursor")
            (save / LATEST_COMMIT).write_text(json.dumps({
                "version": 1, "rollout_id": 2, "step": 3, "resumable": True, "weight_version": 3,
                "files": {"rollout/global_dataset_state_dict_2.pt": {"size": 6}},
                "configuration": _initial_configuration(args), "num_rollout": 30,
                "batch_shape": _batch_shape(args),
            }))
            actor = runtime["PithTrainRayActor"]()
            self.assertEqual(actor.init(args, "actor"), 3)
            runtime["load_checkpoint"].assert_called_once_with(save, 3)
            self.assertEqual(actor.weight_updater.weight_version, 3)  # the startup sync publishes 4

    def test_meta_init_only_with_a_load(self):
        # With a checkpoint under --load the actor tells PithTrain before it builds the model, so the
        # build skips the init the load overwrites (only the full dense model can). Without one, or
        # with --no-pithtrain-meta-init, the model is built and initialized as PithTrain always has.
        from slime.backends.pithtrain_utils.checkpoint_validation import validate_load, validate_start_id
        from slime.data.checkpoint import committed_resume

        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "slime/backends/pithtrain_utils/actor.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PithTrainRayActor")
        cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
        cls.decorator_list = []
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "init"]
        cls.body[0].decorator_list = []

        class BaseActor:
            def init(self, args, *unused):
                self.args = args

        class DualPipeV:
            pass

        def run(load, step, meta_init, pipelined=False):
            calls = []
            training = SimpleNamespace(fp8=False, model=None)

            def setup_training(cfg, **kwargs):
                calls.append(("setup_training", kwargs))
                training.model = DualPipeV() if pipelined else object()

            def skips_weight_init(cfg, hf_checkpoint):
                calls.append(("skips_weight_init", hf_checkpoint))
                return not pipelined

            def load_checkpoint(path, step, **kwargs):
                calls.append(("load_checkpoint", path, step, kwargs))

            def find_checkpoint(path):
                # Known before the model is built.
                self.assertEqual(calls, [])
                return step

            runtime = {name: mock.MagicMock() for name in (
                "dist", "distributed", "init_tracking", "TrainProfiler", "setup_logging", "setup_torch_runtime",
                "setup_device_mesh", "clear_memory", "precompute_fp8_param_scales", "logger",
            )}
            runtime.update(Base=BaseActor, Path=Path, os=SimpleNamespace(environ={"LOCAL_RANK": "0"}),
                           validate_load=validate_load, validate_start_id=validate_start_id,
                           committed_resume=committed_resume, find_checkpoint=find_checkpoint,
                           setup_training=setup_training, load_checkpoint=load_checkpoint, training=training,
                           skips_weight_init=skips_weight_init, DualPipeV=DualPipeV, min_chunks=lambda pp: 4)
            for name in ("UpdateWeightToTensor", "UpdateWeightFromDistributed"):
                runtime[name] = lambda args: SimpleNamespace(weight_version=args.update_weight_start_version)
            exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(cls)], type_ignores=[])),
                         "actor.py", "exec", flags=__future__.annotations.compiler_flag), runtime)
            args = SimpleNamespace(
                load=load, start_rollout_id=None, debug_rollout_only=False, pithtrain_meta_init=meta_init,
                pithtrain=SimpleNamespace(distributed=None), use_rollout_routing_replay=False,
                colocate=False, offload_train=False, update_weight_start_version=0, hf_checkpoint="/hf",
            )
            actor = runtime["PithTrainRayActor"]()
            actor.init(args, "actor")
            return calls, actor.train_parallel_config

        calls, parallel = run("checkpoint", 0, True)
        self.assertEqual(calls, [
            ("skips_weight_init", "/hf"), ("setup_training", {}), ("load_checkpoint", Path("checkpoint"), 0, {}),
        ])
        # The full model runs its micro-batches one by one; DualPipeV rounds to its chunk count.
        self.assertEqual((parallel["vpp_size"], parallel["microbatch_group_size_per_vp_stage"]), (1, 1))
        calls, parallel = run("checkpoint", 0, True, pipelined=True)
        self.assertEqual(calls[0], ("skips_weight_init", "/hf"))
        self.assertEqual((parallel["vpp_size"], parallel["microbatch_group_size_per_vp_stage"]), (2, 4))
        for load, step, meta_init in (("checkpoint", 4, False), (None, None, True), (None, None, False)):
            expected = [("setup_training", {})]
            if step is not None:
                expected.append(("load_checkpoint", Path(load), step, {}))
            self.assertEqual(run(load, step, meta_init)[0], expected)
        # The flag defaults on, and the PithTrain parser keeps a way out.
        from slime.backends.pithtrain_utils.arguments import _add_pithtrain_arguments

        parser = _add_pithtrain_arguments(argparse.ArgumentParser())
        self.assertTrue(parser.parse_args(["--pithtrain-config", "c"]).pithtrain_meta_init)
        self.assertFalse(parser.parse_args(["--pithtrain-config", "c", "--no-pithtrain-meta-init"]).pithtrain_meta_init)

    def test_skips_weight_init_only_for_the_full_model(self):
        # setup_model leaves the full dense model uninitialized when weights are to be streamed in and
        # no checkpoint location is set; DualPipeV chunks are always initialized.
        pytest.importorskip("pithtrain")
        from slime.backends.pithtrain_utils import step

        for full, save_location, expected in ((True, None, True), (False, None, False), (True, Path("/s"), False)):
            cfg = SimpleNamespace(training=SimpleNamespace(save_location=save_location, hf_import_path=None))
            with mock.patch.object(step, "builds_full_model", lambda cfg, hf, full=full: full):
                self.assertEqual(step.skips_weight_init(cfg, "/hf"), expected)
            self.assertEqual(cfg.training.hf_import_path, Path("/hf") if expected else None)

    def test_full_model_step_runs_each_micro_batch(self):
        # The full model's step: one forward per micro-batch, backward when training, gradient sync
        # deferred to the last micro-batch when PithTrain keeps the decoder weights gathered, and
        # a refusal of packed samples, which its forward cannot separate.
        pytest.importorskip("pithtrain")
        from slime.backends.pithtrain_utils import step

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(()))
                self.syncs = []

            def forward(self, tokens):
                return tokens.float() * self.weight

            def set_reshard_after_backward(self, value):
                self.syncs.append(("reshard", value))

            def set_requires_gradient_sync(self, value):
                self.syncs.append(("sync", value))

        def objective(outputs, inputs):
            (logits,) = outputs
            return logits.sum(), logits.detach().sum()

        def microbatch(values, samples=1):
            inputs = SimpleNamespace(response_spans=[(0, 1)] * samples)
            return SimpleNamespace(model_inputs=(torch.tensor([values]),), objective_inputs=inputs)

        for defer in (False, True):
            model = Model()
            with mock.patch.object(step, "training", SimpleNamespace(defer_gradient_sync=defer)):
                outputs = step.run_microbatches(model, [microbatch([1, 2]), microbatch([3])], objective, train=True)
            self.assertEqual([float(o) for o in outputs], [3.0, 3.0])
            self.assertEqual(float(model.weight.grad), 6.0)
            expected = [("reshard", False), ("sync", False), ("reshard", True), ("sync", True)] if defer else []
            self.assertEqual(model.syncs, expected)
        model = Model()
        with mock.patch.object(step, "training", SimpleNamespace(defer_gradient_sync=True)), torch.no_grad():
            step.run_microbatches(model, [microbatch([1])], lambda o, i: (None, o[0].sum()), train=False)
        self.assertEqual((model.weight.grad, model.syncs), (None, []))
        with self.assertRaisesRegex(ValueError, "one sample per micro-batch"):
            step.run_microbatches(Model(), [microbatch([1, 2], samples=2)], objective, train=True)

    def test_start_and_cursor_guards(self):
        from types import SimpleNamespace
        from slime.backends.pithtrain_utils.checkpoint_validation import (
            requires_async_cursor, validate_async_cursor, validate_load, validate_start_id,
        )

        args = SimpleNamespace(
            train_backend="pithtrain", loss_type="policy_loss", start_rollout_id=None, load="checkpoint",
            rollout_function_path="slime.rollout.fully_async_rollout.generate_rollout_fully_async",
            data_source_path="slime.data.data_source.RolloutDataSourceWithBuffer",
        )
        validate_load(args, 0)
        validate_load(SimpleNamespace(load=None), None)  # no --load: the random init is asked for
        with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
            validate_load(args, None)
        self.assertTrue(requires_async_cursor(args))
        validate_start_id(args, 0)  # imported step zero
        args.start_rollout_id = 3
        validate_start_id(args, 3)
        with self.assertRaisesRegex(ValueError, "learner step"):
            validate_start_id(args, 2)
        state = dict(sample_offset=7, epoch_id=0, sample_index=14, sample_group_index=7,
                     consumers={"fully_async": {"ready": []}})
        validate_async_cursor(state)  # prefetched cursor need not equal learner step
        for key in state:
            invalid = dict(state)
            del invalid[key]
            with self.assertRaises(ValueError):
                validate_async_cursor(invalid)
        for field, value in (("loss_type", "sft_loss"), ("debug_train_only", True),
                             ("debug_rollout_only", True), ("load_debug_rollout_data", "dump"),
                             ("data_source_path", "custom.Source")):
            changed = SimpleNamespace(**vars(args))
            setattr(changed, field, value)
            self.assertFalse(requires_async_cursor(changed))
            validate_start_id(changed, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
