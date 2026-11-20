"""
CPU tests of slime's rollout correction (--use-tis with the MIS function) in the PithTrain policy
objective, against slime's own compute_mis_weights and policy_loss_function semantics:

  1. pg_loss is the MIS-weighted per-token loss reduced over the rejection-modified masks with the
     original per-sample denominators; pg_clipfrac, ppo_kl and entropy use the same rebuilt
     reducer; ois and the mis_* metrics use the original masks;
  2. the context-parallel path (whole responses reassembled over the cp group, here one rank with
     every token) gives the same loss and metrics as the unsplit path;
  3. with TIS on, a token outside [0.5, 2] stops contributing, and the in-band tokens are weighted
     by slime's truncated, batch-normalized weights; with TIS off the objective is unchanged.

Needs PithTrain importable (the PithTrain RL environment); skipped otherwise.
"""

import argparse
import dataclasses
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import yaml

pytest.importorskip("pithtrain")

from pithtrain.contexts import distributed  # noqa: E402
from pithtrain.operators.log_prob import reference_log_prob  # noqa: E402

import slime.backends.pithtrain_utils.loss as loss_module  # noqa: E402
from examples.train_infer_mismatch_helper.mis import compute_mis_weights  # noqa: E402
from slime.backends.pithtrain_utils.data import ObjectiveInputs  # noqa: E402
from slime.utils.ppo_utils import compute_policy_loss  # noqa: E402

MIS = "examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp"
MIS_YAML = Path(__file__).resolve().parents[1] / "examples/train_infer_mismatch_helper/mis.yaml"


@pytest.fixture
def group(monkeypatch):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    monkeypatch.setattr(distributed, "cp_group", dist.group.WORLD, raising=False)
    monkeypatch.setattr(distributed, "cp_size", 1, raising=False)
    yield dist.group.WORLD
    dist.destroy_process_group()


def make_args(use_tis):
    args = argparse.Namespace(
        rollout_temperature=1.0, log_probs_chunk_size=16, entropy_coef=0.0, use_rollout_logprobs=False,
        eps_clip=0.2, eps_clip_high=0.2, eps_clip_c=None, calculate_per_token_loss=False,
        use_tis=use_tis, custom_tis_function_path=MIS if use_tis else None)
    for key, value in yaml.safe_load(MIS_YAML.read_text()).items():
        setattr(args, key, value)
    args.use_tis = use_tis
    return args


def sample(extreme=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    T, V, prompt = 40, 32, 9
    response = T - prompt
    logits = torch.randn(1, T, V, generator=g, dtype=torch.float64)
    targets = torch.randint(0, V, (T,), generator=g)
    mask = (torch.rand(response, generator=g) > 0.2).float()
    logp = torch.log_softmax(logits[0], -1).gather(-1, targets[:, None]).squeeze(-1)[prompt - 1:prompt - 1 + response]
    rollout = logp + 0.05 * torch.randn(response, generator=g, dtype=torch.float64)
    if extreme:
        rollout[3] = logp[3] + 2.0  # ratio e^-2: outside [0.5, 2], rejected by MIS
        mask[3] = 1.0
    inputs = ObjectiveInputs(
        targets=targets, response_spans=[(prompt - 1, response)], loss_masks=[mask],
        sample_denominators=mask.sum().reshape(1), advantages=torch.randn(response, generator=g, dtype=torch.float64),
        rollout_log_probs=rollout)
    return logits, inputs


def as_cp(inputs):
    """The same micro-batch through the context-parallel path, one rank holding every token."""
    (start, length), = inputs.response_spans
    return dataclasses.replace(inputs, response_spans=[(0, length)],
                               response_positions=torch.arange(start, start + length),
                               response_token_index=torch.arange(length))


def run(args, group, logits, inputs, monkeypatch):
    monkeypatch.setattr("pithtrain.operators.log_prob.log_prob_inplace", reference_log_prob)
    objective = loss_module.make_policy_objective(args, group, 1)
    loss, metrics = objective((logits.clone().requires_grad_(),), inputs)
    return loss, metrics


def expected_pg_loss(args, logits, inputs):
    (start, length), = inputs.response_spans
    logp = torch.log_softmax(logits[0], -1).gather(-1, inputs.targets[:, None]).squeeze(-1)[start:start + length]
    old = logp.detach()
    pg, _ = compute_policy_loss(old - logp, inputs.advantages, args.eps_clip, args.eps_clip_high, eps_clip_c=None)
    if not args.use_tis:
        return (pg * inputs.loss_masks[0]).sum() / inputs.sample_denominators[0]
    weights, modified, _ = compute_mis_weights(
        args, train_log_probs=[old], rollout_log_probs=[inputs.rollout_log_probs], loss_masks=[inputs.loss_masks[0]])
    return (pg * weights[0] * modified[0]).sum() / inputs.sample_denominators[0]


@pytest.mark.parametrize("extreme", [False, True])
@pytest.mark.parametrize("use_tis", [False, True])
def test_policy_objective_applies_slime_mis_like_megatron(group, monkeypatch, extreme, use_tis):
    args = make_args(use_tis)
    logits, inputs = sample(extreme)
    loss, metrics = run(args, group, logits, inputs, monkeypatch)
    # The MIS function sees fp32 log-probs, as on Megatron.
    torch.testing.assert_close(loss.double(), expected_pg_loss(args, logits, inputs).double(), rtol=1e-5, atol=1e-7)
    if use_tis:
        assert "ois" in metrics and any(key.startswith("mis_") for key in metrics)
    else:
        assert "ois" not in metrics and not any(key.startswith("mis_") for key in metrics)


@pytest.mark.parametrize("extreme", [False, True])
def test_context_parallel_path_matches_unsplit(group, monkeypatch, extreme):
    args = make_args(True)
    logits, inputs = sample(extreme, seed=3)
    loss, metrics = run(args, group, logits, inputs, monkeypatch)
    cp_loss, cp_metrics = run(args, group, logits, as_cp(inputs), monkeypatch)
    # The unsplit path scores with slime's fp32 log-softmax, the cp path with the fused kernel's
    # reference here: compare in fp64 at fp32 tolerance.
    torch.testing.assert_close(cp_loss.double(), loss.double(), rtol=1e-5, atol=1e-7)
    assert cp_metrics.keys() == metrics.keys()
    for key in metrics:
        torch.testing.assert_close(cp_metrics[key].double(), metrics[key].double(), rtol=1e-5, atol=1e-6)


def test_rejected_token_stops_contributing(group, monkeypatch):
    """With TIS on, perturbing the advantage of the rejected token changes nothing."""
    args = make_args(True)
    logits, inputs = sample(extreme=True, seed=5)
    loss, _ = run(args, group, logits, inputs, monkeypatch)
    advantages = inputs.advantages.clone()
    advantages[3] += 100.0
    moved, _ = run(args, group, logits, dataclasses.replace(inputs, advantages=advantages), monkeypatch)
    torch.testing.assert_close(moved.double(), loss.double(), rtol=1e-6, atol=1e-9)
    off, _ = run(make_args(False), group, logits, dataclasses.replace(inputs, advantages=advantages), monkeypatch)
    assert not torch.allclose(off, loss)
