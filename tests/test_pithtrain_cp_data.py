"""
CPU tests of the PithTrain backend's context-parallel micro-batches (data.py) and reducer (loss.py).

Pinned here, for cp_size 2 and 4 against the unsplit cp_size 1 micro-batch of the same sample:
  1. the ranks' positions partition the padded sequence in PithTrain's zigzag layout, and every
     rank's tokens and targets are the global ones at its positions;
  2. every response token is scored by exactly one rank, at the global position that scores it;
  3. per-rank reductions of a per-position quantity (masked sum of sample means, and the plain
     token sum) add up over the ranks to the cp_size 1 reduction, with the whole sample's
     denominator, and per-rank masks, advantages and behavior log-probs are the gathered ones.

Needs PithTrain importable (the PithTrain RL environment); skipped otherwise.
"""

import argparse
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("pithtrain")

from pithtrain.contexts import distributed  # noqa: E402
from pithtrain.operators.cp_sequence import zigzag_spans  # noqa: E402

from slime.backends.pithtrain_utils.data import bucket_length, get_microbatches  # noqa: E402
from slime.backends.pithtrain_utils.loss import get_sum_of_sample_mean  # noqa: E402


def rollout(total=101, response=37, seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(1, 1000, (total,), generator=g)
    mask = (torch.rand(response, generator=g) > 0.2).int()
    return {
        "tokens": [tokens],
        "total_lengths": [total],
        "response_lengths": [response],
        "loss_masks": [mask],
        "advantages": [torch.randn(response, generator=g)],
        "rollout_log_probs": [-torch.rand(response, generator=g)],
    }


def args(sequence_length=256):
    return argparse.Namespace(pithtrain=SimpleNamespace(training=SimpleNamespace(sequence_length=sequence_length, fp8=False)))


def build(monkeypatch, data, cp_size, cp_rank):
    monkeypatch.setattr(distributed, "cp_size", cp_size, raising=False)
    monkeypatch.setattr(distributed, "cp_rank", cp_rank, raising=False)
    (mb,) = get_microbatches(args(), data, [[0]], torch.device("cpu"))
    return mb


@pytest.mark.parametrize("cp_size", [2, 4])
@pytest.mark.parametrize("per_token", [False, True])
def test_cp_microbatches_partition_and_reduce_like_cp1(monkeypatch, cp_size, per_token):
    data = rollout()
    total, response = data["total_lengths"][0], data["response_lengths"][0]
    prompt = total - response
    reference = build(monkeypatch, data, 1, 0)
    ref_inputs = reference.objective_inputs
    # A per-position quantity standing in for log-probs: any function of the global position.
    padded = bucket_length(total, args().pithtrain.training.sequence_length, 2 * cp_size)
    per_position = torch.randn(padded, generator=torch.Generator().manual_seed(1))

    def reduce(inputs, values):
        return get_sum_of_sample_mean(
            [length for _, length in inputs.response_spans],
            [m.float() for m in inputs.loss_masks],
            inputs.sample_denominators,
            per_token,
            cp_size,
        )(values)

    start, length = ref_inputs.response_spans[0]
    expected = reduce(ref_inputs, per_position[start : start + length])

    covered = torch.zeros(padded, dtype=torch.int)
    scored = torch.zeros(response, dtype=torch.int)
    partial = torch.zeros(())
    full_tokens = torch.zeros(padded, dtype=torch.long)
    full_tokens[:total] = data["tokens"][0]
    for rank in range(cp_size):
        mb = build(monkeypatch, data, cp_size, rank)
        inputs = mb.objective_inputs
        assert mb.cu_seqlens is None
        front, back = zigzag_spans(rank, cp_size, padded)
        positions = torch.cat([torch.arange(front.start, front.stop), torch.arange(back.start, back.stop)])
        covered[positions] += 1
        assert torch.equal(mb.model_inputs[0].squeeze(0), full_tokens[positions])
        global_scoring = positions[inputs.response_positions]
        assert torch.equal(global_scoring - (prompt - 1), inputs.response_token_index)
        assert torch.equal(inputs.targets[inputs.response_positions], data["tokens"][0][global_scoring + 1])
        scored[inputs.response_token_index] += 1
        index = inputs.response_token_index
        assert torch.equal(inputs.loss_masks[0], data["loss_masks"][0][index])
        assert torch.equal(inputs.advantages, data["advantages"][0][index])
        assert torch.equal(inputs.rollout_log_probs, data["rollout_log_probs"][0][index])
        assert torch.equal(inputs.sample_denominators, data["loss_masks"][0].sum().reshape(1).float())
        partial = partial + reduce(inputs, per_position[global_scoring])
    assert torch.equal(covered, torch.ones(padded, dtype=torch.int))
    assert torch.equal(scored, torch.ones(response, dtype=torch.int))
    torch.testing.assert_close(partial, expected, rtol=1e-6, atol=1e-6)


def test_cp_microbatch_rejects_packing_and_overlong(monkeypatch):
    data = rollout()
    data2 = {k: v + v for k, v in data.items()}
    monkeypatch.setattr(distributed, "cp_size", 2, raising=False)
    monkeypatch.setattr(distributed, "cp_rank", 0, raising=False)
    with pytest.raises(AssertionError, match="one sample per micro-batch"):
        get_microbatches(args(), data2, [[0, 1]], torch.device("cpu"))
    with pytest.raises(AssertionError, match="sequence_length"):
        get_microbatches(args(sequence_length=64), data, [[0]], torch.device("cpu"))
