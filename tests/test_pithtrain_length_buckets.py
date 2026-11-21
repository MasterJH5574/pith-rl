"""
CPU tests of the length buckets the PithTrain backend pads micro-batches up to (data.py): few
enough to bound PithTrain's compiled training graphs, each holding its lengths with bounded
padding, and the padding of a packed micro-batch is one trailing document that scores nothing.

Needs PithTrain importable (the PithTrain RL environment); skipped otherwise.
"""

import argparse
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("pithtrain")

from slime.backends.pithtrain_utils.data import bucket_length, get_microbatches, length_buckets  # noqa: E402


@pytest.mark.parametrize("sequence_length", [4096, 32768, 65536, 100000])
@pytest.mark.parametrize("unit", [1, 4, 16])
def test_buckets_are_few_and_pad_boundedly(sequence_length, unit):
    buckets = length_buckets(sequence_length, unit)
    assert len(buckets) <= 16
    assert all(size % unit == 0 and 0 < size <= sequence_length for size in buckets)
    assert buckets[-1] == sequence_length // unit * unit
    for n in range(1, buckets[-1] + 1, 7):
        padded = bucket_length(n, sequence_length, unit)
        assert padded in buckets and padded >= n
        # 4 buckets per octave above sequence_length / 8, steps of sequence_length / 32 below.
        assert padded - n <= max(0.19 * n, sequence_length / 32) + unit


def test_packed_microbatch_pads_with_one_unscored_document():
    g = torch.Generator().manual_seed(0)
    lengths, responses = [70, 101], [30, 41]
    data = {
        "tokens": [torch.randint(1, 1000, (n,), generator=g) for n in lengths],
        "total_lengths": lengths,
        "response_lengths": responses,
        "loss_masks": [torch.ones(r, dtype=torch.int) for r in responses],
    }
    args = argparse.Namespace(pithtrain=SimpleNamespace(training=SimpleNamespace(sequence_length=1024, fp8=False)))
    (mb,) = get_microbatches(args, data, [[0, 1]], torch.device("cpu"))
    padded = bucket_length(sum(lengths), 1024, 1)
    assert padded > sum(lengths)
    tokens = mb.model_inputs[0].squeeze(0)
    assert tokens.shape == (padded,)
    assert torch.equal(tokens[: sum(lengths)], torch.cat(data["tokens"]))
    assert not tokens[sum(lengths) :].any()
    assert mb.cu_seqlens.tolist() == [0, 70, 171, padded]
    inputs = mb.objective_inputs
    assert inputs.targets.shape == (padded,) and not inputs.targets[sum(lengths) - 1 :].any()
    assert inputs.response_spans == [(70 - 30 - 1, 30), (70 + 101 - 41 - 1, 41)]
