"""
Build PithTrain micro-batches from the rollout data of one DP rank.

Each micro-batch is one packed (1, T) row: the samples build_dp_schedule assigned to it,
concatenated along T and padded up to a length bucket by one more document that nothing scores,
with cu_seqlens holding the int32 offsets [0, ..., T]. Under FP8 training every bucket is a
multiple of 128 tokens (see padded_num_tokens). The loss masks pass through unchanged and loss.py
applies them, so no label is set to -100.

Under context parallelism (cp_size > 1) PithTrain takes one unpacked sequence per micro-batch
(cu_seqlens None) and each rank holds its two zigzag blocks of it. The sequence is padded to a
length bucket (a multiple of 2 * cp_size), every rank gets its blocks' tokens and targets, and
the response fields (masks, advantages, behavior log-probs) are gathered to the response tokens
this rank's positions score. Per-sample denominators stay those of the whole sample, so the per-rank partial
losses add up over the cp group (FSDP sums the gradients) to the unsplit loss.
"""

import argparse
import math
from dataclasses import dataclass

import torch
from pithtrain.pipeline import Microbatch

from slime.utils.types import RolloutBatch


@dataclass(frozen=True)
class ObjectiveInputs:
    """
    The inputs the objective needs for one packed micro-batch.

    The pipeline passes them to the objective on the rank that holds the final model outputs.
    advantages and rollout_log_probs are set under RL and are None under SFT.

    Attributes:
        targets: int64, the next token at every packed position, so logits[t] is scored against
            targets[t]. The last position of each sample holds 0 and is never scored.
        response_spans: one (start, length) per sample, the packed positions whose logits score
            that sample's response.
        loss_masks: one mask per sample, with one element per response token.
        sample_denominators: the per-sample loss denominators from rollout_mask_sums, or None to
            use each sample's own mask sum.
        advantages: the per-token advantages of every response, concatenated in response_spans
            order.
        rollout_log_probs: SGLang's per-token log-probs, concatenated in response_spans order.
            They are the old log-probs under --use-rollout-logprobs, and otherwise feed only the
            train_rollout_logprob_abs_diff metric.
    """

    targets: torch.Tensor
    response_spans: list[tuple[int, int]]
    loss_masks: list[torch.Tensor]
    sample_denominators: torch.Tensor | None
    advantages: torch.Tensor | None = None
    rollout_log_probs: torch.Tensor | None = None
    response_positions: torch.Tensor | None = None
    """
    Under context parallelism: the local positions whose logits score a response token of the
    micro-batch's one sample, in increasing order. None without context parallelism, where
    response_spans says the same.
    """
    response_token_index: torch.Tensor | None = None
    """
    Under context parallelism: the index into the sample's response of each response_positions
    entry, so per-rank values can be put back in response order.
    """

    def num_loss_tokens(self) -> torch.Tensor:
        """
        The number of loss tokens in this micro-batch, counting at least one per sample. Under
        context parallelism the count is this rank's share, without the per-sample floor, so the
        sum over the cp group is the sample's mask weight.
        """
        if self.response_positions is not None:
            return sum(mask.sum() for mask in self.loss_masks)
        return sum(torch.clamp_min(mask.sum(), 1) for mask in self.loss_masks)


LENGTH_BUCKETS_PER_OCTAVE = 4
LENGTH_BUCKET_OCTAVES = 3
LENGTH_BUCKETS_BELOW = 4
"""Steps of the bottom octave's floor: sequence_length / 32."""


def length_buckets(sequence_length: int, unit: int) -> list[int]:
    """
    The token counts micro-batches are padded up to, in increasing order, each a multiple of unit
    within sequence_length: 4 per octave over the top 3 octaves (at most 19% padding there), then
    every sequence_length / 32 below (at most that much padding).

    PithTrain's compiled decoder stages keep the token count symbolic in forward-only steps, but
    AOTAutograd's backward compile specializes their training graphs to it (it restrides saved
    activations to the forward's concrete strides). Every new length would compile a graph per
    layer variant, and RL sees new lengths every step. With at most 16 buckets, forward_stage1
    holds at most variants x (16 training + 2 forward-only) graphs: 54 for the dense Qwen3.5
    layers under CP (3 variants), below torch._dynamo's recompile_limit of 64.
    """
    cap = sequence_length // unit * unit
    top = LENGTH_BUCKETS_PER_OCTAVE * LENGTH_BUCKET_OCTAVES
    sizes = [cap * 2 ** (-j / LENGTH_BUCKETS_PER_OCTAVE) for j in range(top + 1)]
    bottom = cap / 2**LENGTH_BUCKET_OCTAVES
    sizes += [bottom * i / LENGTH_BUCKETS_BELOW for i in range(1, LENGTH_BUCKETS_BELOW)]
    return sorted({min(cap, -(-math.ceil(size) // unit) * unit) for size in sizes if size > 0})


def bucket_length(num_tokens: int, sequence_length: int, unit: int) -> int:
    """
    The smallest length bucket that holds num_tokens, or num_tokens rounded up to unit when it
    exceeds every bucket (the callers then reject it against sequence_length).
    """
    for size in length_buckets(sequence_length, unit):
        if size >= num_tokens:
            return size
    return -(-num_tokens // unit) * unit


def padded_num_tokens(args: argparse.Namespace, num_tokens: int) -> int:
    """
    The tokens of a packed micro-batch of num_tokens once padded: its length bucket. FP8 training
    takes buckets that are multiples of 128: the weight gradient of an FP8 linear contracts over
    the tokens, in a DeepGEMM GEMM that requires it.
    """
    unit = 128 if args.pithtrain.training.fp8 else 1
    return bucket_length(num_tokens, args.pithtrain.training.sequence_length, unit)


def _build_microbatch(
    args: argparse.Namespace, rollout_data: RolloutBatch, indices: list[int], device: torch.device
) -> Microbatch:
    tokens = [rollout_data["tokens"][i] for i in indices]
    total_lengths = [int(rollout_data["total_lengths"][i]) for i in indices]
    response_lengths = [int(rollout_data["response_lengths"][i]) for i in indices]
    loss_masks = [rollout_data["loss_masks"][i] for i in indices]

    offsets = [0]
    for token_ids in tokens:
        offsets.append(offsets[-1] + token_ids.size(0))
    num_tokens = offsets[-1]
    num_padded = padded_num_tokens(args, num_tokens)

    # PithTrain's rotary cache holds sequence_length positions and is indexed without a bounds check.
    max_tokens = args.pithtrain.training.sequence_length
    assert num_padded <= max_tokens, (
        f"packed micro-batch holds {num_padded} tokens, above training.sequence_length "
        f"({max_tokens}). Raise it in the --pithtrain-config file, or lower --max-tokens-per-gpu "
        f"so slime packs smaller micro-batches. Sample lengths here: {total_lengths}."
    )

    targets = torch.zeros(num_padded, dtype=torch.long, device=device)
    response_spans: list[tuple[int, int]] = []
    for offset, token_ids, total_length, response_length in zip(
        offsets[:-1], tokens, total_lengths, response_lengths, strict=True
    ):
        assert token_ids.size(0) == total_length, f"{token_ids.size(0)=} != {total_length=}"
        prompt_length = total_length - response_length
        assert prompt_length >= 1, (
            f"sample has {prompt_length} prompt tokens ({total_length=}, {response_length=}); the "
            f"first response token is scored by the logits of the token before it, which would "
            f"fall into the previous document of this packed micro-batch."
        )
        targets[offset : offset + total_length - 1] = token_ids[1:total_length]
        response_spans.append((offset + prompt_length - 1, response_length))

    sample_denominators = None
    if "rollout_mask_sums" in rollout_data:
        sample_denominators = rollout_data["rollout_mask_sums"][indices]

    input_ids = torch.cat(tokens)
    if num_padded > num_tokens:
        # Padded up to the length bucket by one more document, so it attends to no sample; no
        # response span scores it.
        input_ids = torch.cat([input_ids, input_ids.new_zeros(num_padded - num_tokens)])
        offsets.append(num_padded)

    return Microbatch(
        model_inputs=(input_ids.unsqueeze(0),),
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        objective_inputs=ObjectiveInputs(
            targets=targets,
            response_spans=response_spans,
            loss_masks=loss_masks,
            sample_denominators=sample_denominators,
            advantages=_concat_response_field(rollout_data, "advantages", indices),
            rollout_log_probs=_concat_response_field(rollout_data, "rollout_log_probs", indices),
        ),
    )


def _build_cp_microbatch(
    args: argparse.Namespace, rollout_data: RolloutBatch, indices: list[int], device: torch.device
) -> Microbatch:
    from pithtrain.contexts import distributed
    from pithtrain.operators.cp_sequence import zigzag_spans

    cp_size, cp_rank = distributed.cp_size, distributed.cp_rank
    assert len(indices) == 1, (
        f"context parallelism takes one sample per micro-batch (PithTrain has no packed CP "
        f"attention), got {len(indices)}; use --micro-batch-size 1 without dynamic batching"
    )
    (i,) = indices
    token_ids = rollout_data["tokens"][i]
    total_length = int(rollout_data["total_lengths"][i])
    response_length = int(rollout_data["response_lengths"][i])
    mask = rollout_data["loss_masks"][i]
    assert token_ids.size(0) == total_length, f"{token_ids.size(0)=} != {total_length=}"
    prompt_length = total_length - response_length
    assert prompt_length >= 1, f"sample has {prompt_length} prompt tokens"

    unit = 2 * cp_size
    max_tokens = args.pithtrain.training.sequence_length
    padded = bucket_length(total_length, max_tokens, unit)
    assert padded <= max_tokens, (
        f"sample of {total_length} tokens pads to {padded}, above training.sequence_length ({max_tokens})"
    )
    tokens = torch.zeros(padded, dtype=torch.long, device=device)
    tokens[:total_length] = token_ids
    targets = torch.zeros(padded, dtype=torch.long, device=device)
    targets[: total_length - 1] = token_ids[1:total_length]

    front, back = zigzag_spans(cp_rank, cp_size, padded)
    positions = torch.cat(
        [torch.arange(front.start, front.stop, device=device), torch.arange(back.start, back.stop, device=device)]
    )
    # Global position p scores response token j = p - (prompt_length - 1).
    token_index = positions - (prompt_length - 1)
    scored = (token_index >= 0) & (token_index < response_length)
    response_positions = scored.nonzero().squeeze(-1)
    response_token_index = token_index[scored]

    if "rollout_mask_sums" in rollout_data:
        denominators = rollout_data["rollout_mask_sums"][indices]
    else:
        denominators = mask.sum().reshape(1).to(dtype=torch.float32)

    def gather(key):
        if key not in rollout_data:
            return None
        return rollout_data[key][i].to(device=device)[response_token_index]

    return Microbatch(
        model_inputs=(tokens[positions].unsqueeze(0),),
        cu_seqlens=None,
        objective_inputs=ObjectiveInputs(
            targets=targets[positions],
            response_spans=[(0, int(response_positions.numel()))],
            loss_masks=[mask.to(device=device)[response_token_index]],
            sample_denominators=denominators,
            advantages=gather("advantages"),
            rollout_log_probs=gather("rollout_log_probs"),
            response_positions=response_positions,
            response_token_index=response_token_index,
        ),
    )


def _concat_response_field(rollout_data: RolloutBatch, key: str, indices: list[int]) -> torch.Tensor | None:
    """
    Concatenate a per-response-token field over the samples of one micro-batch, in response_spans
    order. Return None if the rollout data has no such field.
    """
    if key not in rollout_data:
        return None
    return torch.cat([rollout_data[key][i] for i in indices], dim=0)


def get_microbatches(
    args: argparse.Namespace,
    rollout_data: RolloutBatch,
    micro_batch_indices: list[list[int]],
    device: torch.device,
) -> list[Microbatch]:
    """
    Build the micro-batches of one training step, in the order slime scheduled them.

    micro_batch_indices holds one list of local sample indices per micro-batch. build_dp_schedule
    makes their count a multiple of pithtrain.pipeline.min_chunks.
    """
    from pithtrain.contexts import distributed

    # cp_size is unset until setup_distributed runs (CPU tools and tests): no context parallelism.
    build = _build_cp_microbatch if getattr(distributed, "cp_size", 1) > 1 else _build_microbatch
    return [build(args, rollout_data, indices, device) for indices in micro_batch_indices]
