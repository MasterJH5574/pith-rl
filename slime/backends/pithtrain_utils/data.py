"""
Turn the slime rollout data of one DP rank into PithTrain Microbatch objects.

build_dp_schedule has already chosen which samples land in which micro-batch, so all that is left
is the layout PithTrain expects: one packed (1, T) row per micro-batch, documents concatenated
along T, and cu_seqlens the int32 offsets [0, ..., T]. There is no padding.

PithTrain masks with -100 in the labels, while slime carries an explicit loss_masks list. The
masks pass through here untouched and loss.py applies them, so nothing writes -100.
"""

import argparse
from dataclasses import dataclass

import torch
from pithtrain.pipeline import Microbatch

from slime.utils.types import RolloutBatch


@dataclass(frozen=True)
class SftObjectiveInputs:
    """
    Everything the SFT objective needs for one packed micro-batch.

    Rides on Microbatch.objective_inputs, which the pipeline hands to the objective on the rank
    holding the final model outputs.

    Attributes:
        targets: int64, the next token at every packed position, so logits[t] is scored
            against targets[t]. The last position of a document holds 0 and is never selected.
        response_spans: one (start, length) per sample, the packed positions whose logits score
            that sample's response.
        loss_masks: the slime response masks, one tensor per sample holding one element per
            response token of that sample.
        sample_denominators: per-sample loss denominator from rollout_mask_sums, or None to fall
            back to the sample's own mask sum.
    """

    targets: torch.Tensor
    response_spans: list[tuple[int, int]]
    loss_masks: list[torch.Tensor]
    sample_denominators: torch.Tensor | None

    def num_loss_tokens(self) -> torch.Tensor:
        """
        Per-token-loss denominator contribution of this micro-batch.
        """
        return sum(torch.clamp_min(mask.sum(), 1) for mask in self.loss_masks)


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

    # PithTrain sizes its rotary cache from sequence_length and indexes it without a bounds
    # check, so an over-long micro-batch would surface as an IndexError inside forward_posemb.
    max_tokens = args.pithtrain.training.sequence_length
    assert num_tokens <= max_tokens, (
        f"packed micro-batch holds {num_tokens} tokens, above training.sequence_length "
        f"({max_tokens}). Raise it in the --pithtrain-config file, or lower --max-tokens-per-gpu "
        f"so slime packs smaller micro-batches. Sample lengths here: {total_lengths}."
    )

    targets = torch.zeros(num_tokens, dtype=torch.long, device=device)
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

    return Microbatch(
        model_inputs=(torch.cat(tokens).unsqueeze(0),),
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        objective_inputs=SftObjectiveInputs(
            targets=targets,
            response_spans=response_spans,
            loss_masks=loss_masks,
            sample_denominators=sample_denominators,
        ),
    )


def get_microbatches(
    args: argparse.Namespace,
    rollout_data: RolloutBatch,
    micro_batch_indices: list[list[int]],
    device: torch.device,
) -> list[Microbatch]:
    """
    Build the micro-batches for one training step, in the order slime scheduled them.

    micro_batch_indices is one list of local sample indices per micro-batch, already aligned by
    build_dp_schedule to a multiple of pithtrain.pipeline.min_chunks.
    """
    return [_build_microbatch(args, rollout_data, indices, device) for indices in micro_batch_indices]
