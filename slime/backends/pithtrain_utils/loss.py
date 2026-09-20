"""
The SFT objective, in the objective(model_outputs, objective_inputs) shape PithTrain expects.

Semantics match sft_loss_function in megatron_utils/loss.py: the negative log-likelihood of the
ground-truth tokens over the response segments, reduced as a per-rollout mean or as a plain token
sum according to --calculate-per-token-loss. The loss masks arrive from data.py and are applied
as per-token weights, so the -100 label convention of PithTrain is never used.

This returns the unnormalized sum over one micro-batch. DualPipeV.step only accumulates
micro-batch gradients and apply_fsdp sets the gradient divide factor to 1.0, so nothing needs
cancelling, and actor.py applies the single global divisor once after model.step returns.
"""

import argparse
from collections.abc import Callable

import torch
from torch.distributed import ProcessGroup

from slime.utils.ppo_utils import calculate_log_probs_and_entropy

from .data import SftObjectiveInputs


def get_sum_of_sample_mean(
    response_lengths: list[int],
    loss_masks: list[torch.Tensor],
    sample_denominators: torch.Tensor | None,
    calculate_per_token_loss: bool,
    cp_size: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Build the per-micro-batch reducer over a concatenated vector of length sum(response_lengths).

    When calculate_per_token_loss is false, each sample's masked values are divided by its own
    denominator first: sample_denominators holds the mask weight of the whole rollout a sample
    belongs to, so a rollout split across micro-batches still gets one denominator, and None falls
    back to the sample's own mask sum. When it is true the reduction is a plain masked sum.
    """
    if cp_size > 1:
        raise NotImplementedError(
            f"get_sum_of_sample_mean does not support context_parallel_size={cp_size}: the loss "
            f"masks would have to be sliced into the same zigzag chunks as the tokens."
        )

    if sample_denominators is None:
        sample_denominators = [mask.sum() for mask in loss_masks]

    def sum_of_sample_mean(values: torch.Tensor) -> torch.Tensor:
        return sum(
            (chunk * mask).sum() / torch.clamp_min(denominator, 1)
            for chunk, mask, denominator in zip(
                values.split(response_lengths, dim=0), loss_masks, sample_denominators, strict=True
            )
        )

    def sum_of_token(values: torch.Tensor) -> torch.Tensor:
        return sum(
            (chunk * mask).sum() for chunk, mask in zip(values.split(response_lengths, dim=0), loss_masks, strict=True)
        )

    return sum_of_token if calculate_per_token_loss else sum_of_sample_mean


def make_sft_objective(
    args: argparse.Namespace, vocab_parallel_group: ProcessGroup, cp_size: int
) -> Callable[[tuple[torch.Tensor, ...], SftObjectiveInputs], tuple[torch.Tensor, torch.Tensor]]:
    """
    Build the closure DualPipeV.step invokes once per micro-batch.

    The engine calls it as objective(model_outputs, objective_inputs) on the rank holding the final
    model outputs, pipeline rank 0 under the V shape, and expects a (loss, objective_output) pair.
    The loss is backpropagated and detached in place, so the second element is a detached copy the
    actor can still read after the step.

    vocab_parallel_group is what calculate_log_probs_and_entropy reduces the softmax denominator
    over. PithTrain never shards the vocabulary, so it holds this rank alone, never None, which
    that helper resolves to WORLD.
    """

    def objective(
        model_outputs: tuple[torch.Tensor, ...], objective_inputs: SftObjectiveInputs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        (logits,) = model_outputs
        assert logits.dim() == 3 and logits.size(0) == 1, f"expected packed [1, T, V] logits, got {logits.shape}"

        log_probs, _ = calculate_log_probs_and_entropy(
            logits.squeeze(0).contiguous(),
            objective_inputs.targets,
            vocab_parallel_group,
            with_entropy=False,
            chunk_size=args.log_probs_chunk_size,
        )
        log_probs = log_probs.squeeze(-1)

        response_log_probs = torch.cat(
            [log_probs[start : start + length] for start, length in objective_inputs.response_spans], dim=0
        )
        sum_of_sample_mean = get_sum_of_sample_mean(
            [length for _, length in objective_inputs.response_spans],
            [mask.to(dtype=response_log_probs.dtype) for mask in objective_inputs.loss_masks],
            objective_inputs.sample_denominators,
            args.calculate_per_token_loss,
            cp_size,
        )
        loss = -sum_of_sample_mean(response_log_probs)

        # An all-zero-length micro-batch reduces to the Python int 0, which DualPipeV cannot
        # backpropagate. The zero multiple makes it a tensor and keeps the autograd graph connected.
        if response_log_probs.numel() == 0:
            loss = loss + 0 * logits.sum()

        return loss, loss.detach()

    return objective
