"""
Run one step's micro-batches through the PithTrain model.

PithTrain builds a pipelined model as DualPipeV, which schedules the micro-batches itself and calls
the objective on the rank holding the final outputs. A dense Qwen3.5 model at pipeline_parallel_size
1 is built whole instead, sharded by the training.prepare callback of the --pithtrain-config file
with FSDP2 (pithtrain.modules.training.setup_model), and runs as a plain module: one forward and
one backward per micro-batch, as pithtrain.tasks.pretrain_lm.train_step does.
"""

from pathlib import Path

from pithtrain.contexts import training
from pithtrain.pipeline import DualPipeV, Microbatch

from .arguments import builds_full_model

__all__ = ["run_microbatches", "skips_weight_init"]


def skips_weight_init(cfg: object, hf_checkpoint: str) -> bool:
    """
    Make setup_training leave the weights uninitialized when a checkpoint load fills them, and
    return whether it will.

    Only the full model is built this way: setup_model skips its random init when weights are to be
    streamed from HuggingFace and no checkpoint location is set. The actor then loads the DCP
    checkpoint in their place, whose load plan fails on any model key the checkpoint lacks.
    DualPipeV chunks are always initialized.
    """
    training_cfg = cfg.training
    if not builds_full_model(cfg, hf_checkpoint) or training_cfg.save_location is not None:
        return False
    training_cfg.hf_import_path = Path(hf_checkpoint)
    return True


def run_microbatches(
    model: object, microbatches: list[Microbatch], objective: object, *, train: bool
) -> list[object]:
    """
    Run the objective over every micro-batch and return its second output per micro-batch.

    With train, the first output of the objective, an unnormalized loss sum, is back-propagated;
    the caller normalizes the summed gradients. Forward-only callers run under torch.no_grad.

    The full model takes one sample per micro-batch: its forward has no cu_seqlens, so a second
    packed sample would attend to the first. Trailing padding is harmless under causal attention.
    """
    if isinstance(model, DualPipeV):
        return model.step(microbatches, objective)

    outputs = []
    last = len(microbatches) - 1
    for index, microbatch in enumerate(microbatches):
        num_samples = len(microbatch.objective_inputs.response_spans)
        if num_samples != 1:
            raise ValueError(
                f"the full PithTrain model takes one sample per micro-batch, got {num_samples}: "
                f"use --micro-batch-size 1 without --use-dynamic-batch-size"
            )
        if train and training.defer_gradient_sync:
            # Decoder weights stay gathered across the step; reduce and reshard after the last.
            model.set_reshard_after_backward(index == last)
            model.set_requires_gradient_sync(index == last)
        (tokens,) = microbatch.model_inputs
        loss, output = objective((model(tokens),), microbatch.objective_inputs)
        if train:
            loss.backward()
        outputs.append(output)
    return outputs
