"""
PithTrain's checkpoint load and save, without the optimizer step that no update made.

Both of them call torch's get_state_dict(model, optimizers). For an optimizer without state it runs one step with zero
gradients at learning rate zero to have tensors to describe, and leaves every state at step 1. The weights do not
change, but the first update then runs as Adam's second: its bias correction makes it about a quarter too small with
betas (0.9, 0.98), and every saved step count is one too high.
"""

from pathlib import Path

from pithtrain.contexts import training
from pithtrain.modules import checkpoint as pithtrain_checkpoint
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.state_dict import get_state_dict


def load_checkpoint(root: Path, step: int) -> None:
    """
    PithTrain's load_checkpoint. After a checkpoint without optimizer state (one converted from HuggingFace) the
    optimizers have none; from a full one they have what it holds.
    """
    pithtrain_checkpoint.load_checkpoint(root, step)
    metadata = FileSystemReader(str(Path(root, "torch-dcp", f"{step:08d}"))).read_metadata()
    if not any(key.startswith("app.optimizer.") for key in metadata.state_dict_metadata):
        for optimizer in training.optimizers:
            optimizer.state.clear()


def save_checkpoint(root: Path, step: int) -> None:
    """
    PithTrain's save_checkpoint. An optimizer that has made no update (every one so far was skipped) is saved at
    step 0 with zero moments, which continues as one without state does, and has no state afterwards either.
    """
    fresh = [optimizer for optimizer in training.optimizers if not optimizer.state]
    if fresh:
        # torch's empty step is no update: keep it from what wraps the optimizer's own step, the scheduler's counter
        # and the run's guard, which admits one step a rollout (--custom-pithtrain-before-optimizer-step-hook-path).
        wrappers = [(optimizer, optimizer.__dict__.pop("step")) for optimizer in fresh if "step" in vars(optimizer)]
        try:
            get_state_dict(training.model, training.optimizers)
        finally:
            for optimizer, wrapper in wrappers:
                optimizer.step = wrapper
        for optimizer in fresh:
            for state in optimizer.state.values():
                state["step"].zero_()
    pithtrain_checkpoint.save_checkpoint(root, step)
    for optimizer in fresh:
        optimizer.state.clear()
