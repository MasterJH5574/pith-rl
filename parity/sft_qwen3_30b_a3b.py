"""
Qwen3-30B-A3B-Base SFT on two nodes of eight H200s, at PP=2 and EP=8.

Named to --pithtrain-config as parity.sft_qwen3_30b_a3b.cfg. The Megatron arm must be given the
same lr, schedule and weight decay as flags; see parity/README.md.
"""

from functools import partial
from pathlib import Path

from pithtrain.contexts import training as pithtrain_training
from pithtrain.modules.training import TrainingCfg, make_wsd_scheduler
from torch.optim import AdamW, Optimizer

from slime.backends.pithtrain_utils.config import PithTrainActorCfg


def make_adamw_optimizer(cfg: TrainingCfg, *, weight_decay: float) -> tuple[Optimizer, ...]:
    """
    AdamW with no weight decay on the norms, as Megatron does.
    """
    params = [p for p in pithtrain_training.model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0},
    ]
    return (AdamW(groups, lr=cfg.lr),)


cfg = PithTrainActorCfg()

distributed = cfg.distributed
distributed.pipeline_parallel_size = 2
distributed.expert_parallel_size = 8

training = cfg.training
training.model = Path("workspace/checkpoints/qwen3-30b-a3b-base/hf-import")
training.optimizer = partial(make_adamw_optimizer, weight_decay=0.1)
training.scheduler = partial(make_wsd_scheduler, warmup_ratio=0.1, decay_ratio=0.9, final_lr=1.0e-6)
training.lr = 1.0e-5
training.sequence_length = 8192
