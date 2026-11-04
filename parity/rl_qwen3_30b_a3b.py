"""
Qwen3-30B-A3B-Base GRPO at PP=2: EP=8 on two nodes of eight H200s, EP=4 on one.

Named to --pithtrain-config as parity.rl_qwen3_30b_a3b.cfg to train on two nodes and as
parity.rl_qwen3_30b_a3b.one_node_cfg to train on the 8 GPUs of one node, colocated with the engines
or, in the asynchronous arm, next to an engine node. The Megatron arm must be given the
same lr, schedule and weight decay as flags; see parity/README.md.

sequence_length bounds one packed micro-batch, and --max-tokens-per-gpu does not by itself
guarantee that bound: first_fit_pack caps the sum of a bin, but a sample longer than the budget
lands alone in a bin of its own size, unchecked. So the bound that matters is the longest single
sample the rollout can emit, which --sglang-context-length 8704 with --sglang-allow-auto-truncate
caps at 8704, the 512-token prompt plus the 8192-token response.

Keep the engine's context and this in step. Under-stating this is the one mistake PithTrain does
not diagnose: the rotary cache is indexed without a bounds check, so it surfaces as an IndexError
inside forward_posemb rather than as a message about sequence_length.
"""

from functools import partial
from pathlib import Path

from pithtrain.contexts import training as pithtrain_training
from pithtrain.modules.training import TrainingCfg, make_constant_scheduler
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


def make_cfg(expert_parallel_size: int) -> PithTrainActorCfg:
    """
    The RL config at PP=2 and the given expert parallelism, which the training GPU count bounds.
    """
    cfg = PithTrainActorCfg()
    cfg.distributed.pipeline_parallel_size = 2
    cfg.distributed.expert_parallel_size = expert_parallel_size
    training = cfg.training
    training.model = Path("workspace/checkpoints/qwen3-30b-a3b-base/hf-import")
    training.optimizer = partial(make_adamw_optimizer, weight_decay=0.1)
    training.scheduler = make_constant_scheduler
    training.lr = 1.0e-6
    training.sequence_length = 8704
    return cfg


cfg = make_cfg(expert_parallel_size=8)
one_node_cfg = make_cfg(expert_parallel_size=4)
