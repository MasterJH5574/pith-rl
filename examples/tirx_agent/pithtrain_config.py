"""
Qwen3.8-27B (dense) TIRx RL on PithTrain: pp1 x cp8 over the eight H200s of one node.

Named to --pithtrain-config as examples.tirx_agent.pithtrain_config.cfg. The trainer takes all eight
GPUs of one node and the SGLang engines run on another node. FSDP shards over dp x cp = 8, and
setup_model selects DenseZero3DualPipeV for this dense model, so each layer's weights are gathered
per use and its gradients reduce-scattered per micro-batch. There is no activation recompute.
Context parallelism needs one sample per micro-batch (--micro-batch-size 1); slime's PithTrain
backend splits each sequence into the zigzag blocks every rank holds.

Measured on 8 H200s with random weights, at 32k tokens (4k per GPU), one micro-batch:
112.6 GiB peak, 1.96 s per sequence (pith-train ruihang/qwen38-dense-zero3, validation/
dense_zero3_sweep.py).

Optimizer settings mirror setup/tirx-b200/rl/run_one_step.sh (the Megatron arm): Adam lr 1e-6,
constant schedule, weight decay 0, betas (0.9, 0.98). sequence_length covers the longest single
sample, --rollout-max-context-len 32768, padded to a multiple of 2 x cp_size.
"""

from pathlib import Path

from pithtrain.contexts import training as pithtrain_training
from pithtrain.modules.training import TrainingCfg, make_constant_scheduler
from torch.optim import AdamW, Optimizer

from slime.backends.pithtrain_utils.config import PithTrainActorCfg

MODEL = Path("/mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/models/Qwen3.8-27B")


def make_adam_optimizer(cfg: TrainingCfg) -> tuple[Optimizer, ...]:
    """
    Adam without weight decay, with Megatron's betas for this run.
    """
    params = [p for p in pithtrain_training.model.parameters() if p.requires_grad]
    return (AdamW(params, lr=cfg.lr, betas=(0.9, 0.98), weight_decay=0.0),)


def make_cfg() -> PithTrainActorCfg:
    cfg = PithTrainActorCfg()
    cfg.distributed.pipeline_parallel_size = 1
    cfg.distributed.context_parallel_size = 8
    training = cfg.training
    training.model = MODEL
    training.optimizer = make_adam_optimizer
    training.scheduler = make_constant_scheduler
    training.lr = 1.0e-6
    training.sequence_length = 32768
    return cfg


cfg = make_cfg()
