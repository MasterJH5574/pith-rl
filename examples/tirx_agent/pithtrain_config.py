"""
Qwen3.8-27B (dense) TIRx RL on PithTrain: pp1 x cp8 over the eight H200s of one node.

Named to --pithtrain-config as examples.tirx_agent.pithtrain_config.cfg; the model directory comes
from --hf-checkpoint. The trainer takes all eight GPUs of one node and the SGLang engines run on
another node.

At pipeline_parallel_size 1 PithTrain builds the dense model whole and shards it through
training.prepare with FSDP2 over all eight ranks (dp x cp = 8). prepare is the one of PithTrain's
27B benchmark recipe (benchmarks/end2end/qwen3.5-27b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1),
used as it is: selective activation checkpointing of the first 52 decoder layers and of the MLPs
of the last 12, and ZeRO-3 sharding two decoder layers at a time. Context parallelism needs one
sample per micro-batch (--micro-batch-size 1); slime's PithTrain backend splits each sequence into
the zigzag blocks every rank holds, so a rank sees at most sequence_length / 8 = 4k tokens.

Optimizer settings mirror setup/tirx-b200/rl/run_one_step.sh (the Megatron arm): Adam lr 1e-6,
constant schedule, weight decay 0, betas (0.9, 0.98). sequence_length covers the longest single
sample: async_steps.SEQUENCE_LENGTH, which the RL config's context_tokens must equal
(async_steps.require_training_context).
"""

import runpy
from pathlib import Path

import pithtrain
from pithtrain.contexts import training as pithtrain_training
from pithtrain.modules.training import TrainingCfg, make_constant_scheduler
from torch.optim import AdamW, Optimizer

from examples.tirx_agent.async_steps import SEQUENCE_LENGTH
from slime.backends.pithtrain_utils.config import PithTrainActorCfg

RECIPE = "benchmarks/end2end/qwen3.5-27b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1/script.py"
"""
PithTrain's 27B benchmark recipe, relative to the PithTrain checkout, whose prepare shards the model.
"""


def prepare(model) -> None:
    """
    Shard the model with the recipe's prepare. Defined here, not taken from the recipe's run_path
    namespace, so that slime's arguments, which carry this config to the Ray actors, pickle it by
    reference.
    """
    runpy.run_path(str(Path(pithtrain.__file__).parents[1] / RECIPE))["prepare"](model)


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
    training.optimizer = make_adam_optimizer
    training.scheduler = make_constant_scheduler
    training.prepare = prepare
    training.lr = 1.0e-6
    training.sequence_length = SEQUENCE_LENGTH
    return cfg


cfg = make_cfg()
