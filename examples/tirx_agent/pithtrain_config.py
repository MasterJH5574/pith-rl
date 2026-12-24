"""
Qwen3.8-27B (dense) TIRx RL on PithTrain: pp1 x cp8 over the eight H200s of one node.

Named to --pithtrain-config as examples.tirx_agent.pithtrain_config.cfg; the model directory comes
from --hf-checkpoint. The trainer takes all eight GPUs of one node and the SGLang engines run on
another node.

At pipeline_parallel_size 1 PithTrain builds the dense model whole and shards it through
training.prepare with FSDP2 over all eight ranks (dp x cp = 8), two decoder layers at a time (ZeRO-3), as
PithTrain's 27B benchmark recipe does (benchmarks/end2end/qwen3.5-27b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1).
Context parallelism needs one sample per micro-batch (--micro-batch-size 1); slime's PithTrain backend
splits each sequence into the zigzag blocks every rank holds, so a rank sees at most sequence_length / 8
tokens.

Optimizer: Adam lr 1e-6, constant schedule, weight decay 0, betas (0.9, 0.98). sequence_length covers the
longest single sample: it is context_tokens of the RL config (TIRX_RL_CONFIG, async_steps.training_context),
like the rollout's --rollout-max-context-len.

TIRX_PITHTRAIN_RECOMPUTE picks the activation checkpointing of every decoder layer: cp-attn by default,
which the 128K runs used, or "recipe" for the benchmark recipe's own prepare, which does not fit at 128K.
Under context parallelism attention and Gated DeltaNet run pithtrain::zigzag_ring_fwd and
pithtrain::gated_delta_rule_fwd, not the cp-1 kernels the recipe's saved-op list names, so the recipe
recomputes them at cp 8. Measured on one node at cp 8 (training only, s/Mtok and peak GB per GPU):
  recipe   the recipe's prepare                      32K 68.0, 90   64K 67.7, 119
  cp-all   save matmuls, ring attention and GDN      32K 64.3, 88   64K 64.5, 115
  cp-core  save ring attention and GDN               32K 71.2, 69   128K 82.6, 94
  cp-attn  save ring attention                       128K 83.8, 80  256K 110.9, 102
  full     save nothing                              128K 89.3, 77  256K 121.4, 96
"""

import os
import runpy
from itertools import batched
from pathlib import Path

import pithtrain
from pithtrain.contexts import training as pithtrain_training
from pithtrain.modules.training import TrainingCfg, make_constant_scheduler
from torch.optim import AdamW, Optimizer

from examples.tirx_agent.async_steps import training_context
from slime.backends.pithtrain_utils.config import PithTrainActorCfg

RECIPE = "benchmarks/end2end/qwen3.5-27b-seq4096-bf16/h200-1n8g/pp1-dp8-cp1-ep1/script.py"
"""
PithTrain's 27B benchmark recipe, relative to the PithTrain checkout: the "recipe" policy runs its prepare.
"""


SAVED_OPS = {
    "cp-all": ("aten.mm", "aten.addmm", "pithtrain.zigzag_ring_fwd", "pithtrain.gated_delta_rule_fwd"),
    "cp-core": ("pithtrain.zigzag_ring_fwd", "pithtrain.gated_delta_rule_fwd"),
    "cp-attn": ("pithtrain.zigzag_ring_fwd",),
    "full": (),
}
"""
Per TIRX_PITHTRAIN_RECOMPUTE policy, the ops whose outputs a checkpointed decoder layer keeps for
backward; everything else in the layer is recomputed.
"""


def recompute_policy() -> str:
    """
    The activation checkpointing policy: TIRX_PITHTRAIN_RECOMPUTE, cp-attn by default.
    """
    policy = os.environ.get("TIRX_PITHTRAIN_RECOMPUTE", "cp-attn")
    if policy != "recipe" and policy not in SAVED_OPS:
        raise ValueError(f"TIRX_PITHTRAIN_RECOMPUTE must be recipe or one of {sorted(SAVED_OPS)}, not {policy}")
    return policy


def prepare(model) -> None:
    """
    Shard the model with the recipe's prepare, or with the recipe's sharding and the checkpointing
    of recompute_policy(). Defined here, not taken from the recipe's run_path namespace, so that
    slime's arguments, which carry this config to the Ray actors, pickle it by reference.
    """
    policy = recompute_policy()
    if policy == "recipe":
        runpy.run_path(str(Path(pithtrain.__file__).parents[1] / RECIPE))["prepare"](model)
        return
    import torch
    from torch.distributed._composable import checkpoint
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.utils.checkpoint import create_selective_checkpoint_contexts

    ops = [getattr(getattr(torch.ops, name.split(".")[0]), name.split(".")[1]).default for name in SAVED_OPS[policy]]
    kwargs = {"preserve_rng_state": False}
    if ops:
        kwargs["context_fn"] = lambda: create_selective_checkpoint_contexts(ops)
    for layer in model.layers:
        checkpoint(layer, **kwargs)
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    for layers in batched(model.layers, 2):
        fully_shard(list(layers), mp_policy=mp, reshard_after_forward=True)
    fully_shard(model.embed_tokens, mp_policy=mp, reshard_after_forward=True)
    fully_shard(model.lm_head, mp_policy=mp, reshard_after_forward=True)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)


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
    training.sequence_length = training_context(os.environ["TIRX_RL_CONFIG"])
    return cfg


def __getattr__(name: str) -> PithTrainActorCfg:
    """
    cfg, built when slime's argument parsing asks for it. A process that imports this module for another
    reason (a Ray actor on the engines' node that unpickles the arguments, a tool that uses prepare) reads
    no RL config, which may lie on the first node's disk.
    """
    if name == "cfg":
        return make_cfg()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
