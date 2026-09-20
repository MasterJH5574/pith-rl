"""
Argument layer for the PithTrain backend.

slime.utils.arguments.parse_args dispatches here on --train-backend pithtrain. pithtrain_parse_args
builds the parser and derives the model shape from the HuggingFace config; validate_args runs after
slime_validate_args and refuses what this backend does not implement. Nothing here imports
pithtrain, so the module stays importable without it.

--pithtrain-config names a PithTrainActorCfg by dotted path, the way --rollout-function-path names
a function. It is the source of truth: the object is kept as args.pithtrain, and the slime
arguments naming the same values are taken from it. The Megatron-named arguments are for shared
slime code that reads them off args, chiefly the model shape flops_utils.py needs.
"""

import argparse
import os
from collections.abc import Callable

from transformers import AutoConfig, PretrainedConfig

from slime.utils.misc import load_function

__all__ = ["pithtrain_parse_args", "validate_args"]


def _add_pithtrain_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    Add the arguments of the PithTrain backend.
    """
    group = parser.add_argument_group(title="pithtrain")
    group.add_argument("--pithtrain-config", type=str, required=True, help="Path to the PithTrainActorCfg.")
    return parser


def _add_megatron_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    Add the arguments that shared slime code reads under the Megatron names.
    """
    group = parser.add_argument_group(title="megatron")
    # Read by slime/utils/flops_utils.py
    group.add_argument("--num-layers", type=int, default=None)
    group.add_argument("--hidden-size", type=int, default=None)
    group.add_argument("--ffn-hidden-size", type=int, default=None)
    group.add_argument("--num-attention-heads", type=int, default=None)
    group.add_argument("--num-query-groups", type=int, default=None)
    group.add_argument("--kv-channels", type=int, default=None)
    group.add_argument("--vocab-size", type=int, default=None)
    group.add_argument("--num-experts", type=int, default=None)
    group.add_argument("--moe-ffn-hidden-size", type=int, default=None)
    group.add_argument("--moe-router-topk", type=int, default=None)
    group.add_argument("--moe-shared-expert-intermediate-size", type=int, default=None)
    group.add_argument("--multi-latent-attention", action=argparse.BooleanOptionalAction, default=None)
    group.add_argument("--q-lora-rank", type=int, default=None)
    group.add_argument("--kv-lora-rank", type=int, default=None)
    group.add_argument("--qk-head-dim", type=int, default=None)
    group.add_argument("--qk-pos-emb-head-dim", type=int, default=None)
    group.add_argument("--v-head-dim", type=int, default=None)
    # Read by slime/observability/profile_utils.py
    group.add_argument("--use-pytorch-profiler", action="store_true", default=False)
    group.add_argument("--profile-step-start", type=int, default=10)
    group.add_argument("--profile-step-end", type=int, default=12)
    group.add_argument("--tensorboard-dir", type=str, default=None)
    group.add_argument("--memory-snapshot-path", type=str, default="snapshot.pickle")
    return parser


def _derive_model_shape(args: argparse.Namespace, hf_config: PretrainedConfig) -> None:
    """
    Fill the Megatron-named model-shape arguments from the HuggingFace config.
    """
    # Multimodal configs keep the language model under text_config.
    # The HuggingFace spellings of each argument, tried in order.
    config = getattr(hf_config, "text_config", hf_config)
    spellings = dict()
    spellings["num_layers"] = ("num_hidden_layers",)
    spellings["hidden_size"] = ("hidden_size",)
    spellings["ffn_hidden_size"] = ("intermediate_size",)
    spellings["num_attention_heads"] = ("num_attention_heads",)
    spellings["num_query_groups"] = ("num_key_value_heads",)
    spellings["vocab_size"] = ("vocab_size",)
    spellings["num_experts"] = ("n_routed_experts", "num_experts", "num_local_experts")
    spellings["moe_ffn_hidden_size"] = ("moe_intermediate_size",)
    spellings["moe_router_topk"] = ("num_experts_per_tok", "experts_per_token", "moe_topk")
    spellings["moe_shared_expert_intermediate_size"] = ("shared_expert_intermediate_size",)
    spellings["q_lora_rank"] = ("q_lora_rank",)
    spellings["kv_lora_rank"] = ("kv_lora_rank",)
    spellings["qk_head_dim"] = ("qk_nope_head_dim",)
    spellings["qk_pos_emb_head_dim"] = ("qk_rope_head_dim",)
    spellings["v_head_dim"] = ("v_head_dim",)
    for name, candidates in spellings.items():
        value = None
        for candidate in candidates:
            value = getattr(config, candidate, None)
            if value is not None:
                break
        setattr(args, name, value)

    # No num_key_value_heads means one group per head. Under the latent attention of DeepSeek the
    # query head splits into a no-position and a rotary half, so kv_channels is their sum.
    if args.num_query_groups is None:
        args.num_query_groups = args.num_attention_heads
    args.multi_latent_attention = args.kv_lora_rank is not None
    if args.multi_latent_attention:
        args.kv_channels = (args.qk_head_dim or 0) + (args.qk_pos_emb_head_dim or 0)
    elif getattr(config, "head_dim", None) is not None:
        args.kv_channels = config.head_dim
    else:
        args.kv_channels = args.hidden_size // args.num_attention_heads
    # A dense model has no expert fields and no MoE layer, so nothing below it applies.
    if args.num_experts is None:
        args.moe_layer_freq = [0] * args.num_layers
        return
    # gpt-oss is the one MoE config with no moe_intermediate_size, keeping the expert FFN width in
    # intermediate_size. DeepSeek states its shared expert as a count of experts, not as a width.
    if args.moe_ffn_hidden_size is None:
        args.moe_ffn_hidden_size = args.ffn_hidden_size
    shared_experts = getattr(config, "n_shared_experts", None)
    if args.moe_shared_expert_intermediate_size is None and shared_experts:
        args.moe_shared_expert_intermediate_size = shared_experts * config.moe_intermediate_size
    # One entry per layer, 1 for MoE and 0 for dense. first_k_dense_replace is the DeepSeek dense
    # prefix, mlp_only_layers with decoder_sparse_step the Qwen3-MoE dense stride.
    first_k_dense = getattr(config, "first_k_dense_replace", None) or 0
    mlp_only = set(getattr(config, "mlp_only_layers", None) or ())
    sparse_step = getattr(config, "decoder_sparse_step", None) or 1
    args.moe_layer_freq = []
    for layer in range(args.num_layers):
        dense = layer < first_k_dense or layer in mlp_only or (layer + 1) % sparse_step != 0
        args.moe_layer_freq.append(0 if dense else 1)


def pithtrain_parse_args(
    extra_args_provider: Callable[[argparse.ArgumentParser], argparse.ArgumentParser],
    skip_hf_validate: bool = False,
) -> argparse.Namespace:
    """
    Parse the arguments, apply the config file, and derive the model shape from HuggingFace.
    """
    parser = argparse.ArgumentParser(description="slime with the PithTrain training backend", allow_abbrev=False)
    parser = _add_pithtrain_arguments(parser)
    parser = _add_megatron_arguments(parser)
    parser = extra_args_provider(parser)
    args, _ = parser.parse_known_args()
    cfg = load_function(args.pithtrain_config)

    args.pithtrain = cfg
    args.hf_checkpoint = str(cfg.training.model)
    args.lr = cfg.training.lr
    args.seed = cfg.training.seed
    args.distributed_timeout_minutes = round(cfg.distributed.timeout.total_seconds() / 60)
    args.rank, args.world_size = 0, args.actor_num_nodes * args.actor_num_gpus_per_node

    hf_config = AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    _derive_model_shape(args, hf_config)
    return args


def validate_args(args: argparse.Namespace) -> None:
    """
    Refuse everything this backend does not implement, then fill in the derived values.
    """
    cfg = args.pithtrain

    if not args.debug_train_only:
        raise ValueError(
            "PithRL doesn't support a live rollout loop: projecting weights into the inference "
            "engines is not implemented. Pass --debug-train-only."
        )
    if args.loss_type != "sft_loss":
        raise ValueError(f"PithRL doesn't support --loss-type {args.loss_type}: only sft_loss is implemented.")
    if args.compute_advantages_and_returns:
        raise ValueError(
            "PithRL doesn't support advantage/return computation: the SFT objective takes no "
            "advantages. Pass --disable-compute-advantages-and-returns."
        )

    if cfg.distributed.context_parallel_size > 1:
        raise ValueError(
            f"PithRL doesn't support distributed.context_parallel_size "
            f"{cfg.distributed.context_parallel_size}: packed ring attention does not exist yet, "
            f"and the PithTrain model asserts cu_seqlens is None whenever cp_size > 1."
        )

    if args.use_critic:
        raise ValueError(
            "PithRL doesn't support --advantage-estimator ppo (--use-critic): the critic needs "
            "a second model and a value head."
        )
    if args.kl_coef != 0 or args.use_kl_loss:
        raise ValueError(
            "PithRL doesn't support --kl-coef / --use-kl-loss: a reference policy needs a second set of weights."
        )
    if args.use_opd:
        raise ValueError("PithRL doesn't support --use-opd: on-policy distillation needs a teacher policy.")

    if args.colocate:
        raise ValueError(
            "PithRL doesn't support --colocate: sharing GPUs with the SGLang engines needs "
            "offload and a mesh-aware process-group reload. Run disaggregated, with SGLang on "
            "the far side of --rollout-external-engine-addrs."
        )
    if args.offload_train:
        raise ValueError(
            "PithRL doesn't support --offload-train: the FSDP2 shards and the DualPipeV buffers "
            "have no torch_memory_saver integration, so sleep and wake_up are not implemented."
        )
    if args.keep_old_actor:
        raise ValueError(
            "PithRL doesn't support --keep-old-actor: the backend holds one set of weights; "
            "there is no weight backuper."
        )
    if args.release_train:
        raise ValueError(
            "PithRL doesn't support --release-train: it depends on the Megatron checkpoint "
            "layout for the reload path."
        )

    if args.use_routing_replay or args.use_rollout_routing_replay:
        raise ValueError(
            "PithRL doesn't support --use-routing-replay / --use-rollout-routing-replay: the "
            "PithTrain gates expose router_replay for benchmarking only, with no record and "
            "replay plumbing."
        )

    if args.enable_mtp_training:
        raise ValueError("PithRL doesn't support --enable-mtp-training: PithTrain has no multi-token-prediction head.")
    if args.recompute_loss_function:
        raise ValueError(
            "PithRL doesn't support --recompute-loss-function: the objective runs inside the DualPipeV schedule."
        )
    if args.save_hf is not None:
        raise ValueError("PithRL doesn't support --save-hf: live HuggingFace weight projection is not implemented.")
    if args.save_debug_train_data is not None:
        raise ValueError(
            "PithRL doesn't support --save-debug-train-data / --dump-details: "
            "train_data_utils.save_debug_train_data imports megatron to gather the dump."
        )
    if cfg.training.moe_load_balance_coef != 0:
        raise ValueError(
            f"PithRL doesn't support training.moe_load_balance_coef "
            f"{cfg.training.moe_load_balance_coef}: the load-balance loss divides by a fixed "
            f"sequence_length // cp_size, which no variable-length packed micro-batch matches."
        )

    if args.load is None:
        raise ValueError(
            "PithRL doesn't support a run without --load: PithTrain builds the model from the "
            "HuggingFace config alone, so the weights come only from the checkpoint. Training "
            "from random initialization is the pretrain_lm task of PithTrain."
        )
    if not os.path.isdir(os.path.join(args.load, "torch-dcp")):
        raise ValueError(
            f"--load {args.load} does not contain a torch-dcp/ directory. It names the "
            f"checkpoint root and the newest step under it is loaded, so the same flag resumes a "
            f"preempted run. Checkpoints come from the PithTrain converter."
        )

    for name in ("global_batch_size", "max_steps", "micro_batch_size", "save_location", "save_interval"):
        if getattr(cfg.training, name, None) is not None:
            raise ValueError(
                f"PithRL doesn't support training.{name} in a --pithtrain-config file: slime "
                f"decides it, from the rollout batch arithmetic or from --save and "
                f"--save-interval."
            )

    if not hasattr(cfg.training, "sequence_length"):
        if not args.use_dynamic_batch_size:
            raise ValueError(
                "PithRL doesn't support static micro-batching without training.sequence_length: "
                "packing --micro-batch-size samples of unbounded length gives no upper bound on "
                "the token count. Either set it, or pass --use-dynamic-batch-size to bound it by "
                "--max-tokens-per-gpu."
            )
        cfg.training.sequence_length = args.max_tokens_per_gpu * cfg.distributed.context_parallel_size
