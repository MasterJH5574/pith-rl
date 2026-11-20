"""Slime extensions to Megatron's Transformer Engine layers."""

import inspect
import os
from functools import wraps

import torch


def _initialize_cpu_adam_checkpoint_state(hybrid):
    """Materialize lazy CPU Adam state without a dummy parameter update."""
    if hybrid.gpu_optimizer is not None:
        raise ValueError('Initial checkpoint initialization requires fully offloaded CPU Adam')
    for adam in hybrid.cpu_optimizers:
        if not isinstance(adam, (torch.optim.Adam, torch.optim.AdamW)):
            raise TypeError('Initial checkpoint initialization requires Torch CPU Adam')
        for group in adam.param_groups:
            for param in group['params']:
                if param.device.type != 'cpu' or param.dtype != torch.float32:
                    raise ValueError('CPU Adam master parameters must be FP32 on CPU')
                state = adam.state[param]
                if not state:
                    # Match Torch Adam's lazy state at step zero. Reuse the
                    # existing master parameter; never fabricate a dummy step.
                    scalar_dtype = (torch.float64 if torch.get_default_dtype() == torch.float64
                                    and not group.get('fused') else torch.float32)
                    state['step'] = torch.zeros((), dtype=scalar_dtype, device='cpu')
                    state['exp_avg'] = torch.zeros_like(param)
                    state['exp_avg_sq'] = torch.zeros_like(param)
                    if group.get('amsgrad'):
                        state['max_exp_avg_sq'] = torch.zeros_like(param)
    hybrid._sync_sub_optimizers_state_to_hdo()


def patch_precision_aware_optimizer_checkpointing(optimizer):
    from transformer_engine.pytorch.optimizers import FusedAdam

    for distributed_optimizer in getattr(optimizer, "chained_optimizers", [optimizer]):
        adam = distributed_optimizer.optimizer
        config = getattr(distributed_optimizer, 'config', None)
        offloaded = (getattr(config, 'optimizer_cpu_offload', False)
                     and getattr(config, 'optimizer', None) == 'adam')
        if offloaded:
            from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
        if offloaded and isinstance(adam, HybridDeviceOptimizer) and adam.offload_fraction == 1:
            sharded_state_dict = distributed_optimizer.sharded_state_dict

            @wraps(sharded_state_dict)
            def checkpoint_state(*args, adam=adam, original=sharded_state_dict, **kwargs):
                # Initialize before metadata is read, on both save and restore.
                # This also avoids Megatron's random-gradient dummy_step on load.
                _initialize_cpu_adam_checkpoint_state(adam)
                return original(*args, **kwargs)

            distributed_optimizer.sharded_state_dict = checkpoint_state
            continue
        if not isinstance(adam, FusedAdam) or not getattr(adam, "store_param_remainders", False):
            continue
        get_states = distributed_optimizer._get_main_param_and_optimizer_states
        set_states = distributed_optimizer._set_main_param_and_optimizer_states

        def get_checkpoint_states(model_param, get_states=get_states, distributed_optimizer=distributed_optimizer):
            states = get_states(model_param)
            master = states["param"]
            if master.dtype == torch.int16:
                group, index = distributed_optimizer.model_param_group_index_map[model_param]
                param = distributed_optimizer.optimizer.param_groups[group]["params"][index]
                # TE stores the low FP32 bits separately from rounded BF16
                # weights. Megatron's reshardable checkpoint expects full FP32.
                bits = (param.detach().view(torch.int16).to(torch.int32) << 16) + master.to(torch.int32)
                states["param"] = bits.view(torch.float32)
            return states

        def set_checkpoint_states(
            model_param, states, set_states=set_states, distributed_optimizer=distributed_optimizer
        ):
            group, index = distributed_optimizer.model_param_group_index_map[model_param]
            param = distributed_optimizer.optimizer.param_groups[group]["params"][index]
            master = states["param"]
            if param.dtype == torch.bfloat16 and master.dtype == torch.float32:
                bits = master.contiguous().view(torch.int32)
                # Match TE's rounding, including the signed low-bit remainder.
                rounded = ((bits >> 16) + ((bits & 0x8000) != 0)).to(torch.int16).view(torch.bfloat16)
                with torch.no_grad():
                    param.copy_(rounded)
                states = {**states, "param": bits.to(torch.int16)}
            set_states(model_param, states)

        distributed_optimizer._get_main_param_and_optimizer_states = get_checkpoint_states
        distributed_optimizer._set_main_param_and_optimizer_states = set_checkpoint_states


class _FakeInt4QuantizationSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, group_size):
        rows, columns = weight.shape
        padded_columns = ((columns + group_size - 1) // group_size) * group_size
        padded = torch.nn.functional.pad(weight, (0, padded_columns - columns))
        grouped = padded.view(rows, -1, group_size)
        scale = (grouped.float().abs().amax(dim=-1, keepdim=True) / 7).clamp(min=1e-5)
        quantized = (grouped / scale).round().clamp(-7, 7) * scale
        return quantized.view(rows, padded_columns)[:, :columns].contiguous().to(weight.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def fake_int4_quantization_ste(weight, group_size):
    quantized = _FakeInt4QuantizationSTE.apply(weight, group_size)
    if hasattr(weight, "main_grad"):
        quantized.main_grad = weight.main_grad
    return quantized


def install_transformer_engine_extensions():
    from megatron.core.extensions.transformer_engine import TEGroupedLinear, TELinear

    if getattr(TELinear.__init__, "_slime_extensions", False):
        return

    original_init = TELinear.__init__
    signature = inspect.signature(original_init)

    @wraps(original_init)
    def init(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        original_init(self, *args, **kwargs)
        for parameter in self.parameters():
            parameter.parallel_mode = bound.arguments["parallel_mode"]

    init._slime_extensions = True
    TELinear.__init__ = init

    original_weights = TEGroupedLinear._get_weight_tensors
    # Older slime Megatron patches already implement QAT inside this method.
    if "fake_int4_quantization_ste" in original_weights.__code__.co_names:
        return

    @wraps(original_weights)
    def get_weight_tensors(self):
        weights = original_weights(self)
        if os.environ.get("OPEN_TRAINING_INT4_FAKE_QAT_FLAG", "0") == "1":
            group_size = int(os.environ.get("OPEN_TRAINING_INT4_GROUP_SIZE", "128"))
            weights = [fake_int4_quantization_ste(weight, group_size) for weight in weights]
        return weights

    TEGroupedLinear._get_weight_tensors = get_weight_tensors
