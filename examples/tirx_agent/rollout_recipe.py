"""The SGLang inference recipe of the TIRx rollout, and the identity the probability gate checks.

One recipe: CUDA graphs, the radix (prefix) cache and SGLang's regular kernels. The engine's
tensor-parallel size follows the arm's layout (one TP4 engine for Megatron, one TP8 engine for
PithTrain). A gate report admits training only when its capture ran this recipe at the training
engines' TP size. On a 20-sibling group it keeps the trainer/SGLang agreement of the earlier
deterministic, uncached TP1 recipe (PithTrain replay: mean |r-1| 1.72% vs 1.70%, 0.39% vs 0.36%
outside [0.8, 1.2]).
"""

NUMERICS = {'deterministic_inference': False, 'disable_radix_cache': False, 'cuda_graph': True}


def training_recipe(args):
    """The engine TP size of slime's parsed rollout arguments, which must use the recipe."""
    numerics = {'deterministic_inference': bool(args.sglang_enable_deterministic_inference),
                'disable_radix_cache': bool(args.sglang_disable_radix_cache),
                'cuda_graph': not args.sglang_disable_cuda_graph}
    if numerics != NUMERICS:
        raise ValueError(f'The rollout engines must run the inference recipe {NUMERICS}, not {numerics}')
    return {'tp_size': int(args.rollout_num_gpus_per_engine)}


def capture_recipe(report):
    """The engine TP size a replay report's capture ran; the capture must have used the recipe."""
    numerics = {'deterministic_inference': report.get('capture_deterministic_inference') is True,
                'disable_radix_cache': report.get('capture_disable_radix_cache') is True,
                'cuda_graph': report.get('capture_cuda_graph') is True}
    if numerics != NUMERICS:
        raise ValueError(f'The capture did not run the inference recipe: {numerics}')
    return {'tp_size': int(report['capture_tp_size'])}
