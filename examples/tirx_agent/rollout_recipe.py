"""SGLang inference recipes for the TIRx rollout, and the identity the probability gate checks.

A gate report admits training only when its capture ran the same recipe as the training engines:
the numerical configuration (deterministic kernels, radix cache, CUDA graphs) and the engine's
tensor-parallel size. Reports from before recipes were recorded carry only the first two fields;
they describe deterministic-v0 at TP1, the only recipe that existed then.
"""

RECIPES = {
    # Nov 16 alignment investigation; slow (no graphs, batch-invariant kernels, full re-prefill).
    'deterministic-v0': {'deterministic_inference': True, 'disable_radix_cache': True, 'cuda_graph': False},
    # Standard SGLang serving: CUDA graphs, radix (prefix) cache, regular kernels.
    'fast-v1': {'deterministic_inference': False, 'disable_radix_cache': False, 'cuda_graph': True},
}


def recipe_name(numerics):
    for name, recipe in RECIPES.items():
        if recipe == numerics:
            return name
    raise ValueError(f'Unvalidated inference recipe: {numerics}')


def training_recipe(args):
    """The recipe and engine TP size of slime's parsed rollout arguments."""
    numerics = {'deterministic_inference': bool(args.sglang_enable_deterministic_inference),
                'disable_radix_cache': bool(args.sglang_disable_radix_cache),
                'cuda_graph': not args.sglang_disable_cuda_graph}
    return {'name': recipe_name(numerics), 'tp_size': int(args.rollout_num_gpus_per_engine)}


def capture_recipe(report):
    """The recipe a replay report's capture ran (older reports: deterministic-v0 fields only, TP1)."""
    numerics = {'deterministic_inference': report.get('capture_deterministic_inference') is True,
                'disable_radix_cache': report.get('capture_disable_radix_cache') is True,
                'cuda_graph': report.get('capture_cuda_graph', False) is True}
    return {'name': recipe_name(numerics), 'tp_size': int(report.get('capture_tp_size', 1))}


DEFAULT = {'name': 'deterministic-v0', 'tp_size': 1}
