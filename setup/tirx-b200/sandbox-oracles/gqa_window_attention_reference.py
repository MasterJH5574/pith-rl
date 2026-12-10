import attention_oracle as ao
from oracle_common import bf16_nan
from attention_oracle import bf16_inputs
import numpy as np
S, HQ, HKV, D, W = (8192, 8, 2, 128, 256)
PREFILL = (S, HQ, HKV, D, W)
BUFFERS = (('Q', (S, HQ, D), 'bfloat16', 'input'), ('K', (S, HKV, D), 'bfloat16', 'input'), ('V', (S, HKV, D), 'bfloat16', 'input'), ('O', (S, HQ, D), 'bfloat16', 'output'))

def reference(inputs):
    return ao.prefill_reference(inputs, PREFILL)

def initial_outputs(inputs, expected):
    return {'O': bf16_nan((S, HQ, D))}

def numsim_case():
    seed = 0
    shape = PREFILL
    S, HQ, HKV, D, W = shape
    rng = np.random.default_rng(seed)
    normal = lambda *dims: rng.normal(size=dims)
    case = lambda q, k, v: dict(zip(('Q', 'K', 'V'), bf16_inputs(q, k, v)))
    return ('random', case(normal(S, HQ, D), normal(S, HKV, D), normal(S, HKV, D)))

def assess(before, after, expected):
    return ao.prefill_assess(before, after, expected)
