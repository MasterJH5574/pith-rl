"""Independent CPU oracle and cases for causal GQA prefill attention, head dimension 128.

S = 1024 positions, HQ = 32 query heads, HKV = 8 key/value heads, D = 128. Q and O are BF16
[S, HQ, D], K and V are BF16 [S, HKV, D] (contiguous, positions outermost: the NHD layout of
FlashAttention and FlashInfer). Query head h reads key/value head g = h // 4. Row i attends j <= i:

    O[i, h] = sum_{j <= i} softmax_j(Q[i, h] . K[j, g] / sqrt(D)) V[j, g],

accumulated in float32 and stored as BF16. The float64 reference, the accepted error and the cases
are attention_oracle's prefill helpers with W = S (rule attention_oracle.TOLERANCE_RULE).
Every input is bit-identical afterwards; O starts as NaN. Inputs are finite.
"""
import attention_oracle as ao
from oracle_common import bf16_nan

S, HQ, HKV, D = 1024, 32, 8, 128
W = S
PERIOD = S
GROUP = HQ // HKV
SCALE = D ** -0.5
PREFILL = (S, HQ, HKV, D, W)
TASK_ID = 'gqa_causal_prefill_bf16_b200_1024_32_8_128_v2'
ENTRY = 'gqa_causal_prefill'
BUFFERS = (('Q', (S, HQ, D), 'bfloat16', 'input'), ('K', (S, HKV, D), 'bfloat16', 'input'),
           ('V', (S, HKV, D), 'bfloat16', 'input'), ('O', (S, HQ, D), 'bfloat16', 'output'))
INPUTS = ('Q', 'K', 'V')
SHAPE = {'S': S, 'HQ': HQ, 'HKV': HKV, 'D': D, 'causal': True, 'scale': SCALE, 'layout': 'NHD',
         'kv_head': 'h // (HQ / HKV)'}
TOLERANCE = ao.TOLERANCE_RULE + '; inputs bit-identical'


def reference(inputs):
    return ao.prefill_reference(inputs, PREFILL)


def initial_outputs(inputs, expected):
    return {'O': bf16_nan((S, HQ, D))}


def cases(seed):
    """(name, inputs) in a fixed order; random values come from `seed`."""
    return ao.prefill_cases(seed, PREFILL, PERIOD)


def numsim_case():
    """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
    mistakes (examples/tirx_agent, assert_rejected)."""
    return 'mixed', ao.prefill_mixed_case(PREFILL)


def assess(before, after, expected):
    return ao.prefill_assess(before, after, expected)


def torch_reference(Q, K, V, O):
    """Torch float32 causal attention, BF16 output (timing baseline and cross-check)."""
    return ao.prefill_torch(Q, K, V, PREFILL)
