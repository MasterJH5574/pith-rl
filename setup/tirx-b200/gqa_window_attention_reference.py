"""Independent CPU oracle and cases for multi-head GQA causal sliding-window attention (prefill).

S = 8192 positions, HQ = 8 query heads, HKV = 2 key/value heads, head dimension D = 128, window
W = 256 including the current position. Q and O are BF16 [S, HQ, D], K and V are BF16 [S, HKV, D]
(contiguous, positions outermost: FlashAttention's and FlashInfer's NHD layout). Query head h
reads key/value head g = h // (HQ / HKV) = h // 4. Row i of head h attends max(0, i - W + 1) <= j <= i:

    O[i, h] = sum_j softmax_j(Q[i, h] . K[j, g] / sqrt(D)) V[j, g],

accumulated in float32 and stored as BF16. The float64 reference, the accepted error and the cases
are attention_oracle's prefill helpers (rule attention_oracle.TOLERANCE_RULE): BF16 weights before
the P.V product, an approximate exp2 and an online softmax pass; rounding the scores or Q * scale
to BF16 does not. The ramp cases restart every PERIOD positions so their scores stay below 2900.
Every input is bit-identical afterwards; O starts as NaN. Inputs are finite.
"""
import attention_oracle as ao
from oracle_common import bf16_nan

S, HQ, HKV, D, W = 8192, 8, 2, 128, 256
PERIOD = 512
GROUP = HQ // HKV
SCALE = D ** -0.5
PREFILL = (S, HQ, HKV, D, W)
TASK_ID = 'gqa_window_attention_bf16_b200_8192_8_2_128_w256_v2'
ENTRY = 'gqa_window_attention'
BUFFERS = (('Q', (S, HQ, D), 'bfloat16', 'input'), ('K', (S, HKV, D), 'bfloat16', 'input'),
           ('V', (S, HKV, D), 'bfloat16', 'input'), ('O', (S, HQ, D), 'bfloat16', 'output'))
INPUTS = ('Q', 'K', 'V')
SHAPE = {'S': S, 'HQ': HQ, 'HKV': HKV, 'D': D, 'window': W, 'scale': SCALE, 'layout': 'NHD',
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
    """Torch float32 masked attention, BF16 output (timing baseline and cross-check)."""
    return ao.prefill_torch(Q, K, V, PREFILL)
