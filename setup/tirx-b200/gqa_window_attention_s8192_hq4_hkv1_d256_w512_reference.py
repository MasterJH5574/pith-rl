"""Shape s8192_hq4_hkv1_d256_w512 of gqa_window_attention: 4 query heads, one key/value head, head
dimension 256, window 512.

The oracle of gqa_window_attention_reference.py with this shape's constants (and task id) and its own
PERIOD; the rest of its code, its cases and its tolerance rule are unchanged
(test_task_oracles.ShapeOracleCopyTests compares the two modules).

Independent CPU oracle and cases for multi-head GQA causal sliding-window attention (prefill).

S = 8192 positions, HQ = 4 query heads, HKV = 1 key/value head, head dimension D = 256, window
W = 512 including the current position (Gemma 3 1B's local attention layers). Q and O are BF16
[S, HQ, D], K and V are BF16 [S, HKV, D] (contiguous, positions outermost: FlashAttention's and
FlashInfer's NHD layout). Every query head reads the one key/value head. Row i of head h attends
max(0, i - W + 1) <= j <= i:

    O[i, h] = sum_j softmax_j(Q[i, h] . K[j, 0] / sqrt(D)) V[j, 0],

accumulated in float32 and stored as BF16. The float64 reference, the accepted error and the cases
are attention_oracle's prefill helpers (rule attention_oracle.TOLERANCE_RULE): BF16 weights before
the P.V product, an approximate exp2 and an online softmax pass; rounding the scores to BF16 does
not. The ramp cases restart every PERIOD positions so their scores stay below 8192.
Every input is bit-identical afterwards; O starts as NaN. Inputs are finite.
"""
import attention_oracle as ao
from oracle_common import bf16_nan

S, HQ, HKV, D, W = 8192, 4, 1, 256, 512
PERIOD = 1024
GROUP = HQ // HKV
SCALE = D ** -0.5
PREFILL = (S, HQ, HKV, D, W)
TASK_ID = 'gqa_window_attention_bf16_b200_8192_4_1_256_w512_v1'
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
