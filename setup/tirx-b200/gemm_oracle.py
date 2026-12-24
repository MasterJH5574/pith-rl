"""The CPU oracle and cases of the gemm task, C = A @ B.T, at any square size (gemm_*_reference.py name the sizes).

    A  bfloat16 [M, K]  row-major
    B  bfloat16 [N, K]  row-major (K contiguous)
    C  bfloat16 [M, N]  C[m, n] = bf16( sum_k A[m, k] * B[n, k] ), accumulated in FP32

The reference is an FP32 product on the CPU. Accepted: |C - ref| <= 0.5 BF16 ULP(ref) + 2 gamma_K sum_k |A[m, k]
B[n, k]| + 1e-7, gamma_K = K u / (1 - K u), u = 2^-24: the final BF16 rounding plus the worst-case error of two FP32
sums, the kernel's and the reference's. Where both operands lie on a grid of 1/8 and sum|products| < 2^18, every
FP32 partial sum is exact in any order, and where every product is zero the sum is: C must equal bf16(ref) there (all
elements of the identity, zeros, ones and permutation cases).
"""
import numpy as np

from oracle_common import BF16, bf16_nan, finite, same_bits

GRID = 8  # operands that are multiples of 1/GRID have products that are multiples of 1/GRID^2


def _case(a, b):
    return {name: np.asarray(x, dtype='float32').astype(BF16, order='C') for name, x in (('A', a), ('B', b))}


def _on_grid(x):
    return bool((x * GRID == np.rint(x * GRID)).all())


def oracle(size, task_id):
    """The attributes of the oracle module (task_worker.py) of the size x size x size GEMM."""
    shape = (size, size)
    buffers = (('A', shape, 'bfloat16', 'input'), ('B', shape, 'bfloat16', 'input'), ('C', shape, 'bfloat16', 'output'))
    eps = np.finfo('float32').eps / 2
    gamma = size * eps / (1 - size * eps)

    def cases(seed):
        """(name, inputs) in a fixed order; random values come from `seed`."""
        rng = np.random.default_rng(seed)
        for i, scale in enumerate((0.125, 1.0, 8.0)):
            yield f'random_{i}', _case(rng.normal(size=shape).astype('float32') * scale,
                                       rng.normal(size=shape).astype('float32') * scale)
        ramp = ((np.arange(size * size).reshape(shape) % 31) - 15).astype('float32') / 8
        yield 'identity_right', _case(ramp, np.eye(size))
        yield 'identity_left', _case(np.eye(size), ramp.T)
        yield 'zeros', _case(np.zeros(shape), rng.normal(size=shape))
        yield 'ones', _case(np.ones(shape), np.ones(shape))
        # A non-symmetric permutation detects an accidental transpose and tile-order errors.
        yield 'permutation', _case(ramp, np.eye(size)[:, np.roll(np.arange(size), 7)])
        # Large partial sums with small residuals expose an accumulator narrower than FP32.
        b = np.empty(shape, dtype='float32')
        b[:, 0], b[:, size - 1] = 256, -256
        b[:, 1:size - 1] = np.linspace(-0.5, 0.5, size, dtype='float32')[:, None]
        yield 'cancellation', _case(np.ones(shape), b)

    def reference(inputs):
        """{'C': float32 [M, N], 'sumabs': sum_k |products|, 'exact': where an FP32 sum is exact}."""
        finite(inputs['A'], inputs['B'])
        a, b = (np.asarray(inputs[name]).astype('float32') for name in ('A', 'B'))
        sumabs = np.abs(a) @ np.abs(b).T
        on_grid = _on_grid(a) and _on_grid(b)
        return {'C': a @ b.T, 'sumabs': sumabs, 'exact': (sumabs == 0) | (on_grid & (sumabs < 2.0**24 / GRID**2))}

    def initial_outputs(inputs, expected):
        """NaN everywhere: a skipped write can never pass."""
        return {'C': bf16_nan(shape)}

    def allowed_error(expected):
        rounded = np.abs(expected['C'].astype(BF16))
        # The BF16 spacing above the rounded value; half of it covers the rounding to nearest.
        above = (rounded.view('uint16') + np.uint16(1)).view(BF16).astype('float32')
        return (above - rounded.astype('float32')) / 2 + 2 * gamma * expected['sumabs'] + 1e-7

    def assess(before, after, expected):
        out = np.asarray(after['C']).astype('float32')
        ref = expected['C']
        allowed = allowed_error(expected)
        delta = np.abs(out - ref)
        exact = expected['exact']
        ok = np.isfinite(out) & (delta <= allowed) & (~exact | (out == ref.astype(BF16).astype('float32')))
        unchanged = all(same_bits(after[name], before[name]) for name in ('A', 'B'))
        failed = np.argwhere(~ok)
        first = None
        if len(failed):
            i, j = failed[0]
            first = {'row': int(i), 'col': int(j), 'actual': float(out[i, j]), 'expected': float(ref[i, j]),
                     'allowed': float(allowed[i, j])}
        finite_delta = np.where(np.isfinite(delta), delta, np.inf)
        return {'ok': bool(ok.all() and unchanged), 'failed_elements': int((~ok).sum()),
                'exact_elements': int(exact.sum()), 'inputs_unchanged': unchanged,
                'finite_complete': bool(np.isfinite(out).all()), 'max_abs_error': float(np.max(finite_delta)),
                'max_error_ratio': float(np.max(finite_delta / allowed)), 'first_failure': first}

    def numsim_case():
        """A case of its own, not one of cases(): the only one a kernel's author can run, so it must fail the usual
        mistakes (examples/tirx_agent, assert_rejected). Normal operands; in a quarter of the rows +-256
        cancels."""
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=shape), rng.normal(size=shape)
        a[2::4, 0] = a[2::4, -1] = 1
        b[2::4] /= 16
        b[2::4, 0], b[2::4, -1] = 256, -256
        return 'mixed', _case(a, b)

    def torch_reference(A, B, C):
        """Torch FP32 matmul: the baseline and a cross-check."""
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        return {'C': (A.float() @ B.float().T).to(torch.bfloat16)}

    return {'M': size, 'N': size, 'K': size, 'TASK_ID': task_id, 'ENTRY': 'gemm', 'BUFFERS': buffers,
            'SHAPE': {'M': size, 'N': size, 'K': size, 'operation': 'C = A @ B.T',
                      'layouts': 'A [M,K], B [N,K], C [M,N] row-major'},
            'TOLERANCE': 'abs(C - FP32(A @ B.T)) <= 0.5 BF16 ULP + 2 gamma_K sum|products| + 1e-7; '
                         'exact where every FP32 partial sum is',
            'cases': cases, 'reference': reference, 'initial_outputs': initial_outputs, 'allowed_error': allowed_error,
            'assess': assess, 'numsim_case': numsim_case, 'torch_reference': torch_reference}
