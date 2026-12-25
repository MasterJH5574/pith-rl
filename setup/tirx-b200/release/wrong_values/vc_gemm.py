from vc import *
from quant_formats import *
import sys
def blk(v, s, B): v = v.copy(); v.reshape(v.shape[:-1] + (-1, B))[...] *= s[..., None]; return v
def fin(ab, bug, name):
    a, b = ab
    if bug == 'last 1/16 of K missing': n = a.shape[1] * 15 // 16; a, b = a[:, :n], b[:, :n]
    if bug == 'neighbouring row of A': a = np.roll(a, 1, 0)
    if bug == 'B rows swapped in pairs': b = b.reshape(-1, 2, b.shape[1])[:, ::-1].reshape(b.shape)
    if bug == 'partial sums rounded to BF16 every 128 K':
        d = 0
        for k in range(0, a.shape[1], 128): d = to_bf16(d + a[:, k:k+128] @ b[:, k:k+128].T).astype('float64')
        return d
    if bug == 'only last K tile kept (no accumulation)': n = a.shape[1] // 2; a, b = a[:, n:], b[:, n:]
    return a @ b.T
def out(d, bug): return trunc_bf16(d) if bug == 'result truncated, not rounded' else to_bf16(d)
common = ['neighbouring row of A', 'B rows swapped in pairs', 'last 1/16 of K missing', 'only last K tile kept (no accumulation)', 'partial sums rounded to BF16 every 128 K', 'result truncated, not rounded']
def dec8(c, bug):
    v = e4m3_decode(c)
    if bug == 'E4M3 subnormals read as zero': v = np.where((c & 0x78) == 0, 0, v)
    if bug == 'E4M3 subnormals read as normals (2^-7(1+m/8))': m = c & 7; v = np.where(((c & 0x78) == 0) & (m > 0), np.where(c & 0x80, -1, 1) * 2.0**-7 * (1 + m / 8), v)
    return v
sub8 = ['E4M3 subnormals read as zero', 'E4M3 subnormals read as normals (2^-7(1+m/8))', '-0 / sign of B dropped']
def smut(s, who, bug):   # scales [.., rows, KB]
    if bug == f'{who} of row 0 for every row': s = np.broadcast_to(s[..., :1, :], s.shape)
    if bug == f'{who} of neighbouring row': s = np.roll(s, 1, -2)
    if bug == f'{who} of K block 0 for every block': s = np.broadcast_to(s[..., :1], s.shape)
    if bug == f'{who} of neighbouring K block': s = np.roll(s, 1, -1)
    if bug == f'{who} one per 4 K blocks': s = np.repeat(s[..., ::4], 4, -1)
    if bug == f'{who} held in FP16': s = s.astype('float16').astype('float64')
    return s
sm = lambda w: [f'{w} of row 0 for every row', f'{w} of neighbouring row', f'{w} of K block 0 for every block', f'{w} of neighbouring K block', f'{w} one per 4 K blocks', f'{w} held in FP16']
def grp(ptr, M, bug):
    ptr = np.asarray(ptr, 'int64'); r = np.arange(M); G = len(ptr) - 1
    q = ptr.copy()
    if bug == 'group bounds rounded down to 128': q[1:-1] = q[1:-1] // 128 * 128
    if bug == 'group bounds rounded up to 128': q[1:-1] = np.minimum(-(-q[1:-1] // 128) * 128, M)
    if bug == 'first row of a group given to the previous one': return np.clip(np.searchsorted(ptr[1:], r, 'left'), 0, G - 1)
    if bug == 'group 0 weights for every row': return np.zeros(M, 'int64')
    if bug == 'group advances by one at most per row (empty groups)':
        g, o = 0, np.empty(M, 'int64')
        for i in r:
            if i >= ptr[g + 1] and g < G - 1: g += 1
            o[i] = g
        return o
    if bug == 'group of the 128-row tile\'s first row': return np.searchsorted(ptr[1:], r // 128 * 128, 'right')
    return np.searchsorted(q[1:], r, 'right')
gm = ['group bounds rounded down to 128', 'group bounds rounded up to 128', 'first row of a group given to the previous one', 'group 0 weights for every row', 'group advances by one at most per row (empty groups)', "group of the 128-row tile's first row"]
def grouped(a, b, g, bug):
    d = np.zeros((len(a), b.shape[1]))
    for j in range(len(b)):
        m = g == j
        if m.any(): d[m] = fin((a[m], b[j]), bug, '')
    return d
def k_mx(i, bug):
    a = blk(dec8(i['A'], bug), smut(ue8m0_decode(i['SFA']), 'SFA', bug), 32); bv = dec8(i['B'], bug)
    if bug == sub8[2]: bv = np.abs(bv)
    b = blk(bv, smut(ue8m0_decode(i['SFB']), 'SFB', bug), 32)
    if b.ndim == 2: return {'D': out(fin((a, b), bug, ''), bug)}
    if bug == "group 0's scales with each group's codes": b = blk(bv, np.broadcast_to(ue8m0_decode(i['SFB'])[:1], i['SFB'].shape), 32)
    return {'D': out(grouped(a, b, grp(i['M_INDPTR'], len(a), bug), bug), bug)}
def k_fp8(i, bug):
    a = blk(dec8(i['A'], bug), smut(i['SFA'].astype('float64'), 'SFA', bug), 128); bv = dec8(i['B'], bug)
    if bug == sub8[2]: bv = np.abs(bv)
    s = smut(i['SFB'].astype('float64'), 'SFB', bug)
    if bug == 'SFB indices swapped (K block, N block)' and s.ndim == 2 and s.shape[0] == s.shape[1]: s = s.T
    if bug == "group 0's scales with each group's codes" and s.ndim == 3: s = np.broadcast_to(s[:1], s.shape)
    b = blk(bv, np.repeat(s, 128, -2), 128)
    if b.ndim == 2: return {'D': out(fin((a, b), bug, ''), bug)}
    ix = i['M_INDICES'].reshape(-1, 128); g = ix[:, 0].copy(); M = len(a)
    if bug == 'stops at the first padding block' and (g < 0).any(): g[np.argmax(g < 0):] = -1
    if bug == 'groups assumed in order 0..3':
        n = [int((ix[:, 0] == j).sum()) for j in range(4)]; n = np.repeat(np.arange(4), n); g = np.concatenate([n, np.full(len(g) - len(n), -1)])
    if bug == 'group read from the last row of the tile': g = ix[:, -1].copy()
    if bug == 'group 0 weights for every row': g = np.where(g >= 0, 0, -1)
    return {'D': out(np.where(np.repeat(g < 0, 128)[:, None], np.nan, grouped(a, b, np.repeat(g, 128), bug)), bug)}
def k_nv(i, bug):
    lo, hi = e2m1_decode(np.arange(16)), None
    def d4(p):
        c = unpack_e2m1(p)
        if bug == 'nibbles swapped in both operands': c = c.reshape(len(c), -1, 2)[..., ::-1].reshape(c.shape)
        if bug == 'nibbles swapped in A': c = c.reshape(len(c), -1, 2)[..., ::-1].reshape(c.shape) if p is i['A'] else c
        return e2m1_decode(c)
    def sc(c, w):
        v = E4M3_VALUES[c]
        if bug == 'subnormal scales read as zero': v = np.where(c < 8, 0, v)
        if bug == 'scales read as exponent only': v = 2.0 ** ((c >> 3).astype(int) - 7)
        return smut(v, w, bug)
    a, b = blk(d4(i['A']), sc(i['SFA'], 'SFA'), 16), blk(d4(i['B']), sc(i['SFB'], 'SFB'), 16)
    ga, gb = float(i['GA'][0]), float(i['GB'][0])
    if bug == 'multiplied by GA instead of divided': ga = 1 / ga
    if bug == 'GB used for both': ga = gb
    return {'D': out(fin((a, b), bug, '') / ga / gb, bug)}
def k_bf(o):
    n = [b[0] for b in o.BUFFERS]
    def k(i, bug):
        a, b = (np.asarray(i[x]).astype('float64') for x in n[:2])
        if 'M_INDPTR' in i: return {n[-1]: out(grouped(a, b, grp(i['M_INDPTR'], len(a), bug), bug), bug)}
        if bug == 'transposed result' and len(a) == len(b): return {n[-1]: out((a @ b.T).T, bug)}
        return {n[-1]: out(fin((a, b), bug, ''), bug)}
    return k
def k_swi(i, bug):
    x, w = (np.asarray(i[n]).astype('float64') for n in 'XW'); n = len(w) // 2; gu = fin((x, w), bug, ''); g, u = gu[:, :n], gu[:, n:]
    if bug == 'gate and up swapped': g, u = u, g
    if bug == 'g and u rounded to BF16': g, u = to_bf16(g).astype('float64'), to_bf16(u).astype('float64')
    s = g / (1 + np.exp(-g))
    if bug == 'silu is 0 below -10': s = np.where(g < -10, 0, s)
    if bug == 'silu is 0 below -20': s = np.where(g < -20, 0, s)
    if bug == 'silu is g above 5': s = np.where(g > 5, g, s)
    if bug == 'exp(-g) overflows to NaN past 88': s = np.where(g < -88, np.nan, s)
    if bug == 'relu instead of silu': s = np.maximum(g, 0)
    if bug == 'silu rounded to BF16': s = to_bf16(s).astype('float64')
    return {'Y': out(s * u, bug)}
swi = ['gate and up swapped', 'g and u rounded to BF16', 'silu is 0 below -10', 'silu is 0 below -20', 'silu is g above 5', 'exp(-g) overflows to NaN past 88', 'relu instead of silu', 'silu rounded to BF16']
g0s = "group 0's scales with each group's codes"
J = {
 'gemm_reference': (None, common + ['transposed result']),
 'mxfp8_gemm_reference': (k_mx, common + sub8 + sm('SFA') + sm('SFB')),
 'grouped_mxfp8_gemm_reference': (k_mx, common + sub8 + sm('SFA') + sm('SFB') + gm + [g0s]),
 'nvfp4_gemm_reference': (k_nv, common + sm('SFA') + sm('SFB') + ['nibbles swapped in both operands', 'nibbles swapped in A', 'subnormal scales read as zero', 'scales read as exponent only', 'multiplied by GA instead of divided', 'GB used for both']),
 'grouped_fp8_gemm_reference': (k_fp8, common + sub8 + sm('SFA') + sm('SFB') + [g0s, 'group 0 weights for every row', 'stops at the first padding block', 'groups assumed in order 0..3']),
 'fp8_blockwise_gemm_reference': (k_fp8, common + sub8 + sm('SFA') + sm('SFB') + ['SFB indices swapped (K block, N block)']),
 'grouped_gemm_reference': (None, common + gm),
 'gemm_mlp_reference': (None, common), 'gemm_mlp_m128_n14336_k4096_reference': (None, common), 'gemv_decode_reference': (None, common), 'gemv_decode_m16_n4096_k14336_reference': (None, common),
 'gemm_1024_reference': (None, common + ['transposed result']), 'gemm_2048_reference': (None, common + ['transposed result']),
 'gemm_swiglu_reference': (k_swi, common + swi)}
