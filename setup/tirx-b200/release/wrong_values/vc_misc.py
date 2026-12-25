from vc import *
from quant_formats import *
import sys
f32 = lambda x: np.asarray(x, 'float32')
def k_silu(o):
    D = o.D
    def kern(i, bug):
        x = f32(i['X']); a, b = x[:, :D], x[:, D:]
        if bug == 'gate and up swapped': a, b = b, a
        if bug == 'gate of the neighbouring column': a = np.roll(a, 1, 1)
        if bug == 'up of the neighbouring column': b = np.roll(b, 1, 1)
        if bug == 'gate pair halves swapped': a = a.reshape(-1, 2)[:, ::-1].reshape(a.shape)
        if bug == 'gate of column 0 of each 8': a = np.repeat(a[:, ::8], 8, 1)
        if bug == 'gate of column 0 of each 64': a = np.repeat(a[:, ::64], 64, 1)
        if bug == 'gate of the neighbouring row': a = np.roll(a, 1, 0)
        s = a / (1 + np.exp(-a))
        if bug == 'relu': s = np.maximum(a, 0)
        if bug == 'silu 0 below -10': s = np.where(a < -10, 0, s)
        if bug == 'silu 0 below -20': s = np.where(a < -20, 0, s)
        if bug == 'silu a above 5': s = np.where(a > 5, a, s)
        if bug == 'silu a/2 (tiny a formula) below 0.1': s = np.where(abs(a) < .1, a / 2, s)
        if bug == 'tanh form a(1+tanh(a/2))/2': s = f32(a * f32(.5) * (1 + np.tanh(a / 2)))
        if bug == 'silu rounded to FP16': s = s.astype('float16').astype('float32')
        if bug == 'sigmoid rounded to BF16, then truncated twice': s = f32(trunc_bf16(a * f32(trunc_bf16(1 / (1 + np.exp(-a))))))
        if bug == 'gelu-like sigmoid(1.702a)': s = a / (1 + np.exp(-1.702 * a))
        y = f32(s * b)
        if bug == 'product clamped to FP16 range': y = np.clip(y, -65504, 65504)
        if bug == 'low half of each pair keeps only its low byte': z = to_bf16(y).view('uint16').copy(); z[:, ::2] &= 0xFF; return {'Y': z.view(BF16)}
        return {'Y': trunc_bf16(y) if bug == 'result truncated' else to_bf16(y)}
    return kern, ['gate and up swapped', 'gate of the neighbouring column', 'up of the neighbouring column', 'gate pair halves swapped', 'gate of column 0 of each 8', 'gate of column 0 of each 64', 'gate of the neighbouring row', 'relu', 'silu 0 below -10', 'silu 0 below -20', 'silu a above 5', 'silu a/2 (tiny a formula) below 0.1', 'tanh form a(1+tanh(a/2))/2', 'silu rounded to FP16', 'sigmoid rounded to BF16, then truncated twice', 'gelu-like sigmoid(1.702a)', 'product clamped to FP16 range', 'low half of each pair keeps only its low byte', 'result truncated']
def k_rms(o):
    D = o.D
    def kern(i, bug):
        xr = i['XR'].copy(); x, r = f32(xr[0, :, :D]), f32(xr[1, :, :D]); w = f32(i['W']); z = x + r; q = z
        if bug == 'mean over x only': q = x
        n = {'last 32 columns not in the sum': D - 32, 'last 128 columns not in the sum': D - 128, 'sum over half the columns': D // 2}.get(bug, D)
        sq = q[:, :n] ** 2
        if bug == 'large rows scaled twice (|z| > 2^14 path)':  big = np.abs(z).max(1, keepdims=True) > 2**14; ms = f32(sq.sum(1, keepdims=True, dtype='float64') / D); ms = np.where(big, ms * 4, ms)
        else: ms = f32(sq.sum(1, keepdims=True, dtype='float64') / D)
        if bug == 'mean over half, divided by half': ms = f32((q[:, :D // 2] ** 2).mean(1, keepdims=True, dtype='float64'))
        if bug == 'squares in FP16': ms = f32((q.astype('float16') ** 2).astype('float32').sum(1, keepdims=True) / D)
        if bug == 'mean of the neighbouring row': ms = np.roll(ms, 1, 0)
        if bug == 'one mean for all rows': ms = ms * 0 + ms.mean()
        e = f32({'eps missing': 0, 'eps 1e-5': 1e-5, 'eps 1e-8': 1e-8}.get(bug, 1e-6))
        if bug == 'mean off by +0.004': ms = ms + f32(.004)
        rs = 1 / np.sqrt(ms + e)
        if bug == 'eps outside the root': rs = 1 / (np.sqrt(ms) + e)
        ww = w if bug == 'w instead of 1 + w' else 1 + np.roll(w, 1) if bug == 'w of the neighbouring column' else 1 + w
        y = z * rs * ww
        res = r if bug == 'residual not updated' else z
        xr[1, :, :D] = trunc_bf16(res) if bug == 'residual truncated' else to_bf16(res); xr[0, :, :D] = to_bf16(y)
        if bug == 'padding written': xr[:, :, D:] = 0
        return {'XR': xr}
    return kern, ['mean over x only', 'last 32 columns not in the sum', 'last 128 columns not in the sum', 'sum over half the columns', 'mean over half, divided by half', 'squares in FP16', 'mean of the neighbouring row', 'one mean for all rows', 'eps missing', 'eps 1e-5', 'eps 1e-8', 'eps outside the root', 'mean off by +0.004', 'large rows scaled twice (|z| > 2^14 path)', 'w instead of 1 + w', 'w of the neighbouring column', 'residual not updated', 'residual truncated', 'padding written']
def k_mxq(o):
    T, SC, B = o.T, o.SCALES, 32
    def kern(i, bug):
        x = f32(i['X']).reshape(T, SC, B)
        if bug == 'row 0 for every row': x = np.broadcast_to(x[:1], x.shape)
        if bug == 'neighbouring block': x = np.roll(x, 1, 1)
        a = np.abs(x); m = a.max(-1)
        if bug == 'max over 16 of 32': m = a[..., :16].max(-1)
        if bug == 'max over 31 of 32': m = a[..., :31].max(-1)
        if bug == 'max over even positions': m = a[..., ::2].max(-1)
        if bug == 'max without absolute value': m = np.maximum(x.max(-1), 0)
        p = m * o.INV_E4M3_MAX; s = ue8m0_ceil(p).astype(int)
        if bug == 'scale is always exponent + 1': s = np.where(p > 0, (p.view('uint32') >> 23).astype(int) + 1, 0)
        if bug == 'scale rounded down': s = (p.view('uint32') >> 23).astype(int)
        if bug == 'scale rounded to nearest': s = ue8m0_ceil(p / f32(np.sqrt(2))).astype(int)
        if bug == 'scale from amax / 448 with ceil(log2) in FP32': s = np.where(p > 0, np.ceil(np.log2(np.maximum(p, 1e-45)) + 1e-6) + 127, 0).astype(int); s = np.clip(s, 0, 254)
        inv = np.where(s == 0, 0.0, np.ldexp(1.0, 127 - s))
        if bug == 'zero block divides by zero (NaN codes)': inv = np.where(s == 0, np.nan, inv)
        if bug == 'zero block scale code 1': s = np.maximum(s, 1)
        q = np.clip(x.astype('float64') * inv[..., None], -448, 448); nan = np.isnan(q); q = np.nan_to_num(q); c = e4m3_encode(q)
        k = np.abs(q); V = E4M3_VALUES; mid = (V[1:] + V[:-1]) / 2; sg = np.where(np.signbit(q), 128, 0)
        if bug == 'ties away from zero': c = (np.searchsorted(mid, k, 'right') | sg).astype('uint8')
        if bug == 'ties toward zero': c = (np.searchsorted(mid, k, 'left') | sg).astype('uint8')
        if bug == 'codes truncated': c = (np.searchsorted(V, k, 'right') - 1 | sg).astype('uint8')
        if bug == 'subnormal codes flushed to zero': c = np.where((c & 0x78) == 0, 0, c).astype('uint8')
        if bug == 'sign dropped': c = c & 127
        c = np.where(nan, 0x7F, c).astype('uint8')
        if bug == 'bytes swapped in pairs': c = c.reshape(-1, 2)[:, ::-1].reshape(c.shape)
        s = s.astype('uint8')
        if bug == 'scales written column first': s = s.T.reshape(s.shape)
        return {'Q': o.pack(c, s)}
    return kern, ['row 0 for every row', 'neighbouring block', 'max over 16 of 32', 'max over 31 of 32', 'max over even positions', 'max without absolute value', 'scale is always exponent + 1', 'scale rounded down', 'scale rounded to nearest', 'scale from amax / 448 with ceil(log2) in FP32', 'zero block divides by zero (NaN codes)', 'zero block scale code 1', 'ties away from zero', 'ties toward zero', 'codes truncated', 'subnormal codes flushed to zero', 'sign dropped', 'bytes swapped in pairs', 'scales written column first']
def k_moe(o):
    T, E, G, PG, K = o.T, o.E, o.G, o.PER_GROUP, o.K
    def kern(i, bug):
        x, bi = f32(i['LOGITS']), f32(i['BIAS']); p = 1 / (1 + np.exp(-x)); s = p + bi
        if bug == 'sigmoid as 1 - 1/(1+exp(x))': p = 1 - 1 / (1 + np.exp(x)); s = p + bi
        if bug == 'bias ignored': s = p.copy()
        if bug == 'bias added to the logits': p2 = 1 / (1 + np.exp(-(x + bi))); s = p2
        if bug == 'scores rounded to BF16': s = f32(to_bf16(s))
        if bug == 'scores rounded to FP16': s = f32(s.astype('float16'))
        rev = bug == 'ties go to the higher id'
        gs = s.reshape(T, G, PG)
        t = np.sort(gs, 2)[:, :, ::-1]
        g = t[:, :, 0] + t[:, :, 1]
        if bug == 'group score from its best expert only': g = t[:, :, 0]
        if bug == 'group score from its best three': g = t[:, :, :3].sum(2)
        if bug == 'group score is the group sum': g = gs.sum(2)
        if bug == 'second best starts at 0': g = t[:, :, 0] + np.maximum(t[:, :, 1], 0)
        if bug == 'second best must be smaller than the best': 
            u = np.where(gs == t[:, :, :1], -np.inf, gs).max(2); g = t[:, :, 0] + np.where(np.isfinite(u), u, t[:, :, 0])
        od = (lambda a: a.shape[1] - 1 - np.argsort(-a[:, ::-1], 1, 'stable')) if rev else (lambda a: np.argsort(-a, 1, 'stable'))
        kg = {'five groups kept': 5, 'three groups kept': 3, 'no group filter': 8}.get(bug, 4)
        keep = np.zeros((T, G), bool); np.put_along_axis(keep, od(g)[:, :kg], True, 1)
        m = np.where(np.repeat(keep, PG, 1), s, 0 if bug == 'dropped groups masked with 0' else -np.inf)
        if bug == 'last expert of each group skipped': m = np.where(np.arange(E) % PG == PG - 1, -np.inf, m)
        if bug == 'maximum starts at 0 (negative scores never chosen)': m = np.where(m <= 0, -np.inf, m)
        ids = od(m)[:, :K]
        if bug == 'experts in id order': ids = np.sort(ids, 1)
        w = np.take_along_axis(s if bug == 'weights include the bias' else p, ids, 1); w = f32(2.5) * w / (w.sum(1, keepdims=True) + (f32(1e-6) if bug == 'eps 1e-6 in the weight sum' else 0))
        if bug == 'weights not scaled by 2.5': w = w / 2.5
        if bug == 'weights rounded to BF16': w = f32(to_bf16(w))
        return {'OUT': np.stack([ids.astype('int32'), np.ascontiguousarray(f32(w)).view('int32')], 1)}
    return kern, ['bias ignored', 'bias added to the logits', 'weights include the bias', 'sigmoid as 1 - 1/(1+exp(x))', 'scores rounded to BF16', 'scores rounded to FP16', 'ties go to the higher id', 'group score from its best expert only', 'group score from its best three', 'group score is the group sum', 'second best starts at 0', 'second best must be smaller than the best', 'three groups kept', 'five groups kept', 'no group filter', 'dropped groups masked with 0', 'maximum starts at 0 (negative scores never chosen)', 'last expert of each group skipped', 'experts in id order', 'eps 1e-6 in the weight sum', 'weights not scaled by 2.5', 'weights rounded to BF16']
def k_top(o):
    def kern(i, bug):
        out = np.empty((o.B, 2), 'int32')
        for b in range(o.B):
            p0 = i['PROBS'][b]; p = p0.astype('float64'); k, q, u = int(i['TOP_K'][b]), float(i['TOP_P'][b]), float(i['U'][b]); V = len(p)
            if bug == 'filters of row 0': k, q = int(i['TOP_K'][0]), float(i['TOP_P'][0])
            if bug == 'probabilities ranked in BF16': rk = to_bf16(p0).astype('float64')
            else: rk = p
            if bug == 'k + 1': k = min(k + 1, V)
            if bug == 'k capped at 1024': k = min(k, 1024)
            od = np.argsort(-rk, kind='stable'); r = rk[od]
            n = k if bug in ('exactly k kept (ties cut)', 'ties cut at k and at top-p') else int((rk >= r[k - 1]).sum())
            if bug == 'k = V keeps only p > 0': n = min(n, int((rk > 0).sum()))
            c = np.cumsum(p[od][:n]); tot = 1.0 if bug == 'top-p of the whole row, not of the rest' else c[-1]
            if q < 1 or bug == 'top-p applied at q = 1 too':
                at = int(np.searchsorted(c, q * tot, 'left')); at = min(at, n - 1)
                if bug == 'top-p drops the token that crosses the bound': at = max(at - 1, 0)
                n2 = at + 1
                if bug not in ('ties cut at top-p', 'ties cut at k and at top-p'): n2 = int((rk >= r[at]).sum())
                n = n2
            if bug == 'top-p ignored': n = int((rk >= r[k - 1]).sum())
            keep = np.zeros(V, bool); keep[od[:n]] = True
            if bug == 'draw in rank order': run = np.cumsum(p[od][:n]); t = int(od[min(np.searchsorted(run, u * run[-1], 'right'), n - 1)])
            else:
                run = np.cumsum(np.where(keep, p, 0)); T_ = 1.0 if bug == 'draw not renormalized' else run[-1]
                t = int(np.searchsorted(run, u * T_, 'left' if bug == 'first token with running sum >= u' else 'right')); t = min(t, V - 1)
            if bug == 'last token of the vocabulary never drawn': t = min(t, V - 2)
            if bug == 'count is k': n = k
            out[b] = t, n
        return {'OUT': out}
    return kern, ['filters of row 0', 'probabilities ranked in BF16', 'k + 1', 'k capped at 1024', 'exactly k kept (ties cut)', 'ties cut at top-p', 'ties cut at k and at top-p', 'k = V keeps only p > 0', 'top-p of the whole row, not of the rest', 'top-p applied at q = 1 too', 'top-p drops the token that crosses the bound', 'top-p ignored', 'draw in rank order', 'draw not renormalized', 'first token with running sum >= u', 'last token of the vocabulary never drawn', 'count is k']
def k_rope(o):
    def kern(i, bug):
        of, pos, tb = (i[n].astype('int64') for n in ('OFFSETS', 'POS', 'PAGE_TABLE')); T, P = o.T, o.PAGE; cnt = int(of[-1]); t = np.arange(cnt)
        sq = np.searchsorted(of, t, 'right') - 1
        if bug == 'first token given to the previous sequence': sq = np.maximum(np.searchsorted(of, t, 'left') - 1, 0)
        if bug == 'sequence advances by one at most per token (empty)':
            g = 0
            for x in t:
                if g < o.B - 1 and x >= of[g + 1]: g += 1
                sq[x] = g
        p = pos[sq] + t - of[sq]
        if bug == 'cached length ignored': p = t - of[sq]
        if bug == 'position one too high': p = p + 1
        if bug == 'position limited to 2048': p = np.minimum(p, 2047)
        if bug == 'padding tokens appended to the last sequence' and cnt < T:
            t = np.arange(T); sq = np.concatenate([sq, np.full(T - cnt, o.B - 1)]); p = pos[sq] + t - of[sq]; p = np.minimum(p, o.MAXL - 1)
        rp = i['ROPE']; pr = p
        if bug == 'rotation by the packed index': pr = t
        if bug == 'rotation by the position in the chunk': pr = t - of[sq]
        if bug == 'rotation read past half the table': pr = p % 2048
        cs, sn = rp[np.minimum(pr, o.MAXL - 1), None, :, 0], rp[np.minimum(pr, o.MAXL - 1), None, :, 1]
        if bug == 'cos and sin rounded to BF16': cs, sn = f32(to_bf16(cs)), f32(to_bf16(sn))
        if bug == 'cos and sin rounded to FP16': cs, sn = f32(cs.astype('float16')), f32(sn.astype('float16'))
        if bug == 'sine sign flipped': sn = -sn
        k = f32(i['K_NEW'][t]); H = o.HALF; v = i['V_NEW'][t]
        if bug == 'neighbouring pairs (2i, 2i+1)':
            lo, hi = k[..., ::2], k[..., 1::2]; key = np.empty_like(k); key[..., ::2] = lo * cs - hi * sn; key[..., 1::2] = hi * cs + lo * sn
        else: lo, hi = k[..., :H], k[..., H:]; key = np.concatenate([lo * cs - hi * sn, hi * cs + lo * sn], -1)
        if bug == 'values rotated too': a, b = f32(v)[..., :H], f32(v)[..., H:]; v = to_bf16(np.concatenate([a * cs - b * sn, b * cs + a * sn], -1))
        if bug == 'heads reversed': key = key[:, ::-1]
        sl = p // P
        if bug == 'page slot from the packed index': sl = (t // P) % o.MAXP
        if bug == 'page slot rounded up': sl = np.minimum((p + P - 1) // P, o.MAXP - 1)
        pg = tb.ravel()[np.minimum(sq * tb.shape[1] + sl, tb.size - 1)]  # a slot past the row is the next entry in memory, as a kernel reads it
        if bug == 'pages consecutive from the first': pg = (tb[sq, 0] + sl) % o.P
        if bug == 'page table of sequence 0': pg = tb[0, sl]
        c = i['KV_CACHE'].copy(); m = pg >= 0
        if bug == 'rest of the last page cleared':
            for b in range(o.B):
                e = pos[b] + of[b + 1] - of[b]
                if e % P: c[:, tb[b, e // P], e % P:] = 0
        c[0, pg[m], p[m] % P] = (trunc_bf16(key) if bug == 'keys truncated' else to_bf16(key))[m]; c[1, pg[m], p[m] % P] = v[m]
        if bug == 'keys and values swapped': c[0, pg, p % P], c[1, pg, p % P] = v, to_bf16(key)
        return {'KV_CACHE': c}
    return kern, ['first token given to the previous sequence', 'sequence advances by one at most per token (empty)', 'cached length ignored', 'position one too high', 'position limited to 2048', 'padding tokens appended to the last sequence', 'rotation by the packed index', 'rotation by the position in the chunk', 'rotation read past half the table', 'cos and sin rounded to BF16', 'cos and sin rounded to FP16', 'sine sign flipped', 'neighbouring pairs (2i, 2i+1)', 'values rotated too', 'heads reversed', 'page slot from the packed index', 'page slot rounded up', 'pages consecutive from the first', 'page table of sequence 0', 'rest of the last page cleared', 'keys truncated', 'keys and values swapped']
J = {'mxfp8_reference': k_mxq, 'mxfp8_quantize_t512_d14336_reference': k_mxq, 'moe_routing_reference': k_moe, 'top_k_top_p_reference': k_top, 'rope_kv_append_reference': k_rope,
     'silu_mul_reference': k_silu, 'silu_and_mul_t512_d14336_reference': k_silu, 'add_rmsnorm_reference': k_rms, 'add_rmsnorm_t768_d7168_reference': k_rms}
