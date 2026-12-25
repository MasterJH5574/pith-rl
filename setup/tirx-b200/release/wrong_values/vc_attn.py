from vc import *
import attention_oracle as ao, sys
def soft(q, k, v, lo, hi, scale, bug):
    q, k, v = (np.asarray(x, 'float32') for x in (q, k, v)); out = np.empty((len(q), v.shape[1]), 'float32'); idx = np.arange(len(k))
    if bug == 'Q x scale rounded to BF16': q = to_bf16(q * np.float32(scale)).astype('float32'); scale = 1.0
    for s0 in range(0, len(q), 128):
        sl = slice(s0, s0 + 128); f, l = int(lo[sl].min()), int(max(hi[sl].max(), lo[sl].min() + 1)); j = idx[f:l]
        s = (q[sl] @ k[f:l].T) * np.float32(scale)
        if bug == 'scores rounded to BF16': s = to_bf16(s).astype('float32')
        ok = (j >= lo[sl, None]) & (j < hi[sl, None]); s = np.where(ok, s, -np.inf)
        m = s.max(1, keepdims=True)
        if bug == 'running maximum starts at 0': m = np.maximum(m, 0)
        if bug == 'exp without subtracting the maximum': m = 0
        p = np.exp((s - m).astype('float32')); p = np.where(p < 2.0**-126, 0, p).astype('float32')
        out[sl] = (p @ v[f:l]) / p.sum(1, keepdims=True)
    return out
num = ['running maximum starts at 0', 'exp without subtracting the maximum', 'scores rounded to BF16', 'Q x scale rounded to BF16', 'scale 1/sqrt(D) missing']
heads = ['KV head h % HKV', 'KV head 0 for every query head', 'neighbouring KV head']
def kvh(h, HQ, HKV, bug): return h % HKV if bug == heads[0] else 0 if bug == heads[1] else (h // (HQ // HKV) + 1) % HKV if bug == heads[2] else h // (HQ // HKV)
def k_pre(o):
    S, HQ, HKV, D, W = o.PREFILL
    def kern(i, bug):
        r = np.arange(S); lo, hi = np.maximum(0, r - W + 1), r + 1
        if bug == 'row does not attend itself': hi = np.maximum(r, 1)
        if bug == 'row attends the next key': hi = np.minimum(r + 2, S)
        if bug == 'causal by tiles of 16 rows': hi = np.minimum(r // 16 * 16 + 16, S)
        if bug == 'no causal mask in the last tile of 128': hi = np.where(r >= S - 128, S, hi)
        if bug == 'first key dropped': lo = np.maximum(lo, np.minimum(1, r))
        if bug == 'window one key short': lo = np.maximum(0, r - W + 2)
        if bug == 'window one key long': lo = np.maximum(0, r - W)
        if bug == 'window start rounded down to 64': lo = lo // 64 * 64
        if bug == 'window start rounded up to 64': lo = np.minimum(-(-lo // 64) * 64, r)
        sc = 1.0 if bug == num[4] else o.SCALE; out = np.empty((S, HQ, D), 'float32')
        for h in range(HQ):
            g = kvh(h, HQ, HKV, bug); out[:, h] = soft(i['Q'][:, h], i['K'][:, g], i['V'][:, g], lo, hi, sc, bug)
        return {'O': to_bf16(out)}
    b = num + (heads if HKV > 1 else []) + ['row does not attend itself', 'row attends the next key', 'causal by tiles of 16 rows', 'no causal mask in the last tile of 128']
    return kern, b + (['window one key short', 'window one key long', 'window start rounded down to 64', 'window start rounded up to 64'] if W < S else ['first key dropped'])
def k_var(o):
    TT, HQ, HKV, D = o.TT, o.HQ, o.HKV, o.D
    def kern(i, bug):
        cu = i['CU_SEQLENS'].astype('int64'); r = np.arange(TT); n = np.searchsorted(cu[1:], r, 'right')
        if bug == 'first row given to the previous sequence': n = np.clip(np.searchsorted(cu[1:], r, 'left'), 0, 6)
        if bug == 'sequence advances by one at most per row (empty)':
            g = 0; n = np.empty(TT, 'int64')
            for x in r:
                if g < 6 and x >= cu[g + 1]: g += 1
                n[x] = g
        lo, hi = cu[n], r + 1
        if bug == 'sequence of the 64-row tile\'s first row': lo = np.minimum(cu[np.searchsorted(cu[1:], r // 64 * 64, 'right')], r)
        if bug == 'attends from row 0': lo = lo * 0
        if bug == 'start rounded down to 64': lo = lo // 64 * 64
        if bug == 'start one key early': lo = np.maximum(lo - 1, 0)
        if bug == 'start one key late': lo = np.minimum(lo + 1, r)
        if bug == 'row does not attend itself': hi = np.maximum(r, lo + 1)
        if bug == 'row attends the next key': hi = np.minimum(r + 2, TT)
        if bug == 'row attends the next key of its sequence': hi = np.minimum(r + 2, cu[n + 1])
        if bug == 'no causal mask in the last 16 rows of a sequence': hi = np.where(r >= cu[n + 1] - 16, cu[n + 1], hi)
        lo = np.minimum(lo, r); hi = np.maximum(hi, lo + 1)
        sc = 1.0 if bug == num[4] else o.SCALE; out = np.empty((TT, HQ, D), 'float32')
        for h in range(HQ):
            g = kvh(h, HQ, HKV, bug); out[:, h] = soft(i['Q'][:, h], i['K'][:, g], i['V'][:, g], lo, hi, sc, bug)
        return {'O': to_bf16(out)}
    return kern, num + heads + ['first row given to the previous sequence', 'sequence advances by one at most per row (empty)', "sequence of the 64-row tile's first row", 'attends from row 0', 'start rounded down to 64', 'start one key early', 'start one key late', 'row does not attend itself', 'row attends the next key', 'row attends the next key of its sequence', 'no causal mask in the last 16 rows of a sequence']
def k_pg(o):
    B, PG, MAXP = o.B, o.PAGE, o.MAXP; mla = hasattr(o, 'DC')
    def kern(i, bug):
        t, L = i['PAGE_TABLE'].astype('int64'), i['KV_LEN'].astype('int64')
        if mla: q = np.concatenate([i['Q_NOPE'].astype('float32'), i['Q_PE'].astype('float32')], -1)
        else: q = i['Q']
        H = q.shape[1]; out = np.empty((B, H, o.DC if mla else o.D), 'float32'); sc = 1.0 if bug == num[4] else o.SCALE
        for b in range(B):
            n = int(L[b]); tb = t[b].copy()
            if bug == 'length of sequence 0 for all': n = int(L[0]); n = min(n, int((tb >= 0).sum()) * PG)
            if bug == 'newest key dropped': n -= 1
            if bug == 'one key past the end': n = min(n + 1, int((tb >= 0).sum()) * PG)
            if bug == 'length rounded up to a page': n = -(-n // PG) * PG
            if bug == 'length rounded down to a page': n = n // PG * PG
            if bug == 'length rounded down to 16': n = n // 16 * 16
            if bug == 'length rounded up to 16': n = -(-n // 16) * 16
            if bug == 'at most 63 pages read': n = min(n, 63 * PG)
            if bug == 'at most 60 pages read': n = min(n, 60 * PG)
            c = -(-n // PG); p = tb[:c]
            if bug == 'pages consecutive from the first': p = (tb[0] + np.arange(c)) % o.P
            if bug == 'neighbouring page': p = np.roll(p, 1)
            lo, hi = np.zeros(H, 'int64'), np.full(H, n)
            if bug == 'oldest key dropped': lo = lo + 1
            g = lambda a: a[p].reshape((-1,) + a.shape[2:])[:n].astype('float32')
            if mla:
                ck, kp = g(i['CKV']), g(i['KPE'])
                if bug == 'positional part missing': kp = kp * 0
                if bug == 'positional channels 32-63 missing': kp = kp * (np.arange(64) < 32)
                if bug == 'content channel 0-15 missing in the key': kk = ck * (np.arange(512) >= 16)
                else: kk = ck
                if bug == 'scale 1/sqrt(512)': sc = 512**-.5
                out[b] = soft(q[b], np.concatenate([kk, kp], -1), ck, lo, hi, sc, bug)
            else:
                k, v = g(i['K_CACHE']), g(i['V_CACHE'])
                for h in range(H):
                    x = kvh(h, o.HQ, o.HKV, bug); out[b, h] = soft(q[b, h:h+1], k[:, x], v[:, x], lo[:1], hi[:1], sc, bug)[0]
        return {'O': to_bf16(out)}
    return kern, num + ([] if mla else heads) + ['length of sequence 0 for all', 'newest key dropped', 'oldest key dropped', 'one key past the end', 'length rounded up to a page', 'length rounded down to a page', 'length rounded down to 16', 'length rounded up to 16', 'at most 63 pages read', 'at most 60 pages read', 'pages consecutive from the first', 'neighbouring page'] + (['positional part missing', 'positional channels 32-63 missing', 'content channel 0-15 missing in the key', 'scale 1/sqrt(512)'] if mla else [])
J = {'gqa_varlen_prefill_reference': k_var, 'mla_decode_reference': k_pg, 'paged_gqa_decode_reference': k_pg, 'paged_gqa_decode_b64_hq32_hkv8_d128_p16_reference': k_pg,
     'gqa_causal_prefill_reference': k_pre, 'gqa_window_attention_reference': k_pre, 'gqa_window_attention_s8192_hq4_hkv1_d256_w512_reference': k_pre, 'gqa_prefill_d256_reference': k_pre}
