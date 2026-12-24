from vc import *
import sys
f32 = lambda x: np.asarray(x, 'float32')
def terms(o, i, bug, kda):
    q, k, v, a, b = (f32(i[n]) for n in 'QKVAB'); al, dt = f32(i['A_LOG']), f32(i['DT_BIAS'])
    eps = {'eps missing': 0, 'eps 1e-5': 1e-5, 'eps 1e-8': 1e-8}.get(bug, 1e-6)
    def nrm(x):
        s = x * x
        if bug == 'norm over 120 of 128 channels': s = s[..., :120]
        s = s.sum(-1, keepdims=True, dtype='float32')
        if bug == 'eps outside the root': return x / (np.sqrt(s) + f32(1e-6))
        if bug == 'max(norm, eps) instead of eps in the root': return x / np.maximum(np.sqrt(s), f32(1e-6))
        return x * (1 / np.sqrt(s + f32(eps)))
    raw = o.__name__ == 'gdn_prefill_reference'      # this task has no q/k normalization
    qn, kn = (q, k) if raw and bug != 'q and k L2-normalized' else (nrm(q), nrm(k))
    if bug == 'k not normalized': kn = k
    if bug != 'q without 1/sqrt(D)': qn = qn * f32(o.SCALE)
    if bug == 'A_LOG of head 0': al = np.broadcast_to(al[:1], al.shape)
    if bug == 'DT_BIAS missing': dt = dt * 0
    if bug == 'DT_BIAS of channel 0' : dt = np.broadcast_to(dt[:, :1], dt.shape)
    x = a + dt; sp = np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))
    if bug == 'softplus as exp(x)': sp = np.exp(x)
    if bug == 'softplus as max(x, 0)': sp = np.maximum(x, 0)
    if bug == 'softplus 0 below -10': sp = np.where(x < -10, 0, sp)
    if bug == 'softplus as x above 5': sp = np.where(x > 5, x, sp)
    e = np.exp(al); lg = -(e[:, None] if kda else e) * sp
    if bug == 'decay of channel 0 for every channel': lg = np.broadcast_to(lg[..., :1], lg.shape)
    if bug == 'mean decay for every channel': lg = np.broadcast_to(lg.mean(-1, keepdims=True), lg.shape)
    g = np.exp(lg).astype('float32'); be = f32(1 / (1 + np.exp(-b)))
    if bug == 'beta missing': be = be * 0 + 1
    if bug == 'beta as BF16': be = to_bf16(be).astype('float32')
    if bug == 'beta clipped to [0.01, 0.99]': be = np.clip(be, f32(.01), f32(.99))
    if not kda: g = g[..., None]
    return qn, kn, v, g, be
def step(h, q, k, v, g, be, bug):   # h [..,D,D], g [..,1 or D]
    d = h * g[..., None, :]
    src = h if bug == 'u from the state before decay' else d
    u = (src @ k[..., None])[..., 0]
    n = d + ((be[..., None] * (v - u))[..., None]) * k[..., None, :]
    if bug == 'decay after the write': n = (h + ((be[..., None] * (v - (h @ k[..., None])[..., 0]))[..., None]) * k[..., None, :]) * g[..., None, :]
    if bug == 'state row 127 not updated': n[..., 127, :] = d[..., 127, :]
    if bug == 'state rounded to BF16': n = to_bf16(n).astype('float32')
    r = h if bug == 'output from the old state' else d if bug == 'output from the decayed state' else n
    return n, (r @ q[..., None])[..., 0]
gen = ['eps missing', 'eps 1e-5', 'eps 1e-8', 'eps outside the root', 'norm over 120 of 128 channels', 'k not normalized', 'A_LOG of head 0', 'DT_BIAS missing', 'softplus as exp(x)', 'softplus as max(x, 0)', 'softplus 0 below -10', 'softplus as x above 5',
       'beta missing', 'beta as BF16', 'beta clipped to [0.01, 0.99]', 'u from the state before decay', 'decay after the write', 'state row 127 not updated', 'state rounded to BF16', 'output from the old state', 'output from the decayed state', 'state transposed']
kd = ['decay of channel 0 for every channel', 'mean decay for every channel', 'DT_BIAS of channel 0']
def k_dec(o):
    kda = 'kda' in o.__name__; D = o.D; ver = 'verify' in o.__name__
    def kern(i, bug):
        t = terms(o, i, bug, kda); S = i['S'].copy()
        if ver:
            h = i['S0']
            for j in range(o.T):
                if bug == 'every token from S0': h = i['S0']
                h, y = step(h, *(x[:, j] for x in t), bug); S[:, j, ..., :D] = np.swapaxes(h, -1, -2) if bug == 'state transposed' else h; S[:, j, ..., D] = y
                if bug == 'only the last state written' and j < o.T - 1: S[:, j, ..., :D] = np.nan
        else:
            h, y = step(S[..., :D].copy(), *t, bug); S[..., :D] = np.swapaxes(h, -1, -2) if bug == 'state transposed' else h; S[..., D] = y
        if bug == 'padding written': S[..., D + 1:] = 0
        return {'S': S}
    return kern, gen + ['padding written'] + (kd if kda else []) + (['every token from S0', 'only the last state written'] if ver else [])
def k_pre(o):
    kda = 'kda' in o.__name__; D = o.D; CU = o.CU
    def kern(i, bug):
        q, k, v, g, be = terms(o, i, bug, kda); out = np.empty((o.TT, o.H, D), 'float32'); st = np.empty((o.NS, o.H, D, D), 'float32'); h = None
        for n in range(o.NS):
            if not (bug == 'state carried into the next sequence' and n): h = i['S0'][0 if bug == 'S0 of sequence 0 for all' else n].copy()
            if bug == 'S0 ignored': h = h * 0
            end = CU[n + 1]
            for t in range(CU[n], end):
                if bug == 'last partial chunk of 64 skipped in the state' and t == CU[n] + (end - CU[n]) // 64 * 64: st[n] = h; 
                if bug == 'chunk reset at multiples of 1024 rows' and t % 1024 == 0: h = i['S0'][n].copy()
                if bug and bug.startswith('u ignores earlier tokens of the chunk of 16'):
                    if (t - CU[n]) % 16 == 0: h0 = h.copy(); gg = np.ones_like(g[t])
                    gg = gg * g[t]; u = ((h0 * gg[:, None, :]) @ k[t][..., None])[..., 0]
                    h = h * g[t][:, None, :] + (be[t][:, None] * (v[t] - u))[..., None] * k[t][:, None, :]; out[t] = (h @ q[t][..., None])[..., 0]; continue
                h, out[t] = step(h, q[t], k[t], v[t], g[t], be[t], bug)
            if not (bug == 'last partial chunk of 64 skipped in the state' and (end - CU[n]) % 64): st[n] = h
        if bug == 'output one token late': out[1:] = out[:-1].copy()
        if bug == 'state transposed': st = np.swapaxes(st, -1, -2)
        if bug == 'token 62 of a chunk of 64 sees token 63': out[62:-1:64] = out[63::64][:len(out[62:-1:64])]
        return {'OUT': o.join(to_bf16(out), st)}
    return kern, [b for b in gen if not (not kda and ('eps' in b or 'norm' in b)) and b not in ('state row 127 not updated', 'state rounded to BF16', 'beta as BF16', 'eps 1e-8')] + (kd if kda else []) + ['state carried into the next sequence', 'S0 ignored', 'S0 of sequence 0 for all', 'last partial chunk of 64 skipped in the state', 'u ignores earlier tokens of the chunk of 16', 'output one token late'] + ([] if kda else ['q and k L2-normalized'])
J = {'gdn_decode_reference': k_dec, 'kda_decode_reference': k_dec, 'gdn_verify_reference': k_dec, 'gdn_prefill_reference': k_pre, 'kda_prefill_reference': k_pre}
