"""NVFP4 quantization with one mistake each."""
from vc import *
from quant_formats import E2M1_VALUES, E4M3_VALUES, e2m1_encode, e4m3_encode

MISTAKES = ['row 0 for every row', 'block 0 for every block', 'neighbouring block', 'max over 8 of 16 values', 'max over last 8 values',
            'max without absolute value', 'ignores the global scale', 'scale subnormals become zero', 'scale rounded down', 'scale overflow gives NaN',
            'ties round away from zero', 'ties round toward zero', 'codes rounded down', 'sign dropped', 'values above the maximum wrap',
            'nibbles swapped', 'scales written block-column first']


def k_nvq(o):
    T, SC, B = o.T, o.SCALES, 16

    def kern(i, bug):
        x = np.asarray(i['X'], dtype='float32').reshape(T, SC, B); g = np.float32(i['G'][0])
        if bug == 'row 0 for every row': x = np.broadcast_to(x[:1], x.shape)
        if bug == 'block 0 for every block': x = np.broadcast_to(x[:, :1], x.shape)
        if bug == 'neighbouring block': x = np.roll(x, 1, axis=1)
        if bug == 'ignores the global scale': g = np.float32(1)
        a = np.abs(x); m = a.max(-1)
        if bug == 'max over 8 of 16 values': m = a[..., :8].max(-1)
        if bug == 'max over last 8 values': m = a[..., 8:].max(-1)
        if bug == 'max without absolute value': m = np.maximum(x.max(-1), 0)
        s = (g * (m / np.float32(6))).astype('float32'); sc = e4m3_encode(s)
        if bug == 'scale subnormals become zero': sc = np.where(s < 2.0**-6, 0, sc).astype('uint8')
        if bug == 'scale rounded down': sc = (np.searchsorted(E4M3_VALUES[:0x7F], np.minimum(s, 448), side='right') - 1).astype('uint8')
        if bug == 'scale overflow gives NaN': sc = np.where(s >= 464, 0x7F, sc).astype('uint8')
        sv = E4M3_VALUES[np.where(sc < 0x7F, sc, 0)]; safe = np.where(sv > 0, sv, 1).astype('float32')
        r = np.where(sv > 0, g / safe, 0).astype('float32')
        q = np.clip(np.nan_to_num((x * r[..., None]).astype('float32'), nan=0.0), -1e30, 1e30).astype('float32')
        c = e2m1_encode(q); mid = (E2M1_VALUES[1:] + E2M1_VALUES[:-1]) / 2; k = np.abs(q); n = None
        if bug == 'ties round away from zero': n = np.searchsorted(mid, k, side='right')
        if bug == 'ties round toward zero': n = np.searchsorted(mid, k, side='left')
        if bug == 'codes rounded down': n = np.clip(np.searchsorted(E2M1_VALUES, k, side='right') - 1, 0, 7)
        if n is not None: c = (n | np.where(np.signbit(q), 8, 0)).astype('uint8')
        if bug == 'sign dropped': c = c & 7
        if bug == 'values above the maximum wrap': c = np.where(np.abs(q) > 6.5, c & 8, c).astype('uint8')
        if bug == 'nibbles swapped': c = c.reshape(T, SC, 8, 2)[..., ::-1].reshape(T, SC, B)
        if bug == 'scales written block-column first': sc = sc.reshape(-1)[np.arange(T * SC).reshape(SC, T).T.reshape(-1)].reshape(T, SC)
        return {'Q': o.pack(c.astype('uint8'), sc.astype('uint8'))}
    return kern, MISTAKES


J = {'nvfp4_reference': k_nvq, 'nvfp4_quantize_t512_d14336_reference': k_nvq}
