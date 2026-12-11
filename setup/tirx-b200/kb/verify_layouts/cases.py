"""Inputs and checks for the probe kernels (NumPy only; no txl, no GPU).

A case names a kernel (kernels.py builder and its arguments), its uint32 inputs and a check that
compares the kernel's outputs with what ../ptx_layouts.py says the instruction does. The inputs
encode element coordinates (ldmatrix, stmatrix, tcgen05.ld/st, data path) or are random small
integers whose products are exact (mma), so a wrong mapping cannot pass by accident.
"""
from dataclasses import dataclass
import numpy as np

import ptx_layouts as L

RNG_SEED = 20261211


@dataclass
class Case:
    name: str
    builder: str
    args: tuple
    inputs: dict
    outputs: dict          # name -> number of uint32 words
    check: object          # check(outputs) -> list of problems (empty = passed)
    covers: tuple          # ptx_layouts tags this case verifies


# ------------------------------------------------------------------ element encodings
def _bf16(values):
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype(np.uint32)


def _f16(values):
    return np.asarray(values, np.float16).view(np.uint16).astype(np.uint32)


def _tf32(values):
    return np.asarray(values, np.float32).view(np.uint32).astype(np.uint32)


def _fp8(values, kind):
    table = {'e4m3': {0: 0x00, 1: 0x38, 2: 0x40, 3: 0x44, 4: 0x48},
             'e5m2': {0: 0x00, 1: 0x3C, 2: 0x40, 3: 0x42, 4: 0x44}}[kind]
    out = []
    for v in np.asarray(values).ravel():
        code = table[abs(int(v))]
        out.append(code | (0x80 if v < 0 else 0))
    return np.array(out, np.uint32).reshape(np.shape(values))


def _int(values, bits):
    return (np.asarray(values, np.int64) & ((1 << bits) - 1)).astype(np.uint32)


ENCODE = {'f16': (_f16, 16), 'bf16': (_bf16, 16), 'tf32': (_tf32, 32), 'e4m3': (lambda v: _fp8(v, 'e4m3'), 8),
          'e5m2': (lambda v: _fp8(v, 'e5m2'), 8), 's8': (lambda v: _int(v, 8), 8), 's4': (lambda v: _int(v, 4), 4)}


def pack(fragment, matrix, encode):
    """Lane-major registers holding `matrix` (rows x cols) as `fragment` lays it out."""
    per = fragment.per_register()
    nregs = -(-fragment.elements // per)
    regs = np.zeros((32, nregs), np.uint64)
    codes = encode(matrix)
    for lane in range(32):
        for i in range(fragment.elements):
            r, c = fragment.coord(lane, i)
            regs[lane, i // per] |= np.uint64(int(codes[r, c])) << np.uint64((i % per) * fragment.bits)
    return regs.astype(np.uint32).ravel()


def unpack_c(fragment, words, kind):
    """The rows x cols matrix a C/D fragment's lane-major registers hold."""
    out = np.full((fragment.rows, fragment.cols), np.nan)
    words = np.asarray(words, np.uint32).reshape(32, -1)
    for lane in range(32):
        for i in range(fragment.elements):
            r, c = fragment.coord(lane, i)
            if kind == 'f32':
                value = words[lane, i:i + 1].view(np.float32)[0]
            elif kind == 's32':
                value = words[lane, i:i + 1].view(np.int32)[0]
            else:  # f16x2: c0,c1 in register 0, c2,c3 in register 1, low half first
                half = (int(words[lane, i // 2]) >> (16 * (i % 2))) & 0xFFFF
                value = np.array([half], np.uint16).view(np.float16)[0]
            out[r, c] = value
    return out


FRAG = {f.tag: f for f in L.MMA_FRAGMENTS}

# name, ptx, A tag, B tag, C tag, element type, accumulator, k
MMA_VARIANTS = [
    ('m16n8k4.tf32', 'mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32',
     'mma-1684-A-tf32', 'mma-1684-B-tf32', 'mma-1684-C-f32', 'tf32', 'f32'),
    ('m16n8k8.tf32', 'mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32',
     'mma-1688-A-tf32', 'mma-1688-B-tf32', 'mma-1688-C-f32', 'tf32', 'f32'),
    ('m16n8k8.f16', 'mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32',
     'mma-1688-A-f16', 'mma-1688-B-f16', 'mma-1688-C-f32', 'f16', 'f32'),
    ('m16n8k8.bf16', 'mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32',
     'mma-1688-A-f16', 'mma-1688-B-f16', 'mma-1688-C-f32', 'bf16', 'f32'),
    ('m16n8k16.f16', 'mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32',
     'mma-16816-A-f16', 'mma-16816-B-f16', 'mma-16816-C', 'f16', 'f32'),
    ('m16n8k16.bf16', 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32',
     'mma-16816-A-f16', 'mma-16816-B-f16', 'mma-16816-C', 'bf16', 'f32'),
    ('m16n8k16.f16acc', 'mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16',
     'mma-16816-A-f16', 'mma-16816-B-f16', 'mma-16816-C', 'f16', 'f16'),
    ('m16n8k16.s8', 'mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32',
     'mma-16816-A-i8', 'mma-16816-B-i8', 'mma-16816-C-i8', 's8', 's32'),
    ('m16n8k32.s8', 'mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32',
     'mma-16832-A-i8', 'mma-16832-B-i8', 'mma-16832-C', 's8', 's32'),
    ('m16n8k32.e4m3', 'mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32',
     'mma-16832-A-i8', 'mma-16832-B-i8', 'mma-16832-C', 'e4m3', 'f32'),
    ('m16n8k32.e5m2', 'mma.sync.aligned.m16n8k32.row.col.f32.e5m2.e5m2.f32',
     'mma-16832-A-i8', 'mma-16832-B-i8', 'mma-16832-C', 'e5m2', 'f32'),
    ('m16n8k32.s4', 'mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32',
     'mma-16832-A-i4', 'mma-16832-B-i4', 'mma-16832-C', 's4', 's32'),
    ('m16n8k64.s4', 'mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32',
     'mma-16864-A-i4', 'mma-16864-B-i4', 'mma-16864-C', 's4', 's32'),
]


def _values(rng, shape, kind):
    hi = {'s4': 7, 's8': 9, 'e4m3': 4, 'e5m2': 4}.get(kind, 8)
    lo = -8 if kind == 's4' else -hi
    return rng.integers(lo, hi + 1, size=shape)


def _acc_words(c, acc):
    if acc == 'f32':
        return np.asarray(c, np.float32).view(np.uint32)
    if acc == 's32':
        return np.asarray(c, np.int32).view(np.uint32)
    raise ValueError(acc)


def _mma_cases(rng):
    cases = []
    for name, ptx, ta, tb, tc, kind, acc in MMA_VARIANTS:
        fa, fb, fc = FRAG[ta], FRAG[tb], FRAG[tc]
        enc, _ = ENCODE[kind]
        a = _values(rng, (fa.rows, fa.cols), kind)
        b = _values(rng, (fb.rows, fb.cols), kind)
        c = rng.integers(-64, 65, size=(16, 8))
        expected = a @ b + c
        if acc == 'f16':
            creg = np.zeros((32, 2), np.uint32)
            ch = _f16(c)
            for lane in range(32):
                for i in range(4):
                    r, col = fc.coord(lane, i)
                    creg[lane, i // 2] |= np.uint32(int(ch[r, col]) << (16 * (i % 2)))
            creg, nc = creg.ravel(), 2
        else:
            creg = np.zeros((32, 4), np.uint32)
            words = _acc_words(c, acc)
            for lane in range(32):
                for i in range(4):
                    r, col = fc.coord(lane, i)
                    creg[lane, i] = words[r, col]
            creg, nc = creg.ravel(), 4
        ar, br = pack(fa, a, enc), pack(fb, b, enc)

        def check(out, fc=fc, acc=acc, expected=expected):
            got = unpack_c(fc, out['DR'], acc)
            bad = np.argwhere(got != expected)
            return [f'D[{r},{c}] = {got[r, c]} expected {expected[r, c]}' for r, c in bad[:5]] + (
                [f'{len(bad)} mismatches'] if len(bad) else [])
        cases.append(Case(f'mma-regs {name}', 'mma_regs', (ptx, len(ar) // 32, len(br) // 32, nc, acc),
                          {'AR': ar, 'BR': br, 'CR': creg}, {'DR': 32 * nc}, check, (ta, tb, tc)))
    return cases


# A (16 x 32 bytes) and B^T (8 x 32 bytes) row-major in shared memory, fed by ldmatrix.
LDM_MMA = [
    ('m16n8k16.f16', 'mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32', 'f16', 16, 'mma-16816-C', 'f32'),
    ('m16n8k8.tf32', 'mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32', 'tf32', 8, 'mma-1688-C-f32', 'f32'),
    ('m16n8k32.s8', 'mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32', 's8', 32, 'mma-16832-C', 's32'),
    ('m16n8k32.e4m3', 'mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32', 'e4m3', 32, 'mma-16832-C', 'f32'),
]


def _row_major_bytes(codes, bits):
    """Row-major byte image of a matrix of element codes (bits = 8, 16 or 32)."""
    width = bits // 8
    raw = np.zeros(codes.shape[0] * codes.shape[1] * width, np.uint8)
    flat = codes.ravel()
    for i, v in enumerate(flat):
        raw[i * width:(i + 1) * width] = np.frombuffer(int(v).to_bytes(width, 'little'), np.uint8)
    return raw.view(np.uint32)


def _ldm_mma_cases(rng):
    cases = []
    for name, ptx, kind, k, tc, acc in LDM_MMA:
        enc, bits = ENCODE[kind]
        a = _values(rng, (16, k), kind)
        b = _values(rng, (k, 8), kind)
        c = rng.integers(-64, 65, size=(16, 8))
        fc = FRAG[tc]
        expected = a @ b + c
        creg = np.zeros((32, 4), np.uint32)
        words = _acc_words(c, acc)
        for lane in range(32):
            for i in range(4):
                r, col = fc.coord(lane, i)
                creg[lane, i] = words[r, col]

        def check(out, fc=fc, acc=acc, expected=expected):
            got = unpack_c(fc, out['DR'], acc)
            bad = np.argwhere(got != expected)
            return [f'D[{r},{c}] = {got[r, c]} expected {expected[r, c]}' for r, c in bad[:5]] + (
                [f'{len(bad)} mismatches'] if len(bad) else [])
        covers = {'f16': ('mma-16816-A-f16', 'mma-16816-B-f16', 'mma-16816-C', 'ldmatrix-m8n8-b16'),
                  'tf32': ('mma-1688-A-tf32', 'mma-1688-B-tf32', 'mma-1688-C-f32', 'ldmatrix-m8n8-b16'),
                  's8': ('mma-16832-A-i8', 'mma-16832-B-i8', 'mma-16832-C', 'ldmatrix-m8n8-b16'),
                  'e4m3': ('mma-16832-A-i8', 'mma-16832-B-i8', 'mma-16832-C', 'ldmatrix-m8n8-b16')}[kind]
        cases.append(Case(f'mma-ldmatrix {name}', 'mma_ldmatrix', (ptx, 4, acc),
                          {'SA': _row_major_bytes(enc(a), bits), 'SB': _row_major_bytes(enc(b.T), bits),
                           'CR': creg.ravel()}, {'DR': 128}, check, covers))
    return cases


# ------------------------------------------------------------------ ldmatrix / stmatrix
def _byte_image(code_of_offset):
    return np.array([code_of_offset(o) for o in range(512)], np.uint8).view(np.uint32)


def _ldmatrix_cases():
    cases = []
    # 16-bit elements: the code of each 16-bit slot is its index (byte offset / 2) in 0..255.
    image16 = np.arange(256, dtype=np.uint16).view(np.uint32)
    for num, nregs in (('x1', 1), ('x2', 2), ('x4', 4)):
        for trans in (False, True):
            ptx = f'ldmatrix.sync.aligned.m8n8.{num}{".trans" if trans else ""}.shared.b16'

            def check(out, nregs=nregs, trans=trans):
                regs = np.asarray(out['OUT'], np.uint32).reshape(32, nregs)
                problems = []
                for lane in range(32):
                    for j in range(nregs):
                        for half in range(2):
                            slot = (int(regs[lane, j]) >> (16 * half)) & 0xFFFF
                            row, col = L.ldmatrix_m8n8(lane, half, trans)
                            # row r of matrix j is the 16 bytes at lane 8j+r's address (byte 16*(8j+r)).
                            want = (8 * j + row) * 8 + col
                            if slot != want:
                                problems.append(f'lane {lane} r{j} half {half}: slot {slot} expected {want}')
                return problems[:5] + ([f'{len(problems)} mismatches'] if problems else [])
            cases.append(Case(f'ldmatrix m8n8.{num}{".trans" if trans else ""}.b16', 'ldmatrix_dump', (ptx, nregs),
                              {'SM': image16}, {'OUT': 32 * nregs}, check, ('ldmatrix-m8n8-b16',)))
    # 8-bit .m16n16 (.trans mandatory): two runs, the byte's offset low 8 bits, then its high bit.
    for num, nregs in (('x1', 2), ('x2', 4)):
        ptx = f'ldmatrix.sync.aligned.m16n16.{num}.trans.shared.b8'
        for part in (0, 1):
            image = _byte_image(lambda o, part=part: (o & 0xFF) if part == 0 else (o >> 8))

            def check(out, nregs=nregs, part=part):
                regs = np.asarray(out['OUT'], np.uint32).reshape(32, nregs)
                problems = []
                for lane in range(32):
                    for j in range(nregs):
                        matrix, reg = j // 2, j % 2
                        for byte in range(4):
                            value = (int(regs[lane, j]) >> (8 * byte)) & 0xFF
                            row, col = L.ldmatrix_m16n16_trans(lane, reg, byte)
                            # row r of matrix q is the 16 bytes at lane 16q+r's address (byte 16*(16q+r)).
                            offset = 16 * (16 * matrix + row) + col
                            want = (offset & 0xFF) if part == 0 else (offset >> 8)
                            if value != want:
                                problems.append(f'lane {lane} r{j} byte {byte}: {value} expected {want}')
                return problems[:5] + ([f'{len(problems)} mismatches'] if problems else [])
            cases.append(Case(f'ldmatrix m16n16.{num}.trans.b8 part{part}', 'ldmatrix_dump', (ptx, nregs),
                              {'SM': image}, {'OUT': 32 * nregs}, check, ('ldmatrix-m16n16-b8',)))
    # stmatrix m8n8 b16: register j half h of lane L holds the code 8*(4L+j)... (0..255).
    for num, nregs in (('x1', 1), ('x2', 2), ('x4', 4)):
        for trans in (False, True):
            ptx = f'stmatrix.sync.aligned.m8n8.{num}{".trans" if trans else ""}.shared.b16'
            regs = np.zeros((32, nregs), np.uint32)
            for lane in range(32):
                for j in range(nregs):
                    lo, hi = 2 * (4 * lane + j % 4), 2 * (4 * lane + j % 4) + 1
                    regs[lane, j] = lo | (hi << 16)

            def check(out, nregs=nregs, trans=trans):
                slots = np.asarray(out['OUT'], np.uint32).view(np.uint16)
                expected = np.zeros(256, np.uint16)
                for lane in range(32):
                    for j in range(nregs):
                        for half in range(2):
                            row, col = L.ldmatrix_m8n8(lane, half, trans)
                            expected[(8 * j + row) * 8 + col] = 2 * (4 * lane + j) + half
                bad = np.flatnonzero(slots != expected)
                return [f'slot {s}: {slots[s]} expected {expected[s]}' for s in bad[:5]] + (
                    [f'{len(bad)} mismatches'] if len(bad) else [])
            cases.append(Case(f'stmatrix m8n8.{num}{".trans" if trans else ""}.b16', 'stmatrix_dump', (ptx, nregs),
                              {'IN': regs.ravel()}, {'OUT': 128}, check, ('stmatrix-m8n8-b16',)))
    return cases


# ------------------------------------------------------------------ tcgen05.ld / tcgen05.st
TMEM_PROBES = [  # shape, num, registers, half offset
    ('32x32b', 4, 4, None), ('16x64b', 4, 4, None), ('16x128b', 2, 4, None), ('16x256b', 2, 8, None),
    ('16x32bx2', 2, 2, 8),
]


def _tmem_cases():
    cases = []
    # TMEM word at (lane, column) written by 32x32b: (lane << 16) | column; lane = 32*warp + thread.
    in32 = np.array([(tid << 16) | j for tid in range(128) for j in range(32)], np.uint32)
    for shape, num, nregs, half in TMEM_PROBES:
        fn, per_x1, _ = L.TMEM_SHAPES[shape]
        regs = np.array([(tid << 16) | (0x8000 | r) for tid in range(128) for r in range(nregs)], np.uint32)

        def where(t, r, fn=fn, half=half):
            return fn(t, r, half) if half is not None else fn(t, r)

        def check(out, nregs=nregs, where=where):
            ld = np.asarray(out['OUTLD'], np.uint32).reshape(128, nregs)
            st = np.asarray(out['OUTST'], np.uint32).reshape(128, 32)
            problems = []
            written = {}
            for tid in range(128):
                warp, t = divmod(tid, 32)
                for r in range(nregs):
                    lane_off, col = where(t, r)
                    lane = 32 * warp + lane_off
                    if ld[tid, r] != ((lane << 16) | col):
                        problems.append(f'ld thread {tid} r{r}: {ld[tid, r]:#x} expected lane {lane} col {col}')
                    written[(lane, col)] = (tid << 16) | 0x8000 | r
            for lane in range(128):
                for col in range(32):
                    want = written.get((lane, col))
                    if want is not None and st[lane, col] != want:
                        problems.append(f'st lane {lane} col {col}: {st[lane, col]:#x} expected {want:#x}')
            return problems[:5] + ([f'{len(problems)} mismatches'] if problems else [])
        tag = f'tcgen05-ldst-{shape}'
        cases.append(Case(f'tcgen05 ld/st {shape}.x{num}', 'tmem_shape_probe', (shape, num, nregs, half),
                          {'IN32': in32, 'REGS': regs}, {'OUTLD': 128 * nregs, 'OUTST': 128 * 32}, check,
                          (tag,) + (('tcgen05-ldst-32x32b',) if shape != '32x32b' else ())))
    return cases


# ------------------------------------------------------------------ tcgen05.mma
def _core_matrix_image(raw_rows):
    """K-major, no-swizzle image of rows x 32 bytes: (r//8)*256 + (r%8)*16 + (kb//16)*128 + kb%16."""
    rows = raw_rows.shape[0]
    image = np.zeros(rows * 32, np.uint8)
    for r in range(rows):
        for kb in range(32):
            image[(r // 8) * 256 + (r % 8) * 16 + (kb // 16) * 128 + kb % 16] = raw_rows[r, kb]
    return image.view(np.uint32)


def idesc_f16(m, n):
    """Table 51, .kind::f16: D F32 (bits 4-5 = 1), A and B BF16 (bits 7-9, 10-12 = 1), K-major,
    N >> 3 at bits 17-22, M >> 4 at bits 24-28."""
    return (1 << 4) | (1 << 7) | (1 << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


def idesc_mx(kind, m, n, sfa_id, sfb_id):
    """Tables 52/53: block-scaled descriptors with UE8M0 scales, K-major, dense, the smallest K."""
    desc = (sfb_id << 4) | ((n >> 3) << 17) | ((m >> 7) << 27) | (sfa_id << 29)
    if kind == 'mxf8f6f4':      # A, B E4M3 = 0; scale type bit 23 = UE8M0
        return desc | (1 << 23)
    return desc | (1 << 7) | (1 << 10) | (1 << 23)   # E2M1 = 1; scale type bits 23-24 = UE8M0 (1)


def _bf16_rows(matrix):
    raw = np.zeros((matrix.shape[0], 32), np.uint8)
    codes = _bf16(matrix)
    for r in range(matrix.shape[0]):
        for k in range(16):
            raw[r, 2 * k:2 * k + 2] = np.frombuffer(int(codes[r, k]).to_bytes(2, 'little'), np.uint8)
    return raw


def _out_matrix(out):
    return np.asarray(out['OUT'], np.uint32).reshape(128, 256)


def _datapath_cases():
    cases = []
    # D = A B^T with A[m] = (m, 1, 0...), B[n] = (256, n, 0...): D[m, n] = 256 m + n, exact.
    for m_rows, n_cols, lane_offset in ((128, 128, 0), (64, 64, 0), (64, 64, 16)):
        a = np.zeros((m_rows, 16)); a[:, 0] = np.arange(m_rows); a[:, 1] = 1
        b = np.zeros((n_cols, 16)); b[:, 0] = 256; b[:, 1] = np.arange(n_cols)
        inputs = {'SA': _core_matrix_image(_bf16_rows(a)), 'SB': _core_matrix_image(_bf16_rows(b)),
                  'SF': np.zeros(128 * 8, np.uint32), 'IDESC': np.array([idesc_f16(m_rows, n_cols)], np.uint32),
                  'DLANE': np.array([lane_offset], np.uint32)}

        def check(out, m_rows=m_rows, n_cols=n_cols, lane_offset=lane_offset):
            tmem = _out_matrix(out).view(np.float32)
            expected = np.zeros((128, 256), np.float32)
            for m in range(m_rows):
                lane = L.layout_d_lane(m) if m_rows == 128 else L.layout_f_lane(m, lane_offset)
                expected[lane, :n_cols] = 256 * m + np.arange(n_cols)
            bad = np.argwhere(tmem != expected)
            return [f'TMEM lane {r} col {c}: {tmem[r, c]} expected {expected[r, c]}' for r, c in bad[:5]] + (
                [f'{len(bad)} mismatches'] if len(bad) else [])
        tag = 'tcgen05-data-path-layout-d' if m_rows == 128 else 'tcgen05-data-path-layout-f'
        cases.append(Case(f'tcgen05.mma f16 M={m_rows} N={n_cols} lane offset {lane_offset}', 'tcgen05_mma_probe',
                          ('tcgen05.mma.cta_group::1.kind::f16', m_rows, n_cols, False), inputs,
                          {'OUT': 128 * 256}, check, (tag, 'tcgen05-ldst-32x32b')))
    return cases


MX_KINDS = [  # kind, ptx, scale vector, K, element bits, one, sf ids
    ('mxf8f6f4', 'tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X', '1X', 32, 8, 0x38, (0, 1, 2, 3)),
    ('mxf4', 'tcgen05.mma.cta_group::1.kind::mxf4.block_scale.scale_vec::2X', '2X', 64, 4, 0x2, (0, 2)),
    ('mxf4nvf4', 'tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X', '4X', 64, 4, 0x2, (0,)),
]


def _mx_rows(rows, k_index, bits, one):
    """rows x 32 bytes holding element `one` at K index k_index of every row (4-bit: low nibble first)."""
    raw = np.zeros((rows, 32), np.uint8)
    if bits == 8:
        raw[:, k_index] = one
    else:
        raw[:, k_index // 2] = one << (4 * (k_index % 2))
    return raw


def _scale_cases(rng):
    cases = []
    m_rows = n_cols = 128
    for kind, ptx, vec, k, bits, one, sf_ids in MX_KINDS:
        nsf = L.SCALE_VECS[vec]
        block = k // nsf
        for sf_id in sf_ids:
            for operand in ('A', 'B'):
                for j in range(nsf):
                    # Random exponents in every byte; the other operand's scales are all 1.0 (127).
                    exps = rng.integers(-20, 21, size=(32, 4, 4))        # lane, word, byte
                    words = np.zeros((32, 8), np.uint32)
                    for lane in range(32):
                        for w in range(4):
                            mine = sum(int(exps[lane, w, byte] + 127) << (8 * byte) for byte in range(4))
                            ones = sum(127 << (8 * byte) for byte in range(4))
                            words[lane, w] = mine if operand == 'A' else ones
                            words[lane, 4 + w] = ones if operand == 'A' else mine
                    sf = np.tile(words, (4, 1)).ravel()      # the same copy in every 32-lane quadrant
                    k_index = j * block
                    inputs = {'SA': _core_matrix_image(_mx_rows(m_rows, k_index, bits, one)),
                              'SB': _core_matrix_image(_mx_rows(n_cols, k_index, bits, one)),
                              'SF': sf,
                              'IDESC': np.array([idesc_mx(kind, m_rows, n_cols,
                                                          sf_id if operand == 'A' else 0,
                                                          sf_id if operand == 'B' else 0)], np.uint32),
                              'DLANE': np.array([0], np.uint32)}

                    def check(out, exps=exps, operand=operand, sf_id=sf_id, j=j):
                        tmem = _out_matrix(out).view(np.float32)[:, :n_cols]
                        expected = np.zeros((128, n_cols), np.float32)
                        for m in range(m_rows):
                            for n in range(n_cols):
                                index = m if operand == 'A' else n
                                lane, word, byte = L.scale_factor(index, j, sf_id)
                                expected[m, n] = 2.0 ** int(exps[lane, word, byte])
                        bad = np.argwhere(tmem != expected)
                        return [f'D[{r},{c}] = {tmem[r, c]} expected {expected[r, c]}' for r, c in bad[:5]] + (
                            [f'{len(bad)} mismatches'] if len(bad) else [])
                    cases.append(Case(f'tcgen05.mma {kind} scale_vec::{vec} SF{operand}_ID={sf_id} SF{j}',
                                      'tcgen05_mma_probe', (ptx, m_rows, n_cols, True), inputs,
                                      {'OUT': 128 * 256}, check,
                                      (f'tcgen05-mma-scale-factor-{operand.lower()}-{vec.lower()}',)))
    return cases


def all_cases():
    rng = np.random.default_rng(RNG_SEED)
    return (_mma_cases(rng) + _ldm_mma_cases(rng) + _ldmatrix_cases() + _tmem_cases() + _datapath_cases()
            + _scale_cases(rng))
