"""Text forms of the PTX ISA manual's figure-only fragment and lane layouts.

The image's PTX ISA manual (tirx-wiki/references/manuals/ptx_isa.rst, converted from NVIDIA's HTML)
keeps several layouts only as `.. figure::` image links: the mma.sync fragment grids (whose row and
column formulas are text, a few lines below), the ldmatrix/stmatrix fragments, the tcgen05.ld/st
data-movement shapes, the tcgen05 data-path layouts and the block-scaled MMA scale-factor layouts.
This module is a model of those layouts and renders one RST text block per covered figure, which
build_ptx_overlay.py inserts right after the figure.

Every mapping here is the manual's: the mma.sync ones transcribe the text formulas printed after
each figure, the others transcribe the figures (where the manual has no formula). Each was checked
on a B200 (sm_100a) with the kernels under verify_layouts/; LAYOUTS lists only checked layouts.
Nothing here is specific to any task.

Conventions: lane is %laneid (0..31) of the warp; for mma fragments, element i of a lane's
fragment is a_i/b_i/c_i of the manual, packed low to high into 32-bit registers, so element i is
in register i // (32 // bits) at bit offset (i % (32 // bits)) * bits.
"""
from dataclasses import dataclass, field


def _g(lane):
    return lane >> 2


def _t(lane):
    return lane & 3


# ---------------------------------------------------------------- mma.sync fragments
# coord(lane, i) -> (row, col) of element i held by `lane`, transcribed from the formula after the
# figure (the comment quotes it). A is M x K, B is K x N, C/D is M x N.

def _a_1684_tf32(lane, i):   # row = g (a0), g+8 (a1); col = t
    return _g(lane) + 8 * i, _t(lane)


def _b_1684_tf32(lane, i):   # row = t; col = g
    return _t(lane), _g(lane)


def _c_16n8(lane, i):         # row = g for c0,c1, g+8 for c2,c3; col = 2t + (i & 1)
    return _g(lane) + 8 * (i >> 1), 2 * _t(lane) + (i & 1)


def _a_1688_f16(lane, i):    # row = g (a0,a1), g+8 (a2,a3); col = 2t + (i & 1)
    return _g(lane) + 8 * (i >> 1), 2 * _t(lane) + (i & 1)


def _a_1688_tf32(lane, i):   # row = g (a0,a2), g+8 (a1,a3); col = t (a0,a1), t+4 (a2,a3)
    return _g(lane) + 8 * (i & 1), _t(lane) + 4 * (i >> 1)


def _b_1688_f16(lane, i):    # row = 2t + i; col = g
    return 2 * _t(lane) + i, _g(lane)


def _b_1688_tf32(lane, i):   # row = t (b0), t+4 (b1); col = g
    return _t(lane) + 4 * i, _g(lane)


def _a_16816_f16(lane, i):   # row = g for 0<=i<2 || 4<=i<6, else g+8; col = 2t + (i&1) (+8 for i>=4)
    return _g(lane) + 8 * ((i >> 1) & 1), 2 * _t(lane) + (i & 1) + 8 * (i >> 2)


def _b_16816_f16(lane, i):   # row = 2t + (i&1) (+8 for i>=2); col = g
    return 2 * _t(lane) + (i & 1) + 8 * (i >> 1), _g(lane)


def _a_16816_i8(lane, i):    # row = g (i<4), g+8 (i>=4); col = 4t + (i&3)
    return _g(lane) + 8 * (i >> 2), 4 * _t(lane) + (i & 3)


def _b_16816_i8(lane, i):    # row = 4t + i; col = g
    return 4 * _t(lane) + i, _g(lane)


def _a_16832_i4(lane, i):    # row = g (i<8), g+8 (i>=8); col = 8t + (i&7)
    return _g(lane) + 8 * (i >> 3), 8 * _t(lane) + (i & 7)


def _b_16832_i4(lane, i):    # row = 8t + (i&7); col = g
    return 8 * _t(lane) + (i & 7), _g(lane)


def _a_16832_i8(lane, i):    # row = g for 0<=i<4 || 8<=i<12, else g+8; col = 4t + (i&3) (+16 for i>=8)
    return _g(lane) + 8 * ((i >> 2) & 1), 4 * _t(lane) + (i & 3) + 16 * (i >> 3)


def _b_16832_i8(lane, i):    # row = 4t + (i&3) (+16 for i>=4); col = g
    return 4 * _t(lane) + (i & 3) + 16 * (i >> 2), _g(lane)


def _a_16864(lane, i):       # row = g for 0<=i<8 || 16<=i<24, else g+8; col = 8t + (i&7) (+32 for i>=16)
    return _g(lane) + 8 * ((i >> 3) & 1), 8 * _t(lane) + (i & 7) + 32 * (i >> 4)


def _b_16864(lane, i):       # row = 8t + (i&7) (+32 for i>=8); col = g
    return 8 * _t(lane) + (i & 7) + 32 * (i >> 3), _g(lane)


FORMULA_A_1684 = ('row = g + 8*i              (a0: g, a1: g+8)', 'col = t')
FORMULA_B_1684 = ('row = t', 'col = g')
FORMULA_C = ('row = g + 8*(i >> 1)       (c0,c1: g; c2,c3: g+8)', 'col = 2*t + (i & 1)')


@dataclass(frozen=True)
class Fragment:
    """One mma.sync operand fragment: the figure it describes and lane/element -> (row, col)."""
    tag: str
    figure: str          # the figure's `name:` in ptx_isa.rst (B of k32/k64: the second half's figure)
    shape: str           # e.g. m16n8k16
    operand: str         # 'A', 'B' or 'C'
    types: str           # the element types the figure covers, as the manual's caption names them
    rows: int
    cols: int
    elements: int        # elements per lane
    bits: int            # bits per element in its register (32 for f32/s32/tf32 elements)
    coord: object
    formula: tuple       # the manual's text formula, restated with g = %laneid >> 2, t = %laneid % 4

    def per_register(self):
        return 32 // self.bits

    def owners(self):
        """{(row, col): (lane, i)} over the whole matrix."""
        owners = {}
        for lane in range(32):
            for i in range(self.elements):
                owners.setdefault(self.coord(lane, i), []).append((lane, i))
        return owners


def _frag(tag, figure, shape, operand, types, rows, cols, elements, bits, coord, formula):
    return Fragment(tag, figure, shape, operand, types, rows, cols, elements, bits, coord, formula)


MMA_FRAGMENTS = [
    _frag('mma-1684-A-tf32', 'mma-1684-a-tf32', 'm16n8k4', 'A', '.tf32', 16, 4, 2, 32, _a_1684_tf32,
          FORMULA_A_1684),
    _frag('mma-1684-B-tf32', 'mma-1684-b-tf32', 'm16n8k4', 'B', '.tf32', 4, 8, 1, 32, _b_1684_tf32,
          FORMULA_B_1684),
    _frag('mma-1684-C-f32', 'mma-1684-c-f32', 'm16n8k4', 'C', '.f32', 16, 8, 4, 32, _c_16n8, FORMULA_C),
    _frag('mma-1688-A-f16', 'mma-1688-a-f16', 'm16n8k8', 'A', '.f16 / .bf16', 16, 8, 4, 16, _a_1688_f16,
          ('row = g + 8*(i >> 1)       (a0,a1: g; a2,a3: g+8)', 'col = 2*t + (i & 1)')),
    _frag('mma-1688-A-tf32', 'mma-1688-a-tf32', 'm16n8k8', 'A', '.tf32', 16, 8, 4, 32, _a_1688_tf32,
          ('row = g + 8*(i & 1)        (a0,a2: g; a1,a3: g+8)', 'col = t + 4*(i >> 1)      (a0,a1: t; a2,a3: t+4)')),
    _frag('mma-1688-B-f16', 'mma-1688-b-f16', 'm16n8k8', 'B', '.f16 / .bf16', 8, 8, 2, 16, _b_1688_f16,
          ('row = 2*t + i', 'col = g')),
    _frag('mma-1688-B-tf32', 'mma-1688-b-tf32', 'm16n8k8', 'B', '.tf32', 8, 8, 2, 32, _b_1688_tf32,
          ('row = t + 4*i              (b0: t; b1: t+4)', 'col = g')),
    _frag('mma-1688-C-f32', 'mma-1688-c-f16-f32', 'm16n8k8', 'C', '.f32 (and .f16x2: c0,c1 / c2,c3 share a register)',
          16, 8, 4, 32, _c_16n8, FORMULA_C),
    _frag('mma-16816-A-f16', 'mma-16816-a-f16', 'm16n8k16', 'A', '.f16 / .bf16', 16, 16, 8, 16, _a_16816_f16,
          ('row = g + 8*((i >> 1) & 1) (a0,a1,a4,a5: g; a2,a3,a6,a7: g+8)',
           'col = 2*t + (i & 1) + 8*(i >> 2)')),
    _frag('mma-16816-B-f16', 'mma-16816-b-f16', 'm16n8k16', 'B', '.f16 / .bf16', 16, 8, 4, 16, _b_16816_f16,
          ('row = 2*t + (i & 1) + 8*(i >> 1)', 'col = g')),
    _frag('mma-16816-C', 'mma-16816-c', 'm16n8k16', 'C', '.f32 / .f16 (.f16: c0,c1 and c2,c3 share a register)',
          16, 8, 4, 32, _c_16n8, FORMULA_C),
    _frag('mma-16816-A-i8', 'mma-16816-a-i8', 'm16n8k16', 'A', '.u8 / .s8', 16, 16, 8, 8, _a_16816_i8,
          ('row = g + 8*(i >> 2)', 'col = 4*t + (i & 3)')),
    _frag('mma-16816-B-i8', 'mma-16816-b-i8', 'm16n8k16', 'B', '.u8 / .s8', 16, 8, 4, 8, _b_16816_i8,
          ('row = 4*t + i', 'col = g')),
    _frag('mma-16816-C-i8', 'mma-16816-c-i8', 'm16n8k16', 'C', '.s32', 16, 8, 4, 32, _c_16n8, FORMULA_C),
    _frag('mma-16832-A-i4', 'mma-16832-a-i4', 'm16n8k32', 'A', '.u4 / .s4', 16, 32, 16, 4, _a_16832_i4,
          ('row = g + 8*(i >> 3)', 'col = 8*t + (i & 7)')),
    _frag('mma-16832-B-i4', 'mma-16832-b-i4', 'm16n8k32', 'B', '.u4 / .s4', 32, 8, 8, 4, _b_16832_i4,
          ('row = 8*t + i', 'col = g')),
    _frag('mma-16832-A-i8', 'mma-16832-a-i8', 'm16n8k32', 'A', '.u8 / .s8 / .e4m3 / .e5m2 (and .e3m2 / .e2m3 / .e2m1 in 8-bit containers)',
          16, 32, 16, 8, _a_16832_i8,
          ('row = g + 8*((i >> 2) & 1) (a0-a3, a8-a11: g; a4-a7, a12-a15: g+8)',
           'col = 4*t + (i & 3) + 16*(i >> 3)')),
    _frag('mma-16832-B-i8', 'mma-16832-b-i8-2', 'm16n8k32', 'B', '.u8 / .s8 / .e4m3 / .e5m2 (and .e3m2 / .e2m3 / .e2m1 in 8-bit containers)',
          32, 8, 8, 8, _b_16832_i8, ('row = 4*t + (i & 3) + 16*(i >> 2)', 'col = g')),
    _frag('mma-16832-C', 'mma-16832-c', 'm16n8k32', 'C', '.s32 / .f32 (.f16: c0,c1 and c2,c3 share a register)',
          16, 8, 4, 32, _c_16n8, FORMULA_C),
    _frag('mma-16864-A-i4', 'mma-16864-a', 'm16n8k64', 'A', '.u4 / .s4 (.e2m1 in the block-scaled forms)', 16, 64, 32, 4,
          _a_16864, ('row = g + 8*((i >> 3) & 1) (a0-a7, a16-a23: g; a8-a15, a24-a31: g+8)',
                     'col = 8*t + (i & 7) + 32*(i >> 4)')),
    _frag('mma-16864-B-i4', 'mma-16864-b-2', 'm16n8k64', 'B', '.u4 / .s4 (.e2m1 in the block-scaled forms)', 64, 8, 16, 4,
          _b_16864, ('row = 8*t + (i & 7) + 32*(i >> 3)', 'col = g')),
    _frag('mma-16864-C', 'mma-16864-c', 'm16n8k64', 'C', '.s32 / .f32', 16, 8, 4, 32, _c_16n8, FORMULA_C),
]


# ---------------------------------------------------------------- ldmatrix / stmatrix
# m8n8 (16-bit elements): lane L holds, in register j (matrix j of .x1/.x2/.x4), elements
# (row L>>2, col 2*(L&3)) in its low half and (row L>>2, col 2*(L&3)+1) in its high half, where row r
# of matrix j is the 16 bytes at the address supplied by lane 8*j + r. With .trans the same lane holds
# (row 2*(L&3), col L>>2) and (row 2*(L&3)+1, col L>>2) of the matrix as stored.

def ldmatrix_m8n8(lane, half, trans=False):
    """(row, col) of the stored 8x8 16-bit matrix held by `lane` in the `half` (0 low, 1 high)."""
    row, col = lane >> 2, 2 * (lane & 3) + half
    return (col, row) if trans else (row, col)


def ldmatrix_m16n16_trans(lane, reg, byte):
    """(row, col) of the stored 16x16 8-bit matrix held by `lane` in byte `byte` (0 lowest) of
    register `reg` (0 or 1) for ldmatrix .m16n16 .trans .b8. The figure's grid (row R, col C: lane
    4*(R%8) + C//4, register R//8, byte C%4) is of the transposed matrix: grid (R, C) is the
    stored element (row C, col R)."""
    grid_row, grid_col = (lane >> 2) + 8 * reg, 4 * (lane & 3) + byte
    return grid_col, grid_row


# ---------------------------------------------------------------- tcgen05.ld / tcgen05.st shapes
# (thread t of the warp, register r) -> (lane offset, 32-bit column offset) from the instruction's
# taddr, transcribed from Figures 186-190. `num` is the .x1/.x2/... repeat count.

def tmem_32x32b(t, r):
    return t, r


def tmem_16x64b(t, r):
    return (t >> 2) + 8 * (t & 1), 2 * r + ((t >> 1) & 1)


def tmem_16x128b(t, r):
    return (t >> 2) + 8 * (r & 1), 4 * (r >> 1) + (t & 3)


def tmem_16x256b(t, r):
    return (t >> 2) + 8 * ((r >> 1) & 1), 8 * (r >> 2) + 2 * (t & 3) + (r & 1)


def tmem_16x32bx2(t, r, half_offset):
    # Figure 190 draws threads 16-31 beside lanes 16-31, but the instruction accesses 16 lanes:
    # on a B200 thread t >= 16 reads and writes lane t - 16 at column immHalfSplitoff + r.
    return t & 15, r + (half_offset if t >= 16 else 0)


TMEM_SHAPES = {
    # shape: (function, registers per .x1, lanes)
    '32x32b': (tmem_32x32b, 1, 32),
    '16x64b': (tmem_16x64b, 1, 16),
    '16x128b': (tmem_16x128b, 2, 16),
    '16x256b': (tmem_16x256b, 4, 16),
    '16x32bx2': (tmem_16x32bx2, 1, 16),
}


# ---------------------------------------------------------------- tcgen05 data-path layouts
# Row m of D (M x N) -> TMEM lane; column n -> TMEM column n (32-bit accumulators), from Figures
# 217/218 (Layout D) and 221/222 (Layout F). Warp w of the CTA may access lanes 32*(w%4)..+31.

def layout_d_lane(m):
    return m


def layout_f_lane(m, lane_offset):
    """M = 64, cta_group::1, not .ws: rows 16q..16q+15 in lanes 32q+lane_offset.. (lane_offset 0 or
    16, the lane field of the D address)."""
    return 32 * (m >> 4) + lane_offset + (m & 15)


# ---------------------------------------------------------------- block-scaled MMA scale factors
# Scale factor j of row m of A (or column n of B) -> (TMEM lane % 32, column offset from the scale
# address, byte within the 32-bit word), Figures 237/239/241 (A) and 257/259/261 (B): 32-lane
# layouts; on sm_100 every 32-lane sub-partition must hold the same copy.

def scale_factor(index, j, sf_id):
    return index & 31, index >> 5, sf_id + j


SCALE_VECS = {'1X': 1, '2X': 2, '4X': 4}


# ================================================================ rendering
# Each block is RST: one paragraph that names the figure and carries the grep tag, then a literal
# block. render_blocks() returns {figure name: (tags, lines)}; the overlay builder indents the lines
# to the figure's own indentation and inserts them after the figure's directive block.

TAG = '[text-layout: {}]'


def _cells(rows, cols, owner, fmt):
    """Grid rows: per matrix row, runs of consecutive columns held by one (lane, register),
    rendered with fmt(lane, first element, last element). Run boundaries must agree across rows."""
    grid, bounds = [], None
    for r in range(rows):
        runs, c = [], 0
        while c < cols:
            lane, i, reg = owner(r, c)
            end = c + 1
            while end < cols:
                lane2, i2, reg2 = owner(r, end)
                if (lane2, reg2) != (lane, reg) or i2 != i + (end - c):
                    break
                end += 1
            runs.append((c, end - 1, fmt(lane, i, i + end - c - 1)))
            c = end
        spans = [(a, b) for a, b, _ in runs]
        if bounds is None:
            bounds = spans
        elif spans != bounds:
            raise ValueError('run boundaries differ between rows')
        grid.append([text for _, _, text in runs])
    return bounds, grid


def _table(row_label, rows, bounds, grid, col_name='col'):
    heads = [f'{col_name} {a}' if a == b else f'{col_name}s {a}-{b}' for a, b in bounds]
    width = max(len(x) for x in heads + [cell for row in grid for cell in row])
    label = max(len(row_label(r)) for r in range(rows))
    lines = [' ' * label + ' | ' + ' | '.join(h.ljust(width) for h in heads)]
    lines.append('-' * label + '-+-' + '-+-'.join('-' * width for _ in heads))
    for r in range(rows):
        lines.append(row_label(r).ljust(label) + ' | ' + ' | '.join(cell.ljust(width) for cell in grid[r]))
    return [line.rstrip() for line in lines]


def _element_list(letter, first, last):
    if first == last:
        return f'{letter}{first}'
    if last == first + 1:
        return f'{letter}{first},{letter}{last}'
    return f'{letter}{first}..{letter}{last}'


def render_mma(fragment):
    owners = {}
    for lane in range(32):
        for i in range(fragment.elements):
            owners[fragment.coord(lane, i)] = (lane, i)
    letter = fragment.operand.lower()
    per = fragment.per_register()

    def fmt(lane, first, last):
        return f'T{lane}:' + _element_list(letter, first, last)
    if fragment.operand == 'B':
        # One table row per column n of B (rows of the table run along K).
        def owner(n, k):
            lane, i = owners[(k, n)]
            return lane, i, i // per
        bounds, grid = _cells(fragment.cols, fragment.rows, owner, fmt)
        table = _table(lambda n: f'n={n}', fragment.cols, bounds, grid, col_name='k')
        what = (f'Matrix B ({fragment.rows} x {fragment.cols}, K x N), one table row per column n; '
                f'each cell is the lane (T<laneid>) and the elements it holds for the k range in the header.')
    else:
        def owner(r, c):
            lane, i = owners[(r, c)]
            return lane, i, i // per
        bounds, grid = _cells(fragment.rows, fragment.cols, owner, fmt)
        table = _table(lambda r: f'row {r}', fragment.rows, bounds, grid)
        name = 'A' if fragment.operand == 'A' else 'C/D'
        what = (f'Matrix {name} ({fragment.rows} x {fragment.cols}); each cell is the lane (T<laneid>) and the '
                f'elements it holds for the columns in the header.')
    if per == 1:
        regs = f'one element per 32-bit register ({letter}i is register i)'
    else:
        regs = (f'{per} elements of {fragment.bits} bits per 32-bit register, lowest bits first '
                f'({letter}i is register i // {per}, bits {fragment.bits}*(i % {per}) and up)')
    if fragment.operand == 'C':
        regs = ('.f32/.s32: one element per register (ci is register i); .f16: c0,c1 in register 0 and '
                'c2,c3 in register 1, lower index in the low 16 bits')
    lines = [f'g = %laneid >> 2, t = %laneid % 4; for element {letter}i of a lane (i = 0..{fragment.elements - 1}):']
    lines += ['  ' + f for f in fragment.formula]
    lines += [f'Registers: {regs}.', what, '']
    return [fragment.tag], _block(fragment, lines + table)


def _block(item, body):
    tags = item if isinstance(item, (list, tuple)) else [item.tag]
    head = f'Text form of the figure above, {", ".join(TAG.format(t) for t in tags)}::'
    return [head, ''] + ['   ' + line if line else '' for line in body]


def render_ldmatrix_m8n8(tag, verb):
    def owner(r, c):
        return 4 * r + c // 2, c % 2, 0
    bounds, grid = _cells(8, 8, owner, lambda lane, a, b: f'T{lane}')
    table = _table(lambda r: f'row {r}', 8, bounds, grid)
    if verb == 'ldmatrix':
        intro = ['One 8x8 matrix of 16-bit elements per destination register: matrix j of .x1/.x2/.x4 goes to',
                 'register rj, and row r of matrix j is the 16 bytes at the address supplied by lane 8*j + r',
                 '(.x1: lanes 0-7, .x2: lanes 0-15, .x4: lanes 0-31).',
                 'Lane L holds row L >> 2, col 2*(L % 4) in the low 16 bits and col 2*(L % 4) + 1 in the high',
                 '16 bits of each register.',
                 'With .trans the same lane holds (row 2*(L % 4), col L >> 2) in the low half and',
                 '(row 2*(L % 4) + 1, col L >> 2) in the high half: the table below is then of the transposed matrix.']
    else:
        intro = ['One 8x8 matrix of 16-bit elements per source register: register rj is stored as matrix j of',
                 '.x1/.x2/.x4, and row r of matrix j goes to the 16 bytes at the address supplied by lane 8*j + r',
                 '(.x1: lanes 0-7, .x2: lanes 0-15, .x4: lanes 0-31).',
                 'Lane L supplies row L >> 2, col 2*(L % 4) from the low 16 bits and col 2*(L % 4) + 1 from the',
                 'high 16 bits of each register.',
                 'With .trans the same lane supplies (row 2*(L % 4), col L >> 2) from the low half and',
                 '(row 2*(L % 4) + 1, col L >> 2) from the high half.']
    return [tag], _block([tag], intro + ['Each cell is the lane holding that pair of columns (low half first):', ''] + table)


def render_ldmatrix_m16n16(tag):
    def owner(r, c):
        return 4 * (r % 8) + c // 4, c % 4, r // 8
    bounds, grid = _cells(16, 16, owner, lambda lane, a, b: f'T{lane}')
    table = _table(lambda r: f'row {r}', 16, bounds, grid)
    intro = ['ldmatrix .m16n16 .trans .b8: each 16x16 matrix of 8-bit elements fills two registers (.x1: r0, r1;',
             '.x2: the second matrix in r2, r3); row r of matrix q is the 16 bytes at the address supplied by',
             'lane 16*q + r (.x1: lanes 0-15, .x2: lanes 0-31).',
             'The figure and the table below are of the transposed matrix: in grid row R, col C, lane',
             '4*(R % 8) + C // 4 holds the element in register R // 8 (of the matrix), byte C % 4 (lowest bits',
             'first). That grid element is the element stored at row C, col R.',
             'So lane L, register r (0 or 1), byte b holds the stored element (row 4*(L % 4) + b, col (L >> 2) + 8*r).',
             'Each cell is the lane holding those four grid columns (bytes 0..3 in column order):', '']
    return [tag], _block([tag], intro + table)


def render_tmem_shape(tag, shape):
    fn, per_x1, lanes = TMEM_SHAPES[shape]
    words = {'32x32b': 1, '16x64b': 2, '16x128b': 4, '16x256b': 8, '16x32bx2': 1}[shape]
    if shape == '16x32bx2':
        heads = ['col 0', 'col immHalfSplitoff']
        place = lambda t, r: (t & 15, int(t >= 16))  # noqa: E731
        words, rows = 2, 16
    else:
        heads = [f'col {c}' for c in range(words)]
        place, rows = fn, lanes
    cell = {}
    for t in range(32):
        for r in range(per_x1):
            cell[place(t, r)] = f'T{t}:r{r}'
    width = max(len(h) for h in heads + list(cell.values()))
    lines = ['lane | ' + ' | '.join(h.ljust(width) for h in heads)]
    lines.append('-----+-' + '-+-'.join('-' * width for _ in heads))
    for lane in range(rows):
        cells = [cell.get((lane, c), '').ljust(width) for c in range(words)]
        lines.append((f'{lane:>4} | ' + ' | '.join(cells)).rstrip())
    formula = {
        '32x32b': ['thread t, register r -> lane t, col r'],
        '16x64b': ['thread t, register r -> lane (t >> 2) + 8*(t % 2), col 2*r + ((t >> 1) % 2)'],
        '16x128b': ['thread t, register r -> lane (t >> 2) + 8*(r % 2), col 4*(r >> 1) + t % 4'],
        '16x256b': ['thread t, register r -> lane (t >> 2) + 8*((r >> 1) % 2), col 8*(r >> 2) + 2*(t % 4) + r % 2'],
        '16x32bx2': ['thread t < 16, register r -> lane t, col r',
                     'thread t >= 16, register r -> lane t - 16, col immHalfSplitoff + r',
                     '(the figure draws threads 16-31 next to lanes 16-31; the instruction accesses 16 lanes, and',
                     'threads 16-31 use lanes 0-15 at the columns from immHalfSplitoff on)'],
    }[shape]
    intro = [f'tcgen05.ld / tcgen05.st .{shape}: thread t (= %laneid) of the warp, data register r. Lanes are',
             'counted from the lane field of taddr (the warp accesses the 32-lane sub-partition of warp %warpid % 4),',
             'columns (32-bit each) from its column field. For every .num (.x1, .x2, ...):']
    intro += ['  ' + f for f in formula]
    step = {'32x32b': 1, '16x64b': 2, '16x128b': 4, '16x256b': 8, '16x32bx2': 1}[shape]
    regs = {1: 'r(k)', 2: 'r(2k), r(2k+1)', 4: 'r(4k) .. r(4k+3)'}[per_x1]
    if per_x1 == 1:
        intro += [f'The table is .x1 (r0); with .x2, .x4, ... register r(k) takes the place of r0 {step}*k column'
                  f'{"s" if step > 1 else ""} further on:' if step > 1 else
                  'The table is .x1 (r0); with .x2, .x4, ... register r(k) takes the place of r0 k columns further on:', '']
    else:
        intro += [f'The table is .x1 (r0..r{per_x1 - 1}); with .x2, .x4, ... registers {regs} take the places of',
                  f'r0..r{per_x1 - 1} {step}*k columns further on:', '']
    return [tag], _block([tag], intro + lines)


def render_datapath(tag, which):
    if which == 'd':
        intro = ['Layout D (M = 128, .cta_group::1): row m of D is TMEM lane m and column n of D is TMEM column',
                 'n after the column of the D address (one 32-bit column per element of a 32-bit D).',
                 'tcgen05.ld/st reach these lanes only from warps with %warpid % 4 == m >> 5, at taddr lane',
                 '32*(m >> 5):', '',
                 'rows of D | TMEM lanes | warp (%warpid % 4) | taddr lane field',
                 '----------+------------+--------------------+-----------------']
        intro += [f'{32 * q:>3}-{32 * q + 31:<5} | {32 * q:>3}-{32 * q + 31:<6} | {q:<18} | 0x{32 * q:04X}'
                  for q in range(4)]
    else:
        intro = ['Layout F (M = 64, .cta_group::1, not .ws): rows 16q .. 16q+15 of D are TMEM lanes 32q + o ..',
                 '32q + o + 15, where o (0 or 16) is the lane field of the D address; column n of D is TMEM',
                 'column n after the D address column. Warp %warpid % 4 == q reads them at taddr lane 32q + o:', '',
                 'rows of D | TMEM lanes (o = 0) | TMEM lanes (o = 16) | warp (%warpid % 4)',
                 '----------+--------------------+---------------------+-------------------']
        intro += [f'{16 * q:>3}-{16 * q + 15:<5} | {32 * q:>3}-{32 * q + 15:<14} | {32 * q + 16:>3}-{32 * q + 31:<15} | {q}'
                  for q in range(4)]
    return [tag], _block([tag], intro)


def render_scale(tag, operand, vec):
    n = SCALE_VECS[vec]
    index = 'm' if operand == 'A' else 'n'
    what = 'row m of A' if operand == 'A' else 'column n of B'
    ids = {'1X': '0, 1, 2 or 3', '2X': '0 or 2', '4X': '0'}[vec]
    span = f'bytes SF_ID .. SF_ID+{n - 1}' if n > 1 else 'byte SF_ID'
    intro = [f'scale_vec::{vec}: scale factor j (j = 0..{n - 1}, K block j) of {what} is the byte',
             f'  TMEM lane {index} % 32, column (scale address column) + {index} // 32, byte SF{operand}_ID + j',
             f'(byte 0 = bits 0-7 of the 32-bit word), with SF{operand}_ID = {ids} from the instruction descriptor.',
             'Each 32-lane sub-partition (lanes 0-31, 32-63, 64-95, 96-127) holds the same copy.', '',
             f'column  | lanes 0-31 hold scale factors of {what.split()[0]}s', '--------+------------------------------------']
    count = 4 if operand == 'A' else 8
    for c in range(count):
        intro.append(f'X+{c:<5} | {index} = {32 * c}..{32 * c + 31} ({index} = {32 * c} + lane), {span}')
    return [tag], _block([tag], intro)


# Figures covered, in manual order: figure name -> (tags, lines). Only layouts checked on a B200.
def render_blocks():
    blocks = {}
    for fragment in MMA_FRAGMENTS:
        tags, lines = render_mma(fragment)
        blocks[fragment.figure] = (tags, lines)
    blocks['mma-ldmatrix-fragments'] = render_ldmatrix_m8n8('ldmatrix-m8n8-b16', 'ldmatrix')
    blocks['mma-ldmatrix-fragments-1616'] = render_ldmatrix_m16n16('ldmatrix-m16n16-b8')
    blocks['mma-stmatrix-fragments'] = render_ldmatrix_m8n8('stmatrix-m8n8-b16', 'stmatrix')
    for figure, shape in (('tcgen05-mma-fragment-3232b', '32x32b'), ('tcgen05-mma-fragment-1664b', '16x64b'),
                          ('tcgen05-mma-fragment-16128b', '16x128b'), ('tcgen05-mma-fragment-16256b', '16x256b'),
                          ('tcgen05-mma-fragment-1632b2', '16x32bx2')):
        blocks[figure] = render_tmem_shape(f'tcgen05-ldst-{shape}', shape)
    blocks['tcgen05-data-path-layout-d2'] = render_datapath('tcgen05-data-path-layout-d', 'd')
    blocks['tcgen05-data-path-layout-f2'] = render_datapath('tcgen05-data-path-layout-f', 'f')
    for operand, letter in (('A', 'a'), ('B', 'b')):
        for vec in ('1X', '2X', '4X'):
            blocks[f'tcgen05-mma-scale-factor-{letter}-{vec.lower()}-dig'] = render_scale(
                f'tcgen05-mma-scale-factor-{letter}-{vec.lower()}', operand, vec)
    return blocks
