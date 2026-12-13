"""Differential test of checker_compat._Eval against NumSim (the checkers' own engine):
python -m unittest test_cta_eval (or python test_cta_eval.py <seed> <trees> <out.jsonl> for a long run).

Random integer and bool expression trees over int8..int64, uint8..uint64 and bool, built from every
node kind _Eval handles, are stored by a kernel of GRID CTAs x BLOCK threads: each (CTA, thread) stores
cast(expr_k, int64). NumSim executes the kernel; _Eval evaluates the same normalized TIR value over
every CTA and thread. _Eval may refuse; any value it returns must equal NumSim's.

Leaves cover every launch query _Eval maps (thread_id, warp_id, lane_id, thread_idx, the CTA index)
and a local assigned once up front; nodes cover floor and truncating division and modulo, shifts,
bitwise and logical operations, comparisons, Select and if_then_else, Min/Max and casts, including
uint64 values up to 2^64 - 1. Requires the sandbox image.
"""
import importlib
import json
import os
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from factory_contract import load_kernel

cc = importlib.import_module(os.environ.get('CTA_EVAL_MODULE', 'checker_compat'))

INTS = ['int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64']
BITS = {d: int(''.join(c for c in d if c.isdigit())) for d in INTS}
GRID, BLOCK = 4, 64
PER_KERNEL = 12  # expressions per kernel: 12 x 256 int64 slots of C (4096 in all)
LEAVES = {
    'tid': 'txl.cast(txl.thread_id(), "int64")',
    'warp': 'txl.cast(txl.warp_id(), "int64")',
    'lane': 'txl.cast(txl.lane_id(), "int64")',
    'thread_idx': 'txl.cast(txl.cuda.thread_idx("x"), "int64")',
    'cta': 'txl.cast(txl.cuda.block_idx("x"), "int64")',
    'local': 'txl.cast(loc, "int64")',
}
# Node kinds the agreeing trees must contain (at least twice per unit-test run).
REQUIRED = ('Add', 'Sub', 'Mul', 'FloorDiv', 'FloorMod', 'Div', 'Mod', 'Min', 'Max', 'EQ', 'NE', 'LT', 'LE',
            'GT', 'GE', 'And', 'Or', 'Not', 'BitwiseAnd', 'BitwiseOr', 'BitwiseXor', 'BitwiseNot', 'LShift',
            'RShift', 'Select', 'Cast', 'prim.if_then_else', 'tirx.cuda.block_idx', 'warp_id', 'lane_id',
            'thread_id', 'TensorLoad')


class Gen:
    def __init__(self, rng):
        self.r = rng

    def const(self, dt):
        if dt == 'bool':
            # A comparison of two leaves: rarely out of range, so every comparison kind gets checked.
            t = self.r.choice(INTS)
            op = self.r.choice(['<', '<=', '==', '!=', '>', '>='])
            return f'({self.leaf(t)} {op} {self.leaf(t)})'
        b = BITS[dt]
        if dt == 'uint64' and self.r.random() < 0.3:
            # Literals stop at 2^63 - 1 (TVM keeps them in int64); larger values come from a shift.
            if self.r.random() < 0.5:
                return f'txl.uint64({self.r.choice([2 ** 63 - 1, 2 ** 62 + 1])})'
            return ('(txl.uint64(2 ** 62 + 3) << txl.cast(txl.cast(txl.lane_id(), "int64") % txl.int64(3), "uint64"))')
        lo, hi = (0, 2 ** b - 1) if dt.startswith('u') else (-2 ** (b - 1), 2 ** (b - 1) - 1)
        v = self.r.choice([0, 1, 2, 3, 7, -1, -2, lo, hi, self.r.randint(max(lo, -300), min(hi, 300))])
        v = min(max(v, lo), hi)
        return f'txl.cast(txl.int64({v}), "{dt}")'

    def leaf(self, dt):
        if self.r.random() < 0.3:
            return self.const(dt)
        source = LEAVES[self.r.choice(list(LEAVES))]
        k, c = self.r.choice([1, 2, 3, -1, 5, 37, 1000]), self.r.randint(-50, 50)
        return f'txl.cast({source} * txl.int64({k}) + txl.int64({c}), "{dt}")'

    def expr(self, dt, depth):
        if depth <= 0 or self.r.random() < 0.15:
            return self.leaf(dt)
        d = depth - 1
        if dt == 'bool':
            kind = self.r.choice(['cmp', 'cmp', 'cast', 'select', 'ite', 'and', 'or', 'not', 'band', 'bor'])
            b = lambda: self.expr('bool', d)
            if kind == 'cmp':
                t = self.r.choice(INTS + ['bool'])
                op = self.r.choice(['<', '<=', '==', '!=', '>', '>='])
                # shallow operands: deep integer chains mostly leave their range and refuse
                return f'({self.expr(t, min(d, 1))} {op} {self.expr(t, min(d, 1))})'
            if kind == 'cast':
                return f'txl.cast({self.expr(self.r.choice(INTS), d)}, "bool")'
            if kind == 'select':
                return f'txl.Select({b()}, {b()}, {b()})'
            if kind == 'ite':
                return f'txl.if_then_else({b()}, {b()}, {b()})'
            if kind == 'not':
                return f'txl.Not({b()})'
            if kind in ('and', 'or'):
                return f'txl.{kind.capitalize()}({b()}, {b()})'
            return f'({b()} {"&" if kind == "band" else "|"} {b()})'
        kind = self.r.choice(['add', 'sub', 'mul', 'fdiv', 'fmod', 'tdiv', 'tmod', 'shl', 'shr', 'and', 'or',
                              'xor', 'not', 'select', 'ite', 'min', 'max', 'mincall', 'maxcall', 'cast', 'castbool'])
        a = lambda: self.expr(dt, d)
        if kind in ('add', 'sub', 'mul', 'and', 'or', 'xor'):
            op = {'add': '+', 'sub': '-', 'mul': '*', 'and': '&', 'or': '|', 'xor': '^'}[kind]
            return f'({a()} {op} {a()})'
        if kind in ('fdiv', 'fmod', 'tdiv', 'tmod'):
            divisor = f'({a()} | txl.cast(txl.int64(1), "{dt}"))'
            if kind in ('fdiv', 'fmod'):
                return f'({a()} {"//" if kind == "fdiv" else "%"} {divisor})'
            return f'txl.{"truncdiv" if kind == "tdiv" else "truncmod"}({a()}, {divisor})'
        if kind in ('shl', 'shr'):
            amount = (f'txl.cast(txl.cast(txl.thread_id(), "int64") % txl.int64({self.r.choice([1, 3, 8, 40, 70])}) '
                      f'+ txl.int64({self.r.choice([0, 1, 7, 30, 63])}), "{dt}")')
            return f'({a()} {"<<" if kind == "shl" else ">>"} {amount})'
        if kind == 'not':
            return f'(~{a()})'
        if kind == 'select':
            return f'txl.Select({self.expr("bool", d)}, {a()}, {a()})'
        if kind == 'ite':
            return f'txl.if_then_else({self.expr("bool", d)}, {a()}, {a()})'
        if kind in ('min', 'max'):
            return f'txl.{kind.capitalize()}({a()}, {a()})'
        if kind in ('mincall', 'maxcall'):
            return f'txl.{kind[:3]}({a()}, {a()})'
        if kind == 'cast':
            return f'txl.cast({self.expr(self.r.choice(INTS), d)}, "{dt}")'
        return f'txl.cast({self.expr("bool", d)}, "{dt}")'


HEADER = f'''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid={GRID}, block={BLOCK}))
    loc = txl.local_scalar("int32", txl.cast(txl.thread_id(), "int32") * txl.int32(3) - txl.int32(7))
    Cv = C.view("int64")
    row = txl.cast(txl.cuda.block_idx("x"), "int64") * txl.int64(2) + txl.cast(txl.thread_id(), "int64") // txl.int64(32)
    col = txl.cast(txl.thread_id(), "int64") % txl.int64(32)
'''


def kernel(exprs):
    return HEADER + ''.join(
        f'    txl.ptx.st.global_.b64(Cv.ptr_to([row + txl.int64({8 * k}), col]), txl.cast({e}, "int64"))\n'
        for k, e in enumerate(exprs))


def stores(func):
    """Store values of the kernel's st.global calls, in program order."""
    from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
    return [n.args[1] for n in post_order_nodes(func.body)
            if type(n).__name__ == 'Call' and getattr(n.op, 'name', '') == 'tirx.ptx.st']


def kinds(expr, analysis, out):
    """Node kinds of a value, following lets (warp_id, lane_id, thread_id)."""
    name = type(expr).__name__
    if name == 'Call':
        out[getattr(expr.op, 'name', '')] += 1
    elif name == 'Var':
        out[str(expr.name)] += 1
        value = analysis.lets.get(cc._key(expr))
        if value is not None:
            kinds(value, analysis, out)
        return
    else:
        out[name] += 1
    for child in cc._children(expr):
        kinds(child, analysis, out)


def run_batch(exprs, path, log, seen):
    path.write_text(kernel(exprs))
    func = cc.normalize_for_checks(load_kernel(path))[0]
    from tirx_harness.numsim import Engine, transpile
    inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
    result = Engine().run(transpile(func), inputs, outputs=['C'])
    c = np.ascontiguousarray(np.asarray(result.outputs['C'])).view(np.int64).reshape(128, 32)
    analysis = cc._Analysis(func)
    analysis.run()
    cta = np.arange(GRID, dtype=np.int64)[:, None]
    tid = np.arange(BLOCK, dtype=np.int64)[None, :]
    zero = 0 * cta + 0 * tid
    env = {'tid': tid + zero, 'bx': cta + zero, 'by': zero, 'bz': zero}
    counts = Counter()
    for k, value in enumerate(stores(func)):
        want = c[(cta * 2 + tid // 32 + 8 * k), tid % 32]
        try:
            got = np.broadcast_to(np.asarray(cc._Eval(analysis, dict(env))(value)), want.shape)
        except cc.CtaRefuse:
            counts['refused'] += 1
            continue
        if np.array_equal(got.astype(np.int64), want):
            counts['agree'] += 1
            kinds(value, analysis, seen)
        else:
            counts['mismatch'] += 1
            log.write(json.dumps({'expr': exprs[k], 'tir': str(value)[:3000], 'eval': got.astype(np.int64).tolist(),
                                  'numsim': want.tolist()}) + '\n')
            log.flush()
    return counts


def run(seed, trees, out):
    rng = random.Random(seed)
    g = Gen(rng)
    log = open(out, 'a', buffering=1)
    total, seen = Counter(), Counter()
    d = Path(tempfile.mkdtemp())
    pending = [g.expr('bool' if rng.random() < 0.35 else rng.choice(INTS), rng.randint(1, 4)) for _ in range(trees)]
    batches = [pending[i:i + PER_KERNEL] for i in range(0, len(pending), PER_KERNEL)]
    while batches:
        batch = batches.pop()
        try:
            total.update(run_batch(batch, d / 'kernel.py', log, seen))
        except Exception as error:
            if len(batch) == 1:
                total['skipped'] += 1  # does not trace or run (e.g. a type the frontend rejects)
                log.write(json.dumps({'skipped': batch[0], 'error': repr(error)[-600:]}) + '\n')
                continue
            batches += [batch[:len(batch) // 2], batch[len(batch) // 2:]]
        print(json.dumps(dict(total)), flush=True)
    log.write(json.dumps({'seed': seed, 'total': dict(total), 'kinds': dict(seen)}) + '\n')
    return total, seen


class EvalMatchesNumSimTests(unittest.TestCase):
    def test_eval_refuses_or_matches_numsim(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'mismatches.jsonl'
            total, seen = run(0, 240, out)
            self.assertEqual(total['mismatch'], 0, out.read_text())
            # Lost coverage fails: few skipped trees, and every node kind agreed on several times.
            self.assertLessEqual(total['skipped'], 24, dict(total))
            self.assertGreater(total['agree'], 60, dict(total))
            self.assertEqual({k: seen[k] for k in REQUIRED if seen[k] < 2}, {}, dict(seen))

    def test_refusals(self):
        import tvm_tirx as tvm
        from tvm_tirx import tirx as tir
        analysis = type('A', (), {'lets': {}, 'touched': set(), 'local_stores': {}, 'local_loads': {}})()
        x, u = tvm.tirx.Var('x', 'int32'), tvm.tirx.Var('u', 'uint32')
        env = {cc._key(x): np.arange(-4, 4, dtype=np.int64), cc._key(u): np.zeros(8, dtype=np.int64)}
        refused = {
            'truncating division by zero': lambda: tir.truncdiv(x, x - x),
            'floor division by zero': lambda: tir.floordiv(x, x - x),
            'negative shift': lambda: x >> (x - x - 1),
            'shift past the width': lambda: x << (x - x + 32),
            'unsigned underflow': lambda: u - tir.const(1, 'uint32'),
            'uint64 constant above 2^62': lambda: tir.Cast('int64', tir.const(2 ** 64 - 1, 'uint64')),
        }
        for name, build in refused.items():
            with self.subTest(name), self.assertRaises(cc.CtaRefuse):
                cc._Eval(analysis, dict(env))(build())
        # An int32 made from a comparison is an integer: 1 + 1 is 2, ~1 is -2.
        c = tir.Cast('int32', x > 0)
        self.assertEqual(cc._Eval(analysis, dict(env))(c + c).tolist(), [0, 0, 0, 0, 0, 2, 2, 2])
        self.assertEqual(cc._Eval(analysis, dict(env))(~c).tolist(), [-1] * 5 + [-2] * 3)


if __name__ == '__main__':
    if len(sys.argv) == 4:
        run(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
