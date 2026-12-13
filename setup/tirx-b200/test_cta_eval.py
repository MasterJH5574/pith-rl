"""Differential test of checker_compat._Eval against NumSim (the checkers' own engine):
python -m unittest test_cta_eval (or python test_cta_eval.py <seed> <trees> <out.jsonl> for a long run).

Random integer and bool expression trees over int8..int64, uint8..uint64 and bool, in the node kinds
_Eval handles, are written as tirx-lite source into one kernel per batch: thread t (0..31) stores
cast(expr_k, int64) to C viewed as int64 at [k, t]. NumSim executes the kernel; _Eval evaluates the
same normalized TIR value for t = 0..31. _Eval may refuse; any value it returns must equal NumSim's.

Requires the sandbox image."""
import importlib
import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from factory_contract import load_kernel

cc = importlib.import_module(os.environ.get('CTA_EVAL_MODULE', 'checker_compat'))

INTS = ['int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64']
BITS = {d: int(''.join(c for c in d if c.isdigit())) for d in INTS}


class Gen:
    def __init__(self, rng):
        self.r = rng

    def const(self, dt):
        if dt == 'bool':
            return f'(txl.cast(tid, "int32") >= txl.int32({self.r.choice([0, 40])}))'
        b = BITS[dt]
        lo, hi = (0, 2 ** b - 1) if dt.startswith('u') else (-2 ** (b - 1), 2 ** (b - 1) - 1)
        v = self.r.choice([0, 1, 2, 3, 7, -1, -2, lo, hi, self.r.randint(max(lo, -300), min(hi, 300))])
        v = min(max(v, lo), hi)
        # through int64 so the literal itself never overflows a narrower constructor
        return f'txl.cast(txl.int64({v}), "{dt}")'

    def leaf(self, dt):
        if self.r.random() < 0.4:
            return self.const(dt)
        k, c = self.r.choice([1, 2, 3, -1, 5, 37, 1000]), self.r.randint(-50, 50)
        return f'txl.cast(txl.cast(tid, "int64") * txl.int64({k}) + txl.int64({c}), "{dt}")'

    def expr(self, dt, depth):
        if depth <= 0 or self.r.random() < 0.15:
            return self.leaf(dt)
        d = depth - 1
        if dt == 'bool':
            kind = self.r.choice(['cmp', 'cmp', 'cast', 'select', 'and', 'or', 'not'])
            if kind == 'cmp':
                t = self.r.choice(INTS + ['bool'])
                op = self.r.choice(['<', '<=', '==', '!=', '>', '>='])
                return f'({self.expr(t, d)} {op} {self.expr(t, d)})'
            if kind == 'cast':
                return f'txl.cast({self.expr(self.r.choice(INTS), d)}, "bool")'
            if kind == 'select':
                return f'txl.if_then_else({self.expr("bool", d)}, {self.expr("bool", d)}, {self.expr("bool", d)})'
            if kind == 'not':
                return f'({self.expr("bool", d)} == txl.cast(txl.int32(0), "bool"))'
            return f'({self.expr("bool", d)} {"&" if kind == "and" else "|"} {self.expr("bool", d)})'
        kind = self.r.choice(['add', 'sub', 'mul', 'fdiv', 'fmod', 'shl', 'shr', 'and', 'or', 'xor', 'not',
                              'select', 'min', 'max', 'cast', 'castbool'])
        a = lambda: self.expr(dt, d)
        if kind in ('add', 'sub', 'mul', 'and', 'or', 'xor'):
            op = {'add': '+', 'sub': '-', 'mul': '*', 'and': '&', 'or': '|', 'xor': '^'}[kind]
            return f'({a()} {op} {a()})'
        if kind in ('fdiv', 'fmod'):
            return f'({a()} {"//" if kind == "fdiv" else "%"} ({a()} | txl.cast(txl.int64(1), "{dt}")))'
        if kind in ('shl', 'shr'):
            amount = f'txl.cast(txl.cast(tid, "int64") % txl.int64({self.r.choice([1, 3, 8, 40, 70])}) + txl.int64({self.r.choice([0, 1, 7, 30, 63])}), "{dt}")'
            return f'({a()} {"<<" if kind == "shl" else ">>"} {amount})'
        if kind == 'not':
            return f'(~{a()})'
        if kind == 'select':
            return f'txl.if_then_else({self.expr("bool", d)}, {a()}, {a()})'
        if kind in ('min', 'max'):
            return f'txl.{kind}({a()}, {a()})'
        if kind == 'cast':
            return f'txl.cast({self.expr(self.r.choice(INTS), d)}, "{dt}")'
        return f'txl.cast({self.expr("bool", d)}, "{dt}")'


HEADER = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def gemm(
    A: txl.Tensor((128, 128), "bfloat16"),
    B: txl.Tensor((128, 128), "bfloat16"),
    C: txl.Tensor((128, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    tid = txl.thread_id()
    Cv = C.view("int64")
'''


def kernel(exprs):
    body = ''.join(f'    txl.ptx.st.global_.b64(Cv.ptr_to([{k}, tid]), txl.cast({e}, "int64"))\n' for k, e in enumerate(exprs))
    return HEADER + body


def stores(func):
    """{row k: value expr} of the kernel's st.global stores, in program order."""
    from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
    out = []
    for n in post_order_nodes(func.body):
        if type(n).__name__ == 'Call' and getattr(n.op, 'name', '') == 'tirx.ptx.st':
            addr = n.args[0]
            load = addr.args[0]
            out.append((int(load.indices[0].value), n.args[1]))
    return dict(out)


def run_batch(exprs, path, log):
    path.write_text(kernel(exprs))
    func = cc.normalize_for_checks(load_kernel(path))[0]
    from tirx_harness.numsim import Engine, transpile
    inputs = {str(p.name): np.zeros((128, 128), dtype='uint16') for p in func.params}
    result = Engine().run(transpile(func), inputs, outputs=['C'])
    c = np.ascontiguousarray(np.asarray(result.outputs['C'])).view(np.int64).reshape(128, 32)
    analysis = cc._Analysis(func)
    analysis.run()
    counts = {'refused': 0, 'agree': 0, 'mismatch': 0}
    for k, value in stores(func).items():
        try:
            got = np.broadcast_to(np.asarray(cc._Eval(analysis, {'tid': np.arange(32, dtype=np.int64)})(value)), (32,))
        except cc.CtaRefuse:
            counts['refused'] += 1
            continue
        want = c[k]
        if not np.array_equal(got.astype(np.int64), want):
            counts['mismatch'] += 1
            log.write(json.dumps({'expr': exprs[k], 'tir': str(value)[:2000], 'eval': got.astype(np.int64).tolist(),
                                  'numsim': want.tolist()}) + '\n')
            log.flush()
        else:
            counts['agree'] += 1
    return counts


def run(seed, trees, out):
    rng = random.Random(seed)
    g = Gen(rng)
    log = open(out, 'a')
    total = {'refused': 0, 'agree': 0, 'mismatch': 0, 'skipped': 0}
    d = Path(tempfile.mkdtemp())
    pending = [g.expr(rng.choice(INTS + ['bool']), rng.randint(1, 4)) for _ in range(trees)]
    batches = [pending[i:i + 60] for i in range(0, len(pending), 60)]
    while batches:
        batch = batches.pop()
        try:
            counts = run_batch(batch, d / 'kernel.py', log)
            for k, v in counts.items():
                total[k] += v
        except Exception:
            if len(batch) == 1:
                total['skipped'] += 1  # does not trace or run (e.g. a type the frontend rejects)
                continue
            batches += [batch[:len(batch) // 2], batch[len(batch) // 2:]]
        print(json.dumps(total), flush=True)
    log.write(json.dumps({'seed': seed, 'total': total}) + '\n')
    return total


class EvalMatchesNumSimTests(unittest.TestCase):
    def test_eval_refuses_or_matches_numsim(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'mismatches.jsonl'
            total = run(0, 120, out)
            self.assertEqual(total['mismatch'], 0, out.read_text())
            self.assertGreater(total['agree'], 20)  # the comparison is not vacuous


if __name__ == '__main__':
    if len(sys.argv) == 4:
        run(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
    else:
        unittest.main()
