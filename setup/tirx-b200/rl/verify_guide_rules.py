"""Check the guides' cited paths, txl.ptx spelling rules and Python-subset rules against an image.
Run inside the image (python with tvm_tirx and tirx_kernels), with /opt on sys.path."""
import os
import sys
import tempfile
import traceback

sys.path.insert(0, '/opt')
results = []


def report(name, ok, detail=''):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}"[:600], flush=True)


# ---- paths the guides cite
for path in sys.argv[1:]:
    report('path ' + path, os.path.exists(path))

# ---- txl.ptx spelling, traced and compiled to PTX
HEAD = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def k(A: txl.Tensor((128,), "uint32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    r = txl.alloc_local([2], "uint32")
    txl.ptx.mov.b32(r[1], txl.uint32(5))
'''
CASES = [
    ('keyword attribute takes a trailing underscore', 'txl.ptx.and_.b32(r[0], r[1], txl.uint32(3))', 'and.b32'),
    ('subscript form takes the keyword as written', 'txl.ptx["and.b32"](r[0], r[1], txl.uint32(3))', 'and.b32'),
    ('keyword modifier global_', 'txl.ptx.ld.global_.b32(r[0], A.ptr_to([0]))', 'ld.global.b32'),
    (':: is written __ (async_ is a keyword too)', 'txl.ptx.fence.proxy.async_.shared__cta()', 'fence.proxy.async.shared::cta'),
    ('subscript form takes :: and keywords as in PTX', 'txl.ptx["fence.proxy.async.shared::cta"]()', 'fence.proxy.async.shared::cta'),
    ('subscript form starts with the family name (shfl_sync)',
     'txl.ptx["shfl_sync.bfly.b32"](r[0], r[1], txl.uint32(16), txl.uint32(31), txl.uint32(0xFFFFFFFF))',
     'shfl.sync.bfly.b32'),
]


def compile_ptx(body):
    import importlib.util
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401
    from tirx_harness.dump_kernel import dump_module
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(HEAD + '    ' + body + '\n    txl.ptx.st.global_.b32(A.ptr_to([1]), r[0])\n')
    spec = importlib.util.spec_from_file_location('case', f.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    executable = tvm.compile(tvm.IRModule({'main': module.k.func}), target=target)
    return str(dump_module(executable, ptx=True, sass=False, arch='sm_100a').ptx)


for name, body, text in CASES:
    try:
        ptx = compile_ptx(body)
        report(name, text in ptx, f'{body} -> PTX contains {text!r}: {text in ptx}')
    except Exception as exc:
        report(name, False, f'{body}: {type(exc).__name__}: {exc}')

import tirx_kernels.tirx_lite as txl  # noqa: E402
from tvm_tirx.backend.cuda.ptx.table import TABLE  # noqa: E402
families = {}
for key, entry in TABLE.items():
    families.setdefault(entry.family, set()).add(getattr(entry, 'mnemonic', None) or key)
report('st.bulk is the family st_bulk', 'st_bulk' in families, f"st_bulk entries: {sorted(families.get('st_bulk', []))[:3]}")
try:
    txl.ptx.st_bulk
    report('txl.ptx.st_bulk resolves', True)
except Exception as exc:
    report('txl.ptx.st_bulk resolves', False, repr(exc))
multi = sorted(f for f in families if '_' in f)
try:
    txl.ptx['shfl.sync.bfly.b32']
    report('subscript form refuses the multi-word PTX mnemonic (shfl.sync)', False, 'accepted')
except KeyError as exc:
    report('subscript form refuses the multi-word PTX mnemonic (shfl.sync)', True, str(exc)[:120])
report('families with underscores (multi-word mnemonics)', bool(multi), ', '.join(multi[:20]))
try:
    txl.ptx.shfl
    report("an unknown name's error lists the families", False, 'no error')
except AttributeError as exc:
    report("an unknown name's error lists the families", 'known families:' in str(exc), str(exc)[:200])

# ---- Python subset (exploration_contract.validate)
from exploration_contract import validate  # noqa: E402
GOOD = '''import tirx_kernels.tirx_lite as txl
from tvm_tirx.backend.cuda.layout import mma_shared_layout
ROWS = 2048
SHAPE = (1, 2)


def helper(x):
    return x


@txl.kernel()
def e(X, Q):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    v = helper(X[0])
    a, b = v, v
    xs = [v for _ in range(2)]
    w = min(len(xs), 2)
    l = mma_shared_layout("x")
    p = Q.ptr_to([0])
    Q[0] = v
'''
BODY = '    Q[0] = v\n'
validate(GOOD, entry='e', parameters=('X', 'Q'))
report('subset: the allowed forms pass (literal constants, helpers, tuples, list comprehension, '
       'range/min/len, mma_shared_layout, .ptr_to, Q[0] = ...)', True)
WIDER = GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nNW = ROWS // 32\nSW = txl.SwizzleMode.SWIZZLE_128B_ATOM\n').replace(
    BODY, '    smem = txl.smem_pool()\n    o = smem.offset_of(v)\n    w = Q.permute(0)\n    w = Q.rearrange("a -> a")\n'
          '    st = txl.RingState(2)\n    st.advance()\n' + BODY)
validate(WIDER, entry='e', parameters=('X', 'Q'))
report('subset: constant arithmetic, txl.SwizzleMode members, .offset_of, .permute, .rearrange and the '
       'pipeline-state methods pass', True)
VIOLATIONS = [
    ('module-level call in a constant', GOOD.replace('ROWS = 2048\n', 'ROWS = 2048\nNW = int(ROWS)\n')),
    ('while statement', GOOD.replace(BODY, '    while v:\n        v = v\n' + BODY)),
    ('lambda', GOOD.replace(BODY, '    f = lambda y: y\n' + BODY)),
    ('class', GOOD.replace('def helper(x):\n    return x', 'def helper(x):\n    class C:\n        pass\n    return x')),
    ('try', GOOD.replace(BODY, '    try:\n        v = v\n    except Exception:\n        v = v\n' + BODY)),
    ('raise', GOOD.replace(BODY, '    raise ValueError()\n' + BODY)),
    ('del', GOOD.replace(BODY, '    del v\n' + BODY)),
    ('global', GOOD.replace(BODY, '    global ROWS\n' + BODY)),
    ('nonlocal', GOOD.replace('def helper(x):\n    return x', 'def helper(x):\n    def g():\n        nonlocal x\n    return x')),
    ('set comprehension', GOOD.replace(BODY, '    s = {v for _ in range(2)}\n' + BODY)),
    ('dict comprehension', GOOD.replace(BODY, '    s = {v: v for _ in range(2)}\n' + BODY)),
    ('generator expression', GOOD.replace(BODY, '    s = max(v for _ in range(2))\n' + BODY)),
    ('name starting with __', GOOD.replace(BODY, '    __w = v\n' + BODY)),
    ('attribute starting with _', GOOD.replace(BODY, '    w = txl._x\n' + BODY)),
    ('list .append', GOOD.replace(BODY, '    xs.append(v)\n' + BODY)),
    ('an undocumented method (.astype)', GOOD.replace(BODY, '    w = v.astype("int32")\n' + BODY)),
    ('other call (print)', GOOD.replace(BODY, '    print(v)\n' + BODY)),
    ('rebind an import', GOOD.replace(BODY, '    txl = v\n' + BODY)),
    ('rebind a parameter', GOOD.replace(BODY, '    Q = v\n' + BODY)),
    ('rebind the entry', GOOD.replace(BODY, '    e = v\n' + BODY)),
    ('rebind a helper', GOOD.replace(BODY, '    helper = v\n' + BODY)),
    ('write an input', GOOD.replace(BODY, '    X[0] = v\n' + BODY)),
    ('assign an attribute', GOOD.replace(BODY, '    v.x = v\n' + BODY)),
]
for name, source in VIOLATIONS:
    try:
        validate(source, entry='e', parameters=('X', 'Q'))
        report('subset refuses ' + name, False, 'accepted')
    except (ValueError, SyntaxError) as exc:
        report('subset refuses ' + name, True, str(exc)[:120])
print(f'{sum(results)}/{len(results)} passed', flush=True)
sys.exit(0 if all(results) else 1)
