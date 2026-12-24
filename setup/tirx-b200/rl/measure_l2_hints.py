"""Do L2 eviction hints let a kernel's inputs outlive the timer's L2 reset? (operator diagnostic: 8 GPU requests)

The judge times through gpu_timing.samples_ms: FlashInfer's bench_gpu_time_with_cupti resets L2 before every launch by one
zero_() of a buffer of twice the L2 size, and launches on the same buffers every time. zero_() writes with normal eviction
priority, and PTX says that evict_last data is likely evicted only after normal data. So hinted inputs may still be there.

usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... measure_l2_hints.py [--dry] OUTPUT_DIR CANDIDATE.py
CANDIDATE is the silu_and_mul kernel in question (loads evict_last, stores evict_first). Variants, by text replacement:
  both     as is                        loads    evict_last loads, plain stores
  stores   plain loads, evict_first     none     no hints
  ref, ref_both                         the reference kernel, as is and with evict_last loads and evict_first stores
Each request times four of them, each in a process and context of its own, in an order that rotates over the four repeats.
Every number is the median of 50 launches (CUPTI), each after a reset:
  official   the judge's own function                 zero       the same reset in this script's loop (must agree; zero_again too)
  warm       no reset: what a warm launch looks like  fresh      zero, and new buffers for every launch
  zero4      four passes of zero                      read       reads the buffer instead of writing it
  demote     reads the arguments with normal priority, then zero
  last       reads 512 MiB with evict_last
  probe_*    after the kernel and the reset *, a plain read of X alone is timed: is X still in L2?

What means what (decided before any run; `verdict` applies it):
  invalid    official and zero differ by more than 5%, the timer was not CUPTI, or a warm probe is not 15% faster than a cold one
  survives   the probe after `zero` sees at least half of the warm speed-up when the loads were hinted and at most a fifth
             when they were not: the reset does not remove hinted inputs. How much of the timing gain that explains is
             the part of (stores - both) that is gone under `demote` and under `fresh`
  genuine    the probe sees at most a fifth in both cases: the gain is made within one launch
  partial    anything between
OUTPUT_DIR/done/NAME.json per request; one that has it is not sent again. OUTPUT_DIR/summary.json. Exit status 0 with a
verdict, 3 when requests are left, 1 for `invalid`.
"""
import asyncio
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROUNDS = 4
GROUPS = {'kernel': ('both', 'loads', 'stores', 'none'), 'ref': ('ref', 'ref_both', 'both', 'none')}
# In this order: `fresh` and `last` leave other evict_last lines in L2, so they come after everything else.
RESETS = ('zero', 'zero4', 'read', 'demote', 'warm', 'probe_warm', 'probe_zero', 'probe_demote', 'zero_again', 'fresh', 'last', 'probe_last')
LAUNCHES, SHAPE_X, SHAPE_Y = 50, (768, 16384), (768, 8192)
WORDS = 1 << 27  # flush_last's buffer: 512 MiB of uint32
FLUSH_LAST = f'''import tirx_kernels.tirx_lite as txl

GRID, BLOCK, LOADS = 8192, 256, {WORDS // 4 // (8192 * 256)}


@txl.kernel()
def flush_last(B: txl.Tensor(({WORDS},), "uint32"), S: txl.Tensor((GRID * BLOCK,), "uint32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=BLOCK))
    i = txl.cta_id() * BLOCK + txl.thread_id()
    last = txl.local_scalar("uint64")
    txl.ptx.createpolicy.fractional.L2__evict_last.b64(last, txl.float32(1.0))
    total = txl.local_scalar("uint32")
    txl.assign(total, txl.uint32(0))
    for k in range(LOADS):
        v = txl.alloc_local(4, "uint32")
        txl.ptx.ld.global_.L2__cache_hint.v4.b32(v[0], v[1], v[2], v[3], B.ptr_to([(i + k * GRID * BLOCK) * 4]), last)
        txl.assign(total, total + v[0] + v[1] + v[2] + v[3])
    txl.ptx.st.global_.b32(S.ptr_to([i]), total)
'''


def replaced(text, *pairs):
    for old, new, count in pairs:
        if text.count(old) != count:
            raise ValueError(f'{old!r} occurs {text.count(old)} times, not {count}')
        text = text.replace(old, new)
    return text


def sources(candidate, reference):
    """{variant: source}."""
    hint = 'global_.L2__cache_hint.v4.b32('
    load = [(f'txl.ptx.ld.{hint}{r}v[0], {r}v[1], {r}v[2], {r}v[3], xw.ptr_to([row, wing * 4{o}]), plol)',
             f'txl.ptx.ld.global_.cg.v4.b32({r}v[0], {r}v[1], {r}v[2], {r}v[3], xw.ptr_to([row, wing * 4{o}]))', 1)
            for r, o in (('a', ''), ('b', ' + 4096'))]
    store = [(f'txl.ptx.st.{hint}yw.ptr_to([row, wing * 4]), pv[0], pv[1], pv[2], pv[3], plstore)',
              'txl.ptx.st.global_.cg.v4.b32(yw.ptr_to([row, wing * 4]), pv[0], pv[1], pv[2], pv[3])', 1)]
    policy = '    txl.ptx.createpolicy.fractional.L2__evict_{}.b64({}, txl.float32(1.0))\n'
    declare = '    {} = txl.local_scalar("uint64")\n'
    no_load = [(policy.format('last', 'plol'), '', 1), (declare.format('plol'), '', 1), *load]
    no_store = [(policy.format('first', 'plstore'), '', 1), (declare.format('plstore'), '', 1), *store]
    entry = '    token = txl.cta_id()\n'
    return {'both': candidate, 'loads': replaced(candidate, *no_store), 'stores': replaced(candidate, *no_load),
            'none': replaced(candidate, *no_load, *no_store), 'ref': reference,
            'ref_both': replaced(
                reference, (entry, declare.format('last') + declare.format('first') + policy.format('last', 'last')
                            + policy.format('first', 'first') + entry, 1),
                ('ld.global_.nc.v4.b32(', f'ld.{hint}', 2), ('X.ptr_to([token, col]))', 'X.ptr_to([token, col]), last)', 1),
                ('X.ptr_to([token, col + D]))', 'X.ptr_to([token, col + D]), last)', 1),
                ('st.global_.v4.b32(', f'st.{hint}', 1), ('out[2], out[3])', 'out[2], out[3], first)', 1))}


# ---- on the judge, under the lease ----------------------------------------------------------------------------

def built(name):
    """kernel.so of NAME.py, by the library; the request's off-lease step has stored the compile (precompile.py)."""
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401
    from run_kernel import load
    function = load(str(Path(__file__).resolve().parent / f'{name}.py'), None)[1]
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    tvm.compile(tvm.IRModule({'main': function}), target=target).export_library(f'/tmp/{name}.so')


class Timer:
    """Median time on the GPU (us) of what call() launches, each launch after reset(), with everything else finished:
    the loop of FlashInfer's bench_gpu_time_with_cupti."""

    def __init__(self):
        from cupti import cupti
        kind = cupti.ActivityKind
        self.cupti, self.records, self.calls = cupti, [], []
        self.work = (kind.CONCURRENT_KERNEL, kind.MEMCPY, kind.MEMSET)
        self.kinds = (kind.RUNTIME, kind.DRIVER, *self.work)

    def completed(self, activities):
        for a in activities:
            (self.records if a.kind in self.work else self.calls).append((a.start, a.end, a.correlation_id))

    def __call__(self, reset, call):
        import torch
        cupti, self.records, self.calls, windows = self.cupti, [], [], []
        for index in range(3):
            reset(index)
            call(index)
        torch.cuda.synchronize()
        for kind in self.kinds:
            cupti.activity_enable(kind)
        cupti.activity_register_callbacks(lambda: (8 << 20, 0), self.completed)
        for index in range(3, 3 + LAUNCHES):
            reset(index)
            torch.cuda.synchronize()
            start = cupti.get_timestamp()
            call(index)
            windows.append((start, cupti.get_timestamp()))
            torch.cuda.synchronize()
        cupti.activity_flush_all(0)
        for kind in self.kinds:
            cupti.activity_disable(kind)
        cupti.finalize()
        times = []
        for start, end in windows:
            launched = {c[2] for c in self.calls if start <= c[0] <= end}
            spans = [r for r in self.records if r[2] in launched]
            if not spans:
                raise RuntimeError('a launch without a record')
            times.append((max(r[1] for r in spans) - min(r[0] for r in spans)) / 1e3)
        return round(statistics.median(times), 3)


def installed_timer():
    """Which timer this machine has: the file, its hash and its lines about the reset."""
    import hashlib
    import inspect
    from importlib.metadata import version
    from flashinfer import testing
    function = testing.bench_gpu_time_with_cupti
    path = inspect.getsourcefile(function)
    lines, first = inspect.getsourcelines(function)
    return {'file': path, 'version': version('flashinfer-python'), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'reset_lines': [f'{first + n}: {line.strip()}' for n, line in enumerate(lines)
                            if any(word in line for word in ('zero_()', '_l2_flush_fn', 'l2_size', 'torch.empty('))]}


def time_variant(name):
    """Every reset for one kernel, in this process."""
    sys.path.insert(0, '/opt/trusted')
    import torch
    import tvm_ffi
    import tvm_tirx as tvm
    from tvm_tirx.codegen import Executable
    import gpu_timing
    load = lambda kernel: Executable(tvm_ffi.load_module(f'/tmp/{kernel}.so'))
    kernel, flush_last, dev = load(name), load('flush_last'), tvm.cuda(0)
    value = torch.randn(SHAPE_X, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)

    def buffers():  # torch tensors, as the judge times them
        x = torch.empty(SHAPE_X, dtype=torch.bfloat16, device='cuda').copy_(value)
        return x, torch.empty(SHAPE_Y, dtype=torch.bfloat16, device='cuda')
    x, y = buffers()
    tx, ty = x.view(torch.int64), y.view(torch.int64)
    fresh = [buffers() for _ in range(3 + LAUNCHES)]
    size = torch.cuda.get_device_properties(0).L2_cache_size
    scratch, out = torch.empty(2 * size, dtype=torch.int8, device='cuda'), torch.empty((), dtype=torch.int64, device='cuda')
    words, sums = tvm.runtime.empty((WORDS,), 'uint32', dev), tvm.runtime.empty((8192 * 256,), 'uint32', dev)
    read = lambda tensor: torch.sum(tensor.reshape(-1), dim=0, out=out)

    def zero(index):
        scratch.zero_()

    def zero4(index):
        for _ in range(4):
            scratch.zero_()

    def demote(index):
        read(tx)
        read(ty)
        scratch.zero_()
    resets = {'zero': zero, 'zero_again': zero, 'fresh': zero, 'zero4': zero4, 'read': lambda index: read(scratch.view(torch.int64)), 'demote': demote,
              'warm': lambda index: None, 'last': lambda index: flush_last(words, sums)}
    launch, found, timer = lambda index: kernel(x, y), {}, Timer()
    with tvm_ffi.use_torch_stream(torch.cuda.current_stream()):
        found['official'] = round(statistics.median(gpu_timing.samples_ms(kernel, (x, y), number=LAUNCHES)) * 1e3, 3)
        for mode in RESETS:
            if mode.startswith('probe_'):
                def prime(index, reset=resets[mode.removeprefix('probe_')]):
                    kernel(x, y)
                    reset(index)
                found[mode] = timer(prime, lambda index: read(tx))
            else:
                found[mode] = timer(resets[mode], (lambda index: kernel(*fresh[index])) if mode == 'fresh' else launch)
    print(json.dumps({'variant': name, 'us': found, 'backends': sorted(set(gpu_timing.BACKENDS)), 'l2_bytes': size}), flush=True)


def inside(names):
    sys.path.insert(0, '/opt/trusted')
    began = time.monotonic()
    for name in (*names, 'flush_last'):
        built(name)
    print(json.dumps({'timer': installed_timer(), 'build_seconds': round(time.monotonic() - began, 1)}), flush=True)
    for name in names:  # a process each: no kernel meets the lines another one left
        done = subprocess.run([sys.executable, __file__, '--variant', name], capture_output=True, text=True)
        lines = [line for line in done.stdout.splitlines() if line.startswith('{"variant"')]
        print(lines[-1] if lines else json.dumps({'failed': name, 'said': (done.stdout + done.stderr)[-1500:]}), flush=True)
    print(json.dumps({'seconds': round(time.monotonic() - began, 1)}), flush=True)


# ---- here -----------------------------------------------------------------------------------------------------

def verdict(times):
    """The docstring's rules on {variant: {mode: us}}."""
    none, both, stores, loads = (times[name] for name in ('none', 'both', 'stores', 'loads'))
    cold, warm = none['probe_zero'], none['probe_warm']
    seen = lambda variant, mode='probe_zero': round((cold - variant[mode]) / (cold - warm), 2) if cold != warm else None
    result = {'x_still_in_l2_after_zero': {name: seen(times[name]) for name in times},
              'x_still_in_l2_with_hinted_loads_after': {mode: seen(both, 'probe_' + mode) for mode in ('zero', 'demote', 'last')}}
    gain = {mode: round(stores[mode] - both[mode], 3) for mode in ('official', 'zero', 'zero4', 'read', 'demote', 'fresh', 'last')}
    result['load_hint_gain_us'] = gain
    apart = [name for name, t in times.items() if abs(t['official'] - t['zero']) > 0.05 * t['zero']]
    if apart or warm > 0.85 * cold:
        return {'verdict': 'invalid', 'why': f'official and zero differ: {apart}' if apart else 'warm and cold probes do not differ',
                **result}
    hinted, plain = min(seen(both), seen(loads)), max(seen(none), seen(stores))
    word = ('survives' if hinted >= 0.5 and plain <= 0.2 else
            'genuine' if max(seen(both), seen(loads)) <= 0.2 and plain <= 0.2 else 'partial')
    if gain['zero'] > 0:
        result['gain_gone_under'] = {mode: round(1 - gain[mode] / gain['zero'], 2) for mode in ('demote', 'fresh')}
    return {'verdict': word, **result}


def summarize(found):
    """The medians over the requests, their spread, and the verdict."""
    every = {}
    for request in found.values():
        for line in request['lines']:
            if 'variant' in line:
                for mode, value in line['us'].items():
                    every.setdefault(line['variant'], {}).setdefault(mode, []).append(value)
    times = {name: {mode: round(statistics.median(v), 3) for mode, v in modes.items()} for name, modes in every.items()}
    lines = [line for request in found.values() for line in request['lines']]
    summary = {'us': times, 'range_us': {name: {mode: [min(v), max(v)] for mode, v in modes.items()} for name, modes in every.items()},
               'timers': sorted({json.dumps(line['timer']) for line in lines if 'timer' in line}),
               'failed': [line for line in lines if 'failed' in line]}
    backends = sorted({b for line in lines for b in line.get('backends', ())})
    if set(GROUPS['kernel']) - set(times):
        return {'verdict': 'invalid', 'why': 'a variant has no timing', **summary}
    summary = {**verdict(times), 'backends': backends, **summary}
    if backends != ['cupti']:
        summary.update(verdict='invalid', why=f'timed by {backends}')
    return summary


def here():
    """Lets this process import the repository's modules."""
    sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parent)]


async def send(output, wanted, kernels, tool, scripts, summarize, dry=False):
    """Send the requests ``wanted``, {name: its variants}: each gets the variants' files and the file ``tool`` of
    ``kernels``, {name: source}, and runs the first of ``scripts`` with --inside. Then summarize({name: what it printed})."""
    here()
    from examples.tirx_agent import gpu_run
    from probe_gpu_run import fake_workspace
    done, programs = output / 'done', set()
    done.mkdir(parents=True, exist_ok=True)

    class Runner(gpu_run.GpuRunner):
        def execute(self, *args, **kwargs):
            programs.add(self.directory.parent.name)
            return super().execute(*args, **kwargs)

    async def request(name, names, tries=1 if dry else 20):
        """One request; it is sent again only when it brought no timing: an outage, never a choice between results."""
        for attempt in range(1, tries + 1):
            directory = output / 'requests' / name / str(time.time_ns())
            with tempfile.TemporaryDirectory() as scratch:
                workspace = fake_workspace(Path(scratch) / 'workspace')
                for kernel in (*names, tool):
                    (workspace.root / f'{kernel}.py').write_text(kernels[kernel])
                for script in scripts:
                    shutil.copyfile(script, workspace.root / script.name)
                env = gpu_run.RunnerEnvironment(workspace, Runner(os.environ['TIRX_KCORAL_URL'], directory, precompile='files'))
                sends = ' '.join(f'--send /workspace/{f}.py' for f in (*names, tool, *(s.stem for s in scripts)))
                result = await env.run(f'python /workspace/.tirx/kcoral_python.py {sends} -- {scripts[0].name} --inside {" ".join(names)}')
            lines = [json.loads(line) for line in result['output'].splitlines() if line.startswith('{"')]
            if any('variant' in line for line in lines):
                (done / f'{name}.part').write_text(json.dumps({'order': names, 'lines': lines, 'output': result['output']}, indent=1))
                (done / f'{name}.part').rename(done / f'{name}.json')
                print('done', name, flush=True)
                return
            print(f'NOT DONE {name} (attempt {attempt}): {result["output"].strip()[-1200:]}', flush=True)
            if 'unavailable' not in result['output'] and 'not available' not in result['output']:
                return  # not an outage: the same request would end the same way
            if attempt < tries:
                await asyncio.sleep(15)
    left = {name: names for name, names in wanted.items() if not (done / f'{name}.json').exists()}
    await asyncio.gather(*(request(name, names) for name, names in left.items()))
    if dry:
        print(json.dumps({'built': len(programs), 'not_built': sorted(set(left) - programs)}))
        return 0 if programs == set(wanted) else 1
    found = {name: json.loads((done / f'{name}.json').read_text()) for name in wanted if (done / f'{name}.json').exists()}
    summary = {'missing': sorted(set(wanted) - set(found)), **summarize(found)}
    (output / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 3 if summary['missing'] else 1 if summary['verdict'] == 'invalid' else 0


def rotated(groups, rounds):
    """{request: its variants}: each group once per round, starting with another variant every time."""
    return {f'{group}-{turn + 1}': names[turn % len(names):] + names[:turn % len(names)]
            for turn in range(rounds) for group, names in groups.items()}


def main(argv):
    if argv[:1] == ['--inside']:
        return inside(argv[1:])
    if argv[:1] == ['--variant']:
        return time_variant(argv[1])
    if argv[:1] == ['--sources']:  # OUT CANDIDATE REFERENCE: the kernels, to compile them elsewhere
        for name, text in {**sources(*(Path(p).read_text() for p in argv[2:])), 'flush_last': FLUSH_LAST}.items():
            Path(argv[1], f'{name}.py').write_text(text)
        return 0
    dry = argv[:1] == ['--dry']
    if len(argv) != 2 + dry:
        raise SystemExit(__doc__)
    here()
    from examples.tirx_agent.task_registry import controls
    kernels = {**sources(Path(argv[-1]).read_text(), Path(controls()['silu_and_mul']).read_text()), 'flush_last': FLUSH_LAST}
    return asyncio.run(send(Path(argv[-2]).resolve(), rotated(GROUPS, ROUNDS), kernels, 'flush_last', (Path(__file__).resolve(),),
                            summarize, dry))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
