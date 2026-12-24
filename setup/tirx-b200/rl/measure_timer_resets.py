"""Which reset stops a kernel from keeping data in the caches between timed launches? (operator diagnostic: 12 GPU requests)

measure_l2_hints.py found that data loaded with L2 evict_last outlives the timer's reset (one zero_() of twice the L2 size,
the same buffers at every launch), and that new buffers for every launch stop it but make every kernel slower.

usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... measure_timer_resets.py [--dry] OUTPUT_DIR SILU_CANDIDATE.py GDN_CANDIDATE.py
Kernels. Plain: none (the silu_and_mul candidate without hints), ref (its reference), gdn (the gdn_decode candidate without
its hint; state updated in place), gemm (the gemm_mlp reference, 73 MB), gemv (the gemv_decode reference, 135 MB). Each of
the others tries to keep data and is compared with its plain twin in the same request:
  loads     none, loads L2 evict_last             ref_both  ref, loads L2 evict_last and stores L2 evict_first
  ystay     none, stores L2 evict_last            gdn_l1    the candidate as is: loads L1 evict_last
  quarter   loads, for a quarter of the accesses  gdn_l2    gdn, state loaded with L2 evict_last
  prefetch  none, at its end L2 evict_last prefetches of its inputs
  tail      none, at its end reads its inputs again with L2 evict_last
  l1        none, loads L1 evict_last

Modes: medians of 50 launches (CUPTI) after three untimed ones. K is the least number of copies of all arguments, at least
2, whose bytes reach twice the L2 size. All but `clean` end with the timer's zero_().
  official  the judge's own function              zero       the same reset in this script's loop; zero_again: once more
  first     all arguments read with evict_first   normal     ... with an explicit evict_normal
  rewrite   all arguments copied from a master    purge      twice the L2 size read with evict_last, then with evict_first
  rot, rot2, fresh        K, 2K and 53 copies used in turn
  *_touch   every copy read before the loop       *_read     the next copy read with normal priority before zero_()
  *_tlb     one word per 64 KiB of the next copy read after zero_(): its addresses are translated, 0.2% of it is cached
  fresh_in  new inputs, the same outputs          clean      rot, but the last step reads the buffer instead of writing it

Rules (decided before any run; `judge` applies them). With t the medians over the requests and p the plain twin of v:
  kept(mode, v) = [(t(mode, p) - t(mode, v)) - (t(fresh, p) - t(fresh, v))] / t(zero, p): what v gains beyond its gain with
                  new buffers every time
  invalid    official and zero, or zero and zero_again, differ by more than 5% for a plain kernel; a timer other than CUPTI;
             kept(zero, loads) under 10%, so that there is nothing to stop; or a kernel's results differ from those of the
             same number of launches from the same start in one untimed buffer
  stops      |kept(mode, v)| is at most 2% for every v                 same    every plain kernel is within 1% of zero
  winner     the first mode in FIXES (the cheapest first) that stops and is the same: old timings of plain kernels stay
             valid. Without one, the first that stops: `recalibrate`. Without that: `none`
  the shift of `fresh` is address translation if fresh_tlb removes at least two thirds of it for `none` and `ref`
OUTPUT_DIR/done/NAME.json per request; one that has it is not sent again. OUTPUT_DIR/summary.json. Exit status 0 with a
verdict, 3 when requests are left, 1 for `invalid`.
"""
import asyncio
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_l2_hints as first_study  # noqa: E402  (sent along)

ROUNDS, LAUNCHES, DRY = 4, first_study.LAUNCHES, 3
GROUPS = {'keep': ('none', 'loads', 'quarter', 'prefetch', 'ystay'), 'more': ('none', 'tail', 'l1', 'ref', 'ref_both'),
          'large': ('gdn', 'gdn_l1', 'gdn_l2', 'gemm', 'gemv')}
TWINS = {**dict.fromkeys(('loads', 'quarter', 'prefetch', 'ystay', 'tail', 'l1'), 'none'), 'ref_both': 'ref', 'gdn_l1': 'gdn', 'gdn_l2': 'gdn'}
PLAIN = ('none', 'ref', 'gdn', 'gemm', 'gemv')
FIXES = ('first', 'normal', 'rewrite', 'purge', 'rot', 'rot_touch', 'rot_tlb', 'rot_read', 'rot2', 'fresh', 'fresh_touch', 'fresh_tlb', 'fresh_read')
# In this order: a kernel's evict_last lines of many copies, and purge's own, must not meet the modes with one copy.
MODES = ('zero', 'first', 'normal', 'rewrite', 'rot', 'rot_touch', 'rot_read', 'rot_tlb', 'clean', 'rot2', 'zero_again',
         'fresh', 'fresh_touch', 'fresh_read', 'fresh_tlb', 'fresh_in', 'purge')
SILU = (('X', (768, 16384), 'bfloat16', 'input'), ('Y', (768, 8192), 'bfloat16', 'output'))
GDN = (*((name, (32, 16, 128), 'bfloat16', 'input') for name in 'QKV'), *((name, (32, 16), 'bfloat16', 'input') for name in 'AB'),
       ('A_LOG', (16,), 'float32', 'input'), ('DT_BIAS', (16,), 'float32', 'input'), ('S', (32, 16, 128, 132), 'float32', 'inout'))
GEMM = (('A', (256, 4096), 'bfloat16', 'input'), ('B', (8192, 4096), 'bfloat16', 'input'), ('C', (256, 8192), 'bfloat16', 'output'))
GEMV = (('A', (16, 4096), 'bfloat16', 'input'), ('B', (16384, 4096), 'bfloat16', 'input'), ('C', (16, 16384), 'bfloat16', 'output'))
BYTES = {'bfloat16': 2, 'float32': 4}
CHUNK, ALIGN = 1 << 22, 1 << 21     # what one launch of a sweep reads; the alignment of each buffer in its copy
SWEEPS = '''import tirx_kernels.tirx_lite as txl
''' + ''.join(f'''

@txl.kernel()
def sweep_{name}(B: txl.Tensor((1 << 20,), "int32"), S: txl.Tensor((1 << 18,), "int32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1024, block=256))
    i = txl.cta_id() * 256 + txl.thread_id()
    policy = txl.local_scalar("uint64")
    txl.ptx.createpolicy.fractional.L2__evict_{name}.b64(policy, txl.float32(1.0))
    v = txl.alloc_local(4, "uint32")
    txl.ptx.ld.global_.L2__cache_hint.v4.b32(v[0], v[1], v[2], v[3], B.view("uint32").ptr_to([i * 4]), policy)
    txl.ptx.st.global_.b32(S.view("uint32").ptr_to([i]), v[0] ^ v[1] ^ v[2] ^ v[3])
''' for name in ('last', 'first', 'normal'))


def buffers_of(name):
    return GDN if name.startswith('gdn') else {'gemm': GEMM, 'gemv': GEMV}.get(name, SILU)


def sources(silu, silu_reference, gdn, gemm, gemv):
    """{variant: source}."""
    replaced = first_study.replaced
    found = first_study.sources(silu, silu_reference)
    none, loads = found['none'], found['loads']
    policy = '    txl.ptx.createpolicy.fractional.L2__evict_last.b64({}, txl.float32({}))\n'
    declare = '    {} = txl.local_scalar("uint64")\n'
    loop = '    for sub in range(VPT):\n'
    if not none.endswith('\n'):
        none += '\n'
    ends = ('xw.ptr_to([row, wing * 4])', 'xw.ptr_to([row, wing * 4 + 4096])')
    again = ''.join(f'''        {r} = txl.alloc_local(4, "uint32")
        txl.ptx.ld.global_.L2__cache_hint.v4.b32({r}[0], {r}[1], {r}[2], {r}[3], {end}, last)
''' for r, end in zip(('cv', 'dv'), ends))
    gdn_load = 'txl.ptx["ld.global.L1::evict_last.v4.f32"](s0, s1, s2, s3, S.ptr_to([n, h, t, 4 * i]))'
    gdn_entry = '    idx = txl.cta_id()\n'
    return {
        **{name: found[name] for name in ('none', 'loads', 'ref', 'ref_both')},
        'quarter': replaced(loads, (policy.format('plol', '1.0'), policy.format('plol', '0.25'), 1)),
        'ystay': replaced(found['stores'], ('L2__evict_first', 'L2__evict_last', 1)),
        'prefetch': none + ''.join(f'        txl.ptx["prefetch.global.L2::evict_last"]({end})\n' for end in ends),
        # The store writes what is there already; it only keeps the loads from being removed as unused.
        'tail': replaced(none, (loop, declare.format('last') + policy.format('last', '1.0') + loop, 1)) + again
        + '        with txl.if_((cv[0] ^ cv[1] ^ cv[2] ^ cv[3] ^ dv[0] ^ dv[1] ^ dv[2] ^ dv[3]) == txl.uint32(0x9E3779B9)), txl.then_():\n'
        + '            txl.ptx.st.global_.b32(yw.ptr_to([row, wing * 4]), pv[0])\n',
        'l1': replaced(none, ('txl.ptx.ld.global_.cg.v4.b32(', 'txl.ptx["ld.global.L1::evict_last.v4.b32"](', 2)),
        'gdn_l1': gdn,
        'gdn': replaced(gdn, (gdn_load, gdn_load.replace('txl.ptx["ld.global.L1::evict_last.v4.f32"]', 'txl.ptx.ld.global_.v4.f32'), 1)),
        'gdn_l2': replaced(gdn, (gdn_entry, declare.format('last') + policy.format('last', '1.0') + gdn_entry, 1),
                           (gdn_load, gdn_load.replace('txl.ptx["ld.global.L1::evict_last.v4.f32"]', 'txl.ptx.ld.global_.L2__cache_hint.v4.f32')
                            .replace('4 * i]))', '4 * i]), last)'), 1)),
        'gemm': gemm, 'gemv': gemv, 'sweeps': SWEEPS}


def copies_needed(bytes_per_copy, l2):
    return max(2, math.ceil(2 * l2 / bytes_per_copy))


# ---- on the judge, under the lease ----------------------------------------------------------------------------

def built(name, entry=None):
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401
    from run_kernel import load
    function = load(str(Path(__file__).resolve().parent / f'{name}.py'), entry)[1]
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    tvm.compile(tvm.IRModule({'main': function}), target=target).export_library(f'/tmp/{entry or name}.so')


class Copy:
    """All arguments of a kernel in one allocation, each aligned to 2 MiB."""

    def __init__(self, layout):
        import torch
        self.arguments, offsets, end = [], [], 0
        for _, shape, dtype, _ in layout:
            offsets.append(end)
            end += -(-math.prod(shape) * BYTES[dtype] // ALIGN) * ALIGN
        self.arena = torch.empty(-(-end // CHUNK) * CHUNK, dtype=torch.uint8, device='cuda')
        self.arena.zero_()
        for offset, (_, shape, dtype, _) in zip(offsets, layout):
            data = self.arena[offset:offset + math.prod(shape) * BYTES[dtype]]
            self.arguments.append(data.view(getattr(torch, dtype)).view(shape))


def time_variant(name):
    """Every mode for one kernel, in this process."""
    sys.path.insert(0, '/opt/trusted')
    import torch
    import tvm_ffi
    from tvm_tirx.codegen import Executable
    import gpu_timing
    load = lambda kernel: Executable(tvm_ffi.load_module(f'/tmp/{kernel}.so'))
    kernel, sweeps = load(name), {kind: load(f'sweep_{kind}') for kind in ('last', 'first', 'normal')}
    layout, l2 = buffers_of(name), torch.cuda.get_device_properties(0).L2_cache_size
    size = sum(math.prod(shape) * BYTES[dtype] for _, shape, dtype, _ in layout)
    few, everything = copies_needed(size, l2), DRY + LAUNCHES
    master, spare = Copy(layout), Copy(layout)
    generator = torch.Generator().manual_seed(0)
    for argument, (_, shape, dtype, role) in zip(master.arguments, layout):
        if role != 'output':
            argument.copy_(torch.randn(shape, generator=generator).to(getattr(torch, dtype)))
    copies = [Copy(layout) for _ in range(max(everything, 2 * few))]
    mixed = [tuple(a if role == 'input' else b for a, b, (*_, role) in zip(copy.arguments, copies[0].arguments, layout)) for copy in copies]
    scratch, out = torch.empty(2 * l2, dtype=torch.int8, device='cuda'), torch.empty((), dtype=torch.int64, device='cuda')
    pool, sums = torch.empty(-(-2 * l2 // CHUNK) * CHUNK, dtype=torch.uint8, device='cuda'), torch.empty(1 << 18, dtype=torch.int32, device='cuda')

    def read(tensor):
        torch.sum(tensor.view(torch.int64), dim=0, out=out)

    def sweep(kind, tensor):
        for start in range(0, tensor.numel(), CHUNK):
            sweeps[kind](tensor[start:start + CHUNK].view(torch.int32), sums)

    def translate(copy):
        torch.sum(copy.arena.view(torch.int64)[::8192], dim=0, out=out)

    before = {'first': lambda copy: sweep('first', copy.arena), 'normal': lambda copy: sweep('normal', copy.arena),
              'rewrite': lambda copy: copy.arena.copy_(master.arena), 'read': lambda copy: read(copy.arena),
              'purge': lambda copy: (sweep('last', pool), sweep('first', pool))}
    numbers = {'rot': few, 'clean': few, 'rot2': 2 * few, 'fresh': everything}
    timer, found, wall, wrong = first_study.Timer(), {}, {}, {}
    with tvm_ffi.use_torch_stream(torch.cuda.current_stream()):
        copies[0].arena.copy_(master.arena)
        torch.cuda.synchronize()
        began = time.monotonic()
        found['official'] = round(statistics.median(gpu_timing.samples_ms(kernel, tuple(copies[0].arguments), number=LAUNCHES)) * 1e3, 3)
        wall['official'] = round(time.monotonic() - began, 4)
        for mode in MODES:
            base, _, extra = mode.partition('_')
            number, prepare = numbers.get(base, 1), before.get(mode, before.get(extra))
            for copy in copies[:number]:
                copy.arena.copy_(master.arena)
            if extra == 'touch':
                for copy in copies[:number]:
                    read(copy.arena)

            def reset(index):
                copy = copies[index % number]
                if prepare is not None:
                    prepare(copy)
                if mode == 'clean':
                    read(scratch)
                else:
                    scratch.zero_()
                if extra == 'tlb':
                    translate(copy)
            torch.cuda.synchronize()
            began = time.monotonic()
            found[mode] = timer(reset, lambda index: kernel(*(mixed[index] if mode == 'fresh_in' else copies[index % number].arguments)))
            wall[mode] = round(time.monotonic() - began, 4)
            if mode != 'fresh_in':  # every copy holds what its number of launches gives
                spare.arena.copy_(master.arena)
                done, bad = 0, 0
                for copy_index in reversed(range(number)):  # the later copies had the fewer launches
                    launches = 1 if mode == 'rewrite' else len(range(copy_index, everything, number))
                    while done < launches:
                        kernel(*spare.arguments)
                        done += 1
                    bad += not torch.equal(spare.arena, copies[copy_index].arena)
                wrong[mode] = bad
    print(json.dumps({'variant': name, 'us': found, 'wall_s': wall, 'wrong_copies': wrong, 'copies': few, 'copy_bytes': size,
                      'gpu_bytes': torch.cuda.max_memory_allocated(), 'backends': sorted(set(gpu_timing.BACKENDS)), 'l2_bytes': l2}), flush=True)


def inside(names):
    sys.path.insert(0, '/opt/trusted')
    began = time.monotonic()
    for name in names:
        built(name)
    for kind in ('last', 'first', 'normal'):
        built('sweeps', f'sweep_{kind}')
    print(json.dumps({'timer': first_study.installed_timer(), 'build_seconds': round(time.monotonic() - began, 1)}), flush=True)
    for name in names:  # a process each: no kernel meets the lines another one left
        done = subprocess.run([sys.executable, __file__, '--variant', name], capture_output=True, text=True)
        lines = [line for line in done.stdout.splitlines() if line.startswith('{"variant"')]
        print(lines[-1] if lines else json.dumps({'failed': name, 'said': (done.stdout + done.stderr)[-1500:]}), flush=True)
    print(json.dumps({'seconds': round(time.monotonic() - began, 1)}), flush=True)


# ---- here -----------------------------------------------------------------------------------------------------

def judge(times, wrong=(), backends=('cupti',)):
    """The docstring's rules on {variant: {mode: us}}."""
    def gain(mode, v):
        return times[TWINS[v]][mode] - times[v][mode]
    modes = [mode for mode in times['none'] if mode not in ('official', 'zero')]
    kept = {mode: {v: round((gain(mode, v) - gain('fresh', v)) / times[TWINS[v]]['zero'], 4) for v in TWINS} for mode in ('zero', *modes)}
    shift = {mode: {p: round(times[p][mode] / times[p]['zero'] - 1, 4) for p in PLAIN} for mode in modes}
    stops = [mode for mode in FIXES if max(map(abs, kept[mode].values())) <= 0.02]
    same = [mode for mode in FIXES if max(map(abs, shift[mode].values())) <= 0.01]
    removed = {p: round(1 - (times[p]['fresh_tlb'] - times[p]['zero']) / (times[p]['fresh'] - times[p]['zero']), 2)
               for p in ('none', 'ref') if times[p]['fresh'] != times[p]['zero']}
    result = {'stops': stops, 'same': same, 'fresh_shift_removed_by_translation': removed,
              'fresh_shift_is_translation': len(removed) == 2 and min(removed.values()) >= 2 / 3, 'kept': kept, 'shift_of_plain_kernels': shift}
    apart = [p for p in PLAIN if max(abs(times[p][m] / times[p]['zero'] - 1) for m in ('official', 'zero_again')) > 0.05]
    why = (f'official, zero and zero_again differ: {apart}' if apart else f'timed by {backends}' if list(backends) != ['cupti'] else
           f'wrong results: {wrong}' if wrong else 'the hinted loads gain nothing now' if kept['zero']['loads'] < 0.1 else None)
    if why:
        return {'verdict': 'invalid', 'why': why, **result}
    both = [mode for mode in stops if mode in same]
    return {'verdict': 'winner' if both else 'recalibrate' if stops else 'none', 'mode': (both or stops or [None])[0], **result}


def cost(walls, largest=151_300_000, l2=132_644_864):
    """{mode: [extra seconds per evaluation, extra bytes for the largest task]}: a candidate and its Torch baseline, three
    samples each of 58 launches with FlashInfer's own."""
    extra = {}
    for mode in FIXES:
        slower = max(wall[mode] - wall['zero'] for wall in walls.values()) / (DRY + LAUNCHES) * 2 * 3 * 58
        number = {'rot': copies_needed(largest, l2), 'rot2': 2 * copies_needed(largest, l2), 'fresh': 58}.get(mode.partition('_')[0], 1)
        extra[mode] = [round(slower, 3), (number - 1) * largest + {'rewrite': largest, 'purge': 2 * l2}.get(mode, 0)]
    return extra


def summarize(found):
    lines = [line for request in found.values() for line in request['lines']]
    timed, us, wall = [line for line in lines if 'variant' in line], {}, {}
    for line in timed:
        for every, key in ((us, 'us'), (wall, 'wall_s')):
            for mode, value in line[key].items():
                every.setdefault(line['variant'], {}).setdefault(mode, []).append(value)
    median = lambda every: {name: {mode: round(statistics.median(v), 4) for mode, v in modes.items()} for name, modes in every.items()}
    summary = {'us': median(us), 'range_us': {name: {mode: [min(v), max(v)] for mode, v in modes.items()} for name, modes in us.items()},
               'wall_s': median(wall), 'copies': {line['variant']: line['copies'] for line in timed},
               'gpu_bytes': {line['variant']: line['gpu_bytes'] for line in timed}, 'failed': [line for line in lines if 'failed' in line],
               'request_seconds': [line['seconds'] for line in lines if 'seconds' in line]}
    missing = sorted({*PLAIN, *TWINS} - set(us))
    if missing:
        return {'verdict': 'invalid', 'why': f'not timed: {missing}', **summary}
    wrong = sorted({f'{line["variant"]} {mode}: {bad}' for line in timed for mode, bad in line['wrong_copies'].items() if bad})
    return {**judge(summary['us'], wrong, sorted({b for line in timed for b in line['backends']})),
            'extra_seconds_and_bytes': cost(summary['wall_s']), **summary}


def main(argv):
    if argv[:1] == ['--inside']:
        return inside(argv[1:])
    if argv[:1] == ['--variant']:
        return time_variant(argv[1])
    dry = argv[:1] == ['--dry']
    if len(argv) != 3 + dry:
        raise SystemExit(__doc__)
    output, silu, gdn = map(Path, argv[-3:])
    first_study.here()
    from examples.tirx_agent.task_registry import controls
    reference = {name: Path(controls()[name]).read_text() for name in ('silu_and_mul', 'gemm_mlp', 'gemv_decode')}
    kernels = sources(silu.read_text(), reference['silu_and_mul'], gdn.read_text(), reference['gemm_mlp'], reference['gemv_decode'])
    scripts = (Path(__file__).resolve(), Path(first_study.__file__).resolve())
    return asyncio.run(first_study.send(output.resolve(), first_study.rotated(GROUPS, ROUNDS), kernels, 'sweeps', scripts, summarize, dry))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
