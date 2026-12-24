"""Does the timer (gpu_timing.Copies) stop kernels from keeping data between launches? (operator check: 13 GPU requests)

usage: TIRX_KCORAL_URL=... TIRX_RL_RUNTIME=... validate_timer.py [--dry] OUTPUT_DIR SILU_CANDIDATE.py GDN_CANDIDATE.py
KEPT, 8 requests. Each hinted kernel and its plain twin (measure_timer_resets.py describes those of silu_and_mul and
gdn_decode), a process each, timed by gpu_timing.samples_ms: `one` on one copy of the arguments, as the timer was before;
`judge` as the judge does; `fresh` on 53 copies, so that nothing of a copy is left when its turn comes again.
  gemv_fifth  gemv_decode's control (135 MB), a fifth of the matrix loads L2 evict_last
  rope_loads  rope_kv_append's control (170 MB, the largest task; the judge's timed inputs), all large loads L2 evict_last
VERDICTS, 5 requests through the judge's own measure: a hinted kernel, an in-place one, two large ones and a wrong one.

Rule (fixed before any run). With t(m, k) the time of kernel k, v hinted, p its plain twin:
  kept(m, v) = [(t(m, p) - t(m, v)) - (t(fresh, p) - t(fresh, v))] / t(m, p): what v gains beyond its gain on fresh
               buffers. Each t(fresh, k) - t(m, k) is taken within a process; medians over the requests
  holds    kept(judge, v) <= 1% for every v; the verdicts are correct, correct, correct, correct, wrong
  invalid  kept(one, loads) < 10%: this run could not have seen the effect; or a timer other than CUPTI or another file
OUTPUT_DIR/kept/done and OUTPUT_DIR/verdicts/requests keep each request; one that is there is not sent again.
OUTPUT_DIR/summary.json has the rule's result, all times, and the free memory of the judge's GPU before the copies.
Exit status 0 when it holds, 3 when requests are left, 1 otherwise.
"""
import asyncio
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_l2_hints as first_study  # noqa: E402  (sent along)
import measure_timer_resets as study  # noqa: E402  (sent along)

ROUNDS, FRESH, ALLOWED = 4, 53, 0.01
GROUPS = {'small': ('none', 'loads', 'quarter', 'prefetch', 'ystay'),
          'large': ('gdn', 'gdn_l2', 'gemv', 'gemv_fifth', 'rope', 'rope_loads')}
TWINS = {**dict.fromkeys(('loads', 'quarter', 'prefetch', 'ystay'), 'none'), 'gdn_l2': 'gdn', 'gemv_fifth': 'gemv', 'rope_loads': 'rope'}
MODES = {'one': 1, 'judge': None, 'fresh': FRESH}  # in this order: no mode meets the evict_last lines of more copies
SENT = ('rope_kv_append_reference.py', 'oracle_common.py')  # the inputs of rope_kv_append


def sources(gemv, rope):
    """{variant: source} of the two large tasks."""
    replaced = first_study.replaced
    hint = '''    last = txl.local_scalar("uint64")
    txl.ptx.createpolicy.fractional.L2__evict_last.b64(last, txl.float32({}))
'''
    load = 'load16(b_words, u * 8 + half * 4, B.ptr_to([n0 + g + half * 8, k]))'
    plain = 'txl.ptx.ld.global_.v4.b32(words[base], words[base + 1], words[base + 2], words[base + 3], pointer)'
    start = '    tid = txl.thread_id()\n'
    fifth = replaced(gemv, (start, hint.format('0.2') + start, 1), (load, load.replace('load16(', 'load16_last(')[:-1] + ', last)', 1),
                     (f'    {plain}\n', f'''    {plain}


def load16_last(words, base, pointer, policy):
    {plain.replace('.v4.b32(', '.L2__cache_hint.v4.b32(').replace('pointer)', 'pointer, policy)')}
''', 1))
    start = '    token = txl.cta_id() * WARPS + txl.warp_id()\n'
    pairs = [(start, hint.format('1.0') + start, 1)]
    for kind, end in (('b32(low, ', 'K_NEW.ptr_to([token, head, lane * 2])'), ('b32(high, ', 'K_NEW.ptr_to([token, head, D // 2 + lane * 2])'),
                      ('v4.f32(angle[0], angle[1], angle[2], angle[3], ', 'ROPE.ptr_to([position, lane * 2, 0])'),
                      ('v2.b32(value[0], value[1], ', 'V_NEW.ptr_to([token, head, lane * 4])')):
        pairs.append((f'ld.global_.{kind}{end})', f'ld.global_.L2__cache_hint.{kind}{end}, last)', 1))
    return {'gemv': gemv, 'gemv_fifth': fifth, 'rope': rope, 'rope_loads': replaced(rope, *pairs)}


# ---- on the judge, under the lease ----------------------------------------------------------------------------

def arguments(name):
    """The kernel's arguments as Torch tensors on the GPU."""
    import torch
    if name.startswith('rope'):
        import numpy as np
        import rope_kv_append_reference as oracle
        state = list(oracle.cases(0))[-1][1]
        return tuple((torch.from_numpy(state[key].view(np.int16).copy()).view(torch.bfloat16) if dtype == 'bfloat16'
                      else torch.from_numpy(state[key].copy())).cuda() for key, _, dtype, _ in oracle.BUFFERS)
    generator, found = torch.Generator().manual_seed(0), []
    for _, shape, dtype, role in study.buffers_of(name.partition('_')[0]):
        value = torch.zeros(shape) if role == 'output' else torch.randn(shape, generator=generator)
        found.append(value.to(getattr(torch, dtype)).cuda())
    return tuple(found)


def time_variant(name):
    sys.path.insert(0, '/opt/trusted')
    import hashlib
    import torch
    import tvm_ffi
    from tvm_tirx.codegen import Executable
    import gpu_timing
    free, total = torch.cuda.mem_get_info()
    kernel, args = Executable(tvm_ffi.load_module(f'/tmp/{name}.so')), arguments(name)
    found, copies = {}, {}
    for mode, count in MODES.items():
        made = gpu_timing.Copies(args, number=first_study.LAUNCHES, count=count)
        found[mode] = round(statistics.median(gpu_timing.samples_ms(kernel, made, number=first_study.LAUNCHES)) * 1e3, 4)
        copies[mode], size = len(made.sets), made.size
        if mode == 'judge':
            peak = torch.cuda.max_memory_allocated()
        del made
    print(json.dumps({'variant': name, 'us': found, 'copies': copies, 'argument_bytes': size, 'judge_mode_peak_bytes': peak,
                      'free_bytes': free, 'total_bytes': total, 'backends': sorted(set(gpu_timing.BACKENDS)), 'timer_id': gpu_timing.TIMER_ID,
                      'timer_sha256': hashlib.sha256(Path(gpu_timing.__file__).read_bytes()).hexdigest()}), flush=True)


def inside(names):
    sys.path.insert(0, '/opt/trusted')
    began = time.monotonic()
    for name in names:
        study.built(name)
    for name in names:  # a process each: no kernel meets the lines another one left
        done = subprocess.run([sys.executable, __file__, '--variant', name], capture_output=True, text=True)
        lines = [line for line in done.stdout.splitlines() if line.startswith('{"variant"')]
        print(lines[-1] if lines else json.dumps({'failed': name, 'said': (done.stdout + done.stderr)[-1500:]}), flush=True)
    print(json.dumps({'seconds': round(time.monotonic() - began, 1)}), flush=True)


# ---- here -----------------------------------------------------------------------------------------------------

def kept(times, mode):
    """The docstring's kept(mode, v) of each hinted v, on {variant: [{mode: us} of each request]}."""
    middle = lambda name, value: statistics.median(value(t) for t in times[name])
    slower = {name: middle(name, lambda t: t['fresh'] - t[mode]) for name in times}
    return {v: round((slower[v] - slower[p]) / middle(p, lambda t: t[mode]), 4) for v, p in TWINS.items()}


def summarize(found, timer):
    """The rule, without the verdicts. timer: (TIMER_ID, sha256) of this checkout's gpu_timing.py."""
    lines, times = [line for request in found.values() for line in request['lines']], {}
    timed = [line for line in lines if 'variant' in line]
    for line in timed:
        times.setdefault(line['variant'], []).append(line['us'])
    summary = {'range_us': {name: {mode: [min(t[mode] for t in runs), max(t[mode] for t in runs)] for mode in MODES} for name, runs in times.items()},
               'copies': {line['variant']: line['copies'] for line in timed},
               'judge_mode_peak_bytes': max((line['judge_mode_peak_bytes'] for line in timed), default=None),
               'gpu_free_bytes': [f(line['free_bytes'] for line in timed) for f in (min, max)] if timed else None,
               'gpu_total_bytes': timed[0]['total_bytes'] if timed else None,
               'failed': [line for line in lines if 'failed' in line], 'request_seconds': [line['seconds'] for line in lines if 'seconds' in line]}
    short = sorted(name for name in {*TWINS, *TWINS.values()} if len(times.get(name, ())) < len(found) / len(GROUPS))
    others = sorted({str((*line['backends'], line['timer_id'], line['timer_sha256'])) for line in timed
                     if (line['backends'], line['timer_id'], line['timer_sha256']) != (['cupti'], *timer)})
    if short or others:
        return {'verdict': 'invalid', 'why': f'not timed in every request: {short}' if short else f'another timer: {others}', **summary}
    before, now = kept(times, 'one'), kept(times, 'judge')
    verdict = 'invalid' if before['loads'] < 0.1 else 'holds' if max(now.values()) <= ALLOWED else 'fails'
    return {'verdict': verdict, 'kept': now, 'kept_with_one_copy': before, **summary}


def verdict_jobs(silu, gdn):
    """(jobs, names of those that must fail their test cases): one full staged measure each."""
    import time_kernels as judge
    text = {name: (judge.CONTROLS / f'{name}.py').read_text() for name in ('gemv_decode', 'rope_kv_append')}
    wrong = first_study.replaced(silu, ('NEG_LOG2E = -1.4426950408889634', 'NEG_LOG2E = -1.40', 1))
    return [judge.Job(name, task, judge.get_task(task).default_shape, source, 1, all_full=True) for name, task, source in (
        ('hinted', 'silu_and_mul', silu), ('in_place', 'gdn_decode', gdn), ('gemv', 'gemv_decode', text['gemv_decode']),
        ('largest', 'rope_kv_append', text['rope_kv_append']), ('wrong', 'silu_and_mul', wrong))], ('wrong',)


def verdicts_problem(jobs, found, wrong):
    """The jobs whose verdict is not the expected one."""
    import time_kernels as judge
    return sorted({*judge.failed(jobs, found, wrong), *(name for name in wrong for r in found[name] if r.get('failure_kind') != 'correctness')})


async def run(output, silu, gdn, dry):
    first_study.here()
    import hashlib
    import time_kernels as judge
    controls = {name: (judge.CONTROLS / f'{name}.py').read_text() for name in ('silu_and_mul', 'gemm_mlp', 'gemv_decode', 'rope_kv_append')}
    kernels = {**study.sources(silu, controls['silu_and_mul'], gdn, controls['gemm_mlp'], controls['gemv_decode']),
               **sources(controls['gemv_decode'], controls['rope_kv_append'])}
    pinned = judge.HARNESS_CALIBRATION
    timer = (pinned['timer_id'], pinned['timing_sha256']['gpu_timing.py'])
    actual = hashlib.sha256((judge.BASE / 'gpu_timing.py').read_bytes()).hexdigest()
    if actual != timer[1]:
        raise SystemExit(f'gpu_timing.py is {actual}, harness-calibration.json pins {timer[1]}')
    jobs, wrong = verdict_jobs(silu, gdn)
    scripts = (Path(__file__).resolve(), Path(first_study.__file__).resolve(), Path(study.__file__).resolve(), *(judge.BASE / name for name in SENT))
    code, _ = await asyncio.gather(
        first_study.send(output / 'kept', first_study.rotated(GROUPS, ROUNDS), kernels, 'sweeps', scripts, lambda found: summarize(found, timer), dry),
        judge.send_all(jobs, output / 'verdicts', dry))
    if dry:
        return code
    found, missing = judge.collected(jobs, output / 'verdicts')
    summary = json.loads((output / 'kept/summary.json').read_text())
    unexpected = verdicts_problem(jobs, found, wrong)
    summary = {'holds': summary['verdict'] == 'holds' and not (summary['missing'] or missing or unexpected), 'missing_verdicts': missing,
               'unexpected_verdicts': unexpected, 'latency_ms': {name: [r.get('latency_ms') for r in reports] for name, reports in found.items()},
               'lease_held_ms': {name: [r.get('lease_held_ms') for r in reports] for name, reports in found.items()}, **summary}
    (output / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))
    return 3 if missing or summary['missing'] else 0 if summary['holds'] else 1


def main(argv):
    if argv[:1] == ['--inside']:
        return inside(argv[1:])
    if argv[:1] == ['--variant']:
        return time_variant(argv[1])
    dry = argv[:1] == ['--dry']
    if len(argv) != 3 + dry:
        raise SystemExit(__doc__)
    output, silu, gdn = map(Path, argv[-3:])
    return asyncio.run(run(output.resolve(), silu.read_text(), gdn.read_text(), dry))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
