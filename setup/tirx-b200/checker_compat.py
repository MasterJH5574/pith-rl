"""Conservative representation lowering for the rc0 native checker.

The checker still does not model vectorized For nodes. Only independent stores
into ordinary contiguous tensors are scalarized; GPU compilation uses the
original function. Unknown aliasing, effects and layouts remain unsupported.
"""
import hashlib
import itertools
import json
import math
import re
import time

import numpy as np


class CheckerUnsupportedError(ValueError):
    pass


def share_ptx_table():
    """Group tvm-tirx's PTX table once, not once for every PTX call it prints.

    The checkers print each IR node for their source map, and the printer resolves every PTX call
    through a new PTXNamespace. The grouping depends only on the fixed table and nothing changes
    it, so the default namespaces can share one and print the same text.
    """
    from tvm_tirx.backend.cuda.ptx import engine
    original=engine.PTXNamespace.__init__
    if getattr(original,'shares_table',False):return
    shared=engine.PTXNamespace()
    def init(self,table=None):
        if table is None:self.__dict__.update(shared.__dict__)
        else:original(self,table)
    init.shares_table=True
    engine.PTXNamespace.__init__=init


# Launch settings that only tell CUDA how to schedule: how the driver splits an SM's memory between L1 and shared memory
# (cuLaunchKernelEx's CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, a preference in percent). NumSim refuses a
# launch field it does not know, which left candidates that passed every GPU test without a grade.
LAUNCH_HINTS={'preferred_shared_memory_carveout':range(101)}


def without_launch_hints(func):
    """(func without the LAUNCH_HINTS of its device_entry, their names). A value that is not a constant in the
    field's range stays, and is refused as before."""
    import tvm_tirx as tvm
    dropped,statements=[],[]
    for stmt in func.body.seq:
        fields=(stmt.attrs.get('cuda.launch_fields') if isinstance(stmt,tvm.ir.RegionStmt)
                and stmt.op.name=='tirx.device_entry' else None)
        pairs=list(zip(map(str,fields or ()),stmt.args,strict=True)) if fields is not None else []
        hints=[name for name,value in pairs if name in LAUNCH_HINTS and isinstance(value,tvm.ir.IntImm)
               and int(value) in LAUNCH_HINTS[name]]
        if hints:
            kept=[(name,value) for name,value in pairs if name not in hints]
            stmt=tvm.ir.RegionStmt(stmt.op,[value for _,value in kept],stmt.body_params,
                                   {**dict(stmt.attrs.items()),'cuda.launch_fields':[name for name,_ in kept]},
                                   stmt.body,stmt.result_vars,loc=stmt.loc)
            dropped+=hints
        statements.append(stmt)
    return (func.with_body(tvm.ir.SeqStmt(statements,loc=func.body.loc)) if dropped else func),dropped


def normalize_for_checks(func):
    import tvm_tirx as tvm
    from tvm_ffi import structural_equal
    from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
    share_ptx_table()
    func,hints=without_launch_hints(func)
    nodes=list(post_order_nodes(func.body))
    # Parameters are independently allocated by our judge. Only fresh allocations
    # are added; a view/decl_tensor is not evidence of distinct backing storage.
    independent=list(func.params)
    for node in nodes:
        if isinstance(node,tvm.ir.Bind) and getattr(getattr(node.value,'op',None),'name','')=='tirx.alloc_tensor':
            independent.append(node.var)
    def ordinary(var):
        return (any(structural_equal(var,x) for x in independent)
                and getattr(var.ty,'layout',None) is None)
    loops=[n for n in nodes if isinstance(n,tvm.ir.For) and n.kind==tvm.ir.ForKind.VECTORIZED]
    for loop in loops:
        stores=list(loop.body.seq)
        if (not all(isinstance(x,tvm.ir.IntImm) for x in (loop.begin,loop.end,loop.step))
                or int(loop.end)<=int(loop.begin) or int(loop.step)!=1
                or not all(isinstance(s,tvm.ir.TensorStore) for s in stores)):
            raise CheckerUnsupportedError('Vectorized loop requires positive extent and simple stores.')
        reads=[]
        for node in post_order_nodes(loop.body):
            if isinstance(node,tvm.ir.TensorLoad):reads.append(node.source)
            if isinstance(node,tvm.ir.Call):
                raise CheckerUnsupportedError('Opaque calls in a vectorized loop are unsupported.')
        def coefficient(expr):
            if expr.same_as(loop.var):return 1
            if not any(n.same_as(loop.var) for n in post_order_nodes(expr)):return 0
            if isinstance(expr,(tvm.tirx.Add,tvm.tirx.Sub)):
                a,b=coefficient(expr.a),coefficient(expr.b)
                if a is not None and b is not None:return a+b if isinstance(expr,tvm.tirx.Add) else a-b
            return None
        writes=[]
        for stmt in stores:
            if (not ordinary(stmt.dest) or not all(coefficient(i)==0 for i in stmt.indices[:-1])
                    or coefficient(stmt.indices[-1]) in (None,0)
                    or any(structural_equal(stmt.dest,x) for x in writes)):
                raise CheckerUnsupportedError('Vectorized store lane independence is not established.')
            writes.append(stmt.dest)
        if any(not ordinary(r) or any(structural_equal(r,w) for w in writes) for r in reads):
            raise CheckerUnsupportedError('Vectorized aliases or read/write overlap are unsupported.')
    normalized=tvm.tirx.transform.VectorizeLoop(False)(tvm.IRModule({'main':func}))['main'] if loops else func
    return normalized, {'native_rc0':True,'vectorized_loops_scalarized':len(loops),'gpu_ir_unchanged':True,
                        **({'launch_hints_dropped':hints} if hints else {})}


# A literal loop nest is rolled for the checkers only when its unrolled form is this large, and
# never beyond the upper bound (tests lower the threshold to check parity on small kernels).
ROLL_MIN_ITERATIONS = 4096
ROLL_MAX_ITERATIONS = 16384


def checked_loop_form(path, source, original, *, entry, parameters):
    """Avoid enormous Rust checker functions from literal Python range loops.

    A compact traced loop is a proposal, not trusted evidence. Fully expand it
    with TVM; it must match the *unmodified original* PrimFunc structurally.
    Integer constant folding on the expansion handles e.g. 2*k after unrolling;
    simplifying both sides alike also inlines let-bound launch values such as
    thread_id. Module-level helper functions may be called from the loops: only
    the entry's own loops are rolled, and the expansion must still match.
    No match => check the original as before. Never return this IR to GPU codegen.
    """
    import ast
    import tempfile
    from pathlib import Path
    import tvm_tirx as tvm
    from tvm_ffi import structural_equal
    from factory_contract import load_kernel

    tree = ast.parse(source)
    functions = [n for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == entry]
    if len(functions) != 1 or not isinstance(functions[0], ast.FunctionDef):
        return original, 0
    fn = functions[0]
    if not any(isinstance(d, ast.Call) and ast.unparse(d.func) == 'txl.kernel' for d in fn.decorator_list):
        return original, 0

    largest = 0
    loops = 0

    def inspect(node, product):
        nonlocal largest, loops
        if isinstance(node, ast.For):
            it = node.iter
            if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name)
                    and it.func.id == 'range' and not it.keywords and len(it.args) == 1
                    and isinstance(it.args[0], ast.Constant) and type(it.args[0].value) is int
                    and 0 < it.args[0].value <= 256 and isinstance(node.target, ast.Name) and not node.orelse):
                return False
            loops += 1
            product *= it.args[0].value
            largest = max(largest, product)
        if product > ROLL_MAX_ITERATIONS or isinstance(node, (ast.If, ast.IfExp, ast.With, ast.Break, ast.Continue, ast.While)):
            return False
        return all(inspect(child, product) for child in ast.iter_child_nodes(node))

    if not inspect(fn, 1) or largest < ROLL_MIN_ITERATIONS:
        return original, 0

    class Roll(ast.NodeTransformer):
        def visit_For(self, node):
            self.generic_visit(node)
            frame = ast.Call(ast.Attribute(ast.Name('txl', ast.Load()), 'unroll', ast.Load()),
                             node.iter.args, [])
            return ast.copy_location(ast.With([ast.withitem(frame, node.target)], node.body), node)

    with tempfile.TemporaryDirectory() as directory:
        candidate = Path(directory) / 'checker_loop_proposal.py'
        Roll().visit(fn)
        candidate.write_text(ast.unparse(ast.fix_missing_locations(tree)))
        try:
            compact = load_kernel(candidate, entry=entry, parameters=parameters)
            expanded = tvm.tirx.transform.UnrollLoop()(tvm.IRModule({'main': compact}))
            simplify = tvm.tirx.transform.StmtSimplify()
            simplified = simplify(expanded)['main']
            if (structural_equal(original, expanded['main']) or structural_equal(original, simplified)
                    or structural_equal(simplify(tvm.IRModule({'main': original}))['main'], simplified)):
                return compact, loops
        except Exception:
            # Optional optimization could not be proven; no verdict inferred.
            pass
    return original, 0


# Synccheck's search limits, keyed by the resource usage each bounds (api.default_resource_limits).
_SYNC_LIMITS = {'schedules': 'max_schedules', 'backtrack_nodes': 'max_backtrack_nodes',
                'events_in_current_run': 'max_events_per_run', 'total_events': 'max_total_events',
                'loop_steps': 'max_loop_steps', 'wall_time_ms': 'max_wall_time_ms',
                'diagnostic_bytes': 'max_diagnostic_bytes'}


def _within_limits(report, scale):
    """The reduced launch's synccheck search usage, bounded for the full launch, is inside every limit.

    Deterministic: it reads only counts, never the run's elapsed time, so the same kernel always
    gets the same decision. Each count is bounded by what synccheck charges to it (engine
    sync_check_python native_sync_check_search_resource_usage), with `scale` the largest class:
    - schedules: always 1, one concrete execution per check whatever the launch (_CONSTANT).
    - events and loop_steps: sums over the warps of the one execution; backtrack_nodes: the visited
      states of the fixed synchronization search, summed over its independent components
      (sync_fixed_verifier merge_verification_result). Under the analysis's allowlist no component
      spans two CTAs (no cluster, mbarrier, tcgen05 or setmaxnreg operation), and every CTA runs its
      representative's program, so the full launch's sum is at most `scale` times the reduced
      one's (_ADDITIVE; measured exact on 24 v12o/v12p kernels, 2026-12-15 cta-audit cov1).
    - wall_time_ms: the search's elapsed time, which no run bounds for another. In its place the
      full launch's search time is estimated from its bounded counts (_SEARCH_MS_PER_COUNT, an upper
      fit of cov1's full launches) and must stay within 1 / WALL_SAFETY of the limit.
    - diagnostic_bytes: a clean result's are the effect journal, which the engine summarizes instead
      of exceeding its limit (sync_check_python SyncCheckEffectPayloadPlan); a result with findings
      is bounded by `scale` and SEARCH_MARGIN more, its growth not being measured.
    A count this does not know refuses."""
    coverage = (report.get('native') or {}).get('coverage')
    if coverage is None:
        return True
    usage, limits = coverage.get('resource_usage') or {}, coverage.get('resource_limits') or {}
    estimate_ms = 0.0
    for name, used in usage.items():
        if name == 'diagnostic_bytes' and report.get('verdict') == 'clean':
            continue
        limit = limits.get(_SYNC_LIMITS.get(name, ''))
        if not isinstance(used, (int, float)) or not isinstance(limit, (int, float)):
            return False
        if name in _CONSTANT:
            bound = used
        elif name in _ADDITIVE:
            bound = used * scale
            estimate_ms += bound * _SEARCH_MS_PER_COUNT.get(name, 0.0)
        elif name == 'diagnostic_bytes':
            bound = used * scale * SEARCH_MARGIN
        elif name == 'wall_time_ms':
            continue  # estimated from the counts below
        else:
            return False
        if bound > limit:
            return False
    wall = limits.get('max_wall_time_ms')
    if not isinstance(wall, (int, float)):
        return False
    return estimate_ms * WALL_SAFETY <= wall


# Synccheck counters by how the full launch's usage follows from the reduced launch's (_within_limits).
# Additive: the 2026-12-13 j-lc256b gqa_prefill_d256 kernel 0bb704 had 40,320 events on 32
# representatives and 322,560 = 8 x 40,320 on 256 CTAs; backtrack_nodes is one per CTA on cov1.
_CONSTANT = ('schedules',)
_ADDITIVE = ('events_in_current_run', 'total_events', 'loop_steps', 'backtrack_nodes')
# Search milliseconds per count of the full launch: on cov1 (24 full launches, 0.02-3.0 s of search)
# every launch's wall time is below backtrack_nodes x 4 ms + (total_events + loop_steps) x 0.5 us,
# the per-CTA term covering the slowest projection seen (3.7 ms) and the per-step term the slowest
# step-heavy launch (gqa_prefill_d256 6c60ed: 4.7 M counts, 0.56 s).
_SEARCH_MS_PER_COUNT = {'backtrack_nodes': 4.0, 'total_events': 0.0005, 'loop_steps': 0.0005}
WALL_SAFETY = 2
# The most CTAs whose estimated search, one visited state each, is inside the 30 s limit (_split_classes).
SPLIT_CTAS = 3750


# Plans of the kernels this process analyzed, by task and the normalized function's structural
# hash: the gate checks one kernel twice.
_PLANS = {}


def _plan_key(func):
    import os
    from tvm_ffi import structural_hash
    try:
        return os.environ.get('TIRX_TASK', ''), int(structural_hash(func))
    except Exception:
        return None


def representative_check(mode, func, inputs, normalization):
    """The report of `mode` on one CTA per equivalence class (analyze_ctas); None to check the full
    launch instead.

    When the analysis proves every CTA equivalent to its class's representative and no two CTAs
    share written memory, the full launch is clean exactly when the reduced launch is. A clean
    reduced result is used as is; one with findings only through carried_report, which keeps the
    data races and uninitialized reads of the representatives, each a defect of that CTA of the
    launch, in the launch's own ids. A refusal, any other result, non-zero data, and search usage
    that could reach a limit all return None, and the caller checks every CTA. The proof reads every
    unwritten tensor as zeros (obligation 3, zero_locals) or, for an integer input with other values
    (harness_check.control_input_runs), as those values; its plan holds for these inputs only. The usage is that of
    the search that ran, on the representatives: a launch whose own search would end incomplete at a
    limit, and hence ungraded, is graded by it."""
    import tirx_harness
    from tvm_ffi import structural_equal
    control = {name: np.asarray(value) for name, value in inputs.items() if np.asarray(value).any()}
    dtypes = {str(param.name): str(param.dtype) for param in func.params}
    # BF16 data travels as uint16: the declared dtype tells it from an integer input.
    if any(value.dtype.kind not in 'iu' or dtypes.get(name) != str(value.dtype) for name, value in control.items()):
        return None
    try:
        key = _plan_key(func)
        if key is not None and control:
            digest = hashlib.sha256()
            for name in sorted(control):
                digest.update(f'{name} {control[name].dtype} {control[name].shape} '.encode())
                digest.update(np.ascontiguousarray(control[name]).tobytes())
            key = (*key, digest.hexdigest())
        if key is not None and key in _PLANS and not structural_equal(_PLANS[key][0], func):
            key = None  # a hash collision: analyze this function on its own
        if key is None or key not in _PLANS:
            try:
                plan = analyze_ctas(func, control)
                plan['reduced'] = reduced_function(func, plan['grid'], plan['reps'])
            except CtaRefuse:
                plan = None
            if key is not None:
                _PLANS[key] = (func, plan)
        else:
            plan = _PLANS[key][1]
        if plan is None:
            return None
        report = getattr(tirx_harness, mode)(plan['reduced'], dict(inputs)).to_dict()
    except Exception:  # an analysis or reduced-launch fault is never a verdict
        return None
    # The limits bound the search that ran, and that search covers every class. Whether the full
    # launch's own search would have ended inside them (scale = the largest class) says nothing about
    # a CTA: it only decides between this result and an incomplete one.
    if not _within_limits(report, 1):
        return None
    writes = (report.get('native') or {}).get('same_value_writes')
    if not plan['carries'] and (writes or report.get('verdict') != 'clean'):
        return None
    try:
        if report.get('verdict') != 'clean':
            # Every CTA's accesses are its representative's, moved: a buffer that none of these wrote, none of the launch does.
            unwritten = (report.get('native') or {}).get('never_written_buffers')
            report = carried_report(report, plan)
            if report is None:
                return None
            if unwritten:
                report['native'] = {'never_written_buffers': unwritten}
        if writes:  # not findings, but settle (harness_check) decides on them
            report = {**report, 'native': {**(report.get('native') or {}),
                                           'same_value_writes': [_carry_write(write, plan) for write in writes]}}
    except _NoCarry:
        return None
    normalization['checked_ctas'] = len(plan['reps'])
    normalization['launched_ctas'] = int(np.prod(plan['grid']))
    return report


# ---- Findings of the reduced launch, in the launch's own terms ------------------------------------
# A reduced launch runs CTA i as the launch's CTA reps[i], and (analyze_ctas) every representative
# executes there exactly as in the full launch: the same instructions, addresses and values, with no
# other CTA able to affect it. A data race or an uninitialized read inside a representative is
# therefore a defect of that CTA of the full launch, and the full launch's verdict and failure kind
# are those of the reduced one (no engine error anywhere: every CTA runs as its representative).
# The report is kept only after translating each finding to the launch: warps and CTA-owned shared
# allocations to the representative's, and identifiers that exist only in the reduced function
# (source op and loop-site ids, register allocation numbers, the rewritten source text) are
# replaced by the kernel.py line they come from. Other finding kinds, an engine error, an incomplete
# analysis or a truncated findings list keep the full launch.
# This relies on each CTA's execution being deterministic after a race: the checker runs a CTA's
# warps under one schedule, and what a representative reads after a racing access (hence its later
# addresses and findings) is what the same CTA reads in the full launch. Kernels whose per-CTA
# schedule may depend on timing (mbarriers, which the review found nondeterministic) keep only a clean
# reduced result (the plan's `carries`), so their findings never reach this.
CARRIED_KINDS = ('data_race', 'uninitialized_read')


class _NoCarry(Exception):
    pass


def carried_report(report, plan):
    """The reduced launch's error/review report with every finding in the launch's own ids; None
    when a finding is not one this translates exactly (the caller then checks the full launch)."""
    import copy
    findings = report.get('findings')
    if report.get('verdict') not in ('error', 'review') or not isinstance(findings, list) or not findings:
        return None
    if report.get('findings_truncated') or report.get('findings_total') not in (None, len(findings)):
        return None
    if any(not isinstance(f, dict) or f.get('kind') not in CARRIED_KINDS for f in findings):
        return None
    reps, wpc = [int(r) for r in plan['reps']], int(plan['warps_per_cta'])
    try:
        return {**{k: v for k, v in report.items() if k not in ('findings', 'native')},
                'findings': [_carry_finding(f, reps, wpc) for f in findings],
                'carried_from_representatives': True}
    except _NoCarry:
        return None


def _carry_write(write, plan):
    """An entry of the reduced launch's native.same_value_writes in the launch's own ids, as carried_report's."""
    finding = _carry_finding({'status': 'error', 'kind': 'data_race', 'message': write['message'], 'details': write},
                             [int(r) for r in plan['reps']], int(plan['warps_per_cta']))
    return {**finding['details'], 'message': finding['message']}


def _source_line(span):
    """The text of a kernel.py line a finding's source span names, else None."""
    if not isinstance(span, dict) or span.get('kind') != 'span' or not isinstance(span.get('line'), int):
        return None
    name = str(span.get('source_name') or '')
    if not name.endswith('kernel.py'):
        return None
    try:
        lines = open(name).read().splitlines()
    except OSError:
        return None
    return lines[span['line'] - 1].strip() if 0 < span['line'] <= len(lines) else None


def _carry_finding(finding, reps, wpc):
    import copy
    f = copy.deepcopy(finding)
    d = f.get('details')
    if not isinstance(d, dict):
        raise _NoCarry()

    def cta_of(g):
        i = int(g) // wpc
        if not 0 <= i < len(reps):
            raise _NoCarry()
        return i

    def warp(g):
        return reps[cta_of(g)] * wpc + int(g) % wpc

    def scrub(obj):
        """Warps to the launch's; reduced-function ids out; source text from kernel.py."""
        if isinstance(obj, dict):
            if 'global_warp_id' in obj:
                obj['global_warp_id'] = warp(obj['global_warp_id'])
            for k in ('source_op_id', 'loop_site_id'):
                if k in obj:
                    obj[k] = None
            src = obj.get('source')
            if isinstance(src, dict):
                src['source_text'] = _source_line(src.get('source_span'))
                src['source_op_id'] = None
            for v in obj.values():
                scrub(v)
        elif isinstance(obj, list):
            for v in obj:
                scrub(v)

    def scrub_ids(text):
        # source op and loop-site ids of the reduced function: 'source:op:N', 'loops:[op:N@k]', 'op=N'
        text = re.sub(r'\bop([:=])\d+', r'op\1?', text)
        return re.sub(r'(loop_site_id\W{1,3})\d+', r'\1?', text)

    def message(text, shared=None):
        text = scrub_ids(re.sub(r'warp:(\d+)', lambda m: f'warp:{warp(m.group(1))}', text))
        if shared is not None:
            # the shared allocation of the CTA: numbered by its CTA index
            text = text.replace(f'allocation#{shared[0]}:', f'allocation#{shared[1]}:')
        return text

    if f['kind'] == 'data_race':
        sides = [d.get('prior'), d.get('current')]
        if not all(isinstance(x, dict) and isinstance(x.get('operation'), dict) for x in sides):
            raise _NoCarry()
        spaces = {x.get('space') for x in sides}
        ctas = {cta_of(x['operation']['global_warp_id']) for x in sides}
        if len(ctas) != 1 or len(spaces) != 1 or not spaces <= {'shared', 'global'}:
            raise _NoCarry()  # a race between CTAs cannot occur under the proof; refuse it anyway
        (i,), (space,) = ctas, spaces
        shared = None
        if space == 'shared':
            ids = {x['span'].get('allocation_id') for x in sides} | {(d.get('overlap') or {}).get('allocation_id')}
            if ids != {i}:
                raise _NoCarry()
            shared = (i, reps[i])
            for x in sides:
                x['span']['allocation_id'] = reps[i]
            d['overlap']['allocation_id'] = reps[i]
        scrub(d)
        for obj in (f, d):
            if isinstance(obj.get('message'), str):
                obj['message'] = message(obj['message'], shared)
    elif f['kind'] == 'uninitialized_read':
        if d.get('space') == 'shared':
            # A CTA's shared memory is the allocation numbered by its CTA index; the finding may name
            # no warp.
            i = d.get('allocation')
            if not isinstance(i, int) or not 0 <= i < len(reps):
                raise _NoCarry()
            if 'global_warp_id' in d and cta_of(d['global_warp_id']) != i:
                raise _NoCarry()
            d['allocation'] = reps[i]
            old, new = f'allocation#{i} ', f'allocation#{reps[i]} '
        elif d.get('space') == 'register' and 'global_warp_id' in d:
            cta_of(d['global_warp_id'])
            old, new = f"allocation#{d.get('allocation')} ", 'allocation#? '  # a register allocation number of the reduced run
            d['allocation'] = None
        else:
            raise _NoCarry()
        scrub(d)
        for obj in (f, d):
            if isinstance(obj.get('message'), str):
                obj['message'] = message(obj['message']).replace(old, new)
    else:
        raise _NoCarry()
    def nested(obj, top):
        # message strings below the finding's and its details' own (translated above): map their
        # warps and scrub reduced-function ids; one naming an allocation is not translated, refuse
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == 'message' and isinstance(v, str) and not top:
                    if 'allocation#' in v:
                        raise _NoCarry()
                    obj[k] = message(v)
                else:
                    nested(v, False)
        elif isinstance(obj, list):
            for v in obj:
                nested(v, False)

    for k, v in d.items():
        if k != 'message':
            nested(v, False)
    # A fresh digest of the translated finding, in the checker's own id form.
    body = json.dumps({k: v for k, v in f.items() if k != 'id'}, sort_keys=True, default=str)
    f['id'] = (str(f.get('id', '')).rsplit(':', 1)[0] + ':'
               + hashlib.sha256(body.encode()).hexdigest()[:16])
    return f


# ---- Representative CTAs ----------------------------------------------------------------------
# Representative CTAs for the CPU checkers: check one CTA per equivalence class when that is
# provably the same verdict as checking every CTA.
#
# The checkers (synccheck, racecheck) simulate every warp of the launch. In a typical mma.sync GEMM
# or attention kernel most CTAs run the same program on translated global addresses: the CTA index
# only picks which tile of the global tensors a CTA reads and writes. This module proves that
# structure for one kernel, or refuses. A refusal (None plus a reason) means the full launch is
# checked exactly as before.
#
# Proof obligations, all checked here on the checker-normalized function and the concrete launch:
#
# 1. Scope. One device entry, no clusters, and only operations on the allowlist below: plain
#    ld/st/cp.async global accesses, shared/local memory, warp and CTA collectives. No atomics,
#    TMA, tensor memory, mbarriers with cluster scope, grid queries or clocks: nothing through which
#    one CTA can observe another except plain global memory, and nothing that reads the launch shape.
# 2. Classes. Every use of the CTA index outside a global address (loop bounds, conditions, shared
#    and local indices, values stored or computed) is decomposed into its maximal subterms that
#    depend on the CTA index alone. Two CTAs are in one class when all of these subterms evaluate
#    equal. Within a class the CTAs therefore execute the same statements with the same shared and
#    local addresses and the same values, except for global addresses. A scalar local that is
#    assigned once, before all its reads, and never handed to an operation counts as the expression
#    it holds (plain_locals), as a let does: its uses are decomposed, not its assignment.
# 3. Translation. For every CTA c with representative r, and every global access site, the byte
#    address of c is the address of r plus a constant T_B(c) that depends only on the backing
#    tensor B (the same for every site of B and every thread and loop iteration), and T_B(c) is a
#    multiple of the largest access width on B. The address sets are enumerated exactly over every
#    thread and every loop iteration, in exact integer arithmetic: any value outside its type's
#    range (a wrap, truncation or unsigned underflow) refuses. A condition guarding an access
#    narrows the set when it evaluates exactly and is otherwise ignored, which only adds addresses.
#    So c's accesses are r's accesses moved by T_B(c): the same intra-CTA aliasing and alignment.
#    Global tensors must be plain row-major (no layout; a typed view of a tensor's bytes,
#    decl_tensor(reinterpret(X.data)), is X), and an address may be computed from a local only
#    when that local is assigned once, up front, and never handed to an operation or addressed,
#    or when it provably holds 0 (zero_locals: only ever loaded from a tensor no site writes).
#    A tensor that no site writes needs no common translation: every read of it returns the
#    gate's zero input and none can race, so each of its accesses only has to stay in bounds (5)
#    and move by a multiple of the alignment, keeping the representative's alignment.
# 4. Independence. For every tensor with at least one write site, the byte intervals that two
#    different CTAs access are disjoint. So no CTA reads or writes what another CTA writes: no
#    cross-CTA race exists, and every value a CTA reads is the zero the gate initializes memory to
#    or its own earlier write, the same as its representative's.
# 5. Bounds. Every enumerated access of every CTA lies inside its tensor.
#
# Under 1-5 each CTA's execution is its representative's with global addresses translated, and
# CTAs do not interact, so every per-CTA finding of the full launch is a finding of the
# representative, and the full launch has no cross-CTA finding. The reduced launch (one CTA per
# class, the CTA index replaced by the representative's) therefore reaches the full launch's
# verdict. The caller uses only a clean reduced result whose search usage, scaled to the full
# launch, stays well inside the checker's limits; otherwise it checks the full launch as before.

# The smallest number of CTAs a reduction must remove to be worth its analysis.
MIN_REDUCTION = 2
# Points (CTAs x threads x loop iterations) enumerated per access site per chunk of CTAs, and the
# analysis's own wall-clock budget: past it the full launch is checked instead.
CHUNK_POINTS = 1 << 20
ANALYSIS_SECONDS = 60
MAX_WRITE_POINTS = 1 << 25
SEARCH_MARGIN = 4

# Calls a kernel may make, by exact op name; anything else refuses the reduction. Each one acts only
# on its own CTA (registers, shared memory, its own barriers) or is a plain global access the
# analysis enumerates (ld, st, cp.async). Left out on purpose: special-register reads (mov_sreg;
# a string operand naming a %register refuses too), mbarriers, fences (but the proxy fence of the CTA's
# own shared memory, _cta_fence), TMA and tensor maps,
# atomics and reductions, cluster launch control, thread_rank and anything else that reads the
# launch or reaches another CTA.
_PURE = {
    'tirx.reinterpret', 'prim.if_then_else', 'prim.exp', 'prim.exp2', 'prim.log', 'prim.log2', 'prim.log1p',
    'prim.sqrt', 'prim.rsqrt', 'prim.tanh', 'prim.erf', 'prim.pow', 'prim.fabs', 'prim.floor',
    'prim.ceil', 'prim.round', 'prim.nearbyint', 'prim.sigmoid', 'prim.fma', 'tirx.cuda.uint_as_float',
}
# cp.async.bulk.prefetch.L2: a cache hint. The checkers only require its bytes to lie in one tensor, at an
# address and of a size they accept. The analysis takes it for a read of these bytes, which asks for more.
_PREFETCH = 'tirx.ptx.cp_async_bulk_prefetch'
_ALLOWED = _PURE | {
    'tirx.address_of', 'tirx.tensor_data_ptr', 'tirx.decl_tensor', 'tirx.alloc_tensor', 'tirx.ptr_byte_offset',
    'tirx.cuda.block_idx', 'tirx.cuda.warp_id', 'tirx.cuda.lane_id', 'tirx.cuda.linear_thread_id',
    'tirx.cuda.thread_idx', 'tirx.cuda.cta_sync', 'tirx.cuda.warp_sync', 'tirx.cuda.cvta_generic_to_shared',
    'tirx.cuda.cvta_generic_to_local',
    # register arithmetic and conversion
    'tirx.ptx.add', 'tirx.ptx.sub', 'tirx.ptx.mul', 'tirx.ptx.fma', 'tirx.ptx.and',
    'tirx.ptx.or', 'tirx.ptx.xor', 'tirx.ptx.shl', 'tirx.ptx.shr', 'tirx.ptx.max', 'tirx.ptx.min',
    'tirx.ptx.div_f', 'tirx.ptx.rcp', 'tirx.ptx.sqrt', 'tirx.ptx.rsqrt', 'tirx.ptx.lg2', 'tirx.ptx.neg',
    'tirx.ptx.abs_f', 'tirx.ptx.ex2', 'tirx.ptx.cvt', 'tirx.ptx.cvt_bf16x2_f32',
    'tirx.ptx.cvt_bf16x2_f8x2', 'tirx.ptx.cvt_f16x2_f8x2', 'tirx.ptx.mov', 'tirx.ptx.mov_pack_b32x2',
    'tirx.ptx.mov_unpack_b16x2', 'tirx.ptx.mov_unpack_b32x2', 'tirx.ptx.prmt', 'tirx.ptx.add_int',
    'tirx.ptx.sub_int', 'tirx.ptx.mul_int', 'tirx.ptx.mad_int',
    # warp and CTA collectives, tensor-core math on registers and shared memory
    'tirx.ptx.bar_sync', 'tirx.ptx.bar_sync_count', 'tirx.ptx.shfl_sync', 'tirx.ptx.redux_sync_f32',
    'tirx.ptx.ldmatrix', 'tirx.ptx.mma', 'tirx.ptx.fence_proxy',
    # memory: shared/local, or global through an enumerated address operand
    'tirx.ptx.ld', 'tirx.ptx.ld_vec', 'tirx.ptx.st', 'tirx.ptx.st_vec',
    'tirx.ptx.cp_async_cg', 'tirx.ptx.cp_async_cg_src_size', 'tirx.ptx.cp_async_ca_src_size',
    'tirx.ptx.cp_async_commit_group', 'tirx.ptx.cp_async_wait_group', 'tirx.ptx.cp_async_wait_all',
    _PREFETCH,
}
# Never here: mbarriers and tensor memory. What the checks find in such a kernel can depend on when its asynchronous
# work lands, which the engine decides by the steps of the whole launch, so a reduced launch runs other orders. A
# release of tensor memory without a wait was an error on every CTA and clean on the representatives (2026-12-24).
# elect_sync names the lowest active lane; thread_rank is the thread's index in a cluster of one CTA.
_ALLOWED |= {
    'tirx.cuda.elect_sync', 'tirx.ptx.elect_sync', 'tirx.cuda.thread_rank',
    # collectives of one warp and integer functions of registers, as in a search for the sequence of a row
    'tirx.ptx.vote_sync', 'tirx.ptx.vote_sync_ballot', 'tirx.ptx.redux_sync', 'tirx.ptx.redux_sync_bitwise',
    'tirx.ptx.popc', 'tirx.ptx.clz', 'tirx.ptx.bfind', 'tirx.ptx.brev',
    'tirx.ptx.cp_async_cg_ignore_src', 'tirx.ptx.cp_async_ca_ignore_src', 'tirx.ptx.cp_async_ca',
}
# Loads and stores with an ordering: racecheck reports no race between two of them, so a value read may
# depend on when the warps get there, and a branch on it differ between CTAs. A plain access that races is
# reported in either order.
_LOADS_STORES = {'tirx.ptx.ld', 'tirx.ptx.ld_vec', 'tirx.ptx.st', 'tirx.ptx.st_vec'}
_ORDERED = {'acquire', 'release', 'relaxed', 'volatile', 'mmio'}
# Thread queries of a 1-D block (tirx-lite blocks are one-dimensional).
_THREAD_CALLS = {'tirx.cuda.linear_thread_id': 'tid', 'tirx.cuda.warp_id': 'warp', 'tirx.cuda.lane_id': 'lane',
                 'tirx.cuda.thread_idx': 'tid', 'tirx.cuda.thread_rank': 'tid'}
_TYPE_BYTES = {'8': 1, '16': 2, '32': 4, '64': 8, '128': 16}


class CtaRefuse(Exception):
    pass


def _key(node):
    """A hashable identity for an IR node (IR operators overload ==, so nodes are not dict keys)."""
    handle = getattr(node, '__chandle__', None)
    return handle() if callable(handle) else node.id_


def _op(call):
    return getattr(call.op, 'name', str(call.op))


def _cls(node):
    return type(node).__name__


def _allowed(name):
    return name in _ALLOWED


def _int(expr):
    if _cls(expr) == 'IntImm':
        return int(expr.value)
    raise CtaRefuse(f'non-constant {expr}')


def _dtype_bytes(dtype):
    text = str(dtype)
    if re.search(r'x\d+$', text):
        # A vector type (float8_e4m3fnx4 is 4 bytes, int8x16 16): its lane count is not read here.
        raise CtaRefuse(f'vector dtype {text}')
    if text.startswith('float8_'):
        if re.fullmatch(r'float8_e\d+m\d+[a-z]*', text):
            return 1
        raise CtaRefuse(f'unknown dtype {text}')
    for bits in ('128', '64', '32', '16', '8'):
        if text.endswith(bits):
            return _TYPE_BYTES[bits]
    if text in ('bool',):
        return 1
    raise CtaRefuse(f'unknown dtype {text}')


def _tensor_type(var):
    """(shape, dtype, scope) of a tensor-typed Var."""
    ty = var.ty
    try:
        shape = tuple(_int(x) for x in ty.shape)
    except CtaRefuse:
        raise CtaRefuse(f'symbolic shape of {var.name}')
    scope = str(getattr(ty, 'scope', 'global') or 'global')
    return shape, str(ty.dtype), scope


class _Analysis:
    def __init__(self, func, plain=None, deadline=None, control=None):
        self.func = func
        self.control = control or {}  # parameter name -> its values, for each input that is not all zeros
        # Locals known to act like a let: local -> the one value it is assigned (plain_locals).
        self.plain = plain or {}
        body = func.body
        seq = list(body.seq) if _cls(body) == 'SeqStmt' else [body]
        regions = [s for s in seq if _cls(s) == 'RegionStmt' and _op(s) == 'tirx.device_entry']
        if len(regions) != 1 or len(seq) != 1:
            raise CtaRefuse('not exactly one device entry')
        self.region = regions[0]
        args = [_int(a) for a in self.region.args]
        if len(args) != 6:
            raise CtaRefuse('unexpected launch shape')
        self.grid, self.block = tuple(args[:3]), tuple(args[3:])
        if self.block[1:] != (1, 1):
            raise CtaRefuse('multi-dimensional block')
        attrs = str(self.region.attrs)
        if 'cluster' in attrs:
            raise CtaRefuse('cluster launch')
        self.ncta = self.grid[0] * self.grid[1] * self.grid[2]
        self.nthreads = self.block[0]
        self.lets = {}        # Var -> value expr
        self.loop_of = {}     # loop Var -> its For
        self.bound = set()    # every Var a let or a loop binds
        self.deadline = deadline or time.monotonic() + ANALYSIS_SECONDS
        self.tensors = {}     # Var -> dict(kind, shape, dtype, esize, backing, offset)
        for param in func.params:
            shape, dtype, scope = _tensor_type(param)
            if scope not in ('global', ''):
                raise CtaRefuse(f'parameter {param.name} in scope {scope}')
            if getattr(param.ty, 'layout', None) is not None:
                raise CtaRefuse(f'parameter {param.name} has a layout')
            self.tensors[_key(param)] = {'kind': 'global', 'shape': shape, 'dtype': dtype, 'esize': _dtype_bytes(dtype),
                                   'backing': param, 'offset': 0}
        self.backing_bytes = {_key(p): int(np.prod(self.tensors[_key(p)]['shape'])) * self.tensors[_key(p)]['esize']
                              for p in func.params}
        self.names = {_key(p): str(p.name) for p in func.params}
        self.touched = set()  # locals an operation may write: passed to one, addressed, or aliased
        # Locals passed only as the destination of plain global loads: local -> [(backing, order,
        # top level, predicated)], and the locals passed to or exposed by anything else.
        self.loaded = {}
        self.load_sites = {}     # local -> [(site, number of destinations, whether element 0)] of those loads
        self.known = {}          # local -> the site whose element of a control input it holds (known_locals)
        self.exposed = set()
        self.zero = set()  # locals proven to hold 0 (zero_locals), filled once every site is known
        self.local_stores = {}   # local tensor Var -> list of (order, in_scope, indices, value)
        self.local_loads = {}    # local tensor Var -> first load order
        self.local_reads = {}    # local tensor Var -> [(order, scope)] of every read
        self.indexed = set()     # variables read at another index than the constant 0, or named without one
        self.barrier_counts = []  # the thread count of every counted named barrier
        self.order = 0
        self.sites = []          # dict(tensor, indices|offset, write, width, loops)
        self.key_terms = {}      # str -> expr
        self.loops = []
        self.mixed = {}          # node -> expression mixing the CTA index with other values (resolve_keys)
        self.derived = {}        # (coefficient, printed term, its variables)... -> [(coefficient, term)]
        self._deps = {}          # node -> deps(node)
        self._columns = {}       # node -> value of a CTA-index-only expression, one per CTA
        self._reads = {}         # node -> _reads_memory(node)
        self._has_value = {}     # node -> _defined(node)
        self._visited = (None, set())  # (statement number, nodes expr visited in it)
        self._splits = {}        # node -> _split(node)
        self._intervals = {}     # node -> (lo, hi) of an integer expression over the launch, or None

    # ---- dependency classification ----------------------------------------------------------
    def deps(self, expr):
        """Set of {'b', 'x'}: the CTA index, or anything else that varies (threads, loops, memory)."""
        # Remembered per node: a let's value is shared by every use, so walking it at each one would
        # take time exponential in the nesting. Nodes live as long as the function; a let is bound
        # before its first use.
        known = self._deps.get(_key(expr))
        if known is None:
            known = self._deps[_key(expr)] = frozenset(self._deps_of(expr))
        return known

    def _deps_of(self, expr):
        name = _cls(expr)
        if name in ('IntImm', 'FloatImm', 'StringImm'):
            out = set()
        elif name == 'Var':
            if _key(expr) in self.lets:
                out = self.deps(self.lets[_key(expr)])
            else:
                out = {'x'}
        elif name == 'Call':
            op = _op(expr)
            if op == 'tirx.cuda.block_idx':
                out = {'b'}
            elif op in _THREAD_CALLS:
                out = {'x'}
            else:
                out = set()
                for a in expr.args:
                    out |= self.deps(a)
                if op in ('tirx.address_of', 'tirx.tensor_data_ptr'):
                    out |= {'x'}
        elif name == 'TensorLoad' and _key(expr.source) in self.plain:
            out = self.deps(self.plain[_key(expr.source)])
        elif name == 'TensorLoad':
            out = {'x'}
            for i in expr.indices:
                out |= self.deps(i)
        else:
            out = set()
            for child in _children(expr):
                out |= self.deps(child)
        return out

    def collect_key(self, expr):
        """Record that the value of a non-address expression must be the same in every CTA of a class.

        One that depends on the CTA index alone is a class term. One that mixes it with thread, loop
        or memory values is kept for resolve_keys, once the whole kernel is known."""
        d = self.deps(expr)
        if 'b' not in d:
            return
        if d == {'b'}:
            # Printed forms can coincide for different variables (tirx-lite names variables alike);
            # the variables' identities, in order, cannot.
            self.key_terms.setdefault((str(expr), tuple(_vars(expr))), expr)
            return
        self.mixed.setdefault(_key(expr), expr)

    def resolve_keys(self):
        """The class terms that make every mixed expression (collect_key) equal in a class's CTAs.

        Every value other than the CTA index is the same in two CTAs of a class at the same thread and
        iteration (the proof's induction). An integer expression that is a sum B + X of CTA-index
        terms and other terms, with every intermediate value inside its type on the whole launch
        (affine), then has the same value in both when B has: B is its one class term. So is
        B1 - B2 of a comparison of two such sums, whose truth depends on (B1 - B2) + (X1 - X2). Any
        other node is equal when its operands are."""
        seen, todo = set(), list(self.mixed.values())
        while todo:
            if time.monotonic() > self.deadline:
                raise CtaRefuse('analysis over its time budget')
            expr = todo.pop()
            if _key(expr) in seen:
                continue
            seen.add(_key(expr))
            d = self.deps(expr)
            if 'b' not in d:
                continue
            if d == {'b'}:
                self.collect_key(expr)
                continue
            name = _cls(expr)
            terms = None
            if name in _COMPARISONS and _is_int(expr.a) and _is_int(expr.b):
                left, right = self.affine(expr.a), self.affine(expr.b)
                if left is not None and right is not None:
                    terms = left + [(-c, t) for c, t in right]
            elif _is_int(expr):
                terms = self.affine(expr)
            if terms is not None:
                if terms:
                    self.derived.setdefault(tuple((c, str(t), tuple(_vars(t))) for c, t in terms), terms)
                continue
            if name == 'Var':
                # A let whose value mixes the CTA index with other values: decompose its value.
                if _key(expr) in self.lets:
                    todo.append(self.lets[_key(expr)])
            elif name == 'TensorLoad' and _key(expr.source) in self.plain:
                todo.append(self.plain[_key(expr.source)])
            elif name == 'TensorLoad':
                # A global load's address is an enumerated site, and its value is the representative's
                # (independence): only an index into the CTA's own memory must be equal.
                if self.tensors.get(_key(expr.source), {}).get('kind') != 'global':
                    todo.extend(expr.indices)
            else:
                todo.extend(_children(expr))

    # ---- sums of CTA-index terms and other terms ------------------------------------------------
    def column(self, term):
        """The exact value of a CTA-index-only expression in every CTA (int64), range-checked."""
        k = _key(term)
        if k not in self._columns:
            bx, by, bz = _cta_arrays(self.grid, np.arange(self.ncta, dtype=np.int64))
            value = _Eval(self, {'bx': bx, 'by': by, 'bz': bz})(term)
            self._columns[k] = np.broadcast_to(np.asarray(value), (self.ncta,)).astype(np.int64)
        return self._columns[k]

    def total(self, terms):
        """The sum of coefficient x column over (coefficient, CTA-index-only term) pairs."""
        out = np.zeros(self.ncta, dtype=np.int64)
        for coefficient, term in terms:
            values = self.column(term)
            if values.size and max(abs(int(values.min())), abs(int(values.max()))) * abs(coefficient) > 2 ** 60:
                raise CtaRefuse('value too large to evaluate exactly')
            out = _exact(out + values * coefficient)
        return out

    def affine(self, expr):
        """[(coefficient, CTA-index-only term)] when the integer `expr` is their sum plus terms free of
        the CTA index, exactly, in every CTA, thread and iteration; None when that is not shown. The
        sum is exact because every node's value is bounded inside its type (interval)."""
        if self.interval(expr) is None:
            return None
        terms = self._split(expr)
        return None if terms is None else [(c, t) for c, t in terms if c]

    def _split(self, expr):
        """affine's terms before the range check, one per CTA-index node, remembered per node: a let used
        twice would otherwise double them at each level."""
        k = _key(expr)
        if k not in self._splits:
            terms = self._split_of(expr)
            if terms is not None:
                merged = {}
                for c, t in terms:
                    merged[_key(t)] = (merged[_key(t)][0] + c if _key(t) in merged else c, t)
                terms = list(merged.values())
            self._splits[k] = terms
        return self._splits[k]

    def _split_of(self, expr):
        d = self.deps(expr)
        if 'b' not in d:
            return []
        if not _is_int(expr):
            return None
        if d == {'b'}:
            return [(1, expr)]
        name = _cls(expr)
        if name == 'Var':
            return self._split(self.lets[_key(expr)]) if _key(expr) in self.lets else None
        if name == 'TensorLoad':
            return self._split(self.plain[_key(expr.source)]) if _key(expr.source) in self.plain else None
        if name == 'Cast':
            return self._split(expr.value)
        if name in ('Add', 'Sub'):
            left, right = self._split(expr.a), self._split(expr.b)
            if left is None or right is None:
                return None
            return left + (right if name == 'Add' else [(-c, t) for c, t in right])
        if name in ('Mul', 'LShift'):
            value, by = expr.a, expr.b
            if name == 'Mul' and _cls(value) == 'IntImm':
                value, by = by, value
            if _cls(by) != 'IntImm':
                return None
            by = int(by.value)
            if name == 'LShift':
                if not 0 <= by < 63:
                    return None
                by = 2 ** by
            terms = self._split(value)
            return None if terms is None else [(c * by, t) for c, t in terms]
        return None

    def interval(self, expr):
        """(lo, hi) bounding every value the integer or bool `expr` takes in the launch, with it and every
        node it is computed from inside its own type, so that no operation wraps; None when not shown."""
        k = _key(expr)
        if k not in self._intervals:
            self._intervals[k] = None
            try:
                bounds = self._interval(expr)
            except CtaRefuse:
                bounds = None
            if bounds is not None and _in_type(*bounds, str(getattr(expr, 'ty', None))):
                self._intervals[k] = bounds
        return self._intervals[k]

    def _interval(self, expr):
        name = _cls(expr)
        if name == 'IntImm':
            return int(expr.value), int(expr.value)
        if self.deps(expr) == {'b'}:
            values = self.column(expr)
            return int(values.min()), int(values.max())
        if name == 'Var':
            if _key(expr) in self.lets:
                return self.interval(self.lets[_key(expr)])
            loop = self.loop_of.get(_key(expr))
            if loop is None:
                return None
            begin, end = self.interval(loop.begin), self.interval(loop.end)
            if begin is None or end is None:
                return None
            return begin[0], max(begin[0], end[1] - 1)
        if name == 'Call':
            op = _op(expr)
            if op in _THREAD_CALLS:
                if op == 'tirx.cuda.thread_idx' and str(expr.args[0].value) != 'x':
                    return None
                top = self.nthreads - 1
                return 0, {'tid': top, 'warp': top // 32, 'lane': min(top, 31)}[_THREAD_CALLS[op]]
            if op == 'prim.if_then_else':
                return self._union(*expr.args)
            return None
        if name == 'Select':
            return self._union(expr.condition, expr.true_value, expr.false_value)
        if name == 'Cast':
            return self.interval(expr.value) if _is_int(expr) and _is_int(expr.value) else None
        if name == 'TensorLoad':
            if self.is_zero(expr):
                return 0, 0
            if _key(expr.source) in self.known:
                values = self.contents[_key(self.known[_key(expr.source)]['info']['backing'])]
                return int(values.min()), int(values.max())
            return self.interval(self.assigned_once(expr))
        if name in _BIN:
            return _binary_interval(expr, self.interval)
        return None

    def is_zero(self, e):
        """Whether the element is one zero_locals proved 0, read at its only index."""
        if _key(e.source) not in self.zero:
            return False
        if any(_cls(i) != 'IntImm' or int(i.value) != 0 for i in e.indices):
            raise CtaRefuse('address computed from another element of a local')
        return True

    def assigned_once(self, e):
        """The expression whose value every read of local element `e` sees; refuses when that is not shown."""
        if _key(e.source) in self.touched:
            raise CtaRefuse('address computed from a local an operation may write')
        stores = self.local_stores.get(_key(e.source), [])
        if len(stores) != 1:
            raise CtaRefuse('address computed from a local assigned more than once')
        order, top, indices, value, scope = stores[0]
        # An index that reads memory can name another element at the read than at the store.
        if any(_reads_memory(i, self._reads) for i in e.indices):
            raise CtaRefuse('address computed from a local indexed by memory')
        # Assigned once, and read only after that assignment within the loops and branches that
        # enclose it: every read sees the value it assigned in the same iterations.
        reads = self.local_reads.get(_key(e.source), [])
        if any(when <= order or where[:len(scope)] != scope for when, where in reads):
            raise CtaRefuse('address computed from a local not assigned once up front')
        # The same element: the same index expressions over the same variables. Printed forms do
        # not identify them: tirx-lite names every loop variable alike, so loc[j] in a nested loop
        # prints as the loc[i] the outer loop stored.
        if ([str(i) for i in indices] != [str(i) for i in e.indices]
                or [_vars(i) for i in indices] != [_vars(i) for i in e.indices]):
            raise CtaRefuse('address computed from another element of a local')
        return value

    def _union(self, condition, *values):
        bounds = [self.interval(v) for v in values]
        if any(b is None for b in bounds):
            return None
        return min(b[0] for b in bounds), max(b[1] for b in bounds)

    # ---- traversal ----------------------------------------------------------------------------
    def run(self):
        self.stmt(self.region.body)
        contents = {_key(p): self.control[str(p.name)] for p in self.func.params if str(p.name) in self.control}
        self.contents = {k: np.ascontiguousarray(v).reshape(-1) for k, v in contents.items()}
        if len(self.contents) != len(self.control) or set(self.contents) & self.written():
            raise CtaRefuse('a control input the kernel writes')
        self.zero = self.zero_locals()
        self.known = self.known_locals()
        self.whole_cta_barriers()
        self.resolve_keys()
        return self

    def whole_cta_barriers(self):
        """Refuse a counted named barrier (bar.sync id, count) unless its count is all threads of the CTA.

        With fewer, which warps meet can depend on the order they arrive, hence on when their copies land,
        and that differs between CTAs and between the reduced and the full launch (the engine completes
        copies by a queue all CTAs share). Four warps on a barrier of two were clean in racecheck on the
        representative and a data race in the full launch (2026-12-23). A barrier of the whole CTA needs
        every thread once, whatever the order."""
        for count in self.barrier_counts:
            if self.interval(count) != (self.nthreads, self.nthreads):
                raise CtaRefuse('named barrier not shown to count the whole CTA')

    def scope(self):
        """The ids of the loops and if-branches enclosing the current statement, outermost first."""
        return tuple(frame for _, _, frame in self.loops)

    def read_local(self, e):
        self.local_loads.setdefault(_key(e.source), self.order)
        self.local_reads.setdefault(_key(e.source), []).append((self.order, self.scope()))
        if any(_cls(i) != 'IntImm' or int(i.value) != 0 for i in e.indices):
            self.indexed.add(_key(e.source))

    def plain_locals(self):
        """{local: its value} for the integer scalar locals that act like a let.

        Each is assigned once, every read follows that assignment inside the loops and branches that
        enclose it, and no operation is handed the local or its address. Every read then sees the one
        value of the same iteration, so it can be named by that value, as a let is. A register made
        for a readable name (kh = local_scalar("int32", cta % HK)) then no longer splits the CTAs into
        classes when it only picks global addresses."""
        plain = {}
        for local, stores in self.local_stores.items():
            info = self.tensors[local]
            if (len(stores) != 1 or local in self.touched or local in self.indexed
                    or info['kind'] != 'local' or int(np.prod(info['shape'])) != 1):
                continue
            order, _, indices, value, scope = stores[0]
            if (str(getattr(value, 'ty', None)) != info['dtype'] or not _is_int(value)
                    or any(_cls(i) != 'IntImm' or int(i.value) != 0 for i in indices)):
                continue
            if all(when > order and where[:len(scope)] == scope for when, where in self.local_reads.get(local, [])):
                plain[local] = value
        return plain

    def written(self):
        """Keys of the global backings some site writes."""
        return {_key(s['info']['backing']) for s in self.sites if s['write']}

    def zero_locals(self):
        """Scalar locals that hold 0 wherever they are read.

        Only all-zero inputs are ever reduced (representative_check), and a global tensor that
        no site writes keeps those zeros: nothing else in the allowlist writes global memory. A
        scalar local whose every write is a plain load from such a tensor, or a store of the literal
        0, and whose first write runs unconditionally, at top level, before any read, therefore holds
        0 at every read, in every CTA. Anything else that may write it (an operation it is passed
        to, an alias, an escaped address) excludes it."""
        written, zero = self.written(), set()
        for local, loads in self.loaded.items():
            info = self.tensors.get(local, {})
            if local in self.exposed or info.get('kind') != 'local' or int(np.prod(info['shape'])) != 1:
                continue
            if any(backing in written or backing in self.contents for backing, _, _, _ in loads):
                continue
            stores = self.local_stores.get(local, [])
            if any(_cls(v) not in ('IntImm', 'FloatImm') or float(v.value) != 0 for _, _, _, v, _ in stores):
                continue
            writes = [(order, top and not predicated) for _, order, top, predicated in loads]
            writes += [(order, top) for order, top, _, _, _ in stores]
            first, unconditional = min(writes)
            read = self.local_loads.get(local)
            if unconditional and (read is None or first < read):
                zero.add(local)
        return zero

    def known_locals(self):
        """{local: site}: scalar locals that hold one element of a control input wherever they are read.

        The only write is one plain load of that element, at top level, before any read, into a local of the
        tensor's own type; no site writes the tensor."""
        known = {}
        for local, loads in self.loaded.items():
            info, sites = self.tensors.get(local, {}), self.load_sites.get(local, [])
            if (local in self.exposed or local in self.local_stores or len(loads) != 1 or len(sites) != 1
                    or info.get('kind') != 'local' or int(np.prod(info['shape'])) != 1):
                continue
            (backing, order, top, _), (site, count, first) = loads[0], sites[0]
            read, source = self.local_loads.get(local), site['info']
            if (backing in self.contents and top and first and count == 1 and site['indices'] is not None
                    and info['dtype'] == source['dtype'] == str(self.contents[backing].dtype)
                    and site['width'] == info['esize'] and source['offset'] == 0
                    and (read is None or order < read)):
                known[local] = site
        return known

    def known_value(self, e, ev):
        """The control input's element that a local of known_locals holds, at the points of ev."""
        if any(_cls(i) != 'IntImm' or int(i.value) != 0 for i in e.indices):
            raise CtaRefuse('address computed from another element of a local')
        site = self.known[_key(e.source)]
        flat = np.int64(0)
        if len(site['indices']) != len(site['info']['shape']):
            raise CtaRefuse('index rank mismatch')
        for index, extent in zip(site['indices'], site['info']['shape']):
            value = np.asarray(ev(index), dtype=np.int64)
            if value.size and (value.min() < 0 or value.max() >= extent):
                raise CtaRefuse('control input read outside its tensor')
            flat = flat * extent + value
        return self.contents[_key(site['info']['backing'])][flat].astype(np.int64)

    def control_columns(self):
        """For every site of a control input, a column that is equal in two CTAs only when they read the same
        bytes there, thread by thread and iteration by iteration.

        This replaces, for such a tensor, "every read returns zero": with these columns among the class terms,
        what a CTA loads from it is what its representative loads."""
        ids, columns = np.arange(self.ncta, dtype=np.int64), []
        for site in self.sites:
            backing = _key(site['info']['backing'])
            if backing not in self.contents:
                continue
            raw = np.frombuffer(self.contents[backing].tobytes(), dtype=np.uint8)
            if self.ncta * self.nthreads * site['width'] > CHUNK_POINTS * 16:
                raise CtaRefuse('too many reads of a control input to compare')
            places = [*(site['indices'] or []), *([] if site['offset'] is None else [site['offset']])]
            if not any('b' in self.deps(e) for e in places):
                # The same expressions of thread and iteration in every CTA. Two CTAs of a class agree on
                # every value and iteration before this read (the proof's induction), so they read the same
                # bytes, wherever these are.
                continue
            try:
                address, valid = _site_addresses(self, site, ids)
            except _TooLarge:
                raise CtaRefuse('too many reads of a control input to compare')
            if address is None:
                continue
            used = address[valid]
            if used.size and (used.min() < 0 or used.max() + site['width'] > len(raw)):
                raise CtaRefuse('control input read outside its tensor')
            if valid.size * site['width'] > CHUNK_POINTS * 64:
                raise CtaRefuse('too many reads of a control input to compare')
            rows = [np.where(valid, raw[np.where(valid, address, 0) + k], 0).astype(np.uint8)
                    for k in range(site['width'])]
            rows = np.concatenate([valid.astype(np.uint8), *rows], axis=1)
            seen = {}
            columns.append(np.array([seen.setdefault(row.tobytes(), len(seen)) for row in rows], dtype=np.int64))
        return columns

    def stmt(self, s):
        name = _cls(s)
        self.order += 1
        if name == 'SeqStmt':
            for x in s.seq:
                self.stmt(x)
        elif name == 'Bind':
            self.bind(s.var, s.value)
        elif name == 'Evaluate':
            self.expr(s.value)
        elif name == 'TensorStore':
            self.store(s)
        elif name == 'If':
            self.collect_key(s.condition)
            self.expr(s.condition)
            self.loops.append(('if', (s.condition, True), self.order))
            self.stmt(s.then_case)
            self.loops.pop()
            if s.else_case is not None:
                self.loops.append(('if', (s.condition, False), -self.order))
                self.stmt(s.else_case)
                self.loops.pop()
        elif name == 'For':
            if int(_int(s.step)) != 1:
                raise CtaRefuse('loop step other than 1')
            for e in (s.begin, s.end):
                self.collect_key(e)
                self.expr(e)
            self.bound_once(s.var)
            self.loop_of[_key(s.var)] = s
            self.loops.append(('for', s, self.order))
            self.stmt(s.body)
            self.loops.pop()
        else:
            raise CtaRefuse(f'statement {name}')

    def bound_once(self, var):
        """Refuse a variable bound at two places: its uses are resolved after the traversal, by variable."""
        if _key(var) in self.bound:
            raise CtaRefuse('variable bound more than once')
        self.bound.add(_key(var))

    def bind(self, var, value):
        self.bound_once(var)
        if _cls(value) == 'Call' and _op(value) in ('tirx.alloc_tensor', 'tirx.decl_tensor'):
            self.tensor_def(var, value)
            return
        if _cls(value) == 'Call' and _op(value) == 'tirx.cuda.block_idx':
            self.lets[_key(var)] = value
            return
        self.expr(value)
        self.lets[_key(var)] = value
        # Each use of a let outside a global address is collected there (through deps and resolve_keys,
        # which look through lets), and each global address is enumerated. Computing it, used or not,
        # matters in two ways: the memory it reads (expr above collects the indices, and
        # lazy_condition what decides whether they are read), and an operand value with no result (a
        # division by zero ends the checker), for which its operands are class terms.
        if not _defined(value, self._has_value):
            self.collect_key(value)

    def tensor_def(self, var, call):
        op = _op(call)
        ty = call.ty_args[0]
        shape = tuple(_int(x) for x in ty.shape)
        dtype = str(ty.dtype)
        scope = str(getattr(ty, 'scope', 'global') or 'global')
        info = {'shape': shape, 'dtype': dtype, 'esize': _dtype_bytes(dtype)}
        if op == 'tirx.alloc_tensor':
            if scope.startswith('global'):
                raise CtaRefuse('global allocation in the kernel')
            info['kind'] = 'local' if scope.startswith('local') else 'shared'
        else:
            ptr = call.args[0]
            offset = 0
            if _cls(ptr) == 'Call' and _op(ptr) == 'tirx.ptr_byte_offset':
                if 'b' in self.deps(ptr.args[1]) or 'x' in self.deps(ptr.args[1]):
                    # A view whose base moves with the CTA or a thread: not a fixed view.
                    if any(self._is_global_ptr(a) for a in ptr.args[:1]):
                        raise CtaRefuse('global view with a varying offset')
                    self.collect_key(ptr.args[1])
                    self.expr(ptr.args[1])
                offset = ptr.args[1]
                ptr = ptr.args[0]
            if (_cls(ptr) == 'Call' and _op(ptr) == 'tirx.reinterpret' and len(ptr.args) == 1
                    and self._is_global_ptr(ptr.args[0]) and isinstance(offset, int) and offset == 0):
                # A typed view of a global tensor's bytes (decl_tensor(reinterpret(X.data))): the
                # view's own shape and dtype give its addresses, X's allocation its bounds.
                ptr = ptr.args[0]
            if _cls(ptr) == 'Call' and _op(ptr) == 'tirx.tensor_data_ptr':
                base = ptr.args[0]
                if _key(base) not in self.tensors:
                    raise CtaRefuse('view of an unknown tensor')
                parent = self.tensors[_key(base)]
                info['kind'] = parent['kind']
                if parent['kind'] == 'local':
                    # A second name for a local: writes through either are invisible to the other.
                    self.touched.update((_key(base), _key(var)))
                    self.exposed.update((_key(base), _key(var)))
                if parent['kind'] == 'global':
                    if getattr(ty, 'layout', None) is not None:
                        raise CtaRefuse('global view with a layout')
                    info['backing'] = parent['backing']
                    info['offset'] = parent['offset'] + (_int(offset) if not isinstance(offset, int) else offset)
            else:
                raise CtaRefuse(f'tensor view of {ptr}')
        self.tensors[_key(var)] = info

    def _is_global_ptr(self, ptr):
        return (_cls(ptr) == 'Call' and _op(ptr) == 'tirx.tensor_data_ptr'
                and self.tensors.get(_key(ptr.args[0]), {}).get('kind') == 'global')

    def store(self, s):
        info = self.tensors.get(_key(s.dest))
        if info is None:
            raise CtaRefuse('store to an unknown tensor')
        self.expr(s.value)
        if info['kind'] == 'global':
            self.site(s.dest, list(s.indices), write=True, width=info['esize'] * _lanes(s.value))
        else:
            for i in s.indices:
                self.collect_key(i)
                self.expr(i)
            if info['kind'] == 'local':
                self.local_stores.setdefault(_key(s.dest), []).append(
                    (self.order, not self.loops, list(s.indices), s.value, self.scope()))
        # A plain local's uses are collected where they are, like a let's (bind).
        if _key(s.dest) not in self.plain or not _defined(s.value, self._has_value):
            self.collect_key(s.value)

    def expr(self, e):
        """Visit an expression in a non-address position (call operands handled per op)."""
        name = _cls(e)
        if name == 'Var':
            self.indexed.add(_key(e))  # a local named without an index is no plain one
        if name in ('IntImm', 'FloatImm', 'StringImm', 'Var'):
            return
        # A statement's expression is a graph: `m = Select(m < q, q, m)` repeated names m twice at each
        # step, so visiting every path takes time exponential in the steps. A second visit of a node in
        # the same statement, hence the same loops and branches, records nothing new.
        if self._visited[0] != self.order:
            self._visited = (self.order, set())
        if _key(e) in self._visited[1]:
            return
        self._visited[1].add(_key(e))
        if time.monotonic() > self.deadline:
            raise CtaRefuse('analysis over its time budget')
        if name == 'TensorLoad':
            info = self.tensors.get(_key(e.source))
            if info is None:
                raise CtaRefuse('load from an unknown tensor')
            if info['kind'] == 'global':
                self.site(e.source, list(e.indices), write=False, width=info['esize'])
                return
            if info['kind'] == 'local':
                self.read_local(e)
            for i in e.indices:
                self.collect_key(i)
                self.expr(i)
            return
        self.lazy_condition(e)
        if name == 'Call':
            self.call(e)
            return
        if name in ('Let',):
            raise CtaRefuse('let expression')
        for child in _children(e):
            self.expr(child)

    def lazy_condition(self, e):
        """The checker evaluates only the operand that the condition of a select (or the first operand
        of And and Or) picks. When an operand reads memory or can fail, the condition decides an
        effect whether or not the value is used, so it is a class term like a branch's."""
        name = _cls(e)
        if _partial(e):  # whether it fails is an effect too: its operands are class terms
            self.collect_key(e.a)
            self.collect_key(e.b)
            return
        if name == 'Select':
            condition, picked = e.condition, (e.true_value, e.false_value)
        elif name == 'Call' and _op(e) == 'prim.if_then_else':
            condition, picked = e.args[0], tuple(e.args)[1:]
        elif name in ('And', 'Or'):
            condition, picked = e.a, (e.b,)
        else:
            return
        if any(_reads_memory(p, self._reads) or not _defined(p, self._has_value) for p in picked):
            self.collect_key(condition)

    def call(self, e):
        op = _op(e)
        if not _allowed(op):
            raise CtaRefuse(f'operation {op}')
        if any(_cls(a) == 'StringImm' and '%' in str(a.value) for a in e.args):
            raise CtaRefuse(f'register name passed to {op}')
        if op == 'tirx.ptx.fence_proxy' and not _cta_fence(e):
            raise CtaRefuse('proxy fence beyond the shared memory of the CTA')
        if op == 'tirx.ptx.bar_sync_count':
            self.barrier_counts.append(e.args[1])  # settled by whole_cta_barriers, once every store is known
        if op in _LOADS_STORES and any(_cls(a) == 'StringImm' and str(a.value) in _ORDERED for a in e.args):
            raise CtaRefuse(f'ordered access {op}')
        if op == 'tirx.cuda.block_idx':
            return
        if op in ('tirx.address_of', 'tirx.tensor_data_ptr', 'tirx.ptr_byte_offset'):
            if self._global_address(e) is not None:
                raise CtaRefuse(f'global address used as a value: {op}')
            self._shared_address(e)
            return
        if op == _PREFETCH and self._global_address(e.args[0]) is None:
            raise CtaRefuse('prefetch from an address that is not in a global tensor')
        if op.startswith('tirx.ptx.') and any(self._global_address(a) is not None for a in e.args):
            self.memory_op(e)
            return
        for a in e.args:
            self._refuse_global_operand(op, a)
            self._mark_operand(op, a)
            # A pure value function has no effect of its own: whatever uses its result collects it.
            if op not in _PURE:
                self.collect_key(a)
            self.expr(a)

    def _refuse_global_operand(self, op, a):
        """An element of a global tensor as an instruction's own operand: it may be the destination,
        which writes global memory without an address operand."""
        if (op not in _PURE and _cls(a) == 'TensorLoad'
                and self.tensors.get(_key(a.source), {}).get('kind') == 'global'):
            raise CtaRefuse(f'global element as an operand of {op}')

    def _local_target(self, a):
        """The key of the local tensor an operand names (an element or the Var), else None."""
        target = a.source if _cls(a) == 'TensorLoad' else a if _cls(a) == 'Var' else None
        if target is not None and self.tensors.get(_key(target), {}).get('kind') == 'local':
            return _key(target)
        return None

    def _mark_operand(self, op, a, expose=True):
        """A local element passed to an operation that is not a pure value function may be written."""
        if op in _PURE or _cls(a) not in ('TensorLoad', 'Var'):
            return
        target = a.source if _cls(a) == 'TensorLoad' else a
        info = self.tensors.get(_key(target))
        if info is not None and info['kind'] == 'local':
            self.touched.add(_key(target))
            if expose:
                self.exposed.add(_key(target))

    # ---- addresses ----------------------------------------------------------------------------
    def _global_address(self, a):
        """(tensor var, indices or None, byte offset expr or None) when a is a global address."""
        if _cls(a) == 'Call' and _op(a) == 'tirx.cuda.cvta_generic_to_shared':
            return None
        if _cls(a) == 'Call' and _op(a) == 'tirx.address_of':
            load = a.args[0]
            if _cls(load) == 'TensorLoad' and self.tensors.get(_key(load.source), {}).get('kind') == 'global':
                return load.source, list(load.indices), None
            return None
        if _cls(a) == 'Call' and _op(a) == 'tirx.ptr_byte_offset':
            if self._is_global_ptr(a.args[0]):
                return a.args[0].args[0], None, a.args[1]
            return None
        if self._is_global_ptr(a):
            return a.args[0], None, None
        return None

    def _shared_address(self, e):
        """Non-global address operands: their indices are ordinary (keyed) expressions."""
        for a in e.args:
            target = a.source if _cls(a) == 'TensorLoad' else a if _cls(a) == 'Var' else None
            if target is not None and self.tensors.get(_key(target), {}).get('kind') == 'local':
                self.touched.add(_key(target))  # an address of a local escapes
                self.exposed.add(_key(target))
            if _cls(a) == 'TensorLoad':
                info = self.tensors.get(_key(a.source))
                if info is None:
                    raise CtaRefuse('address of an unknown tensor')
                for i in a.indices:
                    self.collect_key(i)
                    self.expr(i)
            else:
                self.collect_key(a)
                self.expr(a)

    def memory_op(self, e):
        op = _op(e)
        args = list(e.args)
        strings = [str(a.value) for a in args if _cls(a) == 'StringImm']
        addr_positions = [i for i, a in enumerate(args) if self._global_address(a) is not None]
        short = op.split('.', 2)[-1]
        if op == _PREFETCH:
            if addr_positions != [0]:
                raise CtaRefuse(f'copy shape {op}')
            width = _int(args[1])
            if width <= 0:
                raise CtaRefuse('prefetch of no bytes')
            plan = {0: False}
        elif short.startswith('cp') and 'async' not in short and 'async' not in strings and 'cp_async' not in short:
            raise CtaRefuse(f'copy {op}')
        elif short.startswith('cp'):
            if addr_positions != [1] or not ('global' in strings or 'cp_async' in short):
                raise CtaRefuse(f'copy shape {op}')
            # An ignored source counts as read, whatever its predicate says: that can only refuse more.
            width = _int(args[2])
            plan = {1: False}
        elif short in ('ld', 'ld_vec', 'ldg') or short.startswith('ld_'):
            if len(addr_positions) != 1:
                raise CtaRefuse(f'load shape {op}')
            width = self._ld_st_width(args, strings, regs=addr_positions[0])
            plan = {addr_positions[0]: False}
        elif short in ('st', 'st_vec') or short.startswith('st_'):
            if addr_positions != [0]:
                raise CtaRefuse(f'store shape {op}')
            regs = sum(1 for a in args[1:] if _cls(a) != 'StringImm')
            width = self._ld_st_width(args, strings, regs=regs)
            plan = {0: True}
        else:
            raise CtaRefuse(f'global operand of {op}')
        load = not short.startswith('cp') and not plan[addr_positions[0]]
        # Operands by role: a load's destinations are the local registers before its address;
        # anything else that is not a string (a predicate, a preserve flag, a source register) is
        # read. A load with any such operand may not write its destinations (pred=p skips it), so
        # they are exposed and never proven zero.
        address = addr_positions[0]
        dest_positions = {i for i, a in enumerate(args)
                          if load and i < address and self._local_target(a) is not None}
        predicated = any(i not in plan and i not in dest_positions and _cls(a) != 'StringImm'
                         for i, a in enumerate(args))
        for i, a in enumerate(args):
            if i in plan:
                tensor, indices, offset = self._global_address(a)
                self.site(tensor, indices, write=plan[i], width=width, offset=offset)
                backing = _key(self.tensors[_key(tensor)]['backing'])
            elif _cls(a) == 'StringImm':
                continue
            elif i in dest_positions:
                self._refuse_global_operand(op, a)
                # A load's destination is written, not read: only its element index is evaluated.
                self._mark_operand(op, a, expose=predicated)
                for index in (a.indices if _cls(a) == 'TensorLoad' else []):
                    self.collect_key(index)
                    self.expr(index)
            else:
                self._refuse_global_operand(op, a)
                self._mark_operand(op, a)
                self.collect_key(a)
                self.expr(a)
        for i in sorted(dest_positions):
            target = self._local_target(args[i])
            if predicated:
                self.exposed.add(target)
            else:
                # The destination of an unconditional global load: its value is the loaded one.
                self.loaded.setdefault(target, []).append((backing, self.order, not self.loops, False))
                first = _cls(args[i]) == 'Var' or all(
                    _cls(k) == 'IntImm' and int(k.value) == 0 for k in args[i].indices)
                self.load_sites.setdefault(target, []).append((self.sites[-1], len(dest_positions), first))

    def _ld_st_width(self, args, strings, regs):
        vec = 1
        size = None
        for s in strings:
            if s in ('v2', 'v4', 'v8'):
                vec = int(s[1])
            elif s and s[0] in 'bfusb' and s[-1].isdigit():
                digits = ''.join(ch for ch in s if ch.isdigit())
                if digits in _TYPE_BYTES:
                    size = _TYPE_BYTES[digits]
        if size is None:
            raise CtaRefuse(f'unknown access type {strings}')
        return max(vec * size, regs * size)

    def site(self, tensor, indices, *, write, width, offset=None):
        info = self.tensors[_key(tensor)]
        loops = [s for k, s, _ in self.loops if k == 'for']
        guards = [g for k, g, _ in self.loops if k == 'if']
        for i in (indices or []):
            self.expr_address(i)
        if offset is not None:
            self.expr_address(offset)
        self.sites.append({'tensor': tensor, 'indices': indices, 'offset': offset, 'write': write,
                           'width': int(width), 'loops': loops, 'guards': guards, 'info': info})

    def expr_address(self, e):
        """Inside a global address: only check the operations; the CTA index is allowed here."""
        name = _cls(e)
        self.lazy_condition(e)
        if name == 'Var':
            self.indexed.add(_key(e))
        if name == 'Call':
            if not _allowed(_op(e)):
                raise CtaRefuse(f'operation {_op(e)}')
            if _op(e) in ('tirx.address_of', 'tirx.tensor_data_ptr'):
                raise CtaRefuse('address inside an address')
        if name == 'TensorLoad':
            info = self.tensors.get(_key(e.source))
            if info is None or info['kind'] != 'local':
                raise CtaRefuse('address computed from memory')
            self.read_local(e)
        for child in _children(e):
            self.expr_address(child)


def _cta_fence(call):
    """Whether a proxy fence is fence.proxy.async.shared::cta. It orders the accesses of the warp that
    issues it to its own CTA's shared memory, which no other CTA reaches. The forms for global or
    cluster memory order accesses that others may see."""
    from tirx_harness.numsim.transpiler.ptx_dialect import decode_ptx_call
    modifiers = decode_ptx_call(call).modifiers
    return (modifiers.get('proxykind'), modifiers.get('space')) == ('async', 'shared::cta')


def _vars(expr):
    found = []

    def walk(e):
        if _cls(e) == 'Var':
            found.append(_key(e))
        elif _cls(e) == 'TensorLoad':
            found.append(_key(e.source))
        for child in _children(e):
            walk(child)
    walk(expr)
    return found


_COMPARISONS = ('EQ', 'NE', 'LT', 'LE', 'GT', 'GE')


def _is_int(expr):
    return _INT.fullmatch(str(getattr(expr, 'ty', None))) is not None


def _binary_interval(expr, interval):
    """The bounds (or None) of an integer operation, from its operands' bounds and before wrapping."""
    name = _cls(expr)
    if not (_is_int(expr) and _is_int(expr.a) and _is_int(expr.b)):
        return None
    a, b = interval(expr.a), interval(expr.b)
    if a is None or b is None:
        return None
    if name in ('Add', 'Sub', 'Mul', 'Min', 'Max'):
        f = {'Add': lambda x, y: x + y, 'Sub': lambda x, y: x - y, 'Mul': lambda x, y: x * y,
             'Min': min, 'Max': max}[name]
        corners = [f(x, y) for x in a for y in b]
        return min(corners), max(corners)
    if b[0] != b[1]:
        return None
    by = b[0]
    if name in ('LShift', 'RShift'):
        width = _INT.fullmatch(_dtype(expr.a))
        if width is None or not 0 <= by < int(width[2]):
            return None
        return (a[0] << by, a[1] << by) if name == 'LShift' else (a[0] >> by, a[1] >> by)
    if name in ('FloorDiv', 'Div', 'FloorMod', 'Mod'):
        if by <= 0 or (name in ('Div', 'Mod') and a[0] < 0):
            return None
        if name in ('FloorDiv', 'Div'):
            return a[0] // by, a[1] // by
        return (a[0] % by, a[1] % by) if a[0] // by == a[1] // by else (0, by - 1)
    if name == 'BitwiseAnd' and by >= 0:
        return 0, by if a[0] < 0 else min(by, a[1])
    return None


def _in_type(lo, hi, dtype):
    if dtype == 'bool':
        return 0 <= lo and hi <= 1
    match = _INT.fullmatch(dtype)
    if match is None:
        return False
    bits = int(match[2])
    low, high = (0, 2 ** bits - 1) if match[1] else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
    # Within int64 with room to spare too: columns and enumerated addresses are int64.
    return max(low, -2 ** 62) <= lo and hi <= min(high, 2 ** 62)


def _reads_memory(expr, known):
    """Whether computing the expression loads an element. A let it names was computed at its binding.
    `known` remembers the answer per node: a shared operand is one node under many."""
    k = _key(expr)
    if k not in known:
        known[k] = _cls(expr) == 'TensorLoad' or any(_reads_memory(child, known) for child in _children(expr))
    return known[k]


def _partial(expr):
    """An integer division or modulo by anything but a positive constant: no result for a zero divisor."""
    return _cls(expr) in ('Div', 'Mod', 'FloorDiv', 'FloorMod') and not (
        _cls(expr.b) == 'IntImm' and int(expr.b.value) > 0)


def _defined(value, known):
    """Whether every operand value gives this let's value a result: no integer division or modulo by
    anything but a positive constant, and no operation outside the pure value functions. `known` as
    in _reads_memory."""
    k = _key(value)
    if k not in known:
        name = _cls(value)
        known[k] = not (
            _partial(value) or name == 'Call' and _op(value) not in _PURE and _op(value) not in _THREAD_CALLS
            and _op(value) != 'tirx.cuda.block_idx'
        ) and all(_defined(child, known) for child in _children(value))
    return known[k]


def _lanes(value):
    try:
        return int(getattr(value.ty, 'lanes', 1) or 1)
    except Exception:
        return 1


_BIN = ('Add', 'Sub', 'Mul', 'Div', 'Mod', 'FloorDiv', 'FloorMod', 'Min', 'Max', 'EQ', 'NE', 'LT', 'LE', 'GT', 'GE',
        'And', 'Or', 'BitwiseAnd', 'BitwiseOr', 'BitwiseXor', 'LShift', 'RShift')


def _children(e):
    name = _cls(e)
    if name in _BIN:
        return [e.a, e.b]
    if name in ('Not', 'BitwiseNot'):
        return [e.a]
    if name == 'Cast':
        return [e.value]
    if name == 'Select':
        return [e.condition, e.true_value, e.false_value]
    if name == 'Call':
        return list(e.args)
    if name == 'TensorLoad':
        return list(e.indices)
    if name in ('IntImm', 'FloatImm', 'StringImm', 'Var'):
        return []
    raise CtaRefuse(f'expression {name}')


# ---- numeric evaluation -----------------------------------------------------------------------
_INT = re.compile(r'(u?)int(8|16|32|64)')


def _fit(value, dtype):
    """value, when every element lies in dtype's range; refuses otherwise. Evaluation is exact
    (int64), so a value outside its type's range is one the kernel would wrap or truncate."""
    dtype = str(dtype)
    if dtype == 'bool':
        return np.asarray(value) != 0  # a cast to bool is a test against zero
    match = _INT.fullmatch(dtype)
    if match is None:
        raise CtaRefuse(f'non-integer value of type {dtype} in an address or condition')
    bits = int(match[2])
    lo, hi = (0, 2 ** bits - 1) if match[1] else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
    # An integer-typed value is an integer even when it came from a comparison: numpy bool arrays
    # add and invert logically (True + True is True, ~True is False), the kernel does not.
    array = np.asarray(value).astype(np.int64)
    if array.size and (array.min() < lo or array.max() > hi):
        raise CtaRefuse(f'{dtype} value outside its range in an address or condition')
    return array


def _exact(r):
    """Refuse int64 results near the edge of int64, where numpy itself would have wrapped."""
    array = np.asarray(r)
    if array.dtype.kind in 'iu' and array.size and (array.min() < -2 ** 62 or array.max() > 2 ** 62):
        raise CtaRefuse('value too large to evaluate exactly')
    return r


def _dtype(e):
    ty = getattr(e, 'ty', None)
    if ty is None:
        raise CtaRefuse(f'untyped {_cls(e)}')
    return str(ty)


_ARITHMETIC = ('Add', 'Sub', 'Mul', 'Div', 'Mod', 'FloorDiv', 'FloorMod', 'LShift', 'RShift')


class _Eval:
    """Evaluate integer index expressions over arrays of CTA, thread and loop values, exactly: every
    intermediate value is checked against its own type's range (_fit), so no wrap is ever modeled."""

    def __init__(self, analysis, env):
        self.a = analysis
        self.env = env  # 'bx','by','bz','tid' and loop Vars -> int64 arrays (broadcastable)

    def __call__(self, e):
        name = _cls(e)
        if name == 'IntImm':
            value = int(e.value)
            if not -2 ** 62 <= value <= 2 ** 62:
                raise CtaRefuse('constant too large to evaluate exactly')
            return _fit(np.int64(value), _dtype(e))
        if name == 'Var':
            k = _key(e)
            if k in self.env:
                return _fit(self.env[k], _dtype(e))
            if k in self.a.lets:
                value = _fit(self(self.a.lets[k]), _dtype(e))
                self.env[k] = value
                return value
            raise CtaRefuse(f'unbound {e.name}')
        if name == 'Call':
            op = _op(e)
            if op == 'tirx.cuda.block_idx':
                return self.env['b' + str(e.args[0].value)]
            if op in _THREAD_CALLS:
                if op == 'tirx.cuda.thread_idx' and str(e.args[0].value) != 'x':
                    raise CtaRefuse('thread_idx of a second dimension')
                tid = self.env['tid']
                return {'tid': tid, 'warp': tid // 32, 'lane': tid % 32}[_THREAD_CALLS[op]]
            if op == 'prim.if_then_else':
                c, t, f = (self(x) for x in e.args)
                return _fit(np.where(c, t, f), _dtype(e))
            raise CtaRefuse(f'cannot evaluate {op}')
        if name == 'Cast':
            return _fit(self(e.value), _dtype(e))
        if name == 'Select':
            return _fit(np.where(self(e.condition), self(e.true_value), self(e.false_value)), _dtype(e))
        if name == 'TensorLoad':
            return _fit(self.local_value(e), _dtype(e))
        if name in _BIN:
            x, y = self(e.a), self(e.b)
            try:
                r = self._binary(name, x, y, e)
            except (TypeError, ValueError, OverflowError) as error:
                raise CtaRefuse(f'cannot evaluate {name}: {error}')
            return r
        if name == 'Not':
            return np.logical_not(self(e.a))
        if name == 'BitwiseNot':
            return _fit(~np.asarray(self(e.a)), _dtype(e))
        raise CtaRefuse(f'cannot evaluate {name}')

    def _binary(self, name, x, y, e):
        if name in _ARITHMETIC and 'bool' in (_dtype(e.a), _dtype(e.b)):
            raise CtaRefuse(f'{name} of a bool')
        if name == 'Add': r = x + y
        elif name == 'Sub': r = x - y
        elif name == 'Mul': r = x * y
        elif name in ('FloorDiv', 'Div', 'FloorMod', 'Mod'):
            if np.any(np.asarray(y) == 0):
                raise CtaRefuse('division by zero')
            q = np.floor_divide(x, y)
            if name in ('Div', 'Mod'):
                # Truncating division: round the floor quotient toward zero.
                q = q + ((np.mod(x, y) != 0) & ((np.asarray(x) < 0) != (np.asarray(y) < 0)))
            r = {'FloorDiv': q, 'Div': q, 'FloorMod': x - y * q, 'Mod': x - y * q}[name]
        elif name == 'Min': r = np.minimum(x, y)
        elif name == 'Max': r = np.maximum(x, y)
        elif name == 'EQ': r = x == y
        elif name == 'NE': r = x != y
        elif name == 'LT': r = x < y
        elif name == 'LE': r = x <= y
        elif name == 'GT': r = x > y
        elif name == 'GE': r = x >= y
        elif name == 'And': r = np.logical_and(x, y)
        elif name == 'Or': r = np.logical_or(x, y)
        elif name == 'BitwiseAnd': r = np.bitwise_and(x, y)
        elif name == 'BitwiseOr': r = np.bitwise_or(x, y)
        elif name == 'BitwiseXor': r = np.bitwise_xor(x, y)
        elif name in ('LShift', 'RShift'):
            # The checker shifts modulo the operand's width (Rust wrapping_shl/shr): only amounts
            # inside the width mean the same thing here.
            width = _INT.fullmatch(_dtype(e.a))
            if width is None or np.any(np.asarray(y) < 0) or np.any(np.asarray(y) >= int(width[2])):
                raise CtaRefuse('shift amount outside the operand width')
            r = np.left_shift(x, y) if name == 'LShift' else np.right_shift(x, y)
        return _fit(_exact(r), _dtype(e))

    def local_value(self, e):
        if self.a.is_zero(e):
            return np.int64(0)
        if _key(e.source) in self.a.known:
            return self.a.known_value(e, self)
        return self(self.a.assigned_once(e))


# ---- the proof ----------------------------------------------------------------------------------
def _cta_arrays(grid, ids):
    ids = np.asarray(ids, dtype=np.int64)
    return ids % grid[0], (ids // grid[0]) % grid[1], ids // (grid[0] * grid[1])


def _key_values(analysis):
    """(CTA ids, the distinct columns of the class terms and of resolve_keys's sums)."""
    ids = np.arange(analysis.ncta, dtype=np.int64)
    bx, by, bz = _cta_arrays(analysis.grid, ids)
    columns = {}
    for _, term in sorted(analysis.key_terms.items(), key=lambda item: item[0]):
        ev = _Eval(analysis, {'bx': bx, 'by': by, 'bz': bz})
        value = np.broadcast_to(np.asarray(ev(term)), ids.shape)
        value = value.astype(np.float64) if value.dtype.kind == 'f' else value.astype(np.int64)
        columns.setdefault((value.dtype.kind, value.tobytes()), value)
    for _, terms in sorted(analysis.derived.items(), key=lambda item: item[0]):
        value = analysis.total(terms)
        columns.setdefault((value.dtype.kind, value.tobytes()), value)
    for value in analysis.control_columns():
        columns.setdefault((value.dtype.kind, value.tobytes()), value)
    return ids, list(columns.values())


def _site_points(analysis, site, ids, unknown=False):
    """(evaluator, valid bool [n_cta, n_points]) of one site over the given CTAs: every thread and every
    iteration of its enclosing loops, narrowed by the guards that evaluate exactly; (None, None) when
    no loop of it runs. With `unknown`, a loop whose bounds do not evaluate is taken to run, and its
    variable stays unbound: whatever is computed from it does not evaluate either."""
    bx, by, bz = _cta_arrays(analysis.grid, ids)
    shape = (len(ids), 1)
    env = {'bx': bx.reshape(shape), 'by': by.reshape(shape), 'bz': bz.reshape(shape)}
    tid = np.arange(analysis.nthreads, dtype=np.int64)
    points = tid[None, :] + np.zeros(shape, dtype=np.int64)
    valid = np.ones(points.shape, dtype=bool)
    env['tid'] = points
    for loop in site['loops']:
        ev = _Eval(analysis, dict(env))
        try:
            begin = np.broadcast_to(np.asarray(ev(loop.begin), dtype=np.int64), points.shape)
            end = np.broadcast_to(np.asarray(ev(loop.end), dtype=np.int64), points.shape)
        except CtaRefuse:
            if unknown:
                continue
            raise
        extent = np.where(valid, end - begin, 0)
        top = int(extent.max(initial=0))
        if top <= 0:
            return None, None
        if points.size * top > CHUNK_POINTS * 4:
            raise _TooLarge()
        it = np.arange(top, dtype=np.int64)
        valid = (valid[:, :, None] & (it[None, None, :] < extent[:, :, None])).reshape(len(ids), -1)
        for k in list(env):
            if k in ('bx', 'by', 'bz'):
                continue
            env[k] = np.repeat(np.broadcast_to(env[k], points.shape), top, axis=1)
        env[_key(loop.var)] = (begin[:, :, None] + it[None, None, :]).reshape(len(ids), -1)
        points = env['tid']
    ev = _Eval(analysis, env)
    # A guard narrows the points to those that execute when it can be evaluated exactly; one that
    # cannot (it reads memory, say) is left out, which only keeps extra points.
    for condition, taken in site['guards']:
        try:
            value = np.broadcast_to(np.asarray(ev(condition), dtype=bool), valid.shape)
        except CtaRefuse:
            continue
        valid = valid & (value if taken else ~value)
    return ev, valid


def _site_indices(analysis, site, ev, valid):
    """The site's index arrays over its points, each checked to lie in its dimension at every valid one."""
    shape_ = site['info']['shape']
    if len(site['indices']) != len(shape_):
        raise CtaRefuse('index rank mismatch')
    out = []
    for i, extent in zip(site['indices'], shape_):
        index = np.asarray(ev(i), dtype=np.int64)
        used = np.broadcast_to(index, valid.shape)[valid]
        if used.size and (used.min() < 0 or used.max() >= extent):
            raise CtaRefuse(f'index of {site["tensor"].name} in [{used.min()}, {used.max()}] outside [0, {extent})')
        out.append(index)
    return out


def _site_addresses(analysis, site, ids):
    """(addresses int64 [n_cta, n_points], valid bool [n_cta, n_points]) of one site (_site_points)."""
    ev, valid = _site_points(analysis, site, ids)
    if ev is None:
        return None, None
    info = site['info']
    if site['indices'] is not None:
        flat = np.int64(0)
        for index, extent in zip(_site_indices(analysis, site, ev, valid), info['shape']):
            flat = flat * extent + index
        address = info['offset'] + flat * info['esize']
    else:
        address = info.get('offset', 0) + (np.asarray(ev(site['offset']), dtype=np.int64)
                                           if site['offset'] is not None else 0)
    address = np.broadcast_to(np.asarray(address, dtype=np.int64), valid.shape)
    return address, valid


class _TooLarge(Exception):
    pass


def _site_chunks(analysis, site, ids, rep_of):
    """Yield (CTA ids, addresses, valid, representative addresses) of one site over every CTA,
    in chunks small enough to enumerate."""
    step = max(1, CHUNK_POINTS // max(1, analysis.nthreads))
    start = 0
    while start < len(ids):
        if time.monotonic() > analysis.deadline:
            raise CtaRefuse('analysis over its time budget')
        chunk = ids[start:start + step]
        try:
            address, valid = _site_addresses(analysis, site, chunk)
            if address is None:
                start += len(chunk)
                continue
            rep_address, rep_valid = _site_addresses(analysis, site, rep_of[chunk])
        except _TooLarge:
            if step == 1:
                raise CtaRefuse('iteration space too large to enumerate')
            step = max(1, step // 4)
            continue
        if not np.array_equal(valid, rep_valid):
            raise CtaRefuse('a CTA and its representative iterate differently')
        yield chunk, address, valid, rep_address
        start += len(chunk)


class _Shift:
    """One site whose address in every CTA is its representative's plus a constant, by its affine form.

    Every index (or the byte offset) of the site is a sum B + X (_Analysis.affine): B of CTA-index
    terms, X equal in a CTA and its representative at the same thread and iteration. The loops and
    branches around the site are class terms, so both also execute the same points. The site's index k
    in CTA c is then its representative's plus B_k(c) - B_k(r), and only the representatives' points
    need to be enumerated, or none when the bounds of the indices over the launch settle it."""

    def __init__(self, analysis, site, rep_of):
        self.analysis, self.site = analysis, site
        info = site['info']
        if site['indices'] is not None:
            if len(site['indices']) != len(info['shape']):
                raise CtaRefuse('index rank mismatch')
            strides, stride = [], info['esize']
            for extent in reversed(info['shape']):
                strides.append(stride)
                stride *= extent
            self.parts = list(zip(site['indices'], strides[::-1], info['shape']))
        else:
            self.parts = [(site['offset'], 1, None)] if site['offset'] is not None else []
        self.moves, self.shift = [], np.zeros(analysis.ncta, dtype=np.int64)
        for expr, stride, _ in self.parts:
            terms = analysis.affine(expr) if 'b' in analysis.deps(expr) else []
            if terms is None:
                raise _NotAffine()
            base = analysis.total(terms)
            self.moves.append(base - base[rep_of])
            self.shift = _exact(self.shift + self.moves[-1] * stride)

    def in_bounds(self, size):
        """Whether the indices' bounds over the whole launch already keep every access inside."""
        lo = hi = self.site['info']['offset']
        for expr, stride, extent in self.parts:
            bounds = self.analysis.interval(expr)
            if bounds is None or extent is not None and not (0 <= bounds[0] and bounds[1] < extent):
                return False
            lo, hi = lo + bounds[0] * stride, hi + bounds[1] * stride
        return 0 <= lo and hi + self.site['width'] <= size

    def points(self, reps):
        """Yield (representatives, addresses, valid) over their points, in chunks, and check that every
        CTA's indices stay inside through the representatives' extremes (self.active is filled)."""
        analysis, site = self.analysis, self.site
        self.active = np.zeros(analysis.ncta, dtype=bool)  # per representative id
        self.extremes = [(np.zeros(analysis.ncta, dtype=np.int64), np.zeros(analysis.ncta, dtype=np.int64))
                         for _ in range(len(self.parts) + 1)]
        step, start = max(1, CHUNK_POINTS // max(1, analysis.nthreads)), 0
        while start < len(reps):
            if time.monotonic() > analysis.deadline:
                raise CtaRefuse('analysis over its time budget')
            chunk = reps[start:start + step]
            try:
                ev, valid = _site_points(analysis, site, chunk)
            except _TooLarge:
                if step == 1:
                    raise CtaRefuse('iteration space too large to enumerate')
                step = max(1, step // 4)
                continue
            start += len(chunk)
            if ev is None:
                continue
            if site['indices'] is not None:
                values = _site_indices(analysis, site, ev, valid)
            else:
                values = [np.asarray(ev(expr), dtype=np.int64) for expr, _, _ in self.parts]
            address = np.int64(site['info']['offset'])
            for value, (_, stride, _) in zip(values, self.parts):
                address = address + value * stride
            address = np.broadcast_to(np.asarray(address, dtype=np.int64), valid.shape)
            active = valid.any(axis=1)
            self.active[chunk] = active
            for (low, high), value in zip(self.extremes, [*values, address]):
                value = np.broadcast_to(value, valid.shape)
                low[chunk] = np.where(active, np.where(valid, value, np.iinfo(np.int64).max).min(axis=1), 0)
                high[chunk] = np.where(active, np.where(valid, value, np.iinfo(np.int64).min).max(axis=1), 0)
            yield chunk, address, valid

    def check_bounds(self, rep_of, size, name):
        """After points(): every active CTA's indices and bytes are inside the tensor."""
        active = self.active[rep_of]
        limits = [*(extent for _, _, extent in self.parts), None]
        for (low, high), move, extent in zip(self.extremes, [*self.moves, self.shift], limits):
            low, high = low[rep_of] + move, high[rep_of] + move
            if extent is not None and np.any(active & ((low < 0) | (high >= extent))):
                raise CtaRefuse(f'index of {name} outside [0, {extent})')
        if np.any(active & ((low < 0) | (high + self.site['width'] > size))):
            raise CtaRefuse(f'access outside {name}')
        return active


def _split_classes(first, inverse):
    """(first CTA per class, class per CTA) with large classes cut into pieces, each with its own
    representative, which is as sound as one: a piece's CTAs are equivalent too.

    _within_limits bounds the full launch's search by the representatives' usage times the largest
    class. With 16 classes of 2 CTAs and one of 992 that is about 16 times the launch, and synccheck
    then falls back to simulating every CTA. Pieces of at most launch / (4 x classes) keep the bound
    near the launch for at most 5 times the representatives. Launches past SPLIT_CTAS exceed the
    search time estimate whatever the classes, and those within it need no pieces."""
    ncta, classes = len(inverse), len(first)
    sizes = np.bincount(inverse, minlength=classes)
    if ncta > SPLIT_CTAS or classes * int(sizes.max()) <= SPLIT_CTAS:
        return first, inverse
    order = np.argsort(inverse, kind='stable')
    rank = np.empty(ncta, dtype=np.int64)  # position of a CTA within its class
    rank[order] = np.arange(ncta) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    for pieces in (4, 2, 1):
        size = max(1, -(-ncta // (pieces * classes)))
        if int((-(-sizes // size)).sum()) <= ncta // 2:
            _, first, inverse = np.unique(inverse * ncta + rank // size, return_index=True, return_inverse=True)
            return first, inverse.reshape(-1)
    return first, inverse


class _NotAffine(Exception):
    pass


def _merged(starts, owners, width):
    """(start, end, owner) of each owner's accesses of `width` bytes, its touching ones joined."""
    o = np.lexsort((starts, owners))
    starts, owners = starts[o], owners[o]
    ends = starts + width
    new = np.ones(len(starts), dtype=bool)
    new[1:] = (owners[1:] != owners[:-1]) | (starts[1:] > ends[:-1])
    heads = np.nonzero(new)[0]
    return starts[heads], np.maximum.reduceat(ends, heads), owners[heads]


def analyze_ctas(func, control=None):
    """{'grid', 'reps' (CTA ids), 'class_of' (rep id per CTA), 'classes', 'max_class', 'key_terms'}
    when checking one CTA per class has the full launch's verdict; raises CtaRefuse otherwise."""
    analysis = _Analysis(func, control=control)  # its deadline starts here
    analysis.run()
    try:
        return _representatives(analysis)
    except CtaRefuse:
        plain = analysis.plain_locals()
        if not any('b' in analysis.deps(value) for value in plain.values()):
            raise
        # Again with these locals read as lets, on what is left of the time.
        return _representatives(_Analysis(func, plain, analysis.deadline, control).run())


def _representatives(analysis):
    """analyze_ctas, from the traversed kernel."""
    if analysis.ncta < MIN_REDUCTION:
        raise CtaRefuse('single CTA')
    ids, columns = _key_values(analysis)
    if columns:
        keys = np.stack(columns, axis=1)
        _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
    else:
        first, inverse = np.array([0]), np.zeros(analysis.ncta, dtype=np.int64)
    first, inverse = _split_classes(first, inverse)
    reps = np.sort(first)
    rep_of = first[inverse]
    if analysis.ncta - len(reps) < MIN_REDUCTION:
        raise CtaRefuse('no CTA shares a class')
    # Whether a finding of a representative is one of the launch as it stands (carried_report): not where two
    # representatives may touch the same bytes.
    carries = True
    by_backing = {}
    for site in analysis.sites:
        by_backing.setdefault(_key(site['info']['backing']), []).append(site)
    written = analysis.written()
    for backing, sites in by_backing.items():
        try:
            _by_enumeration(analysis, ids, reps, rep_of, backing, sites, backing in written)
        except CtaRefuse as reason:
            try:
                _by_dimension(analysis, reps, rep_of, backing, sites, backing in written)
            except CtaRefuse as other:
                raise CtaRefuse(f'{reason}; {other}')
            carries = carries and backing not in written
    classes = np.bincount(np.searchsorted(reps, rep_of), minlength=len(reps))
    return {'grid': analysis.grid, 'reps': [int(r) for r in reps], 'rep_of': rep_of,
            'warps_per_cta': -(-analysis.nthreads // 32),
            'classes': len(reps), 'max_class': int(classes.max()), 'carries': carries,
            'key_terms': sorted({text for text, _ in analysis.key_terms}
                                | {' + '.join(f'{c}*({t})' for c, t, _ in terms) for terms in analysis.derived})}


def _by_enumeration(analysis, ids, reps, rep_of, backing, sites, written):
    """Obligations 3 to 5 for one global tensor, from the byte addresses of every access; CtaRefuse otherwise."""
    name = analysis.names[backing]
    size = analysis.backing_bytes[backing]
    align = 1
    while align < max(16, max(s['width'] for s in sites)):
        align *= 2
    translation = np.zeros(analysis.ncta, dtype=np.int64)  # shared by every site of this backing
    known = np.zeros(analysis.ncta, dtype=bool)
    width = max(s['width'] for s in sites)
    intervals, kept = [], 0
    for site in sites:
        try:
            shift = _Shift(analysis, site, rep_of)
        except _NotAffine:
            shift = None
        if shift is not None:
            aligned = not np.any(shift.shift % align)
            if not written:
                if aligned and shift.in_bounds(size):
                    continue
                for _ in shift.points(reps):
                    pass
                active = shift.check_bounds(rep_of, size, name)
                if np.any(active & (shift.shift % align != 0)):
                    raise CtaRefuse(f'{name}: read-only access moves off its alignment')
                continue
            pieces = [_merged(address[valid], np.broadcast_to(chunk[:, None], valid.shape)[valid], width)
                      for chunk, address, valid in shift.points(reps) if valid.any()]
            active = shift.check_bounds(rep_of, size, name)
            both = active & known
            if np.any(translation[both] != shift.shift[both]):
                raise CtaRefuse(f'{name}: sites move by different amounts')
            translation = np.where(active & ~known, shift.shift, translation)
            known |= active
            if pieces:
                # Each representative's joined intervals, moved to every CTA of its class.
                first_, last_, owner = (np.concatenate(p) for p in zip(*pieces))
                count = np.bincount(owner, minlength=analysis.ncta)
                begin = np.cumsum(count) - count
                order = np.argsort(owner, kind='stable')
                times = count[rep_of]
                kept += int(times.sum())
                if kept > MAX_WRITE_POINTS:
                    raise CtaRefuse(f'{name}: too many written addresses to compare')
                cta = np.repeat(ids, times)
                within = np.arange(len(cta)) - np.repeat(np.cumsum(times) - times, times)
                piece = order[begin[rep_of[cta]] + within]
                intervals.append((first_[piece] + shift.shift[cta], last_[piece] + shift.shift[cta], cta))
            continue
        for chunk, address, valid, rep_address in _site_chunks(analysis, site, ids, rep_of):
            active = valid.any(axis=1)
            lo = np.where(valid, address, np.iinfo(np.int64).max).min(axis=1)
            hi = np.where(valid, address, np.iinfo(np.int64).min).max(axis=1)
            if np.any(lo[active] < 0) or np.any(hi[active] + site['width'] > size):
                raise CtaRefuse(f'access outside {name}')
            delta = address - rep_address
            if not written:
                # No site writes this tensor: every read returns the gate's zero input, and no
                # access to it can race, so a CTA need not read the representative's bytes
                # moved by one amount. Its accesses must only be in bounds (above) and as
                # aligned as the representative's: each moves by a multiple of `align`.
                if np.any(valid & (delta % align != 0)):
                    raise CtaRefuse(f'{name}: read-only access moves off its alignment')
                continue
            d0 = delta[np.arange(len(chunk)), valid.argmax(axis=1)]
            if np.any(valid & (delta != d0[:, None])):
                raise CtaRefuse(f'{name}: address is not a translation of the representative')
            both = active & known[chunk]
            if np.any(translation[chunk][both] != d0[both]):
                raise CtaRefuse(f'{name}: sites move by different amounts')
            fresh = chunk[active & ~known[chunk]]
            translation[fresh] = d0[active & ~known[chunk]]
            known[fresh] = True
            if written:
                rows, cols = np.nonzero(valid)
                intervals.append(_merged(address[rows, cols], chunk[rows], width) if len(rows) else
                                 (np.zeros(0, dtype=np.int64),) * 3)
                kept += len(rows)
                if kept > MAX_WRITE_POINTS:
                    raise CtaRefuse(f'{name}: too many written addresses to compare')
    if np.any(translation[known] % align):
        raise CtaRefuse(f'{name}: translation breaks alignment')
    if written and intervals:
        _disjoint_across_ctas(*(np.concatenate(p) for p in zip(*intervals)), name)


def _by_dimension(analysis, reps, rep_of, backing, sites, written):
    """Obligations 3 to 5 for one global tensor when some index does not evaluate, such as the row a kernel
    finds from sequence lengths. One head per tile: the head picks its own index of Q, K, V and O.

    Such an index is free of the CTA index, so it is the same in a CTA and its representative at the same
    thread and iteration. Every access of CTA c is then its representative's moved by the known move of the
    other indices (_Shift). Indices speak for bytes only while every access counts them alike, so each one names the
    same shape and that shape covers exactly the tensor's bytes, which leaves one element size. Bounds: with every
    inner index inside its dimension, an address is then inside the tensor when the first index is, and that one is the
    representative's, which the checker watches.
    Contact, reads included, for every two CTAs of the launch:
    - their ranges in one dimension that is known at every access are apart: they share no byte; or
    - they move by the same amount and have different representatives: they meet exactly when their
      representatives do, and the reduced launch runs both, so racecheck reports it there.
    Any other two CTAs refuse."""
    name, shape = analysis.names[backing], sites[0]['info']['shape']
    align = 1
    while align < max(16, max(s['width'] for s in sites)):
        align *= 2
    move, found = None, []
    for site in sites:
        try:
            shift = _Shift(analysis, site, rep_of)
        except _NotAffine:
            raise CtaRefuse(f'{name}: an index mixes the CTA index with values of memory')
        move = shift.shift if move is None else move
        if np.any(shift.shift != move):
            raise CtaRefuse(f'{name}: sites move by different amounts')
        if np.any(move % align):
            raise CtaRefuse(f'{name}: translation breaks alignment')
        if not move.any() and not written:
            continue  # the representative's own bytes
        if (site['indices'] is None or site['info']['offset'] or site['info']['shape'] != shape or len(shape) < 2
                or math.prod(shape) * site['info']['esize'] != analysis.backing_bytes[backing]):
            raise CtaRefuse(f'{name}: views or byte offsets with an unknown index')
        ranges = _index_ranges(analysis, site, shift, reps, rep_of)
        if ranges[-1] is not None:  # an access of several elements covers the ones after its index
            ranges[-1] = (ranges[-1][0], ranges[-1][1] + -(-site['width'] // site['info']['esize']) - 1)
        for bounds, extent in zip(ranges[1:], shape[1:]):
            if bounds is None or np.any(bounds[0] < 0) or np.any(bounds[1] >= extent):
                raise CtaRefuse(f'{name}: an inner index is unknown or outside its dimension')
        # The first index is watched at the representative only, so it may not move; one that evaluates
        # is compared here for every CTA.
        if ranges[0] is None:
            if np.any(shift.moves[0]):
                raise CtaRefuse(f'{name}: an unknown first index moves')
        elif np.any(ranges[0][0] < 0) or np.any(ranges[0][1] >= shape[0]):
            raise CtaRefuse(f'{name}: an index outside its dimension')
        found.append(ranges)
    if not written:
        return
    for bounds in zip(*found):  # one dimension, at every access
        if any(b is None for b in bounds):
            continue
        low, high = np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)
        if _apart_or_together(low, high, move, rep_of):
            return
    raise CtaRefuse(f'{name}: two CTAs of one class may meet')


def _index_ranges(analysis, site, shift, reps, rep_of):
    """Per index of a site, (lowest, highest) value in every CTA, over at least the points it executes; None
    for an index that does not evaluate."""
    try:
        ev, valid = _site_points(analysis, site, reps, unknown=True)
    except _TooLarge:
        raise CtaRefuse('iteration space too large to enumerate')
    out, position = [], np.searchsorted(reps, rep_of)
    for index, moved in zip(site['indices'], shift.moves):
        if ev is None:  # its loops never run
            values = np.zeros((len(reps), 1), dtype=np.int64)
        else:
            try:
                values = np.broadcast_to(np.asarray(ev(index), dtype=np.int64), valid.shape)
            except CtaRefuse:
                out.append(None)
                continue
        out.append((values.min(axis=1)[position] + moved, values.max(axis=1)[position] + moved))
    return out


def _apart_or_together(low, high, move, rep_of):
    """Whether every two CTAs whose [low, high] overlap move by the same amount from different
    representatives. Overlapping ranges are joined, so a chain of them is one group."""
    order = np.argsort(low, kind='stable')
    reach = np.maximum.accumulate(high[order])
    group = np.r_[0, np.cumsum(low[order][1:] > reach[:-1])]
    first = np.nonzero(np.r_[True, group[1:] != group[:-1]])[0]
    if np.any(move[order] != move[order][first][group]):
        return False
    pairs = np.stack([group, rep_of[order]], axis=1)
    return len(np.unique(pairs, axis=0)) == len(pairs)


def _disjoint_across_ctas(starts, ends, owners, name):
    """CtaRefuse when two different CTAs touch a common byte of a written tensor. Every access was
    taken as the widest access on the tensor (_merged), which only adds bytes."""
    if not len(starts):
        return
    # Merge each CTA's own intervals (sorted by CTA, then start).
    o = np.lexsort((starts, owners))
    s2, e2, w2 = starts[o], ends[o], owners[o]
    # The furthest end so far within the CTA: ends of one CTA's intervals need not be sorted. Offsetting
    # each CTA by more than the address range keeps the running maximum inside it.
    span = int(e2.max()) - int(s2.min()) + 1
    rank = np.cumsum(np.r_[0, w2[1:] != w2[:-1]]).astype(np.int64)
    if (int(rank[-1]) + 1) * span > 2 ** 62:
        raise CtaRefuse(f'{name}: too many written addresses to compare')
    furthest = np.maximum.accumulate(e2 + rank * span) - rank * span
    new = np.ones(len(s2), dtype=bool)
    new[1:] = (w2[1:] != w2[:-1]) | (s2[1:] >= furthest[:-1])
    heads = np.nonzero(new)[0]
    g_start, g_end = s2[heads], np.maximum.reduceat(e2, heads)
    # A CTA's merged intervals are disjoint, so any overlap left in start order is between two CTAs.
    o = np.argsort(g_start, kind='stable')
    g_start, g_end = g_start[o], g_end[o]
    if len(g_start) > 1 and np.any(g_start[1:] < np.maximum.accumulate(g_end)[:-1]):
        raise CtaRefuse(f'{name}: CTAs share written bytes')


# ---- the reduced launch -------------------------------------------------------------------------
def reduced_function(func, grid, reps):
    """The kernel launched on len(reps) CTAs, CTA i running as original CTA reps[i]."""
    import tvm_tirx as tvm
    reps = [int(r) for r in reps]
    coords = {'x': [r % grid[0] for r in reps], 'y': [(r // grid[0]) % grid[1] for r in reps],
              'z': [r // (grid[0] * grid[1]) for r in reps]}
    new_index = {}

    def table(values, index, lo, hi):
        if hi - lo == 1:
            return tvm.tirx.const(values[lo], 'int32')
        if len(set(values[lo:hi])) == 1:
            return tvm.tirx.const(values[lo], 'int32')
        step = values[lo + 1] - values[lo]
        if all(b - a == step for a, b in zip(values[lo:hi], values[lo + 1:hi])):
            # Evenly spaced coordinates (every value between two block indices, so none overflows).
            return values[lo] + (index - lo) * step
        mid = (lo + hi) // 2
        return tvm.tirx.Select(index < mid, table(values, index, lo, mid), table(values, index, mid, hi))

    def rewrite(value, _constraints):
        if _cls(value) == 'Call' and _op(value) == 'tirx.cuda.block_idx':
            axis = str(value.args[0].value)
            if 'x' not in new_index:
                new_index['x'] = value if axis == 'x' else None
            index = new_index['x'] if new_index['x'] is not None else None
            if index is None:
                raise CtaRefuse('no block_idx("x") call to index the reduced launch')
            return table(coords[axis], index, 0, len(reps))
        if _cls(value) == 'RegionStmt' and _op(value) == 'tirx.device_entry':
            args = list(value.args)
            new_args = [tvm.tirx.const(len(reps), 'int32'), tvm.tirx.const(1, 'int32'),
                        tvm.tirx.const(1, 'int32')] + args[3:]
            return tvm.ir.RegionStmt(value.op, new_args, value.body_params, value.attrs, value.body,
                                     value.result_vars, value.loc)
        return value

    # TVM's constraint walk negates the condition of a value select with the boolean-only Not; a
    # non-boolean condition makes it throw inside a noexcept visitor, and std::terminate aborts the
    # gate with no output. TVM's CUDA lowering rejects the same select, so refuse the reduction and
    # let the full checks and the compile diagnosis report it.
    from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
    for node in post_order_nodes(func.body):
        if _cls(node) == 'Call' and _op(node) == 'prim.if_then_else' and len(node.args) == 3:
            condition = node.args[0]
        elif _cls(node) == 'Select':
            condition = node.condition
        else:
            continue
        if str(getattr(condition, 'ty', '')) != 'bool':
            raise CtaRefuse(f'select condition of type {getattr(condition, "ty", None)} is not boolean')

    # The reduced launch is indexed by an x block index; find one to reuse as the new index.
    probe = []

    def find(value, _constraints):
        if _cls(value) == 'Call' and _op(value) == 'tirx.cuda.block_idx' and str(value.args[0].value) == 'x':
            probe.append(value)
    tvm.tirx.structural_walk_with_constraint_context(func.body, find)
    if not probe:
        raise CtaRefuse('kernel never reads block_idx("x")')
    new_index['x'] = probe[0]
    body = tvm.tirx.structural_map_with_constraint_context(func.body, rewrite)
    return func.with_body(body)


# ---- Dependence on input data ---------------------------------------------------------------------
# Which code a kernel runs, and at which addresses, may depend on the data in its buffers. A check on
# one set of values then says nothing about another. data_independent shows for one kernel that no data
# value reaches an address, a size, a loop bound, a predicate, a barrier or a branch that holds a
# memory access or a synchronization. Racecheck and synccheck read only those, so their verdict on any
# data is their verdict on all data.
#
# It is a taint analysis over the checker-normalized function that only over-approximates. Each value
# has a set of labels: DATA, and one per memory object whose address the value may derive from. Labels
# only grow, over statements in any order, until nothing changes; a DATA label that reaches one of the
# uses above ends the analysis with "not shown". Anything it does not know (a node, an operation, an
# operand it cannot read) does the same. "Not shown" is no finding: it only asks for a second run
# (harness_check.settle).
#
# - Data: every buffer except the integer inputs the check fills with the task's own values, all tensor
#   memory, and whatever is computed from them. An output buffer is data though a check starts it at zero.
# - Memory: one label set per object (a buffer, a shared allocation with all views of it, a register
#   array). A store adds to the whole object. An address that derives from no known object may be in any.
#   Kernels keep the address of their tensor memory in the same shared allocation as their data, so an
#   access to shared memory whose byte range is known (place) counts for these bytes only, if they are
#   in its own allocation: one that may leave it can touch any of them (reached). A global address counts
#   for the buffers it is computed from; the simulator finds the buffer of one that went through a 64-bit
#   integer by its value. That a kernel does not reach another buffer this way, whose place it never
#   names, is an assumption: large host arrays often lie next to each other.
# - PTX calls: decoded with TVM's own instruction table, which says which operands an instruction
#   writes. _DATA_OPERANDS names the only operands of a memory or collective operation that may be data.
# - Implicit flow: a value written under a DATA condition is DATA. Such a branch may only touch registers
#   that nothing reads before they certainly hold a value, as a read of an unset register is a finding of
#   racecheck.
# Two runs that agree on all of this execute the same operations at the same addresses in the same
# order up to the first defect, so the first defect is in both.
DATA = 1
DATA_SECONDS = 60


class DataReaches(Exception):
    """A data value may reach a use that steers the checks, or the analysis cannot tell."""


def _ops(prefix, names):
    return frozenset(prefix + name for name in names.split())


# Value functions of their operands alone.
_VALUE_CALLS = _PURE | _ops('prim.', 'sin cos tan atan log1p isnan isfinite isinf') | _ops(
    'tirx.cuda.', 'float_as_uint make_float2 float2_x float2_y float22bfloat162_rn bfloat1622float2 '
    'bfloat162float float22bfloat162_rn_from_float2 fadd2_rn fmul2_rn cvta_generic_to_shared '
    'cvta_generic_to_local get_tmem_addr ffs_u32 half2float float22half2 fdividef tcgen05_encode_instr_descriptor '
    'tcgen05_encode_instr_descriptor_block_scaled tcgen05_encode_matrix_descriptor '
    'wgmma_encode_matrix_descriptor smem_addr_from_uint64') | _ops('tirx.', 'ptr_byte_offset')
# What a thread reads of the launch: no data.
_LAUNCH_CALLS = frozenset(_THREAD_CALLS) | _ops(
    'tirx.cuda.', 'block_idx block_dim grid_dim cluster_cta_id cluster_id warpgroup_id cta_pair_id thread_rank '
    'mov_sreg clock64')
_WARP_SHUFFLES = _ops('tirx.gpu_warp_shuffle', '_up _down _xor') | {'tirx.gpu_warp_shuffle'}
# Synchronization, and collectives over the threads of a warp: whether a thread runs one, and every operand
# but those _DATA_ARGUMENTS names, steers the checks.
_SYNC_CALLS = _ops('tirx.cuda.', 'cta_sync warp_sync warpgroup_sync cluster_sync mbarrier_wait '
                   'mbarrier_wait_acquire_cluster elect_sync any_sync ballot_sync warp_reduce __shfl_sync '
                   '__shfl_up_sync __shfl_down_sync __shfl_xor_sync wgmma_noop_barrier thread_fence nano_sleep') | _WARP_SHUFFLES
_DATA_ARGUMENTS = {**{f'tirx.cuda.__shfl{kind}_sync': 1 for kind in ('', '_up', '_down', '_xor')},
                   **dict.fromkeys(_WARP_SHUFFLES, 1),
                   'tirx.cuda.warp_reduce': 0, 'tirx.cuda.any_sync': 1, 'tirx.cuda.ballot_sync': 1}
# Marks for a profiler; the checkers do not act on them.
_MARK_CALLS = _ops('tirx.cuda.', 'iket_mark iket_range_start iket_range_end iket_range_push iket_range_pop '
                   'iket_sentinel_token')
# PTX instructions on registers alone. The result is a function of the operands, whatever their values.
_REGISTER_PTX = _ops('tirx.ptx.', '''
    add_mixed_vec_up sub_mixed_vec_up add_mixed_vec_down_f16 sub_mixed_vec_down_f16 add_mixed_vec_down_bf16
    sub_mixed_vec_down_bf16 fma_mixed_vec mul_mixed_vec_down_f16 mul_mixed_vec_down_bf16 set_packed max min
    max3 min3 add_int sub_int mul_int mul_wide mad_int mad_wide mul24 mad24 sad abs neg_int popc clz bfind brev
    bfe bfi szext bmsk add sub mul fma mad_f div_f abs_f neg rcp sqrt rsqrt ex2 sin cos lg2 tanh testp copysign
    add_half sub_half mul_half fma_half neg_half abs_half tanh_half ex2_half set set_bool setp setp_pq setp_bool
    setp_bool_pq selp slct set_half setp_half and or xor not cnot lop3 lop3_bool shf shl shr mov prmt
    mov_pack_b16x2 mov_unpack_b16x2 mov_pack_b32x2 mov_unpack_b32x2 mov_pack_b16x4 mov_unpack_b16x4
    mov_pack_b64x2 mov_unpack_b64x2 mov_pack_b32x4 mov_unpack_b32x4 createpolicy_fractional createpolicy_fraction
    cvt_pack cvt_pack_c cvt cvt_f16x2_f32 cvt_bf16x2_f32 cvt_ue8m0x2_f32 cvt_ue8m0x2_bf16x2 cvt_bf16x2_ue8m0x2
    cvt_f8x2_f32 cvt_f8x2_fp16x2 cvt_f16x2_f8x2 cvt_bf16x2_f8x2 cvt_f4x2_f32 cvt_f4x2_fp16x2 cvt_f16x2_f4x2
    cvt_bf16x2_f4x2 mma mma_f16acc mma_f16c_f32d mma_int mma_f64 movmatrix mapa mapa_u32 mapa_u64_raw
    mapa_u64_shared cvta cvta_generic clusterlaunchcontrol_query_cancel_is_canceled
    clusterlaunchcontrol_query_cancel_get_first_ctaid clusterlaunchcontrol_query_cancel_get_first_ctaid_v4''')
# PTX instructions that touch memory: {op: (operands whose memory it reads, operands whose memory it writes)}.
# A tensor map (tmap) stands for the buffer its descriptor was made from.
_MEMORY_PTX = {'tirx.ptx.' + name: (reads.split(), writes.split()) for names, reads, writes in (
    ('ld ld_vec ld_vec256 ldu ldu_vec ld_proxy_readonly', 'addr', ''),
    ('ldmatrix ldmatrix_m16n16_b8 ldmatrix_b8fmt', 'p', ''),
    ('st st_vec st_vec256', '', 'addr'), ('stmatrix stmatrix_m16n8_b8', '', 'p'),
    ('atom atom_exch atom_half atom_vec_f32 atom_vec_half atom_f32_noftz atom_vec_f32_noftz '
     'red red_half red_vec_f32 red_vec_half red_f32_noftz red_vec_f32_noftz', 'addr', 'addr'),
    ('cp_async_ca cp_async_ca_src_size cp_async_ca_ignore_src cp_async_cg cp_async_cg_src_size '
     'cp_async_cg_ignore_src cp_async_bulk_g2s_cta cp_async_bulk_g2s_cluster cp_async_bulk_s2c cp_async_bulk_s2g '
     'cp_reduce_async_bulk_s2c cp_reduce_async_bulk_s2g', 'src_mem', 'dst_mem'),
    ('cp_async_bulk_tensor_g2s_cta cp_async_bulk_tensor_g2s_cluster', 'tmap', 'dst_mem'),
    ('cp_async_bulk_tensor_s2g cp_reduce_async_bulk_tensor', 'src_mem', 'tmap'),
    ('prefetch prefetchu cp_async_bulk_prefetch cp_async_bulk_tensor_prefetch', '', ''),
    # Tensor memory is DATA already; an allocation writes its address to shared memory.
    ('tcgen05_ld tcgen05_ld_red tcgen05_st tcgen05_cp tcgen05_shift tcgen05_dealloc', '', ''),
    ('tcgen05_alloc', '', 'dst'),
    # The answer names the next cluster of the launch, whatever the data.
    ('clusterlaunchcontrol_try_cancel', '', 'addr')) for name in names.split()}
# PTX instructions that synchronize, and warp collectives.
_SYNC_PTX = _ops('tirx.ptx.', '''
    bar_sync barrier_sync bar_sync_count bar_arrive barrier_sync_count barrier_arrive barrier_cluster_arrive
    barrier_cluster_wait bar_warp_sync fence fence_mbarrier_init fence_proxy fence_proxy_tensormap_release
    fence_proxy_tensormap_acquire cp_async_commit_group cp_async_wait_group cp_async_wait_all
    cp_async_mbarrier_arrive cp_async_bulk_commit_group cp_async_bulk_wait_group setmaxnreg wgmma_fence
    wgmma_commit_group wgmma_wait_group mbarrier_init mbarrier_inval mbarrier_arrive_nocount mbarrier_arrive
    mbarrier_arrive_expect_tx mbarrier_arrive_no_complete_sink mbarrier_expect_tx mbarrier_complete_tx
    mbarrier_test_wait_parity mbarrier_try_wait_parity mbarrier_try_wait_parity_no_hint mbarrier_test_wait
    mbarrier_try_wait mbarrier_arrive_state mbarrier_arrive_count_state mbarrier_arrive_expect_tx_state
    tcgen05_fence tcgen05_wait tcgen05_commit tcgen05_commit_multicast
    tcgen05_relinquish_alloc_permit griddepcontrol
    shfl_sync shfl_sync_p vote_sync vote_sync_ballot elect_sync activemask redux_sync redux_sync_bitwise
    redux_sync_f32''')
# Tensor-core instructions on tensor memory (d, a, scales) or on the wgmma registers.
_TENSOR_PTX = re.compile(r'tirx\.ptx\.(tcgen05|wgmma)(_[a-z0-9]+)*')
# The operands of a memory, synchronization or tensor-core instruction that may be DATA: the value stored
# or combined, never an address, a size, a mask, a count or a lane.
_DATA_OPERANDS = {**{op: {'value'} for op in _MEMORY_PTX if op.split('.')[-1].startswith(('st', 'atom', 'red'))},
                  'tirx.ptx.stmatrix': {'r'}, 'tirx.ptx.stmatrix_m16n8_b8': {'r'}, 'tirx.ptx.tcgen05_st': {'r'},
                  **{f'tirx.ptx.{name}': {'a'} for name in (
                      'shfl_sync', 'shfl_sync_p', 'vote_sync', 'vote_sync_ballot', 'redux_sync',
                      'redux_sync_bitwise', 'redux_sync_f32')}}
# Modifiers that change no byte range, and the values that _DataFlow.width accounts for of those that may. It has no
# answer for an instruction with any other. A multicast puts the same bytes at the same place in several CTAs.
_NO_BYTES = frozenset('mmio sem scope space cop nc l1ev cache prefetch op api kind unit dim dst src completion multicast '
                      'sync aligned trans cta_group action async_'.split())
_BYTES = {'type': {kind + bits for kind in 'busf' for bits in _TYPE_BYTES}, 'vec': {'v2', 'v4'}, 'num': {'x1', 'x2', 'x4'},
          'shape': {'m8n8', 'm8n16', 'm16n8', 'm16n16'}, 'dst_fmt': {'b8x16'}, 'src_fmt': {'b6x16_p32', 'b4x16_p64'},
          'ignore_oob': {'ignore_oob'}, 'load_mode': {'tile', 'tile::gather4'}}
_SWIZZLE_BYTES = {0: 1, 1: 32, 2: 64, 3: 128}  # CUtensorMapSwizzle; the 96-byte one is not known here


class _DataFlow:
    """data_independent's analysis of one function; run() returns, or raises DataReaches."""

    def __init__(self, func, given):
        self.func = func
        self.labels = {}      # Var -> labels of its value, or of an object's contents
        self.object = {}      # tensor Var -> labels of the objects it may be (its address)
        self.objects = {}     # object label -> (the Var that made it, is it registers)
        self.inner = set()    # register arrays declared under a DATA condition
        self.parts = {}       # object Var -> {(first byte, end): labels of what is stored there}
        self.views = {}       # tensor Var -> place() of its first element, when known
        self.places = {}      # pointer Var -> place() of its value
        self.bounds = {}      # integer node or Var -> (lo, hi) over all threads and iterations, or None
        self.boxes = {}       # tensor map Var -> (the bytes of its largest box, those of its swizzle), or None
        self.shared = {}      # shared allocation Var -> its bytes, or None
        self.aligned = {}     # shared allocation Var -> the alignment it asks for
        self.lets, self.loops, self.stored = {}, {}, {}  # Var -> its value; its loop; {store: value} (or bounds)
        self.calls = {}       # PTX call -> its decoded operands
        self.set = set()      # (register array, index) that certainly holds a value here
        self.maybe = set()    # slots that data may leave without a value where they are not in self.set
        self.under = False    # inside a DATA condition
        self.changed = True
        self.deadline = time.monotonic() + DATA_SECONDS
        for param in func.params:
            self.new_object(param, 0 if str(param.name) in given else DATA)

    def run(self):
        self.collect()
        while self.changed:
            self.changed = False
            self.set = set()
            self.stmt(self.func.body)

    # ---- byte ranges ----
    def collect(self):
        """The definition of every scalar: lets, loop variables, and all values a register array is given."""
        from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
        from tirx_harness.numsim.transpiler.ptx_dialect import PTX_SCHEMA_BY_OP_NAME
        written = set()  # register arrays an operation may write, or whose address is taken
        self.threads, self.pool, rings = None, None, []
        for node in post_order_nodes(self.func.body):
            name = _cls(node)
            if name == 'Bind':
                self.lets[_key(node.var)] = node.value
            elif name == 'For':
                self.loops[_key(node.var)] = node
            elif name == 'TensorStore':
                self.stored.setdefault(_key(node.dest), {})[_key(node)] = node.value
            elif name == 'SeqStmt':
                rings += [ring for pair in zip(node.seq, list(node.seq)[1:]) if (ring := self.ring(*pair))]
            elif name == 'RegionStmt':
                if len(node.args) == 6 and all(_cls(a) == 'IntImm' for a in node.args):
                    self.threads = int(np.prod([int(a.value) for a in node.args[3:]]))
                self.pool = dict(node.attrs or {}).get('cuda.smem_required')
            elif name == 'Call':
                op = _op(node)
                targets = [a for a in node.args if _cls(a) == 'Var' or op == 'tirx.address_of']
                if op in PTX_SCHEMA_BY_OP_NAME:
                    slots = {slot.name: slot.rw for slot in PTX_SCHEMA_BY_OP_NAME[op].operands}
                    targets += [v for operand, values in self.decoded(node).operands.items()
                                if 'w' in slots[operand] for v in values]
                for a in targets:
                    if _cls(a) in ('Var', 'TensorLoad'):
                        written.add(_key(a.source if _cls(a) == 'TensorLoad' else a))
        for k in written:
            self.stored.pop(k, None)
        for array, depth in {ring[:2] for ring in rings}:
            steps = {step for *of, step in rings if of == [array, depth]}
            others = [v for k, v in self.stored.get(array, {}).items() if k not in steps]
            # Not even the reset's 0: an instruction sets the register too (written), to a value not read here.
            if others and all(_cls(v) == 'IntImm' and 0 <= int(v.value) < depth for v in others):
                self.stored[array] = {None: (0, depth - 1)}

    @staticmethod
    def ring(step, wrap):
        """(register array, depth, the step's key) of `r = r + 1` right before `if r == depth: r = 0 ...`, or None.

        A register that is only stepped so, or set to a constant below the depth, stays below it: nothing
        reads it between the two. This is how a pipeline (txl.PipelineState) advances its stage."""
        if _cls(step) != 'TensorStore' or _cls(wrap) != 'If' or wrap.else_case is not None:
            return None
        reset = wrap.then_case
        while _cls(reset) == 'SeqStmt':
            reset = reset.seq[0]
        at = [_key(step.dest), *(int(i.value) if _cls(i) == 'IntImm' else None for i in step.indices)]
        same = lambda e: None not in at and [_key(e.source), *(
            int(i.value) if _cls(i) == 'IntImm' else None for i in e.indices)] == at
        test, value = wrap.condition, step.value
        if not (_cls(value) == 'Add' and _cls(value.a) == 'TensorLoad' and same(value.a)
                and _cls(value.b) == 'IntImm' and int(value.b.value) == 1
                and _cls(test) == 'EQ' and _cls(test.a) == 'TensorLoad' and same(test.a)
                and _cls(test.b) == 'IntImm' and int(test.b.value) > 0
                and _cls(reset) == 'TensorStore' and _cls(reset.value) == 'IntImm' and int(reset.value.value) == 0
                and [_key(reset.dest), *(int(i.value) if _cls(i) == 'IntImm' else None for i in reset.indices)] == at):
            return None
        return at[0], int(test.b.value), _key(step)

    def interval(self, e):
        """(lo, hi) of an integer value wherever it is computed, or None. Independent of the labels."""
        k = _key(e)
        if k not in self.bounds:
            self.bounds[k] = None  # also what a register computed from itself sees
            try:
                found = self._interval(e)
            except CtaRefuse:
                found = None
            if found is not None and _in_type(*found, str(getattr(e, 'ty', None))):
                self.bounds[k] = found
        return self.bounds[k]

    def union(self, values):
        found = [v if isinstance(v, tuple) else self.interval(v) for v in values]
        return None if not found or None in found else (min(b[0] for b in found), max(b[1] for b in found))

    def _interval(self, e):
        name = _cls(e)
        if name == 'IntImm':
            return int(e.value), int(e.value)
        if name == 'Var':
            if _key(e) in self.lets:
                return self.interval(self.lets[_key(e)])
            loop = self.loops.get(_key(e))
            if loop is None or _cls(loop.step) != 'IntImm' or int(loop.step.value) <= 0:
                return None
            begin, end = self.interval(loop.begin), self.interval(loop.end)
            return begin and end and (begin[0], max(begin[0], end[1] - 1))
        if name == 'Call' and _op(e) in _THREAD_CALLS and self.threads:
            top = self.threads - 1
            return 0, {'tid': top, 'warp': top // 32, 'lane': min(top, 31)}[_THREAD_CALLS[_op(e)]]
        if name == 'Call' and _op(e) == 'prim.if_then_else':
            return self.union(e.args[1:])
        if name == 'Select':
            return self.union((e.true_value, e.false_value))
        if name == 'Cast':
            return self.interval(e.value) if _is_int(e) and _is_int(e.value) else None
        if name == 'TensorLoad':
            made = self.lets.get(_key(e.source))  # only registers of its own, no view
            local = (_cls(made) == 'Call' and _op(made) == 'tirx.alloc_tensor'
                     and _tensor_type(e.source)[2].startswith('local'))
            return self.union(list(self.stored.get(_key(e.source), {}).values())) if local else None
        if name in ('BitwiseOr', 'BitwiseXor') and _is_int(e.a) and _is_int(e.b):
            a, b = self.interval(e.a), self.interval(e.b)  # no bit above both operands' highest
            return (0, (1 << max(a[1], b[1]).bit_length()) - 1) if a and b and min(a[0], b[0]) >= 0 else None
        if name in _BIN:
            found = _binary_interval(e, self.interval)
            if found is None and _is_int(e) and _is_int(e.a) and _cls(e.b) == 'IntImm':
                by, unsigned = int(e.b.value), str(e.a.ty).startswith('u')
                if by > 0 and (name == 'FloorMod' or name == 'Mod' and unsigned):
                    return 0, by - 1
                if by >= 0 and name == 'BitwiseAnd':
                    return 0, by
            return found
        return None

    def place(self, e):
        """(object Var, lowest, highest first byte) of a pointer into shared or local memory, or None."""
        name = _cls(e)
        if name == 'Var':
            return self.views.get(_key(e)) or self.places.get(_key(e))
        if name == 'Cast':  # one to fewer bits may name any other byte
            return self.place(e.value) if re.fullmatch(r'u?int(32|64)', str(e.ty)) or 'Ptr' in str(e.ty) else None
        if name != 'Call':
            return None
        op, args = _op(e), e.args
        if op == 'tirx.address_of' and _cls(args[0]) == 'TensorLoad':
            return self.element_place(args[0].source, args[0].indices)
        if op in ('tirx.address_of', 'tirx.tensor_data_ptr', 'tirx.cuda.cvta_generic_to_shared'):
            return self.place(args[0])
        if op == 'tirx.reinterpret' and _cls(args[0]) == 'Call' and _op(args[0]) == 'tirx.cuda.cvta_generic_to_local':
            return self.place(args[0].args[0])  # the operand of an ld.local or st.local
        if op == 'tirx.ptr_byte_offset':
            base, offset = self.place(args[0]), self.interval(args[1])
            return base and offset and (base[0], base[1] + offset[0], base[2] + offset[1])
        return None

    def element_place(self, var, indices):
        try:
            return self._element_place(var, indices)
        except CtaRefuse:  # a type or a layout it cannot size
            return None

    def _element_place(self, var, indices):
        view = self.views.get(_key(var))
        if view is None:
            return None
        shape, dtype, _ = _tensor_type(var)
        size = _dtype_bytes(dtype)
        bounds = [self.interval(i) for i in indices]
        if None in bounds or len(bounds) != len(shape):
            return None
        lo, hi = view[1:]
        layout = getattr(var.ty, 'layout', None)
        if layout is None or layout.is_trivial():
            for (low, high), stride in zip(bounds, [int(np.prod(shape[n + 1:])) for n in range(len(shape))]):
                lo, hi = lo + low * stride * size, hi + high * stride * size
            return view[0], lo, hi
        if any(low < 0 or high >= extent for (low, high), extent in zip(bounds, shape)):
            return None
        # Another layout maps the indices inside the shape to its span; a swizzle moves an element
        # within its 1024-byte atom. A few elements are mapped one by one.
        if np.prod([high - low + 1 for low, high in bounds], dtype=object) <= 64:
            at = [_int(layout.apply(*index, shape=list(shape))['m']) * size
                  for index in itertools.product(*(range(low, high + 1) for low, high in bounds))]
            return view[0], lo + min(at), hi + max(at)
        return view[0], lo, hi + -(-_int(layout.span()) * size // 1024) * 1024 - size

    def spread(self, place, width):
        """The bytes [first, end) an access of `width` bytes at a place may touch.

        A width (bytes, block) is a swizzled box: it exchanges bytes inside each aligned block that it touches."""
        if place is None or width is None:
            return None
        k, first, last = place
        size, block = width if isinstance(width, tuple) else (width, 1)
        end = last + size
        if block > 1:
            aligned = len(self.shared) == 1 or self.aligned.get(k, 1) % block == 0
            end = -(-end // block) * block if aligned else end + block
        return k, first, end

    def width(self, op, call):
        """The most bytes a PTX instruction touches at its shared address (see spread), or None."""
        name, mods = op.split('.')[-1], {k: v for k, v in call.modifiers.items() if v}
        if any(k not in _NO_BYTES and v not in _BYTES.get(k, ()) for k, v in mods.items()):
            return None
        if name.startswith(('ldmatrix', 'stmatrix')):  # each lane's address is of one row
            return 16
        if name == 'tcgen05_alloc':
            return 4
        if name == 'clusterlaunchcontrol_try_cancel':
            return 16
        if name in ('ld', 'st', 'ld_vec', 'st_vec', 'atom', 'atom_exch', 'red'):
            return _TYPE_BYTES[mods['type'][1:]] * int(mods.get('vec', 'v1')[1:]) if 'type' in mods else None
        if name.startswith(('cp_async_ca', 'cp_async_cg', 'cp_async_bulk_g2s')):
            size = (call.operands.get('cp_size') or call.operands.get('size'))[0]
            size = (int(size),) if isinstance(size, str) else self.interval(size)
            return size and size[-1]
        if name in ('cp_async_bulk_tensor_g2s_cta', 'cp_async_bulk_tensor_g2s_cluster'):
            boxes = [self.boxes.get(k) for k, _ in self.of(self.value(call.operands['tmap'][0]))]
            if None in boxes:
                return None
            size, block = map(max, zip(*boxes))  # gather4 writes four boxes, of one row each
            return size * (4 if mods.get('load_mode') == 'tile::gather4' else 1), block
        return None

    def box(self, tmap, dtype, rank, operands, modes):
        """Record the bytes one copy through a tensor map moves: its box, each row padded to 32 bytes and to the
        swizzle's. No answer for an interleaved map or one with a type of its own."""
        try:
            sizes = [_int(v) for v in operands[2 * rank - 1:3 * rank - 1]]
            interleave, swizzle, _, _, *force = modes
            block = None if interleave or any(v != -1 for v in force) else _SWIZZLE_BYTES.get(swizzle)
            row = -(-sizes[0] * _dtype_bytes(dtype) // 32) * 32
            new = block and (max(row, block) * math.prod(sizes[1:]), block)
        except (CtaRefuse, ValueError):
            new = None
        for k, _ in self.of(tmap):
            old = self.boxes.get(k, (0, 1))
            self.boxes[k] = found = None if new is None or old is None else tuple(map(max, old, new))
            self.changed |= found != old

    def new_object(self, var, contents=0, registers=False):
        k = _key(var)
        if k not in self.object:
            label = 2 << len(self.objects)
            self.objects[label], self.object[k] = (k, registers), label
            self.labels[k] = contents
            if not registers and k in self.lets:  # a shared allocation or a tensor map, no parameter
                self.views[k] = k, 0, 0
                if _op(self.lets[k]) == 'tirx.alloc_tensor':
                    self.shared[k], self.changed = self.allocated(var), True  # accesses before it may reach it too
                    self.aligned[k] = int(getattr(var.ty, 'data_alignment', None) or 1)

    def grow(self, k, labels, spread=None):
        table, at = (self.labels, k) if spread is None else (self.parts.setdefault(k, {}), spread)
        old = table.get(at, 0)
        if labels & ~old:
            table[at], self.changed = old | labels, True

    def held(self, k, spread=None):
        """The labels of an object's contents, or of what may be stored in some of its bytes."""
        out = self.labels[k]
        for (first, end), labels in self.parts.get(k, {}).items():
            if spread is None or first < spread[1] and spread[0] < end:
                out |= labels
        return out

    def of(self, address):
        """The objects an address with these labels may point into: any, when it derives from none."""
        labels = address & ~DATA
        if labels and not labels & (labels - 1):
            return [self.objects[labels]]
        found = [entry for label, entry in self.objects.items() if address & label]
        return found or list(self.objects.values())

    def allocated(self, var):
        """The bytes of a shared allocation, or None. The launch gives a pool's (txl.smem_pool), not its type."""
        try:
            shape, dtype, scope = _tensor_type(var)
            if scope == 'shared.dyn' and not math.prod(shape):
                return None if self.pool is None else int(self.pool)
            layout = getattr(var.ty, 'layout', None)
            count = math.prod(shape) if layout is None or layout.is_trivial() else _int(layout.span())
            return count * _dtype_bytes(dtype)
        except CtaRefuse:
            return None

    def reached(self, address, spread):
        """[(object, its bytes (first, end) or None for all)] an access may touch.

        The simulator keeps a CTA's shared allocations in one buffer, with padding between them. It stops an indexed
        access (a[i]) that leaves its own array, but one through a pointer only when it leaves the buffer. So one that
        is not shown to stay inside its own counts for all bytes of every one; for an indexed one that is more than
        needed. With one allocation there is no other: its bytes count, but from an offset of 2**24 on, the address is
        one of the next CTA's same bytes."""
        if spread is not None:
            k, first, end = spread
            size = self.shared.get(k)
            inside = size is not None and 0 <= first and end <= size
            if k not in self.shared or inside or len(self.shared) == 1 and -1 << 24 < first and end <= 1 << 24:
                return [(k, (first, end))]
            found = [k]
        else:
            found = [k for k, _ in self.of(address)]
        if any(k in self.shared for k in found):
            found += [k for k in self.shared if k not in found]
        return [(k, None) for k in found]

    def contents(self, address, spread=None):
        out = 0
        for k, part in self.reached(address, spread):
            out |= self.held(k, part)
        return out

    def write(self, address, labels, spread=None):
        for k, part in self.reached(address, spread):
            self.grow(k, labels, part)

    def mapped(self, tmap):
        """The address labels of the buffers behind a tensor map: what its descriptor was made from."""
        self.steers(self.contents(tmap), 'a tensor map')
        reached = tmap
        while True:
            more = reached
            for label, (k, _) in self.objects.items():
                if reached & label:
                    more |= self.held(k) & ~DATA
            if more == reached:
                return reached & ~tmap or tmap
            reached = more

    def steers(self, labels, use):
        if labels & DATA:
            raise DataReaches(use)

    def effect(self, name):
        if self.under:
            raise DataReaches(f'{name} under a data-dependent condition')

    # ---- registers ----
    def registers(self, var):
        """The register array this tensor Var is, else None."""
        entries = self.of(self.object[_key(var)])
        return entries[0][0] if len(entries) == 1 and entries[0][1] else None

    def slot(self, var, indices):
        if self.registers(var) != _key(var) or not indices or not all(_cls(i) == 'IntImm' for i in indices):
            return None  # a view may count its elements differently; without an index it is all of them
        return _key(var), tuple(int(i.value) for i in indices)

    def element(self, var, indices, use):
        """The address labels of an element; the index may not be DATA."""
        k = _key(var)
        if k not in self.object:
            raise DataReaches('an access to an unknown tensor')
        for i in indices:
            self.steers(self.value(i), f'the index of {use} {var.name}')
        return self.object[k]

    def load(self, var, indices):
        address = self.element(var, indices, 'a load from')
        if self.under:
            if self.registers(var) is None:
                raise DataReaches(f'a load from {var.name} under a data-dependent condition')
            if self.slot(var, indices) not in self.set:
                raise DataReaches(f'a read of {var.name}, which may hold no value, under a data-dependent condition')
        self.holds(var, self.slot(var, indices))
        return self.contents(address, self.spread(self.element_place(var, indices), self.element_bytes(var)))

    @staticmethod
    def element_bytes(var):
        try:
            return _dtype_bytes(var.ty.dtype)
        except CtaRefuse:
            return None

    def holds(self, var, slot):
        """Refuse a read of registers that data may have left without a value."""
        root = self.registers(var)
        if root is not None and slot not in self.set and any(
                missing[0] == root and missing not in self.set and slot in (None, missing) for missing in self.maybe):
            raise DataReaches(f'a read of {var.name}, which data may leave without a value')

    def store(self, var, indices, labels, certain=True, lanes=1):
        """A store to a tensor element; not certain: under an instruction's predicate."""
        address = self.element(var, indices, 'a store to')
        if self.under:
            labels |= DATA
            if self.registers(var) is None:
                raise DataReaches(f'a store to {var.name} under a data-dependent condition')
        slot = self.slot(var, indices) if self.registers(var) is not None else None
        if self.under and slot is None:
            raise DataReaches(f'an element of {var.name} set under a data-dependent condition')
        if self.under and slot not in self.set | self.maybe and slot[0] not in self.inner:
            self.maybe.add(slot)
            self.changed = True
        if slot is not None and certain:
            self.set.add(slot)
        size = self.element_bytes(var)
        self.write(address, labels, self.spread(self.element_place(var, indices), size and size * lanes))

    # ---- expressions ----
    def value(self, e):
        k = _key(e)
        if k in self.memo and self.memo[k][0] == self.under:
            return self.memo[k][1]
        if time.monotonic() > self.deadline:
            raise DataReaches('the analysis ran over its time budget')
        out = self.compute(e)
        self.memo[k] = self.under, out
        return out

    def compute(self, e):
        name = _cls(e)
        if name in ('IntImm', 'FloatImm', 'StringImm'):
            return 0
        if name == 'Var':
            k = _key(e)
            if k in self.object:
                if self.registers(e) is None:
                    return self.object[k]
                self.effect(f'a use of {e.name}')  # its address or its value: both
                self.holds(e, None)
                return self.object[k] | self.held(self.registers(e))
            if k not in self.labels:
                raise DataReaches(f'unknown variable {e.name}')
            return self.labels[k]
        if name == 'TensorLoad':
            return self.load(e.source, list(e.indices))
        if name == 'Select':
            return self.picked(e.condition, (e.true_value, e.false_value))
        if name in ('And', 'Or'):
            return self.picked(e.a, (e.b,))
        if name == 'Call':
            return self.call(e)
        if name in _BIN or name in ('Not', 'BitwiseNot', 'Cast'):
            if _partial(e) and not re.match(r'(bfloat|float)\d+$', str(getattr(e, 'ty', None))):
                self.steers(self.value(e.b), 'an integer divisor')
                self.effect('an integer division')
            out = 0
            for child in _children(e):
                out |= self.value(child)
            return out
        raise DataReaches(f'expression {name}')

    def picked(self, condition, operands):
        """A value the checker computes only when the condition picks it."""
        out = self.value(condition)
        before, self.under = self.under, self.under or bool(out & DATA)
        for operand in operands:
            out |= self.value(operand)
        self.under = before
        return out

    def call(self, e):
        op, args = _op(e), list(e.args)
        if op.startswith('tirx.ptx.'):
            return self.ptx(e, op)
        if op == 'prim.if_then_else':
            return self.picked(args[0], args[1:])
        if op in ('tirx.address_of', 'tirx.tensor_data_ptr'):
            if _cls(args[0]) == 'TensorLoad':
                return self.element(args[0].source, list(args[0].indices), 'an address in')
            if _cls(args[0]) == 'Var' and _key(args[0]) in self.object:
                return self.object[_key(args[0])]
            raise DataReaches(f'{op} of {_cls(args[0])}')
        if op in _LAUNCH_CALLS or op in _MARK_CALLS:
            for a in args:
                self.steers(self.value(a), f'an operand of {op}')
            return 0
        if op == 'tirx.cuda.trap_when_assert_failed':
            self.steers(self.value(args[0]), 'an assertion')
            self.effect('an assertion')
            return 0
        if op == 'tirx.cuda.cta_reduce':  # each warp's partial value through scratch, then the result
            value, _, count, scratch = args
            self.effect(op)
            self.steers(self.value(count) | self.value(scratch), f'an operand of {op}')
            out = self.value(value) | self.contents(self.value(scratch))
            self.write(self.value(scratch), out)
            return out
        if op == 'tirx.cuda.tensormap_encode_tiled' or (
                op == 'tirx.call_packed' and getattr(args[0], 'value', None) == 'runtime.cuTensorMapEncodeTiled'):
            # (descriptor, data pointer, shape, strides, box, ...); the runtime's own form has dtype and rank too
            if op == 'tirx.call_packed':
                _, tmap, dtype, rank, *rest = args
                dtype, rank, args = str(dtype.value), _int(rank), [tmap, *rest]
            else:
                dtype, rank = e.attrs.descriptor_dtype, int(e.attrs.rank)
            modes = args[4 * rank + 1:]
            modes = [_int(v) for v in modes] if op == 'tirx.call_packed' else [
                int(getattr(e.attrs, k)) for k in ('interleave', 'swizzle', 'l2_promotion', 'oob_fill', 'force_cu_dtype')]
            self.box(self.value(args[0]), dtype, rank, args[2:], modes)
            out = 0
            for a in args:
                out |= self.value(a)
            self.steers(out, 'a tensor map')
            self.effect('a tensor map')
            self.write(self.value(args[0]), out)
            return 0
        out = 0
        data = _DATA_ARGUMENTS.get(op)
        if op in _SYNC_CALLS:
            self.effect(op)
        elif op not in _VALUE_CALLS:
            raise DataReaches(f'operation {op}')
        for i, a in enumerate(args):
            labels = self.value(a)
            if op in _SYNC_CALLS and i != data:
                self.steers(labels, f'an operand of {op}')
            out |= labels
        return out

    def decoded(self, e):
        from tirx_harness.numsim.transpiler.ptx_dialect import decode_ptx_call
        k = _key(e)
        if k not in self.calls:
            self.calls[k] = decode_ptx_call(e)
        return self.calls[k]

    def ptx(self, e, op):
        from tirx_harness.numsim.transpiler.ptx_dialect import PTX_SCHEMA_BY_OP_NAME, PTX_SINK
        memory, registers = _MEMORY_PTX.get(op), op in _REGISTER_PTX
        tensor = memory is None and op not in _SYNC_PTX and not registers and _TENSOR_PTX.fullmatch(op)
        if not (memory or registers or op in _SYNC_PTX or tensor and 'mma' in op):
            raise DataReaches(f'operation {op}')
        call = self.decoded(e)
        slots = {slot.name: slot for slot in PTX_SCHEMA_BY_OP_NAME[op].operands}
        if not registers:
            self.effect(op)
        out, address, ranges, written = 0, {}, {}, []
        for name, values in call.operands.items():
            slot, labels = slots[name], 0
            for v in values:
                if v is PTX_SINK or isinstance(v, str):
                    continue
                if 'w' in slot.rw:
                    written.append(v)
                if 'r' in slot.rw:
                    labels |= self.value(v)
            if slot.kind == 'addr' and memory:
                ranges[name] = self.spread(self.place(values[0]), self.width(op, call)) if len(values) == 1 else None
            if not registers and 'w' not in slot.rw and name not in _DATA_OPERANDS.get(op, ()):
                self.steers(labels, f'operand {name} of {op}')
            address[name] = labels
            if slot.kind != 'addr':  # an address operand adds what it points at, below
                out |= labels
        if call.predicate is not None:
            labels = self.value(call.predicate)
            if not registers:
                self.steers(labels, f'the predicate of {op}')
            out |= labels
        if memory:
            for name in memory[0]:
                out |= self.contents(self.mapped(address[name])) if name == 'tmap' else self.contents(
                    address[name], ranges.get(name))
        if op.startswith(('tirx.ptx.tcgen05_ld', 'tirx.ptx.wgmma')):
            out |= DATA
        for v in written:
            self.register_write(v, out, call.predicate)
        if memory:
            for name in memory[1]:
                if name == 'tmap':
                    self.write(self.mapped(address[name]), out)
                else:
                    self.write(address[name], out, ranges.get(name))
        return out

    def register_write(self, v, labels, predicate):
        """An instruction's destination register. Under a predicate it may keep what it held."""
        if _cls(v) == 'Var' and _key(v) in self.object:
            var, indices = v, []
        elif _cls(v) == 'TensorLoad':
            var, indices = v.source, list(v.indices)
        else:
            raise DataReaches(f'a destination that is a {_cls(v)}')
        if _key(var) not in self.object or self.registers(var) is None:
            raise DataReaches('a destination outside registers')
        before = self.under
        self.under = before or predicate is not None and bool(self.value(predicate) & DATA)
        self.store(var, indices, labels, certain=predicate is None)
        self.under = before

    # ---- statements ----
    def scoped(self, body, data=False):
        """A body that may not run: what it sets does not certainly hold a value after it."""
        kept, before = set(self.set), self.under
        self.under = before or data
        self.stmt(body)
        self.set, self.under, after = kept, before, self.set
        return after

    def stmt(self, s):
        name = _cls(s)
        if name == 'SeqStmt':
            for child in s.seq:
                self.stmt(child)
            return
        self.memo = {}
        if name == 'Bind':
            self.bind(s.var, s.value)
        elif name == 'Evaluate':
            self.value(s.value)
        elif name == 'TensorStore':
            self.store(s.dest, list(s.indices), self.value(s.value), lanes=_lanes(s.value))
        elif name == 'If':
            data = bool(self.value(s.condition) & DATA)
            after = self.scoped(s.then_case, data)
            if s.else_case is not None:
                other = self.scoped(s.else_case, data)  # first: it replaces self.set
                self.set |= after & other
        elif name == 'While':
            self.steers(self.value(s.condition), 'the condition of a while loop')
            self.effect('a while loop')
            self.scoped(s.body)
        elif name == 'For':
            self.steers(self.value(s.begin) | self.value(s.end) | self.value(s.step), 'a loop bound')
            self.labels.setdefault(_key(s.var), 0)
            self.scoped(s.body)
        elif name == 'RegionStmt':
            if _op(s) != 'tirx.device_entry':
                raise DataReaches(f'region {_op(s)}')
            for a in s.args:
                self.steers(self.value(a), 'the launch shape')
            self.stmt(s.body)
        elif name in ('Break', 'Continue'):
            self.effect(name.lower())
        else:
            raise DataReaches(f'statement {name}')

    def bind(self, var, value):
        k = _key(var)
        if _cls(value) == 'Call' and _op(value) == 'tirx.alloc_tensor':
            _, _, scope = _tensor_type(var)
            self.new_object(var, registers=scope.startswith('local'))
            if self.under:
                self.effect('a shared allocation') if not scope.startswith('local') else self.inner.add(k)
            return
        if _cls(value) == 'Call' and _op(value) == 'tirx.stack_alloca':  # a tensor map on the host's stack
            return self.new_object(var)
        if _cls(value) == 'Call' and _op(value) == 'tirx.decl_tensor':
            labels = 0
            for a in value.args:
                labels |= self.value(a)
            self.steers(labels, 'the address of a view')
            if not labels:
                raise DataReaches('a view of unknown memory')
            place = self.place(value.args[0])
            if place:
                self.views[k] = place
            if labels & ~self.object.get(k, 0):
                self.object[k], self.changed = self.object.get(k, 0) | labels, True
            return
        labels = self.value(value)
        self.places[k] = self.place(value)
        self.labels.setdefault(k, 0)
        self.grow(k, labels | (DATA if self.under else 0))


def data_independent(func, given=()):
    """(whether no data value can steer synccheck or racecheck on this normalized function, why not).

    given: the names of the integer parameters the check fills with the task's own values. False is no
    finding: the kernel may be correct, and the analysis may have been unable to tell."""
    try:
        _DataFlow(func, frozenset(given)).run()
        return True, None
    except DataReaches as reason:
        return False, str(reason)[:300]
    except Exception as fault:  # an unread node or call: not shown, never a verdict
        return False, f'{type(fault).__name__}: {fault}'[:300]
