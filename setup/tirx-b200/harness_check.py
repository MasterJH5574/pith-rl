"""Model-accessible CPU checks. Run inside the disposable episode container."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
import traceback

from factory_contract import load_kernel, validate
from checker_compat import CheckerUnsupportedError, normalize_for_checks, checked_loop_form

# Registry tasks (setup/tirx-b200/tasks, installed by rl/install_task_registry.py): every TIRX_TASK
# other than gemm and attention, whose paths below predate the registry and are unchanged.
TASKS = Path('/opt/tirx-tasks')
LEGACY_TASKS = ('gemm', 'attention')



def diagnostic(result):
    """Small, stable status ahead of full findings so truncation keeps the cause."""
    report = result.get('report', {})
    verdict = report.get('verdict')
    if 'error' in result:
        kind = result.get('failure_kind', 'checker_execution')
    elif verdict == 'incomplete':
        kind = 'checker_unsupported'
    elif verdict in ('error', 'review'):
        findings = report.get('findings', [])
        def defect(f):
            if f.get('kind') == 'data_race':
                return True
            # The native engine reports instruction-level faults under the
            # same umbrella as infrastructure errors. Require both a specific
            # execution witness and its matching emitted PTX memory operation.
            op = f.get('details', {}).get('operation', {}).get('source', {}).get('op_name', '')
            m = re.fullmatch(r'warp \d+ failed: kernel:\d+/warp:\d+/seq:\d+/source:op:\d+/loops:\[[^\]]*\] kind:(load|store) active_mask:0x[0-9a-fA-F]+: \1 requires [1-9]\d*-byte alignment on lane \d+', f.get('message', ''))
            return bool(f.get('kind') == 'engine_error' and m and
                        op.startswith('tirx.ptx.' + ('ld' if m[1] == 'load' else 'st')))
        kind = ('checker_execution' if any(f.get('kind') == 'engine_error' for f in findings)
                and not any(defect(f) for f in findings) else 'checker_findings')
    elif verdict not in (None, 'clean'):
        kind = 'checker_execution'
    elif report.get('ok') is False:
        kind = 'compile_error' if result['tool'] == 'dump' else 'numerical_mismatch'
    else:
        kind = None
    hints = {
        'source_contract': 'Fix the line and rule the error names (the authoring contract is /opt/exploration_contract.py); this has not reached GPU evaluation.',
        'trace_error': 'Fix the reported Python/DSL API or launch-shape error, then rerun probe.',
        'compile_error': 'Inspect the compiler error and original source; successful tracing alone is insufficient.',
        'checker_unsupported': 'CPU analysis is incomplete, not proof of a bad numerical result. Inspect the unsupported operation; use a supported equivalent or report the coverage gap. Do not bypass checking.',
        'checker_findings': 'Inspect the finding and source sites; repair the reported synchronization or memory hazard and rerun this checker.',
        'checker_execution': 'Analysis did not establish a clean result. Inspect the engine error and failing operation; do not treat this as numerical correctness.',
        'numerical_mismatch': 'Compare the reported indices and values with the intended layout. Reduce the failing mapping to a small probe before rewriting the whole kernel.',
    }
    return {'status': 'passed' if kind is None else ('unsupported' if kind == 'checker_unsupported' else 'failed'),
            'stage': result.get('stage', result['tool']), 'failure_kind': kind,
            'next_step': hints.get(kind, 'This CPU result is not full GPU correctness; use evaluate on the actual task candidate.')}


def registry_task():
    """The installed registry entry of this sandbox's TIRX_TASK, or None for GEMM and attention."""
    task = os.environ.get('TIRX_TASK', '')
    if task in ('', *LEGACY_TASKS):
        return None
    if not re.fullmatch(r'[a-z][a-z0-9_]*', task):
        raise RuntimeError(f'Invalid TIRX_TASK {task!r}')
    spec = json.loads((TASKS / f'{task}.json').read_text())
    if spec.get('name') != task:
        raise RuntimeError(f'{TASKS / task}.json does not describe {task}')
    return spec


def storage_dtype(dtype):
    """The NumPy dtype that backs a kernel buffer in NumSim (BF16 travels as its uint16 bits)."""
    return 'uint16' if str(dtype) == 'bfloat16' else str(dtype)


def task_shapes(spec):
    """{parameter: its shape in the task oracle's BUFFERS}, or {} when the oracle cannot be read."""
    try:
        import importlib
        oracle = importlib.import_module(spec['oracle']['module'].removesuffix('.py'))
        return {name: tuple(buffer[1]) for name, buffer in zip(spec['parameters'], oracle.BUFFERS)}
    except Exception:
        return {}


def static_shape(param, spec=None):
    """A parameter's shape as ints. The checkers allocate every parameter at its declared shape, so a
    symbolic (dynamic) dimension is reported as such instead of int()'s TypeError on a Var."""
    try:
        return tuple(int(x) for x in param.shape)
    except (TypeError, ValueError) as exc:
        name = str(param.name)
        dims = []
        for x in param.shape:
            try:
                dims.append(str(int(x)))
            except (TypeError, ValueError):
                dims.append('?')
        symbolic = [str(i) for i, d in enumerate(dims) if d == '?']
        declared = '(' + ', '.join(dims) + (',)' if len(dims) == 1 else ')')
        want = task_shapes(spec).get(name) if spec else None
        hint = (f'declare the static shape from the task spec, {want}' if want else
                'declare the static shape from the task spec')
        raise ValueError(f'Parameter {name} has a symbolic size in dimension{"s" if len(symbolic) > 1 else ""} '
                         f'{", ".join(symbolic) or "?"} '
                         f'(declared shape {declared}, ? = symbolic); {hint} (literal sizes, '
                         'not txl.int64() or a Var). The checkers allocate each parameter at its '
                         'declared shape.') from exc


# Plain-language source_contract messages. explain() changes only the error text of a failed check:
# the stage, failure kind and status still come from the contract's exception, and a message it does
# not recognize (or cannot locate) is returned unchanged. The contract files themselves live in the
# image; their messages say "gemm" on every task and name no line, so this adds the task's entry,
# the line and the rule.
FACTORY_MESSAGES = ('Export ', 'Factory ', 'Unsupported factory', 'Cannot shadow DSL imports',
                    'Cannot mutate or rebind DSL imports', 'Only function pointer annotations',
                    'Tensor-map host encoding', 'Only native tensor-map')
SYNTAX_TIPS = {
    'While': 'use a for loop over range(n)',
    'GeneratorExp': 'use a list comprehension [... for i in range(n)]',
    'SetComp': 'use a list comprehension', 'DictComp': 'use a list comprehension',
    'Lambda': 'define a plain helper function', 'ClassDef': 'define plain helper functions',
    'Try': 'kernels cannot catch exceptions', 'Raise': 'kernels cannot raise exceptions',
    'Global': 'pass values as arguments', 'Nonlocal': 'pass values as arguments',
    'Delete': 'just stop using the name', 'AsyncFunctionDef': 'use a plain def',
}


def explain(source, entry, parameters, stage, exc):
    """The error text of a failed check: for a source_contract failure, the contract's rule with the
    offending line and this task's entry; otherwise (or when unrecognized) the original message."""
    message = str(exc)
    if stage != 'source_contract':
        return message
    try:
        return explain_contract(source, entry, tuple(parameters), message) or message
    except Exception:
        return message


def explain_contract(source, entry, parameters, message):
    import re
    from exploration_contract import FORBIDDEN, IMPORTS, METHODS
    tree = ast.parse(source)
    lines = source.splitlines()
    signature = f"{entry}({', '.join(parameters)})"
    imports = '; '.join(sorted(IMPORTS))
    calls = ('T.* and txl.* calls (txl.ptx.* included), helpers defined in this file, '
             'range/min/max/int/float/len, and the methods .' + ', .'.join(sorted(METHODS)))

    def at(node, text):
        code = lines[node.lineno - 1].strip() if 0 < node.lineno <= len(lines) else ''
        return f'line {node.lineno}: `{code[:160]}`: {text}'

    def first(predicate):
        found = [n for n in ast.walk(tree) if hasattr(n, 'lineno') and predicate(n)]
        return min(found, key=lambda n: (n.lineno, n.col_offset), default=None)

    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    fn = entries[0] if len(entries) == 1 else None
    helpers = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n is not fn}
    reserved = {'T', 'txl', entry, 'mma_shared_layout', 'SMEMPool', *parameters}
    if not entries and message.startswith(FACTORY_MESSAGES):
        # Without a def of the entry, the file was checked as a pinned native-factory export.
        detail = message
        match = re.match(r'Unsupported factory (call|attribute|syntax): (.+)$', message)
        if match:
            kind, name = match.groups()
            node = first(lambda n: (kind == 'call' and isinstance(n, ast.Call) and ast.unparse(n.func) == name)
                         or (kind == 'attribute' and isinstance(n, ast.Attribute) and n.attr == name)
                         or (kind == 'syntax' and type(n).__name__ == name))
            detail = at(node, message) if node else message
        functions = sorted(n.name for n in tree.body if isinstance(n, ast.FunctionDef))
        return (f'No module-level `def {entry}(...)` was found (functions: {", ".join(functions) or "none"}), '
                f'so the file was checked as a native factory export ({entry} = factory(...)) and failed: '
                f'{detail}. Define @txl.kernel() or @T.function def {signature} instead.')
    if message.startswith('malformed node or string'):
        for n in tree.body:
            if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
                try:
                    ast.literal_eval(n.value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    return at(n, 'a module-level constant must be a literal (a number, string, or tuple/list '
                                 'of literals), not an expression. Write the value (e.g. 0.25 rather than '
                                 f'1.0 / 4.0) or compute it inside {entry} or a helper.')
        return None
    if message.startswith('Only documented imports, literal constants'):
        for n in tree.body:
            if (isinstance(n, ast.FunctionDef)
                    or isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
                    or isinstance(n, (ast.Import, ast.ImportFrom)) and ast.unparse(n) in IMPORTS
                    or isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets)):
                continue
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                return at(n, f'this import is not allowed. The only allowed imports are: {imports}. Copy any '
                             'helper you need from another module into this file.')
            return at(n, f'not allowed at module level. Module level may hold only the allowed imports, '
                         f'docstrings, NAME = literal constants, the decorated {entry} and undecorated helper '
                         'functions; host code (dispatch, checks, globals) is not supported.')
        return None
    if message.startswith('Only the gemm entry may be decorated'):
        node = first(lambda n: isinstance(n, ast.FunctionDef) and n is not fn and n.decorator_list)
        return node and at(node.decorator_list[0], f'helper {node.name} is decorated; only {entry} may be '
                           f'decorated. Remove the decorator: helpers are plain Python functions that run while '
                           f'{entry} is traced.')
    match = re.match(r'Unsupported authoring call: (.+)$', message)
    if match:
        name = match.group(1)
        node = first(lambda n: isinstance(n, ast.Call) and ast.unparse(n.func) == name)
        tip = ''
        if name.endswith(('.append', '.extend', '.insert', '.pop')):
            tip = (' Python list mutation is not supported: build the list with a comprehension '
                   '[f(i) for i in range(n)], or use a local buffer (txl.alloc_local / T.alloc_local).')
        elif name.endswith('.astype'):
            tip = ' Convert with T.float32(x) or txl.cast(x, "float32").'
        return node and at(node, f'call {name}(...) is not allowed. Allowed: {calls}.{tip}')
    match = re.match(r'Unsupported attribute: (.+)$', message)
    if match:
        node = first(lambda n: isinstance(n, ast.Attribute) and n.attr == match.group(1))
        return node and at(node, f'attribute .{match.group(1)} is not allowed: attributes starting with _ and '
                           f'{", ".join(sorted(FORBIDDEN))} are refused.')
    if message.startswith('Private names are unsupported'):
        node = first(lambda n: isinstance(n, ast.Name) and n.id.startswith('__'))
        return node and at(node, f'names starting with __ (here {node.id}) are not allowed.')
    match = re.match(r'Unsupported Python syntax: (\w+)$', message)
    if match:
        kind = match.group(1)
        node = first(lambda n: type(n).__name__ == kind)
        return node and at(node, f'{kind} is not supported in kernel source; {SYNTAX_TIPS.get(kind, "rewrite it")}.')
    if message.startswith('Imports must be module-level'):
        node = first(lambda n: isinstance(n, (ast.Import, ast.ImportFrom)) and n not in tree.body)
        return node and at(node, f'imports must be at module level and one of: {imports}.')
    if message.startswith('Cannot shadow an import, entry or helper'):
        node = first(lambda n: isinstance(n, ast.arg) and n.arg in (reserved | helpers) - set(parameters))
        return node and at(node, f'argument {node.arg} reuses a reserved name (an import, {entry} or a helper); '
                           'rename it.')
    if message.startswith('Cannot rebind a protected name in a loop'):
        node = first(lambda n: isinstance(n, (ast.For, ast.comprehension)) and any(
            isinstance(t, ast.Name) and t.id in reserved | helpers for t in ast.walk(n.target)))
        if node is not None and isinstance(node, ast.comprehension):
            node = node.target
        return node and at(node, f'a loop variable reuses a reserved name (an import, {entry}, a parameter of '
                           f'{signature} or a helper); rename it.')
    if message.startswith('Cannot rebind imports, mutate inputs or assign attributes'):
        protected = reserved | helpers
        inputs = set(parameters[:-1])
        for n in sorted((n for n in ast.walk(tree) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign))),
                        key=lambda n: (n.lineno, n.col_offset)):
            for target in n.targets if isinstance(n, ast.Assign) else [n.target]:
                if isinstance(target, (ast.Tuple, ast.List)) and all(
                        isinstance(t, ast.Name) and t.id not in protected for t in target.elts):
                    continue
                if isinstance(target, ast.Name) and target.id not in protected:
                    continue
                root = target
                while isinstance(root, ast.Subscript):
                    root = root.value
                if isinstance(target, ast.Subscript) and isinstance(root, ast.Name) and root.id not in {*inputs, 'T', 'txl'}:
                    continue
                if isinstance(target, ast.Subscript) and isinstance(root, ast.Name):
                    why = (f'{root.id} is an input and read-only; only {parameters[-1]} and local buffers may be written'
                           if root.id in inputs else f'{root.id} cannot be written')
                elif isinstance(target, ast.Attribute):
                    why = 'attributes cannot be assigned'
                elif isinstance(target, ast.Name):
                    why = f'{target.id} is reserved (an import, {entry}, a parameter or a helper); use another name'
                else:
                    why = (f'only names, tuples of names and subscripts of {parameters[-1]} or local buffers '
                           'may be assigned')
                return at(n, why + '.')
        return None
    if message.startswith('DSL helpers must have distinct, non-reserved names'):
        seen = set()
        for n in sorted((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n is not fn),
                        key=lambda n: n.lineno):
            if n.name in reserved or n.name in seen:
                return at(n, f'helper name {n.name} is ' + ('defined twice' if n.name in seen else
                             f'reserved (T, txl, mma_shared_layout, SMEMPool, {entry} and the parameters are)') + '.')
            seen.add(n.name)
        return None
    if message.startswith('Use @T.function or @txl.kernel') and fn:
        return at(fn, f'decorate {entry} with exactly one of @txl.kernel() or @T.function.')
    if message.startswith('Expected exactly') and fn:
        return at(fn, f'the entry must be def {signature}: exactly these parameters, in this order, with no '
                      'defaults, *args or **kwargs.')
    if message.startswith('Export one ') and len(entries) > 1:
        return at(entries[1], f'{entry} is defined more than once at module level; define it once.')
    return None


def registry_numsim(spec, func, normalized, inputs):
    """Run the task oracle's numsim_case() and assess the kernel's outputs with the oracle.

    Buffers are filled as the GPU worker fills them (task_worker.initial_state). Only output and
    inout buffers are read back; inputs are taken as unchanged (the GPU evaluation checks them).
    """
    import importlib
    import numpy as np
    from tirx_harness.numsim import Engine, transpile
    from task_worker import initial_state
    oracle = importlib.import_module(spec['oracle']['module'].removesuffix('.py'))
    case, values = oracle.numsim_case()
    expected = oracle.reference(values)
    before = initial_state(oracle, values, expected)
    names = [str(p.name) for p in func.params]
    buffers = [(name, role) for name, _, _, role in oracle.BUFFERS]
    for name, (buffer, _) in zip(names, buffers, strict=True):
        array = before[buffer]
        host = array.view('uint16') if str(array.dtype) == 'bfloat16' else array
        inputs[name] = np.ascontiguousarray(host).reshape(inputs[name].shape)
    written = [name for name, (_, role) in zip(names, buffers) if role != 'input']
    result = Engine().run(transpile(normalized), inputs, outputs=written)
    after = dict(before)
    for name, (buffer, role) in zip(names, buffers):
        if role != 'input':
            out = np.ascontiguousarray(np.asarray(result.outputs[name]))
            after[buffer] = out.view(before[buffer].dtype).reshape(before[buffer].shape)
    return {**oracle.assess(before, after, expected), 'case': case}


def check_registry_task(path, mode, spec):
    """The same checks for a registry task: its entry and buffers, and its oracle's NumSim case."""
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode}
    entry, parameters = spec['entry'], tuple(spec['parameters'])
    stage = 'source_contract'
    try:
        validate(source, entry=entry, parameters=parameters)
        stage = 'trace_error'
        func = load_kernel(path, entry=entry, parameters=parameters)
        import numpy as np
        import tirx_harness
        inputs = {str(param.name): np.zeros(static_shape(param, spec), dtype=storage_dtype(param.dtype))
                  for param in func.params}
        if mode in ('synccheck', 'racecheck', 'numsim'):
            stage = 'checker_execution'
            analysis_func, refolded = checked_loop_form(path, source, func, entry=entry, parameters=parameters)
            normalized, normalization = normalize_for_checks(analysis_func)
            normalization['verified_refolded_loops'] = refolded
        if mode in ('synccheck', 'racecheck'):
            report = getattr(tirx_harness, mode)(normalized, inputs).to_dict()
            report['analysis_normalization'] = normalization
        elif mode == 'numsim':
            report = {**registry_numsim(spec, func, normalized, inputs), 'analysis_normalization': normalization}
        else:
            stage = 'compile_error'
            report = dump_report(func)
        result = {**identity, 'report': report}
        return {**diagnostic(result), **result}
    except Exception as exc:
        return failure(identity, stage, exc, explain(source, entry, parameters, stage, exc))


def dump_report(func):
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from tirx_harness.dump_kernel import dump_module
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    executable = tvm.compile(tvm.IRModule({'main': func}), target=target)
    dump = dump_module(executable, ptx=True, sass=False, arch='sm_100a')
    for name in ('cuda', 'ptx'):
        Path('/workspace/kernel.' + name).write_text(str(getattr(dump, name)))
    return {'ok': dump.ok, 'errors': dump.errors,
            'cuda': '/workspace/kernel.cuda', 'ptx': '/workspace/kernel.ptx',
            'has_tcgen05_mma': 'tcgen05.mma' in str(dump.ptx)}


def failure(identity, stage, exc, message=None):
    # `message` only rewords the error (explain); the stage and failure kind come from exc as before.
    result = {**identity, 'stage': stage, 'failure_kind': 'checker_unsupported' if isinstance(exc, CheckerUnsupportedError) else stage,
              'error': (message or str(exc))[-4000:], 'traceback': traceback.format_exc()[-5000:]}
    # Native NumSim exposes unsupported semantics as a typed exception.
    from tirx_harness.numsim import UnsupportedTIRxError
    if isinstance(exc, UnsupportedTIRxError):
        result['failure_kind'] = 'checker_unsupported'
    return {**result, **diagnostic(result)}


def check(path, mode):
    if mode == 'probe':
        steps = {}
        for name in ('dump', 'synccheck', 'racecheck', 'numsim'):
            result = check(path, name)
            steps[name] = result
            if result['status'] != 'passed':
                break
        return {**{k: result[k] for k in ('status', 'stage', 'failure_kind', 'next_step')},
                'source_sha256': result['source_sha256'], 'tool': mode,
                'report': {'ok': all(x['status'] == 'passed' for x in steps.values()),
                           'steps': steps, 'scope': 'CPU compile/checker/numerical probe; no GPU evaluation'}}
    spec = registry_task()
    if spec is not None:
        return check_registry_task(path, mode, spec)
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode}
    stage = 'source_contract'
    try:
        attention = os.environ.get('TIRX_TASK') == 'attention'
        validate(source, entry='attention', parameters=('Q','K','V','O')) if attention else validate(source)
        stage = 'trace_error'
        func = load_kernel(path, entry='attention', parameters=('Q','K','V','O')) if attention else load_kernel(path)
        import numpy as np
        import tirx_harness
        inputs = {str(param.name): np.zeros(static_shape(param), dtype='uint16')
                  for param in func.params}
        if mode in ('synccheck', 'racecheck', 'numsim'):
            stage = 'checker_execution'
            analysis_func, refolded = checked_loop_form(path, source, func,
                entry='attention' if attention else 'gemm',
                parameters=('Q','K','V','O') if attention else ('A','B','C'))
            normalized, normalization = normalize_for_checks(analysis_func)
            normalization['verified_refolded_loops'] = refolded
        if mode in ('synccheck', 'racecheck'):
            stage = 'checker_execution'
            report = getattr(tirx_harness, mode)(normalized, inputs).to_dict()
            report['analysis_normalization'] = normalization
        elif mode == 'numsim':
            # One exact, asymmetric permutation case is an API/numerical probe,
            # not a substitute for the independent GPU case suite.
            import ml_dtypes
            stage = 'checker_execution'
            from tirx_harness.numsim import Engine, transpile
            names = [str(p.name) for p in func.params]
            if attention:
                from attention_reference import SIZE, DIM, reference, assess
                a = np.zeros((SIZE,DIM), dtype='float32')
                v = np.broadcast_to(np.arange(SIZE,dtype='float32')[:,None], (SIZE,DIM)).copy()
                values = (a,a,v,np.full((SIZE,DIM),np.nan))
                for name,value in zip(names,values,strict=True):
                    inputs[name] = np.ascontiguousarray(value.astype(ml_dtypes.bfloat16)).view('uint16').reshape(inputs[name].shape)
                result = Engine().run(transpile(normalized),inputs,outputs=[names[-1]])
                actual = np.asarray(result.outputs[names[-1]]).view(ml_dtypes.bfloat16).astype('float32').reshape(SIZE,DIM)
                report = {**assess(actual,reference(a,a,v)), 'case':'uniform_window_boundary',
                          'analysis_normalization':normalization}
            else:
                size = int(np.sqrt(inputs[names[0]].size))
                a = ((np.arange(size*size).reshape(size,size) % 31)-15).astype('float32') / 8
                b = np.eye(size, dtype='float32')[:, np.roll(np.arange(size), 7)]
                for name, value in zip(names, (a, b, np.full((size,size), np.nan)), strict=True):
                    inputs[name] = np.ascontiguousarray(value.astype(ml_dtypes.bfloat16)).view('uint16').reshape(inputs[name].shape)
                result = Engine().run(transpile(normalized), inputs, outputs=[names[2]])
                output = np.asarray(result.outputs[names[2]])
                actual = output.view(ml_dtypes.bfloat16).astype('float32').reshape(size,size)
                expected = a @ b.T
                mismatch = ~np.isfinite(actual) | (actual != expected)
                report = {'ok': bool(np.array_equal(actual, expected)),
                          'case': 'asymmetric_permutation', 'shape': [size]*3,
                          'finite_complete': bool(np.isfinite(actual).all()),
                          'analysis_normalization': normalization,
                          'failed_elements': int(mismatch.sum()),
                          'mismatch_examples': [{'index': [int(i), int(j)],
                              'actual': float(actual[i,j]) if np.isfinite(actual[i,j]) else str(actual[i,j]),
                              'expected': float(expected[i,j])} for i,j in np.argwhere(mismatch)[:5]],
                          'max_abs_error': float(np.nanmax(np.abs(actual - expected)))}
        else:
            stage = 'compile_error'
            report = dump_report(func)
        result = {**identity, 'report': report}
        return {**diagnostic(result), **result}
    except Exception as exc:
        entry, parameters = (('attention', ('Q', 'K', 'V', 'O')) if os.environ.get('TIRX_TASK') == 'attention'
                             else ('gemm', ('A', 'B', 'C')))
        return failure(identity, stage, exc, explain(source, entry, parameters, stage, exc))


# A kernel whose threads all write every output can make the checkers return hundreds of thousands
# of findings (and other huge lists or strings); serializing them exhausted the gate's memory and its
# output limit. Results are bounded by construction before anything is serialized. The verdict and
# the other identity/status fields are never altered.
LIST_KEPT = 50
STRING_KEPT = 4096
KEYS_KEPT = 200
FALLBACK_FINDINGS = 5
PROTECTED = ('verdict', 'ok', 'failure_kind', 'status', 'stage', 'source_sha256', 'tool')


def _string(text, keep):
    if len(text) <= keep:
        return text
    head = keep // 3
    return (f'{text[:head]}\n... [{len(text) - keep} characters truncated] ...\n'
            f'{text[len(text) - (keep - head):]}')


def _bound(value, keep=STRING_KEPT, items=LIST_KEPT, depth=0):
    if isinstance(value, str):
        return _string(value, keep)
    if depth > 16:
        return '[nested value truncated]'
    if isinstance(value, (list, tuple)):
        return [_bound(v, keep, items, depth + 1) for v in value[:items]]
    if isinstance(value, dict):
        # Short status fields are copied verbatim (a verdict is never altered); anything else is bounded.
        out = {k: value[k] for k in PROTECTED if k in value and (
            value[k] is None or isinstance(value[k], (bool, int, float))
            or (isinstance(value[k], str) and len(value[k]) <= 1024))}
        for index, (key, item) in enumerate(value.items()):
            if index >= KEYS_KEPT:
                out['keys_total'] = len(value)
                break
            if key in out:
                continue
            out[key] = _bound(item, keep, items, depth + 1)
            if isinstance(item, (list, tuple)) and (key == 'findings' or len(item) > items):
                # Bounding twice keeps the original count.
                earlier = value.get(f'{key}_total')
                total = max(len(item), earlier if isinstance(earlier, int) else 0)
                out[f'{key}_total'] = total
                out[f'{key}_truncated'] = total > min(len(item), items)
        return out
    return value


def _size(value):
    return len(json.dumps(value, separators=(',', ':'), default=str).encode())


def bound_result(result, budget):
    """A result whose compact JSON is at most `budget` bytes; same verdict and status fields.

    Lists keep their first LIST_KEPT entries (checker order) with <field>_total, strings keep
    STRING_KEPT characters around a marker. Over budget, only the identity, status, verdict,
    counts and the first FALLBACK_FINDINGS findings remain.
    """
    bounded = _bound(result)
    if _size(bounded) <= budget:
        return bounded

    def fallback(report, keep, findings):
        if not isinstance(report, dict):
            return _bound(report, keep, 10)
        out = {k: report[k] for k in PROTECTED if k in report and not isinstance(report[k], (dict, list))}
        for key, item in report.items():
            if key.endswith(('_total', '_truncated')) and not isinstance(item, (dict, list, str)):
                out[key] = item
        if isinstance(report.get('findings'), list):
            out['findings'] = [_bound(f, keep, 10) for f in report['findings'][:findings]]
        if isinstance(report.get('steps'), dict):
            out['steps'] = {name: fallback(step, keep, findings) for name, step in report['steps'].items()}
        loops = (report.get('analysis_normalization') or {}).get('verified_refolded_loops') \
            if isinstance(report.get('analysis_normalization'), dict) else None
        if loops is not None:
            out['analysis_normalization'] = {'verified_refolded_loops': loops}
        out['bounded'] = f'over {budget} bytes: only status, counts and the first findings are kept'
        return out

    for keep, findings in ((512, FALLBACK_FINDINGS), (128, FALLBACK_FINDINGS), (64, 0)):
        small = {k: bounded[k] for k in PROTECTED if k in bounded and not isinstance(bounded[k], (dict, list))}
        for key in ('next_step', 'error'):
            if isinstance(bounded.get(key), str):
                small[key] = _string(bounded[key], keep * 2)
        small['report'] = fallback(bounded.get('report'), keep, findings) if 'report' in bounded else None
        if small['report'] is None:
            del small['report']
        if isinstance(bounded.get('compile_diagnostic'), dict):
            small['compile_diagnostic'] = _bound(bounded['compile_diagnostic'], keep, 10)
        if _size(small) <= budget:
            return small
    return {k: bounded[k] for k in PROTECTED if k in bounded and not isinstance(bounded[k], (dict, list))}


# The model's tool output shares the 16,000-byte capture of a sandbox command with its stderr.
PRINTED_BUDGET = 12_000
SAVED_BUDGET = 1_000_000


def main(argv=None, workspace=Path('/workspace'), stdout=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['probe', 'synccheck', 'racecheck', 'dump', 'numsim'])
    parser.add_argument('path', nargs='?', default='/workspace/kernel.py')
    options = parser.parse_args(argv)
    result = check(options.path, options.mode)
    report = result.get('report', {})
    failed = 'error' in result or (report.get('verdict', 'clean') != 'clean') or report.get('ok') is False
    # Saved reports keep up to 50 findings and bounded strings; the printed result fits the tool output.
    result = bound_result(result, SAVED_BUDGET)
    artifact = str(workspace / (options.mode + '-report.json'))
    serialized = json.dumps(result, separators=(',', ':'), default=str)
    Path(artifact).write_text(serialized)
    history = workspace / 'harness-reports'
    history.mkdir(exist_ok=True)
    archived = history / (options.mode + '-' + result['source_sha256'] + '.json')
    archived.write_text(serialized)
    if 'report' in result and options.mode in ('synccheck', 'racecheck'):
        result['report'] = {k: result['report'][k] for k in ('verdict', 'findings', 'findings_total', 'findings_truncated',
                                                              'summary', 'analysis_normalization') if k in result['report']}
    printed = bound_result(result, PRINTED_BUDGET - 400)
    printed['full_report'] = artifact
    printed['archived_report'] = str(archived)
    print(json.dumps(printed, separators=(',', ':'), default=str), file=stdout)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
