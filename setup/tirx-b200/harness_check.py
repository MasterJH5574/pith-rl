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
import warnings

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
    return {'status': 'passed' if kind is None else ('unsupported' if kind == 'checker_unsupported' else 'failed'),
            'stage': result.get('stage', result['tool']), 'failure_kind': kind}


# A fact the checker's own text does not state, added to the result the model's command prints
# (main); the CPU gate's results are unchanged.
INCOMPLETE = ('Incomplete CPU analysis is not evidence of a defect in the kernel; evaluate runs the GPU tests only '
              'after both CPU checks are clean.')


def with_facts(result):
    """The result with INCOMPLETE appended to the error (or the report summary) of every failed or
    unsupported step whose analysis did not finish."""
    report = result.get('report')
    if isinstance(report, dict) and isinstance(report.get('steps'), dict):
        report['steps'] = {name: with_facts(step) for name, step in report['steps'].items()}
    if result.get('failure_kind') in ('checker_unsupported', 'checker_execution'):
        if isinstance(result.get('error'), str):
            result['error'] = result['error'].rstrip() + '\n' + INCOMPLETE
        elif isinstance(report, dict) and isinstance(report.get('summary'), str):
            report['summary'] = report['summary'] + '. ' + INCOMPLETE
        elif result.get('tool') != 'probe':
            result['error'] = INCOMPLETE
    return result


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
        task = f'; the task spec gives it the static shape {want}' if want else ''
        raise ValueError(f'Parameter {name} has a symbolic size in dimension{"s" if len(symbolic) > 1 else ""} '
                         f'{", ".join(symbolic) or "?"} (declared shape {declared}, ? = symbolic){task}. '
                         'The checkers allocate each parameter at its declared shape, so parameter shapes '
                         'must be literal sizes.') from exc


# Plain-language source_contract messages. explain() changes only the error text of a failed check:
# the stage, failure kind and status still come from the contract's exception, and a message it does
# not recognize (or cannot locate) is returned unchanged. The contract files themselves live in the
# image; their messages say "gemm" on every task and name no line, so this adds the task's entry,
# the line and the rule.
FACTORY_MESSAGES = ('Export ', 'Factory ', 'Unsupported factory', 'Cannot shadow DSL imports',
                    'Cannot mutate or rebind DSL imports', 'Only function pointer annotations',
                    'Tensor-map host encoding', 'Only native tensor-map')


def explain(source, entry, parameters, stage, exc, path=None):
    """The error text of a failed check: for a source_contract failure, the contract's rule with the
    offending line and this task's entry; for a trace failure raised from the kernel file, its line
    and, for the DSL errors below, the rule; otherwise (or when unrecognized) the original message."""
    message = str(exc)
    try:
        if stage == 'source_contract':
            if isinstance(exc, SyntaxError):
                return explain_syntax(source, exc) or message
            return explain_contract(source, entry, tuple(parameters), message) or message
        if stage == 'trace_error' and path is not None:
            return explain_trace(source, exc, path) or message
    except Exception:
        pass
    return message


def explain_syntax(source, exc):
    """A parse failure caused by a Python keyword written as an attribute name (`txl.ptx.and.b32`):
    the line, the keyword and how the PTX namespaces spell such names. None for other syntax errors."""
    import io
    import keyword
    import tokenize
    lines = source.splitlines()

    def keyword_attribute(text):
        try:
            tokens = [t for t in tokenize.generate_tokens(io.StringIO(text + '\n').readline)
                      if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT)]
        except (tokenize.TokenError, SyntaxError):
            return None
        for before, token in zip(tokens, tokens[1:]):
            if before.type == tokenize.OP and before.string == '.' and keyword.iskeyword(token.string):
                return token.string
        return None

    order = list(range(len(lines)))
    if exc.lineno and 0 < exc.lineno <= len(lines):
        order.remove(exc.lineno - 1)
        order.insert(0, exc.lineno - 1)
    for index in order:
        word = keyword_attribute(lines[index])
        if word:
            return (f'line {index + 1}: `{lines[index].strip()[:160]}`: `{word}` is a Python keyword, so `.{word}` '
                    'cannot be an attribute name and the file does not parse. In txl.ptx and T.ptx, a part of a '
                    f'PTX name that is a Python keyword is written with a trailing underscore (`.{word}_`); the '
                    'subscript form txl.ptx["<family>.<modifiers>"] takes the parts as one dotted string, '
                    'keywords as written.')
    return None


# Rules behind DSL errors that name no kernel line (explain_trace), each matched on the error text
# (a key, or every key of a tuple, is a substring of it; a key starting with ^ begins it).
TRACE_RULES = (
    ("'Var' object does not support item assignment",
     'the indexed object is a TIRx Var (txl tensors from txl.alloc_* and txl scalars are bound to Vars), and '
     'a Var does not support Python item assignment (x[i] = ...). Element writes in txl are calls '
     '(txl.assign for an element of a local tensor, PTX store instructions for global or shared memory).'),
    ('txl.assign destination must be a local scalar element',
     'txl.assign stores into one element of a tensor in local scope (txl.alloc_local); this destination is '
     'an element of a tensor in another scope.'),
    ('txl.assign destination must be a writable scalar',
     'txl.assign stores into one element of a tensor in local scope (txl.alloc_local); this destination is '
     'not a tensor element.'),
    ('stmt within If frame should be either in ThenFrame or ElseFrame',
     'inside `with txl.if_(cond):` (or T.If), statements must be inside its `with txl.then_():` or '
     '`with txl.else_():` frame; this line emits a statement directly in the if_ frame.'),
    ("'ForFrame' object is not iterable",
     'txl.serial(...) (like the other loop builders, such as T.serial) returns a loop frame for a `with` '
     'statement, not an iterable: `with txl.serial(n) as i:` emits a runtime loop. A Python '
     '`for i in range(n):` runs while the kernel is traced and repeats its body n times.'),
    ('^kernel() takes 0 positional arguments but 1 was given',
     'txl.kernel takes only keyword options and returns the decorator, so the entry is decorated with '
     '`@txl.kernel()`, with parentheses.'),
    ('needs an annotation',
     'every parameter of a @txl.kernel entry is annotated with its type, which defines the entry ABI: '
     '`name: txl.Tensor(shape, dtype)` for a buffer (shape a tuple of sizes, dtype a string such as '
     '"float32"), or txl.Ptr(...) or a scalar type.'),
    ('does not support subscript',
     '`x[...]` reads an element of a tensor; the subscripted value here is a scalar expression (its type '
     'is a primitive type such as int32 or float32), which has no elements to index.'),
    ('Expected an IR type or primitive dtype',
     'this argument is a type: a dtype string such as "float32" or a type such as txl.float32; the value '
     'passed is not a type.'),
    (('Cannot convert from type', 'ir.Location'),
     'the call received more positional arguments than the operation takes, and the extra one reached its '
     'trailing source-location parameter (loc); check the parameters of the called operation.'),
    ('void sentinel type',
     'an argument is the result of a call that produces no value: an instruction such as txl.ptx.* writes '
     'its destination operand and returns nothing. Pass a value (e.g. the destination after the '
     'instruction) instead.'),
    ('ir.Call[ty=ir.MissingType]',
     'an argument is the result of a call that produces no value: an instruction such as txl.ptx.* writes '
     'its destination operand and returns nothing. Pass a value (e.g. the destination after the '
     'instruction) instead.'),
)
# A logical operation (txl.and_/or_/not_, T.And/Or/Not) on a non-boolean operand fails a native
# kDLBool type check whose text names neither the operation nor the operand.
BOOL_CHECK = 'MatchesCode(DLDataTypeCode::kDLBool)'
LOGICAL_RULE = ('txl.and_, txl.or_ and txl.not_ (T.And, T.Or, T.Not) are logical operations, and their scalar '
                'operands must be booleans such as comparisons; bitwise operations on integers are '
                'txl.bitwise_and, txl.bitwise_or, txl.bitwise_xor and txl.bitwise_not.')
BOOL_RULE = 'an operand of this operation must be a boolean (a comparison or condition), and it is not.'
LOW_LEVEL_IR_RULE = ('Rule: a txl kernel may not read or write a tensor in global or shared memory by element '
                     'indexing (the buffer_load / buffer_store above); element reads and writes apply to local '
                     'tensors, and .ptr_to([...]) of a global or shared tensor is an address, not a read.')


def kernel_frames(exc, path):
    """[(line, source text)] of the traceback frames of exc that run in the kernel file, innermost last."""
    target = os.path.realpath(str(path))
    frames = traceback.extract_tb(exc.__traceback__)
    return [(f.lineno, (f.line or '').strip()) for f in frames
            if f.filename and os.path.realpath(f.filename) == target and f.lineno]


def explain_trace(source, exc, path):
    """A trace failure with the kernel line that raised it and, for the DSL errors in TRACE_RULES, the
    rule; a low-level IR contract failure with the kernel lines of its violations. None otherwise."""
    message = str(exc)
    lines = source.splitlines()

    def code(line):
        return lines[line - 1].strip()[:160] if 0 < line <= len(lines) else ''

    if type(exc).__name__ == 'LowLevelIRContractError':
        try:
            located = low_level_ir_lines(exc, path)
        except Exception:
            located = []
        where = ''
        if located:
            where = 'Kernel lines of the violations: ' + '; '.join(
                f'line {line}: `{code(line)}` ({kind}, scope={scope})' for line, kind, scope in located[:10]) + '.\n'
        return f'{message}\n{where}{LOW_LEVEL_IR_RULE}'
    frames = kernel_frames(exc, path)
    if not frames or re.search(r'\bline \d+|kernel\.py:\d+', message):
        return None
    line = frames[-1][0]
    rule = trace_rule(exc, message)
    try:
        hint = suggestion(exc, message, code(line), path)
    except Exception:
        hint = None
    return (f'line {line}: `{code(line)}`: {message}' + (f'\n{hint}' if hint else '')
            + (f'\nRule: {rule}' if rule else ''))


def trace_rule(exc, message):
    """The rule behind a DSL error (TRACE_RULES, or the logical-operation kDLBool check), or None."""
    for key, text in TRACE_RULES:
        if all(message.startswith(k[1:]) if k.startswith('^') else k in message
               for k in (key if isinstance(key, tuple) else (key,))):
            return text
    if BOOL_CHECK in message:
        # The native frames name the IR node whose constructor checked the operand.
        names = ' '.join(f.name or '' for f in traceback.extract_tb(exc.__traceback__))
        return LOGICAL_RULE if re.search(r'::(And|Or|Not)::(And|Or|Not)\b', names) else BOOL_RULE
    return None


# Did-you-mean for an unknown DSL name: close names (difflib) from the namespace the kernel line used,
# and the same name where it exists in another DSL namespace of the kernel (txl, T and their .cuda),
# both read from the live objects, so only names the sandbox's API has are suggested.
SUGGESTIONS_KEPT = 3
NAMESPACE_MODULES = {'tirx_kernels.tirx_lite', 'tvm_tirx.script.tirx'}


def kernel_namespace(exc, path):
    """(locals, globals) of the innermost traceback frame running in the kernel file, or None."""
    target = os.path.realpath(str(path))
    found = None
    tb = exc.__traceback__
    while tb is not None:
        if os.path.realpath(tb.tb_frame.f_code.co_filename) == target:
            found = (tb.tb_frame.f_locals, tb.tb_frame.f_globals)
        tb = tb.tb_next
    return found


def resolve(dotted, namespace):
    """The object a dotted name (`txl.cuda`) denotes in a kernel frame, or None."""
    local, global_ = namespace
    head, *rest = dotted.split('.')
    if head in local:
        value = local[head]
    elif head in global_:
        value = global_[head]
    else:
        return None
    for part in rest:
        value = getattr(value, part)
    return value


def public_names(value):
    """The public attribute names of a DSL object. txl forwards names it does not define to the T
    namespace (tirx_lite.__getattr__), so its names include T's that it resolves."""
    names = set(dir(value))
    if getattr(value, '__name__', None) == 'tirx_kernels.tirx_lite':
        try:
            import tvm_tirx.script.tirx as T
            names |= set(dir(T))
        except ImportError:
            pass
    return sorted(n for n in names if not n.startswith('_'))


def has_public(value, name):
    try:
        getattr(value, name)
        return True
    except Exception:
        return False


def suggestion(exc, message, code, path):
    """'Did you mean: ...?' for an unknown attribute, PTX family or keyword argument used on this line;
    None when no existing name is close."""
    import difflib
    family = re.match(r"'(\w+)' is not a ptx instruction; known families: ([\w, ]+)", message)
    if family:
        spelled = re.search(r'([\w.]+)\.' + re.escape(family[1]) + r'\b', code)
        prefix = spelled[1] + '.' if spelled else ''
        close = difflib.get_close_matches(family[1], [f.strip() for f in family[2].split(',')],
                                          n=SUGGESTIONS_KEPT, cutoff=0.6)
        return close and 'Did you mean: ' + ', '.join(f'`{prefix}{c}`' for c in close) + '?'
    namespace = kernel_namespace(exc, path)
    if namespace is None:
        return None
    keyword = re.search(r"(\w+)(?:\.__init__)?\(\) got an unexpected keyword argument '(\w+)'", message)
    if keyword:
        import inspect
        call = re.search(r'([\w.]*\b' + re.escape(keyword[1]) + r')\s*\(', code)
        if not call:
            return None
        parameters = [p.name for p in inspect.signature(resolve(call[1], namespace)).parameters.values()
                      if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.name != 'self']
        close = difflib.get_close_matches(keyword[2], parameters, n=SUGGESTIONS_KEPT, cutoff=0.6)
        return (f'{call[1]} accepts the keyword arguments: {", ".join(parameters)}.'
                + (' Did you mean: ' + ', '.join(f'`{c}`' for c in close) + '?' if close else ''))
    missing = re.search(r"has no attribute '(\w+)'", message)
    if not missing or missing[1].startswith('_'):
        return None
    name = missing[1]
    spelled = re.search(r'((?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*)\s*\.\s*' + re.escape(name) + r'\b', code)
    if not spelled:
        return None
    prefix = spelled[1]
    value = resolve(prefix, namespace)
    if value is None:
        return None
    found = [f'{prefix}.{c}' for c in difflib.get_close_matches(name, public_names(value), n=SUGGESTIONS_KEPT,
                                                                cutoff=0.6) if has_public(value, c)]
    local, global_ = namespace
    roots = [(key, item) for key, item in global_.items()
             if getattr(item, '__name__', None) in NAMESPACE_MODULES and not key.startswith('_')]
    for key, root in roots:
        for spelling, other in ((key, root), (f'{key}.cuda', getattr(root, 'cuda', None))):
            if other is not None and other is not value and spelling != prefix and has_public(other, name):
                found.append(f'{spelling}.{name}')
    found = list(dict.fromkeys(found))[:SUGGESTIONS_KEPT + 2]
    return found and 'Did you mean: ' + ', '.join(f'`{f}`' for f in found) + '?'


def low_level_ir_lines(exc, path):
    """[(line, kind, scope)] in the kernel file for each statement that holds a low-level IR contract
    violation (a global/shared TensorLoad that is not an address_of operand, or such a TensorStore).
    The contract's report carries a span only for stores, so the checked Function is read back from
    the raising frame and each load is attributed to its innermost enclosing statement with a span."""
    import tvm_tirx
    from tvm_ffi import structural_visit
    value = None
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_name in ('check_low_level_ir', 'inspect_low_level_ir'):
            value = tb.tb_frame.f_locals.get('value', value)
        tb = tb.tb_next
    functions = [value] if isinstance(value, tvm_tirx.tirx.Function) else (
        list(value.functions.values()) if isinstance(value, tvm_tirx.IRModule) else [])
    target = os.path.realpath(str(path))

    def forbidden(scope):
        return any(scope == root or scope.startswith(root + '.') for root in ('global', 'shared'))

    def line_of(node):
        span = getattr(node, 'loc', None)
        name = getattr(getattr(span, 'source_name', None), 'name', None)
        line = getattr(span, 'start_line', None)
        if name and line and os.path.realpath(str(name)) == target:
            return int(line)
        return None

    found, stack = [], []

    def record(line, kind, scope):
        if line and (line, kind, scope) not in found:
            found.append((line, kind, scope))

    def visit_store(op, visitor):
        line = line_of(op) or (stack[-1] if stack else None)
        scope = str(op.dest.scope())
        if forbidden(scope):
            record(line, 'buffer_store', scope)
        stack.append(line)
        visitor.default_visit(op)
        stack.pop()

    def visit_load(op, visitor):
        scope = str(op.source.scope())
        if forbidden(scope):
            record(stack[-1] if stack else None, 'buffer_load', scope)
        for index in op.indices:
            visitor.visit(index)

    def visit_call(op, visitor):
        if getattr(op.op, 'name', None) == 'tirx.address_of' and len(op.args) == 1 and isinstance(
                op.args[0], tvm_tirx.ir.TensorLoad):
            for index in op.args[0].indices:
                visitor.visit(index)
            return
        visitor.default_visit(op)

    def visit_stmt(op, visitor):
        stack.append(line_of(op) or (stack[-1] if stack else None))
        visitor.default_visit(op)
        stack.pop()

    for function in functions:
        structural_visit(function.body, [(tvm_tirx.ir.TensorStore, visit_store), (tvm_tirx.ir.TensorLoad, visit_load),
                                         (tvm_tirx.ir.Call, visit_call), (tvm_tirx.ir.Stmt, visit_stmt)])
    return found


# The contract stops at its first violation. To name every violation, the statement or expression
# behind each located message is neutralized in a copy of the source (same line numbers) and the
# contract runs again, until it passes, a message cannot be located or neutralized, or it names a
# line already reported. At most CONTRACT_VIOLATIONS_KEPT are listed.
CONTRACT_VIOLATIONS_KEPT = 10


def explain_contract(source, entry, parameters, message):
    """The contract's failure reworded (explain_violation), followed by every further violation the
    contract finds once the earlier ones are neutralized, one per line, sorted by line; None when the
    first message is not recognized."""
    display = source.splitlines()
    located = []
    text = explain_violation(source, entry, parameters, message, located=located)
    if text is None:
        return None
    found, done, current = [(located[-1].lineno if located else 0, text)], set(), source
    more = False
    if sum(isinstance(n, ast.FunctionDef) and n.name == entry for n in ast.parse(source).body) != 1:
        return text  # checked as a native factory export, or the entry is defined twice
    while located:
        node = located[-1]
        if isinstance(node, ast.FunctionDef) and not message.startswith('Use @T.function or @txl.kernel'):
            break  # the entry's signature: nothing to neutralize on its lines
        current, span = neutralize(current, node, entry)
        if current is None:
            break
        done |= span
        try:
            validate(current, entry=entry, parameters=parameters)
            break
        except SyntaxError:
            break
        except Exception as exc:
            located, message = [], str(exc)
            try:
                text = explain_violation(current, entry, parameters, message, display=display, located=located)
            except Exception:
                text = None
            if text is None or not located or located[-1].lineno in done or text in (t for _, t in found):
                break
            if len(found) == CONTRACT_VIOLATIONS_KEPT:
                more = True
                break
            found.append((located[-1].lineno, text))
    if len(found) == 1:
        return found[0][1]
    return ('\n'.join(t for _, t in sorted(found, key=lambda f: f[0]))
            + (f'\nOnly the first {CONTRACT_VIOLATIONS_KEPT} source-contract violations are listed.' if more else ''))


def neutralize(source, node, entry):
    """(source with the construct at `node` replaced by an inert one on the same lines, the replaced line
    numbers), or (None, None) when it cannot be replaced that way. A module-level statement becomes a
    string, a statement in a function `pass`, a compound statement's header `if 0:`, a decorator a blank
    line (the entry's decorators `@txl.kernel()`), an argument or name a fresh name, another expression
    `(0)` (the whole call when it is a call's function)."""
    tree = ast.parse(source)
    lines = source.splitlines()
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    # The nodes of the copy: `node` belongs to the tree explain_violation parsed from the same text.
    match = next((n for n in ast.walk(tree) if type(n) is type(node) and getattr(n, 'lineno', None) == node.lineno
                  and getattr(n, 'col_offset', None) == node.col_offset
                  and getattr(n, 'end_col_offset', None) == getattr(node, 'end_col_offset', None)), None)
    if match is None:
        return None, None
    node = match
    parent = parents.get(node)
    if isinstance(parent, ast.Call) and parent.func is node:
        node, parent = parent, parents.get(parent)
    first, last = node.lineno, getattr(node, 'end_lineno', node.lineno) or node.lineno

    def clean(before, after):
        return not before.strip() and (not after.strip() or after.strip().startswith('#'))

    def blank(start, stop, head):
        for i in range(start, stop + 1):
            lines[i - 1] = ''
        lines[start - 1] = head
        return '\n'.join(lines) + '\n', set(range(start, stop + 1))

    indent = lines[first - 1][:len(lines[first - 1]) - len(lines[first - 1].lstrip())]
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if isinstance(node, ast.FunctionDef):
        # Only the entry's decorators can be put right in place: `@txl.kernel()` on the first decorator
        # line, or on the blank line above an undecorated def.
        if len(entries) != 1 or node is not entries[0]:
            return None, None
        if node.decorator_list:
            start = node.decorator_list[0].lineno
            return blank(start, node.lineno - 1, indent + '@txl.kernel()')
        if node.lineno > 1 and not lines[node.lineno - 2].strip():
            return blank(node.lineno - 1, node.lineno - 1, indent + '@txl.kernel()')
        return None, None
    if isinstance(node, ast.expr) and isinstance(parent, ast.FunctionDef) and node in parent.decorator_list:
        before, after = lines[first - 1][:node.col_offset - 1], lines[last - 1][node.end_col_offset:]
        return blank(first, last, '') if clean(before, after) else (None, None)
    if isinstance(node, ast.stmt):
        before, after = lines[first - 1][:node.col_offset], lines[last - 1][node.end_col_offset:]
        if not clean(before, after):
            return None, None
        if node in tree.body:
            return blank(first, last, indent + "''")
        body = getattr(node, 'body', None)
        if isinstance(body, list) and body:
            if body[0].lineno <= first:
                return None, None
            return blank(first, body[0].lineno - 1, indent + 'if 0:')
        return blank(first, last, indent + 'pass')
    if isinstance(node, (ast.arg, ast.Name)) and first == last:
        name = node.arg if isinstance(node, ast.arg) else node.id
        start = node.col_offset
        text = lines[first - 1]
        if text[start:start + len(name)] != name:
            return None, None
        lines[first - 1] = text[:start] + f'neutral{first}' + text[start + len(name):]
        return '\n'.join(lines) + '\n', {first}
    if isinstance(node, ast.expr):
        head, tail = lines[first - 1][:node.col_offset], lines[last - 1][node.end_col_offset:]
        for i in range(first, last + 1):
            lines[i - 1] = ''
        lines[first - 1] = head + ('(0' if last > first else '(0)')
        if last > first:
            lines[last - 1] = ')' + tail
        else:
            lines[first - 1] += tail
        return '\n'.join(lines) + '\n', set(range(first, last + 1))
    return None, None


def explain_violation(source, entry, parameters, message, display=None, located=None):
    """One contract message reworded with its line and rule, or None. `display` holds the lines to
    quote (the original file's, when `source` has earlier violations neutralized); the node the
    message names is appended to `located`."""
    import re
    from exploration_contract import FORBIDDEN, IMPORTS, METHODS
    tree = ast.parse(source)
    lines = display or source.splitlines()
    signature = f"{entry}({', '.join(parameters)})"
    imports = '; '.join(sorted(IMPORTS))
    calls = ('T.* and txl.* calls (txl.ptx.* included), helpers defined in this file, '
             'range/min/max/int/float/len, and the methods .' + ', .'.join(sorted(METHODS)))

    def at(node, text):
        if located is not None:
            located.append(node)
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
                f'{detail}.')
    if message.startswith('malformed node or string'):
        for n in tree.body:
            if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
                try:
                    ast.literal_eval(n.value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    return at(n, 'a module-level constant must be a literal (a number, string, or tuple/list '
                                 f'of literals), not an expression. Expressions are allowed inside {entry} and '
                                 'helpers.')
        return None
    if message.startswith('Only documented imports, literal constants'):
        for n in tree.body:
            if (isinstance(n, ast.FunctionDef)
                    or isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
                    or isinstance(n, (ast.Import, ast.ImportFrom)) and ast.unparse(n) in IMPORTS
                    or isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets)):
                continue
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                return at(n, f'this import is not allowed. The only allowed imports are: {imports}. Helper '
                             'functions must be defined in this file.')
            return at(n, f'not allowed at module level. Module level may hold only the allowed imports, '
                         f'docstrings, NAME = literal constants, the decorated {entry} and undecorated helper '
                         'functions; host code (dispatch, checks, globals) is not supported.')
        return None
    if message.startswith('Only the gemm entry may be decorated'):
        node = first(lambda n: isinstance(n, ast.FunctionDef) and n is not fn and n.decorator_list)
        return node and at(node.decorator_list[0], f'helper {node.name} is decorated; only {entry} may be '
                           f'decorated. Helpers are plain Python functions that run while {entry} is traced.')
    match = re.match(r'Unsupported authoring call: (.+)$', message)
    if match:
        name = match.group(1)
        node = first(lambda n: isinstance(n, ast.Call) and ast.unparse(n.func) == name)
        return node and at(node, f'call {name}(...) is not allowed. Allowed: {calls}.')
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
        return node and at(node, f'{kind} is not supported in kernel source.')
    if message.startswith('Imports must be module-level'):
        node = first(lambda n: isinstance(n, (ast.Import, ast.ImportFrom)) and n not in tree.body)
        return node and at(node, f'imports must be at module level and one of: {imports}.')
    if message.startswith('Cannot shadow an import, entry or helper'):
        node = first(lambda n: isinstance(n, ast.arg) and n.arg in (reserved | helpers) - set(parameters))
        return node and at(node, f'argument {node.arg} reuses a reserved name (an import, {entry} or a helper).')
    if message.startswith('Cannot rebind a protected name in a loop'):
        node = first(lambda n: isinstance(n, (ast.For, ast.comprehension)) and any(
            isinstance(t, ast.Name) and t.id in reserved | helpers for t in ast.walk(n.target)))
        if node is not None and isinstance(node, ast.comprehension):
            node = node.target
        return node and at(node, f'a loop variable reuses a reserved name (an import, {entry}, a parameter of '
                           f'{signature} or a helper).')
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
                    why = f'{target.id} is reserved (an import, {entry}, a parameter or a helper)'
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
        found = ', '.join('@' + ast.unparse(d) for d in fn.decorator_list) or 'none'
        return at(fn, f'{entry} must be decorated with exactly one of @txl.kernel() or @T.function '
                      f'(found: {found}).')
    if message.startswith('Expected exactly') and fn:
        return at(fn, f'the entry must be def {signature}: exactly these parameters, in this order, with no '
                      'defaults, *args or **kwargs.')
    if message.startswith('Export one ') and len(entries) > 1:
        return at(entries[1], f'{entry} is defined more than once at module level.')
    return None


# Where a NumSim result fails. The oracle's assess() judges whole buffers and states only counts, so
# the first failing elements are found by bisection with assess() itself: a buffer that holds the
# kernel's values at some positions and a passing reference's elsewhere fails exactly when one of
# those positions fails (for the oracles' element- and block-wise tolerances). Only positions whose
# bits differ from the reference are searched. The report gains `mismatch_examples`: each element's
# buffer, index in the buffer's shape, the kernel's value and the reference's value, which the
# existing max_abs_error and failed counts already bound. Bounded in time; omitted when the reference
# is unavailable or does not pass.
MISMATCH_EXAMPLES = 5
LOCATE_SECONDS = 30
# Localization is skipped when less CPU time than this remains under the sandbox's RLIMIT_CPU.
LOCATE_CPU_RESERVE = 120


def cpu_seconds_left():
    """Seconds of CPU time this process may still use under RLIMIT_CPU, or None when unlimited."""
    import resource
    soft, _ = resource.getrlimit(resource.RLIMIT_CPU)
    if soft == resource.RLIM_INFINITY:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return soft - usage.ru_utime - usage.ru_stime


def element(value):
    """A JSON value for one buffer element (non-finite floats as text)."""
    import numpy as np
    value = np.asarray(value)
    if value.dtype.kind in 'iub':
        return int(value)
    value = float(value.astype('float64'))
    return value if np.isfinite(value) else str(value)


def first_failures(buffers, fails, deadline):
    """[(buffer, flat index)] of up to MISMATCH_EXAMPLES failing elements, in buffer and index order.
    `buffers` is [(name, flat indices that may fail)]; fails(name, indices) says whether the kernel's
    values at those indices alone fail."""
    import time
    found = []

    def search(name, candidates):
        # candidates fail together; keep the leftmost failing ones
        if len(found) >= MISMATCH_EXAMPLES or time.monotonic() > deadline:
            return
        if len(candidates) == 1:
            found.append((name, int(candidates[0])))
            return
        half = len(candidates) // 2
        left = fails(name, candidates[:half])
        if left:
            search(name, candidates[:half])
        if len(found) < MISMATCH_EXAMPLES and time.monotonic() <= deadline and fails(name, candidates[half:]):
            search(name, candidates[half:])

    for name, candidates in buffers:
        if len(candidates) and len(found) < MISMATCH_EXAMPLES and fails(name, candidates):
            search(name, candidates)
    return found


def differing(actual, expected):
    """Flat indices where two arrays of one dtype differ bitwise."""
    import numpy as np
    width = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[actual.dtype.itemsize]
    return np.flatnonzero(np.ascontiguousarray(actual).reshape(-1).view(width)
                          != np.ascontiguousarray(expected).reshape(-1).view(width))


def locate_registry_mismatches(oracle, before, after, expected):
    """mismatch_examples for a failed registry NumSim case, or None (see first_failures)."""
    import time
    import numpy as np
    from task_worker import from_torch, to_torch
    left = cpu_seconds_left()
    if left is not None and left < LOCATE_CPU_RESERVE:
        return None
    start = time.monotonic()
    dtypes = {name: dtype for name, _, dtype, _ in oracle.BUFFERS}
    names = [name for name, *_ in oracle.BUFFERS]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        tensors = [to_torch(before[name], 'cpu') for name in names]
        reference = {**before, **{name: from_torch(value, dtypes[name])
                                  for name, value in oracle.torch_reference(*tensors).items()}}
        if not oracle.assess(before, reference, expected)['ok']:
            return None
    written = [name for name, _, _, role in oracle.BUFFERS if role != 'input']
    flat = {name: np.ascontiguousarray(reference[name]).reshape(-1).copy() for name in written}
    got = {name: np.ascontiguousarray(after[name]).reshape(-1) for name in written}

    def fails(name, indices):
        mixed = flat[name]
        mixed[indices] = got[name][indices]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                state = {**reference, name: mixed.reshape(reference[name].shape)}
                return not oracle.assess(before, state, expected)['ok']
        finally:
            mixed[indices] = np.ascontiguousarray(reference[name]).reshape(-1)[indices]

    deadline = start + LOCATE_SECONDS
    found = first_failures([(name, differing(got[name], flat[name])) for name in written], fails, deadline)
    shapes = {name: shape for name, shape, *_ in oracle.BUFFERS}
    return [{'buffer': name, 'index': [int(i) for i in np.unravel_index(index, shapes[name])],
             'actual': element(got[name][index]), 'expected': element(flat[name][index])}
            for name, index in found]


def locate_attention_mismatches(actual, expected, assess):
    """mismatch_examples for the attention NumSim case: its reference output passes by definition."""
    import time
    import numpy as np
    expected = np.asarray(expected, dtype='float32')
    flat, got = expected.reshape(-1).copy(), np.asarray(actual, dtype='float32').reshape(-1)

    def fails(name, indices):
        mixed = flat.copy()
        mixed[indices] = got[indices]
        return not assess(mixed.reshape(expected.shape), expected)['ok']

    found = first_failures([('O', differing(got, flat))], fails, time.monotonic() + LOCATE_SECONDS)
    return [{'buffer': name, 'index': [int(i) for i in np.unravel_index(index, expected.shape)],
             'actual': element(got[index]), 'expected': element(flat[index])} for name, index in found]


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
    # NumPy warnings raised inside the trusted oracle (e.g. casts of NaN padding) say nothing about the
    # kernel; printed on stderr they only interleave with the JSON result.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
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
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        report = {**oracle.assess(before, after, expected), 'case': case}
    if not report.get('ok'):
        try:
            examples = locate_registry_mismatches(oracle, before, after, expected)
        except Exception:
            examples = None
        if examples:
            report['mismatch_examples'] = examples
    return report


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
        return failure(identity, stage, exc, explain(source, entry, parameters, stage, exc, path=path))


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
    # A reworded source_contract error already names the line and rule; the contract's own traceback
    # (ast internals such as "malformed node or string ... <ast.BinOp>") would only repeat it.
    reworded = stage == 'source_contract' and message is not None and message != str(exc)
    result = {**identity, 'stage': stage, 'failure_kind': 'checker_unsupported' if isinstance(exc, CheckerUnsupportedError) else stage,
              'error': (message or str(exc))[-4000:]}
    if not reworded:
        result['traceback'] = traceback.format_exc()[-5000:]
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
        return {**{k: result[k] for k in ('status', 'stage', 'failure_kind')},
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
                expected = reference(a,a,v)
                report = {**assess(actual,expected), 'case':'uniform_window_boundary',
                          'analysis_normalization':normalization}
                if not report['ok']:
                    report['mismatch_examples'] = locate_attention_mismatches(actual, expected, assess)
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
        return failure(identity, stage, exc, explain(source, entry, parameters, stage, exc, path=path))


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
        for key in ('error',):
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
    # The file a report describes: the reports' names do not say, and a later change to that file makes
    # its report stale (the controller's kernel_probe marks /workspace/kernel.py's).
    result = {**check(options.path, options.mode), 'path': os.path.realpath(options.path)}
    report = result.get('report', {})
    failed = 'error' in result or (report.get('verdict', 'clean') != 'clean') or report.get('ok') is False
    result = with_facts(result)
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
