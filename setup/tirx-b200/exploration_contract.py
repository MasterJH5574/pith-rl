"""Declarative authoring boundary, without a prescribed GEMM implementation.

This complements disposable process isolation; it is not a Python security proof.
Unlike the guided contract, it does not prescribe identifiers, loops, launch
geometry, barriers, or a change relative to the trusted timing reference.
"""
import ast
import builtins
import re

IMPORTS = {
    'from tvm_tirx.script import tirx as T',
    'from tvm_tirx.backend.cuda.lang import SMEMPool',
    'from tvm_tirx.backend.cuda.layout import mma_shared_layout',
    'import tirx_kernels.tirx_lite as txl',
}
FORBIDDEN = {'call_extern', 'call_packed', 'call_cpacked', 'call_intrin',
             'llvm_intrin', 'extern', 'evaluate', 'macro', 'compile', 'jit'}
# The methods a kernel may call, in both submission forms: the tensor, pool, descriptor and barrier
# methods the TIRx-lite README documents (.offset_of, .permute, .rearrange and .scope among them),
# and the warp-role, pipeline-state and scheduler methods (txl.specialize roles, txl.RingState,
# txl.PipelineState, the txl schedulers) that the factory form has always accepted.
METHODS = {'ptr_to', 'alloc', 'move_base_to', 'commit', 'mma_desc', 'encode',
           'init', 'slice', 'view', 'reinterpret', 'reshape', 'wait', 'arrive',
           'offset_of', 'permute', 'rearrange', 'scope',
           'role', 'register_scope', 'worker', 'remote_view', 'emit', 'advance', 'run_scheduler',
           'advance_coords', 'consume', 'consume_wg', 'mark_done_if_drained', 'valid', 'reset'}
# The attributes kernel source may read outside a T or txl chain (those are checked against DSL_NAMES): the
# METHODS and the data attributes of DSL values (tensors and buffers: data, shape, dtype, ty; txl's pipeline,
# ring and scheduler states, pools, descriptors and tiles: stage, phase, full, empty, pool, buf, desc, bytes,
# k_step, m_idx, n_idx; a txl Kernel's func; an enum member's or immediate's value; a dtype's bits). Every
# attribute the recorded correct candidates read is one of them; none reaches a frame, code object, function
# or module (gi_*, f_*, co_*, cr_*, ag_*, tb_*, func_globals, ...).
DATA_ATTRIBUTES = frozenset({'data', 'shape', 'dtype', 'ty', 'stage', 'phase', 'full', 'empty', 'pool', 'buf',
                             'desc', 'bytes', 'k_step', 'm_idx', 'n_idx', 'func', 'value', 'bits'})
# Enum classes whose members a module-level constant may name (the README spells swizzles as
# txl.SwizzleMode.SWIZZLE_128B_ATOM).
CONSTANT_ENUMS = {'txl.SwizzleMode', 'txl.smem.SwizzleMode'}

# The DSL names kernel source may use. A name is an attribute chain from T or txl, spelled exactly; a
# subscript is written [] (txl.ptx[]). txl forwards the names it does not define to T, so each name of
# SCRIPT_NAMES and DTYPES is accepted as T.<name> and txl.<name>, and each of CUDA_NAMES as
# T.cuda.<name> and txl.cuda.<name>. A chain below an instruction table spells a PTX instruction and
# its modifiers (txl.ptx.ld.global_.f32, txl.ptx["fence.proxy.async.shared::cta"]) and is accepted.
# The list is the device-kernel language of the TIRx-lite README and the task guides, and every name the
# recorded correct candidates use. Not on it: host calls (the call_* builders, T.Call, T.Op), the IR,
# parser and Python-callback constructors (make_node, pyfunc, setattr_, func_attr, ...), the
# libraries' Python modules (T.ir, T.external_kernel, txl.entry, ...), the CUDA debug escapes
# (T.cuda.printf, T.cuda.func_call, timers, IKET events) and the other backends' namespaces.
# Added after the knowledge base was checked against the list (every T/txl name its guides, API index,
# examples and reference kernels spell): the layout constructors (TileLayout, ComposeLayout, Iter and the
# S[...]/R[...] spec builders, FFI data objects that emit nothing), handle_add_byte_offset (one fixed
# pointer-offset intrinsic, as ptr_byte_offset) and txl.smem's and txl.idioms' re-exports of names already
# listed. Not added: meta_var (the identity: T.meta_var(f)(...) calls any host callable f), the let
# annotation (T.let[f] calls f at trace time) and the constexpr marker (the parser strips it, leaving the
# call of its argument).
INSTRUCTION_TABLES = ('T.ptx', 'txl.ptx')
DTYPE_SCALARS = ('bool', 'boolean', 'void', 'bfloat16', 'bf16', 'f16', 'f32', 'f64',
                 'i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64')
DTYPE_VECTORS = ('float16', 'float32', 'float64', 'float4_e2m1fn', 'float6_e2m3fn', 'float6_e3m2fn',
                 'float8_e3m4', 'float8_e4m3', 'float8_e4m3b11fnuz', 'float8_e4m3fn', 'float8_e4m3fnuz',
                 'float8_e5m2', 'float8_e5m2fnuz', 'float8_e8m0fnu',
                 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64')
DTYPES = {*DTYPE_SCALARS, *(base + lanes for base in DTYPE_VECTORS
                            for lanes in ('', 'x2', 'x4', 'x8', 'x16', 'x32', 'x64'))}
SCRIPT_NAMES = {
    # expressions
    'abs', 'acos', 'acosh', 'address_of', 'asin', 'asinh', 'atan', 'atan2', 'atanh', 'atomic_add',
    'bitwise_and', 'bitwise_not', 'bitwise_or', 'bitwise_xor', 'cast', 'ceil', 'ceildiv', 'clz',
    'copysign', 'cos', 'cosh', 'dtype', 'erf', 'exp', 'exp10', 'exp2', 'fabs', 'floor', 'floordiv',
    'floormod', 'fma', 'fmod', 'hypot', 'if_then_else', 'infinity', 'isfinite', 'isinf', 'isnan',
    'isnullptr', 'ldexp', 'likely', 'log', 'log10', 'log1p', 'log2', 'logical_and', 'logical_not',
    'logical_or', 'max', 'max_value', 'min', 'min_value', 'nearbyint', 'nextafter', 'popcount', 'pow',
    'ptr_byte_offset', 'reinterpret', 'round', 'rsqrt', 'select', 'shift_left', 'shift_right',
    'sigmoid', 'sin', 'sinh', 'sqrt', 'tan', 'tanh', 'trunc', 'truncdiv', 'truncmod',
    'eq_', 'ne_', 'lt_', 'le_', 'gt_', 'ge_', 'and_', 'or_', 'not_', 'if_then_else_',
    'gpu_warp_activemask', 'gpu_warp_shuffle', 'gpu_warp_shuffle_down', 'gpu_warp_shuffle_up',
    'gpu_warp_shuffle_xor',
    # expression nodes and types
    'Add', 'And', 'BitwiseAnd', 'BitwiseNot', 'BitwiseOr', 'BitwiseXor', 'Broadcast', 'Cast', 'Div',
    'EQ', 'FloatImm', 'FloorDiv', 'FloorMod', 'GE', 'GT', 'IntImm', 'LE', 'LShift', 'LT', 'Max', 'Min',
    'Mod', 'Mul', 'NE', 'Not', 'Or', 'RShift', 'Ramp', 'Select', 'Shuffle', 'Sub', 'Var',
    'broadcast', 'ramp', 'Ptr', 'ptr', 'handle', 'Tensor', 'TensorMap',
    # statements, scopes and storage
    'function', 'device_entry', 'launch_thread', 'if_', 'then_', 'else_', 'assign', 'bind_',
    'serial', 'unroll', 'vectorized', 'grid', 'for_', 'while_', 'break_', 'continue_', 'return_',
    'gpu_thread_return', 'assume', 'assume_aligned', 'assume_always', 'static_assert',
    'local_scalar', 'shared_scalar', 'decl_scalar', 'alloc_scalar', 'alloc_local', 'alloc_shared',
    'alloc_tensor', 'decl_tensor', 'tensor_store',
    'handle_add_byte_offset', 'Iter', 'R[]',
}
# Names of T that tirx-lite deliberately does not forward (txl.<name> raises AttributeError), so they are
# accepted as T.<name> only.
T_NAMES = {'TileLayout', 'TileLayout.from_iters', 'ComposeLayout', 'S[]'}
TXL_NAMES = {
    'kernel', 'device_entry', 'cta_id', 'thread_id', 'warp_id', 'lane_id', 'specialize',
    'warp_id_in_role', 'tid_in_role', 'smem_pool', 'smem_desc_add_16B_offset', 'local_scalar',
    'alloc_local', 'alloc_tensor', 'decl_tensor', 'stack_alloca', 'reinterpret', 'uniform',
    'keep_alive', 'cu_tensor_map_encode_tiled', 'query_cancel_first_ctaid_x',
    'Pipeline', 'PipelineState', 'MBarrier', 'TMABar', 'TCGen05Bar', 'RingState', 'SmemDescriptor',
    'KDesc', 'KStep', 'KTile', 'KTileView', 'ClusterLaunchControlScheduler',
    'ClusterPersistentScheduler2D', 'FlashAttentionLPTScheduler', 'FlashAttentionLinearScheduler',
    'SwizzleMode', 'smem.smem_desc_add_16B_offset', 'smem.SmemDescriptor', 'smem.KTileView',
    'idioms.FULL_MASK', 'idioms.cast_f16x2_to_f32x2', 'idioms.decode_instr_descriptor',
    'idioms.mma_chain', 'idioms.sigmoid_tanh_approx_f32', 'idioms.warp_scan_add',
    'idioms.KTileView', 'smem.KDesc', 'smem.KStep', 'smem.KTile', 'smem.smem_pool', 'smem.SMEMPool',
    'smem.mma_shared_layout', 'smem.SwizzleMode', 'smem.TileLayout', 'smem.TileLayout.from_iters',
    'smem.ComposeLayout', 'smem.S[]',
    *(f'{enum}.{member}{value}' for enum in ('SwizzleMode', 'smem.SwizzleMode')
      for member in ('SWIZZLE_NONE', 'SWIZZLE_32B_ATOM', 'SWIZZLE_64B_ATOM', 'SWIZZLE_128B_ATOM')
      for value in ('', '.value')),
}
CUDA_NAMES = {
    'LaunchConfig', 'KernelAttributes', 'BackendConfig', 'TCGen05InstrDescriptorAttrs',
    'TCGen05InstrDescriptorBlockScaledAttrs', 'TensorMapEncodeTiledAttr',
    'any_sync', 'atomic_add', 'atomic_cas', 'ballot_sync', 'bfloat1622float2', 'bfloat162float',
    'block_dim', 'block_idx', 'bmma_sync', 'clock64', 'cluster_cta_id', 'cluster_dim', 'cluster_id',
    'cluster_sync', 'cta_max', 'cta_min', 'cta_pair_id', 'cta_reduce', 'cta_sum', 'cta_sync',
    'cvta_generic_to_shared', 'decl_tmem', 'elect_sync', 'fadd2_rn', 'fdividef', 'ffs_u32',
    'float22bfloat162_rn', 'float22bfloat162_rn_from_float2', 'float22half2', 'float2_x', 'float2_y',
    'float8tohalf8', 'float_as_uint', 'fmul2_rn', 'fp8x4_e4m3_from_float4', 'get_tmem_addr',
    'grid_dim', 'grid_sync', 'half2float', 'half8tofloat8', 'hmax2', 'hmin2', 'lane_id',
    'linear_thread_id', 'make_float2', 'mbarrier_wait', 'mbarrier_wait_acquire_cluster', 'mma_fill',
    'mma_store', 'mov_sreg', 'nano_sleep', 'reduce_add_sync_u32', 'reduce_min_sync_u32',
    'sm100_2sm_leader_smem_addr', 'smem_addr_from_uint64', 'syncthreads_and', 'syncthreads_or',
    'tcgen05_encode_instr_descriptor', 'tcgen05_encode_instr_descriptor_block_scaled',
    'tcgen05_encode_matrix_descriptor', 'tcgen05.encode_instr_descriptor',
    'tcgen05.encode_instr_descriptor_block_scaled', 'tcgen05.encode_matrix_descriptor',
    'tensormap_encode_tiled', 'thread_fence', 'thread_idx', 'thread_in_warpgroup', 'thread_rank',
    'trap_when_assert_failed', 'uint_as_float', 'wait_until', 'warp_id', 'warp_in_warpgroup',
    'warp_max', 'warp_min', 'warp_reduce', 'warp_sum', 'warp_sync', 'warpgroup_id', 'warpgroup_sync',
    'wgmma_encode_matrix_descriptor', 'wgmma_noop_barrier', 'wgmma.encode_matrix_descriptor',
    'wgmma.noop_barrier',
}
DSL_NAMES = frozenset({
    *(f'{root}.{name}' for root in ('T', 'txl') for name in SCRIPT_NAMES | DTYPES),
    *(f'T.{name}' for name in T_NAMES),
    *(f'{root}.{name}.dtype' for root in ('T', 'txl') for name in DTYPES),
    *(f'{root}.cuda.{name}' for root in ('T', 'txl') for name in CUDA_NAMES),
    *(f'txl.{name}' for name in TXL_NAMES),
})
CONSTANT_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
                      ast.LShift, ast.RShift, ast.BitOr, ast.BitXor, ast.BitAnd,
                      ast.UAdd, ast.USub, ast.Invert, ast.Not)
# Names, not only calls and attributes, are checked: every name read must resolve to a binding of the file or
# be one of BUILTIN_NAMES (Bindings). A free name would otherwise reach whatever namespace the code runs in:
# the TIRx parser runs a T.function body in its own namespace (tvm, tvm_tirx, tirx, script, ir, ...), and
# Python adds the builtins (exit, print, open, getattr, ...). The Python builtins kernel source may read: the
# ones the two forms call (tuple, list, str and bool in the factory form).
BUILTIN_NAMES = frozenset({'range', 'min', 'max', 'int', 'float', 'len', 'tuple', 'list', 'str', 'bool'})
# The names the site module adds to builtins, refused even where this check runs without it (python -S).
SITE_BUILTINS = frozenset({'exit', 'quit', 'help', 'copyright', 'credits', 'license'})
# The builtins of the image's Python (3.12.3, dir(builtins) without dunders), so the check does not depend on the
# Python it runs under; the running interpreter's are added.
IMAGE_BUILTINS = frozenset('''
    ArithmeticError AssertionError AttributeError BaseException BaseExceptionGroup BlockingIOError
    BrokenPipeError BufferError BytesWarning ChildProcessError ConnectionAbortedError ConnectionError
    ConnectionRefusedError ConnectionResetError DeprecationWarning EOFError Ellipsis EncodingWarning
    EnvironmentError Exception ExceptionGroup False FileExistsError FileNotFoundError FloatingPointError
    FutureWarning GeneratorExit IOError ImportError ImportWarning IndentationError IndexError
    InterruptedError IsADirectoryError KeyError KeyboardInterrupt LookupError MemoryError
    ModuleNotFoundError NameError None NotADirectoryError NotImplemented NotImplementedError OSError
    OverflowError PendingDeprecationWarning PermissionError ProcessLookupError RecursionError ReferenceError
    ResourceWarning RuntimeError RuntimeWarning StopAsyncIteration StopIteration SyntaxError SyntaxWarning
    SystemError SystemExit TabError TimeoutError True TypeError UnboundLocalError UnicodeDecodeError
    UnicodeEncodeError UnicodeError UnicodeTranslateError UnicodeWarning UserWarning ValueError Warning
    ZeroDivisionError abs aiter all anext any ascii bin bool breakpoint bytearray bytes callable chr
    classmethod compile complex copyright credits delattr dict dir divmod enumerate eval exec exit filter
    float format frozenset getattr globals hasattr hash help hex id input int isinstance issubclass iter len
    license list locals map max memoryview min next object oct open ord pow print property quit range repr
    reversed round set setattr slice sorted staticmethod str sum super tuple type vars zip
'''.split())
ALL_BUILTINS = IMAGE_BUILTINS | SITE_BUILTINS | {name for name in dir(builtins) if not name.startswith('__')}
# The names the TIRx parser puts in a T.function's namespace besides the file's own (script/parser/entry.py
# _prepare_transpiler: tvm, tvm_tirx and the registered namespaces and their aliases).
PARSER_NAMES = frozenset({'tvm', 'tvm_tirx', 'tirx', 'ir', 'script', 'Axis', 'Tx'})
# The names no binding may rebind (an assignment, loop, with or match target, :=, a parameter, a def, an
# import other than the allowed one): the imports, every builtin and the parser's names. A function defined in the file, an alias
# of T or txl (I = T) and a descriptor offset (desc, offset = ....encode(...)) are bound only that way.
IMPORT_NAMES = frozenset({'T', 'txl', 'mma_shared_layout', 'SMEMPool'})
# The builtins each form calls by name (the factory form also tuple, list, str and bool).
INLINE_CALLS = frozenset({'range', 'min', 'max', 'int', 'float', 'len'})
FACTORY_CALLS = INLINE_CALLS | {'tuple', 'list', 'str', 'bool'}
# Every builtin and parser name is protected, so a read the analysis resolves wrongly can only fail: it can
# never reach one of them through a binding of the file.
PROTECTED = IMPORT_NAMES | ALL_BUILTINS | PARSER_NAMES
# A value can reach a call without a call node: the TIRx parser calls a callable annotation of a parameter,
# return or annotated assignment (arg_, func_ret_type_, bind_, decl_mutable_cell_; txl.kernel's parameters
# through arg_). What an annotation may be: a DSL type (T.<name> or txl.<name> of ANNOTATION_TYPES, bare or
# called: T.int32, txl.Tensor((n,), "float32")); a dtype string; None; one of ANNOTATION_BUILTINS (helper
# signatures; called, they make a zero literal); a name every binding of which is a plain assignment of one of
# these (q_t = txl.Tensor(...)), or an element of a list or tuple of them such a name holds and nothing stores
# into (types[0]); or a call of a function defined in the file whose body is one `return <one of these>`.
ANNOTATION_TYPES = frozenset({'Tensor', 'TensorMap', 'Ptr', 'ptr', 'handle', *DTYPES})
ANNOTATION_BUILTINS = frozenset({'int', 'float', 'bool', 'str'})
# The kernel constructors. Python calls a decorator, and a constructor calls its function's annotations and
# then the function: it may decorate or be applied (txl.kernel()(f)) only to a function defined in the file.
# The keyword options each accepts, with the one value accepted: check_ir=True is txl.kernel's default;
# check_ir=False and allowed_func_calls would relax the low-level IR check.
DECORATORS = frozenset({'T.function', 'txl.kernel'})
KERNEL_OPTIONS = {'T.function': {}, 'txl.kernel': {'check_ir': True}}
# Python syntax with host semantics the forms do not need: type parameters and aliases (lazily evaluated
# expressions), match statements (capture patterns bind names), except* (try is refused), and yield and await
# (a generator's or coroutine's frame reaches its globals and builtins).
UNSUPPORTED_SYNTAX = tuple(getattr(ast, name) for name in ('TypeAlias', 'TypeVar', 'ParamSpec', 'TypeVarTuple',
                                                           'Match', 'TryStar', 'Yield', 'YieldFrom', 'Await')
                           if hasattr(ast, name))

class ContractViolations(ValueError):
    """Every source-rule violation found in one file, as [(message, line or None)] in the order the
    checks found them. str() is the first message, the text the first violation alone raised before."""

    def __init__(self, violations):
        super().__init__(violations[0][0])
        self.violations = list(violations)


def raise_violations(violations):
    """Raise ContractViolations for the distinct (message, line) pairs, if there are any."""
    distinct = list(dict.fromkeys(violations))
    if distinct:
        raise ContractViolations(distinct)


def constant_value(node, constants):
    """Whether a module-level value is a constant: a literal; a tuple, list, set or dict of
    constants; arithmetic or bitwise operators on constants; an earlier module-level constant by
    name; or a member of a CONSTANT_ENUMS class."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(constant_value(e, constants) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and constant_value(k, constants) for k in node.keys) and all(
            constant_value(v, constants) for v in node.values)
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, CONSTANT_OPERATORS) and constant_value(node.operand, constants)
    if isinstance(node, ast.BinOp):
        return (isinstance(node.op, CONSTANT_OPERATORS) and constant_value(node.left, constants)
                and constant_value(node.right, constants))
    if isinstance(node, ast.Name):
        return node.id in constants
    if isinstance(node, ast.Attribute):
        return ast.unparse(node.value) in CONSTANT_ENUMS and not node.attr.startswith('_')
    return False


def dsl_name(func):
    """Whether a call's callee names the DSL itself: an attribute or subscript chain rooted at T or txl
    with no call inside it (txl.ptx.ld.global_.f32, txl.ptx["and.b32"], T.cuda.cta_sync). A method of a
    value the DSL returned (txl.smem_pool().offset_of, txl.thread_id().astype) is a method call, which
    only the METHODS list allows, as it would be on a named variable. Calling a DSL call's result directly
    (a decorator factory, txl.kernel(...)(device)) stays a DSL call."""
    if isinstance(func, ast.Call):
        return dsl_name(func.func)
    node = func
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node is not func and isinstance(node, ast.Name) and node.id in ('T', 'txl')


def dsl_chain(node, aliases=None, *, spelled=False):
    """The DSL name an attribute/subscript chain spells, as DSL_NAMES writes it ('T.cuda.cta_sync',
    'txl.ptx[]'), or None when it is not rooted at T, txl or a name aliasing one of them (aliases:
    {name: 'T' or 'txl'}). spelled keeps an alias's own name as the root (I.cuda.cta_sync)."""
    parts = []
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        parts.append('.' + node.attr if isinstance(node, ast.Attribute) else '[]')
        node = node.value
    if not isinstance(node, ast.Name) or (aliases or {}).get(node.id, node.id) not in ('T', 'txl'):
        return None
    root = node.id if spelled else (aliases or {}).get(node.id, node.id)
    return root + ''.join(reversed(parts))


def accepted_dsl_name(name, accepted=frozenset()):
    """Whether kernel source may use this DSL name: one of DSL_NAMES (or of accepted), or a chain below an
    instruction table."""
    return (name in DSL_NAMES or name in accepted
            or any(name.startswith(table + sep) for table in INSTRUCTION_TABLES for sep in ('.', '[')))


def dsl_aliases(tree, bindings=None):
    """{name: 'T' or 'txl'} for each name whose every binding in the file is a plain assignment of that root
    (I = T). A name also bound any other way is no alias (binding_violations refuses it)."""
    bindings = bindings or Bindings(tree)
    roots = {}
    for name, sites in bindings.by_name().items():
        values = {bindings.assigned.get(id(site)) for site in sites}
        if len(values) == 1:
            value = next(iter(values))
            if isinstance(value, ast.Name) and value.id in ('T', 'txl') and name not in IMPORT_NAMES:
                roots[name] = value.id
    return roots


def dsl_violations(tree, accepted=frozenset()):
    """[(message, node)] for the DSL names of one file: each chain from T, txl or an alias of them
    (I = T) that accepted_dsl_name refuses, each other use of those names, and keyword unpacking (**) in a
    call. A chain with a private or FORBIDDEN attribute is left to that rule. (A backend_config is checked
    after tvm.compile, on the configuration it resolves to: factory_contract.module_violations.)"""
    aliases = dsl_aliases(tree)
    roots = {'T', 'txl', *aliases}
    parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found = []
    for n in ast.walk(tree):
        up = parent.get(n)
        if isinstance(n, (ast.Attribute, ast.Subscript)) and not (
                isinstance(up, (ast.Attribute, ast.Subscript)) and up.value is n):
            name = dsl_chain(n, aliases)
            parts = name.replace('[]', '.').split('.') if name else []
            if name and not accepted_dsl_name(name, accepted) and not any(
                    p.startswith('_') or p in FORBIDDEN for p in parts):
                found.append(('Unsupported DSL name: ' + dsl_chain(n, aliases, spelled=True), n))
        if isinstance(n, ast.Name) and n.id in roots and isinstance(n.ctx, ast.Load):
            chain_root = isinstance(up, (ast.Attribute, ast.Subscript)) and up.value is n
            alias = isinstance(up, ast.Assign) and up.value is n and n.id in ('T', 'txl')
            if not (chain_root or alias):
                found.append((f'Unsupported use of {n.id}: only {n.id}.<name> is accepted', n))
        if isinstance(n, ast.keyword):
            if n.arg is None:
                found.append(('Unsupported Python syntax: keyword unpacking (**)', n.value))

    return found


class Branch:
    """The scope of one if or else body of a T.function: the parser runs each in its own nested def
    (transpile.py visit_If, _rewrite_branch), so a name bound there is local to it."""

    def __init__(self, node, part):
        self.node, self.part = node, part


COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


class Bindings:
    """Every name binding of a file, by scope, and the resolution of each name read, as the code runs. A scope
    is the module, a function, a lambda, a comprehension, or (inside a T.function) an if or else body (Branch).
    A function's name, decorators, defaults and annotations belong to the scope around it, its parameters and
    body to its own; a comprehension's first iterable to the scope around it, and a := target to the nearest
    scope that is not a comprehension. A binding site is the node that binds: a Name stored or deleted
    (assignment, augmented or annotated assignment, loop, with, :=, comprehension target, del), an ast.arg, a
    def or class, an import alias, an except handler, or a match capture pattern.

    The T.functions are found on a first pass (transpiled_roots); the second pass gives their branches their
    own scopes."""

    def __init__(self, tree, *, branch_roots=None):
        self.scope_of = {}      # id(node) -> its scope
        self.parent = {}        # scope -> the scope around it
        self.sites = {}         # scope -> {name: [site]}
        self.assigned = {}      # id(Name target of a plain name assignment) -> the assigned value
        self.imports = set()    # id(alias) of a module-level import
        self.module = tree
        self.branch_roots = branch_roots or set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
                self.assigned.update((id(t), n.value) for t in n.targets)
        for n in getattr(tree, 'body', ()):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                self.imports.update(id(a) for a in n.names)
        self._visit(tree, tree, None)
        if branch_roots is None:
            roots = transpiled_roots(tree, self, dsl_aliases(tree, self))
            if roots:
                self.__init__(tree, branch_roots={id(r) for r in roots})
            self.roots = roots

    def _bind(self, scope, name, site):
        self.sites.setdefault(scope, {}).setdefault(name, []).append(site)

    def _function_scope(self, scope):
        while isinstance(scope, COMPREHENSIONS):
            scope = self.parent[scope]
        return scope

    def _visit(self, node, scope, function):
        self.scope_of[id(node)] = scope
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            if not isinstance(node, ast.Lambda):
                self._bind(scope, node.name, node)
            self.parent[node] = scope
            args = node.args
            outer = [*getattr(node, 'decorator_list', ()), *args.defaults, *(d for d in args.kw_defaults if d),
                     *getattr(node, 'type_params', ()), *([node.returns] if getattr(node, 'returns', None) else [])]
            parameters = [*args.posonlyargs, *args.args, *args.kwonlyargs,
                          *(a for a in (args.vararg, args.kwarg) if a)]
            for child in outer:
                self._visit(child, scope, function)
            self.scope_of[id(args)] = node
            for parameter in parameters:
                self.scope_of[id(parameter)] = node
                self._bind(node, parameter.arg, parameter)
                if parameter.annotation is not None:
                    self._visit(parameter.annotation, scope, function)
            for child in (node.body if isinstance(node.body, list) else [node.body]):
                self._visit(child, node, node)
            return
        if isinstance(node, COMPREHENSIONS):
            self.parent[node] = scope
            for i, generator in enumerate(node.generators):
                self.scope_of[id(generator)] = node
                self._visit(generator.iter, scope if i == 0 else node, function)
                self._visit(generator.target, node, function)
                for condition in generator.ifs:
                    self._visit(condition, node, function)
            for part in ('elt', 'key', 'value'):
                if getattr(node, part, None) is not None:
                    self._visit(getattr(node, part), node, function)
            return
        if isinstance(node, ast.NamedExpr):
            self._visit(node.value, scope, function)
            self.scope_of[id(node.target)] = scope
            self._bind(self._function_scope(scope), node.target.id, node.target)
            return
        if isinstance(node, ast.If) and function is not None and id(function) in self.branch_roots:
            self._visit(node.test, scope, function)
            for part in ('body', 'orelse'):
                if getattr(node, part):
                    branch = Branch(node, part)
                    self.parent[branch] = scope
                    for child in getattr(node, part):
                        self._visit(child, branch, function)
            return
        if isinstance(node, ast.ClassDef):
            self._bind(scope, node.name, node)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            self._bind(scope, node.id, node)
        elif isinstance(node, ast.alias):
            self._bind(scope, (node.asname or node.name).split('.')[0], node)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            self._bind(scope, node.name, node)
        elif type(node).__name__ in ('MatchAs', 'MatchStar') and node.name:
            self._bind(scope, node.name, node)
        elif type(node).__name__ == 'MatchMapping' and node.rest:
            self._bind(scope, node.rest, node)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                self._bind(scope, name, node)
        for child in ast.iter_child_nodes(node):
            self._visit(child, scope, function)

    def resolve(self, name, node):
        """The binding sites a read of name at node refers to: those of the innermost scope around node that
        binds it; [] for a free name."""
        scope = self.scope_of.get(id(node), self.module)
        while scope is not None:
            sites = self.sites.get(scope, {}).get(name)
            if sites:
                return sites
            scope = self.parent.get(scope)
        return []

    def by_name(self):
        """{name: [every binding site of the name, in any scope]}."""
        found = {}
        for names in self.sites.values():
            for name, sites in names.items():
                found.setdefault(name, []).extend(sites)
        return found

    def functions(self, name, node):
        """The defs a read of name at node refers to, when every site it resolves to is a def; else []."""
        sites = self.resolve(name, node)
        return sites if sites and all(isinstance(s, ast.FunctionDef) for s in sites) else []

    def is_import(self, name, node):
        sites = self.resolve(name, node)
        return bool(sites) and all(id(s) in self.imports for s in sites)


def transpiled_roots(tree, bindings, aliases):
    """The functions decorated with, or passed to, T.function: the TIRx parser rewrites their bodies and runs
    them in its own namespace."""
    roots = []
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and any(
                dsl_chain(d.func if isinstance(d, ast.Call) else d, aliases) == 'T.function' for d in n.decorator_list):
            roots.append(n)
        if isinstance(n, ast.Call) and 'T.function' in (dsl_chain(n.func, aliases), isinstance(n.func, ast.Call)
                                                        and dsl_chain(n.func.func, aliases)):
            roots += [d for a in n.args if isinstance(a, ast.Name) for d in bindings.functions(a.id, a)]
    return roots


def transpiled(bindings):
    """id() of each node of a T.function's annotations, return and body (everything nested in them)."""
    inside = set()
    for root in bindings.roots:
        parts = [*root.body, root.args, *([root.returns] if root.returns else [])]
        inside.update(id(n) for part in parts for n in ast.walk(part))
    return inside


def binding_violations(tree, bindings, aliases):
    """[(message, node)] for the names of a file: a read of a builtin outside BUILTIN_NAMES that the file does
    not bind; inside a T.function (transpiled), a read of any name the file does not bind (it would resolve in
    the parser's namespace: tvm, tvm_tirx, tirx, ...); elsewhere such a name is a NameError when run, as in a
    branch not taken. Also a binding of a PROTECTED name other than its allowed import, a name bound both as a
    def and another way in one scope, and an alias of T or txl also bound another way."""
    found = []
    parser_scope = transpiled(bindings)
    for n in ast.walk(tree):
        if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and not n.id.startswith('__')
                and n.id not in BUILTIN_NAMES and not bindings.resolve(n.id, n)):
            if n.id in ALL_BUILTINS:
                found.append(('Unsupported builtin name: ' + n.id, n))
            elif id(n) in parser_scope:
                found.append(('Unsupported name: ' + n.id, n))
    for scope, names in bindings.sites.items():
        for name, sites in names.items():
            if name in PROTECTED:
                found += [('Cannot rebind a protected name: ' + name, s) for s in sites if id(s) not in bindings.imports]
            elif any(isinstance(s, ast.FunctionDef) for s in sites) and not all(
                    isinstance(s, ast.FunctionDef) for s in sites):
                found += [('Cannot rebind a function name: ' + name, s) for s in sites
                          if not isinstance(s, ast.FunctionDef)]
    for name, sites in bindings.by_name().items():
        if name not in aliases and name not in IMPORT_NAMES and any(
                isinstance(bindings.assigned.get(id(s)), ast.Name) and bindings.assigned[id(s)].id in ('T', 'txl')
                for s in sites):
            found += [('Cannot rebind an alias of T or txl: ' + name, s) for s in sites]
    return found


def offset_sites(tree):
    """id(Name) of each descriptor offset bound by `desc, offset = <x>.encode(...)`."""
    return {id(n.targets[0].elts[1]) for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Tuple)
            and len(n.targets[0].elts) == 2 and isinstance(n.targets[0].elts[1], ast.Name)
            and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr == 'encode'}


def named_call(call, bindings, offsets, builtin_calls):
    """For a call of a bare name, what the name is: 'builtin' (one of builtin_calls, not bound in the file),
    'import' (mma_shared_layout or SMEMPool), 'function' (only defs of the file), 'offset' (bound only as a
    descriptor offset) or None."""
    name, func = call.func.id, call.func
    sites = bindings.resolve(name, func)
    if not sites:
        return 'builtin' if name in builtin_calls else None
    if bindings.is_import(name, func) and name in ('mma_shared_layout', 'SMEMPool'):
        return 'import'
    if bindings.functions(name, func):
        return 'function'
    if all(id(s) in offsets for s in sites):
        return 'offset'
    return None


def annotations(tree):
    """Every annotation expression of the file: each parameter's (of every kind), each return's and each
    annotated assignment's."""
    for n in ast.walk(tree):
        if isinstance(n, ast.arg) and n.annotation is not None:
            yield n.annotation
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns is not None:
            yield n.returns
        elif isinstance(n, ast.AnnAssign):
            yield n.annotation


class AnnotationTypes:
    """Whether an annotation expression is one the ANNOTATION_TYPES comment accepts."""

    def __init__(self, tree, bindings, aliases):
        self.bindings, self.aliases = bindings, aliases
        self.names = bindings.by_name()
        # Names read other than as name[...] (stored into, passed, aliased); their elements are not types.
        parent = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        self.shared = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and not (
            isinstance(parent.get(id(n)), ast.Subscript) and parent[id(n)].value is n
            and isinstance(parent[id(n)].ctx, ast.Load))}

    def values(self, name):
        """The values of name when every binding of it in the file is a plain assignment; else None."""
        sites = self.names.get(name)
        if not sites or any(id(s) not in self.bindings.assigned for s in sites):
            return None
        return [self.bindings.assigned[id(s)] for s in sites]

    def __call__(self, node, seen=()):
        if isinstance(node, ast.Constant):
            return node.value is None or isinstance(node.value, str) and re.fullmatch(r'[a-z][a-z0-9_]*', node.value)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in seen:
                defs = self.bindings.functions(node.func.id, node.func)
                return bool(defs) and all(self.returns_type(d, (*seen, node.func.id)) for d in defs)
            node = node.func
        name = dsl_chain(node, self.aliases)
        if name is not None:
            return '.' in name and name.split('.', 1)[1] in ANNOTATION_TYPES
        if isinstance(node, ast.Name):
            if node.id in ANNOTATION_BUILTINS:
                return not self.bindings.resolve(node.id, node)
            values = self.values(node.id) if node.id not in seen else None
            return values is not None and all(self(v, (*seen, node.id)) for v in values)
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            name = node.value.id
            values = self.values(name) if name not in seen and name not in self.shared else None
            return values is not None and all(isinstance(v, (ast.List, ast.Tuple)) and all(
                self(e, (*seen, name)) for e in v.elts) for v in values)
        return False

    def returns_type(self, function, seen):
        body = function.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        return (len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None
                and not function.decorator_list and self(body[0].value, seen))


def host_value_violations(tree, bindings, aliases, *, decorators=True):
    """[(message, node)] for the values that can reach a call without a call node: an annotation that is not
    a type (AnnotationTypes); a kernel constructor (DECORATORS) decorating, or applied to, anything but a
    function of the file, or given an option KERNEL_OPTIONS does not accept; a decorator other than a
    constructor (when decorators; the inline form has its own decorator rules); and the UNSUPPORTED_SYNTAX."""
    is_type = AnnotationTypes(tree, bindings, aliases)
    found = []
    for node in annotations(tree):
        if not is_type(node):
            found.append(('Unsupported annotation: ' + ast.unparse(node)[:80], node))
    for n in ast.walk(tree):
        if isinstance(n, UNSUPPORTED_SYNTAX):
            found.append(('Unsupported Python syntax: ' + type(n).__name__, n))
        if decorators and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in n.decorator_list:
                if dsl_chain(d.func if isinstance(d, ast.Call) else d, aliases) not in DECORATORS:
                    found.append(('Unsupported decorator: ' + ast.unparse(d)[:80], d))
        if not isinstance(n, ast.Call):
            continue
        constructor = dsl_chain(n.func, aliases)
        if constructor in DECORATORS:
            accepted = KERNEL_OPTIONS[constructor]
            for keyword in n.keywords:
                if keyword.arg not in accepted or not (isinstance(keyword.value, ast.Constant)
                                                      and keyword.value.value is accepted[keyword.arg]):
                    found.append((f'Unsupported {constructor} option: ' + ast.unparse(keyword)[:80], keyword))
        elif isinstance(n.func, ast.Call) and dsl_chain(n.func.func, aliases) in DECORATORS:
            constructor = dsl_chain(n.func.func, aliases)
        else:
            continue
        for argument in n.args:
            if not (isinstance(argument, ast.Name) and bindings.functions(argument.id, argument)):
                found.append((f'Unsupported {constructor} argument: ' + ast.unparse(argument)[:80], argument))
    return found


def validate(source, *, entry='gemm', parameters=('A', 'B', 'C'), metadata_names=()):
    """Check the inline form. A file without exactly one module-level def of the entry raises
    ValueError at once; otherwise every violation found is raised together (ContractViolations).
    Module-level assignments to metadata_names (the literal __all__ factory_contract checks) are
    skipped."""
    if len(source) > 100000:
        raise ValueError('Source exceeds 100 KB')
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if not (
        isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id in metadata_names)]
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if len(entries) != 1:
        raise ValueError(f'Export one {entry}{parameters}, using @T.function or @txl.kernel')
    violations = []

    def refuse(message, node):
        violations.append((message, getattr(node, 'lineno', None)))

    fn = entries[0]
    helpers = sorted((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n is not fn),
                     key=lambda n: (n.lineno, n.col_offset))
    helper_names = {n.name for n in helpers}
    reserved = {'T', 'txl', entry, 'mma_shared_layout', 'SMEMPool', *parameters}
    named = set()
    for n in helpers:
        if n.name in reserved or n.name in named:
            refuse('DSL helpers must have distinct, non-reserved names', n)
        named.add(n.name)
    for n in helpers:
        if n.decorator_list:
            refuse('Only the gemm entry may be decorated', n.decorator_list[0])
    args = fn.args
    if ([n.arg for n in args.args] != list(parameters) or args.defaults
            or args.kw_defaults or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs):
        refuse(f'Expected exactly {parameters} without defaults', fn)
    decorators = [ast.unparse(n.func if isinstance(n, ast.Call) else n) for n in fn.decorator_list]
    if decorators not in [['T.function'], ['txl.kernel']]:
        refuse('Use @T.function or @txl.kernel', fn)
    constants = set()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef):
            continue
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            continue
        if isinstance(n, (ast.Import, ast.ImportFrom)) and ast.unparse(n) in IMPORTS:
            continue
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
            if not constant_value(n.value, constants):
                refuse('Unsupported module-level constant: ' + ', '.join(t.id for t in n.targets), n)
            constants.update(t.id for t in n.targets)
            continue
        refuse('Only documented imports, literal constants, gemm and DSL helpers are allowed', n)
    protected = reserved | helper_names
    bindings = Bindings(tree)
    aliases = dsl_aliases(tree, bindings)
    offsets = offset_sites(tree)
    # A called attribute is left to the call rule (METHODS); every other one read is checked against the list.
    callees = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)) and n not in tree.body:
            refuse('Imports must be module-level and allowlisted', n)
        if isinstance(n, (ast.Lambda, ast.ClassDef, ast.Try, ast.Raise, ast.Delete,
                          ast.Global, ast.Nonlocal, ast.While, ast.AsyncFunctionDef,
                          ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            refuse('Unsupported Python syntax: ' + type(n).__name__, n)
        if isinstance(n, ast.arg) and n.arg in protected - set(parameters):
            refuse('Cannot shadow an import, entry or helper with an argument', n)
        if isinstance(n, (ast.For, ast.comprehension)) and any(isinstance(t, ast.Name) and t.id in protected for t in ast.walk(n.target)):
            refuse('Cannot rebind a protected name in a loop', n if isinstance(n, ast.For) else n.target)
        if isinstance(n, ast.comprehension) and n.is_async:
            refuse('Async comprehensions are unsupported', n.target)
        if isinstance(n, ast.Name) and n.id.startswith('__'):
            refuse('Private names are unsupported', n)
        if isinstance(n, ast.Attribute) and (n.attr.startswith('_') or n.attr in FORBIDDEN or (
                n.attr not in METHODS | DATA_ATTRIBUTES and dsl_chain(n, aliases) is None and id(n) not in callees)):
            refuse('Unsupported attribute: ' + n.attr, n)
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            # A bare name is called by what it is bound to (named_call), never by its spelling alone.
            kind = isinstance(n.func, ast.Name) and named_call(n, bindings, offsets, INLINE_CALLS)
            allowed = kind in ('builtin', 'import', 'offset') or kind == 'function' and name in helper_names
            allowed |= dsl_name(n.func)
            allowed |= isinstance(n.func, ast.Attribute) and n.func.attr in METHODS
            if not allowed:
                refuse('Unsupported authoring call: ' + name, n)
        if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for target in targets:
                if isinstance(target, (ast.Tuple, ast.List)) and all(
                        isinstance(t, ast.Name) and t.id not in protected for t in target.elts):
                    continue
                if isinstance(target, ast.Name) and target.id not in protected:
                    continue
                if isinstance(target, ast.Subscript):
                    root = target.value
                    while isinstance(root, ast.Subscript):
                        root = root.value
                    if isinstance(root, ast.Name) and root.id not in {*parameters[:-1], 'T', 'txl'}:
                        continue
                refuse('Cannot rebind imports, mutate inputs or assign attributes', n)
    # The entry's decorator itself is left to the decorator rule (its arguments are checked).
    decorators = {id(n.func if isinstance(n, ast.Call) else n) for n in fn.decorator_list}
    for message, node in dsl_violations(tree):
        if id(node) not in decorators:
            refuse(message, node)
    for message, node in binding_violations(tree, bindings, aliases) + host_value_violations(
            tree, bindings, aliases, decorators=False):
        refuse(message, node)
    raise_violations(violations)
    return tree
