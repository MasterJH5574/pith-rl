"""Declarative authoring boundary, without a prescribed GEMM implementation.

This complements disposable process isolation; it is not a Python security proof.
Unlike the guided contract, it does not prescribe identifiers, loops, launch
geometry, barriers, or a change relative to the trusted timing reference.
"""
import ast
import builtins

IMPORTS = {
    'from tvm_tirx.script import tirx as T',
    'from tvm_tirx.backend.cuda.lang import SMEMPool',
    'from tvm_tirx.backend.cuda.layout import mma_shared_layout',
    'import tirx_kernels.tirx_lite as txl',
}
FORBIDDEN = {'call_extern', 'call_packed', 'call_cpacked', 'call_intrin',
             'llvm_intrin', 'extern', 'macro', 'compile', 'jit'}
# The methods a kernel may call, in both submission forms: the tensor, pool, descriptor and barrier
# methods the TIRx-lite README documents (.offset_of, .permute, .rearrange and .scope among them),
# and the warp-role, pipeline-state and scheduler methods (txl.specialize roles, txl.RingState,
# txl.PipelineState, the txl schedulers) that the factory form has always accepted.
METHODS = {'ptr_to', 'alloc', 'move_base_to', 'commit', 'mma_desc', 'encode',
           'init', 'slice', 'view', 'reinterpret', 'reshape', 'wait', 'arrive',
           'offset_of', 'permute', 'rearrange', 'scope',
           'role', 'register_scope', 'worker', 'remote_view', 'emit', 'advance', 'run_scheduler',
           'advance_coords', 'consume', 'consume_wg', 'mark_done_if_drained', 'valid', 'reset',
           'astype', 'equal', 'same_as', 'm8n8', 'm8n8x4', 'add_16B_offset', 'make_lo_uniform', 'of', 'warpgroup',
           'next_tile', 'next_tile_stride', 'update_current_m_n_idx', 'alloc_tcgen05_mma_AB'}
# The builtins each form calls by name (the factory form also tuple, list, str and bool).
BUILTIN_CALLS = {'range', 'min', 'max', 'int', 'float', 'len', 'enumerate', 'zip', 'reversed', 'abs', 'divmod',
                 'any', 'all', 'sum', 'round'}
# A list's .append and .extend, accepted on a name whose every binding is a list display or comprehension.
LIST_METHODS = {'append', 'extend'}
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
# listed. Added after an over-rejection audit of the recorded episodes: tile.apply, tile.ewise,
# runtime_instr_desc, ThreadScope and the IKET markers under T.cuda/txl.cuda, and gpu_dp4a, dynamic, undef,
# MemoryScope, Range, TensorRegion (both roots) and Let, Layout, evaluate, stack_alloca (T only).
# Accepted in a narrowed form only (narrowed_violations): meta_var (the identity, so T.meta_var(f)(...)
# would call f), the let annotation (T.let[f] calls f at trace time), the constexpr marker (the parser strips
# it, leaving the call of its argument) and gpu_storage_sync (a scope string).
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
    'gpu_dp4a', 'dynamic', 'undef', 'MemoryScope', 'Range', 'TensorRegion', 'constexpr', 'gpu_storage_sync',
}
# Names of T that tirx-lite deliberately does not forward (txl.<name> raises AttributeError), so they are
# accepted as T.<name> only.
T_NAMES = {'TileLayout', 'TileLayout.from_iters', 'ComposeLayout', 'S[]', 'Let', 'Layout', 'evaluate', 'stack_alloca',
           'meta_var', 'let', 'let[]'}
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
    'tile.apply', 'tile.ewise', 'runtime_instr_desc', 'ThreadScope', 'iket.mark', 'iket.range_start',
    'iket.range_end', 'iket.range_push', 'iket.range_pop', 'iket.sentinel_token',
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

# Values that reach a call without a call node, and host introspection. These are deny rules, kept narrow so
# that no ordinary kernel is refused:
# - The TIRx parser calls a callable annotation (of a parameter, a return or an annotated assignment) while it
#   traces, and Python calls a decorator. Neither may be a Python builtin other than ANNOTATION_BUILTINS, nor a
#   call of anything but a T or txl name (or, for an annotation, a function defined in the file).
# - txl.kernel's check_ir=False and allowed_func_calls relax the low-level IR check; T.function and txl.kernel
#   accept no other options than check_ir=True.
# - DENIED_BUILTINS reach the host process, files, the interpreter or reflection; they are refused wherever they
#   are read. Every other builtin stays usable, also as a variable name.
# - yield and await: a generator's or coroutine's frame reaches its globals and builtins.
# - INTROSPECTION_ATTRIBUTES (and any co_*): frame, code and function internals.
# - PARSER_NAMES: names the parser puts in a T.function's namespace; inside a T.function a read of one the
#   file does not bind would reach the library modules.
ANNOTATION_BUILTINS = frozenset({'int', 'float', 'bool', 'str'})
DENIED_BUILTINS = frozenset({
    'exit', 'quit', 'breakpoint', 'help', 'credits', 'copyright', 'license', 'eval', 'exec', 'compile', 'open',
    'input', '__import__', 'getattr', 'setattr', 'delattr', 'globals', 'locals', 'vars', 'dir', 'memoryview',
    'type'})
INTROSPECTION_ATTRIBUTES = frozenset({
    'gi_frame', 'gi_code', 'f_globals', 'f_locals', 'f_builtins', 'f_back', 'f_code', 'cr_frame', 'ag_frame',
    'tb_frame', 'func_globals', 'func_code', 'func_closure'})
PARSER_NAMES = frozenset({'tvm', 'tvm_tirx', 'tirx', 'script', 'Axis', 'Tx'})
KERNEL_CONSTRUCTORS = ('T.function', 'txl.kernel')
# The LaunchConfig fields kernel source may set. The evaluator launches and times the kernel on its own stream;
# the other fields (stream, cooperative, priority, access_policy_window, events, ...) would change how or where
# the timed launch runs. LaunchConfig takes keywords only.
LAUNCH_CONFIG_FIELDS = frozenset({'grid', 'block', 'cluster', 'preferred_cluster', 'dynamic_smem_bytes',
                                  'programmatic_stream_serialization'})
UNSUPPORTED_SYNTAX = (ast.Yield, ast.YieldFrom, ast.Await)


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
    only the METHODS list allows, as it would be on a named variable. Calling a DSL call's result directly is
    a DSL call only for the kernel constructors (txl.kernel(...)(device)); T.meta_var(f)(...) would call f."""
    if isinstance(func, ast.Call):
        return dsl_chain(func.func) in KERNEL_CONSTRUCTORS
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


def dsl_aliases(tree):
    """{name: 'T' or 'txl'} for each name a plain assignment binds to T or txl (I = T)."""
    return {t.id: n.value.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Name) and n.value.id in ('T', 'txl')
            for t in n.targets if isinstance(t, ast.Name)}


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


def list_names(tree):
    """The names every binding of which in the file is a plain assignment of a list display or comprehension."""
    lists, other, plain = set(), set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
            for t in n.targets:
                plain.add(id(t))
                (lists if isinstance(n.value, (ast.List, ast.ListComp)) else other).add(t.id)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and id(n) not in plain:
            other.add(n.id)
        elif isinstance(n, ast.arg):
            other.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            other.add(n.name)
        elif isinstance(n, ast.alias):
            other.add((n.asname or n.name).split('.')[0])
    return lists - other


def list_call(call, lists):
    """Whether a call is .append or .extend of a name in list_names."""
    func = call.func
    return (isinstance(func, ast.Attribute) and func.attr in LIST_METHODS and isinstance(func.value, ast.Name)
            and func.value.id in lists)


def narrowed_violations(tree, aliases):
    """[(message, node)] for the DSL names accepted only in a narrowed form:
    - T.meta_var: called with exactly one positional argument, and that call not itself called;
    - T.constexpr / txl.constexpr: called with exactly one positional argument (that call not itself called),
      or bare as the annotation of a helper's parameter;
    - T.let: an annotation, bare or T.let[t] with t a DSL type or a dtype string;
    - T.gpu_storage_sync / txl.gpu_storage_sync: called with the one literal "shared" or "warp"."""
    parent = {id(c): n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    parameter_annotations = {id(a.annotation) for a in ast.walk(tree) if isinstance(a, ast.arg) and a.annotation}
    annotation_nodes = parameter_annotations | {id(n.annotation) for n in ast.walk(tree) if isinstance(n, ast.AnnAssign)} | {
        id(n.returns) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.returns is not None}
    found = []

    def single_call(node):
        call = parent.get(id(node))
        return (isinstance(call, ast.Call) and call.func is node and len(call.args) == 1 and not call.keywords
                and not isinstance(call.args[0], ast.Starred)
                and not (isinstance(parent.get(id(call)), ast.Call) and parent[id(call)].func is call))

    for n in ast.walk(tree):
        if not isinstance(n, ast.Attribute):
            continue
        name = dsl_chain(n, aliases)
        up = parent.get(id(n))
        if name == 'T.meta_var':
            if not single_call(n):
                found.append(('Unsupported use of T.meta_var: only T.meta_var(x), not called', n))
        elif name in ('T.constexpr', 'txl.constexpr'):
            if not (single_call(n) or id(n) in parameter_annotations):
                found.append((f'Unsupported use of {name}: only {name}(x), not called, or a parameter annotation', n))
        elif name == 'T.let':
            subscript = isinstance(up, ast.Subscript) and up.value is n
            node = up if subscript else n
            ok = id(node) in annotation_nodes and (not subscript or let_type(up.slice, aliases))
            if not ok:
                found.append(('Unsupported use of T.let: only as an annotation, T.let or T.let[<DSL type>]', n))
        elif name in ('T.gpu_storage_sync', 'txl.gpu_storage_sync'):
            call = up
            if not (single_call(n) and isinstance(call.args[0], ast.Constant) and call.args[0].value in ('shared', 'warp')):
                found.append((f'Unsupported use of {name}: only {name}("shared") or {name}("warp")', n))
    return found


LET_TYPES = {'Tensor', 'TensorMap', 'Ptr', 'ptr', 'handle', *DTYPES}


def let_type(node, aliases):
    """Whether T.let's subscript is a DSL type: a T/txl dtype or type name, bare or called, or a dtype string."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.Call):
        node = node.func
    name = dsl_chain(node, aliases)
    return name is not None and '.' in name and name.split('.', 1)[1] in LET_TYPES


def is_builtin(name):
    return name in dir(builtins) or name in ('exit', 'quit', 'help', 'copyright', 'credits', 'license')


def file_bindings(tree):
    """Every name the file binds anywhere (assignment and loop targets, parameters, defs, imports, :=, ...)."""
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.alias):
            names.add((n.asname or n.name).split('.')[0])
    return names


def annotation_violation(node, aliases, functions):
    """Whether an annotation is refused: a builtin other than ANNOTATION_BUILTINS, or a call of anything but a T
    or txl name or a function of the file. Anything else (DSL types, names, strings, subscripts) is left alone."""
    if isinstance(node, ast.Name):
        return is_builtin(node.id) and node.id not in ANNOTATION_BUILTINS
    if isinstance(node, ast.Call):
        func = node.func
        return not (dsl_chain(func, aliases) is not None or isinstance(func, ast.Name) and func.id in functions)
    return False


def host_value_violations(tree, aliases):
    """[(message, node)] for the deny rules above (the comment of ANNOTATION_BUILTINS)."""
    functions = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    bound = file_bindings(tree)
    found = []
    for n in ast.walk(tree):
        annotations = []
        if isinstance(n, ast.arg) and n.annotation is not None:
            annotations.append(n.annotation)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.returns is not None:
            annotations.append(n.returns)
        elif isinstance(n, ast.AnnAssign):
            annotations.append(n.annotation)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == '__annotations__'
                                               for t in n.targets) and isinstance(n.value, ast.Dict):
            annotations += [v for v in n.value.values if v is not None]
        for a in annotations:
            if annotation_violation(a, aliases, functions):
                found.append(('Unsupported annotation: ' + ast.unparse(a)[:80], a))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in n.decorator_list:
                if (isinstance(d, ast.Name) and is_builtin(d.id)
                        or isinstance(d, ast.Call) and dsl_chain(d.func, aliases) is None):
                    found.append(('Unsupported decorator: ' + ast.unparse(d)[:80], d))
        if isinstance(n, ast.Call) and dsl_chain(n.func, aliases) in KERNEL_CONSTRUCTORS:
            for keyword in n.keywords:
                if keyword.arg == 'allowed_func_calls' or keyword.arg == 'check_ir' and not (
                        isinstance(keyword.value, ast.Constant) and keyword.value.value is True):
                    found.append((f'Unsupported {dsl_chain(n.func, aliases)} option: ' + ast.unparse(keyword)[:80],
                                  keyword))
        if isinstance(n, ast.Call) and dsl_chain(n.func, aliases) in ('T.cuda.LaunchConfig', 'txl.cuda.LaunchConfig'):
            for argument in [*n.args, *(k for k in n.keywords if k.arg not in LAUNCH_CONFIG_FIELDS)]:
                found.append(('Unsupported LaunchConfig argument: ' + ast.unparse(argument)[:80], argument))
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in DENIED_BUILTINS:
            found.append(('Unsupported builtin name: ' + n.id, n))
        if isinstance(n, UNSUPPORTED_SYNTAX):
            found.append(('Unsupported Python syntax: ' + type(n).__name__, n))
        if isinstance(n, ast.Attribute) and (n.attr in INTROSPECTION_ATTRIBUTES or n.attr.startswith('co_')):
            found.append(('Unsupported introspection attribute: ' + n.attr, n))
    # Inside a T.function (decorated with it or passed to it), a parser name the file does not bind.
    roots = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and any(
        dsl_chain(d.func if isinstance(d, ast.Call) else d, aliases) == 'T.function' for d in n.decorator_list)]
    applied = {a.id for n in ast.walk(tree) if isinstance(n, ast.Call) and 'T.function' in (
        dsl_chain(n.func, aliases), isinstance(n.func, ast.Call) and dsl_chain(n.func.func, aliases))
        for a in n.args if isinstance(a, ast.Name)}
    roots += [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in applied]
    seen = set()
    for root in roots:
        for part in [*root.body, root.args, *([root.returns] if root.returns else [])]:
            for n in ast.walk(part):
                if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in PARSER_NAMES
                        and n.id not in bound and id(n) not in seen):
                    seen.add(id(n))
                    found.append(('Unsupported name: ' + n.id, n))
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
    lists = list_names(tree)
    descriptor_offsets = set()
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Tuple) and len(node.targets[0].elts) == 2
                and isinstance(node.targets[0].elts[1], ast.Name)
                and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == 'encode'):
            descriptor_offsets.add(node.targets[0].elts[1].id)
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
        if isinstance(n, ast.Attribute) and (n.attr.startswith('_') or n.attr in FORBIDDEN):
            refuse('Unsupported attribute: ' + n.attr, n)
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func)
            allowed = name in {'mma_shared_layout', 'SMEMPool', *BUILTIN_CALLS} | helper_names
            allowed |= list_call(n, lists)
            allowed |= name in descriptor_offsets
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
    for message, node in host_value_violations(tree, dsl_aliases(tree)) + narrowed_violations(tree, dsl_aliases(tree)):
        refuse(message, node)
    raise_violations(violations)
    return tree
