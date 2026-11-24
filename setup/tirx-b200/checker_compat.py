"""Conservative representation lowering for the rc0 native checker.

The checker still does not model vectorized For nodes. Only independent stores
into ordinary contiguous tensors are scalarized; GPU compilation uses the
original function. Unknown aliasing, effects and layouts remain unsupported.
"""

class CheckerUnsupportedError(ValueError):
    pass


def normalize_for_checks(func):
    import tvm_tirx as tvm
    from tvm_ffi import structural_equal
    from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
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
    return normalized, {'native_rc0':True,'vectorized_loops_scalarized':len(loops),'gpu_ir_unchanged':True}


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
