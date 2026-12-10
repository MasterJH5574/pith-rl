"""Rewrite a registry oracle's numsim_case without its case generator (strip_sandbox_oracles.py).

numsim_case() returns one named case of cases(0), which generates every correctness case the judge
runs. This builds a numsim_case that makes only that case: the statements of the case's own block
(from the generator statement after the previous case's yield up to its yield, with the loop
variables of its iteration bound), the earlier statements that block needs, and the random
generator's state at the start of the block (read by running the trusted generator up to that
case), so the values are those of the original. Needs NumPy (run with the controller venv).
"""
import ast
import builtins
import copy
import importlib
import sys

ORACLE_GENERATOR = 'cases'


def _target(tree):
    """The case name numsim_case() selects: ... if name == '<target>' ..."""
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'numsim_case')
    for node in ast.walk(function):
        if isinstance(node, ast.Compare) and isinstance(node.comparators[0], ast.Constant):
            return node.comparators[0].value
    raise ValueError('numsim_case does not select a case by name')


def _function(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def _body(function):
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return body


def _imports(tree):
    """{local name: (module, attribute or None)} of a module's imports."""
    found = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                found[alias.asname or alias.name] = (node.module, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found[alias.asname or alias.name] = (alias.name, None)
    return found


def generator(trees, file):
    """(generator module file, its FunctionDef, {parameter: argument expression in `file`}) of
    `file`'s cases(), following one `return other(...)` to a generator in another mounted file."""
    tree = trees[file]
    cases = _function(tree, ORACLE_GENERATOR)
    body = _body(cases)
    binding = {cases.args.args[0].arg: ast.Constant(0)}
    if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Call):
        call = body[0].value
        imports = _imports(tree)
        if isinstance(call.func, ast.Name):
            name = call.func.id
            module, attribute = imports.get(name, (file.removesuffix('.py'), name))
        elif isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            module, attribute = imports[call.func.value.id][0], call.func.attr
        else:
            raise ValueError(f'{file}: unsupported cases() call')
        target = trees[module + '.py']
        function = _function(target, attribute)
        params = [a.arg for a in function.args.args]
        arguments = [binding[a.id] if isinstance(a, ast.Name) and a.id in binding else a for a in call.args]
        return module + '.py', function, dict(zip(params, arguments, strict=True))
    return file, cases, binding


def _contains_yield(statement):
    return any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(statement))


def _yield_name(statement):
    """The name expression of a `yield name, value` statement, or None."""
    if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Yield)
            and isinstance(statement.value.value, ast.Tuple) and len(statement.value.value.elts) == 2):
        return statement.value.value.elts[0]
    return None


def _iterations(loop):
    """[{loop variable: value}] of a for loop over a literal sequence or enumerate(literal)."""
    iterable, target = loop.iter, loop.target
    def constant(node):
        # A sequence of constants and arithmetic on them (e.g. (2.0**-3.5, 2.0**-0.5)): no names.
        if any(isinstance(n, ast.Name) for n in ast.walk(node)):
            raise ValueError('a loop over a non-constant sequence is not supported')
        return eval(compile(ast.Expression(node), '<loop>', 'eval'), {'__builtins__': {}})
    if isinstance(iterable, ast.Call) and isinstance(iterable.func, ast.Name) and iterable.func.id == 'enumerate':
        values = list(enumerate(constant(iterable.args[0])))
    else:
        values = list(constant(iterable))
    if isinstance(target, ast.Name):
        return [{target.id: value} for value in values]
    if not all(isinstance(e, ast.Name) for e in target.elts):
        raise ValueError('nested loop targets are not supported')
    return [dict(zip((e.id for e in target.elts), value, strict=True)) for value in values]


def _matches(name_node, target, env):
    if isinstance(name_node, ast.Constant):
        return name_node.value == target
    if isinstance(name_node, ast.JoinedStr):
        return eval(compile(ast.Expression(name_node), '<name>', 'eval'), {}, dict(env)) == target
    return False


def locate(function, target):
    """(prefix statements, block statements, loop bindings) of the case `target` in `function`."""
    body = _body(function)
    for index, statement in enumerate(body):
        name = _yield_name(statement)
        if name is not None and _matches(name, target, {}):
            start = max((i + 1 for i in range(index) if _contains_yield(body[i])), default=0)
            return body[:start], body[start:index + 1], {}
        if isinstance(statement, ast.For) and _contains_yield(statement):
            for env in _iterations(statement):
                inner = statement.body
                for position, child in enumerate(inner):
                    child_name = _yield_name(child)
                    if child_name is not None and _matches(child_name, target, env):
                        start = max((i + 1 for i in range(position) if _contains_yield(inner[i])), default=0)
                        return body[:index], inner[start:position + 1], env
    raise ValueError(f'case {target!r} not found in {function.name}')


def _bound(statements):
    names = set()
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, ast.arg):
                names.add(node.arg)
    return names


def _loads(statements):
    return {n.id for s in statements for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def captured_state(oracle_module, target):
    """The state of the generator's NumPy random generator when its iteration reaches `target`'s
    block (None when it is the first case: the generator then starts from its seed)."""
    import numpy as np
    module = importlib.import_module(oracle_module)
    made = []
    original = np.random.default_rng

    def recording(*args, **kwargs):
        rng = original(*args, **kwargs)
        made.append(rng)
        return rng
    np.random.default_rng = recording
    try:
        cases = module.cases(0)
        state = None
        for _ in range(10_000):
            if len(made) > 1:
                raise ValueError(f'{oracle_module}: cases() makes more than one random generator')
            before = copy.deepcopy(made[0].bit_generator.state) if made else None
            name, _ = next(cases)
            if name == target:
                state = before
                break
        else:
            raise ValueError(f'{oracle_module}: case {target!r} not reached')
    finally:
        np.random.default_rng = original
    return state


def numsim_function(trees, file, state_of=captured_state):
    """(the new numsim_case FunctionDef for `file`, [(module, name)] it imports from another file)."""
    target = _target(trees[file])
    generator_file, function, binding = generator(trees, file)
    prefix, block, loop = locate(function, target)
    final = block[-1]
    value = final.value.value.elts[1]
    block = block[:-1] + [ast.Return(ast.Tuple([ast.Constant(target), value], ast.Load()))]
    # Earlier statements the block needs (names it reads that it does not bind itself), transitively.
    needed = _loads(block) - _bound(block)
    kept = []
    for statement in reversed(prefix):
        if _contains_yield(statement):
            continue
        if _bound([statement]) & needed:
            kept.insert(0, statement)
            needed |= _loads([statement])
    state = state_of(file.removesuffix('.py'), target)
    used_names = _loads(kept + block)
    statements = [ast.Assign([ast.Name(p, ast.Store())], arg) for p, arg in binding.items()
                  if p in used_names and not (isinstance(arg, ast.Name) and arg.id == p)]
    statements += copy.deepcopy(kept)
    if state is not None and 'rng' not in _loads(kept + block):
        state = None  # the block draws nothing: where the generator stands does not matter
    if state is not None:
        rng = next(iter({n.id for s in kept for n in ast.walk(s) if isinstance(n, ast.Name)
                         and isinstance(n.ctx, ast.Store) and n.id == 'rng'}), None)
        if rng is None:
            raise ValueError(f'{file}: the case block needs a random generator named rng')
        statements.append(ast.Assign([ast.Attribute(ast.Attribute(ast.Name('rng', ast.Load()), 'bit_generator',
                                                                  ast.Load()), 'state', ast.Store())],
                                     ast.Constant(None)))
        statements[-1].value = ast.parse(repr(state), mode='eval').body
    statements += [ast.Assign([ast.Name(k, ast.Store())], ast.parse(repr(v), mode='eval').body) for k, v in loop.items()]
    statements += copy.deepcopy(block)
    new = ast.FunctionDef('numsim_case', ast.arguments([], [], None, [], [], None, []), statements, [], None,
                          type_params=[])
    ast.fix_missing_locations(new)
    imports = []
    if generator_file != file:
        free = _loads(statements) - _bound(statements) - set(dir(builtins))
        own = {n for s in trees[file].body for n in _bound([s]) if not isinstance(s, (ast.FunctionDef,))} | {
            s.name for s in trees[file].body if isinstance(s, (ast.FunctionDef, ast.ClassDef))} | set(_imports(trees[file]))
        source_globals = {s.name for s in trees[generator_file].body if isinstance(s, (ast.FunctionDef, ast.ClassDef))} | {
            n for s in trees[generator_file].body if isinstance(s, (ast.Assign, ast.AnnAssign)) for n in _bound([s])}
        source_imports = _imports(trees[generator_file])
        for name in sorted(free):
            if name in source_globals and name not in binding:
                if name in own:
                    raise ValueError(f'{file}: {name} names a different thing here than in {generator_file}')
                imports.append((generator_file.removesuffix('.py'), name, None))
            elif name in source_imports and name not in own:
                # A module the generator's file imports (numpy as np, say): the same import here.
                imports.append((*source_imports[name], name))
    new = fold_constants(new, trees[file], trees[generator_file] if generator_file != file else None)
    return new, imports


def _numeric_constants(tree):
    """{name: number} of a module's top-level names bound to numeric literals (or tuples of them)."""
    found = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target, value = statement.targets[0], statement.value
            try:
                literal = ast.literal_eval(value)
            except ValueError:
                continue
            if isinstance(target, ast.Name) and isinstance(literal, (int, float)) and not isinstance(literal, bool):
                found[target.id] = literal
            elif isinstance(target, ast.Tuple) and isinstance(literal, tuple) and len(literal) == len(target.elts):
                for element, number in zip(target.elts, literal):
                    if isinstance(element, ast.Name) and isinstance(number, (int, float)) and not isinstance(number, bool):
                        found[element.id] = number
    return found


class _Fold(ast.NodeTransformer):
    """Module numeric constants inlined, and arithmetic on constants evaluated."""
    def __init__(self, constants, local):
        self.constants, self.local = constants, local

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self.constants and node.id not in self.local:
            return ast.copy_location(ast.Constant(self.constants[node.id]), node)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant):
            try:
                value = eval(compile(ast.Expression(node), '<fold>', 'eval'), {'__builtins__': {}})
            except Exception:
                return node
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return ast.copy_location(ast.Constant(value), node)
        return node

    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        if isinstance(node.operand, ast.Constant) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = eval(compile(ast.Expression(node), '<fold>', 'eval'), {'__builtins__': {}})
            return ast.copy_location(ast.Constant(value), node)
        return node


def fold_constants(function, tree, generator_tree=None):
    """numsim_case with the module's numeric constants inlined and folded, so a constant only the
    other cases used (a limit, a bound) does not stay in the file for this one."""
    constants = _numeric_constants(tree)
    if generator_tree is not None:
        # Names of the generator's own module that the caller does not have mean that module's values.
        constants = {**{k: v for k, v in _numeric_constants(generator_tree).items() if k not in constants},
                     **constants}
    folded = _Fold(constants, _bound(function.body)).visit(copy.deepcopy(function))
    return ast.fix_missing_locations(folded)


def rewrite(trees, file, state_of=captured_state):
    """`file`'s tree with numsim_case replaced (numsim_function) and the imports it needs added."""
    tree = copy.deepcopy(trees[file])
    new, imports = numsim_function(trees, file, state_of)
    tree.body = [new if isinstance(s, ast.FunctionDef) and s.name == 'numsim_case' else s for s in tree.body]
    for module, name, local in imports:
        position = max(i + 1 for i, s in enumerate(tree.body) if isinstance(s, (ast.Import, ast.ImportFrom)))
        if name is None:
            statement = ast.Import([ast.alias(module, None if local == module else local)])
        else:
            statement = ast.ImportFrom(module, [ast.alias(name, None if local in (None, name) else local)], 0)
        tree.body.insert(position, statement)
    ast.fix_missing_locations(tree)
    return tree


if __name__ == '__main__':
    sys.exit('use strip_sandbox_oracles.py')
