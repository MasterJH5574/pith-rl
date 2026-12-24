"""Ends a Python iteration over a TIRx value, which would never end by itself.

A TIRx value has items (`regs[0]`) but no length and no iterator, so Python's `for r in regs` and `f(*regs)` ask for
item 0, 1, 2, ... without end. harness_check.py stops such a load by its memory limit and names the line; run_kernel.py
and a plain import of the kernel ran to their time limit (run 5486805.1457, episode 19: three commands of 900 s). Here the
iteration itself ends, with harness_check.py's text (ENDLESS).

run_kernel.py calls install(). In an episode's sandbox this file is also seeded as sitecustomize.py (run_tool.py), so every
Python a command starts has it. The CPU gate and the build of a candidate never load it. Only an iteration ends: an index that
the source writes (`x[70000]`) is never refused, nor is an iteration that something else stops before LIMIT items.
"""
import sys

LIMIT = 65536
MODULE = 'tvm_tirx.ir.expr'
# harness_check.ENDLESS (test_endless_iteration requires them to match).
ENDLESS = ('line {line}: `{code}`: `{name}` is a TIRx value, which Python cannot iterate over or unpack{how}: it has '
           'no length that Python can see, so the iteration never ends. Name its elements by index: {name}[0], '
           '{name}[1], ...')
UNNAMED = ('line {line}: `{code}`: Python iterates over a TIRx value here: it has no length that Python can see, so the '
           'iteration never ends. Name its elements by index.')


def subscript(frame):
    """Whether the frame is at an index its source writes, x[i], and not at an iteration."""
    import dis
    code, at = frame.f_code.co_code, frame.f_lasti
    while at > 0 and dis.opname[code[at]] == 'CACHE':  # Python 3.12 stops in the instruction's cache entries
        at -= 2
    return dis.opname[code[at]] in ('BINARY_SUBSCR', 'BINARY_OP')


def message(value, frame):
    """ENDLESS for the iteration over value that frame, or a library it called, runs."""
    import ast
    inner = frame
    while frame.f_back is not None and 'site-packages' in frame.f_code.co_filename:
        frame = frame.f_back
    if 'site-packages' in frame.f_code.co_filename:
        frame = inner
    line, text = frame.f_lineno, ''
    try:
        with open(frame.f_code.co_filename, encoding='utf-8') as file:
            source = file.read()
        text = source.splitlines()[line - 1].strip()[:160]
        at = [node for node in ast.walk(ast.parse(source)) if getattr(node, 'lineno', line + 1) <= line <= node.end_lineno]
        # Then the whole statement: the script builder runs a call of several lines as if at its first.
        whole = max((node for node in at if isinstance(node, ast.stmt)), key=lambda node: (node.lineno, -node.end_lineno))
        nodes = at + [node for node in ast.walk(whole) if node not in at]
    except (OSError, ValueError, SyntaxError, IndexError):
        nodes = []
    variables = {**frame.f_globals, **frame.f_locals}
    starred = {id(node.value) for node in nodes if isinstance(node, ast.Starred)}
    named = [node for node in nodes if isinstance(node, ast.Name) and variables.get(node.id) is value]
    # `for r in acc[0:4]`: the value has no name of its own.
    uses = [node.iter for node in nodes if isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.iter, ast.Subscript)]
    uses += [node.value for node in nodes if isinstance(node, ast.Starred) and isinstance(node.value, ast.Subscript)]
    found = named[0] if named else uses[0] if frame is inner and len(uses) == 1 else None
    if found is None:
        return UNNAMED.format(line=line, code=text)
    name = ast.unparse(found)
    return ENDLESS.format(line=line, code=text, name=name, how=f' (`*{name}`)' if id(found) in starred else '')


def guard(kind, limit=LIMIT):
    """Give the class kind a __getitem__ that ends an iteration at item `limit`."""
    original, following = kind.__getitem__, {}

    def __getitem__(self, index):
        if type(index) is int:
            if index == 0:
                if len(following) >= 64:
                    following.clear()  # an iteration forgotten here only goes on as before
                following[id(self)] = 1
            elif following.get(id(self)) == index:
                following[id(self)] = index + 1
                if index >= limit and not subscript(sys._getframe(1)):
                    del following[id(self)]
                    raise TypeError(message(self, sys._getframe(1)))
        return original(self, index)
    __getitem__.__doc__, __getitem__.guarded = original.__doc__, True
    kind.__getitem__ = __getitem__


def guard_module(module):
    kind = getattr(module, 'Expr', None)
    if kind is not None and not getattr(kind.__getitem__, 'guarded', False):
        guard(kind)


class Finder:
    """Guards MODULE as it is imported, and changes no other import."""
    endless_iteration = True

    def find_spec(self, name, path=None, target=None):
        if name != MODULE:
            return None
        sys.meta_path.remove(self)
        for finder in list(sys.meta_path):
            spec = finder.find_spec(name, path, target) if hasattr(finder, 'find_spec') else None
            if spec is not None:
                break
        else:
            return None
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            guard_module(module)
        spec.loader.exec_module = exec_module
        return spec


def install():
    """Guard TIRx values, now or when tvm_tirx is imported."""
    if MODULE in sys.modules:
        guard_module(sys.modules[MODULE])
    elif not any(getattr(finder, 'endless_iteration', False) for finder in sys.meta_path):
        sys.meta_path.insert(0, Finder())


if __name__ == 'sitecustomize':
    try:
        install()
    except Exception:  # a command's Python starts whatever happens here
        pass
