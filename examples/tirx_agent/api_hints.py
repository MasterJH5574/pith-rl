"""'Did you mean ...?' for a kernel whose trace or load failed on a T/txl name that does not exist.

API feedback only: it adds the closest existing names to the error text the model reads (evaluate's tool
result, the GPU tools' output); it changes no verdict, reward or record. The names are the public names of
the DSL libraries listed in the committed API index (setup/tirx-b200/docs/v12j/TIRX_API_INDEX.md), with txl's
forwarding to T (txl.<name> for T.<name>, txl.cuda.<name> for T.cuda.<name>), less the routes the source
contract denies. harness_check.name_hint does the same in the sandbox from the live libraries.
"""
import ast
import difflib
import functools
import importlib.util
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
INDEX = BASE / 'docs/v12j/TIRX_API_INDEX.md'
CUTOFF = 0.75
SHOWN = 3
MISSING = (re.compile(r"has no attribute '(\w+)'"), re.compile(r"does not expose '(\w+)'"),
           re.compile(r"txl\.cuda\.(\w+) is retired"))
UNDEFINED = re.compile(r"NameError: name '(\w+)' is not defined")
HINT = '{name} does not exist; did you mean {names}?'
# The T and T.cuda names txl and txl.cuda do not forward (tirx-lite refuses or retires them; read with getattr in
# the image), so a hint never names txl.<one of these>.
TXL_REFUSED = frozenset({'Bind', 'Cast', 'ComposeLayout', 'Layout', 'Let', 'S', 'TileLayout', 'alloc_shared', 'evaluate',
                         'function', 'function_', 'inline', 'ir', 'ir_builder', 'jit', 'let', 'meta_class', 'meta_var',
                         'tile', 'tmem'})
TXL_CUDA_REFUSED = frozenset({'any_sync', 'atomic_add', 'atomic_cas', 'ballot_sync', 'reduce_add_sync_u32',
                              'reduce_min_sync_u32', 'syncthreads_and', 'syncthreads_or'})


def _contract():
    spec = importlib.util.spec_from_file_location('exploration_contract_for_hints', BASE / 'exploration_contract.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@functools.lru_cache(maxsize=1)
def names(index=INDEX):
    """The existing T/txl names: the API index's, txl's forwarded ones, less the denied routes."""
    listed = set(re.findall(r'^- `((?:T|txl)(?:\.\w+)+)', Path(index).read_text(), re.M)) if Path(index).is_file() else set()
    for name in list(listed):
        if name.startswith('T.cuda.') and name.count('.') == 2 and name[len('T.cuda.'):] not in TXL_CUDA_REFUSED:
            listed.add('txl.cuda.' + name[len('T.cuda.'):])
        elif name.startswith('T.') and name.count('.') == 1 and name[2:] not in TXL_REFUSED:
            listed.add('txl.' + name[2:])
    contract = _contract()
    return frozenset(n for n in listed if not any(n == m or n.startswith(m + '.') for m in contract.MODULE_CHAINS)
                     and not any(contract.denied_name(part) for part in n.split('.')[1:]))


def _chains(source):
    """Every T/txl attribute chain the source spells (outermost nodes only)."""
    try:
        tree = ast.parse(source or '')
    except SyntaxError:
        return set(re.findall(r'\b(?:T|txl)(?:\.\w+)+', source or ''))
    found = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            parts, node = [], n
            while isinstance(node, ast.Attribute):
                parts.append(node.attr)
                node = node.value
            if isinstance(node, ast.Name) and node.id in ('T', 'txl'):
                found.add('.'.join([node.id, *reversed(parts)]))
    return found


def closest(name, existing):
    """Up to SHOWN existing names under the same root as name that difflib rates at least CUTOFF similar."""
    root = name.split('.', 1)[0]
    return [n for n in difflib.get_close_matches(name, sorted(e for e in existing if e.split('.', 1)[0] == root),
                                                 SHOWN, CUTOFF) if n != name]


def _phrase(found):
    return found[0] if len(found) == 1 else ', '.join(found[:-1]) + ' or ' + found[-1]


def hint(error, source, existing=None):
    """One line naming the closest existing names for each missing T/txl name the error reports, or ''."""
    existing = names() if existing is None else existing
    text = str(error or '')
    lines = []
    missing = {m for pattern in MISSING for m in pattern.findall(text)}
    for chain in sorted(c for c in _chains(source) if c.rsplit('.', 1)[-1] in missing and c not in existing):
        # The prefix of a missing chain that does not exist: the name to correct.
        parts = chain.split('.')
        name = next(('.'.join(parts[:i]) for i in range(2, len(parts) + 1) if '.'.join(parts[:i]) not in existing
                     and parts[i - 1] in missing), chain)
        found = closest(name, existing)
        if found and HINT.format(name=name, names=_phrase(found)) not in lines:
            lines.append(HINT.format(name=name, names=_phrase(found)))
    for name in UNDEFINED.findall(text):
        leaves = {}
        for e in existing:
            leaves.setdefault(e.rsplit('.', 1)[-1], []).append(e)
        found = [full for leaf in difflib.get_close_matches(name, sorted(leaves), SHOWN, CUTOFF)
                 for full in sorted(leaves[leaf])][:SHOWN]
        if found:
            lines.append(HINT.format(name=name, names=_phrase(found)))
    return ' '.join(lines)


def with_hint(error, source, existing=None):
    """The error with its hint first, unless it already has one."""
    if 'did you mean' in str(error or '').lower():
        return error
    found = hint(error, source, existing)
    return f'{found}\n{error}' if found else error
