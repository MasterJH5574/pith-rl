"""Write the flat API index of the sandbox's DSL libraries: every public name of tirx-lite (txl.*),
of its PTX instruction namespace (txl.ptx.*, from the T.ptx instruction table it wraps) and of the
TIRx script namespace (T.*), with its kind, signature, first docstring line and defining file.

The listing is mechanical: it is read from the installed libraries, never written by hand, and says
nothing about which names suit a task. Run it with the sandbox image's Python (the libraries are
there, not in the controller venv), for example as a command in a TIRx sandbox:

    python build_api_index.py > TIRX_API_INDEX.md

then commit the output as setup/tirx-b200/docs/TIRX_API_INDEX.md. task_registry.task_mounts
mounts that file at /opt/tirx-docs/TIRX_API_INDEX.md in every registry task's sandbox, pinned by
the executor, so it ships with a re-promotion; rerun it whenever the image's libraries change.
With --literal it writes the index of knowledge-base option api_index_literal, committed as
setup/tirx-b200/docs/v12j/TIRX_API_INDEX.md.

Either index lists only the names the source contract accepts in kernel source
(exploration_contract.accepted_dsl_name, read from this checkout), and a namespace only when names
under it are accepted, so the index never shows a name that evaluate would refuse (CONTRACT_NOTE).
"""
import argparse
import importlib
import inspect
import itertools
import sys

HEADER = """# TIRx API index

A generated listing of the public names of the installed DSL libraries: `txl` is
`import tirx_kernels.tirx_lite as txl`, `T` is `from tvm_tirx.script import tirx as T`.
Each line gives the name, its kind, its signature where Python reports one, the first line
of its docstring, and the file that defines it (under the venv's site-packages). It lists
module-level public names and every `txl.ptx` call form; members of classes and deeper
attributes are not listed. Search with `rg -n 'NAME' /opt/tirx-docs/TIRX_API_INDEX.md`.
"""
# With the contract filter (main): what the index leaves out, and where else such names appear.
CONTRACT_NOTE = """
It lists only the names kernel source may use: those the source contract accepts
(`DSL_NAMES` in /opt/exploration_contract.py) and every `txl.ptx`/`T.ptx` instruction; a
namespace such as `txl.cuda` is listed for the names under it. The factory form's
tensor-map encode, `T.call_packed("runtime.cuTensorMapEncodeTiled", ...)`, is described in
the task guide. The reference kernels and notes elsewhere under /opt/tirx-docs also use
names outside this list, such as host calls (`txl.cuda.func_call`), `txl.cuda.printf`, the
`txl.cuda.iket` profiling markers and `txl.nvshmem`; evaluate and the CPU checks refuse
them in kernel source.
"""
# --literal (knowledge-base option api_index_literal) lists, under each txl.ptx form, its literal
# spellings: every combination of its required slots' choices, alone and with one choice of one optional
# slot. A form's every spelling would be millions of lines (ld alone has 2.6 million); these are the
# ones that name each modifier in its place, so a search for a name as code spells it finds its form.
LITERAL_NOTE = ('Under each form, its literal spellings are listed: every combination of its required '
                'slots, alone and with one choice of one optional slot; each takes the operands of its form.')
DOC_CHARS = 140
# The Enroot worker refuses a pinned specification file over enroot_worker.SPEC_FILE_LIMIT (4 MiB);
# the index stays below it (the literal spellings take about 2.4 MB).
INDEX_LIMIT = 1024 * 1024
LITERAL_INDEX_LIMIT = 3_500_000


def first_line(obj):
    doc = inspect.getdoc(obj) if not isinstance(obj, (int, float, str, bytes, tuple, list, dict)) else None
    line = (doc or '').strip().split('\n', 1)[0].strip()
    return line if len(line) <= DOC_CHARS else line[:DOC_CHARS - 3] + '...'


def signature(obj):
    if not callable(obj):
        return ''
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return '(...)'


def kind(obj):
    if inspect.ismodule(obj):
        return 'module'
    if inspect.isclass(obj):
        return 'class'
    if inspect.isfunction(obj) or inspect.isbuiltin(obj) or inspect.ismethod(obj):
        return 'function'
    if callable(obj):
        return 'callable'
    return type(obj).__name__


def origin(obj, roots):
    """The file that defines obj, relative to the first of roots it lies under; '' when unknown."""
    try:
        path = inspect.getsourcefile(obj if inspect.ismodule(obj) or inspect.isclass(obj) or inspect.isroutine(obj)
                                     else type(obj))
    except (TypeError, OSError):
        return ''
    if not path:
        return ''
    for root in roots:
        if path.startswith(root):
            return path[len(root):].lstrip('/')
    return path


def public(obj):
    try:
        names = dir(obj)
    except Exception:  # noqa: BLE001 - a namespace that cannot list itself lists nothing
        return []
    return sorted(name for name in names if not name.startswith('_'))


def contract_filter():
    """keep(name): whether the index lists a name, by this checkout's source contract: a name kernel source
    may use (exploration_contract.accepted_dsl_name), or a namespace with such names under it."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'exploration_contract.py'
    spec = importlib.util.spec_from_file_location('exploration_contract_for_index', path)
    contract = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(contract)
    names = sorted(contract.DSL_NAMES) + [table + '.' for table in contract.INSTRUCTION_TABLES]

    def keep(name):
        return contract.accepted_dsl_name(name) or any(n.startswith((name + '.', name + '[')) for n in names)
    return keep


def namespace_lines(prefix, obj, roots, depth=1, seen=None, keep=None):
    """One line per public name of obj, and (to `depth` levels) of the namespaces among them that
    belong to the same package; with keep, only the names keep(name) accepts."""
    seen = set() if seen is None else seen
    lines, nested = [], []
    package = (getattr(obj, '__name__', '') or '').split('.')[0]
    for name in public(obj):
        if keep is not None and not keep(f'{prefix}.{name}'):
            continue
        try:
            value = getattr(obj, name)
        except Exception as error:  # noqa: BLE001 - recorded, not fatal
            lines.append(f'- `{prefix}.{name}`: unreadable ({type(error).__name__})')
            continue
        where = origin(value, roots)
        text = f'- `{prefix}.{name}{signature(value)}` ({kind(value)})'
        doc = first_line(value)
        lines.append(text + (f': {doc}' if doc else '') + (f' [{where}]' if where else ''))
        own = (getattr(value, '__name__', '') or '').split('.')[0] == package if inspect.ismodule(value) else False
        if depth > 0 and own and id(value) not in seen:
            seen.add(id(value))
            nested.append((f'{prefix}.{name}', value))
    for name, value in nested:
        inner = namespace_lines(name, value, roots, depth - 1, seen, keep)
        if inner:
            lines += ['', f'### `{name}`', ''] + inner
    return lines


def literal_names(head, slots, escape):
    """The literal spellings of one form (head plus its slots in order): every combination of the
    required slots' choices, alone and with one choice of one optional slot, in that order, once each."""
    required = [i for i, slot in enumerate(slots) if not slot.optional]
    names = []
    for combination in itertools.product(*(slots[i].choices for i in required)):
        chosen = dict(zip(required, combination))
        variants = [chosen] + [{**chosen, i: choice} for i, slot in enumerate(slots) if slot.optional
                               for choice in slot.choices]
        for variant in variants:
            names.append(head + ''.join(f'.{escape(variant[i])}' for i in range(len(slots)) if i in variant))
    return list(dict.fromkeys(names))


def ptx_lines(prefix, table, escape=lambda token: token, literal=False):
    """One line per call form of each PTX instruction family of the table: its modifier slots and operands.
    escape spells a token as an attribute (the table's escape_token: a Python keyword gains a
    trailing underscore). literal adds, under each form, its literal_names."""
    families = {}
    for entry in table.values():
        families.setdefault(entry.family, []).append(entry)
    lines = []
    for family in sorted(families):
        forms = []
        for entry in families[family]:
            operands = []
            for slot in entry.operands:
                if getattr(slot, 'kind', None) == 'imm' and getattr(slot, 'literal', None) is not None:
                    continue
                lanes = slot.lanes
                operands.append(f'{slot.name}[...]' if callable(lanes) else
                                ', '.join(f'{slot.name}{i}' for i in range(lanes)) if lanes > 1 else slot.name)
            slots = ''.join(f".{{{'|'.join(escape(choice) for choice in slot.choices)}}}" + ('?' if slot.optional else '')
                             for slot in entry.slots)
            form = f'{prefix}.{escape(family)}{slots}(' + ', '.join(operands) + ')'
            names = literal_names(f'{prefix}.{escape(family)}', entry.slots, escape) if literal else []
            forms.append((form, tuple(names)))
        for form, names in dict.fromkeys(forms):
            lines.append(f'- `{form}`')
            lines += [f'  - `{name}`' for name in names]
    return lines


def build(txl, script, table, roots, escape=lambda token: token, literal=False, keep=None):
    lines = [HEADER + (CONTRACT_NOTE if keep is not None else ''), '## `txl` (tirx_kernels.tirx_lite)', '']
    lines += namespace_lines('txl', txl, roots, keep=keep)
    lines += ['', '## `txl.ptx` instruction families', '',
              'Each form is `txl.ptx.<family>.<modifier>...(<operands>)`: `.{a|b}` is one attribute chosen '
              'from a slot, in the order shown, and `?` marks an optional slot. `T.ptx` has the same '
              'families.' + (' ' + LITERAL_NOTE if literal else ''), '']
    lines += ptx_lines('txl.ptx', table, escape, literal)
    lines += ['', '## `T` (tvm_tirx.script.tirx)', '']
    lines += namespace_lines('T', script, roots, keep=keep)
    text = '\n'.join(lines) + '\n'
    limit = LITERAL_INDEX_LIMIT if literal else INDEX_LIMIT
    if len(text.encode()) > limit:
        raise ValueError(f'The API index is {len(text.encode())} bytes, over its {limit}-byte limit')
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--literal', action='store_true', help='list each txl.ptx form\'s literal spellings')
    args = parser.parse_args(argv)
    txl = importlib.import_module('tirx_kernels.tirx_lite')
    script = importlib.import_module('tvm_tirx.script.tirx')
    ptx = importlib.import_module('tvm_tirx.backend.cuda.ptx.table')
    roots = sorted({path for path in sys.path if path.endswith('site-packages')}, key=len, reverse=True)
    sys.stdout.write(build(txl, script, ptx.TABLE, roots, getattr(ptx, 'escape_token', lambda token: token),
                           args.literal, contract_filter()))


if __name__ == '__main__':
    main()
