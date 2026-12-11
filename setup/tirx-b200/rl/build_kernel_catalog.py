"""Build the public kernel catalogue of the knowledge-base option kernel_catalog, one view per task.

usage: build_kernel_catalog.py <tirx-kernels docs root> [--check]

The root is the image's /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels (extracted from the
sandbox image; it holds the tirx_kernels package, the same files the image installs in its venv).
Every kernel file of the package (a .py file that decorates a kernel or declares KERNEL_META) gets one
row: its path, its size in lines, the PTX instruction families its source spells, the CUDA
architectures its KERNEL_META lists (or the sm_* targets its source names), where it defines its
kernels, and the first line of its docstring or else its KERNEL_META. The rows are read from the
sources by fixed patterns; nothing is written by hand and nothing says which file suits a task.

Each registry task gets its own view, docs/v12j/kernel_catalog/<task>.md, mounted at
/opt/tirx-docs/KERNEL_CATALOG.md: the rows of the files its sandbox masks hide (task_registry,
sandbox.mask, in either copy of the package) are left out, so the catalogue names none of them.
"""
import argparse
import ast
import json
from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parents[1]
OUTPUT = BASE / 'docs/v12j/kernel_catalog'
DOCS_ROOT = '/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels'
SITE_ROOT = '/opt/venv/lib/python3.12/site-packages'
DESCRIPTION_CHARS = 120
# Instruction families, in this order, each with the source pattern that marks it. A spelling is the
# txl attribute form (cp.async_.ca, tcgen05.mma) or the PTX subscript form (cp.async.ca, tcgen05.mma).
FAMILIES = (
    ('mma.sync', r'(?<![a-z_])mma[._]sync'),
    ('wgmma', r'wgmma'),
    ('tcgen05.mma', r'tcgen05[._]mma'),
    ('tcgen05.ld/st', r'tcgen05[._](?:ld|st)\b'),
    ('tcgen05.cp', r'tcgen05[._]cp\b'),
    ('ldmatrix', r'ldmatrix'),
    ('stmatrix', r'stmatrix'),
    ('cp.async', r'cp\.async_?\.(?:ca|cg|commit_group|wait_group|wait_all|mbarrier)\b'),
    ('TMA', r'cp\.async_?\.bulk\.tensor'),
    ('bulk copy', r'cp\.async_?\.bulk\.(?!tensor)'),
    ('mbarrier', r'mbarrier'),
    ('shfl', r'shfl'),
)
HEADER = f"""# Public kernel catalogue

One row per kernel source file of the installed `tirx_kernels` package, generated from the sources.
Paths are relative to `{DOCS_ROOT}/`;
the package is also installed under `{SITE_ROOT}/`.
Columns: the file's size in lines; the PTX instruction families its source spells; the CUDA
architectures its KERNEL_META lists, or else the sm_* targets its source names; where it defines its
kernels (`inline`: a decorated module-level function, `factory`: a kernel traced inside a function,
`none`: no kernel definition in the file); the first line of its docstring, or else its KERNEL_META.

| path | lines | instructions | arch | kernels | description |
|---|---|---|---|---|---|
"""

def kernel_decorator(node):
    name = ast.unparse(node.func if isinstance(node, ast.Call) else node)
    return name.split('.')[-1] in ('kernel', 'prim_func', 'function') and name.split('.')[0] in ('txl', 'T', 'Tx', 'cute')


def literal_meta(tree):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'KERNEL_META' for t in node.targets):
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                return {}
            return value if isinstance(value, dict) else {}
    return None


def cell(text):
    return text.replace('|', '/').replace('\n', ' ').strip()


def row(root, path):
    """The catalogue row of one file, or None for a file that is not a kernel file."""
    source = path.read_text()
    tree = ast.parse(source)
    meta = literal_meta(tree)
    module, nested = False, False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and any(kernel_decorator(d) for d in node.decorator_list):
            if node in tree.body:
                module = True
            else:
                nested = True
    # A kernel traced by calling the decorator inside a function (`return txl.kernel()(body)`).
    for function in (node for node in tree.body if isinstance(node, ast.FunctionDef)):
        if any(isinstance(node, ast.Call) and isinstance(node.func, ast.Call) and kernel_decorator(node.func)
               for node in ast.walk(function)):
            nested = True
    if meta is None and not (module or nested):
        return None
    families = [name for name, pattern in FAMILIES if re.search(pattern, source)]
    archs = (meta or {}).get('runtime_cuda_archs') or sorted(set(re.findall(r'\bsm_\d+[a-z]?\b', source)))
    form = 'inline' if module and not nested else 'factory' if nested and not module else (
        'inline, factory' if module else 'none')
    doc = (ast.get_docstring(tree) or '').strip().split('\n', 1)[0].strip()
    if not doc and meta:
        doc = 'KERNEL_META ' + ', '.join(f'{key}: {value}' for key, value in meta.items()
                                         if key in ('name', 'category'))
    if len(doc) > DESCRIPTION_CHARS:
        doc = doc[:DESCRIPTION_CHARS - 3] + '...'
    relative = path.relative_to(root).as_posix()
    return relative, (f'| {relative} | {len(source.splitlines())} | {cell(", ".join(families)) or "-"} | '
                      f'{cell(", ".join(archs)) or "-"} | {form} | {cell(doc) or "-"} |')


def rows(root):
    """[(path relative to root, row)] of every kernel file under root/tirx_kernels, sorted by path."""
    found = []
    for path in sorted((root / 'tirx_kernels').rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        item = row(root, path)
        if item:
            found.append(item)
    return found


def masked(relative, masks):
    paths = (f'{DOCS_ROOT}/{relative}', f'{SITE_ROOT}/{relative}')
    return any(path == mask or path.startswith(mask + '/') for path in paths for mask in masks)


def outputs(root):
    """{path: text} of every registry task's catalogue view."""
    index = json.loads((BASE / 'tasks/index.json').read_text())
    catalogue = rows(root)
    files = {}
    for task in index['tasks']:
        spec = json.loads((BASE / 'tasks' / f'{task}.json').read_text())
        if task in ('gemm', 'attention'):
            continue
        masks = spec['sandbox'].get('mask', [])
        shown = [text for relative, text in catalogue if not masked(relative, masks)]
        files[OUTPUT / f'{task}.md'] = HEADER + '\n'.join(shown) + '\n'
    return files


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    stale = []
    for path, text in outputs(args.root).items():
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(path.name)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if stale:
        sys.exit('Stale catalogue views: ' + ', '.join(stale))


if __name__ == '__main__':
    main()
