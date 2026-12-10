"""Write the tool sandbox's copies of the registry tasks' trusted files: only what runs there.

The tool sandbox mounts each registry task's trusted files at /opt/<file> (task_registry.task_mounts)
because harness_check's numsim/probe and the CPU gate run the task oracle's NumSim case there:
task_shapes reads BUFFERS, registry_numsim calls numsim_case, reference and assess, and
task_worker.initial_state calls initial_outputs. The full files also hold what the judge alone needs
(the correctness case generators, the Torch baseline) and docstrings and comments that describe the
tests. This keeps, of every file, the top-level definitions those entry points reach, through other
mounted files too, and drops docstrings and comments (the AST is unparsed). The judge keeps the full
files: kcoral_evaluator uploads them from setup/tirx-b200 as before.

The output, setup/tirx-b200/sandbox-oracles/<file>, is committed with MANIFEST.json (each file's
sha256 and its source's); task_registry.task_mounts mounts these copies, and the executor pins them
like any task file. Rerun with --write after changing a trusted file; test_sandbox_oracles.py fails
while the committed copies differ from what this script makes of the current sources.

usage: strip_sandbox_oracles.py [--write]
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parents[1]
OUTPUT = BASE / 'sandbox-oracles'
# What code in the tool sandbox calls on a task's oracle module (harness_check.task_shapes,
# harness_check.registry_numsim, task_worker.initial_state), and on task_worker.
ORACLE_ROOTS = {'BUFFERS', 'numsim_case', 'reference', 'assess', 'initial_outputs'}
WORKER_ROOTS = {'initial_state'}


def registry_files():
    """({file: set of root names} for every file a registry task mounts}, {oracle module files})."""
    sys.path.insert(0, str(BASE.parents[1]))
    from examples.tirx_agent.task_registry import LEGACY_TASKS, get_task, tasks
    roots, oracles = {}, set()
    for name in tasks():
        if name in LEGACY_TASKS:
            continue
        task = get_task(name)
        for file in task.trusted_files:
            if file.endswith('.py'):
                roots.setdefault(file, set())
        oracles.add(task.oracle['module'])
    for file in oracles:
        roots[file] |= ORACLE_ROOTS
    if 'task_worker.py' in roots:
        roots['task_worker.py'] |= WORKER_ROOTS
    return roots, oracles


def defined(statement):
    """The top-level names a statement binds."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {statement.name}
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return {(alias.asname or alias.name).split('.')[0] for alias in statement.names}
    if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        return {node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)}
    return set()


def used(statement):
    """The names a statement reads (beyond the ones it binds at the top level)."""
    return {node.id for node in ast.walk(statement) if isinstance(node, ast.Name)}


def without_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body.pop(0)
                if not body and not isinstance(node, ast.Module):
                    body.append(ast.Pass())
    return tree


def strip(sources, roots, oracles=(), state_of=None):
    """{file: stripped source} of these files, keeping what `roots` ({file: names}) reach. Each file of
    `oracles` first gets a numsim_case without its case generator (numsim_case_source.rewrite)."""
    modules = {file: file.removesuffix('.py') for file in sources}
    trees = {file: ast.parse(source) for file, source in sources.items()}
    if oracles:
        from numsim_case_source import captured_state, rewrite
        originals = dict(trees)
        for file in oracles:
            trees[file] = rewrite(originals, file, state_of or captured_state)
    needed = {file: set(names) for file, names in roots.items()}
    changed = True
    while changed:
        changed = False
        for file, tree in trees.items():
            for statement in tree.body:
                names = defined(statement)
                if not names & needed[file]:
                    continue
                if isinstance(statement, ast.Import):
                    # import <mounted module> as alias: the attributes read through the alias.
                    for alias in statement.names:
                        local = alias.asname or alias.name
                        other = alias.name + '.py'
                        if local in needed[file] and other in trees:
                            wanted = {n.attr for kept in tree.body if defined(kept) & needed[file]
                                      for n in ast.walk(kept) if isinstance(n, ast.Attribute)
                                      and isinstance(n.value, ast.Name) and n.value.id == local}
                            if not wanted <= needed[other]:
                                needed[other] |= wanted
                                changed = True
                    continue
                if isinstance(statement, ast.ImportFrom) and statement.module in modules.values():
                    # A name imported from another mounted file is needed there.
                    other = statement.module + '.py'
                    wanted = {alias.name for alias in statement.names if (alias.asname or alias.name) in needed[file]}
                    if not wanted <= needed[other]:
                        needed[other] |= wanted
                        changed = True
                    continue
                reads = used(statement) - needed[file]
                if reads:
                    needed[file] |= reads
                    changed = True
    stripped = {}
    for file, tree in trees.items():
        body = []
        for statement in tree.body:
            names = defined(statement)
            if not names & needed[file]:
                continue
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                statement.names = [alias for alias in statement.names
                                   if (alias.asname or alias.name).split('.')[0] in needed[file]]
            body.append(statement)
        tree.body = body
        stripped[file] = ast.unparse(without_docstrings(tree)) + '\n'
    return stripped


def build():
    roots, oracles = registry_files()
    sources = {file: (BASE / file).read_text() for file in roots}
    sys.path.insert(0, str(BASE))  # the trusted modules, for the random generator states
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    stripped = strip(sources, roots, sorted(oracles))
    manifest = {file: {'sha256': hashlib.sha256(text.encode()).hexdigest(),
                       'source_sha256': hashlib.sha256(sources[file].encode()).hexdigest()}
                for file, text in sorted(stripped.items())}
    return stripped, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--write', action='store_true', help='write the copies and MANIFEST.json')
    args = parser.parse_args(argv)
    stripped, manifest = build()
    if args.write:
        OUTPUT.mkdir(exist_ok=True)
        for old in OUTPUT.glob('*.py'):
            if old.name not in stripped:
                old.unlink()
        for file, text in stripped.items():
            (OUTPUT / file).write_text(text)
        (OUTPUT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for file, entry in manifest.items():
        print(f"{file}: {len((BASE / file).read_text())} -> {len(stripped[file])} chars")


if __name__ == '__main__':
    main()
