"""The tool sandbox's oracle copies (setup/tirx-b200/sandbox-oracles, rl/strip_sandbox_oracles.py).

python3 -m unittest examples.tirx_agent.test_sandbox_oracles -v

Making the copies runs the trusted case generators (NumPy) for the random generator states; these
tests take the states from the committed copies instead, so they need no NumPy. Behavioural
equivalence with the trusted files is rl/verify_sandbox_oracles.py (controller venv).
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

from . import task_registry

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
COPIES = BASE / 'sandbox-oracles'


def load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / 'rl' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def committed_state(module, target):
    """The random generator state a committed copy's numsim_case sets, or None."""
    tree = ast.parse((COPIES / f'{module}.py').read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'numsim_case')
    for node in ast.walk(function):
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr == 'state'):
            return ast.literal_eval(node.value)
    return None


class SandboxOracleTests(unittest.TestCase):
    def test_the_committed_copies_are_what_the_script_makes_of_the_sources(self):
        sys.path.insert(0, str(BASE / 'rl'))
        strip = load('strip_sandbox_oracles')
        roots, oracles = strip.registry_files()
        sources = {file: (BASE / file).read_text() for file in roots}
        made = strip.strip(sources, roots, sorted(oracles), state_of=committed_state)
        manifest = json.loads((COPIES / 'MANIFEST.json').read_text())
        self.assertEqual(sorted(made), sorted(manifest))
        self.assertEqual(sorted(made), sorted(p.name for p in COPIES.glob('*.py')))
        for file, text in made.items():
            with self.subTest(file=file):
                committed = (COPIES / file).read_text()
                # The AST, not the bytes: ast.unparse may format differently across Python versions.
                self.assertEqual(ast.dump(ast.parse(text)), ast.dump(ast.parse(committed)))
                self.assertEqual(manifest[file]['sha256'], hashlib.sha256(committed.encode()).hexdigest())
                self.assertEqual(manifest[file]['source_sha256'], hashlib.sha256(sources[file].encode()).hexdigest(),
                                 f'{file} changed: rerun rl/strip_sandbox_oracles.py --write')

    def test_the_copies_hold_no_case_generators_baselines_or_prose(self):
        for path in COPIES.glob('*.py'):
            text = path.read_text()
            tree = ast.parse(text)
            names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            with self.subTest(file=path.name):
                self.assertFalse({'cases', 'torch_reference', 'prefill_cases', 'bf16_gemm_cases'} & names)
                self.assertNotIn('torch', text)
                self.assertNotIn('#', ''.join(line.split("'")[0] for line in text.splitlines()))
                docstrings = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module))
                              and n.body and isinstance(n.body[0], ast.Expr)
                              and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str)]
                self.assertEqual(docstrings, [])
        for path in ('silu_mul_reference.py', 'mxfp8_reference.py'):
            self.assertNotIn('GATE_LIMIT', (COPIES / path).read_text())

    def test_registry_sandboxes_mount_the_copies_and_the_judge_keeps_the_sources(self):
        for name in task_registry.tasks():
            if name in task_registry.LEGACY_TASKS:
                continue
            task = task_registry.get_task(name)
            mounts = task_registry.task_mounts(name)
            for file in task.trusted_files:
                self.assertEqual(mounts[f'/opt/{file}'], COPIES / file)
            _, _, _, files = task_registry.trusted_files(name)
            for file in task.trusted_files:
                self.assertEqual(files[file], (BASE / file).read_text())


if __name__ == '__main__':
    unittest.main()
