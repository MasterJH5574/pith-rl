"""The single-tile instruction examples (setup/tirx-b200/kb/instruction_examples): size, the sandbox
source contract for each example's own entry, and names that do not collide with the image's examples.

Torch-free: the contract is pure ast. kb/verify_examples.py runs the CPU checkers, NumSim and the GPU.
"""
import ast
import importlib.util
from pathlib import Path
import sys
import unittest

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
EXAMPLES = BASE / 'kb/instruction_examples'
IMAGE_EXAMPLES = BASE / 'rl/tirx_lite_examples'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def declared_shapes(path):
    """{parameter: shape} from an example's txl.Tensor annotations, with its literal module constants."""
    tree = ast.parse(path.read_text())
    constants = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 for t in n.targets if isinstance(t, ast.Name) and isinstance(n.value, ast.Constant)}
    entry = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    return {a.arg: tuple(eval(ast.unparse(a.annotation.args[0]), {}, dict(constants)))  # noqa: S307 (literal shapes)
            for a in entry.args.args}


class InstructionExamplesTest(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(BASE))
        self.addCleanup(sys.path.remove, str(BASE))
        self.contract = load(BASE / 'factory_contract.py', 'factory_contract_examples')
        self.verify = load(BASE / 'kb/verify_examples.py', 'verify_examples')
        self.files = sorted(EXAMPLES.glob('*.py'))

    def test_every_example_is_listed_with_its_entry(self):
        self.assertEqual([f.name for f in self.files], sorted(self.verify.EXAMPLES))
        for path in self.files:
            entry, parameters, _ = self.verify.EXAMPLES[path.name]
            tree = ast.parse(path.read_text())
            entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
            self.assertEqual(len(entries), 1, path.name)
            self.assertEqual(tuple(a.arg for a in entries[0].args.args), parameters, path.name)
            self.assertTrue(ast.get_docstring(tree), path.name)

    def test_size(self):
        for path in self.files:
            lines = len(path.read_text().splitlines())
            self.assertTrue(30 <= lines <= 60, f'{path.name}: {lines} lines')

    def test_source_contract(self):
        for path in self.files:
            entry, parameters, _ = self.verify.EXAMPLES[path.name]
            self.contract.validate(path.read_text(), entry=entry, parameters=parameters)

    def test_no_collision_with_image_examples(self):
        image = {p.name for p in IMAGE_EXAMPLES.glob('*.py')}
        self.assertTrue(image)
        self.assertFalse(image & {p.name for p in self.files})
        image_entries = {n.name for p in IMAGE_EXAMPLES.glob('*.py') for n in ast.parse(p.read_text()).body
                         if isinstance(n, ast.FunctionDef)}
        self.assertFalse(image_entries & {entry for entry, _, _ in self.verify.EXAMPLES.values()})

    def test_cases_are_exact(self):
        np = self.verify.np
        if np is None:
            self.skipTest('numpy is not installed')
        for name, (_, parameters, case) in self.verify.EXAMPLES.items():
            inputs, expected = case(np.random.default_rng(0))
            self.assertEqual(tuple(inputs), parameters, name)
            self.assertEqual({k: v.shape for k, v in inputs.items()}, declared_shapes(EXAMPLES / name), name)
            for key, value in expected.items():
                self.assertEqual(value.shape, inputs[key].shape, name)
            self.assertTrue(set(expected) <= set(parameters[-1:]), name)


    def test_the_option_mounts_each_example_beside_the_image_examples(self):
        from . import task_registry
        for task in [t for t in task_registry.tasks() if t not in task_registry.LEGACY_TASKS]:
            mounts = task_registry.task_mounts(task, options=['instruction_examples'])
            shown = {path: source for path, source in mounts.items() if '/tirx_lite/examples/' in path}
            self.assertEqual(sorted(shown), sorted(f'/opt/tirx-docs/{task_registry.EXAMPLES}/{p.name}' for p in self.files))
            self.assertFalse(any('/tirx_lite/examples/' in path for path in task_registry.task_mounts(task, options=[])))

if __name__ == '__main__':
    unittest.main()
