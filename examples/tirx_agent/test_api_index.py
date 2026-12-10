"""The generated API index (setup/tirx-b200/rl/build_api_index.py) and its delivery: CPU-only.

python3 -m unittest examples.tirx_agent.test_api_index -v
"""
import importlib.util
from pathlib import Path
import types
import unittest
from unittest import mock

from . import task_registry

SCRIPT = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/rl/build_api_index.py'


def load():
    spec = importlib.util.spec_from_file_location('build_api_index_under_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_package():
    """A package shaped like tirx_lite: functions, a class, a constant and a namespace module."""
    package = types.ModuleType('fakelite')

    def kernel(fn=None, *, check_ir=True):
        """Decorate a kernel.

        More text."""
    package.kernel = kernel

    class Tensor:
        """A tensor parameter annotation."""
        def __init__(self, shape, dtype):
            pass
    package.Tensor = Tensor
    package.WARP = 32
    package._private = object()
    idioms = types.ModuleType('fakelite.idioms')

    def tile(a, b):
        """Tile something."""
    idioms.tile = tile
    package.idioms = idioms
    return package


class ApiIndexTests(unittest.TestCase):
    def test_lists_every_public_name_with_its_signature_and_doc(self):
        index = load()
        lines = index.namespace_lines('txl', fake_package(), roots=[])
        text = '\n'.join(lines)
        self.assertIn('- `txl.kernel(fn=None, *, check_ir=True)` (function): Decorate a kernel.', text)
        self.assertIn('- `txl.Tensor(shape, dtype)` (class): A tensor parameter annotation.', text)
        self.assertIn('- `txl.WARP` (int)', text)
        self.assertNotIn('_private', text)
        # A namespace module of the same package is listed under its own heading.
        self.assertIn('### `txl.idioms`', text)
        self.assertIn('- `txl.idioms.tile(a, b)` (function): Tile something.', text)

    def test_ptx_families_list_each_call_form(self):
        index = load()
        slot = types.SimpleNamespace
        table = {
            'and': slot(family='and', slots=(slot(name='type', choices=('b32', 'b64'), optional=False),),
                        operands=(slot(name='d', lanes=1, kind='reg'), slot(name='a', lanes=1, kind='reg'),
                                  slot(name='b', lanes=1, kind='reg'))),
            'ld_v': slot(family='ld', slots=(slot(name='ss', choices=('global', 'shared'), optional=True),
                                             slot(name='vec', choices=('v2',), optional=False)),
                         operands=(slot(name='d', lanes=2, kind='reg'), slot(name='addr', lanes=1, kind='reg'),
                                   slot(name='n', lanes=1, kind='imm', literal=1))),
        }
        lines = index.ptx_lines('txl.ptx', table, escape=lambda token: token + '_' if token == 'and' else token)
        self.assertEqual(lines, ['- `txl.ptx.and_.{b32|b64}(d, a, b)`',
                                 '- `txl.ptx.ld.{global|shared}?.{v2}(d0, d1, addr)`'])

    def test_the_index_says_what_it_omits_and_stays_far_below_the_spec_file_limit(self):
        from .enroot_worker import SPEC_FILE_LIMIT
        index = load()
        self.assertNotIn('does not exist', index.HEADER)
        self.assertIn('members of classes and deeper attributes are not listed', ' '.join(index.HEADER.split()))
        self.assertLessEqual(index.INDEX_LIMIT * 4, SPEC_FILE_LIMIT)
        text = index.build(fake_package(), fake_package(), {}, roots=[])
        self.assertTrue(text.startswith(index.HEADER))
        with mock.patch.object(index, 'INDEX_LIMIT', 100), self.assertRaisesRegex(ValueError, 'over its 100-byte'):
            index.build(fake_package(), fake_package(), {}, roots=[])

    def test_the_index_ships_with_the_task_pins_once_generated(self):
        task = next(t for t in task_registry.tasks() if t not in task_registry.LEGACY_TASKS)
        absent = task_registry.task_mounts(task)
        with mock.patch.object(task_registry, 'API_INDEX', 'GEMM.md'):  # stands in for the generated file
            mounts = task_registry.task_mounts(task)
            pins = task_registry.task_file_pins([task])[task]
        self.assertEqual(mounts.get('/opt/tirx-docs/GEMM.md'), task_registry.BASE / 'docs/GEMM.md')
        self.assertEqual(pins['/opt/tirx-docs/GEMM.md']['source'], 'docs/GEMM.md')
        self.assertEqual(set(mounts) - set(absent), {'/opt/tirx-docs/GEMM.md'})


if __name__ == '__main__':
    unittest.main()
