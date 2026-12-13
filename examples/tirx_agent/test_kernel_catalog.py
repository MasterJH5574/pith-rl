"""The public kernel catalogue of the knowledge-base option kernel_catalog (rl/build_kernel_catalog.py).

Set TIRX_KB_TREE to an extraction of the image's /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels
to also check that the committed views are current.
"""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

from . import task_registry

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SPEC = importlib.util.spec_from_file_location('build_kernel_catalog', BASE / 'rl/build_kernel_catalog.py')
catalog = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(catalog)
REGISTRY_TASKS = [task for task in task_registry.tasks() if task not in task_registry.LEGACY_TASKS]


class KernelCatalogTests(unittest.TestCase):
    def test_rows_are_read_from_the_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / 'tirx_kernels/x'
            package.mkdir(parents=True)
            (package / 'inline.py').write_text(
                '"""One tile.\n\nMore."""\nimport tirx_kernels.tirx_lite as txl\n\n@txl.kernel()\n'
                'def k(A: txl.Tensor((4,), "float32")):\n    txl.ptx.mma.sync.aligned(A)\n    txl.ptx.ldmatrix.x(A)\n')
            (package / 'built.py').write_text(
                'import tirx_kernels.tirx_lite as txl\n\ndef make():\n    def body():\n'
                '        txl.ptx.cp.async_.bulk.tensor.x()\n        txl.ptx.tcgen05.mma.y()\n'
                '    return txl.kernel()(body)\n\nKERNEL_META = {"name": "b", "category": "c", "runtime_cuda_archs": ["sm_100a"]}\n')
            (package / 'meta_only.py').write_text('"""Imports kernels."""\nKERNEL_META = {"name": "m"}\n# sm_90a\n')
            (package / 'helper.py').write_text('def f():\n    return 1\n')
            rows = dict(catalog.rows(root))
        self.assertEqual(set(rows), {'tirx_kernels/x/inline.py', 'tirx_kernels/x/built.py', 'tirx_kernels/x/meta_only.py'})
        self.assertEqual(rows['tirx_kernels/x/inline.py'],
                         '| tirx_kernels/x/inline.py | 9 | mma.sync, ldmatrix | - | inline | One tile. |')
        self.assertEqual(rows['tirx_kernels/x/built.py'],
                         '| tirx_kernels/x/built.py | 9 | tcgen05.mma, TMA | sm_100a | factory | KERNEL_META name: b, category: c |')
        self.assertEqual(rows['tirx_kernels/x/meta_only.py'],
                         '| tirx_kernels/x/meta_only.py | 3 | - | sm_90a | none | Imports kernels. |')

    def test_each_view_leaves_out_the_files_its_masks_hide(self):
        for task in REGISTRY_TASKS:
            view = (task_registry.KNOWLEDGE_BASE_DIR / 'kernel_catalog' / f'{task}.md').read_text()
            self.assertTrue(view.startswith(catalog.HEADER), task)
            paths = [line.split('|')[1].strip() for line in view[len(catalog.HEADER):].splitlines()]
            self.assertEqual(paths, sorted(paths))
            masks = task_registry.get_task(task).sandbox.get('mask', [])
            for path in paths:
                self.assertFalse(catalog.masked(path, masks), (task, path))
            for mask in masks:
                for root in (catalog.DOCS_ROOT, catalog.SITE_ROOT):
                    if mask.startswith(root + '/tirx_kernels/'):
                        hidden = mask[len(root) + 1:]
                        self.assertFalse(any(path == hidden or path.startswith(hidden + '/') for path in paths),
                                         (task, hidden))

    def test_the_option_mounts_the_task_view(self):
        for task in REGISTRY_TASKS:
            mounts = task_registry.task_mounts(task, options=['kernel_catalog'])
            self.assertEqual(mounts['/opt/tirx-docs/KERNEL_CATALOG.md'],
                             task_registry.KNOWLEDGE_BASE_DIR / 'kernel_catalog' / f'{task}.md')
            self.assertNotIn('/opt/tirx-docs/KERNEL_CATALOG.md', task_registry.task_mounts(task, options=[]))

    @unittest.skipUnless(os.environ.get('TIRX_KB_TREE'), 'needs the image tree (TIRX_KB_TREE)')
    def test_committed_views_are_current(self):
        catalog.main([os.environ['TIRX_KB_TREE'], '--check'])


if __name__ == '__main__':
    unittest.main()
