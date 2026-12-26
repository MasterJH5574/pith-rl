"""The guide variants of the knowledge-base options guide_layout and guide_factory (rl/build_task_guides.py)."""
import ast
import importlib.util
import json
from pathlib import Path
import re
import textwrap
import unittest

from . import task_registry

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SPEC = importlib.util.spec_from_file_location('build_task_guides', BASE / 'rl/build_task_guides.py')
guides = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guides)
REGISTRY_TASKS = list(task_registry.tasks())


def contract():
    """This checkout's exploration_contract module."""
    import sys
    sys.path.insert(0, str(BASE))
    import exploration_contract
    return exploration_contract


def stated_routes(text, contract):
    """The contract's rules a guide's text states: its imports, the names, builtins, exceptions and launch fields
    it denies, and the place the full rules are."""
    text = ' '.join(text.split())
    names = [*(contract.IMPORTS - guides.UNLISTED_IMPORTS), *contract.EXIT_EXCEPTIONS, *contract.DENIED_BUILTINS, *contract.PARSER_NAMES, *contract.PARSED]
    for name in names:
        assert f'`{name}`' in text, name
    assert '__future__' not in text  # accepted, but it breaks @txl.kernel's annotations
    assert '/opt/exploration_contract.py denies' in text
    assert 'The source is at most 100 KB' in text

class TaskGuideTests(unittest.TestCase):
    def test_written_variants_are_current(self):
        guides.main(['--check'])

    def test_each_shape_mounts_the_overlay_of_its_own_guide(self):
        """A size variant's guide options mount the variant built from its own guide (its sizes), at
        the task's guide path; the default shape's stay the task guide's."""
        shapes = 0
        for task in REGISTRY_TASKS:
            spec = task_registry.get_task(task)
            path = f"{task_registry.DOCS}/{spec.sandbox['docs']}"
            for label, shape in spec.shapes.items():
                parts = guides.parse(task, shape.docs)
                self.assertEqual(guides.build(parts, ()), (BASE / 'docs' / shape.docs).read_text())
                for options in guides.VARIANTS:
                    mounts = task_registry.task_mounts(task, label, options)
                    self.assertEqual(mounts[path], task_registry.KNOWLEDGE_BASE_DIR / '+'.join(options) / shape.docs)
                    self.assertEqual(mounts[path].read_text(), guides.build(parts, options))
                shapes += label != spec.default_shape
        self.assertGreaterEqual(shapes, 5)

    def test_each_v12i_guide_is_rebuilt_exactly_from_its_parts(self):
        for task in REGISTRY_TASKS:
            parts = guides.parse(task)
            docs = task_registry.get_task(task).sandbox['docs']
            self.assertEqual(guides.build(parts, ()), (BASE / 'docs' / docs).read_text())

    def test_guides_and_notes_offer_the_txl_kernel_only(self):
        # The contract also accepts @T.function; the model writes its kernels with TIRx-lite.
        for path in {*guides.outputs(), *(BASE / 'docs').glob('*.md')}:
            text = ' '.join(path.read_text().split())
            self.assertNotRegex(text, r'@T\.function|native Function|Kernel or Function', path)
            self.assertIn('Export `@txl.kernel()` with `txl.Tensor`' if path.name == guides.NOTES_NAME else
                          'as a TIRx-lite Kernel, written directly or returned by a factory function.', text, path)

    def test_layout_guides_are_read_whole_with_the_interface_first(self):
        for task in REGISTRY_TASKS:
            parts = guides.parse(task)
            for options in (('guide_layout',), ('guide_factory', 'guide_layout')):
                lines = guides.build(parts, options).splitlines()
                self.assertLessEqual(len(lines), guides.MAX_LINES, (task, options))
                self.assertLessEqual(max(map(len, lines)), 110, (task, options))
                headings = [line for line in lines if line.startswith('## ')]
                self.assertEqual(headings, ['## Submission ABI', '## Checking tools', '## Knowledge base',
                                            '## Explore and develop'])
                self.assertIn('python /opt/harness_check.py probe /workspace/kernel.py', lines)
        notes = (task_registry.KNOWLEDGE_BASE_DIR / 'CHECKER_NOTES.md').read_text()
        self.assertIn('`txl.if_then_else`', notes)
        self.assertIn('Our adapter scalarizes', notes)

    def test_layout_keeps_the_v12i_words(self):
        # Rewrapping and reordering only: the same words but for the two sentences said twice and the
        # notes moved to CHECKER_NOTES.md.
        def words(text):
            return re.sub(r'\s+', ' ', re.sub(r'^#.*$', '', text, flags=re.MULTILINE)).split()
        notes = (task_registry.KNOWLEDGE_BASE_DIR / 'CHECKER_NOTES.md').read_text()
        for task in REGISTRY_TASKS:
            parts = guides.parse(task)
            old = words(guides.build(parts, ()))
            new = words(guides.build(parts, ('guide_layout',)) + '\n' + notes)
            removed = words(guides.CHECKS_PREFIX + '\n' + guides.DUPLICATE_STARTER)
            added = words('python /opt/harness_check.py probe /workspace/kernel.py '
                          '- API version and CPU checker notes: `/opt/tirx-docs/CHECKER_NOTES.md`.')
            self.assertEqual(sorted(old + added), sorted(new + removed), task)

    def test_factory_guides_state_both_forms_as_the_contract_accepts(self):
        c = contract()
        for task in REGISTRY_TASKS:
            spec = task_registry.get_task(task)
            for options in (('guide_factory',), ('guide_factory', 'guide_layout')):
                text = ' '.join(guides.build(guides.parse(task), options).split())
                self.assertNotIn('The authoring boundary', text)
                self.assertIn(f"`def {spec.entry}({', '.join(spec.parameters)})`", text)
                self.assertIn(f'`{spec.entry} = make(...)`', text)
                self.assertIn('`native_factory(...)` elsewhere; it is not a library function', text)
                self.assertIn('Each command starts with an empty `/tmp`; only `/workspace` persists.', text)
                stated_routes(text.split('## Submission ABI', 1)[1].split('## ', 1)[0], c)
                self.assertIn('A kernel may encode any number of TMA tensor maps on the host, with no extra parameter: '
                              '`txl.cu_tensor_map_encode_tiled(...)`, or in the factory form '
                              '`T.call_packed("runtime.cuTensorMapEncodeTiled", ...)` (no other packed function).', text)

    def test_the_guides_name_the_steps_of_a_probe_in_their_order(self):
        source = (BASE / 'harness_check.py').read_text()
        steps = ast.literal_eval(re.search(r'^PROBE_STEPS = (.+)$', source, re.M).group(1))
        paths = [path for path in {*guides.outputs(), *(BASE / 'docs').glob('*.md')} if path.name != guides.NOTES_NAME]
        for path in paths:
            named = re.findall(r'harness_check\.py probe /workspace/kernel\.py` runs (.*?), stopping at the first failure',
                               ' '.join(path.read_text().split()))
            self.assertEqual([tuple(re.findall('`(.+?)`', text)) for text in named], [steps], path)

    def test_tensor_maps_are_accepted_as_the_factory_guides_say(self):
        contract()  # puts setup/tirx-b200 on the path
        import factory_contract as c  # validates both forms, as harness_check does
        head = 'from tvm_tirx.script import tirx as T\nimport tirx_kernels.tirx_lite as txl\n'
        kernel = ('@txl.kernel()\ndef {name}(A, B, C):\n    m, n = (txl.stack_alloca("tensormap", 1) for _ in range(2))\n'
                  '{calls}    with txl.device_entry(grid=1, block=32):\n        pass\n')

        def inline(calls):
            return head + kernel.format(name='gemm', calls=calls)

        def factory(calls):
            body = textwrap.indent(kernel.format(name='k', calls=calls), '    ')
            return head + 'def make():\n' + body + '    return k\ngemm = make()\n'
        typed = ''.join(f'    txl.cu_tensor_map_encode_tiled({m}, "bfloat16", 2, A.data)\n' for m in 'mn')
        packed = ''.join(f'    T.call_packed("runtime.cuTensorMapEncodeTiled", {m}, "bfloat16", 2, A.data)\n' for m in 'mn')
        for source in (inline(typed), factory(typed), factory(packed)):
            c.validate(source)
        for source in (inline(packed), factory(packed.replace('runtime.cuTensorMapEncodeTiled', 'getpid'))):
            with self.assertRaises(ValueError):
                c.validate(source)

    def test_inline_guides_state_the_routes_the_contract_denies(self):
        """The guides without guide_factory (the v12i guide, guide_layout) state the contract's rules as rendered from it, and that only /workspace persists."""
        c = contract()
        texts = {(task, options): guides.build(guides.parse(task), options)
                 for task in REGISTRY_TASKS for options in ((), ('guide_layout',))}
        for key, text in texts.items():
            with self.subTest(key=key):
                stated_routes(text, c)
                self.assertIn(' '.join(guides.substitute(guides.BOUNDARY, 'X').split()).split('one decorated X')[1],
                              ' '.join(text.split()))
                self.assertIn('Each command starts with an empty `/tmp`; only `/workspace` persists.',
                              ' '.join(text.split()))

    def test_ordinary_python_the_guides_no_longer_refuse_is_accepted(self):
        c = contract()
        kernel = '@txl.kernel()\ndef gemm(A, B, C):\n    pass\n'
        for line in ('M, N = 1, 2', 'X = float(2)', 'X = 1 if 2 else 3', 'f = lambda y: y', 'xs = [1]\nxs.append(2)'):
            c.validate('import tirx_kernels.tirx_lite as txl\n' + line + '\n' + kernel)
        for line in ('X = eval', 'txl.cuda.cta_sync = 1', 'X = SystemExit'):
            with self.assertRaises(ValueError):
                c.validate('import tirx_kernels.tirx_lite as txl\n' + line + '\n' + kernel)

    def test_options_mount_their_guide_variant(self):
        for task in REGISTRY_TASKS:
            docs = task_registry.get_task(task).sandbox['docs']
            guide = f'/opt/tirx-docs/{docs}'
            self.assertEqual(task_registry.task_mounts(task, options=[])[guide], BASE / 'docs' / docs)
            for options, directory in ((['guide_layout'], 'guide_layout'), (['guide_factory'], 'guide_factory'),
                                       (['guide_layout', 'guide_factory'], 'guide_factory+guide_layout')):
                mounts = task_registry.task_mounts(task, options=options)
                self.assertEqual(mounts[guide], task_registry.KNOWLEDGE_BASE_DIR / directory / docs)
                self.assertEqual('/opt/tirx-docs/CHECKER_NOTES.md' in mounts, 'guide_layout' in options)


if __name__ == '__main__':
    unittest.main()
