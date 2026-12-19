"""The guide variants of the knowledge-base options guide_layout and guide_factory (rl/build_task_guides.py)."""
import ast
import importlib.util
import json
from pathlib import Path
import re
import unittest

from . import task_registry

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SPEC = importlib.util.spec_from_file_location('build_task_guides', BASE / 'rl/build_task_guides.py')
guides = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guides)
REGISTRY_TASKS = [task for task in task_registry.tasks() if task not in task_registry.LEGACY_TASKS]


def contract_names():
    """(METHODS, FORBIDDEN, IMPORTS, the factory form's extra methods, if it has any) read from the contract
    sources."""
    inline = ast.parse((BASE / 'exploration_contract.py').read_text())
    values = {node.targets[0].id: ast.literal_eval(node.value) for node in inline.body
              if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
              and node.targets[0].id in ('METHODS', 'FORBIDDEN', 'IMPORTS')}
    factory = (BASE / 'factory_contract.py').read_text()
    extra = re.search(r"node\.func\.attr in METHODS \| (\{[^}]*\})", factory)
    return values['METHODS'], values['FORBIDDEN'], values['IMPORTS'], ast.literal_eval(extra.group(1)) if extra else set()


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
        methods, forbidden, imports, extra = contract_names()
        for task in REGISTRY_TASKS:
            spec = task_registry.get_task(task)
            for options in (('guide_factory',), ('guide_factory', 'guide_layout')):
                text = ' '.join(guides.build(guides.parse(task), options).split())
                self.assertNotIn('The authoring boundary', text)
                self.assertIn(f"`def {spec.entry}({', '.join(spec.parameters)})`", text)
                self.assertIn(f'`{spec.entry} = make(...)`', text)
                self.assertIn('`native_factory(...)` elsewhere; it is not a library function', text)
                self.assertIn('Each command starts with an empty `/tmp`; only `/workspace` persists.', text)
                self.assertIn('Module-level assignments bind names, not tuples, to literals, earlier constants, '
                              '`txl.SwizzleMode` members, and containers or arithmetic and bitwise operations of '
                              'them.', text)
                self.assertNotIn('constant expressions without calls', text)
                abi = text.split('## Submission ABI', 1)[1].split('## ', 1)[0]
                for name in imports:
                    self.assertIn(f'`{name}`', abi)
                # The factory ABI lists the methods as plain text (.alloc .arrive ...), the offset function
                # `.encode` returns, and a list's `.append`/`.extend`.
                accepted = abi.split('Refused:')[0]
                listed = set(re.findall(r'(?<![\w`])\.(\w+)', accepted.split('and the methods ', 1)[1]))
                listed |= set(re.findall(r'`\.(\w+)`', accepted))
                self.assertEqual(listed, methods | extra | {'append', 'extend'})
                for name in forbidden:
                    self.assertIn(f'`{name}`', abi)

    def test_inline_guides_list_the_methods_the_contract_accepts(self):
        """The guides without guide_factory (the v12i guide, guide_layout, the legacy GEMM and attention
        guides) state the inline form's rules: the same method list as the contract, the source size
        limit, and that only /workspace persists between commands."""
        methods = contract_names()[0]
        texts = {(task, options): guides.build(guides.parse(task), options)
                 for task in REGISTRY_TASKS for options in ((), ('guide_layout',))}
        texts.update({(name, ()): (BASE / 'docs' / name).read_text() for name in ('GEMM.md', 'ATTENTION.md')})
        for key, text in texts.items():
            text = ' '.join(text.split())
            listed = text.split('and the methods ', 1)[1].split('; other methods', 1)[0]
            self.assertEqual(set(re.findall(r'`\.(\w+)`', listed)), methods, key)
            self.assertIn("other methods are refused, but for a list's `.append` and `.extend` on a name every "
                          'assignment of which is a list display or comprehension.', text, key)
            self.assertIn('The source is at most 100 KB.', text, key)
            self.assertIn('Each command starts with an empty `/tmp`; only `/workspace` persists.', text, key)
            self.assertIn('Module-level assignments must bind names, not tuples (`M, N = 1, 2` is refused), to '
                          'constants: literals, tuples, lists, sets and dicts of constants, arithmetic and bitwise '
                          'operators on constants, earlier module-level constants and `txl.SwizzleMode` members.',
                          text, key)
            self.assertNotIn('must be literal constants', text, key)

    def test_module_level_constants_are_as_documented(self):
        """The forms the guides name: accepted values, and a tuple target refused (inline form)."""
        import sys
        sys.path.insert(0, str(BASE))
        import exploration_contract
        kernel = '@txl.kernel()\ndef gemm(A, B, C):\n    pass\n'

        def accepted(line):
            try:
                exploration_contract.validate('import tirx_kernels.tirx_lite as txl\nM = 1\n' + line + '\n' + kernel)
            except ValueError:
                return False
            return True
        for line in ('X = 64 * 2048', 'X = M << 2 | 1', 'X = -M', 'X = (1, [M, 2], {3}, {4: 5})',
                     'X = txl.SwizzleMode.SWIZZLE_128B_ATOM', "X = 'a'"):
            self.assertTrue(accepted(line), line)
        for line in ('M, N = 1, 2', 'X = float(2)', 'X = 1 if M else 2', 'X = M < 2', 'X = undefined + 1'):
            self.assertFalse(accepted(line), line)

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
