"""The guide variants of the knowledge-base option guide_layout (rl/build_task_guides.py)."""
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


class TaskGuideTests(unittest.TestCase):
    def test_written_variants_are_current(self):
        guides.main(['--check'])

    def test_each_v12i_guide_is_rebuilt_exactly_from_its_parts(self):
        for task in REGISTRY_TASKS:
            parts = guides.parse(task)
            docs = task_registry.get_task(task).sandbox['docs']
            self.assertEqual(guides.build(parts, ()), (BASE / 'docs' / docs).read_text())

    def test_layout_guides_are_read_whole_with_the_interface_first(self):
        for task in REGISTRY_TASKS:
            parts = guides.parse(task)
            for options in (('guide_layout',),):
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

    def test_options_mount_their_guide_variant(self):
        for task in REGISTRY_TASKS:
            docs = task_registry.get_task(task).sandbox['docs']
            guide = f'/opt/tirx-docs/{docs}'
            self.assertEqual(task_registry.task_mounts(task, [])[guide], BASE / 'docs' / docs)
            for options, directory in ((['guide_layout'], 'guide_layout'),):
                mounts = task_registry.task_mounts(task, options)
                self.assertEqual(mounts[guide], task_registry.KNOWLEDGE_BASE_DIR / directory / docs)
                self.assertEqual('/opt/tirx-docs/CHECKER_NOTES.md' in mounts, 'guide_layout' in options)


if __name__ == '__main__':
    unittest.main()
