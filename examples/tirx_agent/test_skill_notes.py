"""The knowledge-base option sandbox_skill_notes (setup/tirx-b200/kb/build_skill_notes.py).

Set TIRX_KB_DOCS to an extraction of the image's /opt/tirx-docs to also check the patch itself.
"""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

from . import task_registry

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SPEC = importlib.util.spec_from_file_location('build_skill_notes', BASE / 'kb/build_skill_notes.py')
notes = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(notes)


class SkillNoteTests(unittest.TestCase):
    def test_the_option_mounts_both_skills_and_no_v12j_config_uses_it(self):
        import json
        generated = BASE / 'kb/generated/sandbox_skill_notes'
        if (generated / 'tirx-debug-kernel/SKILL.md').is_file():
            task = next(t for t in task_registry.tasks() if t not in task_registry.LEGACY_TASKS)
            mounts = task_registry.task_mounts(task, options=['sandbox_skill_notes'])
            for skill in ('tirx-debug-kernel', 'tirx-profile-kernel'):
                self.assertEqual(mounts[f'/opt/tirx-docs/{skill}/SKILL.md'], generated / skill / 'SKILL.md')
        for path in (BASE / 'rl').glob('v12j-*config.json'):
            self.assertNotIn('sandbox_skill_notes', json.loads(path.read_text()).get('knowledge_base', []), path.name)

    @unittest.skipUnless(os.environ.get('TIRX_KB_DOCS'), 'needs the image docs (TIRX_KB_DOCS)')
    def test_each_skill_gets_the_note_and_loses_only_the_bug_report_section(self):
        with tempfile.TemporaryDirectory() as directory:
            notes.main(['--docs', os.environ['TIRX_KB_DOCS'], '--out', directory])
            for skill, tool in (('tirx-debug-kernel', 'kcoral_compute_sanitizer.py'), ('tirx-profile-kernel', 'kcoral_ncu.py')):
                base = (Path(os.environ['TIRX_KB_DOCS']) / skill / 'SKILL.md').read_text()
                text = (Path(directory) / skill / 'SKILL.md').read_text()
                self.assertIn(f'/workspace/.tirx/{tool}', text)
                self.assertNotIn('bugs/', text)
                self.assertNotIn("user's workflow Python environment", text)
                kept = base.replace(notes.ENVIRONMENT, notes.NOTES[skill])
                self.assertTrue(kept.startswith(text.split('\n## Finish', 1)[0].rsplit('\n## ', 1)[0]))
                self.assertEqual(text.split('\n## Finish', 1)[1], base.split('\n## Finish', 1)[1])


if __name__ == '__main__':
    unittest.main()
