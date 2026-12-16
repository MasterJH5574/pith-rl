"""environment_facts (compaction.py): CPU-only.

python3 -m unittest examples.tirx_agent.test_compaction_environment -v
"""
import unittest

from .compaction import ENVIRONMENT_REQUEST, Checkpoint, environment_lines, state_block
from .test_core import Tokenizer


def event(command=None, output='', exit_code=0, **action):
    if command is not None:
        action = {'name': 'run_command', 'arguments': {'command': command}}
    return {'action': action, 'observation': {'episode_progress': {}, 'tool_result': {
        'exit_code': exit_code, 'output': output}}}


EVENTS = [
    event('mkdir -p /workspace/scratch && cat > /workspace/scratch/probe.py <<EOF\nx\nEOF'),
    event('python /workspace/scratch/probe.py', "AttributeError: module 'tirx_kernels.tirx_lite' has no attribute 'add'",
          exit_code=1),
    event('python -c "import tirx_lite"', "ModuleNotFoundError: No module named 'tirx_lite'", exit_code=1),
    event('python /workspace/scratch/probe.py', "AttributeError: '_InstructionProxy' object has no attribute 'fma2'",
          exit_code=1),
    event('cat /workspace/kernel.py /workspace/notes.txt'),
]


class EnvironmentFactsTests(unittest.TestCase):
    def test_the_request_asks_for_the_environment_only_when_on(self):
        on = Checkpoint(prompt='v3', summary_order='state_first', environment_facts=True).request()
        off = Checkpoint(prompt='v3', summary_order='state_first').request()
        self.assertTrue(on.rstrip().endswith(ENVIRONMENT_REQUEST))
        self.assertNotIn('Environment section', off)
        self.assertEqual(on.replace('\n\n' + ENVIRONMENT_REQUEST, ''), off)
        with self.assertRaises(ValueError):
            Checkpoint(prompt='v2', environment_facts=True)

    def test_the_controller_lists_workspace_paths_and_missing_names(self):
        paths, missing = environment_lines(EVENTS)
        # Successful commands' workspace paths, most recent last; kernel.py is in the record already.
        self.assertEqual(paths, ['/workspace/scratch', '/workspace/scratch/probe.py', '/workspace/notes.txt'])
        self.assertEqual(missing, ['tirx_kernels.tirx_lite.add', 'tirx_lite (module)', 'fma2 (on a _InstructionProxy object)'])

    def test_only_failed_commands_error_lines_count(self):
        quoted = "AttributeError: module 'docs' has no attribute 'quoted'"
        events = [event('cat /opt/tirx-docs/FAQ.md', quoted, exit_code=1),        # a read: not scanned
                  event('python x.py', quoted + '\nbut it ran', exit_code=0),     # succeeded: not scanned
                  event('python y.py', 'printed: ' + quoted, exit_code=1),         # not an error line
                  {'action': {'name': 'edit_file', 'arguments': {'path': '/workspace/failed.py'}},
                   'observation': {'tool_result': {'exit_code': 1, 'output': 'old_string not found'}}}]
        self.assertEqual(environment_lines(events), ([], []))

    def test_a_later_success_clears_a_missing_name(self):
        later = EVENTS + [event('python -c "import tirx_lite; print(1)"'),
                          event("python -c 'import tirx_kernels.tirx_lite as txl; txl.add(1)'")]
        self.assertEqual(environment_lines(later)[1], ['fma2 (on a _InstructionProxy object)'])

    def test_huge_or_adversarial_text_stays_bounded(self):
        long_name = 'a' * 5000
        events = [event('python z.py', f"AttributeError: module '{long_name}' has no attribute 'b'\n" * 3
                        + "AttributeError: module 'm' has no attribute 'ok'\n" + 'x' * 200000, exit_code=1),
                  event('touch /workspace/' + 'p' * 400, exit_code=0)]
        paths, missing = environment_lines(events)
        self.assertEqual((paths, missing), ([], ['m.ok']))
        many = [event(f'python {i}.py', f"AttributeError: module 'm' has no attribute 'n{i}'", exit_code=1)
                for i in range(50)]
        self.assertEqual(len(environment_lines(many)[1]), 12)
        self.assertTrue(all(len(entry) <= 120 for entry in environment_lines(many)[1]))

    def test_the_record_adds_them_only_when_on(self):
        options = dict(turns_used=5, turns_total=10, generated_left=100, generated_total=200, compactions_used=0,
                       compactions_total=2, tokenizer=Tokenizer(), limit=10000)
        metadata = {'tirx_events': EVENTS, 'tirx_candidates': []}
        off = state_block(metadata, 'print(1)\n', **options)
        on = state_block(metadata, 'print(1)\n', environment=True, **options)
        self.assertNotIn('Workspace paths', off)
        self.assertTrue(on.startswith(off))
        self.assertIn('- Workspace paths your commands named: /workspace/scratch, /workspace/scratch/probe.py, '
                      '/workspace/notes.txt.', on)
        self.assertIn('- Names the tool output reported missing: tirx_kernels.tirx_lite.add, tirx_lite (module), '
                      'fma2 (on a _InstructionProxy object).', on)


if __name__ == '__main__':
    unittest.main()


class ReadFactsTests(unittest.TestCase):
    """summary_read_facts (compaction.READ_FACTS): CPU-only."""

    def test_the_request_splits_verified_from_read_facts(self):
        from .compaction import READ_FACTS, STATE_FIRST, prompt_text
        on = Checkpoint(prompt='v3', summary_order='state_first', read_facts=True, edit_tool=True).request()
        off = Checkpoint(prompt='v3', summary_order='state_first', edit_tool=True).request()
        self.assertTrue(on.startswith(prompt_text(READ_FACTS).rstrip('\n')))
        self.assertTrue(off.startswith(prompt_text(STATE_FIRST).rstrip('\n')))
        self.assertEqual(on.removeprefix(prompt_text(READ_FACTS).rstrip('\n')),
                         off.removeprefix(prompt_text(STATE_FIRST).rstrip('\n')))
        self.assertIn('5. Verified by running:', on)
        self.assertIn('compiled or ran in this episode', on)
        self.assertIn('6. Read in docs or source: up to 10 facts', on)
        self.assertIn('(path) of the file it was read in', on)
        self.assertIn('8. References:', on)
        self.assertIn('at most about 1,000 tokens', on)
        self.assertNotIn('Verified API facts', on)
        self.assertNotRegex(on.lower(), r'rmsnorm|silu|gemm|attention|quant|gdn|kda|tirx|tma|tcgen')
        numbers = [int(line.split('.')[0]) for line in on.splitlines() if line[:1].isdigit()]
        self.assertEqual(numbers, list(range(1, 9)))

    def test_it_needs_the_state_first_order(self):
        for options in ({'prompt': 'v3'}, {'prompt': 'v2'}, {'prompt': 'v3', 'summary_template': 'facts'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Checkpoint(read_facts=True, **options)
