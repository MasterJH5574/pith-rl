"""The numbers the summary requests name (compaction.PROMPT_NUMBERS) and summary thinking under the
v12q settings: CPU-only.

python3 -m unittest examples.tirx_agent.test_compaction_numbers -v
"""
import hashlib
import unittest

from .compaction import (FACTS, PROMPT, PROMPT_NUMBERS, PROMPTS, READ_FACTS, READ_FACTS_RANGES, RETRY_SYSTEM,
                         STATE_FIRST, SUMMARY_TARGETS, VERSIONS, Checkpoint, prompt_text)
from . import test_core
from .test_core import tool_call

# sha256 of each summary request file before its numbers became placeholders (dc437da5).
TEMPLATES = {
    'compaction-facts.txt': '883a40d7be0b63cbbac11f71a3725039c7aa28bcf42c38f810b47764966080ac',
    'compaction-v1.txt': 'efc2e5674e8701cf99ee7cab21ec9fa8fdc1e16a920ab2db33764399db8e025f',
    'compaction-v2.txt': '7598f355ed2fe46832e9a949f749e44d1e3fdee159972ebb09d35c2a633d9b06',
    'compaction-v3-state-first-read-facts-ranges.txt': 'dcd888726ccd52095fb182be565ed7f4de809eb786e35b5b882d03949c448d85',
    'compaction-v3-state-first-read-facts.txt': '2af06b53b447315624f8f66d6ca48d4b2d24267a952f8991b3c873d18b5c9ab1',
    'compaction-v3-state-first.txt': '6cf5f30843155e49bb0b40b52e0610ed926dd3594aab45b3d3bbb148f1bdecfb',
    'compaction-v3.txt': '6e78bcc75149ac2916eb728ddd9d8fd47d57333c6fb867d9aa39321dc8c541de',
}
# The first 16 hex digits of sha256(Checkpoint(**options).request(cap)) at dc437da5.
REQUESTS = [
    ({}, None, '7598f355ed2fe468'),
    ({}, 600, '7598f355ed2fe468'),
    ({'resume_wording': 'window'}, None, 'f99fd19fcddd83a6'),
    ({'resume_wording': 'window'}, 600, 'f99fd19fcddd83a6'),
    ({'prompt': 'v3'}, None, '6e78bcc75149ac29'),
    ({'prompt': 'v3'}, 600, '364fa8ebd9a2806c'),
    ({'prompt': 'v3', 'edit_tool': True, 'environment_facts': True}, None, 'e10d82ad2656eed1'),
    ({'prompt': 'v3', 'edit_tool': True, 'environment_facts': True}, 600, 'a28e2062f5f42dd0'),
    ({'prompt': 'v3', 'resume_wording': 'window'}, None, 'f4526de8e2b027f4'),
    ({'prompt': 'v3', 'resume_wording': 'window'}, 600, 'ff0273ae3a5b5f05'),
    ({'prompt': 'v3', 'summary_order': 'state_first'}, None, '6cf5f30843155e49'),
    ({'prompt': 'v3', 'summary_order': 'state_first'}, 600, 'c6718cf57b2af2e3'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'edit_tool': True, 'environment_facts': True}, None, '5ac033fb1fd61d6b'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'edit_tool': True, 'environment_facts': True}, 600, '4342b782b39bb08e'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'resume_wording': 'window'}, None, '7a0d3f172c618224'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'resume_wording': 'window'}, 600, 'f5e7cdc80c223d11'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True}, None, '2af06b53b4473156'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True}, 600, '28ffbead43632e18'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'edit_tool': True, 'environment_facts': True}, None, '10648baec0384cf5'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'edit_tool': True, 'environment_facts': True}, 600, '88fc619f6ac9e761'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'resume_wording': 'window'}, None, '66cc3fff0c179ce4'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'resume_wording': 'window'}, 600, 'c712743bce5394a1'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'references': 'ranges'}, None, 'dcd888726ccd5209'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'references': 'ranges'}, 600, 'e9976bf58b316d7f'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'references': 'ranges', 'edit_tool': True, 'environment_facts': True}, None, 'de3f87fab76d465a'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'references': 'ranges', 'edit_tool': True, 'environment_facts': True}, 600, '4c218d670de88105'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'references': 'ranges', 'resume_wording': 'window'}, None, '857d5324c03316ac'),
    ({'prompt': 'v3', 'summary_order': 'state_first', 'read_facts': True, 'references': 'ranges', 'resume_wording': 'window'}, 600, 'b84a52572eb58000'),
    ({'prompt': 'v3', 'summary_template': 'facts'}, None, '883a40d7be0b63cb'),
    ({'prompt': 'v3', 'summary_template': 'facts'}, 600, '883a40d7be0b63cb'),
    ({'prompt': 'v3', 'summary_template': 'facts', 'edit_tool': True, 'environment_facts': True}, None, '7f9317a340ec0bf8'),
    ({'prompt': 'v3', 'summary_template': 'facts', 'edit_tool': True, 'environment_facts': True}, 600, '7f9317a340ec0bf8'),
    ({'prompt': 'v3', 'summary_template': 'facts', 'resume_wording': 'window'}, None, 'a4c95069b5dafafd'),
    ({'prompt': 'v3', 'summary_template': 'facts', 'resume_wording': 'window'}, 600, 'a4c95069b5dafafd'),
]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class PromptNumberTests(unittest.TestCase):
    def test_defaults_render_every_template_byte_identical(self):
        self.assertEqual(sorted(p.name for p in PROMPTS.glob('compaction-*.txt')), sorted(TEMPLATES))
        for path in PROMPTS.glob('compaction-*.txt'):
            with self.subTest(path.name):
                text = prompt_text(path)
                self.assertEqual(sha(text), TEMPLATES[path.name])
                self.assertNotRegex(text, r'\{summary_\w+\}')

    def test_defaults_render_every_request_byte_identical(self):
        for options, cap, digest in REQUESTS:
            with self.subTest(options=options, cap=cap):
                self.assertEqual(sha(Checkpoint(**options).request(cap))[:16], digest)

    def test_every_number_is_a_placeholder_in_the_templates_that_name_it(self):
        named = {name: sorted(p.name for p in SUMMARY_TARGETS if '{' + name + '}' in p.read_text())
                 for name in PROMPT_NUMBERS}
        self.assertEqual(named, {
            'summary_target_tokens': sorted(p.name for p in SUMMARY_TARGETS),
            'summary_verified_names': sorted(p.name for p in (VERSIONS['v3'], STATE_FIRST, READ_FACTS,
                                                              READ_FACTS_RANGES)),
            'summary_read_facts_limit': sorted(p.name for p in (READ_FACTS, READ_FACTS_RANGES)),
            'summary_reference_paths': sorted(p.name for p in (VERSIONS['v3'], STATE_FIRST, READ_FACTS,
                                                               READ_FACTS_RANGES)),
            'summary_fact_lines': [FACTS.name]})
        self.assertEqual({p.name: n for p, n in SUMMARY_TARGETS.items()}, {
            'compaction-v2.txt': 1200, 'compaction-v3.txt': 800, 'compaction-v3-state-first.txt': 800,
            'compaction-v3-state-first-read-facts.txt': 1000,
            'compaction-v3-state-first-read-facts-ranges.txt': 1000, 'compaction-facts.txt': 500})

    def test_a_set_number_replaces_only_its_own(self):
        qc = dict(prompt='v3', summary_order='state_first', read_facts=True, summary_tokens=4096)
        base = Checkpoint(**qc).request()
        numbers = {'summary_target_tokens': 2048, 'summary_verified_names': 12, 'summary_read_facts_limit': 6,
                   'summary_reference_paths': 3}
        text = Checkpoint(**qc, prompt_numbers=numbers).request()
        self.assertIn('at most about 2,048 tokens', text)
        self.assertIn('up to 12 exact names', text)
        self.assertIn('up to 6 facts read', text)
        self.assertIn('at most 3 paths', text)
        expected = (base.replace('about 1,000 tokens', 'about 2,048 tokens').replace('up to 10 exact', 'up to 12 exact')
                    .replace('up to 10 facts', 'up to 6 facts').replace('at most 5 paths', 'at most 3 paths'))
        self.assertEqual(text, expected)
        v2 = Checkpoint(prompt_numbers={'summary_target_tokens': 1500}).request()
        self.assertEqual(v2, prompt_text(PROMPT).replace('under about 1,200 tokens', 'under about 1,500 tokens'))
        facts = Checkpoint(prompt='v3', summary_template='facts', prompt_numbers={'summary_fact_lines': 6}).request()
        self.assertIn('5. Facts, at most 6 lines, each tagged:', facts)

    def test_summary_budget_scale_still_names_a_lower_cap(self):
        checkpoint = Checkpoint(prompt='v3', summary_order='state_first', read_facts=True, summary_tokens=4096,
                                budget_scale=True, prompt_numbers={'summary_target_tokens': 2048})
        self.assertIn('at most about 2,048 tokens', checkpoint.request(4096))
        self.assertIn('at most about 1,500 tokens', checkpoint.request(1500))

    def test_the_target_is_at_most_the_cap(self):
        qc = dict(prompt='v3', summary_order='state_first', read_facts=True)
        Checkpoint(**qc, summary_tokens=2048, prompt_numbers={'summary_target_tokens': 2048})
        with self.assertRaisesRegex(ValueError, r'summary_target_tokens \(2049\) must be at most the summary cap'):
            Checkpoint(**qc, summary_tokens=2048, prompt_numbers={'summary_target_tokens': 2049})
        # The facts template caps the summary at FACTS_SUMMARY_TOKENS whatever summary_tokens says.
        with self.assertRaisesRegex(ValueError, 'summary_tokens \\(1024\\)'):
            Checkpoint(prompt='v3', summary_template='facts', summary_tokens=4096,
                       prompt_numbers={'summary_target_tokens': 2000})

    def test_a_number_must_be_named_by_the_selected_request_and_positive(self):
        with self.assertRaisesRegex(ValueError, 'summary_read_facts_limit is not named'):
            Checkpoint(prompt='v3', prompt_numbers={'summary_read_facts_limit': 4})
        with self.assertRaisesRegex(ValueError, 'summary_verified_names is not named'):
            Checkpoint(prompt_numbers={'summary_verified_names': 4})
        with self.assertRaisesRegex(ValueError, 'Unknown summary request number'):
            Checkpoint(prompt_numbers={'summary_words': 4})
        for bad in (0, -1, True, 1.5, '800'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'positive integer'):
                Checkpoint(prompt_numbers={'summary_target_tokens': bad})


class ConfigTests(unittest.TestCase):
    def test_summary_options(self):
        from .generate import summary_options
        self.assertEqual(summary_options({'compaction': True}, False), {})
        self.assertEqual(summary_options({'compaction': True, 'summary_target_tokens': 2048,
                                          'summary_reference_paths': 3}, False),
                         {'prompt_numbers': {'summary_target_tokens': 2048, 'summary_reference_paths': 3}})
        self.assertEqual(summary_options({'compaction': True, 'summary_think_tokens': 2048}, True),
                         {'think_tokens': 2048})
        with self.assertRaisesRegex(ValueError, 'summary_think_tokens requires summary_thinking'):
            summary_options({'compaction': True, 'summary_think_tokens': 2048}, False)
        for bad in (0, True, 1.5):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'summary_think_tokens must be'):
                summary_options({'compaction': True, 'summary_think_tokens': bad}, True)
        with self.assertRaisesRegex(ValueError, 'summary_target_tokens requires compaction'):
            summary_options({'compaction': False, 'summary_target_tokens': 2048}, False)


class QcThinkingTests(unittest.IsolatedAsyncioTestCase):
    """summary_thinking with the v12qc settings: read facts, state_first, compaction_reasoning empty,
    retry, tail bound, state block, fit_summary and skip."""
    # Imported through the module, so that its tests are not collected here again.
    SUMMARY = test_core.ControllerFixTests.SUMMARY
    setUp = test_core.ControllerFixTests.setUp
    episode = test_core.ControllerFixTests.episode
    NOTE = '1. Workspace\n- kernel.py drafted\n4. Next action\n- evaluate kernel.py'

    @staticmethod
    def qc(**options):
        return Checkpoint(**{'trigger_fraction': .5, 'prompt': 'v3', 'summary_order': 'state_first',
                             'read_facts': True, 'retry': True, 'tail_bound': True, 'state': True,
                             'truncation_note': 'v12', 'reasoning': 'empty', 'fit_summary': True,
                             'turn_tokens': 600, 'max_compactions': 1, 'summary_tokens': 800,
                             'thinking': True, 'think_tokens': 300, **options})

    @staticmethod
    def action(n, remaining):
        return '<think>' + 'r' * 50 + '</think>' + tool_call('run_command', command='step %d ' % n + 'x' * 400), 'stop'

    async def run_qc(self, summary, **options):
        result = await self.episode(self.action, summary, self.qc(**options), max_context=12000,
                                    max_generated_tokens=20000, max_turns=20, max_turn_tokens=600)
        segments = [s for s in result.metadata['tirx_closed_segments'] if s['kind'] == 'summary']
        compaction, = result.metadata['tirx_compactions']
        return result, segments, compaction

    async def test_the_note_is_the_text_after_thinking(self):
        body = 'weigh what to keep: ' + 'plan ' * 30 + '</think>\n' + self.NOTE
        result, (summary,), compaction = await self.run_qc(lambda n: (body, 'stop'),
                                                           prompt_numbers={'summary_target_tokens': 600})
        request, cap = self.summaries[0]
        self.assertEqual(cap, 300)  # the first call is capped at the thinking budget
        self.assertIn('Output only the checkpoint, at most about 600 tokens', request)
        self.assertIn('6. Read in docs or source: up to 10 facts', request)
        self.assertTrue(compaction['landed'] and not compaction['fallback'])
        self.assertEqual(summary['note'], self.NOTE)
        self.assertEqual(summary['raw_note'], self.NOTE)
        self.assertFalse(summary['think_closed_by_controller'])
        self.assertEqual(summary['loss_mask'], [1] * summary['response_length'])
        text = self.tokenizer.decode(result.tokens)
        self.assertIn(self.NOTE, text)
        self.assertIn('Controller record of this episode', text)
        self.assertNotIn('plan plan', text)

    async def test_unclosed_thinking_is_closed_and_the_note_follows_under_the_note_cap(self):
        bodies = ['t' * 5000, self.NOTE]
        result, (summary,), compaction = await self.run_qc(lambda n: (bodies[n], 'length' if n == 0 else 'stop'))
        self.assertTrue(summary['think_closed_by_controller'])
        self.assertEqual([cap for _, cap in self.summaries], [300, 800])
        self.assertEqual(summary['note'], self.NOTE)
        self.assertTrue(compaction['landed'])

    async def test_a_summary_that_calls_a_tool_is_retried_with_thinking_and_both_are_trained(self):
        bodies = ['decide </think>' + tool_call('run_command', command='ls'), 'decide again </think>\n' + self.NOTE]
        result, (first, retried), compaction = await self.run_qc(lambda n: (bodies[n], 'stop'))
        self.assertTrue(self.summaries[1][0].startswith('<|im_start|>system\n' + RETRY_SYSTEM))
        self.assertEqual([cap for _, cap in self.summaries], [300, 300])
        self.assertEqual((compaction['summaries'], compaction['problem'], compaction['fallback']), (2, None, False))
        self.assertEqual((first['landed'], retried['landed']), (False, True))
        # The discarded summary stays a training segment with all its sampled tokens.
        self.assertEqual(sum(first['loss_mask']), first['response_length'])
        self.assertEqual(retried['note'], self.NOTE)


    async def test_a_note_written_in_the_thinking_call_is_cut_at_the_note_cap(self):
        # A note cap below the thinking budget (summary_budget_scale can make it 512): the note
        # written after an early </think> in the first call stops at the cap, not at the budget.
        body = 'short </think>\n' + self.NOTE + '\n' + 'more detail\n' * 60
        result, (summary,), compaction = await self.run_qc(lambda n: (body, 'length'), summary_tokens=280,
                                                           think_tokens=600, retry=False)
        self.assertEqual(self.summaries[0][1], 600)
        self.assertEqual(summary['finish_reason'], 'length')
        self.assertLessEqual(len(summary['raw_note']), 280)
        self.assertTrue(summary['note'].startswith(self.NOTE))
        self.assertTrue(compaction['landed'])


if __name__ == '__main__':
    unittest.main()
