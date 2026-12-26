"""Baseline launcher/prompt invariants; run with the pinned inference Python."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import unittest

from .explore_b200 import argument_parser, task_prompt, DEFAULT_IMAGE

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('api_study', ROOT/'setup/tirx-b200/run_api_study.py')
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


class BaselineTests(unittest.TestCase):
    def test_default_prompt_matches_rc0_profile(self):
        # Same neutral prompt, with the split API type named Function; it cites GEMM.md (image v10) and states the error the
        # oracle allows.
        self.assertEqual(hashlib.sha256(task_prompt().encode()).hexdigest(),
                         '3cc8f2b9a60f14dcfd600f85cd8bf9a06140aae3eb204f26ef973ee73e316aeb')
        self.assertEqual(task_prompt(), api.task_prompt())
        self.assertEqual(DEFAULT_IMAGE, api.IMAGE)

    def test_explicit_size_and_budget_reach_model(self):
        prompt = task_prompt(1024, 60, 65536)
        self.assertIn('1024x1024 BF16', prompt)
        self.assertIn('M=N=K=1024', prompt)
        self.assertIn('Budget: 60 turns, 65536 context tokens.', prompt)
        self.assertNotIn('128x128', prompt)
        with self.assertRaises(ValueError):
            task_prompt(256)
        for task, size in [('silu_and_mul', 1024), ('attention', 128), ('unknown', 128)]:
            with self.subTest(task=task, size=size), self.assertRaises(ValueError):
                task_prompt(size=size, task=task)

    def test_defaults_and_retired_options(self):
        parser = argument_parser()
        required = ['--output', '/tmp/test', '--model', '/tmp/model']
        args = parser.parse_args(required)
        self.assertEqual((args.size, args.max_turns, args.max_context, args.max_new_tokens),
                         (128, 48, 131072, 8192))
        self.assertTrue(args.thinking)
        self.assertTrue(Path(args.instructions_json).is_file())
        for option in ('--condition', '--draft-by-turn', '--constrain-arguments',
                       '--editing-tools', '--no-show-progress', '--evaluate-final-candidate'):
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(required+[option])

    def test_text_tool_output_preserves_errors_and_every_text_block(self):
        observation = {'content': [{'type': 'text', 'text': 'first\n'},
                                   {'type': 'text', 'text': 'second\nerror: bad grid'}], 'isError': True}
        output = api.tool_output(observation)
        self.assertEqual(json.loads(output[0]['text']), {'isError': True})
        self.assertEqual([block['text'] for block in output[1:]],
                         [block['text'] for block in observation['content']])
        for unusual in ({'error': 'bad arguments'}, {'content': []},
                        {'content': [{'type': 'image', 'data': 'preserved'}]}):
            self.assertEqual(json.loads(api.tool_output(unusual)[0]['text']), unusual)

    def test_reliability_rejects_changed_frozen_source_before_launch(self):
        spec = importlib.util.spec_from_file_location('reliability', ROOT/'setup/tirx-b200/run_reliability.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        with self.assertRaisesRegex(RuntimeError, 'Frozen source changed'):
            runner.verify({'source_sha256': {'examples/tirx_agent/core.py': '0'*64}})


if __name__ == '__main__':
    unittest.main()
