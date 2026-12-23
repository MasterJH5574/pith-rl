"""CPU-only checks of the optional edit_file tool: python3 -m unittest examples.tirx_agent.test_edit_tool."""

import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

from .core import bounded_process, parse_action, run_episode
from .edit_tool import (EDIT_TOOL, INSTRUCTIONS, TOOL_LINE, WORKFLOW_NOTE, MAX_COMMAND_BYTES, configure, edit_command, edit_file,
                        edit_observation)
from .test_core import Environment, Sample, Tokenizer
from .tool_grammar import harmony_structure

# inference.TOOLS without importing Torch/Transformers.
TOOLS = [{'type': 'function', 'function': {'name': name, 'description': name, 'parameters': parameters}}
         for name, parameters in (
             ('run_command', {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}),
             ('evaluate', {'type': 'object', 'properties': {}}),
             ('submit', {'type': 'object', 'properties': {}}))]

KERNEL = '''def gemm(a, b):
    acc = 0
    for k in range(128):
        acc += a[k] * b[k]
    return acc

def helper():
    acc = 0
    return acc
'''


class LocalEnvironment:
    """Runs the harness-built command with a local shell, as the sandbox does with bash -c."""
    def __init__(self):
        self.commands = []

    async def run(self, command):
        self.commands.append(command)
        # The sandbox's interpreter is /usr/bin/python3; locally use this test's interpreter.
        command = command.replace('/usr/bin/python3', sys.executable, 1)
        return await bounded_process(['/bin/bash', '-c', command], timeout=30)


class EditScriptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = os.path.realpath(self.directory.name)
        self.kernel = Path(self.root, 'kernel.py')
        self.kernel.write_text(KERNEL)
        self.env = LocalEnvironment()

    def tearDown(self):
        self.directory.cleanup()

    async def edit(self, path, old, new):
        return await edit_file(self.env, {'path': path, 'old_string': old, 'new_string': new}, workspace=self.root)

    async def test_unique_match_is_replaced_exactly(self):
        self.kernel.chmod(0o750)
        result = await self.edit(f'{self.root}/kernel.py', '    for k in range(128):\n',
                                 '    for k in range(0, 128, 2):\n')
        self.assertEqual(set(result), {'exit_code', 'timed_out', 'truncated', 'output'})
        self.assertEqual(result['exit_code'], 0, result)
        self.assertFalse(result['timed_out'])
        self.assertEqual(self.kernel.read_text(), KERNEL.replace('range(128)', 'range(0, 128, 2)'))
        self.assertEqual(stat.S_IMODE(self.kernel.stat().st_mode), 0o750)
        self.assertTrue(result['output'].startswith(f'Edited {self.root}/kernel.py at line 3; the file now has 9 lines.'))
        # The edited line with two lines of context on each side, numbered like cat -n.
        self.assertIn('     3\t    for k in range(0, 128, 2):\n', result['output'])
        self.assertIn('     1\tdef gemm(a, b):\n', result['output'])
        self.assertIn('     5\t    return acc\n', result['output'])
        self.assertNotIn('helper', result['output'])
        self.assertEqual([p.name for p in Path(self.root).iterdir()], ['kernel.py'])  # No temporary left.

    async def test_relative_path_resolves_in_the_workspace(self):
        result = await self.edit('kernel.py', 'def helper():', 'def helper2():')
        self.assertEqual(result['exit_code'], 0, result)
        self.assertIn('def helper2():', self.kernel.read_text())

    async def test_deletion_and_crlf_bytes_are_preserved(self):
        self.kernel.write_bytes(b'a = 1\r\nb = 2\r\nc = 3\r\n')
        result = await self.edit('kernel.py', 'b = 2\r\n', '')
        self.assertEqual(result['exit_code'], 0, result)
        self.assertEqual(self.kernel.read_bytes(), b'a = 1\r\nc = 3\r\n')

    async def test_long_replacement_shows_only_its_ends(self):
        body = ''.join(f'    x{i} = {i}\n' for i in range(30))
        result = await self.edit('kernel.py', '    acc = 0\n    for k', body + '    acc = 0\n    for k')
        self.assertEqual(result['exit_code'], 0, result)
        self.assertIn('x0 = 0', result['output'])
        self.assertIn('x29 = 29', result['output'])
        self.assertNotIn('x15 = 15', result['output'])
        self.assertIn('edited lines not shown', result['output'])

    async def test_no_match_leaves_the_file_and_says_so(self):
        result = await self.edit('kernel.py', 'acc -= 1', 'acc += 1')
        self.assertEqual(result['exit_code'], 1)
        self.assertIn('old_string was not found', result['output'])
        self.assertIn('nothing changed', result['output'])
        self.assertEqual(self.kernel.read_text(), KERNEL)

    async def test_no_match_points_at_text_differing_only_in_indentation(self):
        result = await self.edit('kernel.py', 'for k in range(128):\n  acc += a[k] * b[k]', 'pass')
        self.assertEqual(result['exit_code'], 1)
        self.assertIn('differs only in indentation or surrounding whitespace starts at line 3', result['output'])
        self.assertIn("sed -n '3,4p'", result['output'])
        self.assertEqual(self.kernel.read_text(), KERNEL)

    async def test_multiple_matches_list_count_and_lines(self):
        result = await self.edit('kernel.py', '    acc = 0\n', '    acc = 1\n')
        self.assertEqual(result['exit_code'], 1)
        self.assertIn('old_string matches 2 times', result['output'])
        self.assertIn('at lines 2, 8', result['output'])
        self.assertIn('nothing changed', result['output'])
        self.assertEqual(self.kernel.read_text(), KERNEL)

    async def test_overlapping_matches_are_not_unique(self):
        self.kernel.write_text('aaa\n')
        result = await self.edit('kernel.py', 'aa', 'b')
        self.assertIn('matches 2 times', result['output'])
        self.assertEqual(self.kernel.read_text(), 'aaa\n')

    async def test_missing_file_and_directory(self):
        result = await self.edit('notes.py', 'x', 'y')
        self.assertEqual(result['exit_code'], 1)
        self.assertIn('does not exist. Create it with run_command', result['output'])
        Path(self.root, 'dir').mkdir()
        result = await self.edit('dir', 'x', 'y')
        self.assertIn('not a regular file', result['output'])

    async def test_symlink_out_of_the_workspace_is_refused_in_the_sandbox(self):
        with tempfile.TemporaryDirectory() as outside:
            target = Path(outside, 'secret.py')
            target.write_text('value = 1\n')
            Path(self.root, 'link.py').symlink_to(target)
            result = await self.edit('link.py', 'value = 1', 'value = 2')
            self.assertEqual(result['exit_code'], 1)
            self.assertIn('outside', result['output'])
            self.assertEqual(target.read_text(), 'value = 1\n')

    async def test_paths_outside_the_workspace_are_refused_before_the_sandbox(self):
        for path in ('/etc/passwd', '../kernel.py', f'{self.root}/../x.py', f'{self.root}2/kernel.py', self.root, '', ' '):
            with self.subTest(path=path):
                result = await self.edit(path, 'x', 'y')
                self.assertEqual(result['exit_code'], 1)
                self.assertTrue('outside' in result['output'] or 'needs a file path' in result['output'], result)
        self.assertEqual(self.env.commands, [])

    async def test_empty_identical_and_oversized_edits_are_refused(self):
        for old, new, message in (('', 'x', 'old_string is empty'),
                                  ('acc', 'acc', 'identical'),
                                  ('acc = 0', 'y' * MAX_COMMAND_BYTES, 'too large')):
            with self.subTest(message=message):
                result = await self.edit('kernel.py', old, new)
                self.assertEqual(result['exit_code'], 1)
                self.assertIn(message, result['output'])
        self.assertEqual(self.env.commands, [])
        self.assertEqual(self.kernel.read_text(), KERNEL)

    async def test_shell_metacharacters_are_data_not_shell(self):
        new = "    acc = 0  # $(touch pwned) `touch pwned2` '\"; rm -rf / \\\n"
        result = await self.edit('kernel.py', '    acc = 0\n    for', new + '    for')
        self.assertEqual(result['exit_code'], 0, result)
        self.assertIn(new, self.kernel.read_text())
        self.assertFalse(Path(self.root, 'pwned').exists() or Path('pwned').exists())

    def test_command_passes_arguments_only_as_base64(self):
        command, refusal = edit_command({'path': '/workspace/kernel.py', 'old_string': 'MARKER_OLD',
                                         'new_string': 'MARKER_NEW'})
        self.assertIsNone(refusal)
        self.assertTrue(command.startswith('/usr/bin/python3 -I -c '))
        self.assertNotIn('MARKER', command)

    def test_unexpected_sandbox_result_is_reported(self):
        timed_out = {'exit_code': 124, 'timed_out': True, 'truncated': False, 'output': ''}
        observation = edit_observation(timed_out)
        self.assertTrue(observation['timed_out'])
        self.assertIn('did not complete', observation['output'])
        crash = edit_observation({'exit_code': 1, 'timed_out': False, 'truncated': False, 'output': 'Traceback ...'})
        self.assertEqual(crash['exit_code'], 1)
        self.assertIn('Traceback', crash['output'])


QWEN_EDIT = ('<tool_call>\n<function=edit_file>\n<parameter=path>\n/workspace/kernel.py\n</parameter>\n'
             '<parameter=old_string>\n    acc = 0\n\n</parameter>\n<parameter=new_string>\n    acc = 1.0\n\n'
             '</parameter>\n</function>\n</tool_call>')
EXPECTED = {'path': '/workspace/kernel.py', 'old_string': '    acc = 0\n', 'new_string': '    acc = 1.0\n'}


class EditParseTests(unittest.TestCase):
    def test_json_native_glm_and_harmony_calls(self):
        calls = {
            'json': json.dumps({'name': 'edit_file', 'arguments': EXPECTED}),
            'qwen': '<think>Change the init.</think>\n\n' + QWEN_EDIT,
            'glm': ('<tool_call>edit_file<arg_key>path</arg_key><arg_value>/workspace/kernel.py</arg_value>'
                    '<arg_key>old_string</arg_key><arg_value>    acc = 0\n</arg_value>'
                    '<arg_key>new_string</arg_key><arg_value>    acc = 1.0\n</arg_value></tool_call>'),
            'harmony': ('<|start|>assistant to=functions.edit_file<|channel|>commentary<|message|>'
                        + json.dumps(EXPECTED) + '<|call|>'),
        }
        for kind, text in calls.items():
            with self.subTest(kind=kind):
                self.assertEqual(parse_action(text, edit_tool=True), ('edit_file', EXPECTED))

    def test_edit_file_is_unknown_without_the_option(self):
        for text in (json.dumps({'name': 'edit_file', 'arguments': EXPECTED}), QWEN_EDIT):
            with self.subTest(text=text[:20]):
                with self.assertRaisesRegex(ValueError, 'run_command|Unsupported'):
                    parse_action(text)
        # Named as a tool the episode does not have, with the ones it has.
        with self.assertRaisesRegex(ValueError, r'^There is no tool named edit_file; the tools are run_command / '
                                                r'evaluate / submit\.'):
            parse_action(json.dumps({'name': 'edit_file', 'arguments': EXPECTED}))

    def test_other_tools_parse_as_before_with_the_option(self):
        for text, expected in (('{"name":"run_command","arguments":{"command":"ls"}}', ('run_command', {'command': 'ls'})),
                               ('<tool_call>\n<function=evaluate>\n</function>\n</tool_call>', ('evaluate', {})),
                               ('<tool_call>\n<function=run_command>\n<parameter=command>\nls -l\n</parameter>\n</function>\n</tool_call>',
                                ('run_command', {'command': 'ls -l'}))):
            self.assertEqual(parse_action(text, edit_tool=True), expected)
            self.assertEqual(parse_action(text), expected)

    def test_malformed_edit_calls_are_rejected(self):
        invalid = [
            json.dumps({'name': 'edit_file', 'arguments': {'path': 'k.py', 'old_string': 'a'}}),
            json.dumps({'name': 'edit_file', 'arguments': {**EXPECTED, 'replace_all': True}}),
            json.dumps({'name': 'edit_file', 'arguments': {**EXPECTED, 'path': 3}}),
            QWEN_EDIT.replace('<parameter=path>', '<parameter=old_string>'),  # duplicate key
            QWEN_EDIT.replace('</function>', 'stray text\n</function>'),
        ]
        for text in invalid:
            with self.subTest(text=text[:60]):
                with self.assertRaisesRegex(ValueError, 'edit_file|Malformed'):
                    parse_action(text, edit_tool=True)

    def test_grammar_constrains_edit_arguments(self):
        structure = harmony_structure([*TOOLS, EDIT_TOOL])
        tags = [t for t in structure['format']['tags'] if 'functions.edit_file<' in t['begin'] or 'functions.edit_file ' in t['begin']]
        self.assertEqual(len(tags), 7)
        schema = tags[0]['content']['json_schema']
        self.assertEqual(schema['required'], ['path', 'old_string', 'new_string'])
        self.assertFalse(schema['additionalProperties'])
        self.assertEqual({k: v['type'] for k, v in schema['properties'].items()},
                         {'path': 'string', 'old_string': 'string', 'new_string': 'string'})


BASE = 'Tools\n- run_command: runs.\n- evaluate: checks.'


class EditEpisodeTests(unittest.IsolatedAsyncioTestCase):
    def test_configure_is_unchanged_without_the_key(self):
        for config in ({}, {'edit_tool': False}):
            self.assertEqual(configure(config, TOOLS, 'base'), (False, TOOLS, 'base'))
        enabled, tools, instructions = configure({'edit_tool': True}, TOOLS, BASE)
        self.assertTrue(enabled)
        self.assertEqual([t['function']['name'] for t in tools], ['run_command', 'edit_file', 'evaluate', 'submit'])
        listed = 'Tools\n- run_command: runs.\n' + TOOL_LINE + '- evaluate: checks.'
        self.assertEqual(instructions, listed + '\n\n' + INSTRUCTIONS)
        with self.assertRaises(ValueError):  # no list of tools to name it in
            configure({'edit_tool': True}, TOOLS, 'base')
        self.assertEqual(len(TOOLS), 3)
        with self.assertRaises(ValueError):
            configure({'edit_tool': 'yes'}, TOOLS, 'base')

    def test_workflow_note_only_with_its_switch(self):
        plain = configure({'edit_tool': True}, TOOLS, BASE)
        for config in ({'edit_tool': True, 'workflow_note': False}, {'edit_tool': True}):
            self.assertEqual(configure(config, TOOLS, BASE), plain)
            self.assertNotIn(WORKFLOW_NOTE, configure(config, TOOLS, BASE)[2])
        enabled, tools, instructions = configure({'edit_tool': True, 'workflow_note': True}, TOOLS, BASE)
        self.assertEqual((enabled, tools), plain[:2])
        self.assertEqual(instructions, plain[2] + '\n\n' + WORKFLOW_NOTE)
        self.assertEqual(instructions.count(WORKFLOW_NOTE), 1)
        for config in ({'workflow_note': True}, {'edit_tool': False, 'workflow_note': True},
                       {'edit_tool': True, 'workflow_note': 'yes'}, {'edit_tool': True, 'workflow_note': 1}):
            with self.assertRaises(ValueError):
                configure(config, TOOLS, 'base')
        self.assertEqual(configure({'workflow_note': False}, TOOLS, 'base'), (False, TOOLS, 'base'))

    async def episode(self, actions, environment, **kwargs):
        sample, tokenizer, generated, requests = Sample(), Tokenizer(), [], []

        async def infer(ids, remaining):
            requests.append(ids)
            tokens = tokenizer.encode(actions.pop(0))
            generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            return {'correct': True, 'baseline_ms': 2.0, 'latency_ms': 1.0}
        result = await run_episode(None, sample, tokenizer, infer, environment, evaluate, **kwargs)
        return result, generated, requests

    async def test_edit_runs_in_the_sandbox_and_is_an_observation(self):
        class EditEnvironment(Environment):
            async def run(self, command):
                self.commands.append(command)
                self.source = '# edited kernel'
                return {'exit_code': 0, 'timed_out': False, 'truncated': False,
                        'output': json.dumps({'ok': True, 'message': 'Edited /workspace/kernel.py at line 2'}) + '\n'}
        env = EditEnvironment()
        result, generated, requests = await self.episode([
            json.dumps({'name': 'edit_file', 'arguments': EXPECTED}),
            '{"name":"submit","arguments":{}}',
        ], env, edit_tool=True, max_output_lines=120)
        self.assertEqual(len(env.commands), 1)
        self.assertTrue(env.commands[0].startswith('/usr/bin/python3 -I -c '))
        event = result.metadata['tirx_events'][0]
        self.assertEqual(event['action'], {'name': 'edit_file', 'arguments': EXPECTED})
        self.assertEqual(event['observation'], {'exit_code': 0, 'timed_out': False, 'truncated': False,
                                                'output': 'Edited /workspace/kernel.py at line 2'})
        self.assertIn('artifact_sha256', event)
        self.assertEqual([d['source'] for d in result.metadata['tirx_drafts'].values()], ['# edited kernel'])
        self.assertIn('Edited /workspace/kernel.py at line 2', bytes(requests[1]).decode())
        # Sampled tokens are trained as sampled; the observation is masked context.
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)
        self.assertEqual(len(result.rollout_log_probs), len(response))
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')

    def test_run_command_says_background_processes_end_and_the_worker_ends_them(self):
        import ast
        from pathlib import Path
        here = Path(__file__).parent
        [tools] = [node.value for node in ast.parse((here / 'inference.py').read_text()).body
                   if isinstance(node, ast.Assign) and node.targets[0].id == 'TOOLS']
        described = ast.literal_eval(tools)[0]['function']
        self.assertEqual(described['name'], 'run_command')
        self.assertEqual(described['description'].count('Background processes (also nohup) end when the command ends; '
                                                        'files in /workspace stay.'), 1)
        # Every command runs in a PID namespace of its own, whose processes die with it.
        worker = (here / 'enroot_worker.py').read_text()
        self.assertIn("base = ['unshare', '--mount', '--pid', '--mount-proc', '--fork', '--kill-child',", worker)
        self.assertIn('result = execute(base[:-1] + [str(cpu_seconds)] + argv', worker)

    async def test_refused_edit_never_reaches_the_sandbox(self):
        env = Environment()
        result, _, requests = await self.episode([
            json.dumps({'name': 'edit_file', 'arguments': {**EXPECTED, 'path': '/etc/passwd'}}),
        ], env, edit_tool=True, max_turns=1)
        self.assertEqual(env.commands, [])
        self.assertIn('outside /workspace', result.metadata['tirx_events'][0]['observation']['output'])

    async def test_without_the_option_edit_file_is_an_invalid_action(self):
        env = Environment()
        result, _, _ = await self.episode([json.dumps({'name': 'edit_file', 'arguments': EXPECTED})],
                                          env, max_turns=1, tools=TOOLS)
        self.assertEqual(env.commands, [])
        observation = result.metadata['tirx_events'][0]['observation']
        self.assertEqual(observation['hint'], 'Use exactly one supplied native function: run_command(command), '
                         'evaluate(), or submit(). Do not return a code listing or multiple calls.')
        self.assertNotIn('action', result.metadata['tirx_events'][0])

    async def test_invalid_action_hint_names_edit_file_with_the_option(self):
        result, _, _ = await self.episode(['not a call'], Environment(), max_turns=1,
                                          tools=[*TOOLS, EDIT_TOOL], edit_tool=True)
        self.assertIn('edit_file(path, old_string, new_string)',
                      result.metadata['tirx_events'][0]['observation']['hint'])


if __name__ == '__main__':
    unittest.main()
