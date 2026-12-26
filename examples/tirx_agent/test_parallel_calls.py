"""Several native tool calls in one turn (run_episode parallel_tool_calls): CPU-only.

python3 -m unittest examples.tirx_agent.test_parallel_calls -v
"""
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

from .core import (INCOMPLETE_CALL, NOT_RUN_AFTER, NOT_RUN_INVALID, NOT_RUN_LIMIT, NOT_RUN_TIME, UNPAIRED_TAG, parse_action,
                   parse_actions, run_episode)
from . import test_core as core_tests
from .test_core import Environment, Sample, Tokenizer, qwen_observation

# The chat template of Qwen3.8-27B (its tokenizer's chat_template.jinja), to check the frames
# against what the template itself renders.
TEMPLATE = Path(__file__).with_name('testdata') / 'qwen3.8-27b-chat_template.jinja'


def native(name, **arguments):
    """A Qwen-native tool call block, as the model samples it."""
    body = ''.join(f'<parameter={key}>\n{value}\n</parameter>\n' for key, value in arguments.items())
    return f'<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>'


def turn(*calls):
    return '<think>\nplan\n</think>\n\n' + '\n'.join(calls) + '<|im_end|>'


class JinjaTokenizer:
    """apply_chat_template of the real Qwen3.8 template (as transformers renders it); text only."""
    def __init__(self):
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                    extensions=['jinja2.ext.loopcontrols'])
        environment.filters['tojson'] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
        environment.globals['raise_exception'] = raise_exception
        self.template = environment.from_string(TEMPLATE.read_text())

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        assert not tokenize
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)


def import_explore():
    """explore_b200 without torch/transformers, which only its local inference backend needs."""
    fakes = {'torch': types.ModuleType('torch'), 'transformers': types.ModuleType('transformers')}
    fakes['torch'].inference_mode = lambda *args, **kwargs: (lambda function: function)
    for name in ('AutoConfig', 'AutoModelForCausalLM', 'AutoTokenizer', 'set_seed'):
        setattr(fakes['transformers'], name, object)
    with mock.patch.dict(sys.modules, fakes):
        from . import explore_b200
    return explore_b200


class TemplateFrameTests(unittest.TestCase):
    def test_several_results_render_as_the_template_renders_them(self):
        explore = import_explore()
        tokenizer = JinjaTokenizer()
        frame = explore.observations_formatter(tokenizer, True)
        single = explore.observation_formatter(tokenizer, True)
        for count in range(2, 9):
            with self.subTest(count=count):
                results = [{'tool_result': {'exit_code': index, 'output': f'line {index}\n'}} for index in range(count)]
                calls = [{'type': 'function', 'function': {'name': 'run_command', 'arguments': {'command': f'echo {i}'}}}
                         for i in range(count)]
                history = [{'role': 'system', 'content': 'Use tools.'}, {'role': 'user', 'content': 'Write a kernel.'},
                           {'role': 'assistant', 'content': '', 'reasoning_content': 'plan', 'tool_calls': calls}]
                before = tokenizer.apply_chat_template(history, tools=explore.TOOLS, enable_thinking=True)
                after = tokenizer.apply_chat_template(
                    history + [{'role': 'tool', 'content': json.dumps(result)} for result in results],
                    tools=explore.TOOLS, enable_thinking=True, add_generation_prompt=True)
                # The model samples the assistant turn up to its <|im_end|>; the frame follows it.
                self.assertTrue(before.endswith('<|im_end|>\n'))
                self.assertEqual(before[:-1] + frame(results), after)
        # One result is the single-result frame.
        self.assertEqual(frame([{'a': 1}]), single({'a': 1}))


class ParseTests(unittest.TestCase):
    def test_each_block_parses_on_its_own(self):
        text = turn(native('run_command', command='ls'), native('evaluate'))
        self.assertEqual(parse_actions(text), [('run_command', {'command': 'ls'}), ('evaluate', {})])
        # At most one block is parse_action's, which still rejects several.
        self.assertIsNone(parse_actions(turn(native('evaluate'))))
        with self.assertRaisesRegex(ValueError, 'exactly one tool call'):
            parse_action(text)
        calls = parse_actions(turn(native('run_command', command='ls'), native('read_file', path='x'),
                                   '<tool_call>\n<function=evaluate>'))
        self.assertEqual(calls[0], ('run_command', {'command': 'ls'}))
        self.assertIsInstance(calls[1], ValueError)
        self.assertEqual(str(calls[2]), INCOMPLETE_CALL)
        # A stray closing tag is not a cut-off call.
        calls = parse_actions(turn(native('evaluate'), native('submit'), '</tool_call>'))
        self.assertEqual(str(calls[2]), UNPAIRED_TAG.format(tag='</tool_call>', other='opening'))
        # A call inside the thinking is not a call.
        self.assertIsNone(parse_actions('<think>\n' + native('evaluate') + '\n</think>\n\n' + native('evaluate')))


    def test_a_call_cut_off_by_the_end_of_the_turn_is_incomplete(self):
        # The generation stopped inside the call, e.g. at the end-of-turn token: not several calls.
        cut_off = native('run_command', command='ls').removesuffix('</tool_call>')
        for text in (turn(cut_off), turn('<tool_call>\n<function=run_command>\n<parameter=command>\nls'),
                     turn(native('evaluate'), cut_off)):
            with self.subTest(text=text), self.assertRaises(ValueError) as raised:
                parse_action(text)
            self.assertEqual(str(raised.exception), INCOMPLETE_CALL)
        self.assertEqual(parse_actions(turn(native('evaluate'), cut_off))[1].args[0], INCOMPLETE_CALL)
        # A tag without its other half is named, also when a turn may make several calls (parse_actions leaves a turn of
        # one block to parse_action).
        for text, tag, other in ((turn(native('evaluate'), '</tool_call>'), '</tool_call>', 'opening'),
                                 (turn('</tool_call>'), '</tool_call>', 'opening'),
                                 (turn('<tool_call>\n' + native('evaluate')), '<tool_call>', 'closing')):
            with self.subTest(text=text), self.assertRaises(ValueError) as raised:
                parse_action(text)
            self.assertEqual(str(raised.exception), UNPAIRED_TAG.format(tag=tag, other=other))
        self.assertIsNone(parse_actions(turn('<tool_call>\n' + native('evaluate'))))
        # Two complete calls stay a several-call reject.
        with self.assertRaisesRegex(ValueError, 'exactly one tool call'):
            parse_action(turn(native('evaluate'), native('submit')))


class ParallelEpisodeTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def frame(observation):
        return '<user>' + json.dumps(observation) + '</user>'

    @staticmethod
    def frames(observations):
        return '<user>' + '|'.join(json.dumps(item) for item in observations) + '</user>'

    async def episode(self, turns, parallel=4, **kwargs):
        sample, env, tokenizer = Sample(), Environment(), Tokenizer()
        requests, generated = [], []

        async def infer(ids, remaining):
            requests.append(list(ids))
            tokens = tokenizer.encode(turns.pop(0))
            generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.25, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        evaluations = []

        async def evaluate(source, metadata):
            evaluations.append(source)
            return {'correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        options = dict(parallel_tool_calls=parallel, format_observations=self.frames) if parallel else {}
        result = await run_episode(None, sample, tokenizer, infer, env, evaluate, max_context=100000, max_turns=4,
                                   tools=[{}], format_observation=self.frame, include_progress=True,
                                   **options, **kwargs)
        return result, env, requests, generated, evaluations

    def appended(self, requests, index, turns_text):
        """The observation text appended after turn `index` (its sampled text turns_text)."""
        return bytes(requests[index + 1][len(requests[index]) + len(turns_text.encode()):]).decode()

    async def test_calls_run_in_order_each_with_its_own_response(self):
        first = turn(native('run_command', command='echo a'), native('run_command', command='echo b'))
        result, env, requests, generated, _ = await self.episode([first, turn(native('submit'))])
        self.assertEqual(env.commands, ['echo a', 'echo b'])
        event = result.metadata['tirx_events'][0]
        self.assertEqual((event['action']['name'], event['tool_calls']), ('run_command', 2))
        self.assertEqual(event['parallel_calls'][0]['action'], {'name': 'run_command', 'arguments': {'command': 'echo b'}})
        self.assertEqual([call['name'] for call in result.metadata['tirx_trace']], ['run_command', 'run_command', 'submit'])
        # One user turn of two responses; the progress rides on the first, and one turn was spent.
        appended = self.appended(requests, 0, first)
        observations = [event['observation'], event['parallel_calls'][0]['observation']]
        self.assertEqual(appended, self.frames(observations))
        self.assertEqual(observations[0]['episode_progress']['turns_remaining'], 3)
        self.assertEqual(observations[1], {'tool_result': {'exit_code': 0, 'output': 'file written'}})
        # Sampled tokens stay trainable with their log-probs; observation tokens are masked.
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)
        self.assertEqual([p for p, m in zip(result.rollout_log_probs, result.loss_mask) if m], [-0.25] * len(generated))
        self.assertEqual(sum(1 for m in result.loss_mask if not m), result.response_length - len(generated))

    async def test_calls_past_the_cap_do_not_run(self):
        first = turn(*(native('run_command', command=f'echo {i}') for i in range(3)))
        result, env, requests, _, _ = await self.episode([first, turn(native('submit'))], parallel=2)
        self.assertEqual(env.commands, ['echo 0', 'echo 1'])
        observations = json.loads('[' + self.appended(requests, 0, first)[len('<user>'):-len('</user>')]
                                  .replace('}|{', '},{') + ']')
        self.assertEqual(len(observations), 3)
        self.assertEqual(observations[2], {'tool_result': {'error': NOT_RUN_LIMIT.format(limit=2)}})

    async def test_evaluate_ends_the_turns_calls(self):
        first = turn(native('run_command', command='write'), native('evaluate'), native('run_command', command='after'))
        result, env, requests, _, evaluations = await self.episode([first, turn(native('submit'))])
        self.assertEqual(env.commands, ['write'])
        self.assertEqual(len(result.metadata['tirx_candidates']), 1)
        event = result.metadata['tirx_events'][0]
        self.assertEqual(event['parallel_calls'][0]['observation']['tool_result']['status'], 'passed')
        self.assertIn(NOT_RUN_AFTER.format(name='evaluate'), self.appended(requests, 0, first))
        # A submit among the calls ends the episode once the calls before it ran.
        result, env, _, _, _ = await self.episode([turn(native('run_command', command='write'), native('submit'),
                                                        native('run_command', command='never'))])
        self.assertEqual((env.commands, result.metadata['tirx_termination']), (['write'], 'submitted'))

    async def test_a_call_that_does_not_parse_stops_the_later_ones(self):
        first = turn(native('run_command', command='first'), native('read_file', path='/x'),
                     native('run_command', command='never'))
        result, env, requests, _, _ = await self.episode([first, turn(native('submit'))])
        self.assertEqual(env.commands, ['first'])
        appended = self.appended(requests, 0, first)
        self.assertIn('read_file', appended)
        self.assertIn(NOT_RUN_INVALID, appended)
        self.assertEqual(result.metadata['tirx_events'][0]['tool_calls'], 3)

    async def capped(self, outputs, cap, max_context=100000):
        """An episode whose first turn runs one command per output, each printing it, under this cap."""
        class Printing(Environment):
            async def run(self, command):
                await super().run(command)
                return {'exit_code': 0, 'output': outputs[int(command)]}
        sample, tokenizer, requests = Sample(), Tokenizer(), []
        turns = [turn(*(native('run_command', command=str(i)) for i in range(len(outputs)))), turn(native('submit'))]

        async def infer(ids, remaining):
            requests.append(list(ids))
            tokens = tokenizer.encode(turns.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-0.25, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            return {'correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        result = await run_episode(None, sample, tokenizer, infer, Printing(), evaluate, max_context=max_context,
                                   max_turns=4, tools=[{}], format_observation=self.frame,
                                   parallel_tool_calls=8, format_observations=self.frames, max_observation_tokens=cap)
        first = requests[0]
        return result, bytes(result.tokens[len(first):]).decode()

    async def test_a_short_response_is_never_replaced_by_its_longer_warning(self):
        result, text = await self.capped(['ok', 'y' * 5000], 600)
        self.assertTrue(result.metadata['tirx_events'][0]['observation_truncated'])
        self.assertIn('{"exit_code": 0, "output": "ok"}', text)  # whole, not a warning
        self.assertEqual(text.count('Observation truncated'), 1)

    async def test_a_cap_too_small_for_any_excerpt_degrades_instead_of_raising(self):
        # Two long responses at the minimum cap: a bare notice for each.
        result, text = await self.capped(['a' * 3000, 'b' * 3000], 128)
        self.assertIn('{"warning": "Observation truncated."}|{"warning": "Observation truncated."}', text)
        # Eight do not fit even bare: the whole frame follows, and a window it overfills ends the episode
        # at the context limit (as under compaction_tail_bound) rather than raising.
        result, _ = await self.capped(['c' * 400] * 8, 128, max_context=3000)
        self.assertEqual(result.metadata['tirx_termination'], 'context_limit')

    async def test_the_deadline_is_checked_before_each_call(self):
        import asyncio
        import time

        class Slow(Environment):
            async def run(self, command):
                await asyncio.sleep(.2)
                return await super().run(command)
        first = turn(native('run_command', command='slow'), native('run_command', command='late'))
        sample, tokenizer, requests = Sample(), Tokenizer(), []
        turns = [first]

        async def infer(ids, remaining):
            requests.append(list(ids))
            tokens = tokenizer.encode(turns.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-0.25, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            return {'correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        env = Slow()
        result = await run_episode(None, sample, tokenizer, infer, env, evaluate, max_context=100000, max_turns=4,
                                   tools=[{}], format_observation=self.frame, include_progress=True,
                                   parallel_tool_calls=4, format_observations=self.frames,
                                   deadline=time.monotonic() + .1)
        self.assertEqual(env.commands, ['slow'])
        self.assertEqual(result.metadata['tirx_termination'], 'wall_clock')
        self.assertEqual(result.metadata['tirx_events'][0]['tool_calls'], 2)
        self.assertIn(NOT_RUN_TIME, tokenizer.decode(result.tokens))

    async def test_each_call_keeps_the_kernel_it_saw_and_the_kernel_probe_runs_on_the_one_that_wrote(self):
        from .core import KERNEL_PROBE_COMMAND

        async def run(env, command):
            if command == KERNEL_PROBE_COMMAND:
                return {'exit_code': 0, 'output': json.dumps({'status': 'passed'})}
            env.commands.append(command)
            if command == 'write':
                env.source = '# kernel'
            return {'exit_code': 0, 'output': 'ok'}
        first = turn(native('run_command', command='echo a'), native('run_command', command='write'))
        with mock.patch.object(Environment, 'run', run):
            result, env, _, _, _ = await self.episode([first, turn(native('submit'))], kernel_probe=True)
        event = result.metadata['tirx_events'][0]
        self.assertNotIn('artifact_sha256', event)  # no kernel after the first call
        self.assertIn('artifact_sha256', event['parallel_calls'][0])
        self.assertNotIn('kernel_probe', event['observation']['tool_result'])
        self.assertIn('kernel_probe', event['parallel_calls'][0]['observation']['tool_result'])

    async def test_off_by_default_several_calls_are_rejected(self):
        first = turn(native('run_command', command='a'), native('run_command', command='b'))
        result, env, requests, _, _ = await self.episode([first, turn(native('submit'))], parallel=None)
        self.assertEqual(env.commands, [])
        self.assertIn('Return exactly one tool call per turn.', self.appended(requests, 0, first))

    async def test_an_unclosed_call_is_reported_incomplete(self):
        first = turn(native('run_command', command='a').removesuffix('</tool_call>'))
        for parallel in (None, 4):
            with self.subTest(parallel=parallel):
                result, env, requests, _, _ = await self.episode([first, turn(native('submit'))], parallel=parallel)
                self.assertEqual(env.commands, [])
                shown = self.appended(requests, 0, first)
                self.assertIn(INCOMPLETE_CALL, shown)
                self.assertNotIn('exactly one tool call', shown)

    async def test_responses_share_the_token_cap(self):
        class Verbose(Environment):
            async def run(self, command):
                await super().run(command)
                return {'exit_code': 0, 'output': command[-1] * 3000}
        sample, tokenizer = Sample(), Tokenizer()
        turns = [turn(native('run_command', command='cat a'), native('run_command', command='cat b')), turn(native('submit'))]
        requests = []

        async def infer(ids, remaining):
            requests.append(list(ids))
            tokens = tokenizer.encode(turns.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-0.25, t, None] for t in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            return {'correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        result = await run_episode(None, sample, tokenizer, infer, Verbose(), evaluate, max_context=100000,
                                   max_turns=4, tools=[{}], format_observation=self.frame, include_progress=True,
                                   parallel_tool_calls=4, format_observations=self.frames, max_observation_tokens=1024)
        event = result.metadata['tirx_events'][0]
        self.assertTrue(event['observation_truncated'])
        shown = bytes(requests[1][len(requests[0]):]).decode()
        observation = shown[shown.index('<user>'):]
        self.assertLessEqual(len(observation.encode()), 1024)
        self.assertEqual(observation.count('Observation truncated'), 2)  # both long responses, one frame
        self.assertTrue(observation.endswith('</user>'))


class AccountingTests(unittest.TestCase):
    def test_compaction_history_counts_every_call_of_a_turn(self):
        from .compaction import _reads, tool_history
        events = [{'action': {'name': 'run_command', 'arguments': {'command': 'make'}},
                   'observation': {'episode_progress': {}, 'tool_result': {'exit_code': 0, 'output': 'built'}},
                   'parallel_calls': [{'action': {'name': 'run_command', 'arguments': {'command': 'cat /opt/tirx-docs/A.md'}},
                                       'observation': {'tool_result': {'exit_code': 0, 'output': 'doc'}}},
                                      {'action': {'name': 'evaluate', 'arguments': {}},
                                       'observation': {'tool_result': {'status': 'passed'}}}]}]
        history = tool_history(events)
        self.assertIn('make', history)
        self.assertIn('cat /opt/tirx-docs/A.md', history)
        self.assertIn('"status": "passed"', history)
        self.assertEqual(_reads(events)[0], {'/opt/tirx-docs/A.md': 1})

    def test_compaction_helpers_see_the_turns_later_calls(self):
        from .compaction import _last_check, fallback_note, touched_files
        edit = {'name': 'edit_file', 'arguments': {'path': '/workspace/kernel.py', 'old_string': 'a', 'new_string': 'b'}}
        events = [{'action': {'name': 'run_command', 'arguments': {'command': 'cat /workspace/notes.md'}},
                   'observation': {'episode_progress': {}, 'tool_result': {'exit_code': 0, 'output': 'n'}}},
                  {'action': edit, 'artifact_sha256': 'k1',
                   'observation': {'episode_progress': {}, 'tool_result': {'exit_code': 0, 'output': '3\tb'}},
                   'parallel_calls': [{'action': {'name': 'evaluate', 'arguments': {}},
                                       'observation': {'tool_result': {'candidate': 1, 'status': 'passed',
                                                                       'stage': 'numerics'}}}]}]
        metadata = {'tirx_events': events, 'tirx_candidates': [{'sha256': 'k1'}]}
        # [edit_file kernel.py, evaluate]: the last check is the evaluate, of the edited kernel.
        turn, kind, text, sha = _last_check(metadata)
        self.assertEqual((turn, kind, sha), (2, 'evaluate', 'k1'))
        self.assertIn('passed', text)
        note = fallback_note(events, 'test')
        self.assertIn('- turn 2: edit_file /workspace/kernel.py -> ', note)
        self.assertIn('; evaluate -> passed numerics', note)
        # A further call's read counts, unless its turn's observation was cut.
        events[1]['parallel_calls'].insert(0, {'action': {'name': 'run_command',
                                                          'arguments': {'command': 'cat /workspace/plan.md'}},
                                               'observation': {'tool_result': {'exit_code': 0, 'output': 'p'}}})
        self.assertIn('/workspace/plan.md', touched_files(events))
        events[1]['observation_truncated'] = True
        self.assertNotIn('/workspace/plan.md', touched_files(events))

    def test_milestones_count_every_call(self):
        from types import SimpleNamespace
        from .milestones import summarize
        report = json.dumps({'source_sha256': 'k', 'tool': 'numsim', 'report': {'ok': True}})
        events = [{'costs': {'turn': 1}, 'action': {'name': 'edit_file', 'arguments': {}},
                   'observation': {'episode_progress': {}, 'tool_result': {'exit_code': 0, 'output': 'ok'}},
                   'parallel_calls': [{'action': {'name': 'run_command', 'arguments': {
                       'command': 'python /opt/harness_check.py numsim kernel.py'}},
                       'observation': {'tool_result': {'exit_code': 0, 'output': report}}}]}]
        summary = summarize(SimpleNamespace(metadata={'tirx_events': events, 'tirx_candidates': []}, reward=None,
                                             status='completed'))
        text = json.dumps(summary)
        self.assertIn('model_numsim_pass', text)
        self.assertIn('"run_command": 1', text)

    def test_the_config_names_a_small_count_and_restates_the_tool_line(self):
        from .generate import BASE, ONE_CALL, parallel_instructions, parallel_tool_calls
        self.assertIsNone(parallel_tool_calls({}))
        self.assertEqual(parallel_tool_calls({'parallel_tool_calls': 4}), 4)
        for bad in (1, 9, True, '4'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parallel_tool_calls({'parallel_tool_calls': bad})
        profile = json.loads((BASE / 'profiles/provider-neutral-coding.json').read_text())['content']
        text = '\n'.join(item['text'] for item in profile) if not isinstance(profile, str) else profile
        stated = parallel_instructions(text, 4)
        self.assertNotIn(ONE_CALL, stated)
        self.assertIn('Tools (up to 4 calls per turn, run in order; calls after evaluate or submit do not run;', stated)
        with self.assertRaises(ValueError):
            parallel_instructions('no tool line', 4)


def qwen_observations(observations):
    """test_core.qwen_observation for several results: one user turn of tool responses."""
    return ('\n<|im_start|>user\n' + '\n'.join('<tool_response>' + json.dumps(item) + '</tool_response>'
                                              for item in observations)
            + '<|im_end|>\n<|im_start|>assistant\n')


def calls(*blocks):
    return ''.join(blocks) + '<|im_end|>'


def json_call(name, **arguments):
    return '<tool_call>' + json.dumps({'name': name, 'arguments': arguments}) + '</tool_call>'


class FirstCorrectTests(unittest.IsolatedAsyncioTestCase):
    """A first passing evaluate that is not the turn's first call (stop_on_correct): the continuation
    answers every call of the turn, and a compaction at the boundary finds the evaluate."""
    # CompactionTests' helpers (not its tests, which run in test_core).
    SUMMARY = core_tests.CompactionTests.SUMMARY
    setUp = core_tests.CompactionTests.setUp
    infer_from = core_tests.CompactionTests.infer_from
    run_phase = core_tests.CompactionTests.run_phase
    assert_exact = core_tests.CompactionTests.assert_exact
    command = core_tests.CompactionTests.command

    async def acquisition(self, checkpoint, turn=None, output=None):
        """A first-correct turn (default [run_command, evaluate, run_command]); output, if given, is
        what every command prints."""
        sample = Sample()
        turn = turn or calls(json_call('run_command', command='write'), json_call('evaluate'),
                             json_call('run_command', command='never'))

        async def printing(env, command):
            env.commands.append(command)
            env.source = '# mock kernel'
            return {'exit_code': 0, 'output': output}
        with mock.patch.object(core_tests.Environment, 'run', printing) if output else mock.patch.dict({}):
            await self.run_phase(sample, [turn], [], checkpoint, max_turns=10, stop_on_correct=True,
                                 parallel_tool_calls=4, format_observations=qwen_observations)
        return sample

    def continuation(self, sample):
        """The continuation generate builds (within run_phase's 1024-token observation cap), and its text."""
        from .generate import continuation_ids, continuation_observation
        results = sample.metadata['tirx_first_correct_results']
        ids = continuation_ids({'format_observation': qwen_observation, 'format_observations': qwen_observations,
                                'max_observation_tokens': 1024}, self.tokenizer)
        observation = continuation_observation(results, 1, 1000, lambda o: len(ids(o)))
        return observation, self.tokenizer.decode(ids(observation))

    async def test_a_long_first_output_is_excerpted_in_the_continuation_as_in_a_turn(self):
        # [run_command printing 4.5k characters, evaluate]: the continuation fits the cap as a normal
        # turn of these results would, with and without compaction, instead of raising.
        for checkpoint in (None, core_tests.Checkpoint(.5, tail_tokens=0)):
            with self.subTest(compaction=checkpoint is not None):
                self.setUp()
                sample = await self.acquisition(
                    checkpoint, calls(json_call('run_command', command='write'), json_call('evaluate')), 'z' * 4500)
                self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
                observation, text = self.continuation(sample)
                self.assertLessEqual(len(self.tokenizer.encode(text)), 1024)
                self.assertIn('Observation truncated', text)
                self.assertIn('"status": "passed"', text)  # the short evaluate response stays whole
                before = len(sample.tokens)
                actions = [calls(json_call('submit'))] if checkpoint is None else [self.command(9)]
                summaries = [] if checkpoint is None else [('Optimization checkpoint.', 'stop')]
                result = await self.run_phase(sample, actions, summaries, checkpoint, max_turns=1,
                                              continuation_observation=observation, parallel_tool_calls=4,
                                              format_observations=qwen_observations)
                if checkpoint is None:
                    self.assertEqual(self.tokenizer.decode(result.tokens[before:before + len(text)]), text)
                else:
                    self.assertEqual(checkpoint.verified['candidate'], 1)
                self.assert_exact(result)

    async def test_an_evaluate_first_turn_continues_with_the_later_calls_not_run(self):
        async def artifact(env):
            return '# kernel written before the episode'  # so the first call can evaluate it
        with mock.patch.object(core_tests.Environment, 'artifact', artifact):
            sample = await self.acquisition(None, calls(json_call('evaluate'), json_call('run_command', command='a'),
                                                        json_call('run_command', command='b')))
        results = sample.metadata['tirx_first_correct_results']
        self.assertEqual(results[0]['status'], 'passed')
        self.assertEqual([r['error'] for r in results[1:]], [NOT_RUN_AFTER.format(name='evaluate')] * 2)
        observation, text = self.continuation(sample)
        self.assertEqual(observation[0]['tool_result']['status'], 'passed')
        self.assertIn('episode_progress', observation[0])
        self.assertEqual(text.count('<tool_response>'), 3)
        before = len(sample.tokens)
        result = await self.run_phase(sample, [calls(json_call('submit'))], [], None, max_turns=1,
                                      continuation_observation=observation, parallel_tool_calls=4,
                                      format_observations=qwen_observations)
        self.assertEqual(self.tokenizer.decode(result.tokens[before:before + len(text)]), text)
        self.assert_exact(result)

    async def test_without_compaction_every_call_gets_its_response(self):
        sample = await self.acquisition(None)
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        results = sample.metadata['tirx_first_correct_results']
        self.assertEqual([r.get('status') or r.get('error') for r in results[1:]],
                         ['passed', NOT_RUN_AFTER.format(name='evaluate')])
        observation, text = self.continuation(sample)
        before = len(sample.tokens)
        result = await self.run_phase(sample, [calls(json_call('submit'))], [], None, max_turns=1,
                                      continuation_observation=observation, parallel_tool_calls=4,
                                      format_observations=qwen_observations)
        # Right after the sampled turn: one user turn of three responses, exactly the frame.
        self.assertEqual(self.tokenizer.decode(result.tokens[before:before + len(text)]), text)
        self.assertEqual(text.count('<tool_response>'), 3)
        self.assert_exact(result)

    async def test_a_cut_turn_still_hands_compaction_its_whole_evaluate(self):
        async def verbose(env, command):
            env.commands.append(command)
            env.source = '# mock kernel'
            return {'exit_code': 0, 'output': 'z' * 4000}
        checkpoint = core_tests.Checkpoint(.9, tail_tokens=0)
        turn = calls(json_call('run_command', command='write'), json_call('evaluate'))
        with mock.patch.object(core_tests.Environment, 'run', verbose):
            sample = Sample()
            await self.run_phase(sample, [turn, calls(json_call('submit'))], [], checkpoint, max_turns=3,
                                 parallel_tool_calls=4, format_observations=qwen_observations, max_context=20000)
        self.assertTrue(sample.metadata['tirx_events'][0]['observation_truncated'])
        self.assertEqual(checkpoint.verified['candidate'], 1)

    async def test_with_compaction_the_boundary_is_the_turns_evaluate(self):
        checkpoint = core_tests.Checkpoint(.5, tail_tokens=0)
        sample = await self.acquisition(checkpoint)
        self.assertEqual(checkpoint.attempts, 0)
        observation, _ = self.continuation(sample)
        result = await self.run_phase(sample, [self.command(9)], [('Optimization checkpoint.', 'stop')], checkpoint,
                                      max_turns=1, continuation_observation=observation, parallel_tool_calls=4,
                                      format_observations=qwen_observations)
        self.assertEqual(checkpoint.attempts, 1)  # it compacted at the boundary instead of raising
        self.assertEqual(checkpoint.verified['candidate'], 1)
        self.assert_exact(result)


if __name__ == '__main__':
    unittest.main()
