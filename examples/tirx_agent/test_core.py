"""CPU-only checks: python3 -m unittest examples.tirx_agent.test_core -v."""

import asyncio
import json
import sys
import time
import unittest
from types import SimpleNamespace

from .compaction import EDIT_TOOL_NOTE, PROMPT, TRUNCATED, VERSIONS, Checkpoint, prompt_version
from .core import bounded_process, compute_reward, limit_lines, model_report, parse_action, run_episode


class Tokenizer:
    """One character per token, sufficient to check bookkeeping."""
    def encode(self, text, **_):
        return list(text.encode())

    def decode(self, ids, **_):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, **_):
        return self.encode(json.dumps(messages))


class QwenTokenizer(Tokenizer):
    """One character per token with Qwen's chat headers, for compaction boundaries."""
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, **_):
        text = ''.join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        text += '<|im_start|>assistant\n' if add_generation_prompt else ''
        return self.encode(text) if tokenize else text


def qwen_observation(observation):
    return '\n<|im_start|>user\n<tool_response>' + json.dumps(observation) + '</tool_response><|im_end|>\n<|im_start|>assistant\n'


def tool_call(name, **arguments):
    return '<tool_call>' + json.dumps({'name': name, 'arguments': arguments}) + '</tool_call><|im_end|>'


class Sample:
    """Test double; not a substitute for the real Slime Sample integration test."""
    Status = SimpleNamespace(PENDING="pending", COMPLETED="completed", TRUNCATED="truncated", ABORTED="aborted")

    def __init__(self):
        self.prompt = "Write a kernel."
        self.metadata = {"task_id": "smoke"}

    def append_response_tokens(self, args, *, tokens, trainable, log_probs=None, **_):
        self.tokens += tokens
        self.response_length += len(tokens)
        self.loss_mask += [int(trainable)] * len(tokens)
        self.rollout_log_probs += log_probs if trainable else [0.0] * len(tokens)


class Environment:
    def __init__(self):
        self.commands = []
        self.source = None

    async def run(self, command):
        self.commands.append(command)
        self.source = "# mock kernel, not TIRx"
        return {"exit_code": 0, "output": "file written"}

    async def artifact(self):
        if self.source is None:
            raise FileNotFoundError()
        return self.source


class CoreTests(unittest.IsolatedAsyncioTestCase):
    async def test_continuation_preserves_prefix_and_stops_at_generated_budget(self):
        sample, env, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"evaluate","arguments":{}}',
        ], max_turns=2, stop_on_correct=True)
        original_tokens = list(sample.tokens)
        original_generated = sum(sample.loss_mask)
        original_source = env.source
        requests = []
        async def infer(ids, remaining):
            requests.append(ids)
            self.assertEqual(remaining, 17)
            return {'meta_info': {'output_token_logprobs': [[-.2, 120, None]] * remaining,
                                 'finish_reason': {'type': 'length'}}}
        async def evaluate(source, metadata):
            self.assertEqual(source, original_source)
            return {'correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        await run_episode(None, sample, Tokenizer(), infer, env, evaluate,
            max_context=16384, max_generated_tokens=17,
            continuation_observation={'instruction': 'Optimize further', 'report': {'correct': True}})
        self.assertEqual(sample.tokens[:len(original_tokens)], original_tokens)
        self.assertIn('Optimize further', bytes(requests[0]).decode())
        self.assertEqual(sum(sample.loss_mask), original_generated + 17)
        self.assertEqual(sample.metadata['tirx_termination'], 'generated_token_limit')
        self.assertEqual(sample.metadata['tirx_best']['source'], original_source)
        self.assertEqual(env.commands, ['write'])  # A partial action was never executed.
        self.assertTrue(all(x == 0 for x in sample.loss_mask[len(original_tokens) - (len(sample.tokens) - sample.response_length):-17]))

    async def test_command_with_nul_byte_is_a_tool_error_not_a_crash(self):
        sample, env, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"printf \'a\\u0000b\'"}}',
            '{"name":"run_command","arguments":{"command":"write"}}',
        ], max_turns=2)
        self.assertEqual(env.commands, ['write'])  # The NUL command never reached the sandbox.
        self.assertIn('NUL byte', bytes(requests[1]).decode())

    async def test_continuation_rejects_changed_prompt(self):
        sample, env, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"evaluate","arguments":{}}',
        ], max_turns=2, stop_on_correct=True)
        sample.prompt = 'A different task'
        with self.assertRaisesRegex(ValueError, 'original prompt'):
            await run_episode(None, sample, Tokenizer(), None, env, None,
                              continuation_observation={'instruction': 'Continue'})

    async def test_instruction_override_preserves_sampled_tokens(self):
        for text in ('Use focused executable probes.',
                     'For this prototype, preserve the entire custom instruction.'):
            with self.subTest(instruction_text=text):
                result, _, generated, requests = await self.episode([
                    '{"name":"run_command","arguments":{"command":"write"}}',
                ], max_turns=1, instruction_text=text,
                    tools=[{'type':'function','function':{'name':'run_command'}}])
                prompt = bytes(result.tokens[:-result.response_length]).decode()
                self.assertIn(text, prompt)
                response = result.tokens[-result.response_length:]
                self.assertEqual([t for t,m in zip(response,result.loss_mask) if m], generated)
                self.assertEqual(len(requests), 1)

    async def test_terminal_candidate_is_judged_and_rechecked_without_new_tokens(self):
        source = '# mock kernel, not TIRx'
        reports = [(source, {'correct':True,'baseline_ms':2,'latency_ms':1})] * 2
        result, _, generated, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
        ], max_turns=1, evaluate_final_candidate=True, report=reports)
        self.assertEqual(reports, [])
        self.assertEqual(len(requests), 1)
        self.assertEqual(result.metadata['tirx_termination'], 'turn_limit')
        self.assertEqual(result.reward, 2)
        self.assertEqual(result.metadata['tirx_terminal_evaluation']['candidate_id'], 1)
        self.assertEqual(result.metadata['tirx_token_costs']['generated_tokens'], len(generated))
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t,m in zip(response,result.loss_mask) if m], generated)

    async def test_terminal_evaluation_does_not_retry_unchanged_failure(self):
        reports = [('# mock kernel, not TIRx', {'correct':False})]
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"evaluate","arguments":{}}',
        ], max_turns=2, evaluate_final_candidate=True, report=reports)
        self.assertEqual(reports, [])
        self.assertEqual(result.reward, -1)
        self.assertNotIn('tirx_terminal_evaluation', result.metadata)

    async def test_terminal_candidate_must_pass_fresh_recheck(self):
        source = '# mock kernel, not TIRx'
        reports = [(source, {'correct':True,'baseline_ms':2,'latency_ms':1}),
                   (source, {'correct':False})]
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
        ], max_turns=1, evaluate_final_candidate=True, report=reports)
        self.assertEqual(result.reward, -1)
        self.assertEqual(reports, [])

    async def test_terminal_candidate_can_be_judged_after_explicit_finish(self):
        result, _, generated, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '<|channel|>final<|message|>Done.<|return|>',
        ], evaluate_final_candidate=True, action_parser=parse_action)
        self.assertEqual(result.metadata['tirx_termination'], 'model_finished_without_submit')
        self.assertEqual(result.reward, 2)
        self.assertEqual(len(requests), 2)
        self.assertEqual(sum(result.loss_mask), len(generated))

    async def test_terminal_candidate_still_requires_eligibility(self):
        reports = [('# mock kernel, not TIRx', {'correct':True,'eligible':False,
                                               'baseline_ms':2,'latency_ms':1})]
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
        ], max_turns=1, evaluate_final_candidate=True, report=reports)
        self.assertEqual(result.reward, -1)
        self.assertEqual(reports, [])

    async def test_terminal_option_preserves_incumbent_when_new_source_fails(self):
        class ChangingEnvironment(Environment):
            async def run(self, command):
                self.source = command
                return {'output':'written'}
        good = {'correct':True,'baseline_ms':2,'latency_ms':1}
        reports = [('good',good), ('bad',{'correct':False}), ('good',good)]
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"good"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"bad"}}',
        ], environment=ChangingEnvironment(), max_turns=3,
           evaluate_final_candidate=True, report=reports)
        self.assertEqual(reports, [])
        self.assertEqual(result.reward, 2)
        self.assertEqual(result.metadata['tirx_best']['source'], 'good')

    async def test_first_correct_stops_and_rechecks_without_another_model_turn(self):
        source = '# mock kernel, not TIRx'
        result, env, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"evaluate","arguments":{}}',
        ], stop_on_correct=True, report=[
            (source, {'correct':True, 'eligible':True, 'baseline_ms':2, 'latency_ms':1}),
            (source, {'correct':False}),
        ])
        self.assertEqual(len(requests), 2)
        self.assertEqual(result.metadata['tirx_termination'], 'first_correct')
        self.assertEqual(result.reward, -1)

    def test_harmony_action_ignores_reasoning_and_requires_one_handoff(self):
        text = ('<|channel|>analysis<|message|>Inspect docs first.<|end|>'
                '<|start|>assistant to=functions.run_command<|channel|>commentary'
                '<|message|>{"command":"cat /opt/tirx-docs/EXPLORATION.md"}<|call|>')
        self.assertEqual(parse_action(text), ('run_command', {'command': 'cat /opt/tirx-docs/EXPLORATION.md'}))
        for invalid in (text + text, text.removesuffix('<|call|>'),
                        text.replace('to=functions.run_command', 'to=browser.search'),
                        text.replace('<|channel|>commentary', '<|channel|>analysis')):
            with self.assertRaises(ValueError):
                parse_action(invalid)

    async def test_harmony_headers_remain_trainable_and_observations_masked(self):
        result, env, generated, requests = await self.episode([
            '<|channel|>analysis<|message|>Write first.<|end|><|start|>assistant '
            'to=functions.run_command<|channel|>commentary<|message|>{"command":"write"}<|call|>',
            ' to=functions.submit<|channel|>commentary<|message|>{}<|call|>',
        ], action_parser=parse_action,
           format_observation=lambda obs: '<|start|>functions.run_command to=assistant<|channel|>commentary<|message|>'
           + json.dumps(obs) + '<|end|><|start|>assistant')
        self.assertEqual(env.commands, ['write'])
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)
        self.assertIn('<|start|>functions.run_command', bytes(requests[1]).decode())
        self.assertTrue(bytes(requests[1]).decode().endswith('<|start|>assistant'))

    async def test_harmony_final_without_candidate_ends_unsuccessfully(self):
        result, env, generated, _ = await self.episode([
            '<|channel|>final<|message|>I could not finish.<|return|>',
        ], action_parser=parse_action)
        self.assertEqual(result.metadata['tirx_termination'], 'model_finished_without_submit')
        self.assertEqual(result.reward, -1.0)
        self.assertEqual(env.commands, [])
        self.assertEqual(sum(result.loss_mask), len(generated))

    async def test_native_action_with_reasoning_preserves_sampled_tokens(self):
        result, env, generated, _ = await self.episode([
            'I will write the kernel.\n<tool_call>\n{"name":"run_command","arguments":{"command":"write"}}\n</tool_call>',
            '<tool_call>{"name":"submit","arguments":{}}</tool_call>',
        ])
        self.assertEqual(env.commands, ['write'])
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)

    def test_native_multiple_actions_rejected(self):
        action = '<tool_call>{"name":"evaluate","arguments":{}}</tool_call>'
        with self.assertRaises(ValueError):
            parse_action(action + action)

    def test_glm_native_multiline_command(self):
        text = '<think>Read docs.</think><tool_call>run_command<arg_key>command</arg_key><arg_value>echo hello\ncat file</arg_value></tool_call>'
        self.assertEqual(parse_action(text), ('run_command', {'command': 'echo hello\ncat file'}))
        self.assertEqual(parse_action('<tool_call>evaluate</tool_call>'), ('evaluate', {}))
        with self.assertRaises(ValueError):
            parse_action(text + '<tool_call>submit</tool_call>')

    def test_thinking_example_is_not_executed(self):
        text = ('<think>I could call <tool_call>{"name":"submit","arguments":{}}</tool_call> '
                'but first need evaluation.</think>\n'
                '<tool_call>{"name":"evaluate","arguments":{}}</tool_call>')
        self.assertEqual(parse_action(text), ('evaluate', {}))

    async def test_fenced_action_preserves_sampled_tokens(self):
        action = '```json\n{"name":"run_command","arguments":{"command":"write"}}\n```'
        result, env, generated, _ = await self.episode([
            action, '{"name":"submit","arguments":{}}',
        ])
        self.assertEqual(env.commands, ["write"])
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)
        self.assertEqual(result.reward, 2.0)

    async def test_formatted_observation_cap_preserves_boundaries(self):
        class NoisyEnvironment(Environment):
            async def run(self, command):
                self.source = "# mock kernel"
                return {"output": "x" * 2000}
        result, _, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"submit","arguments":{}}',
        ], environment=NoisyEnvironment(), max_observation_tokens=256,
           format_observation=lambda obs: '<user>' + json.dumps(obs) + '</user><assistant>')
        continuation = bytes(requests[1][-256:]).decode()
        self.assertEqual(continuation.count('<user>'), 1)
        self.assertTrue(continuation.endswith('</user><assistant>'))
        self.assertIn('Observation truncated', continuation)

    async def test_generation_chunks_continue_without_observation_or_lost_tokens(self):
        sample, env, tokenizer = Sample(), Environment(), Tokenizer()
        chunks = [('{"name":"run_command","arguments":{"command":', 'length'),
                  ('"write"}}', 'stop'), ('{"name":"submit","arguments":{}}', 'stop')]
        requests, generated = [], []
        async def infer(ids, remaining):
            requests.append(ids)
            text, reason = chunks.pop(0)
            tokens = tokenizer.encode(text)
            generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.25, t, None] for t in tokens],
                                  'finish_reason': {'type': reason}}}
        async def evaluate(source, metadata):
            return {'correct': True, 'eligible': True, 'baseline_ms': 1, 'latency_ms': 1}
        result = await run_episode(SimpleNamespace(), sample, tokenizer, infer, env, evaluate,
                                   max_context=10000, max_turns=2)
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assertEqual(env.commands, ['write'])
        self.assertEqual(len(result.metadata['tirx_events']), 2)
        self.assertEqual(len(result.metadata['tirx_generations']), 3)
        self.assertEqual(requests[1], requests[0] + generated[:len(requests[1])-len(requests[0])])
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, mask in zip(response, result.loss_mask) if mask], generated)
        self.assertEqual(result.metadata['tirx_token_costs']['generated_tokens'], len(generated))

    async def test_turn_cap_ends_a_turn_without_running_it(self):
        sample, env, tokenizer = Sample(), Environment(), Tokenizer()
        texts = ['thinking ' * 20 + '{"name":"run_command","arguments":{"command":"never"}}',
                 '{"name":"run_command","arguments":{"command":"write"}}',
                 '{"name":"submit","arguments":{}}']
        requests, generated = [], []
        async def infer(ids, remaining):
            requests.append((ids, remaining))
            text = texts.pop(0)
            tokens = tokenizer.encode(text)[:remaining]
            generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.1, t, None] for t in tokens],
                                  'finish_reason': {'type': 'length' if len(tokens) < len(text) else 'stop'}}}
        async def evaluate(source, metadata):
            return {'correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        result = await run_episode(None, sample, tokenizer, infer, env, evaluate, max_context=10000,
                                   max_turns=3, max_turn_tokens=64, turn_closer='<END>')
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assertEqual(env.commands, ['write'])
        self.assertEqual(requests[0][1], 64)
        self.assertTrue(result.metadata['tirx_events'][0]['turn_cut'])
        observation = tokenizer.decode(requests[1][0][len(requests[0][0]) + 64:])
        self.assertTrue(observation.startswith('<END>\n[tool observation]'))
        self.assertIn('64-token generation limit', observation)
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)

    def test_model_report_keeps_results_and_failure_detail(self):
        cases = [{'case': 'random_0', 'max_abs_fp32_error': 0.1, 'max_tolerance': 0.2}] * 9
        clean = {'synccheck': {'status': 'passed', 'report': {'verdict': 'clean', 'findings': []}},
                 'racecheck': {'status': 'passed', 'report': {'verdict': 'clean', 'findings': []}}}
        report = {'task_id': 't', 'sha256': 'abc', 'correct': True, 'eligible': True,
                  'numerically_correct': True, 'failure_kind': None, 'baseline_ms': 0.04,
                  'latency_ms': 0.0075, 'correctness_cases': cases, 'cpu_checks': clean,
                  'trusted_source_hashes': {'kernel.py': 'abc'}, 'worker_marks': {'go': 1.},
                  'service_request_id': 'r', 'candidate_samples_ms': [0.0075] * 3}
        shown = model_report(report)
        self.assertEqual(shown, {'task_id': 't', 'sha256': 'abc', 'correct': True, 'eligible': True,
                                 'numerically_correct': True, 'failure_kind': None, 'baseline_ms': 0.04,
                                 'latency_ms': 0.0075, 'correctness_cases': 'all 9 passed',
                                 'cpu_checks': {'synccheck': 'clean', 'racecheck': 'clean'}})
        self.assertIn('worker_marks', report)  # The stored report is unchanged.
        racy = {**clean, 'racecheck': {'status': 'failed', 'report': {'verdict': 'race', 'findings': ['w/w']}}}
        failed = {**report, 'correct': False, 'numerically_correct': False, 'cpu_checks': racy,
                  'error': 'mismatch at (3, 4)', 'next_step': 'Inspect the epilogue.'}
        shown = model_report(failed)
        self.assertEqual(shown['correctness_cases'], cases)
        self.assertEqual(shown['cpu_checks'], racy)
        self.assertEqual((shown['error'], shown['next_step']), ('mismatch at (3, 4)', 'Inspect the epilogue.'))
        for original in (report, failed):
            self.assertEqual(compute_reward(model_report(original)), compute_reward(original))

    def test_limit_lines_keeps_head_and_tail(self):
        output = ''.join(f'line {n}\n' for n in range(1, 301))
        shown = limit_lines(output, 120)
        lines = shown.splitlines()
        self.assertEqual(len(lines), 121)
        self.assertEqual(lines[:100], [f'line {n}' for n in range(1, 101)])
        self.assertEqual(lines[-20:], [f'line {n}' for n in range(281, 301)])
        self.assertIn('output lines 101-280 of 300 not shown', lines[100])
        self.assertIn("sed -n '101,220p'", lines[100])
        self.assertEqual(limit_lines(output, 300), output)
        self.assertEqual(limit_lines('a\nb\nc', 1).splitlines()[0], 'a')
        self.assertEqual(len(limit_lines('a\nb\nc', 1).splitlines()), 2)

    async def test_concise_observations_keep_full_records(self):
        class LongEnvironment(Environment):
            async def run(self, command):
                await super().run(command)
                return {'exit_code': 0, 'output': ''.join(f'{n}\n' for n in range(500))}
        full = {'correct': True, 'eligible': True, 'numerically_correct': True, 'baseline_ms': 2.,
                'latency_ms': 1., 'worker_marks': {'go': 1.}, 'correctness_cases': [{}, {}]}
        result, env, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"cat big"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"cat big"}}',
        ], environment=LongEnvironment(), report=full, max_turns=3, concise_reports=True,
           max_output_lines=120)
        seen = bytes(requests[2]).decode()
        self.assertNotIn('worker_marks', seen)
        self.assertIn('all 2 passed', seen)
        self.assertIn('not shown', bytes(requests[1]).decode())
        self.assertEqual(result.metadata['tirx_candidates'][0]['report'], full)
        self.assertEqual(result.reward, 2)

    async def episode(self, actions, *, report=None, environment=None, **kwargs):
        sample, env, tokenizer = Sample(), environment or Environment(), Tokenizer()
        generated = []
        requests = []
        async def infer(ids, remaining):
            requests.append(ids)
            text = actions.pop(0)
            tokens = tokenizer.encode(text)
            generated.extend(tokens)
            return {"text": "deliberately not used", "meta_info": {
                "output_token_logprobs": [[-0.3, t, None] for t in tokens],
                "finish_reason": {"type": "stop"},
            }}
        async def evaluate(source, metadata):
            self.assertIsInstance(source, str)
            self.assertEqual(metadata["task_id"], "smoke")
            if isinstance(report, list):
                expected_source, result = report.pop(0)
                self.assertEqual(source, expected_source)
                return result
            return report or {"correct": True, "baseline_ms": 2.0, "latency_ms": 1.0}
        result = await run_episode(None, sample, tokenizer, infer, env, evaluate, **kwargs)
        return result, env, generated, requests

    async def test_command_submit_and_masking(self):
        result, env, generated, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write kernel"}}',
            '{"name":"submit","arguments":{}}',
        ])
        self.assertEqual(env.commands, ["write kernel"])
        self.assertEqual(result.reward, 2.0)
        self.assertEqual(result.status, "completed")
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)
        self.assertIn(0, result.loss_mask)
        self.assertEqual(len(result.rollout_log_probs), len(response))
        self.assertEqual(requests[1][:len(requests[0])], requests[0])

    async def test_budget_feedback_is_observation_context_only(self):
        result, _, generated, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write kernel"}}',
            '{"name":"submit","arguments":{}}',
        ], include_progress=True, max_turns=5)
        progress = result.metadata['tirx_events'][0]['observation']['episode_progress']
        self.assertEqual(progress['model_turn'], 1)
        self.assertEqual(progress['turns_remaining'], 4)
        self.assertFalse(progress['has_verified_candidate'])
        self.assertIn('episode_progress', bytes(requests[1]).decode())
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)

    async def test_progress_reports_context_left_after_the_observation(self):
        result, _, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write kernel"}}',
            '{"name":"run_command","arguments":{"command":"write again"}}',
            '{"name":"submit","arguments":{}}',
        ], include_progress=True, max_turns=5, max_context=3000, max_generated_tokens=100000)
        for event, request in zip(result.metadata['tirx_events'], requests[1:]):
            progress = event['observation']['episode_progress']
            self.assertEqual(progress['context_tokens_remaining'], 3000 - len(request))
            self.assertNotIn('generated_tokens_remaining', progress)  # Not the binding budget.
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write kernel"}}',
        ], include_progress=True, max_turns=1, max_context=3000, max_generated_tokens=100)
        progress = result.metadata['tirx_events'][0]['observation']['episode_progress']
        self.assertEqual(progress['generated_tokens_remaining'], 100 - len(
            '{"name":"run_command","arguments":{"command":"write kernel"}}'))

    async def test_low_context_nudge_until_a_candidate_is_evaluated(self):
        actions = ['{"name":"run_command","arguments":{"command":"%s"}}' % ('x' * 400)] * 3 + [
            '{"name":"evaluate","arguments":{}}', '{"name":"run_command","arguments":{"command":"y"}}']
        result, _, _, requests = await self.episode(actions, include_progress=True, max_turns=5,
            max_context=8000, low_context_tokens=4500, report={"correct": False})
        progress = [e['observation']['episode_progress'] for e in result.metadata['tirx_events']]
        warned = ['context_warning' in p for p in progress]
        self.assertEqual(warned, [False, False, True, False, False])
        self.assertLess(progress[2]["context_tokens_remaining"], 4500)
        self.assertEqual(progress[2]["context_tokens_remaining"], 8000 - len(requests[3]))
        self.assertIn('write /workspace/kernel.py now and call evaluate', bytes(requests[3]).decode())

    def test_optimization_notice_reports_context_left_after_itself(self):
        from .generate import optimization_notice
        length = lambda notice: len(json.dumps(notice))
        notice = optimization_notice({'correct': True}, 20000, length)
        self.assertEqual(notice['budget']['context_tokens_remaining'], 20000 - length(notice))
        self.assertNotIn('additional_generated_tokens', json.dumps(notice))

    async def test_invalid_action_recovers(self):
        result, _, _, _ = await self.episode([
            "bad JSON",
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"submit","arguments":{}}',
        ])
        self.assertEqual(result.metadata["tirx_termination"], "submitted")

    async def test_turn_limit(self):
        result, _, _, _ = await self.episode(["bad JSON"], max_turns=1)
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.reward, -1)

    async def test_wall_clock_deadline_ends_the_episode_like_the_turn_limit(self):
        class SlowEnvironment(Environment):
            async def run(self, command):
                await asyncio.sleep(.2)
                return await super().run(command)
        actions = ['{"name":"run_command","arguments":{"command":"write"}}',
                   '{"name":"submit","arguments":{}}']
        for evaluated in (True, False):
            with self.subTest(evaluate_final_candidate=evaluated):
                result, env, _, requests = await self.episode(list(actions), environment=SlowEnvironment(),
                    deadline=time.monotonic() + .1, evaluate_final_candidate=evaluated)
                # The command in flight completes; no turn starts after the deadline.
                self.assertEqual((env.commands, len(requests)), (['write'], 1))
                self.assertEqual((result.metadata['tirx_termination'], result.status), ('wall_clock', 'truncated'))
                # The final evaluation grades the saved kernel; without a candidate, the usual -1.
                self.assertEqual(result.reward, 2. if evaluated else -1)

    async def test_wall_clock_deadline_keeps_the_first_correct_kernel_in_optimization(self):
        sample, env, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"evaluate","arguments":{}}',
        ], max_turns=2, stop_on_correct=True)
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        best = sample.metadata['tirx_best']
        async def infer(ids, remaining):
            raise AssertionError('No turn starts after the deadline')
        evaluations = []
        async def evaluate(source, metadata):
            evaluations.append(source)
            return {'correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        await run_episode(None, sample, Tokenizer(), infer, env, evaluate, max_context=16384,
            evaluate_final_candidate=True, deadline=time.monotonic() - 1,
            continuation_observation={'instruction': 'Optimize further', 'report': {'correct': True}})
        self.assertEqual((sample.metadata['tirx_termination'], sample.status), ('wall_clock', 'truncated'))
        self.assertEqual(sample.metadata['tirx_best']['sha256'], best['sha256'])
        self.assertEqual(sample.reward, 2.)
        # The unchanged workspace kernel is not judged again; only the winner's final recheck runs.
        self.assertTrue(all(source == best['source'] for source in evaluations))

    async def test_context_limit(self):
        with self.assertRaises(ValueError):
            await self.episode([], max_context=1)

    async def test_missing_submission_can_retry(self):
        result, _, _, _ = await self.episode([
            '{"name":"submit","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"submit","arguments":{}}',
        ])
        self.assertEqual(result.status, "completed")

    async def test_incorrect_reward(self):
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"submit","arguments":{}}',
        ], report={"correct": False}, max_turns=2)
        self.assertEqual(result.reward, -1)
        self.assertEqual(result.metadata['tirx_termination'], 'turn_limit')

    async def test_failed_submit_returns_feedback_then_repaired_source_is_rechecked(self):
        class ChangingEnvironment(Environment):
            async def run(self, command):
                self.commands.append(command)
                self.source = command
                return {"output": "written"}
        passed = {"correct": True, "eligible": True, "baseline_ms": 2, "latency_ms": 1}
        result, env, generated, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"broken"}}',
            '{"name":"submit","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"repaired"}}',
            '{"name":"submit","arguments":{}}',
        ], environment=ChangingEnvironment(), max_turns=4, include_progress=True,
           stop_on_correct=True, report=[
               ('broken', {"correct": False, "error": "grid dimension must be positive"}),
               ('repaired', passed), ('repaired', passed),
           ])
        feedback = result.metadata['tirx_events'][1]['observation']
        self.assertFalse(feedback['tool_result']['submission_accepted'])
        self.assertEqual(feedback['episode_progress']['turns_remaining'], 2)
        self.assertIn('grid dimension must be positive', bytes(requests[2]).decode())
        self.assertIn('Submission not accepted', bytes(requests[2]).decode())
        self.assertEqual(env.commands, ['broken', 'repaired'])
        self.assertEqual(result.metadata['tirx_best']['source'], 'repaired')
        self.assertEqual(result.metadata['tirx_termination'], 'first_correct')
        self.assertEqual(result.reward, 2)
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, mask in zip(response, result.loss_mask) if mask], generated)

    async def test_repeated_failed_submissions_still_exhaust_turn_budget(self):
        for report in ({'correct': False}, {'correct': True, 'eligible': False,
                                           'baseline_ms': 1, 'latency_ms': 1}):
            with self.subTest(report=report):
                result, _, _, requests = await self.episode([
                    '{"name":"run_command","arguments":{"command":"write"}}',
                    '{"name":"submit","arguments":{}}',
                    '{"name":"submit","arguments":{}}',
                ], max_turns=3, report=report)
                self.assertEqual(len(requests), 3)
                self.assertEqual(len(result.metadata['tirx_candidates']), 2)
                self.assertEqual(result.metadata['tirx_termination'], 'turn_limit')
                self.assertEqual(result.reward, -1)
                self.assertNotIn('tirx_best', result.metadata)

    async def test_bounded_output(self):
        result = await bounded_process([sys.executable, "-c", "print('x'*100000)"], timeout=5, limit=100)
        self.assertEqual(len(result["output"]), 100)
        self.assertTrue(result["truncated"])
        self.assertEqual(result["exit_code"], 0)

    async def test_best_snapshot_keeps_later_tokens(self):
        class ChangingEnvironment(Environment):
            async def run(self, command):
                self.source = command
                return {"output": "written"}
        fast = {"correct": True, "baseline_ms": 4, "latency_ms": 1}
        slow = {"correct": True, "baseline_ms": 4, "latency_ms": 2}
        # Both scores saturate at 2: selection must use latency, not reward.
        result, _, generated, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"fast source"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"slow source"}}',
            '{"name":"submit","arguments":{}}',
        ], environment=ChangingEnvironment(), report=[
            ("fast source", fast), ("slow source", slow), ("fast source", fast),
        ])
        self.assertEqual(result.metadata["tirx_best"]["id"], 1)
        self.assertEqual(result.metadata["tirx_best"]["source"], "fast source")
        response = result.tokens[-result.response_length:]
        self.assertEqual([t for t, m in zip(response, result.loss_mask) if m], generated)
        self.assertLess(result.metadata["tirx_best"]["response_end"], result.response_length)

    async def test_budget_returns_incumbent(self):
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"evaluate","arguments":{}}',
        ], max_turns=2)
        self.assertEqual(result.status, "truncated")
        self.assertEqual(result.reward, 2)
        self.assertEqual(result.metadata["tirx_best"]["id"], 1)

    async def test_correct_but_ineligible_candidate_does_not_win(self):
        class ChangingEnvironment(Environment):
            async def run(self, command):
                self.source = command
                return {"output": "written"}
        copy = {"correct": True, "eligible": False, "baseline_ms": 1, "latency_ms": .1}
        changed = {"correct": True, "eligible": True, "baseline_ms": 1, "latency_ms": 1}
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"changed"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"copy"}}',
            '{"name":"submit","arguments":{}}',
        ], environment=ChangingEnvironment(), max_turns=4, report=[
            ("changed", changed), ("copy", copy), ("changed", changed),
        ])
        self.assertEqual(result.metadata['tirx_termination'], 'turn_limit')
        self.assertEqual(result.metadata['tirx_best']['source'], 'changed')
        self.assertEqual(result.reward, 1)

    async def test_correct_copy_alone_returns_failure(self):
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"copy"}}',
            '{"name":"submit","arguments":{}}',
        ], report={"correct": True, "eligible": False, "baseline_ms": 1, "latency_ms": 1}, max_turns=2)
        self.assertEqual(result.reward, -1)
        self.assertNotIn('tirx_best', result.metadata)

    async def test_recheck_losing_eligibility_fails(self):
        source = "# mock kernel, not TIRx"
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"submit","arguments":{}}',
        ], report=[(source, {"correct": True, "eligible": True, "baseline_ms": 1, "latency_ms": 1}),
                   (source, {"correct": True, "eligible": False, "baseline_ms": 1, "latency_ms": 1})])
        self.assertEqual(result.reward, -1)

    async def test_recheck_failure_is_not_rewarded(self):
        source = "# mock kernel, not TIRx"
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"submit","arguments":{}}',
        ], report=[(source, {"correct": True, "baseline_ms": 2, "latency_ms": 1}),
                   (source, {"correct": False})])
        self.assertEqual(result.reward, -1)

    async def test_large_observation_is_capped(self):
        class VerboseEnvironment(Environment):
            async def run(self, command):
                await super().run(command)
                return {"output": "x" * 100000}
        result, _, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"cat manual"}}',
            '{"name":"submit","arguments":{}}',
        ], environment=VerboseEnvironment(), max_observation_tokens=256)
        self.assertEqual(result.loss_mask.count(0), 256)
        self.assertIn("Observation truncated", Tokenizer().decode(requests[1]))

    async def test_timeout(self):
        result = await bounded_process([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.05)
        self.assertTrue(result["timed_out"])

    async def test_a_timed_out_command_is_reported_in_words(self):
        class TimedOutEnvironment(Environment):
            async def run(self, command):
                await super().run(command)
                return {"exit_code": -9, "timed_out": True, "truncated": False, "output": ""}
        _, _, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"racecheck kernel.py"}}',
            '{"name":"submit","arguments":{}}',
        ], environment=TimedOutEnvironment())
        self.assertIn("per-command time limit", Tokenizer().decode(requests[1]))

    def test_schema_and_reward_validation(self):
        for text in ('[]', '{"name":"delete","arguments":{}}', '{"name":"run_command","arguments":{}}'):
            with self.assertRaises(ValueError):
                parse_action(text)
        with self.assertRaises(ValueError):
            compute_reward({"correct": True, "baseline_ms": 1, "latency_ms": 0})


class CompactionTests(unittest.IsolatedAsyncioTestCase):
    """Compaction on a Qwen-shaped template: segments keep every sampled token exactly."""
    SUMMARY = 'Write a factual continuation checkpoint'

    def setUp(self):
        self.tokenizer = QwenTokenizer()
        self.generated = []      # every sampled token, in sampling order
        self.summaries = []      # (prefix, cap) of each summary request

    def infer_from(self, actions, summaries):
        async def infer(ids, remaining):
            text = self.tokenizer.decode(ids)
            if text.startswith('<|im_start|>system\n' + self.SUMMARY):
                self.summaries.append((text, remaining))
                body, reason = summaries.pop(0)
                body = body[:remaining]
            else:
                body, reason = actions.pop(0), 'stop'
            tokens = self.tokenizer.encode(body)[:remaining]
            self.generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.5, t, None] for t in tokens],
                                  'finish_reason': {'type': reason}, 'weight_version': '1'}}
        return infer

    async def run_phase(self, sample, actions, summaries, checkpoint, **kwargs):
        async def evaluate(source, metadata):
            return {'correct': True, 'eligible': True, 'baseline_ms': 2., 'latency_ms': 1.,
                    'task_id': 'smoke', 'sha256': 'abc'}
        options = dict(max_context=5000, max_observation_tokens=1024, format_observation=qwen_observation,
                       tools=[{'type': 'function', 'function': {'name': 'run_command'}}],
                       instruction_text='Use tools.', compaction=checkpoint, max_generated_tokens=100000)
        return await run_episode(SimpleNamespace(), sample, self.tokenizer, self.infer_from(actions, summaries),
                                 Environment(), evaluate, **{**options, **kwargs})

    def assert_exact(self, sample):
        contexts = sample.metadata.get('tirx_closed_segments', []) + [
            {'tokens': sample.tokens, 'response_length': sample.response_length,
             'loss_mask': sample.loss_mask, 'rollout_log_probs': sample.rollout_log_probs}]
        trained = []
        for context in contexts:
            response = context['tokens'][len(context['tokens']) - context['response_length']:]
            self.assertEqual(len(context['loss_mask']), context['response_length'])
            trained += [t for t, m in zip(response, context['loss_mask']) if m]
        self.assertEqual(trained, self.generated)
        self.assertEqual(sample.metadata['tirx_token_costs']['generated_tokens'], len(self.generated))

    def command(self, n):
        return tool_call('run_command', command='step %d ' % n + 'x' * 300)

    async def test_cut_summary_is_kept_and_compaction_runs_twice(self):
        sample = Sample()
        first = '1. Objective\n- write the kernel\n2. Next action\n- evaluate it and then some'
        result = await self.run_phase(sample, [self.command(n) for n in range(12)],
            [(first, 'length'), ('Second checkpoint.\n- carries the first note', 'stop')],
            Checkpoint(.5, summary_tokens=60, tail_tokens=0), max_turns=12)
        summaries = [s for s in result.metadata['tirx_closed_segments'] if s['kind'] == 'summary']
        self.assertEqual(len(summaries), 2)
        self.assertTrue(all(s['landed'] for s in summaries))
        self.assertTrue(summaries[0]['truncated'])
        self.assertEqual(summaries[0]['note'], first[:60].rsplit('\n', 1)[0] + '\n' + TRUNCATED)
        self.assertEqual(self.summaries[0][1], 60)
        # The second request sees the first note: it summarizes the resumed context.
        self.assertIn(TRUNCATED, self.summaries[1][0])
        self.assertIn('step 11', self.tokenizer.decode(result.tokens))
        self.assert_exact(result)

    async def test_summary_without_a_complete_line_is_not_used(self):
        sample = Sample()
        result = await self.run_phase(sample, [self.command(n) for n in range(6)],
            [('x' * 100, 'length')], Checkpoint(.5, summary_tokens=60, max_compactions=1), max_turns=6)
        summary = result.metadata['tirx_closed_segments'][1]
        self.assertFalse(summary['landed'])
        self.assert_exact(result)

    async def test_resume_keeps_last_exchange_and_earlier_ones_within_tail_budget(self):
        for budget, kept in ((0, 1), (1100, 2)):
            with self.subTest(tail_tokens=budget):
                self.setUp()
                result = await self.run_phase(Sample(), [self.command(n) for n in range(5)],
                    [('Checkpoint.', 'stop')], Checkpoint(.5, max_compactions=1, tail_tokens=budget), max_turns=5)
                summary = result.metadata['tirx_closed_segments'][1]
                self.assertEqual(summary['tail_exchanges'], kept)
                self.assert_exact(result)

    async def optimization_after_acquisition_compaction(self, acquisition_summary, prompt='v2'):
        sample = Sample()
        checkpoint = Checkpoint(.5, tail_tokens=0, prompt=prompt)
        actions = [self.command(n) for n in range(5)] + [tool_call('evaluate')]
        await self.run_phase(sample, actions, [acquisition_summary], checkpoint,
                             max_turns=10, stop_on_correct=True)
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        self.assertEqual(checkpoint.attempts, 1)
        notice = {'phase': 'optimization', 'instruction': 'Optimize.',
                  'first_correct_report': {'task_id': 'smoke', 'sha256': 'abc', 'latency_ms': 1.}}
        window = len(sample.tokens) + len(qwen_observation(notice))
        result = await self.run_phase(sample, [self.command(9)], [('Optimization checkpoint.', 'stop')],
                                      checkpoint, max_turns=1, continuation_observation=notice)
        self.assert_exact(result)
        return result, checkpoint, window, notice

    async def test_optimization_keeps_last_compaction_while_window_is_below_trigger(self):
        result, checkpoint, window, _ = await self.optimization_after_acquisition_compaction(
            ('Acquisition checkpoint.', 'stop'))
        self.assertLess(window, .5 * 5000)
        self.assertEqual(checkpoint.attempts, 1)
        self.assertEqual([s['kind'] for s in result.metadata['tirx_closed_segments']], ['execution', 'summary'])

    async def test_optimization_compacts_again_when_window_is_past_trigger(self):
        # The acquisition summary has no complete line, so the window stays full.
        result, checkpoint, window, notice = await self.optimization_after_acquisition_compaction(
            ('x' * 100, 'length'))
        self.assertGreaterEqual(window, .5 * 5000)
        self.assertEqual(checkpoint.attempts, 2)
        segments = result.metadata['tirx_closed_segments']
        self.assertEqual([(s['kind'], s.get('landed')) for s in segments],
                         [('execution', None), ('summary', False), ('execution', None), ('summary', True)])
        # The resumed optimization context ends with the evaluate exchange and the notice.
        prompt = self.tokenizer.decode(result.tokens[:len(result.tokens) - result.response_length])
        self.assertIn('Optimization checkpoint.', prompt)
        self.assertTrue(prompt.endswith(qwen_observation(notice)))
        self.assertIn(tool_call('evaluate'), prompt)
        self.assertNotIn('step 4', prompt)

    async def compacted_once(self, checkpoint):
        """(summary request text, resumed context text) of one acquisition compaction."""
        result = await self.run_phase(Sample(), [self.command(n) for n in range(5)],
                                      [('1. Next action\n- evaluate kernel.py', 'stop')], checkpoint, max_turns=5)
        summary = result.metadata['tirx_closed_segments'][1]
        self.assertTrue(summary['landed'])
        self.assert_exact(result)
        return self.summaries[0][0], self.tokenizer.decode(result.tokens[:len(result.tokens) - result.response_length])

    async def test_v2_request_and_resume_are_unchanged(self):
        request, resumed = await self.compacted_once(Checkpoint(.5, max_compactions=1, edit_tool=True))
        self.assertTrue(request.endswith('<|im_start|>user\n' + PROMPT.read_text() + '<|im_end|>\n<|im_start|>assistant\n'))
        # v2 repeats the task prompt as the objective of the resume message.
        self.assertIn('\nVerified incumbent from tool feedback: null\nCurrent objective: Write a kernel.<|im_end|>', resumed)
        self.assertEqual(resumed.count('Write a kernel.'), 2)

    async def test_v3_request_and_resume_keep_the_task_prompt_once(self):
        request, resumed = await self.compacted_once(Checkpoint(.5, max_compactions=1, prompt='v3'))
        v3 = VERSIONS['v3'].read_text()
        self.assertTrue(request.endswith('<|im_start|>user\n' + v3 + '<|im_end|>\n<|im_start|>assistant\n'))
        self.assertNotIn(PROMPT.read_text(), request)
        self.assertNotIn(EDIT_TOOL_NOTE, request)
        self.assertIn('Continuation note from this episode:\n1. Next action\n- evaluate kernel.py\n'
                      'Verified incumbent from tool feedback: null<|im_end|>', resumed)
        self.assertNotIn('Current objective', resumed)
        self.assertEqual(resumed.count('Write a kernel.'), 1)
        self.assertTrue(resumed.startswith('<|im_start|>system\nUse tools.'))

    async def test_v3_with_edit_tool_offers_edit_file_for_the_next_action(self):
        request, _ = await self.compacted_once(Checkpoint(.5, max_compactions=1, prompt='v3', edit_tool=True))
        self.assertIn(VERSIONS['v3'].read_text().rstrip('\n') + '\n\n' + EDIT_TOOL_NOTE + '\n<|im_end|>', request)

    async def test_v3_optimization_resume_keeps_the_phase_objective(self):
        result, checkpoint, _, notice = await self.optimization_after_acquisition_compaction(('x' * 100, 'length'), 'v3')
        self.assertEqual(checkpoint.attempts, 2)
        prompt = self.tokenizer.decode(result.tokens[:len(result.tokens) - result.response_length])
        self.assertIn('Optimization checkpoint.\nVerified incumbent from tool feedback: '
                      + json.dumps({'task_id': 'smoke', 'sha256': 'abc', 'latency_ms': 1.})
                      + '\nCurrent objective: Optimize.<|im_end|>', prompt)
        self.assertEqual(prompt.count('Write a kernel.'), 1)
        self.assertTrue(prompt.endswith(qwen_observation(notice)))


class CompactionPromptTests(unittest.TestCase):
    def test_config_selects_the_prompt(self):
        self.assertEqual(prompt_version({}), 'v2')
        self.assertEqual(prompt_version({'compaction_prompt': 'v2'}), 'v2')
        self.assertEqual(prompt_version({'compaction_prompt': 'v3'}), 'v3')
        for value in ('v4', 'V3', '', None, 3, ['v3']):
            with self.subTest(value=value), self.assertRaises(ValueError):
                prompt_version({'compaction_prompt': value})
        with self.assertRaises(ValueError):
            Checkpoint(prompt='v4')

    def test_v2_request_is_the_v2_file(self):
        self.assertEqual(Checkpoint().request(), PROMPT.read_text())
        self.assertEqual(Checkpoint(edit_tool=True).request(), PROMPT.read_text())
        self.assertTrue(PROMPT.name.endswith('compaction-v2.txt'))

    def test_v3_orders_the_note_and_bans_restatement_and_budgets(self):
        text = Checkpoint(prompt='v3').request()
        sections = ['1. Next action', '2. Workspace', '3. Best verified result', '4. Attempts',
                    '5. Verified API facts', '6. Constraints', '7. References']
        positions = [text.index(section) for section in sections]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('do not restate\nit', text)
        self.assertIn('Do not record remaining context, tokens, turns or time', text)
        self.assertIn('Copy error messages verbatim', text)
        self.assertIn('at most about 800 tokens', text)
        self.assertNotIn('Objective', text)

    async def no_action_turn_phase(self, turn, **kwargs):
        """Three tool exchanges, then `turn` (a ('cut', text) turn that samples until the per-turn cap,
        or a complete reply without a tool call) that takes the window past the trigger, then submit."""
        # The next command does not fit in what the long turn leaves of the window.
        actions = [self.command(n) for n in range(3)] + [turn, tool_call('run_command', command='after ' + 'y' * 1200),
                                                         tool_call('submit')]
        summaries = [('Checkpoint after the long turn.', 'stop')]

        async def infer(ids, remaining):
            text = self.tokenizer.decode(ids)
            if text.startswith('<|im_start|>system\n' + self.SUMMARY):
                self.summaries.append((text, remaining))
                body, reason = summaries.pop(0)
            elif isinstance(actions[0], tuple):
                body, reason = actions.pop(0)[1][:remaining], 'length'
            else:
                body, reason = actions.pop(0), 'stop'
            tokens = self.tokenizer.encode(body)[:remaining]
            self.generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.5, t, None] for t in tokens],
                                  'finish_reason': {'type': reason}, 'weight_version': '1'}}

        async def evaluate(source, metadata):
            return {'correct': True, 'eligible': True, 'baseline_ms': 2., 'latency_ms': 1.,
                    'task_id': 'smoke', 'sha256': 'abc'}
        options = dict(max_context=8000, max_observation_tokens=1024, format_observation=qwen_observation,
                       tools=[{'type': 'function', 'function': {'name': 'run_command'}}],
                       instruction_text='Use tools.', compaction=Checkpoint(.5, tail_tokens=0),
                       max_generated_tokens=100000, max_turns=8, turn_closer='<|im_end|>')
        return await run_episode(SimpleNamespace(), Sample(), self.tokenizer, infer, Environment(), evaluate,
                                 **{**options, **kwargs})

    async def test_turn_cut_at_the_cap_past_the_trigger_compacts(self):
        result = await self.no_action_turn_phase(('cut', 'thinking ' * 600), max_turn_tokens=4800)
        events = result.metadata['tirx_events']
        self.assertTrue(events[3].get('turn_cut'))
        self.assertNotIn('action', events[3])
        segments = result.metadata['tirx_closed_segments']
        self.assertEqual([s['kind'] for s in segments], ['execution', 'summary'])
        self.assertTrue(segments[1]['landed'])
        # The summary runs right after the cut turn: the closed context ends with its observation,
        # and the summary request saw the cut turn's tokens.
        closed = self.tokenizer.decode(segments[0]['tokens'])
        self.assertIn('thinking ' * 50, closed)
        self.assertTrue(closed.endswith('<|im_start|>assistant\n'))
        self.assertIn('4800-token generation limit', closed[closed.rindex('thinking'):])
        self.assertNotIn('after yyy', closed)
        self.assertIn('thinking ' * 50, self.summaries[0][0])
        # The resumed context carries the note, not the cut turn, and the episode goes on.
        resumed = self.tokenizer.decode(result.tokens)
        self.assertIn('Checkpoint after the long turn.', resumed)
        self.assertNotIn('thinking', resumed)
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assert_exact(result)

    async def test_reply_without_a_tool_call_past_the_trigger_compacts(self):
        reply = 'Plan: ' + 'derive the rounding ' * 240 + '<|im_end|>'
        result = await self.no_action_turn_phase(reply)
        events = result.metadata['tirx_events']
        self.assertNotIn('action', events[3])
        self.assertFalse(events[3].get('turn_cut', False))
        segments = result.metadata['tirx_closed_segments']
        self.assertEqual([(s['kind'], s.get('landed')) for s in segments], [('execution', None), ('summary', True)])
        self.assertIn('derive the rounding', self.tokenizer.decode(segments[0]['tokens']))
        self.assertNotIn('after yyy', self.tokenizer.decode(segments[0]['tokens']))
        self.assertNotIn('derive the rounding', self.tokenizer.decode(result.tokens))
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assert_exact(result)

    async def test_turn_without_action_below_the_trigger_does_not_compact(self):
        result = await self.no_action_turn_phase(('cut', 'thinking ' * 600), max_turn_tokens=1400)
        self.assertTrue(result.metadata['tirx_events'][3].get('turn_cut'))
        # The window passes the trigger only with the next tool exchange, which compacts as before.
        segments = result.metadata['tirx_closed_segments']
        self.assertEqual([s['kind'] for s in segments], ['execution', 'summary'])
        self.assertIn('after yyy', self.tokenizer.decode(segments[0]['tokens']))
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assert_exact(result)

if __name__ == "__main__":
    unittest.main()
