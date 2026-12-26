"""CPU-only checks: python3 -m unittest examples.tirx_agent.test_core -v."""

import asyncio
import json
import os
import re
import shlex
import sys
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from .compaction import (FACTS, prompt_text, LEDGER_HEADER, REWRITE, THINK_CLOSE, ledger_entries, tool_history, verify_tags, NOTE_TRUNCATED, NOTICE, PROMPT, STATE_FIRST, REASONING_DROPPED, RETRY_SYSTEM, STATE_NOTICE,
                         STATE_RESUME, STATE_TRUNCATED, TRUNCATED, VERSIONS, Checkpoint, bound_exchange,
                         fallback_note, prompt_version, state_block, unusable)
from .core import (CUT_TURN_ELIDED, CUT_TURN_NOTE, FORECAST_CONTEXT, FORECAST_GENERATED, FORECAST_WRITE, LOW_CONTEXT,
                   bounded_process, check_report, compute_reward, evaluate_messages, limit_lines, parse_action, run_episode,
                   tool_result, unfinished_reason)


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
            continuation_observation={'tool_result': {'status': 'passed'}})
        self.assertEqual(sample.tokens[:len(original_tokens)], original_tokens)
        self.assertIn('"tool_result": {"status": "passed"}', bytes(requests[0]).decode())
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
                              continuation_observation={'tool_result': {'status': 'passed'}})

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

    async def test_terminal_candidate_is_judged_once_without_new_tokens(self):
        source = '# mock kernel, not TIRx'
        reports = [(source, {'correct':True,'baseline_ms':2,'latency_ms':1})]
        result, _, generated, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
        ], max_turns=1, evaluate_final_candidate=True, report=reports)
        self.assertEqual(reports, [])
        self.assertEqual(len(requests), 1)
        self.assertEqual(result.metadata['tirx_termination'], 'turn_limit')
        self.assertEqual(result.reward, 2)
        self.assertEqual(result.metadata['tirx_terminal_evaluation']['candidate'], 1)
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

    class UnusableKernelEnvironment(Environment):
        """A sandbox whose kernel.py artifact() refuses with `error` while `source` is 'unusable'."""
        def __init__(self, error):
            super().__init__()
            self.error = error

        async def run(self, command):
            self.commands.append(command)
            self.source = command
            return {'exit_code': 0, 'output': 'written'}

        async def artifact(self):
            if self.source == 'unusable':
                raise self.error
            return await super().artifact()

    # The pinned sandboxes' own errors (enroot_environment.py and environment.py artifact()).
    UNUSABLE = {'too_large': [RuntimeError("Artifact exceeds prototype's 1 MB limit"),
                              RuntimeError("Artifact exceeds prototype's 1 MB limit.")],
                'unreadable': [UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte')],
                'read_failed': [RuntimeError('Artifact read failed: timed out'), RuntimeError('Artifact read failed: exit 137')]}

    def test_unusable_kernel_errors_match_the_pinned_sandboxes(self):
        from pathlib import Path
        here = Path(__file__).parent
        for name in ('enroot_environment.py', 'environment.py'):
            text = here.joinpath(name).read_text()
            self.assertRegex(text, r"""raise RuntimeError\(['"]Artifact exceeds """)
            self.assertRegex(text, r"""raise RuntimeError\(f?['"]Artifact read failed""")

    async def test_unusable_kernel_is_a_tool_error_not_a_crash(self):
        from unittest.mock import patch
        from .core import KERNEL_ERRORS
        for kind, errors in self.UNUSABLE.items():
            for error in errors:
                with self.subTest(error=error), patch('examples.tirx_agent.core.READ_RETRY_SECONDS', 0):
                    result, env, _, requests = await self.episode([
                        '{"name":"run_command","arguments":{"command":"unusable"}}',
                        '{"name":"evaluate","arguments":{}}',
                        '{"name":"submit","arguments":{}}',
                    ], environment=self.UnusableKernelEnvironment(error), evaluate_final_candidate=True,
                       report=[])
                    shown = bytes(requests[2]).decode()
                    self.assertIn(json.dumps({'error': KERNEL_ERRORS[kind]}), shown)
                    self.assertNotIn('Artifact', shown)
                    self.assertEqual(result.metadata['tirx_candidates'], [])
                    self.assertEqual(result.metadata['tirx_drafts'], {})
                    self.assertEqual(result.metadata['tirx_events'][0]['artifact_error'], kind)
                    # At the end it is a missing kernel.py: nothing judged, the no-candidate reward. So
                    # is a read that failed twice.
                    self.assertEqual(result.metadata['tirx_termination'], 'submitted')
                    self.assertEqual((result.status, result.reward), ('completed', -1))
                    reason = str(error).removeprefix('Artifact read failed: ')
                    self.assertEqual(result.metadata.get('tirx_terminal_read_failures'),
                                     [reason] * 2 if kind == 'read_failed' else None)
                    self.assertEqual(result.metadata['tirx_events'][0].get('artifact_read_failures'),
                                     [reason] if kind == 'read_failed' else None)
                    self.assertNotIn('tirx_terminal_evaluation', result.metadata)
                    self.assertEqual(result.metadata['tirx_terminal_artifact_error'], kind)

    async def test_unusable_kernel_messages_are_short_and_generic(self):
        from .core import KERNEL_ERRORS
        self.assertIn('1 MB', KERNEL_ERRORS['too_large'])
        self.assertIn('at most 100,000 characters', KERNEL_ERRORS['too_large'])
        for text in KERNEL_ERRORS.values():
            self.assertLess(len(text), 120)
            self.assertNotRegex(text.lower(), r'prototype|artifact|harness|checker|timed out|truncat')

    async def test_unusable_kernel_leaves_a_later_candidate_and_the_incumbent_unchanged(self):
        good = {'correct': True, 'baseline_ms': 2, 'latency_ms': 1}
        reports = [('good', good)]
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"good"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"unusable"}}',
            '{"name":"evaluate","arguments":{}}',
        ], environment=self.UnusableKernelEnvironment(self.UNUSABLE['too_large'][0]), max_turns=4,
           evaluate_final_candidate=True, report=reports)
        self.assertEqual(reports, [])  # One evaluation; the oversize file never judged.
        self.assertEqual(result.reward, 2)
        self.assertEqual(result.metadata['tirx_best']['source'], 'good')
        self.assertEqual([c['source'] for c in result.metadata['tirx_candidates']], ['good'])
        self.assertEqual(result.metadata['tirx_terminal_artifact_error'], 'too_large')

    async def test_sandbox_failures_reading_kernel_still_raise(self):
        from .environment import SandboxInfrastructureError
        for error in (SandboxInfrastructureError('Enroot worker disconnected'),
                      SandboxInfrastructureError("Artifact exceeds prototype's 1 MB limit"),
                      RuntimeError('Some other failure'), OSError('disk')):
            with self.subTest(error=error):
                with self.assertRaises(type(error)):
                    await self.episode([
                        '{"name":"run_command","arguments":{"command":"unusable"}}',
                    ], environment=self.UnusableKernelEnvironment(error), max_turns=1)

    async def test_terminal_option_preserves_incumbent_when_new_source_fails(self):
        class ChangingEnvironment(Environment):
            async def run(self, command):
                self.source = command
                return {'output':'written'}
        good = {'correct':True,'baseline_ms':2,'latency_ms':1}
        reports = [('good',good), ('bad',{'correct':False})]
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"good"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"bad"}}',
        ], environment=ChangingEnvironment(), max_turns=3,
           evaluate_final_candidate=True, report=reports)
        self.assertEqual(reports, [])
        self.assertEqual(result.reward, 2)
        self.assertEqual(result.metadata['tirx_best']['source'], 'good')

    async def test_first_correct_stops_without_another_model_turn_or_judge_request(self):
        source = '# mock kernel, not TIRx'
        result, env, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"evaluate","arguments":{}}',
        ], stop_on_correct=True, report=[
            (source, {'correct':True, 'eligible':True, 'baseline_ms':2, 'latency_ms':1}),
        ])
        self.assertEqual(len(requests), 2)
        self.assertEqual(result.metadata['tirx_termination'], 'first_correct')
        self.assertEqual(result.reward, 2)

    # A candidate the CPU checks could not finish on that passed the GPU tests
    # (checked_evaluator._evaluate_unfinished): ungraded, never the best candidate.
    UNCHECKED_PASS = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'checker_unsupported', 'evaluated_by': 'cpu_gate',
                      'gpu_unchecked_pass': {'correct': True, 'eligible': True, 'numerically_correct': True,
                                             'baseline_ms': 2, 'latency_ms': 0.5, 'evaluated_by': 'gpu'}}

    async def test_an_unchecked_gpu_pass_is_shown_not_scored_and_never_ends_acquisition(self):
        source = '# mock kernel, not TIRx'
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"finish","arguments":{}}',
        ], stop_on_correct=True, max_turns=3, report=[(source, self.UNCHECKED_PASS)])
        self.assertNotEqual(result.metadata['tirx_termination'], 'first_correct')
        self.assertNotIn('tirx_best', result.metadata)
        self.assertEqual(result.reward, -1)  # 'smoke' is uncalibrated: no incumbent scores -1 (legacy)
        from .core import tool_result
        for steps in (False, True, 'v2'):
            shown = tool_result(self.UNCHECKED_PASS, 1, None, next_steps=steps)
            self.assertEqual(shown, {
                'candidate': 1, 'status': 'not_graded', 'latency_ms': 0.5, 'best': None,
                'message': 'The kernel passed the GPU tests, but the CPU checks reached no verdict on it, so this '
                           'candidate is not scored. The CPU safety checker cannot analyze an operation in this '
                           'kernel.'})

    async def test_an_unchecked_gpu_pass_names_why_the_cpu_checks_stopped(self):
        # Blockwise FP8 episode 4's candidate 6 and NVFP4 episode 15's candidate 3.
        from .core import tool_result
        wait = {'status': 'error', 'kind': 'mbarrier_invalid_phase', 'message':
                'mbarrier wait phase for PhysicalBarrierId { allocation_id: 5, byte_offset: 205000, '
                'target_global_cta_id: 5 } must be 0 or 1, got 3 at '
                'kernel:0/warp:59/seq:759/source:op:34829/loops:[]'}
        engine = {'status': 'failed', 'failure_kind': 'checker_execution', 'report': {'findings': [wait]}}
        graded = {'id': 1, 'report': {'correct': True, 'eligible': True, 'latency_ms': 1.}}
        for change, reason in (
                ({'failure_kind': 'checker_execution', 'cpu_checks': {'synccheck': engine}},
                 'synccheck gives no verdict because of a barrier in the simulated kernel.'),
                ({'failure_kind': 'cpu_check_budget_exceeded', 'budget_seconds': 1800,
                  'error': 'GPU numerical evaluation was not run.'},
                 'The CPU safety checks did not finish within their 1800 s limit.'),
                ({'failure_kind': 'cpu_check_memory_exceeded', 'error': 'GPU numerical evaluation was not run.'},
                 'The CPU safety checks ran out of memory')):
            for messages in ('v9', 'v11'):
                shown = tool_result({**self.UNCHECKED_PASS, **change}, 6, graded, messages=messages, next_steps='v2',
                                    cpu_time=True)
                self.assertEqual((shown['status'], shown['latency_ms'], shown['best']['candidate']),
                                 ('not_graded', 0.5, 1))
                self.assertTrue(shown['message'].startswith(
                    'The kernel passed the GPU tests, but the CPU checks reached no verdict on it, so this candidate '
                    'is not scored. ' + reason), shown['message'])
                self.assertEqual(shown['message'].count('no verdict on'), 1)
                self.assertNotIn('was not run', json.dumps(shown))
                self.assertNotIn('next_step', shown)

    async def test_a_repeat_names_the_earlier_failure_of_the_same_bytes(self):
        # NVFP4 episode 17: candidate 5 failed the GPU tests, candidate 6 (the same bytes) passed them.
        from .core import same_source, tool_result
        failed = {'correct': False, 'eligible': False, 'failure_kind': 'correctness', 'evaluated_by': 'gpu',
                  'correctness_cases': [{'case': 'random', 'ok': False}]}
        passed = {'correct': True, 'eligible': True, 'latency_ms': 1.}
        records = [{'id': n, 'sha256': digest, 'report': report} for n, digest, report in
                   ((4, 'x', failed), (5, 'a', failed), (6, 'a', self.UNCHECKED_PASS), (7, 'b', passed), (8, 'b', passed))]
        self.assertEqual(same_source(records, 'a')['id'], 5)
        self.assertEqual(same_source(records, 'b')['id'], 8)
        self.assertIsNone(same_source(records, 'c'))
        shown = tool_result(self.UNCHECKED_PASS, 9, None, same_as=same_source(records, 'a'))
        self.assertEqual(shown['unchanged'], 'kernel.py is byte-identical to candidate 5, which failed '
                                             '(numerics: case random failed).')
        self.assertEqual(tool_result(passed, 9, None, same_as=same_source(records, 'b'))['unchanged'],
                         'kernel.py is byte-identical to candidate 8.')
        # A next step about the missing verdict would hide that.
        timeout = {'correct': False, 'failure_kind': 'gpu_timeout', 'evaluated_by': 'gpu'}
        for first, step in ((records[1], False), (records[4], True), (None, True)):
            shown = tool_result(timeout, 9, None, messages='v11', next_steps='v2', same_as=first)
            self.assertEqual('next_step' in shown, step)

    async def test_a_graded_pass_is_the_incumbent_beside_a_faster_unchecked_pass(self):
        class ChangingEnvironment(Environment):
            async def run(self, command):
                self.source = command
                return {'output': 'written'}
        good = {'correct': True, 'eligible': True, 'baseline_ms': 2, 'latency_ms': 1}
        reports = [('unchecked', self.UNCHECKED_PASS), ('good', good)]
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"unchecked"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"good"}}',
            '{"name":"evaluate","arguments":{}}',
        ], environment=ChangingEnvironment(), max_turns=4, report=reports)
        self.assertEqual(reports, [])
        self.assertEqual(result.metadata['tirx_best']['source'], 'good')
        self.assertEqual(result.reward, 2)
        # Shown after the unchecked pass, the best candidate is still the graded one.
        from .core import tool_result
        shown = tool_result(good, 2, {'id': 2, 'report': good})
        self.assertEqual(shown['best'], {'candidate': 2, 'latency_ms': 1})

    def test_episode_exclusion_with_unchecked_candidates(self):
        from .performance_reward import no_incumbent_score
        gpu_failure = {'correct': False, 'eligible': False, 'failure_kind': 'correctness', 'evaluated_by': 'gpu',
                       'cpu_gate_unfinished': {'failure_kind': 'checker_unsupported'}}
        gpu_infra = {'correct': False, 'eligible': False, 'numerically_correct': None,
                     'failure_kind': 'gpu_worker_cpu_limit', 'evaluated_by': 'gpu',
                     'cpu_gate_unfinished': {'failure_kind': 'checker_execution'}}
        def score(*reports):
            return no_incumbent_score('gemm', [{'sha256': str(i), 'report': r} for i, r in enumerate(reports)],
                                      str(len(reports) - 1))
        # Only unchecked passes or our failures: no verdict, the episode is excluded.
        self.assertIsNone(score(self.UNCHECKED_PASS)['reward'])
        self.assertIsNone(score(self.UNCHECKED_PASS, gpu_infra)['reward'])
        # A GPU failure of the last kernel is a verdict on that one alone.
        self.assertIsNone(score(self.UNCHECKED_PASS, gpu_failure)['reward'])
        self.assertEqual(score(gpu_failure)['reward'], -1.)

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

    def test_other_parameters_of_a_command_are_kept_out_of_it(self):
        def call(*parameters, end='</function></tool_call>'):
            return 'Fix.\n</think>\n\n<tool_call>\n<function=run_command>\n' + '\n'.join(
                f'<parameter={name}>\n{value}\n</parameter>' for name, value in parameters) + '\n' + end
        command = "cd /workspace && sed -i 's/a/b/' k.py | tail -3"
        tags = "cat > t <<'E'\n<parameter=a>\n1\n</parameter>\n<parameter=b>\n2\n</parameter>\nE"
        for text in (command, 'echo "</parameter>"', tags, 'x\n</parameter>\ny', '\n\nls\n\n'):
            with self.subTest(command=text):
                self.assertEqual(parse_action(call(('command', text))), ('run_command', {'command': text}))
                # Run 5474515.1248, episode 15, turn 18: the closing tag and the timeout ran as shell text.
                self.assertEqual(parse_action(call(('command', text), ('timeout', '300'))),
                                 ('run_command', {'command': text, 'timeout': '300'}))
                self.assertEqual(parse_action(call(('timeout', '300'), ('command', text), ('workdir', '/w'))),
                                 ('run_command', {'command': text, 'timeout': '300', 'workdir': '/w'}))
        glm = '<tool_call>run_command<arg_key>command</arg_key><arg_value>ls</arg_value>\n{}</tool_call>'
        self.assertEqual(parse_action(glm.format('<arg_key>timeout</arg_key>\n<arg_value>9</arg_value>')),
                         ('run_command', {'command': 'ls', 'timeout': '9'}))
        with self.assertRaisesRegex(ValueError, 'one command parameter'):
            parse_action(call(('timeout', '300')))

    async def test_a_command_says_which_parameters_it_ignored(self):
        def call(arguments):
            return json.dumps({'name': 'run_command', 'arguments': arguments})
        native = ('<tool_call>\n<function=run_command>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout>\n300\n'
                  '</parameter>\n</function>\n</tool_call>')
        result, env, _, _ = await self.episode([
            native, call({'command': 'pwd', 'timeout': 5, 'workdir': '/w'}), call({'command': 'a\0', 'timeout': 5}),
            call({'command': 'ls'}), '{"name":"submit","arguments":{}}'], action_parser=parse_action)
        self.assertEqual(env.commands, ['ls', 'pwd', 'ls'])
        one = 'run_command takes only `command`; `timeout` was ignored.'
        notes = [event['observation'].get('note') for event in result.metadata['tirx_events'][:4]]
        self.assertEqual(notes, [one, 'run_command takes only `command`; `timeout` and `workdir` were ignored.', one, None])

    def test_thinking_example_is_not_executed(self):
        text = ('<think>I could call <tool_call>{"name":"submit","arguments":{}}</tool_call> '
                'but first need evaluation.</think>\n'
                '<tool_call>{"name":"evaluate","arguments":{}}</tool_call>')
        self.assertEqual(parse_action(text), ('evaluate', {}))

    async def test_fenced_action_preserves_sampled_tokens(self):
        action = '```json\n{"name":"run_command","arguments":{"command":"write"}}\n```'
        result, env, generated, _ = await self.episode([
            action, '{"name":"submit","arguments":{}}',
        ], evaluate_final_candidate=True)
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

    CLEAN = {'synccheck': {'tool': 'synccheck', 'status': 'passed', 'report': {'verdict': 'clean', 'findings': []}},
             'racecheck': {'tool': 'racecheck', 'status': 'passed', 'report': {'verdict': 'clean', 'findings': []}}}
    BEST = {'id': 2, 'report': {'latency_ms': 0.0071, 'baseline': 'Torch reference', 'baseline_ms': 0.04}}

    def failed_check(self, tool, **item):
        """A CPU-gate report that `tool` blocked, the other check clean."""
        checks = {**self.CLEAN, tool: {'tool': tool, 'report': {'verdict': 'error'}, **item}}
        return {'correct': False, 'eligible': False, 'numerically_correct': None, 'evaluated_by': 'cpu_gate',
                'failure_kind': item['failure_kind'], 'stage': item.get('stage', tool), 'cpu_checks': checks}

    def test_tool_result_of_a_pass_is_its_latency_and_the_best(self):
        report = {'task_id': 't', 'sha256': 'abc', 'correct': True, 'eligible': True, 'numerically_correct': True,
                  'failure_kind': None, 'baseline': 'Torch reference; correctness independently checked on CPU',
                  'baseline_ms': 0.04, 'latency_ms': 0.0075, 'correctness_cases': [{'ok': True}] * 9,
                  'cpu_checks': self.CLEAN, 'worker_marks': {'go': 1.}, 'next_step': 'never shown',
                  'performance_score': {'reward': 1.5, 'reference_ms': .01}, 'evaluated_by': 'gpu'}
        self.assertEqual(tool_result(report, 3, self.BEST), {'candidate': 3, 'status': 'passed', 'latency_ms': 0.0075,
                         'torch_ms': 0.04, 'speedup': 5.33, 'best': {'candidate': 2, 'latency_ms': 0.0071, 'speedup': 5.63}})
        # An evaluation times no baseline: the task's stored PyTorch time is shown.
        task = 'silu_and_mul_bf16_b200_768_8192_v4'
        with mock.patch.dict('examples.tirx_agent.performance_reward.BASELINE_TIMES', {task: {'baseline_ms': .06}}):
            untimed = {k: v for k, v in report.items() if k != 'baseline_ms'} | {'task_id': task}
            shown = tool_result(untimed, 3, {'id': 3, 'report': untimed})
            self.assertEqual((shown['torch_ms'], shown['speedup'], shown['best']['speedup']), (.06, 8., 8.))
            self.assertEqual(tool_result({**report, 'task_id': task}, 3, None)['torch_ms'], .04)  # its own, in an old report
            self.assertNotIn('speedup', tool_result({**untimed, 'task_id': 'unknown'}, 3, None))
        # A baseline that is not Torch (GEMM's TIRx reference) is not shown as torch_ms.
        self.assertNotIn('torch_ms', tool_result({**report, 'baseline': 'trusted TIRx native_reference.py'}, 3, None))

    def test_tool_result_of_a_source_rule_or_trace_error_is_shown_once(self):
        traceback = ('Traceback (most recent call last):\n  File "/opt/harness_check.py", line 120, in load\n'
                     '    spec.loader.exec_module(module)\n  File "/workspace/kernel.py", line 42, in silu_and_mul\n'
                     '    Y[i] = X[i, 2 * D]\nTypeError: index out of range')
        for kind, stage in (('source_contract', 'source_rules'), ('trace_error', 'trace'), ('compile_error', 'compile')):
            with self.subTest(kind=kind):
                item = {'failure_kind': kind, 'stage': kind, 'error': 'index out of range', 'traceback': traceback,
                        'next_step': 'never shown'}
                report = self.failed_check('synccheck', **item)
                report['cpu_checks']['racecheck'] = {**report['cpu_checks']['synccheck'], 'tool': 'racecheck'}
                shown = tool_result(report, 1, None)
                self.assertEqual(shown, {'candidate': 1, 'stage': stage, 'status': 'failed',
                                         'message': 'index out of range',
                                         'details': {'where': ['kernel.py:42: Y[i] = X[i, 2 * D]']}, 'best': None})

    def test_tool_result_of_checker_findings_is_bounded(self):
        findings = [{'id': n, 'kind': 'data_race', 'message': 'write/write ' + 'x' * 1000,
                     'details': {'sites': list(range(500))}} for n in range(30)]
        report = self.failed_check('racecheck', failure_kind='checker_findings', status='failed',
                                   report={'verdict': 'error', 'findings': findings, 'findings_total': 30,
                                           'summary': 'racecheck ERROR (30 findings, native execution)'})
        shown = tool_result(report, 4, self.BEST)
        self.assertEqual((shown['status'], shown['stage'], shown['message']),
                         ('failed', 'race_check', 'racecheck ERROR (30 findings, native execution)'))
        self.assertEqual((len(shown['details']['findings']), shown['details']['findings_total']), (10, 30))
        self.assertLess(len(json.dumps(shown)), 10000)

    def test_tool_result_of_a_numerical_failure_names_the_case(self):
        cases = [{'ok': True, 'failed_elements': 0, 'case': 'random_0.125'},
                 {'ok': True, 'failed_elements': 0, 'case': 'random_1.0'},
                 {'ok': False, 'failed_elements': 3145728, 'finite_complete': False, 'case': 'distinct_halves'}]
        report = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
                  'case': 'distinct_halves', 'error': repr(cases[-1]), 'correctness_cases': cases,
                  'input_seed': 7, 'evaluated_by': 'gpu'}
        self.assertEqual(tool_result(report, 1, None), {'candidate': 1, 'stage': 'numerics', 'status': 'failed',
                         'message': 'case distinct_halves failed',
                         'details': {'failed_case': {'name': 'distinct_halves', 'failed_elements': 3145728,
                                                     'finite_complete': False}, 'cases_passed_before': 2},
                         'best': None})

    def test_tool_result_of_a_numerical_failure_says_where_each_output_is_wrong(self):
        part = {'output': 'S (state)', 'shape': [1, 4, 128], 'failed': 96, 'checked': 512,
                'axes': [{'axis': 0, 'indices_failing': 1, 'of': 1, 'indices': '0'},
                         {'axis': 1, 'indices_failing': 3, 'of': 4, 'indices': '1-3',
                          'most_failures': [{'index': 3, 'failed': 64}]},
                         {'axis': 2, 'indices_failing': 64, 'of': 128, 'indices': '64-127'}],
                'positions': [[0, 1, 64], [0, 3, 127]]}
        case = {'ok': False, 'failed_elements': 96, 'case': 'random', 'where': [part]}
        report = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
                  'case': 'random', 'error': repr(case), 'correctness_cases': [case], 'evaluated_by': 'gpu'}
        details = tool_result(report, 1, None)['details']
        self.assertEqual(details['failed_case'], {'name': 'random', 'failed_elements': 96})
        self.assertEqual(details['failed_where'], [
            'S (state) [1, 4, 128]: 96 of 512 checked elements are wrong; axis 0: all 1 indices; axis 1: 3 of '
            '4 indices (1-3), most at 3 (64); axis 2: 64 of 128 indices (64-127); some positions: [0, 1, 64], [0, 3, 127]'])
        kept = {'elements': 64, 'axes': [{'axis': 1, 'indices_holding': 1, 'of': 4, 'indices': '3'}]}
        for initial, text in ((kept, '64 of the wrong elements hold the same bytes as before the launch; axis 1: 1 of '
                                     '4 indices (3); some positions'),
                              ({'elements': 96}, '; 96 of the wrong elements hold the same bytes as before the launch; '
                                                 'some positions')):
            case['where'] = [{**part, 'still_initial': initial}]
            self.assertIn(text, tool_result(report, 1, None)['details']['failed_where'][0])
        case['where'] = [{**part, 'still_initial': {'elements': 96, 'meaning': 'what it means'}}]
        self.assertIn('hold the same bytes as before the launch (what it means); some', tool_result(report, 1, None)['details']['failed_where'][0])
        case['where'] = [{**part, 'still_initial': kept, 'positions': [[10**6] * 5] * 99}] * 6
        shown = tool_result(report, 1, None)['details']['failed_where']
        self.assertLessEqual(max(map(len, shown)), 1000)

    def test_tool_result_of_a_gpu_fault_names_the_cuda_error(self):
        error = ('Traceback (most recent call last):\n  File "/opt/task_worker.py", line 191, in run\n'
                 'RuntimeError: CUDA: an illegal memory access was encountered (cudaErrorIllegalAddress)\n')
        for kind in ('gpu_execution_error', 'gpu_runtime_error'):
            shown = tool_result({'correct': False, 'failure_kind': kind, 'error': error, 'evaluated_by': 'gpu'}, 5, None)
            self.assertEqual((shown['status'], shown['stage'], shown['message']), ('failed', 'gpu_run',
                             'RuntimeError: CUDA: an illegal memory access was encountered (cudaErrorIllegalAddress)'))

    # Two checker findings the v9 runs met (synccheck reports, trimmed): an operation the NumSim frontend
    # does not support, with its source anchor, and an address the analysis cannot bind.
    FRONTEND = {'status': 'incomplete', 'kind': 'analysis_incomplete',
                'message': 'NumSim does not yet support all reachable TIRx nodes: op#86:Call(tirx.cuda.cta_reduce('
                           'float32, , int32, T.float32)->float32): scratch must be a pointer handle',
                'details': {'kind': 'analysis_incomplete', 'reason': 'native_frontend_unsupported',
                            'source_anchor': {'scope': 'operation', 'source_span': {
                                'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': 27, 'column': 11}}}}
    UNBOUND = {'status': 'incomplete', 'kind': 'analysis_incomplete',
               'message': 'warp 8 failed: kernel:0/warp:8/seq:5/source:op:124/loops:[] kind:load active_mask:'
                          '0xffffffff: integer_address_without_binding requires an unmodeled analysis contract',
               'details': {'kind': 'analysis_incomplete', 'reason': 'integer_address_without_binding',
                           'operation': {'source': {'op_name': 'tirx.ptx.ld_vec', 'source_text': 'T.ptx.ld(...)',
                                                    'source_span': {'source_name': '/workspace/kernel.py',
                                                                    'line': 66}}}}}

    def unsupported_report(self, finding):
        item = {'failure_kind': 'checker_unsupported', 'status': 'unsupported', 'stage': 'synccheck',
                'report': {'verdict': 'incomplete', 'findings': [finding], 'findings_total': 1}}
        return self.failed_check('synccheck', **item)

    def test_v10_names_the_operation_the_checker_cannot_analyze(self):
        suffix = ' This is a limit of the evaluation system, not a defect found in the kernel. The kernel was not graded.'
        shown = tool_result(self.unsupported_report(self.FRONTEND), 3, None, messages='v10')
        self.assertEqual((shown['status'], shown['stage']), ('not_graded', 'sync_check'))
        self.assertEqual(shown['message'], 'The CPU safety checker cannot analyze `tirx.cuda.cta_reduce` at '
                                           'kernel.py:27 (scratch must be a pointer handle).' + suffix)
        self.assertEqual(shown['details']['unsupported']['operation'], 'tirx.cuda.cta_reduce')
        shown = tool_result(self.unsupported_report(self.UNBOUND), 4, None, messages='v10')
        self.assertEqual(shown['message'], 'The CPU safety checker cannot analyze `tirx.ptx.ld_vec` at kernel.py:66 '
                                           '(integer_address_without_binding).' + suffix)
        self.assertEqual({k: shown['details']['unsupported'][k] for k in ('operation', 'line', 'reason')},
                         {'operation': 'tirx.ptx.ld_vec', 'line': 'kernel.py:66',
                          'reason': 'integer_address_without_binding'})
        self.assertLessEqual(len(shown['details']['unsupported']['finding']), 400)

    def test_a_limit_of_the_checker_is_named_as_such(self):
        # NVFP4 5483315.1043 episode 11: "analysis incomplete", with no operation of the kernel to look for.
        finding = {'status': 'incomplete', 'kind': 'analysis_incomplete', 'message': 'analysis incomplete', 'details': {
            'kind': 'analysis_incomplete', 'reason': 'resource_limit', 'resource': 'backtrack_nodes',
            'limit': {'kind': 'count', 'value': 100000}, 'usage': {'kind': 'count', 'value': 317312}}}
        shown = tool_result(self.unsupported_report(finding), 3, None, messages='v10')
        self.assertEqual((shown['status'], shown['stage']), ('not_graded', 'sync_check'))
        self.assertEqual(shown['message'], 'The CPU safety checker reached its own limit (backtrack_nodes: 100000) before '
                         'it finished the analysis. This is a limit of the evaluation system, not a defect found in the '
                         'kernel. The kernel was not graded.')

    def test_an_order_of_lanes_that_was_not_checked_is_no_unsupported_operation(self):
        finding = {'status': 'incomplete', 'kind': 'lane_order_not_covered', 'message': 'other orders were not checked',
                   'details': {'kind': 'lane_order_not_covered', 'source_anchor': self.FRONTEND['details']['source_anchor']}}
        said = ('The CPU safety checker ran the kernel to its end, but a wait inside a branch at kernel.py:27 is signalled by other '
                'lanes of the same warp. It checked the order in which both sides of the branch take turns, not the other orders.')
        report = self.unsupported_report(finding)
        shown = tool_result(report, 3, None, messages='v10')
        self.assertEqual((shown['status'], shown['message']), ('not_graded', said + ' This is a limit of the evaluation system, not '
                         'a defect found in the kernel. The kernel was not graded.'))
        reason = unfinished_reason(report, 'v10')
        self.assertEqual(reason, said)  # and not "synccheck did not finish"
        self.assertIn('did not finish', unfinished_reason(self.unsupported_report(self.UNBOUND), 'v10'))

    def test_v10_shows_the_compile_failure_of_an_unsupported_kernel(self):
        from .performance_reward import failure_credit
        report = self.unsupported_report(self.UNBOUND)
        report['cpu_checks']['synccheck']['compile_diagnostic'] = {
            'status': 'failed', 'stage': 'compile_error', 'failure_kind': 'compile_error',
            'error': "ptxas error: Arguments mismatch for instruction 'st'"}
        shown = tool_result(report, 4, None, messages='v10')
        self.assertEqual(shown['status'], 'not_graded')
        self.assertEqual(shown['message'], 'The CPU safety checker cannot analyze `tirx.ptx.ld_vec` at kernel.py:66 '
                                           '(integer_address_without_binding). Compiling the kernel also failed '
                                           '(see details.compile_error). The kernel was not graded.')
        self.assertNotIn('not a defect', shown['message'])
        self.assertEqual(shown['details']['compile_error'], "ptxas error: Arguments mismatch for instruction 'st'")
        self.assertIsNone(failure_credit(report))
        # A passing compile, and the v9 wording, keep the earlier message.
        report['cpu_checks']['synccheck']['compile_diagnostic'] = {'status': 'passed', 'failure_kind': None}
        self.assertIn('not a defect found in the kernel', tool_result(report, 4, None, messages='v10')['message'])
        report['cpu_checks']['synccheck']['compile_diagnostic'] = {'failure_kind': 'compile_error', 'error': 'x'}
        self.assertNotIn('compile_error', tool_result(report, 4, None).get('details', {}))

    def test_v9_wording_is_unchanged_by_default(self):
        for finding in (self.FRONTEND, self.UNBOUND):
            report = self.unsupported_report(finding)
            self.assertEqual(tool_result(report, 3, None), tool_result(report, 3, None, messages='v9'))
            self.assertEqual(tool_result(report, 3, None)['message'],
                             'The CPU safety checker cannot analyze an operation in this kernel. This is a limit of '
                             'the evaluation system, not a defect found in the kernel. The kernel was not graded.')
            self.assertNotIn('details', tool_result(report, 3, None))
        self.assertEqual(evaluate_messages({}), 'v9')
        self.assertEqual(evaluate_messages({'evaluate_messages': 'v10'}), 'v10')
        self.assertEqual(evaluate_messages({'evaluate_messages': 'v11'}), 'v11')
        with self.assertRaises(ValueError):
            evaluate_messages({'evaluate_messages': 'v12'})

    def test_v10_keeps_the_checker_error_when_no_finding_names_an_operation(self):
        unsupported = self.failed_check('racecheck', failure_kind='checker_unsupported', status='unsupported',
                                        error='Vectorized aliases or read/write overlap are unsupported.')
        self.assertEqual(tool_result(unsupported, 7, None, messages='v10'), tool_result(unsupported, 7, None))

    def test_tool_result_says_when_the_evaluation_system_is_at_fault(self):
        overrun = {'correct': False, 'eligible': False, 'numerically_correct': None, 'evaluated_by': 'cpu_gate',
                   'failure_kind': 'cpu_check_budget_exceeded', 'stage': 'cpu_analysis', 'budget_seconds': 600,
                   'error': 'CPU safety analysis exceeded its 600 s budget on these exact bytes'}
        shown = tool_result(overrun, 6, None)
        self.assertEqual(shown, {'candidate': 6, 'stage': 'cpu_check', 'status': 'not_graded',
                                 'message': 'The CPU safety checks did not finish within their 600 s limit. This is a '
                                            'limit of the evaluation system, not a defect found in the kernel. The '
                                            'kernel was not graded.', 'best': None})
        unsupported = self.failed_check('racecheck', failure_kind='checker_unsupported', status='unsupported',
                                        error='Vectorized aliases or read/write overlap are unsupported.')
        shown = tool_result(unsupported, 7, None)
        self.assertEqual((shown['status'], shown['stage']), ('not_graded', 'race_check'))
        self.assertIn('not a defect found in the kernel', shown['message'])
        self.assertEqual(shown['details'], {'error': 'Vectorized aliases or read/write overlap are unsupported.'})
        for kind in ('gpu_worker_killed', 'gpu_environment_error', 'gpu_execution_unconfirmed', 'gpu_evaluator_error'):
            shown = tool_result({'correct': False, 'failure_kind': kind, 'error': 'x', 'evaluated_by': 'gpu'}, 8, None)
            self.assertEqual((shown['status'], shown['stage']), ('not_graded', 'gpu_run'))
            self.assertIn('The kernel was not graded.', shown['message'])
        # The recorded case: the kernel's own tensor-map setup was refused, which no CUDA error names.
        refused = ('Traceback (most recent call last):\n  File "/trusted/task_worker.py", line 380, in run\n'
                   '    executable(*args)\nRuntimeError: Check failed: box_dim[0] * tensor_dtype_bytes <= 128 (256 vs. 128) '
                   ': the box is too wide (/opt/evaluator/lib/host.cc)')
        for next_steps in (True, 'v2'):
            shown = tool_result({'correct': False, 'failure_kind': 'gpu_evaluator_error', 'error': refused,
                                 'evaluated_by': 'gpu'}, 8, None, next_steps=next_steps)
            self.assertEqual(shown, {
                'candidate': 8, 'status': 'not_graded', 'stage': 'gpu_run', 'best': None,
                'message': "The GPU run stopped with an error that is not a CUDA error; it can come from the kernel's host "
                           'code or from the evaluator. The kernel was not graded.',
                'details': {'error': 'RuntimeError: Check failed: box_dim[0] * tensor_dtype_bytes <= 128 (256 vs. 128) '
                                     ': the box is too wide (host.cc)'}})
        shown = tool_result({'correct': False, 'failure_kind': 'gpu_timeout', 'evaluated_by': 'gpu'}, 9, None)
        self.assertIn('The cause may be the kernel or the evaluation service', shown['message'])

    def cpu_killed_gate(self, **kill):
        return {'correct': False, 'eligible': False, 'numerically_correct': None, 'evaluated_by': 'cpu_gate',
                'failure_kind': 'cpu_check_execution', 'exit_code': 137, 'error': 'Killed\n', **kill}

    def test_every_version_names_the_cpu_time_limit_that_stopped_the_gate(self):
        # claude-grouped_fp8_gemm-1, preflight-001: killed (137) after 209.6 s of wall time on a 600 s
        # budget, so not the wall-clock budget; its CPU time had reached RLIMIT_CPU. v12d/v12e (v10):
        # all 133 gates that exited 137 were such kills, and v10 said only "stopped before finishing".
        killed = self.cpu_killed_gate(cpu_limit_kill={'exit_code': 137, 'cpu_seconds': 600.4, 'limit_seconds': 600})
        old = ('The CPU safety checker stopped before finishing. This is a limit of the evaluation system, not '
               'a defect found in the kernel. The kernel was not graded.')
        for messages in ('v9', 'v10', 'v11'):
            self.assertEqual(tool_result(killed, 2, None, messages=messages), {
                'candidate': 2, 'status': 'not_graded', 'stage': 'cpu_check',
                'message': 'The CPU safety checks reached their per-process CPU-time limit of 600 s and were stopped. '
                           'This is a limit of the evaluation system, not a defect found in the kernel. The kernel '
                           'was not graded.', 'best': None})
        # Without the evidence (another kill), every version keeps the generic message; other kinds are unchanged.
        self.assertEqual(tool_result(self.cpu_killed_gate(), 2, None, messages='v11')['message'], old)
        overrun = {'correct': False, 'eligible': False, 'evaluated_by': 'cpu_gate', 'budget_seconds': 600,
                   'failure_kind': 'cpu_check_budget_exceeded', 'stage': 'cpu_analysis'}
        self.assertEqual(tool_result(overrun, 6, None, messages='v11'), tool_result(overrun, 6, None))

    def test_v11_keeps_the_v10_unsupported_operation_wording(self):
        for finding in (self.FRONTEND, self.UNBOUND):
            report = self.unsupported_report(finding)
            self.assertEqual(tool_result(report, 3, None, messages='v11'), tool_result(report, 3, None, messages='v10'))

    def test_episode_messages_default_and_validation(self):
        from .core import episode_messages
        self.assertEqual(episode_messages({}), 'v10')
        for version in ('v11', 'v12'):
            self.assertEqual(episode_messages({'episode_messages': version}), version)
        with self.assertRaises(ValueError):
            episode_messages({'episode_messages': 'v13'})

    def test_v12_puts_the_generated_budget_first(self):
        from pathlib import Path
        from .core import BUDGET_PARAGRAPH, budget_instructions, budget_prompt, turn_cap_instructions
        from .task_registry import task_prompt
        profile = json.loads((Path(__file__).resolve().parents[2]
                              / 'setup/tirx-b200/profiles/provider-neutral-coding.json').read_text())
        instructions = '\n'.join(item['text'] for item in profile['content'])
        stated = budget_instructions(instructions, 180, 131072, 163840, 'v12')
        self.assertEqual(stated, instructions.removesuffix(BUDGET_PARAGRAPH) + (
            'Budget\n'
            '- The episode has 163840 generated tokens, 131072 context tokens and 180 turns.\n'
            '  Generated tokens are all tokens you produce over the episode, including reasoning and any\n'
            '  summaries of earlier conversation. The first tool result of each turn reports what is left\n'
            '  of each. The episode ends when any of them runs out, and is scored as above.'))
        self.assertIn('scored as above.\n- A turn ends after 6144', turn_cap_instructions(stated, 6144))
        prompt = task_prompt('gdn_decode', None, 180, 131072)
        self.assertTrue(budget_prompt(prompt, 180, 131072, 163840, 'v12').endswith(
            '\n\nBudget: 163840 generated tokens, 131072 context tokens, 180 turns.\n'))

    def test_v11_states_the_generated_budget_in_the_system_text_and_prompt(self):
        from pathlib import Path
        from .core import BUDGET_PARAGRAPH, budget_instructions, budget_prompt
        from .task_registry import task_prompt
        profile = json.loads((Path(__file__).resolve().parents[2]
                              / 'setup/tirx-b200/profiles/provider-neutral-coding.json').read_text())
        instructions = '\n'.join(item['text'] for item in profile['content'])
        self.assertTrue(instructions.endswith(BUDGET_PARAGRAPH))
        stated = budget_instructions(instructions, 112, 32768, 98304)
        self.assertEqual(stated, instructions.removesuffix(BUDGET_PARAGRAPH) + (
            'Budget\n'
            '- The episode has 112 turns, 32768 context tokens and 98304 generated tokens.\n'
            '  Generated tokens are all tokens you produce over the episode, including reasoning and any\n'
            '  summaries of earlier conversation. Every tool result reports what remains of each. The\n'
            '  episode ends when any of them runs out, and is scored as above.'))
        prompt = task_prompt('gdn_decode', None, 112, 32768)
        self.assertTrue(prompt.endswith('\n\nBudget: 112 turns, 32768 context tokens.\n'))
        self.assertEqual(budget_prompt(prompt, 112, 32768, 98304), prompt.replace(
            'Budget: 112 turns, 32768 context tokens.', 'Budget: 112 turns, 32768 context tokens, 98304 generated tokens.'))
        # A profile or prompt without the v10 statement is refused, not passed through unchanged.
        with self.assertRaises(ValueError):
            budget_instructions(stated, 112, 32768, 98304)
        with self.assertRaises(ValueError):
            budget_prompt(prompt, 48, 32768, 98304)

    def test_turn_cap_note_ends_the_budget_paragraph(self):
        from pathlib import Path
        from .core import BUDGET_PARAGRAPH, budget_instructions, turn_cap_instructions
        from .edit_tool import INSTRUCTIONS as EDIT_INSTRUCTIONS
        profile = json.loads((Path(__file__).resolve().parents[2]
                              / 'setup/tirx-b200/profiles/provider-neutral-coding.json').read_text())
        instructions = '\n'.join(item['text'] for item in profile['content']) + '\n\n' + EDIT_INSTRUCTIONS
        stated = turn_cap_instructions(instructions, 6144)
        self.assertEqual(stated, instructions.replace(BUDGET_PARAGRAPH, BUDGET_PARAGRAPH + (
            '\n- A turn ends after 6144 generated tokens, reasoning included; a turn cut there runs no\n'
            '  tool call.')))
        self.assertTrue(stated.endswith('\n\n' + EDIT_INSTRUCTIONS))
        # The v11 Budget paragraph is extended the same way.
        v11 = turn_cap_instructions(budget_instructions(instructions, 112, 32768, 98304), 4096)
        self.assertIn('scored as above.\n- A turn ends after 4096 generated tokens', v11)
        with self.assertRaises(ValueError):
            turn_cap_instructions('No budget here.', 6144)

    async def test_turn_cap_note_reports_tokens_per_turn(self):
        actions = ['{"name":"run_command","arguments":{"command":"write kernel"}}', '{"name":"submit","arguments":{}}']
        result, _, _, requests = await self.episode(list(actions), include_progress=True, max_turns=5,
                                                    max_context=3000, max_turn_tokens=500, turn_cap_note=True)
        progress = result.metadata['tirx_events'][0]['observation']['episode_progress']
        self.assertEqual(list(progress), ['turns_remaining', 'context_tokens_remaining', 'tokens_per_turn'])
        self.assertEqual(progress['tokens_per_turn'], 500)
        self.assertIn('"tokens_per_turn": 500', bytes(requests[1]).decode())
        result, _, _, _ = await self.episode(list(actions), include_progress=True, max_turns=5,
                                             max_context=3000, max_turn_tokens=500)
        self.assertNotIn('tokens_per_turn', result.metadata['tirx_events'][0]['observation']['episode_progress'])

    def test_continuation_reports_tokens_per_turn_with_turn_cap_note(self):
        from .generate import continuation_observation
        length = lambda observation: len(json.dumps(observation))
        result = {'candidate': 2, 'status': 'passed', 'latency_ms': 1., 'best': {'candidate': 2, 'latency_ms': 1.}}
        observation = continuation_observation(result, 64, 20000, length, turn_tokens=6144)
        self.assertEqual(observation, {'episode_progress': {'turns_remaining': 64,
                         'context_tokens_remaining': 20000 - length(observation), 'tokens_per_turn': 6144},
                         'tool_result': result})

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

    def test_v12j_elision_shows_an_output_one_line_over_the_cap_whole(self):
        output = ''.join(f'line {n}\n' for n in range(1, 122))
        self.assertIn('output lines 101-101 of 121 not shown', limit_lines(output, 120))
        self.assertEqual(limit_lines(output, 120, 'v12j'), output)
        longer = output + 'line 122\n'
        self.assertEqual(limit_lines(longer, 120, 'v12j'), limit_lines(longer, 120))
        self.assertIn('output lines 101-102 of 122 not shown', limit_lines(longer, 120, 'v12j'))
        with self.assertRaises(ValueError):
            limit_lines(output, 120, 'v13')

    async def test_evaluate_reuse_answers_repeated_bytes_with_their_verdict(self):
        from .core import REUSED_RESULT
        source = '# mock kernel, not TIRx'
        passed = {'correct': True, 'eligible': True, 'numerically_correct': True, 'baseline_ms': 2.,
                  'latency_ms': 1., 'service_request_id': 'r1'}
        failed = {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'correctness',
                  'evaluated_by': 'gpu', 'service_request_id': 'r1', 'correctness_cases': [{'case': 'a', 'ok': False}]}
        ungraded = {'correct': False, 'eligible': False, 'numerically_correct': None, 'failure_kind': 'gpu_timeout',
                    'evaluated_by': 'gpu', 'service_request_id': 'r1'}
        actions = ['{"name":"run_command","arguments":{"command":"write"}}', '{"name":"evaluate","arguments":{}}',
                   '{"name":"evaluate","arguments":{}}', '{"name":"evaluate","arguments":{}}']
        for first, reused in ((passed, True), (failed, True), (ungraded, False)):
            for setting in (False, True):
                with self.subTest(kind=first.get('failure_kind'), evaluate_reuse=setting):
                    # Every evaluate that is not reused asks the evaluator again (and checks its source).
                    asked = 1 if setting and reused else 3
                    reports = [(source, dict(first, service_request_id=f'r{n}')) for n in range(asked)]
                    result, _, _, requests = await self.episode(list(actions), report=reports, max_turns=4,
                                                                evaluate_reuse=setting)
                    self.assertEqual(reports, [])
                    candidates = result.metadata['tirx_candidates']
                    self.assertEqual([c['sha256'] for c in candidates], [candidates[0]['sha256']] * 3)
                    shown = bytes(requests[3]).decode()
                    if setting and reused:
                        for candidate in candidates[1:]:
                            self.assertEqual(candidate['report']['evaluation_reused_from'],
                                             {'candidate': 1, 'service_request_id': 'r0'})
                            self.assertEqual({k: v for k, v in candidate['report'].items()
                                              if k != 'evaluation_reused_from'}, candidates[0]['report'])
                        self.assertIn(json.dumps(REUSED_RESULT.format(candidate=1))[1:-1], shown)
                        self.assertNotIn('"unchanged"', shown)
                    else:
                        self.assertNotIn('evaluation_reused_from', candidates[-1]['report'])
                        self.assertNotIn('not evaluated again', shown)
                        # Each new result names an earlier candidate with these bytes; the first has none.
                        self.assertNotIn('"unchanged"', bytes(requests[2]).decode())
                        self.assertIn('"unchanged": "kernel.py is byte-identical to candidate 1'
                                      + (', which failed (numerics: case a failed).' if first is failed else '.'), shown)

    async def test_a_source_evaluated_before_another_is_named_too(self):
        # GDN verify episode 11: candidate 3 had candidate 1's bytes, not candidate 2's.
        passed = {'correct': True, 'eligible': True, 'numerically_correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        from .core import tool_result
        shown = tool_result(passed, 3, {'id': 1, 'report': passed}, same_as={'id': 1, 'report': passed})
        self.assertEqual(shown['unchanged'], 'kernel.py is byte-identical to candidate 1.')
        plain = tool_result(passed, 3, {'id': 1, 'report': passed})
        self.assertEqual({k: v for k, v in shown.items() if k != 'unchanged'}, plain)

    async def test_observations_are_tool_results_and_records_stay_full(self):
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
        ], environment=LongEnvironment(), report=full, max_turns=3, max_output_lines=120)
        seen = bytes(requests[2]).decode()
        self.assertNotIn('worker_marks', seen)
        self.assertIn('{"candidate": 1, "status": "passed", "latency_ms": 1.0, "best": {"candidate": 1, '
                      '"latency_ms": 1.0}}', seen)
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

    def test_evaluate_next_step_is_generic_and_off_by_default(self):
        from .core import NEXT_STEP_NOT_GRADED, NEXT_STEP_PASSED, NEXT_STEPS
        passed = {'correct': True, 'eligible': True, 'latency_ms': 1., 'baseline_ms': 2.}
        failed = {'correct': False, 'failure_kind': 'correctness', 'evaluated_by': 'gpu',
                  'correctness_cases': [{'case': 'random', 'ok': False}]}
        ungraded = {'correct': False, 'eligible': False, 'failure_kind': 'gpu_worker_killed', 'evaluated_by': 'gpu'}
        for report in (passed, failed, ungraded):
            self.assertNotIn('next_step', tool_result(report, 1, None, messages='v10'))
        self.assertEqual(tool_result(passed, 1, None, messages='v10', next_steps=True)['next_step'], NEXT_STEP_PASSED)
        shown = tool_result(failed, 1, None, messages='v10', next_steps=True)
        self.assertEqual(shown['next_step'], NEXT_STEPS['numerics'])
        self.assertEqual({k: v for k, v in shown.items() if k != 'next_step'}, tool_result(failed, 1, None, messages='v10'))
        self.assertEqual(tool_result(ungraded, 1, None, messages='v10', next_steps=True)['next_step'], NEXT_STEP_NOT_GRADED)
        for text in (NEXT_STEP_PASSED, NEXT_STEP_NOT_GRADED, *NEXT_STEPS.values()):
            self.assertNotRegex(text.lower(), r'rmsnorm|silu|gemm|attention|quant|gdn|kda')

    REGISTER = 'The CPU simulation read a register that nothing had set, at kernel.py:2 `b = a[0]`; it used 0.'
    OUTPUT = 'The check ran to its end, and no thread wrote to output Y.'

    def register_read(self, space='register', tool='racecheck'):
        """The CPU checks of a kernel that passed them, one with an uninitialized_read in `space`."""
        clean = {'failure_kind': None, 'report': {'verdict': 'clean', 'findings': []}}
        source = {'source_span': {'kind': 'span', 'source_name': '/workspace/kernel.py', 'line': 2}}
        return {'synccheck': clean, 'racecheck': clean, tool: {'failure_kind': None, 'report': {
            'verdict': 'review', 'findings': [{'kind': 'uninitialized_read', 'status': 'review', 'details': {'space': space, 'source': source}}]}}}

    def test_observations_stand_beside_a_wrong_result_a_crash_and_a_hang_only(self):
        from .core import OBSERVED_BESIDE, STAGES, UNGRADED

        def shown(report, **options):
            return tool_result(report, 1, None, messages='v11', next_steps='v2', source='a = r\nb = a[0]\n', **options)

        def ended(kind, by='gpu'):
            return {'correct': False, 'eligible': False, 'failure_kind': kind, 'evaluated_by': by, 'error': 'e',
                    'correctness_cases': [{'case': 'random', 'ok': kind != 'correctness'}]}
        unwritten = {'racecheck': {'failure_kind': None, 'report': {'verdict': 'clean', 'findings': [], 'output_never_written': self.OUTPUT}}}
        both = self.register_read(tool='synccheck') | unwritten
        for kind in OBSERVED_BESIDE:
            plain = shown(ended(kind))
            for checks, said in ((self.register_read(), self.REGISTER), (self.register_read(tool='synccheck'), self.REGISTER),
                                 (unwritten, self.OUTPUT), (both, f'{self.REGISTER} {self.OUTPUT}')):
                with self.subTest(kind=kind, said=said):
                    result = shown({**ended(kind), 'cpu_checks': checks})
                    self.assertEqual(result['details'].pop('note'), said)
                    self.assertEqual(result | {'details': {}}, plain | {'details': {}})  # it changes nothing else
                    self.assertEqual(result['details'], plain.get('details', {}))
        stopped = shown({**ended('correctness'), 'cpu_gate_unfinished': {'cpu_checks': self.register_read()}})
        self.assertEqual(stopped['details']['note'], self.REGISTER)
        # No such finding: no check, clean checks, or a read in other memory.
        for checks in (None, {}, {'racecheck': None}, self.register_read('shared'), self.register_read('tmem')):
            self.assertNotIn('note', shown({**ended('correctness'), 'cpu_checks': checks})['details'])
        # A pass, and an evaluation that the kernel's GPU run did not end.
        passed = {'correct': True, 'eligible': True, 'latency_ms': 1., 'baseline_ms': 2., 'evaluated_by': 'gpu'}
        kinds = (set(STAGES) | set(UNGRADED) | {'checker_findings'}) - set(OBSERVED_BESIDE)
        self.assertTrue({'compile_error', 'gpu_environment_error', 'gpu_worker_killed', 'cpu_check_budget_exceeded'} <= kinds)
        for report in (passed, *(ended(kind, by) for kind in kinds for by in ('gpu', 'cpu_gate'))):
            with self.subTest(kind=report.get('failure_kind'), by=report['evaluated_by']):
                text = json.dumps(shown({**report, 'cpu_checks': both}))
                self.assertNotIn('that nothing had set', text)
                self.assertNotIn(self.OUTPUT, text)

    async def test_the_unwritten_register_note_of_a_reused_check(self):
        said = 'The CPU simulation read a register that nothing had set, at kernel.py:2'
        # The CPU result of the same bytes, taken over by the gate, or the whole evaluation (evaluate_reuse).
        report = {'correct': False, 'failure_kind': 'correctness', 'evaluated_by': 'gpu', 'cpu_checks': self.register_read(),
                  'cpu_checks_reused_from': {'candidate': 1}, 'correctness_cases': [{'case': 'random', 'ok': False}]}
        plain = {k: v for k, v in report.items() if k != 'cpu_checks'}
        rewards = []
        for given in (report, plain):
            result, _, _, _ = await self.episode(['{"name":"run_command","arguments":{"command":"write"}}',
                                                  *['{"name":"evaluate","arguments":{}}'] * 2],
                                                 max_turns=3, report=given, evaluate_reuse=True, evaluate_messages='v11')
            first, second = [e['observation'] for e in result.metadata['tirx_events'][-2:]]
            self.assertIn('reused', second)
            self.assertEqual([(o['details'].get('note') or '')[:len(said)] for o in (first, second)], [said if given is report else ''] * 2)
            rewards.append((result.reward, first['status'], second['status']))
        self.assertEqual(rewards[0], rewards[1])

    def test_a_next_step_is_shown_only_where_it_is_true(self):
        from .core import NEXT_STEPS
        def step(kind, error, by='gpu'):
            return tool_result({'correct': False, 'failure_kind': kind, 'evaluated_by': by, 'error': error}, 1, None,
                               messages='v10', next_steps='v2').get('next_step')
        for error in ('CUDA error: an illegal memory access was encountered (cudaErrorIllegalAddress)',
                      'cudaErrorIllegalAddress (700)', 'cudaErrorMisalignedAddress (716)', 'CUDA: misaligned address'):
            self.assertEqual(step('gpu_runtime_error', error), NEXT_STEPS['gpu_run'], error)
        for kind, error in (('gpu_runtime_error', 'cudaErrorLaunchOutOfResources: too many resources requested'),
                            ('gpu_runtime_error', 'cudaErrorInvalidConfiguration: invalid configuration argument'),
                            ('gpu_runtime_error', 'cudaErrorLaunchTimeout: the launch timed out'),
                            ('runtime_crash', 'The kernel crashed the evaluation process with SIGSEGV while loading')):
            self.assertIsNone(step(kind, error), error)
        self.assertEqual(step('source_contract', 'a rule', 'cpu_gate'), NEXT_STEPS['source_rules'])
        self.assertIsNone(step('source_contract', 'a rule of the module'))

    def test_nothing_was_found_wrong_only_after_clean_checks_and_a_failure_of_the_service(self):
        from .core import NEXT_STEP_NOT_GRADED, NEXT_STEP_SERVICE_FAILED, SERVICE_FAILURES, UNGRADED
        def checks(verdict='clean', findings=()):
            clean = {'report': {'verdict': 'clean', 'findings': []}}
            return {'synccheck': clean, 'racecheck': {'report': {'verdict': verdict, 'findings': list(findings)}}}
        finding = {'status': 'review', 'kind': 'uninitialized_read', 'message': 'm'}
        incomplete = (None, {}, {'synccheck': checks()['synccheck']}, checks('review', [finding]), checks('incomplete'))
        self.assertLess(set(SERVICE_FAILURES), set(UNGRADED))
        for version in (True, 'v2'):
            for kind in UNGRADED:
                for found in (checks(), *incomplete):
                    report = {'correct': False, 'eligible': False, 'failure_kind': kind, 'evaluated_by': 'gpu', 'cpu_checks': found}
                    shown = tool_result(report, 1, None, messages='v10', next_steps=version)
                    said = found == checks() and kind in SERVICE_FAILURES
                    with self.subTest(kind=kind, version=version, found=found):
                        self.assertEqual(shown['status'], 'not_graded')
                        self.assertEqual('found wrong' in shown['next_step'], said)
                        self.assertEqual(shown['next_step'] == NEXT_STEP_SERVICE_FAILED, said)
        self.assertEqual(NEXT_STEP_SERVICE_FAILED.replace(' and nothing was found wrong with the kernel', ''), NEXT_STEP_NOT_GRADED)

    def test_evaluate_next_step_v2_splits_not_graded_by_retry(self):
        from .core import (DETERMINISTIC_UNGRADED, NEXT_STEP_NOT_GRADED, NEXT_STEP_NOT_GRADED_SAME, NEXT_STEP_TIMEOUT,
                           NEXT_STEPS, next_step_setting)
        for kind in DETERMINISTIC_UNGRADED:
            report = {'correct': False, 'eligible': False, 'failure_kind': kind, 'evaluated_by': 'cpu_gate',
                      'budget_seconds': 600}
            v1 = tool_result(report, 1, None, messages='v10', next_steps=True)
            v2 = tool_result(report, 1, None, messages='v10', next_steps='v2')
            with self.subTest(kind=kind):
                self.assertEqual(v2['status'], 'not_graded')
                self.assertEqual(v1['next_step'], NEXT_STEP_NOT_GRADED)
                self.assertEqual(v2['next_step'], NEXT_STEP_NOT_GRADED_SAME)
                self.assertEqual({k: v for k, v in v2.items() if k != 'next_step'},
                                 {k: v for k, v in v1.items() if k != 'next_step'})
        # Its message names the kernel as a possible cause, so nothing may say that no fault was found in it.
        timeout = {'correct': False, 'eligible': False, 'failure_kind': 'gpu_timeout', 'evaluated_by': 'gpu'}
        for version in (True, 'v2'):
            shown = tool_result(timeout, 1, None, messages='v10', next_steps=version)
            self.assertEqual((shown['status'], shown['next_step']), ('not_graded', NEXT_STEP_TIMEOUT))
            self.assertIn('may be the kernel', shown['message'])
        for kind in ('gpu_worker_killed', 'gpu_environment_error', 'cpu_check_execution'):
            report = {'correct': False, 'eligible': False, 'failure_kind': kind,
                      'evaluated_by': 'gpu' if kind.startswith('gpu') else 'cpu_gate'}
            with self.subTest(kind=kind):
                self.assertEqual(tool_result(report, 1, None, messages='v10', next_steps='v2')['next_step'],
                                 NEXT_STEP_NOT_GRADED)
        failed = {'correct': False, 'failure_kind': 'correctness', 'evaluated_by': 'gpu',
                  'correctness_cases': [{'case': 'random', 'ok': False}]}
        self.assertNotIn('found wrong', NEXT_STEP_NOT_GRADED + NEXT_STEP_NOT_GRADED_SAME)
        self.assertEqual(tool_result(failed, 1, None, messages='v10', next_steps='v2')['next_step'],
                         NEXT_STEPS['numerics'])
        self.assertNotRegex(NEXT_STEP_NOT_GRADED_SAME.lower(), r'rmsnorm|silu|gemm|attention|quant|gdn|kda')
        self.assertEqual([next_step_setting(c) for c in ({}, {'evaluate_next_step': True},
                                                         {'evaluate_next_step': 'v2'})], [False, True, 'v2'])
        for bad in ('v3', 'true', 1.5):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                next_step_setting({'evaluate_next_step': bad})

    def test_format_rejects_say_what_to_do(self):
        # v12c: 862 turns without a tool call read "Expecting value: line 1 column 1 (char 0)", and
        # invented tools (read_file 126, write_file, read) an unsupported call.
        for text in ('I will now read the file.', '<think>\nplan\n</think>\n\nLet me look first.', ''):
            with self.subTest(text=text), self.assertRaisesRegex(
                    ValueError, r'^No tool call found in this turn; call one of run_command / evaluate / submit\.$'):
                parse_action(text)
        with self.assertRaisesRegex(ValueError, 'call one of run_command / edit_file / evaluate / submit'):
            parse_action('Done thinking.', edit_tool=True)
        for text in ('<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n</parameter>\n</function>\n</tool_call>',
                     json.dumps({'name': 'write_file', 'arguments': {'path': '/x'}})):
            with self.subTest(text=text[:30]), self.assertRaisesRegex(ValueError, r'^There is no tool named (read|write)_file; '
                                                                     r"the tools are .*sed -n '1,80p' FILE"):
                parse_action(text)
        # A malformed call keeps its own error.
        with self.assertRaises(json.JSONDecodeError):
            parse_action('{"name": "run_command", "arguments": {')

    async def test_command_submit_and_masking(self):
        result, env, generated, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"write kernel"}}',
            '{"name":"submit","arguments":{}}',
        ], evaluate_final_candidate=True)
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
        self.assertEqual(sorted(progress), ['context_tokens_remaining', 'turns_remaining'])
        self.assertEqual(progress['turns_remaining'], 4)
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
            max_context=8000, low_context_tokens=4700, report={"correct": False})
        progress = [e['observation']['episode_progress'] for e in result.metadata['tirx_events']]
        warned = ['context_warning' in p for p in progress]
        self.assertEqual(warned, [False, False, True, False, False])
        self.assertLess(progress[2]["context_tokens_remaining"], 4700)
        self.assertEqual(progress[2]["context_tokens_remaining"], 8000 - len(requests[3]))
        self.assertIn('write /workspace/kernel.py now and call evaluate', bytes(requests[3]).decode())

    async def test_v11_reports_generated_tokens_in_every_progress(self):
        actions = ['{"name":"run_command","arguments":{"command":"write kernel"}}',
                   '{"name":"run_command","arguments":{"command":"write again"}}', '{"name":"submit","arguments":{}}']
        result, _, _, requests = await self.episode(list(actions), include_progress=True, max_turns=5, max_context=3000,
                                                    max_generated_tokens=100000, episode_messages='v11')
        used = 0
        for turn, (event, action, request) in enumerate(zip(result.metadata['tirx_events'], actions, requests[1:])):
            used += len(action)
            self.assertEqual(event['observation']['episode_progress'], {
                'turns_remaining': 4 - turn, 'context_tokens_remaining': 3000 - len(request),
                'generated_tokens_remaining': 100000 - used})
            self.assertIn('"generated_tokens_remaining": %d' % (100000 - used), bytes(request).decode())
        # Without a generated budget there is nothing to report.
        result, _, _, _ = await self.episode(list(actions), include_progress=True, max_turns=5, episode_messages='v11')
        self.assertNotIn('generated_tokens_remaining', result.metadata['tirx_events'][0]['observation']['episode_progress'])

    async def test_v12_reports_what_is_left_of_each_budget_as_one_number(self):
        actions = ['{"name":"run_command","arguments":{"command":"write kernel"}}',
                   '{"name":"run_command","arguments":{"command":"write again"}}', '{"name":"submit","arguments":{}}']
        options = dict(include_progress=True, max_turns=5, max_context=3000, max_generated_tokens=100000,
                       max_turn_tokens=500, turn_cap_note=True)
        result, _, _, requests = await self.episode(list(actions), episode_messages='v12', **options)
        used = 0
        for turn, (event, action, request) in enumerate(zip(result.metadata['tirx_events'], actions, requests[1:])):
            used += len(action)
            shown = event['observation']['episode_progress']
            self.assertEqual(list(shown.items()), [
                ('generated_tokens_left', 100000 - used),
                ('context_tokens_left', 3000 - len(request)),
                ('turns_left', 4 - turn), ('tokens_per_turn', 500)])
            self.assertIn(json.dumps(shown), bytes(request).decode())
            # The numbers stay readable under the old names, outside what the model sees.
            self.assertEqual(event['episode_progress'], {
                'turns_remaining': 4 - turn, 'context_tokens_remaining': 3000 - len(request),
                'tokens_per_turn': 500, 'generated_tokens_remaining': 100000 - used})
            self.assertNotIn('_remaining', bytes(request).decode())
        # v11's event has no second copy.
        result, _, _, _ = await self.episode(list(actions), episode_messages='v11', **options)
        self.assertNotIn('episode_progress', result.metadata['tirx_events'][0])

    async def test_v12_warns_as_v11_does(self):
        action = '{"name":"run_command","arguments":{"command":"%s"}}' % ('x' * 200)
        warned = []
        for version in ('v11', 'v12'):
            result, _, _, _ = await self.episode([action] * 3, include_progress=True, max_turns=3, max_context=100000,
                max_generated_tokens=3 * len(action) + 100, low_context_tokens=200, report={'correct': False},
                episode_messages=version)
            warned.append([e['observation']['episode_progress'].get('budget_warning')
                           for e in result.metadata['tirx_events']])
        self.assertEqual(warned[0], warned[1])
        self.assertIsNotNone(warned[1][2])

    async def test_v12_totals_after_a_first_correct_candidate_are_the_episodes(self):
        sample, env, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}', '{"name":"evaluate","arguments":{}}',
        ], max_turns=5, max_generated_tokens=1000, stop_on_correct=True, include_progress=True, episode_messages='v12')
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        used = sample.metadata['tirx_token_costs']['generated_tokens']
        action = b'{"name":"run_command","arguments":{"command":"write again"}}'

        async def infer(ids, remaining):
            return {'meta_info': {'output_token_logprobs': [[-.2, token, None] for token in action],
                                  'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            return {'correct': True, 'baseline_ms': 2., 'latency_ms': 1.}
        await run_episode(None, sample, Tokenizer(), infer, env, evaluate, max_turns=3, max_context=16384,
                          max_generated_tokens=1000 - used, include_progress=True, episode_messages='v12',
                          continuation_observation={'tool_result': {'status': 'passed'}})
        shown = sample.metadata['tirx_events'][2]['observation']['episode_progress']
        self.assertEqual(shown['turns_left'], 2)
        self.assertEqual(shown['generated_tokens_left'], 1000 - used - len(action))

    async def test_v11_warns_on_the_generated_budget_when_it_is_lower(self):
        action = '{"name":"run_command","arguments":{"command":"%s"}}' % ('x' * 200)
        result, _, _, requests = await self.episode([action] * 3, include_progress=True, max_turns=3,
            max_context=100000, max_generated_tokens=3 * len(action) + 100, low_context_tokens=200,
            report={'correct': False}, episode_messages='v11')
        progress = [e['observation']['episode_progress'] for e in result.metadata['tirx_events']]
        self.assertEqual([p.get('budget_warning') for p in progress], [None, None, (
            'The generated-token budget is nearly exhausted and no candidate has been evaluated: '
            'write /workspace/kernel.py now and call evaluate.')])
        self.assertEqual(progress[2]['generated_tokens_remaining'], 100)
        self.assertTrue(all('context_warning' not in p for p in progress))

    async def test_v11_warns_on_context_when_it_is_lower(self):
        from .core import LOW_CONTEXT
        actions = ['{"name":"run_command","arguments":{"command":"%s"}}' % ('x' * 400)] * 3 + [
            '{"name":"evaluate","arguments":{}}', '{"name":"run_command","arguments":{"command":"y"}}']
        result, _, _, requests = await self.episode(actions, include_progress=True, max_turns=5, max_context=8000,
            max_generated_tokens=100000, low_context_tokens=4700, report={"correct": False}, episode_messages='v11')
        progress = [e['observation']['episode_progress'] for e in result.metadata['tirx_events']]
        self.assertEqual([p.get('budget_warning') for p in progress], [None, None, LOW_CONTEXT, None, None])
        self.assertTrue(all('context_warning' not in p and 'generated_tokens_remaining' in p for p in progress))

    def test_continuation_reports_generated_tokens_with_v11(self):
        from .generate import continuation_observation
        length = lambda observation: len(json.dumps(observation))
        result = {'candidate': 2, 'status': 'passed', 'latency_ms': 1., 'best': {'candidate': 2, 'latency_ms': 1.}}
        observation = continuation_observation(result, 64, 20000, length, generated_left=5000)
        self.assertEqual(observation, {'episode_progress': {'turns_remaining': 64,
                         'context_tokens_remaining': 20000 - length(observation), 'generated_tokens_remaining': 5000},
                         'tool_result': result})

    def test_continuation_with_v12_gives_the_episodes_totals(self):
        from .generate import continuation_observation
        length = lambda observation: len(json.dumps(observation))
        result = {'candidate': 2, 'status': 'passed', 'latency_ms': 1., 'best': {'candidate': 2, 'latency_ms': 1.}}
        for several in (False, True):
            observation = continuation_observation([result, result] if several else result, 64, 20000, length,
                                                   generated_left=5000, turn_tokens=6144, version='v12')
            first = observation[0] if several else observation
            self.assertEqual(first, {'episode_progress': {
                'generated_tokens_left': 5000,
                'context_tokens_left': 20000 - length(observation), 'turns_left': 64,
                'tokens_per_turn': 6144}, 'tool_result': result})

    def test_continuation_is_the_first_pass_with_the_usual_progress(self):
        from .generate import continuation_observation
        length = lambda observation: len(json.dumps(observation))
        result = {'candidate': 2, 'status': 'passed', 'latency_ms': 1., 'best': {'candidate': 2, 'latency_ms': 1.}}
        observation = continuation_observation(result, 64, 20000, length)
        self.assertEqual(observation, {'episode_progress': {'turns_remaining': 64,
                         'context_tokens_remaining': 20000 - length(observation)}, 'tool_result': result})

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

    def capped_clock(self):
        """An episode clock (budget 100 s, cap 200 s) on a fake time the test advances."""
        from .episode_clock import EpisodeClock
        now = [1000.]
        return EpisodeClock(100, 200, now=lambda: now[0]), now

    async def test_wait_cap_grades_the_best_candidate_as_the_wall_clock_does(self):
        clock, now = self.capped_clock()

        class WaitingEnvironment(Environment):
            async def run(self, command):
                if command == 'wait':  # a command that waited 250 s for shared infrastructure
                    now[0] += 250
                    clock.exclude('judge_slot', 250)
                return await super().run(command)
        actions = ['{"name":"run_command","arguments":{"command":"write"}}', '{"name":"evaluate","arguments":{}}',
                   '{"name":"run_command","arguments":{"command":"wait"}}']
        result, env, _, requests = await self.episode(actions, environment=WaitingEnvironment(), deadline=clock,
                                                      evaluate_final_candidate=True)
        self.assertEqual(len(requests), 3)  # no turn after the cap
        self.assertTrue(clock.capped() and not clock.expired())  # the model's own time was not used up
        self.assertEqual((result.metadata['tirx_termination'], result.status), ('wait_cap', 'truncated'))
        self.assertEqual(result.reward, 2.)  # the correct kernel is graded, not lost to our waits
        self.assertEqual(clock.record()['cap_reached'], 250)

    async def test_wait_cap_inside_a_call_ends_the_episode_and_grades_it(self):
        from .episode_clock import WaitCapExceeded
        clock, now = self.capped_clock()
        calls = []

        async def evaluate(source, metadata):
            calls.append(source)
            if len(calls) == 2:  # the second evaluate waits for a judge slot until the cap
                now[0] += 250
                clock.check_cap()
            return {'correct': True, 'baseline_ms': 2.0, 'latency_ms': 1.0}
        sample, env, tokenizer = Sample(), Environment(), Tokenizer()
        actions = ['{"name":"run_command","arguments":{"command":"write"}}', '{"name":"evaluate","arguments":{}}',
                   '{"name":"evaluate","arguments":{}}', '{"name":"submit","arguments":{}}']

        async def infer(ids, remaining):
            tokens = tokenizer.encode(actions.pop(0))
            return {"text": "", "meta_info": {"output_token_logprobs": [[-0.3, t, None] for t in tokens],
                                              "finish_reason": {"type": "stop"}}}
        result = await run_episode(None, sample, tokenizer, infer, env, evaluate, deadline=clock,
                                   evaluate_final_candidate=True)
        self.assertEqual(actions, ['{"name":"submit","arguments":{}}'])  # no turn after the cap
        self.assertEqual((result.metadata['tirx_termination'], result.status), ('wait_cap', 'truncated'))
        self.assertIn('wait_cap', result.metadata['tirx_events'][-1])
        # The first correct kernel is graded on its own evaluation: no further request.
        self.assertEqual(len(calls), 2)
        self.assertEqual(result.reward, 2.)
        clock.check_cap()  # raised once only
        self.assertTrue(issubclass(WaitCapExceeded, Exception))

    async def test_wait_cap_before_any_candidate_is_excluded_not_graded(self):
        clock, now = self.capped_clock()
        now[0] += 250  # the episode reached the cap waiting, before the model's first turn
        result, env, _, requests = await self.episode(['{"name":"submit","arguments":{}}'], deadline=clock,
                                                      evaluate_final_candidate=True)
        self.assertEqual(requests, [])
        self.assertEqual((result.metadata['tirx_termination'], result.status), ('wait_cap', 'aborted'))
        self.assertIsNone(result.reward)
        self.assertEqual(result.metadata['tirx_performance_score']['failure_kind'], 'wait_cap_no_candidate')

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
            continuation_observation={'tool_result': {'status': 'passed'}})
        self.assertEqual((sample.metadata['tirx_termination'], sample.status), ('wall_clock', 'truncated'))
        self.assertEqual(sample.metadata['tirx_best']['sha256'], best['sha256'])
        self.assertEqual(sample.reward, 2.)
        # The unchanged workspace kernel is not judged again.
        self.assertEqual(evaluations, [])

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
        ], report={"correct": False}, max_turns=2, evaluate_final_candidate=True)
        self.assertEqual(result.reward, -1)
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')

    async def test_submit_ends_the_episode_and_grades_the_best_evaluated_kernel(self):
        class ChangingEnvironment(Environment):
            async def run(self, command):
                self.commands.append(command)
                self.source = command
                return {"output": "written"}
        passed = {"correct": True, "eligible": True, "baseline_ms": 2, "latency_ms": 1}
        # The evaluated kernel is graded on that evaluation; the unevaluated edit after
        # it is not, without evaluate_final_candidate, and nothing runs after submit.
        result, env, _, requests = await self.episode([
            '{"name":"run_command","arguments":{"command":"good"}}',
            '{"name":"evaluate","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"edited"}}',
            '{"name":"submit","arguments":{}}',
            '{"name":"run_command","arguments":{"command":"never run"}}',
        ], environment=ChangingEnvironment(), max_turns=5, report=[('good', passed)])
        self.assertEqual((len(requests), env.commands), (4, ['good', 'edited']))
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assertEqual(len(result.metadata['tirx_candidates']), 1)
        self.assertEqual((result.metadata['tirx_best']['source'], result.reward), ('good', 2))
        # With nothing evaluated, a submit ends the episode ungraded by any kernel: the usual -1.
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"write"}}',
            '{"name":"submit","arguments":{}}',
        ], max_turns=3, report=[])
        self.assertEqual((result.metadata['tirx_termination'], result.reward), ('submitted', -1))
        self.assertEqual(result.metadata['tirx_candidates'], [])

    async def test_submit_before_a_first_pass_still_ends_the_episode(self):
        # Even where the first passing evaluate would end the segment, submit ends the episode:
        # saved bytes are evaluated once and graded, and no continuation follows.
        passed = {"correct": True, "eligible": True, "baseline_ms": 2, "latency_ms": 1}
        source = "# mock kernel, not TIRx"
        for report in (passed, {'correct': False}):
            with self.subTest(report=report):
                result, _, _, _ = await self.episode([
                    '{"name":"run_command","arguments":{"command":"write"}}',
                    '{"name":"submit","arguments":{}}',
                ], stop_on_correct=True, evaluate_final_candidate=True,
                   report=[(source, report)] + ([(source, passed)] if report is passed else []))
                self.assertEqual(result.metadata['tirx_termination'], 'submitted')
                self.assertEqual(result.reward, 2 if report is passed else -1)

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
        ], environment=ChangingEnvironment(), evaluate_final_candidate=True, report=[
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
        ], environment=ChangingEnvironment(), max_turns=4, evaluate_final_candidate=True, report=[
            ("changed", changed), ("copy", copy), ("changed", changed),
        ])
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assertEqual(result.metadata['tirx_best']['source'], 'changed')
        self.assertEqual(result.reward, 1)

    async def test_correct_copy_alone_returns_failure(self):
        result, _, _, _ = await self.episode([
            '{"name":"run_command","arguments":{"command":"copy"}}',
            '{"name":"submit","arguments":{}}',
        ], report={"correct": True, "eligible": False, "baseline_ms": 1, "latency_ms": 1}, max_turns=2)
        self.assertEqual(result.reward, -1)
        self.assertNotIn('tirx_best', result.metadata)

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
        # The notice says how much the observation was and how to read the rest.
        total = len(Tokenizer().encode("\n[tool observation]\n" + json.dumps(result.metadata['tirx_events'][0]['observation'])
                                       + "\n[next assistant JSON action]\n", add_special_tokens=False))
        self.assertIn(f"truncated: {total} tokens, over the 256-token cap", Tokenizer().decode(requests[1]))

    async def test_a_cut_command_output_says_how_much_and_how_to_read_on(self):
        # v12c: 163 commands printed more than the sandbox's 16,000-byte capture (e.g. cat of the
        # tirx-lite README) and showed only truncated: true.
        class CutEnvironment(Environment):
            def __init__(self, sized):
                super().__init__()
                self.sized = sized

            async def run(self, command):
                await super().run(command)
                self.last_run = {'cpu_seconds': .1, 'time_limit_seconds': 220}
                if self.sized:
                    self.last_run.update(output_bytes=26093, output_limit_bytes=16000)
                return {'exit_code': 0, 'timed_out': False, 'truncated': True, 'output': 'line\n' * 10}
        actions = ['{"name":"run_command","arguments":{"command":"cat README.md"}}', '{"name":"submit","arguments":{}}']
        result, _, _, _ = await self.episode(list(actions), environment=CutEnvironment(True))
        output = result.metadata['tirx_events'][0]['observation']['output']
        self.assertTrue(output.startswith('line\n' * 10))
        self.assertIn('the command printed 26093 bytes and the sandbox kept only the first 16000 bytes', output)
        self.assertIn("sed -n '1,100p' FILE", output)
        result, _, _, _ = await self.episode(list(actions), environment=CutEnvironment(False))
        self.assertIn('printed more than the sandbox keeps',
                      result.metadata['tirx_events'][0]['observation']['output'])

    async def test_a_cut_output_on_an_uncut_turn_keeps_the_template_frame(self):
        # 699e89b5 named the byte-cap note `cut`, the turn's own flag, so the observation after a
        # cut output got an extra turn_closer. An uncut turn's observation is exactly the frame:
        # with the byte cap, and with the token cap.
        frame = lambda obs: '<user>' + json.dumps(obs) + '</user><assistant>'

        class CutEnvironment(Environment):
            def __init__(self, output, truncated):
                super().__init__()
                self.output, self.truncated = output, truncated

            async def run(self, command):
                await super().run(command)
                self.last_run = {'cpu_seconds': .1, 'time_limit_seconds': 220}
                if self.truncated:
                    self.last_run.update(output_bytes=26093, output_limit_bytes=16000)
                return {'exit_code': 0, 'timed_out': False, 'truncated': self.truncated, 'output': self.output}
        actions = ['{"name":"run_command","arguments":{"command":"cat README.md"}}', '{"name":"submit","arguments":{}}']
        for output, truncated, cap in (('line\n' * 10, True, 4096), ('x' * 3000, False, 512)):
            with self.subTest(truncated=truncated, cap=cap):
                result, _, generated, requests = await self.episode(
                    list(actions), environment=CutEnvironment(output, truncated), turn_closer='<END>',
                    format_observation=frame, max_observation_tokens=cap)
                event = result.metadata['tirx_events'][0]
                self.assertNotIn('turn_cut', event)
                turn = len(Tokenizer().encode(actions[0]))
                appended = Tokenizer().decode(requests[1][len(requests[0]) + turn:])
                self.assertNotIn('<END>', appended)
                if truncated:
                    self.assertEqual(appended, frame(event['observation']))
                else:
                    self.assertTrue(event['observation_truncated'])
                    self.assertTrue(appended.startswith('<user>{"warning": "Observation truncated'))
                    self.assertTrue(appended.endswith('</user><assistant>'))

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

    def cpu_environment(self, exit_code, cpu_seconds, timed_out=False):
        class LimitedEnvironment(Environment):
            # The Enroot sandbox's report of the last run (enroot_environment.EnrootEnvironment.last_run).
            async def run(self, command):
                await super().run(command)
                self.last_run = {'cpu_seconds': cpu_seconds, 'time_limit_seconds': 220}
                return {'exit_code': exit_code, 'timed_out': timed_out, 'truncated': False, 'output': 'Killed\n'}
        return LimitedEnvironment()

    async def test_a_command_killed_at_the_cpu_time_limit_is_noted(self):
        # claude-grouped_fp8_gemm-1: harness_check killed (137) by the sandbox's 220 s RLIMIT_CPU.
        note = ("A process of this command reached the sandbox's per-process CPU-time limit of 220 s (the CPU "
                "time of all its threads) and was killed; the output shows only what it printed before then.")
        actions = ['{"name":"run_command","arguments":{"command":"python harness_check.py probe"}}',
                   '{"name":"submit","arguments":{}}']
        # v12c (episode_messages v10): a harness_check killed at 180.1 of 180 s printed nothing and got no
        # note; every version now names the limit.
        for exit_code, messages in ((137, 'v11'), (-9, 'v11'), (152, 'v10'), (-24, 'v10'), (137, 'v10')):
            result, _, _, _ = await self.episode(list(actions), environment=self.cpu_environment(exit_code, 220.4),
                                                 episode_messages=messages)
            event = result.metadata['tirx_events'][0]
            self.assertEqual(event['observation']['note'], note)
            self.assertEqual(event['command_cpu'], {'cpu_seconds': 220.4, 'time_limit_seconds': 220})
            self.assertLess(event['command_seconds'], 60)
        # A kill with little CPU time, or another exit, keeps the bare result.
        for exit_code, cpu, messages in ((137, 30., 'v10'), (137, 30., 'v11'), (1, 220.4, 'v11')):
            result, _, _, _ = await self.episode(list(actions), environment=self.cpu_environment(exit_code, cpu),
                                                 episode_messages=messages)
            self.assertEqual(result.metadata['tirx_events'][0]['observation'],
                             {'exit_code': exit_code, 'timed_out': False, 'truncated': False, 'output': 'Killed\n'})
        # A backend without CPU accounting (Docker) gets no note.
        result, _, _, _ = await self.episode(list(actions), environment=Environment(), episode_messages='v11')
        self.assertNotIn('note', result.metadata['tirx_events'][0]['observation'])

    async def test_a_command_the_memory_limit_killed_is_noted(self):
        # v12c probes: harness_check probe killed by the sandbox's memory limit printed nothing (exit
        # 137). The worker's OOM-kill count names the cause, whatever the exit status (a pipe's last
        # command hides it) and the episode_messages version.
        class MemoryKilledEnvironment(Environment):
            def __init__(self, exit_code, oom_kills):
                super().__init__()
                self.exit_code, self.oom_kills = exit_code, oom_kills

            async def run(self, command):
                await super().run(command)
                self.last_run = {'cpu_seconds': 12.5, 'time_limit_seconds': 220}
                if self.oom_kills is not None:
                    self.last_run.update(oom_kills=self.oom_kills, memory_limit_bytes=16 * 1024**3)
                return {'exit_code': self.exit_code, 'timed_out': False, 'truncated': False, 'output': ''}
        note = ("A process of this command was killed because the sandbox ran out of memory (its limit is 16 GiB); "
                "the output shows only what it printed before then. Only this command and the files under /workspace "
                "use this memory; the same command will need as much again.")
        actions = ['{"name":"run_command","arguments":{"command":"python harness_check.py probe | tail"}}',
                   '{"name":"submit","arguments":{}}']
        for exit_code, messages in ((137, 'v10'), (0, 'v10'), (-9, 'v11')):
            result, _, _, _ = await self.episode(list(actions), environment=MemoryKilledEnvironment(exit_code, 1),
                                                 episode_messages=messages)
            self.assertEqual(result.metadata['tirx_events'][0]['observation']['note'], note)
        # No OOM kill counted, or a worker that does not count them: no note.
        for oom_kills in (0, None):
            result, _, _, _ = await self.episode(list(actions), environment=MemoryKilledEnvironment(137, oom_kills))
            self.assertNotIn('note', result.metadata['tirx_events'][0]['observation'])

    async def test_a_silent_command_says_how_long_it_ran_and_what_ended_with_it(self):
        class Ran(Environment):
            def __init__(self, output, timed_out=False, **used):
                super().__init__()
                self.output, self.timed_out, self.used = output, timed_out, used

            async def run(self, command):
                await super().run(command)
                self.last_run = {'cpu_seconds': .1, 'time_limit_seconds': 900, **self.used}
                return {'exit_code': 0, 'timed_out': self.timed_out, 'truncated': False, 'output': self.output}
        silent = 'The command ran for 600 s and printed nothing.'
        one = '[1 background process was stopped when this command ended]'
        two = '[2 background processes were stopped when this command ended]'
        for environment, note in ((Ran('', wall_seconds=600.1), silent), (Ran(' \n', wall_seconds=600.1), silent),
                                  (Ran('', wall_seconds=9.9), None), (Ran('a', wall_seconds=600.1), None), (Ran(''), None),
                                  (Ran('a', wall_seconds=.1, ended_processes=1), one),
                                  (Ran('a', wall_seconds=.1, ended_processes=0), None),
                                  (Ran('', wall_seconds=600.1, ended_processes=2), two + ' ' + silent)):
            with self.subTest(note=note, output=environment.output):
                result, _, _, _ = await self.episode(['{"name":"run_command","arguments":{"command":"python a.py | tail"}}',
                                                      '{"name":"submit","arguments":{}}'], environment=environment)
                self.assertEqual(result.metadata['tirx_events'][0]['observation'].get('note'), note)
        result, _, _, _ = await self.episode(['{"name":"run_command","arguments":{"command":"python a.py"}}',
                                              '{"name":"submit","arguments":{}}'],
                                             environment=Ran('', timed_out=True, wall_seconds=900.2))
        note = result.metadata['tirx_events'][0]['observation']['note']
        self.assertIn('time limit of 900 s', note)
        self.assertNotIn('printed nothing', note)

    async def test_the_worker_count_of_cpu_time_limit_kills_decides_the_note(self):
        # v12e: 106 harness_check runs killed at RLIMIT_CPU behind `; echo exit=$?` (exit 0) got no note,
        # since the note keyed on the exit status. The worker's count names the kill whatever the status;
        # with the count present, a 137 the count does not confirm gets no CPU-time note.
        class Counted(Environment):
            def __init__(self, exit_code, kills, timed_out=False, oom_kills=0):
                super().__init__()
                self.result = (exit_code, kills, timed_out, oom_kills)

            async def run(self, command):
                await super().run(command)
                exit_code, kills, timed_out, oom_kills = self.result
                self.last_run = {'cpu_seconds': 230., 'time_limit_seconds': 220, 'cpu_limit_kills': kills,
                                 'oom_kills': oom_kills, 'memory_limit_bytes': 16 * 1024**3}
                return {'exit_code': exit_code, 'timed_out': timed_out, 'truncated': False, 'output': 'exit=137\n'}
        cpu = ("A process of this command reached the sandbox's per-process CPU-time limit of 220 s (the CPU "
               "time of all its threads) and was killed; the output shows only what it printed before then.")
        memory = ("A process of this command was killed because the sandbox ran out of memory (its limit is 16 GiB); "
                  "the output shows only what it printed before then. Only this command and the files under /workspace "
                "use this memory; the same command will need as much again.")
        actions = ['{"name":"run_command","arguments":{"command":"python harness_check.py probe; echo exit=$?"}}',
                   '{"name":"submit","arguments":{}}']
        for exit_code, kills, oom_kills, note in ((0, 1, 0, cpu), (1, 2, 0, cpu), (137, 0, 0, None),
                                                  (0, 0, 1, memory), (0, 1, 1, cpu + ' ' + memory)):
            with self.subTest(exit_code=exit_code, kills=kills, oom_kills=oom_kills):
                result, _, _, _ = await self.episode(list(actions), environment=Counted(exit_code, kills, oom_kills=oom_kills))
                self.assertEqual(result.metadata['tirx_events'][0]['observation'].get('note'), note)

    async def test_the_cpu_time_note_names_the_limit_the_worker_set(self):
        # The worker sets a command's RLIMIT_CPU to its wall-clock limit on every allotted CPU (4 x 220 s).
        class Scaled(Environment):
            def __init__(self, exit_code, cpu_seconds):
                super().__init__()
                self.result = exit_code, cpu_seconds

            async def run(self, command):
                await super().run(command)
                self.last_run = {'cpu_seconds': self.result[1], 'time_limit_seconds': 220, 'cpu_time_limit_seconds': 880}
                return {'exit_code': self.result[0], 'timed_out': False, 'truncated': False, 'output': ''}
        actions = ['{"name":"run_command","arguments":{"command":"python harness_check.py probe"}}',
                   '{"name":"submit","arguments":{}}']
        # 230 s of CPU in under 220 s of wall time no longer reaches the limit; 880 s does, and is named.
        result, _, _, _ = await self.episode(list(actions), environment=Scaled(0, 230.))
        self.assertNotIn('note', result.metadata['tirx_events'][0]['observation'])
        result, _, _, _ = await self.episode(list(actions), environment=Scaled(137, 880.2))
        self.assertIn('per-process CPU-time limit of 880 s', result.metadata['tirx_events'][0]['observation']['note'])

    async def test_a_timeout_is_never_reported_as_memory_or_cpu_time(self):
        # v12d/v12e: the real exit-137 results were the sandbox's wall-clock limit (worker kill, no OOM count).
        actions = ['{"name":"run_command","arguments":{"command":"sleep 999 | cat"}}', '{"name":"submit","arguments":{}}']
        result, _, _, _ = await self.episode(list(actions), environment=self.cpu_environment(-9, 300., True),
                                             episode_messages='v11')
        note = result.metadata['tirx_events'][0]['observation']['note']
        self.assertTrue(note.startswith("The command reached the sandbox's per-command time limit of 220 s"))
        self.assertNotIn('memory', note)
        self.assertNotIn('CPU-time', note)

    async def test_timeout_note_names_the_limit(self):
        actions = ['{"name":"run_command","arguments":{"command":"racecheck kernel.py"}}',
                   '{"name":"submit","arguments":{}}']
        result, _, _, _ = await self.episode(list(actions), environment=self.cpu_environment(-9, 300., True),
                                             episode_messages='v11')
        sized = ("The command reached the sandbox's per-command time limit of 220 s (wall clock) and was "
                 "stopped; the output shows only what it printed before then. A check that was still running "
                 "was stopped by this limit and gave no verdict on the kernel. A longer timeout inside the "
                 "command does not extend this limit.")
        self.assertEqual(result.metadata['tirx_events'][0]['observation']['note'], sized)
        # Every version names the limit the sandbox reports (v10 left it out until 2026-12-11).
        result, _, _, _ = await self.episode(list(actions), environment=self.cpu_environment(-9, 300., True))
        self.assertEqual(result.metadata['tirx_events'][0]['observation']['note'], sized)

    async def test_timeout_note_says_gpu_tool_waits_do_not_count(self):
        # r ep7 t119: a model that read the 220 s note wrapped run_kernel in `timeout 570`, which stopped it
        # while it waited for a GPU. With the GPU tools, the note says that wait is not counted.
        actions = ['{"name":"run_command","arguments":{"command":"racecheck kernel.py"}}',
                   '{"name":"submit","arguments":{}}']
        environment = self.cpu_environment(-9, 300., True)
        environment.gpu_tools = True
        result, _, _, _ = await self.episode(list(actions), environment=environment)
        self.assertEqual(result.metadata['tirx_events'][0]['observation']['note'],
                         "The command reached the sandbox's per-command time limit of 220 s (wall clock) and was "
                         "stopped; the output shows only what it printed before then. A check that was still running "
                         "was stopped by this limit and gave no verdict on the kernel. A longer timeout inside the "
                         "command does not extend this limit. Time the GPU tools in /workspace/.tirx spend waiting "
                         "for or running on the GPU does not count toward this limit.")

    def test_a_stopped_check_is_named_with_its_unfinished_step(self):
        from .core import unfinished_check
        first = 'probe: running dump (1 of 4); finished steps are saved in /workspace/probe-report.json\nprobe: the kernel is loaded\n'
        race = 'probe: dump passed; running racecheck (2 of 4)\nprobe: racecheck passed; running synccheck (3 of 4)\n'
        ended = ('probe did not finish: it was stopped by SIGTERM (what `timeout` sends) while synccheck was running; result in '
                 '/workspace/probe-report.json\n')
        said = ' probe did not finish: synccheck was running when the command was stopped.'
        check = 'python /opt/harness_check.py probe kernel.py'
        one = f'cd /workspace && {check} 2>&1 | tail -3'                                             # episode 11
        two = f'cd /workspace && timeout 600 {check} | python -c "import json; f(1)" || {one}'      # episode 3
        heredoc = f"cat > k.py <<'EOF'\nit's (\nEOF\n{check}"
        loading = 'racecheck: loading the kernel\n'
        for command, output, note in (
                (one, first + race, said), (two, first + race + ended + first + race, said), (heredoc, first + race, said),
                (one, first, said.replace('synccheck', 'dump')), (one, first + race + ended, ''), (one, '', ''), (one, None, ''),
                (one, first + race + 'probe finished: passed; result in /workspace/probe-report.json\n', ''),
                (one, loading, ' racecheck did not finish: the kernel was still loading when the command was stopped.'),
                (one, loading + 'racecheck: the kernel is loaded; running racecheck\n',
                 ' racecheck did not finish: racecheck was running when the command was stopped.'),
                (one, 'a probe is running racecheck\n', ''),
                # Not certain: a check that left no closing line, and something else (or another check) that ran until the limit.
                (f'{check}; python slow.py', first + race, ''), (f'{check}\npython slow.py', first + race, ''),
                (f'{check} & sleep 1000', first + race, ''), (f'{check} &', first + race, ''), (f'{check} | python slow.py', first + race, ''),
                (f'{check}; {check}', first + race, ''), (f'{check}; {check}', first + race + first, ''),
                (f'{check}; python /opt/harness_check.py racecheck k.py', first + race + loading, ''),
                (f'for k in a b; do {check}; done', first + race, ''), (f'X=$({check})', first + race, ''), (f'({check})', first + race, '')):
            with self.subTest(command=command, output=output):
                self.assertEqual(unfinished_check(command, output), note)

    async def test_timeout_note_names_the_check_that_was_running(self):
        class TimedOutEnvironment(Environment):
            async def run(self, command):
                await super().run(command)
                return {'exit_code': -9, 'timed_out': True, 'truncated': False,
                        'output': 'probe: running dump (1 of 4); finished steps are saved in /workspace/probe-report.json\n'}
        actions = ['{"name":"run_command","arguments":{"command":"python /opt/harness_check.py probe kernel.py"}}', '{"name":"submit","arguments":{}}']
        result, _, _, _ = await self.episode(list(actions), environment=TimedOutEnvironment())
        self.assertTrue(result.metadata['tirx_events'][0]['observation']['note'].endswith(
            'does not extend this limit. probe did not finish: dump was running when the command was stopped.'))

    async def test_timeout_note_without_a_reported_limit(self):
        class TimedOutEnvironment(Environment):
            async def run(self, command):
                await super().run(command)
                return {'exit_code': -9, 'timed_out': True, 'truncated': False, 'output': ''}
        actions = ['{"name":"run_command","arguments":{"command":"timeout 900 racecheck kernel.py"}}',
                   '{"name":"submit","arguments":{}}']
        result, _, _, _ = await self.episode(list(actions), environment=TimedOutEnvironment())
        self.assertEqual(result.metadata['tirx_events'][0]['observation']['note'],
                         "The command reached the sandbox's per-command time limit and was stopped; the output "
                         "shows only what it printed before then. A check that was still running was stopped by "
                         "this limit and gave no verdict on the kernel. A longer timeout inside the command does not "
                         "extend this limit.")

    def test_cpu_limit_kill_needs_a_kill_signal_and_the_limit_in_cpu_time(self):
        from .core import cpu_limit_kill
        self.assertTrue(cpu_limit_kill(137, False, 220.0, 220))
        self.assertTrue(cpu_limit_kill(-24, False, 209.5, 220))
        self.assertFalse(cpu_limit_kill(137, True, 300.0, 220))  # the wall-clock limit
        self.assertFalse(cpu_limit_kill(137, False, 200.0, 220))  # e.g. the memory limit
        self.assertFalse(cpu_limit_kill(139, False, 300.0, 220))  # a crash
        self.assertFalse(cpu_limit_kill(137, False, None, 220))
        self.assertFalse(cpu_limit_kill(137, False, 300.0, None))

    def probe_environment(self, probe_results):
        """A sandbox whose commands write their text to kernel.py; the probe command returns the next
        of probe_results (a sandbox result) and changes nothing."""
        from .core import KERNEL_PROBE_COMMAND

        class ProbedEnvironment(Environment):
            probes = []

            async def run(self, command):
                if command == KERNEL_PROBE_COMMAND:
                    self.probes.append(command)
                    return probe_results.pop(0)
                self.commands.append(command)
                if command.startswith('write '):
                    self.source = command.removeprefix('write ')
                return {'exit_code': 0, 'timed_out': False, 'truncated': False, 'output': ''}
        return ProbedEnvironment()

    @staticmethod
    def probe_output(result, **extra):
        return {'exit_code': 0, 'timed_out': False, 'truncated': False,
                'output': 'warning text\nkernel-probe ' + json.dumps(result) + '\n', **extra}

    async def test_kernel_probe_reports_the_contract_and_trace_stages_on_a_kernel_change(self):
        from .core import KERNEL_PROBE_COMMAND
        failed = {'status': 'failed', 'stage': 'source_contract', 'failure_kind': 'source_contract',
                  'error': 'line 9: `NKB = K // BK`: module-level assignments must be literal constants\nmore'}
        traced = {'status': 'failed', 'stage': 'trace_error', 'failure_kind': 'trace_error',
                  'error': "line 10: `t[0] = 1`: 'Var' object does not support item assignment\nRule: ..."}
        env = self.probe_environment([self.probe_output(failed), self.probe_output(traced),
                                      self.probe_output({'status': 'passed'})])
        actions = ['{"name":"run_command","arguments":{"command":"write a"}}',
                   '{"name":"run_command","arguments":{"command":"ls"}}',  # kernel.py unchanged
                   '{"name":"run_command","arguments":{"command":"write a"}}',  # same bytes
                   '{"name":"run_command","arguments":{"command":"write b"}}',
                   '{"name":"run_command","arguments":{"command":"write c"}}',
                   '{"name":"submit","arguments":{}}']
        result, _, _, requests = await self.episode(actions, environment=env, kernel_probe=True, max_turns=6)
        shown = [e['observation'].get('kernel_probe') for e in result.metadata['tirx_events'][:5]]
        self.assertEqual(shown, [
            'kernel.py changed: the source_contract stage of harness_check probe failed: line 9: `NKB = K // BK`: '
            'module-level assignments must be literal constants',
            None, None,
            "kernel.py changed: the trace stage of harness_check probe failed: line 10: `t[0] = 1`: 'Var' object "
            'does not support item assignment',
            'kernel.py changed: the source_contract and trace stages of harness_check probe passed.'])
        self.assertEqual(len(env.probes), 3)
        self.assertEqual(env.commands, ['write a', 'ls', 'write a', 'write b', 'write c'])
        self.assertEqual(result.metadata['tirx_events'][0]['kernel_probe'], failed)
        self.assertIn('module-level assignments must be literal constants', bytes(requests[1]).decode())
        # The probe is not a model turn and no candidate.
        self.assertEqual(len(result.metadata['tirx_events']), 6)
        self.assertEqual(result.metadata['tirx_candidates'], [])
        self.assertIn("harness_check as h", KERNEL_PROBE_COMMAND)
        self.assertTrue(KERNEL_PROBE_COMMAND.startswith('timeout -k 2 60 python -I -B -c '))

    async def test_kernel_probe_is_off_by_default(self):
        env = self.probe_environment([])
        result, _, _, _ = await self.episode(['{"name":"run_command","arguments":{"command":"write a"}}',
                                              '{"name":"submit","arguments":{}}'], environment=env)
        self.assertEqual(env.probes, [])
        self.assertNotIn('kernel_probe', result.metadata['tirx_events'][0]['observation'])

    async def test_kernel_probe_that_does_not_complete_says_only_that(self):
        incomplete = 'kernel.py changed: the source_contract and trace stages of harness_check probe did not complete.'
        for probe in ({'exit_code': 124, 'timed_out': False, 'truncated': False, 'output': ''},
                      {'exit_code': -9, 'timed_out': True, 'truncated': False, 'output': ''},
                      {'exit_code': 1, 'timed_out': False, 'truncated': False, 'output': 'kernel-probe {broken'},
                      self.probe_output({'status': 'failed', 'stage': 'checker_execution', 'error': 'x'}),
                      self.probe_output({'status': 'failed', 'stage': 'source_contract', 'error': ''})):
            env = self.probe_environment([probe])
            result, _, _, _ = await self.episode(['{"name":"run_command","arguments":{"command":"write a"}}',
                                                  '{"name":"submit","arguments":{}}'], environment=env, kernel_probe=True)
            self.assertEqual(result.metadata['tirx_events'][0]['observation']['kernel_probe'], incomplete)

    async def test_kernel_probe_follows_edit_file(self):
        class EditEnvironment(Environment):
            probes = []

            async def run(self, command):
                from .core import KERNEL_PROBE_COMMAND
                if command == KERNEL_PROBE_COMMAND:
                    self.probes.append(command)
                    return CoreTests.probe_output({'status': 'passed'})
                self.source = 'edited'
                return {'exit_code': 0, 'timed_out': False, 'truncated': False,
                        'output': json.dumps({'ok': True, 'message': 'Replaced 1 occurrence.'})}
        env = EditEnvironment()
        result, _, _, _ = await self.episode(['{"name":"edit_file","arguments":{"path":"/workspace/kernel.py",'
                                              '"old_string":"a","new_string":"b"}}', '{"name":"submit","arguments":{}}'],
                                             environment=env, kernel_probe=True, edit_tool=True)
        self.assertEqual(len(env.probes), 1)
        self.assertEqual(result.metadata['tirx_events'][0]['observation']['kernel_probe'],
                         'kernel.py changed: the source_contract and trace stages of harness_check probe passed.')

    def test_schema_and_reward_validation(self):
        for text in ('[]', '{"name":"delete","arguments":{}}', '{"name":"run_command","arguments":{}}'):
            with self.assertRaises(ValueError):
                parse_action(text)
        with self.assertRaises(ValueError):
            compute_reward({"correct": True, "baseline_ms": 1, "latency_ms": 0})
        check_report({"correct": True, "latency_ms": 1.})  # an evaluation times no baseline
        for wrong in ({"correct": True, "latency_ms": 0}, {"correct": True, "latency_ms": 1, "baseline_ms": 0},
                      {"correct": 1, "latency_ms": 1}, {"correct": False, "eligible": None}):
            with self.assertRaises(ValueError):
                check_report(wrong)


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
                       instruction_text='Use tools. ' + 'Keep the kernel correct. ' * 9, compaction=checkpoint, max_generated_tokens=100000)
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

    async def test_report_windows_states_the_cap_and_counts_compactions_left(self):
        result = await self.run_phase(Sample(), [self.command(n) for n in range(12)],
            [('First checkpoint.', 'stop'), ('Second checkpoint.', 'stop')],
            Checkpoint(.5, tail_tokens=0, report_windows=True), max_turns=12,
            include_progress=True, low_context_tokens=4900)
        text = self.tokenizer.decode(result.tokens)
        self.assertIn('at most 2 times per episode', text)
        progress = [e['observation']['episode_progress'] for e in result.metadata['tirx_events']]
        left = [p['compactions_remaining'] for p in progress]
        self.assertEqual(left[0], 2)
        self.assertEqual(left[-1], 0)
        self.assertEqual(left, sorted(left, reverse=True))
        # The low-context warning waits until no compaction is left.
        self.assertTrue(all('context_warning' not in p for p in progress if p['compactions_remaining']))
        self.assertTrue(any('context_warning' in p for p in progress if not p['compactions_remaining']))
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
        notice = {'episode_progress': {'turns_remaining': 1, 'context_tokens_remaining': 1000},
                  'tool_result': {'candidate': 1, 'status': 'passed', 'latency_ms': 1.,
                                    'best': {'candidate': 1, 'latency_ms': 1.}}}
        window = len(sample.tokens) + len(qwen_observation(notice))
        result = await self.run_phase(sample, [self.command(9)], [('Optimization checkpoint.', 'stop')],
                                      checkpoint, max_turns=1, continuation_observation=notice)
        self.assert_exact(result)
        return result, checkpoint, window, notice

    async def optimization_without_acquisition_compaction(self, **options):
        sample = Sample()
        checkpoint = Checkpoint(.5, tail_tokens=0)
        await self.run_phase(sample, [self.command(n) for n in range(2)] + [tool_call('evaluate')], [],
                             checkpoint, max_turns=10, stop_on_correct=True)
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        self.assertEqual(checkpoint.attempts, 0)
        archived = list(sample.tokens)
        notice = {'episode_progress': {'turns_remaining': 1, 'context_tokens_remaining': 1000},
                  'tool_result': {'candidate': 1, 'status': 'passed', 'latency_ms': 1.,
                                    'best': {'candidate': 1, 'latency_ms': 1.}}}
        self.assertLess(len(sample.tokens) + len(qwen_observation(notice)), .5 * 5000)
        result = await self.run_phase(sample, [self.command(9)], [('Optimization checkpoint.', 'stop')],
                                      checkpoint, max_turns=1, continuation_observation=notice, **options)
        self.assert_exact(result)
        return result, checkpoint, archived

    async def test_first_correct_compaction_summarizes_by_default(self):
        result, checkpoint, _ = await self.optimization_without_acquisition_compaction()
        self.assertEqual(checkpoint.attempts, 1)
        self.assertEqual([s['kind'] for s in result.metadata['tirx_closed_segments']], ['execution', 'summary'])
        prompt = self.tokenizer.decode(result.tokens[:len(result.tokens) - result.response_length])
        self.assertIn('Optimization checkpoint.', prompt)

    async def test_first_correct_compaction_off_keeps_the_full_history(self):
        result, checkpoint, archived = await self.optimization_without_acquisition_compaction(
            first_correct_compaction=False)
        self.assertEqual(checkpoint.attempts, 0)
        self.assertEqual(result.metadata.get('tirx_closed_segments', []), [])
        # One context from the prompt on: the acquisition turns, the passing evaluate and the notice.
        self.assertEqual(result.tokens[:len(archived)], archived)
        text = self.tokenizer.decode(result.tokens)
        self.assertIn('step 0', text)
        self.assertNotIn('Optimization checkpoint.', text)
        # The acquisition exchanges still entered the tail for a later compaction at the trigger.
        self.assertTrue(checkpoint.tail)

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
        self.assertEqual(checkpoint.verified, {'candidate': 1, 'latency_ms': 1.})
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
        request, resumed = await self.compacted_once(Checkpoint(.5, max_compactions=1))
        self.assertTrue(request.endswith('<|im_start|>user\n' + prompt_text(PROMPT) + '<|im_end|>\n<|im_start|>assistant\n'))
        # v2 repeats the task prompt as the objective of the resume message.
        self.assertIn('\nVerified incumbent from tool feedback: null\nCurrent objective: Write a kernel.<|im_end|>', resumed)
        self.assertEqual(resumed.count('Write a kernel.'), 2)

    async def test_v3_request_and_resume_keep_the_task_prompt_once(self):
        request, resumed = await self.compacted_once(Checkpoint(.5, max_compactions=1, prompt='v3'))
        v3 = prompt_text(VERSIONS['v3'])
        self.assertTrue(request.endswith('<|im_start|>user\n' + v3 + '<|im_end|>\n<|im_start|>assistant\n'))
        self.assertNotIn(prompt_text(PROMPT), request)
        self.assertIn('Continuation note from this episode:\n1. Next action\n- evaluate kernel.py\n'
                      'Verified incumbent from tool feedback: null<|im_end|>', resumed)
        self.assertNotIn('Current objective', resumed)
        self.assertEqual(resumed.count('Write a kernel.'), 1)
        self.assertTrue(resumed.startswith('<|im_start|>system\nUse tools.'))

    async def test_v3_second_segment_resume_has_the_verified_incumbent_and_no_objective(self):
        result, checkpoint, _, notice = await self.optimization_after_acquisition_compaction(('x' * 100, 'length'), 'v3')
        self.assertEqual(checkpoint.attempts, 2)
        prompt = self.tokenizer.decode(result.tokens[:len(result.tokens) - result.response_length])
        self.assertIn('Optimization checkpoint.\nVerified incumbent from tool feedback: '
                      + json.dumps({'candidate': 1, 'latency_ms': 1.}) + '<|im_end|>', prompt)
        self.assertNotIn('Current objective', prompt)
        self.assertEqual(prompt.count('Write a kernel.'), 1)
        self.assertTrue(prompt.endswith(qwen_observation(notice)))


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

    async def test_drop_cut_turns_closes_the_cut_turn_and_keeps_its_head(self):
        result = await self.no_action_turn_phase(('cut', 'thinking ' * 600), max_turn_tokens=1400,
                                                 drop_cut_turns=True, cut_turn_keep_tokens=40)
        events = result.metadata['tirx_events']
        self.assertTrue(events[3].get('turn_cut'))
        self.assertEqual(events[3]['cut_dropped_tokens'], 1400 - 40)
        segments = result.metadata['tirx_closed_segments']
        # The first closed context ends with the whole cut turn, trained as sampled.
        self.assertEqual(segments[0]['kind'], 'execution')
        closed = self.tokenizer.decode(segments[0]['tokens'])
        self.assertTrue(closed.endswith('think'))
        self.assertIn('thinking ' * 100, closed)
        # Later contexts carry only the head, then the observation reporting the cut.
        later = ''.join(self.tokenizer.decode(s['tokens']) for s in segments[1:]) + self.tokenizer.decode(result.tokens)
        self.assertNotIn('thinking ' * 20, later)
        self.assertIn('1400-token generation limit', later)
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assert_exact(result)

    async def test_cut_turn_keep_tail_keeps_the_opener_and_the_end_of_the_cut_turn(self):
        body = '<think>' + 'early ' * 100 + 'decision B ' * 100
        result = await self.no_action_turn_phase(('cut', body), max_turn_tokens=1400, drop_cut_turns=True,
                                                 cut_turn_keep='tail', cut_turn_keep_tokens=60)
        event = result.metadata['tirx_events'][3]
        self.assertTrue(event.get('turn_cut'))
        self.assertEqual(event['cut_kept'], 'tail')
        segments = result.metadata['tirx_closed_segments']
        # The cut turn is still trained whole, as sampled.
        self.assertIn('early ' * 100, self.tokenizer.decode(segments[0]['tokens']))
        later = ''.join(self.tokenizer.decode(s['tokens']) for s in segments[1:]) + self.tokenizer.decode(result.tokens)
        self.assertNotIn('early ', later)
        self.assertIn('<think>' + CUT_TURN_ELIDED, later)
        self.assertIn('decision B ' * 5, later)
        self.assertIn("kept only the end of the turn's text", later)
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assert_exact(result)

    async def test_cut_turn_keep_tail_needs_drop_cut_turns(self):
        with self.assertRaises(ValueError):
            await self.no_action_turn_phase(('cut', 'x ' * 600), max_turn_tokens=1400, cut_turn_keep='tail')

    async def test_turn_without_action_below_the_trigger_does_not_compact(self):
        result = await self.no_action_turn_phase(('cut', 'thinking ' * 600), max_turn_tokens=1400)
        self.assertTrue(result.metadata['tirx_events'][3].get('turn_cut'))
        # The window passes the trigger only with the next tool exchange, which compacts as before.
        segments = result.metadata['tirx_closed_segments']
        self.assertEqual([s['kind'] for s in segments], ['execution', 'summary'])
        self.assertIn('after yyy', self.tokenizer.decode(segments[0]['tokens']))
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')
        self.assert_exact(result)


class CompactionTriggerTests(unittest.TestCase):
    def test_trigger_leaves_room_for_a_whole_turn(self):
        # min(0.8 x context, context - turn cap): a 6144-token cap keeps the 0.8 trigger of every
        # existing config; a 12288-token cap compacts at 20480 so a turn still fits in 32768.
        self.assertEqual(Checkpoint(turn_tokens=6144).trigger(32768), .8 * 32768)
        self.assertEqual(Checkpoint(turn_tokens=12288).trigger(32768), 20480)
        self.assertEqual(Checkpoint().trigger(32768), .8 * 32768)
        with self.assertRaises(ValueError):
            Checkpoint(turn_tokens=0)

    def test_window_above_the_derived_trigger_compacts(self):
        async def infer(ids, budget):
            raise AssertionError('reached the summary request')
        checkpoint = Checkpoint(turn_tokens=12288)
        checkpoint.exchanges = 3
        sample = Sample()
        sample.tokens = [1] * 21000
        # Below 0.8 x 32768 but above 32768 - 12288: the exchange compacts (here, starts the summary).
        with self.assertRaises(Exception):
            asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 32768, 98304))
        quiet = Checkpoint(turn_tokens=6144)
        quiet.exchanges = 3
        asyncio.run(quiet.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 32768, 98304))
        self.assertEqual(quiet.attempts, 0)


class CompactionLimitTests(unittest.IsolatedAsyncioTestCase):
    """generate.compaction_limits: trigger_fraction, summary_tokens, tail_tokens and last_exchange_tokens
    as optional RL config keys; a config without them builds the Checkpoint it built before."""
    DEFAULTS = {'trigger_fraction': .8, 'summary_tokens': 2048, 'tail_tokens': 1536, 'last_exchange_tokens': 4096,
                'tail_exchanges': 4}
    SUMMARY = CompactionTests.SUMMARY
    setUp = CompactionTests.setUp
    infer_from = CompactionTests.infer_from
    run_phase = CompactionTests.run_phase
    assert_exact = CompactionTests.assert_exact
    command = CompactionTests.command

    @staticmethod
    def configs():
        root = PROMPT.parents[1] / 'rl'
        return {path.name: json.loads(path.read_text()) for path in sorted(root.glob('*config.json'))}

    def test_committed_configs_build_the_default_checkpoint(self):
        from .generate import compaction_limits
        default = vars(Checkpoint(turn_tokens=6144, tail_bound=True, retry=True))
        for name, config in self.configs().items():
            if 'compaction' not in config:
                continue
            limits = compaction_limits(config)
            with self.subTest(config=name):
                if name == 'config.json':  # the default: gate6's 128K settings
                    self.assertEqual(limits, {'summary_tokens': 5120, 'trigger_fraction': .95, 'tail_tokens': 24576,
                                              'last_exchange_tokens': 12288, 'tail_exchanges': 16})
                    continue
                if name in ('v12oc-lc128-config.json', 'v12oc-lc256b-config.json'):
                    self.assertEqual(limits, {'summary_tokens': 4096, 'trigger_fraction': .95, 'tail_tokens': 24576,
                                              'last_exchange_tokens': 12288, 'tail_exchanges': 16})
                    continue
                if name.startswith(('v12-lc', 'v12g-lc', 'v12i-lc', 'v12j-lc', 'v12k-lc', 'v12k-nsight-lc', 'v12o-lc')) and not name.endswith('lc32ctl-config.json'):
                    self.assertEqual(limits, {'summary_tokens': 4096})
                    continue
                self.assertEqual(limits, {})
                self.assertEqual(vars(Checkpoint(**limits, turn_tokens=6144, tail_bound=True, retry=True)), default)
        # Stating every default builds the same Checkpoint as stating none.
        stated = compaction_limits({'compaction': True, **self.DEFAULTS})
        self.assertEqual(stated, self.DEFAULTS)
        self.assertEqual(vars(Checkpoint(**stated, turn_tokens=6144, tail_bound=True, retry=True)), default)

    async def episode(self, limits):
        from .generate import compaction_limits
        self.generated, self.summaries = [], []
        checkpoint = Checkpoint(**compaction_limits({'compaction': True, **limits}), turn_tokens=400,
                                max_compactions=2, tail_bound=True, retry=True, state=True)
        summaries = [('1. Objective\n- write the kernel\n2. Next action\n- run step %d' % n, 'stop') for n in range(8)]
        sample = Sample()
        result = await self.run_phase(sample, [self.command(n) for n in range(60)], summaries, checkpoint,
                                      max_turns=60, max_context=12000)
        self.assert_exact(result)
        return result, list(self.summaries)

    async def test_stated_defaults_run_a_byte_identical_episode(self):
        before, before_summaries = await self.episode({})
        self.assertGreaterEqual(len(before.metadata['tirx_compactions']), 2)
        after, after_summaries = await self.episode(self.DEFAULTS)
        self.assertEqual(after.tokens, before.tokens)
        self.assertEqual(after.loss_mask, before.loss_mask)
        self.assertEqual(after.rollout_log_probs, before.rollout_log_probs)
        self.assertEqual(self.untimed(after.metadata), self.untimed(before.metadata))
        self.assertEqual(after_summaries, before_summaries)

    @classmethod
    def untimed(cls, value):
        """The episode record without its wall-clock readings (elapsed_seconds and the like)."""
        if isinstance(value, dict):
            return {k: cls.untimed(v) for k, v in value.items() if not k.endswith('_seconds')}
        if isinstance(value, list):
            return [cls.untimed(v) for v in value]
        return value

    async def test_each_limit_takes_effect(self):
        windows = lambda result: [len(c['tokens']) for c in result.metadata['tirx_closed_segments']  # noqa: E731
                                  if c['kind'] == 'execution']
        resumed = lambda result: [(c['resume_tokens'], c['tail_exchanges'])  # noqa: E731
                                  for c in result.metadata['tirx_compactions']]
        before, caps = await self.episode({})
        self.assertTrue(all(w < .8 * 12000 + 400 + 512 for w in windows(before)))
        self.assertEqual(resumed(before), [(2699, 2)] * 2)
        self.assertTrue(all(256 < cap < 2048 for _, cap in caps))
        _, capped = await self.episode({'summary_tokens': 300})
        self.assertEqual([cap for _, cap in capped], [300, 300])
        early, raised = await self.episode({'trigger_fraction': .5, 'summary_tokens': 4096})
        self.assertTrue(all(w < .5 * 12000 + 400 + 512 for w in windows(early)))
        self.assertEqual([cap for _, cap in raised], [4096, 4096])
        tail, _ = await self.episode({'tail_tokens': 0})
        self.assertEqual(resumed(tail), [(2181, 1)] * 2)
        bounded, _ = await self.episode({'last_exchange_tokens': 100})
        self.assertEqual(resumed(bounded), [(2805, 3)] * 2)

    def test_invalid_limits_are_refused(self):
        from .generate import compaction_limits
        for config in ({'trigger_fraction': 1}, {'trigger_fraction': True}, {'summary_tokens': 0},
                       {'summary_tokens': 2048.0}, {'tail_tokens': -1}, {'last_exchange_tokens': 0}):
            with self.subTest(**config), self.assertRaises(ValueError):
                compaction_limits({'compaction': True, **config})
        with self.assertRaises(ValueError):
            compaction_limits({'compaction': False, 'summary_tokens': 4096})
        self.assertEqual(compaction_limits({'compaction': False}), {})

    def test_long_context_arms_are_the_v12e_config_plus_their_keys(self):
        configs = self.configs()
        tools = configs['v12-probe-nocut-effortmed-tools-config.json']
        control = configs['v12-lc32ctl-config.json']
        self.assertEqual(control, {**tools, 'environment_facts': False})
        lc128 = {**control, 'context_tokens': 131072, 'summary_tokens': 4096, 'episode_seconds': 3600}
        self.assertEqual(configs['v12-lc128-config.json'], lc128)
        lc128b = {**lc128, 'episode_generated_tokens': 163840, 'episode_turns': 180, 'episode_seconds': 5400}
        self.assertEqual(configs['v12-lc128b-config.json'], lc128b)
        self.assertEqual(configs['v12-lc256b-config.json'], {**lc128b, 'context_tokens': 262144})

    def test_v12g_long_context_arms_are_the_v12g_config_plus_their_keys(self):
        configs = self.configs()
        tools = configs['v12g-tools-config.json']
        self.assertEqual(configs['v12g-lc32ctl-config.json'], tools)
        lc128 = {**tools, 'context_tokens': 131072, 'summary_tokens': 4096, 'episode_seconds': 3600}
        self.assertEqual(configs['v12g-lc128-config.json'], lc128)
        lc128b = {**lc128, 'episode_generated_tokens': 163840, 'episode_turns': 180, 'episode_seconds': 5400}
        self.assertEqual(configs['v12g-lc128b-config.json'], lc128b)
        self.assertEqual(configs['v12g-lc256b-config.json'], {**lc128b, 'context_tokens': 262144})

    def test_v12i_arms_are_the_v12g_arms_plus_the_three_message_options(self):
        configs = self.configs()
        options = {'evaluate_next_step': 'v2', 'evaluate_cpu_time': True, 'summary_read_facts': True}
        for v12g, v12i in (('v12g-tools', 'v12i-tools'), ('v12g-lc128', 'v12i-lc128'),
                           ('v12g-lc256b', 'v12i-lc256b')):
            with self.subTest(arm=v12i):
                self.assertEqual(configs[f'{v12i}-config.json'], {**configs[f'{v12g}-config.json'], **options})

    def test_v12j_arms_are_v12i_lc256b_plus_the_v12j_options_less_one_fix(self):
        configs = self.configs()
        knowledge = ['api_index_literal', 'guide_factory', 'guide_layout', 'instruction_examples', 'kernel_catalog',
                     'ptx_layouts']
        on = {**configs['v12i-lc256b-config.json'], 'turn_cap_note': True, 'observation_elision': 'v12j',
              'knowledge_base': knowledge}
        self.assertEqual(configs['v12j-lc256b-config.json'], on)
        left_out = {'turncap': {'turn_cap_note': False}, 'layout': {'observation_elision': 'v10'}}
        for fix, option in (('layout', 'guide_layout'), ('factory', 'guide_factory'), ('ptxlayouts', 'ptx_layouts'),
                            ('apiindex', 'api_index_literal'), ('catalog', 'kernel_catalog'),
                            ('examples', 'instruction_examples')):
            left_out[fix] = {**left_out.get(fix, {}), 'knowledge_base': [k for k in knowledge if k != option]}
        for fix, changes in left_out.items():
            with self.subTest(fix=fix):
                self.assertEqual(configs[f'v12j-lc256b-no-{fix}-config.json'], {**on, **changes})

    def test_v12k_arm_is_the_v12i_arm_plus_the_kernel_runner(self):
        configs = self.configs()
        self.assertEqual(configs['v12k-lc256b-config.json'], {**configs['v12i-lc256b-config.json'], 'run_kernel': True})
        # v12k-nsight: the same arm on the image with the Nsight CLIs (build_nsight_layer.sh).
        self.assertEqual(configs['v12k-nsight-lc256b-config.json'],
                         {**configs['v12k-lc256b-config.json'], 'runtime_id': 'stable010-enroot-3f050f9a98a1'})

    def test_v12o_arm_is_the_v12j_arm_at_128k_plus_the_gpu_tools_and_the_model_clock(self):
        # o-lc128: every v12j option at 128K context, the GPU tools with their skill notes, the episode
        # clock that leaves shared-infrastructure waits out and no forced compaction at the first correct
        # kernel, on image v12o (checker-defects harness, Nsight CLIs). oc-lc128 adds only the compaction
        # changes (test_v12o_arm_pair_differs_only_by_the_compaction_changes).
        from .task_registry import KNOWLEDGE_BASE_OPTIONS
        configs = self.configs()
        v12o = configs['v12o-lc128-config.json']
        self.assertEqual(v12o, {**configs['v12j-lc256b-config.json'], 'runtime_id': v12o['runtime_id'],
                                'context_tokens': 131072, 'run_kernel': True,
                                'knowledge_base': sorted(KNOWLEDGE_BASE_OPTIONS), 'episode_clock': 'model',
                                'episode_wait_cap': 3, 'first_correct_compaction': False})
        self.assertNotEqual(v12o['runtime_id'], configs['v12j-lc256b-config.json']['runtime_id'])
        self.assertEqual(configs['v12oc-lc128-config.json']['runtime_id'], v12o['runtime_id'])
        # oc-lc256b: the oc arm at 256K, the same absolute compaction token counts (A-D unchanged).
        self.assertEqual(configs['v12oc-lc256b-config.json'],
                         {**configs['v12oc-lc128-config.json'], 'context_tokens': 262144})

    def test_long_context_datasets_state_their_budget(self):
        from .task_registry import task_ids, task_prompt
        root = PROMPT.parents[1] / 'rl'
        for name in ('v12-lc128', 'v12-lc128b', 'v12-lc256b', 'v12g-lc128', 'v12g-lc128b', 'v12g-lc256b',
                     'v12i-lc128', 'v12i-lc256b', 'v12k-lc256b', 'v12k-nsight-lc256b'):
            config = self.configs()[f'{name}-config.json']
            directory = root / 'data' / f"t{config['episode_turns']}-c{config['context_tokens']}"
            for task, task_id in task_ids().items():
                with self.subTest(arm=name, task=task):
                    row = json.loads((directory / f'{task}.jsonl').read_text())
                    self.assertEqual(row['metadata'], {'task': task, 'task_id': task_id})
                    self.assertEqual(row['prompt'], task_prompt(task, None, config['episode_turns'],
                                                                config['context_tokens']))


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
        self.assertEqual(Checkpoint().request(), prompt_text(PROMPT))
        self.assertEqual(Checkpoint().request(), prompt_text(PROMPT))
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


class FourCharTokenizer(Tokenizer):
    """About four characters per token, like a BPE tokenizer on English and code."""
    def encode(self, text, **_):
        return [hash(text[i:i + 4]) % 50000 for i in range(0, len(text), 4)]


class ControllerFixTests(unittest.IsolatedAsyncioTestCase):
    """compaction_repair, compaction_state, cut_turn_note and warning_forecast (all off by default)."""
    SUMMARY = 'Write a factual continuation checkpoint'

    def setUp(self):
        self.tokenizer = QwenTokenizer()
        self.generated = []
        self.summaries = []

    async def episode(self, action, summary, checkpoint, *, output='file written', **kwargs):
        """Run an episode where action(n, remaining) gives the n-th turn chunk (text, finish reason)
        and summary(n) the n-th summary request's (text, finish reason)."""
        turns, requests = [0], [0]

        async def infer(ids, remaining):
            text = self.tokenizer.decode(ids)
            if text.startswith('<|im_start|>system\n' + self.SUMMARY):
                self.summaries.append((text, remaining))
                body, reason = summary(requests[0])
                requests[0] += 1
            else:
                body, reason = action(turns[0], remaining)
                turns[0] += 1
            tokens = self.tokenizer.encode(body)[:remaining]
            self.generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.5, t, None] for t in tokens],
                                  'finish_reason': {'type': reason}, 'weight_version': '1'}}

        class Workspace(Environment):
            async def run(self, command):
                self.commands.append(command)
                if 'kernel' in command:
                    self.source = 'import tirx\n# draft\n'
                return {'exit_code': 0, 'output': output}

        async def evaluate(source, metadata):
            return {'correct': False, 'eligible': True, 'baseline_ms': 2., 'latency_ms': 1.,
                    'task_id': 'smoke', 'sha256': 'abc', 'failure_kind': 'correctness'}
        options = dict(max_context=5000, max_observation_tokens=1024, format_observation=qwen_observation,
                       tools=[{'type': 'function', 'function': {'name': 'run_command'}}],
                       instruction_text='Use tools.', compaction=checkpoint, max_generated_tokens=100000,
                       turn_closer='<|im_end|>', max_turns=20)
        result = await run_episode(SimpleNamespace(), Sample(), self.tokenizer, infer, Workspace(), evaluate,
                                   **{**options, **kwargs})
        CompactionTests.assert_exact(self, result)
        return result

    def command(self, n, size=300):
        return tool_call('run_command', command='step %d ' % n + 'x' * size)

    # Fix 1: no overflow with 12288-token turns.

    def overflow_script(self):
        """Turns of a full 12288 tokens, cut or with a tool call, and long observations; summaries that
        call a tool, come back with no complete line, or land."""
        def action(n, remaining):
            if n % 3 == 0:
                return 'w' * remaining, 'length'  # sampled to the cap in chunks: a cut turn
            call = tool_call('run_command', command='cat > /workspace/kernel.py <<EOF\n' + 'k' * 11000 + '\nEOF')
            return ('<think>' + 'r' * max(0, 12288 - len(call) - 20) + '</think>' + call), 'stop'

        def summary(n):
            return [(tool_call('run_command', command='ls'), 'stop'), ('x' * 5000, 'length'),
                    ('1. Next action\n- check kernel.py\n2. Workspace\n- kernel.py drafted', 'stop')][n % 3]
        return action, summary

    async def test_repair_never_ends_at_the_context_limit_with_12288_token_turns(self):
        action, summary = self.overflow_script()
        checkpoint = Checkpoint(turn_tokens=12288, max_compactions=60, tail_bound=True, retry=True, tail_tokens=1536)
        result = await self.episode(action, summary, checkpoint, output='o' * 30000, max_context=32768,
                                    max_observation_tokens=4096, max_turn_tokens=12288,
                                    max_generated_tokens=98304 * 4, max_turns=25, include_progress=True)
        self.assertEqual(result.metadata['tirx_termination'], 'turn_limit')
        self.assertEqual(checkpoint.trigger(32768), 32768 - 12288 - 512)
        compactions = result.metadata['tirx_compactions']
        self.assertTrue(all(c['landed'] for c in compactions))
        self.assertTrue(any(c['fallback'] for c in compactions))
        self.assertTrue(all(c['resume_tokens'] < checkpoint.trigger(32768) for c in compactions))
        # Every turn started with room for a whole turn and an observation.
        for generation in result.metadata['tirx_generations']:
            self.assertLess(generation['active_context_tokens'], 32768)
        self.assertTrue(any('observation_shortened_tokens' in e for e in result.metadata['tirx_events']))

    async def test_without_repair_the_same_script_ends_at_the_context_limit(self):
        action, summary = self.overflow_script()
        result = await self.episode(action, summary, Checkpoint(turn_tokens=12288, max_compactions=60),
                                    output='o' * 30000, max_context=32768, max_observation_tokens=4096,
                                    max_turn_tokens=12288, max_generated_tokens=98304 * 4, max_turns=25,
                                    include_progress=True)
        self.assertEqual(result.metadata['tirx_termination'], 'context_limit')
        self.assertNotIn('tirx_compactions', result.metadata)

    def test_the_kept_last_exchange_is_bounded(self):
        tokenizer = QwenTokenizer()
        assistant = tokenizer.encode('<think>' + 'r' * 6000 + '</think>' + tool_call('run_command', command='c' * 3000))
        observation = tokenizer.encode(qwen_observation({'output': 'o' * 5000}))
        bounded = bound_exchange(assistant + observation, len(assistant), 4096, tokenizer)
        text = tokenizer.decode(bounded)
        self.assertLessEqual(len(bounded), 4096)
        self.assertIn(REASONING_DROPPED, text)
        self.assertNotIn('rrrr', text)
        self.assertIn('tokens of this turn cut at compaction', text)
        # Both ends survive, so the chat framing does.
        self.assertTrue(text.startswith('<think>'))
        self.assertTrue(text.endswith('<|im_end|>\n<|im_start|>assistant\n'))
        self.assertIn('</tool_call><|im_end|>', text)
        small = assistant[:100]
        self.assertEqual(bound_exchange(small, 100, 4096, tokenizer), small)

    def test_repair_drops_the_cool_down_but_keeps_the_trigger(self):
        self.assertEqual(Checkpoint(turn_tokens=12288).trigger(32768), 20480)
        self.assertEqual(Checkpoint(turn_tokens=12288, tail_bound=True).trigger(32768), 19968)
        self.assertEqual(Checkpoint(turn_tokens=6144, tail_bound=True).trigger(32768), 32768 - 6144 - 512)
        self.assertEqual(Checkpoint(turn_tokens=12288, retry=True).trigger(32768), 20480)

    # Fix 1: summary retry and fallback.

    async def test_a_summary_that_calls_a_tool_is_retried_under_a_stricter_system_message(self):
        notes = [(tool_call('write_file', path='/workspace/kernel.py'), 'stop'),
                 ('1. Next action\n- run the probe on kernel.py', 'stop')]
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n],
                                    Checkpoint(.5, max_compactions=1, tail_bound=True, retry=True), max_turns=6)
        kinds = [(s['kind'], s.get('landed')) for s in result.metadata['tirx_closed_segments']]
        self.assertEqual(kinds, [('execution', None), ('summary', False), ('summary', True)])
        self.assertNotIn('Tools are disabled', self.summaries[0][0])
        self.assertTrue(self.summaries[1][0].startswith('<|im_start|>system\n' + RETRY_SYSTEM))
        compaction, = result.metadata['tirx_compactions']
        self.assertEqual((compaction['landed'], compaction['fallback'], compaction['summaries']), (True, False, 2))
        self.assertIn('run the probe on kernel.py', self.tokenizer.decode(result.tokens))

    async def test_two_unusable_summaries_fall_back_to_the_controller_note(self):
        notes = [(tool_call('run_command', command='ls'), 'stop'), ('\n\n', 'stop')]
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n],
                                    Checkpoint(.5, max_compactions=1, tail_bound=True, retry=True), max_turns=6)
        compaction, = result.metadata['tirx_compactions']
        self.assertTrue(compaction['landed'] and compaction['fallback'])
        self.assertEqual(compaction['problem'], 'it was empty')
        resumed = self.tokenizer.decode(result.tokens)
        self.assertIn('[Written by the controller: the summary request did not return a usable note (it was empty).', resumed)
        self.assertIn('- turn 1: run_command `step 0 ', resumed)
        self.assertIn('-> exit 0', resumed)
        # The window shrank: the old tool calls are gone except the bounded last exchange.
        self.assertNotIn('"step 1 ', resumed)

    def test_a_stopped_note_without_its_next_action_is_unusable(self):
        state = '\n- `/workspace/kernel.py`: drafted, not yet probed\n- /workspace/notes.md: the design' * 10
        for heading in ('## 1. Workspace', '1. **Workspace**', '**Workspace**', 'Workspace:'):
            with self.subTest(heading=heading):
                cut = heading + state + '\n2. Best verified result: none\n3. Attempts\n- tried cp.async (kern'
                self.assertEqual(unusable(cut, 'stop'), 'it stopped before its next action')
                # A note cut at its cap has its own path (marked or rewritten), unchanged here.
                self.assertIsNone(unusable(cut, 'length'))
        for heading in ('## 4. Next action', '4. **Next action**', '**Next action**', '4. Next:', '### Next steps',
                        '- **Next action**:', 'NEXT ACTION'):
            with self.subTest(heading=heading):
                self.assertIsNone(unusable('1. Workspace' + state + '\n' + heading + '\n- probe kernel.py', 'stop'))
        # A next action mentioned inside a line is not the section; nor does a marker count as content.
        self.assertEqual(unusable('1. Workspace' + state + ' then the next action', 'stop'),
                         'it stopped before its next action')
        self.assertEqual(unusable('1. Workspace\n- kernel.py\n' + NOTE_TRUNCATED, 'stop'), 'it was too short')

    async def test_a_note_that_stops_before_its_next_action_is_retried(self):
        notes = [('**1. Workspace**\n- `/workspace/kernel.py` — subs', 'stop'),
                 ('1. Workspace\n- kernel.py drafted\n4. Next action\n- run the probe on kernel.py', 'stop')]
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n],
                                    Checkpoint(.5, max_compactions=1, tail_bound=True, retry=True), max_turns=6)
        kinds = [(s['kind'], s.get('landed')) for s in result.metadata['tirx_closed_segments']]
        self.assertEqual(kinds, [('execution', None), ('summary', False), ('summary', True)])
        self.assertTrue(self.summaries[1][0].startswith('<|im_start|>system\n' + RETRY_SYSTEM))
        compaction, = result.metadata['tirx_compactions']
        self.assertEqual((compaction['landed'], compaction['fallback'], compaction['summaries']), (True, False, 2))
        self.assertIn('- run the probe on kernel.py', self.tokenizer.decode(result.tokens))
        # Two such notes: the controller's note says why.
        self.summaries.clear()
        self.generated = []
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[0],
                                    Checkpoint(.5, max_compactions=1, tail_bound=True, retry=True), max_turns=6)
        compaction, = result.metadata['tirx_compactions']
        self.assertTrue(compaction['fallback'])
        self.assertEqual(compaction['problem'], 'it stopped before its next action')
        self.assertIn('[Written by the controller: the summary request did not return a usable note (it stopped '
                      'before its next action).', self.tokenizer.decode(result.tokens))
        # Without summary_retry the same note is used as before.
        self.summaries.clear()
        self.generated = []
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n],
                                    Checkpoint(.5, max_compactions=1), max_turns=6)
        self.assertEqual([s.get('landed') for s in result.metadata['tirx_closed_segments']], [None, True])

    async def test_without_repair_an_unusable_summary_keeps_the_window(self):
        notes = [(tool_call('run_command', command='ls'), 'stop')]
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n],
                                    Checkpoint(.5, max_compactions=1), max_turns=6)
        self.assertEqual([s.get('landed') for s in result.metadata['tirx_closed_segments']], [None, False])
        self.assertEqual(len(self.summaries), 1)

    def test_fallback_lists_the_latest_calls(self):
        events = [{'action': {'name': 'run_command', 'arguments': {'command': f'cmd {n}'}},
                   'observation': {'exit_code': n % 2, 'output': ''}} for n in range(20)]
        events.append({'turn_cut': True})
        events.append({'action': {'name': 'evaluate', 'arguments': {}},
                       'observation': {'episode_progress': {}, 'tool_result': {'status': 'failed', 'stage': 'trace'}}})
        note = fallback_note(events, 'it called a tool')
        self.assertIn('- turns 1-7: 7 earlier calls not listed', note)
        self.assertIn('- turn 8: run_command `cmd 7` -> exit 1', note)
        self.assertIn('- turn 21: turn cut at the generation limit; no tool call', note)
        self.assertIn('- turn 22: evaluate -> failed trace', note)

    # Fix 2: the controller record.

    def metadata(self, docs=3, check='kernel_probe'):
        events = [{'action': {'name': 'run_command', 'arguments': {'command': f"sed -n '1,80p' /opt/tirx-docs/G{n % docs}.md"}},
                   'observation': {'exit_code': 0, 'output': 'text'}} for n in range(7)]
        events.append({'action': {'name': 'run_command', 'arguments': {'command': 'cat /nonexistent/x.md'}},
                       'observation': {'exit_code': 1, 'output': 'No such file'}})
        events.append({'action': {'name': 'run_command', 'arguments': {'command': 'cat /opt/pkg/ports/a_port.py | head'}},
                       'observation': {'exit_code': 0, 'output': ''}})
        source = 'import tirx_kernels.tirx_lite as txl\n' + 'x = 1\n' * 50
        sha = __import__('hashlib').sha256(source.encode()).hexdigest()
        events.append({'action': {'name': 'run_command', 'arguments': {'command': 'cat > /workspace/kernel.py'}},
                       'artifact_sha256': sha,
                       'observation': {'episode_progress': {}, 'tool_result': {
                           'exit_code': 0, 'output': '',
                           'kernel_probe': 'kernel.py changed: the trace stage of harness_check probe failed: line 3: boom'}}})
        return {'tirx_events': events, 'tirx_candidates': []}, source

    def test_state_block_reports_observed_facts(self):
        metadata, source = self.metadata()
        block = state_block(metadata, source, turns_used=10, turns_total=112, generated_left=50000,
                            generated_total=98304, compactions_used=2, compactions_total=8, tokenizer=FourCharTokenizer())
        self.assertTrue(block.startswith('Controller record of this episode (observed by the controller, not written by you'))
        self.assertIn('Turns used: 10 of 112. Generated tokens left: 50000 of 98304. Compactions used: 2 of 8.', block)
        sha = __import__('hashlib').sha256(source.encode()).hexdigest()
        self.assertIn(f'/workspace/kernel.py: {len(source)} bytes, 51 lines, sha256 {sha[:16]}. First lines:', block)
        self.assertIn('  | import tirx_kernels.tirx_lite as txl', block)
        self.assertIn('Last check result (turn 10, kernel_probe): kernel.py changed: the trace stage of harness_check '
                      'probe failed: line 3: boom', block)
        self.assertIn('kernel.py has not changed since then.', block)
        self.assertIn('/opt/tirx-docs/G0.md: 3, /opt/tirx-docs/G1.md: 2, /opt/tirx-docs/G2.md: 2', block)
        self.assertIn('/opt/pkg/ports/a_port.py: 1', block)
        self.assertNotIn('nonexistent', block)  # a failed command read nothing
        self.assertIn('Candidates evaluated: 0.', block)
        changed = state_block(metadata, source + '#', turns_used=10, turns_total=112, generated_left=1,
                              generated_total=98304, compactions_used=2, compactions_total=8, tokenizer=FourCharTokenizer())
        self.assertIn('kernel.py has changed since then.', changed)
        missing = state_block({'tirx_events': [], 'tirx_candidates': []}, None, turns_used=0, turns_total=112,
                              generated_left=1, generated_total=98304, compactions_used=1, compactions_total=8,
                              tokenizer=FourCharTokenizer())
        self.assertIn('/workspace/kernel.py: not written yet.', missing)
        self.assertIn('Last check result: none in this episode', missing)

    def test_state_block_stays_within_600_tokens(self):
        metadata, _ = self.metadata(docs=7)
        for n in range(40):
            metadata['tirx_events'].insert(0, {'action': {'name': 'run_command', 'arguments': {
                'command': f'cat /opt/tirx-wiki/references/repos/tirx-kernels/very/long/path/number_{n}/README.md '
                           f'/opt/tirx-wiki/references/repos/tirx-kernels/src/ports/port_{n}.py'}},
                'observation': {'exit_code': 0, 'output': ''}})
        metadata['tirx_events'].append({'action': {'name': 'run_command', 'arguments': {
            'command': 'python /opt/harness_check.py probe /workspace/kernel.py'}},
            'observation': {'exit_code': 1, 'output': 'E' * 5000}})
        source = '\n'.join('y' * 300 for _ in range(400))
        tokenizer = FourCharTokenizer()
        block = state_block(metadata, source, turns_used=60, turns_total=112, generated_left=1000,
                            generated_total=98304, compactions_used=7, compactions_total=8, tokenizer=tokenizer)
        self.assertLessEqual(len(tokenizer.encode(block)), 600)
        self.assertIn('harness_check', block)
        self.assertIn('chars cut', block)
        self.assertIn('/workspace/kernel.py: ', block)

    async def test_resume_carries_the_record_and_same_episode_framing(self):
        notes = [('1. Next action\n- write kernel.py\n2. Workspace\n- nothing yet and more', 'length')]
        checkpoint = Checkpoint(.5, max_compactions=1, prompt='v3', state=True, truncation_note='v12',
                                summary_tokens=50, generated_total=100000)
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n], checkpoint,
                                    max_turns=6)
        text = self.tokenizer.decode(result.tokens)
        self.assertIn(STATE_NOTICE, text)
        self.assertNotIn(NOTICE, text)
        self.assertIn(STATE_RESUME + '1. Next action\n- write kernel.py\n2. Workspace\n' + STATE_TRUNCATED + '\n\n'
                      'Controller record of this episode', text)
        self.assertNotIn('reread', text)
        self.assertIn('- /workspace/kernel.py: not written yet.', text)
        self.assertIn('Turns used: 5 of 6. Generated tokens left: ', text)
        self.assertIn('of 100000. Compactions used: 1 of 1.', text)
        self.assertIn('\nVerified incumbent from tool feedback: null<|im_end|>', text)
        self.assertNotIn('Continuation note', text)
        compaction, = result.metadata['tirx_compactions']
        self.assertIn('Turns used: ', compaction['state'])

    async def test_without_state_the_resume_text_is_unchanged(self):
        notes = [('1. Next action\n- write kernel.py', 'stop')]
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n],
                                    Checkpoint(.5, max_compactions=1, prompt='v3'), max_turns=6)
        text = self.tokenizer.decode(result.tokens)
        self.assertIn('Continuation note from this episode:\n1. Next action', text)
        self.assertNotIn('Controller record', text)
        self.assertNotIn('tirx_compactions', result.metadata)

    async def test_truncation_note_v12_drops_the_reread_instruction(self):
        notes = [('1. Workspace\n- kernel.py not written\n2. Best verified result\n- none so far at all', 'length')]
        checkpoint = Checkpoint(.5, max_compactions=1, prompt='v3', truncation_note='v12',
                                summary_order='state_first', summary_tokens=60)
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n], checkpoint,
                                    max_turns=6)
        text = self.tokenizer.decode(result.tokens)
        self.assertIn('Continuation note from this episode:\n1. Workspace\n- kernel.py not written\n'
                      + NOTE_TRUNCATED + '\nVerified incumbent', text)
        self.assertNotIn('reread', text)
        self.assertTrue(self.summaries[0][0].endswith('<|im_start|>user\n' + prompt_text(STATE_FIRST)
                                                      + '<|im_end|>\n<|im_start|>assistant\n'))

    def test_state_first_reorders_only_the_sections(self):
        v3, first = prompt_text(VERSIONS['v3']), prompt_text(STATE_FIRST)
        sections = ['1. Workspace', '2. Best verified result', '3. Attempts', '4. Next action',
                    '5. Verified API facts', '6. Constraints', '7. References']
        positions = [first.index(section) for section in sections]
        self.assertEqual(positions, sorted(positions))
        # The same lines, renumbered, apart from the sentence that says why the order is as it is.
        renumber = lambda text: sorted(line.lstrip('1234567. ') for line in text.splitlines())
        self.assertEqual(set(renumber(v3)) ^ set(renumber(first)), {
            'Use these sections in this order, with short bullets. The most important',
            'come first, so a checkpoint cut at its length limit loses only the last ones.',
            'Use these sections in this order, with short bullets. The observed state',
            'comes first, so a checkpoint cut at its length limit loses only the last ones.'})
        for bad in ({'truncation_note': 'v13'}, {'summary_order': 'state_first'}, {'summary_order': 'x', 'prompt': 'v3'}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Checkpoint(**bad)

    def test_fix_configs_differ_from_base_v11_only_in_their_keys(self):
        root = PROMPT.parents[1] / 'rl'
        base = json.loads((root / 'v11-edit-compaction-config.json').read_text())
        fixes = json.loads((root / 'v11-edit-compaction-fixes-config.json').read_text())
        note = json.loads((root / 'v11-edit-compaction-note-config.json').read_text())
        self.assertEqual({k: v for k, v in fixes.items() if k not in base}, {
            'compaction_tail_bound': True, 'summary_retry': True, 'state_block': True, 'truncation_note': 'v12',
            'summary_order': 'state_first', 'cut_turn_note': True, 'warning_forecast': True})
        self.assertEqual({k: v for k, v in note.items() if k not in base},
                         {'truncation_note': 'v12', 'summary_order': 'state_first'})
        for config in (fixes, note):
            self.assertEqual({k: v for k, v in config.items() if k in base}, base)

    async def test_facts_template_replaces_the_request_and_caps_the_summary(self):
        notes = [('1. kernel.py\n- not written\n6. Next action\n- write kernel.py and probe it', 'stop')]
        checkpoint = Checkpoint(.5, max_compactions=1, prompt='v3', summary_template='facts')
        self.assertEqual(checkpoint.summary_tokens, 1024)
        await self.episode(lambda n, r: (self.command(n, 3000), 'stop'), lambda n: notes[n], checkpoint,
                           max_turns=6, max_context=20000)
        request, cap = self.summaries[0]
        self.assertTrue(request.endswith('<|im_start|>user\n' + prompt_text(FACTS)
                                         + '<|im_end|>\n<|im_start|>assistant\n'))
        self.assertEqual(cap, 1024)
        text = prompt_text(FACTS)
        sections = ['1. kernel.py', '2. Last result', '3. Errors already fixed', '4. Dead ends', '5. Facts',
                    '6. Next action']
        self.assertEqual([text.index(x) for x in sections], sorted(text.index(x) for x in sections))
        self.assertIn('[ran]', text)
        self.assertIn('[read <path>]', text)
        self.assertIn('at most about 500 tokens', text)
        self.assertEqual(Checkpoint(prompt='v3', summary_template='facts', summary_tokens=600).summary_tokens, 600)
        for bad in ({'summary_template': 'facts'}, {'summary_template': 'facts', 'prompt': 'v3', 'summary_order': 'state_first'},
                    {'summary_template': 'short', 'prompt': 'v3'}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Checkpoint(**bad)

    async def test_window_wording_numbers_the_windows_of_one_episode(self):
        notes = lambda n: (f'1. kernel.py\n- not written (checkpoint {n + 1} of this episode)', 'stop')
        checkpoint = Checkpoint(.5, max_compactions=2, prompt='v3', resume_wording='window', tail_tokens=0)
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), notes, checkpoint, max_turns=12)
        self.assertEqual(checkpoint.attempts, 2)
        text = self.tokenizer.decode(result.tokens)
        self.assertIn('The controller may compact the context when it fills: the turns of the current context '
                      'window are removed and context window N+1 of this same episode starts with your checkpoint '
                      'of them. The sandbox,', text)
        self.assertIn('Context window 3 of this same episode. Windows 1-2 were compacted: the turns before this '
                      'point were removed', text)
        self.assertIn('Below is your own checkpoint from window 2; the checkpoint may contain mistakes, and the '
                      '/workspace files are authoritative.\n\nYour checkpoint from window 2:\n1. kernel.py', text)
        self.assertIn("'window N' (this is context window 1).", self.summaries[0][0])
        self.assertIn("'window N' (this is context window 2).", self.summaries[1][0])
        self.assertIn('Context window 2 of this same episode. Window 1 was compacted', self.summaries[1][0])
        for shown in [text] + [request for request, _ in self.summaries]:
            for phrase in ('previous episode', 'prior episode', 'earlier episode', 'Continuation note'):
                self.assertNotIn(phrase, shown)
        with self.assertRaises(ValueError):
            Checkpoint(resume_wording='window', report_windows=True)

    async def test_window_wording_keeps_the_controller_record(self):
        notes = [('1. kernel.py\n- not written yet, nothing checked', 'stop')]
        checkpoint = Checkpoint(.5, max_compactions=1, prompt='v3', resume_wording='window', state=True)
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n], checkpoint, max_turns=6)
        text = self.tokenizer.decode(result.tokens)
        self.assertIn('starts with your checkpoint of them and a controller record of the episode state.', text)
        self.assertIn('Below is your own checkpoint from window 1, then the controller record of this episode; the '
                      'checkpoint may contain mistakes, and the controller record and the /workspace files are '
                      'authoritative.', text)
        self.assertIn('nothing checked\n\nController record of this episode', text)
        self.assertNotIn(STATE_RESUME, text)
        self.assertNotIn(STATE_NOTICE, text)

    def test_facts_config_is_the_fixes_config_with_the_facts_template_and_window_wording(self):
        root = PROMPT.parents[1] / 'rl'
        fixes = json.loads((root / 'v11-edit-compaction-fixes-config.json').read_text())
        facts = json.loads((root / 'v11-edit-compaction-fixes-facts-config.json').read_text())
        expected = {k: v for k, v in fixes.items() if k != 'summary_order'}
        expected.update(summary_template='facts', resume_wording='window')
        self.assertEqual(facts, expected)

    # Round 3: no cut summaries, summary thinking, verified facts and the ledger.

    async def test_shorten_rewrites_an_overlong_summary_instead_of_cutting_it(self):
        long = '1. kernel.py\n- not written\n6. Next action\n- probe ' + 'plan ' * 400
        notes = [(long, 'length'), ('1. kernel.py\n- not written\n6. Next action\n- write kernel.py', 'stop')]
        checkpoint = Checkpoint(.5, max_compactions=1, summary_overflow='shorten', summary_tokens=600)
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: notes[n], checkpoint,
                                    max_turns=6)
        rewrite = self.summaries[1][0]
        self.assertTrue(rewrite.startswith('<|im_start|>system\n' + self.SUMMARY))
        self.assertIn('The checkpoint below exceeded its length limit. Rewrite it in at most ', rewrite)
        self.assertIn('Checkpoint:\n1. kernel.py\n- not written\n6. Next action\n- probe plan plan', rewrite)
        self.assertNotIn('step 0', rewrite)  # the rewrite sees the note, not the dialogue
        kinds = [(s['kind'], s.get('landed')) for s in result.metadata['tirx_closed_segments']]
        self.assertEqual(kinds, [('execution', None), ('summary', False), ('summary', True)])
        text = self.tokenizer.decode(result.tokens)
        self.assertIn('- write kernel.py\nVerified incumbent', text)
        self.assertNotIn(TRUNCATED, text)
        self.assertNotIn('plan plan', text)

    async def test_shorten_falls_back_when_the_rewrite_overflows_too(self):
        long = '1. kernel.py\n- not written\n' + 'plan ' * 400
        checkpoint = Checkpoint(.6, max_compactions=1, summary_overflow='shorten', summary_tokens=600, state=True)
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: (long, 'length'), checkpoint,
                                    max_turns=14, max_context=9000)
        self.assertEqual([r.get('rewrite') for r in result.metadata['tirx_closed_segments'][1:]], [None, True])
        compaction, = result.metadata['tirx_compactions']
        self.assertTrue(compaction['fallback'] and compaction['landed'])
        self.assertEqual(compaction['problem'], 'it reached the length limit twice')
        text = self.tokenizer.decode(result.tokens)
        self.assertIn('(it reached the length limit twice)', text)
        self.assertIn('Controller record of this episode', text)
        self.assertNotIn('plan plan', text)
        for marker in (TRUNCATED, NOTE_TRUNCATED, STATE_TRUNCATED):
            self.assertNotIn(marker, text)

    async def test_without_shorten_an_overlong_summary_is_cut_as_before(self):
        long = '1. kernel.py\n- not written\n' + 'plan ' * 400
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: (long, 'length'),
                                    Checkpoint(.5, max_compactions=1, summary_tokens=600), max_turns=6)
        self.assertEqual(len(self.summaries), 1)
        self.assertIn('1. kernel.py\n- not written\n' + TRUNCATED, self.tokenizer.decode(result.tokens))

    async def test_summary_thinking_keeps_only_the_text_after_think(self):
        body = '<think>deliberate: ' + 'design ' * 50 + '</think>\n1. kernel.py\n- not written yet at all'
        checkpoint = Checkpoint(.5, max_compactions=1, thinking=True, think_tokens=500, summary_tokens=300)
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: (body, 'stop'), checkpoint,
                                    max_turns=6)
        summary = result.metadata['tirx_closed_segments'][1]
        self.assertTrue(summary['landed'])
        self.assertEqual(summary['note'], '1. kernel.py\n- not written yet at all')
        self.assertFalse(summary['think_closed_by_controller'])
        self.assertEqual(self.summaries[0][1], 500)  # the first call is capped at the think budget
        self.assertNotIn('design design', self.tokenizer.decode(result.tokens))

    async def test_summary_thinking_is_bounded_and_closed_by_the_controller(self):
        bodies = [('t' * 5000, 'length'), ('1. kernel.py\n- not written; next: write it', 'stop')]
        checkpoint = Checkpoint(.5, max_compactions=1, thinking=True, think_tokens=300, summary_tokens=500)
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: bodies[n], checkpoint,
                                    max_turns=6)
        summary = result.metadata['tirx_closed_segments'][1]
        self.assertTrue(summary['think_closed_by_controller'])
        self.assertEqual(summary['think_tokens'], 300 + len(THINK_CLOSE))
        # The inserted close is not trained; the note call continues after it with the note cap.
        close = len(THINK_CLOSE)
        self.assertEqual(summary['loss_mask'], [1] * 300 + [0] * close + [1] * (summary['response_length'] - 300 - close))
        self.assertTrue(self.summaries[1][0].endswith('t' * 20 + THINK_CLOSE))
        self.assertEqual(self.summaries[1][1], 500)
        self.assertEqual(summary['note'], '1. kernel.py\n- not written; next: write it')

    def ledger_events(self):
        return [{'action': {'name': 'run_command', 'arguments': {'command': "python -c 'import m; print(m.cta_id())'"}},
                 'observation': {'exit_code': 0, 'output': '3'}},
                {'action': {'name': 'run_command', 'arguments': {'command': 'cat /opt/docs/README.md'}},
                 'observation': {'exit_code': 0, 'output': 'm.block_idx(axis) returns the block index'}},
                {'action': {'name': 'run_command', 'arguments': {'command': 'python /opt/harness_check.py probe'}},
                 'observation': {'exit_code': 1, 'output': "line 4: module 'm' has no attribute 'thread_idx'"}}]

    def test_ran_tags_need_executed_tool_history(self):
        history = tool_history(self.ledger_events())
        note = ('5. Facts\n- [ran] `m.cta_id()` returns the block index\n- [ran] `m.block_idx(axis)` takes an axis\n'
                '- [read /opt/docs/README.md] `m.block_idx(axis)`\n- [ran] the kernel is fast')
        checked, kept, downgraded = verify_tags(note, history)
        self.assertEqual((kept, downgraded), (1, 2))
        self.assertIn('- [ran] `m.cta_id()`', checked)
        self.assertIn('- [unverified] `m.block_idx(axis)` takes an axis', checked)  # only read, never ran
        self.assertIn('- [unverified] the kernel is fast', checked)
        self.assertIn('- [read /opt/docs/README.md]', checked)

    def test_ledger_keeps_only_entries_the_history_supports(self):
        history = tool_history(self.ledger_events())
        note = ("3. Errors already fixed\n- module 'm' has no attribute 'thread_idx' -> use m.cta_id (kernel.py)\n"
                "- invented error text that never appeared -> something\n4. Dead ends\n"
                "- reading /opt/docs/README.md for scalar ops -> none listed\n- a vague idea -> gave up\n- none\n"
                "5. Facts\n- [ran] `m.cta_id()`")
        entries = ledger_entries(note, history)
        self.assertEqual(entries, [('fixed', "module 'm' has no attribute 'thread_idx' -> use m.cta_id (kernel.py)"),
                                   ('dead end', 'reading /opt/docs/README.md for scalar ops -> none listed')])

    async def test_ledger_carries_dropped_entries_across_compactions(self):
        events = self.ledger_events()
        first = ("1. kernel.py\n- written\n3. Errors already fixed\n- module 'm' has no attribute 'thread_idx' -> "
                 "use m.cta_id\n4. Dead ends\n- python /opt/harness_check.py probe on a stub -> failed\n"
                 "5. Facts\n- [ran] `m.nope()` works\n6. Next action\n- evaluate")
        second = '1. kernel.py\n- written\n3. Errors already fixed\n- none\n6. Next action\n- evaluate it now'
        notes = [(first, 'stop'), (second, 'stop')]

        def action(n, remaining):
            if n < 3:
                event = events[n]['action']['arguments']['command']
                return tool_call('run_command', command=event + ' #' + 'x' * 300), 'stop'
            return self.command(n), 'stop'
        outputs = iter([e['observation']['output'] for e in events] + ['file written'] * 20)
        checkpoint = Checkpoint(.5, max_compactions=2, prompt='v3', summary_template='facts', ledger=True,
                                tail_tokens=0, ledger_tokens=2000)

        class Replay(Environment):
            async def run(self, command):
                return {'exit_code': 0, 'output': next(outputs)}
        async def evaluate(source, metadata):
            raise AssertionError('no evaluate')
        async def infer(ids, remaining):
            text = self.tokenizer.decode(ids)
            if text.startswith('<|im_start|>system\n' + self.SUMMARY):
                self.summaries.append((text, remaining))
                body, reason = notes[len(self.summaries) - 1]
            else:
                body, reason = action(infer.turns, remaining)
                infer.turns += 1
            tokens = self.tokenizer.encode(body)[:remaining]
            self.generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.5, t, None] for t in tokens],
                                  'finish_reason': {'type': reason}, 'weight_version': '1'}}
        infer.turns = 0
        result = await run_episode(SimpleNamespace(), Sample(), self.tokenizer, infer, Replay(), evaluate,
                                   max_context=5000, max_observation_tokens=1024, format_observation=qwen_observation,
                                   tools=[{'type': 'function', 'function': {'name': 'run_command'}}],
                                   instruction_text='Use tools.', compaction=checkpoint, max_generated_tokens=100000,
                                   max_turns=12)
        CompactionTests.assert_exact(self, result)
        self.assertEqual(checkpoint.attempts, 2)
        first_record, second_record = result.metadata['tirx_compactions']
        self.assertEqual(first_record['tags'], {'ran_kept': 0, 'ran_downgraded': 1})
        self.assertIn('- [unverified] `m.nope()` works', first_record['note'])
        text = self.tokenizer.decode(result.tokens)
        # The second note dropped both lines; the ledger still carries them.
        self.assertIn('- evaluate it now\n\n' + LEDGER_HEADER + "\nErrors already fixed:\n- module 'm' has no "
                      "attribute 'thread_idx' -> use m.cta_id\nDead ends:\n- python /opt/harness_check.py probe "
                      'on a stub -> failed\nVerified incumbent', text)
        with self.assertRaises(ValueError):
            Checkpoint(ledger=True)

    def test_ledger_is_capped_and_says_how_many_entries_it_dropped(self):
        checkpoint = Checkpoint(prompt='v3', summary_template='facts', ledger=True)
        checkpoint.record_ledger([('fixed', f'error number {n} with a long verbatim message text -> fixed in kernel.py')
                                  for n in range(40)])
        checkpoint.record_ledger([('fixed', 'error number 3 with a long verbatim message text -> fixed in kernel.py')])
        self.assertEqual(len(checkpoint.ledger_lines), 40)  # deduplicated
        text = checkpoint.ledger_text('', FourCharTokenizer())
        self.assertLessEqual(len(FourCharTokenizer().encode(text)), 300)
        self.assertGreater(checkpoint.ledger_dropped, 0)
        self.assertIn(f'({checkpoint.ledger_dropped} older ledger entries dropped at the ledger limit.)', text)
        self.assertIn('error number 39', text)
        self.assertNotIn('error number 0 ', text)

    def test_facts2_config_is_facts_plus_the_three_keys(self):
        root = PROMPT.parents[1] / 'rl'
        facts = json.loads((root / 'v11-edit-compaction-fixes-facts-config.json').read_text())
        facts2 = json.loads((root / 'v11-edit-compaction-fixes-facts2-config.json').read_text())
        self.assertEqual(facts2, {**facts, 'summary_overflow': 'shorten', 'summary_thinking': True, 'fact_ledger': True})

    # Fix 3: cut turns and warnings.

    async def test_cut_turn_note_drops_the_whole_cut_turn(self):
        def action(n, remaining):
            if n == 1:
                return 'thinking ' * 300, 'length'
            return (tool_call('submit') if n >= 3 else self.command(n)), 'stop'
        result = await self.episode(action, lambda n: ('Checkpoint text that is long enough.', 'stop'),
                                    Checkpoint(.9, max_compactions=1), max_turn_tokens=1000, cut_turn_note=True,
                                    max_context=20000)
        cut = result.metadata['tirx_events'][1]
        self.assertTrue(cut['turn_cut'])
        self.assertEqual(cut['cut_dropped_tokens'], 1000)
        self.assertIn('thinking ' * 50, self.tokenizer.decode(result.metadata['tirx_closed_segments'][0]['tokens']))
        live = self.tokenizer.decode(result.tokens)
        self.assertNotIn('thinking', live)
        self.assertIn(CUT_TURN_NOTE.format(cap=1000), live)
        self.assertIn('A turn cut there runs no tool call.', live)
        self.assertEqual(result.metadata['tirx_termination'], 'submitted')

    def warnings(self, result):
        return [e['observation']['episode_progress'].get('budget_warning') for e in result.metadata['tirx_events']]

    async def test_forecast_holds_the_context_warning_while_compaction_refills(self):
        result = await self.episode(lambda n, r: (self.command(n), 'stop'),
                                    lambda n: ('1. Next action\n- write kernel.py now', 'stop'),
                                    Checkpoint(.5, max_compactions=1, tail_bound=True, retry=True), max_turns=12,
                                    include_progress=True, low_context_tokens=4900, warning_forecast=True)
        progress = [e['observation']['episode_progress'] for e in result.metadata['tirx_events']]
        compacted_at = next(i for i, e in enumerate(result.metadata['tirx_events'])
                            if e['costs']['context_segment'] > 0)
        # Before the only compaction, low context does not warn; after it, it does, and says why.
        self.assertTrue(all('budget_warning' not in p for p in progress[:compacted_at]))
        later = [w for w in self.warnings(result)[compacted_at:] if w]
        self.assertTrue(later)
        left = int(later[0].split()[0])
        self.assertEqual(later[0], FORECAST_CONTEXT.format(left=left, action=FORECAST_WRITE))
        self.assertTrue(all('context_warning' not in p for p in progress))

    async def test_forecast_warns_on_generated_tokens_compaction_cannot_restore(self):
        result = await self.episode(lambda n, r: (self.command(n, 100), 'stop'), lambda n: ('x', 'stop'),
                                    Checkpoint(.9, max_compactions=1, tail_bound=True, retry=True), max_turns=12,
                                    max_context=20000, max_generated_tokens=1300, include_progress=True,
                                    low_context_tokens=900, warning_forecast=True)
        warnings = [w for w in self.warnings(result) if w]
        self.assertTrue(warnings)
        left = int(warnings[0].split()[0])
        self.assertTrue(256 <= left < 900)
        self.assertEqual(warnings[0], FORECAST_GENERATED.format(left=left, action=FORECAST_WRITE))
        self.assertEqual(result.metadata['tirx_termination'], 'generated_token_limit')

    async def test_v10_warning_is_unchanged_without_forecast(self):
        result = await self.episode(lambda n, r: (self.command(n), 'stop'), lambda n: ('x', 'stop'),
                                    Checkpoint(.9, max_compactions=1), max_turns=6, max_context=3400,
                                    include_progress=True, low_context_tokens=3000)
        progress = [e['observation']['episode_progress'] for e in result.metadata['tirx_events']]
        self.assertTrue(any(p.get('context_warning') == LOW_CONTEXT for p in progress))
        self.assertTrue(all('budget_warning' not in p for p in progress))


class ThinkingBudgetTests(unittest.IsolatedAsyncioTestCase):
    """thinking_budget: the controller closes thinking that outlives its budget (core.THINK_CLOSE)."""

    def setUp(self):
        self.tokenizer = QwenTokenizer()
        self.generated = []
        self.requests = []

    async def episode(self, chunks, **kwargs):
        """chunks(n, ids_text, remaining) -> (text, finish reason) of the n-th inference call."""
        calls = [0]

        async def infer(ids, remaining):
            self.requests.append((self.tokenizer.decode(ids), remaining))
            body, reason = chunks(calls[0], self.tokenizer.decode(ids), remaining)
            calls[0] += 1
            tokens = self.tokenizer.encode(body)[:remaining]
            self.generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.5, t, None] for t in tokens],
                                  'finish_reason': {'type': reason}, 'weight_version': '1'}}

        async def evaluate(source, metadata):
            return {'correct': True, 'eligible': True, 'baseline_ms': 2., 'latency_ms': 1.,
                    'task_id': 'smoke', 'sha256': 'abc'}
        options = dict(max_context=20000, max_observation_tokens=1024, format_observation=qwen_observation,
                       tools=[{'type': 'function', 'function': {'name': 'run_command'}}], enable_thinking=True,
                       instruction_text='Use tools.', max_generated_tokens=100000, turn_closer='<|im_end|>',
                       max_turns=2, max_turn_tokens=1000, thinking_budget=300)
        self.env = Environment()
        result = await run_episode(SimpleNamespace(), Sample(), self.tokenizer, infer, self.env, evaluate,
                                   **{**options, **kwargs})
        CompactionTests.assert_exact(self, result)
        return result

    def response(self, result):
        return result.tokens[len(result.tokens) - result.response_length:]

    async def test_open_thinking_is_closed_untrained_and_the_turn_continues(self):
        call = tool_call('run_command', command='write')

        def chunks(n, text, remaining):
            if n == 0:
                return 'r' * remaining, 'length'
            if n == 1:
                return call, 'stop'
            return tool_call('submit'), 'stop'
        result = await self.episode(chunks)
        from .core import THINK_CLOSE
        self.assertEqual(THINK_CLOSE, '\n</think>\n\n')
        self.assertEqual(self.requests[0][1], 300)              # thinking is capped at its budget
        self.assertTrue(self.requests[1][0].endswith('r' * 300 + THINK_CLOSE))
        self.assertEqual(self.requests[1][1], 1000 - 300)       # the rest of the turn cap
        event = result.metadata['tirx_events'][0]
        self.assertEqual(event['thinking_closed_by_controller'], len(THINK_CLOSE))
        self.assertEqual(event['action'], {'name': 'run_command', 'arguments': {'command': 'write'}})
        self.assertEqual(self.env.commands, ['write'])
        response, mask, logps = self.response(result), result.loss_mask, result.rollout_log_probs
        close = self.tokenizer.encode(THINK_CLOSE)
        self.assertEqual(response[300:300 + len(close)], close)
        self.assertEqual(mask[:300], [1] * 300)
        self.assertEqual(mask[300:300 + len(close)], [0] * len(close))
        self.assertEqual(logps[300:300 + len(close)], [0.0] * len(close))
        self.assertEqual(mask[300 + len(close):300 + len(close) + len(self.tokenizer.encode(call))],
                         [1] * len(self.tokenizer.encode(call)))
        # Only sampled tokens count against the episode budget.
        self.assertEqual(result.metadata['tirx_token_costs']['generated_tokens'], len(self.generated))

    async def test_thinking_that_closes_itself_is_left_alone(self):
        whole = 'r' * 200 + '</think>\n\n' + tool_call('run_command', command='write ' + 'x' * 300)

        def chunks(n, text, remaining):
            if n == 0:
                return whole[:remaining], 'length'  # closed at 200, the action runs past the budget
            if n == 1:
                return whole[300:], 'stop'
            return tool_call('submit'), 'stop'
        result = await self.episode(chunks)
        event = result.metadata['tirx_events'][0]
        self.assertNotIn('thinking_closed_by_controller', event)
        self.assertEqual(event['action']['arguments']['command'], 'write ' + 'x' * 300)
        self.assertEqual(self.requests[1][1], 1000 - 300)
        self.assertNotIn('</think>\n\n</think>', self.tokenizer.decode(result.tokens))
        self.assertTrue(all(result.loss_mask[:len(self.tokenizer.encode(whole))]))

    async def test_without_a_thinking_budget_the_first_call_gets_the_whole_turn(self):
        result = await self.episode(lambda n, text, r: ((tool_call('run_command', command='write'), 'stop')
                                                        if n == 0 else (tool_call('submit'), 'stop')),
                                    thinking_budget=None)
        self.assertEqual(self.requests[0][1], 1000)
        self.assertNotIn('thinking_closed_by_controller', result.metadata['tirx_events'][0])

    async def test_the_turn_cap_still_cuts_an_action_after_the_close(self):
        def chunks(n, text, remaining):
            return ('r' * remaining, 'length') if n < 3 else (tool_call('submit'), 'stop')
        result = await self.episode(chunks)
        event = result.metadata['tirx_events'][0]
        self.assertTrue(event['turn_cut'])
        from .core import THINK_CLOSE
        self.assertEqual(event['thinking_closed_by_controller'], len(THINK_CLOSE))
        # 1000 sampled tokens in the turn, the inserted close on top.
        self.assertEqual(sum(result.loss_mask[:1000 + len(THINK_CLOSE)]), 1000)
        self.assertIn('1000-token generation limit', self.tokenizer.decode(result.tokens))

    async def test_thinking_budget_must_be_below_the_turn_cap_and_needs_thinking(self):
        for options in ({'thinking_budget': 1000}, {'thinking_budget': 0}, {'enable_thinking': False}):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, 'thinking_budget'):
                await self.episode(lambda n, text, r: (tool_call('submit'), 'stop'), **options)

    async def test_a_resumed_tail_starts_at_its_turn_despite_inserted_tokens(self):
        """The optimization phase locates the turns of the acquisition context from response_end and
        the sampled count; an inserted close sits inside a turn and must not shift that."""
        sample = Sample()
        checkpoint = Checkpoint(.9, tail_tokens=0, max_compactions=2)

        def chunks(n, text, remaining):
            if text.startswith('<|im_start|>system\nWrite a factual'):
                return 'Checkpoint text.', 'stop'
            if n in (0, 2):
                return 'r' * remaining, 'length'
            if n == 1:
                return tool_call('run_command', command='write'), 'stop'
            if n == 3:
                return tool_call('evaluate'), 'stop'
            return tool_call('submit'), 'stop'
        calls = [0]

        async def infer(ids, remaining):
            body, reason = chunks(calls[0], self.tokenizer.decode(ids), remaining)
            calls[0] += 1
            tokens = self.tokenizer.encode(body)[:remaining]
            self.generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.5, t, None] for t in tokens],
                                  'finish_reason': {'type': reason}, 'weight_version': '1'}}

        async def evaluate(source, metadata):
            return {'correct': True, 'eligible': True, 'baseline_ms': 2., 'latency_ms': 1.,
                    'task_id': 'smoke', 'sha256': 'abc'}
        options = dict(max_context=20000, max_observation_tokens=1024, format_observation=qwen_observation,
                       tools=[{'type': 'function', 'function': {'name': 'run_command'}}], enable_thinking=True,
                       instruction_text='Use tools.', max_generated_tokens=100000, turn_closer='<|im_end|>',
                       max_turn_tokens=1000, thinking_budget=300, compaction=checkpoint)
        env = Environment()
        await run_episode(SimpleNamespace(), sample, self.tokenizer, infer, env, evaluate, max_turns=5,
                          stop_on_correct=True, **options)
        self.assertEqual(sample.metadata['tirx_termination'], 'first_correct')
        notice = {'tool_result': {'candidate': 1, 'status': 'passed', 'latency_ms': 1.,
                                  'best': {'candidate': 1, 'latency_ms': 1.}}}
        await run_episode(SimpleNamespace(), sample, self.tokenizer, infer, env, evaluate, max_turns=1,
                          continuation_observation=notice, **options)
        from .core import THINK_CLOSE
        # The kept exchange is the evaluate turn: it starts with its thinking and holds the close.
        tail = self.tokenizer.decode(checkpoint.tail[-1])
        self.assertTrue(tail.startswith('r' * 300 + THINK_CLOSE + '<tool_call>'), tail[:80])


class ReattachTests(unittest.IsolatedAsyncioTestCase):
    """reattach: current file contents after a compaction (compaction.reattach_block)."""

    def setUp(self):
        self.tokenizer = QwenTokenizer()
        self.generated = []
        self.summaries = []

    @staticmethod
    def event(command, output='', exit_code=0, **extra):
        return {'action': {'name': 'run_command', 'arguments': {'command': command}},
                'observation': {'episode_progress': {}, 'tool_result': {'exit_code': exit_code, 'output': output}},
                **extra}

    @staticmethod
    def sandbox_run(command, root, home='/workspace'):
        """The result of a workspace_command run for real on the folder `root`, which stands for `home`."""
        import base64 as b64
        import subprocess
        payload = json.loads(b64.b64decode(command.rsplit(' ', 1)[1]))
        moved = lambda path: path and str(root) + path.removeprefix(home)  # noqa: E731
        payload.update(path=moved(payload['path']), root=str(root), skip=moved(payload['skip']))
        done = subprocess.run([sys.executable, '-I', '-c', shlex.split(command)[3],
                               b64.b64encode(json.dumps(payload).encode()).decode()],
                              capture_output=True, text=True, timeout=30)
        return {'exit_code': done.returncode, 'output': done.stdout.replace(str(root), home)}

    def test_the_sandbox_script_lists_the_python_files_by_their_last_change(self):
        import tempfile
        from pathlib import Path
        from .compaction import workspace_command, workspace_reply
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for folder in ('.tirx', 'cargo', '__pycache__', 'v3'):
                (root / folder).mkdir()
                (root / folder / 'k.py').write_text('def gemm(): return\n')
            for copy in ('kernel.py', 'backup.py'):  # copies of the start kernel: only kernel.py is listed
                (root / copy).write_text('def gemm(): pass\n')
            (root / 'start_kernel.py').write_text('def gemm(): pass\n')
            (root / 'notes.md').write_text('gemm\n')
            (root / 'link.py').symlink_to(root / 'v3/k.py')
            (root / 'moved.py').write_text('x = 1\n')
            os.utime(root / 'moved.py', (1, 1))
            time.sleep(0.05)
            (root / 'debug.py').write_text('x = 1\n')
            time.sleep(0.05)
            (root / 'moved.py').rename(root / 'draft.py')  # its modification time stays old
            listed = workspace_reply(self.sandbox_run(workspace_command(entry='gemm'), root))
        self.assertEqual([(path, named) for path, _, named in listed],
                         [('/workspace/draft.py', False), ('/workspace/debug.py', False), ('/workspace/kernel.py', 2),
                          ('/workspace/v3/k.py', 2)])
        ages = [age for _, age, _ in listed]
        self.assertEqual(ages, sorted(ages))
        self.assertTrue(0 <= ages[0] < 30)

    def test_a_copied_library_or_an_odd_name_does_not_hide_the_draft(self):
        import tempfile
        from pathlib import Path
        from .compaction import workspace_command, workspace_reply
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / 'draft.py').write_text('def gemm(): pass\n')
            time.sleep(0.05)
            (root / 'lib').mkdir()
            for n in range(60):
                (root / f'lib/m{n}.py').write_text('x = 1\n')
            for name in (b'bad\xff.py', b'new\nline.py', b'two words.py'):
                Path(os.fsdecode(os.fsencode(root) + b'/' + name)).write_text('gemm\n')
            listed = workspace_reply(self.sandbox_run(workspace_command(entry='gemm'), root))
        self.assertEqual(len(listed), 50)
        self.assertEqual([path for path, _, named in listed if named], ['/workspace/two words.py', '/workspace/draft.py'])

    def test_the_sandbox_script_prints_a_file(self):
        import random
        import tempfile
        from pathlib import Path
        from .compaction import workspace_command, workspace_reply
        with tempfile.TemporaryDirectory() as root:
            texts = {'a.py': 'one\n\ntwo\n', 'b.py': 'no newline', 'empty.py': '', 'long.py': 'line of code\n' * 3000}
            for name, text in texts.items():
                (Path(root) / name).write_text(text)
                total, numbered = workspace_reply(self.sandbox_run(workspace_command(f'/workspace/{name}'), root))
                self.assertEqual(numbered, list(enumerate(text.splitlines(), 1)))
                self.assertEqual(total, len(numbered))
            # A file whose reply would pass the command's output cap keeps its first and last lines.
            rng = random.Random(0)
            lines = [f'{rng.getrandbits(256):064x}' for _ in range(1000)]
            (Path(root) / 'big.py').write_text('\n'.join(lines))
            result = self.sandbox_run(workspace_command('/workspace/big.py'), root)
            self.assertLess(len(result['output']), 16000)
            total, numbered = workspace_reply(result)
            self.assertEqual((total, numbered[0], numbered[-1]), (1000, (1, lines[0]), (1000, lines[-1])))
            self.assertGreater(len(numbered), 200)
            self.assertIsNone(workspace_reply(self.sandbox_run(workspace_command('/workspace/none.py'), root)))
        for broken in ({'exit_code': 1, 'output': '[]'}, {'exit_code': 0, 'output': 'x'}, {'exit_code': 0, 'output': '"x"'},
                       {'exit_code': 0, 'output': '[]', 'timed_out': True}):
            self.assertIsNone(workspace_reply(broken))

    def test_checked_files(self):
        from .compaction import checked_files
        commands = ['cd /workspace && timeout 600 python /opt/harness_check.py probe k2.py --entry f 2>&1 | tail -5',
                    "python .tirx/run_kernel.py ./v3/k3.py \\\n --set 'A=helper.py' --task-case; python t.py",
                    'python /workspace/.tirx/run_kernel.py --task-case /workspace/k4.py',
                    "sed -n '1,5p' /opt/harness_check.py; cat read.py", 'for i in 1 2; do python /opt/harness_check.py dump g$i.py; done']
        events = [{'costs': {'elapsed_seconds': 10. * n}, **self.event(command)} for n, command in enumerate(commands)]
        events[0]['parallel_calls'] = [{'action': {'name': 'evaluate', 'arguments': {}}}]
        self.assertEqual(checked_files(events), {'k2.py': 0., '/workspace/kernel.py': 0., 'v3/k3.py': 10.,
                                                 '/workspace/k4.py': 20.})

    def test_a_kernel_is_recognised_by_its_content(self):
        from .core import defines_kernel
        for source in ('@txl.kernel()\ndef gemm(A, B):\n    pass\n', 'def make(): pass\ngemm = make(1)\n',
                       'x = (\n\n@txl.kernel()\ndef gemm(A, B):\n    if\n', 'gemm = make(\n', 'gemm: object = make(\n'):
            self.assertTrue(defines_kernel(source, 'gemm'), source)
        for source in ('import kernel\nkernel.gemm(1)\n', 'S = """\ndef gemm(A):\n    pass\n"""\n', 'def gemm_ref(A): pass\n',
                       'if x\n    gemm = 1\n', 'gemm == 1 1\n', 'def f():\n    def gemm(): pass\n', ''):
            self.assertFalse(defines_kernel(source, 'gemm'), source)

    async def material(self, files, checks=(), kernel=None, window=0, entry='gemm'):
        """reattach_material over files {path: (episode seconds, text)} and checks [(seconds, command)]."""
        from .compaction import START_COPY, _numbered
        class Workspace:
            async def files(self):
                return sorted(((p, at, (entry in text) + (f'def {entry}(' in text)) for p, (at, text) in files.items() if p != START_COPY), key=lambda f: -f[1])
            async def read(self, path):
                if path not in files:
                    return None
                lines = _numbered(files[path][1])
                return len(lines), lines
        Workspace.entry = entry
        checkpoint = Checkpoint(reattach='recent', state=True, state_record='v2')
        checkpoint.window_start = window
        events = [{'costs': {'elapsed_seconds': at}, **self.event(command)} for at, command in checks]
        return await checkpoint.reattach_material({'tirx_events': events}, kernel, Workspace())

    async def test_recent_chooses_the_draft_by_content(self):
        start, k2, k3 = 'def gemm(): start\n', 'def gemm(): 2\n', 'def gemm(): (\n'
        files = {'/workspace/kernel.py': (0, start), '/workspace/k2.py': (20, k2), '/workspace/v/k3.py': (30, k3),
                 '/workspace/debug.py': (40, 'import k2; k2.gemm()\n'), '/workspace/old.py': (5, 'x = 1\n')}
        checks = [(10, 'ls')]
        shown = lambda material: [(path, what) for path, what, *_ in material['files']]  # noqa: E731
        draft = 'the last file you changed or checked that defines gemm; '
        other = 'changed or checked; '
        self.assertEqual(shown(await self.material(files, checks, start)), [
            ('/workspace/v/k3.py', draft), ('/workspace/kernel.py', ''),
            ('/workspace/debug.py', other), ('/workspace/k2.py', other)])  # old.py: before this window
        # A later check of k2.py makes it the draft; a check of debug.py does not.
        self.assertEqual(shown(await self.material(files, checks + [(50, 'python /opt/harness_check.py probe k2.py'), (
            60, 'python .tirx/run_kernel.py debug.py')], start))[0], ('/workspace/k2.py', draft))
        # kernel.py is itself the last one; a copy of it is shown once, as is a draft identical to it.
        self.assertEqual(shown(await self.material(files, checks + [(50, 'python /opt/harness_check.py probe kernel.py')],
                                                   start))[:2],
                         [('/workspace/kernel.py', ''), ('/workspace/debug.py', other)])
        self.assertEqual(shown(await self.material({**files, '/workspace/v/k3.py': (30, start)}, checks, start))[:2],
                         [('/workspace/kernel.py', 'identical to /workspace/v/k3.py; '),
                          ('/workspace/debug.py', other)])
        # A copy of the start kernel is neither the draft nor another file, and identical files are listed once.
        copies = {**files, '/workspace/start_kernel.py': (0, start), '/workspace/backup.py': (45, start),
                  '/workspace/k2b.py': (15, k2)}
        differs = draft.replace('gemm;', 'gemm and differs from the start kernel;')
        for extra in ([], [(50, 'python /opt/harness_check.py probe kernel.py')]):
            self.assertEqual(shown(await self.material(copies, checks + extra, start)), [
                ('/workspace/v/k3.py', differs), ('/workspace/kernel.py', ''),
                ('/workspace/debug.py', other), ('/workspace/k2.py', other)])
        # A kernel.py that the controller could not read does not end the search, but no older file is called the last one.
        unread = {**files, '/workspace/kernel.py': (70, 'def gemm(): 7\n')}
        self.assertEqual(shown(await self.material(unread, checks))[0], ('/workspace/v/k3.py', other))
        # No kernel.py, no draft, and at most REATTACH_FILES files.
        files = {f'/workspace/t{n}.py': (n, f'x = {n}\n') for n in range(1, 9)}
        self.assertEqual([path for path, _ in shown(await self.material(files, [(0, 'ls')]))],
                         [f'/workspace/t{n}.py' for n in (8, 7, 6, 5, 4)])

    async def test_recent_reads_few_files_and_finds_a_draft_whose_read_was_cut(self):
        from .compaction import _numbered
        reads = []

        class Workspace:
            entry = 'gemm'
            failing, cut = (), False

            async def files(self):
                return [(f'/workspace/n{n}.py', 100. - n, 2) for n in range(60)]

            async def read(self, path):
                reads.append(path)
                if path in self.failing or path.endswith('start_kernel.py'):
                    return None
                lines = _numbered(f'import gemm  # {path}\n' * 9)  # the name, but no export
                return (900 if self.cut and path == '/workspace/n1.py' else 9), lines
        checkpoint = Checkpoint(reattach='recent', state=True, state_record='v2')
        checkpoint.window_start = 0
        metadata = {'tirx_events': [{'costs': {'elapsed_seconds': 0.}, **self.event('ls')}]}
        material = await checkpoint.reattach_material(metadata, None, Workspace())
        self.assertEqual(len(reads), 1 + 10)  # the start kernel, then REATTACH_READS files
        self.assertEqual(len(set(reads)), len(reads))
        self.assertEqual([path for path, *_ in material['files']], [f'/workspace/n{n}.py' for n in range(5)])
        # n1.py was cut to 9 of its 900 lines: the listing says that it has the export.
        real = Workspace.files

        async def files(self):
            return [(path, at, 2 if path[-6:] in ('/n0.py', '/n1.py') else 1) for path, at, _ in await real(self)]
        Workspace.files, Workspace.cut = files, True
        for failing, note in ((), 'the last file you changed or checked that defines gemm; '), (
                ('/workspace/n0.py',), 'changed or checked; '):  # n0.py, changed later, could not be read
            Workspace.failing = failing
            material = await checkpoint.reattach_material(metadata, None, Workspace())
            self.assertEqual(material['files'][0][:3], ('/workspace/n1.py', note, 900))

        # Many newer files that only name the entry do not use up the reads.
        async def files(self):
            return [(path, at, 2 if path.endswith('/n1.py') else 1) for path, at, _ in (await real(self))[2:] + (await real(self))[1:2]]
        Workspace.files, Workspace.failing = files, ()
        material = await checkpoint.reattach_material(metadata, None, Workspace())
        self.assertEqual(material['files'][0][0], '/workspace/n1.py')

    async def test_a_file_written_just_before_the_clock_restarts_is_recent(self):
        files = {'/workspace/helper.py': (9.9, 'x = 1\n'), '/workspace/old.py': (2, 'x = 2\n')}
        material = await self.material(files, [(10, 'ls')])
        self.assertEqual([path for path, *_ in material['files']], ['/workspace/helper.py'])

    def test_kernel_block_fits_its_cap_and_marks_the_gap(self):
        from .compaction import REATTACH_KERNEL, _numbered, reattach_block
        kernel = _numbered(''.join(f'kernel line {n}\n' for n in range(1, 401)))
        material = {'files': [('/workspace/kernel.py', '', 400, kernel, False)],
                    'check': 'Latest check result (turn 3, evaluate):\n{"status": "failed"}', 'record': False}
        for cap in (9000, 1500):
            text = reattach_block('kernel', material, cap, self.tokenizer)
            self.assertLessEqual(len(self.tokenizer.encode(text)), cap)
            shown = len(re.findall(r'^kernel line \d+$', text, re.M))
            self.assertEqual(shown == 400, cap == 9000)
            count = 'all 400' if cap == 9000 else f'{shown} of 400'
            self.assertTrue(text.startswith(REATTACH_KERNEL + f'\n\n--- /workspace/kernel.py (current content, {count} '
                                            'lines) ---\nkernel line 1\n'))
            self.assertEqual(cap == 1500, 'not shown ...]\nkernel line' in text)
            self.assertTrue(text.endswith('kernel line 400\n\nLatest check result (turn 3, evaluate):\n{"status": "failed"}'))

    def test_recent_block_puts_the_draft_first_and_others_whole_or_not_at_all(self):
        from .compaction import REATTACH_CHECK_ONLY, REATTACH_RECENT, _numbered, reattach_block
        file = lambda name, n, whole: (f'/workspace/{name}', '', n,  # noqa: E731
                                       _numbered(f'{name} line\n' * n), whole)
        material = {'files': [file('draft', 100, False), file('kernel.py', 100, False), file('large', 100, True),
                              file('small', 3, True)], 'record': True}
        paths = lambda text: re.findall(r'^--- /workspace/(\S+) ', text, re.M)  # noqa: E731
        text = reattach_block('recent', material, 9000, self.tokenizer)
        self.assertTrue(text.startswith(REATTACH_RECENT + '\n\n--- /workspace/draft'))
        self.assertEqual(paths(text), ['draft', 'kernel.py', 'large', 'small'])
        self.assertNotIn('not shown', text)
        text = reattach_block('recent', material, 3600, self.tokenizer)
        self.assertEqual(paths(text), ['draft', 'kernel.py', 'small'])
        self.assertNotIn('not shown', text)
        for cap in range(300, 3000, 7):  # The draft is always there, cut in its middle when it has to be.
            text = reattach_block('recent', material, cap, self.tokenizer)
            self.assertLessEqual(len(self.tokenizer.encode(text)), cap)
            self.assertEqual(paths(text)[:2], ['draft', 'kernel.py'][:2 if cap >= 606 else 1])
        # A long draft is cut to leave a third for kernel.py; what a short kernel.py does not need is the draft's.
        for lines, least in ((100, 900), (3, 2600)):
            material['files'][:2] = [file('draft', 1000, False), file('kernel.py', lines, False)]
            text = reattach_block('recent', material, 3000, self.tokenizer)
            self.assertEqual(paths(text), ['draft', 'kernel.py'] + ['small'] * (len(paths(text)) - 2))
            draft, kernel = text[text.index('--- /workspace/draft'):].split('--- /workspace/kernel')
            self.assertGreater(len(kernel if lines == 100 else draft), least)
        self.assertIsNone(reattach_block('recent', {'files': [], 'record': True}, 6000, self.tokenizer))
        self.assertEqual(reattach_block('recent', {'files': [], 'check': 'C'}, 6000, self.tokenizer), REATTACH_CHECK_ONLY + '\n\nC')

    async def episode(self, actions, checkpoint, files, **kwargs):
        """An episode whose sandbox's workspace holds `files` ({name: text}); the workspace script runs
        for real on them."""
        import tempfile
        from pathlib import Path
        from .compaction import WORKSPACE_SCRIPT
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        for name, text in files.items():
            (root / name).write_text(text)
        tokenizer, generated, summaries = self.tokenizer, self.generated, self.summaries
        turns = [0]

        async def infer(ids, remaining):
            text = tokenizer.decode(ids)
            if text.startswith('<|im_start|>system\nWrite a factual'):
                summaries.append(text)
                body, reason = 'Checkpoint: kernel.py drafted.\nNext action: keep going.', 'stop'
            else:
                body, reason = actions(turns[0]), 'stop'
                turns[0] += 1
            tokens = tokenizer.encode(body)[:remaining]
            generated.extend(tokens)
            return {'meta_info': {'output_token_logprobs': [[-0.5, t, None] for t in tokens],
                                  'finish_reason': {'type': reason}, 'weight_version': '1'}}

        class Sandbox(Environment):
            async def run(self, command):
                if shlex.quote(WORKSPACE_SCRIPT) in command:
                    return ReattachTests.sandbox_run(command, root)
                self.commands.append(command)
                if command.startswith('cat > /workspace/'):
                    name, _, body = command.removeprefix('cat > /workspace/').partition(" <<'EOF'\n")
                    (root / name).write_text(body.removesuffix('EOF'))
                return {'exit_code': 0, 'output': 'ok'}

            async def artifact(self):
                return (root / 'kernel.py').read_text()

        async def evaluate(source, metadata):
            return {'correct': False, 'eligible': True, 'baseline_ms': 2., 'latency_ms': 1.,
                    'task_id': 'smoke', 'sha256': 'abc', 'failure_kind': 'correctness'}
        options = dict(max_context=9000, max_observation_tokens=1024, format_observation=qwen_observation,
                       tools=[{'type': 'function', 'function': {'name': 'run_command'}}],
                       instruction_text='Use tools.', compaction=checkpoint, max_generated_tokens=100000,
                       turn_closer='<|im_end|>', max_turns=12, max_turn_tokens=1500)
        self.sandbox = Sandbox()
        result = await run_episode(SimpleNamespace(), Sample(), tokenizer, infer, self.sandbox, evaluate,
                                   **{**options, **kwargs})
        CompactionTests.assert_exact(self, result)
        return result

    def script(self, n):
        if n == 0:
            return tool_call('run_command', command="cat > /workspace/kernel.py <<'EOF'\n" + 'KERNEL BODY\n' * 40 + 'EOF')
        if n == 1:
            return tool_call('run_command', command="cat > /workspace/k2.py <<'EOF'\ndef gemm(A):\n" + '    DRAFT\n' * 40 + 'EOF')
        if n == 2:
            return tool_call('evaluate')
        if n == 3:
            return tool_call('run_command', command="cat > /workspace/debug.py <<'EOF'\nimport k2\nEOF")
        return tool_call('run_command', command='echo step %d ' % n + 'x' * 800)

    FILES = {'start_kernel.py': 'def gemm(A): pass\n'}

    def live_resume(self, result):
        text = self.tokenizer.decode(result.tokens)
        return text[text.index('Checkpoint: kernel.py drafted'):]

    async def test_recent_restores_the_draft_then_kernel_then_others(self):
        from .compaction import REATTACH_RECENT_CHECK
        checkpoint = Checkpoint(turn_tokens=1500, max_compactions=1, tail_bound=True, retry=True, reattach='recent')
        with mock.patch('examples.tirx_agent.core.kernel_entry', return_value='gemm'):
            result = await self.episode(self.script, checkpoint, self.FILES)
        compaction = result.metadata['tirx_compactions'][0]
        self.assertTrue(compaction['landed'])
        live = self.live_resume(result)
        self.assertIn(REATTACH_RECENT_CHECK + '\n\n--- /workspace/k2.py (the last file you changed or checked that '
                      'defines gemm and differs from the start kernel; current content, all 41 lines) ---\ndef gemm(A):\n' + '    DRAFT\n' * 40
                      + '\n--- /workspace/kernel.py (current content, all 40 lines) ---\n' + 'KERNEL BODY\n' * 40
                      + '\n--- /workspace/debug.py (changed or checked; current content, 1 line) ---\nimport k2\n\n'
                      'Latest check result (turn 3, evaluate):\n{"candidate": 1', live)
        self.assertNotIn('start_kernel', live)
        self.assertEqual(compaction['reattach']['files'], [f'/workspace/{n}.py' for n in ('k2', 'kernel', 'debug')])
        # The resumed window, restored files included, still leaves room for a whole turn.
        self.assertLess(compaction['resume_tokens'], checkpoint.trigger(9000))

    async def test_a_second_compaction_lists_only_files_changed_since_the_first(self):
        written = []

        def script(n):
            if len(self.summaries) == 1 and not written:
                written.append(n)
                time.sleep(0.5)
                return tool_call('run_command', command="cat > /workspace/late.py <<'EOF'\nimport kernel\nEOF")
            return self.script(n)
        checkpoint = Checkpoint(turn_tokens=1500, max_compactions=2, tail_bound=True, retry=True, reattach='recent')
        with mock.patch('examples.tirx_agent.core.kernel_entry', return_value='gemm'), \
                mock.patch('examples.tirx_agent.compaction.REATTACH_SLACK', 0.2):  # the whole episode takes about 1 s
            result = await self.episode(script, checkpoint, self.FILES, max_turns=40)
        first, second = [[path.removeprefix('/workspace/') for path in c['reattach']['files']]
                         for c in result.metadata['tirx_compactions'][:2]]
        self.assertEqual(first, ['k2.py', 'kernel.py', 'debug.py'])
        self.assertEqual(second, ['k2.py', 'kernel.py', 'late.py'])

    async def test_kernel_restores_kernel_and_the_latest_check(self):
        checkpoint = Checkpoint(turn_tokens=1500, max_compactions=1, tail_bound=True, retry=True, reattach='kernel')
        result = await self.episode(self.script, checkpoint, self.FILES)
        live = self.live_resume(result)
        self.assertIn('Latest check result (turn 3, evaluate):\n{"candidate": 1', live)
        self.assertIn('--- /workspace/kernel.py (current content, all 40 lines) ---', live)
        self.assertNotIn('DRAFT', live)
        self.assertTrue(result.metadata['tirx_compactions'][0]['reattach']['check'])

    async def test_the_block_takes_at_most_half_the_room_below_the_trigger(self):
        files = {**self.FILES, 'kernel.py': 'KERNEL BODY LINE OF CODE\n' * 400}
        script = lambda n: self.script(n) if n else tool_call('run_command', command='ls')  # noqa: E731
        checkpoint = Checkpoint(turn_tokens=1500, max_compactions=1, tail_bound=True, retry=True,
                                reattach='recent', reattach_tokens=100000)
        result = await self.episode(script, checkpoint, files)
        compaction = result.metadata['tirx_compactions'][0]
        trigger = checkpoint.trigger(9000)
        without = compaction['resume_tokens'] - compaction['reattach']['tokens']
        self.assertGreater(compaction['reattach']['tokens'], 0)
        self.assertLessEqual(compaction['reattach']['tokens'], (trigger - without) // 2 + 50)
        self.assertLess(compaction['resume_tokens'], trigger)
        live = self.tokenizer.decode(result.tokens)
        self.assertRegex(live, r'KERNEL BODY LINE OF CODE\n\[\.\.\. lines \d+-\d+ not shown \.\.\.\]\nKERNEL')
        # After the resumed window, the next turn still had room for a whole turn and its observation.
        later = [g for g in result.metadata['tirx_generations'] if g['context_segment'] > 0]
        self.assertTrue(later)
        self.assertLessEqual(later[0]['active_context_tokens'], 9000)

    async def test_off_by_default(self):
        result = await self.episode(self.script, Checkpoint(turn_tokens=1500, max_compactions=1, tail_bound=True,
                                                            retry=True), self.FILES)
        self.assertNotIn('Restored by the controller', self.tokenizer.decode(result.tokens))
        self.assertNotIn('reattach', result.metadata['tirx_compactions'][0])
        self.assertFalse(any('request = json.loads' in c for c in self.sandbox.commands))

    def test_invalid_reattach_is_refused(self):
        for options in ({'reattach': 'all'}, {'reattach': 'recent', 'reattach_tokens': 0}):
            with self.subTest(**options), self.assertRaises(ValueError):
                Checkpoint(**options)


class KernelProbeMessageTests(unittest.TestCase):
    def test_ctl2_configs_are_the_fixes_configs_plus_one_key(self):
        root = PROMPT.parents[1] / 'rl'
        load = lambda name: json.loads((root / f'{name}-config.json').read_text())  # noqa: E731
        fixes, six = load('v11-edit-compaction-fixes'), load('v11-edit-compaction-fixes-6k')
        self.assertEqual(six, {**fixes, 'turn_generation_tokens': 6144})
        self.assertEqual(load('v11-ctl2-think'), {**fixes, 'thinking_budget': 6144})
        self.assertEqual(fixes['turn_generation_tokens'], 12288)
        self.assertEqual(load('v11-ctl2-reattach-kernel'), {**six, 'reattach': 'kernel'})
        self.assertEqual(load('v11-ctl2-reattach-recent'), {**six, 'reattach': 'recent'})
        self.assertEqual(load('v11-ctl2-parse'), {**six, 'kernel_probe': True})
        self.assertEqual(load('v11-ctl3-workflow'), {**six, 'workflow_note': True})

    def test_a_long_keyword_attribute_message_is_not_cut(self):
        from .core import KERNEL_PROBE_FAILED, kernel_probe_result
        line = 'value = txl.ptx.ld.global.v4.b32(' + ', '.join(f'operand_{n}' for n in range(14)) + ')'
        message = (f'line 12: `{line[:160]}`: `global` is a Python keyword, so `.global` cannot be an attribute name '
                   'and the file does not parse. In txl.ptx and T.ptx, a part of a PTX name that is a Python keyword '
                   'is written with a trailing underscore (`.global_`); the subscript form '
                   'txl.ptx["<family>.<modifiers>"] takes the parts as one dotted string, keywords as written.')
        self.assertGreater(len(message), 500)
        output = 'kernel-probe ' + json.dumps({'status': 'failed', 'stage': 'source_contract',
                                               'failure_kind': 'source_contract', 'error': message})
        text, _ = kernel_probe_result({'exit_code': 0, 'timed_out': False, 'output': output})
        self.assertEqual(text, KERNEL_PROBE_FAILED.format(stage='source_contract', error=message))



class ExportCheckTests(unittest.IsolatedAsyncioTestCase):
    """export_check: an evaluate of a kernel.py with no export is answered without an evaluation."""
    PARTIAL = ('import tirx_kernels.tirx_lite as txl\n\n\ndef make():\n    @txl.kernel()\n'
               '    def k(A, B, C):\n        pass\n    return k\n')

    def test_missing_export_names_the_entry_and_where_the_file_ends(self):
        from .core import missing_export
        self.assertEqual(missing_export(self.PARTIAL, 'gemm'),
                         '/workspace/kernel.py has no export: no module-level `def gemm(...)` (the inline form) and '
                         'no module-level `gemm = make(...)` assignment (the factory form). The file ends at line 8, '
                         'inside `def make(...)`. It was not evaluated; finish the file, then evaluate again.')
        for exported in (self.PARTIAL + 'gemm = make()\n', self.PARTIAL + 'gemm = 3\n',
                         'def gemm(A, B, C):\n    pass\n', self.PARTIAL + 'gemm: int = make()\n'):
            self.assertIsNone(missing_export(exported, 'gemm'))
        self.assertIsNone(missing_export(self.PARTIAL + 'def broken(:\n', 'gemm'))  # does not parse: evaluated
        self.assertIn('ends at line 1.', missing_export('X = 1\n\n', 'gemm'))

    def test_entry_of_a_task(self):
        from .core import kernel_entry
        from . import task_registry
        self.assertEqual(kernel_entry({'task': 'gemm'}), 'gemm')
        name, task = next(iter(task_registry.tasks().items()))
        self.assertEqual(kernel_entry({'task': name}), task.entry)
        self.assertIsNone(kernel_entry({'task': 'no_such_task'}))
        self.assertIsNone(kernel_entry({}))

    async def run_one(self, source, **options):
        sample, tokenizer, requests, judged = Sample(), Tokenizer(), [], []
        sample.metadata['task'] = 'gemm'
        env = Environment()
        env.source = source
        actions = ['{"name":"evaluate","arguments":{}}']

        async def infer(ids, remaining):
            requests.append(ids)
            tokens = tokenizer.encode(actions.pop(0) if actions else '{"name":"submit","arguments":{}}')
            return {"meta_info": {"output_token_logprobs": [[-0.3, t, None] for t in tokens],
                                  "finish_reason": {"type": "stop"}}}

        async def evaluate(text, metadata):
            judged.append(text)
            return {'correct': False, 'eligible': False, 'failure_kind': 'source_contract', 'error': 'Export gemm',
                    'evaluated_by': 'cpu_gate'}
        result = await run_episode(None, sample, tokenizer, infer, env, evaluate, max_turns=2, **options)
        return result, judged, bytes(requests[1]).decode()

    async def test_no_export_is_answered_without_an_evaluation(self):
        from .core import missing_export
        result, judged, shown = await self.run_one(self.PARTIAL, export_check=True)
        self.assertEqual(judged, [])
        self.assertEqual(result.metadata['tirx_candidates'], [])
        self.assertIn(json.dumps({'error': missing_export(self.PARTIAL, 'gemm')}), shown)

    async def test_off_by_default_and_exported_files_are_evaluated(self):
        result, judged, _ = await self.run_one(self.PARTIAL)
        self.assertEqual(judged, [self.PARTIAL])
        self.assertEqual(len(result.metadata['tirx_candidates']), 1)
        exported = self.PARTIAL + 'gemm = make()\n'
        result, judged, _ = await self.run_one(exported, export_check=True)
        self.assertEqual(judged, [exported])


class QwenCloseTests(ThinkingBudgetTests):
    """thinking_budget_close 'qwen', cut_turn_close 'template', compaction_reasoning 'empty' and
    reasoning_effort (all off by default)."""
    # Inherits ThinkingBudgetTests' tests, so the bare close keeps passing beside these.

    async def test_the_qwen_phrase_closes_thinking_untrained_and_the_turn_continues(self):
        from .core import QWEN_THINK_STOP, THINK_CLOSE, THINK_CLOSES
        self.assertEqual(THINK_CLOSES['bare'], THINK_CLOSE)
        self.assertEqual(QWEN_THINK_STOP, '\n\nConsidering the limited time by the user, I have to give the '
                                          'solution based on the thinking directly now.\n</think>\n\n')
        call = tool_call('run_command', command='write')

        def chunks(n, text, remaining):
            if n == 0:
                return 'r' * remaining, 'length'
            return (call, 'stop') if n == 1 else (tool_call('submit'), 'stop')
        result = await self.episode(chunks, think_close=QWEN_THINK_STOP)
        close = self.tokenizer.encode(QWEN_THINK_STOP)
        self.assertTrue(self.requests[1][0].endswith('r' * 300 + QWEN_THINK_STOP))
        self.assertEqual(self.requests[1][1], 1000 - 300)  # the inserted phrase does not count
        event = result.metadata['tirx_events'][0]
        self.assertEqual(event['thinking_closed_by_controller'], len(close))
        self.assertEqual(event['action'], {'name': 'run_command', 'arguments': {'command': 'write'}})
        response, mask, logps = self.response(result), result.loss_mask, result.rollout_log_probs
        self.assertEqual(response[300:300 + len(close)], close)
        self.assertEqual(mask[:300], [1] * 300)
        self.assertEqual(mask[300:300 + len(close)], [0] * len(close))
        self.assertEqual(logps[300:300 + len(close)], [0.0] * len(close))
        n = len(self.tokenizer.encode(call))
        self.assertEqual(mask[300 + len(close):300 + len(close) + n], [1] * n)

    def closer(self, result, turn=0):
        """The untrained tokens between turn `turn`'s last sampled token and its observation."""
        text = self.tokenizer.decode(result.tokens)
        observation = text.index('\n<|im_start|>user\n<tool_response>')
        return text[:observation]

    async def test_a_cut_turn_with_open_thinking_is_closed_as_the_template_closes_it(self):
        from .core import THINK_CLOSE
        def chunks(n, text, remaining):
            return ('r' * remaining, 'length') if n == 0 else (tool_call('submit'), 'stop')
        for close, expected in (('bare', '<|im_end|>'), ('template', THINK_CLOSE + '<|im_end|>')):
            with self.subTest(close=close):
                self.generated = []
                result = await self.episode(chunks, thinking_budget=None, cut_turn_close=close)
                event = result.metadata['tirx_events'][0]
                self.assertTrue(event['turn_cut'])
                self.assertEqual(event.get('cut_close'), 'think' if close == 'template' else None)
                self.assertTrue(self.closer(result).endswith('r' * 1000 + expected))
                response, mask = self.response(result), result.loss_mask
                closer = self.tokenizer.encode(expected)
                self.assertEqual(response[1000:1000 + len(closer)], closer)
                self.assertEqual(mask[:1000], [1] * 1000)
                self.assertEqual(mask[1000:1000 + len(closer)], [0] * len(closer))
                # The explanation is in the tool_response only.
                self.assertIn('1000-token generation limit', self.tokenizer.decode(result.tokens))

    async def test_a_cut_after_the_thinking_closed_keeps_the_bare_turn_end(self):
        from .core import QWEN_THINK_STOP
        partial = 'r' * 100 + '</think>\n\n<tool_call>{"name": "run_command", "arguments": {"command": "'

        def chunks(n, text, remaining):
            if n == 0:
                return (partial + 'c' * remaining)[:remaining], 'length'
            return tool_call('submit'), 'stop'
        result = await self.episode(chunks, thinking_budget=None, cut_turn_close='template')
        event = result.metadata['tirx_events'][0]
        self.assertTrue(event['turn_cut'])
        self.assertNotIn('cut_close', event)
        self.assertTrue(self.closer(result).endswith('c<|im_end|>'))
        # Also after the controller's own close: the budget phrase, then a cut action.
        self.generated, self.requests = [], []
        result = await self.episode(lambda n, text, r: ('r' * r, 'length') if n < 3 else (tool_call('submit'), 'stop'),
                                    think_close=QWEN_THINK_STOP, cut_turn_close='template')
        self.assertNotIn('cut_close', result.metadata['tirx_events'][0])
        self.assertEqual(self.closer(result).count('</think>'), 1)
        self.assertTrue(self.closer(result).endswith('r<|im_end|>'))

    async def test_an_unknown_cut_turn_close_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'cut_turn_close'):
            await self.episode(lambda n, text, r: (tool_call('submit'), 'stop'), cut_turn_close='tag')

    def test_compaction_can_leave_the_templates_empty_thinking(self):
        from .compaction import REASONING_DROPPED_NOTE
        tokenizer = QwenTokenizer()
        call = tool_call('run_command', command='c' * 300)
        observation = tokenizer.encode(qwen_observation({'output': 'o' * 500}))
        # A turn as the context holds it (its '<think>\n' opener is in the header before it), and one
        # whose ids start with the opener.
        for opener in ('', '<think>\n'):
            assistant = tokenizer.encode(opener + 'r' * 6000 + '\n</think>\n\n' + call)
            with self.subTest(opener=opener):
                marked = tokenizer.decode(bound_exchange(assistant + observation, len(assistant), 4096, tokenizer))
                self.assertIn(REASONING_DROPPED, marked)  # the default is unchanged
                empty = tokenizer.decode(bound_exchange(assistant + observation, len(assistant), 4096, tokenizer,
                                                        reasoning='empty'))
                self.assertEqual(empty, opener + '\n</think>\n\n' + call + qwen_observation({'output': 'o' * 500}))
                self.assertNotIn('[', empty.split('<tool_call>')[0])
                self.assertEqual(('<think>\n' if not opener else '') + empty[:len(opener) + 11],
                                 '<think>\n\n</think>\n\n')
        # The resume message says so once, outside the assistant turn, only when it happened.
        checkpoint = Checkpoint(tail_bound=True, reasoning='empty')
        checkpoint.tail, checkpoint.tail_generated = [assistant + observation], [len(assistant)]
        checkpoint.kept_tail(tokenizer)
        self.assertTrue(checkpoint.reasoning_dropped)
        message = checkpoint.resume_message('note', [{'role': 'user', 'content': 'task'}], dropped=True)
        self.assertEqual(message.count(REASONING_DROPPED_NOTE), 1)
        checkpoint.tail, checkpoint.tail_generated = [assistant[:100] + observation], [100]
        checkpoint.kept_tail(tokenizer)
        self.assertFalse(checkpoint.reasoning_dropped)
        self.assertNotIn(REASONING_DROPPED_NOTE, Checkpoint(tail_bound=True).resume_message('note', [{'role': 'user', 'content': 'task'}]))
        with self.assertRaisesRegex(ValueError, 'compaction_reasoning'):
            Checkpoint(reasoning='none')

    async def test_reasoning_effort_reaches_every_rendered_system_block(self):
        calls = []
        base = QwenTokenizer

        class Recording(base):
            def apply_chat_template(self, messages, **kwargs):
                calls.append(([m['role'] for m in messages], kwargs))
                return super().apply_chat_template(messages, **kwargs)
        self.tokenizer = Recording()
        checkpoint = Checkpoint(.5, tail_tokens=0, max_compactions=1, tail_bound=True, retry=True,
                                reasoning='empty', turn_tokens=1000)

        def chunks(n, text, remaining):
            if text.startswith('<|im_start|>system\nWrite a factual'):
                return '1. Next action\n- evaluate kernel.py after the write', 'stop'
            if n < 6:
                return 'r' * 400 + '</think>' + tool_call('run_command', command='write ' + 'x' * 2000), 'stop'
            return tool_call('submit'), 'stop'
        for effort in (None, 'medium'):
            with self.subTest(effort=effort):
                calls.clear()
                self.generated, self.requests = [], []
                checkpoint = Checkpoint(.5, tail_tokens=0, max_compactions=1, tail_bound=True, retry=True,
                                        reasoning='empty', turn_tokens=1000)
                options = {} if effort is None else {'reasoning_effort': effort}
                result = await self.episode(chunks, thinking_budget=None, compaction=checkpoint, max_turns=8,
                                            max_context=8000, **options)
                self.assertTrue(result.metadata['tirx_compactions'][0]['landed'])
                systems = [kwargs for roles, kwargs in calls if 'system' in roles]
                self.assertGreater(len(systems), 3)  # the episode, the summary request, the resumed context
                for kwargs in systems:
                    self.assertEqual(kwargs.get('reasoning_effort'), effort)
                    if effort is None:
                        self.assertNotIn('reasoning_effort', kwargs)

    def test_v12c_arm_configs_are_nocut_plus_their_keys(self):
        root = PROMPT.parents[1] / 'rl'
        load = lambda name: json.loads((root / f'{name}-config.json').read_text())  # noqa: E731
        nocut = load('v12-probe-nocut')
        budget = {'thinking_budget': 4608, 'thinking_budget_close': 'qwen', 'cut_turn_close': 'template',
                  'compaction_reasoning': 'empty'}
        self.assertEqual(load('v12-probe-nocut-effortmed'), {**nocut, 'reasoning_effort': 'medium'})
        self.assertEqual(load('v12-probe-nocut-qbudget'), {**nocut, **budget})
        self.assertEqual(load('v12-probe-nocut-effortmed-qbudget'),
                         {**nocut, 'reasoning_effort': 'medium', **budget})
        self.assertLess(budget['thinking_budget'], nocut['turn_generation_tokens'])
        for key in ('reasoning_effort', 'thinking_budget', 'thinking_budget_close', 'cut_turn_close',
                    'compaction_reasoning'):
            self.assertNotIn(key, nocut)



class LongContextCompactionTests(unittest.IsolatedAsyncioTestCase):
    """compaction_fit_summary, compaction_skip, tail_exchanges and state_record v2 (all off by default)."""
    SUMMARY = ControllerFixTests.SUMMARY
    setUp = ControllerFixTests.setUp
    episode = ControllerFixTests.episode

    @staticmethod
    def long_context(**options):
        return Checkpoint(**{'trigger_fraction': .95, 'turn_tokens': 6144, 'tail_bound': True, 'retry': True,
                             'summary_tokens': 4096, **options})

    # A. Compact later: the trigger and the skip.

    def test_fit_summary_trigger_leaves_room_for_a_turn_an_observation_and_the_summary(self):
        # Off: min(0.95 x context, context - turn - 512); a large observation can then take the summary's room.
        self.assertEqual(self.long_context().trigger(131072), 131072 - 6144 - 512)
        fit = self.long_context(fit_summary=True)
        self.assertEqual(fit.summary_room, 1024 + 4096)
        self.assertEqual(fit.trigger(131072), 131072 - 6144 - 4096 - 1024 - 4096)
        self.assertEqual(fit.trigger(262144), 262144 - 6144 - 4096 - 1024 - 4096)
        self.assertEqual(self.long_context(fit_summary=True, summary_tokens=1024).trigger(262144), .95 * 262144)
        # The largest exchange from just below the trigger still leaves the whole summary call.
        self.assertLessEqual(fit.trigger(131072) + 6144 + 4096 + fit.summary_room, 131072)
        thinking = self.long_context(fit_summary=True, thinking=True)
        self.assertGreater(thinking.summary_room, fit.summary_room + 1024)
        # The defaults are unchanged.
        self.assertEqual(Checkpoint(turn_tokens=6144).trigger(32768), .8 * 32768)
        self.assertEqual(Checkpoint(turn_tokens=6144, tail_bound=True).trigger(32768), 32768 - 6144 - 512)
        with self.assertRaisesRegex(ValueError, 'per-turn generation cap'):
            Checkpoint(fit_summary=True)

    def test_skip_reason(self):
        checkpoint = self.long_context(skip=True)
        # Under 2 x summary_tokens generated tokens left: skip, whatever the window.
        self.assertEqual(checkpoint.skip_reason(125000, 8191, 131072, 50000, 50000)[0], 'budget')
        # 20000 generated tokens at a ratio of 2 grow the window by 40000; the margin is 4096.
        self.assertEqual(checkpoint.skip_reason(80000, 20000, 131072, 50000, 50000), ('fits', 120000))
        self.assertEqual(checkpoint.skip_reason(86976, 20000, 131072, 50000, 50000), ('fits', 126976))
        self.assertEqual(checkpoint.skip_reason(86977, 20000, 131072, 50000, 50000), (None, 126977))
        self.assertEqual(checkpoint.skip_reason(120000, 30000, 131072, 0, 0), (None, None))

    @staticmethod
    def past_trigger(window, generated, observed):
        sample = Sample()
        sample.tokens = [1] * window
        sample.response_length = generated + observed
        sample.loss_mask = [1] * generated + [0] * observed
        sample.rollout_log_probs = [0.0] * (generated + observed)
        sample.metadata = {'tirx_events': [{}] * 30}
        return sample

    def test_a_skipped_exchange_does_not_compact_and_is_recorded(self):
        async def infer(ids, budget):
            raise AssertionError('reached the summary request')
        checkpoint = self.long_context(fit_summary=True, skip=True)
        sample = self.past_trigger(120000, 40000, 40000)
        asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, 5000))
        self.assertEqual(checkpoint.attempts, 0)
        self.assertEqual(sample.metadata['tirx_compaction_skips'],
                         [{'turn': 30, 'window': 120000, 'generated_left': 5000, 'projected_window': 130000,
                           'reason': 'budget'}])

    def test_skip_decisions_past_the_trigger(self):
        async def infer(ids, budget):
            raise RuntimeError('summary')
        # The trigger is 115712; the margin 4096.
        for budget, generated, observed, compacts in ((5000, 40000, 40000, False),   # budget
                                                      (9000, 40000, 0, False),       # fits: 116000 + 9000
                                                      (9000, 40000, 40000, True),    # 116000 + 18000 does not
                                                      (30000, 40000, 0, True)):      # 146000 does not
            with self.subTest(budget=budget, observed=observed):
                checkpoint = self.long_context(fit_summary=True, skip=True)
                sample = self.past_trigger(116000, generated, observed)
                if compacts:
                    with self.assertRaises(Exception):
                        asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, budget))
                    self.assertEqual(checkpoint.attempts, 0)  # It got to the summary request.
                    self.assertNotIn('tirx_compaction_skips', sample.metadata)
                else:
                    asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, budget))
                    self.assertEqual(len(sample.metadata['tirx_compaction_skips']), 1)
                # Without compaction_skip every one of them goes to the summary request.
                quiet = self.long_context(fit_summary=True)
                sample = self.past_trigger(116000, generated, observed)
                with self.assertRaises(Exception):
                    asyncio.run(quiet.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, budget))
                self.assertNotIn('tirx_compaction_skips', sample.metadata)
        # Below the trigger nothing is recorded; a forced compaction is never skipped.
        checkpoint = self.long_context(fit_summary=True, skip=True)
        sample = self.past_trigger(100000, 40000, 0)
        asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, 5000))
        self.assertNotIn('tirx_compaction_skips', sample.metadata)
        with self.assertRaises(Exception):
            asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, 5000, force=True))
        self.assertNotIn('tirx_compaction_skips', sample.metadata)

    def script(self, n, remaining):
        if n % 2 == 0:
            return ('<think>' + 'r' * 200 + '</think>'
                    + tool_call('run_command', command='step %d ' % n + 'x' * 300)), 'stop'
        return tool_call('run_command', command='cat /opt/big%d.md' % n), 'stop'

    async def run_late(self, checkpoint, **kwargs):
        def summary(n):
            return '1. Workspace\n- kernel.py drafted\n2. Next action\n- ' + 'n' * 1200, 'stop'
        options = dict(output='o' * 3000, max_context=16000, max_observation_tokens=1024, max_turn_tokens=600,
                       max_turns=40)
        return await self.episode(self.script, summary, checkpoint, **{**options, **kwargs})

    async def test_fit_summary_gets_every_summary_its_whole_cap(self):
        options = dict(turn_tokens=600, max_compactions=4, tail_bound=True, retry=True, summary_tokens=400,
                       observation_tokens=1024)
        result = await self.run_late(Checkpoint(.95, **options))
        # Without the reserve, a large observation after a late trigger leaves less than the cap, or no
        # room for the request at all (the controller's note replaces the summary).
        self.assertTrue(any(cap < 400 for _, cap in self.summaries)
                        or any(c['fallback'] for c in result.metadata['tirx_compactions']))
        self.summaries.clear()
        self.generated = []
        fit = Checkpoint(.95, fit_summary=True, **options)
        result = await self.run_late(fit)
        self.assertEqual(fit.trigger(16000), 16000 - 600 - 1024 - 1024 - 400)
        self.assertTrue(self.summaries)
        self.assertTrue(all(cap == 400 for _, cap in self.summaries))
        compactions = result.metadata['tirx_compactions']
        self.assertTrue(all(c['landed'] and not c['fallback'] for c in compactions))
        self.assertTrue(all(c['resume_tokens'] < fit.trigger(16000) for c in compactions))

    async def test_skip_spares_the_summary_near_the_end_of_the_budget(self):
        options = dict(turn_tokens=600, max_compactions=4, tail_bound=True, retry=True, summary_tokens=1500,
                       observation_tokens=1024)
        for skip in (False, True):
            with self.subTest(skip=skip):
                self.summaries.clear()
                self.generated = []
                checkpoint = Checkpoint(.5, fit_summary=True, skip=skip, **options)
                result = await self.run_late(checkpoint, max_generated_tokens=2900)
                if skip:
                    self.assertEqual(self.summaries, [])
                    self.assertNotIn('tirx_compactions', result.metadata)
                    skips = result.metadata['tirx_compaction_skips']
                    self.assertTrue(skips)
                    self.assertEqual({s['reason'] for s in skips}, {'budget'})
                    self.assertIn(result.metadata['tirx_termination'], ('generated_token_limit', 'context_limit'))
                else:
                    self.assertTrue(self.summaries)
                    self.assertNotIn('tirx_compaction_skips', result.metadata)

    # B. Keep more after a compaction.

    def test_tail_exchanges_bounds_how_many_exchanges_the_tail_keeps(self):
        async def infer(ids, budget):
            raise AssertionError('no compaction below the trigger')
        for count, kept in ((None, 4), (8, 8), (16, 10)):
            checkpoint = Checkpoint(turn_tokens=600, tail_tokens=100000, tail_bound=True,
                                    **({} if count is None else {'tail_exchanges': count}))
            sample = Sample()
            sample.tokens, sample.metadata = [], {}
            for _ in range(10):
                start = len(sample.tokens)
                sample.tokens += [7] * 100
                asyncio.run(checkpoint.after_exchange(sample, start, infer, QwenTokenizer(), [], {}, 10 ** 6, 10 ** 6,
                                                      generated=50))
            self.assertEqual(len(checkpoint.kept_tail(QwenTokenizer())), kept)
        for bad in (0, True, 2.0):
            with self.assertRaisesRegex(ValueError, 'tail_exchanges'):
                Checkpoint(tail_exchanges=bad)

    # C. The verified record.

    @staticmethod
    def record_metadata():
        source = 'import tirx\n' + 'x = 1\n' * 30
        sha = __import__('hashlib').sha256(source.encode()).hexdigest()
        best = {'candidate': 1, 'latency_ms': 0.5, 'speedup': 2.0}
        passed = {'candidate': 1, 'status': 'passed', 'latency_ms': 0.5, 'torch_ms': 1.0, 'speedup': 2.0,
                  'best': best}
        failed = {'candidate': 2, 'status': 'failed', 'stage': 'correctness', 'message': 'case big failed',
                  'details': {'failed_case': {'name': 'big', 'max_abs_error': 3.5}}, 'best': best,
                  'next_step': 'Fix it.'}
        events = [{'action': {'name': 'run_command', 'arguments': {'command': "sed -n '1,9p' /opt/tirx-docs/G.md"}},
                   'observation': {'exit_code': 0, 'output': 'docs'}},
                  {'action': {'name': 'evaluate', 'arguments': {}},
                   'observation': {'episode_progress': {}, 'tool_result': passed}},
                  {'action': {'name': 'evaluate', 'arguments': {}},
                   'observation': {'episode_progress': {}, 'tool_result': failed}},
                  {'action': {'name': 'run_command', 'arguments': {'command': 'harness_check dump /workspace/dbg1.py'}},
                   'observation': {'episode_progress': {}, 'tool_result': {'exit_code': 1, 'output': 'scratch dump'}}}]
        return {'tirx_events': events, 'tirx_candidates': [{'sha256': 'f' * 64}, {'sha256': sha}]}, source

    @staticmethod
    def record(metadata, source, **kwargs):
        from .compaction import verified_record
        return verified_record(metadata, source, **{
            'tools': ['run_command', 'edit_file', 'evaluate', 'submit'], 'turns_used': 4, 'turns_total': 180,
            'generated_left': 50000, 'generated_total': 163840, 'compactions_used': 1, 'compactions_total': 8,
            'tokenizer': FourCharTokenizer(), **kwargs})

    def test_verified_record_keeps_the_speedup_over_the_start_kernel(self):
        from .core import tool_result, verified_incumbent
        metadata, source = self.record_metadata()
        report = {'correct': True, 'latency_ms': .5, 'baseline': 'Torch', 'baseline_ms': 1.}
        passed = tool_result(report, 1, {'id': 1, 'report': report}, start_ms=.6)
        self.assertEqual(passed, {'candidate': 1, 'status': 'passed', 'latency_ms': .5, 'speedup_over_start_kernel': 1.2,
                                  'best': {'candidate': 1, 'latency_ms': .5, 'speedup_over_start_kernel': 1.2}})
        self.assertEqual(verified_incumbent(passed)['speedup_over_start_kernel'], 1.2)
        metadata['tirx_events'][2]['observation']['tool_result'] = passed
        record = self.record(metadata, source)
        self.assertIn('"latency_ms": 0.5, "speedup_over_start_kernel": 1.2}', record)
        self.assertIn('candidate 1 (latency_ms 0.5, speedup_over_start_kernel 1.2).', record)
        self.assertNotIn('torch', record)

    def test_verified_record_states_the_checked_facts(self):
        from .compaction import RECORD_HEADER
        metadata, source = self.record_metadata()
        sha = __import__('hashlib').sha256(source.encode()).hexdigest()
        record = self.record(metadata, source)
        lines = record.split('\n')
        self.assertEqual(lines[0], RECORD_HEADER)
        self.assertIn('Where your note disagrees with this record, the record is correct', RECORD_HEADER)
        self.assertEqual(lines[1], '- Turns used: 4 of 180. Generated tokens left: 50000 of 163840. '
                                   'Compactions used: 1 of 8.')
        self.assertEqual(lines[2], '- Tools available in this episode: run_command, edit_file, evaluate, submit.')
        self.assertEqual(lines[3], f'- /workspace/kernel.py: {len(source)} bytes, 31 lines, sha256 {sha[:16]}.')
        self.assertEqual(lines[4], '- Last evaluate result (turn 3): {"candidate": 2, "status": "failed", '
                                   '"stage": "correctness", "message": "case big failed"}')
        self.assertEqual(lines[5], f'  /workspace/kernel.py is unchanged since then (evaluated bytes: sha256 '
                                   f'{sha[:16]}).')
        self.assertEqual(lines[6], '- Best passing candidate so far: candidate 1 (latency_ms 0.5, speedup 2.0).')
        self.assertEqual(lines[7], '- Candidates evaluated: 2.')
        self.assertIn('/opt/tirx-docs/G.md: 1', lines[8])
        # No check output of a scratch file, no excerpt of kernel.py.
        self.assertNotIn('dbg1', record)
        self.assertNotIn('import tirx', record)
        self.assertIn('  /workspace/kernel.py has changed since then', self.record(metadata, source + '# edit\n'))
        gone = self.record(metadata, None)
        self.assertIn('- /workspace/kernel.py: does not exist.', gone)
        self.assertIn('  /workspace/kernel.py does not exist now', gone)
        # A replay that has the digest but not the bytes.
        self.assertIn(f'- /workspace/kernel.py: sha256 {sha[:16]}.', self.record(metadata, None, digest=sha))
        empty = self.record({'tirx_events': [], 'tirx_candidates': []}, None)
        self.assertIn('- evaluate: not called yet in this episode.', empty)
        self.assertNotIn('Best passing', empty)

    def test_verified_record_passed_result_and_no_pass_yet(self):
        metadata, source = self.record_metadata()
        record = self.record({**metadata, 'tirx_events': metadata['tirx_events'][:2]}, source)
        self.assertIn('- Last evaluate result (turn 2): {"candidate": 1, "status": "passed", "latency_ms": 0.5, '
                      '"torch_ms": 1.0, "speedup": 2.0}', record)
        self.assertIn('has changed since then', record)
        failed = dict(metadata['tirx_events'][2])
        failed['observation'] = {'episode_progress': {}, 'tool_result': {
            **failed['observation']['tool_result'], 'best': None, 'message': 'm' * 2000}}
        record = self.record({**metadata, 'tirx_events': [failed]}, source)
        self.assertIn('- Best passing candidate so far: none has passed yet.', record)
        self.assertIn('chars cut]', record)
        self.assertLess(len(record), 2000)

    def test_verified_record_stays_within_its_limit(self):
        metadata, source = self.record_metadata()
        for n in range(60):
            metadata['tirx_events'].insert(0, {'action': {'name': 'run_command', 'arguments': {
                'command': f'cat /opt/very/long/path/to/documentation/file_{n}.md /opt/src/module_{n}.py'}},
                'observation': {'exit_code': 0, 'output': ''}})
        record = self.record(metadata, source)
        self.assertLessEqual(len(FourCharTokenizer().encode(record)), 600)
        self.assertIn('Best passing candidate so far: candidate 1', record)
        self.assertIn('Tools available in this episode', record)

    def test_v2_resume_message_has_the_record_instead_of_the_incumbent_line(self):
        for version, incumbent in (('v1', True), ('v2', False)):
            checkpoint = Checkpoint(prompt='v3', state=True, state_record=version)
            checkpoint.verified = {'candidate': 1, 'latency_ms': 0.5}
            text = checkpoint.resume_message('note', [], 'RECORD')
            self.assertEqual('Verified incumbent from tool feedback' in text, incumbent)
            self.assertIn('note\n\nRECORD', text)
        with self.assertRaisesRegex(ValueError, 'state_record'):
            Checkpoint(state_record='v2')
        with self.assertRaisesRegex(ValueError, 'state_record'):
            Checkpoint(state=True, state_record='v3')

    async def test_v2_episode_resumes_with_the_record_and_the_kernel_alone(self):
        from .compaction import RECORD_HEADER, REATTACH_KERNEL, REATTACH_KERNEL_ONLY
        checkpoint = Checkpoint(turn_tokens=1500, max_compactions=1, tail_bound=True, retry=True, reattach='kernel',
                                state=True, state_record='v2', reasoning='empty')
        result = await ReattachTests.episode(self, lambda n: ReattachTests.script(self, n), checkpoint,
                                             ReattachTests.FILES)
        live = ReattachTests.live_resume(self, result)
        self.assertIn(RECORD_HEADER, live)
        self.assertIn('- Tools available in this episode: run_command.', live)
        self.assertIn('- Last evaluate result (turn 3): {"candidate": 1, "status": "failed"', live)
        self.assertIn('/workspace/kernel.py is unchanged since then', live)
        self.assertIn(REATTACH_KERNEL_ONLY, live)
        self.assertNotIn(REATTACH_KERNEL, live)
        self.assertNotIn('Latest check result', live)
        self.assertNotIn('Verified incumbent', live)
        self.assertIn('--- /workspace/kernel.py (current content, all 40 lines) ---', live)
        compaction = result.metadata['tirx_compactions'][0]
        self.assertTrue(compaction['landed'])
        self.assertFalse(compaction['reattach']['check'])
        self.assertTrue(compaction['state'].startswith(RECORD_HEADER))

    # The RL config keys.

    def test_v12o_arm_pair_differs_only_by_the_compaction_changes(self):
        root = PROMPT.parents[1] / 'rl'
        load = lambda name: json.loads((root / f'{name}-config.json').read_text())  # noqa: E731
        baseline, changed = load('v12o-lc128'), load('v12oc-lc128')
        self.assertEqual(changed, {**baseline, 'trigger_fraction': 0.95, 'compaction_fit_summary': True,
                                   'compaction_skip': True, 'tail_tokens': 24576, 'last_exchange_tokens': 12288,
                                   'tail_exchanges': 16, 'reattach': 'kernel', 'reattach_tokens': 12288,
                                   'state_record': 'v2', 'compaction_reasoning': 'empty'})
        self.assertEqual(baseline['context_tokens'], 131072)
        self.assertIs(baseline['first_correct_compaction'], False)
        for key in ('trigger_fraction', 'compaction_fit_summary', 'compaction_skip', 'tail_tokens',
                    'last_exchange_tokens', 'tail_exchanges', 'reattach', 'state_record', 'compaction_reasoning',
                    'cut_turn_keep'):
            self.assertNotIn(key, baseline)
        self.assertIs(changed['cut_turn_note'], False)
        # The oc arm's Checkpoint: the trigger leaves room for the summary, and the summary cap is whole.
        from .generate import compaction_limits
        checkpoint = Checkpoint(**compaction_limits(changed), turn_tokens=6144, tail_bound=True, retry=True,
                                state=True, fit_summary=True, skip=True, state_record='v2', reattach='kernel',
                                reattach_tokens=12288, reasoning='empty')
        self.assertEqual(checkpoint.trigger(131072), 131072 - 6144 - 4096 - 1024 - 4096)
        self.assertLess(24576 + 12288 + 12288 + 600 + 4096 + 16384, checkpoint.trigger(131072))

    def test_config_keys(self):
        from .generate import compaction_limits
        self.assertEqual(compaction_limits({'compaction': True, 'tail_exchanges': 16}), {'tail_exchanges': 16})
        for bad in (0, True, 1.5):
            with self.assertRaises(ValueError):
                compaction_limits({'compaction': True, 'tail_exchanges': bad})



class LateCompactionTests(unittest.IsolatedAsyncioTestCase):
    """summary_budget_scale, budget_skip_tokens, resume_next_action, summary_references and
    keep_cut_notice (all off by default)."""
    SUMMARY = ControllerFixTests.SUMMARY
    setUp = ControllerFixTests.setUp
    episode = ControllerFixTests.episode
    past_trigger = staticmethod(LongContextCompactionTests.past_trigger)
    long_context = staticmethod(LongContextCompactionTests.long_context)
    NOTE = '1. Workspace\n- kernel.py drafted\n4. Next action\n- evaluate kernel.py'

    @staticmethod
    def read_facts(**options):
        return Checkpoint(prompt='v3', summary_order='state_first', read_facts=True, **options)

    # summary_budget_scale

    def test_summary_cap_scales_with_the_generated_tokens_left(self):
        checkpoint = self.read_facts(summary_tokens=4096, budget_scale=True)
        self.assertEqual(checkpoint.summary_cap(100000), 4096)
        self.assertEqual(checkpoint.summary_cap(16000), 2000)
        self.assertEqual(checkpoint.summary_cap(4000), 512)
        self.assertEqual(self.read_facts(summary_tokens=400, budget_scale=True).summary_cap(1000), 400)
        self.assertEqual(self.read_facts(summary_tokens=4096).summary_cap(4000), 4096)  # off by default
        # The request names the cap only when it is below the length it asks for.
        self.assertIn('at most about 1,000 tokens', checkpoint.request())
        self.assertEqual(checkpoint.request(2000), checkpoint.request())
        scaled = checkpoint.request(640)
        self.assertIn('at most about 640 tokens', scaled)
        self.assertNotIn('1,000', scaled)
        self.assertEqual(scaled.replace('640', '1,000'), checkpoint.request())

    async def test_a_late_summary_is_capped_and_asks_for_its_cap(self):
        def action(n, remaining):
            return tool_call('run_command', command='step %d ' % n + 'x' * 400), 'stop'

        def summary(n):
            return self.NOTE, 'stop'
        caps = []
        for scale in (False, True):
            with self.subTest(scale=scale):
                self.summaries.clear()
                self.generated = []
                checkpoint = self.read_facts(trigger_fraction=.5, turn_tokens=600, tail_bound=True, retry=True,
                                             summary_tokens=1500, max_compactions=1, budget_scale=scale)
                result = await self.episode(action, summary, checkpoint, max_context=12000,
                                            max_generated_tokens=8000, max_turns=20, max_turn_tokens=600)
                compaction = result.metadata['tirx_compactions'][0]
                self.assertTrue(compaction['landed'])
                (request, cap), = self.summaries
                caps.append(cap)
                if scale:
                    self.assertEqual(compaction['summary_cap'], cap)
                    self.assertTrue(512 <= cap < 1000)
                    self.assertIn(f'at most about {cap} tokens', request)
                    self.assertNotIn('at most about 1,000 tokens', request)
                else:
                    self.assertNotIn('summary_cap', compaction)
                    self.assertIn('at most about 1,000 tokens', request)
        self.assertEqual(caps[0], 1500)

    # budget_skip_tokens

    def test_late_skip_needs_the_projection_and_the_next_exchange_to_fit(self):
        checkpoint = self.long_context(fit_summary=True, budget_skip_tokens=16000)
        self.assertTrue(checkpoint.late_skip(116000, 12000, 131072, 128000))
        self.assertFalse(checkpoint.late_skip(116000, 16000, 131072, 128000))   # not late
        self.assertFalse(checkpoint.late_skip(116000, 12000, 131072, 131073))   # the projection does not fit
        self.assertFalse(checkpoint.late_skip(116000, 12000, 131072, None))
        self.assertFalse(checkpoint.late_skip(121000, 12000, 131072, 128000))   # no room for the next exchange
        self.assertTrue(checkpoint.late_skip(121000, 2000, 131072, 128000))     # a turn of at most 2000 fits
        self.assertFalse(self.long_context(fit_summary=True).late_skip(116000, 12000, 131072, 128000))
        for bad in (0, True, 1.5):
            with self.assertRaisesRegex(ValueError, 'budget_skip_tokens'):
                Checkpoint(budget_skip_tokens=bad)

    def test_late_skip_past_the_trigger(self):
        async def infer(ids, budget):
            raise RuntimeError('summary')
        # The trigger is 115712.
        for skip, window, budget, observed, reason in ((False, 116000, 12000, 0, 'late'),
                                                       (False, 116000, 12000, 40000, None),  # 128000 + 12000
                                                       (False, 116000, 20000, 0, None),      # not late
                                                       (False, 122000, 8000, 0, None),       # 122000 + 6144 + 4096
                                                       (True, 116000, 5000, 0, 'budget'),
                                                       (True, 118000, 12000, 0, 'late')):   # 130000: no margin
            with self.subTest(skip=skip, window=window, budget=budget, observed=observed):
                checkpoint = self.long_context(fit_summary=True, skip=skip, budget_skip_tokens=16000)
                sample = self.past_trigger(window, 40000, observed)
                if reason is None:
                    with self.assertRaises(Exception):
                        asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, budget))
                    self.assertNotIn('tirx_compaction_skips', sample.metadata)
                else:
                    asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, budget))
                    self.assertEqual([s['reason'] for s in sample.metadata['tirx_compaction_skips']], [reason])
        # A forced compaction is never skipped.
        checkpoint = self.long_context(fit_summary=True, budget_skip_tokens=16000)
        sample = self.past_trigger(116000, 40000, 0)
        with self.assertRaises(Exception):
            asyncio.run(checkpoint.after_exchange(sample, 0, infer, Tokenizer(), [], {}, 131072, 12000, force=True))
        self.assertNotIn('tirx_compaction_skips', sample.metadata)

    # resume_next_action

    def test_resume_next_action(self):
        from .compaction import RESUME_NEXT_ACTION, STATE_RESUME_NEXT_ACTION
        sentence = ('Continue from the next action in your note unless the controller record or the files '
                    'contradict it.')
        self.assertEqual(RESUME_NEXT_ACTION, sentence)
        messages = [{'role': 'user', 'content': 'task'}]
        checkpoint = Checkpoint(prompt='v3', state=True, resume_next_action=True)
        message = checkpoint.resume_message('note', messages, 'record')
        self.assertTrue(message.startswith(STATE_RESUME_NEXT_ACTION + 'note\n\nrecord\n'))
        self.assertEqual(message.count(sentence), 1)
        self.assertEqual(STATE_RESUME_NEXT_ACTION.replace(' ' + sentence, ''), STATE_RESUME)
        self.assertNotIn(sentence, Checkpoint(prompt='v3', state=True).resume_message('note', messages, 'record'))
        for options in ({}, {'state': True, 'resume_wording': 'window'}):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, 'resume_next_action'):
                Checkpoint(prompt='v3', resume_next_action=True, **options)

    # summary_references

    def test_summary_references_ranges(self):
        from .compaction import READ_FACTS, READ_FACTS_RANGES, prompt_text
        old = '8. References: at most 5 paths worth rereading, each with what it holds.'
        new = ('8. References: at most 5 paths that hold detail this checkpoint leaves out, each with what it '
               'holds and the line range; the sandbox is unchanged, so reread one only when the next action '
               'needs that detail.')
        self.assertEqual(prompt_text(READ_FACTS_RANGES), prompt_text(READ_FACTS).replace(old, new))
        self.assertIn(old, self.read_facts().request())
        ranges = self.read_facts(references='ranges').request()
        self.assertIn(new, ranges)
        self.assertNotIn(old, ranges)
        with self.assertRaisesRegex(ValueError, 'summary_references'):
            Checkpoint(prompt='v3', summary_order='state_first', references='ranges')
        with self.assertRaisesRegex(ValueError, 'summary_references'):
            self.read_facts(references='v2')

    # keep_cut_notice

    async def test_keep_cut_notice_after_a_cut_turn(self):
        from .compaction import KEPT_CUT_NOTICE
        notice = ('Your last turn before this compaction reached the 600-token turn limit before a complete tool '
                  'call; nothing from it ran or was saved.')
        self.assertEqual(KEPT_CUT_NOTICE.format(cap=600), notice)

        turns, at = [], []

        def summary(n):
            at.append(len(turns))
            return self.NOTE, 'stop'
        for keep, cut in ((False, True), (True, True), (True, False)):
            with self.subTest(keep=keep, cut=cut):
                self.generated = []
                turns.clear()
                at.clear()

                def action(n, remaining):
                    turns.append(n)
                    if n < 3:
                        return tool_call('run_command', command='step %d ' % n + 'x' * 450), 'stop'
                    if n == 3:
                        return (('w' * remaining, 'length') if cut else
                                (tool_call('run_command', command='step 3 ' + 'x' * 450), 'stop'))
                    return tool_call('submit'), 'stop'
                checkpoint = Checkpoint(.5, turn_tokens=600, tail_bound=True, retry=True, max_compactions=1,
                                        keep_cut_notice=keep)
                result = await self.episode(action, summary, checkpoint, max_turn_tokens=600, max_turns=8)
                events = result.metadata['tirx_events']
                compaction, = result.metadata['tirx_compactions']
                self.assertTrue(compaction['landed'])
                self.assertEqual(bool(events[3].get('turn_cut')), cut)
                self.assertEqual(at, [4])  # The compaction follows turn 4 (the cut one when cut).
                live = self.tokenizer.decode(result.tokens)
                self.assertEqual(notice in live, keep and cut)
                if keep:
                    self.assertEqual(compaction['cut_notice'], cut)
                else:
                    self.assertNotIn('cut_notice', compaction)


class CurrentProgressTests(unittest.IsolatedAsyncioTestCase):
    """compaction_current_progress: no pre-compaction episode_progress in the resumed window, and the
    record states the context in use (off by default)."""
    SUMMARY = ControllerFixTests.SUMMARY
    setUp = ReattachTests.setUp
    episode = ReattachTests.episode
    REMAINING = __import__('re').compile(r'"context_tokens_remaining": (\d+)')

    def exchange(self, observation, text='<think>\nLast "context_tokens_remaining": 9 said so.\n</think>\n\n'):
        sampled = self.tokenizer.encode(text + tool_call('run_command', command='ls'))
        return sampled, sampled + self.tokenizer.encode(observation)

    def test_strip_progress_removes_only_the_tool_results_progress(self):
        from .compaction import strip_progress
        for progress in ({'turns_remaining': 3, 'context_tokens_remaining': 1200, 'budget_warning': 'Context is low: act.'},
                         {'generated_tokens_left': 9, 'context_tokens_left': 1200, 'turns_left': 3}):
            with self.subTest(progress=progress):
                self.strips(strip_progress, progress)

    def strips(self, strip_progress, progress):
        result = {'exit_code': 0, 'output': 'a {"episode_progress": {}, "tool_result": 1} b'}
        sampled, ids = self.exchange(qwen_observation({'episode_progress': progress, 'tool_result': result}))
        stripped, removed = strip_progress(ids, self.tokenizer, len(sampled))
        self.assertEqual(removed, 1)
        # The sampled turn (which quotes a count) is untouched; the result is the same without the progress.
        self.assertEqual(stripped[:len(sampled)], sampled)
        self.assertEqual(self.tokenizer.decode(stripped[len(sampled):]), qwen_observation({'tool_result': result}))
        self.assertEqual(strip_progress(stripped, self.tokenizer, len(sampled)), (stripped, 0))
        # Several results: the progress rides on the first one.
        several = ('\n<|im_start|>user\n<tool_response>' + json.dumps({'episode_progress': progress, 'tool_result': 1})
                   + '</tool_response>\n<tool_response>' + json.dumps({'tool_result': 2})
                   + '</tool_response><|im_end|>\n<|im_start|>assistant\n')
        sampled, ids = self.exchange(several)
        stripped, removed = strip_progress(ids, self.tokenizer)
        self.assertEqual(removed, 1)
        self.assertNotIn('episode_progress', self.tokenizer.decode(stripped[len(sampled):]))
        self.assertIn('{"tool_result": 1}</tool_response>\n<tool_response>{"tool_result": 2}',
                      self.tokenizer.decode(stripped))
        # An excerpt of a result cut at the observation cap holds the progress escaped.
        excerpt = {'warning': 'cut', 'excerpt': json.dumps({'episode_progress': progress, 'tool_result': result})[:160]}
        sampled, ids = self.exchange(qwen_observation(excerpt))
        stripped, removed = strip_progress(ids, self.tokenizer, len(sampled))
        self.assertEqual(removed, 1)
        self.assertIn('"excerpt": "{\\"tool_result\\": {', self.tokenizer.decode(stripped))
        self.assertNotIn('context_tokens', self.tokenizer.decode(stripped[len(sampled):]))
        # No tool result, or none with progress: unchanged.
        sampled, ids = self.exchange(qwen_observation({'tool_result': result}))
        self.assertEqual(strip_progress(ids, self.tokenizer, len(sampled)), (ids, 0))
        self.assertEqual(strip_progress(sampled, self.tokenizer), (sampled, 0))

    def test_needs_record_v2(self):
        with self.assertRaisesRegex(ValueError, 'compaction_current_progress'):
            Checkpoint(state=True, current_progress=True)
        self.assertFalse(Checkpoint().current_progress)

    def test_record_states_the_context_in_use(self):
        metadata, source = LongContextCompactionTests.record_metadata()
        record = LongContextCompactionTests.record(metadata, source, context=(30512, 131072))
        self.assertEqual(record.split('\n')[1], '- Turns used: 4 of 180. Generated tokens left: 50000 of 163840. '
                                                 'Compactions used: 1 of 8. Context in use after this compaction: '
                                                 '30512 of 131072 tokens.')
        self.assertNotIn('Context in use', LongContextCompactionTests.record(metadata, source))

    async def resumed_window(self, context, current):
        self.setUp()
        checkpoint = Checkpoint(trigger_fraction=5242 / context, turn_tokens=1500, max_compactions=1, tail_bound=True,
                                retry=True, state=True, state_record='v2', tail_tokens=2800, tail_exchanges=4,
                                current_progress=current)
        result = await self.episode(lambda n: ReattachTests.script(self, n), checkpoint, ReattachTests.FILES,
                                    max_context=context, include_progress=True)
        compaction = result.metadata['tirx_compactions'][0]
        self.assertTrue(compaction['landed'])
        self.assertGreaterEqual(compaction['tail_exchanges'], 2)
        text = self.tokenizer.decode(result.tokens)  # one character per token
        stale = []
        for match in self.REMAINING.finditer(text):
            # The context left after the observation that reports it, as core.run_episode counts it.
            end = text.index('<|im_start|>assistant\n', match.end()) + len('<|im_start|>assistant\n')
            if int(match.group(1)) != context - end:
                stale.append((int(match.group(1)), context - end))
        return result, compaction, text, stale

    async def test_resumed_window_shows_only_current_progress_at_128k_and_256k(self):
        for context in (131072, 262144):
            with self.subTest(context=context):
                result, compaction, text, stale = await self.resumed_window(context, current=True)
                self.assertEqual(stale, [])
                resume = text[:compaction['resume_tokens']]
                self.assertNotIn('episode_progress', resume[resume.index('Checkpoint: kernel.py drafted'):])
                self.assertGreaterEqual(compaction['progress_stripped'], 2)
                line = (f"Context in use after this compaction: {compaction['resume_tokens']} of {context} "
                        f"tokens.")
                self.assertIn(line, compaction['state'])
                self.assertIn(line, resume)
                # Fresh progress follows in the first tool result after the compaction.
                self.assertIn('episode_progress', text[compaction['resume_tokens']:])

    async def test_off_by_default_the_tail_keeps_its_old_progress(self):
        result, compaction, text, stale = await self.resumed_window(131072, current=False)
        self.assertGreaterEqual(len(stale), 2)
        self.assertTrue(all(shown < real for shown, real in stale))
        self.assertNotIn('Context in use', compaction['state'])
        self.assertNotIn('progress_stripped', compaction)

if __name__ == "__main__":
    unittest.main()
