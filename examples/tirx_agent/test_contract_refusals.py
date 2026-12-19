"""contract_refusals.py: rule keys of real source_contract messages, the candidate and tool-result
counts of an episode, the run summary and its CLI, and the counts in the live rollout progress."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from . import contract_refusals
from .contract_refusals import SYNTAX, episode_refusals, rule, run_summary, tool_messages
from .rollout_progress import RolloutProgress, wandb_metrics

# Messages as the 2026-12-19 gate3 arms showed them (harness_check.explain output and Python's own).
CALL = ('line 76: `with cnd.then_():`: call cnd.then_(...) is not allowed. Allowed: T.* and txl.* calls of the '
        'accepted DSL names (txl.ptx.* included), helpers defined in this file, range/min/max/int')
CONSTANT = ('line 17: `NEG_INF = float("-inf")`: a module-level constant must be a literal, a tuple/list of '
            'constants, arithmetic on literals and earlier module-level constants (such as 16384)')
REBIND = 'line 33: `T = W * 32       # threads`: Cannot mutate or rebind DSL imports. There is one T.'
NAME = "line 195: `txl.cta_sync()`: txl.cta_sync is not one of the T and txl names kernel source may use."
EXPORT = ('The file has no export: no module-level `def gqa_causal_prefill(...)` (the inline form) and no '
          'module-level `gqa_causal_prefill = make(...)` assignment (the factory form); functions defined: dbg_kernel.')
KEYWORD = ('line 9: `txl.ptx.and.b32(a, b)`: `and` is a Python keyword, so `.and` cannot be an attribute name and '
           'the file does not parse.')


def dump_report(error):
    return json.dumps({'failure_kind': 'source_contract', 'status': 'failed', 'stage': 'source_contract',
                       'source_sha256': 'b3', 'tool': 'dump', 'error': error,
                       'next_step': 'The error names the source rule that failed.'}) + '\n'


def tool_event(output, **extra):
    return {'action': {'name': 'run_command'}, 'observation': {
        'episode_progress': {'turns_remaining': 9}, 'tool_result': {'exit_code': 0, 'output': output}}, **extra}


class RuleTests(unittest.TestCase):
    def test_rules_of_real_messages(self):
        self.assertEqual(rule(CALL), 'call <name>(...) is not allowed')
        self.assertEqual(rule(CONSTANT), 'a module-level constant must be a literal')
        self.assertEqual(rule(REBIND), 'Cannot mutate or rebind DSL imports')
        self.assertEqual(rule(NAME), '<name> is not one of the T and txl names kernel source may use')
        self.assertEqual(rule(EXPORT), 'The file has no export')
        self.assertEqual(rule(KEYWORD), '`...` is a Python keyword')

    def test_task_names_callees_and_reserved_names_are_masked(self):
        entry = ('line 16: `def gqa_causal_prefill(`: the entry must be def gqa_causal_prefill(Q, K, V, O): exactly '
                 'these parameters, in this order, with no defaults, *args or **kwargs.')
        other = 'line 5: `def gemm(x):`: the entry must be def gemm(A, B, C): exactly these parameters, in this order.'
        self.assertEqual(rule(entry), 'the entry must be def <entry>(...)')
        self.assertEqual(rule(other), rule(entry))
        method = ('line 77: `tile = (cta // HK).astype("int32")`: call (cta // HK).astype(...) is not allowed. '
                  'Allowed: T.* and txl.* calls')
        self.assertEqual(rule(method), rule(CALL))
        self.assertEqual(rule('line 37: `T = 32 * WARPS`: T is reserved (an import, gemm, a parameter or a helper).'),
                         '<name> is reserved')
        self.assertEqual(rule('line 202: `while z < 8:`: While is not supported in kernel source.'),
                         'While is not supported in kernel source')

    def test_python_parse_errors_are_one_rule(self):
        for message in ("invalid syntax. Perhaps you forgot a comma? (<unknown>, line 144)",
                        "expected an indented block after 'if' statement on line 150 (<unknown>, line 151)",
                        'unexpected indent (<unknown>, line 28)'):
            self.assertEqual(rule(message), SYNTAX)

    def test_the_same_rule_on_other_lines_and_names_is_one_key(self):
        other = 'line 312: `with flag.else_():`: call flag.else_(...) is not allowed. Allowed: T.*'
        self.assertEqual(rule(CALL), rule(other))
        self.assertEqual(rule('Source exceeds 100 KB'), 'Source exceeds N KB')

    def test_empty_and_long_messages(self):
        self.assertEqual(rule(''), 'unknown')
        self.assertEqual(rule(None), 'unknown')
        self.assertLessEqual(len(rule('word ' * 100)), contract_refusals.RULE_CHARS)


class EpisodeTests(unittest.TestCase):
    def test_candidates_by_their_report_or_cpu_check(self):
        metadata = {'tirx_candidates': [
            {'report': {'failure_kind': 'source_contract', 'error': REBIND}},
            {'report': {'failure_kind': 'source_contract', 'cpu_checks': {
                'racecheck': {'failure_kind': 'source_contract', 'error': NAME}}}},
            {'report': {'failure_kind': 'compile_error', 'error': 'nvcc'}},
            {'report': {'correct': True}}]}
        counts = episode_refusals(metadata)
        self.assertEqual(dict(counts['candidate']), {rule(REBIND): 1, rule(NAME): 1})
        self.assertEqual(sum(counts['tool'].values()), 0)

    def test_tool_results_in_each_form(self):
        probe = json.dumps({'failure_kind': 'source_contract', 'tool': 'probe', 'report': {'steps': {
            'dump': {'failure_kind': 'source_contract', 'error': CONSTANT}}}})
        events = [
            tool_event(dump_report(EXPORT)),
            tool_event(probe),  # the probe repeats its dump step's error: one refusal
            tool_event('failed source_contract\ndump failed  ' + CALL + '\n'),
            tool_event('done\nkernel.py changed: the source_contract stage of harness_check probe failed: ' + REBIND),
            tool_event("stage = 'source_contract'\n    validate(source)"),  # harness source read by the model
            tool_event('ok'),
        ]
        counts = episode_refusals({'tirx_events': events})
        self.assertEqual(dict(counts['tool']), {rule(EXPORT): 1, rule(CONSTANT): 1, rule(CALL): 1, rule(REBIND): 1})

    def test_parallel_calls_count_each_message_once_per_event(self):
        first = {'observation': {'tool_result': {'output': dump_report(CALL)}}}
        second = {'observation': {'tool_result': {'output': dump_report(EXPORT)}}}
        event = {'observation': first['observation'], 'tool_calls': [first, second]}
        self.assertEqual(dict(episode_refusals({'tirx_events': [event]})['tool']), {rule(CALL): 1, rule(EXPORT): 1})

    def test_escaped_json_error(self):
        self.assertEqual(tool_messages(dump_report(CONSTANT)), [CONSTANT])


class RunTests(unittest.TestCase):
    def test_summary_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            episodes = [
                {'tirx_candidates': [{'report': {'failure_kind': 'source_contract', 'error': REBIND}}],
                 'tirx_events': [tool_event(dump_report(REBIND)), tool_event(dump_report(EXPORT))]},
                {'tirx_events': [tool_event('ok')]},
            ]
            for index, metadata in enumerate(episodes):
                path = run / f'train/group-0-episode-{index}'
                path.mkdir(parents=True)
                (path / 'episode.json').write_text(json.dumps({'metadata': metadata}))
            (run / 'train/group-0-episode-9').mkdir()
            (run / 'train/group-0-episode-9/episode.json').write_text('{not json')
            summary = run_summary(run)
            self.assertEqual(summary['episodes'], 2)
            self.assertEqual(summary['episodes_with_refusals'], 1)
            self.assertEqual(summary['candidate_refusals'], 1)
            self.assertEqual(summary['tool_refusals'], 2)
            self.assertEqual(summary['tool_by_rule'], {rule(REBIND): 1, rule(EXPORT): 1})
            self.assertEqual(len(summary['unreadable']), 1)
            out = run / 'contract-refusals.json'
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                contract_refusals.main([str(run), '--json', str(out)])
            self.assertTrue(printed.getvalue().startswith('contract refusals: candidates 1 '))
            self.assertEqual(json.loads(out.read_text())['candidate_by_rule'], {rule(REBIND): 1})


class ProgressTests(unittest.TestCase):
    def test_progress_counts_refusals_of_finished_episodes(self):
        progress = RolloutProgress(heartbeat_seconds=60, clock=lambda: 1000., rollout=lambda: (0, 1000.))
        progress._ensure_thread = lambda: None
        progress._submit = lambda record: setattr(progress, 'submitted', record)
        args = SimpleNamespace(save=None, use_wandb=False, rollout_batch_size=1, n_samples_per_prompt=2)
        metadata = {'tirx_performance_score': {'reward': -1., 'failure_kind': 'no_verified_kernel'},
                    'tirx_candidates': [{'report': {'failure_kind': 'source_contract', 'error': NAME}}],
                    'tirx_events': [tool_event(dump_report(NAME))]}
        for _ in range(2):
            progress.episode_started(args)
            progress.episode_finished(args, SimpleNamespace(metadata=metadata, status=None), None, None, 1.)
        record = progress.submitted
        self.assertEqual(record['contract_refusals'], {'candidate': 2, 'tool': 2})
        self.assertEqual(record['contract_refusals_by_rule'], {'candidate': {rule(NAME): 2}, 'tool': {rule(NAME): 2}})
        metrics = wandb_metrics(record)
        self.assertEqual(metrics['rollout_progress/contract_refusals/candidate'], 2)
        self.assertEqual(len([k for k in metrics if k.startswith('rollout_progress/contract_refusal_rule/tool/')]), 1)


if __name__ == '__main__':
    unittest.main()
