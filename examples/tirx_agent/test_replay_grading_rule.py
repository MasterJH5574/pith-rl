"""The replay of recorded episodes under two grading rules (setup/tirx-b200/rl/replay_grading_rule.py): CPU-only.

python3 -m unittest examples.tirx_agent.test_replay_grading_rule -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/rl/replay_grading_rule.py'
KINDS = {'wrong': 'correctness', 'late': 'cpu_check_timeout', 'oom': 'cpu_check_memory_exceeded'}


def episode(names, recorded, final=None, **metadata):
    """An episode.json: candidates by name ('good' is correct), the recorded reward, the last file's bytes."""
    candidates = [{'id': i, 'sha256': name, 'report': {'correct': True, 'latency_ms': 1.} if name == 'good' else
                   {'correct': False, 'failure_kind': KINDS[name]}} for i, name in enumerate(names.split(), 1)]
    events = [{'artifact_sha256': c['sha256']} for c in candidates]
    if final:
        events.append({'parallel_calls': [{'artifact_sha256': final}]})
    return {'metadata': {'task': 'gemm', 'task_id': 'gemm', 'tirx_candidates': candidates, 'tirx_events': events,
                         'tirx_termination': 'turn_limit', 'tirx_performance_score': {'reward': recorded}, **metadata}}


class ReplayTests(unittest.TestCase):
    def replay(self, episodes):
        with tempfile.TemporaryDirectory() as root:
            for i, content in enumerate(episodes):
                path = Path(root) / f'run/part/train/group-0-episode-{i}/episode.json'
                path.parent.mkdir(parents=True)
                path.write_text(content if isinstance(content, str) else json.dumps(content))
                # A file inside an episode's own directory is no episode.
                (path.parent / 'train/group-0-episode-0').mkdir(parents=True)
                (path.parent / 'train/group-0-episode-0/episode.json').write_text('{}')
            out = Path(root) / 'out.json'
            text = subprocess.run([sys.executable, SCRIPT, root, '--json', out, '--jobs', '2'], check=True,
                                  capture_output=True, text=True).stdout
            result = json.loads(out.read_text())
        index = lambda r: int(r['path'].split('-episode-')[1].split('/')[0])
        return result, {index(r): (r['v7'], r['present']) for r in result['changed']}, text

    def test_only_an_undecided_last_kernel_changes_the_outcome(self):
        result, changed, text = self.replay([
            episode('wrong late', -1.), episode('late wrong', -1.), episode('late oom', None), episode('', -1.),
            episode('good wrong late', .7), episode('wrong late', -1., final='wrong'),
            episode('late wrong', -1., final='late'), episode('wrong oom', -1., tirx_terminal_evaluation={}),
            episode('wrong late', -1., tirx_terminal_evaluation={'candidate': 2})])
        self.assertEqual(changed, {i: ('-1', 'ungraded') for i in (0, 6, 7, 8)})
        self.assertEqual((result['episodes'], result['changed_since_the_run'], result['errors']), (9, [], []))
        self.assertEqual(result['totals']['present'], {'ungraded': 5, '-1': 3, 'reward': 1})
        self.assertIn('1:correctness 2:cpu_check_timeout?', text)
        self.assertIn('(kernel.py ends as 1)', text)

    def test_a_final_kernel_not_read_in_time(self):
        timed_out, unreadable = ({'tirx_terminal_artifact_error': kind} for kind in ('read_failed', 'unreadable'))
        result, changed, text = self.replay([
            episode('', None, **timed_out), episode('', -1.), episode('good', .7, **timed_out),
            episode('wrong', None, **timed_out), episode('late', None, **timed_out),
            # Runs before the rule recorded both causes alike.
            episode('', -1., **unreadable), episode('late', None, **unreadable), episode('good', .7, **unreadable)])
        self.assertEqual(changed, {0: ('-1', 'ungraded'), 3: ('-1', 'ungraded')})
        self.assertEqual([r['reason'] for r in result['maybe_timed_out']], ['no candidate (final kernel.py: unreadable)'])
        self.assertIn('the record does not say which: 1', text)

    def test_a_deferred_verdict_stands_for_its_candidate(self):
        late = episode('wrong late', -1.)
        late['metadata']['tirx_candidates'][1]['deferred_report'] = {'correct': False, 'failure_kind': 'correctness'}
        self.assertEqual(self.replay([late])[1], {})

    def test_a_recorded_outcome_of_an_earlier_change_is_listed_apart(self):
        result, changed, _ = self.replay([episode('good', -1.)])  # its recheck failed
        self.assertEqual(changed, {})
        self.assertEqual([(r['recorded'], r['v7']) for r in result['changed_since_the_run']], [('-1', 'reward')])

    def test_episodes_no_rule_decided_copies_and_broken_files_are_counted_apart(self):
        result, changed, _ = self.replay([
            episode('wrong late', -1., tirx_interrupted={'reason': 'cancelled'}),
            episode('wrong late', -1., tirx_sandbox_failure={}),
            episode('', None, tirx_performance_score={'reward': None, 'failure_kind': 'wait_cap_no_candidate'}),
            episode('wrong late', -1., tirx_trace_directory='/a'), episode('wrong late', -1., tirx_trace_directory='/a'),
            '{'])
        self.assertEqual(list(changed), [3])
        self.assertEqual((result['undecided_by_any_rule'], result['copies'], len(result['errors'])), (3, 1, 1))

    def test_groups_past_the_ungraded_limit(self):
        result, _, _ = self.replay([episode('wrong late', -1.)] * 11 + [episode('wrong', -1.)] * 9)
        self.assertEqual({k: len(v) for k, v in result['groups_over_the_ungraded_limit'].items()},
                         {'v7': 0, 'present': 1})


if __name__ == '__main__':
    unittest.main()
