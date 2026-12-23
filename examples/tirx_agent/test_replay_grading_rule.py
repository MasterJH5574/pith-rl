"""The replay of recorded episodes under two grading rules (setup/tirx-b200/rl/replay_grading_rule.py): CPU-only.

python3 -m unittest examples.tirx_agent.test_replay_grading_rule -v
"""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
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
                if isinstance(content, dict) and content.pop('stub', None):
                    path.with_name('kernel-stub.py').write_text('stub')
                # A file inside an episode's own directory is no episode.
                (path.parent / 'train/group-0-episode-0').mkdir(parents=True)
                (path.parent / 'train/group-0-episode-0/episode.json').write_text('{}')
            out = Path(root) / 'out.json'
            text = subprocess.run([sys.executable, SCRIPT, root, '--json', out, '--jobs', '2'], check=True,
                                  capture_output=True, text=True).stdout
            result = json.loads(out.read_text())
        index = lambda r: int(r['path'].split('-episode-')[1].split('/')[0])
        return result, {index(r): (r['v7'], r['present']) for r in result['changed']}, text

    def test_any_undecided_kernel_changes_the_outcome(self):
        result, changed, text = self.replay([
            episode('wrong late', -1.), episode('late wrong', -1.), episode('late oom', None), episode('', -1.),
            episode('good wrong late', .7), episode('wrong late', -1., final='wrong'),
            episode('late wrong', -1., final='late'), episode('wrong oom', -1., tirx_terminal_evaluation={}),
            episode('wrong late', -1., tirx_terminal_evaluation={'candidate': 2})])
        self.assertEqual(changed, {i: ('-1', 'ungraded') for i in (0, 1, 5, 6, 7, 8)})
        self.assertEqual((result['episodes'], result['changed_since_the_run'], result['errors']), (9, [], []))
        self.assertEqual(result['totals']['present'], {'ungraded': 7, '-1': 1, 'reward': 1})
        self.assertIn('1:correctness 2:cpu_check_timeout?', text)
        self.assertIn('(kernel.py ends as 1)', text)

    def test_an_unusable_final_kernel_is_a_failure(self):
        for kind in ('read_failed', 'unreadable', 'too_large'):
            unusable = {'tirx_terminal_artifact_error': kind}
            _, changed, text = self.replay([
                episode('', -1., **unusable), episode('good', .7, **unusable), episode('wrong', -1., **unusable),
                episode('wrong late', -1., **unusable), episode('late', None, **unusable)])
            self.assertEqual(changed, {4: ('ungraded', '-1')})
            self.assertIn(f'1:cpu_check_timeout? (final kernel.py: {kind})', text)

    def test_a_final_kernel_that_is_gone_or_the_stub_is_a_failure(self):
        def ends(names, *calls, **options):
            made = {**episode(names, -1.), **options}
            made['metadata']['tirx_events'] += [
                {'action': {'name': name, 'arguments': {'command': command}}, **({'artifact_sha256': sha} if sha else {})}
                for name, command, sha in calls]
            return made
        restored, removed = ('run_command', 'cp', None), ('run_command', 'rm', None)
        wrong, late = ('run_command', 'cp', 'wrong'), ('run_command', 'cp', 'late')
        stub = hashlib.sha256(b'stub').hexdigest()
        evaluated = ends('wrong late', ('run_command', 'cp', stub), stub=True)
        evaluated['metadata']['tirx_candidates'][0]['sha256'] = stub  # the stub was evaluated, and is back
        _, changed, _ = self.replay([
            ends('wrong late', wrong, removed), ends('late wrong', late, removed), ends('late', removed),
            ends('wrong late', wrong), ends('late wrong', late), ends('wrong late', restored),
            # Calls that leave the file alone: an evaluate, a command refused unrun, a turn that did not parse.
            ends('wrong late', wrong, ('evaluate', None, None), ('run_command', 'a\0b', None), (None, None, None)),
            evaluated])
        self.assertEqual(changed, {2: ('ungraded', '-1'), **{i: ('-1', 'ungraded') for i in (3, 4, 6)}})

    def test_a_final_kernel_the_record_cannot_tell_is_listed(self):
        def cut(names, **fields):
            made = episode(names, -1.)
            made['metadata']['tirx_events'] += [{'action': {'name': 'run_command', 'arguments': {'command': 'x'}}, **fields}]
            return made
        read = cut('wrong late', wait_cap='cap')
        read['metadata']['tirx_terminal_evaluation'] = {'correct': False}
        result, _, _ = self.replay([cut('wrong late', wait_cap='cap'), cut('late wrong', artifact_error='unreadable'),
                                    cut('wrong late'), cut('good', wait_cap='cap'), read])
        self.assertEqual([r['path'].split('-episode-')[1][0] for r in result['final_unclear']], ['0', '1'])

    def test_the_replay_ends_an_episode_as_the_live_code_does(self):
        """The same steps through core.run_episode and its record: the last bytes changed, restored or gone."""
        import asyncio
        import importlib.util
        from .core import run_episode
        from .test_core import Environment, Sample, Tokenizer
        from .test_deferred_remeasure import KILL, TASK, WRONG
        spec = importlib.util.spec_from_file_location('replay_grading_rule', SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        class Files(Environment):
            async def run(self, command):
                self.source = None if command == 'rm' else command
                return {'exit_code': 0, 'output': ''}

            async def artifact(self):
                if self.source is None:
                    raise FileNotFoundError('kernel.py')
                return self.source

        async def live(steps, reports):
            sample, tokenizer = Sample(), Tokenizer()
            sample.metadata['task_id'] = TASK
            actions = ['{"name":"evaluate","arguments":{}}' if step == '!' else
                       '{"name":"run_command","arguments":{"command":"%s"}}' % step for step in steps.split()]

            async def infer(ids, remaining):
                tokens = tokenizer.encode(actions.pop(0))
                return {'text': '', 'meta_info': {'output_token_logprobs': [[-0.3, t, None] for t in tokens],
                                                  'finish_reason': {'type': 'stop'}}}

            async def evaluate(source, metadata):
                return reports[source]
            return await run_episode(None, sample, tokenizer, infer, Files(), evaluate, max_turns=len(actions),
                                     evaluate_final_candidate=True)
        for reports in ({'a': WRONG, 'b': KILL}, {'a': KILL, 'b': WRONG}):
            for steps in ('a ! b !', 'a ! b ! a', 'a ! b ! rm', 'a ! b ! a rm', 'a ! b', 'a ! rm b rm', 'rm'):
                with self.subTest(steps=steps, first=reports['a']['failure_kind']):
                    result = asyncio.run(live(steps, reports))
                    meta = json.loads(json.dumps(result.metadata, default=str))
                    recorded, _, present, _ = module.replay(meta)
                    self.assertEqual(present, recorded)

    def test_a_salvaged_run_is_one_group(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)

            def write(part, index, name='wrong late', **metadata):
                path = root / f'image/rollout-bench/{part}/train/group-0-episode-{index}/episode.json'
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(episode(name, -1., tirx_trace_directory=f'/tmp/{part}/{index}', **metadata)))
                return path.parent

            def record(part, index, content, archived=True, run='run'):
                path = root / f'salvage/{run}/episodes/{part}/group-0-episode-{index}.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({'kind': 'graded', 'reward': -1.,
                                            'episode_sha256': hashlib.sha256(content).hexdigest()}))
                if archived:
                    with tarfile.open(path.with_suffix('.tar.gz'), 'w:gz') as files:
                        for name, data in (('episode.json', content), ('train/group-0-episode-0/episode.json', b'{}')):
                            member = tarfile.TarInfo(f'group-0-episode-{index}/{name}')
                            member.size = len(data)
                            files.addfile(member, io.BytesIO(data))
            first = [write('p1', i) for i in range(8)]
            for i in range(8, 20):
                write('p1', i, tirx_interrupted={'reason': 'cancelled'})
            rerun = write('p1', 20)  # finished, but not carried: the next part ran it again
            second = [write('p2', i) for i in range(12)]
            view = root / 'salvage/run/views/p2/train'
            view.mkdir(parents=True)
            for slot, directory in enumerate(first + second):
                (view / f'group-0-episode-{slot}').symlink_to(directory)
                record(directory.parents[1].name, int(directory.name.split('-')[-1]), (directory / 'episode.json').read_bytes())
            # An earlier view, one whose target is gone; episodes only in archives, of another run, and one in none.
            early = root / 'salvage/run/views/p1/train'
            early.mkdir(parents=True)
            (early / 'group-0-episode-0').symlink_to(first[0])
            (early / 'group-0-episode-1').symlink_to(root / 'gone')
            for part, index in (('q0', 3), ('q1', 3)):
                record(part, index, json.dumps(episode('wrong late', -1., tirx_trace_directory=part)).encode(), run='other')
            record('q1', 4, b'pruned', archived=False, run='other')
            out = root / 'out.json'
            text = subprocess.run([sys.executable, SCRIPT, root / 'image', root / 'salvage', '--json', out, '--jobs', '2'],
                                  check=True, capture_output=True, text=True).stdout
            result = json.loads(out.read_text())
        self.assertEqual((result['groups'], len(result['changed']), result['copies']), (2, 23, 21))
        self.assertEqual((result['archived'], [r['path'].split('/salvage/')[1] for r in result['changed'] if 'archived' in r]),
                         (2, [f'other/episodes/{part}/group-0-episode-3.tar.gz' for part in ('q0', 'q1')]))
        self.assertEqual(result['groups_over_the_ungraded_limit'],
                         {'v7': [], 'present': [str(view.parent) + ' group 0']})
        self.assertEqual((result['groups_under_twenty'], result['outside_final_groups']),
                         ([f"{root / 'salvage/other'} group 0: 2"], 13))
        self.assertEqual(len(result['not_covered']), 2)
        self.assertIn('q1/group-0-episode-4.tar.gz (gone): recorded graded, reward -1.0', text)
        self.assertIn('views/p1/train/group-0-episode-1/episode.json: linked, its directory is gone', text)
        self.assertNotIn(str(rerun), str(result['groups_over_the_ungraded_limit']))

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
