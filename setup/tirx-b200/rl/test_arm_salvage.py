"""arm_salvage.py keeps a killed arm run's fully finished episodes and runs only the rest.

python3 -m unittest test_arm_salvage (from setup/tirx-b200/rl); stdlib only, no cluster.
"""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_salvage  # noqa: E402

GRADED = {'status': 'completed', 'reward': 1.5, 'metadata': {'tirx_termination': 'episode_seconds'}}
FAILED = {'status': 'truncated', 'reward': -1.0, 'metadata': {'tirx_termination': 'turn_limit'}}
UNGRADED = {'status': 'aborted', 'reward': None,
            'metadata': {'tirx_excluded': {'failure_kind': 'judge_unavailable'}}}
INTERRUPTED = {'status': 'aborted', 'reward': None,
               'metadata': {'tirx_interrupted': {'reason': 'cancelled', 'error': 'CancelledError'}}}


class Run:
    """A part's node-local output and the arm-step's view of it."""

    def __init__(self, root, name, part, checkout):
        self.root, self.name, self.part, self.checkout = root, name, part, checkout
        self.output = root / 'local' / part / 'output'
        self.results = root / 'results' / f'{part}-label'
        self.salvage = root / 'salvage' / name

    def episode(self, index, record, mtime=None):
        directory = self.output / 'train' / f'group-0-episode-{index}'
        (directory / 'commands').mkdir(parents=True, exist_ok=True)
        (directory / 'commands' / 'log.txt').write_text(f'episode {index} of {self.part}\n')
        (directory / 'episode.json').write_text(json.dumps({**record, 'index': index}))
        if mtime is not None:
            os.utime(directory / 'episode.json', (mtime, mtime))

    def plan(self, can_partial=1, **identity):
        values = dict(arm='r-lc128', task='gemm', image='v12r', config='config.json', extra='')
        values.update(identity)
        argv = ['plan', '--salvage', str(self.salvage), '--part', self.part, '--label', 'label',
                '--results', str(self.results), '--output', str(self.output), '--can-partial', str(can_partial),
                '--executor', str(self.root / 'executor.json'), '--task-runtime', str(self.root / 'task-runtime.json'),
                '--prompt-data', str(self.root / 'gemm.jsonl'), '--checkout', str(self.checkout),
                '--arm', values['arm'], '--task', values['task'], '--image', values['image'],
                '--config', str(self.root / values['config']), '--extra', values['extra']]
        self.output.mkdir(parents=True, exist_ok=True)
        out = []
        with mock.patch('builtins.print', lambda *a, **k: out.append(a) if 'file' not in k else None):
            code = arm_salvage.main(argv)
        return code, (int(out[-1][0]) if code == 0 else None)

    def collect(self):
        return arm_salvage.main(['collect', '--salvage', str(self.salvage), '--part', self.part,
                                 '--output', str(self.output)])

    def end(self, status, term_at=None):
        argv = ['end', '--salvage', str(self.salvage), '--part', self.part, '--output', str(self.output),
                '--status', str(status)]
        return arm_salvage.main(argv + (['--term-at', str(term_at)] if term_at is not None else []))

    def publish(self):
        shutil.copytree(self.output, self.results, symlinks=True)


class SalvageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.checkout = self.root / 'checkout'
        (self.checkout / 'examples/tirx_agent').mkdir(parents=True)
        (self.checkout / 'examples/tirx_agent/generate.py').write_text('# episode code\n')
        for name in ('config.json', 'other-config.json', 'executor.json', 'task-runtime.json', 'gemm.jsonl'):
            (self.root / name).write_text(name)

    def run_part(self, part, name='v12r-arm-r-lc128-gemm-r1'):
        return Run(self.root, name, part, self.checkout)

    def kill_first_part(self):
        """Part 1 runs 20 siblings; a SIGTERM at t cuts it: 6 finished well before, 1 just before, 13 in flight."""
        first = self.run_part('100.1')
        self.assertEqual(first.plan(), (0, 20))
        t = time.time()
        for i in range(4):
            first.episode(i, GRADED, mtime=t - 600 + i)
        first.collect()  # the watcher's copy while the part runs
        first.episode(4, UNGRADED, mtime=t - 300)
        first.episode(5, FAILED, mtime=t - 200)
        first.episode(6, GRADED, mtime=t - 10)  # may have ended because of the stop: run again
        first.end(143, term_at=t)
        first.collect()  # the cleanup's copy
        for i in range(7, 20):  # the stop cancels the rest after the TERM
            first.episode(i, INTERRUPTED, mtime=t + 5)
        first.collect()
        return first, t

    def test_finished_means_returned_and_graded_or_deliberately_ungraded(self):
        self.assertEqual(arm_salvage.finished(GRADED), (True, 'graded'))
        self.assertEqual(arm_salvage.finished(FAILED), (True, 'graded'))
        self.assertEqual(arm_salvage.finished(UNGRADED), (True, 'ungraded'))
        self.assertFalse(arm_salvage.finished(INTERRUPTED)[0])
        self.assertFalse(arm_salvage.finished({'status': 'completed', 'reward': None, 'metadata': {}})[0])
        self.assertFalse(arm_salvage.finished({'status': 'aborted', 'reward': 0.0, 'metadata': {}})[0])
        both = {'status': 'aborted', 'metadata': {**UNGRADED['metadata'], **INTERRUPTED['metadata']}}
        self.assertFalse(arm_salvage.finished(both)[0])

    def test_a_requeued_part_carries_the_finished_episodes_and_runs_the_rest(self):
        first, _ = self.kill_first_part()
        salvage = arm_salvage.Salvage(first.salvage)
        self.assertEqual([r['episode'] for r in salvage.records('100.1')],
                         [f'group-0-episode-{i}' for i in range(6)])
        second = self.run_part('100.7')
        self.assertEqual(second.plan(), (0, 14))
        record = json.loads((second.output / 'salvage.json').read_text())
        self.assertEqual(record['carried'], [{'part': '100.1', 'episode': f'group-0-episode-{i}'} for i in range(6)])
        self.assertEqual(record['siblings'], 14)

    def test_a_second_kill_carries_both_parts_and_a_third_part_completes_the_run(self):
        first, _ = self.kill_first_part()
        second = self.run_part('100.7')
        second.plan()
        t = time.time()
        for i in range(10):
            second.episode(i, GRADED, mtime=t - 900 + i)
        second.collect()
        # Killed hard: no end record; its heartbeat is stale, so the third part does not wait.
        arm_salvage.write_json(second.salvage / 'parts' / '100.7.heartbeat', {'at': t - 400})
        third = self.run_part('200.3')
        self.assertEqual(third.plan(), (0, 4))
        for i in range(4):
            third.episode(i, GRADED)
        third.end(0)
        third.collect()
        fourth = self.run_part('200.9')
        self.assertEqual(fourth.plan(), (0, 0))  # complete: nothing left to run

    def test_a_hard_kill_counts_only_episodes_before_the_last_heartbeat(self):
        first = self.run_part('100.1')
        first.plan()
        t = time.time()
        first.episode(0, GRADED, mtime=t - 900)
        first.episode(1, GRADED, mtime=t - 30)
        first.collect()
        arm_salvage.write_json(first.salvage / 'parts' / '100.1.heartbeat', {'at': t - 400})
        self.assertEqual(self.run_part('100.2').plan(), (0, 19))

    def test_a_failed_part_stops_at_its_first_interrupted_episode(self):
        first = self.run_part('100.1')
        first.plan()
        t = time.time()
        first.episode(0, GRADED, mtime=t - 900)
        first.episode(1, UNGRADED, mtime=t - 400)  # ended as the run broke down: not counted
        first.episode(2, INTERRUPTED, mtime=t - 420)
        first.end(1)
        first.collect()
        self.assertEqual(self.run_part('100.2').plan(), (0, 19))

    def test_a_changed_identity_starts_over(self):
        self.kill_first_part()
        self.assertEqual(self.run_part('100.7').plan(config='other-config.json'), (0, 20))
        record = json.loads((self.run_part('100.7').output / 'salvage.json').read_text())
        self.assertEqual(record['carried'], [])
        self.assertIn('config_sha256', record['why'])

    def test_a_checkout_without_partial_groups_starts_over(self):
        self.kill_first_part()
        self.assertEqual(self.run_part('100.8').plan(can_partial=0), (0, 20))

    def test_the_salvage_additions_do_not_change_the_code_identity(self):
        before = arm_salvage.code_identity(self.checkout)
        (self.checkout / 'examples/tirx_agent/partial_group.py').write_text('# admits the rest\n')
        (self.checkout / 'examples/tirx_agent/__pycache__').mkdir()
        (self.checkout / 'examples/tirx_agent/__pycache__/generate.cpython-310.pyc').write_bytes(b'x')
        self.assertEqual(arm_salvage.code_identity(self.checkout), before)
        (self.checkout / 'examples/tirx_agent/generate.py').write_text('# changed\n')
        self.assertNotEqual(arm_salvage.code_identity(self.checkout), before)

    def test_a_part_still_running_blocks_another(self):
        first = self.run_part('100.1')
        first.plan()
        first.collect()  # fresh heartbeat, no end record
        with mock.patch.object(arm_salvage.time, 'sleep'), mock.patch.object(arm_salvage, 'LIVE_SECONDS', 10 ** 6):
            self.assertEqual(self.run_part('100.2').plan()[0], 3)

    def test_the_view_is_one_run_of_twenty_with_provenance(self):
        first, _ = self.kill_first_part()
        first.publish()
        second = self.run_part('100.7')
        second.plan()
        for i in range(14):
            second.episode(i, GRADED if i % 2 else FAILED)
        second.end(0)
        second.collect()
        second.publish()
        # The second part's published copy of one episode is lost: that one comes from the salvage copy.
        shutil.rmtree(second.results / 'train' / 'group-0-episode-3')
        view = self.root / 'views' / second.results.name
        self.assertEqual(arm_salvage.main(['view', '--part-dir', str(second.results), '--out', str(view)]), 0)
        manifest = json.loads((view / 'salvage-manifest.json').read_text())
        self.assertTrue(manifest['complete'])
        self.assertEqual(len(manifest['slots']), 20)
        self.assertEqual([(p['part'], p['episodes_in_run'], p['siblings']) for p in manifest['parts']],
                         [('100.1', 6, 20), ('100.7', 14, 14)])
        sources = {(s['part'], s['episode']): s['source'] for s in manifest['slots']}
        self.assertEqual(sources[('100.7', 'group-0-episode-3')], 'salvage')
        self.assertEqual(set(sources.values()), {'published', 'salvage'})
        for slot in manifest['slots']:
            episode = view / 'train' / f'group-0-episode-{slot["slot"]}'
            source = (self.root / 'local' / slot['part'] / 'output' / 'train' / slot['episode'])
            self.assertEqual((episode / 'episode.json').read_bytes(), (source / 'episode.json').read_bytes())
            self.assertEqual((episode / 'commands/log.txt').read_text(), (source / 'commands/log.txt').read_text())
        # Pruning keeps the records and drops only archives whose published copy is the same episode.
        arm_salvage.main(['prune', '--salvage', str(second.salvage)])
        archives = sorted(p.relative_to(second.salvage / 'episodes').as_posix()
                          for p in (second.salvage / 'episodes').rglob('*.tar.gz'))
        self.assertEqual(archives, ['100.7/group-0-episode-3.tar.gz'])
        self.assertEqual(len(arm_salvage.Salvage(second.salvage).episodes(
            json.loads((second.salvage / 'parts' / '100.7.json').read_text()))), 20)
        arm_salvage.main(['view', '--part-dir', str(second.results), '--out', str(view)])
        self.assertEqual(len(json.loads((view / 'salvage-manifest.json').read_text())['slots']), 20)

    def test_collect_is_idempotent_and_skips_unfinished_records(self):
        first = self.run_part('100.1')
        first.plan()
        first.episode(0, GRADED)
        (first.output / 'train' / 'group-0-episode-1').mkdir(parents=True)  # still running: no episode.json
        first.collect()
        first.collect()
        salvage = arm_salvage.Salvage(first.salvage)
        self.assertEqual([r['episode'] for r in salvage.records('100.1')], ['group-0-episode-0'])

    def test_a_checkout_copy_adds_only_the_partial_group_module(self):
        source = self.checkout
        (source / 'kb').mkdir()
        (source / 'kb/guide.md').write_text('pinned task file')
        (source / 'slime').mkdir()
        (source / 'slime/__pycache__').mkdir()
        (source / 'slime/__pycache__/x.pyc').write_bytes(b'x')
        outside = self.root / 'venv'
        outside.mkdir()
        (outside / 'big').write_text('not copied')
        os.symlink(outside, source / '.venv-pithtrain')
        (source / 'workspace/rollout-bench').mkdir(parents=True)
        os.symlink(outside, source / 'workspace/runtime')
        module = self.root / 'partial_group.py'
        module.write_text('# admits the rest\n')
        argv = ['checkout', '--source', str(source), '--root', str(self.root / 'checkouts'), '--module', str(module)]
        out = []
        with mock.patch('builtins.print', lambda *a, **k: out.append(a[0])):
            arm_salvage.main(argv)
            arm_salvage.main(argv)
        copy = Path(out[0])
        self.assertEqual(out[0], out[1])
        self.assertEqual((copy / 'examples/tirx_agent/partial_group.py').read_text(), module.read_text())
        self.assertEqual((copy / 'kb/guide.md').read_text(), 'pinned task file')
        self.assertEqual(os.readlink(copy / '.venv-pithtrain'), str(outside))
        self.assertEqual(os.readlink(copy / 'workspace/rollout-bench'), str(source / 'workspace/rollout-bench'))
        self.assertEqual(os.readlink(copy / 'workspace/runtime'), str(outside))
        self.assertFalse((copy / 'slime/__pycache__').exists())
        self.assertEqual(arm_salvage.code_identity(copy), arm_salvage.code_identity(source))
        self.assertEqual([p.name for p in (self.root / 'checkouts').iterdir()], [copy.name])
        # A checkout that has the module is used as it is.
        out.clear()
        with mock.patch('builtins.print', lambda *a, **k: out.append(a[0])):
            arm_salvage.main(['checkout', '--source', str(copy), '--root', str(self.root / 'checkouts'),
                              '--module', str(module)])
        self.assertEqual(out, [copy])

    def test_run_names_cannot_leave_the_salvage_root(self):
        for bad in ('..', '.hidden', 'a b', 'bin', 'checkouts'):
            with self.assertRaises(ValueError):
                arm_salvage.Salvage(self.root / 'salvage' / bad)


if __name__ == '__main__':
    unittest.main()
