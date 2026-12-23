"""Live rollout progress (rollout_progress.py): counts, the W&B rows, the atomic file, and that the
tracked generate returns and raises exactly what the episode does."""
import asyncio
import inspect
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from . import rollout_progress
from .rollout_progress import AXIS, PREFIX, RolloutProgress, episode_outcome, track, wandb_metrics, write_atomic


class FakeWandb:
    """wandb.run / define_metric / log, recording every call."""

    def __init__(self, run=True, fail=None):
        self.run = object() if run else None
        self.defined = []
        self.rows = []
        self.fail = fail

    def define_metric(self, name, step_metric=None):
        self.defined.append((name, step_metric))

    def log(self, row):
        if self.fail is not None:
            raise self.fail
        self.rows.append(row)


class FakeRollout:
    def __init__(self, rollout_id=3, started=1000.):
        self.value = (rollout_id, started)

    def __call__(self):
        return self.value


def args_for(save=None, use_wandb=True):
    return SimpleNamespace(save=save, use_wandb=use_wandb, rollout_batch_size=1, n_samples_per_prompt=4,
                           wandb_always_use_train_step=False)


def graded(passed=True, tokens=1234):
    score = {'reward': 0.7 if passed else -1., 'failure_kind': None if passed else 'no_verified_kernel'}
    return SimpleNamespace(metadata={'task_id': 'gemm', 'tirx_performance_score': score,
                                     'tirx_token_costs': {'generated_tokens': tokens},
                                     'tirx_trace_directory': '/x/episode-7'}, status=None)


def excluded(*kinds):
    meta = {'tirx_excluded': {'failure_kinds': list(kinds)}, 'tirx_performance_score': {'reward': None}}
    return SimpleNamespace(metadata=meta, status=None)


def drain(progress, timeout=10.):
    deadline = time.monotonic() + timeout
    while progress.items.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.01)


class Clock:
    def __init__(self, now=1100.):
        self.now = now

    def __call__(self):
        return self.now


class OutcomeTests(unittest.TestCase):
    def test_outcomes(self):
        self.assertEqual(episode_outcome(graded(), [graded()], None), ('graded', True, []))
        self.assertEqual(episode_outcome(graded(False), [graded(False)], None), ('graded', False, []))
        sample = excluded('sandbox_failure', 'checker_timeout')
        self.assertEqual(episode_outcome(sample, [sample], None),
                         ('excluded', False, ['sandbox_failure', 'checker_timeout']))
        aborted = SimpleNamespace(metadata={}, status=SimpleNamespace(name='ABORTED'))
        self.assertEqual(episode_outcome(aborted, aborted, None), ('aborted', False, ['aborted']))
        self.assertEqual(episode_outcome(graded(), None, ValueError('x')), ('error', False, ['error_ValueError']))
        self.assertEqual(episode_outcome(graded(), None, asyncio.CancelledError()), ('cancelled', False, []))

    def test_real_excluded_placeholder(self):
        from .training import excluded_episode
        from slime.utils.types import Sample

        sample = Sample(group_index=0, index=5, prompt='p', metadata={'task_id': 'gemm',
                                                                      'tirx_performance_score': {'reward': None}})
        placeholder = excluded_episode(sample, 'ungraded', [{'failure_kind': 'checker_oom'}])
        self.assertEqual(episode_outcome(sample, [placeholder], None), ('excluded', False, ['checker_oom']))
        self.assertEqual(episode_outcome(SimpleNamespace(metadata={}), [placeholder], None)[2], ['checker_oom'])


class CountTests(unittest.TestCase):
    def test_counts_and_reset_on_a_new_rollout(self):
        rollout, clock = FakeRollout(), Clock()
        progress = RolloutProgress(heartbeat_seconds=3600, clock=clock, rollout=rollout)
        progress._ensure_thread = lambda: None
        args = args_for()
        for _ in range(4):
            progress.episode_started(args)
        progress.episode_finished(args, graded(), [graded()], None, 10.)
        progress.episode_finished(args, graded(False), [graded(False)], None, 11.)
        progress.episode_finished(args, excluded('sandbox_failure'), [excluded('sandbox_failure')], None, 12.)
        clock.now = 1300.
        progress.episode_finished(args, graded(), None, RuntimeError('judge'), 13.)
        record = progress.items.queue[-1]
        self.assertEqual(record['rollout_id'], 3)
        self.assertEqual(record['rollout_step'], 3)
        self.assertEqual((record['finished'], record['total'], record['in_flight']), (4, 4, 0))
        self.assertEqual((record['graded'], record['passed'], record['ungraded']), (2, 1, 2))
        self.assertEqual((record['excluded'], record['errors']), (1, 1))
        self.assertEqual(record['ungraded_by_cause'], {'sandbox_failure': 1, 'error_RuntimeError': 1})
        self.assertEqual(record['elapsed_seconds'], 300.)
        self.assertEqual(record['last_episode']['outcome'], 'error')
        first = progress.items.queue[0]
        self.assertEqual(first['last_episode']['generated_tokens'], 1234)
        self.assertEqual(first['last_episode']['trace'], 'episode-7')
        rollout.value = (4, 1400.)
        clock.now = 1500.
        progress.episode_started(args)
        progress.episode_finished(args, graded(), [graded()], None, 1.)
        record = progress.items.queue[-1]
        self.assertEqual((record['rollout_id'], record['finished'], record['graded'], record['elapsed_seconds']),
                         (4, 1, 1, 100.))
        self.assertEqual(record['ungraded_by_cause'], {})

    def test_failed_final_reads_are_counted(self):
        progress = RolloutProgress(heartbeat_seconds=3600, clock=Clock(), rollout=FakeRollout())
        progress._ensure_thread = lambda: None
        for passed, failures in ((True, None), (True, ['timed out']), (False, ['timed out', 'exit 137'])):
            sample = graded(passed)
            if failures:
                sample.metadata['tirx_terminal_read_failures'] = failures
            progress.episode_finished(args_for(), sample, [sample], None, 1.)
        record = progress.items.queue[-1]
        self.assertEqual((record['final_read_retried'], record['final_read_failed_twice']), (2, 1))
        self.assertEqual(wandb_metrics(record)['rollout_progress/final_read_failed_twice'], 1)

    def test_cancelled_is_not_finished(self):
        progress = RolloutProgress(heartbeat_seconds=3600, clock=Clock(), rollout=FakeRollout())
        progress._ensure_thread = lambda: None
        progress.episode_started(args_for())
        progress.episode_finished(args_for(), graded(), None, asyncio.CancelledError(), 1.)
        record = progress.items.queue[-1]
        self.assertEqual((record['finished'], record['cancelled'], record['in_flight']), (0, 1, 0))


class WandbTests(unittest.TestCase):
    def test_rows_on_their_own_axis(self):
        wandb = FakeWandb()
        progress = RolloutProgress(heartbeat_seconds=3600, clock=Clock(), rollout=FakeRollout(), wandb_module=wandb)
        progress._ensure_thread = lambda: None
        args = args_for()
        progress.episode_started(args)
        progress.episode_finished(args, excluded('checker oom'), [excluded('checker oom')], None, 5.)
        progress.report(progress.items.get_nowait())
        progress.episode_started(args)
        progress.episode_finished(args, graded(), [graded()], None, 6.)
        progress.report(progress.items.get_nowait())
        self.assertEqual(wandb.defined, [(AXIS, None), (PREFIX + '*', AXIS)])
        self.assertEqual(len(wandb.rows), 2)
        row = wandb.rows[1]
        self.assertEqual(row[AXIS], 1100.)
        for name, value in (('rollout_step', 3), ('finished', 2), ('total', 4), ('graded', 1), ('passed', 1),
                            ('ungraded', 1), ('excluded', 1), ('ungraded_cause/checker_oom', 1),
                            ('episode_wall_seconds', 6.), ('episode_generated_tokens', 1234),
                            ('elapsed_seconds', 100.)):
            self.assertEqual(row[PREFIX + name], value, name)
        self.assertTrue(all(key.startswith(PREFIX) for key in row))
        # A new W&B run (a relaunch) defines the axis again.
        wandb.run = object()
        progress.report(progress._record('heartbeat', 1200.))
        self.assertEqual(len(wandb.defined), 4)
        self.assertNotIn(PREFIX + 'episode_wall_seconds', wandb.rows[-1])

    def test_no_run_or_wandb_off_logs_nothing(self):
        for wandb, use in ((FakeWandb(run=False), True), (FakeWandb(), False)):
            progress = RolloutProgress(heartbeat_seconds=3600, clock=Clock(), rollout=FakeRollout(),
                                       wandb_module=wandb)
            progress._ensure_thread = lambda: None
            progress.episode_started(args_for(use_wandb=use))
            progress.episode_finished(args_for(use_wandb=use), graded(), [graded()], None, 1.)
            progress.report(progress.items.get_nowait())
            self.assertEqual((wandb.rows, wandb.defined), ([], []))

    def test_wandb_failure_is_a_warning_and_the_file_is_still_written(self):
        with tempfile.TemporaryDirectory() as root:
            wandb = FakeWandb(fail=ConnectionError('forge down'))
            progress = RolloutProgress(heartbeat_seconds=3600, clock=Clock(), rollout=FakeRollout(),
                                       wandb_module=wandb)
            progress._ensure_thread = lambda: None
            progress.episode_started(args_for(root))
            progress.episode_finished(args_for(root), graded(), [graded()], None, 1.)
            with self.assertLogs(rollout_progress.logger, 'WARNING') as logs:
                progress.report(progress.items.get_nowait())
            self.assertIn('forge down', logs.output[0])
            self.assertEqual(json.loads((Path(root) / 'rollout-progress.json').read_text())['finished'], 1)


class FileTests(unittest.TestCase):
    def test_atomic_replace(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'sub' / 'rollout-progress.json'
            write_atomic(path, {'finished': 1})
            self.assertEqual(json.loads(path.read_text()), {'finished': 1})
            # A write that fails midway leaves the previous file whole and no temporary behind.
            with mock.patch.object(rollout_progress.json, 'dump', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    write_atomic(path, {'finished': 2})
            self.assertEqual(json.loads(path.read_text()), {'finished': 1})
            self.assertEqual(os.listdir(path.parent), ['rollout-progress.json'])
            with mock.patch.object(rollout_progress.os, 'replace', side_effect=OSError('weka')):
                with self.assertRaises(OSError):
                    write_atomic(path, {'finished': 3})
            self.assertEqual(os.listdir(path.parent), ['rollout-progress.json'])
            write_atomic(path, {'finished': 4})
            self.assertEqual(json.loads(path.read_text()), {'finished': 4})

    def test_readers_never_see_a_partial_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'rollout-progress.json'
            write_atomic(path, {'n': 0, 'pad': 'x' * 100000})
            stop, bad = threading.Event(), []

            def read():
                while not stop.is_set():
                    try:
                        json.loads(path.read_text())
                    except ValueError as error:
                        bad.append(error)

            reader = threading.Thread(target=read)
            reader.start()
            for n in range(200):
                write_atomic(path, {'n': n, 'pad': 'x' * 100000})
            stop.set()
            reader.join()
            self.assertEqual(bad, [])

    def test_path(self):
        self.assertEqual(rollout_progress.progress_path(args_for('/ckpt/run')), Path('/ckpt/run/rollout-progress.json'))
        self.assertIsNone(rollout_progress.progress_path(args_for(None)))
        with mock.patch.dict(os.environ, {'TIRX_ROLLOUT_PROGRESS_FILE': '/elsewhere/p.json'}):
            self.assertEqual(rollout_progress.progress_path(args_for('/ckpt/run')), Path('/elsewhere/p.json'))

    def test_file_unwritable_is_a_warning(self):
        with tempfile.NamedTemporaryFile() as blocker:  # a file where the directory should be
            progress = RolloutProgress(heartbeat_seconds=3600, clock=Clock(), rollout=FakeRollout(),
                                       wandb_module=FakeWandb())
            progress.args = args_for(blocker.name)
            progress.key, progress.started_at, progress.last_progress = (3, 1000.), 1000., 1000.
            with self.assertLogs(rollout_progress.logger, 'WARNING'):
                progress.report(progress._record('heartbeat', 1100.))
            self.assertEqual(len(progress._wandb.rows), 1)


class TrackTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.wandb = FakeWandb()
        self.progress = RolloutProgress(heartbeat_seconds=0.05, rollout=FakeRollout(started=time.time()),
                                        wandb_module=self.wandb)
        self.addCleanup(self.progress.close)
        self.args = args_for(self.root.name)

    def test_result_exception_and_signature_are_the_episodes(self):
        sample, result = graded(), [object()]

        async def generate(args, sample, sampling_params, evaluation=False):
            if sampling_params.get('fail'):
                raise KeyError('episode error')
            return result

        generate.abort_mode = 'request'
        tracked = track(generate, self.progress)
        self.assertIs(asyncio.run(tracked(self.args, sample, {})), result)
        with self.assertRaises(KeyError) as raised:
            asyncio.run(tracked(self.args, sample, {'fail': True}))
        self.assertEqual(raised.exception.args, ('episode error',))
        self.assertIn('evaluation', inspect.signature(tracked).parameters)
        self.assertEqual(tracked.abort_mode, 'request')
        drain(self.progress)
        record = json.loads((Path(self.root.name) / 'rollout-progress.json').read_text())
        self.assertEqual((record['finished'], record['graded'], record['errors']), (2, 1, 1))
        self.assertEqual([row[PREFIX + 'finished'] for row in self.wandb.rows if PREFIX + 'episode_wall_seconds' in row],
                         [1, 2])

    def test_evaluation_and_disabled_are_not_counted(self):
        async def generate(args, sample, sampling_params, evaluation=False):
            return evaluation

        tracked = track(generate, self.progress)
        self.assertTrue(asyncio.run(tracked(self.args, graded(), {}, evaluation=True)))
        with mock.patch.dict(os.environ, {'TIRX_ROLLOUT_PROGRESS': '0'}):
            self.assertFalse(asyncio.run(tracked(self.args, graded(), {})))
        self.assertIsNone(self.progress.key)
        self.assertEqual(self.progress.items.qsize(), 0)

    def test_reporting_failure_never_reaches_the_episode(self):
        async def generate(args, sample, sampling_params, evaluation=False):
            return 'kernel'

        self.progress.rollout = mock.Mock(side_effect=RuntimeError('broken'))
        with self.assertLogs(rollout_progress.logger, 'WARNING'):
            self.assertEqual(asyncio.run(track(generate, self.progress)(self.args, graded(), {})), 'kernel')

    def test_heartbeat_while_episodes_run(self):
        release = threading.Event()

        async def generate(args, sample, sampling_params, evaluation=False):
            while not release.is_set():
                await asyncio.sleep(0.01)
            return []

        path = Path(self.root.name) / 'rollout-progress.json'
        runner = threading.Thread(target=lambda: asyncio.run(track(generate, self.progress)(self.args, graded(), {})))
        runner.start()
        deadline = time.monotonic() + 10
        while not self.wandb.rows and time.monotonic() < deadline:
            time.sleep(0.01)
        release.set()
        runner.join()
        first = json.loads(path.read_text()) if path.exists() else None
        self.assertIsNotNone(first)
        heartbeats = [row for row in self.wandb.rows if PREFIX + 'episode_wall_seconds' not in row]
        self.assertTrue(heartbeats)
        self.assertEqual(heartbeats[0][PREFIX + 'in_flight'], 1)
        self.assertEqual(heartbeats[0][PREFIX + 'finished'], 0)


class GenerateTests(unittest.TestCase):
    def test_tirx_generate_is_tracked(self):
        from . import generate

        self.assertTrue(inspect.iscoroutinefunction(generate.generate))
        self.assertIn('evaluation', inspect.signature(generate.generate).parameters)
        self.assertEqual(generate.generate.__wrapped__.__name__, 'generate')


class CurrentRolloutTests(unittest.TestCase):
    def test_start_is_kept_for_the_same_rollout(self):
        from slime.rollout import sample_hooks

        saved = sample_hooks._current_rollout_id, sample_hooks._current_rollout_started
        self.addCleanup(setattr, sample_hooks, '_current_rollout_started', saved[1])
        self.addCleanup(setattr, sample_hooks, '_current_rollout_id', saved[0])
        with mock.patch.object(sample_hooks.time, 'time', side_effect=[10., 20., 30.]):
            sample_hooks.set_current_rollout_id(5)
            self.assertEqual(sample_hooks.current_rollout(), (5, 10.))
            sample_hooks.set_current_rollout_id(5)  # its evaluation
            self.assertEqual(sample_hooks.current_rollout(), (5, 10.))
            sample_hooks.set_current_rollout_id(6)
            self.assertEqual(sample_hooks.current_rollout(), (6, 20.))


if __name__ == '__main__':
    unittest.main()
