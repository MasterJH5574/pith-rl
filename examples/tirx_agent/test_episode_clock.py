"""The episode clock (episode_clock.py): shared-infrastructure waits do not use the model's time."""
import asyncio
import contextlib
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from . import episode_clock
from .episode_clock import EpisodeClock, WaitCapExceeded


class FakeTime:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class EpisodeClockTests(unittest.TestCase):
    def test_waits_do_not_count_and_the_cap_does(self):
        now = FakeTime()
        clock = EpisodeClock(100, 200, now=now)
        now.now += 60
        clock.exclude('judge_slot', 30)
        clock.exclude('judge_queue', 15)
        clock.exclude('sandbox_queue', 5)
        self.assertEqual(clock.model_seconds(), 10)
        self.assertFalse(clock.expired())
        now.now += 89
        self.assertFalse(clock.expired())  # 149 s real, 99 s model
        now.now += 1
        self.assertTrue(clock.expired())
        clock.check_cap()  # 150 s real: under the 200 s cap
        now.now += 50
        with self.assertRaises(WaitCapExceeded):
            clock.check_cap()
        clock.check_cap()  # once: the episode is ending and its last evaluation must not be cut short
        clock.check_judge_wait(59, 60)
        with self.assertRaises(WaitCapExceeded):  # every time, for a judge that stays away
            clock.check_judge_wait(60, 60)
        with self.assertRaises(WaitCapExceeded):
            clock.check_judge_wait(61, 60)
        self.assertTrue(clock.capped())
        record = clock.record()
        self.assertEqual(record['cap_reached'], 200)
        self.assertEqual(record['excluded_seconds'], {'judge_queue': 15, 'judge_slot': 30, 'sandbox_queue': 5})
        self.assertEqual((record['real_seconds'], record['model_seconds']), (200, 150))

    def test_a_wait_without_the_model_never_runs_time_backwards(self):
        now = FakeTime()
        clock = EpisodeClock(100, 200, now=now)
        clock.exclude('judge_busy', 10)  # e.g. a skewed epoch timestamp
        self.assertEqual(clock.model_seconds(), 0)
        clock.exclude('judge_busy', -5)
        clock.exclude('judge_busy', 0)
        self.assertEqual(clock.counts['judge_busy'], 1)
        with self.assertRaises(ValueError):
            clock.exclude('generation', 1)
        with self.assertRaises(ValueError):
            EpisodeClock(100, 50)

    def test_the_running_episode_records_waits_from_worker_threads(self):
        episode_clock.exclude('judge_slot', 5)  # no running episode: nothing to record, no error
        episode_clock.check_cap()
        clock = EpisodeClock(100, 200)

        async def episode():
            token = episode_clock.CLOCK.set(clock)
            try:
                await asyncio.to_thread(episode_clock.exclude, 'judge_slot', 7)
                await asyncio.gather(asyncio.to_thread(episode_clock.exclude, 'judge_queue', 2),
                                     asyncio.to_thread(episode_clock.exclude, 'judge_queue', 3))
            finally:
                episode_clock.CLOCK.reset(token)

        async def other():  # another episode's waits never reach this clock
            episode_clock.exclude('judge_slot', 100)

        async def both():
            await asyncio.gather(episode(), other())

        asyncio.run(both())
        self.assertEqual(dict(clock.waits), {'judge_slot': 7, 'judge_queue': 5})
        self.assertIsNone(episode_clock.CLOCK.get())

    def test_service_waits(self):
        self.assertEqual(episode_clock.service_waits({'queue_ms': 1500, 'lease_wait_ms': 500, 'lease_held_ms': 9}), 2)
        self.assertEqual(episode_clock.service_waits(mock.Mock(queue_ms=None, lease_wait_ms=250)), .25)
        self.assertEqual(episode_clock.service_waits({}), 0)


class JudgeSlotWaitTests(unittest.TestCase):
    def setUp(self):
        self.slots = tempfile.TemporaryDirectory()
        self.environment = mock.patch.dict(os.environ, {'TIRX_RL_RUNTIME': self.slots.name})
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.slots.cleanup()

    def held(self):
        from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT, kcoral_slot
        stack = contextlib.ExitStack()
        holders = [stack.enter_context(contextlib.ExitStack()) for _ in range(KCORAL_MAX_IN_FLIGHT)]
        for holder in holders:
            holder.enter_context(kcoral_slot(.01))
        return stack, holders

    def test_the_slot_wait_is_excluded(self):
        from .kcoral_evaluator import kcoral_slot
        clock = EpisodeClock(100, 200)
        stack, holders = self.held()
        with stack:
            threading.Timer(.4, holders[2].close).start()
            token = episode_clock.CLOCK.set(clock)
            try:
                with kcoral_slot(.01) as index:
                    self.assertEqual(index, 2)
            finally:
                episode_clock.CLOCK.reset(token)
        self.assertGreaterEqual(clock.waits['judge_slot'], .3)
        self.assertLess(clock.model_seconds(), .3)

    def test_a_slot_that_never_frees_ends_at_the_cap(self):
        from .kcoral_evaluator import kcoral_slot
        now = FakeTime()
        clock = EpisodeClock(100, 200, now=now)
        stack, _ = self.held()
        with stack:
            now.now += 250
            token = episode_clock.CLOCK.set(clock)
            try:
                with self.assertRaises(WaitCapExceeded):
                    with kcoral_slot(.01):
                        pass
            finally:
                episode_clock.CLOCK.reset(token)
            # The waiter left no ticket behind for the queue.
            tickets = os.path.join(self.slots.name, 'kcoral-tickets')
            self.assertEqual([t for t in os.listdir(tickets) if not t.startswith('.')], [])
        with kcoral_slot(.01) as index:
            self.assertEqual(index, 0)


class GpuRunnerCapTests(unittest.TestCase):
    def test_the_cap_is_not_reported_as_an_unavailable_service(self):
        import io
        import tarfile
        from . import gpu_run

        class Workspace:
            async def run(self, command):  # run_kernel's own check of the arguments: it passes
                return {'exit_code': 0, 'timed_out': False, 'output': ''}

            async def snapshot(self, path):
                with tarfile.open(path, 'w') as tar:
                    info = tarfile.TarInfo('./k.py')
                    info.size = 1
                    tar.addfile(info, io.BytesIO(b'k'))

        with tempfile.TemporaryDirectory() as directory:
            runner = gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=3)
            with mock.patch.object(gpu_run.GpuRunner, 'request', side_effect=WaitCapExceeded('cap')):
                with self.assertRaises(WaitCapExceeded):
                    asyncio.run(runner(Workspace(), ['/workspace/k.py']))
            # Any other failure to reach the service stays a refused, uncounted run.
            with mock.patch.object(gpu_run.GpuRunner, 'request', side_effect=RuntimeError('busy')):
                refused = asyncio.run(runner(Workspace(), ['/workspace/k.py']))
            self.assertEqual(refused['exit_code'], 1)
            self.assertEqual(runner.used, 0)

    def test_a_dropped_connection_is_the_judge_time(self):
        from kcoral.errors import TransportError
        from . import gpu_run
        from .kcoral_evaluator import JUDGE_DISCONNECTED, EvaluationInfrastructureError

        @contextlib.contextmanager
        def slot(timing=None, **kwargs):
            timing['slot_acquired'] = time.time() - 30  # the attempt held the judge for 30 s
            yield 0

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def health(self):
                raise TransportError('connection refused')

            def execute(self, *args, **kwargs):
                raise TransportError('Server disconnected without sending a response.')

        cases = ((TransportError, mock.patch.object(gpu_run, 'check_judge', side_effect=Client.health)),
                 (EvaluationInfrastructureError, mock.patch.object(gpu_run, 'check_judge', return_value={})))
        for raised, health in cases:
            with self.subTest(raised=raised.__name__), tempfile.TemporaryDirectory() as directory, health, \
                    mock.patch.object(gpu_run, 'kcoral_slot', slot), mock.patch('kcoral.client.Client', Client), \
                    mock.patch.object(gpu_run, 'judge_wait_seconds', return_value=-1):
                clock = EpisodeClock(100, 200)
                token = episode_clock.CLOCK.set(clock)
                try:
                    with self.assertRaises(raised) as caught:  # still the unavailable service the model sees
                        gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=3).execute(None, 60)
                finally:
                    episode_clock.CLOCK.reset(token)
                if raised is EvaluationInfrastructureError:
                    self.assertEqual(str(caught.exception), JUDGE_DISCONNECTED)
                self.assertAlmostEqual(clock.waits['judge_busy'], 30, delta=1)


if __name__ == '__main__':
    unittest.main()
