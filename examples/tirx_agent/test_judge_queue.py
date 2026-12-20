"""Order of our kcoral client queue: shortest expected lease first with aging, retries first. CPU-only.

python3 -m unittest examples.tirx_agent.test_judge_queue -v
"""
import contextlib
import os
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from unittest.mock import patch


class QueueKeyTests(unittest.TestCase):
    def test_keys_shift_by_expected_lease_up_to_the_cap_and_retries_lead(self):
        from .kcoral_evaluator import QUEUE_AGING, QUEUE_MAX_SHIFT, QUEUE_RETRY_FRONT, queue_key
        now = 1_797_000_000 * 10**9
        self.assertEqual(queue_key(now), now)
        self.assertEqual(queue_key(now, 2.0), now + int(QUEUE_AGING * 2.0 * 1e9))
        self.assertEqual(queue_key(now, 10**6), now + QUEUE_MAX_SHIFT * 10**9)
        self.assertEqual(queue_key(now, 30.0, retry=True), now - QUEUE_RETRY_FRONT * 10**9)
        self.assertEqual(queue_key(now, -1.0), now)
        # The ticket names keep the 20-digit width of the arrival-time FIFO, so they sort as numbers.
        for key in (queue_key(now), queue_key(now, 1e9), queue_key(now, retry=True)):
            self.assertEqual(len(f'{key:020d}'), 20)

    def test_a_long_request_waits_at_most_the_cap_behind_later_ones(self):
        from .kcoral_evaluator import QUEUE_MAX_SHIFT, queue_key
        now = 1_797_000_000 * 10**9
        long_key = queue_key(now, 10**6)
        later_short = queue_key(now + (QUEUE_MAX_SHIFT + 1) * 10**9, 0.0)
        self.assertLess(long_key, later_short)


class QueueOrderTests(unittest.TestCase):
    """Waiters that queue while every slot is held are served by key, not by arrival."""

    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        patcher = patch.dict(os.environ, {'TIRX_RL_RUNTIME': self.runtime.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runtime.cleanup)

    def served_order(self, waiters, old_style=(), poll=.01, waiter_env=None):
        """Hold every slot, queue waiters [(name, lease_seconds, retry)] in that order (plus
        old-style FIFO tickets of older clients), then free one slot: the names in service order."""
        from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT, kcoral_slot
        order, lock = [], threading.Lock()

        def wait(name, lease, retry):
            with kcoral_slot(poll, lease_seconds=lease, retry=retry):
                with lock:
                    order.append(name)
                time.sleep(.05)

        tickets = os.path.join(self.runtime.name, 'kcoral-tickets')
        with ExitStack() as rest:
            held = ExitStack()
            held.enter_context(kcoral_slot(.01))
            for _ in range(KCORAL_MAX_IN_FLIGHT - 1):
                rest.enter_context(kcoral_slot(.01))
            rest.enter_context(patch.dict(os.environ, waiter_env or {}))  # the waiters' environment
            threads = []
            for name, lease, retry in waiters:
                thread = threading.Thread(target=wait, args=(name, lease, retry))
                thread.start()
                threads.append(thread)
                while len([t for t in os.listdir(tickets) if not t.startswith('.')]) < len(threads):
                    time.sleep(.005)
            for name in old_style:  # an older client's waiter: wait() with no key, i.e. arrival time
                thread = threading.Thread(target=wait, args=(name, None, False))
                thread.start()
                threads.append(thread)
                while len([t for t in os.listdir(tickets) if not t.startswith('.')]) < len(threads):
                    time.sleep(.005)
            held.close()  # free one slot: the waiters pass through it one at a time, by key
            for thread in threads:
                thread.join(10)
        return order

    def test_shortest_expected_lease_first_and_retries_at_the_front(self):
        order = self.served_order([('long', 30.0, False), ('short', 2.0, False), ('retry', 30.0, True)])
        self.assertEqual(order, ['retry', 'short', 'long'])

    def test_head_polling_keeps_the_order_at_the_default_poll(self):
        # The head polls every HEAD_POLL_SECONDS and the rest every 0.5 s: the same service order.
        order = self.served_order([('long', 30.0, False), ('short', 2.0, False), ('retry', 30.0, True)], poll=.5)
        self.assertEqual(order, ['retry', 'short', 'long'])

    def test_a_capped_class_keeps_the_queue_order(self):
        # Training clients with a token each queue by key exactly as arms do.
        order = self.served_order([('long', 30.0, False), ('short', 2.0, False), ('retry', 30.0, True)],
                                  waiter_env={'TIRX_SLOT_CLASS': 'training', 'TIRX_SLOT_CLASS_CAP': '5'})
        self.assertEqual(order, ['retry', 'short', 'long'])

    def test_an_arrival_time_ticket_sorts_among_shifted_ones(self):
        # Queued last with no shift, an older client's request still goes before a long one queued
        # earlier: their keys differ by the long one's shift.
        order = self.served_order([('long', 30.0, False)], old_style=['fifo'])
        self.assertEqual(order, ['fifo', 'long'])


class HeadPollTests(unittest.TestCase):
    """Only the waiter at the head of the queue polls fast (HEAD_POLL_SECONDS)."""

    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        patcher = patch.dict(os.environ, {'TIRX_RL_RUNTIME': self.runtime.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runtime.cleanup)

    def sleeps(self, older, free, enqueue=None):
        """The poll intervals of one wait: _older_live_ticket answers `older` in turn, _try_slot
        `free` (None: all slots held) in turn."""
        from . import kcoral_evaluator as module
        slept, timing = [], {}
        real = module._try_slot
        answers = iter(free)

        def try_slot(directory):
            return real(directory) if next(answers) else None

        patches = [patch.object(module, '_older_live_ticket', side_effect=list(older)),
                   patch.object(module, '_try_slot', side_effect=try_slot),
                   patch.object(module.time, 'sleep', side_effect=slept.append)]
        if enqueue is not None:
            patches.append(patch.object(module, '_enqueue', side_effect=enqueue))
        with ExitStack() as stack:
            for item in patches:
                stack.enter_context(item)
            with module.kcoral_slot(timing=timing):
                pass
        return slept, timing

    def test_only_the_head_polls_fast(self):
        from .kcoral_evaluator import HEAD_POLL_SECONDS
        self.assertEqual(HEAD_POLL_SECONDS, 0.05)
        # Behind two polls, then the head: no slot free on its first poll, one on its second.
        slept, timing = self.sleeps(older=[True, True, False, False], free=[False, True])
        self.assertEqual(slept, [0.5, 0.5, HEAD_POLL_SECONDS])
        self.assertEqual(timing['poll_seconds'], HEAD_POLL_SECONDS)
        self.assertLessEqual(timing['queue_head_at'], timing['slot_acquired'])

    def test_a_waiter_that_loses_the_head_slows_down(self):
        # Head first; then an older ticket appears (e.g. a retry keyed to the front); then head again.
        slept, timing = self.sleeps(older=[False, True, True, False], free=[False, True])
        self.assertEqual(slept, [0.05, 0.5, 0.5])

    def test_the_unordered_fallback_keeps_its_poll(self):
        import errno
        full = OSError(errno.EDQUOT, 'Disk quota exceeded')
        slept, timing = self.sleeps(older=[], free=[False, False, True], enqueue=full)
        self.assertEqual(slept, [0.5, 0.5])
        self.assertEqual((timing['queue'], timing['poll_seconds']), ('unordered (EDQUOT)', 0.5))
        self.assertNotIn('queue_head_at', timing)

    def test_the_hold_log_records_the_poll(self):
        import json
        from pathlib import Path
        self.sleeps(older=[False], free=[True])
        [line] = Path(self.runtime.name, 'kcoral-slot-holds').glob('*.log')
        record = json.loads(line.read_text())
        self.assertEqual(record['poll_seconds'], 0.05)
        self.assertIsNotNone(record['head_at'])


class SlotClassTests(unittest.TestCase):
    """Non-arm clients hold at most their class's share of the slots (SLOT_CLASS_CAPS)."""

    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        patcher = patch.dict(os.environ, {'TIRX_RL_RUNTIME': self.runtime.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runtime.cleanup)
        for name in ('TIRX_SLOT_CLASS', 'TIRX_SLOT_CLASS_CAP'):
            os.environ.pop(name, None)

    def test_classes_and_caps(self):
        from .kcoral_evaluator import slot_class
        self.assertEqual(slot_class(), ('arm', None))
        cases = {('training', ''): ('training', 2), ('audit', ''): ('audit', 1), ('training', '3'): ('training', 3),
                 ('audit', 'training=4,audit=2'): ('audit', 2), ('arm', '2'): ('arm', None),
                 ('training', '6'): ('training', None), ('training', 'x'): ('training', 2),
                 ('other', ''): ('other', None), ('../x', '1'): ('../x', None)}
        for (name, cap), expected in cases.items():
            with self.subTest(name=name, cap=cap), \
                    patch.dict(os.environ, {'TIRX_SLOT_CLASS': name, 'TIRX_SLOT_CLASS_CAP': cap}):
                self.assertEqual(slot_class(), expected)

    def test_at_most_cap_holders_of_a_class_at_once(self):
        from .kcoral_evaluator import kcoral_slot
        lock, active, peak, timings = threading.Lock(), [0], [0], []

        def hold():
            timing = {}
            with kcoral_slot(.01, timing=timing):
                with lock:
                    active[0] += 1
                    peak[0] = max(peak[0], active[0])
                time.sleep(.2)
                with lock:
                    active[0] -= 1
            timings.append(timing)

        with patch.dict(os.environ, {'TIRX_SLOT_CLASS': 'training'}):
            threads = [threading.Thread(target=hold) for _ in range(5)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
        self.assertEqual((peak[0], len(timings)), (2, 5))
        self.assertTrue(all(t['slot_class'] == 'training' for t in timings))
        self.assertGreater(max(t['class_wait_seconds'] for t in timings), .15)

    def test_arms_are_unaffected(self):
        from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT, kcoral_slot
        with ExitStack() as training:
            with patch.dict(os.environ, {'TIRX_SLOT_CLASS': 'audit'}):
                training.enter_context(kcoral_slot(.01))
            started = time.monotonic()
            with ExitStack() as arms:
                timings = [{} for _ in range(KCORAL_MAX_IN_FLIGHT - 1)]
                for timing in timings:
                    arms.enter_context(kcoral_slot(.01, timing=timing))
            self.assertLess(time.monotonic() - started, 1)
        self.assertTrue(all(t['slot_class'] == 'arm' and 'class_wait_seconds' not in t for t in timings))
        self.assertEqual([n for n in os.listdir(self.runtime.name) if n.startswith('kcoral-class-arm')], [])

    def test_the_class_wait_is_off_the_models_clock(self):
        from . import episode_clock
        from .episode_clock import EpisodeClock
        from .kcoral_evaluator import kcoral_slot
        released = threading.Event()

        def first():
            with kcoral_slot(.01):
                released.wait(5)

        with patch.dict(os.environ, {'TIRX_SLOT_CLASS': 'audit'}):
            holder = threading.Thread(target=first)
            holder.start()
            while not any(n.startswith('kcoral-slot-') for n in os.listdir(self.runtime.name)):
                time.sleep(.01)
            threading.Timer(.3, released.set).start()
            clock = EpisodeClock(100, 200)
            token = episode_clock.CLOCK.set(clock)
            try:
                timing = {}
                with kcoral_slot(.01, timing=timing):
                    pass
            finally:
                episode_clock.CLOCK.reset(token)
            holder.join(5)
        self.assertGreater(timing['class_wait_seconds'], .2)
        self.assertGreater(clock.waits['judge_slot'], .2)

    def test_a_class_lock_that_cannot_be_made_falls_back_to_the_queue(self):
        import errno
        from . import kcoral_evaluator as module
        quota = OSError(errno.EDQUOT, 'Disk quota exceeded')
        with patch.dict(os.environ, {'TIRX_SLOT_CLASS': 'training'}), \
                patch.object(module, '_open_lock', side_effect=quota):
            timing = {}
            with module.kcoral_slot(.01, timing=timing) as index:
                self.assertIn(index, range(module.KCORAL_MAX_IN_FLIGHT))
        self.assertEqual((timing['slot_class_fallback'], timing['queue']), ('EDQUOT', 'fifo'))


class SlotWaitRecordTests(unittest.TestCase):
    """Every judge request's slot wait and slot class, in its per-call record (logs only)."""

    def test_the_slot_wait_is_in_the_timing_whether_or_not_a_slot_was_taken(self):
        from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT, RequestCancelled, kcoral_slot, slot_summary
        with tempfile.TemporaryDirectory() as runtime, patch.dict(os.environ, {'TIRX_RL_RUNTIME': runtime}):
            timing = {}
            with kcoral_slot(.01, timing=timing):
                pass
            self.assertEqual(slot_summary(timing)['acquired'], True)
            self.assertGreaterEqual(slot_summary(timing)['wait_seconds'], 0)
            with contextlib.ExitStack() as stack:
                for _ in range(KCORAL_MAX_IN_FLIGHT):
                    stack.enter_context(kcoral_slot(.01))
                cancelled, timing = threading.Event(), {}
                threading.Timer(.2, cancelled.set).start()
                with self.assertRaises(RequestCancelled):
                    with kcoral_slot(.01, timing=timing, cancelled=cancelled):
                        pass
            summary = slot_summary(timing)
            self.assertEqual((summary['acquired'], summary['class'], summary['slot']), (False, 'arm', None))
            self.assertGreaterEqual(summary['wait_seconds'], .15)

    def test_gpu_runs_record_each_attempt_s_slot_wait(self):
        from . import gpu_run
        from .kcoral_evaluator import EvaluationInfrastructureError

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with tempfile.TemporaryDirectory() as runtime, patch.dict(os.environ, {'TIRX_RL_RUNTIME': runtime}), \
                patch('kcoral.client.Client', Client), \
                patch.object(gpu_run, 'precheck_judge'), \
                patch.object(gpu_run, 'check_judge', return_value={'instance_id': 'x'}), \
                patch.object(gpu_run, 'execute_or_busy',
                             side_effect=EvaluationInfrastructureError('Unexpected service target')):
            with self.assertRaises(EvaluationInfrastructureError) as caught:
                gpu_run.GpuRunner('http://127.0.0.1:1', runtime, limit=3).execute(None, 60)
        self.assertEqual(gpu_run.judge_slots(caught.exception)['judge_slot'][0]['acquired'], True)
        self.assertEqual(gpu_run.judge_slots(caught.exception)['judge_slot'][0]['class'], 'arm')
        self.assertEqual(gpu_run.judge_slots(RuntimeError('no timing')), {})

    def test_an_evaluation_records_each_attempt_s_slot_wait_and_its_errors(self):
        import asyncio
        import hashlib
        import json
        from dataclasses import make_dataclass
        from pathlib import Path
        from unittest.mock import MagicMock
        from . import kcoral_evaluator as module
        from .performance_reward import COMPILER
        from .test_b200 import judge_hashes, make_evaluator, ready_build
        source = 'candidate'
        with tempfile.TemporaryDirectory() as runtime, patch.dict(os.environ, {'TIRX_RL_RUNTIME': runtime}):
            evaluator = make_evaluator(runtime)
            report = {'sha256': hashlib.sha256(source.encode()).hexdigest(), 'task_id': evaluator.task_id,
                      'correct': True, 'compiler_version': COMPILER,
                      'reference_sha256': evaluator.hashes[evaluator.reference_name]}
            envelope = {'exit_code': 0, 'stdout': json.dumps(report), 'stderr': '',
                        'source_hashes': judge_hashes(evaluator, source), 'device_uuid': evaluator.expected_device_uuid,
                        'isolation': 'test', 'artifact_sha256': ready_build({})['artifact_sha256']}
            client = MagicMock()
            client.__enter__.return_value = client
            Result = make_dataclass('Result', ['status', 'results', 'request_id', 'error'])
            client.execute.return_value = Result('COMPLETED', {'evaluation': envelope}, 'r', None)

            async def build(runtime, image, task, files, entry, *, large_compile=False, log_dir=None):
                return ready_build(files)
            with patch.object(module, 'Client', return_value=client), \
                    patch.object(module, 'check_judge', return_value={'instance_id': 'test'}), \
                    patch.object(module, 'judge_silent', return_value=False), \
                    patch.object(module, 'build_judge_artifacts', side_effect=build):
                done = asyncio.run(evaluator(source, {'task_id': evaluator.task_id}))
                client.execute.side_effect = module.EvaluationInfrastructureError(module.JUDGE_BUSY)
                with self.assertRaises(module.EvaluationInfrastructureError) as caught:
                    asyncio.run(evaluator(source, {'task_id': evaluator.task_id}))
            records = [json.loads((Path(runtime) / 'gpu' / f'evaluation-00{n}.slot.json').read_text()) for n in (1, 2)]
        self.assertEqual((done['judge_slot']['acquired'], done['judge_slot']['class'], done['judge_slot']['kind']),
                         (True, 'arm', 'evaluate'))
        self.assertEqual([w['attempt'] for w in done['judge_slot_waits']], ['evaluation-001'])
        self.assertEqual(caught.exception.judge_slot['acquired'], True)
        self.assertEqual((records[0]['acquired'], 'error' in records[0]), (True, False))
        self.assertIn('kcoral is busy', records[1]['error'])


if __name__ == '__main__':
    unittest.main()
