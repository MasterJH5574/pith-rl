"""Order of our kcoral client queue: shortest expected lease first with aging, retries first. CPU-only.

python3 -m unittest examples.tirx_agent.test_judge_queue -v
"""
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

    def served_order(self, waiters, old_style=()):
        """Hold every slot, queue waiters [(name, lease_seconds, retry)] in that order (plus
        old-style FIFO tickets of older clients), then free one slot: the names in service order."""
        from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT, kcoral_slot
        order, lock = [], threading.Lock()

        def wait(name, lease, retry):
            with kcoral_slot(.01, lease_seconds=lease, retry=retry):
                with lock:
                    order.append(name)
                time.sleep(.05)

        tickets = os.path.join(self.runtime.name, 'kcoral-tickets')
        with ExitStack() as rest:
            held = ExitStack()
            held.enter_context(kcoral_slot(.01))
            for _ in range(KCORAL_MAX_IN_FLIGHT - 1):
                rest.enter_context(kcoral_slot(.01))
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

    def test_an_arrival_time_ticket_sorts_among_shifted_ones(self):
        # Queued last with no shift, an older client's request still goes before a long one queued
        # earlier: their keys differ by the long one's shift.
        order = self.served_order([('long', 30.0, False)], old_style=['fifo'])
        self.assertEqual(order, ['fifo', 'long'])


if __name__ == '__main__':
    unittest.main()
