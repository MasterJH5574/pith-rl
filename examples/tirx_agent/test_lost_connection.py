"""A GPU tool's request whose connection to the judge is lost (gpu_run.GpuRunner.execute)."""
import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from . import episode_clock, gpu_run, kcoral_evaluator
from .kcoral_evaluator import JUDGE_BUSY, JUDGE_DISCONNECTED, EvaluationInfrastructureError


class LostConnectionTests(unittest.TestCase):
    """attempts: what each attempt meets: 'silent' (no answer before the slot), 'health' (the check in the slot loses the
    connection), 'closed' (it is answered with 503), 'lost' (the sent request does), 'busy' or 'ok'. ready: what judge_ready then says, True once it is empty."""

    def execute(self, attempts, ready=(), window=60, control=None, clock=None):
        from kcoral.errors import KCoralError, TransportError
        attempts, ready, self.sent, self.slots, self.asked = list(attempts), list(ready), 0, [], 0
        test = self

        def precheck(url, kind, timing):
            if attempts[0] == 'silent':
                attempts.pop(0)
                timing['judge_silent_since'] = time.time() - 30
                raise EvaluationInfrastructureError(JUDGE_DISCONNECTED)

        @contextlib.contextmanager
        def slot(timing, retry, **_):
            timing['slot_acquired'] = time.time() - 10
            test.slots.append(retry)
            yield 0

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, *args, **kwargs):
                test.sent += 1
                found = attempts.pop(0)
                if found == 'lost':
                    raise TransportError('Server disconnected without sending a response.')
                if found == 'busy':
                    raise KCoralError(status_code=503, message='no worker slot')
                return found

        def health():
            if attempts[0] == 'health':
                attempts.pop(0)
                raise TransportError('[Errno 111] Connection refused')
            if attempts[0] == 'closed':
                attempts.pop(0)
                raise KCoralError(status_code=503, message='HTTP 503')
            return {'instance_id': 'i', 'target': {'arch': 'sm_100a'}, 'versions': {'tvm_tirx': kcoral_evaluator.COMPILER}}

        def check(client):
            return kcoral_evaluator.check_judge(SimpleNamespace(health=health))

        def judge_ready(url):
            test.asked += 1
            return ready.pop(0) if ready else True

        tokens = gpu_run.CONTROL.set(control), episode_clock.CLOCK.set(clock)
        try:
            with tempfile.TemporaryDirectory() as directory, mock.patch('kcoral.client.Client', Client), \
                    mock.patch.multiple(gpu_run, precheck_judge=precheck, kcoral_slot=slot, check_judge=check,
                                        judge_ready=judge_ready, judge_wait_seconds=lambda: window, RETRY_SECONDS=.01,
                                        asdict=lambda result: {'status': 'COMPLETED', 'results': {'run': {'said': result}}}):
                return gpu_run.GpuRunner('http://127.0.0.1:1', directory).execute(None, 60)
        finally:
            gpu_run.CONTROL.reset(tokens[0])
            episode_clock.CLOCK.reset(tokens[1])

    def test_a_sent_request_is_sent_once_more_when_the_judge_is_ready(self):
        outcome, service = self.execute(['lost', 'ok'], ready=[False, False, True])
        self.assertEqual((outcome, self.sent, self.asked), ({'said': 'ok'}, 2, 3))
        self.assertEqual(self.slots, [False, True])  # it keeps its place in our queue
        self.assertEqual([lost['connection_lost'] for lost in service['client_timing']['connections_lost']], [JUDGE_DISCONNECTED])

    def test_never_a_third_time(self):
        for attempts in (['lost', 'lost', 'ok'], ['lost', 'health', 'busy', 'silent', 'lost', 'ok']):
            with self.subTest(attempts), self.assertRaises(EvaluationInfrastructureError) as caught:
                self.execute(attempts)
            self.assertEqual((str(caught.exception), self.sent), (JUDGE_DISCONNECTED, attempts.count('lost') + attempts.count('busy')))
            self.assertEqual(len(caught.exception.client_timing), len(attempts) - 1)

    def test_a_request_not_sent_yet_waits_for_the_judge(self):
        outcome, _ = self.execute(['silent', 'health', 'closed', 'closed', 'health', 'ok'])
        self.assertEqual((outcome, self.sent), ({'said': 'ok'}, 1))

    def test_a_judge_that_does_not_come_back_ends_the_wait(self):
        from kcoral.errors import TransportError
        for attempts, error in ((['lost'], EvaluationInfrastructureError), (['health'], TransportError),
                                (['silent'], EvaluationInfrastructureError)):
            with self.subTest(attempts), self.assertRaises(error):  # the text the model reads is that of the lost attempt
                self.execute(attempts, ready=[False] * 1000, window=.2)
            self.assertGreater(self.asked, 1)

    def test_the_waiting_tool_is_told_after_repeated_tries(self):
        def said(attempts, ready):
            told = []
            with contextlib.suppress(EvaluationInfrastructureError):
                self.execute(attempts, ready=ready, window=.3, control=gpu_run.RequestControl(told.append))
            return told
        unanswered = [{'state': 'unanswered', 'tries': tries} for tries in (3, 6, 12)]
        self.assertEqual(said(['lost', 'ok'], [False, True]), [])
        self.assertEqual(said(['silent', 'ok'], [False] * 2 + [True]), [unanswered[0], {'state': 'answers'}])
        self.assertEqual(said(['silent', 'silent', 'ok'], [False, True]), [])  # it answered in between
        self.assertEqual(said(['health'] + ['ok'], [False] * 11 + [True]), [*unanswered, {'state': 'answers'}])
        self.assertEqual(said(['busy'] * 9 + ['ok'], []), [])  # a busy judge answers

    def test_a_busy_judge_is_not_asked_first(self):
        outcome, _ = self.execute(['busy', 'busy', 'ok'])
        self.assertEqual((outcome, self.sent, self.asked, self.slots), ({'said': 'ok'}, 3, 0, [False, True, True]))
        with self.assertRaisesRegex(EvaluationInfrastructureError, JUDGE_BUSY):
            self.execute(['busy', 'ok'], window=-1)

    def test_a_stopped_tool_ends_the_wait(self):
        control = gpu_run.RequestControl()
        threading.Timer(.1, control.cancelled.set).start()
        with self.assertRaises(gpu_run.RequestCancelled) as caught:
            self.execute(['lost'], ready=[False] * 10000, control=control)
        self.assertTrue(gpu_run.may_have_run(caught.exception))

    def test_only_a_request_that_was_sent_and_not_refused_may_have_run(self):
        for attempts, sent in ((['silent'], False), (['health'], False), (['closed'], False), (['busy', 'health'], False),
                               (['lost'], True), (['lost', 'health'], True), (['busy', 'lost'], True)):
            with self.subTest(attempts), self.assertRaises(Exception) as caught:
                self.execute([*attempts, 'silent'], ready=[True] * (len(attempts) - 1) + [False] * 1000, window=.2)
            self.assertEqual(gpu_run.may_have_run(caught.exception), sent)
            text = gpu_run.GpuRunner('http://127.0.0.1:1', '.').unavailable('run_kernel', caught.exception)['output']
            self.assertEqual('nothing ran and the run was not counted' in text, not sent, text)

    def test_the_wait_is_the_judge_time_and_ends_at_the_cap(self):
        clock = episode_clock.EpisodeClock(100, 200)
        self.execute(['lost', 'silent', 'ok'], ready=[False] * 5, clock=clock)
        self.assertAlmostEqual(clock.waits['judge_busy'], 40, delta=2)  # 10 s in the slot, 30 s of silence, the pauses
        with self.assertRaises(episode_clock.WaitCapExceeded):
            self.execute(['lost'], ready=[False] * 1000, clock=episode_clock.EpisodeClock(.1, .1))


class JudgeReadyTests(unittest.TestCase):
    def test_only_a_judge_that_takes_requests_is_ready(self):
        answer = SimpleNamespace(status=200, body={})

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(answer.status)
                self.end_headers()
                self.wfile.write(json.dumps(answer.body).encode())

            def log_message(self, *args):
                pass

        server = HTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{server.server_address[1]}/'
        for status, body, ready in ((200, {'status': 'ok', 'load': {'request_capacity': 8}}, True),
                                    (200, {'status': 'ok', 'load': {'request_capacity': 0}}, False),
                                    (503, {'status': 'closing', 'load': {'request_capacity': 8}}, False), (200, {}, False),
                                    (503, {'status': 'unavailable', 'load': {'request_capacity': 0}}, False)):
            answer.status, answer.body = status, body
            with self.subTest(status=status, body=body):
                self.assertEqual(kcoral_evaluator.judge_ready(url), ready)
        server.shutdown()
        server.server_close()
        self.assertFalse(kcoral_evaluator.judge_ready(url))


if __name__ == '__main__':
    unittest.main()
