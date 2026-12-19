"""The kcoral slot hold log (kcoral_evaluator.log_slot_hold) and its reader (slot_holds). CPU-only.

python3 -m unittest examples.tirx_agent.test_slot_holds -v
"""
import errno
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

FIELDS = {'wait_start', 'acquired', 'released', 'slot', 'pool', 'queue_position', 'queue', 'kind', 'retry',
          'expected_lease_seconds', 'poll_seconds', 'head_at', 'host', 'pid', 'run', 'job', 'program',
          'class', 'class_wait', 'busy_retries', 'outcome', 'error'}


def _hold_many(runtime, count):
    os.environ['TIRX_RL_RUNTIME'] = runtime
    from .kcoral_evaluator import kcoral_slot
    for _ in range(count):
        with kcoral_slot(.01, kind='evaluate'):
            pass


class HoldLogTests(unittest.TestCase):
    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        patcher = patch.dict(os.environ, {'TIRX_RL_RUNTIME': self.runtime.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runtime.cleanup)
        for name in ('TIRX_SLOT_KIND', 'TIRX_RL_OUTPUT'):
            os.environ.pop(name, None)

    def lines(self):
        holds = Path(self.runtime.name, 'kcoral-slot-holds')
        if not holds.exists():
            return []
        return [line for path in sorted(holds.glob('*.log')) for line in path.read_text().splitlines(keepends=True)]

    def records(self):
        lines = self.lines()
        for line in lines:
            self.assertTrue(line.endswith('\n'))
            self.assertLess(len(line.encode()), 4096)
        return [json.loads(line) for line in lines]

    def test_a_hold_writes_one_well_formed_line_after_its_release(self):
        from .kcoral_evaluator import kcoral_slot
        timing = {}
        with patch.dict(os.environ, {'TIRX_RL_OUTPUT': '/weka/runs/v12r-arm/', 'SLURM_JOB_ID': '7',
                                     'SLURM_STEP_ID': '3'}):
            with kcoral_slot(.01, timing=timing, lease_seconds=2.0, kind='gpu_run') as index:
                self.assertEqual(self.lines(), [])  # nothing is written while the slot is held
        [record] = self.records()
        self.assertEqual(set(record), FIELDS)
        self.assertEqual(record['slot'], index)
        self.assertEqual((record['pool'], record['kind'], record['outcome']), ('kcoral', 'gpu_run', 'ok'))
        self.assertEqual((record['queue'], record['queue_position']), ('fifo', 0))
        self.assertEqual((record['run'], record['job'], record['pid']), ('v12r-arm', '7.3', os.getpid()))
        self.assertEqual(record['expected_lease_seconds'], 2.0)
        self.assertEqual((record['wait_start'], record['acquired']), (timing['slot_wait_start'], timing['slot_acquired']))
        self.assertLessEqual(record['wait_start'], record['acquired'])
        self.assertLessEqual(record['acquired'], record['released'])
        self.assertLessEqual(record['released'], time.time())
        day = time.strftime('%Y-%m-%d', time.gmtime(record['released']))
        self.assertTrue(Path(self.runtime.name, 'kcoral-slot-holds', f'{day}.log').exists())

    def test_a_body_that_raises_still_writes_one_line_and_frees_the_slot(self):
        from .kcoral_evaluator import kcoral_slot
        with self.assertRaises(KeyError):
            with kcoral_slot(.01, kind='recheck') as index:
                raise KeyError('judge')
        [record] = self.records()
        self.assertEqual((record['slot'], record['kind'], record['outcome']), (index, 'recheck', 'KeyError'))
        self.assertIsNotNone(record['released'])
        with kcoral_slot(.01) as again:
            self.assertEqual(again, index)  # released
        self.assertEqual([r['outcome'] for r in self.records()], ['KeyError', 'ok'])

    def test_a_wait_that_never_gets_a_slot_is_recorded_as_abandoned(self):
        from . import kcoral_evaluator as module

        class Cap(Exception):
            pass

        with patch.object(module, '_try_slot', return_value=None), \
                patch.object(module.episode_clock, 'check_cap', side_effect=Cap()):
            with self.assertRaises(Cap):
                with module.kcoral_slot(.01, kind='evaluate'):
                    self.fail('no slot was taken')
        [record] = self.records()
        self.assertEqual((record['acquired'], record['slot'], record['outcome']), (None, None, 'Cap'))
        self.assertGreaterEqual(record['released'], record['wait_start'])

    def test_a_logging_failure_never_reaches_the_holder(self):
        from . import kcoral_evaluator as module
        quota = OSError(errno.EDQUOT, 'Disk quota exceeded')
        for target in ('open', 'write', 'makedirs'):
            with self.subTest(target=target), patch.object(module.os, target, side_effect=quota):
                timing = {}
                with module.kcoral_slot(.01, timing=timing, kind='profile') as index:
                    pass
                self.assertEqual(timing['slot_index'], index)
        # The body's own exception is still the one raised.
        with patch.object(module.os, 'write', side_effect=quota), self.assertRaises(ValueError):
            with module.kcoral_slot(.01):
                raise ValueError('body')
        # A record that cannot be built (e.g. an unserialisable timing value) is dropped too.
        with patch.object(module, 'slot_hold_record', side_effect=TypeError('bad')):
            with module.kcoral_slot(.01):
                pass
        self.assertEqual(self.lines(), [])
        # A path that cannot become the log directory.
        holds = Path(self.runtime.name, 'kcoral-slot-holds')
        shutil.rmtree(holds, ignore_errors=True)
        holds.write_text('')
        with module.kcoral_slot(.01):
            pass

    def test_the_line_is_one_append_write(self):
        from . import kcoral_evaluator as module
        calls = []
        real_open, real_write = os.open, os.write

        def spy_open(path, flags, *args):
            if 'kcoral-slot-holds' in str(path):
                calls.append(('open', flags))
            return real_open(path, flags, *args)

        def spy_write(descriptor, data):
            calls.append(('write', data))
            return real_write(descriptor, data)

        with patch.object(module.os, 'open', spy_open), patch.object(module.os, 'write', spy_write), \
                patch.object(module, 'mark_slot_acquired'):  # its own file, from another thread
            with module.kcoral_slot(.01):
                pass
        [(_, flags), (_, data)] = calls
        self.assertTrue(flags & os.O_APPEND and flags & os.O_CREAT)
        self.assertEqual(data.count(b'\n'), 1)
        self.assertTrue(data.endswith(b'\n'))

    def test_an_acquisition_is_noted_off_the_holders_path(self):
        from . import kcoral_evaluator as module
        writers = []
        real = module.mark_slot_acquired
        with patch.object(module, 'mark_slot_acquired', side_effect=lambda *a: writers.append(real(*a))):
            with module.kcoral_slot(.01, kind='evaluate') as index:
                writers[0].join(5)
                [marker] = [json.loads(line) for path in Path(self.runtime.name, 'kcoral-slot-holds').glob('*.acquired')
                            for line in path.read_text().splitlines()]
        self.assertEqual((marker['slot'], marker['kind'], marker['released'], marker['outcome']),
                         (index, 'evaluate', None, 'held'))
        [record] = self.records()
        self.assertEqual((record['acquired'], record['pid'], record['host']),
                         (marker['acquired'], marker['pid'], marker['host']))
        # A marker that cannot be written never reaches the holder.
        with patch.object(module.threading, 'Thread', side_effect=RuntimeError('no threads')):
            with module.kcoral_slot(.01):
                pass

    def test_kind_comes_from_the_process_then_the_caller_then_timing(self):
        from .kcoral_evaluator import kcoral_slot
        with kcoral_slot(.01, timing={'kind': 'calibrate'}):
            pass
        with kcoral_slot(.01):
            pass
        with patch.dict(os.environ, {'TIRX_SLOT_KIND': 'calibrate'}), kcoral_slot(.01, kind='evaluate'):
            pass
        self.assertEqual([r['kind'] for r in self.records()], ['calibrate', 'other', 'calibrate'])

    def test_long_values_are_cut_to_keep_the_line_under_4_kb(self):
        from .kcoral_evaluator import kcoral_slot
        with patch.dict(os.environ, {'TIRX_RL_OUTPUT': '/x/' + 'r' * 10000}), kcoral_slot(.01):
            pass
        [record] = self.records()
        self.assertEqual(record['run'], 'r' * 200)

    def test_concurrent_writers_never_interleave(self):
        context = multiprocessing.get_context('fork')
        workers = [context.Process(target=_hold_many, args=(self.runtime.name, 25)) for _ in range(4)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(60)
        self.assertEqual([w.exitcode for w in workers], [0] * 4)
        records = self.records()
        self.assertEqual(len(records), 100)
        self.assertEqual({r['pid'] for r in records}, {w.pid for w in workers})


class HolderTests(unittest.TestCase):
    """Every holder names its kind, and a hold whose request failed is still recorded."""

    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        patcher = patch.dict(os.environ, {'TIRX_RL_RUNTIME': self.runtime.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runtime.cleanup)

    def records(self):
        holds = Path(self.runtime.name, 'kcoral-slot-holds')
        return [json.loads(line) for path in sorted(holds.glob('*.log')) for line in path.read_text().splitlines()]

    def test_every_caller_names_its_kind(self):
        import re
        root = Path(__file__).resolve().parents[2]
        sources = [*root.glob('examples/tirx_agent/*.py'), *root.glob('setup/tirx-b200/**/*.py')]
        calls = 0
        for path in sources:
            if path.name.startswith('test_'):
                continue
            text = path.read_text()
            for match in re.finditer(r'with kcoral_slot\(', text):  # every holder takes it in a with
                depth, end = 1, match.end()
                while depth:  # to the call's closing parenthesis
                    depth += {'(': 1, ')': -1}.get(text[end], 0)
                    end += 1
                calls += 1
                self.assertIn('kind=', text[match.end():end], f'{path.relative_to(root)}: {text[match.start():end]}')
        self.assertGreaterEqual(calls, 10)

    def test_failed_evaluate_requests_are_recorded_with_their_error(self):
        from kcoral.errors import KCoralError, TransportError
        from . import kcoral_evaluator as module
        from .test_b200 import KcoralQueueTests, evaluate
        cases = (('health', TransportError('connection reset'), module.EvaluationInfrastructureError,
                  module.JUDGE_DISCONNECTED),
                 ('execute', TransportError('Server disconnected'), module.EvaluationInfrastructureError,
                  module.JUDGE_DISCONNECTED),
                 ('execute', KCoralError(status_code=500, message='internal error'), KCoralError, 'internal error'),
                 ('execute', KCoralError(status_code=503, message='no worker slot'), module.EvaluationInfrastructureError,
                  module.JUDGE_BUSY))
        for index, (call, failure, raised, text) in enumerate(cases):
            with self.subTest(call=call, failure=failure), tempfile.TemporaryDirectory() as root:
                evaluator, client, src = KcoralQueueTests.evaluator_and_client(None, root)
                getattr(client, call).side_effect = failure
                token = module.BUSY_RETRIES.set(index)
                try:
                    with patch.object(module, 'Client', return_value=client), self.assertRaises(raised):
                        evaluate(evaluator, src, Path(root) / 'evaluation')
                finally:
                    module.BUSY_RETRIES.reset(token)
                record = self.records()[-1]
                self.assertEqual((record['kind'], record['outcome'], record['busy_retries']),
                                 ('evaluate', raised.__name__, index))
                self.assertIn(text, record['error'])
                self.assertIsNotNone(record['acquired'])
        self.assertEqual(len(self.records()), len(cases))

    def test_gpu_run_records_every_busy_attempt_and_keeps_client_timing(self):
        from kcoral.errors import KCoralError
        from . import gpu_run

        class Client:  # the judge refuses as busy (503), then fails (500)
            answers = iter([KCoralError(status_code=503, message='no worker slot'),
                            KCoralError(status_code=500, message='internal error')])

            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, *args, **kwargs):
                raise next(self.answers)

        with tempfile.TemporaryDirectory() as directory, patch('kcoral.client.Client', Client), \
                patch.object(gpu_run, 'check_judge', return_value={}), patch.object(gpu_run.time, 'sleep'):
            with self.assertRaises(KCoralError) as caught:
                gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=3).execute(None, 60, 2.0, 'profile')
        attempts = caught.exception.client_timing
        self.assertEqual([a['busy_retries'] for a in attempts], [0, 1])
        self.assertTrue(all('slot_acquired' in a for a in attempts))
        records = self.records()
        self.assertEqual([(r['kind'], r['busy_retries'], r['outcome']) for r in records],
                         [('profile', 0, 'EvaluationInfrastructureError'), ('profile', 1, 'KCoralError')])
        self.assertTrue(records[1]['retry'])


class PrecheckTests(unittest.TestCase):
    """A judge that does not answer /health in time is refused before any slot is taken."""

    def setUp(self):
        self.runtime = tempfile.TemporaryDirectory()
        patcher = patch.dict(os.environ, {'TIRX_RL_RUNTIME': self.runtime.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.runtime.cleanup)

    def records(self):
        holds = Path(self.runtime.name, 'kcoral-slot-holds')
        return [json.loads(line) for path in sorted(holds.glob('*.log')) for line in path.read_text().splitlines()]

    def test_only_a_judge_that_never_answers_is_silent(self):
        import http.server
        import socket
        import threading
        from .kcoral_evaluator import judge_silent
        try:
            import httpx  # noqa: F401
        except ImportError:
            self.skipTest('httpx is not installed')
        stalled = socket.socket()
        stalled.bind(('127.0.0.1', 0))
        stalled.listen(4)  # accepts (as a stalled tunnel does) and never answers
        self.addCleanup(stalled.close)

        class Health(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(503)  # an answer, even an error, is not silence
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(('127.0.0.1', 0), Health)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        refused = socket.socket()
        refused.bind(('127.0.0.1', 0))
        port = refused.getsockname()[1]
        refused.close()
        started = time.monotonic()
        self.assertTrue(judge_silent(f'http://127.0.0.1:{stalled.getsockname()[1]}', .3))
        self.assertLess(time.monotonic() - started, 5)
        self.assertFalse(judge_silent(f'http://127.0.0.1:{server.server_address[1]}', 5))
        self.assertFalse(judge_silent(f'http://127.0.0.1:{port}', 5))

    def test_evaluate_refuses_a_silent_judge_without_a_slot(self):
        from . import kcoral_evaluator as module
        from .test_b200 import KcoralQueueTests, evaluate
        with tempfile.TemporaryDirectory() as root:
            evaluator, client, src = KcoralQueueTests.evaluator_and_client(None, root)
            with patch.object(module, 'judge_silent', return_value=True), \
                    patch.object(module, 'Client', return_value=client) as factory, \
                    patch.object(module, '_try_slot', wraps=module._try_slot) as slots:
                before = time.monotonic()
                with self.assertRaises(module.EvaluationInfrastructureError) as caught:
                    evaluate(evaluator, src, Path(root) / 'evaluation')
        self.assertEqual(str(caught.exception), module.JUDGE_DISCONNECTED)
        self.assertIn(str(caught.exception), module.RETRYABLE_JUDGE_ERRORS)  # generate() retries it
        self.assertGreaterEqual(caught.exception.submitted_at, before)  # JudgeWindow counts the check
        self.assertEqual((factory.call_count, slots.call_count), (0, 0))
        [record] = self.records()
        self.assertEqual((record['acquired'], record['slot'], record['outcome'], record['kind']),
                         (None, None, 'JudgeSilent', 'evaluate'))

    def test_an_answering_judge_takes_the_usual_path(self):
        from . import kcoral_evaluator as module
        from .test_b200 import KcoralQueueTests, evaluate
        with tempfile.TemporaryDirectory() as root:
            evaluator, client, src = KcoralQueueTests.evaluator_and_client(None, root)
            with patch.object(module, 'judge_silent', return_value=False), \
                    patch.object(module, 'Client', return_value=client):
                evaluate(evaluator, src, Path(root) / 'evaluation')
        client.health.assert_called()  # the in-slot check stays
        self.assertEqual([r['outcome'] for r in self.records()], ['ok'])

    def test_a_gpu_run_against_a_silent_judge_is_off_the_clock_and_takes_no_slot(self):
        from . import episode_clock, gpu_run
        from . import kcoral_evaluator as module
        from .episode_clock import EpisodeClock

        def silent(url, seconds=None):
            time.sleep(.2)  # the check's wait
            return True

        clock = EpisodeClock(100, 200)
        token = episode_clock.CLOCK.set(clock)
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(module, 'judge_silent', silent), \
                    patch.object(module, '_try_slot') as slots:
                with self.assertRaises(module.EvaluationInfrastructureError) as caught:
                    gpu_run.GpuRunner('http://127.0.0.1:1', directory, limit=3).execute(None, 60)
        finally:
            episode_clock.CLOCK.reset(token)
        self.assertEqual(str(caught.exception), module.JUDGE_DISCONNECTED)
        slots.assert_not_called()
        self.assertGreaterEqual(clock.waits['judge_busy'], .2)
        self.assertIn('judge_silent_since', caught.exception.client_timing[0])


class RecheckKindTests(unittest.IsolatedAsyncioTestCase):
    async def test_final_evaluation_marks_its_measures_as_rechecks(self):
        from .performance_reward import RECHECK, final_evaluation
        seen = []

        async def evaluate(source, metadata):
            seen.append(RECHECK.get())
            return {'correct': False, 'eligible': False, 'numerically_correct': False, 'failure_kind': 'numerics'}

        try:
            await final_evaluation(evaluate, 'source', {'task_id': 'gemm'})
        except Exception:  # noqa: BLE001 - only the measures' context matters here
            pass
        self.assertTrue(seen)
        self.assertTrue(all(seen))
        self.assertFalse(RECHECK.get())


class ReaderTests(unittest.TestCase):
    def record(self, wait_start, acquired, released, slot, kind='evaluate', outcome='ok', **extra):
        return {'wait_start': wait_start, 'acquired': acquired, 'released': released, 'slot': slot,
                'pool': 'kcoral', 'kind': kind, 'outcome': outcome, 'host': 'h', **extra}

    def test_occupancy_kinds_and_handover_gaps(self):
        from .slot_holds import summarise
        records = [
            self.record(0, 0, 10, 0),
            self.record(5, 11, 20, 0, kind='recheck'),  # queued at 10: a 1 s handover gap
            self.record(0, 0, 20, 1, kind='gpu_run', outcome='KCoralError'),
            self.record(30, 30, 40, 1),  # nobody waited at 20: an idle gap, not a handover
            self.record(12, None, 15, None, outcome='EpisodeCap'),
            self.record(1, 1, 2, 2, kind='other', program='audit.py'),
        ]
        report = summarise(records, 0, 40, slots=3)
        self.assertEqual(report['holds'], 5)
        self.assertEqual(report['abandoned'], 1)
        held = 10 + 9 + 20 + 10 + 1
        self.assertAlmostEqual(report['occupancy']['utilisation'], round(held / 120, 4))
        self.assertEqual(report['kinds']['recheck']['wait_p50_seconds'], 6)
        self.assertEqual(report['kinds']['gpu_run']['not_ok'], {'KCoralError': 1})
        self.assertEqual(report['kinds']['evaluate']['abandoned'], 1)
        self.assertIn('other:audit.py', report['kinds'])
        self.assertEqual(report['handover_gaps']['count'], 1)
        self.assertEqual(report['handover_gaps']['max_seconds'], 1)

    def test_holds_are_clipped_to_the_window(self):
        from .slot_holds import summarise
        report = summarise([self.record(0, 0, 100, 0)], 50, 150, slots=1)
        self.assertAlmostEqual(report['occupancy']['utilisation'], .5)
        self.assertAlmostEqual(report['occupancy']['all_held_fraction'], .5)

    def test_acquisitions_without_a_hold_line_are_flagged(self):
        from .slot_holds import unreleased
        def marker(slot, acquired, pid, host='h'):
            return {**self.record(acquired - 1, acquired, None, slot, outcome='held'), 'pid': pid, 'host': host}
        markers = [marker(0, 10, 1), marker(1, 20, 2), marker(2, 30, 3), marker(3, 40, 4, host='other')]
        records = [{**self.record(9, 10, 15, 0), 'pid': 1},  # released with its line
                   {**self.record(24, 25, 28, 1), 'pid': 9}]  # slot 1 taken again: pid 2 died holding it
        alive = {('h', 3): True}
        found = unreleased(markers, records, alive=lambda host, pid: alive.get((host, pid), None if host == 'other' else False))
        self.assertEqual([(u['slot'], u['pid'], u['status'], u['pid_alive']) for u in found],
                         [(1, 2, 'released without a line', False), (2, 3, 'may still be held', True),
                          (3, 4, 'may still be held', None)])
        self.assertEqual(found[0]['slot_taken_again'], 25)
        self.assertEqual([u['slot'] for u in unreleased(markers, records, until=25, alive=lambda *a: None)], [1])

    def test_the_command_reports_a_live_unreleased_holder(self):
        import contextlib
        import io
        import socket
        from .slot_holds import main
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, '2026-12-19.acquired').write_text(json.dumps(
                {**self.record(0, 1, None, 4, outcome='held'), 'host': socket.gethostname(), 'pid': os.getpid()}) + '\n')
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(main([directory]), 0)
            self.assertIn(f'slot 4 {socket.gethostname()} pid {os.getpid()} (alive)', text.getvalue())
            self.assertIn('may still be held', text.getvalue())

    def test_the_command_reads_a_log_directory_and_skips_malformed_lines(self):
        import contextlib
        import io
        from .slot_holds import main
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory, '2026-12-19.log')
            log.write_text(json.dumps(self.record(0, 1, 5, 0, run='a')) + '\n{"broken\n'
                           + json.dumps(self.record(0, 2, 6, 1, run='b')) + '\n')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main([directory, '--json', '--run', 'a']), 0)
            report = json.loads(out.getvalue())
            self.assertEqual((report['holds'], report['malformed_lines']), (1, 1))
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(main([str(log), '--since', '1970-01-01T00:00:00', '--until', '10']), 0)
            self.assertIn('handover gaps', text.getvalue())


if __name__ == '__main__':
    unittest.main()
