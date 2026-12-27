import contextlib
from dataclasses import make_dataclass
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import validate_start_timing as validate

Result = make_dataclass('Result', ['status', 'request_id', 'error', 'lease_held_ms', 'results'])
TASKS = {'gemm_swiglu', 'gqa_causal_prefill', 'fp8_blockwise_gemm', 'grouped_fp8_gemm', 'mxfp8_gemm', 'nvfp4_gemm',
         'gqa_varlen_prefill', 'gemm_mlp', 'gqa_prefill_d256', 'gqa_window_attention', 'gdn_decode', 'gdn_verify',
         'kda_decode', 'top_k_top_p', 'mla_decode', 'moe_routing', 'gdn_prefill',
         'top_k_varlen', 'gemm_bf16_nvfp4', 'attention_residual', 'gemm_bf16_fp8', 'video_qkv_projection', 'paged_gqa_decode',
         'grouped_gemm'}


def result(only, latency=.1, baseline=.2, lease=None):
    report = {'latency_ms': latency, 'baseline_ms': baseline, 'correct': not only,
              **({'timing_only': True} if only else {'correctness_cases': []})}
    return Result('COMPLETED', 'r', None, lease or (2000 if only else 5000),
                  {'evaluation': {'exit_code': 0, 'stderr': '', 'stdout': json.dumps(report)}})


class ValidateStartTimingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / 'out'

    def run_main(self, *arguments, answer=result):
        """(the timing_only flags sent, exit message or None, printed) of one run against a fake judge."""
        sent = []
        client = mock.MagicMock()
        client.__enter__.return_value = client
        client.execute.side_effect = lambda request, **_: sent.append(request[1]) or answer(request[1])
        printed = io.StringIO()
        with mock.patch.object(validate, 'Client', return_value=client), \
                mock.patch.object(validate, 'program', lambda variant, only: (variant.id, only)), \
                mock.patch.object(validate, 'rollout_waiting', return_value=(0,)), \
                mock.patch.object(validate.time, 'sleep'), mock.patch.dict('os.environ', TIRX_KCORAL_URL='url'), \
                mock.patch('sys.argv', ['x', str(self.output), '--rollout-runtime', 'unused', *arguments]), contextlib.redirect_stdout(printed):
            try:
                message = validate.main()
            except SystemExit as error:
                message = error.code
        return sent, message, printed.getvalue()

    def test_the_default_is_the_fastest_start_kernel_of_each_staged_task(self):
        picked = validate.chosen([])
        self.assertEqual({v.task for v in picked}, TASKS)
        for variant in picked:
            self.assertEqual(variant.latency_ms, min(v.latency_ms for v in validate.variants().values()
                                                     if v.task == variant.task))
        self.assertEqual(validate.chosen(['gemm_swiglu', 'gemm_swiglu__start_best_2948674e']),
                         validate.chosen(['gemm_swiglu']))
        with self.assertRaises(ValueError):
            validate.chosen(['gemm'])
        sent, message, printed = self.run_main('--plan')
        self.assertEqual((sent, message), ([], None))
        self.assertIn('240 requests to send, about 2400 GPU seconds', printed)
        self.assertFalse(self.output.exists())

    def test_it_continues_where_it_stopped(self):
        answers = [result(False), result(True), Result('FAILED', 'r', 'busy', None, {})]
        sent, message, _ = self.run_main('gemm_swiglu', '--pairs', '2', answer=lambda only: answers.pop(0))
        self.assertEqual(sent, [False, True, True])
        self.assertIn('no timing', message)
        self.assertIn('2 requests to send, about 7 GPU seconds', self.run_main('gemm_swiglu', '--pairs', '2', '--plan')[2])
        sent, message, _ = self.run_main('gemm_swiglu', '--pairs', '2')
        self.assertEqual((sent, message), ([True, False], None))
        summary = json.loads((self.output / 'summary.json').read_text())['gemm_swiglu__start_best_2948674e']
        self.assertEqual(summary['pairs'], 2)
        self.assertEqual(self.run_main('gemm_swiglu', '--pairs', '2')[:2], ([], None))
        with mock.patch.object(validate, 'BUILD', 'other'):
            sent, message, _ = self.run_main('gemm_swiglu', '--pairs', '3')
        self.assertEqual(sent, [])
        self.assertIn('other judge files', message)

    def test_each_time_must_agree(self):
        for numbers, failed in (({'latency': .1019}, None), ({'latency': .1021}, 'latency_agrees'),
                                ({'baseline': .205}, 'baseline_agrees'), ({'lease': 9000}, 'lease_no_longer')):
            rows = [{'timing_only': only, 'lease_held_ms': r.lease_held_ms,
                     'report': json.loads(r.results['evaluation']['stdout'])}
                    for only in (False, True) for r in [result(only, **(numbers if only else {}))]]
            checks = validate.compare(rows, .02)['checks']
            self.assertEqual([name for name, passed in checks.items() if not passed], [failed] if failed else [])


if __name__ == '__main__':
    unittest.main()
