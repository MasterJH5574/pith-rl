"""Identity, failure and noise regressions for b200-log1p-median3-v2."""
from hashlib import sha256
import math
import unittest
from unittest.mock import AsyncMock
from .performance_reward import (CALIBRATION,DEVICE,VERSION,final_evaluation,
                                  group_advantages,score_rechecks)
TASK=next(iter(CALIBRATION))
SOURCE='example'
SHA=sha256(SOURCE.encode()).hexdigest()

def reports(times):
    _,worker,version,oracle=CALIBRATION[TASK]
    return [dict(task_id=TASK,correct=True,eligible=True,numerically_correct=True,
                 sha256=SHA,device_uuid=DEVICE,trusted_source_hashes={worker:version},
                 reference_sha256=oracle,service_instance_id='i',service_request_id=str(i),
                 baseline_ms=.04,latency_ms=t) for i,t in enumerate(times)]

class RewardTests(unittest.IsolatedAsyncioTestCase):
    def test_stable_reward_requires_stable_worker_and_preserves_historical_pin(self):
        from .performance_reward import RC0_TIMER_SHA256
        task = 'gemm_bf16_b200_open_nt_128_stable_v7'
        reference, worker, worker_hash, oracle = CALIBRATION[task]
        rows = [dict(r, task_id=task, compiler_version='0.1.0',
                     timer_id='cuda-event-batch-rc0-v1', reference_sha256=oracle,
                     trusted_source_hashes={worker:worker_hash, 'gpu_timing.py':RC0_TIMER_SHA256})
                for r in reports([.002, .00201, .00202])]
        self.assertIsNotNone(score_rechecks(task, SHA, rows)['reward'])
        rows[1]['compiler_version'] = '0.1.0rc2'
        with self.assertRaisesRegex(ValueError, 'compiler or timer'):
            score_rechecks(task, SHA, rows)
        self.assertEqual(reference, CALIBRATION['gemm_bf16_b200_open_nt_128_rc2_v6'][0])

    def test_harness_timer_and_backend_are_verified(self):
        from .performance_reward import HARNESS_CALIBRATION
        task, calibration = next(iter(HARNESS_CALIBRATION['tasks'].items()))
        rows = [dict(r, task_id=task, compiler_version='0.1.0',
                     timer_id=HARNESS_CALIBRATION['timer_id'],
                     timing_backends=calibration['timing_backends'],
                     reference_sha256=calibration['reference_sha256'],
                     trusted_source_hashes={calibration['worker']:calibration['worker_sha256'],
                                           **HARNESS_CALIBRATION['timing_sha256']})
                for r in reports([.01084288,.01503168,.01692576])]
        score = score_rechecks(task, SHA, rows)
        self.assertIsNotNone(score['reward'])
        self.assertEqual(score['timing_warning'], 'variable_timing')
        for field, value in [('timer_id','custom-graph'), ('timing_backends',['unknown'])]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'harness timing'):
                score_rechecks(task, SHA, [dict(rows[0], **{field:value}), *rows[1:]])
        damaged = dict(rows[0], trusted_source_hashes={})
        with self.assertRaises(ValueError):
            score_rechecks(task, SHA, [damaged, *rows[1:]])

    async def test_controller_records_versioned_final_score(self):
        from .core import run_episode
        from .test_core import Sample, Tokenizer, Environment
        sample, env = Sample(), Environment()
        sample.metadata['task_id'] = TASK
        env.source = SOURCE
        async def infer(ids, budget):
            return {'meta_info':{'output_token_logprobs':[(-.1,120,None)],
                                 'finish_reason':{'type':'stop'}}}
        final=reports([.002,.00201,.00202])
        evaluate=AsyncMock(side_effect=[reports([.001])[0],*final])
        await run_episode(None,sample,Tokenizer(),infer,env,evaluate,max_turns=1,
                          evaluate_final_candidate=True,action_parser=lambda text: ('finish',{}))
        self.assertEqual(evaluate.await_count,4)
        self.assertEqual(sample.metadata['tirx_performance_score']['version'],VERSION)
        self.assertAlmostEqual(sample.reward,math.log1p(CALIBRATION[TASK][0]/.00201))

    async def test_median_recheck_preserves_raw_evidence(self):
        evaluate=AsyncMock(side_effect=reports([.002,.01,.00202]))
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK})
        self.assertEqual(evaluate.await_count,3)
        self.assertEqual(r['performance_score']['median_latency_ms'],.00202)
        self.assertAlmostEqual(r['performance_score']['reward'],math.log1p(CALIBRATION[TASK][0]/.00202))

    async def test_cpu_limit_recheck_repeats_slot_only(self):
        kill={'correct':False,'eligible':False,'numerically_correct':None,
              'failure_kind':'gpu_worker_cpu_limit','exit_code':152}
        good=reports([.002,.00201,.00202])
        evaluate=AsyncMock(side_effect=[good[0],good[1],kill,good[2]])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK})
        self.assertEqual(evaluate.await_count,4)
        self.assertEqual(r['performance_score']['median_latency_ms'],.00201)
        self.assertEqual(r['performance_score']['infrastructure_retries'],
                         [{'slot':2,'failure_kind':'gpu_worker_cpu_limit','exit_code':152}])
        evaluate=AsyncMock(return_value=kill)
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK})
        self.assertEqual(evaluate.await_count,3)
        self.assertIsNone(r['performance_score']['reward'])
        self.assertEqual(len(r['performance_score']['infrastructure_retries']),2)
        for kind in ('correctness','cpu_check_execution'):
            evaluate=AsyncMock(return_value={'correct':False,'eligible':False,'failure_kind':kind})
            await final_evaluation(evaluate,SOURCE,{'task_id':TASK})
            self.assertEqual(evaluate.await_count,1)

    def test_batched_rechecks_are_distinct_runs_of_one_request(self):
        rows=[dict(r,service_request_id='r',service_batch={'index':i,'size':3})
              for i,r in enumerate(reports([.002,.00201,.00202]))]
        score=score_rechecks(TASK,SHA,rows)
        self.assertEqual(score['requests'],[['i','r',0],['i','r',1],['i','r',2]])
        self.assertEqual(score['median_latency_ms'],.00201)
        for damaged in ([*rows[:2],dict(rows[2],service_batch=rows[1]['service_batch'])],
                        [dict(r,service_batch=None) for r in rows]):
            with self.assertRaisesRegex(ValueError,'independent'):
                score_rechecks(TASK,SHA,damaged)

    def test_disagreeing_timings_scored_and_flagged(self):
        score = score_rechecks(TASK, SHA, reports([.01084288, .01503168, .01692576]))
        self.assertAlmostEqual(score['reward'], math.log1p(CALIBRATION[TASK][0]/.01503168))
        self.assertEqual(score['timing_warning'], 'variable_timing')
        self.assertFalse(score['timing_consistent_within_5_percent'])
        self.assertIsNone(score['failure_kind'])
        self.assertIsNotNone(group_advantages([score]*20))
        old = dict(score, version='b200-log1p-median3-v2')
        with self.assertRaises(ValueError):
            group_advantages([score]*19 + [old])

    async def test_unknown_is_not_failure(self):
        for kind,expected in [('checker_unsupported',None),('cpu_check_execution',None),('cpu_check_timeout',None),
                              ('cpu_check_budget_exceeded',-1.),('correctness',-1.)]:
            r=await final_evaluation(AsyncMock(return_value={'correct':False,'eligible':False,'failure_kind':kind}),
                                     SOURCE,{'task_id':TASK})
            self.assertEqual(r['performance_score']['reward'],expected)

    def test_no_incumbent_episode_with_reproduced_cpu_budget_overrun_is_graded(self):
        from .performance_reward import no_incumbent_score
        over={'report':{'failure_kind':'cpu_check_budget_exceeded'}}
        once={'report':{'failure_kind':'cpu_check_timeout'}}
        self.assertEqual(no_incumbent_score(TASK,[over])['reward'],-1.)
        self.assertEqual(no_incumbent_score(TASK,[over])['failure_kind'],'no_verified_kernel')
        self.assertIsNone(no_incumbent_score(TASK,[over,once])['reward'])

    def test_scoring_rejects_invalid_timing_identity_and_duplicate_request(self):
        for field,value in [('latency_ms',float('nan')),('baseline_ms',0),('sha256','wrong'),
                            ('reference_sha256','new'),('device_uuid','wrong'),('service_request_id','1')]:
            rows=reports([1,2,3]);rows[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):score_rechecks(TASK,SHA,rows)

    def test_equal_source_or_unresolved_differences_do_not_create_advantages(self):
        r=score_rechecks(TASK,SHA,reports([1,1,1]));rows=[dict(r,sha256=str(i),median_latency_ms=1+i*.002) for i in range(20)]
        self.assertEqual(group_advantages(rows),[0.]*20)
        identical=[dict(x,sha256=SHA,median_latency_ms=i+1) for i,x in enumerate(rows)]
        self.assertEqual(group_advantages(identical),[0.]*20)
        rows[-1]=dict(rows[-1],reward=None)
        self.assertIsNone(group_advantages(rows))

    def test_clear_wins_and_failures_ordered(self):
        r=score_rechecks(TASK,SHA,reports([1,1,1]))
        rows=[r]*8+[dict(r,sha256='slow',median_latency_ms=2)]*8+[dict(r,reward=-1.)]*4
        a=group_advantages(rows)
        self.assertGreater(a[0],a[8]);self.assertGreater(a[8],a[-1])
        self.assertAlmostEqual(sum(a),0)
        with self.assertRaises(ValueError):group_advantages(rows[:-1])
        rows[-1]=dict(rows[-1],task_id='other')
        with self.assertRaises(ValueError):group_advantages(rows)
