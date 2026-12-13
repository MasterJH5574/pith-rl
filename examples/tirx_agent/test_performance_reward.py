"""Identity, failure and noise regressions for b200-log1p-median3-v2."""
from hashlib import sha256
import math
import unittest
from unittest.mock import AsyncMock
from .performance_reward import (CALIBRATION,COMPILER,DEVICE,VERSION,final_evaluation,
                                  group_advantages,recheck_record,score_rechecks)
TASK=next(iter(CALIBRATION))
SOURCE='example'
SHA=sha256(SOURCE.encode()).hexdigest()

def reports(times,source=SOURCE):
    _,worker,version,oracle=CALIBRATION[TASK]
    return [dict(task_id=TASK,correct=True,eligible=True,numerically_correct=True,
                 sha256=sha256(source.encode()).hexdigest(),device_uuid=DEVICE,trusted_source_hashes={worker:version},
                 reference_sha256=oracle,service_instance_id='i',service_request_id=str(i),
                 baseline_ms=.04,latency_ms=t) for i,t in enumerate(times)]

async def no_infer(ids, budget):
    return {'meta_info':{'output_token_logprobs':[(-.1,120,None)],'finish_reason':{'type':'stop'}}}

class RecheckReuseTests(unittest.IsolatedAsyncioTestCase):
    """A final incumbent with the same bytes as an earlier complete triple reuses it."""
    async def triple(self, times=(.002,.00201,.00202), source=SOURCE):
        evaluate=AsyncMock(side_effect=reports(times,source))
        report=await final_evaluation(evaluate,source,{'task_id':TASK})
        self.assertEqual(evaluate.await_count,3)
        return recheck_record(TASK,sha256(source.encode()).hexdigest(),report,
                              {'phase':'acquisition','termination':'first_correct','candidate_id':1})

    async def test_identical_bytes_reuse_the_triple_and_its_score(self):
        earlier=await self.triple()
        evaluate=AsyncMock()
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},[earlier])
        self.assertEqual(evaluate.await_count,0)
        original=earlier['report']['performance_score']
        score=dict(r['performance_score'])
        self.assertEqual(score.pop('rechecks_reused_from'),
                         {'phase':'acquisition','termination':'first_correct','candidate_id':1,
                          'requests':original['requests']})
        self.assertEqual(score,original)
        self.assertEqual({k:v for k,v in r.items() if k!='performance_score'},
                         {k:v for k,v in earlier['report'].items() if k!='performance_score'})

    async def test_different_bytes_send_three_new_requests(self):
        earlier=await self.triple()
        other='other example'
        evaluate=AsyncMock(side_effect=reports([.003,.00301,.00302],other))
        r=await final_evaluation(evaluate,other,{'task_id':TASK},[earlier])
        self.assertEqual(evaluate.await_count,3)
        self.assertNotIn('rechecks_reused_from',r['performance_score'])
        self.assertEqual(r['performance_score']['median_latency_ms'],.00301)

    async def test_incomplete_failed_unknown_or_foreign_triples_are_not_reused(self):
        def damaged(record,**fields):
            record=recheck_record(record['task_id'],record['sha256'],record['report'],record['origin'])
            record['report']['performance_score'].update(fields)
            return record
        good=await self.triple()
        score=good['report']['performance_score']
        kill={'correct':False,'eligible':False,'numerically_correct':None,'failure_kind':'gpu_worker_cpu_limit'}
        unknown=await final_evaluation(AsyncMock(return_value=kill),SOURCE,{'task_id':TASK})
        failed=await final_evaluation(AsyncMock(return_value={'correct':False,'eligible':False,
                                                              'failure_kind':'correctness'}),SOURCE,{'task_id':TASK})
        cases={'two requests':damaged(good,requests=score['requests'][:2]),
               'two latencies':damaged(good,latencies_ms=score['latencies_ms'][:2]),
               'repeated request':damaged(good,requests=[score['requests'][0]]*3),
               'altered reward':damaged(good,reward=score['reward']+.1),
               'old version':damaged(good,version='b200-log1p-median3-v2'),
               'unknown':recheck_record(TASK,SHA,unknown,good['origin']),
               'failed':recheck_record(TASK,SHA,failed,good['origin']),
               'other calibration':{**good,'calibration':'0'*64},
               'other task':{**good,'task_id':'attention'}}
        for name,record in cases.items():
            with self.subTest(name):
                evaluate=AsyncMock(side_effect=reports([.002,.00201,.00202]))
                r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},[record])
                self.assertEqual(evaluate.await_count,3)
                self.assertNotIn('rechecks_reused_from',r['performance_score'])

    async def acquire(self):
        from .core import run_episode
        from .test_core import Sample, Tokenizer, Environment
        sample, env = Sample(), Environment()
        sample.metadata['task_id'] = TASK
        env.source = SOURCE
        evaluate=AsyncMock(side_effect=[reports([.002])[0],*reports([.002,.00201,.00202])])
        await run_episode(None,sample,Tokenizer(),no_infer,env,evaluate,max_turns=1,stop_on_correct=True,
                          evaluate_final_candidate=True,action_parser=lambda text: ('evaluate',{}))
        self.assertEqual((evaluate.await_count,sample.metadata['tirx_termination']),(4,'first_correct'))
        return sample, env

    async def optimize(self, sample, env, evaluate, action):
        from .core import run_episode
        from .test_core import Tokenizer
        await run_episode(None,sample,Tokenizer(),no_infer,env,evaluate,max_turns=1,evaluate_final_candidate=True,
                          action_parser=lambda text: (action,{}),
                          continuation_observation={'phase':'optimization','instruction':'Optimize'})

    async def test_unchanged_incumbent_after_optimization_sends_no_request(self):
        sample, env = await self.acquire()
        first=dict(sample.metadata['tirx_performance_score'])
        evaluate=AsyncMock()
        await self.optimize(sample,env,evaluate,'finish')
        self.assertEqual(evaluate.await_count,0)
        score=dict(sample.metadata['tirx_performance_score'])
        self.assertEqual(score.pop('rechecks_reused_from'),{'phase':'acquisition','termination':'first_correct',
                         'candidate_id':1,'requests':first['requests']})
        self.assertEqual(score,first)
        self.assertEqual(sample.reward,first['reward'])
        self.assertEqual(sample.metadata['tirx_report']['performance_score'],sample.metadata['tirx_performance_score'])
        self.assertEqual(len(sample.metadata['tirx_rechecks']),1)

    async def test_new_incumbent_after_optimization_is_rechecked(self):
        sample, env = await self.acquire()
        env.source='faster example'
        evaluate=AsyncMock(side_effect=[reports([.001],env.source)[0],*reports([.001,.00101,.00102],env.source)])
        await self.optimize(sample,env,evaluate,'evaluate')
        self.assertEqual(evaluate.await_count,4)
        score=sample.metadata['tirx_performance_score']
        self.assertNotIn('rechecks_reused_from',score)
        self.assertEqual(score['median_latency_ms'],.00101)
        self.assertEqual([r['origin']['phase'] for r in sample.metadata['tirx_rechecks']],['acquisition','optimization'])

    async def test_incomplete_acquisition_triple_is_rechecked(self):
        sample, env = await self.acquire()
        sample.metadata['tirx_rechecks'][0]['report']['performance_score']['requests'].pop()
        evaluate=AsyncMock(side_effect=reports([.002,.00201,.00203]))
        await self.optimize(sample,env,evaluate,'finish')
        self.assertEqual(evaluate.await_count,3)
        self.assertNotIn('rechecks_reused_from',sample.metadata['tirx_performance_score'])
        self.assertEqual(sample.metadata['tirx_performance_score']['latencies_ms'],[.002,.00201,.00203])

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
        rows = [dict(r, task_id=task, compiler_version=COMPILER,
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

    async def test_a_recheck_timeout_repeats_its_slot_once(self):
        # 2026-12-12 v12i 5399099.964 episode 8: a winner passed its first two rechecks, then the
        # third measure ran out of its wall budget and the episode lost its reward.
        timeout={'correct':False,'eligible':False,'numerically_correct':None,'failure_kind':'gpu_timeout'}
        good=reports([.002,.00201,.00202])
        evaluate=AsyncMock(side_effect=[good[0],good[1],timeout,good[2]])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK})
        self.assertEqual(evaluate.await_count,4)
        self.assertEqual(r['performance_score']['median_latency_ms'],.00201)
        self.assertEqual(r['performance_score']['infrastructure_retries'],
                         [{'slot':2,'failure_kind':'gpu_timeout','exit_code':None}])
        # A second timeout in the slot leaves it without a verdict: no reward.
        evaluate=AsyncMock(side_effect=[good[0],timeout,timeout,good[1]])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK})
        self.assertEqual(evaluate.await_count,3)
        self.assertIsNone(r['performance_score']['reward'])
        self.assertEqual(r['performance_score']['failure_kind'],'gpu_timeout')
        # A timeout after a CPU-limit kill in the same slot still gets its one repeat; the slot's
        # attempts stay bounded by INFRA_RETRY_LIMIT.
        kill={'correct':False,'eligible':False,'numerically_correct':None,'failure_kind':'gpu_worker_cpu_limit'}
        evaluate=AsyncMock(side_effect=[kill,timeout,timeout])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK})
        self.assertEqual(evaluate.await_count,3)
        self.assertIsNone(r['performance_score']['reward'])

    async def test_proven_reports_are_not_repeated_again_by_the_slot(self):
        # The evaluator already repeated proven bytes until its allowance ran out.
        timeout={'correct':False,'eligible':False,'numerically_correct':None,'failure_kind':'gpu_timeout',
                 'proven_budget':{'measure_seconds':300},'proven_retries_exhausted':{}}
        evaluate=AsyncMock(return_value=timeout)
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK})
        self.assertEqual(evaluate.await_count,1)
        self.assertIsNone(r['performance_score']['reward'])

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
                              ('cpu_check_budget_exceeded',None),('cpu_check_memory_exceeded',None),('cpu_check_output_exceeded',None),
                              ('correctness',-1.)]:
            r=await final_evaluation(AsyncMock(return_value={'correct':False,'eligible':False,'failure_kind':kind}),
                                     SOURCE,{'task_id':TASK})
            self.assertEqual(r['performance_score']['reward'],expected)

    def test_no_incumbent_episode_with_reproduced_cpu_budget_overrun_is_ungraded(self):
        # Two overruns on the same bytes are the checker's cost, not a verdict: not graded.
        from .performance_reward import no_incumbent_score
        over={'report':{'failure_kind':'cpu_check_budget_exceeded'}}
        wrong={'report':{'failure_kind':'correctness'}}
        self.assertEqual(no_incumbent_score(TASK,[over]),
                         {'version':VERSION,'task_id':TASK,'reward':None,'failure_kind':'ungraded'})
        self.assertEqual(no_incumbent_score(TASK,[wrong])['reward'],-1.)

    def test_no_incumbent_episode_is_graded_when_any_candidate_failed(self):
        # 2026-12-13 bottom line: one candidate without a verdict does not void the episode.
        from .performance_reward import no_incumbent_score
        over={'report':{'failure_kind':'cpu_check_budget_exceeded'}}
        kill={'report':{'failure_kind':'gpu_worker_cpu_limit'}}
        wrong={'report':{'failure_kind':'correctness'}}
        crash={'report':{'failure_kind':'runtime_crash'}}
        cases=[([wrong],(-1.,'no_verified_kernel',None)),
               ([wrong,over],(-1.,'no_verified_kernel',1)),
               ([over,kill,crash],(-1.,'no_verified_kernel',2)),
               ([over,wrong,over,wrong],(-1.,'no_verified_kernel',2)),
               ([kill,{'report':{'failure_kind':'kernel_timeout'}}],(-1.,'no_verified_kernel',1)),
               ([over],(None,'ungraded',None)),
               ([over,kill],(None,'ungraded',None)),
               # No candidate at all is -1: excluding it would make not evaluating a way to avoid -1.
               ([],(-1.,'no_verified_kernel',None))]
        for candidates,expected in cases:
            with self.subTest(kinds=[c['report']['failure_kind'] for c in candidates]):
                score=no_incumbent_score(TASK,candidates)
                self.assertEqual((score['reward'],score['failure_kind'],score.get('ungraded_candidates')),expected)
                self.assertEqual((score['version'],score['task_id']),(VERSION,TASK))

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
