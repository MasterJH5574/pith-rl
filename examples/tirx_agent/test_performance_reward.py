"""Identity, failure and noise regressions for b200-log1p-median3-v2."""
from hashlib import sha256
import math
import unittest
from unittest.mock import AsyncMock
from .performance_reward import (CALIBRATION,COMPILER,DEVICE,VERSION,apply_reward_formula,final_evaluation,
                                  group_advantages,recheck_record,resolve_reward,reward_terms,score_rechecks)
TASK=next(iter(CALIBRATION))
SOURCE='example'
SHA=sha256(SOURCE.encode()).hexdigest()

def reports(times,source=SOURCE):
    _,worker,version,oracle=CALIBRATION[TASK]
    return [dict(task_id=TASK,correct=True,eligible=True,numerically_correct=True,
                 sha256=sha256(source.encode()).hexdigest(),device_uuid=DEVICE,trusted_source_hashes={worker:version},
                 reference_sha256=oracle,service_instance_id='i',service_request_id=str(i),
                 baseline_ms=.04,latency_ms=t) for i,t in enumerate(times)]

class FakeClock:
    """A fake monotonic clock its sleeps advance."""
    def __init__(self):
        self.t,self.slept=0.,[]
    def now(self):
        return self.t
    async def sleep(self,seconds):
        self.slept.append(seconds)
        self.t+=seconds

def fast_retries(clock=None):
    """recheck_retries on a fake clock: its waits take no real time."""
    from .performance_reward import recheck_retries
    clock=clock or FakeClock()
    return recheck_retries(now=clock.now,sleep=clock.sleep)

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
        unknown=await final_evaluation(AsyncMock(return_value=kill),SOURCE,{'task_id':TASK},retries=fast_retries())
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

# A recheck slot of proven bytes killed at the worker CPU limit in our own phase under judge-host
# pressure, after the evaluator's proven retries (the 25 lc128 recheck exclusions of 2026-12-17/18).
PRESSURE={'correct':False,'eligible':False,'numerically_correct':None,'failure_kind':'gpu_worker_cpu_limit',
          'stage':'gpu_worker','worker_step':'measure','phase':'trusted_plan','exit_code':-24,
          'worker_cpu_seconds':{'user':4.,'system':215.},'host_pressure_suspected':True,
          'proven_budget':{'measure_seconds':240},'proven_retries_exhausted':{},'service_request_id':'failed'}
NO_VERDICT={'correct':False,'eligible':False,'numerically_correct':None,'proven_budget':{'measure_seconds':240}}

class RecheckRetryTests(unittest.IsolatedAsyncioTestCase):
    """A recheck slot left without a verdict for a reason of ours is measured again (RECHECK_OURS_DELAYS)."""
    OURS={'cpu limit in our phase':PRESSURE,
          'kill in our phase':{**PRESSURE,'failure_kind':'gpu_worker_killed','phase':'trusted_setup'},
          'teardown discard':{**NO_VERDICT,'failure_kind':'gpu_worker_teardown'},
          'judge request timeout':{**NO_VERDICT,'failure_kind':'gpu_worker_timeout'},
          'timeout in our phase':{**NO_VERDICT,'failure_kind':'gpu_timeout','phase':'trusted_check case 2'},
          'GPU or driver':{**NO_VERDICT,'failure_kind':'gpu_environment_error','numerically_correct':False},
          "evaluator's own code":{**NO_VERDICT,'failure_kind':'gpu_evaluator_error','numerically_correct':False}}

    async def test_an_our_side_failure_then_a_pass_is_graded(self):
        good=reports([.002,.00201,.00202])
        for name,failure in self.OURS.items():
            with self.subTest(name):
                clock=FakeClock()
                evaluate=AsyncMock(side_effect=[good[0],failure,good[1],good[2]])
                r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries(clock))
                score=r['performance_score']
                self.assertEqual((evaluate.await_count,clock.slept),(4,[30]))
                self.assertAlmostEqual(score['reward'],math.log1p(CALIBRATION[TASK][0]/.00201))
                self.assertEqual((score['recheck_retries']['attempts'],score['recheck_retries']['causes']),
                                 (1,{failure['failure_kind']:1}))
                [entry]=score['recheck_retries']['retries']
                self.assertEqual((entry['slot'],entry['cause'],entry['outcome'],entry['correct']),
                                 (1,failure['failure_kind'],None,True))
                self.assertEqual(score['infrastructure_retries'],[])

    async def test_repeated_our_side_failures_exclude_the_episode_as_before(self):
        from types import SimpleNamespace
        from .training import exclusion_causes
        good=reports([.002])
        clock=FakeClock()
        evaluate=AsyncMock(side_effect=[good[0],*[PRESSURE]*4])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries(clock))
        score=r['performance_score']
        self.assertEqual((evaluate.await_count,clock.slept),(5,[30,60,120]))
        self.assertEqual((score['reward'],score['failure_kind'],r['failure_kind']),
                         (None,'gpu_worker_cpu_limit','gpu_worker_cpu_limit'))
        self.assertEqual((score['recheck_retries']['attempts'],score['recheck_retries']['causes'],
                          score['recheck_retries']['slept_seconds']),(3,{'gpu_worker_cpu_limit':3},210))
        causes=exclusion_causes(SimpleNamespace(metadata={'tirx_performance_score':score,'tirx_report':r,
                                                          'tirx_best':{'id':2,'sha256':SHA}}))
        self.assertEqual([(c['failure_kind'],c['stage'],c['candidate_id']) for c in causes],
                         [('gpu_worker_cpu_limit','recheck',2)])
        # The horizon is the evaluation's: no retry starts past it.
        clock=FakeClock()
        retries=fast_retries(clock)
        retries.horizon=100
        evaluate=AsyncMock(side_effect=[good[0],*[PRESSURE]*3])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=retries)
        self.assertEqual((evaluate.await_count,clock.slept,r['performance_score']['reward']),(4,[30,60],None))

    async def test_kernel_failures_keep_their_handling(self):
        good=reports([.002])
        verdicts=[{**NO_VERDICT,'failure_kind':kind,'numerically_correct':False}
                  for kind in ('correctness','numerical_mismatch','gpu_execution_error','gpu_runtime_error',
                               'runtime_crash','checker_findings')]
        verdicts.append({**NO_VERDICT,'failure_kind':'kernel_timeout','phase':'candidate_run case 1'})
        # A limit while the kernel was loaded, ran or was timed, whatever the CPU split (a kernel that
        # hangs while its host thread yields burns mostly system time), a limit in no known phase, a
        # CUDA error a second run did not reproduce: ambiguous, not retried, still ungraded.
        unknown=[{**PRESSURE,'phase':'candidate_run case 1','worker_cpu_seconds':{'user':89.,'system':1.}},
                 {**PRESSURE,'phase':'candidate_timing'},
                 {**PRESSURE,'failure_kind':'gpu_worker_killed','phase':'candidate_load'},
                 {**NO_VERDICT,'failure_kind':'gpu_timeout','phase':'candidate_timing',
                  'timeout_detail':'measure: last phase candidate_timing; sandbox cpu user 80.0 s system 2.0 s'},
                 {**NO_VERDICT,'failure_kind':'gpu_timeout','phase':'candidate_run case 1',
                  'timeout_detail':'measure: last phase candidate_run case 1; sandbox cpu user 3.0 s system 90.0 s'},
                 {**NO_VERDICT,'failure_kind':'gpu_timeout'},
                 {**NO_VERDICT,'failure_kind':'gpu_worker_killed','worker_step':'measure'},
                 {**NO_VERDICT,'failure_kind':'gpu_worker_cpu_limit','worker_step':'prepare'},
                 {**NO_VERDICT,'failure_kind':'gpu_execution_unconfirmed','numerically_correct':False},
                 {**NO_VERDICT,'failure_kind':'cpu_check_memory_exceeded'}]
        for failure,reward in [*((v,-1.) for v in verdicts),*((u,None) for u in unknown)]:
            with self.subTest(failure=failure):
                clock=FakeClock()
                evaluate=AsyncMock(side_effect=[good[0],failure])
                r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries(clock))
                score=r['performance_score']
                self.assertEqual((evaluate.await_count,clock.slept,score['reward'],score['failure_kind']),
                                 (2,[],reward,failure['failure_kind']))
                self.assertEqual(score['recheck_retries']['attempts'],0)
        # A verdict reached by a retry is the kernel's: the recheck fails conservatively.
        clock=FakeClock()
        wrong={**NO_VERDICT,'failure_kind':'correctness','numerically_correct':False}
        evaluate=AsyncMock(side_effect=[good[0],PRESSURE,wrong])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries(clock))
        self.assertEqual((evaluate.await_count,clock.slept,r['performance_score']['reward']),(3,[30],-1.))
        self.assertEqual(r['performance_score']['recheck_retries']['retries'][0]['outcome'],'correctness')

    async def test_a_retry_replaces_only_its_slot_and_checks_stay_independent(self):
        good=reports([.002,.00201,.00202])
        evaluate=AsyncMock(side_effect=[good[0],PRESSURE,good[1],PRESSURE,good[2]])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries())
        score=r['performance_score']
        self.assertEqual(evaluate.await_count,5)
        self.assertEqual(score['requests'],[['i','0'],['i','1'],['i','2']])  # never the failed attempts
        self.assertEqual(score['latencies_ms'],[.002,.00201,.00202])
        self.assertEqual([(e['slot'],e['cause']) for e in score['recheck_retries']['retries']],
                         [(1,'gpu_worker_cpu_limit'),(2,'gpu_worker_cpu_limit')])
        # A retry answered by an earlier check's request is no independent check: unverified, as before.
        evaluate=AsyncMock(side_effect=[good[0],PRESSURE,dict(good[1],service_request_id='0'),good[2]])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries())
        self.assertEqual((r['performance_score']['reward'],r['performance_score']['failure_kind']),
                         (None,'unverified_recheck'))
        self.assertIn('independent requests',r['performance_score']['error'])

    async def test_an_unanswered_judge_is_retried_and_an_outage_still_raises(self):
        from .kcoral_evaluator import JUDGE_DISCONNECTED, EvaluationInfrastructureError
        good=reports([.002,.00201,.00202])
        dropped=EvaluationInfrastructureError(JUDGE_DISCONNECTED)
        clock=FakeClock()
        evaluate=AsyncMock(side_effect=[good[0],dropped,good[1],good[2]])
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries(clock))
        self.assertEqual((evaluate.await_count,clock.slept),(4,[30]))
        self.assertEqual(r['performance_score']['median_latency_ms'],.00201)
        [entry]=r['performance_score']['recheck_retries']['retries']
        self.assertEqual((entry['cause'],entry['error']),('judge_unanswered',JUDGE_DISCONNECTED))
        # Unanswered on every retry: the error ends the episode, as it did without retries.
        clock=FakeClock()
        evaluate=AsyncMock(side_effect=[good[0],*[dropped]*4])
        with self.assertRaises(EvaluationInfrastructureError):
            await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries(clock))
        self.assertEqual((evaluate.await_count,clock.slept),(5,[30,60,120]))
        # Any other failure of ours to evaluate is raised at once.
        clock=FakeClock()
        evaluate=AsyncMock(side_effect=[good[0],EvaluationInfrastructureError('Service used an unexpected physical GPU')])
        with self.assertRaisesRegex(EvaluationInfrastructureError,'physical GPU'):
            await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries(clock))
        self.assertEqual((evaluate.await_count,clock.slept),(2,[]))

    async def test_retry_time_is_left_out_of_the_episode_clock(self):
        from .episode_clock import CLOCK, EpisodeClock
        clock=FakeClock()
        episode=EpisodeClock(1000,2000,now=clock.now)
        good=reports([.002,.00201,.00202])
        outcomes=[good[0],PRESSURE,good[1],good[2]]
        async def evaluate(source,metadata):
            clock.t+=100
            if len(outcomes)==3:  # the failed attempt held a judge slot for 20 s of it
                episode.exclude('judge_slot',20)
            return outcomes.pop(0)
        token=CLOCK.set(episode)
        try:
            r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries(clock))
        finally:
            CLOCK.reset(token)
        # Four requests of 100 s and one 30 s wait: the retry's wait and request are not the model's.
        self.assertEqual(r['performance_score']['recheck_retries']['used_seconds'],130)
        self.assertEqual(episode.record()['excluded_seconds'],{'judge_slot':20,'recheck_retry':130})
        self.assertEqual(episode.model_seconds(),430-150)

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
        # Its two quick repeats; in no known phase it is not retried as ours (RecheckRetryTests).
        evaluate=AsyncMock(return_value=kill)
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries())
        self.assertEqual(evaluate.await_count,3)
        self.assertIsNone(r['performance_score']['reward'])
        self.assertEqual(len(r['performance_score']['infrastructure_retries']),2)
        self.assertEqual(r['performance_score']['recheck_retries']['attempts'],0)
        # In one of our trusted phases: the quick repeats, then the three retries of our failures.
        evaluate=AsyncMock(return_value={**kill,'phase':'trusted_setup'})
        r=await final_evaluation(evaluate,SOURCE,{'task_id':TASK},retries=fast_retries())
        self.assertEqual(evaluate.await_count,6)
        self.assertEqual(r['performance_score']['recheck_retries']['attempts'],3)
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

    async def test_an_unverified_recheck_is_ungraded_not_a_crash(self):
        # 2026-12-18 smoke r5: a stale reference pin refused every recheck of a passing winner and
        # the ValueError stopped the training step. The check stays strict; the episode is excluded.
        from types import SimpleNamespace
        from .training import exclusion_causes
        for field,value,named in [('reference_sha256','new','reference_sha256'),('device_uuid','other','device_uuid'),
                                  ('service_request_id','0','independent requests')]:
            rows=reports([1,1.01,1.02]);rows[1][field]=value
            with self.subTest(field=field):
                r=await final_evaluation(AsyncMock(side_effect=rows),SOURCE,{'task_id':TASK})
                score=r['performance_score']
                self.assertEqual((score['reward'],score['failure_kind'],r['failure_kind']),
                                 (None,'unverified_recheck','unverified_recheck'))
                self.assertIn(named,score['error'])
                self.assertNotIn('median_latency_ms',score)
                causes=exclusion_causes(SimpleNamespace(metadata={'tirx_performance_score':score,'tirx_report':r,
                                                                  'tirx_best':{'id':3,'sha256':SHA}}))
                self.assertEqual([(c['failure_kind'],c['stage'],c['candidate_id']) for c in causes],
                                 [('unverified_recheck','recheck',3)])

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


class GateLogRewardTests(unittest.TestCase):
    """reward_formula gate_log (the default): -1 incorrect, max(f, c + ln(ref/t)) correct, 5% buckets as
    log1p. The legacy log1p reward is kept only when named."""
    REF=CALIBRATION[TASK][0]

    def score(self,t,source=SOURCE):
        return score_rechecks(TASK,sha256(source.encode()).hexdigest(),reports([t,t,t],source))

    def scratch(self,**options):
        return reward_terms(resolve_reward(options=options or None),{'task_id':TASK})

    def test_gate_log_by_default_and_options_validated(self):
        approved={'scratch_c':2.,'scratch_f':-.5,'start_c':0.,'start_f':0.,'start_min_speedup':.05}
        self.assertEqual(resolve_reward(),approved)
        self.assertEqual(resolve_reward('gate_log'),approved)
        self.assertIsNone(resolve_reward('log1p'))
        self.assertIsNone(resolve_reward('log1p',{}))
        self.assertEqual(resolve_reward('gate_log',{'scratch_c':3})['scratch_c'],3.)
        for formula,options in [('log',None),('log1p',{'scratch_c':2}),('gate_log',{'c':2}),
                                ('gate_log',{'scratch_f':-1}),('gate_log',{'start_c':float('inf')}),
                                ('gate_log',{'start_f':True}),('gate_log',{'start_min_speedup':-.01}),
                                ('gate_log',{'start_min_speedup':float('nan')}),
                                ('gate_log',{'start_min_speedup':'5%'})]:
            with self.subTest(formula=formula,options=options),self.assertRaises(ValueError):
                resolve_reward(formula,options)

    def test_correct_kernel_scores_c_plus_log_ratio(self):
        terms=self.scratch()
        self.assertEqual((terms['c'],terms['f'],terms['reference_ms']),(2.,-.5,self.REF))
        for t in (self.REF/2,self.REF,self.REF*3):
            score=apply_reward_formula(self.score(t),terms)
            self.assertAlmostEqual(score['reward'],2+math.log(self.REF/t))
            self.assertEqual(score['log1p_reward'],math.log1p(self.REF/t))
            self.assertEqual(score['reward_formula'],terms)
        self.assertAlmostEqual(apply_reward_formula(self.score(self.REF),self.scratch(scratch_c=3))['reward'],3.)

    def test_floor(self):
        terms=self.scratch()
        # t > ref * e^(c - f) = ref * e^2.5 sits on the floor
        self.assertEqual(apply_reward_formula(self.score(self.REF*13),terms)['reward'],-.5)
        self.assertGreater(apply_reward_formula(self.score(self.REF*12),terms)['reward'],-.5)
        self.assertEqual(apply_reward_formula(self.score(self.REF*13),self.scratch(scratch_f=0))['reward'],0.)

    def test_incorrect_is_minus_one_and_ungraded_unchanged(self):
        terms=self.scratch()
        failed={'task_id':TASK,'version':VERSION,'reward':-1.,'failure_kind':'correctness'}
        self.assertEqual(apply_reward_formula(failed,terms),{**failed,'reward_formula':terms})
        ungraded={'task_id':TASK,'version':VERSION,'reward':None,'failure_kind':'ungraded'}
        self.assertIs(apply_reward_formula(ungraded,terms),ungraded)

    def test_start_kernel_reference_is_the_recorded_start_latency(self):
        options=resolve_reward()
        variant='gemm__start_median_0123abcd'
        meta={'task_id':TASK,'start_kernel':variant,'tirx_start_kernel':{'variant':variant,'latency_ms':.05}}
        terms=reward_terms(options,meta)
        self.assertEqual(terms,{'formula':'gate_log','c':0.,'f':0.,'reference_ms':.05,'reference':variant,
                                'min_speedup':.05})
        self.assertAlmostEqual(apply_reward_formula(self.score(.025),terms)['reward'],math.log(2))
        self.assertEqual(apply_reward_formula(self.score(.05),terms)['reward'],0.)
        self.assertEqual(apply_reward_formula(self.score(.1),terms)['reward'],0.)  # slower than the start: floor 0
        for bad in ({**meta,'start_kernel':'other'},
                    {**meta,'tirx_start_kernel':{'variant':variant,'latency_ms':0}}):
            with self.assertRaises(ValueError):reward_terms(options,bad)

    def test_start_kernel_needs_more_than_the_minimum_speedup(self):
        variant='gemm__start_median_0123abcd'
        meta={'task_id':TASK,'start_kernel':variant,'tirx_start_kernel':{'variant':variant,'latency_ms':.05}}
        terms=reward_terms(resolve_reward(),meta)
        reward=lambda t,terms=terms:apply_reward_formula(self.score(t),terms)['reward']
        self.assertEqual(reward(.05/1.05),0.)  # exactly 5% faster: the floor
        self.assertEqual(reward(.05/1.04),0.)  # timing-noise gain
        self.assertAlmostEqual(reward(.05/1.0501),math.log(1.0501))  # just above: ln(t_start / t)
        self.assertEqual((reward(.05),reward(.06)),(0.,0.))  # unchanged, slower
        failed={'task_id':TASK,'version':VERSION,'reward':-1.,'failure_kind':'correctness'}
        self.assertEqual(apply_reward_formula(failed,terms)['reward'],-1.)
        self.assertEqual(apply_reward_formula(self.score(.05/1.04),terms)['reward_formula']['min_speedup'],.05)
        # 0: today's behaviour, any speedup pays; also with a non-zero start_c the floor is max(f, c + ln).
        for options in ({'start_min_speedup':0},{'start_min_speedup':0,'start_c':.5,'start_f':.1}):
            off=reward_terms(resolve_reward(options=options),meta)
            for t in (.05/1.04,.05/1.05,.05,.06,.025):
                self.assertAlmostEqual(reward(t,off),max(off['f'],off['c']+math.log(.05/t)))
        # From scratch the terms carry no minimum and the reward is unchanged.
        scratch=self.scratch()
        self.assertNotIn('min_speedup',scratch)
        self.assertAlmostEqual(apply_reward_formula(self.score(self.REF/1.02),scratch)['reward'],2+math.log(1.02))

    def test_start_kernel_record_carries_what_the_reward_reads(self):
        from .start_kernel import variants
        variant=next(iter(variants().values()))
        terms=reward_terms(resolve_reward(),{'task_id':TASK,'start_kernel':variant.id,
                                                       'tirx_start_kernel':variant.record()})
        self.assertEqual(terms['reference_ms'],variant.latency_ms)

    def test_group_buckets_within_five_percent_and_values_them_by_gate_log(self):
        terms=self.scratch()
        t=self.REF
        # 1.00/1.04 share a bucket valued at its median latency; 1.06 and 2.0 do not; 4 incorrect.
        times=[t]*4+[t*1.04]*4+[t*1.06]*4+[t*2]*4
        rows=[apply_reward_formula(self.score(x,source=f'k{x}'),terms) for x in times]
        failed=apply_reward_formula({'task_id':TASK,'version':VERSION,'reward':-1.},terms)
        rows+=[failed]*4
        advantages=group_advantages(rows)
        values=[2+math.log(self.REF/(t*1.02))]*8+[2+math.log(1/1.06)]*4+[2-math.log(2)]*4+[-1.]*4
        mu,sigma=sum(values)/20,math.sqrt(sum((v-sum(values)/20)**2 for v in values)/20)
        for a,v in zip(advantages,values):
            self.assertAlmostEqual(a,(v-mu)/(sigma+1e-6))
        self.assertEqual(advantages[0],advantages[7])
        self.assertGreater(advantages[7],advantages[8])
        # floored correct kernels (reward -0.5 <= 0) are valid under gate_log
        slow=[apply_reward_formula(self.score(t*20,source=f's{i}'),terms) for i in range(2)]
        self.assertEqual(len(group_advantages(slow+[failed]*18)),20)
        with self.assertRaises(ValueError):  # siblings must share the formula
            group_advantages(rows[:-1]+[{'task_id':TASK,'version':VERSION,'reward':-1.}])
        with self.assertRaises(ValueError):
            group_advantages(rows[:-1]+[apply_reward_formula(failed,self.scratch(scratch_c=3))])

    def test_legacy_log1p_scores_keep_the_log1p_reward(self):
        # reward_formula log1p, named explicitly: no terms, and the recorded log1p scores as before.
        self.assertIsNone(resolve_reward('log1p'))
        rows=[self.score(x,source=f'k{x}') for x in (1,1.04,1.06,2)]*4+[{**self.score(1),'reward':-1.}]*4
        self.assertTrue(all('reward_formula' not in r for r in rows))
        reference=CALIBRATION[TASK][0]
        values=[math.log1p(reference/t) for t in (1.02,1.02,1.06,2)]*4+[-1.]*4
        mu,sigma=sum(values)/20,math.sqrt(sum((v-sum(values)/20)**2 for v in values)/20)
        for a,v in zip(group_advantages(rows),values):
            self.assertAlmostEqual(a,(v-mu)/(sigma+1e-6))
