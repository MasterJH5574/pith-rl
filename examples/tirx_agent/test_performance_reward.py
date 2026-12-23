"""Identity, failure and noise regressions for the versioned final score."""
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from unittest.mock import AsyncMock
from . import performance_reward
from .performance_reward import (CALIBRATION,COMPILER,DEVICE,VERSION,apply_reward_formula,final_score,
                                  group_advantages,resolve_reward,reward_terms,score_evaluation)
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

class FinalScoreTests(unittest.IsolatedAsyncioTestCase):
    """The end of a phase scores the best kernel's own correct evaluation, with no judge request."""
    async def phase(self, sample, env, evaluations, action='evaluate', **options):
        from .core import run_episode
        from .test_core import Tokenizer
        evaluate=AsyncMock(side_effect=evaluations)
        await run_episode(None,sample,Tokenizer(),no_infer,env,evaluate,max_turns=1,evaluate_final_candidate=True,
                          action_parser=lambda text: (action,{}),**options)
        self.assertEqual(evaluate.await_count,len(evaluations))
        return sample.metadata['tirx_performance_score']

    def episode(self):
        from .test_core import Sample, Environment
        sample, env = Sample(), Environment()
        sample.metadata['task_id'] = TASK
        env.source = SOURCE
        return sample, env

    async def test_both_phases_score_without_a_request(self):
        optimization={'continuation_observation':{'phase':'optimization','instruction':'Optimize'}}
        async def acquired():
            sample, env = self.episode()
            return sample, env, await self.phase(sample,env,reports([.002]),stop_on_correct=True)
        sample, env, first = await acquired()
        self.assertEqual((first['median_latency_ms'],first['request'],first['version']),(.002,['i','0'],VERSION))
        self.assertEqual(sample.metadata['tirx_termination'],'first_correct')
        self.assertEqual(sample.reward,first['reward'])
        # The model stops without a new kernel: the same evaluation is the final score.
        self.assertEqual(await self.phase(sample,env,[],'finish',**optimization),first)
        self.assertEqual(sample.metadata['tirx_report']['performance_score'],first)
        # A faster kernel: its own evaluation, whether the model or the end of the episode ran it.
        for action in ('evaluate','finish'):
            sample, env, _ = await acquired()
            env.source='faster'
            score=await self.phase(sample,env,reports([.001],env.source),action,**optimization)
            self.assertEqual((score['median_latency_ms'],score['sha256']),
                             (.001,sha256(env.source.encode()).hexdigest()))
        # A slower one leaves the best kernel's score.
        sample, env, first = await acquired()
        env.source='slower'
        self.assertEqual(await self.phase(sample,env,reports([.003],env.source),**optimization),first)

    async def test_an_uncalibrated_task_keeps_the_legacy_score(self):
        sample, env = self.episode()
        sample.metadata['task_id'] = 'unknown'
        await self.phase_uncalibrated(sample,env)
        self.assertNotIn('tirx_performance_score',sample.metadata)
        self.assertEqual(sample.reward,2.)

    async def phase_uncalibrated(self,sample,env):
        from .core import run_episode
        from .test_core import Tokenizer
        evaluate=AsyncMock(side_effect=reports([.002]))
        await run_episode(None,sample,Tokenizer(),no_infer,env,evaluate,max_turns=1,
                          action_parser=lambda text: ('evaluate',{}))
        self.assertEqual(evaluate.await_count,1)

    def test_a_score_of_another_version_never_enters_a_group(self):
        score=score_evaluation(TASK,SHA,reports([.002])[0])
        self.assertIsNotNone(group_advantages([score]*20))
        with self.assertRaisesRegex(ValueError,'Mixed task or reward version'):
            group_advantages([score]*19+[dict(score,version='b200-log1p-median3-v6-bottom-lines')])
        with self.assertRaisesRegex(ValueError,'Mixed task or reward version'):
            group_advantages([dict(score,version='b200-log1p-median3-v6-bottom-lines')]*20)

    def test_an_unverified_evaluation_is_ungraded_not_a_crash(self):
        # 2026-12-18 smoke r5: a stale reference pin refused every check of a passing winner and
        # the ValueError stopped the training step. The check stays strict; the episode is excluded.
        from types import SimpleNamespace
        from .training import exclusion_causes
        for field,value,named in [('reference_sha256','new','reference_sha256'),('device_uuid','other','device_uuid'),
                                  ('service_request_id',None,'service request'),('latency_ms',None,'Invalid timing')]:
            with self.subTest(field=field):
                r=final_score(TASK,SHA,dict(reports([1])[0],**{field:value}))
                score=r['performance_score']
                self.assertEqual((score['reward'],score['failure_kind'],r['failure_kind']),
                                 (None,'unverified_evaluation','unverified_evaluation'))
                self.assertIn(named,score['error'])
                self.assertNotIn('median_latency_ms',score)
                causes=exclusion_causes(SimpleNamespace(metadata={'tirx_performance_score':score,'tirx_report':r,
                                                                  'tirx_best':{'id':3,'sha256':SHA}}))
                self.assertEqual([(c['failure_kind'],c['stage'],c['candidate_id']) for c in causes],
                                 [('unverified_evaluation','final_score',3)])

class RewardTests(unittest.IsolatedAsyncioTestCase):
    def test_stable_reward_requires_stable_worker_and_preserves_historical_pin(self):
        from .performance_reward import RC0_TIMER_SHA256
        task = 'gemm_bf16_b200_open_nt_128_stable_v7'
        reference, worker, worker_hash, oracle = CALIBRATION[task]
        row = dict(reports([.002])[0], task_id=task, compiler_version='0.1.0',
                   timer_id='cuda-event-batch-rc0-v1', reference_sha256=oracle,
                   trusted_source_hashes={worker:worker_hash, 'gpu_timing.py':RC0_TIMER_SHA256})
        self.assertIsNotNone(score_evaluation(task, SHA, row)['reward'])
        with self.assertRaisesRegex(ValueError, 'compiler or timer'):
            score_evaluation(task, SHA, dict(row, compiler_version='0.1.0rc2'))
        self.assertEqual(reference, CALIBRATION['gemm_bf16_b200_open_nt_128_rc2_v6'][0])

    def test_harness_timer_and_backend_are_verified(self):
        from .performance_reward import HARNESS_CALIBRATION
        task, calibration = next(iter(HARNESS_CALIBRATION['tasks'].items()))
        row = dict(reports([.01084288])[0], task_id=task, compiler_version=COMPILER,
                   timer_id=HARNESS_CALIBRATION['timer_id'],
                   timing_backends=calibration['timing_backends'],
                   reference_sha256=calibration['reference_sha256'],
                   trusted_source_hashes={calibration['worker']:calibration['worker_sha256'],
                                         **HARNESS_CALIBRATION['timing_sha256']})
        self.assertEqual(score_evaluation(task, SHA, row)['median_latency_ms'], .01084288)
        for field, value in [('timer_id','custom-graph'), ('timing_backends',['unknown'])]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'harness timing'):
                score_evaluation(task, SHA, dict(row, **{field:value}))
        with self.assertRaises(ValueError):
            score_evaluation(task, SHA, dict(row, trusted_source_hashes={}))

    def test_an_episode_without_a_correct_kernel_fails_only_when_every_kernel_did(self):
        from .performance_reward import no_incumbent_score
        kinds={'over':'cpu_check_budget_exceeded','oom':'cpu_check_memory_exceeded','kill':'gpu_worker_cpu_limit',
               'wrong':'correctness','crash':'runtime_crash','hang':'kernel_timeout'}
        failed,ungraded=(-1.,'no_verified_kernel'),(None,'ungraded')
        cases=[('wrong',None,(*failed,None)),
               ('wrong crash hang',None,(*failed,None)),
               ('over wrong',None,(*ungraded,None)),       # undecided, then certainly wrong
               ('over kill crash',None,(*ungraded,None)),
               ('kill hang',None,(*ungraded,None)),
               ('wrong over',None,(*ungraded,None)),       # certainly wrong, then undecided
               ('wrong crash oom',None,(*ungraded,None)),
               ('over',None,(*ungraded,None)),
               ('over kill',None,(*ungraded,None)),
               # kernel.py restored to an earlier candidate's bytes.
               ('over wrong','over',(*ungraded,None)),
               ('wrong over','wrong',(*ungraded,None)),
               # No usable kernel.py at the end is a certain failure, whatever was evaluated before.
               ('wrong over','gone',(*failed,1)),('over','gone',(*failed,1)),('over kill','gone',(*failed,2)),
               # No candidate at all is -1: excluding it would make not evaluating a way to avoid -1.
               ('',None,(*failed,None))]
        for names,final,expected in cases:
            with self.subTest(candidates=names,final=final):
                candidates=[{'sha256':name,'report':{'failure_kind':kinds[name]}} for name in names.split()]
                final=final or next(iter(names.split()[::-1]),None)
                score=no_incumbent_score(TASK,candidates,None if final=='gone' else final)
                self.assertEqual((score['reward'],score['failure_kind'],score.get('ungraded_candidates')),expected)
                self.assertEqual((score['version'],score['task_id']),(VERSION,TASK))

    def test_a_verdict_on_the_same_bytes_holds_for_their_other_evaluations(self):
        from .performance_reward import no_incumbent_score
        over,wrong,last=({'id':i,'sha256':sha,'report':{'failure_kind':kind}} for i,(sha,kind) in enumerate(
            [('k','cpu_check_timeout'),('k','correctness'),('l','correctness')]))
        for candidates in ([over,wrong],[wrong,over],[over,wrong,last],[over,last,wrong]):
            self.assertEqual(no_incumbent_score(TASK,candidates,candidates[-1]['sha256'])['reward'],-1.)
        self.assertEqual(no_incumbent_score(TASK,[over,last],'l')['unjudged_candidates'],[0])

    def test_scores_of_the_rule_before_are_never_grouped_with_these(self):
        from .performance_reward import no_incumbent_score
        now=no_incumbent_score(TASK,[],None)
        self.assertNotEqual(VERSION,'b200-log1p-evaluation-v8')
        with self.assertRaisesRegex(ValueError,'Mixed task or reward version'):
            group_advantages([now]*19+[dict(now,version='b200-log1p-evaluation-v8')])

    def test_scoring_rejects_invalid_timing_and_identity(self):
        for field,value in [('latency_ms',float('nan')),('baseline_ms',0),('sha256','wrong'),('correct',False),
                            ('reference_sha256','new'),('device_uuid','wrong'),('service_request_id','')]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                score_evaluation(TASK,SHA,dict(reports([1])[0],**{field:value}))

    def test_equal_source_or_unresolved_differences_do_not_create_advantages(self):
        r=score_evaluation(TASK,SHA,reports([1])[0]);rows=[dict(r,sha256=str(i),median_latency_ms=1+i*.002) for i in range(20)]
        self.assertEqual(group_advantages(rows),[0.]*20)
        identical=[dict(x,sha256=SHA,median_latency_ms=i+1) for i,x in enumerate(rows)]
        self.assertEqual(group_advantages(identical),[0.]*20)
        rows[-1]=dict(rows[-1],reward=None)
        self.assertIsNone(group_advantages(rows))

    def test_clear_wins_and_failures_ordered(self):
        r=score_evaluation(TASK,SHA,reports([1])[0])
        rows=[r]*8+[dict(r,sha256='slow',median_latency_ms=2)]*8+[dict(r,reward=-1.)]*4
        a=group_advantages(rows)
        self.assertGreater(a[0],a[8]);self.assertGreater(a[8],a[-1])
        self.assertAlmostEqual(sum(a),0)
        with self.assertRaises(ValueError):group_advantages(rows[:-1])
        rows[-1]=dict(rows[-1],task_id='other')
        with self.assertRaises(ValueError):group_advantages(rows)


class BaselineTests(unittest.TestCase):
    """An evaluation times the kernel alone; reports that also timed the reference stay readable."""
    def report(self,task,timed):
        reference,worker,worker_hash,oracle=CALIBRATION[task]
        backends=performance_reward.HARNESS_CALIBRATION['tasks'][task]['timing_backends']
        return dict(task_id=task,correct=True,eligible=True,numerically_correct=True,sha256=SHA,device_uuid=DEVICE,
                    compiler_version=COMPILER,timer_id=performance_reward.HARNESS_CALIBRATION['timer_id'],
                    trusted_source_hashes={worker:worker_hash,**performance_reward.HARNESS_CALIBRATION['timing_sha256']},
                    reference_sha256=oracle,service_instance_id='i',service_request_id='r',latency_ms=.02,
                    timing_backends=backends if timed else backends[:3],**({'baseline_ms':.05} if timed else {}))

    def test_the_score_is_the_same_with_and_without_a_baseline(self):
        for task in ('gemm_bf16_b200_open_nt_128_stable_harness_v12','silu_and_mul_bf16_b200_768_8192_v4'):
            old,new=self.report(task,True),self.report(task,False)
            self.assertEqual(score_evaluation(task,SHA,old),score_evaluation(task,SHA,new))
            for wrong in (dict(old,timing_backends=new['timing_backends']),dict(new,timing_backends=old['timing_backends']),
                          dict(new,timing_backends=['cuda_event']*3),dict(new,timing_backends=[]),dict(old,baseline_ms=0),
                          dict(old,baseline_ms=None)):
                with self.assertRaises(performance_reward.UnverifiedEvaluation):
                    score_evaluation(task,SHA,wrong)

    def test_every_active_task_shows_a_stored_pytorch_time(self):
        from . import task_registry
        stored=json.loads((performance_reward._SETUP/'baseline-times.json').read_text())
        self.assertEqual((stored['device_uuid'],stored['compiler_version'],stored['timer_id']),
                         (DEVICE,COMPILER,performance_reward.HARNESS_CALIBRATION['timer_id']))
        shapes={shape.task_id for name,task in task_registry.tasks('active').items() if name!='gemm'
                for shape in task.shapes.values()
                if shape.task_id in performance_reward.HARNESS_CALIBRATION['tasks']}  # another shape cannot run yet
        self.assertEqual(shapes-set(stored['tasks']),set())
        script=self.baseline_script()
        self.assertEqual(stored['source'],script.SOURCE)
        self.assertEqual({task:entry['baseline_ms'] for task,entry in stored['tasks'].items()
                          if entry['baseline_from']=='calibration'},
                         {'gdn_decode_fp32_b200_32_16_128_v2':.42086,'gdn_verify_fp32_b200_16_4_16_128_v2':.75774,
                          'gdn_prefill_fp32_b200_3_4096_16_128_v2':276.56,'kda_decode_fp32_b200_32_16_128_v2':.42158})
        for task,entry in stored['tasks'].items():
            self.assertTrue(0<entry['min_ms']<=entry['p10_ms']<=entry['p90_ms']<=entry['max_ms'])
            if task in script.FROM_CALIBRATION:  # may be below p10: most requests ran on a loaded host
                self.assertEqual((entry['baseline_from'],entry['baseline_ms']),('calibration',entry['calibration_ms']))
                self.assertTrue(entry['min_ms']<=entry['baseline_ms']<=entry['p90_ms'])
            else:
                self.assertEqual(entry['baseline_from'],'all requests')
                self.assertTrue(entry['p10_ms']<=entry['baseline_ms']<=entry['p90_ms'])

    def test_the_stored_times_never_change_a_score(self):
        for task in ('gdn_decode_fp32_b200_32_16_128_v2','gdn_verify_fp32_b200_16_4_16_128_v2',
                     'gdn_prefill_fp32_b200_3_4096_16_128_v2','kda_decode_fp32_b200_32_16_128_v2'):
            report=self.report(task,False)
            score=score_evaluation(task,SHA,report)
            self.assertNotIn('baseline_ms',report)
            with mock.patch.dict(performance_reward.BASELINE_TIMES,{task:{'baseline_ms':1e6}}):
                self.assertEqual(performance_reward.baseline_ms(report),1e6)
                self.assertEqual(score_evaluation(task,SHA,report),score)

    def baseline_script(self):
        import importlib.util
        path=performance_reward._SETUP/'rl/baseline_times.py'
        spec=importlib.util.spec_from_file_location('baseline_times',path);script=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        return script

    def test_the_stored_times_count_each_request_once(self):
        script=self.baseline_script()
        task='silu_and_mul_bf16_b200_768_8192_v4';good=self.report(task,True)
        with tempfile.TemporaryDirectory() as root:
            def write(name,content):
                (Path(root)/name).parent.mkdir(parents=True,exist_ok=True);(Path(root)/name).write_text(json.dumps(content))
            candidates=[dict(good,service_request_id=str(i),baseline_ms=ms) for i,ms in enumerate((.05,.06,.1))]
            write('run/train/group-0-episode-0/episode.json',{'metadata':{'tirx_candidates':[{'report':r} for r in [
                *candidates,dict(good,service_request_id='4',device_uuid='other'),self.report(task,False),
                dict(good,service_request_id='5',reference_sha256='other'),dict(good,evaluation_reused_from={})]]}})
            write('run/train/group-0-episode-0/evaluations/evaluation-001.json',candidates[0])  # the same request
            write('harness-timing/1-silu/result.json',{'reports':[dict(good,service_request_id='6',baseline_ms=.052)]})
            write('run/train/group-0-episode-1/episode.json',None)
            rows=[row for name in script.files([root]) for row in script.read(name)]
        rest={'requests':4,'p10_ms':.05,'p90_ms':.1,'min_ms':.05,'max_ms':.1,'calibration_ms':.052,'calibration_requests':1}
        self.assertEqual(script.summarize(rows),{task:{'baseline_ms':.056,'baseline_from':'all requests',**rest}})
        with mock.patch.object(script,'FROM_CALIBRATION',{task}):
            self.assertEqual(script.summarize(rows),{task:{'baseline_ms':.052,'baseline_from':'calibration',**rest}})
            with self.assertRaises(ValueError):  # never the median of all in its place
                script.summarize([row for row in rows if not row[3]])


class GateLogRewardTests(unittest.TestCase):
    """reward_formula gate_log (the default): -1 incorrect, max(f, c + ln(ref/t)) correct, 5% buckets as
    log1p. The legacy log1p reward is kept only when named."""
    REF=CALIBRATION[TASK][0]

    def score(self,t,source=SOURCE):
        return score_evaluation(TASK,sha256(source.encode()).hexdigest(),reports([t],source)[0])

    def scratch(self,**options):
        return reward_terms(resolve_reward(options=options or None),{'task_id':TASK})

    def test_gate_log_by_default_and_options_validated(self):
        approved={'scratch_c':2.,'scratch_f':-.5,'start_c':0.,'start_f':0.,'start_min_speedup':.02}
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
                                'min_speedup':.02})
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
        self.assertEqual(reward(.05/1.02),0.)  # exactly 2% faster: the floor
        self.assertEqual(reward(.05/1.01),0.)  # timing-noise gain
        self.assertAlmostEqual(reward(.05/1.0201),math.log(1.0201))  # just above: ln(t_start / t)
        self.assertEqual((reward(.05),reward(.06)),(0.,0.))  # unchanged, slower
        failed={'task_id':TASK,'version':VERSION,'reward':-1.,'failure_kind':'correctness'}
        self.assertEqual(apply_reward_formula(failed,terms)['reward'],-1.)
        self.assertEqual(apply_reward_formula(self.score(.05/1.01),terms)['reward_formula']['min_speedup'],.02)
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

    def test_group_never_buckets_an_unpaid_start_kernel_with_a_paid_one(self):
        terms={'formula':'gate_log','c':0.,'f':0.,'reference_ms':1.,'reference':'v','min_speedup':.02}
        def advantages(*speedups):
            rows=[apply_reward_formula(self.score(1/s,source=f'k{s}'),terms) for s in speedups]
            return group_advantages(rows+[apply_reward_formula(self.score(1.,source='start'),terms)]*(20-len(rows)))
        one=advantages(1.03)  # one kernel 3% faster, 19 unchanged: only it gains
        self.assertGreater(one[0],0)
        self.assertLess(max(one[1:]),0)
        two=advantages(1.045,1.04,1.019)  # two within 5% of the start: neither it nor the 1.9% one shares their value
        self.assertEqual(two[0],two[1])
        self.assertGreater(two[0],0)
        self.assertLess(max(two[2:]),0)
        self.assertEqual(two[2],two[3])
        self.assertEqual(advantages(1.02,1.01,.9),[0.]*20)  # nothing past the bar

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
