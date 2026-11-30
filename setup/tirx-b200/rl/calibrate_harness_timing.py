"""Separate diagnostic task/timer; cannot supply production rewards."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from examples.tirx_agent.kcoral_evaluator import KcoralEvaluator
from examples.tirx_agent.performance_reward import BASELINE_DRIFT_CALIBRATION, calibration_spread

async def main():
    original=Path(sys.argv[1]); output=Path(sys.argv[2]); output.mkdir(parents=True,exist_ok=True)
    task=sys.argv[3] if len(sys.argv)>3 else 'gemm'
    if task == 'attention':
        evidence=json.loads((original/'results.json').read_text())
        assert evidence['passed']
        evidence=evidence['controls']['attention']
        assert evidence['passed']
        source=(ROOT/'setup/tirx-b200/rl/controls/attention.py').read_text()
    else:
        evidence=json.loads((original/'result.json').read_text())
        assert evidence['status']=='completed' and len(evidence['reports'])==9
        source=(original/'kernel.py').read_text()
    digest=hashlib.sha256(source.encode()).hexdigest()
    checks=evidence['reports'][0]['cpu_checks']
    assert all(checks[k]['source_sha256']==digest and checks[k]['report']['verdict']=='clean' for k in ('synccheck','racecheck'))
    # Where the baseline is the trusted reference kernel (GEMM), a judge whose baseline moved more
    # than 3% from a pinned calibration fails the request (JUDGE_BASELINE_DRIFT), and the nine
    # baselines must agree within 3% (below). A Torch baseline (attention) is not checked.
    evaluator=KcoralEvaluator(output/'gpu',url=os.environ['TIRX_KCORAL_URL'],task=task,
                              baseline_drift=BASELINE_DRIFT_CALIBRATION)
    result={'status':'running','scope':'Upstream harness timing calibration, fixed nine requests',
            'cpu_validation':str(original),'source_sha256':digest,'reports':[],'triples':[]}
    try:
        for i in range(9):
            r=await evaluator(source,{'task_id':evaluator.task_id}); result['reports'].append(r)
            assert r.get('correct') and r.get('eligible') and r['timer_id']=='tirx-harness-0.1.3-time-fn-v1',r
            if (i+1)%3==0:
                times=sorted(x['latency_ms'] for x in result['reports'][-3:])
                result['triples'].append({'latencies_ms':times,'median_ms':median(times),'within_5_percent':min(times[1]/times[0],times[2]/times[1])<=1.05})
            (output/'result.json').write_text(json.dumps(result,indent=2))
            print(f"Harness request {i+1}/9: candidate={r['latency_ms']*1000:.3f} us baseline={r['baseline_ms']*1000:.3f} us",flush=True)
        spread=calibration_spread(result['reports'])
        result['baseline_spread_relative']=spread
        assert spread is None or spread<=BASELINE_DRIFT_CALIBRATION,f'Judge baseline varied by {spread:.1%} across the requests'
        if task == 'attention':
            wrong=source.replace('txl.assign(acc[0],acc[0]/total[0])','txl.assign(acc[0],txl.float32(0))')
            assert wrong!=source
            bad=await evaluator(wrong,{'task_id':evaluator.task_id})
            result['negative_control']=bad
            assert not bad.get('correct') and bad.get('failure_kind')=='correctness',bad
        result['status']='completed'
    except BaseException as e:
        result.update(status='failed',error=str(e));raise
    finally:
        (output/'result.json').write_text(json.dumps(result,indent=2))

asyncio.run(main())
