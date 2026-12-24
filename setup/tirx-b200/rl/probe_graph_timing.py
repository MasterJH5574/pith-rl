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
from examples.tirx_agent.task_registry import get_task

async def main():
    original=Path(sys.argv[1]); output=Path(sys.argv[2]); output.mkdir(parents=True,exist_ok=True)
    task=sys.argv[3] if len(sys.argv)>3 else 'gemm'
    evidence=json.loads((original/'result.json').read_text())
    assert evidence['status']=='completed' and len(evidence['reports'])==9
    source=(original/'kernel.py').read_text()
    digest=hashlib.sha256(source.encode()).hexdigest()
    checks=evidence['reports'][0]['cpu_checks']
    assert all(checks[k]['source_sha256']==digest and checks[k]['report']['verdict']=='clean' for k in ('synccheck','racecheck'))
    evaluator=KcoralEvaluator(output/'gpu',url=os.environ['TIRX_KCORAL_URL'],task=task,time_baseline=True)
    evaluator.task_id=task+'_bf16_b200_graph_diagnostic_v1'
    module=evaluator.reference_name
    evaluator.files[module]=evaluator.files[module].replace(get_task(task).shape().task_id, evaluator.task_id)
    assert evaluator.task_id in evaluator.files[evaluator.worker]+evaluator.files[evaluator.reference_name]
    evaluator.files['gpu_timing.py']=Path(__file__).with_name('gpu_timing_graph_diagnostic.py').read_text()
    evaluator.hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in evaluator.files.items()}
    for name,code in evaluator.files.items():(output/'gpu/trusted'/name).write_text(code)
    (output/'gpu/trusted/sha256.json').write_text(json.dumps(evaluator.hashes,indent=2))
    result={'status':'running','scope':'fixed nine-request graph diagnostic; no production reward/calibration',
            'cpu_validation':str(original),'source_sha256':digest,'reports':[],'triples':[]}
    try:
        for i in range(9):
            r=await evaluator(source,{'task_id':evaluator.task_id}); result['reports'].append(r)
            assert r.get('correct') and r.get('eligible') and r['timer_id']=='cuda-graph-batch-diagnostic-v2',r
            if (i+1)%3==0:
                times=sorted(x['latency_ms'] for x in result['reports'][-3:])
                result['triples'].append({'latencies_ms':times,'median_ms':median(times),'within_5_percent':min(times[1]/times[0],times[2]/times[1])<=1.05})
            (output/'result.json').write_text(json.dumps(result,indent=2))
            print(f"Graph request {i+1}/9: candidate={r['latency_ms']*1000:.3f} us baseline={r['baseline_ms']*1000:.3f} us",flush=True)
        result['status']='completed'
    except BaseException as e:
        result.update(status='failed',error=str(e));raise
    finally:
        (output/'result.json').write_text(json.dumps(result,indent=2))

asyncio.run(main())
