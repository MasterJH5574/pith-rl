"""Fixed nine-request timing diagnostic; never select retries or admit training data."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from examples.tirx_agent.checked_evaluator import CheckedEvaluator
from examples.tirx_agent.performance_reward import score_evaluation

async def main():
    output=Path(sys.argv[1]).resolve(); output.mkdir(parents=True,exist_ok=True)
    runtime=json.loads(Path('workspace/runtime/tirx-enroot/validated/executor.json').read_text())
    for name,digest in runtime['execution_sha256'].items():
        assert hashlib.sha256((ROOT/'examples/tirx_agent'/name).read_bytes()).hexdigest()==digest
    runtime.update(backend='enroot',state_directory=str(output/'workers'))
    for task in runtime['tasks'].values():task['node']=socket.gethostname()
    episode=json.loads(Path('workspace/one-step/2555920.48/train/group-0-episode-1/episode.json').read_text())
    source=episode['metadata']['tirx_best']['source']
    digest=hashlib.sha256(source.encode()).hexdigest()
    (output/'kernel.py').write_text(source)
    evaluator=CheckedEvaluator(output,runtime['tasks']['gemm']['source_image'],os.environ['TIRX_KCORAL_URL'],execution_runtime=runtime,time_baseline=True)
    result={'status':'running','scope':'Nine fixed requests; diagnostic only', 'source_sha256':digest,'reports':[],'scores':[]}
    try:
        for i in range(9):
            report=await evaluator(source,{'task_id':evaluator.gpu.task_id})
            result['reports'].append(report)
            if not report.get('correct') or not report.get('eligible'):
                raise RuntimeError(report.get('failure_kind'))
            result['scores'].append(score_evaluation(evaluator.gpu.task_id,digest,report))
            (output/'result.json').write_text(json.dumps(result,indent=2))
            print(f"Request {i+1}/9: candidate={report['latency_ms']*1000:.3f} us baseline={report['baseline_ms']*1000:.3f} us",flush=True)
        result['status']='completed'
    except BaseException as e:
        result.update(status='failed',error=str(e));raise
    finally:
        (output/'result.json').write_text(json.dumps(result,indent=2))

asyncio.run(main())
