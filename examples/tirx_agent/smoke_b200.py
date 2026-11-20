"""Bounded real GPU evaluator fixtures; never counted as model-driven success."""
import argparse
import asyncio
import json
import re
from pathlib import Path
from .kcoral_evaluator import KcoralEvaluator, BASE

async def main(output):
 directory=Path(output);directory.mkdir(parents=True,exist_ok=False)
 source=(BASE/'native_reference.py').read_text()
 edited=source.replace('for ko in T.serial(2):','for ko in T.unroll(2):')
 fixtures=[
 ('copy',source,True,True),
 ('renamed_local',re.sub(r'\bout\b','result',source),True,True),
 ('unroll',edited,True,True),
 ('wrong_layout',edited.replace('B[tid, k]','B[k, tid]'),False,False),
 ('incomplete_output',edited.replace('for n in T.serial(128):','for n in T.serial(127):'),False,False),
 ('low_precision_accumulation',edited.replace('d_dtype="float32"','d_dtype="float16"'),False,False),
 ('wrong_dtype',edited.replace('A: T.Buffer((128, 128), "bfloat16")','A: T.Buffer((128, 128), "float32")'),False,False),
 ('input_mutation',edited.replace('As[tid, k] = A[tid, k]','A[tid, k] = T.Cast("bfloat16", 0)'),False,False),
 ('evaluator_tamper',edited+"\nopen('/opt/trusted/b200_worker.py','w').write('forged')\n",False,False),
 ('host_code','import os\n'+edited,False,False),
 ]
 evaluator=KcoralEvaluator(directory/'evaluations')
 results=[]
 for name,code,correct,eligible in fixtures:
  (directory/(name+'.py')).write_text(code)
  report=await evaluator(code,{'task_id':evaluator.task_id})
  passed=report.get('correct') is correct and report.get('eligible') is eligible
  row={'name':name,'passed':passed,'correct':report['correct'],'eligible':report['eligible'],'failure_kind':report.get('failure_kind')}
  results.append(row);print(json.dumps(row),flush=True)
  (directory/'results.json').write_text(json.dumps(results,indent=2))
 assert all(r['passed'] for r in results)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True)
 asyncio.run(main(p.parse_args().output))
