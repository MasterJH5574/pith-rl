"""Collect matched full-history local-inference siblings. No training or Slime import."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
from check_idle import check
from run_optimization_study import (DEFAULT_PROFILE, OBJECTIVE, PHASE_NOTICE, ROOT, bootstrap,
        StudyEvaluator, concise, local_phase, outcome, save, snapshot, task_prompt)
from examples.tirx_agent.environment import DockerEnvironment
from examples.tirx_agent.explore_b200 import IMAGES
from examples.tirx_agent.inference import TransformersInference
from examples.tirx_agent.performance_reward import VERSION,group_advantages

def spec(task):
    objective=task_prompt(size=128,task=task)+PHASE_NOTICE
    return {'task':task,'task_id':'gemm_bf16_b200_open_nt_128_rc2_v6' if task=='gemm' else 'attention_bf16_b200_causal_window_128_64_17_rc2_v3',
            'model':'/raid/catalyst/models/Qwen3.8-27B','seeds':list(range(418,425)) if task=='gemm' else list(range(401,421)),
            'runtime_id':'rc2-20261112',
            'lineage':'rc2 continuation of the remaining seven GEMM episodes. rc0 405-417 preserved; no cross-runtime group normalization. Attention is a separate new twenty-episode group.',
            'temperature':.6,'top_p':.95,'top_k':20,'first_tokens':65536,'opt_tokens':32768,
            'first_turns':48,'opt_turns':64,'context':131072,'reward':VERSION,'image':IMAGES[task],
            'task_prompt':objective,'instructions':json.loads(Path(DEFAULT_PROFILE).read_text()),'optimization_objective':OBJECTIVE}

async def collect(seed,directory,cfg,infer):
    args=(cfg['task_prompt'],cfg['instructions'])
    async with DockerEnvironment(cfg['image'],log_dir=directory/'commands',memory='16g',workspace_size='4g',command_timeout=600) as env:
        await bootstrap(env)
        def evaluator(phase):
            return StudyEvaluator(directory/phase/'evaluations',cfg['image'],task=cfg['task'])
        # Keep one workspace and one terminal outcome per sibling. Nothing from
        # another sibling enters its context. Distinguish early ungraded outcomes.
        first=directory/'first';first.mkdir()
        state=await local_phase(infer,first,env,evaluator('first'),*args,seed,cfg['first_tokens'],task_id=cfg['task_id'])
        initial=outcome(state,'qwen');save(first/'result.json',initial)
        if initial['success']:
            # Preserve the actual workspace before spending optimization tokens.
            # Source-only reconstruction is not an exact continuation checkpoint.
            snapshot(env, first/'workspace.tar')
            second=directory/'optimize';second.mkdir()
            notice={'phase':'optimization','instruction':OBJECTIVE,'additional_generated_token_budget':cfg['opt_tokens'],
                    'first_correct_report':concise(initial['report'])}
            state=await local_phase(infer,second,env,evaluator('optimize'),*args,seed+1000,cfg['opt_tokens'],
                                    parent=state,initial=notice,task_id=cfg['task_id'])
        score=state.metadata.get('tirx_performance_score')
        if state.reward is None or score is None:
            score={'task_id':cfg['task_id'],'version':VERSION,'reward':None,'failure_kind':'ungraded_episode'}
        row={'seed':seed,'initial_success':initial['success'],'termination':state.metadata['tirx_termination'],
             'first_score':initial.get('report',{}).get('performance_score') if initial.get('report') else None,
             'score':score,'tokens':state.metadata['tirx_token_costs']['generated_tokens']}
        save(directory/'outcome.json',row)
        return row

async def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('task',choices=['gemm','attention']);p.add_argument('output',type=Path)
    p.add_argument('--spec-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();cfg=spec(a.task)
    if a.spec_only:print(json.dumps(cfg,indent=2));return
    device=os.environ['CUDA_VISIBLE_DEVICES']
    if not device.startswith('GPU-') or ',' in device:raise ValueError('Select one idle B200')
    try:
        check(device)
    except RuntimeError as error:
        # Lost the idle GPU between queue selection and process startup.
        print(str(error), flush=True)
        raise SystemExit(75) from error
    rows=[]
    model_dir=a.output/'model-load'
    if a.resume:
        if json.loads((a.output/'manifest.json').read_text()) != cfg:
            raise ValueError('Resume configuration differs from the recorded cohort')
        for seed in cfg['seeds']:
            directory=a.output/f'seed-{seed}'
            if not directory.exists():break
            # Interrupted episodes must be independently accounted for before proceeding.
            row=json.loads((directory/'outcome.json').read_text())
            if row['seed']!=seed or row['score']['task_id']!=cfg['task_id']:
                raise ValueError('Mismatched saved sibling')
            rows.append(row)
        save(a.output/'progress.json',rows)
        model_dir=a.output/f'model-load-after-{len(rows)}'
    else:
        a.output.mkdir(parents=True,exist_ok=False);save(a.output/'manifest.json',cfg)
    infer=TransformersInference(model_dir,device='cuda:0',seed=401,model=cfg['model'],
            max_new_tokens=8192,temperature=cfg['temperature'],top_k=cfg['top_k'],top_p=cfg['top_p'])
    for seed in cfg['seeds'][len(rows):]:
        d=a.output/f'seed-{seed}';d.mkdir()
        try:row=await asyncio.wait_for(collect(seed,d,cfg,infer),timeout=21600)
        except Exception as e:
            save(d/'infrastructure-error.json',{'type':type(e).__name__,'error':str(e)})
            raise  # preserve the sibling; never resample a replacement
        rows.append(row);save(a.output/'progress.json',rows)
    save(a.output/'result.json',{'rows':rows,'advantages':group_advantages([r['score'] for r in rows]) if len(rows)==20 else None})
if __name__=='__main__':asyncio.run(main())
