"""Matched inference-only Qwen continuations from an archived first-correct acquisition."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import shutil
from check_idle import check
from run_optimization_study import (DEFAULT_IMAGE, DockerEnvironment, OBJECTIVE, Sample,
    StudyEvaluator, TransformersInference, bootstrap, concise, local_phase, outcome, restore, save)
from examples.tirx_agent.compaction import Checkpoint, NOTICE, PROMPT, prompt_text

async def run(origin, out, budget):
    device=os.environ['CUDA_VISIBLE_DEVICES']
    if not device.startswith('GPU-') or ',' in device:raise ValueError('Select one idle inference GPU UUID')
    try:
        check(device)
    except RuntimeError as error:
        # Lost the idle GPU between queue selection and process startup.
        print(str(error), flush=True)
        raise SystemExit(75) from error
    if budget<=2048:raise ValueError('Leave generation budget beyond a summary')
    cfg=json.loads((origin/'config.json').read_text())
    if cfg['model']!='qwen':raise ValueError('Expected local Qwen acquisition')
    parent=Sample.from_dict(json.loads((origin/'first/sample.json').read_text()))
    initial=outcome(parent,'qwen');best=initial['best']
    if not initial['success'] or initial['termination']!='first_correct' or not initial['report'].get('eligible'):
        raise ValueError('Expected verified first-correct acquisition')
    digest=hashlib.sha256(best['source'].encode()).hexdigest()
    if digest!=best['sha256'] or digest!=initial['report']['sha256']:raise ValueError('Source/report mismatch')
    out.mkdir(parents=True,exist_ok=False)
    shutil.copytree(origin/'first/inference',out/'first/inference')
    prompt=(origin/'prompt.txt').read_text()
    instructions=json.loads((origin/'instructions.json').read_text())
    start={'phase':'optimization','instruction':OBJECTIVE,'context_policy_notice':NOTICE,
           'additional_generated_token_budget':budget,'first_correct_report':concise(initial['report']),
           'runtime_migration':cfg.get('runtime_migration')}
    if cfg.get('runtime_migration') and initial['report'].get('compiler_version')!='0.1.0rc2':
        raise ValueError('Migrated acquisition lacks an rc2 numerical recheck')
    specs=['history','checkpoint'] if cfg['seed']%2 else ['checkpoint','history']
    save(out/'config.json',{'origin':str(origin.resolve()),'budget':budget,'image':DEFAULT_IMAGE,
         'runtime_migration':cfg.get('runtime_migration'),'arms':specs,'checkpoint_boundary':'completed first-correct evaluation','training_compatible':False,
         'notice':NOTICE,'summary_prompt':prompt_text(PROMPT),'workspace_sha256':hashlib.sha256((origin/'workspace.tar').read_bytes()).hexdigest()})
    inference=TransformersInference(out/'model',device='cuda:0',seed=cfg['seed'],
           model='/raid/catalyst/models/Qwen3.8-27B',max_new_tokens=8192,temperature=.6,top_p=.95,top_k=20)
    results={}
    for label in specs:
        dest=out/label;dest.mkdir()
        async with DockerEnvironment(DEFAULT_IMAGE,log_dir=dest/'commands',memory='16g',workspace_size='4g',command_timeout=600) as env:
            await bootstrap(env);restore(env,origin/'workspace.tar')
            if await env.artifact()!=best['source']:raise ValueError('Restored workspace differs from the verified incumbent')
            state=await local_phase(inference,dest,env,StudyEvaluator(dest/'evaluations',DEFAULT_IMAGE),
                prompt,instructions,cfg['seed']+1000,budget,parent=parent,initial=start,
                compaction=Checkpoint() if label=='checkpoint' else None)
        result=outcome(state,'qwen',initial['generated_tokens'])
        result['landed']=any(s.get('landed') for s in state.metadata.get('tirx_closed_segments',[]))
        results[label]=result;save(out/'result.json',results)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('acquisition',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--budget',type=int,default=32768)
    a=parser.parse_args();asyncio.run(run(a.acquisition,a.output,a.budget))
