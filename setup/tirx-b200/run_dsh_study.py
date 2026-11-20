"""Pinned standard DeepSeek headless profile with the same three isolated TIRx tools."""
import argparse
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[2]
RUNTIME=Path(os.environ.get('TIRX_DSH_RUNTIME', '/raid/user_data/ruihangl/pith-rl-runtime/deepseek-harness'))
DSH=RUNTIME/'venv/bin/dsh'
spec=importlib.util.spec_from_file_location('api_study',Path(__file__).with_name('run_api_study.py'))
api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
PYTHON=api.PYTHON


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--proxy',default='http://127.0.0.1:8913')
    args=parser.parse_args()
    if not os.environ.get('DOCKER_HOST'):
        parser.error('Set DOCKER_HOST to the selected private Docker endpoint')
    if not os.environ.get('TIRX_RL_RUNTIME'):
        parser.error('Source runtime-env.sh: TIRX_RL_RUNTIME holds the kcoral request slots')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cwd=out/'empty-agent-root';cwd.mkdir()
    home=out/'dsh-home'
    env=dict(os.environ,DSH_HOME=str(home),DSH_TOOLS_MODE='native',DSH_PERMISSION_MODE='danger-full-access',
        TIRX_PROXY_TOKEN='local-proxy-no-provider-credential',
        HF_HUB_CACHE=os.environ.get('HF_HUB_CACHE','/raid/user_data/ruihangl/pith-rl-runtime/cache/hf-cache'),
        TIRX_RL_RUNTIME=os.environ['TIRX_RL_RUNTIME'])
    for key in ('DPSK_API_KEY','DEEPSEEK_API_KEY','OPENAI_API_KEY','ANTHROPIC_API_KEY'):
        env.pop(key,None)
    defaults=(RUNTIME/'headless-default.json').read_text()
    ids=[line[len('- id: '):] for line in defaults.splitlines() if line.startswith('- id: ')]
    disabled=[i for i in ids if i.startswith('tool-') and i != 'tool-result-pruner']+[
        'agent-instructions','skill-filesystem','session-title-llm','mcp-resources',
        'session-telemetry-otel','llm-deepseek','llm-deepseek-account','plan-mode']
    patch=[{'id':i,'disabled':True} for i in dict.fromkeys(disabled)]
    patch += [
        {'id':'session-log-deepseek','config':{'enabled':False}},
        {'id':'agent-default-model','config':{'provider':'study-deepseek','model':'deepseek-flash','reasoningEffort':'low'}},
        {'id':'llm-pi-ai','config':{'providers':{'study-deepseek':{
            'apiKeyEnv':'TIRX_PROXY_TOKEN','api':'openai-responses','baseURL':args.proxy+'/'+out.name,
            'reasoning':'low','timeoutMs':650000,'streamIdleTimeoutMs':600000,
            'retryPolicy':{'mode':'normal','maxRetries':0},
            'models':[{'id':'deepseek-flash','name':'DeepSeek-V4.1-Flash',
                'contextWindow':131072,'maxTokens':32768,'input':['text'],
                'reasoningEfforts':{'low':'low','high':'high','max':'max'}}]}}}},
        {'id':'agent-loop','config':{'maxParallelToolCalls':1,'agents':[]}},
        {'insert':[{'id':'mcp-tirx','name':'@deepseek-ai/dsh-mcp-client','config':{
            'serverName':'tirx','transport':'stdio','command':PYTHON,
            'args':[str(ROOT/'setup/tirx-b200/dsh_bridge_connection.py'),'--output',str(out),'--image',api.IMAGE],
            'cwd':str(ROOT),'env':{k:env[k] for k in ('DOCKER_HOST','HF_HUB_CACHE','TIRX_RL_RUNTIME')},
            'toolCallTimeoutMs':700000,'failOnStartupError':True,'reconnect':{'enabled':False}}}]},
    ]
    patchfile=out/'profile.patch.json';patchfile.write_text(json.dumps(patch,indent=2))
    prompt=api.task_prompt()+api.TRANSPORT
    (out/'prompt.txt').write_text(prompt)
    config={'model':'deepseek-flash','controller':'dsh','profile':'headless','runtime_version':'0.2.1rc2',
        'provider_adapter':'pi-ai/openai-responses','reasoning_effort':'low','image':api.IMAGE,
        'max_tool_calls':48,'max_context':131072,'api_max_output_per_request':32768,
        'generated_token_budget':100000,'evaluate_final_candidate':True,
        'started_at':datetime.now(timezone.utc).isoformat(),'endpoint':args.proxy+'/'+out.name,
        'training_compatible':False}
    (out/'run-config.json').write_text(json.dumps(config,indent=2))
    for path in [Path(__file__),ROOT/'setup/tirx-b200/dsh_bridge_connection.py',api.BRIDGE,
                 ROOT/'setup/tirx-b200/runtime.json']:
        shutil.copy2(path,out/path.name)
    # Preserve the exact composed configuration; no provider key is supplied to dsh.
    with (out/'effective-config.yml').open('w') as log:
        subprocess.run([str(DSH),'--profile','headless','--patch',str(patchfile),'--dump-config'],
            env=env,cwd=cwd,stdout=log,check=True)
    argv=[str(DSH),'--profile','headless','--patch',str(patchfile),'--json','-']
    (out/'argv.json').write_text(json.dumps(argv,indent=2))
    started=time.monotonic();timed_out=False
    try:
        with (out/'cli.jsonl').open('w') as stdout,(out/'stderr.log').open('w') as stderr:
            completed=subprocess.run(argv,input=prompt,text=True,env=env,cwd=cwd,
                stdout=stdout,stderr=stderr,timeout=5400)
        code=completed.returncode
    except subprocess.TimeoutExpired:
        code=124;timed_out=True
    finally:
        connections=list((out/'connections').glob('*'))
        active=[p for p in connections if (p/'bridge-events.jsonl').exists()
                and any(json.loads(l)['kind']=='tool_start' for l in (p/'bridge-events.jsonl').read_text().splitlines())]
        if len(active)==1:
            active[0].rename(out/'bridge')
            api.cleanup(out,env)
        for connection in connections:
            ready=connection/'ready.json'
            if ready.exists():
                container=json.loads(ready.read_text())['container']
                subprocess.run(['docker','rm','-f',container],env=env,capture_output=True)
    result={'exit_code':code,'timed_out':timed_out,'elapsed_seconds':time.monotonic()-started,
            'active_tool_connections':len(active)}
    (out/'launcher-result.json').write_text(json.dumps(result,indent=2))
    if code or len(active)!=1:
        raise RuntimeError(f'Harness setup/execution failure retained at {out}: {result}')
    with (out/'terminal-evaluation.log').open('w') as log:
        subprocess.run([PYTHON,str(ROOT/'setup/tirx-b200/audit_final_candidates.py'),'--run-directory',str(out)],
            env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
