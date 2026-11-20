"""Run neutral TIRx discovery through Codex or a native Responses controller.

Both transports share one MCP tool implementation, image, output cap and judge.
The direct API controller preserves native reasoning items and tool-call IDs;
it does not fabricate sampled token IDs or policy log probabilities for RL.
"""
import argparse
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PYTHON = os.environ.get('B200_PYTHON', sys.executable)
BRIDGE = ROOT/'setup/tirx-b200/codex_baseline_bridge.py'
IMAGES = json.loads((ROOT/'setup/tirx-b200/runtime.json').read_text())['images']
IMAGE = IMAGES['gemm']
PROMPT = ROOT/'setup/tirx-b200/prompts/gemm-bf16-nt.txt'
TRANSPORT = '''

Use only the tirx tools run_command, evaluate and submit for all task work.
Their paths refer to the isolated development container, not your host directory.
Discover these tools if needed. Do not use host filesystem/editing tools, web,
other agents, or external sources. No previous trial or solution is available
in the task workspace. This is one agent run; do not delegate it.
Stop when the tool reports a correct kernel and fresh recheck, or budget exhaustion.
'''


def cleanup(out, env):
    ready = out/'bridge/ready.json'
    if not ready.exists():
        return
    container = json.loads(ready.read_text())['container']
    assert container.startswith('tirx-rl-')
    target = out/'bridge/model-artifacts'
    target.mkdir(exist_ok=True)
    for name in ('synccheck-report.json','racecheck-report.json','dump-report.json',
                 'numsim-report.json','kernel.cuda','kernel.ptx'):
        result = subprocess.run(['docker','exec',container,'cat','/workspace/'+name],env=env,capture_output=True)
        if result.returncode == 0:
            (target/name).write_bytes(result.stdout)
    subprocess.run(['docker','cp',container+':/workspace/harness-reports',str(target/'history')],env=env,capture_output=True)
    result = subprocess.run(['docker','rm','-f',container],env=env,capture_output=True,text=True)
    (out/'cleanup.json').write_text(json.dumps({'container':container,'exit_code':result.returncode,
                                              'stdout':result.stdout,'stderr':result.stderr},indent=2))


def codex(out, env, model, endpoint, prompt, reasoning_effort='low', task='gemm', image=IMAGE):
    cwd = out/'empty-agent-root'
    cwd.mkdir()
    argv = ['/home/ruihangl/.local/bin/codex','--no-daemon','exec','--ignore-user-config','--ignore-rules',
        '--skip-git-repo-check','-C',str(cwd),'--json','-m',model,'-c','model_reasoning_effort='+json.dumps(reasoning_effort),
        '-c','model_context_window=131072','-c','model_auto_compact_token_limit=120000',
        '-c','project_doc_max_bytes=0','-c','web_search="disabled"','-c','agents.enabled=false',
        '--disable','shell_tool','--disable','apps','--disable','plugins','--disable','multi_agent',
        '--disable','skill_search','--enable','skip_host_skill_discovery',
        '-c','mcp_servers.tirx.command='+json.dumps(PYTHON),
        '-c','mcp_servers.tirx.required=true',
        '-c','mcp_servers.tirx.args='+json.dumps([str(BRIDGE),'--output',str(out/'bridge'),'--image',image,'--task',task]),
        '-c','mcp_servers.tirx.startup_timeout_sec=120','-c','mcp_servers.tirx.tool_timeout_sec=700',
        '-c','mcp_servers.tirx.tools.run_command.approval_mode="approve"',
        '-c','mcp_servers.tirx.tools.evaluate.approval_mode="approve"',
        '-c','mcp_servers.tirx.tools.submit.approval_mode="approve"',
        '-c','mcp_servers.tirx.env.DOCKER_HOST='+json.dumps(env['DOCKER_HOST']),
        '-c','mcp_servers.tirx.env.HF_HUB_CACHE='+json.dumps(env['HF_HUB_CACHE']),
        '-c','mcp_servers.tirx.env.TIRX_RL_RUNTIME='+json.dumps(env['TIRX_RL_RUNTIME']),
        '-o',str(out/'final.txt'),'-']
    if model == 'deepseek-flash':
        argv += ['-c','model_provider="study_deepseek"',
                 '-c','model_providers.study_deepseek.name="DeepSeek study proxy"',
                 '-c','model_providers.study_deepseek.base_url='+json.dumps(endpoint),
                 '-c','model_providers.study_deepseek.wire_api="responses"',
                 '-c','model_providers.study_deepseek.env_key="TIRX_PROXY_TOKEN"',
                 '-c','model_providers.study_deepseek.request_max_retries=0',
                 '-c','model_providers.study_deepseek.stream_max_retries=0',
                 '-c','model_providers.study_deepseek.stream_idle_timeout_ms=600000',
                 '-c','model_supports_reasoning_summaries=true',
                 '-c','show_raw_agent_reasoning=true']
        env['TIRX_PROXY_TOKEN'] = 'local-proxy-no-provider-credential'
    (out/'argv.json').write_text(json.dumps(argv, indent=2))
    thread_id = None
    with (out/'stderr.log').open('w') as err, (out/'cli.jsonl').open('w') as raw, (out/'timed-cli.jsonl').open('w') as timed:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env)
        timer = threading.Timer(5400, process.terminate)
        timer.start()
        process.stdin.write(prompt)
        process.stdin.close()
        try:
            for line in process.stdout:
                raw.write(line); raw.flush()
                event = json.loads(line)
                timed.write(json.dumps({'timestamp':datetime.now(timezone.utc).isoformat(),'event':event})+'\n'); timed.flush()
                if event['type'] == 'thread.started':
                    thread_id = event['thread_id']
                    (out/'thread-id.txt').write_text(thread_id)
                    print('Codex thread '+thread_id, flush=True)
                elif event['type'] in ('turn.completed','turn.failed'):
                    print(json.dumps(event), flush=True)
            code = process.wait()
        finally:
            timer.cancel()
            cleanup(out,env)
    if thread_id:
        paths = list(Path('/home/ruihangl/.codex/sessions').glob('2026/10/*/*'+thread_id+'*'))
        if len(paths) != 1:
            raise RuntimeError('Expected one raw Codex session')
        shutil.copy2(paths[0], out/'raw-session.jsonl')
    return {'exit_code':code,'thread_id':thread_id}


DEFAULT_PROFILE = ROOT/'setup/tirx-b200/profiles/provider-neutral-coding.json'


def task_prompt(task='gemm'):
    path = PROMPT if task == 'gemm' else PROMPT.with_name('attention-causal-window.txt')
    return path.read_text().format(size=128, max_turns=48, max_context=131072)

def tool_output(observation):
    """Remove only the MCP envelope; preserve every text byte and error flag."""
    content = observation.get('content')
    if not isinstance(content, list) or not content or any(
            not isinstance(item,dict) or item.get('type') != 'text' or not isinstance(item.get('text'), str)
            for item in content):
        return [{'type':'input_text','text':json.dumps(observation)}]
    blocks = [{'type':'input_text','text':item['text']} for item in content]
    metadata = {k:v for k,v in observation.items() if k != 'content'}
    if metadata:
        blocks.insert(0, {'type':'input_text','text':json.dumps(metadata)})
    return blocks


def direct(out, env, endpoint, prompt, instructions=None, reasoning_effort='low', task='gemm', image=IMAGE):
    err = (out/'stderr.log').open('w')
    process = subprocess.Popen([PYTHON,str(BRIDGE),'--output',str(out/'bridge'),'--image',image,'--task',task],
                               stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,env=env)
    rpc_id = 0

    def rpc(method, params):
        nonlocal rpc_id
        rpc_id += 1
        process.stdin.write(json.dumps({'jsonrpc':'2.0','id':rpc_id,'method':method,'params':params})+'\n')
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise RuntimeError('Tool bridge exited')
        response = json.loads(line)
        if 'error' in response:
            return {'content':[{'type':'text','text':json.dumps(response['error'])}],'isError':True}
        return response['result']

    usage = {'input_tokens':0,'output_tokens':0,'reasoning_tokens':0}
    reason = 'turn_limit'
    history = []
    transport_error = None
    try:
        rpc('initialize', {'protocolVersion':'2024-11-05','capabilities':{},'clientInfo':{'name':'tirx-api-controller','version':'1'}})
        tool_list = rpc('tools/list', {})['tools']
        tools = [{'type':'function','name':t['name'],'description':t['description'],
                  'parameters':t['inputSchema'],'strict':False} for t in tool_list]
        history = [instructions if instructions is not None else json.loads(DEFAULT_PROFILE.read_text()),
                   {'role':'user','content':prompt}]
        for turn in range(1,49):
            request = {'model':'deepseek-flash','reasoning':{'effort':reasoning_effort},'max_output_tokens':32768,
                       'input':history,'tools':tools,'parallel_tool_calls':False,'stream':False}
            req = urllib.request.Request(endpoint+'/responses', data=json.dumps(request).encode(),
                                         headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=650) as response:
                result = json.load(response)
            (out/f'response-{turn:02d}.json').write_text(json.dumps(result,indent=2))
            u = result.get('usage') or {}
            for k in ('input_tokens','output_tokens'):
                usage[k] += u.get(k,0)
            usage['reasoning_tokens'] += u.get('output_tokens_details',{}).get('reasoning_tokens',0)
            print(json.dumps({'turn':turn,'usage':u,'status':result.get('status')}),flush=True)
            if result.get('status') != 'completed':
                reason = 'incomplete_response'
                break  # Never execute a truncated tool call.
            if u.get('input_tokens',0)+u.get('output_tokens',0)>131072:
                reason = 'context_limit'
                break
            history.extend(result['output'])  # Preserve reasoning and exact native call IDs.
            calls = [x for x in result['output'] if x['type']=='function_call']
            if not calls:
                reason = 'model_finished'
                break
            for call in calls:
                try:
                    arguments = json.loads(call['arguments'])
                except json.JSONDecodeError as exc:
                    observation = {'error':'Malformed tool arguments: '+str(exc)}
                else:
                    observation = rpc('tools/call', {'name':call['name'],'arguments':arguments})
                history.append({'type':'function_call_output','call_id':call['call_id'],
                                'output':tool_output(observation)})
                state_file = out/'bridge/bridge-result.json'
                state = json.loads(state_file.read_text()) if state_file.exists() else {}
                if state.get('success') or state.get('budget_exhausted'):
                    reason = 'first_correct' if state.get('success') else 'tool_limit'
                    break
            if reason in ('first_correct','tool_limit'):
                break
    except (OSError, ValueError) as exc:
        # Preserve partial evidence without retrying a potentially billable request.
        reason = 'transport_error'
        transport_error = {'type':type(exc).__name__,'message':str(exc)}
    finally:
        (out/'history.json').write_text(json.dumps(history,indent=2))
        # Snapshot before EOF closes/removes the isolated container.
        cleanup(out,env)
        process.stdin.close()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.terminate(); process.wait(timeout=10)
        err.close()
    return {'exit_code':1 if transport_error else 0,'stop_reason':reason,'usage':usage,
            'transport_error':transport_error}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--controller',choices=['codex','direct'],required=True)
    parser.add_argument('--model',choices=['gpt-6-astra','deepseek-flash'],required=True)
    parser.add_argument('--reasoning-effort',choices=['low','high','max'],default='low',
                        help='Provider reasoning effort; low is the current baseline')
    parser.add_argument('--task',choices=['gemm','attention'],default='gemm')
    parser.add_argument('--image',help='Pinned task image override')
    parser.add_argument('--proxy',default='http://127.0.0.1:8913')
    parser.add_argument('--instructions-json',type=Path,
                        help='One role/content message for the direct controller; task text stays unchanged')
    args = parser.parse_args()
    instructions = json.loads((args.instructions_json or DEFAULT_PROFILE).read_text())
    content = instructions.get('content')
    valid_text = isinstance(content,str) or (isinstance(content,list) and bool(content) and all(
        isinstance(item,dict) and item.get('type') == 'input_text' and isinstance(item.get('text'),str)
        for item in content))
    if set(instructions) != {'role','content'} or instructions['role'] not in ('system','developer','user') or not valid_text:
        parser.error('Instructions must be one role/content text message')
    if args.controller != 'direct' and args.instructions_json:
        parser.error('--instructions-json applies only to direct runs')
    if args.controller == 'direct' and args.model != 'deepseek-flash':
        parser.error('The direct API controller supports deepseek-flash')
    if not os.environ.get('DOCKER_HOST'):
        parser.error('Set DOCKER_HOST to the selected private Docker endpoint')
    if not os.environ.get('TIRX_RL_RUNTIME'):
        parser.error('Source runtime-env.sh: TIRX_RL_RUNTIME holds the kcoral request slots')
    args.output.mkdir(parents=True,exist_ok=False)
    prompt = task_prompt(args.task)+TRANSPORT
    (args.output/'prompt.txt').write_text(prompt)
    env = dict(os.environ)
    env.setdefault('HF_HUB_CACHE', '/raid/user_data/ruihangl/pith-rl-runtime/cache/hf-cache')
    # Real provider credentials must not enter Codex or the task tools.
    env.pop('DPSK_API_KEY',None)
    selected_image = args.image or IMAGES[args.task]
    image = subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',selected_image],env=env,text=True).strip()
    endpoint = args.proxy+'/'+args.output.name
    started = time.monotonic()
    config = {'model':args.model,'controller':args.controller,'image':image,'task':args.task,'reasoning_effort':args.reasoning_effort,
              'max_tool_calls':48,'max_context':131072,'api_max_output_per_request':32768,
              'started_at':datetime.now(timezone.utc).isoformat(),'endpoint':endpoint,
              'training_compatible':False,'prompt_source':str(PROMPT if args.task == 'gemm' else PROMPT.with_name('attention-causal-window.txt')),
              'token_semantics':'Provider reported usage; no sampled IDs or behavior log probabilities'}
    config['evaluate_final_candidate'] = True
    if args.controller == 'direct':
        (args.output/'instructions.json').write_text(json.dumps(instructions,indent=2))
        config.update(tool_result_format='text',
                      instructions_sha256=hashlib.sha256(json.dumps(instructions,sort_keys=True).encode()).hexdigest())
    (args.output/'run-config.json').write_text(json.dumps(config,indent=2))
    for path in (Path(__file__), BRIDGE, ROOT/'setup/tirx-b200/runtime.json'):
        shutil.copy2(path,args.output/path.name)
    result = (codex(args.output,env,args.model,endpoint,prompt,args.reasoning_effort,args.task,image) if args.controller=='codex'
              else direct(args.output,env,endpoint,prompt,instructions,args.reasoning_effort,args.task,image))
    result['elapsed_seconds'] = time.monotonic()-started
    (args.output/'launcher-result.json').write_text(json.dumps(result,indent=2))
    audit_script = Path(__file__).with_name('audit_final_candidates.py')
    shutil.copy2(audit_script,args.output/audit_script.name)
    with (args.output/'terminal-evaluation.log').open('w') as log:
        subprocess.run([PYTHON,str(audit_script),'--run-directory',str(args.output)],
                       env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    terminal = args.output/'terminal-evaluation/result.json'
    if terminal.exists():
        result['terminal_candidate_verified'] = json.loads(terminal.read_text())['status'] == 'correct'
        (args.output/'launcher-result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
