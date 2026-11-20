"""MCP transport for a clean coding-agent run against the isolated TIRx environment.

The model gets run_command/evaluate/submit only through this server. No solution
is preloaded. Raw tool events and immutable candidates are saved independently
of Codex's own token-usage/session records.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.tirx_agent.environment import DockerEnvironment
from examples.tirx_agent.explore_b200 import CheckedEvaluator, DEFAULT_IMAGE
from examples.tirx_agent.inference import TOOLS
from examples.tirx_agent.core import bounded_process
from transformers import AutoTokenizer

IMAGE = DEFAULT_IMAGE
TOKENIZER = '/raid/catalyst/models/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a'


async def serve(output, image=IMAGE, max_calls=48, task='gemm'):
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    started = time.monotonic()
    count = 0
    best = None
    completed = False
    evaluator = CheckedEvaluator(output / 'evaluations', image, 'http://127.0.0.1:8901', task=task)
    (output / 'evaluations').mkdir(exist_ok=True)
    (output / 'drafts').mkdir(exist_ok=True)

    def record(kind, **values):
        event = dict(kind=kind, timestamp=datetime.now(timezone.utc).isoformat(),
                     elapsed_seconds=time.monotonic()-started, **values)
        with (output / 'bridge-events.jsonl').open('a') as stream:
            stream.write(json.dumps(event) + '\n')
        return event

    async with DockerEnvironment(image, log_dir=output/'commands', memory='16g',
                                 workspace_size='4g', command_timeout=600) as env:
        bootstrap = await env.run("mkdir -p /workspace/cargo; cp -r /opt/cargo/registry /workspace/cargo/; python - <<'PY'\nimport hashlib, torch\nimport tirx_kernels.gemm.fp16_bf16_gemm as ref\nfrom pathlib import Path\nassert not Path('/workspace/kernel.py').exists()\nprint({'torch':torch.__version__, 'reference_sha256':hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest()})\nPY")
        if bootstrap['exit_code']:
            raise RuntimeError(bootstrap)
        (output/'bootstrap.json').write_text(json.dumps(bootstrap, indent=2))
        record('ready', container=env.name, image=image)
        (output/'ready.json').write_text(json.dumps({'container':env.name, 'image':image}))
        try:
            while True:
                line = await asyncio.to_thread(sys.stdin.readline)
                if not line:
                    break
                request = json.loads(line)
                if 'id' not in request:
                    continue
                method, params = request['method'], request.get('params', {})
                try:
                    if method == 'initialize':
                        result = {'protocolVersion':params['protocolVersion'], 'capabilities':{'tools':{}},
                                  'serverInfo':{'name':'tirx-baseline','version':'4'}}
                    elif method == 'ping':
                        result = {}
                    elif method == 'tools/list':
                        result = {'tools':[{'name':t['function']['name'], 'description':t['function']['description'],
                                            'inputSchema':t['function']['parameters']} for t in TOOLS]}
                    elif method == 'tools/call':
                        exhausted = count >= max_calls
                        if not exhausted and not completed:
                            count += 1
                        name, args = params['name'], params.get('arguments', {})
                        record('tool_start', index=count, name=name, arguments=args)
                        if completed:
                            observation = {'complete':True, 'instruction':'A correct kernel has passed its fresh recheck. Stop now.'}
                        elif exhausted:
                            observation = {'budget_exhausted':True, 'instruction':'The tool-call budget is exhausted. Stop now.'}
                        elif name == 'run_command':
                            observation = await env.run(args['command'])
                        elif name in ('evaluate', 'submit'):
                            try:
                                source = await env.artifact()
                            except FileNotFoundError:
                                observation = {'error':'Write /workspace/kernel.py before evaluating or submitting.'}
                            else:
                                report = await evaluator(source, {'task_id':evaluator.gpu.task_id})
                                observation = {'report':report}
                                if name == 'submit' and not (report.get('correct') and report.get('eligible')):
                                    observation.update(submission_accepted=False,
                                        hint='Submission not accepted. Fix the reported failures and evaluate again while budget remains.')
                                if report.get('correct') and report.get('eligible'):
                                    best = source
                                    (output/'kernel.py').write_text(source)
                                    (output/'first-correct.json').write_text(json.dumps(report,indent=2))
                                    record('correct', index=count, sha256=report['sha256'])
                                    # Stop at the first correct candidate; perform the same fresh recheck
                                    # without spending model tokens on optimization or another prompt.
                                    recheck = await evaluator(best, {'task_id':evaluator.gpu.task_id})
                                    (output/'recheck.json').write_text(json.dumps(recheck,indent=2))
                                    completed = bool(recheck.get('correct') and recheck.get('eligible'))
                                    observation.update(fresh_recheck=recheck, complete=completed,
                                                       instruction='Stop now: first correct kernel is sufficient.' if completed else 'Fresh recheck failed.')
                        else:
                            raise ValueError('Unknown tool: '+name)
                        try:
                            source = await env.artifact()
                        except FileNotFoundError:
                            digest = None
                        else:
                            digest = hashlib.sha256(source.encode()).hexdigest()
                            draft = output/'drafts'/(digest+'.py')
                            if not draft.exists():
                                draft.write_text(source)
                                record('source_written', index=count, sha256=digest)
                            (output/'last_kernel.py').write_text(source)
                        record('tool_end', index=count, name=name, observation=observation, source_sha256=digest)
                        visible = {'episode_progress':{'tool_call':count, 'calls_remaining_in_48_call_comparison':max(0,max_calls-count)},
                                   'tool_result':observation}
                        encoded = tokenizer.encode(json.dumps(visible), add_special_tokens=False)
                        if len(encoded) > 4096:
                            visible = {'warning':'Tool observation truncated at the same 4096-token cap as GPT-OSS; narrow the query.',
                                       'excerpt':tokenizer.decode(encoded[:3950])}
                        result = {'content':[{'type':'text','text':json.dumps(visible)}]}
                        record('delivered', index=count, name=name, result=result)
                        (output/'bridge-result.json').write_text(json.dumps({'success':completed,'tool_calls':count,
                            'budget_exhausted':count>=max_calls, 'max_calls':max_calls},indent=2))
                    elif method in ('resources/list', 'resources/templates/list'):
                        result = {'resources':[]} if method == 'resources/list' else {'resourceTemplates':[]}
                    else:
                        raise ValueError('Unknown MCP method: '+method)
                    response = {'jsonrpc':'2.0','id':request['id'],'result':result}
                except Exception as exc:
                    record('bridge_error', error=repr(exc))
                    response = {'jsonrpc':'2.0','id':request['id'],'error':{'code':-32603,'message':repr(exc)}}
                print(json.dumps(response), flush=True)
        finally:
            # Preserve diagnostic artifacts without copying Cargo/cache trees.
            target = output/'model-artifacts'
            target.mkdir(exist_ok=True)
            for name in ('synccheck-report.json','racecheck-report.json','dump-report.json',
                         'numsim-report.json','kernel.cuda','kernel.ptx'):
                value = await bounded_process(['docker','exec',env.name,'cat','/workspace/'+name],timeout=10,limit=2_000_000)
                if value['exit_code']==0 and not value['truncated']:
                    (target/name).write_text(value['output'])
            record('closed', correct=completed, tool_calls=count)
            (output/'bridge-result.json').write_text(json.dumps({'success':completed,'tool_calls':count},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--image', default=IMAGE)
    parser.add_argument('--task', choices=['gemm','attention'], default='gemm')
    parser.add_argument('--max-calls',type=int,default=48)
    args = parser.parse_args()
    asyncio.run(serve(args.output, args.image, args.max_calls, args.task))
