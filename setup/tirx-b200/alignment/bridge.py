"""MCP stdio server that gives an external coding agent the RL episode's environment.

Codex or pi (or any MCP client) gets exactly the three tools a Qwen RL episode gets
(inference.TOOLS: run_command, evaluate, submit), executed the way generate.py executes them:
an Enroot sandbox from the validated executor (environment.make_environment), the same
empty-workspace bootstrap, the same command output line limit and 4,096-token observation cap
(counted with the policy's tokenizer), and CheckedEvaluator (CPU gate in a sandbox, then the
kcoral B200 judge) with generate.py's busy-retry loop. Evaluate reports are shown through
core.model_report, as concise_reports does. Each observation carries episode_progress as the
policy sees it, except context_tokens_remaining: the external agent's context is not observable
here, so that field is left out.

The episode stops as an RL acquisition stops: at the first correct, eligible evaluation (then one
fresh recheck of the same bytes), at the tool-call budget, or at the wall-clock limit. Calls
after that return a stop notice and run nothing. At EOF the last saved kernel.py is evaluated
once if it was never evaluated (evaluate_final_candidate), and the workspace is archived.

Nothing here changes the RL harness. Every request, response and delivered observation is
recorded in bridge-events.jsonl; the protocol stream on stdout carries only JSON-RPC.
"""
import argparse
import asyncio
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

# inference.TOOLS, the policy's tool schemas (inference.py imports torch, which this server does not need).
TOOLS = [
    {"type": "function", "function": {"name": "run_command",
     "description": "Execute a shell command in the persistent isolated /workspace environment; inspect and edit files here.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "evaluate",
     "description": "Independently evaluate /workspace/kernel.py for correctness, source eligibility and GPU latency.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "submit",
     "description": "Evaluate the current file. If correct and eligible, finish and freshly recheck the best immutable candidate; otherwise return failure feedback and continue within the remaining budget.",
     "parameters": {"type": "object", "properties": {}}}},
]
MAX_OBSERVATION_TOKENS = 4096
TRUNCATION_NOTICE = "Observation truncated: narrow your search or read a smaller line range."


def check_tools():
    """Fail if the policy's tool schemas changed since this copy was taken."""
    try:
        from examples.tirx_agent.inference import TOOLS as policy_tools
    except ImportError:
        return 'inference.TOOLS not importable here; using the recorded copy'
    if policy_tools != TOOLS:
        raise RuntimeError('inference.TOOLS changed; update the bridge copy')
    return 'inference.TOOLS matches'


class Episode:
    def __init__(self, output, task, task_id, max_calls, wall_seconds, tokenizer):
        self.output, self.task = output, task
        self.max_calls, self.wall_seconds = max_calls, wall_seconds
        self.tokenizer = tokenizer
        self.started = time.monotonic()
        self.count = 0
        self.candidates = []
        self.best = None
        self.drafts = {}
        self.stopped = None  # why the episode ended, once it has
        self.task_id = task_id

    def record(self, kind, **values):
        event = dict(kind=kind, timestamp=datetime.now(timezone.utc).isoformat(),
                     elapsed_seconds=round(time.monotonic() - self.started, 3), **values)
        with (self.output / 'bridge-events.jsonl').open('a') as stream:
            stream.write(json.dumps(event) + '\n')

    def progress(self):
        return {'model_turn': self.count, 'turns_remaining': max(0, self.max_calls - self.count),
                'evaluated_candidates': len(self.candidates), 'has_verified_candidate': self.best is not None}

    def cap(self, observation):
        """The observation text, cut at the policy's observation cap as core.run_episode cuts it."""
        text = json.dumps(observation)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= MAX_OBSERVATION_TOKENS:
            return text, False
        lo, hi, best = 0, MAX_OBSERVATION_TOKENS, None
        while lo <= hi:
            middle = (lo + hi) // 2
            wrapped = json.dumps({'warning': TRUNCATION_NOTICE, 'excerpt': self.tokenizer.decode(ids[:middle])})
            if len(self.tokenizer.encode(wrapped, add_special_tokens=False)) <= MAX_OBSERVATION_TOKENS:
                best, lo = wrapped, middle + 1
            else:
                hi = middle - 1
        return best, True


async def serve(args, early, pending):
    """The episode after the handshake: `early` holds the handshake's events, `pending` a request
    that arrived before the handshake finished (or None)."""
    from examples.tirx_agent.checked_evaluator import CheckedEvaluator
    from examples.tirx_agent.core import limit_lines, model_report
    from examples.tirx_agent.environment import make_environment, sandbox_runtime
    from examples.tirx_agent.kcoral_evaluator import (BUSY_RETRIES, RETRYABLE_JUDGE_ERRORS,
                                                      EvaluationInfrastructureError, judge_wait_seconds)
    from examples.tirx_agent.task_registry import command_timeout, get_task, require_runnable
    output = args.output
    def load_tokenizer():
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(os.environ['TIRX_HF_CHECKPOINT'], local_files_only=True)
    tokenizer_task = asyncio.create_task(asyncio.to_thread(load_tokenizer))
    config = json.loads(Path(os.environ['TIRX_RL_CONFIG']).read_text())
    runtime = json.loads(Path(os.environ['TIRX_TASK_RUNTIME']).read_text())
    if runtime['runtime_id'] != config['runtime_id']:
        raise ValueError('Task runtime changed since the RL configuration was pinned')
    execution_runtime = sandbox_runtime()
    image = runtime['images'][get_task(args.task).sandbox['image']]
    max_calls = args.max_calls or config['acquisition_turns']
    episode = Episode(output, args.task, require_runnable(args.task).task_id, max_calls, args.wall_seconds, None)
    for kind, values in early:
        episode.record(kind, **values)
    judge_url = os.environ.get('TIRX_KCORAL_URL', config['judge_url'])
    (output / 'bridge-manifest.json').write_text(json.dumps({
        'task': args.task, 'task_id': episode.task_id, 'image': image, 'runtime_id': runtime['runtime_id'],
        'judge_url': judge_url, 'max_calls': max_calls, 'wall_seconds': args.wall_seconds,
        'observation_lines': config['observation_lines'], 'max_observation_tokens': MAX_OBSERVATION_TOKENS,
        'tools': TOOLS, 'tool_check': await asyncio.to_thread(check_tools), 'sandbox_runtime_id': execution_runtime.get('runtime_id'),
        'host': os.uname().nodename, 'slurm_step': f"{os.environ.get('SLURM_JOB_ID')}.{os.environ.get('SLURM_STEP_ID')}",
        'source_sha256': {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__).resolve(), *sorted((REPO / 'examples/tirx_agent').glob('*.py'))]},
    }, indent=2))
    checked = CheckedEvaluator(output / 'evaluations', image, judge_url, task=args.task,
                               execution_runtime=execution_runtime)

    async def evaluate(source):
        # generate.evaluate: retry a busy or dropped judge within the judge wait window.
        started = time.monotonic()
        deadline = started + judge_wait_seconds()
        retries = 0
        while True:
            token = BUSY_RETRIES.set(retries)
            try:
                return await checked(source, {'task': args.task, 'task_id': episode.task_id})
            except EvaluationInfrastructureError as error:
                if str(error) not in RETRYABLE_JUDGE_ERRORS or time.monotonic() >= deadline:
                    raise
                retries += 1
                episode.record('judge_retry', retries=retries, error=str(error))
                await asyncio.sleep(5)
            finally:
                BUSY_RETRIES.reset(token)

    async def checkpoint(env, source=None):
        """core.run_episode's checkpoint: evaluate the saved bytes and keep the best verified."""
        if source is None:
            try:
                source = await env.artifact()
            except FileNotFoundError:
                return {'error': 'Write /workspace/kernel.py before evaluating or submitting.'}
        report = await evaluate(source)
        digest = hashlib.sha256(source.encode()).hexdigest()
        record = {'id': len(episode.candidates) + 1, 'sha256': digest, 'tool_call': episode.count,
                  'elapsed_seconds': round(time.monotonic() - episode.started, 3), 'report': report}
        episode.candidates.append(record)
        (output / 'candidates').mkdir(exist_ok=True)
        (output / 'candidates' / f'{record["id"]:03d}-{digest[:12]}.py').write_text(source)
        (output / 'candidates' / f'{record["id"]:03d}-{digest[:12]}.json').write_text(json.dumps(record, indent=2))
        if report['correct'] and report.get('eligible', True) and episode.best is None:
            episode.best = {**record, 'source': source}
        return {'candidate_id': record['id'], 'report': report,
                'best_candidate_id': episode.best['id'] if episode.best else None}

    async def call(env, name, arguments):
        if episode.stopped:
            return {'episode_over': episode.stopped,
                    'instruction': 'The controller has ended this episode. Do not call any more tools; stop now.'}, False
        if time.monotonic() - episode.started >= args.wall_seconds:
            episode.stopped = 'wall_clock'
            return {'episode_over': 'wall_clock',
                    'instruction': 'The episode wall-clock limit was reached. Stop now.'}, False
        if episode.count >= max_calls:
            episode.stopped = 'turn_limit'
            return {'episode_over': 'turn_limit',
                    'instruction': 'The turn budget is exhausted. Stop now.'}, False
        episode.count += 1
        if name in ('evaluate', 'submit'):
            observation = await checkpoint(env)
            if isinstance(observation.get('report'), dict):
                observation = {**observation, 'report': model_report(observation['report'])}
            if episode.best is not None:
                # stop_on_correct: the policy's episode ends here; one fresh recheck of the same bytes.
                episode.stopped = 'first_correct'
                recheck = await evaluate(episode.best['source'])
                (output / 'recheck.json').write_text(json.dumps(recheck, indent=2))
                (output / 'kernel-first-correct.py').write_text(episode.best['source'])
                episode.record('first_correct', tool_call=episode.count, sha256=episode.best['sha256'],
                               recheck_correct=bool(recheck.get('correct') and recheck.get('eligible', True)))
                observation['controller'] = ('First correct eligible kernel. The controller ended this episode '
                                             'and rechecks it; stop now.')
            elif name == 'submit':
                observation['submission_accepted'] = False
                observation['hint'] = ('Submission not accepted. Fix the reported errors and evaluate again. '
                                       'The episode continues while turn/context budget remains.')
            return observation, True
        if name != 'run_command':
            return {'error': f'Unknown tool {name}',
                    'hint': 'Use exactly one supplied native function: run_command(command), evaluate(), or submit().'}, True
        command = arguments.get('command') if isinstance(arguments, dict) else None
        if not isinstance(command, str):
            return {'error': 'run_command requires a string command argument',
                    'hint': 'Use exactly one supplied native function: run_command(command), evaluate(), or submit().'}, True
        if '\0' in command:
            return {'exit_code': 2, 'timed_out': False, 'truncated': False,
                    'output': 'Command rejected: it contains a NUL byte (\\0), which cannot appear in a shell '
                              'command. Nothing ran.'}, True
        observation = await env.run(command)
        if isinstance(observation.get('output'), str):
            observation = {**observation, 'output': limit_lines(observation['output'], config['observation_lines'])}
        try:
            source = await env.artifact()
        except FileNotFoundError:
            pass
        else:
            digest = hashlib.sha256(source.encode()).hexdigest()
            if digest not in episode.drafts:
                episode.drafts[digest] = {'tool_call': episode.count,
                                          'elapsed_seconds': round(time.monotonic() - episode.started, 3)}
                (output / 'drafts').mkdir(exist_ok=True)
                (output / 'drafts' / f'{digest}.py').write_text(source)
        return observation, True

    def summary(terminal=None):
        first = next((c for c in episode.candidates if c['report'].get('correct') and c['report'].get('eligible', True)), None)
        return {'task': args.task, 'task_id': episode.task_id, 'tool_calls': episode.count, 'max_calls': max_calls,
                'stopped': episode.stopped, 'success': first is not None,
                'first_correct': ({'candidate_id': first['id'], 'tool_call': first['tool_call'],
                                   'elapsed_seconds': first['elapsed_seconds'],
                                   'latency_ms': first['report'].get('latency_ms')} if first else None),
                'evaluations': [{'id': c['id'], 'tool_call': c['tool_call'], 'correct': c['report'].get('correct'),
                                 'eligible': c['report'].get('eligible'), 'failure_kind': c['report'].get('failure_kind'),
                                 'stage': c['report'].get('stage')} for c in episode.candidates],
                'drafts': len(episode.drafts), 'terminal_evaluation': terminal,
                'elapsed_seconds': round(time.monotonic() - episode.started, 3)}

    stack = contextlib.AsyncExitStack()

    async def start():
        """The episode sandbox, started while the client connects (MCP clients time out a slow
        initialize). The first tool call waits for it."""
        env = await stack.enter_async_context(make_environment(
            image, task=args.task, runtime=execution_runtime, log_dir=output / 'commands',
            memory='16g', workspace_size='4g', command_timeout=command_timeout(args.task)))
        bootstrap = await env.run('mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && '
                                  'test -x /usr/local/bin/apply_patch && test ! -e /workspace/kernel.py')
        if bootstrap['exit_code'] or bootstrap['timed_out']:
            raise RuntimeError('Empty-workspace bootstrap failed: ' + str(bootstrap))
        episode.started = time.monotonic()  # the episode clock starts with an empty, ready workspace
        episode.record('ready', host=os.uname().nodename)
        return env

    env_task = asyncio.create_task(start())
    terminal = None
    try:
        while True:
            line, pending = (pending, None) if pending else (await asyncio.to_thread(sys.stdin.readline), None)
            if not line:
                break
            try:
                request = json.loads(line)
            except ValueError:
                episode.record('unparsed_input', line=line[:2000])
                continue
            episode.record('request', request=request)
            if 'id' not in request:
                continue
            method, params = request.get('method'), request.get('params') or {}
            try:
                if method in ('initialize', 'ping', 'tools/list'):
                    result = respond(request)
                elif method == 'tools/call':
                    name, arguments = params.get('name'), params.get('arguments') or {}
                    episode.record('tool_start', index=episode.count + 1, name=name, arguments=arguments)
                    observation, counted = await call(await env_task, name, arguments)
                    tokenizer = episode.tokenizer = episode.tokenizer or await tokenizer_task
                    wrapped = {'episode_progress': episode.progress(), 'tool_result': observation} if counted else observation
                    text, truncated = episode.cap(wrapped)
                    episode.record('tool_end', index=episode.count, name=name, observation=wrapped,
                                   delivered=text, truncated=truncated,
                                   observation_tokens=len(tokenizer.encode(text, add_special_tokens=False)))
                    result = {'content': [{'type': 'text', 'text': text}]}
                    (output / 'bridge-result.json').write_text(json.dumps(summary(), indent=2))
                elif method in ('resources/list', 'resources/templates/list', 'prompts/list'):
                    result = {{'resources/list': 'resources', 'resources/templates/list': 'resourceTemplates',
                               'prompts/list': 'prompts'}[method]: []}
                else:
                    raise ValueError('Unknown MCP method: ' + str(method))
                response = {'jsonrpc': '2.0', 'id': request['id'], 'result': result}
            except Exception as error:  # infrastructure faults end the episode with evidence
                episode.record('bridge_error', error=repr(error))
                response = {'jsonrpc': '2.0', 'id': request['id'], 'error': {'code': -32603, 'message': repr(error)}}
                if not isinstance(error, ValueError):
                    episode.stopped = episode.stopped or 'infrastructure_error'
            try:
                print(json.dumps(response), flush=True)
            except OSError as error:  # the client's end of the stream is gone
                episode.record('stdout_closed', error=repr(error))
                break
    finally:
        env = None
        with contextlib.suppress(BaseException):
            env = await env_task
        with contextlib.suppress(Exception):
            if env is not None and episode.best is None and episode.stopped != 'infrastructure_error':
                try:
                    source = await env.artifact()
                except FileNotFoundError:
                    source = None
                if source is not None and hashlib.sha256(source.encode()).hexdigest() not in {
                        c['sha256'] for c in episode.candidates}:
                    observation = await checkpoint(env, source)
                    terminal = {'candidate_id': observation.get('candidate_id'),
                                'correct': observation['report'].get('correct'),
                                'eligible': observation['report'].get('eligible'),
                                'failure_kind': observation['report'].get('failure_kind')}
        with contextlib.suppress(Exception):
            if env is not None:
                await env.snapshot(output / 'workspace-final.tar')
        await stack.aclose()
        episode.record('closed', summary=summary(terminal))
        (output / 'bridge-result.json').write_text(json.dumps(summary(terminal), indent=2))
        (output / 'closed').write_text(datetime.now(timezone.utc).isoformat() + '\n')


def respond(request):
    """The answer to a handshake request, or None for a request serve() must handle."""
    method, params = request.get('method'), request.get('params') or {}
    if method == 'initialize':
        return {'protocolVersion': params.get('protocolVersion', '2024-11-05'), 'capabilities': {'tools': {}},
                'serverInfo': {'name': 'tirx', 'version': '1'}}
    if method == 'ping':
        return {}
    if method == 'tools/list':
        return {'tools': [{'name': t['function']['name'], 'description': t['function']['description'],
                           'inputSchema': t['function']['parameters']} for t in TOOLS]}
    return None


def handshake():
    """Answer initialize and tools/list at once, before the slow imports and the sandbox: some
    clients (pi) wait only seconds for a server's tools. Returns the handshake's events and the
    first request it could not answer (None at the end of tools/list or of input)."""
    early = []
    while True:
        line = sys.stdin.readline()
        if not line:
            return early, None
        request = json.loads(line)
        early.append(('request', {'request': request, 'during_handshake': True}))
        if 'id' not in request:
            continue
        result = respond(request)
        if result is None:
            return early, line
        print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)
        if request.get('method') == 'tools/list':
            return early, None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--max-calls', type=int, help='Tool-call budget; default the RL acquisition_turns')
    parser.add_argument('--wall-seconds', type=float, default=5400)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    asyncio.run(serve(arguments, *handshake()))
