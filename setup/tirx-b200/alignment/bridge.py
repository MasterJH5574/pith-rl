"""MCP stdio server that gives an external coding agent the RL episode's environment.

Codex, pi or Claude Code (any MCP client) gets exactly the tools a Qwen RL episode gets under the
pinned RL config: inference.TOOLS (run_command, evaluate, submit), plus edit_file when the config
sets "edit_tool" (edit_tool.configure lists it after run_command). They run the way generate.py and
core.run_episode run them: an Enroot sandbox from the run's executor (environment.make_environment),
the same empty-workspace bootstrap, edit_tool.edit_file for edits, the timeout note and the command
output line limit for run_command, the 4,096-token observation cap counted with the policy's
tokenizer and chat template, and CheckedEvaluator (CPU gate in a sandbox, then the kcoral B200
judge) with generate.py's busy-retry loop. Each evaluation is shown as core.tool_result shows it,
best candidate included. Every observation is wrapped as the policy sees it,
{"episode_progress": {"turns_remaining": n}, "tool_result": ...}, except that
context_tokens_remaining (and generated_tokens_remaining) are left out: the external agent's
context and generation are not observable here.

The episode stops as the policy's acquisition stops: at the first passing evaluation (then one
fresh recheck of the same bytes), at submit, at the turn budget, or at the wall-clock limit. The
policy's episode continues after its first pass with an optimization segment; this bridge measures
up to the first pass and ends there. Calls after the end return a stop notice and run nothing. At
the end an unevaluated kernel.py is evaluated once (evaluate_final_candidate), and the workspace is
archived.

Nothing here changes the RL harness. Every request, response and delivered observation is
recorded in bridge-events.jsonl; the protocol stream on stdout carries only JSON-RPC.
"""
import argparse
import ast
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

MAX_OBSERVATION_TOKENS = 4096  # generate.py's max_observation_tokens
TRUNCATION_NOTICE = 'Observation truncated: narrow your search or read a smaller line range.'
# core.run_episode's text for a command the sandbox stopped at its time limit.
TIMEOUT_NOTE = ("The command reached the sandbox's per-command time limit and was stopped; the output "
                'shows only what it printed before then.')


def policy_tools():
    """inference.TOOLS, read from its source (importing inference.py would import torch)."""
    tree = ast.parse((REPO / 'examples/tirx_agent/inference.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'TOOLS' for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError('inference.TOOLS not found')


def episode_text(config):
    """(tools, instructions, edit_tool) exactly as generate.py builds them for this config, with
    the compaction notice core.run_episode appends when compaction is on."""
    from examples.tirx_agent import edit_tool as edit
    from examples.tirx_agent.compaction import NOTICE
    profile = json.loads((REPO / 'setup/tirx-b200/profiles/provider-neutral-coding.json').read_text())['content']
    if not isinstance(profile, str):
        profile = '\n'.join(item['text'] for item in profile)
    enabled, tools, instructions = edit.configure(config, policy_tools(), profile)
    if config['compaction']:
        instructions += '\n\n' + NOTICE
    return tools, instructions, enabled


def observation_formatter(tokenizer):
    """explore_b200.observation_formatter(tokenizer, True), with inference.TOOLS as there."""
    marker = 'OBSERVATION_SENTINEL_564957'
    messages = [{'role': 'user', 'content': 'probe'},
                {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'type': 'function', 'function': {'name': 'evaluate', 'arguments': {}}}]},
                {'role': 'tool', 'content': marker}]
    rendered = tokenizer.apply_chat_template(messages, tools=policy_tools(), enable_thinking=True,
                                             tokenize=False, add_generation_prompt=True)
    start = rendered.rfind('<|im_start|>user\n')
    if start < 0 or rendered.count(marker) != 1:
        raise ValueError('Unsupported native tool response template')
    prefix, suffix = ('\n' + rendered[start:]).split(marker)
    return lambda observation: prefix + json.dumps(observation) + suffix


class Episode:
    def __init__(self, output, max_calls, wall_seconds):
        self.output = output
        self.max_calls, self.wall_seconds = max_calls, wall_seconds
        self.started = time.monotonic()
        self.count = 0
        self.candidates = []
        self.best = None  # the fastest passing candidate, as core.run_episode keeps it
        self.drafts = {}
        self.stopped = None  # why the episode ended, once it has
        self.tokenizer = self.format = None

    def record(self, kind, **values):
        event = dict(kind=kind, timestamp=datetime.now(timezone.utc).isoformat(),
                     elapsed_seconds=round(time.monotonic() - self.started, 3), **values)
        with (self.output / 'bridge-events.jsonl').open('a') as stream:
            stream.write(json.dumps(event) + '\n')

    def length(self, observation):
        return len(self.tokenizer.encode(self.format(observation), add_special_tokens=False))

    def cap(self, observation):
        """The delivered text: the observation's JSON, or core.run_episode's truncated excerpt when
        the formatted observation exceeds the cap (counted as the policy counts it)."""
        if self.length(observation) <= MAX_OBSERVATION_TOKENS:
            return json.dumps(observation), False
        content = self.tokenizer.encode(json.dumps(observation), add_special_tokens=False)
        lo, hi, best = 0, min(len(content), MAX_OBSERVATION_TOKENS), None
        while lo <= hi:
            middle = (lo + hi) // 2
            wrapped = {'warning': TRUNCATION_NOTICE, 'excerpt': self.tokenizer.decode(content[:middle])}
            if self.length(wrapped) <= MAX_OBSERVATION_TOKENS:
                best, lo = wrapped, middle + 1
            else:
                hi = middle - 1
        return json.dumps(best), True


async def serve(args, early, pending, tools):
    """The episode after the handshake: `early` holds the handshake's events, `pending` a request
    that arrived before the handshake finished (or None)."""
    from examples.tirx_agent.checked_evaluator import CheckedEvaluator
    from examples.tirx_agent.core import limit_lines, tool_result
    from examples.tirx_agent.edit_tool import ARGUMENTS, edit_file
    from examples.tirx_agent.environment import make_environment, sandbox_runtime
    from examples.tirx_agent.kcoral_evaluator import (BUSY_RETRIES, RETRYABLE_JUDGE_ERRORS,
                                                      EvaluationInfrastructureError, judge_wait_seconds)
    from examples.tirx_agent.task_registry import command_timeout, get_task, require_runnable, task_prompt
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
    task_id = require_runnable(args.task).task_id
    max_calls = args.max_calls or config['episode_turns']
    wall_seconds = args.wall_seconds or config['episode_seconds']
    episode = Episode(output, max_calls, wall_seconds)
    edit_enabled = any(t['function']['name'] == 'edit_file' for t in tools)
    for kind, values in early:
        episode.record(kind, **values)
    judge_url = os.environ.get('TIRX_KCORAL_URL', config['judge_url'])
    _, instructions, _ = episode_text(config)
    (output / 'bridge-manifest.json').write_text(json.dumps({
        'task': args.task, 'task_id': task_id, 'image': image, 'runtime_id': runtime['runtime_id'],
        'config': config, 'judge_url': judge_url, 'max_calls': max_calls, 'wall_seconds': wall_seconds,
        'max_observation_tokens': MAX_OBSERVATION_TOKENS, 'tools': tools, 'instructions': instructions,
        'prompt': task_prompt(args.task, None, config['episode_turns'], config['context_tokens']),
        'command_timeout': command_timeout(args.task), 'sandbox_runtime_id': execution_runtime.get('runtime_id'),
        'host': os.uname().nodename, 'slurm_step': f"{os.environ.get('SLURM_JOB_ID')}.{os.environ.get('SLURM_STEP_ID')}",
        'source_sha256': {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [Path(__file__).resolve(), *sorted((REPO / 'examples/tirx_agent').glob('*.py'))]},
    }, indent=2))
    checked = CheckedEvaluator(output / 'evaluations', image, judge_url, task=args.task,
                               execution_runtime=execution_runtime)

    async def evaluate(source):
        # generate.evaluate: retry a busy or dropped judge within the judge wait window.
        deadline = time.monotonic() + judge_wait_seconds()
        retries = 0
        while True:
            token = BUSY_RETRIES.set(retries)
            try:
                return await checked(source, {'task': args.task, 'task_id': task_id})
            except EvaluationInfrastructureError as error:
                if str(error) not in RETRYABLE_JUDGE_ERRORS or time.monotonic() >= deadline:
                    raise
                retries += 1
                episode.record('judge_retry', retries=retries, error=str(error))
                await asyncio.sleep(5)
            finally:
                BUSY_RETRIES.reset(token)

    async def evaluate_candidate(env, source=None):
        """core.run_episode's evaluate_candidate: evaluate the saved bytes, record the candidate,
        keep the fastest passing one and return the model's tool_result."""
        if source is None:
            try:
                source = await env.artifact()
            except FileNotFoundError:
                return {'error': 'Write /workspace/kernel.py before evaluating.'}
        report = await evaluate(source)
        digest = hashlib.sha256(source.encode()).hexdigest()
        record = {'id': len(episode.candidates) + 1, 'sha256': digest, 'tool_call': episode.count,
                  'elapsed_seconds': round(time.monotonic() - episode.started, 3), 'report': report}
        episode.candidates.append(record)
        (output / 'candidates').mkdir(exist_ok=True)
        (output / 'candidates' / f'{record["id"]:03d}-{digest[:12]}.py').write_text(source)
        (output / 'candidates' / f'{record["id"]:03d}-{digest[:12]}.json').write_text(json.dumps(record, indent=2))
        if report['correct'] and report.get('eligible', True) and (
                episode.best is None or float(report['latency_ms']) < float(episode.best['report']['latency_ms'])):
            episode.best = {**record, 'source': source}
        return tool_result(report, record['id'], episode.best)

    async def record_draft(env):
        try:
            source = await env.artifact()
        except FileNotFoundError:
            return
        digest = hashlib.sha256(source.encode()).hexdigest()
        if digest not in episode.drafts:
            episode.drafts[digest] = {'tool_call': episode.count,
                                      'elapsed_seconds': round(time.monotonic() - episode.started, 3)}
            (output / 'drafts').mkdir(exist_ok=True)
            (output / 'drafts' / f'{digest}.py').write_text(source)

    def malformed():
        # core.run_episode's observation for a turn whose call does not parse as a supplied tool.
        if edit_enabled:
            return {'error': 'Expected run_command(command: str), edit_file(path: str, old_string: str, '
                             'new_string: str), evaluate(), or submit().',
                    'hint': 'Use exactly one supplied native function: run_command(command), edit_file(path, '
                            'old_string, new_string), evaluate(), or submit(). Do not return a code listing or '
                            'multiple calls.'}
        return {'error': 'Expected run_command(command: str), evaluate(), or submit().',
                'hint': 'Use exactly one supplied native function: run_command(command), evaluate(), or submit(). '
                        'Do not return a code listing or multiple calls.'}

    async def call(env, name, arguments):
        if episode.stopped:
            return {'episode_over': episode.stopped,
                    'instruction': 'The controller has ended this episode. Do not call any more tools; stop now.'}, False
        if time.monotonic() - episode.started >= wall_seconds:
            episode.stopped = 'wall_clock'
            return {'episode_over': 'wall_clock',
                    'instruction': 'The episode wall-clock limit was reached. Stop now.'}, False
        if episode.count >= max_calls:
            episode.stopped = 'turn_limit'
            return {'episode_over': 'turn_limit',
                    'instruction': 'The turn budget is exhausted. Stop now.'}, False
        episode.count += 1
        arguments = arguments if isinstance(arguments, dict) else None
        if name == 'submit' and arguments == {}:
            # submit ends the episode without evaluating; the end evaluates newer bytes once.
            episode.stopped = 'submitted'
            return {'episode_over': 'submitted',
                    'instruction': 'Submit ended the episode. Do not call any more tools; stop now.'}, True
        if name == 'evaluate' and arguments == {}:
            observation = await evaluate_candidate(env)
            if episode.best is not None:
                # stop_on_correct: the acquisition ends at the first pass; one fresh recheck.
                episode.stopped = 'first_correct'
                recheck = await evaluate(episode.best['source'])
                (output / 'recheck.json').write_text(json.dumps(recheck, indent=2))
                (output / 'kernel-first-correct.py').write_text(episode.best['source'])
                episode.record('first_correct', tool_call=episode.count, sha256=episode.best['sha256'],
                               recheck_correct=bool(recheck.get('correct') and recheck.get('eligible', True)))
                return {**observation, 'controller': 'The measured episode ends at its first passing evaluation. '
                                                     'Do not call any more tools; stop now.'}, True
            return observation, True
        if name == 'edit_file' and edit_enabled and arguments is not None and set(arguments) == ARGUMENTS \
                and all(isinstance(v, str) for v in arguments.values()):
            observation = await edit_file(env, arguments)
            await record_draft(env)
            return observation, True
        if not (name == 'run_command' and arguments is not None and set(arguments) == {'command'}
                and isinstance(arguments['command'], str) and arguments['command'].strip()):
            return malformed(), True
        command = arguments['command']
        if '\0' in command:
            return {'exit_code': 2, 'timed_out': False, 'truncated': False,
                    'output': 'Command rejected: it contains a NUL byte (\\0), which cannot appear in a shell '
                              'command. Nothing ran.'}, True
        observation = await env.run(command)
        if observation.get('timed_out'):
            observation = {**observation, 'note': TIMEOUT_NOTE}
        if isinstance(observation.get('output'), str):
            observation = {**observation, 'output': limit_lines(observation['output'], config['observation_lines'])}
        await record_draft(env)
        return observation, True

    def summary(terminal=None):
        first = next((c for c in episode.candidates if c['report'].get('correct') and c['report'].get('eligible', True)), None)
        return {'task': args.task, 'task_id': task_id, 'tool_calls': episode.count, 'max_calls': max_calls,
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
                    result = respond(request, tools)
                elif method == 'tools/call':
                    name, arguments = params.get('name'), params.get('arguments') or {}
                    episode.record('tool_start', index=episode.count + 1, name=name, arguments=arguments)
                    observation, counted = await call(await env_task, name, arguments)
                    if episode.tokenizer is None:
                        episode.tokenizer = await tokenizer_task
                        episode.format = observation_formatter(episode.tokenizer)
                    wrapped = ({'episode_progress': {'turns_remaining': max(0, max_calls - episode.count)},
                                'tool_result': observation} if counted else observation)
                    text, truncated = episode.cap(wrapped)
                    episode.record('tool_end', index=episode.count, name=name, observation=wrapped,
                                   delivered=text, truncated=truncated,
                                   observation_tokens=episode.length(json.loads(text)))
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
                    observation = await evaluate_candidate(env, source)
                    terminal = {'candidate_id': observation.get('candidate'), 'status': observation.get('status'),
                                'stage': observation.get('stage')}
        with contextlib.suppress(Exception):
            if env is not None:
                await env.snapshot(output / 'workspace-final.tar')
        await stack.aclose()
        episode.record('closed', summary=summary(terminal))
        (output / 'bridge-result.json').write_text(json.dumps(summary(terminal), indent=2))
        (output / 'closed').write_text(datetime.now(timezone.utc).isoformat() + '\n')


def respond(request, tools):
    """The answer to a handshake request, or None for a request serve() must handle."""
    method, params = request.get('method'), request.get('params') or {}
    if method == 'initialize':
        return {'protocolVersion': params.get('protocolVersion', '2024-11-05'), 'capabilities': {'tools': {}},
                'serverInfo': {'name': 'tirx', 'version': '1'}}
    if method == 'ping':
        return {}
    if method == 'tools/list':
        return {'tools': [{'name': t['function']['name'], 'description': t['function']['description'],
                           'inputSchema': t['function']['parameters']} for t in tools]}
    return None


def handshake(tools):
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
        result = respond(request, tools)
        if result is None:
            return early, line
        print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)
        if request.get('method') == 'tools/list':
            return early, None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--max-calls', type=int, help='Tool-call budget; default the RL episode_turns')
    parser.add_argument('--wall-seconds', type=float, help='Wall-clock limit; default the RL episode_seconds')
    parser.add_argument('--print-episode', action='store_true',
                        help='Print the tools, instructions and prompt this config gives the task, and exit')
    arguments = parser.parse_args()
    rl_config = json.loads(Path(os.environ['TIRX_RL_CONFIG']).read_text())
    episode_tools, episode_instructions, _ = episode_text(rl_config)
    if arguments.print_episode:
        from examples.tirx_agent.task_registry import task_prompt
        print(json.dumps({'tools': episode_tools, 'instructions': episode_instructions,
                          'prompt': task_prompt(arguments.task, None, rl_config['episode_turns'],
                                                rl_config['context_tokens'])}, indent=2))
        sys.exit(0)
    arguments.output.mkdir(parents=True, exist_ok=True)
    asyncio.run(serve(arguments, *handshake(episode_tools), episode_tools))
