"""One alignment episode: an external coding agent on a TIRx RL task through bridge.py.

The agent CLI runs here; its only tools are the bridge's (the policy's tools under the pinned RL
config: run_command, edit_file when enabled, evaluate, submit), served from a CPU step in the
cluster allocation (serve.sh) over ssh. The agent gets the policy's exact system instructions and
task prompt, as `bridge.py --print-episode` prints them from the staged code and the cluster's RL
config (--episode), on top of its harness's own base prompt; the prompt is followed by TRANSPORT,
which only says where the tools come from.

Budgets: the bridge enforces the RL turn budget (one tool call per turn) and a wall-clock limit.
Codex's and pi's context window is the policy's 32,768 tokens plus the harness's own fixed prompt
overhead, measured once with an empty prompt, and native compaction starts at the policy's 80%
trigger. Claude Code cannot be given a window below its smallest auto-compact window (100k), so
it gets that.

Codex: `codex exec` with its own shell, apps, plugins, web search, skills and sub-agents disabled.
Codex reaches MCP tools only through its `exec` code-mode tool, whose nested apply_patch and
view_image cannot be removed; it runs read-only, and the session is audited for any such call.
pi: `pi --mode json` with only the MCP tools (`--tools mcp__tirx__*`, direct exposure), no context
files, skills or templates; DeepSeek's key is read from the environment by pi's models.json
("$DPSK_API_KEY") and removed from the MCP server's environment. Claude Code: `claude -p` with no
built-in tools (--tools ""), only the tirx server (--strict-mcp-config), no setting sources, slash
commands or session files, an isolated config directory (no user CLAUDE.md, memory, plugins, skills
or hooks; only the credentials are linked) and auto-memory off; the policy's system text is
appended to Claude Code's base prompt. Every agent runs in an empty temporary directory.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time

REMOTE = '/mnt/weka/home/hao.kang/pith-rl/alignment-v9'
SSH = ['ssh', '-o', 'IdentityAgent=none', '-o', 'ServerAliveInterval=30', 'ifm']
CODEX = Path.home() / '.local/bin/codex'
CODEX_HOME = Path.home() / '.local/share/pith-alignment/codex-home'
CLAUDE = Path.home() / '.local/bin/claude'
CLAUDE_HOME = Path.home() / '.local/share/pith-alignment/claude-home'
CLAUDE_MODEL = 'claude-opus-5-5'
CLAUDE_AUTOCOMPACT = 100000  # the smallest window `claude --autocompact` accepts
NODE_BIN = Path.home() / '.local/opt/node-v22.23.5-linux-x64/bin'
PI_BIN = Path.home() / '.local/opt/pi/bin'
CONTEXT = 32768
TRIGGER = .8  # compaction.Checkpoint's trigger fraction
# Harness prompt overhead with an empty user prompt and no MCP tools (measured 2026-11-25).
OVERHEAD = {'codex': 7200, 'pi': 480}
CODEX_DISABLED = ['shell_tool', 'unified_exec', 'apps', 'plugins', 'multi_agent', 'skill_search',
                  'image_generation', 'goals', 'sleep_tool', 'tool_suggest', 'browser_use',
                  'browser_use_external', 'computer_use', 'in_app_browser', 'hooks']
SECRETS = ('DPSK_API_KEY', 'DEEPSEEK_API_KEY', 'OPENAI_API_KEY', 'ANTHROPIC_API_KEY')


def transport(tools):
    names = [t['function']['name'] for t in tools]
    listed = ', '.join(names[:-1]) + ' and ' + names[-1]
    return (f'\nThe {listed} tools are provided by the "tirx" tool server; '
            'their paths refer to that isolated environment, not to your local directory.\n')


def server_command(task, remote_out, port, wall, placement, max_calls=None):
    extra = f' --max-calls {max_calls}' if max_calls else ''
    env = ' '.join(f'{k}={shlex.quote(v)}' for k, v in placement.items() if v)
    return [*SSH, f'ssh ifm-l001 env {env} bash {REMOTE}/repo/setup/tirx-b200/alignment/serve.sh {task} '
                  f'{remote_out} {port} --wall-seconds {wall}{extra}']


def codex_argv(out, agent_root, server, system):
    window = CONTEXT + OVERHEAD['codex']
    argv = [str(CODEX), '--no-daemon', 'exec', '--ignore-user-config', '--ignore-rules', '--skip-git-repo-check',
            '-C', str(agent_root), '--json', '-s', 'read-only',
            '-m', 'gpt-6-astra', '-c', 'model_reasoning_effort="medium"',
            '-c', f'model_context_window={window}',
            '-c', f'model_auto_compact_token_limit={int(TRIGGER * CONTEXT) + OVERHEAD["codex"]}',
            '-c', 'project_doc_max_bytes=0', '-c', 'web_search="disabled"', '-c', 'agents.enabled=false',
            '-c', 'skills.include_instructions=false', '-c', 'skills.bundled.enabled=false',
            '-c', 'suppress_unstable_features_warning=true',
            '-c', 'developer_instructions=' + json.dumps(system)]
    for feature in CODEX_DISABLED:
        argv += ['--disable', feature]
    argv += ['-c', 'mcp_servers.tirx.command=' + json.dumps(server[0]),
             '-c', 'mcp_servers.tirx.args=' + json.dumps(server[1:]),
             '-c', 'mcp_servers.tirx.required=true', '-c', 'mcp_servers.tirx.startup_timeout_sec=1800',
             '-c', 'mcp_servers.tirx.tool_timeout_sec=3700',
             '-c', 'mcp_servers.tirx.default_tools_approval_mode="approve"', '-o', str(out / 'final.txt'), '-']
    return argv


def pi_setup(out, server, system):
    agent = out / 'pi-agent'
    agent.mkdir()
    window = CONTEXT + OVERHEAD['pi']
    (agent / 'models.json').write_text(json.dumps({'providers': {'deepseek': {
        'apiKey': '$DPSK_API_KEY', 'modelOverrides': {'deepseek-flash': {'contextWindow': window}}}}}, indent=2))
    (agent / 'settings.json').write_text(json.dumps({
        'compaction': {'enabled': True, 'reserveTokens': window - int(TRIGGER * CONTEXT) - OVERHEAD['pi'],
                       'keepRecentTokens': 4096},
        'autoEnableCodemode': False}, indent=2))
    (agent / 'mcp.json').write_text(json.dumps({'mcpServers': {'tirx': {
        'command': 'env', 'args': ['-u', 'DPSK_API_KEY', '-u', 'DEEPSEEK_API_KEY', *server],
        'exposure': 'direct', 'timeout': 3700}}}, indent=2))
    (out / 'system-append.txt').write_text(system)
    return agent


def pi_argv(out, prompt):
    return [str(PI_BIN / 'pi'), '--mode', 'json', '--session-dir', str(out / 'pi-sessions'),
            '--no-context-files', '--no-skills', '--no-prompt-templates', '--no-themes', '--offline',
            '--tools', 'mcp__tirx__*', '--provider', 'deepseek', '--model', 'deepseek-flash', '--thinking', 'high',
            '--append-system-prompt', str(out / 'system-append.txt'), prompt]


def claude_argv(out, server, system, tools):
    (out / 'claude-mcp.json').write_text(json.dumps({'mcpServers': {'tirx': {
        'type': 'stdio', 'command': 'env', 'args': ['-u', 'DPSK_API_KEY', '-u', 'DEEPSEEK_API_KEY', *server]}}},
        indent=2))
    allowed = ','.join('mcp__tirx__' + t['function']['name'] for t in tools)
    return [str(CLAUDE), '-p', '--output-format', 'stream-json', '--verbose', '--model', CLAUDE_MODEL,
            '--effort', 'high', '--tools', '', '--strict-mcp-config', '--mcp-config', str(out / 'claude-mcp.json'),
            '--setting-sources', '', '--disable-slash-commands', '--no-session-persistence',
            '--permission-mode', 'dontAsk', '--allowedTools', allowed,
            '--autocompact', str(CLAUDE_AUTOCOMPACT), '--append-system-prompt', system]


def claude_env(env):
    """No variable of an enclosing Claude Code session; an isolated config directory."""
    env = {k: v for k, v in env.items() if not k.startswith('CLAUDE')}
    env.update(CLAUDE_CONFIG_DIR=str(CLAUDE_HOME), CLAUDE_CODE_DISABLE_AUTO_MEMORY='1', ENABLE_TOOL_SEARCH='false',
               MCP_TIMEOUT='1800000', MCP_TOOL_TIMEOUT='3700000')
    return env


def fetch(remote_out, local):
    local.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([*SSH, f'ssh ifm-l001 tar -C {remote_out} -cf - .'], stdout=subprocess.PIPE) as source:
        subprocess.run(['tar', '-C', str(local), '-xf', '-'], stdin=source.stdout, check=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', choices=['codex', 'pi', 'claude'], required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--label', required=True)
    parser.add_argument('--port', type=int, required=True,
                        help='judge tunnel port on the node; give each episode its own, so a closing episode\'s '
                             'tunnel never holds the next one\'s')
    parser.add_argument('--root', type=Path, default=Path('/home/ruihangl/Workspace/pith-rl-analysis/work/alignment-v9'))
    parser.add_argument('--episode', type=Path, required=True,
                        help="the task's tools, instructions and prompt from `bridge.py --print-episode`")
    parser.add_argument('--job', required=True, help='Slurm allocation that hosts the bridge step')
    parser.add_argument('--node', required=True, help='node of the allocation that hosts the bridge step')
    parser.add_argument('--executor', help='executor.json on the cluster (step.sh ALIGN_EXECUTOR)')
    parser.add_argument('--rl-config', help='RL config on the cluster (step.sh ALIGN_RL_CONFIG)')
    parser.add_argument('--wall-seconds', type=int, default=3600)
    parser.add_argument('--max-calls', type=int, help='Diagnostic tool-call budget instead of the RL one')
    args = parser.parse_args()
    out = (args.root / args.label).resolve()
    out.mkdir(parents=True, exist_ok=False)
    agent_root = Path(tempfile.mkdtemp(prefix='tirx-agent-'))
    remote_out = f'{REMOTE}/runs/{args.label}'
    episode = json.loads(args.episode.read_text())
    tools = episode['tools']
    system, prompt = episode['instructions'], episode['prompt'] + transport(tools)
    budget = args.max_calls or int(re.search(r'Budget: (\d+) turns', episode['prompt'])[1])
    (out / 'system.txt').write_text(system)
    (out / 'prompt.txt').write_text(prompt)
    (out / 'tools.json').write_text(json.dumps(tools, indent=2))
    port = args.port
    placement = {'ALIGN_JOB': args.job, 'ALIGN_NODE': args.node, 'ALIGN_EXECUTOR': args.executor,
                 'ALIGN_RL_CONFIG': args.rl_config}
    server = server_command(args.task, remote_out, port, args.wall_seconds, placement, args.max_calls)
    env = {k: v for k, v in os.environ.items() if k not in SECRETS}
    if args.agent == 'claude':
        env = claude_env(env)
        argv, stdin = claude_argv(out, server, system, tools), prompt
    elif args.agent == 'codex':
        env['CODEX_HOME'] = str(CODEX_HOME)
        argv, stdin = codex_argv(out, agent_root, server, system), prompt
    else:
        env['PI_CODING_AGENT_DIR'] = str(pi_setup(out, server, system))
        env['PATH'] = f'{NODE_BIN}:{PI_BIN}:' + env['PATH']
        # The key enters pi's environment from the user's shell profile, never through argv or a file.
        argv = ['bash', '-c', 'eval "$(grep "^export DPSK_API_KEY=" ~/.bashrc)"; exec "$@"', 'pi', *pi_argv(out, prompt)]
        stdin = ''
    if args.agent == 'claude':
        window = {'context_window': f'{CLAUDE_MODEL} native; auto-compact window {CLAUDE_AUTOCOMPACT}'}
    else:
        window = {'context_window': CONTEXT + OVERHEAD[args.agent], 'overhead_estimate': OVERHEAD[args.agent],
                  'compaction_trigger_tokens': int(TRIGGER * CONTEXT) + OVERHEAD[args.agent]}
    config = {'agent': args.agent, 'task': args.task, 'label': args.label, 'remote_output': remote_out,
              'policy_context': CONTEXT, **window, 'max_tool_calls': budget, 'wall_seconds': args.wall_seconds,
              'model': {'codex': 'gpt-6-astra (reasoning medium)',
                        'pi': 'deepseek/deepseek-flash (DeepSeek-V4.1-Flash, thinking high)',
                        'claude': f'{CLAUDE_MODEL} (effort high)'}[args.agent],
              'agent_root': str(agent_root), 'argv': argv, 'mcp_server': server,
              'started_at': datetime.now(timezone.utc).isoformat()}
    (out / 'run-config.json').write_text(json.dumps(config, indent=2))
    started = time.monotonic()
    killed = False
    with (out / 'agent-stdout.jsonl').open('w') as stdout, (out / 'agent-stderr.log').open('w') as stderr:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, text=True, env=env,
                                   cwd=agent_root, start_new_session=True)
        process.stdin.write(stdin)
        process.stdin.close()
        try:
            # Startup (sandbox step), the wall limit and a final evaluation fit in this bound.
            code = process.wait(timeout=args.wall_seconds + 1800)
        except subprocess.TimeoutExpired:
            killed = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                code = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
    elapsed = time.monotonic() - started
    # The bridge finishes its terminal evaluation and archive after the client closes the stream.
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        probe = subprocess.run([*SSH, f'ssh ifm-l001 cat {remote_out}/closed'], capture_output=True, text=True)
        if probe.returncode == 0:
            break
        time.sleep(20)
    fetch(remote_out, out / 'bridge')
    if args.agent == 'codex':
        thread = next((json.loads(l).get('thread_id') for l in (out / 'agent-stdout.jsonl').read_text().splitlines()
                       if '"thread.started"' in l), None)
        if thread:
            for path in CODEX_HOME.glob(f'sessions/*/*/*/*{thread}*.jsonl'):
                shutil.copy2(path, out / 'codex-session.jsonl')
    shutil.rmtree(agent_root, ignore_errors=True)
    result = {'exit_code': code, 'killed_at_wall_limit': killed, 'agent_seconds': round(elapsed, 1)}
    (out / 'launcher-result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'label': args.label, **result}), flush=True)


if __name__ == '__main__':
    main()
