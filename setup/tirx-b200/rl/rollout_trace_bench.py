"""Trace-driven rollout benchmark: replay a recorded twenty-episode group against an engine layout.

Each recorded episode becomes one closed-loop client. It sends the episode's recorded generation
requests in order (the exact recorded input_ids, temperature 1, return_logprob, the recorded
number of output tokens forced with ignore_eos) and, between requests, sleeps for the recorded
environment time (tools, CPU gate, judge) scaled by --gap-scale. All episodes start together, as
when every sibling holds a slot. The group finishes when its slowest episode does.

The workload is identical for every engine layout and flag set, so differences in group time and
generation time come from the engines alone. Recorded prompts embed the originally sampled tokens,
so the radix cache can reuse each previous prompt but not the newly sampled reply: a slightly
pessimistic cache hit rate.

Engines are SGLang servers on this step's GPUs (--tp GPUs each, --engines of them). Episode i is
routed to engine i mod engines (sticky, like cache-aware routing). No judge or sandbox is used.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time

import httpx

sys.path.append(str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.inference_records import reconstruct  # noqa: E402


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def load_trace(run, limit_episodes=None):
    """Per episode: initial gap, then (input_ids, output tokens, gap after) per request."""
    episodes = []
    for directory in sorted(Path(run, 'train').glob('group-*-episode-*'), key=lambda p: int(p.name.rsplit('-', 1)[1])):
        start = os.stat(directory / 'manifest.json').st_mtime
        end = os.stat(directory / 'episode.json').st_mtime
        requests = []
        for _, data in reconstruct(directory):
            if 'output' not in data:
                continue
            meta = data['output']['meta_info']
            requests.append({'input_ids': data['request']['input_ids'],
                'output_tokens': meta['completion_tokens'],
                'start': meta['request_received_ts'],
                'end': meta.get('response_sent_to_client_ts') or meta['request_finished_ts']})
        for current, following in zip(requests, requests[1:] + [None]):
            current['gap_after'] = max(0.0, (following['start'] if following else end) - current['end'])
        episodes.append({'episode': directory.name, 'initial_gap': max(0.0, requests[0]['start'] - start),
                         'recorded_wall': end - start, 'requests': requests})
        if limit_episodes and len(episodes) >= limit_episodes:
            break
    return episodes


def start_servers(args, output, servers):
    gpus = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    if args.tp * args.engines > len(gpus):
        raise ValueError(f'{args.engines} x TP{args.tp} needs more than the {len(gpus)} visible GPUs')
    deadline = time.monotonic() + 3600
    # One server at a time: concurrent weight loading of many TP1/TP2 servers exhausts the step's
    # host memory (each process stages its shards), and their default ports can collide.
    for engine in range(args.engines):
        port, grpc_port, nccl_port = free_port(), free_port(), free_port()
        command = [args.sglang_python, '-m', 'sglang.launch_server', '--model-path', args.checkpoint,
            '--host', '127.0.0.1', '--port', str(port), '--tp-size', str(args.tp),
            '--base-gpu-id', str(engine * args.tp), '--dtype', 'bfloat16', '--context-length', '32768',
            '--mem-fraction-static', str(args.mem_fraction), '--weight-version', 'trace-bench',
            '--nccl-port', str(nccl_port),
            '--enable-metrics', '--random-seed', str(1234 + engine), *args.server_arg]
        environment = dict(os.environ, SGLANG_GRPC_PORT=str(grpc_port), SGLANG_ENABLE_GRPC='0')
        log = (output / f'server-{engine}.log').open('w')
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   env=environment)
        server = {'url': f'http://127.0.0.1:{port}', 'process': process, 'command': command}
        servers.append(server)
        (output / 'server-commands.json').write_text(json.dumps([s['command'] for s in servers], indent=1))
        while True:
            if process.poll() is not None:
                log.flush()
                print((output / f'server-{engine}.log').read_text(errors='replace')[-6000:], flush=True)
                raise RuntimeError(f'SGLang server {engine} exited during startup ({process.returncode})')
            try:
                if httpx.get(server['url'] + '/health', timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError('SGLang startup exceeded an hour')
            time.sleep(5)
        print(f'server {engine} ready', flush=True)
    return servers


def stop_servers(servers):
    for server in servers:
        if server['process'].poll() is None:
            os.killpg(server['process'].pid, signal.SIGTERM)
    for server in servers:
        try:
            server['process'].wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(server['process'].pid, signal.SIGKILL)


async def replay(args, episodes, servers):
    origin = time.time()
    records = []

    async def episode_client(index, episode, client):
        url = servers[index % len(servers)]['url'] + '/generate'
        await asyncio.sleep(episode['initial_gap'] * args.gap_scale)
        generation = 0.0
        for number, request in enumerate(episode['requests']):
            payload = {'input_ids': request['input_ids'], 'return_logprob': True,
                'sampling_params': {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1,
                    'max_new_tokens': request['output_tokens'], 'ignore_eos': True}}
            sent = time.time()
            response = await client.post(url, json=payload)
            response.raise_for_status()
            received = time.time()
            meta = response.json()['meta_info']
            forward = meta.get('forward_entry_time') or meta['request_received_ts']
            prefilled = meta.get('prefill_finished_time') or forward
            records.append({'episode': index, 'request': number, 'engine': index % len(servers),
                'sent': sent - origin, 'received': received - origin, 'latency': received - sent,
                'queue': meta.get('queue_time'), 'prefill': prefilled - forward,
                'decode': meta['request_finished_ts'] - prefilled,
                'prompt_tokens': meta['prompt_tokens'], 'cached_tokens': meta.get('cached_tokens') or 0,
                'output_tokens': meta['completion_tokens'], 'recorded_output_tokens': request['output_tokens'],
                'finish': (meta.get('finish_reason') or {}).get('type')})
            generation += received - sent
            await asyncio.sleep(request['gap_after'] * args.gap_scale)
        return {'episode': episode['episode'], 'finish': time.time() - origin, 'generation': generation,
                'environment': args.gap_scale * (episode['initial_gap'] + sum(r['gap_after'] for r in episode['requests'])),
                'requests': len(episode['requests']),
                'output_tokens': sum(r['output_tokens'] for r in episode['requests'])}

    limits = httpx.Limits(max_connections=len(episodes) + 8, max_keepalive_connections=len(episodes) + 8)
    async with httpx.AsyncClient(timeout=httpx.Timeout(3600), limits=limits) as client:
        results = await asyncio.gather(*(episode_client(i, e, client) for i, e in enumerate(episodes)))
    return results, records


def busy(intervals, end):
    points = sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals])
    level, cursor, active, weighted = 0, 0.0, 0.0, 0.0
    for t, delta in points:
        if level:
            active += t - cursor
            weighted += level * (t - cursor)
        cursor, level = t, level + delta
    return {'busy_fraction': active / end, 'mean_in_flight_when_busy': weighted / active if active else 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace-run', required=True, help='Recorded run directory containing train/group-*-episode-*')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tp', type=int, default=1)
    parser.add_argument('--engines', type=int, default=1)
    parser.add_argument('--mem-fraction', type=float, default=0.8)
    parser.add_argument('--gap-scale', type=float, default=1.0)
    parser.add_argument('--limit-episodes', type=int)
    parser.add_argument('--label', default='')
    parser.add_argument('--sglang-python', default=os.environ.get('TIRX_SGLANG_PYTHON', sys.executable))
    parser.add_argument('--server-arg', action='append', default=[],
                        help='Extra SGLang server argument, repeatable (use --server-arg=--flag)')
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    episodes = load_trace(args.trace_run, args.limit_episodes)
    servers = []
    try:
        start_servers(args, output, servers)
        started = time.time()
        results, records = asyncio.run(replay(args, episodes, servers))
        wall = time.time() - started
    finally:
        stop_servers(servers)
    group = max(r['finish'] for r in results)
    engines = []
    for engine in range(args.engines):
        intervals = [(r['sent'], r['received']) for r in records if r['engine'] == engine]
        engines.append(busy(intervals, group))
    decode = [r['output_tokens'] / r['decode'] for r in records if r['decode'] > 0.5]
    summary = {'label': args.label, 'tp': args.tp, 'engines': args.engines, 'server_args': args.server_arg,
        'gap_scale': args.gap_scale, 'episodes': len(results), 'requests': len(records),
        'group_wall': group, 'replay_wall': wall,
        'slowest_episode': max(results, key=lambda r: r['finish'])['episode'],
        'generation_sum': sum(r['generation'] for r in results),
        'generation_median_episode': statistics.median(r['generation'] for r in results),
        'generation_max_episode': max(r['generation'] for r in results),
        'environment_max_episode': max(r['environment'] for r in results),
        'prefill_sum': sum(r['prefill'] for r in records), 'decode_sum': sum(r['decode'] for r in records),
        'queue_sum': sum(r['queue'] or 0 for r in records),
        'prompt_tokens': sum(r['prompt_tokens'] for r in records),
        'cached_tokens': sum(r['cached_tokens'] for r in records),
        'output_tokens': sum(r['output_tokens'] for r in records),
        'recorded_output_tokens': sum(r['recorded_output_tokens'] for r in records),
        'short_requests': sum(r['output_tokens'] != r['recorded_output_tokens'] for r in records),
        'short_finish_reasons': sorted({str(r['finish']) for r in records if r['output_tokens'] != r['recorded_output_tokens']}),
        'median_decode_tok_s_per_request': statistics.median(decode),
        'output_tok_s_aggregate': sum(r['output_tokens'] for r in records) / group,
        'engines_busy': engines}
    (output / 'records.json').write_text(json.dumps({'episodes': results, 'requests': records}))
    (output / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    main()
