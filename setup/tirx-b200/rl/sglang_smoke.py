"""Exact-checkpoint SGLang generation gate; no training or weight updates."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--capture-kernel', action='store_true')
    parser.add_argument('--replay-contexts', help='Replay existing contexts through SGLang input logprobs')
    parser.add_argument('--prefix-points', help='Selected exact-prefix next-token numerical diagnostic')
    parser.add_argument('--decode-points', help='Fresh continuations from saved prefixes without radix reuse')
    args = parser.parse_args()
    if sum(bool(x) for x in (args.capture_kernel, args.replay_contexts, args.prefix_points, args.decode_points)) > 1:
        parser.error('Capture and replay must be separate diagnostics')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result = {'status': 'starting', 'stage': 'server_start', 'checkpoint': args.checkpoint,
              'purpose': 'generation, token IDs, finite logprobs and policy-version provenance; no updates'}
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        with socket.socket() as grpc_sock:
            grpc_sock.bind(('127.0.0.1', 0))
            grpc_port = grpc_sock.getsockname()[1]
    # TIRX_SGLANG_PYTHON runs the server from another environment (the PithTrain arm's SGLang).
    server_python = os.environ.get('TIRX_SGLANG_PYTHON', sys.executable)
    result['sglang_python'] = server_python
    result['sglang_version'] = subprocess.run([server_python, '-c', 'import sglang; print(sglang.__version__)'],
        capture_output=True, text=True, check=True).stdout.strip()
    command = [server_python, '-m', 'sglang.launch_server', '--model-path', args.checkpoint,
               '--host', '127.0.0.1', '--port', str(port),
               # Capture under the training engines' recipe (rollout_recipe.py): TP size and graphs.
               '--tp-size', os.environ.get('TIRX_CAPTURE_TP', '1'), '--dtype', 'bfloat16',
               '--context-length', '32768', '--mem-fraction-static', '0.8',
               '--weight-version', 'frozen-checkpoint-smoke']
    if os.environ.get('TIRX_CAPTURE_CUDA_GRAPH') != '1':
        command.append('--disable-cuda-graph')
    if (args.replay_contexts or args.prefix_points or args.decode_points
            or os.environ.get('TIRX_DISABLE_RADIX_CACHE') == '1'):
        command.append('--disable-radix-cache')
    if os.environ.get('TIRX_DETERMINISTIC_INFERENCE') == '1':
        command.append('--enable-deterministic-inference')
    (output / 'server-command.json').write_text(json.dumps(command, indent=2))
    (output / 'result.json').write_text(json.dumps(result, indent=2))

    environment = os.environ.copy()
    # This runtime validates its default HTTP port + 10000 even with gRPC
    # disabled. A high ephemeral HTTP port can therefore fail before startup.
    environment['SGLANG_GRPC_PORT'] = str(grpc_port)
    environment['SGLANG_ENABLE_GRPC'] = '0'
    (output / 'server-ports.json').write_text(json.dumps({
        'http': port, 'grpc': grpc_port, 'grpc_enabled': False}, indent=2) + '\n')

    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data,
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=180 if data else 5) as response:
            raw = response.read()
        return json.loads(raw) if raw and path != '/health' else None

    with (output / 'server.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                   env=environment)
        try:
            deadline = time.monotonic() + 900
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f'SGLang exited during startup: {process.returncode}; see server.log')
                try:
                    request('/health')
                    break
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError('SGLang startup exceeded 900 seconds')
                    time.sleep(2)
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
            ids = tokenizer.apply_chat_template([{'role': 'user', 'content': 'Compute 2 + 3.'}],
                tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True)
            if not isinstance(ids, list) or not ids or any(type(token) is not int for token in ids):
                raise RuntimeError('Chat template must return a nonempty flat list of token IDs')
            payload = {'input_ids': ids, 'return_logprob': True, 'sampling_params':
                       {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'max_new_tokens': 32}}
            result['stage'] = 'generation'
            (output / 'result.json').write_text(json.dumps(result, indent=2))
            response = request('/generate', payload)
            (output / 'generation.json').write_text(json.dumps({'request': payload, 'response': response}, indent=2))
            metadata = response['meta_info']
            tokens = metadata.get('output_token_logprobs', [])
            if not tokens or len(tokens) != metadata['completion_tokens']:
                raise RuntimeError('Missing or misaligned sampled token logprobs')
            for logprob, token, *_ in tokens:
                if not isinstance(token, int) or not 0 <= token < len(tokenizer) or not math.isfinite(logprob):
                    raise RuntimeError('Invalid token ID or nonfinite logprob')
            from examples.tirx_agent.generate import policy_versions
            versions = policy_versions(metadata)
            if versions != {'frozen-checkpoint-smoke'}:
                raise RuntimeError('Generation has an unexpected policy version: ' + repr(versions))
            result.update(status='passed', stage='complete', generated_tokens=len(tokens),
                          weight_versions=sorted(versions), input_tokens=len(ids))
            if args.capture_kernel:
                result.update(status='running', stage='kernel_capture')
                (output / 'result.json').write_text(json.dumps(result, indent=2))
                repo = Path(__file__).resolve().parents[3]
                subprocess.run([str(repo / 'workspace/runtime/controller-venv/bin/python'),
                    str(repo / 'setup/tirx-b200/rl/capture_kernel_replay.py'),
                    '--checkpoint', args.checkpoint, '--output', str(output / 'capture'),
                    '--url', f'http://127.0.0.1:{port}',
                    # TIRX_CAPTURE_SAMPLING_SEED records another diagnostic seed (e.g. after a
                    # deterministic rejected summary on a new runtime); default as before.
                    *(['--sampling-seed', os.environ['TIRX_CAPTURE_SAMPLING_SEED']]
                      if os.environ.get('TIRX_CAPTURE_SAMPLING_SEED') else [])], check=True)
                capture = json.loads((output / 'capture/contexts.json').read_text())
                result.update(status='passed', stage='kernel_capture_complete',
                    capture_infrastructure_error=capture.get('infrastructure_error'),
                    capture_episode_interrupted=capture.get('episode_interrupted', False),
                    capture_diagnostic_cutoff=capture.get('diagnostic_cutoff'))
            if args.replay_contexts:
                from sglang_context_replay import replay_contexts
                result.update(status='running', stage='prefill_replay')
                (output / 'result.json').write_text(json.dumps(result, indent=2))
                comparison = replay_contexts(args.replay_contexts, output, args.checkpoint, request)
                result.update(status=comparison['status'], stage='prefill_replay_complete', contexts=comparison['contexts'])
            if args.prefix_points:
                from sglang_prefix_probe import probe_prefixes
                comparison = probe_prefixes(args.prefix_points, output, args.checkpoint, request)
                result.update(status=comparison['status'], stage='prefix_diagnostic_complete')
            if args.decode_points:
                from sglang_decode_probe import probe_decode
                result.update(status='running', stage='decode_diagnostic')
                (output / 'result.json').write_text(json.dumps(result, indent=2))
                comparison = probe_decode(args.decode_points, output, args.checkpoint, request)
                result.update(status=comparison['status'], stage='decode_diagnostic_complete',
                    diagnostic_action_tokens=sum(c['action_tokens'] for c in comparison['contexts']),
                    contexts=comparison['contexts'])
        except BaseException as error:
            result.update(status='failed', error=repr(error))
            raise
        finally:
            (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


if __name__ == '__main__':
    main()
