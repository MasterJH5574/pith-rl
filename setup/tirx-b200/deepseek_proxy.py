"""Local, recorded Responses proxy with a conservative study-wide USD cap.

Authentication stays in this process. Logs never contain request headers. Pending
or interrupted requests retain their worst-case reservation, so uncertainty does
not create more spending authority. API traces are evaluation data, not RL logps.
"""
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shlex
import threading
import urllib.request
import urllib.error


def load_key():
    key = os.environ.get('DPSK_API_KEY')
    if not key:
        for line in Path('/home/ruihangl/.zshrc').read_text().splitlines():
            if re.match(r'^\s*(?:export\s+)?DPSK_API_KEY=', line):
                words = shlex.split(line.strip(), comments=True)
                key = next(w.split('=', 1)[1] for w in words if w.startswith('DPSK_API_KEY='))
    if not key or '$' in key:
        raise RuntimeError('DPSK_API_KEY is unavailable as a literal environment value')
    return key


def now():
    return datetime.now(timezone.utc).isoformat()


def usage_cost(usage):
    # Peak pricing, with ALL input charged as a cache miss, is an upper bound.
    return (usage['input_tokens'] * 0.30 + usage['output_tokens'] * 1.20) / 1_000_000


def serve(output, port, cap, max_generated_per_run=None):
    output.mkdir(parents=True, exist_ok=True)
    key = load_key()
    ledger_path = output / 'ledger.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    lock = threading.Lock()

    def save():
        temporary = ledger_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(ledger, indent=2))
        temporary.replace(ledger_path)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def reject(self, status, message):
            body = json.dumps({'error': {'message': message, 'type': 'study_proxy'}}).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != '/health':
                return self.reject(404, 'Unknown endpoint')
            with lock:
                body = json.dumps({'cap_usd': cap, 'reserved_or_peak_cost_usd': sum(x['charged_upper_usd'] for x in ledger),
                                   'requests': len(ledger)}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            match = re.fullmatch(r'/([a-zA-Z0-9_-]+)/responses', self.path)
            if not match:
                return self.reject(404, 'Only tagged Responses requests are enabled')
            payload = self.rfile.read(int(self.headers.get('Content-Length', '0')))
            if key.encode() in payload:
                return self.reject(400, 'Credential detected in request body; not recorded')
            request = json.loads(payload)
            if request.get('model') != 'deepseek-flash':
                return self.reject(400, 'Only the authorized deepseek-flash model is enabled')
            # Fixed across both controllers. Context setting is 131072 in clients;
            # reserve using the provider's entire 1M window for a hard money cap.
            request['max_output_tokens'] = min(request.get('max_output_tokens') or 32768, 32768)
            request['store'] = False
            with lock:
                if max_generated_per_run is not None:
                    spent = sum((x.get('usage') or {}).get('output_tokens', x.get('output_token_reservation', 0))
                                for x in ledger if x['run'] == match[1])
                    if spent >= max_generated_per_run:
                        return self.reject(429, 'Run generated-token budget exhausted; no upstream request was sent')
                    request['max_output_tokens'] = min(request['max_output_tokens'], max_generated_per_run-spent)
                reservation = (1048576 * .30 + request['max_output_tokens'] * 1.20) / 1_000_000
                if sum(x['charged_upper_usd'] for x in ledger) + reservation > cap:
                    return self.reject(402, 'Study USD cap reached; no upstream request was sent')
                index = len(ledger) + 1
                entry = {'index': index, 'run': match[1], 'started_at': now(),
                         'output_token_reservation': request['max_output_tokens'],
                         'charged_upper_usd': reservation, 'state': 'reserved'}
                ledger.append(entry)
                save()
            prefix = output / f'{index:04d}-{match[1]}'
            prefix.with_suffix('.request.json').write_text(json.dumps(request, indent=2))
            response_obj = None
            error = None
            try:
                upstream = urllib.request.Request('https://api.deepseek.com/responses',
                    data=json.dumps(request).encode(), headers={'Authorization': 'Bearer ' + key,
                    'Content-Type': 'application/json'})
                with urllib.request.urlopen(upstream, timeout=600) as response:
                    self.send_response(response.status)
                    self.send_header('Content-Type', response.headers.get('Content-Type', 'application/json'))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection = True
                    if request.get('stream'):
                        with prefix.with_suffix('.sse').open('wb') as archive:
                            for line in response:
                                archive.write(line)
                                archive.flush()
                                if line.startswith(b'data: '):
                                    try:
                                        event = json.loads(line[6:])
                                        if event.get('type') in ('response.completed', 'response.incomplete', 'response.failed'):
                                            response_obj = event.get('response')
                                    except json.JSONDecodeError:
                                        pass
                                try:
                                    self.wfile.write(line)
                                    self.wfile.flush()
                                except (BrokenPipeError, ConnectionResetError):
                                    # Drain the billable response for accurate usage, even if the client exits.
                                    pass
                    else:
                        body = response.read()
                        response_obj = json.loads(body)
                        self.wfile.write(body)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors='replace').replace(key, '[REDACTED]')
                error = {'http_status': exc.code, 'body': body}
                try:
                    self.reject(exc.code, body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            except Exception as exc:
                error = {'type': type(exc).__name__, 'message': str(exc).replace(key, '[REDACTED]')}
            finally:
                if response_obj:
                    prefix.with_suffix('.response.json').write_text(json.dumps(response_obj, indent=2))
                if error:
                    prefix.with_suffix('.error.json').write_text(json.dumps(error, indent=2))
                with lock:
                    usage = (response_obj or {}).get('usage')
                    entry.update(finished_at=now(), state='usage_recorded' if usage else 'unknown_cost_reserved',
                                 response_id=(response_obj or {}).get('id'), usage=usage, error=error)
                    if usage and 'input_tokens' in usage and 'output_tokens' in usage:
                        entry['charged_upper_usd'] = usage_cost(usage)
                    save()

    print(json.dumps({'listening': f'http://127.0.0.1:{port}', 'cap_usd': cap}), flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8912)
    parser.add_argument('--cap-usd', type=float, default=10)
    parser.add_argument('--max-generated-per-run', type=int)
    args = parser.parse_args()
    serve(args.output, args.port, args.cap_usd, args.max_generated_per_run)
