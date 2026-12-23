"""Tests for with_kcoral_tunnel.sh's reconnecting tunnel.

The stub tests put a fake `ssh` and `uv` on PATH: the fake ssh records its route, checks the
safety options, binds the forward port and answers /health there as the judge would, then exits
after a lifetime or when a fail file exists. The sshd test (TIRX_TUNNEL_SSHD_TEST=1) runs the real
ssh against unprivileged sshd servers on this host, with a fake judge on 127.0.0.1:8901, and drops,
stalls and moves the route while a client polls /health; it takes a few minutes.

    python3 test_with_kcoral_tunnel.py
"""

import getpass
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import urllib.request

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / 'with_kcoral_tunnel.sh'
RELEASE = json.loads((HERE / 'release.json').read_text())
HEALTH = {'status': 'ok', 'instance_id': 'fake', 'target': {'arch': 'sm_100a'},
          'versions': {'tvm_tirx': RELEASE['compiler'], 'tvm_ffi': '0.1.16'}}

JUDGE = '''
import http.server, json, os, socketserver, sys
HEALTH = json.loads(os.environ['FAKE_HEALTH'])
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(HEALTH).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
def serve(port):
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    return socketserver.ThreadingTCPServer(('127.0.0.1', port), Handler)
if __name__ == '__main__':
    serve(int(sys.argv[1])).serve_forever()
'''

# Exits 99 when a safety option is missing, 255 (as ssh does) on a forward or connection failure.
STUB_SSH = '''#!/usr/bin/env python3
import json, os, signal, sys, threading, time
sys.path.insert(0, os.environ['STUB_DIR'])
import judge
args = sys.argv[1:]
options = {args[i + 1] for i, a in enumerate(args) if a == '-o'}
required = {'BatchMode=yes', 'StrictHostKeyChecking=yes', 'ExitOnForwardFailure=yes',
            'ServerAliveInterval=10', 'ServerAliveCountMax=3', 'ControlMaster=no', 'ControlPath=none'}
catalyst = {'IdentitiesOnly=yes', 'HostKeyAlias=catalyst-fleet1.cs.cmu.edu',
            'UserKnownHostsFile=' + os.environ['TIRX_KCORAL_KNOWN_HOSTS']}
if not required <= options or args[0] != '-NT':
    sys.exit(99)
if '@' in args[-1]:
    # Catalyst (direct or through a relay): the dedicated forwarding key and pinned host key.
    if not catalyst <= options or args[args.index('-i') + 1] != os.environ['TIRX_KCORAL_KEY']:
        sys.exit(99)
elif '-i' in args or options & catalyst:
    # A login node: the cluster user's own key and known_hosts, never the Catalyst key.
    sys.exit(99)
port = args[args.index('-p') + 1]
local = args[args.index('-L') + 1]
host = args[-1]
with open(os.environ['STUB_SSH_LOG'], 'a') as log:
    log.write(json.dumps({'pid': os.getpid(), 'host': host, 'port': port, 'forward': local, 'at': time.time()}) + '\\n')
if os.path.exists(os.environ['STUB_SSH_FAIL']):
    sys.exit(255)
try:
    server = judge.serve(int(local.split(':')[1]))
except OSError:
    sys.exit(255)
signal.signal(signal.SIGTERM, lambda *_: os._exit(143))
threading.Thread(target=server.serve_forever, daemon=True).start()
time.sleep(float(os.environ.get('STUB_SSH_LIFETIME', '3600')))
os._exit(255)
'''

STUB_UV = '''#!/bin/sh
while [ "$1" != python ]; do shift; done
shift
exec /usr/bin/python3 "$@"
'''

# The wrapped command: polls /health every 0.2 s until the stop file exists; writes the longest gap.
POLLER = '''
import json, os, sys, time, urllib.request
url, out, stop = os.environ['TIRX_KCORAL_URL'] + '/health', sys.argv[1], sys.argv[2]
ok = fail = 0; last_ok = time.time(); gap = 0.0; gaps = []
while not os.path.exists(stop):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            json.load(r)
        if time.time() - last_ok > 1:
            gaps.append(round(time.time() - last_ok, 1))
        ok += 1; last_ok = time.time()
    except Exception:
        fail += 1
    gap = max(gap, time.time() - last_ok)
    with open(out + '.tmp', 'w') as f:
        json.dump({'ok': ok, 'fail': fail, 'max_gap': round(gap, 1), 'gaps': gaps, 'last_ok': last_ok}, f)
    os.replace(out + '.tmp', out)
    time.sleep(0.2)
'''


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def port_open(port):
    with socket.socket() as s:
        return s.connect_ex(('127.0.0.1', port)) == 0


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie is gone for our purposes
        return Path(f'/proc/{pid}/stat').read_text().split(') ')[1][0] != 'Z'
    except (FileNotFoundError, IndexError):
        return False


def leftovers(marker, fixtures=('judge.py', 'sshd -D')):
    """Processes of ours (other than this test and its fixtures) whose command line names the test directory."""
    found = []
    for proc in Path('/proc').iterdir():
        if proc.name.isdigit() and int(proc.name) != os.getpid():
            try:
                cmdline = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
            except OSError:
                continue
            if marker in cmdline and not any(f in cmdline for f in fixtures) and alive(int(proc.name)):
                found.append(f'{proc.name}: {cmdline}')
    return found


def wait_for(predicate, timeout, step=0.2):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


class TunnelTestBase(unittest.TestCase):
    min_delay, max_delay = 1, 4

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix='kcoral-tunnel-test-'))
        self.bin = self.dir / 'bin'
        self.bin.mkdir()
        (self.dir / 'judge.py').write_text(JUDGE)
        (self.dir / 'poller.py').write_text(POLLER)
        uv = self.bin / 'uv'
        uv.write_text(STUB_UV)
        uv.chmod(0o755)
        self.route = self.dir / 'judge-route'
        self.port = free_port()
        self.env = {**os.environ, 'PATH': f'{self.bin}:{os.environ["PATH"]}', 'STUB_DIR': str(self.dir),
                    'FAKE_HEALTH': json.dumps(HEALTH), 'TIRX_KCORAL_KEY': str(self.dir / 'key'),
                    'TIRX_KCORAL_KNOWN_HOSTS': str(self.dir / 'known_hosts'),
                    'TIRX_KCORAL_PORT': str(self.port), 'TIRX_KCORAL_ROUTE_FILE': str(self.route),
                    'TIRX_KCORAL_RECONNECT_MIN_SECONDS': str(self.min_delay),
                    'TIRX_KCORAL_RECONNECT_MAX_SECONDS': str(self.max_delay)}
        self.procs = []

    def tearDown(self):
        for proc in self.procs:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
        shutil.rmtree(self.dir, ignore_errors=True)

    def start(self, *command):
        stderr = open(self.dir / 'wrapper.err', 'w')
        proc = subprocess.Popen(['bash', str(SCRIPT), *command], env=self.env, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, start_new_session=True)
        self.procs.append(proc)
        return proc

    def start_poller(self):
        self.status, self.stop = self.dir / 'status.json', self.dir / 'stop'
        return self.start(sys.executable, str(self.dir / 'poller.py'), str(self.status), str(self.stop))

    def poll_status(self):
        try:
            return json.loads(self.status.read_text())
        except (OSError, ValueError):
            return {'ok': 0, 'fail': 0, 'max_gap': 0, 'gaps': [], 'last_ok': 0}

    def healthy_after(self, since, timeout):
        return wait_for(lambda: self.poll_status()['last_ok'] > since, timeout)

    def finish(self, proc, timeout=15):
        self.stop.touch()
        proc.wait(timeout=timeout)
        return proc.returncode, (self.dir / 'wrapper.err').read_text()

    def assert_clean(self):
        self.assertTrue(wait_for(lambda: not leftovers(str(self.dir)), 5), leftovers(str(self.dir)))
        self.assertFalse(port_open(self.port))


class StubTunnelTests(TunnelTestBase):
    def setUp(self):
        super().setUp()
        ssh = self.bin / 'ssh'
        ssh.write_text(STUB_SSH)
        ssh.chmod(0o755)
        self.log, self.fail_file = self.dir / 'ssh.log', self.dir / 'fail'
        self.env.update(STUB_SSH_LOG=str(self.log), STUB_SSH_FAIL=str(self.fail_file))

    def connections(self):
        try:
            return [json.loads(line) for line in self.log.read_text().splitlines()]
        except OSError:
            return []

    def test_runs_the_command_and_cleans_up(self):
        self.route.write_text('10.0.0.1 22222\n')
        proc = self.start('bash', '-c', 'echo "url=$TIRX_KCORAL_URL"; exit 7')
        out, _ = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 7)
        self.assertIn(f'url=http://127.0.0.1:{self.port}', out)
        self.assertEqual([(c['host'], c['port']) for c in self.connections()], [('ruihangl@10.0.0.1', '22222')])
        self.assertEqual(self.connections()[0]['forward'], f'127.0.0.1:{self.port}:127.0.0.1:8901')
        self.assert_clean()

    def test_route_without_trailing_newline_and_direct_fallback(self):
        self.route.write_text('relay.example 2022')
        proc = self.start('true')
        proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 0)
        self.route.unlink()
        proc = self.start('true')
        proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual([(c['host'], c['port']) for c in self.connections()],
                         [('ruihangl@relay.example', '2022'), ('ruihangl@catalyst-fleet1.cs.cmu.edu', '22')])
        self.assert_clean()

    def test_login_node_route(self):
        self.route.write_text('login login-node-1 28901\n')
        proc = self.start('bash', '-c', 'echo "url=$TIRX_KCORAL_URL"')
        out, _ = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 0)
        self.assertIn(f'url=http://127.0.0.1:{self.port}', out)
        self.assertEqual([(c['host'], c['port']) for c in self.connections()], [('login-node-1', '22')])
        self.assertEqual(self.connections()[0]['forward'], f'127.0.0.1:{self.port}:127.0.0.1:28901')
        err = (self.dir / 'wrapper.err').read_text()
        self.assertIn('connecting to the judge through login node login-node-1 (judge port 28901)', err)
        self.assert_clean()

    def test_malformed_login_route_is_retried(self):
        self.route.write_text('login login-node-1\n')
        proc = self.start_poller()
        time.sleep(2)
        self.assertEqual(self.connections(), [])
        self.route.write_text('login login-node-1 28901\n')
        self.assertTrue(wait_for(lambda: len(self.connections()) >= 1, 15))
        code, err = self.finish(proc)
        self.assertEqual(code, 0, err)
        self.assertIn('is malformed', err)
        self.assert_clean()

    def test_reconnects_after_the_tunnel_exits_and_rereads_the_route(self):
        self.route.write_text('relay-a 1111\n')
        self.env['STUB_SSH_LIFETIME'] = '2'
        proc = self.start_poller()
        self.assertTrue(wait_for(lambda: len(self.connections()) >= 3, 20))
        self.route.write_text('relay-b 2222\n')
        self.assertTrue(wait_for(lambda: self.connections()[-1]['host'] == 'ruihangl@relay-b', 10))
        moved = time.time()
        self.assertTrue(self.healthy_after(moved, 10))
        code, err = self.finish(proc)
        self.assertEqual(code, 0, err)
        status = self.poll_status()
        # A gap is at most the backoff cap plus the (stub) ssh start.
        self.assertLess(status['max_gap'], self.max_delay + 2.5, status)
        self.assertIn('connecting to the judge through relay-b:2222', err)
        self.assertRegex(err, r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ with_kcoral_tunnel\[[^]]+\]: tunnel through '
                              r'relay-a:1111 exited with status 255 after \d+s; reconnecting in 1s')
        self.assert_clean()

    def test_a_new_route_replaces_a_tunnel_that_is_still_up(self):
        self.route.write_text('login login-node-1 28901\n')
        proc = self.start_poller()
        self.assertTrue(wait_for(lambda: len(self.connections()) == 1, 15))
        self.route.write_text('login login-node-1\n')  # one being rewritten is not a new route
        time.sleep(11)
        self.assertEqual(len(self.connections()), 1)
        self.route.write_text('login login-node-1 28902\n')
        self.assertTrue(wait_for(lambda: len(self.connections()) == 2, 20))
        self.assertTrue(self.healthy_after(time.time(), 10))
        self.assertEqual(self.connections()[1]['forward'], f'127.0.0.1:{self.port}:127.0.0.1:28902')
        code, err = self.finish(proc)
        self.assertEqual(code, 0, err)
        self.assertIn('the route file names another route; reconnecting', err)
        self.assert_clean()

    def test_backs_off_while_the_route_is_down_and_recovers(self):
        self.route.write_text('relay 1111\n')
        proc = self.start_poller()
        self.assertTrue(self.healthy_after(0, 20))
        self.fail_file.touch()
        first = self.connections()[0]['pid']
        os.kill(first, signal.SIGTERM)  # the relay drops; every reconnect fails until it is back
        time.sleep(14)
        self.fail_file.unlink()
        back = time.time()
        self.assertTrue(self.healthy_after(back, self.max_delay + 3))
        code, err = self.finish(proc)
        self.assertEqual(code, 0, err)
        delays = [int(part.split('reconnecting in ')[1].rstrip('s')) for part in err.splitlines()
                  if 'reconnecting in' in part]
        self.assertEqual(delays[:4], [1, 2, 4, 4], err)
        self.assertEqual(max(delays), self.max_delay, err)
        self.assert_clean()

    def test_waits_for_a_bound_port(self):
        self.route.write_text('relay 1111\n')
        holder = socket.socket()
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind(('127.0.0.1', self.port))
        holder.listen()
        proc = self.start_poller()
        time.sleep(4)
        self.assertEqual(self.connections(), [])
        holder.close()
        self.assertTrue(self.healthy_after(0, 10))
        code, err = self.finish(proc)
        self.assertEqual(code, 0, err)
        self.assertIn(f'local port {self.port} is still bound; retrying in 1s', err)
        self.assert_clean()

    def test_malformed_route_is_retried(self):
        self.route.write_text('relay\n')
        proc = self.start_poller()
        time.sleep(2.5)
        self.assertEqual(self.connections(), [])
        self.route.write_text('relay 1111\n')
        self.assertTrue(self.healthy_after(0, 10))
        code, err = self.finish(proc)
        self.assertEqual(code, 0, err)
        self.assertIn('is malformed; retrying', err)
        self.assert_clean()

    def test_initial_health_failure_stops_the_wrapper(self):
        self.route.write_text('relay 1111\n')
        self.fail_file.touch()
        proc = self.start('true')
        proc.communicate(timeout=60)
        self.assertNotEqual(proc.returncode, 0)
        self.assert_clean()

    def test_supervisor_stops_when_the_wrapper_is_killed(self):
        self.route.write_text('relay 1111\n')
        proc = self.start_poller()
        self.assertTrue(self.healthy_after(0, 20))
        proc.kill()  # SIGKILL: no EXIT trap runs
        proc.wait()
        self.stop.touch()  # the orphaned poller
        self.assert_clean()

    def test_sigterm_to_the_step_stops_everything(self):
        self.route.write_text('relay 1111\n')
        proc = self.start_poller()
        self.assertTrue(self.healthy_after(0, 20))
        os.killpg(proc.pid, signal.SIGTERM)  # as Slurm ends a step
        proc.wait(timeout=10)
        self.assert_clean()


SSHD_CONFIG = '''Port {port}
ListenAddress 127.0.0.1
HostKey {dir}/host_key
PidFile {dir}/sshd-{port}.pid
AuthorizedKeysFile {dir}/authorized_keys
UsePAM no
StrictModes no
PasswordAuthentication no
KbdInteractiveAuthentication no
AllowTcpForwarding yes
LogLevel ERROR
'''

# The real ssh, logging in as this user instead of the script's ruihangl.
SSH_AS_ME = '''#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
args[-1] = '{user}@' + args[-1].split('@', 1)[1]
os.execv('/usr/bin/ssh', ['ssh'] + args)
'''


@unittest.skipUnless(os.environ.get('TIRX_TUNNEL_SSHD_TEST') == '1', 'set TIRX_TUNNEL_SSHD_TEST=1')
class SshdTunnelTest(TunnelTestBase):
    min_delay, max_delay = 2, 10

    def setUp(self):
        super().setUp()
        if port_open(8901):
            self.skipTest('127.0.0.1:8901 is in use on this host')
        for name in ('host_key', 'key'):
            subprocess.run(['ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(self.dir / name)], check=True)
        shutil.copy(self.dir / 'key.pub', self.dir / 'authorized_keys')
        host_key = (self.dir / 'host_key.pub').read_text().split()
        (self.dir / 'known_hosts').write_text(f'catalyst-fleet1.cs.cmu.edu {host_key[0]} {host_key[1]}\n')
        ssh = self.bin / 'ssh'
        ssh.write_text(SSH_AS_ME.replace('{user}', getpass.getuser()))
        ssh.chmod(0o755)
        judge = subprocess.Popen([sys.executable, str(self.dir / 'judge.py'), '8901'], env=self.env,
                                 start_new_session=True)
        self.procs.append(judge)
        self.assertTrue(wait_for(lambda: port_open(8901), 10))
        self.sshd = {}

    def start_sshd(self, port):
        config = self.dir / f'sshd-{port}.conf'
        config.write_text(SSHD_CONFIG.format(port=port, dir=self.dir))
        proc = subprocess.Popen(['/usr/sbin/sshd', '-D', '-e', '-f', str(config)], start_new_session=True)
        self.procs.append(proc)
        self.sshd[port] = proc
        self.assertTrue(wait_for(lambda: port_open(port), 10))

    def sessions(self, port):
        """All descendants of the listener: its per-connection sshd processes."""
        found, frontier = [], [self.sshd[port].pid]
        while frontier:
            out = subprocess.run(['pgrep', '-P', str(frontier.pop())], capture_output=True, text=True).stdout
            children = [int(p) for p in out.split()]
            found += children
            frontier += children
        return found

    def stop_sshd(self, port):
        """The relay goes away with every connection through it."""
        sessions = self.sessions(port)
        os.killpg(self.sshd[port].pid, signal.SIGKILL)
        for pid in sessions:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.sshd[port].wait()

    def outage(self, label, action, restore=None, timeout=180):
        self.assertTrue(self.healthy_after(time.time() - 1, 10), label)
        before = self.poll_status()['gaps'][:]
        cut = time.time()
        action()
        if restore:
            restore()
        self.assertTrue(self.healthy_after(cut + 0.5, timeout), label)
        gaps = self.poll_status()['gaps'][len(before):]
        self.results[label] = {'recovered_after_s': round(self.poll_status()['last_ok'] - cut, 1), 'gaps': gaps}
        print(f'{label}: {self.results[label]}', file=sys.stderr, flush=True)
        self.assertTrue(gaps, f'{label}: the outage did not reach the client')

    def test_survives_drops_restarts_stalls_and_moves(self):
        self.results = {}
        a, b = free_port(), free_port()
        self.start_sshd(a)
        self.route.write_text(f'127.0.0.1 {a}\n')
        proc = self.start_poller()
        self.assertTrue(self.healthy_after(0, 30), (self.dir / 'wrapper.err').read_text())

        def drop():
            for pid in self.sessions(a):
                os.kill(pid, signal.SIGKILL)
        self.outage('session dropped', drop)

        def restart_after_20s():
            self.stop_sshd(a)
            time.sleep(20)
            self.start_sshd(a)
        self.outage('relay down 20 s', restart_after_20s)

        def restart_after_60s():
            self.stop_sshd(a)
            time.sleep(60)
            self.start_sshd(a)
        self.outage('relay down 60 s', restart_after_60s)

        stalled = []

        def stall():
            stalled.extend(self.sessions(a))
            for pid in stalled:
                os.kill(pid, signal.SIGSTOP)  # the path hangs: no reset, only ServerAlive notices
        self.outage('session stalled', stall)
        for pid in stalled:
            os.kill(pid, signal.SIGCONT)

        def move():
            self.start_sshd(b)
            self.route.write_text(f'127.0.0.1 {b}\n')
            self.stop_sshd(a)
        self.outage('relay moved', move)

        code, err = self.finish(proc, timeout=30)
        print(err, file=sys.stderr)
        print(json.dumps(self.results), file=sys.stderr)
        self.assertEqual(code, 0, err)
        self.assertIn(f'connecting to the judge through 127.0.0.1:{b}', err)
        self.assert_clean()


if __name__ == '__main__':
    unittest.main()
