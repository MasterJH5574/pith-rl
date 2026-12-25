"""The driver with stand-ins for srun, the checks and the image: unittest, no cluster. python test_drive.py"""
import json, os, shutil, subprocess, sys, tempfile, time, unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import collect  # noqa: E402

# As the real one: a signal to srun kills the step, nothing is passed on. scancel reaches it.
SRUN = '''#!/usr/bin/env python3
import os, signal, subprocess, sys
i = next(n for n, x in enumerate(sys.argv) if x.startswith('--job-name')) + 1
p = subprocess.Popen(sys.argv[i:], start_new_session=True, env={**os.environ, 'SLURM_STEP_ID': str(os.getpid()), 'SLURM_JOB_ID': '1'})
open(f"{os.environ['STEPS']}/1.{os.getpid()}", 'w').write(str(p.pid))
signal.signal(signal.SIGTERM, lambda *_: os.killpg(p.pid, signal.SIGKILL))
sys.exit(p.wait() % 256)
'''
SCANCEL = '''#!/bin/bash
[[ $1 == --signal=TERM && $# == 2 ]] && kill -TERM -- -$(cat $STEPS/$2)
'''
CORE = '''import json, sys
from pathlib import Path
R = Path(json.load(open(sys.argv[3]))['results']); rows = json.load(open(R.parent / 'rows.json'))
for r in rows: r['key'] = 'k'; r['state'] = 'passed' if list((R / r['name'] / 'k').glob('try-*.json')) else 'none'
print(json.dumps(rows))
'''
PART = '''echo "== $3 on node step 1.$SLURM_STEP_ID now"; n=$3; W=$RELEASE_SPOOL/.runs/$RELEASE_RUN; echo "1-$SLURM_STEP_ID began" >> $W; trap 'echo "1-$SLURM_STEP_ID cut" >> $W; echo cleaned > "$RELEASE_SPOOL/../cleaned-$n"; exit 143' TERM
d=$RELEASE_SPOOL/$3/k; mkdir -p $d/try-01; echo row > $d/kept; source $(dirname $1)/act $3; echo evidence > $d/try-01/log; echo '{"ok": true}' > $d/try-01.json; echo "1-$SLURM_STEP_ID stored $n/k/try-01.json" >> $W
'''


class Drive(unittest.TestCase):
    def setUp(self):
        self.root = r = Path(tempfile.mkdtemp()); self.addCleanup(subprocess.run, ['chmod', '-R', 'u+rwX', str(r)]); self.tree = r / 'tree'; own = self.tree / 'setup/tirx-b200/release'; own.mkdir(parents=True)
        for f in ('drive.py', 'collect.py', 'layer.sh'): shutil.copy(HERE / f, own / f)
        for d in ('bin', 'results', 'tmp', 'steps'): (r / d).mkdir()
        self.commit = os.urandom(6).hex(); (self.tree / '.source-commit').write_text(self.commit + '0' * 28 + '\n'); (own / 'core.py').write_text(CORE); (own / 'part.sh').write_text(PART)
        (r / 'site.json').write_text(json.dumps({'results': str(r / 'results')})); (r / 'act').write_text('')
        # layer.sh as it is, but for the image, which is there already
        text = (own / 'layer.sh').read_text(); at = text.index('drop_own "$O"; make_own "$O"'); start = text.index('read -r image path'); end = text.index('spool=/tmp/')
        (own / 'layer.sh').write_text(text[:start] + f'O={r}/layer\n' + text[end:at].replace('/tmp/pith-rl', f'{r}/tmp/pith-rl').replace('sleep 5', 'sleep .1') + 'echo made\n'); (own / 'drive.py').write_text((HERE / 'drive.py').read_text().replace("'/tmp/pith-rl-relcheck-spool-'", f"'{r}/tmp/pith-rl-relcheck-spool-'").replace('COPY, END = 5 * 60, 3 * 60', 'COPY, END = 5, 5').replace('time.sleep(5)', 'time.sleep(.2)').replace('time.sleep(30)', 'time.sleep(.1)'))
        (own / 'collect.py').write_text((HERE / 'collect.py').read_text().replace("tries=int(os.environ.get('COLLECT_TRIES', 8))", 'tries=2, wait=.1'))
        (r / 'site.sh').write_text(f'SITE={r}/site.json; PYTHON={sys.executable}\nmake_own() {{ mkdir "$1" && touch "$1/OWNER"; }}\ndrop_own() {{ [[ ! -d $1 ]] || rm -r "$1"; }}\n'); (r / 'bin/srun').write_text(SRUN); (r / 'bin/srun').chmod(0o755)
        for name, text in (('scancel', SCANCEL), ('squeue', '#!/bin/bash\ncat $STEPS/live 2>/dev/null || true\n')): (r / 'bin' / name).write_text(text); (r / 'bin' / name).chmod(0o755)
        self.logs_mode = 0o755; self.spool = r / f'tmp/pith-rl-relcheck-spool-{self.commit}'

    def rows(self, *rows):
        base = {'phase': 'cpu', 'tier': 1, 'cpus': 1, 'mem': 1, 'lanes': 1, 'gate': [0, 0], 'minutes': 0, 'resumes': None}
        (self.root / 'rows.json').write_text(json.dumps([{**base, **r} for r in rows]))

    def drive(self, *more, room='4:4', during=None):
        env = {**os.environ, 'PATH': f"{self.root / 'bin'}:{os.environ['PATH']}", 'TMPDIR': str(self.root / 'tmp'), 'STEPS': str(self.root / 'steps'), 'ROOT': str(self.root), 'QUIET_TRIES': '1'}
        p = subprocess.Popen([sys.executable, str(self.tree / 'setup/tirx-b200/release/drive.py'), str(self.root / 'site.sh'), str(self.tree), '--on', f'1:node:{room}', '--logs', str(self.logs()), '--keep-going', *more], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if during: during(p)
        out = p.communicate(timeout=60)[0]; self.assertEqual(out, ''); return p.returncode, max((self.root / 'tmp').glob('pith-rl-relcheck-drive-*/drive'), key=os.path.getmtime).read_text()

    def logs(self):
        """A folder for each run, as release.sh makes; logs/ itself is the newest."""
        n = len(list(self.root.glob('run-*'))); new = self.root / f'run-{n}'; new.mkdir(); (new / 'go').touch(); link = self.root / 'logs'; link.unlink(missing_ok=True); link.symlink_to(new); new.chmod(self.logs_mode); return new

    def open_runs(self): return [p for p in (self.root / 'results/_runs').glob('*.started.json') if not p.with_name(p.name.replace('started', 'collected')).is_file()]

    def runs(self, what): return len(list((self.root / 'results/_runs').glob(f'*.{what}.json')))

    def there(self): return sorted(p.parts[-3] for p in (self.root / 'results').glob('*/k/try-01.json'))

    def test_all_pass_and_the_order(self):
        self.rows({'name': 'a'}, {'name': 'b'}, {'name': 'c'}, {'name': 'big', 'cpus': 9})
        code, log = self.drive('--first', '^c$', '--first', '^b$', room='1:4')
        assert code == 1 and [log.index(f'start  {n} ') for n in 'cba'] == sorted(log.index(f'start  {n} ') for n in 'cba') and 'NO ROOM big' in log, log
        assert self.there() == ['a', 'b', 'c'] and (self.root / 'results/a/k/try-01/log').read_text() == 'evidence\n' and not self.spool.exists(), log

    def test_a_waived_failure_stops_nothing_and_a_real_one_does(self):
        drive = self.tree / 'setup/tirx-b200/release/drive.py'; drive.write_text(drive.read_text().replace("action='store_true')\np.add_argument('--first'", "action='store_false')\np.add_argument('--first'"))  # drive() gives --keep-going: here it means the opposite
        self.rows({'name': 'known'}, {'name': 'later', 'tier': 2}); (self.root / 'act').write_text('[[ $1 != known ]] || { echo "1-$SLURM_STEP_ID cut" >> $W; exit 5; }\n')
        code, log = self.drive(); assert code == 0 and 'waived known' in log and self.there() == ['later'], log
        self.rows({'name': 'real'}, {'name': 'beside'}, {'name': 'last', 'tier': 2}); (self.root / 'act').write_text('[[ $1 != real ]] || { echo "1-$SLURM_STEP_ID cut" >> $W; exit 1; }; sleep 2\n')
        code, log = self.drive(); assert code == 1 and 'FAILED 1 real' in log and 'start  last' not in log and self.there() == ['beside', 'later'], log

    def test_the_drivers_log_says_why_a_check_failed(self):
        self.rows({'name': 'bad'}, {'name': 'crash'})
        (self.root / 'act').write_text("""tail='FAILED: short\\n== x exit 1 after 1 s\\ndeleted /tmp/x\\nsrun: error: task 0: Exited with exit code 1\\n'
echo "1-$SLURM_STEP_ID cut" >> $W; [[ $1 == bad ]] && printf "FAILED synccheck: exit 1\\nNumSimBuildError: cache root\\n$tail" || printf "Traceback\\nOSError: [Errno 28] No space left\\nmore\\n${tail#*short??}"; exit 1\n""")
        code, log = self.drive(); assert code == 1, log
        assert 'FAILED synccheck: exit 1 / NumSimBuildError: cache root (all of it: ' in log and 's OSError: [Errno 28] No space left (all of it: ' in log, log

    def test_a_deadline_ends_what_runs_and_keeps_what_was_done(self):
        self.rows({'name': 'quick'}, {'name': 'long', 'resumes': True, 'minutes': 60}, {'name': 'no-time', 'minutes': 90}); (self.root / 'act').write_text('[[ $1 == quick ]] || sleep 300\n')
        until = datetime.now(timezone.utc) + timedelta(minutes=11); until += timedelta(minutes=until.second > 45)

        def stop(p): time.sleep(6); (self.root / 'logs/go').unlink()
        code, log = self.drive('--until', until.strftime('%H:%M'), during=stop)
        assert code == 1 and self.there() == ['quick'] and 'cut     long' in log and '2 not run to the end: long no-time' in log.replace('no-time long', 'long no-time') and (self.root / 'results/long/k/kept').is_file() and (self.root / 'tmp/cleaned-long').is_file(), log
        assert not self.spool.exists() and ' end: ' in log
        (self.root / 'act').write_text(''); code, log = self.drive(); assert code == 0 and '2 to run' in log and self.there() == ['long', 'no-time', 'quick'], log

    def test_the_time_given_ends(self):
        self.rows({'name': 'long', 'resumes': True}); (self.root / 'act').write_text('sleep 300\n'); drive = self.tree / 'setup/tirx-b200/release/drive.py'
        drive.write_text(drive.read_text().replace('until = until.timestamp()', 'until = time.time() + 15').replace("(10 if r.get('resumes')", "(0 if r.get('resumes')"))
        code, log = self.drive('--until', '00:00'); assert code == 1 and 'the time given ends' in log and 'cut     long' in log and self.there() == [], log

    def test_a_disk_that_refuses_writes(self):
        self.rows({'name': 'a'}, {'name': 'b'}); results = self.root / 'results'
        self.logs_mode = 0o555; results.chmod(0o555); code, log = self.drive()
        assert code == 1 and 'NOT STARTED' in log and 'start ' not in log and self.runs('started') == 0, log  # nothing runs that the verdict would not know of
        results.chmod(0o755); (self.root / 'act').write_text('sleep 1; chmod 555 $ROOT/results $ROOT/results/_runs\n'); code, log = self.drive(); (self.root / 'act').write_text('')
        assert code == 1 and 'NOT COPIED' in log and 'ok     a' in log and self.there() == [] and self.spool.exists() and len(self.open_runs()) == 1, log
        self.logs_mode = 0o755; results.chmod(0o755); (results / '_runs').chmod(0o755)
        code, log = self.drive(); assert code == 0 and '0 to run' in log and self.there() == ['a', 'b'] and not self.spool.exists(), log
        assert not self.open_runs()

    def test_no_pass_without_its_evidence(self):
        self.rows({'name': 'a'}); d = self.root / 'results/a/k/try-01'; d.mkdir(parents=True); d.chmod(0o555)
        code, log = self.drive(); assert code == 1 and self.there() == [] and 'NOT COPIED' in log, log

    def test_rows_wait_for_the_result_that_has_them(self):
        spool, shared = self.root / 's', self.root / 'results'; own = spool / 'a/k'; (own / 'kept').mkdir(parents=True); (own / 'try-02').mkdir(); (own / 'kept/x.json').write_text('[]'); (own / 'try-02/log').write_text('l'); (own / 'try-02.json').write_text('{}')
        (shared / 'a/k/kept').mkdir(parents=True); (shared / 'a/k/kept/x.json').write_text('[1, 2]'); (shared / 'a/k/try-02').mkdir(); (shared / 'a/k/try-02').chmod(0o555)
        assert len(collect.collect(spool, shared)) == 3 and (shared / 'a/k/kept/x.json').read_text() == '[1, 2]' and not (shared / 'a/k/try-02.json').exists()
        (shared / 'a/k/try-02').chmod(0o755); assert collect.collect(spool, shared) == [] and (shared / 'a/k/kept/x.json').read_text() == '[]' and (shared / 'a/k/try-02.json').is_file()

    def test_a_spool_that_is_gone_is_not_collected(self):
        self.rows({'name': 'a'}); (self.root / 'act').write_text(''); part = self.tree / 'setup/tirx-b200/release/part.sh'; part.write_text(part.read_text() + 'rm -r "$RELEASE_SPOOL"\n')
        code, log = self.drive(); assert self.runs('started') == 1 and self.runs('collected') == 0 and self.there() == [] and 'is gone' in log and code == 1, log

    def test_a_result_that_the_node_could_not_store_leaves_the_run_open(self):
        self.rows({'name': 'a'}, {'name': 'b'}); (self.root / 'act').write_text('[[ $1 != a ]] || exit 1\n')
        code, log = self.drive(); assert code == 1 and self.there() == ['b'] and len(self.open_runs()) == 1 and 'ended and its result was not stored' in log, log

    def test_checks_of_a_killed_driver_stop_the_next_run(self):
        self.rows({'name': 'a'}); (self.root / 'steps/live').write_text('1.7 pith-rl/relcheck-truth\n1.8 pith-rl/relcheck-layer\n')
        code, log = self.drive(); assert code == 1 and 'still on this node' in log and self.there() == [], log
        other = self.root / 'tmp/pith-rl-relcheck-spool-older'; (other / '.runs').mkdir(parents=True); (other / 'OWNER').touch(); (other / 'z/k').mkdir(parents=True); (other / 'z/k/try-01.json').write_text('{}')
        (other / '.runs/old--node').write_text('1-5 began\n1-5 stored z/k/try-01.json\n')
        (self.root / 'steps/live').write_text('1.8 pith-rl/relcheck-layer\n'); code, log = self.drive(); assert code == 0 and other.exists() and not (self.root / 'results/z').exists(), log  # it may be at work
        (self.root / 'steps/live').unlink(); code, log = self.drive()
        assert code == 0 and self.there() == ['a', 'z'] and (self.root / 'results/z/k/try-01.json').is_file() and (self.root / 'results/_runs/old--node.collected.json').is_file() and not other.exists(), log

    def test_a_killed_driver_copies_and_says_so(self):
        self.rows({'name': 'a'}, {'name': 'long'}); (self.root / 'act').write_text('[[ $1 == a ]] || sleep 300\n')

        def kill(p): time.sleep(6); p.terminate()
        code, log = self.drive(during=kill); assert code == 1 and 'signal 15' in log and self.there() == ['a'] and (self.root / 'tmp/cleaned-long').is_file(), log


if __name__ == '__main__':
    unittest.main()
