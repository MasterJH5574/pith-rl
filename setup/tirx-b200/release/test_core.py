"""The reuse of old results and the verdict, on a copy of this checkout with planted changes. No cluster, no image: results are written as passed.
run: python setup/tirx-b200/release/test_core.py"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
S, A = core.SETUP, core.AGENT


def write(path, text):
    path.unlink(missing_ok=True); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)  # never through a hard link


class Place:
    """A checkout and a cluster in a folder of the test."""

    def __init__(self, root):
        self.root, self.tree = root, root / 'old'
        listed = [p.relative_to(REPO).as_posix() for top in (S, A, 'slime/utils') for p in (REPO / top).rglob('*') if '__pycache__' not in p.parts] + ['examples/__init__.py', 'AGENTS.md']
        for name in filter(None, listed):
            if (REPO / name).is_file():
                (self.tree / name).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(REPO / name, self.tree / name)
        if not (REPO / S / 'kb/generated').is_dir(): write(self.tree / S / 'kb/generated/README.md', 'generated on the cluster')
        (self.tree / '.source-commit').write_text('a' * 40 + '\n')
        python = root / 'site-packages'; (python / 'numpy-1.dist-info').mkdir(parents=True)
        for folder in ('profiles', 'done'): (root / folder).mkdir(); (root / folder / 'x').write_text('x')
        (root / 'arm.json').write_text('{"max_turns": 60}'); (root / 'arm-step.sh').write_text('#!/bin/bash\nLOCAL=1\ncase $1 in\n  old) config=a.json; DATA=x ;;\nesac\nexport TIRX_SLOT_KIND=5\nexec python run.py\n')
        self.site_data = {'results': str(root / 'results'), 'image_sha256': 'c' * 64, 'config': str(root / 'arm.json'), 'arm_step': str(root / 'arm-step.sh'), 'python': str(python), 'profiler_reports': str(root / 'profiles'), 'image_done': str(root / 'done')}
        self.site = root / 'site.json'; self.site.write_text(json.dumps(self.site_data))

    def copy(self, name, commit):
        new = self.root / name
        shutil.copytree(self.tree, new, copy_function=os.link); write(new / '.source-commit', commit * 40 + '\n')
        return new

    def version(self, tree=None, base=None): return core.Version(tree or self.tree, self.site, base)

    def store(self, version, item, ok=True, why='', **more):
        folder = version.folder(item); folder.mkdir(parents=True, exist_ok=True)
        n = len(list(folder.glob('try-*.json'))) + 1
        (folder / f'try-{n:02d}.json').write_text(json.dumps({'item': item['name'], 'key': version.key(item), 'ok': ok, 'why': why, 'warnings': [], 'commit': version.commit, 'ended': time.time(), 'at': 'now', **more}))


def again(place, tree, base=None):
    """The checks whose result does not hold for the tree."""
    version = place.version(tree, base)
    return {i['name'] for i in version.items() if version.state(i)[0] == 'none'}, {i['name'] for i in version.items()}


def plain(names): return {n.split(':')[0] for n in names}


class Cases(unittest.TestCase):
    def test_every_case_can_be_judged(self):
        """An expected answer that cases.py does not know would only show on a node."""
        for p in sorted((Path(core.__file__).parent).glob('cases/*/expect.json')):
            with self.subTest(p.parent.name):
                e = json.loads(p.read_text()); assert e['right'] in ('passes', 'refused', 'not passed') and e['task'] and e['origin']
                assert hashlib.sha256((p.parent / 'kernel.py').read_bytes()).hexdigest() == e['sha256']


class Reuse(unittest.TestCase):
    """One checkout in which every check has passed; each test plants its change in a copy."""

    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory(); cls.addClassCleanup(folder.cleanup)
        cls.place = Place(Path(folder.name)); version = cls.place.version()
        for item in version.items(): cls.place.store(version, item)

    def test_nothing_changed_reuses_all_and_names_it(self):
        tree = self.place.copy('same', 'b')
        assert again(self.place, tree)[0] == set()
        v = core.verdict(self.place.version(tree))
        assert v['result'] == 'PASS', core.show(v)
        assert len(v['reused']) == v['checks'] - 0 and 'REUSED from ' + 'a' * 12 in core.show(v)

    def test_gate_file_or_unlisted_file_repeats_everything(self):
        for path in (f'{S}/harness_check.py', f'{A}/enroot_worker.py', f'{S}/a_file_nobody_listed.py', f'{S}/rl/new_settings.toml', 'examples/__init__.py', 'conftest_new.py',
                     f'{S}/release/env.json', f'{S}/release/runtime.py', f'{S}/release/groups.json'):
            with self.subTest(path):
                tree = self.place.copy('gate-' + Path(path).name, 'c'); old = (tree / path).read_text() if (tree / path).is_file() else ''
                if path.endswith('env.json'): text = json.dumps({**json.loads(old), 'NEW': '1'})
                elif path.endswith('groups.json'): text = json.dumps({**json.loads(old), 'new': {'why': '', 'paths': []}})
                else: text = old + '\n# changed\n'
                write(tree / path, text)
                todo, every = again(self.place, tree)
                # A judge result of one kernel does not depend on the three gate-only files: judge.py fails if one is sent to the judge.
                reused = {n for n in every if n.startswith(('judge-control', 'judge-case'))} if path == f'{S}/harness_check.py' else set()
                assert reused < every and every - todo == reused, sorted(every - todo ^ reused)[:5]

    def test_judge_file_repeats_the_judge_and_what_reads_it(self):
        tree = self.place.copy('judge', 'd'); write(tree / S / 'remote_executor.py', (tree / S / 'remote_executor.py').read_text() + '\n# changed\n')
        todo, every = again(self.place, tree)
        assert {n for n in every if n.startswith('judge')} <= todo and {'rehearsal', 'unit-tests', 'hidden', 'checklist'} <= todo
        assert not plain(todo) & {'recorded-first', 'recorded-rest', 'case', 'control'}

    def test_harness_in_the_image_repeats_everything(self):
        place = self.place.version(); site = dict(self.place.site_data, image_sha256='d' * 64); other = self.place.root / 'site-2.json'; other.write_text(json.dumps(site))
        version = core.Version(self.place.tree, other)
        assert all(version.state(i)[0] == 'none' for i in version.items()) and place.items()

    def test_environment_setting_repeats_everything(self):
        for what in ['arm_step', 'package']:
            with self.subTest(what):
                site = dict(self.place.site_data); root = self.place.root / f'env-{what}'; root.mkdir()
                if what == 'arm_step': (root / 'x').write_text(Path(site['arm_step']).read_text().replace('=5', '=6')); site['arm_step'] = str(root / 'x')
                else: (root / 'x/numpy-2.dist-info').mkdir(parents=True); site['python'] = str(root / 'x')
                (root / 'site.json').write_text(json.dumps(site)); version = core.Version(self.place.tree, root / 'site.json')
                assert all(version.state(i)[0] == 'none' for i in version.items())

    def test_a_new_arm_and_a_config_repeat_nothing(self):
        script = self.place.root / 'arm-2.sh'; script.write_text(Path(self.place.site_data['arm_step']).read_text().replace('esac', '  new) config=b.json; DATA=y; R=/r ;;\nesac'))
        config = self.place.root / 'config-2.json'; config.write_text('{"max_turns": 61}'); site = self.place.root / 'site-arm.json'
        site.write_text(json.dumps({**self.place.site_data, 'arm_step': str(script), 'config': str(config)})); version = core.Version(self.place.tree, site)
        assert all(version.state(i)[0] == 'passed' for i in version.items())  # the installer compares the config; a check that opens it fails (step.py)

    def test_files_outside_the_tree_that_a_check_names(self):
        reports = self.place.root / 'profiles-2'; reports.mkdir(); (reports / 'x').write_text('other'); site = self.place.root / 'site-reports.json'
        site.write_text(json.dumps({**self.place.site_data, 'profiler_reports': str(reports)})); version = core.Version(self.place.tree, site)
        assert [i['name'] for i in version.items() if version.state(i)[0] == 'none'] == ['tools']

    def test_a_wrong_kernel_for_one_task_repeats_that_task_only(self):
        tree = self.place.copy('wrong', '4'); write(tree / core.OWN / 'wrong/add_rmsnorm.py', 'x = 1\n')
        assert again(self.place, tree)[0] == {'control:add_rmsnorm', 'judge-control:add_rmsnorm', 'hidden', 'own-tests'}

    def test_results_that_hold_by_the_proof_are_kept_for_the_next_version(self):
        """As when additive.py proved that only a task was added: one file counts with its old digest, one not at all."""
        tree = self.place.copy('added', '5'); path = f'{S}/harness-calibration.json'; write(tree / path, (tree / path).read_text() + '\n'); write(tree / S / 'new_task_reference.py', 'x = 1\n')
        version = self.place.version(tree); assert all(version.state(i)[0] == 'none' for i in version.items() if i['name'].startswith('case'))
        version.additive = {'additive': True, 'why': [], 'tasks': ['new_task'], 'names': ['new_task']}
        version.as_base = {path: self.place.version().files[path], f'{S}/new_task_reference.py': None}
        repeat = {i['name'] for i in version.items() if version.state(i)[0] == 'none'}
        assert repeat == {i['name'] for i in version.items() if i.get('new_tasks') == 'again'} and {'checklist', 'hidden', 'own-tests', 'unit-tests'} <= repeat, repeat
        for i in version.items():
            if i['name'] in repeat: self.place.store(version, i)
        assert core.verdict(version)['result'] == 'PASS'; version.carry()
        ran = next(i for i in version.items() if i['name'] == 'recorded-first'); plain = self.place.version(tree)
        self.place.store(plain, ran, ok=False, why='failed for this very tree'); assert version.state(ran)[0] == 'failed'
        self.place.store(version, ran); state, record = version.state(ran); assert state == 'passed' and record['earlier_failures'] == ['failed for this very tree']  # --retry
        assert core.verdict(version)['result'] == 'PASS'; version.carry(); state, record = plain.state(ran); assert state == 'passed' and record['earlier_failures']  # and it stays cleared
        later = self.place.version(tree); assert all(later.state(i)[0] == 'passed' for i in later.items())
        assert core.verdict(later)['reused'] and next(later.state(i)[1] for i in later.items() if i['name'].startswith('recorded-rest:'))['commit'] == 'a' * 40

    def test_evidence_that_shrinks_fails(self):
        tree = self.place.copy('less', '6'); (tree / core.OWN / 'wrong/gemm.py').unlink(); rows = tree / core.OWN / 'recorded.json'; data = json.loads(rows.read_text()); data['kernels'].pop(); write(rows, json.dumps(data))
        assert any(f.startswith('2 wrong or recorded kernels') for f in core.verdict(self.place.version(tree), self.place.tree)['failed'])
        write(tree / core.OWN / 'waivers.json', json.dumps({'version': 11, 'waivers': {'evidence': {'reason': 'two kernels of this unit test left', 'expires': 12}, 'cases:x': {'reason': 'nothing at all is gone here', 'expires': 12}}}))
        v = core.verdict(self.place.version(tree), self.place.tree); assert 'gone' not in str(v['failed']) and v['waived'][0].startswith('evidence: 2 ') and 'cases:x is not needed' in str(v['warnings'])

    def test_tries_without_an_answer_are_limited(self):
        tree = self.place.copy('broke', '7'); write(tree / S / 'harness_check.py', (tree / S / 'harness_check.py').read_text() + '\n# broke\n')
        version = self.place.version(tree); item = next(i for i in version.items() if i['name'] == 'contract')
        for _ in range(3): self.place.store(version, item, ok=False, why='node full', broke=True)
        self.place.store(version, item); assert version.state(item)[0] == 'passed'
        self.place.store(version, item, ok=False, why='node full', broke=True); self.place.store(version, item); assert version.state(item)[0] == 'failed'

    def test_data_of_a_task_repeats_the_checks_in_the_sandbox(self):
        tree = self.place.copy('data', 'e'); path = tree / S / 'silu_mul_reference.py'; write(path, path.read_text() + '\n# changed\n')
        todo, every = again(self.place, tree)
        assert todo == every  # the oracle is a file that no check declares it ignores

    def test_rows_and_tests_repeat_only_what_reads_them(self):
        tree = self.place.copy('rows', 'f'); row = next(p for p in (tree / S / 'rl').rglob('*.jsonl')); write(row, row.read_text() + '\n')
        assert plain(again(self.place, tree)[0]) == {i['name'] for i in self.place.version().items_file if 'rows' not in i['ignores']}

    def test_start_files_repeat_only_what_reads_them(self):
        tree = self.place.copy('start', '1'); entry = tree / S / 'start-kernels/variants.json'; data = json.loads(entry.read_text())
        name = sorted(self.place.version().registry['starts'])[0]
        data['variants'][name]['latency_ms'] *= 2; write(entry, json.dumps(data, indent=2) + '\n')
        todo, _ = again(self.place, tree)
        assert {n for n in todo if n.startswith('start-gate')} <= {f'start-gate:{name}'} and not plain(todo) & {'recorded-first', 'control', 'case', 'truth'}

    def test_verdict_failures_waivers_and_retries(self):
        tree = self.place.copy('verdict', '2'); write(tree / S / 'harness_check.py', (tree / S / 'harness_check.py').read_text() + '\n# v\n')
        version = self.place.version(tree); items = {i['name']: i for i in version.items()}
        assert core.verdict(version)['result'] == 'INCOMPLETE'
        for item in items.values(): self.place.store(version, item)
        assert core.verdict(version)['result'] == 'PASS'
        self.place.store(version, items['image'], ok=False, why='no such file'); v = core.verdict(version)
        assert v['result'] == 'FAILED' and v['failed'] == ['image: no such file']
        self.place.store(version, items['image']); v = core.verdict(version)
        assert v['result'] == 'PASS' and v['passed_on_retry']
        self.place.store(version, items['image'], ok=False, why='again'); self.place.store(version, items['image'])
        assert core.verdict(version)['result'] == 'FAILED'  # one failure may be followed by a pass, not two
        self.place.store(version, items['contract'], ok=False, why='known defect 7')
        def waive(**w):
            write(tree / core.OWN / 'waivers.json', json.dumps({'version': 11, 'waivers': {'contract': w, 'image': {'reason': 'a flaky check of this unit test', 'expires': 12}}}))
            changed = self.place.version(tree); self.place.store(changed, next(i for i in changed.items() if i['name'] == 'hidden')); self.place.store(changed, next(i for i in changed.items() if i['name'] == 'own-tests'))  # they depend on every file
        waive(reason='the image has it, the next one not', expires=12, only='defect 7'); v = core.verdict(self.place.version(tree)); assert v['result'] == 'PASS' and len(v['waived']) == 2, core.show(v)
        waive(reason='the image has it, the next one not', expires=12, only='defect 8'); assert core.verdict(self.place.version(tree))['result'] == 'FAILED'
        waive(reason='the image has it, the next one not', expires=11); assert 'expired' in str(core.verdict(self.place.version(tree))['failed'])
        waive(reason='', expires=12); assert 'no reason' in str(core.verdict(self.place.version(tree))['failed'])

    def test_less_memory_than_what_ships_is_no_pass(self):
        tree = self.place.copy('memory', '7'); write(tree / S / 'harness_check.py', (tree / S / 'harness_check.py').read_text() + '\n# m\n')
        version = self.place.version(tree); small = core.Version(tree, self.place.site, None, 40); items = {i['name']: i for i in version.items()}
        for item in items.values(): self.place.store(version, item, gate_gb='40')
        v = core.verdict(version); assert v['result'] == 'INCOMPLETE' and 'recorded-first' in v['not_run'] and 'hidden' not in v['not_run'] and 'truth' not in v['not_run'], core.show(v)
        v = core.verdict(small); assert v['result'] == 'PASS' and 'recorded-first' in v['less_memory'][40] and 'ACCEPTED WITH 40 GB' in core.show(v) and 'RAN WITH 40 GB' in core.show(v)
        self.place.store(version, items['recorded-first'], ok=False, why='out of memory', gate_gb='40')
        for x in (version, small): assert x.state(items['recorded-first'])[0] == 'failed'  # a failure counts for both
        self.place.store(version, items['recorded-first']); assert version.state(items['recorded-first'])[0] == 'passed' and core.verdict(small)['passed_on_retry']

    def test_a_run_that_was_not_collected_blocks(self):
        tree = self.place.copy('runs', '8'); write(tree / S / 'harness_check.py', (tree / S / 'harness_check.py').read_text() + '\n# r\n'); version = self.place.version(tree); items = version.items()
        for i in items: self.place.store(version, i)
        runs = Path(version.site['results']) / '_runs'; self.addCleanup(shutil.rmtree, runs, True); say = lambda: core.verdict(version)
        assert say()['result'] == 'PASS'
        write(runs / 'r1--n1.started.json', json.dumps({'run': 'r1--n1', 'node': 'n1', 'checks': {'truth': 'an older key'}})); assert say()['result'] == 'PASS'  # of files that this version does not have
        truth = next(i for i in items if i['name'] == 'truth'); write(runs / 'r2--n1.started.json', json.dumps({'run': 'r2--n1', 'node': 'n1', 'checks': {'truth': version.key(truth)}}))
        v = say(); assert v['result'] == 'INCOMPLETE' and 'results of run r2--n1 on node n1 were not collected' in core.show(v) and '1 runs not collected' in core.show(v).splitlines()[0]
        write(runs / 'r2--n1.collected.json', ''); assert say()['result'] == 'INCOMPLETE'
        write(runs / 'r2--n1.collected.json', '{"collected": "r2--n1"}'); assert say()['result'] == 'PASS'
        def waive(**w): write(tree / core.OWN / 'waivers.json', json.dumps({'version': 11, 'waivers': {'run:r4--n1': {'reason': 'the node was taken and its disk is gone', 'expires': 12, **w}}})); return self.place.version(tree)
        start = time.time(); write(runs / 'r4--n1.started.json', json.dumps({'run': 'r4--n1', 'node': 'n1', 'at': start, 'checks': {'truth': version.key(truth)}}))
        def ask(v):
            for i in v.items():
                if v.state(i)[0] == 'none': self.place.store(v, i)  # those that read waivers.json
            return core.verdict(v)
        v = ask(waive(node='n1')); assert v['result'] == 'INCOMPLETE' and 'not repeated in another run: truth' in core.show(v)  # its result is older than the run
        self.place.store(version, truth, run='r4--n1', seconds=0); assert ask(waive(node='n1'))['result'] == 'INCOMPLETE'
        self.place.store(version, truth, run='r5--n2', seconds=0); assert ask(waive(node='n9'))['result'] == 'INCOMPLETE'
        v = ask(waive(node='n1')); assert v['result'] == 'PASS' and 'WAIVED until version 12: node n1: the node was taken' in core.show(v), core.show(v)
        self.place.store(version, truth, ok=False, why='wrong', run='r5--n2', seconds=0); assert ask(waive(node='n1'))['result'] == 'FAILED'
        self.place.store(version, truth, run='r5--n2', seconds=0)
        write(runs / 'r3--n1.started.json', ''); assert say()['result'] == 'INCOMPLETE'

    def test_a_waiver_covers_its_reason_only(self):
        import types
        with tempfile.TemporaryDirectory() as d:
            only = '^a correct kernel does not pass: synccheck failed, checker_execution: .*must be 0 or 1, got 3.*racecheck failed, checker_execution: .*must be 0 or 1, got 3'
            write(Path(d) / 'waivers.json', json.dumps({'version': 11, 'waivers': {'case:barrier_phase_parity': {'reason': 'fixed in the next version', 'expires': 12, 'only': only}}}))
            allowed, problems, _ = core.waivers(types.SimpleNamespace(release=Path(d))); assert not problems
        phase = 'synccheck failed, checker_execution: engine: phase must be 0 or 1, got 3; racecheck failed, checker_execution: engine: phase must be 0 or 1, got 3'
        assert core.excused(allowed, 'case:barrier_phase_parity', 'a correct kernel does not pass: ' + phase)
        for other in (phase.replace('got 3', 'got 2'), phase.split(';')[0], phase.replace('must be 0 or 1', 'is lost', 1)):
            assert not core.excused(allowed, 'case:barrier_phase_parity', 'a correct kernel does not pass: ' + other), other
        assert not core.excused(allowed, 'case:barrier_phase_parity', 'check case:barrier_phase_parity of the version in use is gone')
        sys.modules.setdefault('runtime', types.SimpleNamespace(HERE=None, OUT=None, finish=None, gate=None)); import cases
        end = lambda s, v: {'status': s, 'report': {'verdict': v}}; expect = {'right': 'not passed'}; row = lambda a, b: {'error': '', 'checks': {'synccheck': a, 'racecheck': b}}
        assert cases.judge(expect, row(end('passed', 'error'), end('failed', 'error'))) and cases.judge(expect, row(end('passed', 'clean'), end('passed', 'clean'))) and not cases.judge(expect, row(end('failed', 'error'), end('failed', 'error')))

    def test_old_judge_results_expire(self):
        tree = self.place.copy('age', '3'); version = self.place.version(tree); item = next(i for i in version.items() if i['name'] == 'judge-rehearsal')
        assert version.state(item)[0] == 'passed'
        now = time.time; core.time.time = lambda: now() + 31 * 86400
        try: assert version.state(item)[0] == 'none'
        finally: core.time.time = now

    def test_a_check_that_opens_what_it_ignores_is_caught(self):
        version = self.place.version(); item = next(i for i in version.items() if i['name'] == 'recorded-first')
        assert version.ignored_reads(item, {f'{S}/harness_check.py'}) == [] and version.ignored_reads(item, {'AGENTS.md', f'{S}/remote_executor.py'}) == ['AGENTS.md']
        assert version.ignored_reads(item, {f'{A}/__pycache__/test_core.cpython-312.pyc'}) == [f'{A}/test_core.py']

    def test_the_list_of_opened_files_sees_child_processes(self):
        tmp = Path(tempfile.mkdtemp(dir=self.place.root))
        (tmp / 't').mkdir(); (tmp / 'o').mkdir(); (tmp / 't/data.txt').write_text('x'); (tmp / 't/link').symlink_to('data.txt')
        code = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'open(\"link\").read()'], check=True)"
        subprocess.run([sys.executable, '-c', code], cwd=tmp / 't', check=True, env={**os.environ, 'PYTHONPATH': str(Path(core.__file__).parent / 'audit'), 'RELEASE_AUDIT_TREE': str(tmp / 't'), 'RELEASE_AUDIT_OUT': str(tmp / 'o')})
        assert 'data.txt' in {line for p in (tmp / 'o').iterdir() for line in p.read_text().splitlines()}


if __name__ == '__main__':
    unittest.main()
