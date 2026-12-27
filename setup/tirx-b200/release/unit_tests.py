"""unit_tests.py rest | oracles | own (the release check's own test): the checkout's tests that need no sandbox, each module (of the oracles each class) in a process of its own, with the image's
files where a test reads them. A failed one is run once more and told. Skipped tests are told by name, but for those that image_tests.py runs in the image.
"rest" also fails when a test file exists that neither this nor image_tests.py runs: a new test file cannot be forgotten.
A stopped run goes on: what passed is kept beside the results of its key (RELEASE_KEEP), so only the others run again. Each row also has the files that were open by then,
and they count as opened by the run that goes on: step.py judges every file that a result depends on."""
import asyncio, glob, json, os, re, sys, unittest
from pathlib import Path
import image_tests as inside
from runtime import OUT, REPO, ROOTFS, SETUP, finish, side_by_side

AGENT = REPO / 'examples/tirx_agent'
# Large arrays: these run in the part with the most memory. By name, so that the oracles of a new task are among them.
ORACLES = [*sorted(p.stem for p in AGENT.glob('test_*_oracle*.py')), 'test_b200_numerics']
M = Path(ROOTFS or '/none') / 'opt/tirx-docs/tirx-wiki/references'
ENV = {k: v for k, v in os.environ.items() if k not in ('TIRX_KNOWLEDGE_BASE', 'TIRX_SANDBOX_BACKEND')}  # tests expect the defaults and set what they need
ENV.update(TIRX_KB_TREE=str(M / 'repos/tirx-kernels'), TIRX_KB_DOCS=f'{ROOTFS}/opt/tirx-docs', PTX_ISA_MANUAL=str(M / 'manuals/ptx_isa.rst'),
           TIRX_HARNESS_NUMSIM=next(iter(glob.glob(f'{ROOTFS}/opt/venv/lib/python3.*/site-packages/tirx_harness/numsim')), ''))
ENV['PYTHONPATH'] = f"{REPO}:{ENV.get('PYTHONPATH', '')}"


def work(part):
    """[(label, folder, unittest name)]"""
    # The second reads every Python file below setup/, so also what "rest" does not depend on: the release check's own.
    if part == 'own': return [('release/test_core', SETUP / 'release', 'test_core'), ('release/test_drive', SETUP / 'release', 'test_drive'), ('judge requests', REPO, 'examples.tirx_agent.test_slot_holds.HolderTests.test_every_caller_names_its_kind')]
    agent = [p.stem for p in sorted(AGENT.glob('test_*.py'))]
    if part == 'oracles':
        out = []
        for m in ORACLES:
            assert m in agent, f'{m} is gone'
            classes = re.findall(r'^class (\w+)\(.*(?:TestCase|Tests?|Oracle\w*)\b.*\):', (AGENT / f'{m}.py').read_text(), re.M)
            loaded = {type(t).__name__ for t in flat(unittest.defaultTestLoader.loadTestsFromName(f'examples.tirx_agent.{m}'))}
            out += [(f'{m}.{c}', REPO, f'examples.tirx_agent.{m}.{c}') for c in sorted(loaded)]; assert loaded, (m, classes)
        return out
    out = [(m, REPO, f'examples.tirx_agent.{m}') for m in agent if m not in ORACLES and m not in inside.CONTRACT]
    out += [(f'rl/{p.stem}', SETUP / 'rl', p.stem) for p in sorted((SETUP / 'rl').glob('test_*.py'))]
    out += [('test_optimization_resume', SETUP, 'test_optimization_resume')]
    return out


def opened():
    """The files of the checkout that this run's processes have opened so far (audit/)."""
    return sorted({l for f in Path(os.environ['RELEASE_AUDIT_OUT']).iterdir() for l in f.read_text(errors='replace').splitlines()})


def flat(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite): yield from flat(t)
        else: yield t


async def main():
    part = sys.argv[1]; bad, again, skipped, count, forgotten, before = [], [], [], [0], [], set()
    if part == 'rest': forgotten = sorted({p.stem for p in SETUP.glob('test_*.py')} - {*inside.GATE, *inside.DATA, 'test_optimization_resume'})
    in_image = {n.split('.')[1] for n in inside.AGENT if '.' in n} | {n.split('.')[0] for n in inside.AGENT if '.' not in n} | {n.split('.')[-1] for n in inside.AGENT}

    async def one(label, folder, name):
        kept = Path(os.environ['RELEASE_KEEP']) / f"{label.replace('/', '-').replace(' ', '-')}.json"
        if kept.is_file():
            row = json.loads(kept.read_text()); count[0] += row['tests']; skipped.extend(row['skipped']); again.extend([label] * row['again']); before.update(row['opened'])
            print(label, 'passed before:', row['tests'], 'tests', flush=True); return
        for n in (1, 2):
            p = await asyncio.create_subprocess_exec(sys.executable, '-m', 'unittest', '-v', name, cwd=folder, env=ENV, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
            text = (await p.communicate())[0].decode(errors='replace'); (OUT / f"{label.replace('/', '-')}.{n}.txt").write_text(text)
            failed = [l[:170] for l in text.splitlines() if l.startswith(('ERROR: ', 'FAIL: '))]
            raised = sorted({l[:300] for l in text.splitlines() if re.match(r'[\w.]*(Error|Exception)\b', l)})
            print(label, 'try', n, 'exit', p.returncode, *failed[:4], flush=True)
            if p.returncode == 0: break
        if p.returncode: bad.append(f"{label}: {len(failed)} tests: {'; '.join(raised[:3]) or text[-300:]} | {failed[:3]}")
        elif n == 2: again.append(label)
        ran, own = int((re.search(r'^Ran (\d+)', text, re.M) or [0, 0])[1]), []; count[0] += ran
        for test, where, why in re.findall(r'^(\w+) \(([\w.]+)\)(?:\n[^\n]*?)? \.\.\. skipped (.*)$', text, re.M):
            if not in_image & {*where.split('.')}: own.append(f'{where} ({why[:80]})')
        skipped.extend(own)
        if p.returncode == 0:
            tmp = kept.with_suffix('.new'); tmp.write_text(json.dumps({'tests': ran, 'skipped': own, 'again': n == 2, 'opened': opened()})); os.replace(tmp, kept)
    todo = work(part); await side_by_side([one(*w) for w in todo], 8 if part == 'oracles' else 4)
    if before: (Path(os.environ['RELEASE_AUDIT_OUT']) / 'kept').write_text('\n'.join(sorted(before)) + '\n')
    if forgotten: bad.append(f'no part of the release check runs {forgotten}')
    finish(not bad, f'{len(bad)} of {len(todo)} failed: ' + ' | '.join(bad[:6]), [f'passed only on the second try: {" ".join(again)}'] * bool(again) + [f'skipped: {s}' for s in sorted(set(skipped))], tests=count[0], skipped=skipped)


if __name__ == '__main__':
    asyncio.run(main())
