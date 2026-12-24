"""truth_item.py: the messages about the small kernels of setup/tirx-b200/truth, made in the image by this checkout's gate, against the facts of each kernel."""
import asyncio, contextlib, gzip, io, json, re, sys, tarfile
from runtime import OUT, REPO, SETUP, STATE, finish, runtime

sys.path.insert(0, str(SETUP / 'truth'))
import in_sandbox, truth


def pack(path, *folders):
    """The folders as the sandbox gets them: without the release check, whose texts are no part of a run."""
    with tarfile.open(path, 'w:gz') as tar:
        for source, name in folders:
            tar.add(source, arcname=name, filter=lambda t: None if '__pycache__' in t.name or '/release' in t.name or '/kb/generated' in t.name or '/start-kernels' in t.name or re.search(r'/test_(?!core\.py|harness_messages\.py)\w+\.py$', t.name) else t)


(STATE / 'executor.json').write_text(json.dumps(runtime()))
pack(STATE / 'truth.tgz', (SETUP / 'truth', '.'))
pack(STATE / 'tree-new.tgz', (SETUP, 'setup/tirx-b200'), (REPO / 'examples/tirx_agent', 'examples/tirx_agent'))
asyncio.run(in_sandbox.main(REPO, STATE, STATE, 'new'))
found = OUT / 'found.json'; found.write_bytes(gzip.decompress((STATE / 'found-new.json.gz').read_bytes()))
told = json.loads(found.read_text()); text = io.StringIO()
with contextlib.redirect_stdout(text): false = truth.main(['check', str(found), '--tree', str(REPO)])
print(text.getvalue()); missing = sorted(truth.CORPUS.keys() - told.keys())
finish(not false and not missing, f'no answer for {missing}' if missing else 'false messages: ' + ' | '.join([l for l in text.getvalue().splitlines() if 'false' in l][:5]), kernels=len(told))
