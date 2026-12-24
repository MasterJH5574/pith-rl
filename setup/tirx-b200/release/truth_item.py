"""truth_item.py: the messages about the small kernels of setup/tirx-b200/truth, made in the image by this checkout's gate, against the facts of each kernel."""
import asyncio, contextlib, io, json, re, sys, tarfile
from runtime import OUT, REPO, SETUP, STATE, finish, runtime

sys.path.insert(0, str(SETUP / 'truth'))
import in_sandbox, truth


LEFT_OUT = re.compile(r'(^|/)(__pycache__|release|start-kernels|kb/generated)(/|$)|\.jsonl$|/(remote_executor|measure_launcher|staged_measure)\.py$|/test_(?!core\.py|harness_messages\.py)\w+\.py$')


def pack(path, *folders):
    """The folders as the sandbox gets them: without what no message comes from (LEFT_OUT; items.json says the same)."""
    with tarfile.open(path, 'w:gz') as tar:
        for source, name in folders: tar.add(source, arcname=name, filter=lambda t: None if LEFT_OUT.search(t.name) else t)


(STATE / 'executor.json').write_text(json.dumps(runtime()))
pack(STATE / 'truth.tgz', (SETUP / 'truth', '.'))
pack(STATE / 'tree-new.tgz', (SETUP, 'setup/tirx-b200'), (REPO / 'examples/tirx_agent', 'examples/tirx_agent'))
asyncio.run(in_sandbox.main(REPO, STATE, STATE, 'new'))
found = OUT / 'found.json'; found.write_bytes((STATE / 'found-new.json').read_bytes())
told = json.loads(found.read_text()); text = io.StringIO()
with contextlib.redirect_stdout(text): false = truth.main(['check', str(found), '--tree', str(REPO)])
print(text.getvalue()); missing = sorted(truth.CORPUS.keys() - told.keys())
finish(not false and not missing, f'no answer for {missing}' if missing else 'false messages: ' + ' | '.join([l for l in text.getvalue().splitlines() if 'false' in l][:5]), kernels=len(told))
