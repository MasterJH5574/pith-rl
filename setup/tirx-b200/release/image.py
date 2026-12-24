"""image.py: the sandbox image is the one this checkout names, it holds what the checkout's build files say, and its own validation has passed
(site: image_done, a folder with one mark per part, and image_candidate, the build's name). Reads the extraction only."""
import hashlib, json, os
from pathlib import Path
from runtime import IMAGE, ROOTFS, SETUP, finish

rl, root, site, bad = SETUP / 'rl', Path(ROOTFS), json.loads(Path(os.environ['RELEASE_SITE']).read_text()), []
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_text())
release, runtime, config = load(rl / 'release.json'), load(SETUP / 'runtime.json'), load(rl / 'config.json')
name = 'stable010-enroot-' + IMAGE.removeprefix('sha256:')[:12]
if runtime['images'] != {'gemm': IMAGE} or not runtime['runtime_id'] == config['runtime_id'] == name: bad.append(f"the checkout names another image: {runtime['images']} {config['runtime_id']}")
if not runtime['harness_commit'] == release['harness_commit'] == (root / 'opt/harness-commit.txt').read_text().strip(): bad.append('the harness commits of runtime.json, release.json and the image differ')
if release['tirx_kernels']['commit'] not in (root / 'opt/tirx-kernels-build.json').read_text(): bad.append('the image was built from another tirx-kernels commit')
want = {p.name: sha(p) for p in (rl / 'tirx_lite_docs').glob('*.md')}
listed = load(root / 'opt/tirx-lite-readme.json').get('docs', {}).get('files', {})
if listed != want: bad.append('the tirx-lite documents that the image lists are not the checkout\'s')
places = [next(root.glob('opt/venv/lib/python3.*/site-packages/tirx_kernels/tirx_lite')), *(p.parent for p in (root / 'opt/tirx-docs').rglob('tirx_lite/README.md'))]
for d in places:
    if {p.name: sha(p) for p in (d / 'docs').glob('*.md')} != want or sha(d / 'README.md') != sha(rl / 'tirx_lite_README.md'): bad.append(f'/{d.relative_to(root)}: documents differ from the checkout')
bad += [f'a guide is baked into the image: {n}' for n in ('GEMM.md', 'ATTENTION.md') if (root / 'opt/tirx-docs' / n).exists()]
done = Path(site['image_done']); parts = ('1', '2', '3', 'numsim')
bad += [f"part {p} of the image's own validation has not passed ({site['image_candidate']})" for p in parts if not (done / f"{site['image_candidate']}-{p}").is_file()]
finish(not bad, '; '.join(bad), places=len(places), parts=parts)
