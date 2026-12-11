"""Build the PTX ISA manual overlay with text forms of its figure-only layouts.

usage: python build_ptx_overlay.py --manual BASE/ptx_isa.rst --index BASE/INDEX.md --out DIR

Reads the image's manual and its manuals/INDEX.md (refusing any other bytes: BASE_SHA256), inserts
ptx_layouts.render_blocks()'s text block after each covered `.. figure::` directive (after the
figure's indented caption block, at the figure's indentation, so the RST still renders) and appends
a section listing the blocks to INDEX.md. Writes DIR/tirx-wiki/references/manuals/ptx_isa.rst and
DIR/tirx-wiki/references/manuals/INDEX.md. Deterministic: the same inputs give the same bytes.
"""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ptx_layouts  # noqa: E402

# The image 727db1697930's /opt/tirx-docs/tirx-wiki/references/manuals/ files.
BASE_SHA256 = {
    'ptx_isa.rst': 'b09411a5986aba39794486f47d6148f839642a0ac16119848fd085af93aa982a',
    'INDEX.md': 'be7684de814103fe326e56b2fa4fe7e36a73f2fa7c01beefe2ce2bafb632b6e0',
}
RELATIVE = Path('tirx-wiki/references/manuals')


def _indent(line):
    return len(line) - len(line.lstrip(' '))


def _heading(lines, at):
    """The nearest section title (rubric or numbered heading line) above line `at`."""
    for i in range(at, -1, -1):
        text = lines[i].strip()
        if text.startswith('.. rubric:: ') or (text[:1].isdigit() and '. \\ `' in text):
            title = text.removeprefix('.. rubric:: ')
            title = title.split('\\ `', 1)[1] if '\\ `' in title else title
            title = title.split(' <https://', 1)[0]
            number = text.removeprefix('.. rubric:: ').split('. \\', 1)[0]
            return f'{number}. {title}'.replace('``', '`')
    return ''


def insert_blocks(text, blocks):
    """(new text, [(tags, figure, heading, first line of the block in the new text)])."""
    lines = text.split('\n')
    out, placed, i = [], [], 0
    seen = set()
    while i < len(lines):
        line = lines[i]
        out.append(line)
        stripped = line.strip()
        if stripped.startswith('.. figure:: ') and i + 1 < len(lines) and lines[i + 1].strip().startswith('name: '):
            name = lines[i + 1].strip().removeprefix('name: ')
            if name in blocks:
                if name in seen:
                    raise ValueError(f'figure {name} appears twice')
                seen.add(name)
                base = _indent(line)
                j = i + 1
                while j < len(lines) and (not lines[j].strip() or _indent(lines[j]) > base):
                    j += 1
                # keep the trailing blank lines of the figure block before the insertion
                k = j
                while k > i + 1 and not lines[k - 1].strip():
                    k -= 1
                out.extend(lines[i + 1:k])
                tags, body = blocks[name]
                out.append('')
                start = len(out) + 1
                out.extend((' ' * base + b) if b else '' for b in body)
                placed.append((tags, name, _heading(lines, i), start))
                out.extend(lines[k:j])
                if k == j:
                    out.append('')
                i = j
                continue
        i += 1
    missing = sorted(set(blocks) - seen)
    if missing:
        raise ValueError(f'figures not found in the manual: {missing}')
    return '\n'.join(out), placed


def index_section(placed):
    rows = ['', '## Text forms of figure-only layouts', '',
            'Some layouts in `ptx_isa.rst` are drawn only as figures (image links). Each of the figures below',
            'is followed in `ptx_isa.rst` by a text block with the same layout, tagged `[text-layout: <tag>]`.',
            'Line numbers are those of this copy of the manual.', '',
            '| Line | Tag | Figure | Section |', '| --- | --- | --- | --- |']
    done = set()
    for tags, figure, heading, line in placed:
        key = (tuple(tags), heading)
        tag = ', '.join(f'`{t}`' for t in tags)
        rows.append(f'| {line} | {tag} | `{figure}` | {heading} |')
        done.add(key)
    return '\n'.join(rows) + '\n'


def build(manual, index):
    for path, name in ((manual, 'ptx_isa.rst'), (index, 'INDEX.md')):
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest != BASE_SHA256[name]:
            raise SystemExit(f'{path}: sha256 {digest} is not the pinned base {name} ({BASE_SHA256[name]})')
    text, placed = insert_blocks(Path(manual).read_text(), ptx_layouts.render_blocks())
    index_text = Path(index).read_text().rstrip('\n') + '\n' + index_section(placed)
    return text, index_text, placed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--manual', required=True)
    parser.add_argument('--index', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    text, index_text, placed = build(args.manual, args.index)
    target = Path(args.out) / RELATIVE
    target.mkdir(parents=True, exist_ok=True)
    (target / 'ptx_isa.rst').write_text(text)
    (target / 'INDEX.md').write_text(index_text)
    for name in ('ptx_isa.rst', 'INDEX.md'):
        print(hashlib.sha256((target / name).read_bytes()).hexdigest(), target / name)
    print(f'{len(placed)} blocks inserted')


if __name__ == '__main__':
    main()
