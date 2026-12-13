"""Text forms of the PTX manual's figure-only layouts (setup/tirx-b200/kb): CPU-only, no NumPy.

python3 -m unittest examples.tirx_agent.test_ptx_layouts -v

The manual cross-checks need the image's ptx_isa.rst: set PTX_ISA_MANUAL to it (with its INDEX.md
beside it), or run where /opt/tirx-docs holds it; they are skipped otherwise.
"""
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import sys
import unittest

KB = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/kb'


def load(name):
    if str(KB) not in sys.path:
        sys.path.insert(0, str(KB))
    spec = importlib.util.spec_from_file_location(f'{name}_under_test', KB / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


L = load('ptx_layouts')
MANUAL = Path(os.environ.get('PTX_ISA_MANUAL', '/opt/tirx-docs/tirx-wiki/references/manuals/ptx_isa.rst'))


def manual_formula(lines, figure):
    """The row/col formula clauses of the code block after `figure`: {'row': [(expr, cond)], 'col': ...}."""
    at = next(i for i, line in enumerate(lines) if line.strip() == f'name: {figure}')
    j = at
    while lines[j].strip() != '::':
        j += 1
    depth = len(lines[j]) - len(lines[j].lstrip())
    clauses, current = {'row': [], 'col': []}, None
    for line in lines[j + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= depth:
            break
        text = line.strip()
        if not text or re.match(r'(groupID|threadID_in_group)\s*=', text):
            continue
        match = re.match(r'(row|col)\s*=\s*(.*)', text)
        if match:
            current, text = match.group(1), match.group(2)
        split = re.split(r'\s+(?=for\s)|\s+(?=[Oo]therwise)', text, maxsplit=1)
        expression = split[0].strip()
        condition = split[1].strip() if len(split) > 1 else ''
        clauses[current].append((expression, condition))
    return clauses


def condition_holds(condition, letter, i):
    if not condition or re.fullmatch(r'for \w+i\s+where\s+i = \{.*\}', condition):
        return True
    if condition.lower() == 'otherwise':
        return None   # decided by the caller
    names = re.fullmatch(r'for ((?:[abc]\d+)(?:\s+and\s+[abc]\d+)*)', condition)
    if names:
        return f'{letter}{i}' in re.split(r'\s+and\s+', names.group(1))
    where = re.fullmatch(r'for \w+i\s+where\s+(.*)', condition)
    expression = where.group(1).replace('||', ' or ').replace('&&', ' and ')
    expression = re.sub(r'(?<![<>=!])=(?!=)', '==', expression)
    return bool(eval(expression, {}, {'i': i}))


def evaluate(clauses, letter, lane, i):
    g, t = lane >> 2, lane & 3
    value = None
    for expression, condition in clauses:
        holds = condition_holds(condition, letter, i)
        if holds is None:
            holds = value is None
        if holds and value is None:
            value = eval(expression.replace('groupID', 'g').replace('threadID_in_group', 't'), {}, {'g': g, 't': t, 'i': i})
    return value


class LayoutModel(unittest.TestCase):
    def test_every_mma_fragment_covers_its_matrix_once(self):
        for fragment in L.MMA_FRAGMENTS:
            with self.subTest(fragment.tag):
                coords = [fragment.coord(lane, i) for lane in range(32) for i in range(fragment.elements)]
                self.assertEqual(len(coords), fragment.rows * fragment.cols)
                self.assertEqual(set(coords), {(r, c) for r in range(fragment.rows) for c in range(fragment.cols)})

    def test_ldmatrix_and_tmem_maps_are_one_to_one(self):
        for trans in (False, True):
            cells = {L.ldmatrix_m8n8(lane, h, trans) for lane in range(32) for h in range(2)}
            self.assertEqual(len(cells), 64)
        cells = {L.ldmatrix_m16n16_trans(lane, r, b) for lane in range(32) for r in range(2) for b in range(4)}
        self.assertEqual(cells, {(r, c) for r in range(16) for c in range(16)})
        for shape, (fn, per_x1, lanes) in L.TMEM_SHAPES.items():
            for num in (1, 2, 4):
                with self.subTest(shape=shape, num=num):
                    regs = per_x1 * num
                    if shape == '16x32bx2':
                        cells = [fn(t, r, 64) for t in range(32) for r in range(regs)]
                    else:
                        cells = [fn(t, r) for t in range(32) for r in range(regs)]
                    self.assertEqual(len(set(cells)), 32 * regs)
                    self.assertTrue(all(0 <= lane < lanes
                                        for lane, _ in cells))

    def test_data_path_and_scale_factor_maps(self):
        self.assertEqual({L.layout_d_lane(m) for m in range(128)}, set(range(128)))
        for offset in (0, 16):
            lanes = {L.layout_f_lane(m, offset) for m in range(64)}
            self.assertEqual(len(lanes), 64)
            self.assertTrue(all(32 * (lane // 32) + offset <= lane < 32 * (lane // 32) + offset + 16 for lane in lanes))
        for vec, n in L.SCALE_VECS.items():
            for sf_id in {'1X': (0, 1, 2, 3), '2X': (0, 2), '4X': (0,)}[vec]:
                places = {L.scale_factor(m, j, sf_id) for m in range(128) for j in range(n)}
                self.assertEqual(len(places), 128 * n)
                self.assertTrue(all(byte < 4 for _, _, byte in places))


class Rendering(unittest.TestCase):
    def test_blocks_are_deterministic_and_tagged(self):
        first, second = L.render_blocks(), L.render_blocks()
        self.assertEqual(first, second)
        tags = [tag for tags, _ in first.values() for tag in tags]
        self.assertEqual(len(tags), len(set(tags)))
        for figure, (tags, lines) in first.items():
            with self.subTest(figure):
                self.assertTrue(lines[0].startswith('Text form of the figure above'))
                self.assertTrue(lines[0].endswith('::'))
                for tag in tags:
                    self.assertIn(f'[text-layout: {tag}]', lines[0])
                self.assertEqual(lines[1], '')
                self.assertTrue(all(not line or line.startswith('   ') for line in lines[2:]))

    def test_mma_grids_name_every_lane_and_element(self):
        for fragment in L.MMA_FRAGMENTS:
            with self.subTest(fragment.tag):
                _, lines = L.render_mma(fragment)
                text = '\n'.join(lines)
                for lane in range(32):
                    self.assertIn(f'T{lane}:', text)


@unittest.skipUnless(MANUAL.is_file(), 'the image manual is not available (set PTX_ISA_MANUAL)')
class AgainstManual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = MANUAL.read_text().split('\n')

    def test_mma_fragments_match_the_manual_text_formulas(self):
        for fragment in L.MMA_FRAGMENTS:
            with self.subTest(fragment.tag):
                clauses = manual_formula(self.lines, fragment.figure)
                letter = fragment.operand.lower()
                for lane in range(32):
                    for i in range(fragment.elements):
                        manual = (evaluate(clauses['row'], letter, lane, i), evaluate(clauses['col'], letter, lane, i))
                        self.assertEqual(fragment.coord(lane, i), manual, (lane, i, clauses))

    def test_overlay_inserts_every_block_after_its_figure(self):
        build = load('build_ptx_overlay')
        index = MANUAL.with_name('INDEX.md')
        if hashlib.sha256(MANUAL.read_bytes()).hexdigest() != build.BASE_SHA256['ptx_isa.rst']:
            self.skipTest('not the pinned base manual')
        text, index_text, placed = build.build(MANUAL, index)
        again = build.build(MANUAL, index)
        self.assertEqual((text, index_text), again[:2])
        out = text.split('\n')
        base = MANUAL.read_text()
        # Removing the inserted blocks gives the base manual back.
        blocks = L.render_blocks()
        self.assertEqual(len(placed), len(blocks))
        restored = []
        skip = set()
        for tags, figure, _, line in placed:
            body = blocks[figure][1]
            skip.update(range(line - 2, line - 1 + len(body)))  # the leading blank line and the block
        for number, line in enumerate(out):
            if number not in skip:
                restored.append(line)
        self.assertEqual('\n'.join(restored), base)
        for tags, figure, _, line in placed:
            self.assertIn(f'[text-layout: {tags[0]}]', out[line - 1])
            self.assertIn(f'| {line} |', index_text)
            figure_line = max(i for i in range(line) if out[i].strip().startswith('.. figure::'))
            self.assertEqual(out[figure_line + 1].strip(), f'name: {figure}')
            indent = len(out[figure_line]) - len(out[figure_line].lstrip())
            self.assertEqual(len(out[line - 1]) - len(out[line - 1].lstrip()), indent)


class OverlayMountTests(unittest.TestCase):
    def test_the_option_mounts_the_generated_manual_and_index(self):
        from . import task_registry
        generated = task_registry.BASE / 'kb/generated/ptx_layouts' / task_registry.MANUALS
        if not (generated / 'ptx_isa.rst').is_file():
            self.skipTest('the overlay is not built (build_ptx_overlay.py)')
        task = next(t for t in task_registry.tasks() if t not in task_registry.LEGACY_TASKS)
        mounts = task_registry.task_mounts(task, options=['ptx_layouts'])
        for name in ('ptx_isa.rst', 'INDEX.md'):
            self.assertEqual(mounts[f'/opt/tirx-docs/{task_registry.MANUALS}/{name}'], generated / name)
        self.assertFalse(any('/manuals/' in path for path in task_registry.task_mounts(task, options=[])))

if __name__ == '__main__':
    unittest.main()
