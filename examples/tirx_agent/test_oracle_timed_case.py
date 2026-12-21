"""The judge times a candidate on the last case its oracle yields (task_worker.check_cases,
staged_measure.run_cases): new cases must not change that case, or the calibrated reference_ms
stop matching what the workers time.

Compares the oracles of this tree with those at CALIBRATED (the commit the reference times were
measured against) and at CASES_ADDED (where the future-key, integer-sum, interior-padding and
page-edge cases were appended): the last case and every original case are byte-identical to
CALIBRATED, every added case to CASES_ADDED. Needs both commits in the local git history.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
BASE = 'setup/tirx-b200'
CALIBRATED = '66dc4690'
CASES_ADDED = '25543e6e'
SEEDS = (0, 1, 20261215)
# Oracle modules whose cases changed after CALIBRATED.
MODULES = ('gdn_prefill_reference', 'gdn_verify_reference', 'kda_prefill_reference', 'gemm_mlp_reference',
           'gemm_mlp_m128_n14336_k4096_reference', 'gemv_decode_reference',
           'gemv_decode_m16_n4096_k14336_reference', 'gqa_causal_prefill_reference',
           'gqa_prefill_d256_reference', 'gqa_window_attention_reference', 'grouped_fp8_gemm_reference',
           'paged_gqa_decode_reference')
# Original cases changed on purpose after CALIBRATED (not the timed one): compared with CASES_ADDED.
CHANGED = {('paged_gqa_decode_reference', 'newest_key_dominates')}
# Timed cases changed on purpose since, before the task had a reference_ms: {module: the cases that
# differ from both commits}. Paged decode now times fixed lengths (PagedGqaDecodeTests checks them),
# which also moves the random stream of the case drawn after the timed one.
RETIMED = {'paged_gqa_decode_reference': {'negative_scores', 'page_edge_peaks'}}

# Run in a fresh interpreter per tree, so modules of different trees never share sys.modules.
DIGEST = r'''
import hashlib, importlib, json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
module, seeds = sys.argv[2], json.loads(sys.argv[3])
oracle = importlib.import_module(module)
result = {}
for seed in seeds:
    digests = []
    for name, inputs in oracle.cases(seed):
        h = hashlib.sha256()
        for key in sorted(inputs):
            value = np.ascontiguousarray(inputs[key])
            h.update(f'{key}|{value.dtype.str}|{value.shape}|'.encode())
            h.update(value.tobytes())
        digests.append([name, h.hexdigest()])
    result[seed] = digests
print(json.dumps(result))
'''


def tree_at(commit, root):
    """The setup/tirx-b200 directory of `commit`, extracted under `root`."""
    git = ['git', '-C', str(REPO)]
    names = subprocess.run([*git, 'ls-tree', '--name-only', commit, f'{BASE}/'],
                           check=True, capture_output=True, text=True).stdout.split()
    for name in names:
        if name.endswith('.py'):
            path = Path(root) / commit / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(subprocess.run([*git, 'show', f'{commit}:{name}'], check=True, capture_output=True).stdout)
    return Path(root) / commit / BASE


def case_digests(tree, module):
    """{seed: [(case name, sha256 of its inputs)]} of `module`'s cases in `tree`."""
    out = subprocess.run([sys.executable, '-c', DIGEST, str(tree), module, json.dumps(SEEDS)],
                         check=True, capture_output=True, text=True).stdout
    return {int(seed): [tuple(case) for case in cases] for seed, cases in json.loads(out).items()}


class TimedCaseTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        for commit in (CALIBRATED, CASES_ADDED):
            if subprocess.run(['git', '-C', str(REPO), 'cat-file', '-e', f'{commit}^{{commit}}'],
                              capture_output=True).returncode:
                raise unittest.SkipTest(f'commit {commit} is not in the local history')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.trees = {commit: tree_at(commit, cls.tmp.name) for commit in (CALIBRATED, CASES_ADDED)}
        cls.trees['current'] = REPO / BASE

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_timed_and_original_cases_are_unchanged(self):
        for module in MODULES:
            with self.subTest(module=module):
                old, added, now = (case_digests(self.trees[t], module) for t in (CALIBRATED, CASES_ADDED, 'current'))
                for seed in SEEDS:
                    old_cases, added_cases, cases = dict(old[seed]), dict(added[seed]), dict(now[seed])
                    retimed = RETIMED.get(module, set())
                    # The timed case: same name and inputs as when reference_ms was calibrated.
                    self.assertEqual(now[seed][-1][0], old[seed][-1][0], (module, seed))
                    if not retimed:
                        self.assertEqual(now[seed][-1], old[seed][-1], (module, seed))
                    self.assertEqual(sorted(cases), sorted(added_cases), (module, seed))
                    for name, digest in cases.items():
                        if name in retimed:
                            continue
                        if name in old_cases and (module, name) not in CHANGED:
                            self.assertEqual(digest, old_cases[name], (module, seed, name))
                        else:
                            self.assertEqual(digest, added_cases[name], (module, seed, name))

    def test_a_retimed_task_has_no_reference_yet(self):
        """Once such a task is calibrated, pin its timed case to that commit instead of exempting it."""
        calibrated = json.loads((REPO / BASE / 'harness-calibration.json').read_text())['tasks'].values()
        for module in RETIMED:
            worker = module.replace('_reference', '_worker') + '.py'
            self.assertFalse([entry for entry in calibrated if entry['worker'] == worker], module)

    def test_task_case_lists_end_with_the_timed_case(self):
        def oracles(spec):
            """(module, cases) of every oracle in a task spec (default and per-shape)."""
            if isinstance(spec, dict):
                if 'module' in spec and 'cases' in spec:
                    yield spec['module'], spec['cases']
                for value in spec.values():
                    yield from oracles(value)
            elif isinstance(spec, list):
                for value in spec:
                    yield from oracles(value)
        for path in sorted((REPO / BASE / 'tasks').glob('*.json')):
            relative = f'{BASE}/tasks/{path.name}'
            shown = subprocess.run(['git', '-C', str(REPO), 'show', f'{CALIBRATED}:{relative}'],
                                   capture_output=True, text=True)
            if shown.returncode:
                continue  # a task added after CALIBRATED
            before = dict(oracles(json.loads(shown.stdout)))
            for module, cases in oracles(json.loads(path.read_text())):
                if module in before:
                    with self.subTest(task=path.name, module=module):
                        self.assertEqual(cases[-1], before[module][-1])
                        self.assertEqual([c for c in cases if c in before[module]], before[module])


if __name__ == '__main__':
    unittest.main()
