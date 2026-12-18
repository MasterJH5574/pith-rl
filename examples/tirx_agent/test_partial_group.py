"""partial_group admits one group of the missing siblings, once: python3 -m unittest examples.tirx_agent.test_partial_group"""
import importlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock


class FakeRolloutDataSource:
    """slime's RolloutDataSource without the tokenizer: one group of n_samples_per_prompt per prompt."""

    def __init__(self, args):
        self.args = args
        self.dataset = args.rows or None
        self.sample_group_index = 0

    def get_samples(self, num_samples):
        groups = []
        for _ in range(num_samples):
            prompt = self.args.rows[self.sample_group_index % len(self.args.rows)]
            groups.append([(prompt, i) for i in range(self.args.n_samples_per_prompt)])
            self.sample_group_index += 1
        return groups


def load():
    stub = types.ModuleType('slime.data.data_source')
    stub.RolloutDataSource = FakeRolloutDataSource
    modules = {'slime': types.ModuleType('slime'), 'slime.data': types.ModuleType('slime.data'),
               'slime.data.data_source': stub}
    with mock.patch.dict(sys.modules, modules):
        for name in ('examples.tirx_agent.partial_group', 'examples.tirx_agent.one_step'):
            sys.modules.pop(name, None)
        return importlib.import_module('examples.tirx_agent.partial_group')


def args(siblings, rows=('gemm',), **overrides):
    values = dict(num_rollout=1, rollout_batch_size=1, n_samples_per_prompt=siblings, debug_rollout_only=True,
                  rows=list(rows))
    values.update(overrides)
    return SimpleNamespace(**values)


class RemainingSiblingsTests(unittest.TestCase):
    def setUp(self):
        self.module = load()

    def source(self, *a, **k):
        return self.module.RemainingSiblingsDataSource(args(*a, **k))

    def test_admits_one_group_of_the_missing_siblings_once(self):
        source = self.source(3)
        first = source.get_samples(6)  # the worker asks for as many groups as its concurrency allows
        self.assertEqual(len(first), 1)
        self.assertEqual([i for _, i in first[0]], [0, 1, 2])
        self.assertEqual(source.get_samples(6), [])

    def test_any_count_below_twenty(self):
        for siblings in (1, 19):
            self.assertEqual(len(self.source(siblings).get_samples(1)[0]), siblings)

    def test_refuses_a_full_or_empty_group_training_or_several_prompts(self):
        for bad in (dict(siblings=20), dict(siblings=0), dict(siblings=3, debug_rollout_only=False),
                    dict(siblings=3, num_rollout=2), dict(siblings=3, rollout_batch_size=2)):
            siblings = bad.pop('siblings')
            with self.assertRaises(ValueError, msg=str(bad)):
                self.module.RemainingSiblingsDataSource(args(siblings, **bad))
        with self.assertRaises(ValueError):
            self.module.RemainingSiblingsDataSource(args(3, rows=('gemm', 'attention')))


if __name__ == '__main__':
    unittest.main()
