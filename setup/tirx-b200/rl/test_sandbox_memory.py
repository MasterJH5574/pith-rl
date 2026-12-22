import json
from pathlib import Path
import tempfile
import unittest

from sandbox_memory import check, megabytes, per_node, shares


class SandboxMemoryTests(unittest.TestCase):
    def check(self, step, slots, config=None, groups=None, nodes=None):
        nodes = nodes or len(slots)
        lines = {'job': f'JobId=7 NumNodes={nodes} ReqTRES=cpu=1,mem=1M,node=1 AllocTRES=cpu=256,mem={1612 * nodes}G,'
                        f'node={nodes},billing=256,gres/gpu=16 Partition=x',
                 'step': f'StepId=7.3 UserId=1 State=RUNNING TRES=cpu=64,mem={step * nodes}G,node={nodes},gres/gpu=16 Nodes=a'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config or {}))
            return check([{'node': f'n{i}', 'slots': n} for i, n in enumerate(slots)],
                         {'SLURM_JOB_ID': '7', 'SLURM_STEP_ID': '3', 'TIRX_RL_CONFIG': str(path),
                          **({'TIRX_GROUPS_IN_FLIGHT': groups} if groups else {})},
                         lambda kind, name: lines[kind] if name == {'job': '7', 'step': '7.3'}[kind] else self.fail(name))

    def test_a_rollout_arm(self):
        self.assertEqual(self.check(800, [24]), [{'node': 'n0', 'beside_gb': 812, 'needed_gb': 704, 'tool_sandboxes': 20}])
        with self.assertRaises(RuntimeError) as refused:
            self.check(1100, [24])
        for part in ('--mem=1100G leaves 512 GB of 1612 GB', '20 tool sandboxes of 32 GB', '2 CPU gates of 32g',
                     'need 704 GB', '--mem=908G or less', '"sandbox_memory"', 'at most 22g'):
            self.assertIn(part, str(refused.exception))
        self.check(908, [24])
        self.check(1100, [24], {'sandbox_memory': '22g'})
        with self.assertRaises(RuntimeError):
            self.check(1100, [24], {'sandbox_memory': '23g'})

    def test_the_two_node_training_layout(self):
        with self.assertRaises(RuntimeError):
            self.check(1200, [24], nodes=2)  # node 0 alone takes the group: only it is listed
        self.assertEqual(self.check(1200, [24], {'sandbox_memory': '16g'}, nodes=2)[0]['needed_gb'], 384)
        self.assertEqual([n['tool_sandboxes'] for n in self.check(1200, [12, 12])], [10, 10])
        with self.assertRaises(RuntimeError):
            self.check(1200, [24, 24], groups='2')
        self.check(1200, [24, 24], {'sandbox_memory': '16g'}, groups='2')

    def test_sandboxes_go_where_the_most_slots_are_free(self):
        self.assertEqual(shares([24], 20), [20])
        self.assertEqual(shares([24, 24], 40), [20, 20])
        self.assertEqual(shares([20, 10], 20), [15, 5])

    def test_sizes_and_unreadable_records(self):
        self.assertEqual([megabytes(s) for s in ('16g', '512m', '1612G', '1.5T')], [16384, 512, 1650688, 1572864])
        for record in ('JobId=7', 'TRES=cpu=1,node=1', 'TRES=cpu=1,mem=5X,node=1'):
            with self.assertRaises(RuntimeError):
                per_node(record)


if __name__ == '__main__':
    unittest.main()
