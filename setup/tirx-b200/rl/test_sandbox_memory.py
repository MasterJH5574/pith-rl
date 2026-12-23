import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import sandbox_memory
from sandbox_memory import check, megabytes, per_node, shares


NODE_MB = {1: 1612640, 2: 3225280}  # of 1,575 GB each


class SandboxMemoryTests(unittest.TestCase):
    def check(self, step_gb, slots, config=None, groups=None, nodes=None, arguments=(), **replaced):
        """step_gb: the GPU step's memory per node, or a list of each side's of a heterogeneous step."""
        nodes = nodes or len(slots)
        record = 'StepId=70_1.{} UserId=1 State=RUNNING NodeList={} Nodes=1 TRES=cpu=32,mem={}G,node={},gres/gpu=8 X=a\n'
        steps = ''.join(record.format(f'3+{i}', f'n{i}', gb, 1) for i, gb in enumerate(step_gb)) \
            if isinstance(step_gb, list) else record.format(3, 'n[0-1]', step_gb * nodes, nodes)
        lines = {'job': f'JobId=7 NumNodes={nodes} ReqTRES=cpu=1,mem=1M,node=1 AllocTRES=cpu=256,mem={NODE_MB[nodes]}M,'
                        f'node={nodes},billing=256,gres/gpu=16 Partition=x',
                 # Other steps of the job, one whose number starts with this one's.
                 'step': record.format(1, 'n0', 9, 1) + record.format(31, 'n0', 9, 1) + steps, **replaced}

        def show(kind, name):
            self.assertEqual(name, '7')
            if isinstance(lines[kind], Exception):
                raise lines[kind]
            return lines[kind]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config or {}))
            return check([{'node': f'n{i}', 'slots': n} for i, n in enumerate(slots) if n],
                         {'SLURM_JOB_ID': '7', 'SLURM_STEP_ID': '3', 'TIRX_RL_CONFIG': str(path),
                          **({'TIRX_GROUPS_IN_FLIGHT': groups} if groups else {})}, arguments, show)

    def refused(self, *args, **options):
        with self.assertRaises(RuntimeError) as error:
            self.check(*args, **options)
        return str(error.exception)

    def test_a_rollout_arm(self):
        self.assertEqual(self.check(300, [24]), [{'node': 'n0', 'beside_gb': 1274, 'needed_gb': 768, 'tool_sandboxes': 20}])
        refused = self.refused(1100, [24])
        for part in ('--mem=1100G leaves 475 GB of 1575 GB', '20 tool sandboxes of 32 GB', '2 CPU gates of 64g',
                     'need 768 GB', '--mem=806G or less', '"sandbox_memory"', 'at most 17g'):
            self.assertIn(part, refused)
        self.check(806, [24])
        self.refused(807, [24])
        self.check(1100, [24], {'sandbox_memory': '17g'})
        self.refused(1100, [24], {'sandbox_memory': '18g'})

    def test_the_two_node_training_layouts(self):
        # One group: every sandbox beside the engine, whatever the trainer's step has.
        self.assertEqual(self.check([1500, 300], [0, 24]),
                         [{'node': 'n1', 'beside_gb': 1274, 'needed_gb': 768, 'tool_sandboxes': 20}])
        self.refused([300, 1500], [0, 24])
        self.assertIn('n0: ', self.refused([1500, 300], [24, 0]))
        # Two groups: twenty tool sandboxes on each node.
        found = self.check([800, 300], [24, 24], groups='2')
        self.assertEqual([(n['node'], n['beside_gb'], n['tool_sandboxes']) for n in found], [('n0', 774, 20), ('n1', 1274, 20)])
        self.assertIn('n0: ', self.refused([1500, 300], [24, 24], groups='2'))
        # One memory for both nodes still works.
        self.check(800, [24, 24], groups='2')
        self.refused(1190, [24, 24], groups='2')

    def test_a_smaller_group_needs_less(self):
        for arguments in (['--n-samples-per-prompt', '4'], ['--x', '1', '--n-samples-per-prompt=4']):
            self.assertEqual(self.check(1190, [24], arguments=arguments)[0]['tool_sandboxes'], 4)
        self.refused(1190, [24], arguments=['--n-samples-per-prompt', '4', '--n-samples-per-prompt', '20'])

    def test_a_step_that_is_not_listed_on_the_node_gives_a_warning_without_other_steps(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(self.check([1500], [0, 24]))
        self.assertIn('the memory of step 7.3 on n1 is unknown', out.getvalue())
        self.assertIn('its TRES fields: none)', out.getvalue())

    def test_a_run_whose_memory_cannot_be_read_starts_with_a_warning(self):
        for kind, name in (('job', 'job 7'), ('step', 'step 7.3 on n0')):
            prefix = 'StepId=7.3 ' if kind == 'step' else ''
            for record, shown in ((prefix + 'Secret=' + 'x' * 600 + ' ReqTRES=cpu=1 TRES=cpu=1,mem=5X,node=1', 'ReqTRES=cpu=1 TRES=cpu=1,mem=5X,node=1'),
                                  (prefix + 'TRES=cpu=1,mem=5G,node=0', 'TRES=cpu=1,mem=5G,node=0'), ('slurm error', 'none'),
                                  (FileNotFoundError('scontrol'), 'none'),
                                  (subprocess.CalledProcessError(1, 'scontrol'), 'none'),
                                  (subprocess.TimeoutExpired('scontrol', 30), 'none')):
                with self.subTest(kind=kind, record=str(record)[:30]), contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertIsNone(self.check(1500, [24], **{kind: record}))
                self.assertIn(f'WARNING: the memory of {name} is unknown', out.getvalue())
                self.assertIn(f'its TRES fields: {shown})', out.getvalue())
                self.assertNotIn('Secret', out.getvalue())

    def test_a_scontrol_that_hangs_is_stopped(self):
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / 'scontrol'
            fake.write_text('#!/bin/sh\nexec sleep 30\n')
            fake.chmod(0o755)
            with mock.patch.dict('os.environ', PATH=f"{directory}:{os.environ['PATH']}"), \
                    mock.patch.object(sandbox_memory, 'SCONTROL_SECONDS', .2), self.assertRaises(subprocess.TimeoutExpired):
                sandbox_memory.scontrol('job', '7')

    def test_sandboxes_go_where_the_most_slots_are_free(self):
        self.assertEqual(shares([24], 20), [20])
        self.assertEqual(shares([24, 24], 40), [20, 20])
        self.assertEqual(shares([20, 10], 20), [15, 5])

    def test_sizes_and_unreadable_records(self):
        self.assertEqual([megabytes(s) for s in ('16g', '512m', '1612G', '1.5T')], [16384, 512, 1650688, 1572864])
        for record in ('JobId=7', 'TRES=cpu=1,node=1', 'TRES=cpu=1,mem=5X,node=1'):
            with self.assertRaises(ValueError):
                per_node(record)


if __name__ == '__main__':
    unittest.main()
