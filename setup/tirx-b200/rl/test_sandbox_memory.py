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
        nodes = nodes or len(slots)
        lines = {'job': f'JobId=7 NumNodes={nodes} ReqTRES=cpu=1,mem=1M,node=1 AllocTRES=cpu=256,mem={NODE_MB[nodes]}M,'
                        f'node={nodes},billing=256,gres/gpu=16 Partition=x',
                 'step': f'StepId=7.3 UserId=1 State=RUNNING TRES=cpu=64,mem={step_gb * nodes}G,node={nodes},gres/gpu=16 Nodes=a',
                 **replaced}

        def show(kind, name):
            self.assertEqual(name, {'job': '7', 'step': '7.3'}[kind])
            if isinstance(lines[kind], Exception):
                raise lines[kind]
            return lines[kind]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text(json.dumps(config or {}))
            return check([{'node': f'n{i}', 'slots': n} for i, n in enumerate(slots)],
                         {'SLURM_JOB_ID': '7', 'SLURM_STEP_ID': '3', 'TIRX_RL_CONFIG': str(path),
                          **({'TIRX_GROUPS_IN_FLIGHT': groups} if groups else {})}, arguments, show)

    def refused(self, *args, **options):
        with self.assertRaises(RuntimeError) as error:
            self.check(*args, **options)
        return str(error.exception)

    def test_a_rollout_arm(self):
        self.assertEqual(self.check(800, [24]), [{'node': 'n0', 'beside_gb': 774, 'needed_gb': 704, 'tool_sandboxes': 20}])
        refused = self.refused(1100, [24])
        for part in ('--mem=1100G leaves 475 GB of 1575 GB', '20 tool sandboxes of 32 GB', '2 CPU gates of 32g',
                     'need 704 GB', '--mem=870G or less', '"sandbox_memory"', 'at most 20g'):
            self.assertIn(part, refused)
        self.check(870, [24])
        self.refused(871, [24])
        self.check(1100, [24], {'sandbox_memory': '20g'})
        self.refused(1100, [24], {'sandbox_memory': '21g'})

    def test_the_two_node_training_layouts(self):
        small = {'sandbox_memory': '16g'}
        # Node 0 alone takes the group: only it is listed.
        self.refused(1190, [24], nodes=2)
        self.assertEqual(self.check(1190, [24], small, nodes=2)[0]['needed_gb'], 384)
        self.assertIn('leaves 375 GB', self.refused(1200, [24], small, nodes=2))
        # Both nodes share it: ten sandboxes of 32 GB each.
        self.assertEqual([(n['tool_sandboxes'], n['needed_gb']) for n in self.check(1190, [12, 12])], [(10, 384)] * 2)
        self.refused(1200, [12, 12])
        self.check(1190, [24, 24])
        # Two groups.
        self.refused(1190, [24, 24], groups='2')
        self.check(1190, [24, 24], small, groups='2')

    def test_a_smaller_group_needs_less(self):
        for arguments in (['--n-samples-per-prompt', '4'], ['--x', '1', '--n-samples-per-prompt=4']):
            self.assertEqual(self.check(1190, [24], arguments=arguments)[0]['tool_sandboxes'], 4)
        self.refused(1190, [24], arguments=['--n-samples-per-prompt', '4', '--n-samples-per-prompt', '20'])

    def test_a_run_whose_memory_cannot_be_read_starts_with_a_warning(self):
        for kind, name in (('job', 'job 7'), ('step', 'step 7.3')):
            for record, shown in (('Secret=' + 'x' * 600 + ' ReqTRES=cpu=1 TRES=cpu=1,mem=5X,node=1', 'ReqTRES=cpu=1 TRES=cpu=1,mem=5X,node=1'),
                                  ('TRES=cpu=1,mem=5G,node=0', 'TRES=cpu=1,mem=5G,node=0'), ('slurm error', 'none'),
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
