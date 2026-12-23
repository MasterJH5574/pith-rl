"""cancel_sandbox_steps.py cancels only the running sandbox steps of its own run."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cancel_sandbox_steps import select_steps

WORKER = ('srun --jobid={job} --exact --nodes=1 --ntasks=1 --cpus-per-task=4 --cpu-bind=cores --gres=none '
          '--mem=16384 --time=240 --job-name=pith-rl/tirx-enroot --input=0 --nodelist=fs-mbz-gpu-645 '
          '/bin/sh -c mkdir -p -m 700 -- "$0" || exit 1; "$@"; {state}/tirx-enroot-t6144yw3/sandbox unshare '
          '--user --map-root-user --mount --pid --mount-proc --fork --kill-child /venv/bin/python '
          '/repo/examples/tirx_agent/enroot_worker.py --enroot /usr/bin/enroot --rootfs /tmp/rootfs '
          '--state {state}/tirx-enroot-t6144yw3/sandbox --memory 17179869184 --timeout 180 --task add_rmsnorm '
          '--loader {{"libcuda.so.1": "/usr/local/cuda-13.4/lib64/stubs/libcuda.so"}} --task-files {{}}')
OURS = '/tmp/tirx-run-3872884.2128/output/workers'


def row(step, state=OURS, name='pith-rl/tirx-enroot', status='RUNNING', job='3872884'):
    return f'3744763_2.{step}|{name}|{status}|' + WORKER.format(job=job, state=state)


class SelectStepsTests(unittest.TestCase):
    def test_only_this_runs_running_sandbox_steps_are_selected(self):
        listing = '\n'.join([
            '3744763_2|PithTrain|RUNNING|sbatch array.sh',
            '3744763_2.extern|extern|RUNNING|',
            '3744763_2.2128|pith-rl/rollout-arm|RUNNING|srun --job-name=pith-rl/rollout-arm bash run.sh',
            row(2142), row(2143),
            row(2144, status='COMPLETED'), row(2145, status='CANCELLED by 4688'),
            # Another arm's sandboxes, on this node or with a step number that shares a prefix.
            row(1286, state='/tmp/tirx-run-3872884.1285/output/workers'),
            row(1287, state='/tmp/tirx-run-3872884.21280/output/workers'),
            # Another job's command line or another tool's step.
            row(1288, job='3966169'), row(1289, name='pith-rl/unit-tests'),
            # A second state directory of the run.
            row(2150, state='/elsewhere/3872884.2128'),
        ])
        self.assertEqual(select_steps(listing, '3872884', [OURS]), ['3872884.2142', '3872884.2143'])
        self.assertEqual(select_steps(listing, '3872884', [OURS + '/', '/elsewhere/3872884.2128']),
                         ['3872884.2142', '3872884.2143', '3872884.2150'])

    def test_no_state_directory_selects_nothing(self):
        with self.assertRaises(ValueError):
            select_steps(row(2142), '3872884', [''])
        with self.assertRaises(ValueError):
            select_steps(row(2142), '3872884', ['/'])


if __name__ == '__main__':
    unittest.main()
