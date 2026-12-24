"""rl/check_prompt_data.py: a run on a task or start kernel without a current reference time is refused at launch."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from . import start_kernel, task_registry

SCRIPT = task_registry.BASE / 'rl/check_prompt_data.py'
VARIANT = start_kernel.get_variant('gqa_varlen_prefill__start_slow_03325cde')


class CheckPromptDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.data = json.loads(task_registry.HARNESS_CALIBRATION.read_text())
        self.task_id = task_registry.get_task(VARIANT.task).shape().task_id
        self.base = {'task': VARIANT.task, 'task_id': self.task_id}

    def calibrated(self, reference=None):
        """A calibration that has this reference time for the variant's task, or has it pending."""
        self.data['tasks'].pop(self.task_id, None)
        self.data['pending'].pop(self.task_id, None)
        if reference is None:
            self.data['pending'][self.task_id] = {'todo': 'time it first'}
        else:
            self.data['tasks'][self.task_id] = {'control_ms': reference, 'pytorch_ms': 1., 'reference_ms': reference,
                                                  'reference_from': 'control'}
        path = self.directory / 'calibration.json'
        path.write_text(json.dumps(self.data))
        for module in (task_registry, start_kernel):
            patch = mock.patch.object(module, 'HARNESS_CALIBRATION', path)
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_task_runs_only_with_a_reference_time(self):
        for reference in (None, 0, float('nan')):
            self.calibrated(reference)
            with self.assertRaisesRegex(task_registry.UncalibratedTask, 'reference time'):
                start_kernel.require_row_timed(self.base)
        self.calibrated(.1)
        start_kernel.require_row_timed(self.base)
        with self.assertRaisesRegex(ValueError, 'another task_id'):
            start_kernel.require_row_timed({**self.base, 'task_id': 'x'})

    def test_a_start_kernel_runs_only_with_a_time_of_this_timer(self):
        row = {**self.base, 'start_kernel': VARIANT.id}
        self.calibrated(.1)
        for timer in ('another', VARIANT.latency_timer):
            self.data['timer_id'] = timer
            self.calibrated(.1)
            if timer == 'another':
                with self.assertRaisesRegex(task_registry.UncalibratedTask, f'{VARIANT.id} was timed with'):
                    start_kernel.require_row_timed(row)
                start_kernel.require_row_timed(self.base)
            else:
                start_kernel.require_row_timed(row)

    def test_the_script_names_every_refused_row(self):
        path = self.directory / 'rows.jsonl'
        path.write_text(json.dumps({'metadata': {'task': 'gemm', 'task_id': 'x'}}) + '\n')
        run = subprocess.run([sys.executable, str(SCRIPT), '--prompt-data', 'absent', '--prompt-data', str(path)],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn('REFUSED: no scored run on', run.stderr)
        self.assertIn('gemm', run.stderr)
        self.assertNotIn('Traceback', run.stderr)

    def test_the_launch_scripts_check_before_they_prepare_the_node(self):
        for name in ('cluster_rollout_bench.sh', 'cluster_one_step_pithtrain.sh'):
            text = (task_registry.BASE / 'rl' / name).read_text()
            self.assertLess(text.index('check_prompt_data.py'), text.index('node_local_output.sh "' if 'bench' in name else 'source setup'))


if __name__ == '__main__':
    unittest.main()
