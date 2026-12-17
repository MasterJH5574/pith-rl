import unittest

from sandbox_widths import apply


class SandboxWidthTests(unittest.TestCase):
    def test_unset_keeps_the_validated_widths(self):
        runtime = {'sandbox_cpus': 4}
        self.assertEqual(apply(runtime, {}), {'sandbox_cpus': 4, 'gate_cpus': 4})
        self.assertEqual(runtime, {'sandbox_cpus': 4})

    def test_the_variables_set_each_width(self):
        runtime = {'sandbox_cpus': 4}
        self.assertEqual(apply(runtime, {'TIRX_SANDBOX_CPUS': '2', 'TIRX_GATE_CPUS': '8'}),
                         {'sandbox_cpus': 2, 'gate_cpus': 8})
        self.assertEqual(runtime, {'sandbox_cpus': 2, 'gate_cpus': 8})
        runtime = {'sandbox_cpus': 4, 'gate_cpus': 8}
        self.assertEqual(apply(runtime, {'TIRX_SANDBOX_CPUS': '6'}), {'sandbox_cpus': 6, 'gate_cpus': 8})

    def test_unsupported_widths_are_refused(self):
        for value in ('3', '16', 'four', '-2'):
            with self.assertRaisesRegex(RuntimeError, 'supported sandbox CPU counts'):
                apply({'sandbox_cpus': 4}, {'TIRX_GATE_CPUS': value})


if __name__ == '__main__':
    unittest.main()
