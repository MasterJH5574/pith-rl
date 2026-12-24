"""gpu_timing: how many copies of the arguments, their turns, in-place functions, and copies that do not fit."""
import contextlib
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
L2 = 132_644_864


class Array:
    """A TIRx array as gpu_timing sees one."""
    made, limit = 0, 10**9

    def __init__(self, shape, dtype, device):
        if Array.made >= Array.limit:
            raise RuntimeError('CUDAError: cuMemAlloc failed with error: out of memory')
        Array.made += 1
        self.shape, self.dtype, self.device, self.value = shape, dtype, device, None

    def copyto(self, other):
        other.value = self.value


@unittest.skipIf(torch is None, 'needs Torch')
class CopiesTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('gpu_timing_test', BASE / 'gpu_timing.py')
        self.timing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.timing)
        Array.made, Array.limit = 0, 10**9
        self.launches = []      # what each time_fn call timed
        harness = types.ModuleType('harness_benchmark_common')

        def time_fn(fn, args, device, warmup, iters):
            for _ in range(5 + warmup + iters):  # as FlashInfer's timer
                fn(*args)
            print('a diagnostic of the harness')
            return float(len(self.launches)), 'cupti'
        harness.time_fn = time_fn
        ffi = types.ModuleType('tvm_ffi')
        ffi.use_torch_stream = lambda stream: contextlib.nullcontext()
        tirx = types.ModuleType('tvm_tirx')
        tirx.runtime = types.SimpleNamespace(empty=Array)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(sys.modules, {'harness_benchmark_common': harness, 'tvm_ffi': ffi, 'tvm_tirx': tirx}))
        self.l2 = 1 << 20
        stack.enter_context(mock.patch.multiple(
            torch.cuda, get_device_properties=lambda index: types.SimpleNamespace(L2_cache_size=self.l2),
            synchronize=lambda: None, current_stream=lambda: None))

    def array(self, count, value=0):
        array = Array((count,), types.SimpleNamespace(bits=16, lanes=1), 'cuda')
        array.value = value
        return array

    def test_the_count(self):
        count = lambda size, launches=174: self.timing.copy_count(size, L2, launches)
        # silu_and_mul, gemm_mlp, gemv_decode, and the largest task, rope_kv_append
        self.assertEqual([count(b) for b in (37_748_736, 73_400_320, 134_873_088, 169_900_000)], [16, 8, 8, 8])
        self.assertEqual((count(1 << 30), count(4096), count(4096, 24), count(0)), (8, 174, 24, 1))
        for size in range(3_100_000, 400_000_000, 7_654_321):
            copies = count(size)
            self.assertGreaterEqual(copies * size, 4 * L2)
            self.assertLessEqual(copies * size, max(4 * L2 + 2 * size, 8 * size))
            self.assertGreaterEqual(copies, 8)

    def test_the_copies_take_turns_over_all_samples(self):
        given = (self.array(1 << 18, 'x'), 7, self.array(1 << 16, 'y'))  # 640 KiB: 8 copies in 1 MiB of L2
        seen = []
        samples = self.timing.samples_ms(lambda *args: seen.append(args), given, number=50)
        self.assertEqual((len(samples), len(seen), self.timing.BACKENDS), (3, 174, ['cupti'] * 3))
        turns = [id(args[0]) for args in seen]
        self.assertEqual(len(set(turns)), 8)
        self.assertEqual(turns, [turns[n % 8] for n in range(174)])  # so a copy rests for the seven others
        self.assertIn(id(given[0]), turns)
        self.assertEqual({(a.value, b, c.value) for a, b, c in seen}, {('x', 7, 'y')})
        self.assertEqual(len({frozenset((id(a), id(c))) for a, _, c in seen}), 8)  # the arguments of a copy stay together

    def test_a_diagnostic_may_set_the_count(self):
        given = (self.array(1 << 18),)
        self.assertEqual([len(self.timing.Copies(given, count=n).sets) for n in (1, 53)], [1, 53])

    def test_the_order_does_not_follow_the_allocation(self):
        orders = set()
        for _ in range(20):
            copies = self.timing.Copies((self.array(1 << 18, 'x'),))
            orders.add(tuple(sorted(range(len(copies.sets)), key=lambda n: id(copies.sets[n][0]))))
        self.assertGreater(len(orders), 1)

    def test_an_in_place_function_advances_every_copy_by_its_own_launches(self):
        self.l2 = 4096
        state, step = torch.zeros(1024), torch.ones(1024)

        def update(state, step):
            state += step
        copies = self.timing.Copies((state, step), number=50)
        self.timing.samples_ms(update, copies, number=50)
        self.assertEqual(len(copies.sets), 8)
        self.assertEqual(sorted(float(s[0]) for s, _ in copies.sets), [21] * 2 + [22] * 6)
        for state, step in copies.sets:
            self.assertEqual((state.unique().numel(), float(step.sum())), (1, 1024))

    def test_copies_that_do_not_fit_are_the_timer_s_failure(self):
        from .kcoral_evaluator import execution_kind
        given = (self.array(1 << 18),)
        Array.limit = 3
        with self.assertRaisesRegex(self.timing.TimingCopiesError, r'could not make 8 copies of the 0\.5 MB of arguments \(3 made\)') as raised:
            self.timing.samples_ms(self.fail, given, number=50)
        self.assertEqual(execution_kind(raised.exception), 'gpu_environment_error')  # ungraded

    def test_the_measures_make_the_copies_in_a_phase_of_ours(self):
        for name in ('task_worker.py', 'staged_measure.py'):
            text = (BASE / name).read_text()
            made, timed = text.index('copies = Copies('), text.index('samples_ms(executable, copies')
            self.assertEqual(text[:made].rsplit("phase('", 1)[1].split("'")[0], 'trusted_setup')
            self.assertEqual(text[:timed].rsplit("phase('", 1)[1].split("'")[0], 'candidate_timing')


if __name__ == '__main__':
    unittest.main()
