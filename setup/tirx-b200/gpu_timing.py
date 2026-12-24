"""Adapter to unmodified tirx-harness 0.1.3 benchmark_common.time_fn, timing on copies of the arguments in turn.

Every time of the judge is taken here: kernels, PyTorch references, start kernels and run_kernel --bench. time_fn writes
twice the L2 size before each launch, which leaves in L2 what a kernel cached with a higher priority. So consecutive
launches get other buffers: all arguments exist several times with the same contents, used in turn. A kernel that reads
only part of its arguments fills L2 more slowly than their size says, so there are never fewer than LEAST copies.
setup/tirx-b200/rl/measure_timer_resets.py compared the ways to do it, validate_timer.py checks this one."""
import contextlib
import math
import random
import sys

TIMER_ID = 'tirx-harness-0.1.3-time-fn-copies-v2'
BACKENDS = []
WARMUP = 3
LEAST = 8
UNTIMED = 5 + WARMUP    # launches of one sample beyond its `number`: FlashInfer's estimate, then the warm-up


class TimingCopiesError(RuntimeError):
    """The copies do not fit on the GPU, or could not be made: the timer's failure, never the kernel's."""


def copy_count(size, l2, launches):
    """How many copies of arguments of `size` bytes: twice the number that reaches twice the L2 size, at least LEAST;
    never more than there are launches. They take at most the larger of 4 * l2 + 2 * size and LEAST * size bytes."""
    if size <= 0:
        return 1
    return min(launches, max(LEAST, 2 * math.ceil(2 * l2 / size)))


def _bytes(value):
    """The size of an array argument (Torch's or TIRx's), 0 for a scalar."""
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if hasattr(value, 'copyto'):
        return (math.prod(value.shape) * value.dtype.bits * value.dtype.lanes + 7) // 8
    return 0


def _copy(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.clone()
    if hasattr(value, 'copyto'):
        from tvm_tirx import runtime
        copy = runtime.empty(value.shape, value.dtype, value.device)
        value.copyto(copy)
        return copy
    return value


class Copies:
    """The arguments and equal copies of them, for samples_ms(function, copies, number=, repeat=). Make it in one of
    our own phases, so that a failure here is not taken for the kernel's. launch() cannot tell a function which copy
    it gets, and their order is random, so the next one's address does not follow from this one's. `count` is for
    diagnostics: that many copies (1: the same buffers at every launch)."""

    def __init__(self, args, *, number=50, repeat=3, count=None):
        import torch
        self.size, self.used = sum(map(_bytes, args)), 0
        count = count or copy_count(self.size, torch.cuda.get_device_properties(0).L2_cache_size, repeat * (number + UNTIMED))
        self.sets = [tuple(args)]
        try:
            while len(self.sets) < count:
                self.sets.append(tuple(map(_copy, args)))
            torch.cuda.synchronize()
        except Exception as error:
            made, self.sets = len(self.sets), []
            raise TimingCopiesError(f'the timer could not make {count} copies of the {self.size / 1e6:.1f} MB of arguments '
                                    f'({made} made): {type(error).__name__}: {error}') from error
        random.SystemRandom().shuffle(self.sets)

    def launch(self, function):
        """Call `function` on the next copy."""
        current = self.sets[self.used % len(self.sets)]
        self.used += 1
        return function(*current)


def samples_ms(function, args, *, number=50, repeat=3):
    """`repeat` samples, each the median GPU time of `number` launches. args: the arguments, or Copies of them. An
    in-place function updates each copy in turn; the arguments given are one of the copies."""
    import torch
    import tvm_ffi
    from harness_benchmark_common import time_fn

    copies = args if isinstance(args, Copies) else Copies(args, number=number, repeat=repeat)
    samples = []
    with tvm_ffi.use_torch_stream(torch.cuda.current_stream()):
        for _ in range(repeat):
            # Upstream fallback diagnostics belong on stderr, not JSON stdout.
            with contextlib.redirect_stdout(sys.stderr):
                value, backend = time_fn(lambda: copies.launch(function), (), torch.device('cuda:0'), WARMUP, number)
            samples.append(value)
            BACKENDS.append(backend)
    return samples
