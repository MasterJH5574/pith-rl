"""Adapter to unmodified tirx-harness 0.1.3 benchmark_common.time_fn."""
import contextlib
import sys

TIMER_ID = 'tirx-harness-0.1.3-time-fn-v1'
BACKENDS = []


def samples_ms(function, args, *, number=50, repeat=3):
    import torch
    import tvm_ffi
    from harness_benchmark_common import time_fn

    samples = []
    with tvm_ffi.use_torch_stream(torch.cuda.current_stream()):
        for _ in range(repeat):
            # Upstream fallback diagnostics belong on stderr, not JSON stdout.
            with contextlib.redirect_stdout(sys.stderr):
                value, backend = time_fn(function, args, torch.device('cuda:0'), 3, number)
            samples.append(value)
            BACKENDS.append(backend)
    return samples
