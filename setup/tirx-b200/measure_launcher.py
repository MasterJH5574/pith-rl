"""Trusted measure launcher: imports before the GPU lease, the worker's measure step after it.

remote_executor.prepare_measure starts this in the measure sandbox during a cpu_only run, so
the request does not hold kcoral's GPU lease while Python starts and imports. Before ``go``
it must not touch the GPU (kcoral watches only its own process, not this one):

- It imports what the measure steps import, except modules that initialize CUDA on import
  (flashinfer.testing does; time_fn imports it after ``go``). Writes to stdout during the
  imports go to stderr, so stdout carries only the protocol and the worker's report.
- ``import tvm_ffi`` calls torch.cuda.is_available() (cuInit) to set up its optional Torch
  DLPack bridge. That setup is deferred with TVM_FFI_DISABLE_TORCH_C_DLPACK and run after
  ``go`` exactly as the import would have run it, so the worker sees the same state.
- A self-check then requires that Torch has not initialized CUDA and no /dev/nvidia* file is
  open; otherwise it exits with NOT_READY.

It prints one line, ``ready <json>``, and blocks on stdin. On ``go`` (sent under the GPU lease)
it runs the entry's own ``__main__`` with argv ``<entry> measure``, so the worker's report,
traceback and exit code are what a direct ``python <entry> measure`` would give. On EOF it
exits 0, and after go_timeout seconds without ``go`` it exits TIMED_OUT, in both cases
without touching the GPU.

usage: measure_launcher.py <entry> <go_timeout_seconds>
"""
import os
import sys
import time

TRUSTED = '/opt/trusted'
# The worker entries with a measure step (remote_executor.ENTRIES, with its registry task entries).
ENTRIES = {'probe_worker.py', 'b200_worker.py', 'factory_worker.py', 'gemm_2048_worker.py', 'attention_worker.py',
           'silu_and_mul_worker.py', 'add_rmsnorm_worker.py', 'mxfp8_quantize_worker.py', 'nvfp4_quantize_worker.py',
           'gdn_decode_worker.py', 'grouped_fp8_gemm_worker.py', 'gqa_window_attention_worker.py',
           'gqa_causal_prefill_worker.py', 'gqa_prefill_d256_worker.py', 'paged_gqa_decode_worker.py',
           'gemm_mlp_worker.py', 'fp8_blockwise_gemm_worker.py', 'gemm_swiglu_worker.py', 'gemv_decode_worker.py',
           'grouped_gemm_worker.py', 'gdn_verify_worker.py', 'gdn_prefill_worker.py',
           'kda_decode_worker.py', 'kda_prefill_worker.py',
           'gemm_mlp_m128_n14336_k4096_worker.py', 'gemv_decode_m16_n4096_k14336_worker.py',
           'silu_and_mul_t512_d14336_worker.py', 'add_rmsnorm_t768_d7168_worker.py',
           'mxfp8_quantize_t512_d14336_worker.py'}
# What the measure steps import, in their order; none of these initializes CUDA on import.
PRELOAD = ('numpy', 'ml_dtypes', 'torch', 'tvm_ffi', 'tvm_tirx', 'tvm_tirx.tirx', 'tvm_tirx.codegen',
           'harness_benchmark_common', 'gpu_timing', 'factory_contract', 'attention_reference')
DEFER_BRIDGE = 'TVM_FFI_DISABLE_TORCH_C_DLPACK'
BAD_USAGE, NOT_READY, TIMED_OUT = 2, 75, 124


def _preload():
    """Import PRELOAD with fd 1 pointed at stderr; return (imported, failed) names.

    A module that fails here is left out of sys.modules, so the worker's own import after
    ``go`` fails (or succeeds) just as it does without the launcher.
    """
    import importlib
    imported, failed = [], {}
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        for name in PRELOAD:
            try:
                importlib.import_module(name)
                imported.append(name)
            except Exception as error:
                failed[name] = type(error).__name__
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)
    return imported, failed


def gpu_touched():
    """Evidence that this process has touched the GPU: Torch's CUDA state and driver files."""
    found = {}
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        found['torch_cuda_initialized'] = True
    devices = []
    for fd in os.listdir('/proc/self/fd'):
        try:
            target = os.readlink(f'/proc/self/fd/{fd}')
        except OSError:
            continue  # the descriptor listdir itself used
        if target.startswith('/dev/nvidia'):
            devices.append(target)
    if devices:
        found['nvidia_files'] = sorted(devices)
    return found


def _restore_bridge():
    """Run the tvm_ffi bridge setup its import skipped, as the import would have."""
    bridge = sys.modules.get('tvm_ffi._optional_torch_c_dlpack')
    if bridge is not None:
        bridge._LIB = bridge.load_torch_c_dlpack_extension()
        bridge.patch_torch_cuda_stream_protocol()


def _wait_for_go(timeout):
    """'go', 'eof', 'timeout' or the unexpected line."""
    import select
    readable, _, _ = select.select([sys.stdin], [], [], timeout)
    if not readable:
        return 'timeout'
    line = sys.stdin.readline()
    return 'eof' if line == '' else line.strip()


def main(argv):
    if len(argv) != 3 or argv[1] not in ENTRIES:
        print('measure_launcher: usage: measure_launcher.py <entry> <go_timeout_seconds>', file=sys.stderr)
        return BAD_USAGE
    entry, go_timeout = argv[1], float(argv[2])
    started = time.monotonic()
    deferred = DEFER_BRIDGE not in os.environ
    if deferred:
        os.environ[DEFER_BRIDGE] = '1'
    imported, failed = _preload()
    if deferred:
        del os.environ[DEFER_BRIDGE]
    touched = gpu_touched()
    if touched:
        print('measure_launcher: the GPU was touched before go: ' + repr(touched), file=sys.stderr)
        return NOT_READY
    import json
    print('ready ' + json.dumps({'import_seconds': round(time.monotonic() - started, 3),
                                 'imported': imported, 'failed': failed,
                                 'bridge_deferred': deferred}), flush=True)
    command = _wait_for_go(go_timeout)
    if command == 'eof':
        return 0
    if command == 'timeout':
        print(f'measure_launcher: no go within {go_timeout:g} s', file=sys.stderr)
        return TIMED_OUT
    if command != 'go':
        print('measure_launcher: unexpected command ' + repr(command[:80]), file=sys.stderr)
        return BAD_USAGE
    if deferred:
        _restore_bridge()
    import runpy
    path = os.path.join(TRUSTED, entry)
    sys.argv = [path, 'measure']
    runpy.run_path(path, run_name='__main__')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
