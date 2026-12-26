"""Trusted measure launcher: imports before the GPU lease, the worker's measure step after it.

remote_executor.prepare_measure starts this in the measure sandbox during a cpu_only run, so
the request does not hold kcoral's GPU lease while Python starts and imports. Before ``go``
it must not touch the GPU (kcoral watches only its own process, not this one):

- It imports what the measure steps import, except modules that initialize CUDA on import
  (flashinfer.testing does; time_fn imports it after ``go``). Stdout carries only the protocol
  and the worker's report (_own_stdout).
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

Staged (a registry entry, given its oracle module): before ``ready`` it also runs
staged_measure.plan, the CPU part of task_worker.measure (seed, cases, float64 reference, initial
buffers), and the self-check covers it; on ``go`` it runs staged_measure.measure on that plan and
prints its report as the entry's ``print(json.dumps(main(oracle)))`` would.

usage: measure_launcher.py <entry> <go_timeout_seconds> [<oracle module>]
"""
import os
import sys
import time

TRUSTED = '/opt/trusted'
# The worker entries with a measure step (remote_executor.ENTRIES, with its registry task entries).
ENTRIES = {'probe_worker.py',
           'gemm_worker.py', 'gemm_1024_worker.py', 'gemm_2048_worker.py',
           'silu_and_mul_worker.py', 'add_rmsnorm_worker.py', 'mxfp8_quantize_worker.py', 'nvfp4_quantize_worker.py',
           'gdn_decode_worker.py', 'grouped_fp8_gemm_worker.py', 'gqa_window_attention_worker.py',
           'gqa_causal_prefill_worker.py', 'gqa_prefill_d256_worker.py', 'paged_gqa_decode_worker.py',
           'gemm_mlp_worker.py', 'fp8_blockwise_gemm_worker.py', 'gemm_swiglu_worker.py', 'gemv_decode_worker.py',
           'grouped_gemm_worker.py', 'gdn_verify_worker.py', 'gdn_prefill_worker.py',
           'kda_decode_worker.py', 'kda_prefill_worker.py',
           'mxfp8_gemm_worker.py', 'nvfp4_gemm_worker.py',
           'gemm_bf16_nvfp4_worker.py', 'gemm_bf16_nvfp4_m128_n17920_k5120_worker.py',
           'gemm_bf16_fp8_worker.py',
           'top_k_varlen_worker.py',
           'paged_gqa_decode_fp8kv_worker.py',
           'mla_decode_worker.py',
           'gqa_varlen_prefill_worker.py',
           'rope_kv_append_worker.py',
           'video_qkv_projection_worker.py',
           'attention_residual_worker.py',
           'attention_residual_m2048_k2_h7168_worker.py',
           'causal_conv_silu_worker.py',
           'causal_conv_silu_n2048_t4096_c5376_w4_worker.py',
           'block_sparse_attention_worker.py',
           'block_sparse_attention_t16380_h4_d128_worker.py',
           'top_k_top_p_worker.py',
           'moe_routing_worker.py',
           'gemm_mlp_m128_n14336_k4096_worker.py', 'gemv_decode_m16_n4096_k14336_worker.py',
           'silu_and_mul_t512_d14336_worker.py', 'add_rmsnorm_t768_d7168_worker.py',
           'mxfp8_quantize_t512_d14336_worker.py', 'nvfp4_quantize_t512_d14336_worker.py',
           'paged_gqa_decode_b64_hq32_hkv8_d128_p16_worker.py',
           'gqa_window_attention_s8192_hq4_hkv1_d256_w512_worker.py', 'grouped_mxfp8_gemm_worker.py'}
# What the measure steps import, in their order; none of these initializes CUDA on import.
PRELOAD = ('numpy', 'ml_dtypes', 'torch', 'tvm_ffi', 'tvm_tirx', 'tvm_tirx.tirx', 'tvm_tirx.codegen',
           'harness_benchmark_common', 'gpu_timing', 'factory_contract')
# The judge-only module of the staged measure (remote_executor.STAGED).
STAGED = 'staged_measure'
DEFER_BRIDGE = 'TVM_FFI_DISABLE_TORCH_C_DLPACK'
QUICK_EXIT_ENV = 'TIRX_QUICK_EXIT'  # remote_executor sets it for a request that asks (manifest quick_exit)
BAD_USAGE, NOT_READY, TIMED_OUT = 2, 75, 124


def _own_stdout():
    """The process's stdout as a file of our own, for the protocol and the report. fd 1 goes to stderr from here on, so
    nothing that a library prints, also from C and also when the process ends, can mix with them."""
    sys.stdout.flush()
    own = os.fdopen(os.dup(1), 'w')
    os.dup2(2, 1)
    return own


def _drop_stdout():
    """fd 1 at /dev/null: from the kernel's load on, what is printed there reaches neither the report nor stderr, where
    the phase lines and the CUDA errors are read."""
    sys.stdout.flush()
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.close(null)


def _preload():
    """Import PRELOAD; return (imported, failed) names.

    A module that fails here is left out of sys.modules, so the worker's own import after
    ``go`` fails (or succeeds) just as it does without the launcher.
    """
    import importlib
    imported, failed = [], {}
    for name in PRELOAD:
        try:
            importlib.import_module(name)
            imported.append(name)
        except Exception as error:
            failed[name] = type(error).__name__
    return imported, failed


def _plan(oracle):
    """staged_measure.plan for this oracle, and its timing for the ready line.
    An exception propagates: the launcher then exits before ready, as the measure would have."""
    import importlib
    return importlib.import_module(STAGED).planned(oracle)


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


def quick_exit():
    """With QUICK_EXIT_ENV set, end this process now with code 0: its output is written, and the libraries' own teardown,
    which holds the GPU for 0.6 s, is left out (the driver frees what a process had when it ends, however it ends). Returns
    without the switch, or when the output could not be written: the normal end then tells. measure_launcher.py and
    run_kernel.py hold the same copy (test_quick_exit)."""
    if os.environ.get(QUICK_EXIT_ENV) != '1':
        return
    import ctypes
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        if ctypes.CDLL(None).fflush(None):  # what C and C++ code printed
            return
    except Exception:
        return
    os._exit(0)


def main(argv):
    if (len(argv) not in (3, 4) or argv[1] not in ENTRIES
            or (len(argv) == 4 and not argv[3].isidentifier())):
        print('measure_launcher: usage: measure_launcher.py <entry> <go_timeout_seconds> [<oracle module>]',
              file=sys.stderr)
        return BAD_USAGE
    entry, go_timeout = argv[1], float(argv[2])
    oracle = argv[3] if len(argv) == 4 else None
    started = time.monotonic()
    own = _own_stdout()
    deferred = DEFER_BRIDGE not in os.environ
    if deferred:
        os.environ[DEFER_BRIDGE] = '1'
    imported, failed = _preload()
    if deferred:
        del os.environ[DEFER_BRIDGE]
    staged = None
    if oracle is not None:
        plan, staged = _plan(oracle)

    def begin():
        """After go, before the measure."""
        if oracle is not None:
            mark = sys.modules[STAGED].mark  # phase times, for the records only
            mark('go')
        if deferred:
            _restore_bridge()
        if oracle is not None:
            mark('bridge_ready')

    def finish(report):
        print(json.dumps(report), file=own, flush=True)
        sys.modules[STAGED].mark('printed')
        if report.get('failure_kind') != 'execution':  # after a CUDA error the process ends as always
            quick_exit()

    import json
    _drop_stdout()  # before parallel_check, whose processes inherit it
    parallel = sys.modules[STAGED].parallel_check(plan, begin, finish) if oracle is not None else None
    touched = gpu_touched()
    if touched:
        print('measure_launcher: the GPU was touched before go: ' + repr(touched), file=sys.stderr)
        return NOT_READY
    ready = {'import_seconds': round(time.monotonic() - started, 3), 'imported': imported, 'failed': failed,
             'bridge_deferred': deferred}
    if staged is not None:
        ready['staged'] = staged
    print('ready ' + json.dumps(ready), file=own, flush=True)
    command = _wait_for_go(go_timeout)
    if command == 'eof':
        return 0
    if command == 'timeout':
        print(f'measure_launcher: no go within {go_timeout:g} s', file=sys.stderr)
        return TIMED_OUT
    if command != 'go':
        print('measure_launcher: unexpected command ' + repr(command[:80]), file=sys.stderr)
        return BAD_USAGE
    if parallel is not None:
        parallel.release()  # ends this process
    begin()
    if oracle is not None:
        finish(sys.modules[STAGED].measure(plan))
        return 0
    import runpy
    os.dup2(own.fileno(), 1)  # the entry prints its report there (task_worker.main keeps it clean)
    path = os.path.join(TRUSTED, entry)
    sys.argv = [path, 'measure']
    runpy.run_path(path, run_name='__main__')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
