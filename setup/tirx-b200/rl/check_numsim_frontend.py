"""Trusted image build: the installed NumSim frontend is the one compiled from the pinned harness.

The NumSim CTA-shapes patch changes the Rust frontend (tools/frontend-rs, installed as
tirx_harness/numsim/_tvm_rust_ext.abi3.so) without changing its identity string
("<crate version>:tvm-tirx-<bindings>"), so the harness's own identity check would accept a
frontend built from an older commit. The checker-gaps commits change the frontend the same way.
Three checks, CPU only and a few seconds:

1. bytes: the installed extension and identity equal the members of the wheel given on the
   command line (the one install_tirx_runtime.sh just built from the pinned checkout), so no
   cached or prebuilt install shadows it;
2. behaviour: the frontend's launch topology accepts a 10x10x1 CTA (two-dimensional, 100 threads,
   so a partial last warp) and reports its block and thread count. A pre-patch frontend rejects
   it as unsupported ("NumSim CTAs are one-dimensional"), and the Python ABI must be 39;
3. behaviour: the frontend lowers a CTA reduction whose scratch is a bare shared tensor
   (`cta_sum(v, 2, scratch)`, as CUDA codegen passes it). An older frontend reports it
   unsupported ("scratch must be a pointer handle").
usage: check_numsim_frontend.py WHEEL
"""
import hashlib
from pathlib import Path
import sys
import zipfile

KERNEL = '''
@T.function
def cta_shape_probe(output: T.Tensor((100,), "int32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=(10, 10, 1)))
    x = T.cuda.thread_idx("x")
    y = T.cuda.thread_idx("y")
    output[x + y * 10] = x + y * 10
'''
CTA_REDUCE_KERNEL = '''
@T.function
def cta_reduce_probe(output: T.Tensor((64,), "float32")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=64))
    lane = T.cuda.thread_idx("x")
    scratch = T.alloc_shared((2,), "float32")
    output[lane] = T.cuda.cta_sum(T.Cast("float32", lane), 2, scratch)
'''
NUMSIM_ABI = 39


def main(wheel):
    import tvm_tirx
    from tvm_tirx.script import tirx as T

    from tirx_harness.numsim.abi import NUMSIM_ABI_VERSION
    from tirx_harness.numsim.errors import UnsupportedTIRxError
    from tirx_harness.numsim.transpiler import native_frontend

    library = native_frontend.library_path()
    with zipfile.ZipFile(wheel) as archive:
        for installed in (library, library.with_name('_tvm_rust_ext.identity')):
            member = f'tirx_harness/numsim/{installed.name}'
            if archive.read(member) != installed.read_bytes():
                raise SystemExit(f'{installed} is not the {member} of {wheel}')
    if NUMSIM_ABI_VERSION != NUMSIM_ABI:
        raise SystemExit(f'NumSim ABI {NUMSIM_ABI_VERSION}, expected {NUMSIM_ABI}')
    kernel = tvm_tirx.script.from_source(KERNEL, {'T': T})
    try:
        topology = native_frontend.launch_topology(kernel, {})
    except UnsupportedTIRxError as error:
        raise SystemExit(f'NumSim frontend {library} rejects a 10x10 CTA (stale build?): {error}')
    expected = {'warps_per_cta': 4, 'block': [10, 10, 1], 'threads_per_cta': 100}
    if {name: topology.get(name) for name in expected} != expected:
        raise SystemExit(f'NumSim frontend {library} topology {topology}, expected {expected}')
    from tirx_harness.numsim.transpiler.frontend import analyze
    unsupported = analyze(tvm_tirx.script.from_source(CTA_REDUCE_KERNEL, {'T': T})).unsupported
    if unsupported:
        raise SystemExit(f'NumSim frontend {library} rejects a bare-tensor CTA reduction scratch '
                         f'(stale build?): {unsupported}')
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    print(f'numsim frontend {library.name} sha256:{digest} '
          f'identity {native_frontend._expected_identity()} accepts a 10x10 CTA and a bare-tensor '
          'CTA reduction scratch')


if __name__ == '__main__':
    main(*sys.argv[1:])
