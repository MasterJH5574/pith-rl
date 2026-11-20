"""Trusted one-launch GEMM profiling target; numerical grading is separate."""
import ctypes
import hashlib
import json
from pathlib import Path


def main():
    import numpy as np
    import ml_dtypes
    import tvm_tirx as tvm
    from factory_contract import load_kernel

    source = Path('/opt/trusted/kernel.py').read_bytes()
    function = load_kernel('/opt/trusted/kernel.py')
    function = getattr(function, 'func', function)
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    executable = tvm.compile(tvm.IRModule({'main': function}), target=target)
    device = tvm.cuda(0)
    rng = np.random.default_rng(831)
    arrays = []
    for param in function.params:
        shape = tuple(int(x) for x in param.shape)
        array = tvm.runtime.empty(shape, 'bfloat16', device)
        array.copyfrom(rng.normal(size=shape).astype(ml_dtypes.bfloat16))
        arrays.append(array)
    for _ in range(5):
        executable(*arrays)
    device.sync()
    runtime = ctypes.CDLL('libcudart.so')
    if runtime.cudaProfilerStart() != 0:
        raise RuntimeError('cudaProfilerStart failed')
    executable(*arrays)
    device.sync()
    if runtime.cudaProfilerStop() != 0:
        raise RuntimeError('cudaProfilerStop failed')
    print(json.dumps({'profile_source_sha256': hashlib.sha256(source).hexdigest()}))


if __name__ == '__main__':
    main()
