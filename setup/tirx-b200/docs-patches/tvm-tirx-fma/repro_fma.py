"""T.fma(a, b, c) fails CUDA source generation: "Unresolved call ... prim.fma".

Native TIRx only (no tirx-kernels). Needs no GPU: compiling to CUDA source is enough.
usage: python repro_fma.py        (exit 0 and prints the fma line once fixed)
"""
import tvm_tirx
from tvm_tirx.script import tirx as T


@T.function
def fma_kernel(A: T.Tensor((32,), "float32"), B: T.Tensor((32,), "float32")):
    T.func_attr({"global_symbol": "fma_kernel", "tirx.noalias": True})
    with T.launch_thread("threadIdx.x", 32) as i:
        B[i] = T.fma(A[i], A[i], A[i])


target = tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a"})
mod = tvm_tirx.IRModule.from_expr(fma_kernel.with_attr("target", target))
source = tvm_tirx.compile(mod, target=target).mod.imports[0].inspect_source()
print(next(line.strip() for line in source.splitlines() if "fma(" in line or "fmaf(" in line))
