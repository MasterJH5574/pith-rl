"""The same failure through tirx-lite: txl.fma forwards to T.fma (tirx-kernels 0.1.3, tvm-tirx 0.1.0)."""
import tvm_tirx
import tirx_kernels.tirx_lite as txl


@txl.kernel()
def fma_kernel(A: txl.Tensor((32,), "float32"), B: txl.Tensor((32,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=32))
    x = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(x, A.ptr_to([txl.thread_id()]))
    txl.ptx.st.global_.f32(B.ptr_to([txl.thread_id()]), txl.fma(x, x, x))


print(fma_kernel.source(tvm_tirx.target.Target({"kind": "cuda", "arch": "sm_100a"})).count("fmaf("))
