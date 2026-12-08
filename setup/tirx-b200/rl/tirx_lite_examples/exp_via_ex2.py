"""e^x through the PTX ex2 instruction: out[i] = exp(inp[i]).

ex2.approx computes 2^x, so the argument is scaled by log2(e) first. The scaling is an
ordinary scalar expression (Python operators on a traced value), stored with txl.assign.
"""
import tirx_kernels.tirx_lite as txl

N = 4096
LOG2_E = 1.4426950408889634


@txl.kernel()
def exp_elementwise(inp: txl.Tensor((N,), "float32"), out: txl.Tensor((N,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=N // 256, block=256))
    i = txl.cta_id() * 256 + txl.thread_id()
    x = txl.local_scalar("float32")
    y = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(x, inp.ptr_to([i]))
    txl.assign(y, x * LOG2_E)
    txl.ptx.ex2.approx.ftz.f32(y, y)
    txl.ptx.st.global_.f32(out.ptr_to([i]), y)
