"""Global loads and stores at ptr_to addresses: out[r, c] = inp[r, c] + 1.

One CTA per row, one thread per column. ptr_to takes one index per dimension, and an
instruction call takes its destination first.
"""
import tirx_kernels.tirx_lite as txl

ROWS = 64
COLS = 256


@txl.kernel()
def add_one(inp: txl.Tensor((ROWS, COLS), "float32"), out: txl.Tensor((ROWS, COLS), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=ROWS, block=COLS))
    row = txl.cta_id()
    col = txl.thread_id()
    x = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(x, inp.ptr_to([row, col]))
    txl.ptx.add.f32(x, x, txl.float32(1))
    txl.ptx.st.global_.f32(out.ptr_to([row, col]), x)
