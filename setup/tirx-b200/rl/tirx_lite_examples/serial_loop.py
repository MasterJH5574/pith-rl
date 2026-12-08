"""A runtime loop: each thread walks its row in steps of the block size, out[r, c] = c.

txl.serial is a frame used with `with`; its variable is a traced value, so the bound check
inside the loop is a txl.if_, not a Python if.
"""
import tirx_kernels.tirx_lite as txl

ROWS = 16
COLS = 1000
THREADS = 128


@txl.kernel()
def column_index(out: txl.Tensor((ROWS, COLS), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=ROWS, block=THREADS))
    row = txl.cta_id()
    with txl.serial((COLS + THREADS - 1) // THREADS) as step:
        col = step * THREADS + txl.thread_id()
        with txl.if_(col < COLS), txl.then_():
            txl.ptx.st.global_.f32(out.ptr_to([row, col]), txl.cast(col, "float32"))
