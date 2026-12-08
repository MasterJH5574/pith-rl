"""A shared-memory buffer: each CTA reverses its block of 128 values.

The buffer comes from the kernel's pool (txl.smem_pool()); an unswizzled allocation is a
tensor addressed with ptr_to and the .shared load and store forms. cta_sync orders the
stores before the loads of other threads.
"""
import tirx_kernels.tirx_lite as txl

BLOCK = 128
BLOCKS = 32


@txl.kernel()
def reverse_blocks(inp: txl.Tensor((BLOCKS, BLOCK), "float32"), out: txl.Tensor((BLOCKS, BLOCK), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=BLOCKS, block=BLOCK))
    pool = txl.smem_pool()
    buffer = pool.alloc([BLOCK], "float32")
    block = txl.cta_id()
    t = txl.thread_id()
    x = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(x, inp.ptr_to([block, t]))
    txl.ptx.st.shared.f32(buffer.ptr_to([t]), x)
    txl.cuda.cta_sync()
    txl.ptx.ld.shared.f32(x, buffer.ptr_to([BLOCK - 1 - t]))
    txl.ptx.st.global_.f32(out.ptr_to([block, t]), x)
