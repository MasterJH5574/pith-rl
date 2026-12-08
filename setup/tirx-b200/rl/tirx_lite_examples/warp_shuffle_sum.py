"""A warp-wide sum with butterfly shuffles: out[w] = inp[32 * w] + ... + inp[32 * w + 31].

Each lane loads one value; after five shfl.sync.bfly steps every lane holds the sum, and
lane 0 stores it.
"""
import tirx_kernels.tirx_lite as txl

WARPS = 128
WARPS_PER_CTA = 4


@txl.kernel()
def warp_sum(inp: txl.Tensor((WARPS * 32,), "float32"), out: txl.Tensor((WARPS,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=WARPS // WARPS_PER_CTA, block=WARPS_PER_CTA * 32))
    warp = txl.cta_id() * WARPS_PER_CTA + txl.warp_id()
    value = txl.local_scalar("float32")
    other = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(value, inp.ptr_to([warp * 32 + txl.lane_id()]))
    for offset in (16, 8, 4, 2, 1):  # a Python loop: unrolled while tracing
        txl.ptx.shfl_sync.bfly.b32(other, value, txl.uint32(offset), txl.uint32(31), txl.uint32(0xFFFFFFFF))
        txl.ptx.add.f32(value, value, other)
    with txl.if_(txl.lane_id() == 0), txl.then_():
        txl.ptx.st.global_.f32(out.ptr_to([warp]), value)
