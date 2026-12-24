"""SiLU-and-multiply: Y[t,d] = silu(a[t,d]) * b[t,d], a = X[:, 0:8192], b = X[:, 8192:16384].

X is contiguous bfloat16 [768, 16384]; Y is contiguous bfloat16 [768, 8192].
Computed in float32 (ftz approx exp2/rcp), stored rounded to bfloat16.
Each thread does 2 adjacent 16-byte vectors (16 bf16); 768*1024 vectors total;
grid 1536 blocks x 256 threads.
"""
import math

import tirx_kernels.tirx_lite as txl

ROWS = 768
EACH = 8192
VECS_PER_ROW = EACH * 2 // 16          # 1024 16-byte vectors of output per row
VPT = 1
THREADS = 128
GRID = ROWS * VECS_PER_ROW // (THREADS * VPT)   # 3072, exact
NEG_LOG2E = -1.4426950408889634
ZERO = txl.float32(0.0)
ONE = txl.float32(1.0)
UPPER = txl.uint32(0xFFFF0000)


@txl.kernel()
def silu_and_mul(
    x: txl.Tensor((ROWS, EACH * 2), "bfloat16"),
    y: txl.Tensor((ROWS, EACH), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=GRID, block=THREADS))
    i = txl.cta_id() * THREADS + txl.thread_id()
    xw = x.view("uint32")              # [ROWS, 8192] u32 pairs per row
    yw = y.view("uint32")              # [ROWS, 4096]
    plol = txl.local_scalar("uint64")
    plstore = txl.local_scalar("uint64")
    txl.ptx.createpolicy.fractional.L2__evict_last.b64(plol, txl.float32(1.0))
    txl.ptx.createpolicy.fractional.L2__evict_first.b64(plstore, txl.float32(1.0))
    for sub in range(VPT):
        v = i + sub * (ROWS * VECS_PER_ROW // VPT)
        row = v >> 10
        wing = v & 1023
        av = txl.alloc_local(4, "uint32")
        bv = txl.alloc_local(4, "uint32")
        pv = txl.alloc_local(4, "uint32")
        txl.ptx.ld.global_.L2__cache_hint.v4.b32(av[0], av[1], av[2], av[3], xw.ptr_to([row, wing * 4]), plol)
        txl.ptx.ld.global_.L2__cache_hint.v4.b32(bv[0], bv[1], bv[2], bv[3], xw.ptr_to([row, wing * 4 + 4096]), plol)
        # unpack 8 bf16 -> 8 f32 (bf16 bits are the top 16 of f32 bits)
        af = [txl.local_scalar("float32") for _ in range(8)]
        bf = [txl.local_scalar("float32") for _ in range(8)]
        for k in range(4):
            txl.assign(af[2 * k], txl.reinterpret(av[k] << 16, ty="float32"))
            txl.assign(af[2 * k + 1], txl.reinterpret(av[k] & UPPER, ty="float32"))
            txl.assign(bf[2 * k], txl.reinterpret(bv[k] << 16, ty="float32"))
            txl.assign(bf[2 * k + 1], txl.reinterpret(bv[k] & UPPER, ty="float32"))
        fl = [txl.local_scalar("float32") for _ in range(8)]
        el = [txl.local_scalar("float32") for _ in range(8)]
        dl = [txl.local_scalar("float32") for _ in range(8)]
        cl = [txl.local_scalar("float32") for _ in range(8)]
        tl = [txl.local_scalar("float32") for _ in range(8)]
        rf = [txl.local_scalar("float32") for _ in range(8)]
        for k in range(8):
            txl.ptx.fma.rn.ftz.f32(fl[k], af[k], txl.float32(NEG_LOG2E), ZERO)
            txl.ptx.ex2.approx.ftz.f32(el[k], fl[k])
            txl.ptx.add.rn.ftz.f32(dl[k], el[k], ONE)
            txl.ptx.rcp.approx.ftz.f32(cl[k], dl[k])
            txl.ptx.mul.rn.ftz.f32(tl[k], af[k], cl[k])
            txl.ptx.mul.rn.ftz.f32(rf[k], tl[k], bf[k])
            if k % 2 == 1:
                txl.ptx.cvt.rn.bf16x2.f32(pv[k // 2], rf[k], rf[k - 1])
        txl.ptx.st.global_.L2__cache_hint.v4.b32(yw.ptr_to([row, wing * 4]), pv[0], pv[1], pv[2], pv[3], plstore)
