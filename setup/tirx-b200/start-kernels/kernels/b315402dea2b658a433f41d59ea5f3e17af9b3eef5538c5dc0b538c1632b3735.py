import tirx_kernels.tirx_lite as txl

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"


@txl.kernel()
def gemm_bf16_fp8(A: txl.Tensor((512, 3584), "bfloat16"),
                  B: txl.Tensor((3584, 3584), "uint8"),
                  SB: txl.Tensor((1,), "float32"),
                  D: txl.Tensor((512, 3584), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(4, 28), block=256))
    tid = txl.cuda.thread_idx("x")
    warp = tid // 32
    lane = tid % 32
    ctsx = txl.cuda.block_idx("x")
    csty = txl.cuda.block_idx("y")

    g = lane // 4
    t = lane % 4

    mb = ctsx * 128 + (warp // 2) * 32
    nb = csty * 128 + (warp % 2) * 64

    c = txl.alloc_local((64,), "float32")
    for i in range(64):
        txl.assign(c[i], txl.float32(0.0))
    a = txl.alloc_local((8,), "uint32")
    b = txl.alloc_local((16,), "uint16")
    bu = txl.alloc_local((16,), "uint32")

    with txl.serial(224) as k:
        k0 = k * 16
        for am in range(2):
            for x in range(4):
                mrow = mb + 16 * am + g + (8 if x in (1, 3) else 0)
                kcol = k0 + (8 if x in (2, 3) else 0) + 2 * t
                txl.ptx["ld.global.u32"](a[am * 4 + x], A.ptr_to([mrow, kcol]))
        for ji in range(8):
            nrow = nb + 8 * ji + g
            txl.ptx["ld.global.u16"](b[ji * 2 + 0], B.ptr_to([nrow, k0 + 2 * t]))
            txl.ptx["ld.global.u16"](b[ji * 2 + 1], B.ptr_to([nrow, k0 + 8 + 2 * t]))
            for h in range(2):
                txl.ptx["cvt.rn.satfinite.bf16x2.e4m3x2"](bu[ji * 2 + h], b[ji * 2 + h])
        for am in range(2):
            for ji in range(8):
                d = (am * 8 + ji) * 4
                txl.ptx[MMA](c[d + 0], c[d + 1], c[d + 2], c[d + 3],
                             a[am * 4 + 0], a[am * 4 + 1], a[am * 4 + 2], a[am * 4 + 3],
                             bu[ji * 2 + 0], bu[ji * 2 + 1],
                             c[d + 0], c[d + 1], c[d + 2], c[d + 3])

    sbv = txl.alloc_local((1,), "float32")
    txl.ptx.ld.global_.f32(sbv[0], SB.ptr_to([0]))
    for am in range(2):
        for ji in range(8):
            mrow = mb + 16 * am + g
            ncol = nb + 8 * ji + 2 * t
            d = (am * 8 + ji) * 4
            for x in range(4):
                txl.ptx["mul.f32"](c[d + x], c[d + x], sbv[0])
            p = txl.alloc_local((1,), "uint32")
            p2 = txl.alloc_local((1,), "uint32")
            txl.ptx["cvt.rn.bf16x2.f32"](p[0], c[d + 1], c[d + 0])
            txl.ptx["cvt.rn.bf16x2.f32"](p2[0], c[d + 3], c[d + 2])
            txl.ptx.st.global_.u32(D.ptr_to([mrow, ncol]), p[0])
            txl.ptx.st.global_.u32(D.ptr_to([mrow + 8, ncol]), p2[0])
