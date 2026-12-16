# Dense FP8 GEMM with blockwise scales (DeepGEMM style), B200 sm_100a.
# D = A @ B.T : A uint8 e4m3 [4096,2048], SFA f32 [4096,16] (per row, 128-K block),
# B uint8 e4m3 [2048,2048] (K contiguous), SFB f32 [16,16] (per 128x128 block),
# D bf16 [4096,2048]. All scales are powers of two.
# SIMT kernel: 128x128 CTA tile, 256 threads, each thread 8 M rows x 8 N cols of output.
# e4m3 -> f32 decode via f16; per-K-block scales folded as exact pow2 multiplies;
# fp32 FMA accumulation (one rounding per k, so error <= gamma_K * sum|terms|).
import tirx_kernels.tirx_lite as txl

def unpack4(u, o0, o1, o2, o3):
    _lo16 = txl.uint32(0xFFFF)
    _sh16 = txl.uint32(16)
    # one uint32 holding 4 e4m3 bytes (little endian) -> 4 float32
    lo = txl.local_scalar("uint32")
    hi = txl.local_scalar("uint32")
    d1 = txl.local_scalar("uint32")
    d2 = txl.local_scalar("uint32")
    p1 = txl.local_scalar("uint32")
    p2 = txl.local_scalar("uint32")
    txl.ptx.and_.b32(lo, u, _lo16)
    txl.ptx.shr.b32(hi, u, _sh16)
    txl.ptx.cvt.rn.f16x2.e4m3x2(d1, txl.cast(lo, "uint16"))
    txl.ptx.cvt.rn.f16x2.e4m3x2(d2, txl.cast(hi, "uint16"))
    txl.ptx.and_.b32(p1, d1, _lo16)
    txl.ptx.shr.b32(p2, d1, _sh16)
    txl.ptx.cvt.f32.f16(o0, txl.cast(p1, "uint16"))
    txl.ptx.cvt.f32.f16(o1, txl.cast(p2, "uint16"))
    txl.ptx.and_.b32(p1, d2, _lo16)
    txl.ptx.shr.b32(p2, d2, _sh16)
    txl.ptx.cvt.f32.f16(o2, txl.cast(p1, "uint16"))
    txl.ptx.cvt.f32.f16(o3, txl.cast(p2, "uint16"))


@txl.kernel()
def fp8_blockwise_gemm(
    A: txl.Tensor((4096, 2048), "uint8"),
    SFA: txl.Tensor((4096, 16), "float32"),
    B: txl.Tensor((2048, 2048), "uint8"),
    SFB: txl.Tensor((16, 16), "float32"),
    D: txl.Tensor((4096, 2048), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=512, block=256))
    t = txl.thread_id()
    pool = txl.smem_pool()
    a_s = pool.alloc([16384], "uint8", align=16)
    b_s = pool.alloc([16384], "uint8", align=16)

    cta = txl.cast(txl.cta_id(), "int32")
    tile_n = cta % 16
    m0 = (cta // 16) * 128
    n0 = tile_n * 128
    ty = t // 16
    tx = t % 16

    acc = txl.alloc_local((8, 8), "float32")
    for im in range(8):
        for inw in range(8):
            txl.tensor_store(acc, (im, inw), 0.0)
    sf = txl.alloc_local((8,), "float32")
    a_u = txl.alloc_local((2,), "uint32")
    b_u = txl.alloc_local((8, 2), "uint32")
    av = txl.alloc_local((8,), "float32")
    b_v = txl.alloc_local((8, 8), "float32")
    tsv = txl.alloc_local((4,), "uint32")
    pk = txl.alloc_local((4,), "uint32")

    def load_tile(jv, dst):
        for u_ in range(4):
            idx = t + 256 * u_
            r = idx // 8
            c = idx % 8
            if dst == 0:
                txl.ptx.ld.global_.nc.v4.b32(tsv[0], tsv[1], tsv[2], tsv[3],
                                             A.ptr_to([m0 + r, jv * 128 + c * 16]))
                txl.ptx.st.shared.v4.b32(a_s.ptr_to([r * 128 + c * 16]),
                                         tsv[0], tsv[1], tsv[2], tsv[3])
            else:
                txl.ptx.ld.global_.nc.v4.b32(tsv[0], tsv[1], tsv[2], tsv[3],
                                             B.ptr_to([n0 + r, jv * 128 + c * 16]))
                txl.ptx.st.shared.v4.b32(b_s.ptr_to([r * 128 + c * 16]),
                                         tsv[0], tsv[1], tsv[2], tsv[3])

    sfb = txl.local_scalar("float32")
    load_tile(0, 0)
    load_tile(0, 1)

    with txl.serial(16) as j:
        txl.cuda.cta_sync()
        for im in range(8):
            txl.ptx.ld.global_.nc.f32(sf[im], SFA.ptr_to([m0 + ty * 8 + im, j]))
        txl.ptx.ld.global_.nc.f32(sfb, SFB.ptr_to([tile_n, j]))
        for im in range(8):
            txl.ptx.mul.f32(sf[im], sf[im], sfb)

        with txl.serial(16) as c:
            for inw in range(8):
                txl.ptx.ld.shared.v2.b32(b_u[inw, 0], b_u[inw, 1],
                                         b_s.ptr_to([(tx * 8 + inw) * 128 + c * 8]))
            for inw in range(8):
                unpack4(b_u[inw, 0], b_v[inw, 0], b_v[inw, 1], b_v[inw, 2], b_v[inw, 3])
                unpack4(b_u[inw, 1], b_v[inw, 4], b_v[inw, 5], b_v[inw, 6], b_v[inw, 7])
            for im in range(8):
                txl.ptx.ld.shared.v2.b32(a_u[0], a_u[1],
                                         a_s.ptr_to([(ty * 8 + im) * 128 + c * 8]))
                unpack4(a_u[0], av[0], av[1], av[2], av[3])
                unpack4(a_u[1], av[4], av[5], av[6], av[7])
                for k in range(8):
                    txl.ptx.mul.f32(av[k], av[k], sf[im])
                    for inw in range(8):
                        txl.ptx.fma.rn.f32(acc[im, inw], av[k], b_v[inw, k], acc[im, inw])

        with txl.if_(j < 15), txl.then_():
            txl.cuda.cta_sync()
            jn = j + 1
            load_tile(jn, 0)
            load_tile(jn, 1)

    for im in range(8):
        m = m0 + ty * 8 + im
        for p in range(4):
            txl.ptx.cvt.rn.bf16x2.f32(pk[p], acc[im, 2 * p + 1], acc[im, 2 * p])
        txl.ptx.st.global_.v4.b32(D.ptr_to([m, n0 + tx * 8]), pk[0], pk[1], pk[2], pk[3])
