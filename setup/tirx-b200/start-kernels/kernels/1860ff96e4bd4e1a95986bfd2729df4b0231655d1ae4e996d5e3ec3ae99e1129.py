from tvm_tirx.script import tirx as T
import tirx_kernels.tirx_lite as txl

_M = 256
_N = 8192
_K = 4096
_TM = 128
_TN = 64
_KCH = 64


def make():
    @txl.kernel()
    def gemm(A: txl.Tensor((_M, _K), "bfloat16"),
             B: txl.Tensor((_N, _K), "bfloat16"),
             C: txl.Tensor((_M, _N), "bfloat16")):
        txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(_M // _TM) * (_N // _TN),
                                                      block=256))
        t = txl.thread_id()
        w = txl.warp_id()
        lane = txl.lane_id()
        cta = txl.cta_id()
        m0 = (cta // (_N // _TN)) * _TM
        n0 = (cta % (_N // _TN)) * _TN
        wm = (w & 3) * 32
        wn = (w >> 2) * 32
        pool = txl.smem_pool()
        ava = pool.alloc((2, _TM, _KCH), "bfloat16",
                         swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
        bva = pool.alloc((2, _TN, _KCH), "bfloat16",
                         swizzle=txl.SwizzleMode.SWIZZLE_128B_ATOM, align=1024)
        ra = txl.alloc_local((16,), "uint32")
        rb = txl.alloc_local((8,), "uint32")
        a4 = txl.alloc_local((4,), "uint32")
        b2 = txl.alloc_local((2,), "uint32")
        acc = txl.alloc_local((32,), "float32")
        uu = txl.alloc_local((2,), "uint32")
        z = txl.float32(0.0)
        for i in range(32):
            txl.ptx.mov.b32(acc[i], z)

        def ld_g(k0):
            for v in range(4):
                c8 = k0 + (t >> 7) * 32 + 8 * v
                txl.ptx.ld.global_.v4.b32(ra[4 * v], ra[4 * v + 1], ra[4 * v + 2], ra[4 * v + 3],
                                          A.ptr_to([m0 + (t & 127), c8]))
            for v in range(2):
                c8 = k0 + (t >> 6) * 16 + 8 * v
                txl.ptx.ld.global_.v4.b32(rb[4 * v], rb[4 * v + 1], rb[4 * v + 2], rb[4 * v + 3],
                                          B.ptr_to([n0 + (t & 63), c8]))

        def st_s(s):
            for v in range(4):
                txl.ptx.st.shared.v4.b32(ava[s].ptr_to(t & 127, (t >> 7) * 32 + 8 * v),
                                         ra[4 * v], ra[4 * v + 1], ra[4 * v + 2], ra[4 * v + 3])
            for v in range(2):
                txl.ptx.st.shared.v4.b32(bva[s].ptr_to(t & 63, (t >> 6) * 16 + 8 * v),
                                         rb[4 * v], rb[4 * v + 1], rb[4 * v + 2], rb[4 * v + 3])

        ld_g(0)
        nk = _K // _KCH
        with txl.serial(nk) as it:
            s = it & 1
            st_s(s)
            txl.cuda.cta_sync()
            for k4 in range(_KCH // 16):
                for mi in range(2):
                    txl.ptx.ldmatrix.sync.aligned.m8n8.x4.shared.b16(a4[0], a4[1], a4[2], a4[3],
                        ava[s].ptr_to(wm + 16 * mi + (lane & 15), 16 * k4 + 8 * (lane >> 4)))
                    for ni in range(4):
                        txl.ptx.ldmatrix.sync.aligned.m8n8.x2.shared.b16(b2[0], b2[1],
                            bva[s].ptr_to(wn + 8 * ni + (lane & 7),
                                     16 * k4 + ((lane >> 3) & 1) * 8))
                        ti = mi * 4 + ni
                        txl.ptx.mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32(acc[ti * 4], acc[ti * 4 + 1], acc[ti * 4 + 2], acc[ti * 4 + 3],
                            a4[0], a4[1], a4[2], a4[3], b2[0], b2[1],
                            acc[ti * 4], acc[ti * 4 + 1], acc[ti * 4 + 2], acc[ti * 4 + 3])
            with txl.if_(it + 1 < nk), txl.then_():
                ld_g(it * _KCH + _KCH)
        g = lane >> 2
        tl = lane & 3
        for ti in range(8):
            mi = ti // 4
            ni = ti % 4
            row = m0 + wm + 16 * mi + g
            col = n0 + wn + 8 * ni + 2 * tl
            txl.ptx.cvt.rn.bf16x2.f32(uu[0], acc[ti * 4 + 1], acc[ti * 4])
            txl.ptx.st.global_.b32(C.ptr_to([row, col]), uu[0])
            txl.ptx.cvt.rn.bf16x2.f32(uu[1], acc[ti * 4 + 3], acc[ti * 4 + 2])
            txl.ptx.st.global_.b32(C.ptr_to([row + 8, col]), uu[1])
    return gemm


gemm_mlp = make()
