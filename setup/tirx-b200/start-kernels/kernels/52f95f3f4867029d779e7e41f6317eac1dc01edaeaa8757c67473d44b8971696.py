import tirx_kernels.tirx_lite as txl

C2 = 0.09016844005556021


def _cvt_expand(U, F8):
    for u in range(4):
        wlo = txl.local_scalar("uint32")
        whi = txl.local_scalar("uint32")
        wlo2 = txl.local_scalar("uint32")
        whi2 = txl.local_scalar("uint32")
        txl.ptx.and_.b32(wlo, U[u], txl.uint32(0xFFFF))
        txl.ptx.shr.b32(whi, U[u], txl.uint32(16))
        txl.ptx.shl.b32(wlo2, wlo, txl.uint32(16))
        txl.ptx.shl.b32(whi2, whi, txl.uint32(16))
        txl.assign(F8[2 * u], txl.reinterpret(wlo2, ty=txl.float32))
        txl.assign(F8[2 * u + 1], txl.reinterpret(whi2, ty=txl.float32))


def _g16_to_smem(G, row, h, c8, smem, srow, scale):
    U = txl.alloc_local((4,), "uint32")
    F8 = txl.alloc_local((8,), "float32")
    txl.ptx.ld.global_.v4.b32(U[0], U[1], U[2], U[3], G.ptr_to([row, h, c8 * 8]))
    _cvt_expand(U, F8)
    if scale:
        for u in range(8):
            txl.ptx.mul.f32(F8[u], F8[u], txl.float32(C2))
    txl.ptx.st.shared.v4.f32(smem.ptr_to([srow, c8 * 8]), F8[0], F8[1], F8[2], F8[3])
    txl.ptx.st.shared.v4.f32(smem.ptr_to([srow, c8 * 8 + 4]), F8[4], F8[5], F8[6], F8[7])


@txl.kernel()
def gqa_prefill_d256(Q: txl.Tensor((1024, 32, 256), "bfloat16"),
                     K: txl.Tensor((1024, 8, 256), "bfloat16"),
                     V: txl.Tensor((1024, 8, 256), "bfloat16"),
                     O: txl.Tensor((1024, 32, 256), "bfloat16")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=4096, block=256))
    NEG = txl.float32(-1e20)
    ZERO = txl.float32(0.0)
    pool = txl.smem_pool()
    qF = pool.alloc([8, 272], "float32")
    kF = pool.alloc([32, 272], "float32")
    vF = pool.alloc([32, 272], "float32")

    tid = txl.thread_id()
    l = txl.lane_id()
    w = txl.warp_id()
    cta = txl.cta_id()
    h = cta // 128
    tile = cta - 128 * h
    i0 = tile * 8
    r = i0 + w
    g = h // 4
    nwr = (r + 32) >> 5

    c = tid
    _g16_to_smem(Q, i0 + (c >> 5), h, c - 32 * (c >> 5), qF, c >> 5, True)
    txl.cuda.cta_sync()

    qv = txl.alloc_local((8,), "float32")
    txl.ptx.ld.shared.v4.f32(qv[0], qv[1], qv[2], qv[3], qF.ptr_to([w, 8 * l]))
    txl.ptx.ld.shared.v4.f32(qv[4], qv[5], qv[6], qv[7], qF.ptr_to([w, 8 * l + 4]))

    ou = txl.alloc_local((8,), "float32")
    for a in range(8):
        txl.assign(ou[a], ZERO)
    m2 = txl.local_scalar("float32")
    l2 = txl.local_scalar("float32")
    txl.assign(m2, NEG)
    txl.assign(l2, ZERO)

    with txl.serial(32) as b:
        with txl.if_(b < nwr), txl.then_():
                jb = 32 * b
                for e2 in range(4):
                    c = e2 * 256 + tid
                    _g16_to_smem(K, jb + (c >> 5), g, c - 32 * (c >> 5), kF, c >> 5, False)
                    _g16_to_smem(V, jb + (c >> 5), g, c - 32 * (c >> 5), vF, c >> 5, False)
                txl.cuda.cta_sync()

                T2 = txl.alloc_local((32,), "float32")
                kv = txl.alloc_local((4,), "float32")
                for j in range(32):
                    txl.ptx.ld.shared.v4.f32(kv[0], kv[1], kv[2], kv[3], kF.ptr_to([j, 8 * l]))
                    txl.ptx.fma.rn.f32(T2[j], kv[0], qv[0], ZERO)
                    for a in range(1, 4):
                        txl.ptx.fma.rn.f32(T2[j], kv[a], qv[a], T2[j])
                    txl.ptx.ld.shared.v4.f32(kv[0], kv[1], kv[2], kv[3], kF.ptr_to([j, 8 * l + 4]))
                    for a in range(4, 8):
                        txl.ptx.fma.rn.f32(T2[j], kv[a - 4], qv[a], T2[j])
                    txl.assign(T2[j], txl.Select(jb + j <= r, T2[j], NEG))
                for off in (16, 8, 4, 2, 1):
                    for j in range(32):
                        tx = txl.local_scalar("float32")
                        txl.ptx.shfl_sync.bfly.b32(
                            tx, T2[j], txl.uint32(off), txl.uint32(31), txl.uint32(0xFFFFFFFF))
                        txl.ptx.add.f32(T2[j], T2[j], tx)
                mx = txl.local_scalar("float32")
                txl.assign(mx, T2[0])
                for j in range(1, 32):
                    txl.ptx.max.f32(mx, mx, T2[j])
                m2n = txl.local_scalar("float32")
                txl.ptx.max.f32(m2n, m2, mx)
                dmn = txl.local_scalar("float32")
                pop = txl.local_scalar("float32")
                txl.ptx.sub.f32(dmn, m2, m2n)
                txl.ptx.ex2.approx.ftz.f32(pop, dmn)
                psum = txl.local_scalar("float32")
                txl.assign(psum, ZERO)
                for j in range(32):
                    txl.ptx.sub.f32(dmn, T2[j], m2n)
                    txl.ptx.ex2.approx.ftz.f32(dmn, dmn)
                    txl.assign(T2[j], txl.Select(jb + j <= r, dmn, ZERO))
                    txl.ptx.add.f32(psum, psum, T2[j])
                txl.ptx.fma.rn.f32(l2, pop, l2, psum)
                txl.assign(m2, m2n)
                for a in range(8):
                    txl.ptx.mul.f32(ou[a], ou[a], pop)
                for j in range(32):
                    for g2 in range(2):
                        txl.ptx.ld.shared.v4.f32(kv[0], kv[1], kv[2], kv[3],
                                                 vF.ptr_to([j, 8 * l + 4 * g2]))
                        for a in range(4):
                            txl.ptx.fma.rn.f32(ou[4 * g2 + a], kv[a], T2[j], ou[4 * g2 + a])
                txl.cuda.cta_sync()

    ip = txl.local_scalar("float32")
    txl.ptx.rcp.rn.f32(ip, l2)
    for a in range(8):
        txl.ptx.fma.rn.f32(ou[a], ou[a], ip, ZERO)
    UB = txl.alloc_local((4,), "uint32")
    OF = txl.alloc_local((4,), "float32")
    for p in range(4):
        txl.ptx.cvt.rn.bf16x2.f32(UB[p], ou[2 * p + 1], ou[2 * p])
        txl.assign(OF[p], txl.reinterpret(UB[p], ty=txl.float32))
    txl.ptx.st.global_.v4.f32(O.ptr_to([r, h, 8 * l]), OF[0], OF[1], OF[2], OF[3])
