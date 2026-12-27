import tirx_kernels.tirx_lite as txl

CL = 1.4426950408889634 / 11.313708498984761
MASK = 0xFFFFFFFF


@txl.kernel()
def paged_gqa_decode(
    Q: txl.Tensor((64, 32, 128), "bfloat16"),
    K_CACHE: txl.Tensor((2176, 16, 8, 128), "bfloat16"),
    V_CACHE: txl.Tensor((2176, 16, 8, 128), "bfloat16"),
    PAGE_TABLE: txl.Tensor((64, 128), "int32"),
    KV_LEN: txl.Tensor((64,), "int32"),
    O: txl.Tensor((64, 32, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=512, block=256))

    cta = txl.cta_id()
    b = cta // 8
    g = cta - b * 8
    w = txl.warp_id()
    lane = txl.lane_id()

    n = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(n, KV_LEN.ptr_to([b]))

    q = txl.alloc_local([16], "float32")
    qb = txl.alloc_local([4], "uint16")
    for h in range(4):
        txl.ptx.ld.global_.nc.v4.b16(
            qb[0], qb[1], qb[2], qb[3], Q.ptr_to([b, 4 * g + h, 4 * lane])
        )
        for d in range(4):
            txl.ptx.cvt.f32.bf16(q[4 * h + d], qb[d])

    m = [txl.local_scalar("float32") for _ in range(4)]
    lacc = [txl.local_scalar("float32") for _ in range(4)]
    o = txl.alloc_local([16], "float32")
    neg_inf = txl.float32(float("-inf"))
    zero = txl.float32(0.0)
    for h in range(4):
        txl.ptx.mov.f32(m[h], neg_inf)
        txl.ptx.mov.f32(lacc[h], zero)
    for d in range(16):
        txl.ptx.mov.f32(o[d], zero)

    kh = txl.alloc_local([4], "uint16")
    k = txl.alloc_local([4], "float32")
    vh = txl.alloc_local([4], "uint16")
    v = txl.alloc_local([4], "float32")
    s = txl.alloc_local([4], "float32")
    mnew = txl.alloc_local([4], "float32")
    p = txl.alloc_local([4], "float32")
    f = txl.alloc_local([4], "float32")
    a = txl.local_scalar("float32")
    b32 = txl.local_scalar("uint32")

    khb = [txl.alloc_local([4], "uint16") for _ in range(4)]
    vhb = [txl.alloc_local([4], "uint16") for _ in range(4)]
    rounds = (n + 31) // 32
    with txl.serial(rounds) as r:
        r0 = r * 32
        for ppi in range(2):
            with txl.if_(r0 + 16 * ppi + w < n), txl.then_():
                pg = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(pg, PAGE_TABLE.ptr_to([b, r * 2 + ppi]))
                for tt in range(2):
                    woff = w + 8 * tt
                    row = r0 + 16 * ppi + w + 8 * tt
                    with txl.if_(row < n), txl.then_():
                        i = ppi * 2 + tt
                        txl.ptx.ld.global_.nc.v4.b16(
                            khb[i][0], khb[i][1], khb[i][2], khb[i][3],
                            K_CACHE.ptr_to([pg, woff, g, 4 * lane]),
                        )
                        txl.ptx.ld.global_.nc.v4.b16(
                            vhb[i][0], vhb[i][1], vhb[i][2], vhb[i][3],
                            V_CACHE.ptr_to([pg, woff, g, 4 * lane]),
                        )
        for ppi in range(2):
            with txl.if_(r0 + 16 * ppi + w < n), txl.then_():
                pg = txl.local_scalar("int32")
                txl.ptx.ld.global_.s32(pg, PAGE_TABLE.ptr_to([b, r * 2 + ppi]))
                for tt in range(2):
                    woff = w + 8 * tt
                    row = r0 + 16 * ppi + w + 8 * tt
                    with txl.if_(row < n), txl.then_():
                        i = ppi * 2 + tt
                        for d in range(4):
                            txl.ptx.cvt.f32.bf16(k[d], khb[i][d])
                        for h in range(4):
                            txl.ptx.mov.f32(s[h], zero)
                            for d in range(4):
                                txl.ptx.fma.rn.f32(s[h], q[4 * h + d], k[d], s[h])
                        for h in range(4):
                            for off in (16, 8, 4, 2, 1):
                                txl.ptx.shfl_sync.bfly.b32(
                                    a, s[h], txl.uint32(off), txl.uint32(31), txl.uint32(MASK)
                                )
                                txl.ptx.add.f32(s[h], s[h], a)
                        for d in range(4):
                            txl.ptx.cvt.f32.bf16(v[d], vhb[i][d])
                        sc = txl.float32(CL)
                        for h in range(4):
                            txl.ptx.mul.f32(a, s[h], sc)
                            txl.ptx.max.f32(mnew[h], m[h], a)
                            txl.ptx.sub.f32(p[h], a, mnew[h])
                            txl.ptx.ex2.approx.ftz.f32(p[h], p[h])
                            txl.ptx.sub.f32(f[h], m[h], mnew[h])
                            txl.ptx.ex2.approx.ftz.f32(f[h], f[h])
                            txl.ptx.fma.rn.f32(lacc[h], f[h], lacc[h], p[h])
                            for d in range(4):
                                txl.ptx.mul.f32(a, f[h], o[4 * h + d])
                                txl.ptx.fma.rn.f32(o[4 * h + d], v[d], p[h], a)
                            txl.ptx.mov.f32(m[h], mnew[h])

    pool = txl.smem_pool()
    ml = pool.alloc([64], "float32")
    oc = pool.alloc([4096], "float32")
    with txl.if_(lane == 0), txl.then_():
        for h in range(4):
            txl.ptx.st.shared.f32(ml.ptr_to([w * 8 + h]), m[h])
            txl.ptx.st.shared.f32(ml.ptr_to([w * 8 + 4 + h]), lacc[h])
    for h in range(4):
        for d in range(4):
            txl.ptx.st.shared.f32(oc.ptr_to([(w * 32 + lane) * 16 + 4 * h + d]), o[4 * h + d])
    txl.cuda.cta_sync()

    mm = txl.alloc_local([32], "float32")
    ll = txl.alloc_local([32], "float32")
    fb = txl.alloc_local([32], "float32")
    for i in range(8):
        for h in range(4):
            txl.ptx.ld.shared.f32(mm[i * 4 + h], ml.ptr_to([i * 8 + h]))
            txl.ptx.ld.shared.f32(ll[i * 4 + h], ml.ptr_to([i * 8 + 4 + h]))

    mg = txl.alloc_local([4], "float32")
    lg = txl.alloc_local([4], "float32")
    sc = txl.float32(CL)
    for h in range(4):
        txl.ptx.mov.f32(mg[h], mm[h])
        for i in range(1, 8):
            txl.ptx.max.f32(mg[h], mg[h], mm[i * 4 + h])
        txl.ptx.mov.f32(lg[h], zero)
    for i in range(8):
        for h in range(4):
            txl.ptx.sub.f32(fb[i * 4 + h], mm[i * 4 + h], mg[h])
            txl.ptx.ex2.approx.ftz.f32(fb[i * 4 + h], fb[i * 4 + h])
            txl.ptx.fma.rn.f32(lg[h], fb[i * 4 + h], ll[i * 4 + h], lg[h])

    with txl.if_(w == 0), txl.then_():
        for h in range(4):
            for d in range(4):
                txl.ptx.mov.f32(o[4 * h + d], zero)
                for i in range(8):
                    txl.ptx.ld.shared.f32(a, oc.ptr_to([(i * 32 + lane) * 16 + 4 * h + d]))
                    txl.ptx.fma.rn.f32(o[4 * h + d], fb[i * 4 + h], a, o[4 * h + d])
                txl.ptx.div.rn.f32(o[4 * h + d], o[4 * h + d], lg[h])
            for kk in range(2):
                txl.ptx.cvt.rn.bf16x2.f32(b32, o[4 * h + 2 * kk + 1], o[4 * h + 2 * kk])
                txl.ptx.st.global_.b32(O.ptr_to([b, 4 * g + h, 4 * lane + 2 * kk]), b32)
