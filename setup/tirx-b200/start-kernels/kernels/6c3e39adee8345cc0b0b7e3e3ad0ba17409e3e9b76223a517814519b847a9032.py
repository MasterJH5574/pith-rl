import tirx_kernels.tirx_lite as txl

C1 = 1.4426950408889634 / 11.313708498984761
NEG_BIG = -1.0e30
FULL = 0xFFFFFFFF


@txl.kernel()
def paged_gqa_decode(
    q: txl.Tensor((64, 32, 128), "bfloat16"),
    k_cache: txl.Tensor((2176, 16, 8, 128), "bfloat16"),
    v_cache: txl.Tensor((2176, 16, 8, 128), "bfloat16"),
    page_table: txl.Tensor((64, 128), "int32"),
    kv_len: txl.Tensor((64,), "int32"),
    o: txl.Tensor((64, 32, 128), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=512, block=32))
    cta = txl.cta_id()
    lane = txl.lane_id()
    b = cta >> 3
    g = cta & 7
    u32 = txl.uint32

    ll = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(ll, kv_len.ptr_to([b]))

    kb = k_cache.data
    vb = v_cache.data

    def row_byte_off(j):
        page = txl.local_scalar("int32")
        txl.ptx.ld.global_.s32(page, page_table.ptr_to([b, j >> 4]))
        return ((page * 16 + (j & 15)) * 1024 + g * 128) * 2 + 8 * lane

    qw = txl.alloc_local([8], "uint32")
    qf = txl.alloc_local([16], "float32")
    cvt2 = txl.alloc_local([2], "float32")

    def cvt_word(dst0, dst1, w):
        lo = txl.local_scalar("uint32")
        hi = txl.local_scalar("uint32")
        txl.ptx.and_.b32(lo, w, u32(0xFFFF))
        txl.ptx.shr.b32(hi, w, u32(16))
        txl.ptx.cvt.f32.bf16(dst0, txl.cast(lo, "uint16"))
        txl.ptx.cvt.f32.bf16(dst1, txl.cast(hi, "uint16"))

    for h in range(4):
        txl.ptx.ld.global_.nc.v2.b32(
            qw[2 * h], qw[2 * h + 1], q.ptr_to([b, g * 4 + h, 4 * lane])
        )
        cvt_word(qf[4 * h + 0], qf[4 * h + 1], qw[2 * h])
        cvt_word(qf[4 * h + 2], qf[4 * h + 3], qw[2 * h + 1])

    oc = txl.alloc_local([16], "float32")
    for i in range(16):
        txl.assign(oc[i], 0.0)
    ms = txl.alloc_local([4], "float32")
    for h in range(4):
        txl.assign(ms[h], NEG_BIG)
    lacc = txl.alloc_local([4], "float32")
    for h in range(4):
        txl.assign(lacc[h], 0.0)

    kf = txl.alloc_local([4], "float32")
    vf = txl.alloc_local([4], "float32")

    k0o = row_byte_off(0)
    v0o = row_byte_off(0)
    kcur = txl.alloc_local([2], "uint32")
    vcur = txl.alloc_local([2], "uint32")
    txl.ptx.ld.global_.nc.v2.b32(kcur[0], kcur[1], txl.ptx.addr(kb, k0o))
    txl.ptx.ld.global_.nc.v2.b32(vcur[0], vcur[1], txl.ptx.addr(vb, v0o))

    jt = txl.local_scalar("int32", init=0)
    kunext = txl.alloc_local([2], "uint32")
    vnext = txl.alloc_local([2], "uint32")
    vn = txl.local_scalar("int32", init=0)
    txl.assign(vn, txl.Select((jt + 1) < ll, 1, 0))

    with txl.while_(jt < ll):
        jn = jt + 1
        with txl.if_(vn), txl.then_():
            k1o = row_byte_off(jn)
            v1o = row_byte_off(jn)
            txl.ptx.ld.global_.nc.v2.b32(kunext[0], kunext[1], txl.ptx.addr(kb, k1o))
            txl.ptx.ld.global_.nc.v2.b32(vnext[0], vnext[1], txl.ptx.addr(vb, v1o))
            txl.assign(vn, txl.Select((jn + 1) < ll, 1, 0))
        cvt_word(kf[0], kf[1], kcur[0])
        cvt_word(kf[2], kf[3], kcur[1])
        s = txl.alloc_local([4], "float32")
        for h in range(4):
            txl.assign(s[h], txl.float32(0.0))
            for d in range(4):
                txl.ptx.fma.rn.f32(s[h], qf[4 * h + d], kf[d], s[h])
        for xo in (1, 2, 4, 8, 16):
            for h in range(4):
                nb = txl.local_scalar("uint32")
                txl.ptx.shfl_sync.bfly.b32(
                    nb, txl.reinterpret(s[h], ty="uint32"), u32(xo), u32(31), u32(FULL)
                )
                txl.ptx.add.rn.f32(s[h], s[h], txl.reinterpret(nb, ty="float32"))
        arg = txl.alloc_local([4], "float32")
        mnew = txl.alloc_local([4], "float32")
        t = txl.alloc_local([4], "float32")
        w = txl.alloc_local([4], "float32")
        for h in range(4):
            txl.ptx.mul.rn.f32(arg[h], s[h], C1)
            txl.ptx.max.f32(mnew[h], ms[h], arg[h])
            txl.ptx.ex2.approx.ftz.f32(t[h], ms[h] - mnew[h])
            txl.ptx.ex2.approx.ftz.f32(w[h], arg[h] - mnew[h])
            txl.ptx.fma.rn.f32(lacc[h], t[h], lacc[h], w[h])
        for h in range(4):
            for d in range(4):
                txl.ptx.mul.rn.f32(oc[4 * h + d], t[h], oc[4 * h + d])
        cvt_word(vf[0], vf[1], vcur[0])
        cvt_word(vf[2], vf[3], vcur[1])
        wf = txl.alloc_local([4], "float32")
        wp0 = txl.local_scalar("uint32")
        wp1 = txl.local_scalar("uint32")
        txl.ptx.cvt.rn.bf16x2.f32(wp0, w[1], w[0])
        txl.ptx.cvt.rn.bf16x2.f32(wp1, w[3], w[2])
        lo16 = txl.local_scalar("uint32")
        hi16 = txl.local_scalar("uint32")
        txl.ptx.and_.b32(lo16, wp0, u32(0xFFFF))
        txl.ptx.shr.b32(hi16, wp0, u32(16))
        txl.ptx.cvt.f32.bf16(wf[0], txl.cast(lo16, "uint16"))
        txl.ptx.cvt.f32.bf16(wf[1], txl.cast(hi16, "uint16"))
        txl.ptx.and_.b32(lo16, wp1, u32(0xFFFF))
        txl.ptx.shr.b32(hi16, wp1, u32(16))
        txl.ptx.cvt.f32.bf16(wf[2], txl.cast(lo16, "uint16"))
        txl.ptx.cvt.f32.bf16(wf[3], txl.cast(hi16, "uint16"))
        for h in range(4):
            for d in range(4):
                txl.ptx.fma.rn.f32(oc[4 * h + d], wf[h], vf[d], oc[4 * h + d])
        for h in range(4):
            txl.assign(ms[h], mnew[h])
        for i in range(2):
            txl.assign(kcur[i], kunext[i])
            txl.assign(vcur[i], vnext[i])
        txl.assign(jt, jn)

    for h in range(4):
        inv = txl.local_scalar("float32")
        txl.ptx.rcp.approx.ftz.f32(inv, lacc[h])
        p = txl.alloc_local([4], "float32")
        for d in range(4):
            txl.ptx.mul.rn.f32(p[d], oc[4 * h + d], inv)
        u0 = txl.local_scalar("uint32")
        u1 = txl.local_scalar("uint32")
        txl.ptx.cvt.rn.bf16x2.f32(u0, p[1], p[0])
        txl.ptx.cvt.rn.bf16x2.f32(u1, p[3], p[2])
        txl.ptx.st.global_.v2.b32(o.ptr_to([b, g * 4 + h, 4 * lane]), u0, u1)
