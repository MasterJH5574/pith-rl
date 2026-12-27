import math
import tirx_kernels.tirx_lite as txl

L2E = 1.4426950408889634
SCALE = 0.0625
NW = 8
MASK_LO = txl.uint32(0x0000FFFF)
MASK_HI = txl.uint32(0xFFFF0000)
FULL_M = txl.uint32(0xFFFFFFFF)


@txl.kernel()
def paged_gqa_decode(
    Q: txl.Tensor((16, 16, 256), "bfloat16"),
    K_CACHE: txl.Tensor((576, 64, 4, 256), "bfloat16"),
    V_CACHE: txl.Tensor((576, 64, 4, 256), "bfloat16"),
    PAGE_TABLE: txl.Tensor((16, 64), "int32"),
    KV_LEN: txl.Tensor((16,), "int32"),
    O: txl.Tensor((16, 16, 256), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=(16, 16), block=NW * 32))

    b = txl.cta_id()[0]
    h = txl.cta_id()[1]
    tid = txl.thread_id()
    w = tid // 32
    lane = tid & 31
    g = h // 4

    lenr = txl.local_scalar("int32")
    txl.ptx.ld.global_.s32(lenr, KV_LEN.ptr_to([b]))
    nrow = (lenr + NW - 1) // NW

    Q32 = Q.view(-1).view("uint32")
    K32 = K_CACHE.view(-1).view("uint32")
    V32 = V_CACHE.view(-1).view("uint32")
    O32 = O.view(-1).view("uint32")
    PT32 = PAGE_TABLE.view("uint32")

    q32 = txl.alloc_local((4,), "uint32")
    qb = (b * 16 + h) * 128 + 4 * lane
    txl.ptx.ld.global_.v4.b32(q32[0], q32[1], q32[2], q32[3], Q32.ptr_to([qb]))
    qp = txl.alloc_local((8,), "float32")
    for i in range(4):
        wlo = (q32[i] & MASK_LO) << 16
        whi = q32[i] & MASK_HI
        txl.assign(qp[2 * i], txl.reinterpret(wlo, ty="float32"))
        txl.assign(qp[2 * i + 1], txl.reinterpret(whi, ty="float32"))

    m = txl.local_scalar("float32", txl.float32(-math.inf))
    lacc = txl.local_scalar("float32", txl.float32(0.0))
    acc = txl.alloc_local((8,), "float32")
    for i in range(8):
        txl.assign(acc[i], txl.float32(0.0))

    with txl.serial(0, nrow, unroll=3) as jt:
        j = w + NW * jt
        with txl.if_(j < lenr), txl.then_():
            pg = j >> 6
            rr = j & 63
            pgu = txl.local_scalar("uint32")
            txl.ptx.ld.global_.u32(pgu, PT32.ptr_to([b, pg]))
            base = pgu * 32768 + rr * 512 + g * 128 + 4 * lane

            k32 = txl.alloc_local((4,), "uint32")
            txl.ptx.ld.global_.v4.b32(k32[0], k32[1], k32[2], k32[3], K32.ptr_to([base]))
            dot = txl.local_scalar("float32", txl.float32(0.0))
            for i in range(4):
                ulo = (k32[i] & MASK_LO) << 16
                uhi = k32[i] & MASK_HI
                tf = txl.local_scalar("float32")
                txl.assign(tf, txl.reinterpret(ulo, ty="float32"))
                txl.ptx.fma.rn.f32(dot, tf, qp[2 * i], dot)
                tg = txl.local_scalar("float32")
                txl.assign(tg, txl.reinterpret(uhi, ty="float32"))
                txl.ptx.fma.rn.f32(dot, tg, qp[2 * i + 1], dot)

            ds = dot
            for off in (16, 8, 4, 2, 1):
                part = txl.local_scalar("float32")
                txl.ptx.shfl_sync.bfly.b32(part, ds, txl.uint32(off), txl.uint32(31), FULL_M)
                txl.ptx.add.rn.f32(ds, ds, part)
            s = ds * SCALE

            mn = txl.max(m, s)
            ea = txl.local_scalar("float32")
            txl.assign(ea, (s - mn) * L2E)
            pp = txl.local_scalar("float32")
            txl.ptx.ex2.approx.ftz.f32(pp, ea)
            rb = txl.local_scalar("float32")
            txl.assign(rb, (m - mn) * L2E)
            rx = txl.local_scalar("float32")
            txl.ptx.ex2.approx.ftz.f32(rx, rb)

            txl.ptx.fma.rn.f32(lacc, rx, lacc, pp)
            txl.assign(m, mn)

            v32 = txl.alloc_local((4,), "uint32")
            txl.ptx.ld.global_.v4.b32(v32[0], v32[1], v32[2], v32[3], V32.ptr_to([base]))
            for i in range(4):
                vlo = (v32[i] & MASK_LO) << 16
                vhi = v32[i] & MASK_HI
                vf = txl.local_scalar("float32")
                txl.assign(vf, txl.reinterpret(vlo, ty="float32"))
                base_i = txl.local_scalar("float32")
                txl.ptx.fma.rn.f32(base_i, rx, acc[2 * i], txl.float32(0.0))
                txl.ptx.fma.rn.f32(acc[2 * i], pp, vf, base_i)
                vg = txl.local_scalar("float32")
                txl.assign(vg, txl.reinterpret(vhi, ty="float32"))
                dh_i = txl.local_scalar("float32")
                txl.ptx.fma.rn.f32(dh_i, rx, acc[2 * i + 1], txl.float32(0.0))
                txl.ptx.fma.rn.f32(acc[2 * i + 1], pp, vg, dh_i)

    pool = txl.smem_pool()
    mi = pool.alloc([NW], "float32", align=16)
    li = pool.alloc([NW], "float32", align=16)
    lsum = pool.alloc([1], "float32", align=4)
    plane = pool.alloc([NW * 256], "float32", align=16)

    with txl.if_(lane == 0), txl.then_():
        txl.ptx.st.shared.f32(mi.ptr_to([w]), m)
        txl.ptx.st.shared.f32(li.ptr_to([w]), lacc)
    with txl.if_(tid == 0), txl.then_():
        txl.ptx.st.shared.f32(lsum.ptr_to([0]), txl.float32(0.0))
    txl.cuda.cta_sync()

    mstar = txl.local_scalar("float32", txl.float32(-math.inf))
    for ww in range(NW):
        mv = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(mv, mi.ptr_to([ww]))
        mstar = txl.max(mstar, mv)
    ea2 = txl.local_scalar("float32")
    txl.assign(ea2, (m - mstar) * L2E)
    rwa = txl.local_scalar("float32")
    txl.ptx.ex2.approx.ftz.f32(rwa, ea2)

    with txl.if_(lane == 0), txl.then_():
        lv2 = txl.local_scalar("float32")
        txl.assign(lv2, lacc * rwa)
        txl.ptx.atom.shared__cta.add.noftz.f32(lv2, lsum.ptr_to([0]), lv2)
    for i in range(8):
        tv = txl.local_scalar("float32")
        txl.assign(tv, acc[i] * rwa)
        txl.ptx.st.shared.f32(plane.ptr_to([w * 256 + 8 * lane + i]), tv)
    txl.cuda.cta_sync()

    lsv = txl.local_scalar("float32")
    txl.ptx.ld.shared.f32(lsv, lsum.ptr_to([0]))
    inv = txl.local_scalar("float32")
    txl.ptx.rcp.rn.f32(inv, lsv)

    d = txl.alloc_local((8,), "float32")
    for i in range(8):
        txl.assign(d[i], txl.float32(0.0))
    for ww in range(NW):
        for i in range(8):
            sv = txl.local_scalar("float32")
            txl.ptx.ld.shared.f32(sv, plane.ptr_to([ww * 256 + 8 * lane + i]))
            txl.ptx.add.rn.f32(d[i], d[i], sv)

    ov = txl.alloc_local((4,), "uint32")
    for i in range(4):
        pv = txl.local_scalar("float32")
        pv2 = txl.local_scalar("float32")
        txl.assign(pv, d[2 * i] * inv)
        txl.assign(pv2, d[2 * i + 1] * inv)
        txl.ptx.cvt.rn.bf16x2.f32(ov[i], pv2, pv)
    ob = (b * 16 + h) * 128 + 4 * lane
    with txl.if_(w == 0), txl.then_():
        txl.ptx.st.global_.v4.b32(O32.ptr_to([ob]), ov[0], ov[1], ov[2], ov[3])
