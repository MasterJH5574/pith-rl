import math
import tirx_kernels.tirx_lite as txl

L2E = 1.4426950408889634
LN2 = 0.6931471805599453
INV_SQRT128 = 1.0 / math.sqrt(128.0)
EPS = 1e-6
MASK32 = 0xFFFFFFFF
SH16 = 16
MASK_HI16 = 0xFFFF0000


@txl.kernel()
def gdn_verify(Q: txl.Tensor((16, 4, 16, 128), "bfloat16"),
               K: txl.Tensor((16, 4, 16, 128), "bfloat16"),
               V: txl.Tensor((16, 4, 16, 128), "bfloat16"),
               A: txl.Tensor((16, 4, 16), "bfloat16"),
               B: txl.Tensor((16, 4, 16), "bfloat16"),
               A_LOG: txl.Tensor((16,), "float32"),
               DT_BIAS: txl.Tensor((16,), "float32"),
               S0: txl.Tensor((16, 16, 128, 128), "float32"),
               S: txl.Tensor((16, 4, 16, 128, 132), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=256, block=128))
    pool = txl.smem_pool()
    qsm = pool.alloc([128], "float32")
    ksm = pool.alloc([128], "float32")
    redq = pool.alloc([4], "float32")
    redk = pool.alloc([4], "float32")

    cta = txl.cta_id()
    tid = txl.thread_id()
    wid = txl.warp_id()
    n_ = cta // 16
    h_ = cta - 16 * (cta // 16)

    st = txl.alloc_local([128], "float32")
    w4 = txl.alloc_local([4], "float32")
    for j in range(0, 128, 4):
        txl.ptx.ld.global_.f32(w4[0], S0.ptr_to([n_, h_, tid, j]))
        txl.ptx.ld.global_.f32(w4[1], S0.ptr_to([n_, h_, tid, j + 1]))
        txl.ptx.ld.global_.f32(w4[2], S0.ptr_to([n_, h_, tid, j + 2]))
        txl.ptx.ld.global_.f32(w4[3], S0.ptr_to([n_, h_, tid, j + 3]))
        txl.assign(st[j], w4[0])
        txl.assign(st[j + 1], w4[1])
        txl.assign(st[j + 2], w4[2])
        txl.assign(st[j + 3], w4[3])

    a_log = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(a_log, A_LOG.ptr_to([h_]))
    gmul = txl.local_scalar("float32")
    txl.ptx.mul.rn.f32(gmul, a_log, txl.float32(L2E))
    txl.ptx.min.f32(gmul, gmul, txl.float32(126.0))
    txl.ptx.max.f32(gmul, gmul, txl.float32(-126.0))
    txl.ptx.ex2.approx.f32(gmul, gmul)
    dbias = txl.local_scalar("float32")
    txl.ptx.ld.global_.f32(dbias, DT_BIAS.ptr_to([h_]))

    qw0 = txl.local_scalar("uint32")
    qw1 = txl.local_scalar("uint32")
    kw0 = txl.local_scalar("uint32")
    kw1 = txl.local_scalar("uint32")
    e0 = txl.local_scalar("float32")
    e1 = txl.local_scalar("float32")
    e2 = txl.local_scalar("float32")
    e3 = txl.local_scalar("float32")
    qsum4 = txl.local_scalar("float32")
    ksum4 = txl.local_scalar("float32")
    sn = txl.local_scalar("float32")
    qsc = txl.local_scalar("float32")
    ksc = txl.local_scalar("float32")
    gap = txl.local_scalar("float32")
    seb = txl.local_scalar("float32")
    sec = txl.local_scalar("float32")
    eold = txl.local_scalar("float32")
    eold2 = txl.local_scalar("float32")
    spv = txl.local_scalar("float32")
    amt = txl.local_scalar("float32")
    gg = txl.local_scalar("float32")
    bb = txl.local_scalar("float32")
    ag = txl.local_scalar("float32")
    agu = txl.local_scalar("float32")
    ahu_l = txl.local_scalar("uint16")
    ahu_h = txl.local_scalar("uint16")
    ubuf = txl.local_scalar("float32")
    rr = txl.local_scalar("float32")
    oacc = txl.local_scalar("float32")
    r0 = txl.local_scalar("float32")
    r1 = txl.local_scalar("float32")
    r2 = txl.local_scalar("float32")
    r3 = txl.local_scalar("float32")
    on = txl.local_scalar("float32")

    for t in (0, 1, 2, 3):
        with txl.if_(tid < 32), txl.then_():
            txl.ptx.ld.global_.v2.b32(qw0, qw1, Q.ptr_to([n_, t, h_, 4 * tid]))
            txl.ptx.shl.b32(e0, qw0, txl.uint32(SH16))
            txl.ptx.and_.b32(e1, qw0, txl.uint32(MASK_HI16))
            txl.ptx.shl.b32(e2, qw1, txl.uint32(SH16))
            txl.ptx.and_.b32(e3, qw1, txl.uint32(MASK_HI16))
            txl.ptx.st.shared.v4.f32(qsm.ptr_to([4 * tid]), e0, e1, e2, e3)
            txl.ptx.ld.global_.v2.b32(kw0, kw1, K.ptr_to([n_, t, h_, 4 * tid]))
            txl.ptx.shl.b32(e0, kw0, txl.uint32(SH16))
            txl.ptx.and_.b32(e1, kw0, txl.uint32(MASK_HI16))
            txl.ptx.shl.b32(e2, kw1, txl.uint32(SH16))
            txl.ptx.and_.b32(e3, kw1, txl.uint32(MASK_HI16))
            txl.ptx.st.shared.v4.f32(ksm.ptr_to([4 * tid]), e0, e1, e2, e3)
        txl.cuda.cta_sync()

        txl.ptx.ld.shared.f32(e0, ksm.ptr_to([tid]))
        txl.ptx.mul.rn.f32(ksum4, e0, e0)
        txl.ptx.ld.shared.f32(e0, qsm.ptr_to([tid]))
        txl.ptx.mul.rn.f32(qsum4, e0, e0)
        for off in (16, 8, 4, 2, 1):
            txl.ptx.shfl_sync.bfly.b32(on, ksum4, txl.uint32(off),
                                       txl.uint32(31), txl.uint32(MASK32))
            txl.ptx.add.f32(ksum4, ksum4, on)
            txl.ptx.shfl_sync.bfly.b32(on, qsum4, txl.uint32(off),
                                       txl.uint32(31), txl.uint32(MASK32))
            txl.ptx.add.f32(qsum4, qsum4, on)
        with txl.if_(txl.lane_id() == 0), txl.then_():
            txl.ptx.st.shared.f32(redk.ptr_to([wid]), ksum4)
            txl.ptx.st.shared.f32(redq.ptr_to([wid]), qsum4)
        txl.cuda.cta_sync()
        txl.ptx.ld.shared.f32(r0, redk.ptr_to([0]))
        txl.ptx.ld.shared.f32(r1, redk.ptr_to([1]))
        txl.ptx.ld.shared.f32(r2, redk.ptr_to([2]))
        txl.ptx.ld.shared.f32(r3, redk.ptr_to([3]))
        txl.assign(ksc, (r0 + r1) + (r2 + r3))
        txl.ptx.ld.shared.f32(r0, redq.ptr_to([0]))
        txl.ptx.ld.shared.f32(r1, redq.ptr_to([1]))
        txl.ptx.ld.shared.f32(r2, redq.ptr_to([2]))
        txl.ptx.ld.shared.f32(r3, redq.ptr_to([3]))
        txl.assign(qsc, (r0 + r1) + (r2 + r3))

        txl.assign(ksc, ksc + txl.float32(EPS))
        txl.ptx.sqrt.rn.f32(ksc, ksc)
        txl.ptx.rcp.rn.f32(ksc, ksc)
        txl.assign(qsc, qsc + txl.float32(EPS))
        txl.ptx.sqrt.rn.f32(qsc, qsc)
        txl.ptx.rcp.rn.f32(qsc, qsc)
        txl.ptx.mul.rn.f32(qsc, qsc, txl.float32(INV_SQRT128))

        txl.ptx.ld.global_.b16(ahu_l, A.ptr_to([n_, t, h_]))
        txl.ptx.ld.global_.b16(ahu_h, B.ptr_to([n_, t, h_]))
        txl.ptx.cvt.f32.bf16(ag, ahu_l)
        txl.ptx.cvt.f32.bf16(agu, ahu_h)
        txl.ptx.add.f32(gap, ag, dbias)
        with txl.if_(gap >= txl.float32(0.0)):
            with txl.then_():
                txl.ptx.mul.rn.f32(seb, gap, txl.float32(-L2E))
                txl.ptx.ex2.approx.f32(seb, seb)
                txl.ptx.add.f32(seb, seb, txl.float32(1.0))
                txl.ptx.lg2.approx.f32(seb, seb)
                txl.ptx.mul.rn.f32(seb, seb, txl.float32(LN2))
                txl.ptx.add.f32(spv, gap, seb)
            with txl.else_():
                txl.ptx.mul.rn.f32(seb, gap, txl.float32(L2E))
                txl.ptx.ex2.approx.f32(seb, seb)
                with txl.if_(seb <= txl.float32(1e-5)):
                    with txl.then_():
                        txl.ptx.mul.rn.f32(sec, seb, seb)
                        txl.ptx.mul.rn.f32(sec, sec, txl.float32(0.5))
                        txl.ptx.sub.rn.f32(spv, seb, sec)
                    with txl.else_():
                        txl.ptx.add.f32(seb, seb, txl.float32(1.0))
                        txl.ptx.lg2.approx.f32(seb, seb)
                        txl.ptx.mul.rn.f32(spv, seb, txl.float32(LN2))
        txl.ptx.mul.rn.f32(amt, gmul, spv)
        txl.ptx.mul.rn.f32(amt, amt, txl.float32(-L2E))
        txl.ptx.ex2.approx.f32(gg, amt)
        txl.ptx.mul.rn.f32(ag, agu, txl.float32(-L2E))
        txl.ptx.ex2.approx.f32(ag, ag)
        txl.ptx.add.f32(ag, ag, txl.float32(1.0))
        txl.ptx.rcp.rn.f32(bb, ag)
        txl.assign(ubuf, txl.float32(0.0))
        for j in range(32):
            txl.ptx.ld.shared.v4.f32(w4[0], w4[1], w4[2], w4[3],
                                     ksm.ptr_to([4 * j]))
            d0 = w4[0] * st[4 * j] + w4[1] * st[4 * j + 1]
            d1 = w4[2] * st[4 * j + 2] + w4[3] * st[4 * j + 3]
            txl.assign(ubuf, ubuf + d0 + d1)
        txl.ptx.mul.rn.f32(ubuf, ubuf, gg)
        txl.ptx.mul.rn.f32(ubuf, ubuf, ksc)

        txl.ptx.ld.global_.b16(ahu_h, V.ptr_to([n_, t, h_, tid]))
        txl.ptx.cvt.f32.bf16(e0, ahu_h)
        txl.ptx.sub.rn.f32(e0, e0, ubuf)
        txl.ptx.mul.rn.f32(rr, bb, e0)
        txl.ptx.mul.rn.f32(rr, rr, ksc)

        for j in range(32):
            txl.ptx.ld.shared.v4.f32(w4[0], w4[1], w4[2], w4[3],
                                     ksm.ptr_to([4 * j]))
            f0 = rr * w4[0]
            f1 = rr * w4[1]
            f2 = rr * w4[2]
            f3 = rr * w4[3]
            txl.assign(st[4 * j], st[4 * j] * gg + f0)
            txl.assign(st[4 * j + 1], st[4 * j + 1] * gg + f1)
            txl.assign(st[4 * j + 2], st[4 * j + 2] * gg + f2)
            txl.assign(st[4 * j + 3], st[4 * j + 3] * gg + f3)

        txl.assign(oacc, txl.float32(0.0))
        for j in range(32):
            txl.ptx.ld.shared.v4.f32(w4[0], w4[1], w4[2], w4[3],
                                     qsm.ptr_to([4 * j]))
            d0 = w4[0] * st[4 * j] + w4[1] * st[4 * j + 1]
            d1 = w4[2] * st[4 * j + 2] + w4[3] * st[4 * j + 3]
            txl.assign(oacc, oacc + d0 + d1)
        txl.ptx.mul.rn.f32(oacc, oacc, qsc)

        for j in range(0, 128, 4):
            txl.ptx.st.global_.f32(S.ptr_to([n_, t, h_, tid, j]), st[j])
            txl.ptx.st.global_.f32(S.ptr_to([n_, t, h_, tid, j + 1]), st[j + 1])
            txl.ptx.st.global_.f32(S.ptr_to([n_, t, h_, tid, j + 2]), st[j + 2])
            txl.ptx.st.global_.f32(S.ptr_to([n_, t, h_, tid, j + 3]), st[j + 3])
        txl.ptx.st.global_.f32(S.ptr_to([n_, t, h_, tid, 128]), oacc)
        if t < 3:
            txl.cuda.cta_sync()
