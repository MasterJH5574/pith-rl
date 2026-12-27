import tirx_kernels.tirx_lite as txl


def _bf16x2_to_f32(dst0, dst1, u):
    lo = txl.local_scalar("uint32")
    hi = txl.local_scalar("uint32")
    txl.ptx.and_.b32(lo, u, txl.uint32(0xFFFF))
    txl.ptx.shr.b32(hi, u, txl.uint32(16))
    lo16 = txl.local_scalar("uint16")
    hi16 = txl.local_scalar("uint16")
    txl.assign(lo16, lo)
    txl.assign(hi16, hi)
    txl.ptx.cvt.f32.bf16(dst0, lo16)
    txl.ptx.cvt.f32.bf16(dst1, hi16)


@txl.kernel()
def attention_residual(
    prefix: txl.Tensor((1024, 7168), "bfloat16"),
    delta: txl.Tensor((1024, 7168), "bfloat16"),
    blocks: txl.Tensor((1024, 8, 7168), "bfloat16"),
    normw: txl.Tensor((7168,), "bfloat16"),
    qkw: txl.Tensor((7168,), "bfloat16"),
    outw: txl.Tensor((7168,), "bfloat16"),
    out: txl.Tensor((2, 1024, 7168), "bfloat16"),
):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1024, block=896))
    t = txl.cta_id()
    tid = txl.thread_id()
    u0 = tid * 4

    pu = prefix.view(-1).view("uint32")
    du = delta.view(-1).view("uint32")
    bu = blocks.view(-1).view("uint32")
    nw = normw.view(-1).view("uint32")
    qk = qkw.view(-1).view("uint32")
    ow = outw.view(-1).view("uint32")
    ou = out.view(-1).view("uint32")
    row_pref = t * 3584 + u0
    out0_idx = row_pref
    out1_idx = 3670016 + row_pref

    pool = txl.smem_pool()
    cel = pool.alloc([19], "float32")
    with txl.if_(tid == 0), txl.then_():
        for k in range(19):
            txl.ptx.st.shared.f32(cel.ptr_to([k]), txl.float32(0.0))
    txl.cuda.cta_sync()

    wn = txl.alloc_local([4], "uint32")
    wq = txl.alloc_local([4], "uint32")
    txl.ptx.ld.global_.v4.b32(wn[0], wn[1], wn[2], wn[3], nw.ptr_to([u0]))
    txl.ptx.ld.global_.v4.b32(wq[0], wq[1], wq[2], wq[3], qk.ptr_to([u0]))
    w = txl.alloc_local([8], "float32")
    for j in range(4):
        na = txl.local_scalar("float32")
        nb = txl.local_scalar("float32")
        qa = txl.local_scalar("float32")
        qb = txl.local_scalar("float32")
        _bf16x2_to_f32(na, nb, wn[j])
        _bf16x2_to_f32(qa, qb, wq[j])
        txl.ptx.mul.rn.f32(w[2 * j], na, qa)
        txl.ptx.mul.rn.f32(w[2 * j + 1], nb, qb)

    zero = txl.float32(0.0)

    for i in range(9):
        num = txl.local_scalar("float32")
        sq = txl.local_scalar("float32")
        txl.assign(num, zero)
        txl.assign(sq, zero)
        if i < 8:
            cw = txl.alloc_local([4], "uint32")
            txl.ptx.ld.global_.v4.b32(
                cw[0], cw[1], cw[2], cw[3], bu.ptr_to([(t * 8 + i) * 3584 + u0]))
            for e in range(8):
                cf = txl.local_scalar("float32")
                cb = txl.local_scalar("float32")
                _bf16x2_to_f32(cf, cb, cw[e // 2])
                if e % 2 == 0:
                    txl.ptx.fma.rn.f32(num, cf, w[e], num)
                    txl.ptx.fma.rn.f32(sq, cf, cf, sq)
                else:
                    txl.ptx.fma.rn.f32(num, cb, w[e], num)
                    txl.ptx.fma.rn.f32(sq, cb, cb, sq)
        else:
            pw = txl.alloc_local([4], "uint32")
            dw = txl.alloc_local([4], "uint32")
            txl.ptx.ld.global_.v4.b32(pw[0], pw[1], pw[2], pw[3], pu.ptr_to([row_pref]))
            txl.ptx.ld.global_.v4.b32(dw[0], dw[1], dw[2], dw[3], du.ptr_to([row_pref]))
            po = txl.alloc_local([4], "uint32")
            for j in range(4):
                sa = txl.local_scalar("float32")
                sb = txl.local_scalar("float32")
                ta = txl.local_scalar("float32")
                tb = txl.local_scalar("float32")
                _bf16x2_to_f32(sa, sb, pw[j])
                _bf16x2_to_f32(ta, tb, dw[j])
                txl.ptx.add.rn.f32(sa, sa, ta)
                txl.ptx.add.rn.f32(sb, sb, tb)
                ba = txl.local_scalar("uint16")
                bb = txl.local_scalar("uint16")
                txl.ptx.cvt.rn.bf16.f32(ba, sa)
                txl.ptx.cvt.rn.bf16.f32(bb, sb)
                ua = txl.local_scalar("uint32")
                ub = txl.local_scalar("uint32")
                txl.assign(ua, ba)
                txl.assign(ub, bb)
                txl.ptx.shl.b32(ub, ub, txl.uint32(16))
                txl.ptx.or_.b32(po[j], ub, ua)
                txl.ptx.cvt.f32.bf16(sa, ba)
                txl.ptx.cvt.f32.bf16(sb, bb)
                txl.ptx.fma.rn.f32(num, sa, w[2 * j], num)
                txl.ptx.fma.rn.f32(sq, sa, sa, sq)
                txl.ptx.fma.rn.f32(num, sb, w[2 * j + 1], num)
                txl.ptx.fma.rn.f32(sq, sb, sb, sq)
            txl.ptx.st.global_.v4.b32(ou.ptr_to([out0_idx]), po[0], po[1], po[2], po[3])
        txl.ptx.red.shared__cta.add.noftz.f32(cel.ptr_to([i]), num)
        txl.ptx.red.shared__cta.add.noftz.f32(cel.ptr_to([9 + i]), sq)
    txl.cuda.cta_sync()

    s = txl.alloc_local([9], "float32")
    ssum = txl.alloc_local([9], "float32")
    for i in range(9):
        ni = txl.local_scalar("float32")
        qi = txl.local_scalar("float32")
        txl.ptx.ld.shared.f32(ni, cel.ptr_to([i]))
        txl.ptx.ld.shared.f32(qi, cel.ptr_to([9 + i]))
        txl.ptx.mul.rn.f32(ssum[i], qi, txl.float32(1.0 / 7168.0))
        txl.ptx.add.rn.f32(ssum[i], ssum[i], txl.float32(1e-5))
        txl.ptx.rsqrt.approx.ftz.f32(qi, ssum[i])
        txl.ptx.mul.rn.f32(s[i], ni, qi)
    smax = txl.local_scalar("float32")
    txl.assign(smax, s[0])
    for i in range(1, 9):
        txl.ptx.max.f32(smax, smax, s[i])
    tsum = txl.local_scalar("float32")
    txl.assign(tsum, txl.float32(0.0))
    q = txl.alloc_local([9], "float32")
    for i in range(9):
        td = txl.local_scalar("float32")
        txl.ptx.sub.rn.f32(td, s[i], smax)
        txl.ptx.mul.rn.f32(td, td, txl.float32(1.4426950408889634))
        txl.ptx.ex2.approx.ftz.f32(q[i], td)
        txl.ptx.add.rn.f32(tsum, tsum, q[i])
    rsum = txl.local_scalar("float32")
    txl.ptx.rcp.approx.ftz.f32(rsum, tsum)
    for i in range(9):
        txl.ptx.mul.rn.f32(q[i], q[i], rsum)

    m = txl.alloc_local([8], "float32")
    for j in range(8):
        txl.assign(m[j], zero)
    for i in range(9):
        if i < 8:
            cw = txl.alloc_local([4], "uint32")
            txl.ptx.ld.global_.v4.b32(
                cw[0], cw[1], cw[2], cw[3], bu.ptr_to([(t * 8 + i) * 3584 + u0]))
            for e in range(8):
                cf = txl.local_scalar("float32")
                cb = txl.local_scalar("float32")
                _bf16x2_to_f32(cf, cb, cw[e // 2])
                if e % 2 == 0:
                    txl.ptx.fma.rn.f32(m[e], q[i], cf, m[e])
                else:
                    txl.ptx.fma.rn.f32(m[e], q[i], cb, m[e])
        else:
            pw = txl.alloc_local([4], "uint32")
            dw = txl.alloc_local([4], "uint32")
            txl.ptx.ld.global_.v4.b32(pw[0], pw[1], pw[2], pw[3], pu.ptr_to([row_pref]))
            txl.ptx.ld.global_.v4.b32(dw[0], dw[1], dw[2], dw[3], du.ptr_to([row_pref]))
            for j in range(4):
                sa = txl.local_scalar("float32")
                sb = txl.local_scalar("float32")
                ta = txl.local_scalar("float32")
                tb = txl.local_scalar("float32")
                _bf16x2_to_f32(sa, sb, pw[j])
                _bf16x2_to_f32(ta, tb, dw[j])
                txl.ptx.add.rn.f32(sa, sa, ta)
                txl.ptx.add.rn.f32(sb, sb, tb)
                ba = txl.local_scalar("uint16")
                bb = txl.local_scalar("uint16")
                txl.ptx.cvt.rn.bf16.f32(ba, sa)
                txl.ptx.cvt.rn.bf16.f32(bb, sb)
                txl.ptx.cvt.f32.bf16(sa, ba)
                txl.ptx.cvt.f32.bf16(sb, bb)
                txl.ptx.fma.rn.f32(m[2 * j], q[i], sa, m[2 * j])
                txl.ptx.fma.rn.f32(m[2 * j + 1], q[i], sb, m[2 * j + 1])

    msum = txl.local_scalar("float32")
    txl.assign(msum, zero)
    for e in range(8):
        txl.ptx.fma.rn.f32(msum, m[e], m[e], msum)
    txl.ptx.red.shared__cta.add.noftz.f32(cel.ptr_to([18]), msum)
    txl.cuda.cta_sync()

    mtot = txl.local_scalar("float32")
    txl.ptx.ld.shared.f32(mtot, cel.ptr_to([18]))
    txl.ptx.mul.rn.f32(mtot, mtot, txl.float32(1.0 / 7168.0))
    txl.ptx.add.rn.f32(mtot, mtot, txl.float32(1e-5))
    rmean = txl.local_scalar("float32")
    txl.ptx.rsqrt.approx.ftz.f32(rmean, mtot)

    owl = txl.alloc_local([4], "uint32")
    txl.ptx.ld.global_.v4.b32(owl[0], owl[1], owl[2], owl[3], ow.ptr_to([u0]))
    ov = txl.alloc_local([4], "uint32")
    for j in range(4):
        wa = txl.local_scalar("float32")
        wb = txl.local_scalar("float32")
        oa = txl.local_scalar("float32")
        ob = txl.local_scalar("float32")
        _bf16x2_to_f32(wa, wb, owl[j])
        txl.ptx.mul.rn.f32(oa, m[2 * j], wa)
        txl.ptx.mul.rn.f32(ob, m[2 * j + 1], wb)
        txl.ptx.mul.rn.f32(oa, oa, rmean)
        txl.ptx.mul.rn.f32(ob, ob, rmean)
        ba = txl.local_scalar("uint16")
        bb = txl.local_scalar("uint16")
        txl.ptx.cvt.rn.bf16.f32(ba, oa)
        txl.ptx.cvt.rn.bf16.f32(bb, ob)
        ua = txl.local_scalar("uint32")
        ub = txl.local_scalar("uint32")
        txl.assign(ua, ba)
        txl.assign(ub, bb)
        txl.ptx.shl.b32(ub, ub, txl.uint32(16))
        txl.ptx.or_.b32(ov[j], ub, ua)
    txl.ptx.st.global_.v4.b32(ou.ptr_to([out1_idx]), ov[0], ov[1], ov[2], ov[3])
